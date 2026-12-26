// GPU pipeline: 11-word prefixes -> generate 12th word + verify BIP39
// checksum -> BIP32/ECC match against one or more compressed target public keys
// on the same BIP32 path.
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "prefix_filter.cuh"

namespace py = pybind11;
using Byte = unsigned char;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
    }
}

template<class T>
struct DevBuf {
    T* p = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void release() {
        if (p != nullptr) {
            (void)cudaMemset(p, 0, bytes);
            (void)cudaFree(p);
            p = nullptr;
            bytes = 0;
        }
    }

    ~DevBuf() { release(); }

    void alloc(size_t count) {
        release();
        const size_t n = count == 0 ? 1 : count;
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::invalid_argument("device allocation size overflow");
        }
        bytes = n * sizeof(T);
        check(cudaMalloc(&p, bytes));
    }

    void ensure(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::invalid_argument("device allocation size overflow");
        }
        const size_t need = count * sizeof(T);
        if (bytes < need) alloc(count);
    }
};

std::vector<Byte> salt_for(const std::string& passphrase) {
    if (passphrase.size() > std::numeric_limits<uint32_t>::max() - 12ULL) {
        throw std::invalid_argument("passphrase too long");
    }
    // Matches PBKDF2 salt: "mnemonic" || passphrase || INT32_BE(1).
    std::vector<Byte> salt(12 + passphrase.size(), 0);
    std::memcpy(salt.data(), "mnemonic", 8);
    std::memcpy(salt.data() + 8, passphrase.data(), passphrase.size());
    salt.back() = 1;
    return salt;
}

void validate_threads(int t, const char* name) {
    if (t < 32 || t > 128 || (t % 32) != 0) {
        throw std::invalid_argument(std::string(name) +
                                    " must be a multiple of 32 in [32, 128]");
    }
}

class PrefixMatcher {
public:
    PrefixMatcher(const std::vector<std::string>& words, int master_threads,
                  int ckd_threads, size_t max_prefixes)
        : master_threads_(master_threads), ckd_threads_(ckd_threads),
          max_prefixes_(max_prefixes) {
        validate_threads(master_threads_, "master_threads");
        validate_threads(ckd_threads_, "ckd_threads");
        if (max_prefixes_ == 0 ||
            max_prefixes_ > (std::numeric_limits<uint32_t>::max() / 128u)) {
            throw std::invalid_argument(
                "max_prefixes must be positive and fit candidate uint32 count");
        }
        if (words.size() != 2048) {
            throw std::invalid_argument("wordlist must contain exactly 2048 words");
        }

        std::vector<uint32_t> offsets(2049, 0);
        std::vector<uint16_t> lengths(2048, 0);
        std::vector<Byte> bytes;
        bytes.reserve(16 * 1024);
        std::unordered_set<std::string> unique_words;
        unique_words.reserve(2048);
        max_word_bytes_ = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            const std::string& w = words[i];
            if (w.empty()) throw std::invalid_argument("wordlist contains an empty word");
            if (w.size() > 128) {
                throw std::invalid_argument("wordlist word exceeds 128 UTF-8 bytes");
            }
            if (!unique_words.insert(w).second) {
                throw std::invalid_argument("wordlist contains duplicate words");
            }
            if (offsets[i] > std::numeric_limits<uint32_t>::max() - w.size()) {
                throw std::invalid_argument("wordlist byte size overflows uint32");
            }
            offsets[i + 1] = offsets[i] + static_cast<uint32_t>(w.size());
            lengths[i] = static_cast<uint16_t>(w.size());
            bytes.insert(bytes.end(), w.begin(), w.end());
            if (w.size() > max_word_bytes_) max_word_bytes_ = static_cast<uint32_t>(w.size());
        }

        stride_ = 12u * max_word_bytes_ + 11u;
        const size_t cmax = max_prefixes_ * 128u;
        const size_t block_shared = 11u * max_word_bytes_ + 10u;
        if (stride_ > 65535u || block_shared > 48u * 1024u) {
            throw std::invalid_argument(
                "wordlist max word length is too large for shared memory");
        }

        // Wordlist tables uploaded once and reused for the matcher lifetime.
        d_word_offsets_.alloc(offsets.size());
        d_word_lengths_.alloc(lengths.size());
        d_word_bytes_.alloc(bytes.size());
        check(cudaMemcpy(d_word_offsets_.p, offsets.data(), d_word_offsets_.bytes,
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_word_lengths_.p, lengths.data(), d_word_lengths_.bytes,
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_word_bytes_.p, bytes.data(), d_word_bytes_.bytes,
                         cudaMemcpyHostToDevice));

        // Per-batch workspace; allocated once and reused.
        d_prefix_.alloc(max_prefixes_ * 11u);
        d_blob_.alloc(cmax * stride_);
        d_lengths_.alloc(cmax);
        d_last_.alloc(cmax);
        d_master_.alloc(cmax * 64u);
        d_targets_.alloc(33);
        d_path_.alloc(255);
        d_hit_flags_.alloc(cmax);
        d_matched_targets_.alloc(cmax);
        d_invalid_count_.alloc(1);
    }

    // prefix_indices is a flat row-major array of P*11 11-bit word indices.
    py::dict match_batch(const std::vector<uint16_t>& prefix_indices,
                         const std::vector<py::bytes>& targets33,
                         const std::vector<uint32_t>& path,
                         const std::string& passphrase) {
        if (targets33.empty()) {
            throw std::invalid_argument(
                "at least one target33 public key is required");
        }
        if (targets33.size() >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            targets33.size() > std::numeric_limits<size_t>::max() / 33u) {
            throw std::invalid_argument("too many target33 public keys");
        }
        std::vector<Byte> target_bytes;
        target_bytes.reserve(targets33.size() * 33u);
        for (const py::bytes& raw : targets33) {
            const std::string expected = raw;
            if (expected.size() != 33 ||
                !(static_cast<Byte>(expected[0]) == 2 ||
                  static_cast<Byte>(expected[0]) == 3)) {
                throw std::invalid_argument(
                    "each target33 must be a 33-byte compressed SEC1 public key (02/03 || X)");
            }
            target_bytes.insert(target_bytes.end(), expected.begin(), expected.end());
        }
        const uint32_t target_count = static_cast<uint32_t>(targets33.size());
        if (path.size() > 255) {
            throw std::invalid_argument("BIP32 path depth exceeds 255");
        }
        if ((prefix_indices.size() % 11u) != 0) {
            throw std::invalid_argument("prefix_indices length must be a multiple of 11");
        }
        const size_t p = prefix_indices.size() / 11u;
        if (p > max_prefixes_) {
            throw std::invalid_argument("prefix batch exceeds max_prefixes");
        }
        for (uint16_t idx : prefix_indices) {
            if (idx >= 2048) throw std::invalid_argument("prefix word index must be < 2048");
        }
        if (p == 0) {
            py::dict d;
            d["hits"] = py::list();
            d["invalid_checksum"] = 0;
            d["match_count"] = 0;
            d["target_count"] = target_count;
            return d;
        }

        const size_t c = p * 128u;
        const std::vector<Byte> salt = salt_for(passphrase);
        struct OutHit {
            uint32_t candidate_id;
            uint16_t last_word_index;
            uint32_t target_index;
            std::string mnemonic;
        };
        std::vector<OutHit> out_hits;
        uint32_t invalid_checksum = 0;

        {
            py::gil_scoped_release unlock;

            d_salt_.ensure(salt.size());
            check(cudaMemcpy(d_prefix_.p, prefix_indices.data(),
                             prefix_indices.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice));
            d_targets_.ensure(target_bytes.size());
            check(cudaMemcpy(d_targets_.p, target_bytes.data(), target_bytes.size(),
                             cudaMemcpyHostToDevice));
            if (!path.empty()) {
                check(cudaMemcpy(d_path_.p, path.data(),
                                 path.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }
            check(cudaMemcpy(d_salt_.p, salt.data(), salt.size(), cudaMemcpyHostToDevice));
            check(cudaMemset(d_invalid_count_.p, 0, sizeof(uint32_t)));

            const size_t shared_bytes = 11u * max_word_bytes_ + 10u;
            gpu_prefix::generate_validate_build<<<static_cast<unsigned>(p), 128, shared_bytes>>>(
                d_prefix_.p, d_word_offsets_.p, d_word_lengths_.p, d_word_bytes_.p,
                static_cast<uint32_t>(stride_), d_blob_.p, d_lengths_.p,
                d_last_.p, d_invalid_count_.p);
            check(cudaGetLastError());

            const unsigned master_blocks =
                static_cast<unsigned>((c + master_threads_ - 1) / master_threads_);
            gpu_prefix::masters_packed<<<master_blocks, master_threads_>>>(
                d_blob_.p, d_lengths_.p, static_cast<uint32_t>(stride_),
                d_salt_.p, static_cast<uint32_t>(salt.size()), d_master_.p,
                static_cast<uint32_t>(c));
            check(cudaGetLastError());

            const unsigned match_blocks =
                static_cast<unsigned>((c + ckd_threads_ - 1) / ckd_threads_);
            gpu_prefix::match_hits<<<match_blocks, ckd_threads_>>>(
                d_master_.p, d_lengths_.p, d_path_.p, static_cast<unsigned>(path.size()),
                d_targets_.p, target_count, static_cast<uint32_t>(c),
                d_hit_flags_.p, d_matched_targets_.p);
            check(cudaGetLastError());

            check(cudaMemcpy(&invalid_checksum, d_invalid_count_.p, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost));
            std::vector<Byte> hit_flags(c);
            check(cudaMemcpy(hit_flags.data(), d_hit_flags_.p, c, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < c; ++i) {
                if (hit_flags[i] == 0) continue;
                uint32_t target_index = 0;
                if (target_count > 1) {
                    check(cudaMemcpy(&target_index, d_matched_targets_.p + i,
                                     sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    if (target_index >= target_count) {
                        throw std::runtime_error("GPU returned an invalid target index");
                    }
                }
                uint16_t len = 0, last = 0;
                check(cudaMemcpy(&len, d_lengths_.p + i, sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost));
                check(cudaMemcpy(&last, d_last_.p + i, sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost));
                if (len == 0 || len > stride_) {
                    throw std::runtime_error("GPU returned an invalid hit record");
                }
                std::string mnemonic(len, '\0');
                check(cudaMemcpy(&mnemonic[0],
                                 d_blob_.p + static_cast<uint64_t>(i) * stride_,
                                 len, cudaMemcpyDeviceToHost));
                out_hits.push_back(
                    {static_cast<uint32_t>(i), last, target_index, std::move(mnemonic)});
            }
        }

        py::list hits;
        for (const OutHit& h : out_hits) {
            py::dict item;
            item["candidate_id"] = h.candidate_id;
            item["last_word_index"] = h.last_word_index;
            item["target_index"] = h.target_index;
            item["mnemonic"] = h.mnemonic;
            hits.append(item);
        }
        py::dict d;
        d["hits"] = hits;
        d["invalid_checksum"] = invalid_checksum;
        d["match_count"] = static_cast<uint32_t>(out_hits.size());
        d["target_count"] = target_count;
        return d;
    }

private:
    int master_threads_;
    int ckd_threads_;
    size_t max_prefixes_;
    uint32_t max_word_bytes_ = 0;
    uint32_t stride_ = 0;

    DevBuf<uint32_t> d_word_offsets_;
    DevBuf<uint16_t> d_word_lengths_;
    DevBuf<Byte> d_word_bytes_;
    DevBuf<uint16_t> d_prefix_;
    DevBuf<Byte> d_blob_;
    DevBuf<uint16_t> d_lengths_;
    DevBuf<uint16_t> d_last_;
    DevBuf<Byte> d_master_;
    DevBuf<Byte> d_targets_;
    DevBuf<uint32_t> d_path_;
    DevBuf<Byte> d_salt_;
    DevBuf<Byte> d_hit_flags_;
    DevBuf<uint32_t> d_matched_targets_;
    DevBuf<uint32_t> d_invalid_count_;
};

} // namespace

PYBIND11_MODULE(_cuda_prefix, m) {
    py::class_<PrefixMatcher>(m, "PrefixMatcher")
        .def(py::init<const std::vector<std::string>&, int, int, size_t>(),
             py::arg("words"), py::arg("master_threads") = 128,
             py::arg("ckd_threads") = 128, py::arg("max_prefixes") = 2048)
        .def("match_batch", &PrefixMatcher::match_batch,
             py::arg("prefix_indices"), py::arg("targets33"),
             py::arg("path"), py::arg("passphrase"));
}
