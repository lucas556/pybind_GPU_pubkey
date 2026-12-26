#pragma once

#include <stdint.h>
#include "bip32.cuh"
#include "sha256.cuh"

namespace gpu_prefix {

using Byte = unsigned char;

#ifdef __CUDACC__

#ifndef PREFIX_MASTERS_MIN_BLOCKS
#define PREFIX_MASTERS_MIN_BLOCKS 3
#endif
#if PREFIX_MASTERS_MIN_BLOCKS > 0
#define PREFIX_MASTERS_LAUNCH_BOUNDS __launch_bounds__(128, PREFIX_MASTERS_MIN_BLOCKS)
#else
#define PREFIX_MASTERS_LAUNCH_BOUNDS
#endif

#ifndef PREFIX_CKD_MIN_BLOCKS
#define PREFIX_CKD_MIN_BLOCKS 3
#endif
#if PREFIX_CKD_MIN_BLOCKS > 0
#define PREFIX_CKD_LAUNCH_BOUNDS __launch_bounds__(128, PREFIX_CKD_MIN_BLOCKS)
#else
#define PREFIX_CKD_LAUNCH_BOUNDS
#endif

// One block per 11-word prefix; one thread per x in [0, 127].
// Block dim is fixed at 128. Shared memory holds one prefix string.
__global__ void generate_validate_build(
    const uint16_t* prefix_indices,
    const uint32_t* word_offsets,
    const uint16_t* word_lengths,
    const Byte* word_bytes,
    uint32_t stride,
    Byte* candidate_blob,
    uint16_t* candidate_lengths,
    uint16_t* last_word_indices,
    uint32_t* invalid_count) {

    extern __shared__ Byte s_prefix[];
    __shared__ Byte s_entropy[16];
    __shared__ uint32_t s_prefix_len;
    __shared__ uint32_t s_bad;

    const uint32_t p = blockIdx.x;
    const uint32_t x = threadIdx.x;

    if (x == 0) {
        uint32_t len = 0;
        uint32_t bad = 0;
        uint32_t bitpos = 0;
        for (int i = 0; i < 16; ++i) s_entropy[i] = 0;
        const uint32_t base = p * 11;
        for (uint32_t j = 0; j < 11; ++j) {
            const uint32_t idx = prefix_indices[base + j];
            if (idx >= 2048) { bad = 1; break; }
            const uint32_t off = word_offsets[idx];
            const uint32_t wlen = word_lengths[idx];
            for (uint32_t k = 0; k < wlen; ++k) s_prefix[len + k] = word_bytes[off + k];
            len += wlen;
            if (j < 10) s_prefix[len++] = ' ';
            for (int b = 10; b >= 0; --b) {
                if ((idx >> b) & 1u) {
                    s_entropy[bitpos >> 3] |= static_cast<Byte>(1u << (7 - (bitpos & 7)));
                }
                ++bitpos;
            }
        }
        s_prefix_len = len;
        s_bad = bad;
    }
    __syncthreads();

    const uint32_t id = p * 128 + x;
    if (s_bad != 0) {
        candidate_lengths[id] = 0;
        if (x == 0) atomicAdd(invalid_count, 128u);
        return;
    }

    // entropy128 = prefix121 || x(7 bit), big-endian words.
    uint32_t entropy_words[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        entropy_words[i] = (uint32_t(s_entropy[4 * i]) << 24) |
                           (uint32_t(s_entropy[4 * i + 1]) << 16) |
                           (uint32_t(s_entropy[4 * i + 2]) << 8) |
                           uint32_t(s_entropy[4 * i + 3]);
    }
    entropy_words[3] |= x; // x occupies the low 7 bits of the last entropy word

    const uint8_t cs_generated = gpu_sha256::checksum_high_nibble(entropy_words);
    const uint16_t last_idx = static_cast<uint16_t>((x << 4) | cs_generated);
    last_word_indices[id] = last_idx;

    // Complete 12-word BIP39 checksum verification from the 132-bit word
    // sequence: prefix121 || last_idx(11). Its top 128 bits (entropy) must
    // be the entropy we hashed, and its low 4 bits must be the checksum.
    const uint32_t prefix_word3 = entropy_words[3] & ~0x7Fu;
    const uint32_t reconstructed_word3 = prefix_word3 | uint32_t(last_idx >> 4);
    const bool valid = (last_idx < 2048u) &&
                       (reconstructed_word3 == entropy_words[3]) &&
                       ((last_idx & 0x0Fu) == cs_generated);

    if (!valid) {
        candidate_lengths[id] = 0;
        atomicAdd(invalid_count, 1u);
        return;
    }

    const uint32_t off = word_offsets[last_idx];
    const uint32_t wlen = word_lengths[last_idx];
    const uint32_t plen = s_prefix_len;
    const uint32_t total = plen + 1u + wlen;
    if (total > stride || total > 65535u) {
        candidate_lengths[id] = 0;
        atomicAdd(invalid_count, 1u);
        return;
    }

    Byte* dst = candidate_blob + static_cast<uint64_t>(id) * stride;
    for (uint32_t i = 0; i < plen; ++i) dst[i] = s_prefix[i];
    dst[plen] = ' ';
    for (uint32_t i = 0; i < wlen; ++i) dst[plen + 1u + i] = word_bytes[off + i];
    candidate_lengths[id] = static_cast<uint16_t>(total);
}

// PBKDF2-HMAC-SHA512 + BIP32 root for generated candidate strings.
// The single generic kdf::derive() path handles HMAC key lengths both
// <= 128 and > 128 bytes according to the SHA-512 HMAC specification.
__global__ PREFIX_MASTERS_LAUNCH_BOUNDS void masters_packed(
    const Byte* candidate_blob,
    const uint16_t* candidate_lengths,
    uint32_t stride,
    const Byte* salt,
    uint32_t salt_len,
    Byte* master_out,
    uint32_t count) {

    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t len = candidate_lengths[i];
    if (len == 0) return;
    Byte seed[64];
    const Byte* key = candidate_blob + static_cast<uint64_t>(i) * stride;
    kdf::derive(key, len, salt, salt_len, seed);
    gpu_bip32::root(seed, master_out + static_cast<uint64_t>(i) * 64ULL);
}

// Derive one compressed public key per candidate on the shared path, then
// compare it against target_count packed compressed public keys. Write a
// deterministic 1-byte hit flag per candidate; for hits, also write the index
// of the first matching target. No atomic and no capacity limit; the host
// scans the flags in input order and copies only matching mnemonic records.
__global__ PREFIX_CKD_LAUNCH_BOUNDS void match_hits(
    const Byte* master,
    const uint16_t* candidate_lengths,
    const uint32_t* path,
    unsigned depth,
    const Byte* targets33,
    uint32_t target_count,
    uint32_t count,
    Byte* hit_flags,
    uint32_t* matched_targets) {

    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Byte flag = 0;
    uint32_t matched = 0xFFFFFFFFu;
    if (candidate_lengths[i] != 0) {
        Byte actual[33];
        if (gpu_bip32::from_root(master + static_cast<uint64_t>(i) * 64ULL,
                                 path, depth, true, actual)) {
            if (target_count == 1) {
                // Preserve the original single-target comparison exactly.
                uint32_t diff = 0;
                for (int j = 0; j < 33; ++j) {
                    diff |= uint32_t(actual[j] ^ targets33[j]);
                }
                if (diff == 0) {
                    flag = 1;
                    matched = 0;
                }
            } else {
                for (uint32_t t = 0; t < target_count; ++t) {
                    const Byte* target =
                        targets33 + static_cast<uint64_t>(t) * 33ULL;
                    uint32_t diff = 0;
                    for (int j = 0; j < 33; ++j) {
                        diff |= uint32_t(actual[j] ^ target[j]);
                    }
                    if (diff == 0) {
                        flag = 1;
                        matched = t;
                        break;
                    }
                }
            }
        }
    }
    hit_flags[i] = flag;
    // Keep the common no-match path free of an extra global store.
    if (flag != 0) matched_targets[i] = matched;
}

#endif // __CUDACC__

} // namespace gpu_prefix
