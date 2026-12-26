"""Full-GPU 11-word-prefix BIP39 filter.

Input is an external 2048-word ordered wordlist plus 11-word prefixes. The GPU
computes the 12th word, verifies the complete 12-word BIP39 checksum, derives
the BIP32 path public key once, compares it with one or more targets on that
path, and returns matching complete 12-word mnemonics.

No unique-word rule, checkpoint or completion file is used.
"""
from dataclasses import dataclass
import re
from typing import Optional
import unicodedata
from pathlib import Path

from _cuda_prefix import PrefixMatcher as _NativePrefixMatcher

_MAX_WORD_BYTES = 128
_THREAD_OPTIONS = (32, 64, 96, 128)
_SECP256K1_P = (1 << 256) - (1 << 32) - 977
_PATH_RE = re.compile(r"m(?:/[0-9]{1,10}'?)*")


@dataclass(frozen=True)
class Match:
    prefix_index: int
    x: int
    last_word_index: int
    mnemonic: str
    line_number: Optional[int] = None
    target_index: Optional[int] = None


def _normalize_text(text):
    return text if text.isascii() else unicodedata.normalize("NFKD", text)


def _validate_threads(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value not in _THREAD_OPTIONS:
        raise ValueError(f"{name} must be one of {_THREAD_OPTIONS}")


def _parse_path(path):
    if not isinstance(path, str) or not _PATH_RE.fullmatch(path):
        raise ValueError("expected a path such as m/44'/0'/0'/0/0")
    indices = []
    for part in path.split("/")[1:]:
        hardened = part.endswith("'")
        index = int(part[:-1] if hardened else part)
        if index >= (1 << 31):
            raise ValueError("path index must be < 2^31 before hardening")
        indices.append(index | ((1 << 31) if hardened else 0))
    return indices


def _decode_target(target):
    """Return a 33-byte compressed SEC1 target from hex/bytes input."""
    if isinstance(target, (bytes, bytearray, memoryview)):
        key = bytes(target)
    elif isinstance(target, str):
        text = target.strip()
        label = "Recovered Public Key (hex):"
        if text.startswith(label):
            text = text[len(label):].strip()
        try:
            key = bytes.fromhex(text)
        except ValueError:
            raise ValueError("public key must be valid hex") from None
    else:
        raise TypeError("target must be a hex string or bytes")

    if len(key) == 33 and key[0] in (2, 3):
        return key
    if len(key) == 65 and key[0] == 4:
        x = int.from_bytes(key[1:33], "big")
        y = int.from_bytes(key[33:], "big")
        if (x >= _SECP256K1_P or y >= _SECP256K1_P or
                (y * y - x * x * x - 7) % _SECP256K1_P != 0):
            raise ValueError("invalid uncompressed secp256k1 public key")
        return bytes((2 | (y & 1),)) + key[1:33]
    raise ValueError(
        "expected a compressed (33-byte 02/03) or uncompressed (65-byte 04) SEC1 public key"
    )


def _decode_targets(targets):
    """Normalize one target or an iterable of targets to compressed bytes."""
    if isinstance(targets, (str, bytes, bytearray, memoryview)):
        targets = [targets]
    else:
        try:
            targets = list(targets)
        except TypeError:
            raise TypeError(
                "target must be a public key or an iterable of public keys"
            ) from None
    if not targets:
        raise ValueError("at least one target public key is required")
    return [_decode_target(target) for target in targets]


class Wordlist:
    """External ordered 2048-word BIP39 wordlist, normalized with NFKD."""

    __slots__ = ("words", "max_word_bytes", "_index")

    def __init__(self, words):
        if isinstance(words, (str, bytes, bytearray)):
            raise TypeError("words must be an iterable of 2048 strings")
        raw = list(words)
        if len(raw) != 2048:
            raise ValueError("wordlist must contain exactly 2048 words")
        normalized = []
        max_bytes = 0
        index = {}
        for i, word in enumerate(raw):
            if not isinstance(word, str):
                raise TypeError(f"wordlist entry {i} must be str")
            word = _normalize_text(word)
            if not word:
                raise ValueError(f"wordlist entry {i} is empty")
            if any(ch.isspace() for ch in word):
                raise ValueError(f"wordlist entry {i} contains whitespace")
            nbytes = len(word.encode("utf-8"))
            if nbytes > _MAX_WORD_BYTES:
                raise ValueError(f"wordlist entry {i} exceeds {_MAX_WORD_BYTES} UTF-8 bytes")
            if word in index:
                raise ValueError(f"wordlist contains duplicate word: {word!r}")
            index[word] = i
            normalized.append(word)
            max_bytes = max(max_bytes, nbytes)
        self.words = tuple(normalized)
        self.max_word_bytes = max_bytes
        self._index = index

    @classmethod
    def from_file(cls, path):
        text = Path(path).read_text(encoding="utf-8")
        return cls(text.splitlines())

    @classmethod
    def from_words(cls, words):
        return cls(words)

    def __len__(self):
        return len(self.words)

    def __iter__(self):
        return iter(self.words)

    def index(self, word):
        return self._index[word]


def _prefix_words(item):
    if isinstance(item, str):
        return _normalize_text(item).split()
    if isinstance(item, (bytes, bytearray)):
        raise TypeError("prefix must be str or a sequence of word strings")
    try:
        seq = list(item)
    except TypeError:
        raise TypeError("prefix must be str or a sequence of word strings") from None
    words = []
    for word in seq:
        if not isinstance(word, str):
            raise TypeError("prefix words must be str")
        words.append(_normalize_text(word))
    return words


def _prefix_to_indices(item, word_index, label):
    words = _prefix_words(item)
    if len(words) != 11:
        raise ValueError(f"{label}: expected 11 words, got {len(words)}")
    flat = []
    for word in words:
        idx = word_index.get(word)
        if idx is None:
            raise ValueError(f"{label}: word not in wordlist: {word!r}")
        flat.append(idx)
    return flat


class PrefixMatcher:
    """Reusable GPU matcher for 11-word prefixes with an external wordlist.

    Reuse one object across batches to avoid repeated ~100ms workspace
    allocation and wordlist upload. `master_threads` / `ckd_threads` accept
    32, 64, 96 or 128. `max_prefixes` caps one native batch (128 candidates
    per prefix; default 2048 = 262144 candidates).
    """

    def __init__(self, wordlist, *, master_threads=128, ckd_threads=128,
                 max_prefixes=2048):
        if not isinstance(wordlist, Wordlist):
            raise TypeError("wordlist must be a Wordlist")
        _validate_threads(master_threads, "master_threads")
        _validate_threads(ckd_threads, "ckd_threads")
        if isinstance(max_prefixes, bool) or not isinstance(max_prefixes, int):
            raise TypeError("max_prefixes must be an integer")
        if max_prefixes <= 0 or max_prefixes > 0xFFFFFFFF // 128:
            raise ValueError("max_prefixes must be positive and fit uint32 candidates")
        self.wordlist = wordlist
        self.master_threads = master_threads
        self.ckd_threads = ckd_threads
        self.max_prefixes = max_prefixes
        self._native = _NativePrefixMatcher(
            list(wordlist.words), master_threads, ckd_threads, max_prefixes
        )
        self.last_stats = {}

    def _decode_params(self, targets, path, passphrase):
        target33s = _decode_targets(targets)
        path_indices = _parse_path(path)
        if not isinstance(passphrase, str):
            raise TypeError("passphrase must be str")
        return target33s, path_indices, _normalize_text(passphrase)

    def _run_indices(self, flat_indices, target33s, path_indices, passphrase_norm,
                     *, prefix_offset=0, line_numbers=None):
        raw = self._native.match_batch(
            flat_indices, target33s, path_indices, passphrase_norm
        )
        prefix_count = len(flat_indices) // 11
        hits = []
        for item in raw["hits"]:
            cid = int(item["candidate_id"])
            target_index = int(item["target_index"])
            if not 0 <= target_index < len(target33s):
                raise RuntimeError("native matcher returned an invalid target index")
            local_prefix = cid >> 7
            line = line_numbers[local_prefix] if line_numbers is not None else None
            hits.append(Match(
                prefix_index=prefix_offset + local_prefix,
                x=cid & 127,
                last_word_index=int(item["last_word_index"]),
                mnemonic=item["mnemonic"],
                line_number=line,
                target_index=target_index,
            ))
        self.last_stats = {
            "prefix_count": prefix_count,
            "candidate_count": prefix_count * 128,
            "target_count": len(target33s),
            "invalid_checksum": int(raw["invalid_checksum"]),
            "match_count": int(raw["match_count"]),
        }
        return hits

    def match_batch(self, prefixes, target, *, path="m/44'/0'/0'/0/0", passphrase=""):
        """Match prefixes against one target or an iterable of targets.

        All targets use the same path and passphrase. Each candidate's public
        key is derived once. `Match.target_index` is the first matching index
        in the supplied target order.
        """
        if isinstance(prefixes, (str, bytes, bytearray)):
            raise TypeError("prefixes must be an iterable of 11-word prefixes")
        target33s, path_indices, passphrase_norm = self._decode_params(
            target, path, passphrase
        )
        flat = []
        count = 0
        for item in prefixes:
            if count >= self.max_prefixes:
                raise ValueError(f"prefix batch exceeds max_prefixes={self.max_prefixes}")
            flat.extend(_prefix_to_indices(item, self.wordlist._index, f"prefix {count}"))
            count += 1
        return self._run_indices(flat, target33s, path_indices, passphrase_norm)


def match_prefixes(prefixes, target, *, wordlist=None, matcher=None,
                   path="m/44'/0'/0'/0/0", passphrase="",
                   master_threads=128, ckd_threads=128, max_prefixes=2048):
    """Convenience API; chunks arbitrary prefix iterables by max_prefixes.

    Pass `matcher` to reuse an existing PrefixMatcher (recommended for repeated
    calls); otherwise a new matcher is created from `wordlist`.
    """
    if isinstance(prefixes, (str, bytes, bytearray)):
        raise TypeError("prefixes must be an iterable of 11-word prefixes")
    if matcher is not None:
        if wordlist is not None:
            raise ValueError("pass either wordlist or matcher, not both")
        if not isinstance(matcher, PrefixMatcher):
            raise TypeError("matcher must be a PrefixMatcher")
    else:
        if wordlist is None:
            raise TypeError("wordlist or matcher is required")
        matcher = PrefixMatcher(
            wordlist, master_threads=master_threads, ckd_threads=ckd_threads,
            max_prefixes=max_prefixes,
        )
    target33s, path_indices, passphrase_norm = matcher._decode_params(
        target, path, passphrase
    )
    results = []
    chunk = []
    base = 0

    def flush():
        nonlocal base
        if not chunk:
            return
        flat = []
        for j, item in enumerate(chunk):
            flat.extend(_prefix_to_indices(
                item, matcher.wordlist._index, f"prefix {base + j}"
            ))
        results.extend(matcher._run_indices(
            flat, target33s, path_indices, passphrase_norm, prefix_offset=base
        ))
        base += len(chunk)
        chunk.clear()

    for item in prefixes:
        chunk.append(item)
        if len(chunk) == matcher.max_prefixes:
            flush()
    flush()
    return results


def match_prefix_file(prefix_path, target, *, wordlist, output_path=None,
                      chunk_prefixes=2048, path="m/44'/0'/0'/0/0", passphrase="",
                      master_threads=128, ckd_threads=128):
    """Stream an 11-word prefix file in chunks; no checkpoint/state is saved.

    Each non-blank line is one prefix. `prefix_index` is the zero-based
    non-blank prefix ordinal; `Match.line_number` and TSV output use the
    one-based physical file line number. If `output_path` is given, matches are
    appended as:
        line_number, prefix_index, target_index, x, last_word_index, mnemonic
    (tab-separated). Blank lines are skipped and errors include the physical
    line number. No deduplication or checkpoint is performed.
    """
    if isinstance(chunk_prefixes, bool) or not isinstance(chunk_prefixes, int):
        raise TypeError("chunk_prefixes must be an integer")
    if chunk_prefixes <= 0:
        raise ValueError("chunk_prefixes must be a positive integer")
    matcher = PrefixMatcher(
        wordlist, master_threads=master_threads, ckd_threads=ckd_threads,
        max_prefixes=chunk_prefixes,
    )
    target33s, path_indices, passphrase_norm = matcher._decode_params(
        target, path, passphrase
    )
    results = []
    chunk_flat = []
    chunk_lines = []
    base = 0
    out = None

    def flush_chunk():
        nonlocal base
        local = matcher._run_indices(
            chunk_flat, target33s, path_indices, passphrase_norm,
            prefix_offset=base, line_numbers=chunk_lines,
        )
        results.extend(local)
        if out is not None:
            for hit in local:
                out.write(
                    f"{hit.line_number}\t{hit.prefix_index}\t{hit.target_index}\t"
                    f"{hit.x}\t{hit.last_word_index}\t{hit.mnemonic}\n"
                )
            if local:
                out.flush()
        base += len(chunk_lines)
        chunk_flat.clear()
        chunk_lines.clear()

    try:
        if output_path is not None:
            out = open(output_path, "a", encoding="utf-8")
        with open(prefix_path, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                chunk_flat.extend(_prefix_to_indices(
                    line, wordlist._index, f"line {line_no}"
                ))
                chunk_lines.append(line_no)
                if len(chunk_lines) == chunk_prefixes:
                    flush_chunk()
            if chunk_flat:
                flush_chunk()
    finally:
        if out is not None:
            out.close()
    return results


__all__ = [
    "Wordlist", "PrefixMatcher", "Match", "match_prefixes", "match_prefix_file",
]
