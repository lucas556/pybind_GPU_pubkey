"""End-to-end tests for the external-wordlist 11-word-prefix GPU filter."""
import hashlib
import hmac
import os
import tempfile
import unicodedata
import unittest

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from mnemonic import Mnemonic

from prefix_pubkeys import (
    PrefixMatcher, Wordlist, match_prefix_file, match_prefixes,
)

ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def reference(words, passphrase, path, compressed=True):
    def normalize(s):
        return unicodedata.normalize("NFKD", s).encode("utf-8")

    def pub(k, form):
        return ec.derive_private_key(k, ec.SECP256K1()).public_key().public_bytes(
            Encoding.X962, form
        )

    seed = hashlib.pbkdf2_hmac(
        "sha512", normalize(words), b"mnemonic" + normalize(passphrase), 2048
    )
    digest = hmac.digest(b"Bitcoin seed", seed, "sha512")
    scalar = int.from_bytes(digest[:32], "big")
    for part in path.split("/")[1:]:
        hardened = part.endswith("'")
        index = int(part.rstrip("'")) | (0x80000000 if hardened else 0)
        data = (
            b"\0" + scalar.to_bytes(32, "big")
            if hardened
            else pub(scalar, PublicFormat.CompressedPoint)
        )
        digest = hmac.digest(digest[32:], data + index.to_bytes(4, "big"), "sha512")
        tweak = int.from_bytes(digest[:32], "big")
        scalar = (scalar + tweak) % ORDER
        if tweak >= ORDER or not scalar:
            return None
    return pub(
        scalar,
        PublicFormat.CompressedPoint if compressed else PublicFormat.UncompressedPoint,
    )


def candidates_for_indices(indices, wordlist):
    acc = 0
    for idx in indices:
        acc = (acc << 11) | idx
    prefix = " ".join(wordlist.words[idx] for idx in indices)
    out = []
    for x in range(128):
        entropy = ((acc << 7) | x).to_bytes(16, "big")
        checksum = hashlib.sha256(entropy).digest()[0] >> 4
        last = (x << 4) | checksum
        out.append((x, last, prefix + " " + wordlist.words[last]))
    return out


class PrefixFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.english_words = Mnemonic("english").wordlist
        cls.wl = Wordlist.from_words(cls.english_words)

    def test_wordlist_validation_and_file(self):
        self.assertEqual(len(self.wl), 2048)
        self.assertEqual(self.wl.max_word_bytes, 8)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "wordlist.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(self.english_words) + "\n")
            wl2 = Wordlist.from_file(path)
            self.assertEqual(wl2.words, self.wl.words)
            self.assertEqual(wl2.max_word_bytes, 8)

        for bad in (
            self.english_words[:-1],
            self.english_words + ["extra"],
            self.english_words[:-1] + [self.english_words[0]],
            self.english_words[:-1] + [""],
            self.english_words[:-1] + ["two words"],
            self.english_words[:-1] + ["x" * 129],
        ):
            with self.assertRaises(ValueError):
                Wordlist(bad)
        with self.assertRaises(TypeError):
            Wordlist("not a list")
        with self.assertRaises(TypeError):
            Wordlist(self.english_words[:-1] + [123])

    def test_standard_prefix_generation_and_match(self):
        prefix_words = ["abandon"] * 11
        prefix = " ".join(prefix_words)
        matcher = PrefixMatcher(self.wl)
        path = "m/44'/0'/0'/0/0"
        candidates = candidates_for_indices([0] * 11, self.wl)
        for x in (0, 1, 17, 64, 127):
            _, last, mnemonic = candidates[x]
            for compressed in (False, True):
                target = reference(mnemonic, "TREZOR", path, compressed)
                hits = matcher.match_batch(
                    [prefix], target, path=path, passphrase="TREZOR"
                )
                self.assertEqual(len(hits), 1, (x, compressed))
                hit = hits[0]
                self.assertEqual(hit.prefix_index, 0)
                self.assertEqual(hit.x, x)
                self.assertEqual(hit.last_word_index, last)
                self.assertEqual(hit.mnemonic, mnemonic)
                self.assertEqual(matcher.last_stats["invalid_checksum"], 0)
                self.assertEqual(matcher.last_stats["candidate_count"], 128)

        # Standard vector: abandon*11 + about, root path, empty passphrase.
        known = "abandon " * 11 + "about"
        target = reference(known, "", "m", False)
        hits = matcher.match_batch(["abandon " * 11], target.hex(), path="m")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].mnemonic, known)
        self.assertEqual(hits[0].last_word_index, self.wl.index("about"))
        self.assertEqual(matcher.last_stats["invalid_checksum"], 0)

    def test_duplicate_words_and_last_word_equal_prefix_allowed(self):
        found = None
        for shift in range(20):
            indices = [(shift + j) % 2048 for j in range(11)]
            cands = candidates_for_indices(indices, self.wl)
            in_prefix = set(indices)
            for x, last, mnemonic in cands:
                if last in in_prefix:
                    found = (indices, x, last, mnemonic)
                    break
            if found:
                break
        self.assertIsNotNone(found, "test setup failed to find duplicate last word")
        indices, x, last, mnemonic = found
        prefix_words = [self.wl.words[i] for i in indices]
        self.assertIn(last, indices)  # last word duplicates a prefix word
        matcher = PrefixMatcher(self.wl)
        path = "m/0'/1/2'"
        target = reference(mnemonic, "", path, True)
        hits = matcher.match_batch(
            [" ".join(prefix_words)], target.hex(), path=path
        )
        self.assertEqual([(h.x, h.last_word_index, h.mnemonic) for h in hits],
                         [(x, last, mnemonic)])
        self.assertEqual(matcher.last_stats["invalid_checksum"], 0)

    def test_external_unicode_wordlist_and_nfkd(self):
        raw = [f"café{i:04d}" for i in range(2048)]
        wl = Wordlist.from_words(raw)
        self.assertEqual(wl.words[0], unicodedata.normalize("NFKD", "café0000"))
        indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        cands = candidates_for_indices(indices, wl)
        x, last, mnemonic = cands[33]
        prefix = " ".join(wl.words[i] for i in indices)
        # Pass an unnormalized spelling of the prefix and passphrase.
        raw_prefix = " ".join(raw[i] for i in indices)
        path = "m/44'/195'/0'/0/0"
        target = reference(mnemonic, "café", path, True)
        matcher = PrefixMatcher(wl)
        hits = matcher.match_batch(
            [raw_prefix], target.hex(), path=path, passphrase="café"
        )
        self.assertEqual([(h.x, h.last_word_index, h.mnemonic) for h in hits],
                         [(x, last, mnemonic)])
        self.assertEqual(matcher.last_stats["invalid_checksum"], 0)

    def test_file_streaming_output_and_no_checkpoint(self):
        indices_known = [0] * 11
        cands = candidates_for_indices(indices_known, self.wl)
        x, last, mnemonic = cands[12]
        target = reference(mnemonic, "TREZOR", "m/0/1", True)
        known_prefix = " ".join(self.wl.words[i] for i in indices_known)
        other_prefix = " ".join(self.wl.words[i] for i in range(1, 12))
        lines = [other_prefix, other_prefix, known_prefix, other_prefix]
        with tempfile.TemporaryDirectory() as td:
            prefix_path = os.path.join(td, "prefixes.txt")
            out_path = os.path.join(td, "out.tsv")
            with open(prefix_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n\n")
            hits = match_prefix_file(
                prefix_path, target.hex(), wordlist=self.wl,
                output_path=out_path, chunk_prefixes=2,
                path="m/0/1", passphrase="TREZOR",
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].prefix_index, 2)
            self.assertEqual(hits[0].line_number, 3)
            self.assertEqual(hits[0].mnemonic, mnemonic)
            self.assertEqual(hits[0].last_word_index, last)
            self.assertEqual(hits[0].target_index, 0)
            with open(out_path, encoding="utf-8") as f:
                text = f.read().strip()
            self.assertEqual(text, f"3\t2\t0\t{x}\t{last}\t{mnemonic}")
            self.assertEqual(sorted(os.listdir(td)),
                             ["out.tsv", "prefixes.txt"])

    def test_all_hits_and_result_order(self):
        prefix = "abandon " * 11
        candidates = candidates_for_indices([0] * 11, self.wl)
        _, last, mnemonic = candidates[5]
        target = reference(mnemonic, "", "m/0", True).hex()

        matcher = PrefixMatcher(self.wl)
        hits = matcher.match_batch([prefix, "ability " * 11, prefix], target, path="m/0")
        self.assertEqual([h.prefix_index for h in hits], [0, 2])
        self.assertEqual([h.mnemonic for h in hits], [mnemonic, mnemonic])
        self.assertEqual(matcher.last_stats["match_count"], 2)
        self.assertEqual(matcher.last_stats["invalid_checksum"], 0)
        self.assertEqual(matcher.last_stats["candidate_count"], 3 * 128)

    def test_multiple_targets_same_path(self):
        prefix = "abandon " * 11
        candidates = candidates_for_indices([0] * 11, self.wl)
        path = "m/0/1"
        first_x, first_last, first_mnemonic = candidates[3]
        second_x, second_last, second_mnemonic = candidates[77]
        # Use a key from a different prefix so it is genuinely unrelated to
        # every candidate in this prefix list.
        other_candidates = candidates_for_indices([1] * 11, self.wl)
        unused_x, _, unused_mnemonic = other_candidates[19]

        first_target = reference(first_mnemonic, "", path, False)
        second_target = reference(second_mnemonic, "", path, True)
        unused_target = reference(unused_mnemonic, "", path, True)
        self.assertEqual(len({first_x, second_x}), 2)
        self.assertEqual(len({first_target, second_target, unused_target}), 3)

        # Mix bytes, hex and prefixed hex inputs. The unrelated target is first
        # so a wrong implementation cannot pass by always returning index zero.
        targets = [
            unused_target,
            second_target.hex(),
            "Recovered Public Key (hex): " + first_target.hex(),
        ]
        matcher = PrefixMatcher(self.wl)
        hits = matcher.match_batch([prefix], targets, path=path)
        self.assertEqual(
            [(h.prefix_index, h.x, h.last_word_index, h.target_index, h.mnemonic)
             for h in hits],
            [
                (0, first_x, first_last, 2, first_mnemonic),
                (0, second_x, second_last, 1, second_mnemonic),
            ],
        )
        self.assertEqual(matcher.last_stats["target_count"], 3)
        self.assertEqual(matcher.last_stats["match_count"], 2)
        self.assertEqual(matcher.last_stats["candidate_count"], 128)
        self.assertEqual(matcher.last_stats["invalid_checksum"], 0)

        # A traditional scalar target remains valid and reports index zero.
        single_hits = matcher.match_batch([prefix], first_target, path=path)
        self.assertEqual(
            [(h.x, h.target_index, h.mnemonic) for h in single_hits],
            [(first_x, 0, first_mnemonic)],
        )
        self.assertEqual(matcher.last_stats["target_count"], 1)

        with self.assertRaises(ValueError):
            matcher.match_batch([prefix], [], path=path)
        with self.assertRaises(ValueError):
            matcher.match_batch(
                [prefix], [first_target, b"\x04" + b"\x00" * 64], path=path
            )

    def test_convenience_chunking_and_errors(self):
        prefix = "abandon " * 11
        candidates = candidates_for_indices([0] * 11, self.wl)
        _, last, mnemonic = candidates[7]
        target = reference(mnemonic, "", "m/0", False).hex()
        matcher2 = PrefixMatcher(self.wl, master_threads=64, ckd_threads=128, max_prefixes=2)
        hits = match_prefixes(
            ["ability " * 11, "able " * 11, prefix],
            "Recovered Public Key (hex): " + target,
            matcher=matcher2, path="m/0",
        )
        self.assertEqual(matcher2.last_stats["prefix_count"], 1)
        self.assertEqual([(h.prefix_index, h.x, h.last_word_index, h.mnemonic) for h in hits],
                         [(2, 7, last, mnemonic)])
        hits_wl = match_prefixes([prefix], target, wordlist=self.wl, path="m/0")
        self.assertEqual([(h.prefix_index, h.x, h.last_word_index, h.mnemonic) for h in hits_wl],
                         [(0, 7, last, mnemonic)])

        matcher = PrefixMatcher(self.wl, max_prefixes=2)
        with self.assertRaises(ValueError):
            matcher.match_batch([prefix] * 3, target, path="m/0")
        with self.assertRaises(ValueError):
            matcher.match_batch(["abandon " * 10], target, path="m/0")
        with self.assertRaises(ValueError):
            matcher.match_batch(["notaword " + "abandon " * 10], target, path="m/0")
        with self.assertRaises(ValueError):
            matcher.match_batch([prefix], "04" + "00" * 64, path="m/0")
        with self.assertRaises(ValueError):
            matcher.match_batch([prefix], target, path="m/2147483648")
        with self.assertRaises(ValueError):
            matcher.match_batch([prefix], target, path="m" + "/0" * 256)
        with self.assertRaises(TypeError):
            matcher.match_batch(prefix, target, path="m/0")
        with self.assertRaises(ValueError):
            PrefixMatcher(self.wl, master_threads=31)
        with self.assertRaises(ValueError):
            PrefixMatcher(self.wl, ckd_threads=133)
        with self.assertRaises(TypeError):
            PrefixMatcher(self.wl, master_threads=True)
        with self.assertRaises(ValueError):
            PrefixMatcher(self.wl, max_prefixes=0)
        with self.assertRaises(ValueError):
            match_prefixes([prefix], target, wordlist=self.wl, matcher=matcher2, path="m/0")
        self.assertEqual(matcher.match_batch([], target, path="m/0"), [])
        # File parsing reports the physical line on error.
        with tempfile.TemporaryDirectory() as td:
            bad_path = os.path.join(td, "bad.txt")
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write("abandon " * 11 + "\n\n" + "abandon " * 10 + "\n")
            with self.assertRaisesRegex(ValueError, r"line 3"):
                match_prefix_file(bad_path, target, wordlist=self.wl, path="m/0")


if __name__ == "__main__":
    unittest.main()
