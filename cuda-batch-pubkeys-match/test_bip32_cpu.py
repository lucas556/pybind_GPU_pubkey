"""Run the GPU arithmetic as ordinary C++ and compare with independent references."""
import hashlib
import hmac
import random
from pathlib import Path
import subprocess
import tempfile
import unicodedata
import os
import shlex

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from mnemonic import Mnemonic

WORDS = "abandon " * 11 + "about"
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

SOURCE = r'''
#define __device__
#define __constant__
#define __forceinline__ inline
#include "bip32.cuh"
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
using B=unsigned char;
std::vector<B> decode(const std::string& s) {
    std::vector<B> out;
    for(size_t i=0;i<s.size();i+=2) out.push_back(static_cast<B>(std::stoul(s.substr(i,2),nullptr,16)));
    return out;
}
void print(bool ok,const B* out,unsigned n) {
    if (!ok) std::puts("invalid");
    else { for(unsigned i=0;i<n;++i) std::printf("%02x",unsigned(out[i])); std::puts(""); }
}
int main() {
    std::string mode,a,b;
    while(std::cin>>mode>>a>>b) {
        auto data=decode(a);
        B out[65];
        if(mode=="tweak") {
            auto tweak=decode(b);
            print(gpu_bip32::add_tweak(data.data(),tweak.data()),data.data(),32);
        } else if(mode=="ecc") {
            bool compressed=b=="1";
            print(gpu_ecc::pubkey(data.data(),compressed,out),out,compressed?33:65);
        } else {
            auto salt=decode(b);
            unsigned depth; bool compressed;
            std::cin>>compressed>>depth;
            std::vector<uint32_t> path(depth);
            for(auto& i:path) std::cin>>i;
            B seed[64], master[64];
            kdf::derive(data.data(),data.size(),salt.data(),salt.size(),seed);
            gpu_bip32::root(seed,master);
            print(gpu_bip32::from_root(master,path.data(),depth,compressed,out),out,compressed?33:65);
        }
    }
}
'''


def main():
    rng = random.Random(42)
    requests, expected = [], []
    for k in [1, 2, ORDER-1] + [rng.randrange(1, ORDER) for _ in range(64)]:
        pub = ec.derive_private_key(k, ec.SECP256K1()).public_key()
        for flag, form in enumerate((PublicFormat.UncompressedPoint, PublicFormat.CompressedPoint)):
            requests.append(f'ecc {k:064x} {flag}')
            expected.append(pub.public_bytes(Encoding.X962, form).hex())
    for k, t in [(1, 0), (1, ORDER-1), (1, ORDER), (ORDER-1, ORDER-1), (1, ORDER-2)] + [
            (rng.randrange(1, ORDER), rng.randrange(0, ORDER)) for _ in range(128)]:
        v = (k+t) % ORDER
        requests.append(f'tweak {k:064x} {t:064x}')
        expected.append(f'{v:064x}' if t < ORDER and v else 'invalid')
    other = Mnemonic('english').to_mnemonic(bytes(range(32)))
    for words, p in ((WORDS, 'TREZOR'), (other, 'a'*116)):
        salt = b'mnemonic' + p.encode() + b'\0\0\0\x01'
        for path in ('m', "m/0/1'", "m/0/1'/2", "m/44'/0'/0'/0/0", "m/2147483647'/2147483647"):
            parts = path.split('/')[1:]
            indices = [str(int(i.rstrip("'")) + ((1 << 31) if i.endswith("'") else 0)) for i in parts]
            for flag in (0, 1):
                requests.append(f'chain {words.encode().hex()} {salt.hex()} {flag} {len(parts)} ' + ' '.join(indices))
                expected.append(reference(words,p,path,bool(flag)).hex())
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d)/'driver.cpp', Path(d)/'driver'
        src.write_text(SOURCE)
        subprocess.run([*shlex.split(os.environ.get('CXX','c++')), '-O2','-std=c++17',
                        '-fsanitize=undefined','-fno-sanitize-recover=all','-I',str(Path(__file__).resolve().parent),
                        str(src),'-o',str(exe)],check=True)
        got = subprocess.run([str(exe)],input='\n'.join(requests)+'\n',text=True,stdout=subprocess.PIPE,check=True).stdout.splitlines()
    assert len(got)==len(expected)
    for i,(actual,want) in enumerate(zip(got,expected)):
        assert actual==want, f'arithmetic mismatch at case {i}'
    print(f'{len(expected)} ECC, scalar and derivation cases passed (CPU arithmetic, UBSan)')


if __name__ == '__main__':
    main()
