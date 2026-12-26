"""Compile the same arithmetic as plain C++ and compare against hashlib; no GPU needed."""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from mnemonic import Mnemonic

SOURCE = '''
#define __device__
#define __constant__
#define __forceinline__ inline
#include "pbkdf2.cuh"
#include <iostream>
#include <vector>
#include <string>
std::vector<unsigned char> hex(const std::string& s) {
    std::vector<unsigned char> out;
    for (size_t i=0;i<s.size();i+=2)
        out.push_back(static_cast<unsigned char>(std::stoul(s.substr(i,2),nullptr,16)));
    return out;
}
int main() {
    std::string a,b;
    while (std::cin>>a>>b) {
        auto key=hex(a), salt=hex(b);
        unsigned char result[64];
        kdf::derive(key.data(),key.size(),salt.data(),salt.size(),result);
        for (auto c:result) std::printf("%02x",unsigned(c));
        std::puts("");
    }
}
'''


def main():
    root = Path(__file__).resolve().parent
    words = ('abandon ' * 11 + 'about').encode()
    long_words = Mnemonic('english').to_mnemonic(bytes(range(32))).encode()
    assert len(long_words) > 128
    cases = [(words, b'TREZOR'), (long_words, b'TREZOR')]
    cases += [(b'w' * k, b'p' * p) for k in (111, 112, 127, 128, 129, 240, 256)
              for p in (0, 99, 100, 115, 116, 117, 244)]
    expected = [hashlib.pbkdf2_hmac('sha512', key, b'mnemonic' + p, 2048).hex() for key, p in cases]
    assert expected[0] == ('c55257c360c07c72029aebc1b53c05ed0362ada38ead3e3e9efa3708e5349553'
                           '1f09a6987599d18264c1e1c92f2cf141630c7a3c4ab7c81b2f001698e7463b04')
    data = ''.join(f'{key.hex()} {(b"mnemonic" + p + bytes((0, 0, 0, 1))).hex()}\n' for key, p in cases)
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / 'test.cpp', Path(d) / 'test'
        src.write_text('#include <cstdio>\n' + SOURCE)
        subprocess.run([*shlex.split(os.environ.get('CXX', 'c++')), '-O2', '-std=c++17', '-I', str(root),
                        str(src), '-o', str(exe)], check=True)
        got = subprocess.run([str(exe)], input=data, check=True, capture_output=True, text=True).stdout.splitlines()
    assert len(got) == len(expected)
    for i, (actual, want) in enumerate(zip(got, expected)):
        assert actual == want, f'KDF mismatch in case {i}'
    print(f'{len(cases)} PBKDF2 cases passed (CPU arithmetic only)')


if __name__ == '__main__':
    main()
