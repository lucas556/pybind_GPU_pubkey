#pragma once

#include <stdint.h>

// Device-side SHA-256 for the 16-byte BIP39 entropy block.
// Only the high nibble of the digest is needed for the 12-word checksum.
namespace gpu_sha256 {

__device__ __constant__ static const uint32_t K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
    0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
    0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
    0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
    0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
    0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
    0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
    0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
    0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};


__device__ inline uint32_t rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

__device__ inline uint32_t ch(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (~x & z);
}

__device__ inline uint32_t maj(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

__device__ inline uint32_t big_sigma0(uint32_t x) {
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
}

__device__ inline uint32_t big_sigma1(uint32_t x) {
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
}

__device__ inline uint32_t small_sigma0(uint32_t x) {
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}

__device__ inline uint32_t small_sigma1(uint32_t x) {
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

// Hash a big-endian 128-bit entropy block (four 32-bit words) and return
// the high nibble of digest byte 0, i.e. the BIP39 12-word checksum.
// Uses a 16-word rolling message schedule instead of w[64].
__device__ inline uint8_t checksum_high_nibble(const uint32_t msg[4]) {
    uint32_t w[16];
    w[0] = msg[0];
    w[1] = msg[1];
    w[2] = msg[2];
    w[3] = msg[3];
    w[4] = 0x80000000u;
    #pragma unroll
    for (int i = 5; i < 15; ++i) w[i] = 0;
    w[15] = 128u; // 16 bytes * 8 bits

    uint32_t a = 0x6a09e667u;
    uint32_t b = 0xbb67ae85u;
    uint32_t c = 0x3c6ef372u;
    uint32_t d = 0xa54ff53au;
    uint32_t e = 0x510e527fu;
    uint32_t f = 0x9b05688cu;
    uint32_t g = 0x1f83d9abu;
    uint32_t h = 0x5be0cd19u;

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        if (i >= 16) {
            const int j = i & 15;
            w[j] += small_sigma0(w[(i - 15) & 15]) + w[(i - 7) & 15] +
                    small_sigma1(w[(i - 2) & 15]);
        }
        const uint32_t t1 = h + big_sigma1(e) + ch(e, f, g) + K[i] + w[i & 15];
        const uint32_t t2 = big_sigma0(a) + maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    const uint32_t h0 = 0x6a09e667u + a;
    return static_cast<uint8_t>(h0 >> 28);
}

} // namespace gpu_sha256
