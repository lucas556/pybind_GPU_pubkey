#pragma once
#include <stdint.h>

// One thread per complete, already normalized mnemonic. SHA-512 words are big endian.
namespace kdf {
using W = uint64_t;
__device__ __constant__ W K[80] = {
0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL};

__device__ inline W rot(W x, unsigned n) { return (x >> n) | (x << (64-n)); }
__device__ inline void init(W s[8]) {
    s[0]=0x6a09e667f3bcc908ULL; s[1]=0xbb67ae8584caa73bULL;
    s[2]=0x3c6ef372fe94f82bULL; s[3]=0xa54ff53a5f1d36f1ULL;
    s[4]=0x510e527fade682d1ULL; s[5]=0x9b05688c2b3e6c1fULL;
    s[6]=0x1f83d9abfb41bd6bULL; s[7]=0x5be0cd19137e2179ULL;
}
__device__ __forceinline__ void compress(W s[8], W w[16]) {
    W a=s[0], b=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
    #pragma unroll
    for (int i=0;i<80;++i) {
        const int j=i&15;
        if (i>=16) {
            const W x=w[(i-15)&15], y=w[(i-2)&15];
            w[j]+=(rot(x,1)^rot(x,8)^(x>>7))+w[(i-7)&15]+(rot(y,19)^rot(y,61)^(y>>6));
        }
        const W t=h+(rot(e,14)^rot(e,18)^rot(e,41))+((e&f)^(~e&g))+K[i]+w[j];
        const W u=(rot(a,28)^rot(a,34)^rot(a,39))+((a&b)^(a&c)^(b&c));
        h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
    }
    s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
}
__device__ inline void put(W w[16], unsigned i, unsigned char b) {
    w[i/8] |= W(b) << (56-8*(i%8));
}
// Hash a message (or continue after consuming a 128-byte HMAC pad).
// Caller limits input to uint32 byte length.
__device__ inline void finish(W s[8], const unsigned char* msg, uint32_t n, W prefix) {
    const W bits=(prefix+n)*8;
    while (n>=128) {
        W w[16]={};
        for (unsigned i=0;i<128;++i) put(w,i,msg[i]);
        compress(s,w);
        n-=128; msg+=128;
    }
    W w[16]={};
    for (unsigned i=0;i<n;++i) put(w,i,msg[i]);
    put(w,n,0x80);
    if (n>=112) {
        compress(s,w);
        for (int i=0;i<16;++i) w[i]=0;
    }
    w[15]=bits;
    compress(s,w);
}
// Specialization for 64-byte SHA-512 digests after a HMAC pad.
__device__ __forceinline__ void digest64(const W state[8], const W input[8], W out[8]) {
    W w[16];
    #pragma unroll
    for (int i=0;i<8;++i) { w[i]=input[i]; w[i+8]=0; }
    w[8]=0x8000000000000000ULL; w[15]=1536;
    #pragma unroll
    for (int i=0;i<8;++i) out[i]=state[i];
    compress(out,w);
}
__device__ inline void derive(const unsigned char* key, uint32_t len,
                              const unsigned char* salt_block, uint32_t salt_len,
                              unsigned char* out) {
    W keyblock[16] = {};
    if (len > 128) {
        init(keyblock);
        finish(keyblock, key, len, 0);
    } else {
        for (unsigned i = 0; i < len; ++i) put(keyblock, i, key[i]);
    }
    W inner[8], outer[8], w[16];
    init(inner);
    init(outer);
    for (int i = 0; i < 16; ++i) w[i] = keyblock[i] ^ 0x3636363636363636ULL;
    compress(inner, w);
    for (int i = 0; i < 16; ++i) w[i] = keyblock[i] ^ 0x5c5c5c5c5c5c5c5cULL;
    compress(outer, w);
    W tmp[8], u[8], t[8];
    for (int i = 0; i < 8; ++i) tmp[i] = inner[i];
    finish(tmp, salt_block, salt_len, 128);
    digest64(outer, tmp, u);
    for (int i = 0; i < 8; ++i) t[i] = u[i];
    for (int round = 1; round < 2048; ++round) {
        digest64(inner, u, tmp);
        digest64(outer, tmp, u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) t[i] ^= u[i];
    }
    for (int i = 0; i < 64; ++i) out[i] = static_cast<unsigned char>(t[i / 8] >> (56 - 8 * (i % 8)));
}

}
