#pragma once
#include "pbkdf2.cuh"
#include "ecc.cuh"

namespace gpu_bip32 {
using Byte = unsigned char;
using kdf::W;

// Only short, fixed-length HMAC keys/messages are used by BIP32 here.
__device__ inline void hmac(const Byte* key, unsigned key_len, const Byte* msg,
                            unsigned msg_len, Byte out[64]) {
    W block[16]={}, inner[8], outer[8], digest[8];
    for (unsigned i=0;i<key_len;++i) kdf::put(block,i,key[i]);
    kdf::init(inner); kdf::init(outer);
    W pad[16];
    for (int i=0;i<16;++i) pad[i]=block[i]^0x3636363636363636ULL;
    kdf::compress(inner,pad);
    for (int i=0;i<16;++i) pad[i]=block[i]^0x5c5c5c5c5c5c5c5cULL;
    kdf::compress(outer,pad);
    kdf::finish(inner,msg,msg_len,128);
    kdf::digest64(outer,inner,digest);
    for (int i=0;i<64;++i) out[i]=static_cast<Byte>(digest[i/8]>>(56-8*(i%8)));
}
__device__ inline Byte order(unsigned i) {
    constexpr Byte n[32]={0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
                          0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xfe,
                          0xba,0xae,0xdc,0xe6,0xaf,0x48,0xa0,0x3b,
                          0xbf,0xd2,0x5e,0x8c,0xd0,0x36,0x41,0x41};
    return n[i];
}
__device__ inline bool below_order(const Byte v[32]) {
    for (unsigned i=0;i<32;++i) {
        const Byte n=order(i);
        if (v[i]!=n) return v[i]<n;
    }
    return false;
}
__device__ inline bool nonzero(const Byte v[32]) {
    unsigned bits=0;
    for (int i=0;i<32;++i) bits|=v[i];
    return bits!=0;
}
// Both summands are canonical modulo n; the tweak itself may be zero.
__device__ inline bool add_tweak(Byte priv[32], const Byte tweak[32]) {
    if (!below_order(tweak)) return false;
    unsigned carry=0;
    for (int i=31;i>=0;--i) {
        const unsigned s=unsigned(priv[i])+tweak[i]+carry;
        priv[i]=static_cast<Byte>(s); carry=s>>8;
    }
    if (carry || !below_order(priv)) {
        unsigned borrow=0;
        for (int i=31;i>=0;--i) {
            const unsigned a=priv[i], b=unsigned(order(i))+borrow;
            priv[i]=static_cast<Byte>(a-b); borrow=a<b;
        }
    }
    return nonzero(priv);
}
__device__ inline void root(const Byte seed[64], Byte out[64]) {
    constexpr Byte label[]={'B','i','t','c','o','i','n',' ','s','e','e','d'};
    hmac(label,sizeof label,seed,64,out);
}
__device__ inline bool from_root(const Byte master[64], const uint32_t* path,
                                 unsigned depth, bool compressed, Byte* out) {
    Byte priv[32], chain[32], msg[37], digest[64];
    for (int i=0;i<32;++i) { priv[i]=master[i]; chain[i]=master[i+32]; }
    if (!nonzero(priv) || !below_order(priv)) return false;
    for (unsigned j=0;j<depth;++j) {
        const uint32_t index=path[j];
        if (index&0x80000000u) {
            msg[0]=0;
            for (int i=0;i<32;++i) msg[i+1]=priv[i];
        } else if (!gpu_ecc::pubkey(priv,true,msg)) return false;
        for (unsigned i=0;i<4;++i) msg[33+i]=static_cast<Byte>(index>>(24-8*i));
        hmac(chain,32,msg,37,digest);
        if (!add_tweak(priv,digest)) return false;
        for (int i=0;i<32;++i) chain[i]=digest[i+32];
    }
    return gpu_ecc::pubkey(priv,compressed,out);
}
}
