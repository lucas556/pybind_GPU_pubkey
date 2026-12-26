#pragma once

#include <stdint.h>

namespace gpu_ecc {
namespace detail {

// Canonical residues in base 2^16, least significant limb first.
struct Field {
    uint16_t limb[16];
};

__device__ inline uint32_t prime_limb(int i) {
    // p = 2^256 - 2^32 - 977.
    return i == 0 ? 0xfc2fu : (i == 2 ? 0xfffeu : 0xffffu);
}

__device__ inline bool is_zero(const Field& a) {
    uint32_t bits = 0;
    for (int i = 0; i < 16; ++i) bits |= a.limb[i];
    return bits == 0;
}

__device__ inline void subtract_prime_if_needed(Field& a) {
    for (int i = 15; i >= 0; --i) {
        const uint32_t p = prime_limb(i);
        if (a.limb[i] < p) return;
        if (a.limb[i] > p) break;
    }
    uint32_t borrow = 0;
    for (int i = 0; i < 16; ++i) {
        const uint32_t diff = uint32_t(a.limb[i]) - prime_limb(i) - borrow;
        a.limb[i] = uint16_t(diff);
        borrow = diff >> 31;
    }
}

// Fold a carry at bit 256 using 2^256 = 2^32 + 977 modulo p.
__device__ inline void fold_carry(Field& a, uint32_t carry) {
    while (carry != 0) {
        const uint32_t high = carry;
        carry = high * 977u;
        for (int i = 0; i < 16; ++i) {
            if (i == 2) carry += high;
            carry += a.limb[i];
            a.limb[i] = uint16_t(carry);
            carry >>= 16;
        }
    }
}

__device__ inline Field add(const Field& a, const Field& b) {
    Field r;
    uint32_t carry = 0;
    for (int i = 0; i < 16; ++i) {
        carry += uint32_t(a.limb[i]) + b.limb[i];
        r.limb[i] = uint16_t(carry);
        carry >>= 16;
    }
    fold_carry(r, carry);
    subtract_prime_if_needed(r);
    return r;
}

__device__ inline Field sub(const Field& a, const Field& b) {
    Field r;
    uint32_t borrow = 0;
    for (int i = 0; i < 16; ++i) {
        const uint32_t diff = uint32_t(a.limb[i]) - b.limb[i] - borrow;
        r.limb[i] = uint16_t(diff);
        borrow = diff >> 31;
    }
    if (borrow != 0) {
        uint32_t carry = 0;
        for (int i = 0; i < 16; ++i) {
            carry += uint32_t(r.limb[i]) + prime_limb(i);
            r.limb[i] = uint16_t(carry);
            carry >>= 16;
        }
    }
    return r;
}

__device__ inline Field mul(const Field& a, const Field& b) {
    uint32_t t[32];
    uint64_t acc = 0;
    // Unroll every mul() loop so the limb indices are compile-time constants;
    // this lets the compiler scalarize a/b/t instead of emitting local-load paths.
    // Schoolbook diagonals: at most 16 products of 16-bit limbs plus carry.
    #pragma unroll
    for (int k = 0; k < 31; ++k) {
        const int lo = k > 15 ? k - 15 : 0;
        const int hi = k < 15 ? k : 15;
        #pragma unroll
        for (int i = lo; i <= hi; ++i) {
            acc += uint32_t(a.limb[i]) * uint32_t(b.limb[k - i]);
        }
        t[k] = uint16_t(acc);
        acc >>= 16;
    }
    t[31] = uint32_t(acc);

    // B^16 = B^2 + 977, where B = 2^16. Fold in descending order
    // because the B^2 term from limbs 30 and 31 still lands above limb 15.
    // Thus each folded source is at most 2*(B-1), and the sums fit uint32_t.
    #pragma unroll
    for (int k = 31; k >= 16; --k) {
        t[k - 16] += 977u * t[k];
        t[k - 14] += t[k];
    }
    Field r;
    uint32_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        carry += t[i];
        r.limb[i] = uint16_t(carry);
        carry >>= 16;
    }
    fold_carry(r, carry);
    subtract_prime_if_needed(r);
    return r;
}

// Dedicated squaring: exploit symmetry a_i*a_j (i<j) counted twice.
// Same reduction as mul(); computes half the off-diagonal products once.
__device__ inline Field square(const Field& a) {
    uint32_t t[32];
    uint64_t acc = 0;
    #pragma unroll
    for (int k = 0; k < 31; ++k) {
        const int lo = k > 15 ? k - 15 : 0;
        const int hi = k < 15 ? k : 15;
        #pragma unroll
        for (int i = lo; i <= hi; ++i) {
            if (i <= k - i) {
                uint64_t prod = uint64_t(a.limb[i]) * uint32_t(a.limb[k - i]);
                if (i < k - i) prod <<= 1;
                acc += prod;
            }
        }
        t[k] = uint16_t(acc);
        acc >>= 16;
    }
    t[31] = uint32_t(acc);

    #pragma unroll
    for (int k = 31; k >= 16; --k) {
        t[k - 16] += 977u * t[k];
        t[k - 14] += t[k];
    }
    Field r;
    uint32_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        carry += t[i];
        r.limb[i] = uint16_t(carry);
        carry >>= 16;
    }
    fold_carry(r, carry);
    subtract_prime_if_needed(r);
    return r;
}
__device__ inline Field twice(const Field& a) { return add(a, a); }

// Fermat inversion a^(p-2) via a 15-multiplication addition chain.
// p-2 binary: 223 ones, 0, 22 ones, 0000, 1, 0, 11, 0, 1.
__device__ inline Field inverse(const Field& a) {
    const Field a3 = mul(square(a), a);          // a^(2^2 - 1)
    const Field a7 = mul(square(a3), a);         // a^(2^3 - 1)

    Field t = a7;
    #pragma unroll 1
    for (int i = 0; i < 3; ++i) t = square(t);
    const Field a63 = mul(t, a7);                // a^(2^6 - 1)

    t = a63;
    #pragma unroll 1
    for (int i = 0; i < 3; ++i) t = square(t);
    const Field a511 = mul(t, a7);               // a^(2^9 - 1)

    t = a511;
    #pragma unroll 1
    for (int i = 0; i < 2; ++i) t = square(t);
    const Field a2047 = mul(t, a3);              // a^(2^11 - 1)

    t = a2047;
    #pragma unroll 1
    for (int i = 0; i < 11; ++i) t = square(t);
    const Field a22 = mul(t, a2047);             // a^(2^22 - 1)

    t = a22;
    #pragma unroll 1
    for (int i = 0; i < 22; ++i) t = square(t);
    const Field a44 = mul(t, a22);               // a^(2^44 - 1)

    t = a44;
    #pragma unroll 1
    for (int i = 0; i < 44; ++i) t = square(t);
    const Field a88 = mul(t, a44);               // a^(2^88 - 1)

    t = a88;
    #pragma unroll 1
    for (int i = 0; i < 88; ++i) t = square(t);
    const Field a176 = mul(t, a88);              // a^(2^176 - 1)

    t = a176;
    #pragma unroll 1
    for (int i = 0; i < 44; ++i) t = square(t);
    const Field a220 = mul(t, a44);              // a^(2^220 - 1)

    t = a220;
    #pragma unroll 1
    for (int i = 0; i < 3; ++i) t = square(t);
    const Field a223 = mul(t, a7);               // a^(2^223 - 1)

    t = square(a223);                            // append bit 32 = 0
    #pragma unroll 1
    for (int i = 0; i < 22; ++i) t = square(t);
    t = mul(t, a22);                             // append 22 ones
    #pragma unroll 1
    for (int i = 0; i < 5; ++i) t = square(t);
    t = mul(t, a);                               // append 0000 then 1
    t = square(t);                               // append 0
    t = square(square(t));
    t = mul(t, a3);                              // append 11
    t = square(t);                               // append 0
    t = square(t);
    return mul(t, a);                            // append final 1
}

struct Affine { Field x, y; };
struct Jacobian { Field x, y, z; }; // z == 0 denotes infinity.

#include "comb_table.cuh"

__device__ inline Jacobian point_double(const Jacobian& p) {
    if (is_zero(p.z) || is_zero(p.y)) return Jacobian{};
    // Curve coefficient a is zero. S = 4*X*Y^2, M = 3*X^2.
    const Field yy = square(p.y);
    const Field xx = square(p.x);
    const Field s = twice(twice(mul(p.x, yy)));
    const Field m = add(twice(xx), xx);
    const Field x = sub(square(m), twice(s));
    const Field y = sub(mul(m, sub(s, x)), twice(twice(twice(square(yy)))));
    return {x, y, twice(mul(p.y, p.z))};
}

__device__ inline Jacobian add_mixed(const Jacobian& p, const Affine& q) {
    if (is_zero(p.z)) return {q.x, q.y, {{1}}};
    const Field zz = square(p.z);
    const Field h = sub(mul(q.x, zz), p.x);
    const Field r = sub(mul(q.y, mul(p.z, zz)), p.y);
    if (is_zero(h)) return is_zero(r) ? point_double(p) : Jacobian{};
    const Field hh = square(h);
    const Field hhh = mul(h, hh);
    const Field v = mul(p.x, hh);
    const Field x = sub(sub(square(r), hhh), twice(v));
    const Field y = sub(mul(r, sub(v, x)), mul(p.y, hhh));
    return {x, y, mul(p.z, h)};
}

__device__ inline void store_be(const Field& a, unsigned char* out) {
    for (int i = 0; i < 16; ++i) {
        const uint16_t limb = a.limb[15 - i];
        out[2 * i] = static_cast<unsigned char>(limb >> 8);
        out[2 * i + 1] = static_cast<unsigned char>(limb);
    }
}

template <int W_BITS, int D_COLS>
__device__ inline unsigned comb_column(const unsigned char scalar_be[32], int j) {
    unsigned col = 0;
    #pragma unroll
    for (int i = 0; i < W_BITS; ++i) {
        const int pos = j + i * D_COLS;
        if (pos < 256) {
            const int byte_idx = 31 - (pos >> 3);
            col |= ((static_cast<unsigned>(scalar_be[byte_idx]) >> (pos & 7)) & 1u) << i;
        }
    }
    return col;
}

} // namespace detail

// Variable-time fixed-base multiplication using a Lim-Lee comb table over G.
__device__ inline bool pubkey(const unsigned char scalar_be[32], bool compressed, unsigned char* out) {
    using namespace detail;
    constexpr int W = 9;
    constexpr int D = 29;
    Jacobian p{};
    int j = D - 1;
    while (j >= 0) {
        const unsigned col = comb_column<W, D>(scalar_be, j);
        if (col != 0) {
            p = add_mixed(p, G_COMB[col]);
            break;
        }
        --j;
    }
    for (--j; j >= 0; --j) {
        p = point_double(p);
        const unsigned col = comb_column<W, D>(scalar_be, j);
        if (col != 0) p = add_mixed(p, G_COMB[col]);
    }
    if (is_zero(p.z)) return false;
    const Field zi = inverse(p.z);
    const Field zz = square(zi);
    const Field x = mul(p.x, zz);
    const Field y = mul(p.y, mul(zz, zi));
    out[0] = static_cast<unsigned char>(compressed ? 2u + (y.limb[0] & 1u) : 4u);
    store_be(x, out + 1);
    if (!compressed) store_be(y, out + 33);
    return true;
}

} // namespace gpu_ecc
