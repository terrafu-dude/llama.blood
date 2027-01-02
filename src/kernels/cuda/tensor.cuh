// The tensor core product that matmul.cu and attn.cu share, and the weight loaders for it.
//
// One call multiplies a 16 x 16 tile A by a 16 x 8 tile B and adds the 16 x 8 result to C. Inputs are
// halves and sums stay float. In a warp, thread 4 * g + t holds:
//   A: rows g and g + 8, inputs 2t, 2t + 1, 2t + 8, 2t + 9
//   B: column g, the same four inputs
//   C: rows g and g + 8, columns 2t and 2t + 1
// The order of the inputs does not change a sum, so any four inputs can sit in a thread's places as long
// as A and B agree. A thread therefore reads its own weights and its own X in wide loads straight from GPU
// memory, and nothing has to pass through shared memory first.
#pragma once
#include "common.cuh"

static __device__ __forceinline__ void mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ __half2 as_half2(uint32_t v) { return *(__half2 *)&v; }
static __device__ __forceinline__ uint32_t as_u32(__half2 v) { return *(uint32_t *)&v; }
static __device__ __forceinline__ __half as_half(uint32_t v) { return __ushort_as_half((unsigned short)v); }
static __device__ __forceinline__ __half2 twice(__half v) { return __halves2half2(v, v); }
static __device__ __forceinline__ __half2 twice(float v) { return twice(__float2half_rn(v)); }
static __device__ __forceinline__ uint32_t lo16(uint32_t a, uint32_t b) { return (a & 0xFFFFu) | (b << 16); }
static __device__ __forceinline__ uint32_t hi16(uint32_t a, uint32_t b) { return (a >> 16) | (b & 0xFFFF0000u); }

// Two integers of 0 to 255 at bits 0 and 16 of v, minus `zero`, as halves. 0x6400 is 1024.0, where a half
// has a step of exactly 1, so the integer goes into the low bits as it is.
static __device__ __forceinline__ __half2 int_pair(uint32_t v, float zero) {
    return __hsub2(as_half2(v | 0x64006400u), twice(1024.0f + zero));
}

// A weight loader reads, for one weight row, the 32 weights that thread t (0 to 3) holds in a run of
// CHUNK inputs. pairs(i) gives 4 of them, i = 0 to 7: *a has inputs at(i, t) and at(i, t) + 2, and *b has
// at(i, t) + 1 and at(i, t) + 3. Weights are rounded to halves here. spread(g) permutes the elements of
// four inputs in shared memory for row g: with it, the 32 threads of a warp use each bank twice.
#define CHUNK 128u

// A block of N words of codes after a half scale, at a 2-byte aligned address. Reads N words and a half,
// all inside the block.
template <uint32_t N>
static __device__ __forceinline__ uint32_t load_block(const uint8_t *b, uint32_t *w) {
    const uint32_t odd = (uint32_t)(uintptr_t)b & 2u, shift = odd ? 0u : 16u;
    const uint32_t *p = (const uint32_t *)(b + odd);
    uint32_t v[N + 1];
#pragma unroll
    for (uint32_t i = 0; i < N; i++) v[i] = p[i];
    v[N] = *(const uint16_t *)(odd ? b : b + 4 * N);
#pragma unroll
    for (uint32_t i = 0; i < N; i++) w[i] = __funnelshift_r(v[i], v[i + 1], shift);
    return odd ? v[N] : v[0] & 0xFFFFu;
}

template <class Q> struct Weights;

template <> struct Weights<Q4_0> {
    uint32_t w[4];
    __half2 d;
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        d = twice(as_half(load_block<4>(row + (size_t)(4 * c + t) * 18, w)));
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) { return 32 * t + 16 * (i & 1) + 4 * (i / 2); }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return g; }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        const uint32_t v = w[i / 2] >> (4 * (i & 1));
        *a = as_u32(__hmul2(int_pair(v & 0x000F000Fu, 8.0f), d));
        *b = as_u32(__hmul2(int_pair(v >> 8 & 0x000F000Fu, 8.0f), d));
    }
};

template <> struct Weights<Q4_1> {
    uint32_t w[4];
    __half2 d, m;
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        const uint32_t *b = (const uint32_t *)(row + (size_t)(4 * c + t) * 20);
        d = twice(as_half(b[0] & 0xFFFFu));
        m = twice(as_half(b[0] >> 16));
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) w[i] = b[1 + i];
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) { return 32 * t + 16 * (i & 1) + 4 * (i / 2); }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return g; }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        const uint32_t v = w[i / 2] >> (4 * (i & 1));
        *a = as_u32(__hfma2(int_pair(v & 0x000F000Fu, 0.0f), d, m));
        *b = as_u32(__hfma2(int_pair(v >> 8 & 0x000F000Fu, 0.0f), d, m));
    }
};

// Fast 16-byte load when naturally aligned (standard 32-byte GGUF tensors), with a 2-byte-safe fallback for
// GGUF files using smaller tensor alignments.
static __device__ __forceinline__ uint4 load_u4(const uint8_t *p) {
    if (((uintptr_t)p & 15u) == 0u) return *(const uint4 *)p;
    return make_uint4(load_u32(p), load_u32(p + 4), load_u32(p + 8), load_u32(p + 12));
}

// A block is 144 bytes, so it stays 16-byte aligned when the tensor is 16-byte aligned. A thread's 16 bytes
// of codes hold 16 weights of run j in the low four bits and 16 of run j + 1 in the high four.
template <> struct Weights<Q4_K> {
    uint4 q;
    __half2 d[2], m[2];
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        const uint8_t *b = row + (size_t)(c / 2) * 144;
        const uint32_t half = c & 1, j = 2 * (t / 2); // runs j and j + 1 of this half of the block
        const uint4 h = load_u4(b);
        q = load_u4(b + 16 + 64 * half + 16 * t);
        // Six-bit scales and minimums, one byte per run: ggml packs those of runs 4 to 7 around those of 0 to 3.
        const uint32_t ls = half ? (h.w & 0x0F0F0F0Fu) | (h.y >> 2 & 0x30303030u) : h.y & 0x3F3F3F3Fu;
        const uint32_t lm = half ? (h.w >> 4 & 0x0F0F0F0Fu) | (h.z >> 2 & 0x30303030u) : h.z & 0x3F3F3F3Fu;
        const float ds = half_bits(h.x & 0xFFFFu), dm = -half_bits(h.x >> 16);
#pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            d[i] = twice(ds * (float)(ls >> (8 * (j + i)) & 255u));
            m[i] = twice(dm * (float)(lm >> (8 * (j + i)) & 255u));
        }
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) {
        return 64 * (t / 2) + 16 * (t & 1) + 32 * (i & 1) + 4 * (i / 2);
    }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return (g & 3) | (g & 4) << 1; }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        const uint32_t w = i / 2 == 0 ? q.x : i / 2 == 1 ? q.y : i / 2 == 2 ? q.z : q.w, v = w >> (4 * (i & 1));
        *a = as_u32(__hfma2(int_pair(v & 0x000F000Fu, 0.0f), d[i & 1], m[i & 1]));
        *b = as_u32(__hfma2(int_pair(v >> 8 & 0x000F000Fu, 0.0f), d[i & 1], m[i & 1]));
    }
};

// A thread holds inputs 8t to 8t + 7 of each of the 4 runs in its half of the block.
template <> struct Weights<Q6_K> {
    uint32_t lo[2][2], hi[2];
    __half2 d[4];
    // Two words at a 2-byte aligned address, from three aligned ones. More of the block always follows.
    static __device__ __forceinline__ void words(const uint8_t *p, uint32_t *w) {
        const uint32_t *a = (const uint32_t *)((uintptr_t)p & ~(uintptr_t)3);
        const uint32_t shift = 8 * ((uint32_t)(uintptr_t)p & 2u), v0 = a[0], v1 = a[1], v2 = a[2];
        w[0] = __funnelshift_r(v0, v1, shift);
        w[1] = __funnelshift_r(v1, v2, shift);
    }
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        const uint8_t *b = row + (size_t)(c / 2) * 210;
        const uint32_t half = c & 1;
        words(b + 64 * half + 8 * t, lo[0]);
        words(b + 64 * half + 32 + 8 * t, lo[1]);
        words(b + 128 + 32 * half + 8 * t, hi);
        const float ds = load_half(b + 208);
#pragma unroll
        for (uint32_t s = 0; s < 4; s++) d[s] = twice(ds * (float)((const int8_t *)(b + 192))[8 * half + 2 * s + t / 2]);
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) { return 32 * (i / 2) + 8 * t + 4 * (i & 1); }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return (g & 1) | (g & 4) << 1; }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        const uint32_t s = i / 2;
        const uint32_t v = (lo[s & 1][i & 1] >> (4 * (s / 2)) & 0x0F0F0F0Fu) | (hi[i & 1] >> (2 * s) & 0x03030303u) << 4;
        *a = as_u32(__hmul2(int_pair(v & 0x00FF00FFu, 32.0f), d[s]));
        *b = as_u32(__hmul2(int_pair(v >> 8 & 0x00FF00FFu, 32.0f), d[s]));
    }
};

template <> struct Weights<Q8_0> {
    uint32_t w[8];
    __half2 d;
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        d = twice(as_half(load_block<8>(row + (size_t)(4 * c + t) * 34, w)));
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) { return 32 * t + 4 * i; }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return g; }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        const uint32_t v = w[i] ^ 0x80808080u; // the signed code plus 128
        *a = as_u32(__hmul2(int_pair(v & 0x00FF00FFu, 128.0f), d));
        *b = as_u32(__hmul2(int_pair(v >> 8 & 0x00FF00FFu, 128.0f), d));
    }
};

// A thread holds one run of 32 weights: 8 codes, their ninth bits, 32 signs, and the half scale.
template <> struct Weights<IQ3_S> {
    uint32_t q[2], signs, high;
    __half2 d;
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        const uint8_t *b = row + (size_t)(c / 2) * 110;
        const uint32_t run = 4 * (c & 1) + t;
        q[0] = load_u32(b + 2 + 8 * run);
        q[1] = load_u32(b + 6 + 8 * run);
        high = b[66 + run];
        signs = load_u32(b + 74 + 4 * run);
        d = twice(IQ3_S::scale(b, run));
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) { return 32 * t + 16 * (i & 1) + 4 * (i / 2); }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return g; }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        // Pair i holds group 4 * (i & 1) + i / 2: weights 4g to 4g + 3 of this thread's 32.
        const uint32_t g = 4 * (i & 1) + i / 2;
        const uint32_t v = iq3s_grid[(q[g / 4] >> (8 * (g & 3)) & 255u) | (high >> g & 1u) << 8];
        const uint32_t sg = signs >> (4 * g) & 15u;
        // The sign of a half is its top bit, so a set sign bit flips bit 15 or bit 31.
        *a = as_u32(__hmul2(int_pair(v & 0x00FF00FFu, 0.0f), d)) ^ ((sg & 1u) << 15 | (sg & 4u) << 29);
        *b = as_u32(__hmul2(int_pair(v >> 8 & 0x00FF00FFu, 0.0f), d)) ^ ((sg & 2u) << 14 | (sg & 8u) << 28);
    }
};

template <> struct Weights<F16> {
    uint4 w[4];
    __device__ __forceinline__ void load(const uint8_t *row, uint32_t c, uint32_t t) {
        const uint8_t *p = row + (size_t)(4 * c + t) * 64;
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) w[i] = load_u4(p + 16 * i);
    }
    static __device__ __forceinline__ uint32_t at(uint32_t i, uint32_t t) { return 32 * t + 4 * i; }
    static __device__ __forceinline__ uint32_t spread(uint32_t g) { return g; }
    __device__ __forceinline__ void words(uint32_t i, uint32_t *u, uint32_t *v) const {
        const uint4 &q = w[i / 2];
        *u = i & 1 ? q.z : q.x;
        *v = i & 1 ? q.w : q.y;
    }
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        uint32_t u, v;
        words(i, &u, &v);
        *a = lo16(u, v);
        *b = hi16(u, v);
    }
};

template <> struct Weights<BF16> : Weights<F16> {
    __device__ __forceinline__ void pairs(uint32_t i, uint32_t *a, uint32_t *b) const {
        uint32_t u, v;
        words(i, &u, &v);
        *a = as_u32(__floats2half2_rn(__uint_as_float(u << 16), __uint_as_float(v << 16)));
        *b = as_u32(__floats2half2_rn(__uint_as_float(u & 0xFFFF0000u), __uint_as_float(v & 0xFFFF0000u)));
    }
};
