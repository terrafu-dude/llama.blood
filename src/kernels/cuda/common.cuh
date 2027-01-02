// Shared by every CUDA kernel. tools/build_cuda.sh compiles all .cu files as one unit.
//
// The argument order is a contract with the Blood encoders in src/enc_*.blood, because the driver
// checks neither types nor count. The bridge refuses a dispatch whose argument count or sizes differ from
// the kernel's, but it cannot see two buffers in the wrong order. A kernel takes its arguments in binding index order: a buffer as a
// pointer, a parameter block as a struct by value. The bridge then adds one Consts by value, always
// last. Grid is groups, block is threads per group.
//
//   kernel               arguments by index                                         grid; block
//   mul_mm_dec_*_r{1,8,16}  w x y MmParams                                          n_out/16 (r16: n_out/32); r1 128,
//                                                                                   r16 256, r8 512 for Q4_0 and Q4_1, else 256
//   mul_mm_pre_*         w x y MmParams                                             ceil(n_out/64), ceil(n_rows/64); 256
//   embed_*              tokens w out VecParams{n_in, n, row_bytes}                 ceil(n_in/256), n; 256
//   rms_norm             x w out NormParams                                         n; 256
//   add_rms_norm         x res w out NormParams                                     n; 256
//   rope_q[_split]       q_in q_out inv_freq pos RopeParams{.., 0}                  ceil(H*D/2/64), n; 64
//   kv_store[_split]     k v k_cache v_cache inv_freq pos row_base RopeParams u32 row_unit  ceil(G*D/2/64), n; 64
//   swiglu, add          a b out VecParams{count, 1, 0}                             ceil(count/4/256); 256
//   argmax               logits tokens VecParams{n_vocab, n_rows, 0}                n_rows; 1024
//   attn_prefix_b*_r*_d* q k v part_o part_ms AttnParams                            2 if rows is 16 else 1, G, n_prefix_parts; D
//                        (b8 also serves 16 rows, as two 8-agent slices on grid.x; 512 prefix tokens per part)
//   attn_merge           part_o part_ms out AttnParams                              rows*H; D/4
//   attn_tail_b*_r*_d*   q k v part_o part_ms AttnParams tail_len                   G, rows; 128
//                        (the parameter block is index 5 and the tail_len buffer is index 6)
//   attn_prefill_r*_d*   q k v out AttnParams u32 n                                 G, ceil(n/8); D
//                        (two parameter blocks, index 4 and index 5)
//
// H is heads, G is KV heads, D is head_dim. A Metal simdgroup is a warp: both have 32 threads.
#pragma once
#include <cuda_fp16.h>
#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include "iq3.cuh"

// The five Metal function constants.
struct Consts { uint32_t rows, heads, kv_heads, head_dim, chunk; };

// The same fields as in ../common.metal.
struct MmParams { uint32_t n_in, n_out, n_rows, row_bytes; };
struct AttnParams { uint32_t prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint32_t pos0, swa_window; };
struct NormParams { uint32_t n_rows, n_embd; float eps; };
struct RopeParams { uint32_t n_rows, n_heads, head_dim, head_stride; };
struct VecParams { uint32_t n, n_rows, row_bytes; };

static_assert(sizeof(Consts) == 20 && sizeof(MmParams) == 16 && sizeof(AttnParams) == 36, "parameter layout");
static_assert(sizeof(NormParams) == 12 && sizeof(RopeParams) == 16 && sizeof(VecParams) == 12, "parameter layout");

// Blocks are only 2-byte aligned.
static __device__ __forceinline__ float load_half(const uint8_t *p) { return __half2float(*(const __half *)p); }
static __device__ __forceinline__ float half_bits(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)v)); }
static __device__ __forceinline__ uint32_t load_u32(const uint8_t *p) {
    const uint16_t *h = (const uint16_t *)p;
    return h[0] | ((uint32_t)h[1] << 16);
}

// Block decoders. decode8 writes the 8 weights from input k + 8 * part of the weight row `row`. k is a
// multiple of 32 and part is 0 to 3, so 4 threads decode 32 weights. Scales stay float: no weight is
// rounded.

static __device__ __forceinline__ void codes_u8(uint32_t c, float *out) {
    for (uint32_t i = 0; i < 4; i++) out[i] = (float)((c >> (8 * i)) & 255u);
}

// 18 bytes per 32 weights: a half scale, then 16 bytes. Byte j holds weight j in its low four bits and
// weight j + 16 in its high four bits. A weight is (code - 8) * scale.
struct Q4_0 {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 32) * 18, *q = b + 2 + 8 * (part & 1);
        const uint32_t shift = 4 * (part / 2);
        const float d = load_half(b);
        codes_u8((load_u32(q) >> shift) & 0x0F0F0F0Fu, out);
        codes_u8((load_u32(q + 4) >> shift) & 0x0F0F0F0Fu, out + 4);
        for (uint32_t i = 0; i < 8; i++) out[i] = (out[i] - 8.0f) * d;
    }
};

// 20 bytes per 32 weights: like Q4_0 with a half minimum after the scale. A weight is code * scale + minimum.
struct Q4_1 {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 32) * 20, *q = b + 4 + 8 * (part & 1);
        const uint32_t shift = 4 * (part / 2);
        const float d = load_half(b), m = load_half(b + 2);
        codes_u8((load_u32(q) >> shift) & 0x0F0F0F0Fu, out);
        codes_u8((load_u32(q + 4) >> shift) & 0x0F0F0F0Fu, out + 4);
        for (uint32_t i = 0; i < 8; i++) out[i] = out[i] * d + m;
    }
};

// 144 bytes per 256 weights: d, dmin (halves), 12 bytes with 8 6-bit scales and 8 6-bit minimums, then
// 128 bytes of codes. Runs of 32 weights share a scale, and two runs share 32 bytes.
struct Q4_K {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 256) * 144, *sc = b + 4;
        const uint32_t j = k % 256 / 32, shift = 4 * (j & 1);
        const uint32_t ls = j < 4 ? sc[j] & 63u : (sc[j + 4] & 15u) | ((uint32_t)(sc[j - 4] >> 6) << 4);
        const uint32_t lm = j < 4 ? sc[j + 4] & 63u : (uint32_t)(sc[j + 4] >> 4) | ((uint32_t)(sc[j] >> 6) << 4);
        const float d = load_half(b) * (float)ls, m = load_half(b + 2) * (float)lm;
        const uint8_t *q = b + 16 + 32 * (j / 2) + 8 * part;
        codes_u8((load_u32(q) >> shift) & 0x0F0F0F0Fu, out);
        codes_u8((load_u32(q + 4) >> shift) & 0x0F0F0F0Fu, out + 4);
        for (uint32_t i = 0; i < 8; i++) out[i] = out[i] * d - m;
    }
};

// 210 bytes per 256 weights: 128 bytes of low four bits, 64 bytes of high two bits, 16 signed scales
// (one per 16 weights), then a half scale. A weight is (code - 32) * scale * d.
struct Q6_K {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 256) * 210;
        const uint32_t h = k % 256 / 128, s = k % 128 / 32, lshift = 4 * (s / 2), hshift = 2 * s;
        const uint8_t *lo = b + 64 * h + 32 * (s & 1) + 8 * part, *hi = b + 128 + 32 * h + 8 * part;
        const float d = load_half(b + 208) * (float)((const int8_t *)(b + 192))[8 * h + 2 * s + part / 2];
        for (uint32_t i = 0; i < 2; i++) {
            const uint32_t l = load_u32(lo + 4 * i) >> lshift, u = load_u32(hi + 4 * i) >> hshift;
            codes_u8((l & 0x0F0F0F0Fu) | ((u & 0x03030303u) << 4), out + 4 * i);
        }
        for (uint32_t i = 0; i < 8; i++) out[i] = (out[i] - 32.0f) * d;
    }
};

// 34 bytes per 32 weights: a half scale, then 32 signed bytes.
struct Q8_0 {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 32) * 34;
        const float d = load_half(b);
        const uint32_t q0 = load_u32(b + 2 + 8 * part), q1 = load_u32(b + 6 + 8 * part);
        for (uint32_t i = 0; i < 4; i++) {
            out[i] = (float)(int8_t)(q0 >> (8 * i)) * d;
            out[4 + i] = (float)(int8_t)(q1 >> (8 * i)) * d;
        }
    }
};

// 110 bytes per 256 weights: a half scale d, 64 bytes with the low 8 bits of 64 codes, 8 bytes with their
// ninth bits, 32 bytes of signs (one bit per weight), and 4 bytes with 8 4-bit scales, one per run of 32
// weights. A code names 4 magnitudes in iq3s_grid. A weight is d * (1 + 2 * scale) * magnitude, negative
// when its sign bit is set. Only CUDA decodes this type.
struct IQ3_S {
    // The scale of run `run` of the block at `b`.
    static __device__ __forceinline__ float scale(const uint8_t *b, uint32_t run) {
        return load_half(b) * (float)(1u + 2u * (b[106 + run / 2] >> (4 * (run & 1)) & 15u));
    }
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 256) * 110;
        const uint32_t run = k % 256 / 32, signs = b[74 + 4 * run + part], high = b[66 + run];
        const float d = scale(b, run);
        for (uint32_t i = 0; i < 2; i++) {
            const uint32_t c = 2 * part + i;
            codes_u8(iq3s_grid[b[2 + 8 * run + c] | (high >> c & 1u) << 8], out + 4 * i);
        }
        for (uint32_t i = 0; i < 8; i++) out[i] *= signs >> i & 1u ? -d : d;
    }
};

struct F16 {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *p = row + 2 * (size_t)(k + 8 * part);
        for (uint32_t i = 0; i < 8; i++) out[i] = load_half(p + 2 * i);
    }
};

// The high 16 bits of a float.
struct BF16 {
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint16_t *p = (const uint16_t *)(row + 2 * (size_t)(k + 8 * part));
        for (uint32_t i = 0; i < 8; i++) out[i] = __uint_as_float((uint32_t)p[i] << 16);
    }
};

// Sum and maximum over the 32 lanes of a warp. Every lane gets the result.
static __device__ __forceinline__ float warp_sum(float v) {
    for (uint32_t o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    for (uint32_t o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
