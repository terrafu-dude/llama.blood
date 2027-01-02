// Small kernels: embedding lookup, RMS norm, RoPE, KV store, SwiGLU, add, argmax. The CUDA port of
// ../ops.metal.
#include "common.cuh"

// One thread per output value. Grid: x over inputs, y over rows.
template <class Q>
static __device__ __forceinline__ void embed(const uint32_t *token, const uint8_t *w, float *out, const VecParams &p) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (j >= p.n) return;
    float v[8];
    Q::decode8(w + (size_t)token[row] * p.row_bytes, j / 32 * 32, j % 32 / 8, v);
    out[(size_t)row * p.n + j] = v[j % 8];
}
#define EMBED(NAME, Q)                                                                                       \
    extern "C" __global__ __launch_bounds__(256) void embed_##NAME(const uint32_t *token, const uint8_t *w,  \
                                                                   float *out, VecParams p, Consts) { embed<Q>(token, w, out, p); }
EMBED(q4_0, Q4_0)
EMBED(q4_K, Q4_K)
EMBED(q6_K, Q6_K)
EMBED(q8_0, Q8_0)
EMBED(iq3_s, IQ3_S)
extern "C" __global__ __launch_bounds__(256) void embed_f16(const uint32_t *token, const uint8_t *w,
                                                             float *out, VecParams p, Consts) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (j >= p.n) return;
    out[(size_t)row * p.n + j] = load_half(w + (size_t)token[row] * p.row_bytes + 2 * (size_t)j);
}
extern "C" __global__ __launch_bounds__(256) void embed_bf16(const uint32_t *token, const uint8_t *w,
                                                              float *out, VecParams p, Consts) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (j >= p.n) return;
    const uint16_t raw = *(const uint16_t *)(w + (size_t)token[row] * p.row_bytes + 2 * (size_t)j);
    out[(size_t)row * p.n + j] = __uint_as_float((uint32_t)raw << 16);
}

// Block sum of v over 256 threads.
static __device__ __forceinline__ float block_sum256(float v) {
    __shared__ float part[8];
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0.0f;
    for (uint32_t i = 0; i < 8; i++) s += part[i];
    return s;
}

// One block per row, one thread per 4 values. With `res`, first adds it to x. out may be x.
static __device__ __forceinline__ void norm_row(const float4 *x, float4 *x_out, const float4 *res, const float *w, float *out,
                                                const NormParams &p) {
    const uint32_t n4 = p.n_embd / 4;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n4; i += 256) {
        float4 v = x[i];
        if (res) {
            const float4 r = res[i];
            v = make_float4(v.x + r.x, v.y + r.y, v.z + r.z, v.w + r.w);
            x_out[i] = v;
        }
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = 1.0f / sqrtf(block_sum256(sum) / (float)p.n_embd + p.eps);
    const float4 *wr = (const float4 *)w;
    float4 *o = (float4 *)(out + (size_t)blockIdx.x * p.n_embd);
    for (uint32_t i = threadIdx.x; i < n4; i += 256) {
        // No weight vector: a norm with no learned scale, as Glimmer's post-norms and embedding norm use.
        const float4 v = x[i], g = w ? wr[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        o[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
    }
}
extern "C" __global__ __launch_bounds__(256) void rms_norm(const float *x, const float *w, float *out, NormParams p, Consts) {
    norm_row((const float4 *)(x + (size_t)blockIdx.x * p.n_embd), nullptr, nullptr, w, out, p);
}
// The same with no weight: out = x / sqrt(mean(x^2) + eps). Grid: n; 256.
extern "C" __global__ __launch_bounds__(256) void rms_norm_now(const float *x, float *out, NormParams p, Consts) {
    norm_row((const float4 *)(x + (size_t)blockIdx.x * p.n_embd), nullptr, nullptr, nullptr, out, p);
}
// x[row] += res[row]; out[row] = rms_norm(x[row]) * w.
extern "C" __global__ __launch_bounds__(256) void add_rms_norm(float *x, const float *res, const float *w, float *out, NormParams p, Consts) {
    const size_t at = (size_t)blockIdx.x * p.n_embd;
    norm_row((const float4 *)(x + at), (float4 *)(x + at), (const float4 *)(res + at), w, out, p);
}

// cos and sin the way NumPy 2.3 computes them (Cody-Waite reduction, then polynomials), so a rotated K
// rounds to the same half as the reference and as on Metal. Valid for |x| <= 71476.
static __device__ __forceinline__ float2 np_cos_sin(float x) {
    const float q = rintf(__fmul_rn(x, 0x1.45f306p-1f));
    float r = fmaf(q, -0x1.921fb0p+00f, x);
    r = fmaf(q, -0x1.5110b4p-22f, r);
    r = fmaf(q, -0x1.846988p-48f, r);
    const float r2 = __fmul_rn(r, r);
    float cp = fmaf(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = fmaf(cp, r2, 0x1.55553cp-05f);
    cp = fmaf(cp, r2, -0x1.000000p-01f);
    cp = fmaf(cp, r2, 0x1.000000p+00f);
    float sp = fmaf(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = fmaf(sp, r2, 0x1.11119ap-07f);
    sp = fmaf(sp, r2, -0x1.555556p-03f);
    sp = __fmul_rn(sp, r2);
    sp = fmaf(sp, r, r);
    const int iq = (int)q, ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp, c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = -s;
    if ((ic & 2) == 2) c = -c;
    return make_float2(c, s);
}

static __device__ __forceinline__ float2 rot_pair(float a, float b, float f, uint32_t pos) {
    const float2 cs = np_cos_sin(__fmul_rn((float)pos, f));
    // Round each product on its own, as NumPy does. nvcc never fuses these intrinsics.
    return make_float2(__fsub_rn(__fmul_rn(a, cs.x), __fmul_rn(b, cs.y)),
                       __fadd_rn(__fmul_rn(a, cs.y), __fmul_rn(b, cs.x)));
}

// SPLIT false rotates pairs (2i, 2i + 1), as Llama files expect. SPLIT true rotates (i, i + D/2), for Qwen.
// One thread per pair. Grid: x over heads * D / 2, y over rows.
template <bool SPLIT>
static __device__ __forceinline__ void rope(const float *q_in, float *q_out, const float *inv_freq, const uint32_t *pos, const RopeParams &p) {
    const uint32_t half_d = p.head_dim / 2, x = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (x >= p.n_heads * half_d) return;
    const uint32_t h = x / half_d, i = x % half_d, step = SPLIT ? half_d : 1;
    const size_t at = ((size_t)row * p.n_heads + h) * p.head_dim + (SPLIT ? i : 2 * i);
    const float2 r = rot_pair(q_in[at], q_in[at + step], inv_freq[i], pos[row]);
    q_out[at] = r.x;
    q_out[at + step] = r.y;
}
template <bool SPLIT, bool ROTATE = true>
static __device__ __forceinline__ void store(const float *k, const float *v, __half *k_cache, __half *v_cache, const float *inv_freq,
                                             const uint32_t *pos, const uint32_t *row_base, const RopeParams &p, uint32_t row_unit) {
    const uint32_t half_d = p.head_dim / 2, x = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (x >= p.n_heads * half_d) return;
    const uint32_t g = x / half_d, i = x % half_d, step = SPLIT ? half_d : 1, d = SPLIT ? i : 2 * i;
    const size_t src = ((size_t)row * p.n_heads + g) * p.head_dim + d;
    // A global Glimmer layer carries no position, so its K is stored as it is.
    const float2 r = ROTATE ? rot_pair(k[src], k[src + step], inv_freq[i], pos[row])
                            : make_float2(k[src], k[src + step]);
    const size_t dst = (size_t)row_base[row] * row_unit + (size_t)g * p.head_stride + d;
    k_cache[dst] = __float2half_rn(r.x);
    k_cache[dst + step] = __float2half_rn(r.y);
    v_cache[dst] = __float2half_rn(v[src]);
    v_cache[dst + step] = __float2half_rn(v[src + step]);
}
#define ROPE_KERNELS(SUFFIX, SPLIT)                                                                          \
    extern "C" __global__ __launch_bounds__(64) void rope_q##SUFFIX(const float *q_in, float *q_out,         \
        const float *inv_freq, const uint32_t *pos, RopeParams p, Consts) { rope<SPLIT>(q_in, q_out, inv_freq, pos, p); } \
    extern "C" __global__ __launch_bounds__(64) void kv_store##SUFFIX(const float *k, const float *v, __half *k_cache, \
        __half *v_cache, const float *inv_freq, const uint32_t *pos, const uint32_t *row_base, RopeParams p, uint32_t row_unit, Consts) { \
        store<SPLIT>(k, v, k_cache, v_cache, inv_freq, pos, row_base, p, row_unit); }
ROPE_KERNELS(, false)
ROPE_KERNELS(_split, true)
// Unrotated K/V, for the layers that carry no position. Same geometry as kv_store.
extern "C" __global__ __launch_bounds__(64) void kv_store_nope(const float *k, const float *v, __half *k_cache, __half *v_cache,
        const float *inv_freq, const uint32_t *pos, const uint32_t *row_base, RopeParams p, uint32_t row_unit, Consts) {
    store<false, false>(k, v, k_cache, v_cache, inv_freq, pos, row_base, p, row_unit);
}

// silu(gate) * up, one thread per 4 values.
extern "C" __global__ __launch_bounds__(256) void swiglu(const float4 *gate, const float4 *up, float4 *out, VecParams p, Consts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n / 4) return;
    const float4 g = gate[i], u = up[i];
    out[i] = make_float4(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y,
                         g.z / (1.0f + expf(-g.z)) * u.z, g.w / (1.0f + expf(-g.w)) * u.w);
}
// out[i] = a[i] * sigmoid(gate[i]), one thread per 4 values.
extern "C" __global__ __launch_bounds__(256) void sigmoid_mul(const float4 *a, const float4 *gate, float4 *out, VecParams p, Consts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n / 4) return;
    const float4 x = a[i], g = gate[i];
    out[i] = make_float4(x.x / (1.0f + expf(-g.x)), x.y / (1.0f + expf(-g.y)),
                         x.z / (1.0f + expf(-g.z)), x.w / (1.0f + expf(-g.w)));
}
// logits[i] = cap * tanh(logits[i] * scale / cap), or logits[i] *= scale when cap is 0.
// scale is in p.n_rows bits and cap in p.row_bytes bits. One thread per 4 values.
extern "C" __global__ __launch_bounds__(256) void logit_softcap(float4 *logits, VecParams p, Consts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n / 4) return;
    const float scale = __uint_as_float(p.n_rows), cap = __uint_as_float(p.row_bytes);
    const float4 v = logits[i];
    if (cap > 0.0f) {
        logits[i] = make_float4(cap * tanhf(v.x * scale / cap), cap * tanhf(v.y * scale / cap),
                                cap * tanhf(v.z * scale / cap), cap * tanhf(v.w * scale / cap));
    } else {
        logits[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
}
extern "C" __global__ __launch_bounds__(256) void add(const float4 *a, const float4 *b, float4 *out, VecParams p, Consts) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n / 4) return;
    const float4 u = a[i], v = b[i];
    out[i] = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
}

struct Best { float v; uint32_t i; };
// Ties go to the lower ID.
static __device__ __forceinline__ void better(Best &b, float v, uint32_t i) {
    if (v > b.v || (v == b.v && i < b.i)) { b.v = v; b.i = i; }
}
static __device__ __forceinline__ void warp_best(Best &b) {
    for (uint32_t o = 16; o > 0; o /= 2) {
        const float v = __shfl_xor_sync(0xFFFFFFFFu, b.v, o);
        const uint32_t i = __shfl_xor_sync(0xFFFFFFFFu, b.i, o);
        better(b, v, i);
    }
}
// One block of 1024 threads per row, one thread per 4 values at a time.
extern "C" __global__ __launch_bounds__(1024) void argmax(const float4 *logits, uint32_t *token, VecParams p, Consts) {
    __shared__ Best part[32];
    const uint32_t tid = threadIdx.x, n4 = p.n / 4;
    const float4 *z = logits + (size_t)blockIdx.x * n4;
    Best b = {-FLT_MAX, 0xFFFFFFFFu};
    for (uint32_t i = tid; i < n4; i += 1024) {
        const float4 v = z[i];
        better(b, v.x, 4 * i);
        better(b, v.y, 4 * i + 1);
        better(b, v.z, 4 * i + 2);
        better(b, v.w, 4 * i + 3);
    }
    warp_best(b);
    if (tid % 32 == 0) part[tid / 32] = b;
    __syncthreads();
    if (tid >= 32) return;
    b = part[tid];
    warp_best(b);
    if (tid == 0) token[blockIdx.x] = b.i;
}
