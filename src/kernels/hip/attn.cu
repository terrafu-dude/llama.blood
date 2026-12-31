// HIP port of ../cuda/attn.cu — the attention group (T4, gfx1151).
//
// The CUDA kernels compute the QK^T scores and the PV product with tensor-core
// mma.sync PTX, which has no equivalent path on gfx1151, and the T4 ticket
// forbids tensor cores. As with T3's matmul port, every instantiation is
// rewritten in scalar f32: names, argument lists, grids, block sizes, memory
// layouts, and the part/merge contract are identical to the CUDA file, and the
// numerical semantics (streaming max/sum rescaling, empty parts as
// (-inf, 0), causal prefill, normalized prefill output) are preserved.
//
// attend() structure: one warp per query row (round-robin over the M = B*R
// rows), lanes splitting the D dims (D/32 = 2 or 4 dims per lane), the
// per-token score warp-reduced in a fixed butterfly order (warp_sum). A row's
// bits then depend only on (row, token range) — never on B, R, or the block
// size — so r1/r8/r16 and every R give identical bits per row, which is the
// property the CUDA comments promise and the parity suite asserts.
//
// Portable subset only: warp_sum/__shfl_xor (common.cuh), __half -> f32,
// expf, float2/float4. No shfl_sync, no tensor cores, no inline PTX.

#include "common.cuh"

#include <math.h>

/// CUDA attn.cu: local row -> global query row; (agent, head-within-group).
static __device__ __forceinline__ uint32_t attn_row(uint32_t r, uint32_t b, uint32_t heads) { return r % b * heads + r / b; }

static __device__ __forceinline__ uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }

/// Row r sees tokens [0, n).
struct SeenAll {
    uint32_t n;
    __device__ __forceinline__ uint32_t operator()(uint32_t /*r*/) const { return n; }
};

/// Prefill causality: a block of 8 tokens; the token i (r % 8) of the block sees
/// base + i + 1 tokens; tokens past `count` see nothing (CUDA SeenCausal, called
/// as seen(r % B) — the argument is the token index, not the row).
struct SeenCausal {
    uint32_t base, count;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const { return i < count ? base + i + 1 : 0u; }
};

/// Store one partial result: the lane's slice of o, plus (m, z) from lane 0
/// (CUDA StorePart). Empty parts write (-inf, 0) and zeros, as CUDA does.
struct StorePart {
    float *part_o;
    float2 *part_ms;
    uint32_t b, heads, d;
    __device__ __forceinline__ void operator()(uint32_t r, uint32_t lane, const float *o, uint32_t dper, float m, float z) const {
        const uint32_t row = attn_row(r, b, heads);
        float *out = part_o + (size_t)row * d;
        for (uint32_t e = 0; e < dper; e++) out[lane * dper + e] = o[e];
        if (lane == 0) part_ms[row] = make_float2(z > 0.0f ? m : -INFINITY, z);
    }
};

/// Store the normalized row (CUDA StoreOut); rows whose token is past `count`
/// are skipped entirely — the caller's output buffer is pre-zeroed there.
struct StoreOut {
    float *out;
    uint32_t count, heads, d;
    __device__ __forceinline__ void operator()(uint32_t r, uint32_t lane, const float *o, uint32_t dper, float, float z) const {
        if (r % 8 < count) {
            float *row = out + (size_t)attn_row(r, 8, heads) * d;
            for (uint32_t e = 0; e < dper; e++) row[lane * dper + e] = z > 0.0f ? o[e] / z : 0.0f;
        }
    }
};

/// Streaming-softmax attention over the tokens [0, seen(r % B)) of every row.
/// One warp per row, lanes split D. `seen` takes the token index r % B, exactly
/// like the CUDA attend (line "seen(r % B)"); `store` receives the row, the
/// lane, the lane's slice of o (dper values), m, and z.
template <uint32_t B, uint32_t R, uint32_t D, class Seen, class Store>
static __device__ __forceinline__ void attend_scalar(const float *q, const __half *k, const __half *v, uint32_t heads, float scale,
                                                      Seen seen_fn, Store store_fn) {
    constexpr uint32_t M = B * R;
    constexpr uint32_t dper = D / 32; // 2 (D=64) or 4 (D=128)
    const uint32_t warp = threadIdx.x / 32, W = blockDim.x / 32, lane = threadIdx.x % 32;
    for (uint32_t r = warp; r < M; r += W) {
        const uint32_t seen = seen_fn(r % B);
        const float *qr = q + (size_t)attn_row(r, B, heads) * D;
        float m = -INFINITY, z = 0.0f;
        float o[dper] = {};
        for (uint32_t j = 0; j < seen; j++) {
            const __half *kr = k + (size_t)j * D;
            float s = 0.0f;
            for (uint32_t e = 0; e < dper; e++) {
                const uint32_t d0 = lane * dper + e;
                s += qr[d0] * __half2float(kr[d0]);
            }
            s = warp_sum(s) * scale;
            const float m_new = fmaxf(m, s);
            const float f_old = expf(m - m_new); // m = -INFINITY on the first round -> 0
            const float f_new = expf(s - m_new); // s == m_new when m_new comes from s -> 1
            const __half *vr = v + (size_t)j * D;
            for (uint32_t e = 0; e < dper; e++) {
                const uint32_t d0 = lane * dper + e;
                o[e] = o[e] * f_old + f_new * __half2float(vr[d0]);
            }
            z = z * f_old + f_new;
            m = m_new;
        }
        store_fn(r, lane, o, dper, m, z);
    }
}

// Grid: (agent slices, KV heads, prefix chunks). Threads: D. Writes part blockIdx.z.
template <uint32_t B, uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_prefix(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                            const AttnParams &p, const Consts &c) {
    const uint32_t g = blockIdx.y, start = blockIdx.z * c.chunk;
    const uint32_t n = start < p.prefix_len ? umin(c.chunk, p.prefix_len - start) : 0u;
    const size_t row = (size_t)blockIdx.x * B * c.heads + g * R, out = (size_t)blockIdx.z * c.rows * c.heads + row;
    const size_t kv = ((size_t)g * p.prefix_cap + start) * D;
    const SeenAll seen = {n};
    const StorePart store = {part_o + out * D, part_ms + out, B, c.heads, D};
    attend_scalar<B, R, D>(q + row * D, k + kv, v + kv, c.heads, p.scale, seen, store);
}

// Grid: (KV heads, agents). Writes part p.n_prefix_parts.
#define TAIL_THREADS 128u // matches enc_attn_tail.blood
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_tail(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                          const AttnParams &p, const uint32_t *tail_len, const Consts &c) {
    const uint32_t g = blockIdx.x, a = blockIdx.y, n = tail_len[a];
    const size_t row = (size_t)a * c.heads + g * R, out = (size_t)p.n_prefix_parts * c.rows * c.heads + row;
    const size_t kv = (size_t)a * p.agent_stride + (size_t)g * p.tail_cap * D;
    const SeenAll seen = {n};
    const StorePart store = {part_o + out * D, part_ms + out, 1, c.heads, D};
    attend_scalar<1, R, D>(q + row * D, k + kv, v + kv, c.heads, p.scale, seen, store);
}

// Query i of a block of 8 sees the tokens up to its own. Queries past the last one see nothing.

// Grid: (KV heads, ceil(n / 8)). Threads: D.
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_prefill(const float *q, const __half *k, const __half *v, float *out, const AttnParams &p,
                                             uint32_t n, const Consts &c) {
    const uint32_t g = blockIdx.x, q0 = blockIdx.y * 8;
    if (q0 >= n) return;
    const uint32_t count = umin(8u, n - q0);
    const size_t row = ((size_t)q0 * c.heads + g * R) * D, kv = (size_t)g * p.prefix_cap * D;
    const SeenCausal seen = {p.pos0 + q0, count};
    const StoreOut store = {out + row, count, c.heads, D};
    attend_scalar<8, R, D>(q + row, k + kv, v + kv, c.heads, p.scale, seen, store);
}

#define ATTN_ARGS const float *q, const __half *k, const __half *v
#define ATTN_PREFIX(B, R, D)                                                                                 \
    extern "C" __global__ __launch_bounds__(D) void attn_prefix_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, Consts c) { attn_prefix<B, R, D>(q, k, v, part_o, part_ms, p, c); }
#define ATTN_TAIL(B, R, D)                                                                                   \
    extern "C" __global__ __launch_bounds__(TAIL_THREADS) void attn_tail_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, const uint32_t *tail_len, Consts c) { attn_tail<R, D>(q, k, v, part_o, part_ms, p, tail_len, c); }
#define ATTN_KERNELS(R, D)                                                                                   \
    ATTN_PREFIX(1, R, D)                                                                                     \
    ATTN_PREFIX(8, R, D)                                                                                     \
    ATTN_TAIL(1, R, D)                                                                                       \
    ATTN_TAIL(8, R, D)                                                                                       \
    ATTN_TAIL(16, R, D)                                                                                      \
    extern "C" __global__ __launch_bounds__(D) void attn_prefill_r##R##_d##D(ATTN_ARGS, float *out,          \
        AttnParams p, uint32_t n, Consts c) { attn_prefill<R, D>(q, k, v, out, p, n, c); }
ATTN_KERNELS(2, 64)
ATTN_KERNELS(2, 128)
ATTN_KERNELS(3, 64)
ATTN_KERNELS(3, 128)
ATTN_KERNELS(4, 64)
ATTN_KERNELS(4, 128)
ATTN_KERNELS(8, 64)
ATTN_KERNELS(8, 128)

// One block per query row, one thread per 4 output columns. Byte-for-byte the CUDA body.
extern "C" __global__ void attn_merge(const float4 *part_o, const float2 *part_ms, float4 *out, AttnParams p, Consts c) {
    const uint32_t row = blockIdx.x, col = threadIdx.x, rows = c.rows * c.heads, width = c.head_dim / 4;
    float top = -FLT_MAX;
    for (uint32_t i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[(size_t)i * rows + row];
        if (mz.y > 0.0f) top = fmaxf(top, mz.x);
    }
    float4 o = {0.0f, 0.0f, 0.0f, 0.0f};
    float z = 0.0f;
    for (uint32_t i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[(size_t)i * rows + row];
        if (!(mz.y > 0.0f)) continue;
        const float f = expf(mz.x - top);
        const float4 x = part_o[((size_t)i * rows + row) * width + col];
        o.x += f * x.x; o.y += f * x.y; o.z += f * x.z; o.w += f * x.w;
        z += f * mz.y;
    }
    const float inv = z > 0.0f ? 1.0f / z : 0.0f;
    out[(size_t)row * width + col] = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
}