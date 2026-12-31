// Matmul: decode (r1/r8/r16) and prefill, all seven weight formats. The HIP port of
// ../cuda/matmul.cu — scalar fallback per the T3 decision in docs/amd-notes.md: the CUDA
// mma.sync.aligned.m16n8k16.f32.f16 PTX (tensor.cuh) has no AMD equivalent, and decode is
// bandwidth-bound on gfx1151, so correctness first. Same kernel names, argument order, block
// sizes and dispatch geometries as CUDA (src/enc_matmul.blood / enc_matmul_pre.blood compute
// them; the bc_kernel_contract table in src/hip_bridge.c checks them).
//
// Numerics: weights dequantize through T2's decode8 (float scales, integer nibble work — no
// bf16 arithmetic instructions anywhere), X is read as float, accumulation is float. CUDA
// rounds weights and X to half before its f32 MMA accumulate (a tensor-core requirement);
// this port is strictly closer to the float32 NumPy reference the parity suite uses.
//
// Determinism: every output (row, col) is a fixed 8-partial-sum decomposition — partial s
// covers 32-weight blocks b ≡ s (mod 8) in ascending block order, the eight partials are
// summed in ascending s. So mul_mm_dec_*_r1, _r8 and _r16 are bit-identical for every n_in
// (stronger than CUDA, which only guarantees that for its ≤256-thread kernels: q4_0/q4_1
// r8-512 diverges there). Reductions go through shared memory, never cross-wave shuffles,
// so the wave64 width cannot change results.
#include "common.cuh"

// ---------------------------------------------------------------------------
// Decode: one block per OUT outputs, M rows (the engine only calls r1 with 1 row,
// r8 with 8, r16 with 16 — MatmulPipes checks n_rows == shape.rows). Thread t maps to
//   col = t % OUT          output within the tile (weight row o0 + col)
//   s   = (t / OUT) % 8    partial-sum index
//   rg  = t / (OUT * 8)    row group; this thread owns rows [rg*RPT, rg*RPT + RPT)
// with RPT = M * OUT * 8 / THREADS rows per thread (1 for r1, 2 for r8-512, 4 for
// r8-256, 16 for r16 — exact for every instantiation). Each thread walks the blocks of
// its partial ascending, decoding 32 weights per block (4 × decode8) and folding them
// into RPT accumulators; the eight partials reduce through shared memory in ascending s.
// Grid: [n_out / OUT, 1, 1] — the encoder guarantees the divide, so no col guard.
// ---------------------------------------------------------------------------
template <class Q, uint32_t M, uint32_t OUT, uint32_t THREADS>
static __device__ __forceinline__ void mm_dec(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    constexpr uint32_t RPT = M * OUT * 8 / THREADS;
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid % OUT;
    const uint32_t s = (tid / OUT) % 8;
    const uint32_t rg = tid / (OUT * 8);
    const uint32_t o0 = blockIdx.x * OUT;
    const uint32_t blocks = p.n_in / 32;  // n_in % 256 == 0 by contract, so blocks % 8 == 0
    const uint8_t *wrow = w + (size_t)(o0 + col) * p.row_bytes;
    const float *xrow = x + (size_t)(rg * RPT) * p.n_in;  // first row this thread owns

    float acc[RPT];
#pragma unroll
    for (uint32_t i = 0; i < RPT; i++) acc[i] = 0.0f;

    for (uint32_t b = s; b < blocks; b += 8) {
        const uint32_t k0 = b * 32;
#pragma unroll
        for (uint32_t part = 0; part < 4; part++) {
            float v[8];
            Q::decode8(wrow, k0, part, v);
#pragma unroll
            for (uint32_t j = 0; j < 8; j++) {
#pragma unroll
                for (uint32_t i = 0; i < RPT; i++) acc[i] += v[j] * xrow[i * p.n_in + k0 + 8 * part + j];
            }
        }
    }

    __shared__ float red[8][OUT][M];
#pragma unroll
    for (uint32_t i = 0; i < RPT; i++) red[s][col][rg * RPT + i] = acc[i];
    __syncthreads();
    for (uint32_t e = tid; e < OUT * M; e += THREADS) {
        const uint32_t c2 = e / M, r2 = e % M;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t ss = 0; ss < 8; ss++) sum += red[ss][c2][r2];
        y[(size_t)r2 * p.n_out + o0 + c2] = sum;
    }
}

#define MM_DEC(NAME, Q, M, OUT, THREADS)                                                                      \
    extern "C" __global__ __launch_bounds__(THREADS) void NAME(const uint8_t *w, const float *x, float *y, \
                                                               MmParams p, Consts) {                        \
        mm_dec<Q, M, OUT, THREADS>(w, x, y, p);                                                             \
    }

MM_DEC(mul_mm_dec_q4_0_r1, Q4_0, 1, 16, 128)
MM_DEC(mul_mm_dec_q4_0_r8, Q4_0, 8, 16, 512)
MM_DEC(mul_mm_dec_q4_0_r16, Q4_0, 16, 32, 256)
MM_DEC(mul_mm_dec_q4_1_r1, Q4_1, 1, 16, 128)
MM_DEC(mul_mm_dec_q4_1_r8, Q4_1, 8, 16, 512)
MM_DEC(mul_mm_dec_q4_1_r16, Q4_1, 16, 32, 256)
MM_DEC(mul_mm_dec_q4_K_r1, Q4_K, 1, 16, 128)
MM_DEC(mul_mm_dec_q4_K_r8, Q4_K, 8, 16, 256)
MM_DEC(mul_mm_dec_q4_K_r16, Q4_K, 16, 32, 256)
MM_DEC(mul_mm_dec_q6_K_r1, Q6_K, 1, 16, 128)
MM_DEC(mul_mm_dec_q6_K_r8, Q6_K, 8, 16, 256)
MM_DEC(mul_mm_dec_q6_K_r16, Q6_K, 16, 32, 256)
MM_DEC(mul_mm_dec_q8_0_r1, Q8_0, 1, 16, 128)
MM_DEC(mul_mm_dec_q8_0_r8, Q8_0, 8, 16, 256)
MM_DEC(mul_mm_dec_q8_0_r16, Q8_0, 16, 32, 256)
MM_DEC(mul_mm_dec_f16_r1, F16, 1, 16, 128)
MM_DEC(mul_mm_dec_f16_r8, F16, 8, 16, 256)
MM_DEC(mul_mm_dec_f16_r16, F16, 16, 32, 256)
MM_DEC(mul_mm_dec_bf16_r1, BF16, 1, 16, 128)
MM_DEC(mul_mm_dec_bf16_r8, BF16, 8, 16, 256)
MM_DEC(mul_mm_dec_bf16_r16, BF16, 16, 32, 256)

// ---------------------------------------------------------------------------
// Prefill: block tile of 64 rows × 64 outputs, 256 threads (contract: block 256,
// grid [(n_out + 63) / 64, (n_rows + 63) / 64, 1]). Thread t maps to
//   col = t % 64           output within the tile
//   rg  = t / 64           row group; this thread owns rows [16*rg, 16*rg + 16)
// One thread per output: a full dot product over n_in, so no mma and no cross-thread
// reduction. X is staged to shared memory per 128-input run exactly like the CUDA kernel,
// with the same zero-padding semantics (rows past n_rows and inputs past n_in contribute
// zero). Tail columns (o >= n_out) clamp their weight-row read like CUDA does (min with
// n_out - 1) and skip the output write; tail 32-weight blocks are skipped whole, which is
// safe because n_in % 32 == 0 (block 32 formats) or % 256 == 0 (K formats) by contract, so
// every block that starts inside the row ends inside it too.
// ---------------------------------------------------------------------------
template <class Q>
static __device__ __forceinline__ void mm_pre(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    __shared__ float xs[64][128];
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid % 64;
    const uint32_t rg = tid / 64;
    const uint32_t o0 = blockIdx.x * 64;
    const uint32_t first = blockIdx.y * 64;
    const uint32_t o = o0 + col;
    const uint32_t oc = o < p.n_out ? o : p.n_out - 1;  // clamp like CUDA; writes guarded below
    const uint8_t *wrow = w + (size_t)oc * p.row_bytes;

    float acc[16];
#pragma unroll
    for (uint32_t i = 0; i < 16; i++) acc[i] = 0.0f;

    for (uint32_t c = 0; c * 128 < p.n_in; c++) {
        const uint32_t kbase = c * 128;
        // Stage 64 rows × 128 inputs; 2048 float4 slots, 8 per thread, no divergence.
#pragma unroll 8
        for (uint32_t e = tid; e < 64 * 32; e += 256) {
            const uint32_t r = e / 32, i4 = e % 32;
            const uint32_t k = kbase + i4 * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (first + r < p.n_rows) {
                if (k + 3 < p.n_in) {
                    v = *(const float4 *)(x + (size_t)(first + r) * p.n_in + k);
                } else {
                    float *vd = &v.x;
#pragma unroll
                    for (uint32_t j = 0; j < 4; j++)
                        if (k + j < p.n_in) vd[j] = x[(size_t)(first + r) * p.n_in + k + j];
                }
            }
            xs[r][i4 * 4] = v.x;
            xs[r][i4 * 4 + 1] = v.y;
            xs[r][i4 * 4 + 2] = v.z;
            xs[r][i4 * 4 + 3] = v.w;
        }
        __syncthreads();
        if (o < p.n_out) {
#pragma unroll
            for (uint32_t kb = 0; kb < 4; kb++) {
                const uint32_t k0 = kbase + 32 * kb;
                if (k0 >= p.n_in) break;  // partial last run (non-K formats with n_in % 128 != 0)
#pragma unroll
                for (uint32_t part = 0; part < 4; part++) {
                    float v[8];
                    Q::decode8(wrow, k0, part, v);
#pragma unroll
                    for (uint32_t j = 0; j < 8; j++) {
#pragma unroll
                        for (uint32_t i = 0; i < 16; i++)
                            acc[i] += v[j] * xs[16 * rg + i][32 * kb + 8 * part + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    const bool col_ok = o < p.n_out;
#pragma unroll
    for (uint32_t i = 0; i < 16; i++) {
        const uint32_t r = first + 16 * rg + i;
        if (col_ok && r < p.n_rows) y[(size_t)r * p.n_out + o] = acc[i];
    }
}

#define MM_PRE(NAME, Q)                                                                                       \
    extern "C" __global__ __launch_bounds__(256) void NAME(const uint8_t *w, const float *x, float *y,      \
                                                           MmParams p, Consts) {                            \
        mm_pre<Q>(w, x, y, p);                                                                              \
    }

MM_PRE(mul_mm_pre_q4_0, Q4_0)
MM_PRE(mul_mm_pre_q4_1, Q4_1)
MM_PRE(mul_mm_pre_q4_K, Q4_K)
MM_PRE(mul_mm_pre_q6_K, Q6_K)
MM_PRE(mul_mm_pre_q8_0, Q8_0)
MM_PRE(mul_mm_pre_f16, F16)
MM_PRE(mul_mm_pre_bf16, BF16)