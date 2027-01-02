// Quantized matrix products Y = X * W^T on the tensor cores. Weights and X are rounded to halves, and sums
// stay float. See tensor.cuh for who holds what.
#include "tensor.cuh"

// What a warp needs for one run of CHUNK inputs: the weights of 16 * T outputs, and 8 * N rows of X.
template <class Q, uint32_t T, uint32_t N>
struct Run {
    Weights<Q> w[T][2];
    uint32_t x[8][N][2];
};

// Decode: M = 1, 8, or 16 rows of X. A block makes 16 * T outputs, and its warps take turns at the runs.
// Each warp asks for its next turn before it works on the current one, so the read is under way meanwhile.
// One row uses 4 warps with turns of 2 runs, because longer reads use the memory better. n_in is a multiple
// of 256. With 256 threads or fewer, run c always goes into sum c % 8, and the 8 sums are added in order.
// So a row gives the same bits alone as among 8 or 16 rows, and an agent the same tokens.
template <class Q, uint32_t M, uint32_t T, uint32_t THREADS>
static __device__ __forceinline__ void mul_mm_dec(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    constexpr uint32_t N = (M + 7) / 8, V = 4 * T * N, W = THREADS / 32, TURN = M == 1 ? 2 : 1, SUMS = W * TURN;
    __shared__ float part[SUMS][32 * V];
    const uint32_t tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
    const uint32_t o0 = blockIdx.x * 16 * T;

    const auto load = [&](Run<Q, T, N> &run, uint32_t c) {
#pragma unroll
        for (uint32_t i = 0; i < 2 * T; i++) run.w[i / 2][i % 2].load(w + (size_t)(o0 + 8 * i + g) * p.row_bytes, c, t);
#pragma unroll
        for (uint32_t i = 0; i < 8 * N; i++) {
            // With one row of X, 7 of the 8 columns repeat it, and nobody reads their sums.
            const uint32_t k = i / N, n = i % N, r = M == 1 ? 0 : 8 * n + g;
            const float4 v = *(const float4 *)(x + (size_t)r * p.n_in + c * CHUNK + Weights<Q>::at(k, t));
            run.x[k][n][0] = as_u32(__floats2half2_rn(v.x, v.z));
            run.x[k][n][1] = as_u32(__floats2half2_rn(v.y, v.w));
        }
    };
    float acc[TURN][T][N][4] = {};
    const uint32_t turns = p.n_in / (CHUNK * TURN);
    if (warp < turns) {
        Run<Q, T, N> now[TURN], next[TURN];
#pragma unroll
        for (uint32_t u = 0; u < TURN; u++) load(now[u], warp * TURN + u);
        for (uint32_t c = warp; c < turns; c += W) {
            if (c + W < turns) {
#pragma unroll
                for (uint32_t u = 0; u < TURN; u++) load(next[u], (c + W) * TURN + u);
            }
#pragma unroll
            for (uint32_t i = 0; i < 8 * T * TURN; i++) {
                const uint32_t u = i / (8 * T), k = i / T % 8, j = i % T;
                const Run<Q, T, N> &run = now[u];
                uint32_t a0, a1, a2, a3;
                run.w[j][0].pairs(k, &a0, &a2);
                run.w[j][1].pairs(k, &a1, &a3);
#pragma unroll
                for (uint32_t n = 0; n < N; n++) mma(acc[u][j][n], a0, a1, a2, a3, run.x[k][n][0], run.x[k][n][1]);
            }
#pragma unroll
            for (uint32_t u = 0; u < TURN; u++) now[u] = next[u];
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < V * TURN; i++) {
        part[warp * TURN + i / V][lane * V + i % V] = acc[i / V][i % V / (4 * N)][i / 4 % N][i % 4];
    }
    __syncthreads();
    for (uint32_t e = tid; e < 32 * V; e += THREADS) {
        const uint32_t i = e % V, ln = e / V;
        const uint32_t row = i / 4 % N * 8 + 2 * (ln % 4) + (i & 1), col = i / (4 * N) * 16 + ln / 4 + 8 * (i / 2 % 2);
        float s = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < SUMS; j++) s += part[j][e];
        if (row < M) y[(size_t)row * p.n_out + o0 + col] = s;
    }
}

// Prefill: 1 to 512 rows. A block covers 64 rows by 64 outputs, and a warp 32 rows by 16 outputs. In each
// round the block converts one run of X for all its warps.
#define PRE_R 64u        // rows of X per block, matches enc_matmul_pre.blood
#define PRE_O 64u        // outputs per block, matches enc_matmul_pre.blood
#define PRE_THREADS 256u // matches enc_matmul_pre.blood

template <class Q>
static __device__ __forceinline__ void mul_mm_pre(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    // Four inputs per element. The elements of a row are permuted, so that the reads of a warp spread over
    // the memory banks.
    __shared__ uint2 xs[PRE_R][CHUNK / 4];
    const uint32_t tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
    const uint32_t o0 = blockIdx.x * PRE_O + warp % 4 * 16, first = blockIdx.y * PRE_R, r0 = warp / 4 * 32;

    float acc[4][4] = {};
    for (uint32_t c = 0; c * CHUNK < p.n_in; c++) {
        // Rows past the end, and inputs past the end for the formats with blocks of 32, count as zero.
        Weights<Q> f[2];
        const bool in_ok = c * CHUNK + 32 * t < p.n_in;
        const uint32_t at = in_ok ? c : 0, lt = in_ok ? t : 0;
#pragma unroll
        for (uint32_t i = 0; i < 2; i++) f[i].load(w + (size_t)min(o0 + 8 * i + g, p.n_out - 1) * p.row_bytes, at, lt);
#pragma unroll
        for (uint32_t e = tid; e < PRE_R * CHUNK / 4; e += PRE_THREADS) {
            const uint32_t r = e / (CHUNK / 4), i = e % (CHUNK / 4), k = c * CHUNK + 4 * i;
            uint2 v = {0, 0};
            if (first + r < p.n_rows && k < p.n_in) {
                const float4 u = *(const float4 *)(x + (size_t)(first + r) * p.n_in + k);
                v = make_uint2(as_u32(__floats2half2_rn(u.x, u.z)), as_u32(__floats2half2_rn(u.y, u.w)));
            }
            xs[r][i ^ Weights<Q>::spread(r % 8)] = v;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            uint32_t a0, a1, a2, a3;
            f[0].pairs(k, &a0, &a2);
            f[1].pairs(k, &a1, &a3);
#pragma unroll
            for (uint32_t n = 0; n < 4; n++) {
                const uint2 b = xs[r0 + 8 * n + g][Weights<Q>::at(k, t) / 4 ^ Weights<Q>::spread(g)];
                mma(acc[n], a0, a1, a2, a3, b.x, b.y);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t i = 0; i < 16; i++) {
        const uint32_t row = first + r0 + i / 4 * 8 + 2 * t + (i & 1), col = o0 + g + 8 * (i / 2 % 2);
        if (row < p.n_rows && col < p.n_out) y[(size_t)row * p.n_out + col] = acc[i / 4][i % 4];
    }
}

#define MM_KERNEL(NAME, THREADS, CALL)                                                                       \
    extern "C" __global__ __launch_bounds__(THREADS) void NAME(const uint8_t *w, const float *x, float *y,   \
                                                               MmParams p, Consts) { CALL(w, x, y, p); }
// R8 is the thread count for 8 rows. A block makes 16 outputs, or 32 for 16 rows, as in enc_matmul.blood.
#define MM_KERNELS(NAME, Q, R8)                                                                              \
    MM_KERNEL(mul_mm_dec_##NAME##_r1, 128, (mul_mm_dec<Q, 1, 1, 128>)) \
    MM_KERNEL(mul_mm_dec_##NAME##_r8, R8, (mul_mm_dec<Q, 8, 1, R8>)) \
    MM_KERNEL(mul_mm_dec_##NAME##_r16, 256, (mul_mm_dec<Q, 16, 2, 256>)) \
    MM_KERNEL(mul_mm_pre_##NAME, PRE_THREADS, (mul_mm_pre<Q>))
MM_KERNELS(q4_0, Q4_0, 512)
MM_KERNELS(q4_1, Q4_1, 512)
MM_KERNELS(q4_K, Q4_K, 256)
MM_KERNELS(q6_K, Q6_K, 256)
MM_KERNELS(q8_0, Q8_0, 256)
MM_KERNELS(iq3_s, IQ3_S, 256)
MM_KERNELS(f16, F16, 256)
MM_KERNELS(bf16, BF16, 256)
