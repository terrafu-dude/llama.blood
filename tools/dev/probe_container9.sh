#!/usr/bin/env bash
# Probe 9: locate __shfl_xor definitions for basic types; test compiling the exact shuffle patterns.
set -u
echo "==where is __shfl_xor defined=="; grep -rln "__shfl_xor" /opt/rocm/include/hip /opt/rocm/lib/clang 2>/dev/null | head -10
echo "==definition sites=="; grep -rn "T __shfl_xor\|float __shfl_xor\|int __shfl_xor\|__SHFL_XOR\|define __shfl_xor" /opt/rocm/include/hip 2>/dev/null | head -10
tmp=$(mktemp -d)
cat > "$tmp/s.cu" <<'EOF'
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
struct Best { float v; unsigned i; };
static __device__ __forceinline__ float warp_sum(float v) {
    for (unsigned o = 16; o > 0; o /= 2) v += __shfl_xor(v, o, 32);
    return v;
}
static __device__ __forceinline__ void warp_best(Best &b) {
    for (unsigned o = 16; o > 0; o /= 2) {
        const float v = __shfl_xor(b.v, o, 32);
        const unsigned i = __shfl_xor(b.i, o, 32);
        if (v > b.v || (v == b.v && i < b.i)) { b.v = v; b.i = i; }
    }
}
extern "C" __global__ __launch_bounds__(256) void t1(const float *x, float *o) { o[threadIdx.x] = warp_sum(x[threadIdx.x]); }
extern "C" __global__ __launch_bounds__(1024) void t2(const float4 *z, unsigned *tok) {
    __shared__ Best part[32];
    unsigned tid = threadIdx.x;
    Best b = {-3.4e38f, 0xFFFFFFFFu};
    for (unsigned i = tid; i < 8; i += 1024) { float4 v = z[i]; if (v.x > b.v) { b.v = v.x; b.i = i; } }
    warp_best(b);
    if (tid % 32 == 0) part[tid / 32] = b;
    __syncthreads();
    if (tid >= 32) return;
    b = part[tid];
    warp_best(b);
    if (tid == 0) tok[blockIdx.x] = b.i;
}
extern "C" __global__ void t3(__half *h, float *f) {
    h[threadIdx.x] = __float2half_rn(f[threadIdx.x]);
    float x = __half2float(h[threadIdx.x]);
    x = __uint_as_float((unsigned)__float_as_uint(x) << 3);
    __shared__ float s[4];
    s[threadIdx.x % 4] = x;
    __syncthreads();
    f[threadIdx.x] = s[threadIdx.x % 4];
}
EOF
echo "==compile shuffle test=="; hipcc --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -Werror -x hip --cuda-device-only --hip-link "$tmp/s.cu" -o "$tmp/s.hsaco" 2>&1 | head -20 && ls -l "$tmp/s.hsaco" && echo SHUFFLE-OK
rm -rf "$tmp"