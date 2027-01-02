#!/usr/bin/env bash
# Probe 3: do the CUDA intrinsics used by ops.cu/common.cuh exist in HIP?
set -u
INC=/opt/rocm/include
echo "==search in $INC=="; ls "$INC" | head -5
for sym in __fmul_rn __fadd_rn __fsub_rn __fdiv_rn __shfl_xor __shfl_xor_sync __launch_bounds __uint_as_float __ushort_as_half __float2half_rn __half2float __syncthreads __float_as_uint make_float4; do
  hit=$(grep -rlE "(^|[^A-Za-z_])$sym\b" "$INC/hip" 2>/dev/null | head -1)
  printf '%-20s %s\n' "$sym" "${hit:-MISSING}"
done
echo "==hip_fp16.h=="; ls "$INC/hip/hip_fp16.h" 2>&1
echo "==shuffle signature=="; grep -rn "__shfl_xor" "$INC/hip" 2>/dev/null | head -8
echo "==launch_bounds=="; grep -rn "launch_bounds" "$INC/hip" 2>/dev/null | head -5
echo "==half types=="; grep -rln "typedef.*__half\|struct __half" "$INC/hip" 2>/dev/null | head -5