#!/usr/bin/env bash
# Probe 5: fp-contract default on HIP/clang, and whether CUDA rounding intrinsics exist anywhere in ROCm.
set -u
tmp=$(mktemp -d)
cat > "$tmp/b.cu" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void k(float* o, const float* a, const float* b) {
    o[threadIdx.x] = a[threadIdx.x] * b[threadIdx.x] + 1.0f;
}
EOF
for flags in "" "-ffp-contract=off" "-ffp-contract=fast"; do
  hipcc --offload-arch=gfx1151 -O2 $flags -x hip --cuda-device-only --hip-link "$tmp/b.cu" -o "$tmp/b.hsaco" 2>/dev/null
  echo "== flags='${flags}' =="
  /opt/rocm/llvm/bin/llvm-objdump -d "$tmp/b.hsaco" 2>/dev/null | grep -oE "v_(fmac|mad|mul|add)_f32[a-z0-9_]*" | sort | uniq -c
done
echo "==fmul_rn anywhere in rocm includes=="; grep -rln "fmul_rn\|fadd_rn\|fsub_rn" /opt/rocm/include 2>/dev/null | head -5
echo "==uint_as_float in device_functions=="; grep -n "__uint_as_float\|__float_as_uint" /opt/rocm/include/hip/amd_detail/amd_device_functions.h | head -6
echo "==float4 def location=="; grep -rln "struct float4\|make_float4" /opt/rocm/include/hip 2>/dev/null | head -4
rm -rf "$tmp"