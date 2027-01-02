#!/usr/bin/env bash
# Probe 4: vector types, bit-cast helpers, fp-contract default, shuffle builtin.
set -u
echo "==vector types=="; ls /opt/rocm/include/hip/amd_detail/hip_vector_types.h 2>&1
grep -n "make_float4\|make_float2" /opt/rocm/include/hip/amd_detail/hip_vector_types.h 2>/dev/null | head -4
echo "==uint_as_float def=="; grep -rn "__uint_as_float" /opt/rocm/include/hip/amd_detail/amd_hip_runtime.h /opt/rocm/include/hip/amd_detail/hip_vector_types.h 2>/dev/null | head -4
grep -rln "define __uint_as_float\|__uint_as_float(" /opt/rocm/include/hip 2>/dev/null | head -6
echo "==builtin_bit_cast test=="; tmp=$(mktemp -d)
cat > "$tmp/b.cu" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void k(float* o, const unsigned* u) {
    o[0] = __builtin_bit_cast(float, u[0]);
    float4 v = make_float4(1.f, 2.f, 3.f, 4.f);
    o[1] = v.z;
    int a = 3, b = 4;
    // contraction probe: with contract=fast this should become an FMA
    o[2] = (float)a * b + 1.0f;
}
EOF
hipcc --offload-arch=gfx1151 -O2 -x hip --cuda-device-only --hip-link "$tmp/b.cu" -o "$tmp/b.hsaco" 2>&1 | head -5 && echo compile-ok
echo "==contract=off variant=="; hipcc --offload-arch=gfx1151 -O2 -ffp-contract=off -x hip --cuda-device-only --hip-link "$tmp/b.cu" -o "$tmp/b2.hsaco" 2>&1 | head -3 && echo compile-ok2
echo "==disasm fmac=="; /opt/rocm/llvm/bin/llvm-objdump -d "$tmp/b.hsaco" 2>/dev/null | grep -cE "v_fmac|v_mad" ; echo "--- contract off:"; /opt/rocm/llvm/bin/llvm-objdump -d "$tmp/b2.hsaco" 2>/dev/null | grep -cE "v_fmac|v_mad"
echo "==shuffle int def=="; grep -rn "__shfl_xor" /opt/rocm/include/hip/amd_detail/amd_hip_runtime.h 2>/dev/null | head -6
rm -rf "$tmp"