#!/usr/bin/env bash
# Probe 6: real disassembly of the contraction probe.
set -u
tmp=$(mktemp -d)
cat > "$tmp/b.cu" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void k(float* o, const float* a, const float* b) {
    o[threadIdx.x] = a[threadIdx.x] * b[threadIdx.x] + 1.0f;
}
EOF
hipcc --offload-arch=gfx1151 -O2 -x hip --cuda-device-only --hip-link "$tmp/b.cu" -o "$tmp/b.hsaco" 2>/dev/null
echo "==sections=="; /opt/rocm/llvm/bin/llvm-objdump -h "$tmp/b.hsaco" 2>/dev/null | head -12
echo "==default disasm=="; /opt/rocm/llvm/bin/llvm-objdump -d "$tmp/b.hsaco" 2>&1 | head -40
hipcc --offload-arch=gfx1151 -O2 -ffp-contract=off -x hip --cuda-device-only --hip-link "$tmp/b.cu" -o "$tmp/b2.hsaco" 2>/dev/null
echo "==contract-off disasm=="; /opt/rocm/llvm/bin/llvm-objdump -d "$tmp/b2.hsaco" 2>&1 | head -40
rm -rf "$tmp"