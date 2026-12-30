#!/usr/bin/env bash
# Probe 2: hipcc version, gfx1151 compile, hsaco emission, GPU visibility.
set -u
echo "==hipcc version=="; hipcc --version 2>&1 | head -4
tmp=$(mktemp -d)
cat > "$tmp/t.cu" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void k(float* x) { x[threadIdx.x] += 1.0f; }
extern "C" __global__ void named(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * 2.0f;
}
EOF
echo "==compile gfx1151 object=="; hipcc --offload-arch=gfx1151 -O2 -x hip -c "$tmp/t.cu" -o "$tmp/t.o" 2>&1 | head -5 && ls -l "$tmp/t.o" 2>/dev/null
echo "==cuda-device-only=="; hipcc --offload-arch=gfx1151 -O2 -x hip --cuda-device-only "$tmp/t.cu" -o "$tmp/dev.co" 2>&1 | head -5 && ls -l "$tmp/dev.co" 2>/dev/null
echo "==hip-link hsaco=="; hipcc --offload-arch=gfx1151 -O2 -x hip --cuda-device-only --hip-link "$tmp/t.cu" -o "$tmp/k.hsaco" 2>&1 | head -5 && ls -l "$tmp/k.hsaco" 2>/dev/null && file "$tmp/k.hsaco" 2>/dev/null
echo "==plain fatbin-style=="; hipcc --offload-arch=gfx1151 -O2 -x hip "$tmp/t.cu" -o "$tmp/k.fatbin" 2>&1 | head -5 && ls -l "$tmp/k.fatbin" 2>/dev/null
echo "==gpu smi=="; command -v rocm-smi >/dev/null && rocm-smi --showproductname 2>&1 | head -8 || echo no-rocm-smi
echo "==arch flags support=="; hipcc --help 2>&1 | grep -oE "offload-arch|hip-link|cuda-device-only|genco" | sort -u
rm -rf "$tmp"