#!/usr/bin/env bash
# Probe 8: dump actual assembly for default flags.
set -u
tmp=$(mktemp -d)
cat > "$tmp/b.cu" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void k(float* o, const float* a, const float* b) {
    o[threadIdx.x] = a[threadIdx.x] * b[threadIdx.x] + 1.0f;
}
EOF
hipcc --offload-arch=gfx1151 -O2 -x hip --cuda-device-only -S "$tmp/b.cu" -o "$tmp/b.s" 2>&1 | head -3
ls -l "$tmp"
echo "==grep fp instructions=="; grep -E "v_[a-z]+_f32|buffer_store|global_store" "$tmp/b.s" | head -15
echo "==all v_ ops=="; grep -oE "^\s+v_[a-z0-9_]+" "$tmp/b.s" | sort | uniq -c | head -20
rm -rf "$tmp"