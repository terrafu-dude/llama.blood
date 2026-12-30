#!/usr/bin/env bash
# Probe 7: emit assembly directly and count FMA vs mul+add.
set -u
tmp=$(mktemp -d)
cat > "$tmp/b.cu" <<'EOF'
#include <hip/hip_runtime.h>
__global__ void k(float* o, const float* a, const float* b) {
    o[threadIdx.x] = a[threadIdx.x] * b[threadIdx.x] + 1.0f;
}
EOF
for flags in "default" "-ffp-contract=off" "-ffp-contract=fast"; do
  f=""; [ "$flags" != "default" ] && f="$flags"
  hipcc --offload-arch=gfx1151 -O2 $f -x hip --cuda-device-only -S "$tmp/b.cu" -o "$tmp/b.s" 2>/dev/null
  echo "== $flags =="
  grep -cE "v_fmac_f32|v_mad_f32" "$tmp/b.s" || true
  grep -cE "v_mul_f32|v_add_f32" "$tmp/b.s" || true
done
rm -rf "$tmp"