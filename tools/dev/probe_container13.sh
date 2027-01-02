#!/usr/bin/env bash
# Probe 13: diagnose the 4 differing halves in kv_store_n33/K — kernel vs float64-exact
# vs a float32-emulated reference (the kernel computes cos/sin and the rotation in f32).
set -euo pipefail
export PYTHONPATH=/work/.pylibs
python3 - <<'EOF'
import os
import sys

import numpy as np

sys.path.insert(0, "/work/tests")
from ref_numpy import rope

d = "/work/tests/fixtures_ops/kv_store_n33"
G, D, cap, n = 2, 128, 64, 33
dim = G * D
inv = (1.0 / (500000.0 ** (np.arange(D // 2) * 2.0 / D))).astype(np.float32)

k = np.fromfile(os.path.join(d, "k.bin"), np.float32).reshape(n, dim)
pos = np.fromfile(os.path.join(d, "pos.bin"), np.uint32)
row_base = np.fromfile(os.path.join(d, "row_base.bin"), np.uint32)
kc = np.fromfile(os.path.join(d, "kc_out.bin"), np.float16)

ref64 = rope(k.reshape(n, G, D).astype(np.float64), pos.astype(np.int64), inv).astype(np.float16)

# float32 emulation of the kernel: f32 angles, f32 cos/sin, f32 rotation
ang = (pos.astype(np.float32)[:, None] * inv[None, :]).astype(np.float32)
c32 = np.cos(ang).astype(np.float32)
s32 = np.sin(ang).astype(np.float32)
kf = k.reshape(n, G, D).astype(np.float32)
out32 = np.empty((n, G, D), np.float32)
half = D // 2
for i in range(half):
    a, b = kf[:, :, i], kf[:, :, i + half]
    ci, si = c32[:, i:i+1], s32[:, i:i+1]
    out32[:, :, i] = (a * ci - b * si).astype(np.float32)
    out32[:, :, i + half] = (a * si + b * ci).astype(np.float32)
ref32 = out32.astype(np.float16)

head_stride = cap * dim
got = np.empty((n, G, D), np.float16)
for i in range(n):
    for j in range(G):
        at = int(row_base[i]) + j * head_stride
        got[i, j] = kc[at:at + D]

bad64 = np.argwhere(got != ref64)
bad32 = np.argwhere(got != ref32)
print(f"kernel vs float64 ref: {len(bad64)} differ")
print(f"kernel vs float32 ref: {len(bad32)} differ")
for r, j, i in bad64[:8]:
    exact = rope(k.reshape(n, G, D).astype(np.float64)[r:r+1], pos[r:r+1].astype(np.int64), inv)[0, j, i]
    print(f"  row {r} head {j} dim {i}: pos={pos[r]} got={float(got[r,j,i]):.8g} "
          f"ref64={float(ref64[r,j,i]):.8g} ref32={float(ref32[r,j,i]):.8g} "
          f"exact64={exact:.10f} f32math={out32[r,j,i]:.10f} |exact|={abs(exact):.3g}")
EOF