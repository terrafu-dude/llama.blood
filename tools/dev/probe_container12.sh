#!/usr/bin/env bash
# Probe 12: which types does gguf quantize support?
set -euo pipefail
export PYTHONPATH=/work/.pylibs
python3 - <<'EOF'
import numpy as np
from gguf.quants import quantize, dequantize
from gguf.quants import GGMLQuantizationType as T
rng = np.random.default_rng(7)
for name in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "F16", "BF16"):
    qt = T[name]
    w = rng.normal(0, 0.5, 256).astype(np.float32)
    try:
        qb = quantize(w, qt)
        back = dequantize(qb, qt).astype(np.float32)
        print(f"{name}: OK bytes={len(qb)} max_err={float(np.abs(back - w).max()):.4f}")
    except Exception as e:
        print(f"{name}: {type(e).__name__}")
EOF