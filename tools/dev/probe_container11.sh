#!/usr/bin/env bash
# Probe 11: gguf quantize/dequantize round-trip for the ops embed types + enum values.
set -euo pipefail
export PYTHONPATH=/work/.pylibs
python3 - <<'EOF'
import numpy as np
from gguf.quants import quantize, dequantize
from gguf.quants import GGMLQuantizationType as T
print("enum:", {n: int(v) for n, v in T.__members__.items() if n in
      ("F16", "BF16", "Q4_0", "Q4_1", "Q4_K", "Q6_K", "Q8_0")})
rng = np.random.default_rng(7)
for name in ("Q4_0", "Q4_K", "Q6_K", "Q8_0", "F16", "BF16"):
    qt = T[name]
    w = rng.normal(0, 0.5, 256).astype(np.float32)
    qb = quantize(w, qt)
    back = dequantize(qb, qt).astype(np.float32)
    err = float(np.abs(back - w).max())
    print(f"{name}: quant bytes={len(qb)} dtype={qb.dtype} max_err_vs_float={err:.4f}")
EOF