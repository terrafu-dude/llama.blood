"""Debug: what weight->scale mapping does gguf Q6_K dequantize actually use?

Packs a 1x256 matrix with distinctive values using (a) ops_cases' validated packer and
(b) the faithful packer from tests/mm_cases.py, dequantizes with gguf, and prints the
per-position error pattern to reveal the true mapping.
"""
import sys
import numpy as np

sys.path.insert(0, "/work/.pylibs")
sys.path.insert(0, "/work/tests")
from gguf.quants import dequantize, GGMLQuantizationType
import ops_cases
import mm_cases

rng = np.random.default_rng(7)
n = 256
# distinctive weights: each position gets a unique value so we can trace where it lands
w = (np.arange(n, dtype=np.float32) / n - 0.5) * 4.0  # -2..2, unique per position
w = w.reshape(1, n)

for name, packer in [("ops", ops_cases.pack_q6_k), ("faithful", mm_cases.pack_q6_k)]:
    qb = packer(w.copy(), rng)
    W = dequantize(qb, GGMLQuantizationType.Q6_K).reshape(n)
    err = np.abs(W - w[0])
    print(f"== {name}: max_err={err.max():.4f} n_wrong(>0.05)={int((err > 0.05).sum())}")
    # show first 32 dequantized vs original
    print("  w  [:16]:", np.round(w[0, :16], 3))
    print("  W  [:16]:", np.round(W[:16], 3))
    # find where each original value landed: for position k, search W for nearest match
    if name == "faithful":
        # trace: which W position best matches w[0] = value v?
        for k in [0, 16, 32, 64, 96, 128, 160, 192, 224, 240, 255]:
            v = w[0, k]
            j = int(np.argmin(np.abs(W - v)))
            print(f"  w[{k}]={v:+.3f} -> nearest W[{j}]={W[j]:+.3f} (err {err[k]:.4f})")
        # per-16-weight sub-block max error — localizes a scale-mapping bug
        pe = err.reshape(16, 16).max(axis=1)
        print("  per-subblock max_err:", np.round(pe, 3))
        print("  W[128:144]:", np.round(W[128:144], 3))
        print("  w[128:144]:", np.round(w[0, 128:144], 3))