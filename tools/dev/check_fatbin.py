#!/usr/bin/env python3
"""Decode src/kernels/hip/kernels_fatbin.h and report what the embedded module contains."""
import re, sys, os

repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
path = os.path.join(repo, "src", "kernels", "hip", "kernels_fatbin.h")
data = open(path).read()
hexes = re.findall(r"0x([0-9a-fA-F]{2})", data)
b = bytes(int(h, 16) for h in hexes)
print("header:", path)
print("decoded bytes:", len(b))
print("magic:", b[:8])
# Kernel names follow the engine contract: mul_mm_{dec,pre}_<fmt>[_r<N>] plus the T2 ops.
MM = [f"mul_mm_dec_{f}_r{r}" for f in ("q4_0", "q4_1", "q4_K", "q6_K", "q8_0", "f16", "bf16") for r in (1, 8, 16)]
MM += [f"mul_mm_pre_{f}" for f in ("q4_0", "q4_1", "q4_K", "q6_K", "q8_0", "f16", "bf16")]
OPS = [b"rms_norm", b"embed", b"rope", b"kv_store", b"swiglu", b"argmax", b"add_rms_norm"]
# T4: the attention group — 16 prefix + 24 tail + 8 prefill + merge = 49 kernels.
ATTN = [f"attn_prefix_b{b}_r{r}_d{d}" for b in (1, 8) for r in (2, 3, 4, 8) for d in (64, 128)]
ATTN += [f"attn_tail_b{b}_r{r}_d{d}" for b in (1, 8, 16) for r in (2, 3, 4, 8) for d in (64, 128)]
ATTN += [f"attn_prefill_r{r}_d{d}" for r in (2, 3, 4, 8) for d in (64, 128)]
ATTN += ["attn_merge"]
missing = [n for n in MM + [o.decode() for o in OPS] + ATTN if n.encode() not in b]
for name in MM + [o.decode() for o in OPS] + ATTN:
    print(f"  contains {name}: {name.encode() in b}")
print("missing:", missing if missing else "none — all 28 matmul + ops + 49 attention kernels present")
# Module check: raw hsaco starts with \x7fELF; clang offload bundles start with
# "__CLANG_" and embed the ELF payload after the bundle header.
if b[:8] == b"__CLANG_":
    print("module: clang offload bundle (embedded ELF at", b.find(b"\x7fELF"), ")")
else:
    print("module: raw ELF" if b[:4] == b"\x7fELF" else "module: UNKNOWN MAGIC")