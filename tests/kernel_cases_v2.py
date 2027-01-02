"""Weight, rotation, norm, and attention kernel checks: bash tests/py.sh tests/kernel_cases_v2.py

Weights are random block bytes, so every bit of every scale and code is used. The reference is the
`gguf` package's dequantization times X in f64. The relative error is the largest absolute error over
the largest absolute reference value. A case fails when gate1_run fails, when the output has the wrong
size, when any input, reference, output, or error is NaN or infinite, or when the relative error is
above 1e-3. Expect about 1e-6; above 1e-5 points to a bug, so those cases are marked with "HIGH".

  decode:  7 types x 7 widths x rows 1, 8, 16
  prefill: 7 types x rows 1, 65, 512 x output counts 96, 130, 1024, with the widths taken in turn
  embed:   6 types, random token IDs plus the first and the last row

Then the kernels of Qwen3 and Llama 3.1 8B, with the limits of tests/kernel_cases.py: a largest
absolute error of 1e-3, and exact halves for the KV cache.

  rope_q_split, kv_store_split, and the in-place Q/K norm: 16 heads, 8 KV heads, head size 128,
    1, 8, and 33 rows
  attention with 2 and with 4 query heads per KV head at head size 128, run by gate0_run:
    decode (prefix, tail, and merge) with 1, 8, and 16 rows, and prefill

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import GGMLQuantizationType, quants

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_numpy import rms_norm  # noqa: E402

TOL = 1e-3
HIGH = 1e-5
OFFSET = 64  # a nonzero, 32-byte aligned weight offset, like a real file has
WIDTHS = (1024, 2560, 3840, 4096, 5376, 9728, 12288)
# ggml type: name, bytes per block, weights per block
TYPES = {1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 8: ("Q8_0", 34, 32),
         12: ("Q4_K", 144, 256), 14: ("Q6_K", 210, 256), 30: ("BF16", 2, 1)}
rng = np.random.default_rng(1)


def halves(n, scale):
    """n random halves with size 0.2 to 1 times scale and a random sign, as bytes [n, 2]."""
    v = rng.uniform(0.2, 1, n) * scale * rng.choice([-1, 1], n)
    return v.astype("<f2").view(np.uint8).reshape(n, 2)


def make_weight(t, n_in, n_out):
    """Random weight bytes [n_out, row_bytes]."""
    _, size, per = TYPES[t]
    n = n_in // per * n_out
    if t == 1:
        b = (rng.standard_normal(n) * 0.05).astype("<f2").view(np.uint8)
    elif t == 30:
        b = ((rng.standard_normal(n) * 0.05).astype("<f4").view("<u4") >> 16).astype("<u2").view(np.uint8)
    else:
        b = rng.integers(0, 256, (n, size), dtype=np.uint8)
        if t in (2, 3, 8):
            b[:, :2] = halves(n, 0.01)
        if t == 3:
            b[:, 2:4] = halves(n, 0.05)
        if t == 12:
            b[:, :2], b[:, 2:4] = halves(n, 3e-4), halves(n, 3e-4)
        if t == 14:
            b[:, 208:] = halves(n, 3e-4)
    return b.reshape(n_out, -1)


def rel_err(got, ref):
    """Largest absolute error over largest absolute reference. Raises on NaN or infinity."""
    if got.shape != ref.shape:
        raise ValueError(f"output shape {got.shape}, want {ref.shape}")
    for name, a in (("reference", ref), ("output", got)):
        bad = int((~np.isfinite(a)).sum())
        if bad:
            raise ValueError(f"{bad} non-finite values in the {name}")
    top = float(np.abs(ref).max())
    err = float(np.abs(got.astype(np.float64) - ref).max()) / top if top > 0 else math.nan
    if not math.isfinite(err):
        raise ValueError(f"relative error is {err}")
    return err


def run_case(kernel, t, n_in, n_out, n):
    weight = make_weight(t, n_in, n_out)
    w = quants.dequantize(weight, GGMLQuantizationType(t)).astype(np.float64).reshape(n_out, n_in)
    if kernel == "embed":
        x = rng.integers(0, n_out, n).astype("<u4")
        x[0], x[-1] = 0, n_out - 1
        ref = w[x]
    else:
        x = rng.standard_normal((n, n_in)).astype("<f4")
        ref = x.astype(np.float64) @ w.T
    rows = n if kernel == "mul_mm_dec" else 1
    with tempfile.TemporaryDirectory() as d:  # a fresh directory, so no old out.bin can be read
        np.concatenate([np.full(OFFSET, 0xFF, np.uint8), weight.ravel()]).tofile(os.path.join(d, "weight.bin"))
        x.tofile(os.path.join(d, "x.bin"))
        np.array([rows, 24, 8, 128, OFFSET, t, n_in, n_out, weight.shape[1], n], "<u4").tofile(os.path.join(d, "params.bin"))
        r = subprocess.run(["./gate1_run", "kernel", kernel, d], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise ValueError(f"gate1_run exited {r.returncode}: {r.stderr.strip()[-300:]}")
        got = np.fromfile(os.path.join(d, "out.bin"), "<f4")
    if got.size != ref.size:
        raise ValueError(f"output has {got.size} values, want {ref.size}")
    return rel_err(got.reshape(ref.shape), ref)


def split_rope(x, pos, inv_freq):
    """x is [n, heads, D]; rotates pairs (i, i + D/2)."""
    angle = np.outer(pos, inv_freq).astype(np.float32)[:, None]
    c, s = np.cos(angle), np.sin(angle)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def run_dir(cmd, params, inputs, outputs):
    """Runs CMD on a fresh directory and returns the arrays named in outputs {file: dtype}."""
    with tempfile.TemporaryDirectory() as d:
        np.array(params, "<u4").tofile(os.path.join(d, "params.bin"))
        for name, arr in inputs.items():
            np.ascontiguousarray(arr).tofile(os.path.join(d, name))
        r = subprocess.run(cmd + [d], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise ValueError(f"{cmd[0]} exited {r.returncode}: {r.stderr.strip()[-300:]}")
        return [np.fromfile(os.path.join(d, name), dt) for name, dt in outputs.items()]


def abs_err(got, ref):
    if got.size != ref.size:
        raise ValueError(f"output has {got.size} values, want {ref.size}")
    if not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError("non-finite values")
    return float(np.abs(got.astype(np.float64) - ref.ravel()).max())


H, G, D = 16, 8, 128
INV_FREQ = (1.0 / 1e6 ** (np.arange(0, D, 2) / D)).astype("<f4")
CACHE = 3080  # slots per KV head


def slots(n):
    """n different positions, with the first, the second, and a far one when they fit."""
    edge = [3072] if n == 1 else [0, 1, 3072]
    rest = rng.choice(np.setdiff1d(np.arange(CACHE), edge), n - len(edge), replace=False)
    return np.concatenate([edge, rest]).astype("<u4")


def rope_q_split(n):
    q, pos = rng.standard_normal((n, H, D)).astype("<f4"), slots(n)
    got, = run_dir(["./gate1_run", "kernel", "rope_q_split"], [n, H, G, D, 0, 0, 0],
                   {"q.bin": q, "inv_freq.bin": INV_FREQ, "pos.bin": pos}, {"out.bin": "<f4"})
    return abs_err(got, split_rope(q, pos.astype(np.int64), INV_FREQ))


def kv_store_split(n):
    """Exact: returns 0, or raises. The binding is the second layer of two; the rest must stay as it was."""
    pos = slots(n)
    k, v = (rng.standard_normal((n, G, D)).astype("<f4") for _ in range(2))
    layer = G * CACHE * D
    caches = [np.full(2 * layer, fill, "<u2") for fill in (0x5A5A, 0x2A2A)]
    want = [c.copy().reshape(2, G, CACHE, D) for c in caches]
    for ref, x in zip(want, (split_rope(k, pos.astype(np.int64), INV_FREQ), v)):
        ref[1][:, pos] = x.astype("<f2").view("<u2").transpose(1, 0, 2)
    got = run_dir(["./gate1_run", "kernel", "kv_store_split"], [n, H, G, D, CACHE * D, 2 * layer, 4 * layer],
                  {"k.bin": k, "v.bin": v, "kc.bin": caches[0], "vc.bin": caches[1], "inv_freq.bin": INV_FREQ,
                   "pos.bin": pos, "row_base.bin": pos}, {"kc_out.bin": "<u2", "vc_out.bin": "<u2"})
    for name, a, ref in zip("KV", got, want):
        if a.size != ref.size:
            raise ValueError(f"{name} has {a.size} halves, want {ref.size}")
        bad = int((a != ref.ravel()).sum())
        if bad:
            raise ValueError(f"{bad} {name} halves differ")
    return 0.0


def rms_norm_heads(n):
    q, w = rng.standard_normal((n, H, D)).astype("<f4") * 2, rng.uniform(0.2, 3, D).astype("<f4")
    got, = run_dir(["./gate1_run", "kernel", "rms_norm_heads"], [n, H, G, D, np.float32(1e-6).view(np.uint32), 0, 0],
                   {"q.bin": q, "w.bin": w}, {"out.bin": "<f4"})
    return abs_err(got, rms_norm(q.astype(np.float64), w.astype(np.float64), 1e-6))


def halves_like(*shape):
    return rng.standard_normal(shape).astype("<f2")


def attend(q, k, v):
    """q [H, D] over k and v [G, N, D], each KV head serving H / G query heads."""
    r = len(q) // len(k)
    q = q.astype(np.float64).reshape(len(k), r, D)
    s = q @ k.astype(np.float64).transpose(0, 2, 1) / np.sqrt(D)
    w = np.exp(s - s.max(-1, keepdims=True))
    return (w / w.sum(-1, keepdims=True) @ v.astype(np.float64)).reshape(-1, D)


def attn_decode(r, b, prefix):
    """attn_prefix, attn_tail, and attn_merge. Slots past each length hold 100, so reading one shows."""
    h, cap, tail_cap = G * r, 1100, 320
    tails = np.array([[300, 1, 7, 64, 3, 100, 255, 50][a % 8] + a // 8 for a in range(b)], "<u4")
    q = rng.standard_normal((b, h, D)).astype("<f4")
    k, v = halves_like(G, cap, D), halves_like(G, cap, D)
    k[:, prefix:], v[:, prefix:] = 100, 100
    tk, tv = (np.full((b, 2, G, tail_cap, D), 100, "<f2") for _ in range(2))  # two layers, the second bound
    ref = np.zeros((b, h, D))
    for a, t in enumerate(int(x) for x in tails):
        tk[a, 1, :, :t], tv[a, 1, :, :t] = halves_like(G, t, D), halves_like(G, t, D)
        ref[a] = attend(q[a], *(np.concatenate([p[:, :prefix], x[a, 1, :, :t]], 1) for p, x in ((k, tk), (v, tv))))
    got, = run_dir(["./gate0_run", "kernel", "attn_tail"],
                   [b, h, G, D, prefix, cap, tail_cap, 2 * G * tail_cap * D, 2 * G * tail_cap * D, 0],
                   {"q.bin": q, "k.bin": k, "v.bin": v, "tk.bin": tk, "tv.bin": tv, "tail_len.bin": tails}, {"out.bin": "<f4"})
    return abs_err(got, ref)


def attn_prefill(r, n, pos0):
    h, cap = G * r, 1024
    q, k, v = rng.standard_normal((n, h, D)).astype("<f4"), halves_like(G, cap, D), halves_like(G, cap, D)
    k[:, pos0 + n:], v[:, pos0 + n:] = 100, 100
    ref = np.stack([attend(q[i], k[:, :pos0 + i + 1], v[:, :pos0 + i + 1]) for i in range(n)])
    got, = run_dir(["./gate0_run", "kernel", "attn_prefill"], [1, h, G, D, n, pos0, cap],
                   {"q.bin": q, "k.bin": k, "v.bin": v}, {"out.bin": "<f4"})
    return abs_err(got, ref)


def shape_cases():
    """(label, function, arguments) of every Qwen3 and 8B kernel case."""
    out = [(f"{f.__name__} n={n}", f, (n,)) for f in (rope_q_split, kv_store_split, rms_norm_heads) for n in (1, 8, 33)]
    for r in (2, 4):
        out += [(f"attn_decode R={r} D={D} rows={b:2} prefix={p}", attn_decode, (r, b, p))
                for b in (1, 8, 16) for p in (0, 1, 257, 1025)]
        out += [(f"attn_prefill R={r} D={D} n={n} pos0={p}", attn_prefill, (r, n, p))
                for n in (1, 8, 16, 33, 512) for p in (0, 512)]
    return out


def self_test():
    """The comparison must refuse a NaN, an infinity, and a wrong value."""
    ref = np.ones((2, 2))
    for v in (np.nan, np.inf):
        got = np.ones((2, 2), "<f4")
        got[1, 1] = v
        try:
            rel_err(got, ref)
        except ValueError:
            continue
        sys.exit(f"FAIL: rel_err accepted {v}")
    if not rel_err(np.full((2, 2), 1.01), ref) > TOL:
        sys.exit("FAIL: rel_err missed a wrong value")


def main():
    self_test()
    cases = [("mul_mm_dec", t, w, 512, n) for t in TYPES for w in WIDTHS for n in (1, 8, 16)]
    k = 0
    for t in TYPES:
        for n in (1, 65, 512):
            for n_out in (96, 130, 1024):
                cases.append(("mul_mm_pre", t, WIDTHS[k % len(WIDTHS)], n_out, n))
                k += 1
    cases += [("embed", t, 3072, 1000, 37) for t in TYPES if t != 3]
    bad, worst = 0, {}
    for kernel, t, n_in, n_out, n in cases:
        label = f"{kernel} {TYPES[t][0]:4} in={n_in:4} out={n_out:4} n={n:3}"
        try:
            err = run_case(kernel, t, n_in, n_out, n)
        except Exception as ex:
            print(f"FAIL {label}: {ex}")
            bad += 1
            continue
        ok = err <= TOL
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {label} rel_err={err:.2e}{' HIGH' if err > HIGH else ''}")
        if err >= worst.get(kernel, (-1.0, ""))[0]:
            worst[kernel] = (err, label)
    for kernel, (err, label) in worst.items():
        print(f"worst {kernel}: {err:.2e} ({label})")
    shapes, top = shape_cases(), 0.0
    for label, f, args in shapes:
        try:
            err = f(*args)
        except Exception as ex:
            print(f"FAIL {label}: {ex}")
            bad += 1
            continue
        bad += not err <= TOL
        top = max(top, err)
        print(f"{'ok  ' if err <= TOL else 'FAIL'} {label} abs_err={err:.2e}")
    print(f"worst rotation, norm, and attention: {top:.2e}")
    total = len(cases) + len(shapes)
    ok = bad == 0 and len(cases) == 216 and len(shapes) == 53 and len(worst) == 3
    print(f"kernel_cases_v2: {total - bad}/{total} cases:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
