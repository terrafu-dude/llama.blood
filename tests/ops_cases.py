"""HIP ops parity: per-kernel NumPy parity for the ops group, no GGUF files needed.

Unlike kernel_cases.py (real models, the frozen gate0 cases), this suite feeds synthetic
inputs through the same `./gate0_run kernel NAME DIR` runner and compares against NumPy:
tests/ref_numpy.py for rms_norm/rope, and gguf.quants.dequantize as the independent
reference decoder for the quantized embeds (the hand-packed Q4_K/Q6_K block layouts are
validated against it too). TOL 1e-3 like kernel_cases.py; kv_store and argmax compare
exactly (half bits / first maximum), as there do.

Runs on whichever backend the bridge picks: CUDA, or HIP on gfx1151.

Usage: bash tests/py.sh tests/ops_cases.py
"""
import os
import shutil
import subprocess
import sys

import numpy as np
from gguf.quants import dequantize, GGMLQuantizationType

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ref_numpy import rms_norm, rope  # noqa: E402

RUN = os.path.join(ROOT, "gate0_run")
FIX = os.path.join(HERE, "fixtures_ops")
TOL = 1e-3
B, H, G, D = 1, 8, 2, 128  # shape words: batch, heads, KV heads, head dim

if not os.path.exists(RUN):
    raise SystemExit(f"{RUN} not found; run `blood build gate0.main --release -o gate0_run` first")

FAILURES = []


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def u32(a):
    return np.ascontiguousarray(a, dtype=np.uint32)


def run_case(name, kernel, words, files):
    """Write fixtures_ops/NAME/params.bin + files, run `gate0_run kernel KERNEL DIR`, return DIR."""
    d = os.path.join(FIX, name)
    os.makedirs(d, exist_ok=True)
    np.ascontiguousarray([B, H, G, D] + list(words), np.uint32).tofile(os.path.join(d, "params.bin"))
    for fn, arr in files.items():
        np.ascontiguousarray(arr).tofile(os.path.join(d, fn))
    r = subprocess.run([RUN, "kernel", kernel, d], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"{kernel} ({name}): gate0_run failed ({r.returncode}): {r.stderr.strip()[:300]}")
    return d


def get(d, fn, dtype):
    return np.fromfile(os.path.join(d, fn), dtype=np.dtype(dtype).newbyteorder("<"))


def check(name, path, want, tol=TOL):
    a = np.fromfile(path, dtype=np.float32).astype(np.float64)
    want = np.asarray(want, np.float64).ravel()
    if a.shape != want.shape:
        FAILURES.append(f"{name}: shape {a.shape} != {want.shape}")
        return
    if not np.isfinite(a).all():
        FAILURES.append(f"{name}: {int((~np.isfinite(a)).sum())} non-finite values")
        return
    err = float(np.abs(a - want).max()) if a.size else 0.0
    if err > tol:
        i = int(np.argmax(np.abs(a - want)))
        FAILURES.append(f"{name}: max_abs_err {err:.3e} at {i} (got {a[i]:.6f}, want {want[i]:.6f})")
    else:
        print(f"{name}: ok (max_abs_err {err:.3e} <= {tol:.0e})", flush=True)


def check_half(name, got, want):
    """Exact comparison of half bits, as kernel_cases.py's same_half does."""
    got = np.ascontiguousarray(got).view(np.uint16)
    want = np.ascontiguousarray(want).view(np.uint16)
    if got.size != want.size:
        FAILURES.append(f"{name}: size {got.size}, expected {want.size}")
        return
    bad = int((got != want).sum())
    if bad:
        i = int(np.argmax(got != want))
        FAILURES.append(f"{name}: {bad} of {want.size} halves differ (first at {i}: "
                        f"got {float(got[i].view(np.float16))}, want {float(want[i].view(np.float16))})")
    else:
        print(f"{name}: ok ({want.size} halves, exact)", flush=True)


# --- synthetic quantized weights -------------------------------------------------------------
# Each packer writes GGML block layouts by hand; the reference decode goes through
# gguf.quants.dequantize, so a wrong layout fails loudly instead of passing silently.

def pack_q4_0(w, rng):
    """18 B per 32: half scale d, 16 code bytes; value = (code - 8) * d."""
    w = w.reshape(-1, 32)
    d = (rng.random(len(w)) * 0.02 + 0.005).astype(np.float16)
    codes = np.clip(np.round(w / d.astype(np.float32)[:, None]) + 8, 0, 15).astype(np.uint8)
    q = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(len(w), 2), q], axis=1).ravel()


def pack_q8_0(w, rng):
    """34 B per 32: half scale d, 32 int8 codes; value = code * d."""
    w = w.reshape(-1, 32)
    d = (rng.random(len(w)) * 0.02 + 0.005).astype(np.float16)
    codes = np.clip(np.round(w / d.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return np.concatenate([d.view(np.uint8).reshape(len(w), 2), codes.view(np.uint8)], axis=1).ravel()


def pack_q4_k(w, rng):
    """144 B per 256: d, dmin (halves), 12 scale bytes, 128 code bytes.
    value = code * (d * ls) - (dmin * lm), ls/lm 6-bit per 32-weight sub-block."""
    w = w.reshape(-1, 256)
    d = (rng.random(len(w)) * 0.02 + 0.005).astype(np.float16)
    dmin = (rng.random(len(w)) * 0.01).astype(np.float16)
    ls = rng.integers(1, 63, size=(len(w), 8)).astype(np.uint8)
    lm = rng.integers(0, 63, size=(len(w), 8)).astype(np.uint8)
    sc = np.zeros((len(w), 12), dtype=np.uint8)
    sc[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    sc[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    sc[:, 8:12] = (ls[:, 4:8] & 15) | ((lm[:, 4:8] & 15) << 4)
    k = np.arange(256)
    de = d.astype(np.float32)[:, None] * ls[:, k // 32]   # effective scale per weight
    me = dmin.astype(np.float32)[:, None] * lm[:, k // 32]
    codes = np.clip(np.round((w + me) / de), 0, 15).astype(np.uint8)
    # weight k (sub-block j = k//32, r = k%32) lives at code byte (relative to the
    # 16-byte header) 32*(j//2) + 8*(r//8) + (r%8): low nibble when j is even, high when odd.
    j, r = k // 32, k % 32
    pos = 32 * (j // 2) + 8 * (r // 8) + (r % 8)
    lo_k, hi_k = k[j % 2 == 0], k[j % 2 == 1]
    q = np.zeros((len(w), 128), dtype=np.uint8)
    for b in range(len(w)):
        c = codes[b]
        q[b, pos[lo_k]] = c[lo_k]
        q[b, pos[hi_k]] |= c[hi_k] << 4
    return np.concatenate([d.view(np.uint8).reshape(len(w), 2),
                           dmin.view(np.uint8).reshape(len(w), 2), sc, q], axis=1).ravel()


def pack_q6_k(w, rng):
    """210 B per 256: 128 low bytes, 64 high bytes, 16 int8 scales, half d.
    value = (code - 32) * (d * scale); 6-bit code = 4 bits in the low byte + 2 in the high."""
    w = w.reshape(-1, 256)
    d = (rng.random(len(w)) * 0.02 + 0.005).astype(np.float16)
    scales = rng.integers(-127, 128, size=(len(w), 16)).astype(np.int8)
    scales = np.where(scales == 0, 1, scales).astype(np.int8)  # a zero scale would divide by zero
    k = np.arange(256)
    h, s = k // 128, (k % 128) // 32          # half of the block, sub-block
    part, t = (k % 32) // 8, k % 8
    lo_pos = 64 * h + 32 * (s & 1) + 8 * part + t
    hi_pos = 32 * h + 8 * part + t
    sc_idx = 8 * h + 2 * s + part // 2
    de = d.astype(np.float32)[:, None] * scales.astype(np.float32)[:, sc_idx]
    codes = np.clip(np.round(w / de) + 32, 0, 63).astype(np.uint8)
    lo = np.zeros((len(w), 128), dtype=np.uint8)
    hi = np.zeros((len(w), 64), dtype=np.uint8)
    for b in range(len(w)):
        c = codes[b]
        lo[b, lo_pos] = np.where(s < 2, c & 15, c >> 4)
        hi[b, hi_pos] = ((c >> 4) & 3) << (2 * s)   # 2 bits at position 2s of the byte
    return np.concatenate([lo, hi, scales.view(np.uint8),
                           d.view(np.uint8).reshape(len(w), 2)], axis=1).ravel()


def pack_f16(w, _rng):
    return np.ascontiguousarray(w).astype(np.float16).view(np.uint8).ravel()


def pack_bf16(w, _rng):
    return (np.ascontiguousarray(w).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).ravel()


EMBED_TYPES = [  # (kernel suffix, ggml type, packer)
    ("q4_0", 2, pack_q4_0),
    ("q4_K", 12, pack_q4_k),
    ("q6_K", 14, pack_q6_k),
    ("q8_0", 8, pack_q8_0),
    ("f16", 1, pack_f16),
    ("bf16", 30, pack_bf16),
]


def embed_cases():
    rng = np.random.default_rng(11)
    N_IN, N_OUT = 256, 300
    w = rng.normal(0, 0.5, (N_OUT, N_IN)).astype(np.float32)
    for suffix, ggml_type, pack in EMBED_TYPES:
        qb = pack(w, rng)
        row_bytes = len(qb) // N_OUT
        assert len(qb) == N_OUT * row_bytes, f"{suffix}: ragged rows"
        ref = dequantize(qb, GGMLQuantizationType(ggml_type)).reshape(N_OUT, N_IN).astype(np.float32)
        ns = (1, 8, 33) if suffix == "q4_0" else (8,)
        for n in ns:
            tokens = rng.integers(0, N_OUT, size=n).astype(np.uint32)
            d = run_case(f"embed_{suffix}_n{n}", "embed_raw",
                         [0, 0, ggml_type, N_IN, N_OUT, row_bytes, n],
                         {"w.bin": qb, "tokens.bin": u32(tokens)})
            check(f"embed_{suffix}_n{n}", os.path.join(d, "out.bin"), ref[tokens])


def rms_norm_cases():
    rng = np.random.default_rng(12)
    E = 512
    for n in (1, 7, 8, 33, 512):
        x = rng.normal(0, 2, (n, E)).astype(np.float32)
        w = (1.0 + 0.1 * rng.normal(0, 1, E)).astype(np.float32)
        eps = 1e-5
        d = run_case(f"rms_norm_n{n}", "rms_norm",
                     [n, E, int(np.float32(eps).view(np.uint32))],
                     {"x.bin": f32(x), "w.bin": f32(w)})
        check(f"rms_norm_n{n}", os.path.join(d, "out.bin"),
              rms_norm(x.astype(np.float64), w.astype(np.float64), eps))


def add_rms_norm_cases():
    rng = np.random.default_rng(13)
    E = 512
    for n in (1, 33):
        x = rng.normal(0, 1, (n, E)).astype(np.float32)
        res = rng.normal(0, 1, (n, E)).astype(np.float32)
        w = (1.0 + 0.1 * rng.normal(0, 1, E)).astype(np.float32)
        eps = 1e-5
        d = run_case(f"add_rms_norm_n{n}", "add_rms_norm",
                     [n, E, int(np.float32(eps).view(np.uint32))],
                     {"x.bin": f32(x), "res.bin": f32(res), "w.bin": f32(w)})
        xr = (x + res).astype(np.float32)  # one fp32 add, bit-exact on both sides
        check(f"add_rms_norm_n{n}/x_out", os.path.join(d, "x_out.bin"), xr, tol=0.0)
        check(f"add_rms_norm_n{n}/out", os.path.join(d, "out.bin"),
              rms_norm(xr.astype(np.float64), w.astype(np.float64), eps))


def rope_split(x, pos, inv):
    """rot_pairs over (i, i + D/2) instead of neighbours, as ops.cu's SPLIT kernels do.
    Mirrors ref_numpy.rope: dtype-preserving, float32 angles."""
    n, h, dim = x.shape
    half = dim // 2
    y = np.empty_like(x)
    angle = np.outer(pos, inv).astype(np.float32)[:, None]
    c, s = np.cos(angle), np.sin(angle)
    a, b = x[..., :half], x[..., half:]
    y[..., :half] = a * c - b * s
    y[..., half:] = a * s + b * c
    return y


def rope_cases():
    rng = np.random.default_rng(14)
    inv = (1.0 / (500000.0 ** (np.arange(D // 2) * 2.0 / D))).astype(np.float32)
    for split in (False, True):
        name = "rope_q_split" if split else "rope_q"
        for n in (1, 8, 33):
            x = rng.normal(0, 1, (n, H, D)).astype(np.float32)
            pos = rng.integers(0, 8192, n)
            pos[: min(4, n)] = [0, 1, 4095, 4096][: min(4, n)]
            d = run_case(f"{name}_n{n}", name, [n],
                         {"q.bin": f32(x), "inv_freq.bin": f32(inv), "pos.bin": u32(pos)})
            ref = rope_split(x, pos.astype(np.int64), inv) if split else \
                rope(x, pos.astype(np.int64), inv)
            check(f"{name}_n{n}", os.path.join(d, "out.bin"), ref)


def kv_store_cases():
    """kernel_cases.py's 'shared' layout: row_base = slot * dim, head_stride = cap * dim,
    cache = G * cap * dim halves per tensor. Slot i of row r lands at slot*dim + g*head_stride.
    The caches start filled (0x5A5A / 0x2A2A) and the whole cache compares exactly."""
    rng = np.random.default_rng(15)
    dim = G * D
    cap = 64
    inv = (1.0 / (500000.0 ** (np.arange(D // 2) * 2.0 / D))).astype(np.float32)
    cache_el = G * cap * dim
    for split in (False, True):
        name = "kv_store_split" if split else "kv_store"
        for n in (1, 8, 33):
            k = rng.normal(0, 1, (n, dim)).astype(np.float32)
            v = rng.normal(0, 1, (n, dim)).astype(np.float32)
            slot = np.arange(n, dtype=np.uint32)
            pos = rng.integers(0, cap, n).astype(np.uint32)
            row_base = (slot.astype(np.int64) * dim).astype(np.uint32)
            head_stride = cap * dim
            # float32 in, float32 rotation, half out: the kernel's np_cos_sin mirrors
            # NumPy's float32 cos/sin, so this compares bit-exactly (as kernel_cases.py does).
            krot = (rope_split(k.reshape(n, G, D), pos.astype(np.int64), inv) if split
                    else rope(k.reshape(n, G, D), pos.astype(np.int64), inv)).astype(np.float16)
            vh = v.reshape(n, G, D).astype(np.float16)
            kc = np.full(cache_el, 0x5A5A, np.uint16).view(np.float16)
            vc = np.full(cache_el, 0x2A2A, np.uint16).view(np.float16)
            k_ref, v_ref = kc.copy(), vc.copy()
            for i in range(n):
                for j in range(G):
                    at = int(row_base[i]) + j * head_stride
                    k_ref[at:at + D] = krot[i, j]
                    v_ref[at:at + D] = vh[i, j]
            d = run_case(f"{name}_n{n}", name,
                         [n, head_stride, 0, 0, 2 * cache_el],
                         {"k.bin": f32(k), "v.bin": f32(v),
                          "kc.bin": kc.view(np.uint16), "vc.bin": vc.view(np.uint16),
                          "inv_freq.bin": f32(inv), "pos.bin": u32(pos),
                          "row_base.bin": u32(row_base)})
            check_half(f"{name}_n{n}/K", get(d, "kc_out.bin", np.float16), k_ref)
            check_half(f"{name}_n{n}/V", get(d, "vc_out.bin", np.float16), v_ref)


def pair_cases():
    rng = np.random.default_rng(16)
    for kernel in ("swiglu", "add"):
        for count in (4, 1024, 65536):
            a = (rng.normal(0, 3, count)).astype(np.float32)
            b = (rng.normal(0, 3, count)).astype(np.float32)
            d = run_case(f"{kernel}_c{count}", kernel, [count, 1, 0], {"a.bin": f32(a), "b.bin": f32(b)})
            af, bf = a.astype(np.float64), b.astype(np.float64)
            ref = af / (1.0 + np.exp(-af)) * bf if kernel == "swiglu" else af + bf
            check(f"{kernel}_c{count}", os.path.join(d, "out.bin"), ref)


def argmax_cases():
    rng = np.random.default_rng(17)
    for vocab, n_rows in ((32000, 1), (4096, 8)):
        z = rng.normal(0, 4, (n_rows, vocab)).astype(np.float32)
        z[0, 100] = z[0, 200] = 50.0 if n_rows else 0.0   # tie: expect 100
        if n_rows > 1:
            z[1, 7] = z[1, 9] = 50.0                      # tie: expect 7
            z[2] = 0.0                                    # every ID ties: expect 0
        d = run_case(f"argmax_v{vocab}_r{n_rows}", "argmax", [n_rows, vocab], {"logits.bin": f32(z)})
        ref = np.argmax(z, axis=1).astype(np.uint32)     # first maximum, the lowest ID
        got = get(d, "out.bin", np.uint32)
        if not np.array_equal(got, ref):
            FAILURES.append(f"argmax_v{vocab}_r{n_rows}: {got.tolist()} != {ref.tolist()}")
        else:
            print(f"argmax_v{vocab}_r{n_rows}: ok (exact, ties -> lower id)", flush=True)


def main():
    shutil.rmtree(FIX, ignore_errors=True)
    embed_cases()
    rms_norm_cases()
    add_rms_norm_cases()
    rope_cases()
    kv_store_cases()
    pair_cases()
    argmax_cases()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES:")
        for f in FAILURES:
            print(" -", f)
        sys.exit(1)
    print("\nops parity: all cases pass")


if __name__ == "__main__":
    main()