"""HIP matmul parity: per-kernel NumPy parity for the 28 matmul kernels, no GGUF files needed.

Feeds synthetic packed weights through the `mul_mm_dec` / `mul_mm_pre_raw` gate0 runners and
compares against x @ dequantize(packed).T in float64, TOL 1e-3 like ops_cases.py. Fixtures:
gguf.quants.quantize for q4_0/q4_1/q8_0/f16/bf16 (the library quantizer — spec-correct by
construction; gguf-py has no quantizer for the K formats), ops_cases' hand packer for q4_K
(near-faithful, ~5e-6), and a faithful Q6_K packer local to this file (ops_cases' synthetic
one inflates |W| ~100x via code clipping, whose float32 matmul noise would swamp an absolute
tolerance). The r1/r8/r16 bit-identity check compares the float32
outputs exactly, as the kernels' fixed 8-partial-sum decomposition promises
(docs/amd-notes.md, T3 decision); CUDA only guarantees that for its <=256-thread kernels.

There are no per-kernel CUDA reference outputs in this repo (tests/expected/ holds end-to-end
token traces), so the NumPy reference is the parity gate, per the T3 ticket.

Runs on whichever backend the bridge picks: CUDA, or HIP on gfx1151.

Usage: bash tests/py.sh tests/mm_cases.py   (or, in the dev container:
       PYTHONPATH=/work/.pylibs python3 tests/mm_cases.py)
"""
import os
import shutil
import subprocess
import sys

import numpy as np
from gguf.quants import dequantize, quantize, GGMLQuantizationType

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ops_cases import pack_q4_k  # noqa: E402  (T2-validated Q4_K packer; near-faithful, ~5e-6)


def pack_q6_k(w, _rng):
    """Faithful Q6_K packing: W = dequantize(packed) ~= w.

    ops_cases' pack_q6_k uses random scales with code clipping, which inflates |W| ~100x and
    pushes float32 matmul noise past the absolute tolerance at output magnitudes ~1e3. This
    variant keeps the same (T2-validated) bit layout — 128 lo bytes, 64 hi bytes, 16 int8
    scales, half d, value = d * sc * (code - 32) — but computes scales/codes to reconstruct w:
    d = block max / (63*31) as float16, sc = ceil(sub_max / (d*31)) per 16-weight sub-block
    (sub-block m == weights [16m, 16m+15], matching dequantize's scales.reshape(n, 16, 16)),
    codes = round(w / (d*sc)) in [-32, 31] — error <= d*sc/2 ~ sub_max/62.
    """
    w2 = np.ascontiguousarray(w, np.float32).reshape(-1, 256)
    amax = np.abs(w2).max(axis=1)
    d = np.where(amax > 0, amax / (63.0 * 31.0), 2.0**-14).astype(np.float16)
    d32 = d.astype(np.float32)
    sub_max = np.abs(w2.reshape(-1, 16, 16)).max(axis=2)  # (n_blocks, 16)
    sc = np.ceil(sub_max / (d32[:, None] * 31.0)).clip(0, 127)
    sc = np.where(sc == 0, 1, sc).astype(np.int8)
    de = d32[:, None] * sc.astype(np.float32)  # effective scale per (block, sub-block)
    codes = np.clip(np.round(w2.reshape(-1, 16, 16) / de[:, :, None]), -32, 31)
    c6 = (codes + 32).astype(np.uint8).reshape(-1, 256)  # 6-bit code, 0..63
    k = np.arange(256)
    h, s = k // 128, (k % 128) // 32  # half of the block, sub-block pair
    part, t = (k % 32) // 8, k % 8
    lo_pos = 64 * h + 32 * (s & 1) + 8 * part + t
    hi_pos = 32 * h + 8 * part + t
    lo = np.zeros((len(w2), 128), dtype=np.uint8)
    hi = np.zeros((len(w2), 64), dtype=np.uint8)
    for b in range(len(w2)):
        c = c6[b]
        # lo byte: s<2 -> low nibble, s>=2 -> high nibble; s and s+2 share the byte.
        # The nibble always holds the code's LOW 4 bits (dequantize: q = ql | qh<<4, ql =
        # the 4-bit chunk); the hi byte carries the top 2 bits at position 2s.
        # hi byte: 2 bits of the 6-bit code at position 2s; all four s share the byte.
        lo_val = np.where(s < 2, c & 15, (c & 15) << 4)
        hi_val = ((c >> 4) & 3) << (2 * s)
        # OR, not assign: weights with different s share each byte's bits — plain assignment
        # overwrites them (the bug in ops_cases' synthetic packer; invisible there because the
        # embed test checks kernel==dequantize on identical bytes, never W ~= w).
        np.bitwise_or.at(lo[b], lo_pos, lo_val)
        np.bitwise_or.at(hi[b], hi_pos, hi_val)
    return np.concatenate([lo, hi, sc.view(np.uint8),
                           d.view(np.uint8).reshape(len(w2), 2)], axis=1).ravel()

RUN = os.path.join(ROOT, "gate0_run")
FIX = os.path.join(HERE, "fixtures_mm")
TOL = 1e-3
SHAPE = [1, 8, 2, 128]  # shape words for the prefill runner (rows unused there)

if not os.path.exists(RUN):
    raise SystemExit(f"{RUN} not found; run `blood build gate0.main --release -o gate0_run` first")

FAILURES = []

# (suffix, ggml type); K formats need n_in % 256 == 0, the others n_in % 32 == 0.
TYPES = [
    ("q4_0", 2), ("q4_1", 3), ("q4_K", 12), ("q6_K", 14),
    ("q8_0", 8), ("f16", 1), ("bf16", 30),
]
K_FORMATS = {"q4_K", "q6_K"}


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def pack(w, suffix, rng):
    """Packed weight bytes for one (n_out, n_in) float32 matrix, spec block layouts."""
    if suffix == "q4_K":
        return pack_q4_k(w, rng)
    if suffix == "q6_K":
        return pack_q6_k(w, rng)
    p = quantize(np.ascontiguousarray(w, np.float32), GGMLQuantizationType(_GT[suffix]))
    return np.ascontiguousarray(p).view(np.uint8).ravel()


_GT = {s: t for s, t in TYPES}


def run_mm_case(name, kernel, rows, words, files):
    """Write fixtures_mm/NAME/params.bin + files, run `gate0_run kernel KERNEL DIR`, return DIR.

    params.bin = [rows, 8, 2, 128] + words; for decode, word 0 (shape rows) must equal n_rows
    (MatmulPipes is built per row count), which is also words[6].
    """
    d = os.path.join(FIX, name)
    os.makedirs(d, exist_ok=True)
    np.ascontiguousarray([rows] + SHAPE[1:] + list(words), np.uint32).tofile(
        os.path.join(d, "params.bin"))
    for fn, arr in files.items():
        np.ascontiguousarray(arr).tofile(os.path.join(d, fn))
    r = subprocess.run([RUN, "kernel", kernel, d], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"{kernel} ({name}): gate0_run failed ({r.returncode}): {r.stderr.strip()[:300]}")
    return d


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


def check_bits(name, path_a, path_b, n):
    """Exact float32 bit equality of the first n outputs — the r1/r8/r16 identity claim."""
    a = np.fromfile(path_a, dtype=np.float32)[:n].view(np.uint32)
    b = np.fromfile(path_b, dtype=np.float32)[:n].view(np.uint32)
    if a.shape != b.shape:
        FAILURES.append(f"{name}: size {a.shape} != {b.shape}")
        return
    bad = int((a != b).sum())
    if bad:
        i = int(np.argmax(a != b))
        FAILURES.append(f"{name}: {bad} of {n} bits differ (first at {i})")
    else:
        print(f"{name}: ok ({n} outputs, bit-identical)", flush=True)


def make_weights(suffix, n_out, n_in, rng):
    """(packed bytes, row_bytes, dequantized float32 reference matrix)."""
    w = rng.normal(0, 0.5, (n_out, n_in)).astype(np.float32)
    qb = pack(w, suffix, rng)
    row_bytes = len(qb) // n_out
    assert len(qb) == n_out * row_bytes, f"{suffix}: ragged rows"
    W = dequantize(qb, GGMLQuantizationType(_GT[suffix])).reshape(n_out, n_in).astype(np.float32)
    if suffix == "q4_1":
        # New since T2 (no q4_1 embed coverage there): sanity-check the library quantizer
        # round-trip. Truncation error is <= d/2 per block; d and m round to float16, adding
        # <= 15*d*2^-11 (codes) + |m|*2^-11. A wrong layout would blow up far past this bound.
        blocks = w.reshape(-1, 32)
        d32 = (blocks.max(1) - blocks.min(1)) / 15.0
        bound = float((d32 * 0.51).max()) + float(np.abs(blocks.min(1)).max()) * 2**-11 + 1e-6
        err = float(np.abs(W - w).max())
        assert err <= bound, f"q4_1 round-trip error {err:.3e} > bound {bound:.3e} — packer suspect"
    if suffix == "q6_K":
        # Faithful-packer sanity: sc = ceil(sub_max/(d*31)) <= sub_max/(d*31) + 1, so the
        # per-element error is <= de/2 <= sub_max/62 + d/2 <= amax*(1/62 + 1/3782). A wrong
        # layout would misassociate scales and blow up at O(amax).
        amax = float(np.abs(w).max())
        bound = amax * 0.0166 + 1e-6
        err = float(np.abs(W - w).max())
        assert err <= bound, f"q6_K round-trip error {err:.3e} > bound {bound:.3e} — packer suspect"
    return qb, row_bytes, W


def dec_cases():
    """21 decode kernels: every type at rows 1/8/16 (n_in 512, n_out 64), plus two extras.

    The r1/r8/r16 runs of one (type, size) share x16, so their outputs must be bit-identical
    on the shared rows — checked per type below.
    """
    rng = np.random.default_rng(21)
    n_in, n_out = 512, 64
    for suffix, _ in TYPES:
        qb, row_bytes, W = make_weights(suffix, n_out, n_in, rng)
        x16 = rng.normal(0, 1, (16, n_in)).astype(np.float32)
        outs = {}
        for rows in (1, 8, 16):
            d = run_mm_case(f"dec_{suffix}_r{rows}", "mul_mm_dec", rows,
                            [0, 0, _GT[suffix], n_in, n_out, row_bytes, rows],
                            {"w.bin": qb, "x.bin": f32(x16[:rows])})
            name = f"dec_{suffix}_r{rows}"
            check(name, os.path.join(d, "out.bin"), x16[:rows].astype(np.float64) @ W.T.astype(np.float64))
            outs[rows] = d
        # r1 row 0 == r8 row 0 == r16 row 0, and r8[r] == r16[r] for r < 8 (bit-identical).
        check_bits(f"dec_{suffix}/r1_vs_r8", os.path.join(outs[1], "out.bin"),
                   os.path.join(outs[8], "out.bin"), n_out)
        check_bits(f"dec_{suffix}/r1_vs_r16", os.path.join(outs[1], "out.bin"),
                   os.path.join(outs[16], "out.bin"), n_out)
        check_bits(f"dec_{suffix}/r8_vs_r16", os.path.join(outs[8], "out.bin"),
                   os.path.join(outs[16], "out.bin"), 8 * n_out)

    # A larger decode: n_in 1024, n_out 128 (out_tile 32 for r16), rows 8.
    qb, row_bytes, W = make_weights("q4_0", 128, 1024, rng)
    x8 = rng.normal(0, 1, (8, 1024)).astype(np.float32)
    d = run_mm_case("dec_q4_0_big", "mul_mm_dec", 8, [0, 0, 2, 1024, 128, row_bytes, 8],
                    {"w.bin": qb, "x.bin": f32(x8)})
    check("dec_q4_0_big", os.path.join(d, "out.bin"),
          x8.astype(np.float64) @ W.T.astype(np.float64))

    # A minimal decode: n_in 256 (one block per partial), n_out 32, rows 16.
    qb, row_bytes, W = make_weights("bf16", 32, 256, rng)
    x16 = rng.normal(0, 1, (16, 256)).astype(np.float32)
    d = run_mm_case("dec_bf16_min", "mul_mm_dec", 16, [0, 0, 30, 256, 32, row_bytes, 16],
                    {"w.bin": qb, "x.bin": f32(x16)})
    check("dec_bf16_min", os.path.join(d, "out.bin"),
          x16.astype(np.float64) @ W.T.astype(np.float64))


def pre_cases():
    """7 prefill kernels: exact-tile case + tail case (rows 65, n_out 96, partial n_in run)
    per type, plus the min (1x32x1) and max (512 rows) shapes."""
    rng = np.random.default_rng(22)
    for suffix, _ in TYPES:
        n_in = 256  # multiple of 256 (K) and of 32 (others); exact 128-runs
        qb, row_bytes, W = make_weights(suffix, 64, n_in, rng)
        x = rng.normal(0, 1, (64, n_in)).astype(np.float32)
        d = run_mm_case(f"pre_{suffix}_tile", "mul_mm_pre_raw", 64,
                        [0, 0, _GT[suffix], n_in, 64, row_bytes, 64],
                        {"w.bin": qb, "x.bin": f32(x)})
        check(f"pre_{suffix}_tile", os.path.join(d, "out.bin"),
              x.astype(np.float64) @ W.T.astype(np.float64))

        # Tail case: 65 rows (partial row tile), n_out 96 (partial column tile + clamped
        # weight-row reads), and for non-K formats n_in 96 (partial 128-input run; 96 % 32 == 0).
        n_in2 = 256 if suffix in K_FORMATS else 96
        qb2, row_bytes2, W2 = make_weights(suffix, 96, n_in2, rng)
        x2 = rng.normal(0, 1, (65, n_in2)).astype(np.float32)
        d = run_mm_case(f"pre_{suffix}_tail", "mul_mm_pre_raw", 65,
                        [0, 0, _GT[suffix], n_in2, 96, row_bytes2, 65],
                        {"w.bin": qb2, "x.bin": f32(x2)})
        check(f"pre_{suffix}_tail", os.path.join(d, "out.bin"),
              x2.astype(np.float64) @ W2.T.astype(np.float64))

    # Minimum prefill: 1 row, n_in 32 (one 32-block, partial 128-run), n_out 1.
    qb, row_bytes, W = make_weights("q4_0", 1, 32, rng)
    x = rng.normal(0, 1, (1, 32)).astype(np.float32)
    d = run_mm_case("pre_q4_0_min", "mul_mm_pre_raw", 1, [0, 0, 2, 32, 1, row_bytes, 1],
                    {"w.bin": qb, "x.bin": f32(x)})
    check("pre_q4_0_min", os.path.join(d, "out.bin"), x.astype(np.float64) @ W.T.astype(np.float64))

    # Maximum prefill rows: 512 (the contract's cap), n_in 256, n_out 32.
    qb, row_bytes, W = make_weights("q4_0", 32, 256, rng)
    x = rng.normal(0, 1, (512, 256)).astype(np.float32)
    d = run_mm_case("pre_q4_0_rows512", "mul_mm_pre_raw", 512, [0, 0, 2, 256, 32, row_bytes, 512],
                    {"w.bin": qb, "x.bin": f32(x)})
    check("pre_q4_0_rows512", os.path.join(d, "out.bin"),
          x.astype(np.float64) @ W.T.astype(np.float64))


def main():
    shutil.rmtree(FIX, ignore_errors=True)
    dec_cases()
    pre_cases()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES:")
        for f in FAILURES:
            print(" -", f)
        sys.exit(1)
    print("\nmatmul parity: all cases pass")


if __name__ == "__main__":
    main()