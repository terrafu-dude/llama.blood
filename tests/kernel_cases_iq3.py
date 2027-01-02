"""IQ3_S weight kernel checks, for CUDA: bash tests/py.sh tests/kernel_cases_iq3.py

The same inputs, reference, and limits as tests/kernel_cases_v2.py: random block bytes, the `gguf`
package's dequantization times X in f64, and a largest relative error of 1e-3. This is a separate file
because Metal has no IQ3_S kernels, and kernel_cases_v2.py runs on both.

  grid:    src/kernels/cuda/iq3.cuh holds the same 512 entries as the `gguf` package
  codes:   one row per grid entry, through the embedding kernel, so each of the 512 is read on the GPU
  decode:  8 widths x rows 1, 8, 16
  prefill: rows 1, 65, 512 x output counts 96, 130, 1024, with the widths taken in turn
  embed:   random token IDs plus the first and the last row

Any failure exits nonzero. The last line is PASS or FAIL.
"""
import os
import re
import sys

import numpy as np
from gguf import GGMLQuantizationType, quants

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel_cases_v2 as v2  # noqa: E402

IQ3_S = int(GGMLQuantizationType.IQ3_S)
BLOCK = 110  # d (half), 64 low code bytes, 8 bytes of ninth bits, 32 sign bytes, 4 bytes of scales
WIDTHS = (256, 1024, 2560, 4096, 6656, 9728, 12288, 19968)  # 6656, 4096, and 19968 are Muse Glimmer's
HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src/kernels/cuda/iq3.cuh")

v2.TYPES[IQ3_S] = ("IQ3_S", BLOCK, 256)
random_weight = v2.make_weight


def make_weight(t, n_in, n_out):
    b = random_weight(t, n_in, n_out).reshape(-1, BLOCK)
    b[:, :2] = v2.halves(len(b), 3e-4)
    return b.reshape(n_out, -1)


def grid():
    quants.IQ3_S.init_grid()
    want = quants.IQ3_S.grid.reshape(512, 4).astype(np.uint32)
    with open(HEADER) as f:
        words = [int(w, 16) for w in re.findall(r"0x([0-9a-f]{8})u", f.read())]
    got = np.array(words, np.uint32)[:, None] >> np.array([0, 8, 16, 24], np.uint32) & 255
    if got.shape != want.shape or (got != want).any():
        raise ValueError("the grid in iq3.cuh differs from the gguf package")
    return 0.0


def codes(_t, n_in, n_out):
    """Row r uses grid entry r for all its codes, with random signs and scales."""
    b = make_weight(IQ3_S, n_in, n_out).reshape(n_out, -1, BLOCK)
    b[:, :, 2:66] = (np.arange(n_out) & 255)[:, None, None]
    b[:, :, 66:74] = np.where(np.arange(n_out) >= 256, 255, 0)[:, None, None]
    return b.reshape(n_out, -1)


def all_codes():
    v2.make_weight = codes
    try:
        # Rows 0 to 511 in order, so no entry is left out.
        choice, v2.rng = v2.rng, InOrder(v2.rng)
        return v2.run_case("embed", IQ3_S, 512, 512, 512)
    finally:
        v2.make_weight, v2.rng = make_weight, choice


class InOrder:
    """The generator, except that token IDs come out as 0, 1, 2, ..."""

    def __init__(self, rng):
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def integers(self, lo, hi, size, **kw):
        return np.arange(size) if np.ndim(size) == 0 and size == hi else self.rng.integers(lo, hi, size, **kw)


def main():
    v2.make_weight = make_weight
    cases = [("grid", grid), ("embed, every code", all_codes)]
    for n_in in WIDTHS:
        for rows in (1, 8, 16):
            cases.append((f"mul_mm_dec IQ3_S {n_in}x256 rows={rows}", lambda a=n_in, r=rows: v2.run_case("mul_mm_dec", IQ3_S, a, 256, r)))
    i = 0
    for rows in (1, 65, 512):
        for n_out in (96, 130, 1024):
            n_in = WIDTHS[i % len(WIDTHS)]
            i += 1
            cases.append((f"mul_mm_pre IQ3_S {n_in}x{n_out} rows={rows}", lambda a=n_in, o=n_out, r=rows: v2.run_case("mul_mm_pre", IQ3_S, a, o, r)))
    cases.append(("embed IQ3_S 6656x1000 rows=65", lambda: v2.run_case("embed", IQ3_S, 6656, 1000, 65)))
    passed, worst = 0, 0.0
    for name, run in cases:
        try:
            err = run()
        except (ValueError, OSError) as e:
            print(f"FAIL {name}: {e}")
            continue
        ok = err <= v2.TOL
        passed, worst = passed + ok, max(worst, err)
        print(f"{'ok  ' if ok else 'FAIL'} {name} rel_err={err:.2e}")
    good = passed == len(cases)
    print(f"kernel_cases_iq3: {passed}/{len(cases)} cases, worst {worst:.2e}: {'PASS' if good else 'FAIL'}")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
