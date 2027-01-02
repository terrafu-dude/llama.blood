#!/usr/bin/env bash
# Probe 17 (T3 verify): run one failing engine test + one matmul-only test in-container,
# capture full output to classify the residual failures (attn-group vs matmul).
set -uo pipefail
cd /work
echo "=== A: engine test needing attn (debug_forward on 1B) ==="
/opt/blood/blood test 'bcpp.debug_forward on 1B gives finite outputs of the right size' --engine native --release 2>&1 | tail -20
echo "=== B: matmul-only gate0 runner sanity (dec q4_0 r1) ==="
ls tests/fixtures_mm/dec_q4_0_r1/ 2>&1
echo "=== C: confirm attn kernels absent, matmul present in the built gate0_run ==="
strings gate0_run 2>/dev/null | grep -E "attn_prefix|mul_mm_dec_q4_0_r1" | sort -u | head
echo "=== done ==="