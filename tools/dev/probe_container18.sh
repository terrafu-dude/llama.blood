#!/usr/bin/env bash
# Probe 18 (T3 final verify): fresh full blood test + ops parity, capture and classify.
# Serial, single container session. Confirms the matmul port did not regress anything and
# that residual failures are the attention group (absent from this fatbin) only.
set -uo pipefail
cd /work
echo "=== blood check ==="
/opt/blood/blood check 2>&1 | grep -viE 'clang.cfg' | tail -5
echo "=== ops parity (regression guard) ==="
PYTHONPATH=/work/.pylibs python3 tests/ops_cases.py 2>&1 | tail -3
echo "=== full blood test --release ==="
/opt/blood/blood test --release > /work/tools/dev/test_log_t3_final.txt 2>&1
tail -1 /work/tools/dev/test_log_t3_final.txt
echo "=== failure classification ==="
echo "GpuError failures: $(grep -cE 'returned error bcpp.GpuError' /work/tools/dev/test_log_t3_final.txt)"
echo "assert failures:   $(grep -cE 'assert failed' /work/tools/dev/test_log_t3_final.txt)"
echo "failing test names:"
grep -E 'fail cases=' /work/tools/dev/test_log_t3_final.txt | sed -E 's/^ *fail cases=[0-9]+: blood failure: test //; s/ returned.*//; s/ returned.*//; s/ \(.*//' | sort -u
echo "=== done ==="