#!/usr/bin/env bash
# T4 verification driver: run inside the blood-t4 container (repo at /work).
# Usage: bash tools/dev/t4_run.sh <step>
set -u
cd /work
export PYTHONPATH=/work/.pylibs
export HOME=/tmp
case "${1:-attn}" in
  attn)
    python3 tests/kernel_cases_attn.py > tools/dev/test_log_t4_attn.txt 2>&1
    echo "attn rc=$?"; tail -2 tools/dev/test_log_t4_attn.txt
    ;;
  mm)
    python3 tests/mm_cases.py > tools/dev/test_log_t4_mm.txt 2>&1
    echo "mm rc=$?"; tail -2 tools/dev/test_log_t4_mm.txt
    ;;
  ops)
    python3 tests/ops_cases.py > tools/dev/test_log_t4_ops.txt 2>&1
    echo "ops rc=$?"; tail -2 tools/dev/test_log_t4_ops.txt
    ;;
  check)
    /opt/blood/blood check 2>&1 | tail -2
    ;;
  test)
    /opt/blood/blood test --release > tools/dev/test_log_t4_blood.txt 2>&1
    echo "blood test rc=$?"; tail -4 tools/dev/test_log_t4_blood.txt
    ;;
  greedy)
    /opt/blood/blood build bcpp.main --release -o blood_cpp >/dev/null 2>&1 || { echo "blood_cpp build failed"; /opt/blood/blood build bcpp.main --release -o blood_cpp 2>&1 | tail -5; exit 1; }
    PYTHONPATH=/work/.pylibs python3 tests/check_greedy.py models/l32-1b-q4_0.gguf tests/expected/greedy_1b.json > tools/dev/test_log_t4_greedy.txt 2>&1
    echo "greedy rc=$?"; tail -3 tools/dev/test_log_t4_greedy.txt
    ;;
  *) echo "unknown step: $1" >&2; exit 2 ;;
esac