#!/usr/bin/env bash
# Probe 14 (T3 resume): rebuild fatbin WITH matmul.cu, rebuild gate0_run, re-run mm parity.
# Serial on purpose: the 17:42 OOM kill hit parallel compile/load; 44GB headroom now.
set -euxo pipefail
cd /work
bash tools/build_hip.sh
wc -c src/kernels/hip/kernels.hsaco
/opt/blood/blood build gate0.main --release -o gate0_run
PYTHONPATH=/work/.pylibs python3 tests/mm_cases.py