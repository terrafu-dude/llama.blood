#!/usr/bin/env bash
# Probe 15 (T3 resume): full blood test regression with matmul kernels in the fatbin.
set -euxo pipefail
cd /work
/opt/blood/blood check
/opt/blood/blood test --release 2>&1 | tail -40