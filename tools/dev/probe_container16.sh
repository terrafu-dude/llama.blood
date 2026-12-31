#!/usr/bin/env bash
# Probe 16 (T3 resume): full blood test log captured for failure-classification.
set -euxo pipefail
cd /work
/opt/blood/blood test --release > /work/tools/dev/test_log_t3.txt 2>&1 || true
grep -c "fail cases" /work/tools/dev/test_log_t3.txt || true
grep "returned error" /work/tools/dev/test_log_t3.txt | grep -oE "bcpp\.[A-Za-z]+ \(tag [0-9]+\)" | sort | uniq -c
tail -1 /work/tools/dev/test_log_t3.txt