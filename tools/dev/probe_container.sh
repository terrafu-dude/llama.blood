#!/usr/bin/env bash
# Probe the ROCm dev container: python, pip, hipcc, xxd, GPU devices.
set -u
echo "==os=="; head -2 /etc/os-release
echo "==python=="; python3 --version 2>&1; python3 -m pip --version 2>&1 | head -1
echo "==venv=="; python3 -m venv --help >/dev/null 2>&1 && echo venv-ok || echo venv-missing
echo "==hip=="; hipcc --version 2>&1 | tail -3
echo "==tools=="; for t in xxd od git curl wget; do printf '%s: %s\n' "$t" "$(command -v $t || echo missing)"; done
echo "==gpu=="; ls -l /dev/kfd /dev/dri/renderD128 2>&1
echo "==rocm=="; ls -d /opt/rocm* 2>/dev/null; ls /opt/rocm/lib/libamdhip64.so* 2>/dev/null | head -3
echo "==hsaco-arch-check=="; hipcc --version 2>&1 | grep -o "gfx[0-9a-z]*" | head -2 || true