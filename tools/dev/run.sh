#!/usr/bin/env bash
# Enter the llama.blood ROCm dev container (GPU passthrough for Radeon 8060S / gfx1151).
#
# Usage:
#   tools/dev/run.sh                      # interactive shell, repo at /work
#   tools/dev/run.sh blood build ...     # run a command in the container
#
# Prereqs (host):
#   - Blood 0.0.25 toolchain at $HOME/.local/opt/blood-0.0.25
#     (tools/dev/setup-toolchain.sh installs it)
#   - Docker image rocm/dev-ubuntu-24.04:latest (or BLOOD_DEV_IMAGE=...)
#   - /dev/kfd + /dev/dri/renderD128 present; caller uid in the `render` group
#     (host ACL on the devices also works for the device owner uid)
#
# Notes:
#   - Runs as the caller's uid (1000:1000 here) with the host render GID added,
#     so build outputs in the mounted repo stay owned by the host user.
#   - $HOME/.cache/blood is mounted into the container so the Blood package
#     cache and std-archive are shared with host builds.
#   - The Blood toolchain is mounted read-only at /opt/blood.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TOOLCHAIN_DIR="${BLOOD_TOOLCHAIN_DIR:-$HOME/.local/opt/blood-0.0.25}"
IMAGE="${BLOOD_DEV_IMAGE:-rocm/dev-ubuntu-24.04:latest}"
UID_NUM="$(id -u)"
GID_NUM="$(id -g)"

if [[ ! -x "$TOOLCHAIN_DIR/blood" ]]; then
    echo "run.sh: no Blood toolchain at $TOOLCHAIN_DIR — run tools/dev/setup-toolchain.sh first" >&2
    exit 1
fi

# Host `render` group GID (device access for /dev/kfd, /dev/dri/renderD128).
RENDER_GID="$(getent group render | cut -d: -f3)"
GROUP_ARGS=()
[[ -n "$RENDER_GID" ]] && GROUP_ARGS+=(--group-add "$RENDER_GID")

TTY_ARGS=()
[[ -t 0 ]] && TTY_ARGS+=(-it)

exec docker run --rm "${TTY_ARGS[@]}" \
    --user "$UID_NUM:$GID_NUM" "${GROUP_ARGS[@]}" \
    --device /dev/kfd --device /dev/dri \
    -e HOME=/home/blooddev \
    -e "BLOOD_CC=${BLOOD_CC:-/opt/rocm/llvm/bin/clang}" \
    -v "$REPO:/work" \
    -v "$TOOLCHAIN_DIR:/opt/blood:ro" \
    -v "$HOME/.cache/blood:/home/blooddev/.cache/blood" \
    -w /work \
    "$IMAGE" "$@"