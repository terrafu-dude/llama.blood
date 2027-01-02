#!/usr/bin/env bash
# Install the pinned Blood 0.0.25 toolchain (linux-x86_64) into ~/.local/opt/blood-0.0.25.
#
# The repo pins toolchain 0.0.25 in workspace.blood; 0.0.26 breaks the build
# (service_wiring entry-point check + lockfile refs) — do NOT install it here
# (deferred migration ticket T6, see docs/amd-strategy.md §4).
#
# Idempotent: skips download when the archive is already extracted and the
# binary reports 0.0.25. SHA-256 is the digest published with the GitHub
# release (verified 2026-12-30).
set -euo pipefail

VER="0.0.25"
HOST_ARCH="linux-x86_64"
SHA256="0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84"
REPO="anomalyco/blood"
DEST="${BLOOD_TOOLCHAIN_DIR:-$HOME/.local/opt/blood-${VER}}"
URL="https://github.com/${REPO}/releases/download/v${VER}/blood-${VER}-${HOST_ARCH}.tar.gz"

if [[ -x "$DEST/blood" ]] && "$DEST/blood" --version 2>/dev/null | grep -q "blood ${VER}"; then
    echo "Blood ${VER} already installed at $DEST"
    exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading blood-${VER}-${HOST_ARCH}.tar.gz ..."
curl -fsSL --proto '=https' --tlsv1.2 -o "$TMP/blood.tar.gz" "$URL"

ACTUAL="$(sha256sum "$TMP/blood.tar.gz" | cut -d' ' -f1)"
if [[ "$ACTUAL" != "$SHA256" ]]; then
    echo "setup-toolchain: SHA-256 mismatch! expected $SHA256, got $ACTUAL" >&2
    exit 1
fi
echo "SHA-256 verified: $ACTUAL"

mkdir -p "$DEST"
# The archive lays out bin/blood, bin/blood-dev, share/, std-store/ at top level.
tar -xzf "$TMP/blood.tar.gz" -C "$DEST"
chmod +x "$DEST/blood" "$DEST/blood-dev"

"$DEST/blood" --version
echo "Installed Blood ${VER} -> $DEST"