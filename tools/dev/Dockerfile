# llama.blood ROCm dev environment — Radeon 8060S (gfx1151, Strix Halo).
#
# Base image: full ROCm 10.x SDK (hipcc, clang 24, rocminfo, rocm-smi, MIOpen,
# rocprofv3). Already present on the dev host; pin by digest for reproducibility:
#   rocm/dev-ubuntu-24.04@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86
#
# No extra layers are needed today:
#   - The Blood 0.0.25 toolchain is self-contained (glibc-only dynamic deps) and is
#     mounted from the host at /opt/blood (see tools/dev/setup-toolchain.sh).
#   - GPU access is via --device /dev/kfd --device /dev/dri + the host render GID;
#     the run script (tools/dev/run.sh) handles that, not the image.
#   - `git` is NOT in the image; clone/commit on the host, the repo is mounted.
#
# Build:  docker build -t llama-blood-dev tools/dev/
# Run:    tools/dev/run.sh            (interactive shell, repo at /work)
# Or see docs/DEV-ENV.md for the exact docker run invocation.
FROM rocm/dev-ubuntu-24.04:latest

LABEL org.opencontainers.image.title="llama.blood ROCm dev env" \
      org.opencontainers.image.description="ROCm 10.x dev container for llama.blood on gfx1151 (Radeon 8060S)" \
      gpu.arch="gfx1151"

# ROCm tools live in /opt/rocm/bin (on PATH for login shells via /etc/profile.d).
ENV PATH="/opt/rocm/bin:${PATH}"

# Blood's host compiler: the image's ROCm clang (24.x, satisfies Blood's Clang 16+
# requirement). Override with BLOOD_CC if a different clang is preferred.
ENV BLOOD_CC="/opt/rocm/llvm/bin/clang"