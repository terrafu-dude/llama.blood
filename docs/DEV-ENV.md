# DEV-ENV: Blood toolchain + ROCm GPU dev environment (Radeon 8060S / gfx1151)

Verified 2026-12-30 on the dev host (32-core x86_64, 122 GB RAM, kernel 7.0.0-56-generic,
Radeon 8060S = gfx1151 Strix Halo APU). Branch: `amd/hip-port`.

## Choice: ROCm dev container (no host ROCm install)

The host has **no ROCm installed** and none was added. GPU access is via a container with
`--device /dev/kfd --device /dev/dri`:

- Host devices exist and are ACL-granted to the dev user: `/dev/kfd`, `/dev/dri/renderD128`
  (group `render`, GID 990 on this host; `user:david:rw-` ACLs on both nodes).
- Base image: `rocm/dev-ubuntu-24.04:latest` (already on the host; ROCm 10.2 / TheRock build,
  HIP 7.17, clang 24, `rocm-smi`, `rocminfo`, `hipcc`, MIOpen, rocprofv3).
  Digest pinned in `tools/dev/Dockerfile`:
  `rocm/dev-ubuntu-24.04@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86`
- Container runs as the caller's uid (`1000:1000`) with the host `render` GID added
  (`--group-add 990`, resolved dynamically by `run.sh` via `getent group render`).
  Docker recreates the device nodes inside the container without host ACLs, so the
  render-GID membership (mode `crw-rw----`, group `rw`) is what grants access.
- A host ROCm install was rejected: it would add a system-wide package set (constraint:
  document or avoid), conflict with the container-based workflow the other GPU services
  already use, and is unnecessary — the container sees the GPU fine.

Running services were not touched (`local-llama` / Lemonade on :8001 kept running; the dev
container does GPU enumeration only — `rocm-smi`/`rocminfo`/build use no VRAM allocations
beyond trivial; no large model loads were performed).

## System changes made (all user-level, nothing system-wide)

1. **Blood 0.0.25 toolchain** installed at `~/.local/opt/blood-0.0.25/` (~700 MB):
   official `blood-0.0.25-linux-x86_64.tar.gz` from the `anomalyco/blood` GitHub release
   `v0.0.25`, SHA-256 `0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84`
   (the digest published with the release). Install script: `tools/dev/setup-toolchain.sh`
   (idempotent, verifies the SHA). The binary is self-contained except glibc.
2. Docker image `rocm/dev-ubuntu-24.04:latest` — **already present** on the host, not pulled.
3. Nothing else. No apt installs, no `/opt/rocm` on the host.

### Toolchain pin: 0.0.25, not 0.0.26

`workspace.blood` pins `toolchain: "0.0.25"`. 0.0.26 breaks this repo in two places
(new `service_wiring` check refuses `bcpp.main` as a non-root entry with `needs`;
lockfile refs need `blood pkg update`). Migration is deferred ticket **T6**
(`docs/amd-strategy.md` §4, §6). Do not install 0.0.26 for this repo.

## Host build (no GPU needed)

```bash
tools/dev/setup-toolchain.sh                                  # one-time
cd /home/david/code/llama.blood
export PATH="$HOME/.local/opt/blood-0.0.25:$PATH"
blood pkg fetch            # -> "pkg: 6 verified dependencies"
blood build bcpp.main --release -o blood_cpp
./blood_cpp selfcheck      # -> error: no NVIDIA driver found (cannot load libcuda.so.1)
```

Verified 2026-12-30:

- `blood pkg fetch`: 6 verified dependencies (package.lock).
- `blood build bcpp.main --release -o blood_cpp`: ok; `blood_cpp` 1,444,288 bytes
  (host clang/glibc 2.43). The README's `~1.3 MB` refers to the container/glibc-2.39
  build (see below); both are the same program.
- `./blood_cpp selfcheck` (no GPU backend present yet): exits 1 with the clean message
  `error: no NVIDIA driver found (cannot load libcuda.so.1)` — graceful, no crash.
  This is the expected state until the HIP bridge lands (ticket T1).

Note: `-o blood_cpp` is required — without it the output is named `bcpp` after the
package entry (README line 56 uses the explicit `-o`).

## GPU dev container

Canonical entry point:

```bash
tools/dev/run.sh                                  # interactive shell, repo at /work
tools/dev/run.sh /opt/blood/blood build bcpp.main --release -o blood_cpp
```

`run.sh` mounts: repo → `/work` (rw), toolchain → `/opt/blood` (ro),
`~/.cache/blood` → `/home/blooddev/.cache/blood` (shared package/std cache),
passes `/dev/kfd` + `/dev/dri`, runs as caller uid + render GID, sets
`BLOOD_CC=/opt/rocm/llvm/bin/clang` (override: `BLOOD_CC=... tools/dev/run.sh ...`).

Equivalent raw invocation (verified 2026-12-30):

```bash
docker run --rm -it \
  --user 1000:1000 --group-add 990 \
  --device /dev/kfd --device /dev/dri \
  -e HOME=/home/blooddev \
  -e BLOOD_CC=/opt/rocm/llvm/bin/clang \
  -v "$PWD":/work \
  -v "$HOME/.local/opt/blood-0.0.25":/opt/blood:ro \
  -v "$HOME/.cache/blood":/home/blooddev/.cache/blood \
  -w /work rocm/dev-ubuntu-24.04:latest bash -l
```

### GPU verification (inside the container)

```
rocm-smi --showproductname   -> Card: AMD Radeon 8060S Graphics, SKU STRXLGEN,
                                GFX Version: gfx1151          (rocm-smi is deprecated
                                in ROCm 10.1; amd-smi/rocminfo are the successors)
rocminfo                     -> Agent: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S,
                                ROCk module loaded, VMM Support: YES
```

### Build + selfcheck inside the container (verified)

```bash
/opt/blood/blood pkg fetch                            # 6 verified dependencies
BLOOD_CC=/opt/rocm/llvm/bin/clang \
  /opt/blood/blood build bcpp.main --release -o blood_cpp
./blood_cpp --version                                # blood_cpp 1.0.0
./blood_cpp selfcheck                               # clean "no NVIDIA driver" error (exit 1)
```

Verified 2026-12-30: build ok, `blood_cpp` 1,324,552 bytes (~1.3 MB, matches the
audit/README figure), `--version` runs, `selfcheck` reports the graceful no-backend
error. (The HIP bridge does not exist yet — `selfcheck` only knows the CUDA/Metal
backends; GPU-visible HIP behavior is ticket T1's acceptance criterion.)

### Container caveats

- **`BLOOD_CC` is required** (or `clang` on PATH): Blood's emit step shells out to a
  host clang; the image only ships it at `/opt/rocm/llvm/bin/clang` (amdclang 24.x,
  satisfies Blood's Clang 16+ requirement). Harmless warning: `cannot verify Clang
  configuration file .../clang.cfg; treating default config as unverified`.
- **glibc split**: a `blood_cpp` built on the host (glibc 2.43) does **not** run in the
  container (glibc 2.39: `GLIBC_2.42 not found`); a container-built binary runs on both.
  Build inside the container when the artifact must run there.
- `git` is not in the image — do repo operations on the host; the repo is mounted.
- `~/.cache/blood` is shared host↔container; concurrent `blood` runs take the same
  workspace locks (`~/.cache/blood/v1/locks`), so avoid building both places at once.
- Image is large (32.7 GB, full ROCm SDK). For a leaner future image, a
  `rocm/dev-ubuntu-24.04` slim variant or `hipcc`-only base could be used; not needed now.

## Files

| File | Purpose |
|---|---|
| `tools/dev/setup-toolchain.sh` | Install/verify Blood 0.0.25 toolchain (host, user-level) |
| `tools/dev/Dockerfile` | Dev image (thin layer over `rocm/dev-ubuntu-24.04`, sets `BLOOD_CC`) |
| `tools/dev/run.sh` | Canonical container entry point (devices, mounts, uid/GID) |
| `tools/dev/compose.yaml` | Equivalent compose definition (optional; `run.sh` is canonical) |
| `docs/DEV-ENV.md` | This document |

## Reproduce from a clean shell

```bash
git checkout amd/hip-port && cd /home/david/code/llama.blood
tools/dev/setup-toolchain.sh
tools/dev/run.sh /opt/blood/blood pkg fetch
tools/dev/run.sh /opt/blood/blood build bcpp.main --release -o blood_cpp
tools/dev/run.sh rocminfo            # gfx1151 agent listed
tools/dev/run.sh ./blood_cpp selfcheck   # graceful no-backend error until T1 lands
```