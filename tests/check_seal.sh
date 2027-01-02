#!/usr/bin/env bash
# The CLI must stay unable to open a socket (V2_UPGRADE_PLAN.md section 2.4). Run it after a build.
# The server is the opposite case: it must show network symbols, which also proves that the scan can
# see them. Usage: bash tests/check_seal.sh [SERVER]. Without SERVER, llama-blood-server is checked
# when it is there.
# Fails closed: a missing binary, or nm or otool failing, is a failure. Only grep's "no match"
# (exit 1) is allowed where a match would be the fault.
set -euo pipefail
cd "$(dirname "$0")/.."
bin=blood_cpp
[ -f "$bin" ] && [ -x "$bin" ] || { echo "no executable $bin: build it first"; exit 1; }
grep -qxF '    caps: [.Env, .Fs, .Process, .Stdio, .Tty]' src/package.blood || { echo "the CLI package capability list changed"; exit 1; }
rc=0; grep -nE '\.Net|"http"' src/package.blood || rc=$?
if [ "$rc" -eq 0 ]; then echo "network access declared in the CLI package"; exit 1; fi
[ "$rc" -eq 1 ] || { echo "grep failed on src/package.blood (exit $rc)"; exit 1; }
# On Linux the dynamic table lists what the loader resolves, and it survives strip.
if [ "$(uname)" = Linux ]; then undefined="nm -D -u"; else undefined="nm -u"; fi
syms=$($undefined "$bin") || { echo "nm failed on $bin"; exit 1; }
[ -n "$syms" ] || { echo "nm listed no undefined symbols in $bin, so the check proves nothing"; exit 1; }
bad='_?(socket|socketpair|connect|bind|listen|accept|getaddrinfo|gethostbyname|send|sendto|sendmsg|recv|recvfrom|recvmsg)(@.*)?$'
names=$(printf '%s\n' "$syms" | awk '{print $NF}') || { echo "awk failed on the nm output"; exit 1; }
[ -n "$names" ] || { echo "no symbol names parsed from the nm output"; exit 1; }
rc=0; hits=$(printf '%s\n' "$names" | grep -E "^$bad") || rc=$?
if [ "$rc" -eq 0 ]; then echo "network symbols in the CLI:"; echo "$hits"; exit 1; fi
[ "$rc" -eq 1 ] || { echo "symbol scan failed (exit $rc)"; exit 1; }
if [ "$(uname)" = Darwin ]; then
  libs=$(otool -L "$bin") || { echo "otool failed on $bin"; exit 1; }
  paths=$(printf '%s\n' "$libs" | tail -n +2 | awk '{print $1}') || { echo "otool parse failed"; exit 1; }
  [ -n "$paths" ] || { echo "otool listed no libraries for $bin, so the check proves nothing"; exit 1; }
  rc=0; extra=$(printf '%s\n' "$paths" | grep -vE '/(Metal|Foundation|libSystem\.B\.dylib|libobjc\.A\.dylib)$') || rc=$?
  if [ "$rc" -eq 0 ]; then echo "unexpected library: $extra"; exit 1; fi
  [ "$rc" -eq 1 ] || { echo "library scan failed (exit $rc)"; exit 1; }
elif [ "$(uname)" = Linux ]; then
  dyn=$(objdump -p "$bin") || { echo "objdump failed on $bin"; exit 1; }
  libs=$(printf '%s\n' "$dyn" | awk '$1 == "NEEDED" {print $2}') || { echo "objdump parse failed"; exit 1; }
  [ -n "$libs" ] || { echo "objdump listed no libraries for $bin, so the check proves nothing"; exit 1; }
  rc=0; extra=$(printf '%s\n' "$libs" | grep -vE '^(lib(c|m|dl|pthread)\.so\.[0-9]+|ld-linux-x86-64\.so\.2)$') || rc=$?
  if [ "$rc" -eq 0 ]; then echo "unexpected library: $extra"; exit 1; fi
  [ "$rc" -eq 1 ] || { echo "library scan failed (exit $rc)"; exit 1; }
  # Libraries opened at run time are not in that list. Check each available bridge.
  opened=$(grep -oE 'dlopen\([^,]*' src/cuda_bridge.c) || { echo "no dlopen found in src/cuda_bridge.c"; exit 1; }
  [ "$opened" = 'dlopen("libcuda.so.1"' ] || { echo "unexpected dlopen in src/cuda_bridge.c: $opened"; exit 1; }
  opened=$(grep -oE 'dlopen\([^,]*' src/vulkan_bridge.c) || { echo "no dlopen found in src/vulkan_bridge.c"; exit 1; }
  [ "$opened" = 'dlopen("libvulkan.so.1"' ] || { echo "unexpected dlopen in src/vulkan_bridge.c: $opened"; exit 1; }
fi
server="${1:-llama-blood-server}"
if [ $# -eq 0 ] && [ ! -e "$server" ]; then echo "seal ok (no server binary to check)"; exit 0; fi
[ -f "$server" ] && [ -x "$server" ] || { echo "no executable $server"; exit 1; }
syms=$($undefined "$server") || { echo "nm failed on $server"; exit 1; }
names=$(printf '%s\n' "$syms" | awk '{print $NF}') || { echo "awk failed on the nm output"; exit 1; }
hits=$(printf '%s\n' "$names" | grep -E "^$bad") || { echo "no network symbols in $server, so the scan of the CLI proves nothing"; exit 1; }
for want in socket bind listen accept; do
  printf '%s\n' "$hits" | grep -qE "^_?$want(@.*)?\$" || { echo "$server lacks the symbol $want"; exit 1; }
done
echo "seal ok: 0 network symbols in $bin, $(printf '%s\n' "$hits" | wc -l | tr -d ' ') in $server"
