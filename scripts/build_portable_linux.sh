#!/usr/bin/env bash
# Build the Linux x86-64 release in a pinned toolchain (packaging/linux-build-env.lock, from linux-build-env.yml):
# conda-forge compilers on the glibc 2.17 sysroot, the CUDA 12.0 compiler and runtime, and an OpenJDK 21 built for
# glibc 2.17. A release built on the host's own compilers and JDK needs the host's glibc (the 1.1.0 archive needed
# 2.38); one built here runs on any distribution with glibc 2.17 or newer. The arguments go to build_portable.sh.
#
#   ./scripts/build_portable_linux.sh --with-cuda --version 1.1.1
#
# Needs micromamba on the PATH (or MICROMAMBA=/path/to/micromamba). The toolchain is created once under
# MAMBA_ROOT_PREFIX (default: .build-env/ in the repository).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MM="${MICROMAMBA:-$(command -v micromamba || true)}"
[[ -n "$MM" && -x "$MM" ]] || { echo "Error: micromamba not found (put it on the PATH or set MICROMAMBA)." >&2; exit 1; }
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$ROOT/.build-env}"
ENV="$MAMBA_ROOT_PREFIX/envs/astralx-build"
LOCK="$ROOT/packaging/linux-build-env.lock"
if [[ ! -x "$ENV/bin/nvcc" || ! -x "$ENV/bin/jpackage" ]]; then
  if [[ -s "$LOCK" ]]; then "$MM" create -y -q -p "$ENV" -f "$LOCK"
  else "$MM" create -y -q -p "$ENV" -f "$ROOT/packaging/linux-build-env.yml"; fi
fi
set +u   # the activation scripts read variables that may be unset
eval "$("$MM" shell hook -s bash)"
micromamba activate "$ENV"
set -u
# the conda-forge activation scripts set CC/CXX (sysroot 2.17), NVCC_PREPEND_FLAGS (-ccbin $CXX) and JAVA_HOME
echo "toolchain: $("$CXX" --version | head -n 1); $(nvcc --version | tail -n 1); $(javac -version 2>&1)"
echo "sysroot glibc: $(ls "$ENV"/x86_64-conda-linux-gnu/sysroot/lib64/libc-*.so 2>/dev/null | sed 's/.*libc-\(.*\)\.so/\1/')"
exec "$ROOT/scripts/build_portable.sh" "$@"
