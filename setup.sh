#!/usr/bin/env bash
# Builds the sm_121a CUDA kernel libraries (libq4_kernels.so, libq4_glue.so)
# and the release qwen4-blood binary, automatically handling ARM64 Linux
# clang builtin header detection when libclang-common-*-dev is absent.
#
# Usage:
#   ./setup.sh [options]
#
# Environment overrides:
#   NVCC    Path to nvcc (default: auto-detected from /usr/local/cuda*/bin/nvcc or PATH)
#   BLOOD   Path to blood v0.0.19 binary (default: auto-detected)
#   CLANG   Path to clang binary (default: auto-detected)
#   JOBS    Parallel make jobs (default: nproc)
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
want_blood="0.0.19"
force_build=0
skip_kernels=0
skip_blood=0
clang_wrap_dir=""

usage() {
  cat <<'EOF'
Usage: ./setup.sh [options]

Builds:
  1. kernels/build/libq4_kernels.so (sm_121a CUDA kernel library)
  2. kernels/build/libq4_glue.so    (CUDA companion glue)
  3. ./qwen4-blood                  (release Blood v0.0.19 binary)

Options:
  --force         Force a clean rebuild of kernels and qwen4-blood
  --skip-kernels  Skip building CUDA shared libraries
  --skip-blood    Skip building ./qwen4-blood
  -h, --help      Show this message

Environment overrides:
  NVCC            Explicit path to nvcc
  BLOOD           Explicit path to blood v0.0.19 binary
  CLANG           Explicit path to clang binary
  JOBS            Parallel build jobs (default: nproc)
EOF
}

die() {
  printf 'setup.sh: ERROR: %s\n' "$*" >&2
  exit 1
}

cleanup() {
  if [ -n "$clang_wrap_dir" ] && [ -d "$clang_wrap_dir" ]; then
    rm -rf "$clang_wrap_dir"
  fi
}
trap cleanup EXIT

while [ $# -gt 0 ]; do
  case "$1" in
    --force|--rebuild)
      force_build=1
      shift
      ;;
    --skip-kernels)
      skip_kernels=1
      shift
      ;;
    --skip-blood)
      skip_blood=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

[ "$(uname -s)" = "Linux" ] || die "expected Linux, got $(uname -s)"

find_nvcc() {
  local cand
  for cand in \
    "${NVCC:-}" \
    "/usr/local/cuda/bin/nvcc" \
    "/usr/local/cuda-13.2/bin/nvcc" \
    "/usr/local/cuda-13.0/bin/nvcc" \
    "$(command -v nvcc 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] && { printf '%s\n' "$cand"; return 0; }
  done
  return 1
}

find_blood() {
  local cand
  for cand in \
    "${BLOOD:-}" \
    "$(command -v blood 2>/dev/null || true)" \
    "$HOME/.local/bin/blood" \
    "$HOME/.local/blood/blood" \
    "/usr/local/bin/blood"; do
    [ -n "$cand" ] && [ -x "$cand" ] && { printf '%s\n' "$cand"; return 0; }
  done
  return 1
}

blood_arch_for() {
  case "$(uname -m)" in
    aarch64|arm64) printf 'arm64\n' ;;
    x86_64|amd64)  printf 'x86_64\n' ;;
    *)             printf '%s\n' "$(uname -m)" ;;
  esac
}

clang_headers_ok() {
  local clang_bin=$1
  shift
  printf '#include <stddef.h>\n#include <stdint.h>\nint q4_hdr_probe(void) { return 0; }\n' |
    "$clang_bin" "$@" -x c -c - -o /dev/null >/dev/null 2>&1
}

find_gcc_include_dir() {
  local cand arch
  if command -v gcc >/dev/null 2>&1; then
    cand=$(gcc -print-file-name=include 2>/dev/null || true)
    if [ -n "$cand" ] && [ -d "$cand" ] && [ -f "$cand/stddef.h" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  fi
  arch=$(uname -m)
  local dirs=() d
  shopt -s nullglob
  dirs=(/usr/lib/gcc/"${arch}"-linux-gnu/*/include /usr/lib/gcc/*-linux-gnu/*/include)
  shopt -u nullglob
  if [ "${#dirs[@]}" -gt 0 ]; then
    while IFS= read -r d; do
      if [ -f "$d/stddef.h" ]; then
        printf '%s\n' "$d"
        return 0
      fi
    done < <(printf '%s\n' "${dirs[@]}" | sort -rV)
  fi
  return 1
}

prepare_clang_path() {
  local real_clang
  real_clang="${CLANG:-$(command -v clang 2>/dev/null || true)}"
  [ -n "$real_clang" ] && [ -x "$real_clang" ] ||
    die "clang not found (needed by blood build for C FFI shim; install: sudo apt install -y clang)"

  if clang_headers_ok "$real_clang"; then
    return 0
  fi

  local gcc_inc
  gcc_inc=$(find_gcc_include_dir || true)
  if [ -n "$gcc_inc" ] && clang_headers_ok "$real_clang" -isystem "$gcc_inc"; then
    clang_wrap_dir=$(mktemp -d "${TMPDIR:-/tmp}/qwen4-blood-clang.XXXXXX")
    cat > "$clang_wrap_dir/clang" <<EOF
#!/usr/bin/env bash
exec "$real_clang" -isystem "$gcc_inc" "\$@"
EOF
    chmod 0755 "$clang_wrap_dir/clang"
    export PATH="$clang_wrap_dir:$PATH"
    printf 'setup.sh: auto-detected clang builtin headers via %s\n' "$gcc_inc"
    return 0
  fi

  die "clang ($real_clang) cannot find <stddef.h>/<stdint.h>. Install libclang-common-18-dev or gcc headers (Ubuntu: sudo apt install -y gcc)."
}

jobs="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# 1. Build sm_121a CUDA kernel library + companion glue
if [ "$skip_kernels" = "0" ]; then
  nvcc=$(find_nvcc || true)
  [ -n "$nvcc" ] || die "nvcc not found (checked NVCC, /usr/local/cuda*/bin/nvcc, PATH). Install CUDA 13.x toolkit or set NVCC."
  command -v make >/dev/null 2>&1 || die "make not found (Ubuntu: sudo apt install -y build-essential)"

  printf 'setup.sh: building sm_121a CUDA kernels (%s, -j%s)...\n' "$nvcc" "$jobs"
  if [ "$force_build" = "1" ]; then
    make -C "$here/kernels" clean
  fi
  make -C "$here/kernels" NVCC="$nvcc" -j"$jobs" build/libq4_kernels.so

  glue_src="$here/pkg/cuda_ffi/q4_glue.cu"
  glue_so="$here/kernels/build/libq4_glue.so"
  if [ "$force_build" = "1" ] || [ ! -f "$glue_so" ] || [ "$glue_src" -nt "$glue_so" ]; then
    printf 'setup.sh: building companion glue -> kernels/build/libq4_glue.so...\n'
    mkdir -p "$here/kernels/build"
    "$nvcc" -O3 -std=c++17 \
      -gencode arch=compute_121a,code=sm_121a \
      -gencode arch=compute_121a,code=compute_121a \
      --expt-relaxed-constexpr -Xcompiler -fPIC -Xptxas -v -lineinfo -shared \
      "$glue_src" -o "$glue_so" -lcudart
  else
    printf 'setup.sh: kernels/build/libq4_glue.so is up to date\n'
  fi

  [ -f "$here/kernels/build/libq4_kernels.so" ] || die "build left no kernels/build/libq4_kernels.so"
  [ -f "$glue_so" ] || die "build left no kernels/build/libq4_glue.so"
fi

# 2. Build release qwen4-blood binary (Blood v0.0.19)
if [ "$skip_blood" = "0" ]; then
  blood_bin=$(find_blood || true)
  if [ -z "$blood_bin" ]; then
    barch=$(blood_arch_for)
    cat >&2 <<EOF
setup.sh: ERROR: blood v${want_blood} not found.
Install Blood v${want_blood} on Linux ($(uname -m)):
  mkdir -p "\$HOME/.local/blood" "\$HOME/.local/bin"
  curl -fL "https://github.com/anomalyco/blood/releases/download/v${want_blood}/blood-${want_blood}-linux-${barch}.tar.gz" | tar -xz -C "\$HOME/.local/blood"
  ln -sf "\$HOME/.local/blood/blood" "\$HOME/.local/bin/blood"
  export PATH="\$HOME/.local/bin:\$PATH"
EOF
    exit 1
  fi

  blood_ver=$("$blood_bin" --version 2>/dev/null || true)
  printf 'setup.sh: using %s (%s)\n' "$blood_bin" "${blood_ver:-unknown version}"
  case "$blood_ver" in
    *"$want_blood"*) ;;
    *)
      printf 'setup.sh: WARNING: expected Blood %s, found: %s\n' "$want_blood" "${blood_ver:-unknown}" >&2
      ;;
  esac

  prepare_clang_path

  had_lock=0
  [ -f "$here/package.lock" ] && had_lock=1
  printf 'setup.sh: building release binary -> ./qwen4-blood...\n'
  (
    cd "$here"
    "$blood_bin" pkg lock
    "$blood_bin" build --release app.main -o "$here/qwen4-blood"
  )
  if [ "$had_lock" = "0" ]; then
    rm -f "$here/package.lock"
  fi
  [ -x "$here/qwen4-blood" ] || die "build left no executable at $here/qwen4-blood"
fi

printf 'setup.sh: ready -> %s/qwen4-blood\n' "$here"
printf 'setup.sh: next: ./run.sh start\n'
