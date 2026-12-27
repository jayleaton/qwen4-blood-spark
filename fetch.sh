#!/usr/bin/env bash
# Downloads the pinned Qwen4-35B-A3B EXL3 (4.08v2) checkpoint and its paired
# DFlash2 drafter from Hugging Face.
#
# Usage:
#   ./fetch.sh [options] [MODELS_DIR]
#
# Defaults:
#   MODELS_DIR  $HOME/models (creates Qwen4-35B-A3B-EXL3 and Qwen4-35B-A3B-Dflash2)
set -euo pipefail

base_repo="jayleaton/Qwen4-35B-A3B-EXL3"
base_rev="e1bc8c635a792aeae346fdcf976dfaaa31cbab15"
base_subdir="Qwen4-35B-A3B-EXL3"

drafter_repo="RadixArk/Qwen4-35B-A3B-Dflash2"
drafter_subdir="Qwen4-35B-A3B-Dflash2"

models_arg=""
model_dir_override="${MODEL_DIR:-}"
drafter_dir_override="${DRAFTER_DIR:-}"
no_drafter=0

usage() {
  cat <<'EOF'
Usage: ./fetch.sh [options] [MODELS_DIR]

Downloads from Hugging Face:
  1. jayleaton/Qwen4-35B-A3B-EXL3 (rev e1bc8c635a79, Apache-2.0; excludes optional/*)
  2. RadixArk/Qwen4-35B-A3B-Dflash2 (paired DFlash2 speculative drafter)

Options:
  --model-dir DIR     Explicit destination directory for base model weights
  --drafter-dir DIR   Explicit destination directory for DFlash2 drafter weights
  --no-drafter        Skip downloading the DFlash2 drafter checkpoint
  -h, --help          Show this message

Environment overrides:
  MODELS_DIR          Destination parent directory (default: $HOME/models)
  MODEL_DIR           Explicit base model directory
  DRAFTER_DIR         Explicit DFlash2 drafter directory
  HF_TOKEN            Optional Hugging Face token for authenticated downloads
EOF
}

die() {
  printf 'fetch.sh: ERROR: %s\n' "$*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model|--model-dir)
      [ $# -ge 2 ] || die "$1 requires a directory"
      model_dir_override=$2
      shift 2
      ;;
    --model=*|--model-dir=*)
      model_dir_override=${1#*=}
      shift
      ;;
    --drafter|--drafter-dir)
      [ $# -ge 2 ] || die "$1 requires a directory"
      drafter_dir_override=$2
      shift 2
      ;;
    --drafter=*|--drafter-dir=*)
      drafter_dir_override=${1#*=}
      shift
      ;;
    --no-drafter)
      no_drafter=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      die "unknown option: $1"
      ;;
    *)
      [ -z "$models_arg" ] || { usage >&2; exit 2; }
      models_arg=$1
      shift
      ;;
  esac
done

find_hf_cli() {
  if command -v hf >/dev/null 2>&1; then
    printf 'hf\n'
  elif command -v huggingface-cli >/dev/null 2>&1; then
    printf 'huggingface-cli\n'
  else
    return 1
  fi
}

base_weights_present() {
  local d=$1 f
  for f in \
    config.json \
    tiktoken.model \
    model-00001-of-00003.safetensors \
    model-00002-of-00003.safetensors \
    model-00003-of-00003.safetensors \
    ngram_embedding.safetensors; do
    [ -s "$d/$f" ] || return 1
  done
  return 0
}

drafter_weights_present() {
  local d=$1
  [ -s "$d/config.json" ] && compgen -G "$d/*.safetensors" >/dev/null
}

hf_download() {
  local hf_bin=$1 repo=$2 dest=$3 rev=${4:-} exclude=${5:-}
  local args=(download "$repo" --local-dir "$dest")
  if [ -n "$rev" ]; then
    args+=(--revision "$rev")
  fi
  if [ -n "$exclude" ]; then
    args+=(--exclude "$exclude")
  fi
  "$hf_bin" "${args[@]}"
}

models_root="${models_arg:-${MODELS_DIR:-$HOME/models}}"
mkdir -p "$models_root"
models_root=$(cd "$models_root" && pwd -P)

base_dir="${model_dir_override:-$models_root/$base_subdir}"
drafter_dir="${drafter_dir_override:-$models_root/$drafter_subdir}"

# 1. Base EXL3 4.08v2 checkpoint
if base_weights_present "$base_dir"; then
  printf 'fetch.sh: %s: already present in %s\n' "$base_repo" "$base_dir"
else
  hf_bin=$(find_hf_cli || true)
  [ -n "$hf_bin" ] || die "needs 'hf' or 'huggingface-cli' (install: pip install -U 'huggingface_hub[cli]')"
  mkdir -p "$base_dir"
  printf 'fetch.sh: downloading %s @ %s -> %s\n' "$base_repo" "${base_rev:0:12}" "$base_dir"
  hf_download "$hf_bin" "$base_repo" "$base_dir" "$base_rev" "optional/*"
  base_weights_present "$base_dir" ||
    die "base checkpoint incomplete in $base_dir (expected config.json, tiktoken.model, model-00001..00003-of-00003.safetensors, and ngram_embedding.safetensors)"
  printf 'fetch.sh: %s: ready in %s\n' "$base_repo" "$base_dir"
fi

# 2. Paired DFlash2 drafter (downloaded directly from upstream Hugging Face)
if [ "$no_drafter" = "1" ]; then
  printf 'fetch.sh: skipping DFlash2 drafter (--no-drafter)\n'
elif drafter_weights_present "$drafter_dir"; then
  printf 'fetch.sh: %s: already present in %s\n' "$drafter_repo" "$drafter_dir"
else
  hf_bin=$(find_hf_cli || true)
  [ -n "$hf_bin" ] || die "needs 'hf' or 'huggingface-cli' (install: pip install -U 'huggingface_hub[cli]')"
  mkdir -p "$drafter_dir"
  printf 'fetch.sh: downloading %s -> %s\n' "$drafter_repo" "$drafter_dir"
  hf_download "$hf_bin" "$drafter_repo" "$drafter_dir"
  drafter_weights_present "$drafter_dir" ||
    die "drafter download incomplete in $drafter_dir (expected config.json and *.safetensors)"
  printf 'fetch.sh: %s: ready in %s\n' "$drafter_repo" "$drafter_dir"
fi

printf 'fetch.sh: next: ./setup.sh (or ./run.sh start)\n'
