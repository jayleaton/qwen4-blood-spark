#!/usr/bin/env bash
# Single-command lifecycle CLI for qwen4-blood-spark on NVIDIA DGX Spark (GB10, sm_121a).
#
# Usage:
#   ./run.sh start|stop|restart|status|logs|check [options]
#
# Environment overrides (all optional):
#   MODELS_DIR=$HOME/models                 Parent directory for fetched weights
#   MODEL_DIR=...                           Explicit Qwen4-35B-A3B EXL3 directory
#   DRAFTER_DIR=...                         Explicit DFlash2 drafter directory
#   HOST=127.0.0.1                          HTTP bind address (default: 127.0.0.1)
#   PORT=8000                               HTTP listen port (default: 8000)
#   DRAFTER_BITS=...                        Optional drafter precision override (engine default: 4)
#   QWEN4_API_KEY=...                       Require this bearer token on /v1 requests (default: none)
#   STATE_DIR=./.run                        PID, metadata, and log directory (default: ./.run)
#   STARTUP_TIMEOUT=300                     Seconds to wait for /health readiness
#   SKIP_FETCH=0                            Set to 1 to skip automatic ./fetch.sh
#   SKIP_BUILD=0                            Set to 1 to skip automatic ./setup.sh
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
BASE_SUBDIR="Qwen4-35B-A3B-EXL3"
BASE_ALT_SUBDIR="Qwen4-35B-A3B-EXL3-408v2"
DRAFTER_SUBDIR="Qwen4-35B-A3B-Dflash2"

MODEL_DIR="${MODEL_DIR:-}"
DRAFTER_DIR="${DRAFTER_DIR:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DRAFTER_BITS="${DRAFTER_BITS:-}"

STATE_DIR="${STATE_DIR:-$here/.run}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
SKIP_FETCH="${SKIP_FETCH:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"

FOREGROUND=0
NO_DRAFTER=0

PID_FILE="$STATE_DIR/server.pid"
ENV_FILE="$STATE_DIR/server.env"
LOG_FILE="$STATE_DIR/server.log"

SERVER_BIN="$here/qwen4-blood"
KERNELS_DIR="$here/kernels/build"
KERNELS_SO="$KERNELS_DIR/libq4_kernels.so"
GLUE_SO="$KERNELS_DIR/libq4_glue.so"
MODEL_NAME="Qwen4-35B-A3B-EXL3-408v2"

usage() {
  cat <<'EOF'
Usage: ./run.sh <command> [options]

Commands:
  start      Fetch weights & build if needed, then start the OpenAI-compatible server
  stop       Cleanly stop the running server and release its GPU memory and port
  restart    Stop the server (if running) and start it again
  status     Show PID, endpoint health, model ID, and log path
  logs       Show server logs (-f / --follow to stream, -n LINES for count)
  check      Verify GPU, nvcc, clang, Blood v0.0.19, hf CLI, weights, and build artifacts
  help       Show this message

Options (start / restart / check):
  --host ADDR         Bind address (default: 127.0.0.1)
  --port PORT         Listen port (default: 8000)
  --model DIR         Explicit Qwen4-35B-A3B EXL3 checkpoint directory (alias: --model-dir)
  --drafter DIR       Explicit DFlash2 drafter checkpoint directory (alias: --drafter-dir)
  --models-dir DIR    Parent directory for auto-downloaded weights (default: $HOME/models)
  --drafter-bits N    Optional drafter quantization bits (0, 4, or 8; engine default: 4)
  --no-drafter        Start without DFlash2 speculative decoding
  --foreground        Run server in the foreground instead of backgrounding

Environment:
  QWEN4_API_KEY       Require "Authorization: Bearer <key>" on /v1 requests (default: no key)

Examples:
  ./run.sh start
  ./run.sh start --model /path/to/Qwen4-35B-A3B-EXL3 --drafter /path/to/Qwen4-35B-A3B-Dflash2
  ./run.sh start --host 0.0.0.0 --port 8000
  ./run.sh start --foreground
  ./run.sh check
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
}

say()  { printf '[qwen4-blood] %s\n' "$*"; }
warn() { printf '[qwen4-blood] WARNING: %s\n' "$*" >&2; }
die()  { printf '[qwen4-blood] ERROR: %s\n' "$*" >&2; exit 1; }

probe_host_for() {
  case "$1" in
    0.0.0.0|::|"[::]"|"") printf '127.0.0.1' ;;
    *) printf '%s' "$1" ;;
  esac
}

pid_alive() {
  local p=$1
  [ -n "$p" ] && [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null
}

pid_is_qwen4_server() {
  local p=$1
  pid_alive "$p" || return 1
  if [ -r "/proc/$p/cmdline" ]; then
    tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q 'qwen4-blood' || return 1
  fi
  return 0
}

read_pid() {
  local f=$1
  [ -f "$f" ] && tr -d '[:space:]' < "$f" || true
}

port_in_use() {
  local h=$1 p=$2
  python3 - "$h" "$p" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect((sys.argv[1], int(sys.argv[2])))
    sys.exit(0)
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

endpoint_healthy() {
  local h=$1 p=$2
  curl -fsS --max-time 2 "http://${h}:${p}/health" >/dev/null 2>&1
}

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

base_weights_ready() {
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

drafter_weights_ready() {
  local d=$1
  [ -s "$d/config.json" ] && compgen -G "$d/*.safetensors" >/dev/null
}

resolve_model_dir() {
  if [ -n "$MODEL_DIR" ]; then
    printf '%s\n' "$MODEL_DIR"
    return 0
  fi
  if base_weights_ready "$MODELS_DIR/$BASE_SUBDIR"; then
    printf '%s\n' "$MODELS_DIR/$BASE_SUBDIR"
    return 0
  fi
  if base_weights_ready "$MODELS_DIR/$BASE_ALT_SUBDIR"; then
    printf '%s\n' "$MODELS_DIR/$BASE_ALT_SUBDIR"
    return 0
  fi
  printf '%s\n' "$MODELS_DIR/$BASE_SUBDIR"
}

resolve_drafter_dir() {
  if [ -n "$DRAFTER_DIR" ]; then
    printf '%s\n' "$DRAFTER_DIR"
    return 0
  fi
  printf '%s\n' "$MODELS_DIR/$DRAFTER_SUBDIR"
}

build_ready() {
  [ -x "$SERVER_BIN" ] && [ -f "$KERNELS_SO" ] && [ -f "$GLUE_SO" ]
}

cmd_check() {
  local ok=1
  say "environment & readiness check ($(uname -s) $(uname -m))"

  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    local ginfo
    ginfo=$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)
    say "GPU: ${ginfo:-detected}"
  else
    warn "GPU: nvidia-smi did not detect an NVIDIA GPU (GB10 / sm_121a required to run live server)"
    ok=0
  fi

  local nvcc
  nvcc=$(find_nvcc || true)
  if [ -n "$nvcc" ]; then
    local nver
    nver=$("$nvcc" --version 2>/dev/null | grep -oE 'release [0-9.]+' | head -n 1 || true)
    say "nvcc: $nvcc${nver:+ ($nver)}"
  else
    warn "nvcc: not found (needed to build sm_121a kernels; install CUDA 13.x toolkit or set NVCC)"
    if [ ! -f "$KERNELS_SO" ] || [ ! -f "$GLUE_SO" ]; then
      ok=0
    fi
  fi

  local blood_bin
  blood_bin=$(find_blood || true)
  if [ -n "$blood_bin" ]; then
    local bver
    bver=$("$blood_bin" --version 2>/dev/null || true)
    say "blood: $blood_bin${bver:+ ($bver)}"
  else
    warn "blood: not found (needed to build ./qwen4-blood; ./setup.sh prints Blood v0.0.19 install instructions)"
    if [ ! -x "$SERVER_BIN" ]; then
      ok=0
    fi
  fi

  local clang_bin
  clang_bin="${CLANG:-$(command -v clang 2>/dev/null || true)}"
  if [ -n "$clang_bin" ] && [ -x "$clang_bin" ]; then
    if printf '#include <stddef.h>\n#include <stdint.h>\nint q4_hdr_probe(void){return 0;}\n' |
      "$clang_bin" -x c -c - -o /dev/null >/dev/null 2>&1; then
      say "clang: $clang_bin (headers OK)"
    else
      say "clang: $clang_bin (missing libclang builtin headers; ./setup.sh auto-injects GCC headers)"
    fi
  else
    warn "clang: not found (needed by blood build; install: sudo apt install -y clang)"
  fi

  if command -v hf >/dev/null 2>&1; then
    say "downloader: hf ($(command -v hf))"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    say "downloader: huggingface-cli ($(command -v huggingface-cli))"
  else
    say "downloader: not found (optional if weights are pre-staged; install: pip install -U 'huggingface_hub[cli]')"
  fi

  local mdir ddir
  mdir=$(resolve_model_dir)
  ddir=$(resolve_drafter_dir)
  if base_weights_ready "$mdir"; then
    say "base weights: ready ($mdir)"
  else
    say "base weights: not found ($mdir) — ./run.sh start will run ./fetch.sh (or pass --model DIR)"
  fi
  if [ "$NO_DRAFTER" = "1" ]; then
    say "drafter weights: disabled (--no-drafter)"
  elif drafter_weights_ready "$ddir"; then
    say "drafter weights: ready ($ddir)"
  else
    say "drafter weights: not found ($ddir) — ./run.sh start will run ./fetch.sh (or pass --drafter DIR)"
  fi

  if build_ready; then
    say "build artifacts: ready ($SERVER_BIN + kernels/build/libq4_{kernels,glue}.so)"
  else
    say "build artifacts: not built yet — ./run.sh start will run ./setup.sh"
  fi

  [ "$ok" = "1" ] || return 1
}

cmd_start() {
  mkdir -p "$STATE_DIR"

  local existing_pid
  existing_pid=$(read_pid "$PID_FILE")
  if pid_is_qwen4_server "$existing_pid"; then
    die "server already running (PID $existing_pid). Run ./run.sh status or ./run.sh stop first."
  fi
  rm -f "$PID_FILE" "$ENV_FILE"

  local probe_host
  probe_host=$(probe_host_for "$HOST")
  if port_in_use "$probe_host" "$PORT"; then
    die "port ${probe_host}:${PORT} is already in use; stop the existing process or pass --port"
  fi

  # 1. Ensure base model (+ DFlash2 drafter) weights exist
  local mdir ddir need_fetch=0
  mdir=$(resolve_model_dir)
  ddir=$(resolve_drafter_dir)

  if ! base_weights_ready "$mdir"; then
    if [ -n "$MODEL_DIR" ]; then
      die "--model ($mdir) is missing required files (config.json, tiktoken.model, model-00001..00003-of-00003.safetensors, ngram_embedding.safetensors)"
    fi
    need_fetch=1
  fi
  if [ "$NO_DRAFTER" = "0" ] && ! drafter_weights_ready "$ddir"; then
    if [ -n "$DRAFTER_DIR" ]; then
      die "--drafter ($ddir) is missing required files (config.json and *.safetensors)"
    fi
    need_fetch=1
  fi

  if [ "$need_fetch" = "1" ]; then
    if [ "$SKIP_FETCH" = "1" ]; then
      die "weights not ready ($mdir / $ddir) and SKIP_FETCH=1"
    fi
    say "weights not ready — running ./fetch.sh..."
    local fetch_args=("--model-dir" "$mdir")
    if [ "$NO_DRAFTER" = "1" ]; then
      fetch_args+=("--no-drafter")
    else
      fetch_args+=("--drafter-dir" "$ddir")
    fi
    "$here/fetch.sh" "${fetch_args[@]}" "$MODELS_DIR"
  fi

  base_weights_ready "$mdir" || die "base weights missing in $mdir"
  if [ "$NO_DRAFTER" = "0" ]; then
    drafter_weights_ready "$ddir" || die "drafter weights missing in $ddir"
  fi

  # 2. Ensure sm_121a kernels and ./qwen4-blood binary are built
  if ! build_ready; then
    if [ "$SKIP_BUILD" = "1" ]; then
      die "build artifacts missing and SKIP_BUILD=1 (run ./setup.sh)"
    fi
    say "build artifacts missing — running ./setup.sh..."
    "$here/setup.sh"
  fi
  build_ready || die "missing build artifacts after ./setup.sh"

  # 3. Assemble default serve command (zero tuning env vars)
  local server_cmd=(
    "$SERVER_BIN" serve
    --model "$mdir"
    --kernels "$KERNELS_SO"
    --host "$HOST"
    --port "$PORT"
  )
  if [ "$NO_DRAFTER" = "0" ]; then
    server_cmd+=(--drafter "$ddir")
    if [ -n "$DRAFTER_BITS" ]; then
      server_cmd+=(--drafter-bits "$DRAFTER_BITS")
    fi
  fi

  local ld_path="$KERNELS_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  if [ "$FOREGROUND" = "1" ]; then
    say "starting qwen4-blood in foreground on http://${probe_host}:${PORT}/v1 ..."
    exec env LD_LIBRARY_PATH="$ld_path" "${server_cmd[@]}"
  fi

  say "starting qwen4-blood on http://${probe_host}:${PORT}/v1 (logs: $LOG_FILE)..."
  nohup env LD_LIBRARY_PATH="$ld_path" "${server_cmd[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  local spid=$!
  printf '%s\n' "$spid" > "$PID_FILE"
  {
    printf 'HOST=%q\n' "$HOST"
    printf 'PORT=%q\n' "$PORT"
    printf 'MODEL_DIR=%q\n' "$mdir"
    printf 'DRAFTER_DIR=%q\n' "$ddir"
    printf 'NO_DRAFTER=%q\n' "$NO_DRAFTER"
  } > "$ENV_FILE"

  local elapsed=0
  while [ "$elapsed" -lt "$STARTUP_TIMEOUT" ]; do
    if ! pid_alive "$spid"; then
      warn "server exited during startup; last 40 lines of $LOG_FILE:"
      tail -n 40 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE" "$ENV_FILE"
      die "qwen4-blood failed to start"
    fi
    if endpoint_healthy "$probe_host" "$PORT"; then
      say "READY (PID $spid) -> http://${probe_host}:${PORT}/v1 (model: $MODEL_NAME)"
      cat <<EOF

Test with:
  curl -s http://${probe_host}:${PORT}/v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"${MODEL_NAME}","messages":[{"role":"user","content":"What is 17 * 23?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64,"temperature":0}'

Manage:
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  warn "timed out waiting ${STARTUP_TIMEOUT}s for /health; check ./run.sh logs"
  exit 1
}

cmd_stop() {
  local spid
  spid=$(read_pid "$PID_FILE")
  if pid_is_qwen4_server "$spid"; then
    say "stopping qwen4-blood (PID $spid)..."
    kill "$spid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
      pid_alive "$spid" || break
      sleep 1
    done
    if pid_alive "$spid"; then
      warn "PID $spid did not exit cleanly after 15s; sending SIGKILL"
      kill -9 "$spid" 2>/dev/null || true
      sleep 1
    fi
  elif [ -n "$spid" ]; then
    say "server not running (cleaning stale PID $spid)"
  else
    say "server not running"
  fi
  rm -f "$PID_FILE" "$ENV_FILE"
  say "stopped"
}

cmd_status() {
  local spid h p
  spid=$(read_pid "$PID_FILE")
  h=$HOST
  p=$PORT
  if [ -f "$ENV_FILE" ]; then
    # shellcheck source=/dev/null
    source "$ENV_FILE"
    h=$HOST
    p=$PORT
  fi
  local probe_host
  probe_host=$(probe_host_for "$h")

  if pid_is_qwen4_server "$spid"; then
    say "server: running (PID $spid)"
    if endpoint_healthy "$probe_host" "$p"; then
      say "endpoint: healthy at http://${probe_host}:${p}/v1/models (model: $MODEL_NAME)"
    else
      say "endpoint: starting/unhealthy at http://${probe_host}:${p}/health"
    fi
  else
    say "server: stopped"
  fi
  say "logs: $LOG_FILE"
}

cmd_logs() {
  local follow=0 lines=50
  while [ $# -gt 0 ]; do
    case "$1" in
      -f|--follow) follow=1; shift ;;
      -n)          [ $# -ge 2 ] || die "-n needs a line count"; lines=$2; shift 2 ;;
      -h|--help)   usage; return 0 ;;
      *)           die "logs: unknown option '$1'" ;;
    esac
  done
  [ -f "$LOG_FILE" ] || die "no log file yet: $LOG_FILE"
  if [ "$follow" = "1" ]; then
    tail -n "$lines" -f "$LOG_FILE"
  else
    tail -n "$lines" "$LOG_FILE"
  fi
}

parse_common_opts() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --host)            [ $# -ge 2 ] || die "--host needs a value"; HOST=$2; shift 2 ;;
      --host=*)          HOST=${1#*=}; shift ;;
      --port)            [ $# -ge 2 ] || die "--port needs a value"; PORT=$2; shift 2 ;;
      --port=*)          PORT=${1#*=}; shift ;;
      --model|--model-dir)
                         [ $# -ge 2 ] || die "$1 needs a directory"; MODEL_DIR=$2; shift 2 ;;
      --model=*|--model-dir=*)
                         MODEL_DIR=${1#*=}; shift ;;
      --drafter|--drafter-dir)
                         [ $# -ge 2 ] || die "$1 needs a directory"; DRAFTER_DIR=$2; shift 2 ;;
      --drafter=*|--drafter-dir=*)
                         DRAFTER_DIR=${1#*=}; shift ;;
      --models-dir)      [ $# -ge 2 ] || die "--models-dir needs a directory"; MODELS_DIR=$2; shift 2 ;;
      --models-dir=*)    MODELS_DIR=${1#*=}; shift ;;
      --drafter-bits)    [ $# -ge 2 ] || die "--drafter-bits needs a value"; DRAFTER_BITS=$2; shift 2 ;;
      --drafter-bits=*)  DRAFTER_BITS=${1#*=}; shift ;;
      --no-drafter)      NO_DRAFTER=1; shift ;;
      --foreground)      FOREGROUND=1; shift ;;
      -h|--help)         usage; exit 0 ;;
      *)                 die "unknown option '$1'" ;;
    esac
  done
}

main() {
  local sub=""
  local rest=()
  while [ $# -gt 0 ]; do
    if [ -z "$sub" ]; then
      case "$1" in
        start|stop|restart|status|logs|check|help)
          sub=$1; shift ;;
        -h|--help)
          usage; return 0 ;;
        *)
          printf '[qwen4-blood] unknown command: %s\n' "$1" >&2
          usage >&2
          exit 2
          ;;
      esac
    else
      rest+=("$1")
      shift
    fi
  done

  [ -n "$sub" ] || sub="help"
  case "$sub" in
    start)   parse_common_opts "${rest[@]}"; cmd_start ;;
    restart) parse_common_opts "${rest[@]}"; cmd_stop; cmd_start ;;
    check)   parse_common_opts "${rest[@]}"; cmd_check ;;
    stop)    cmd_stop ;;
    status)  cmd_status ;;
    logs)    cmd_logs "${rest[@]}" ;;
    help)    usage ;;
  esac
}

main "$@"
