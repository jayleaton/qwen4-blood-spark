# `qwen4-blood-spark`

Native **Blood (`v0.0.19`) + `sm_121a` CUDA** inference engine for **Qwen4-35B-A3B EXL3 (4.08v2)** with **DFlash2 speculative decoding**, targeting NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5x, CUDA 13.x).

## Architecture

- **`pkg/cuda_ffi`** — Zero-overhead CUDA Driver API (`libcuda.so.1`) + kernel ABI bridge (`cuda_shim.c`, companion `q4_glue.cu`), linear RAII device buffers/streams/graphs, and effect-typed `Cuda` service (`Live` / `Mock`).
- **`pkg/weights`** — Zero-copy `mmap` safetensors loader, resident PLE 3-gram embedding table prewarm, and load-time MXFP8/EXL3 weight upload.
- **`pkg/model`** — Full 40-layer Qwen4 hybrid engine: 30 GDN (Gated DeltaNet, `C=32` 1-wave WY prefill + native FP16 SSM decode + `ReplaySSM`) + 10 QSA sparse-attention layers, 81 Hyper-Connections, 256-expert top-8 EXL3 MoE + shared expert, certified 4-bit LM-head screen + exact 8-bit rescore, CUDA Graph capture/replay, and 5-layer DFlash2 drafter with 64K shortlist + Step-2 read-only chaining.
- **`pkg/tokenizer`** — Pure-Blood BPE tokenizer + Qwen4 chat template.
- **`pkg/spec`** — Option B continuous batching scheduler, greedy verification (`@budget(max_heap_allocs: 0)`), `VL3` adaptive draft width, and `LiveWindow`.
- **`pkg/server`** — OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`, streaming & non-streaming).
- **`pkg/app`** — CLI entrypoint (`inspect-checkpoint`, `bench-decode`, `kl-eval`, `serve`).
- **`kernels/`** — Hand-tuned `sm_121a` CUDA kernel library (`libq4_kernels.so`, ABI v1, 50 exported C entry points).
- **`bench/`** — Paired ABBA Wave-8 benchmark harness (`abba_bench.py`), 24/24 exact SHA-256 parity verifier (`parity_check.py`), and harness unit tests (`test_harness.py`).

## Build & Verify

### 1. Build `sm_121a` CUDA Kernels & Companion Glue (on GB10 / CUDA 13.x)
```bash
cd kernels
make -j"$(nproc)" build/libq4_kernels.so
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -gencode arch=compute_121a,code=compute_121a \
  --expt-relaxed-constexpr -Xcompiler -fPIC -Xptxas -v -lineinfo -shared \
  ../pkg/cuda_ffi/q4_glue.cu -o build/libq4_glue.so -lcudart
```

### 2. Local Checks & Release Build (Blood `v0.0.19`)
```bash
blood pkg lock
blood check
blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app
BLOOD_NO_VERDICT_CACHE=1 blood test
python3 -B bench/test_harness.py
blood build --release app.main -o qwen4-blood
rm -f package.lock
```
*(On ARM64 Linux hosts without `libclang-common-18-dev`, prepend a `clang` wrapper passing `-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include` to `PATH` during `blood build`.)*

### 3. Run
```bash
export LD_LIBRARY_PATH=$PWD/kernels/build:${LD_LIBRARY_PATH:-}

# Single-stream CUDA Graph decode benchmark (64 steps)
./qwen4-blood bench-decode <model_dir> kernels/build/libq4_kernels.so 64

# 16,384-row KL quality gate (decode16 & prefill, target <= 0.021930)
./qwen4-blood kl-eval <model_dir> kernels/build/libq4_kernels.so <ref_top128.safetensors>
./qwen4-blood kl-eval <model_dir> kernels/build/libq4_kernels.so <ref_top128.safetensors> prefill

# Live OpenAI-compatible server with DFlash2 speculative decoding (zero tuning env vars)
./qwen4-blood serve --model <model_dir> --drafter <dflash2_dir> --kernels kernels/build/libq4_kernels.so --host 127.0.0.1 --port 8000

# 24/24 exact SHA-256 greedy parity & 12-cell Wave-8 benchmark
python3 -B bench/parity_check.py --url http://127.0.0.1:8000 --max-tokens 64
python3 -B bench/abba_bench.py --url-a http://127.0.0.1:8000 \
  --cells "cold.8192,cold.32768,plain.x1,spec.x1.code,spec.x1.code2,spec.x1.chat,spec.x1.chat2,copies.x4,copies.x16,distinct.n8,distinct.n32,sparkdash.c32.code" \
  --max-tokens 128 --rounds 2
```

## Final Verified Live GB10 Results (Final Stacked `A7+B8+C6`, Default Zero Tuning Env Vars, `GPU_APPS=0`)

- **Quality (16,384-row KL <= `0.021930`):** **`decode16 = 0.0192824` (`max_kl=3.6554`, `34.30 s`, `KL_GATE_PASS`)**, **`prefill = 0.0202219` (`max_kl=5.9288`, `5.92 s`, `KL_GATE_PASS`)**.
- **Exact Greedy Parity:** **`24/24` bit-exact SHA-256** across `x1`, `x4`, `x16` (`all_passed: true`, `negative_control_ok: true`, `SERVE_ERR_COUNT=0`).
- **Single-Stream `bench-decode 64`:** **`74.79 tok/s`** (`13.37 ms/tok`, `BENCH_OK`).
- **Tests, Lint & Spills:** `blood check` OK, `0` lint findings in `pkg/`, `26/26` Blood tests, `4/4` bench harness tests, **`KERN_WARNINGS=0`, `KERN_NONZERO_SPILLS=0`, `KERN_NONZERO_STACK=0`, `EXPORTS=50`**, **`GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`**.

| Cell (`rounds=3`, `max_tokens=128`) | Measured Median / Peak | Wave 8 Baseline | vs Wave 8 |
|---|---:|---:|---:|
| `cold.8192` | `7,213.78 / 7,745.56 tok/s` *(1 host-compile outlier round; peak `+6.02%`)* | `7,305.7 tok/s` | `-1.26%` *(peak `+6.02%`)* |
| **`cold.32768`** | **`7,621.78 / 7,633.69 tok/s`** *(`0.39%` noise)* | `7,570.1 tok/s` | **`+0.68%` (BEATS)** |
| **`plain.x1`** | **`74.64 / 74.65 tok/s`** | `71.81 tok/s` | **`+3.94%` (BEATS)** |
| `spec.x1.code` | `203.81 / 208.01 tok/s` *(2r: `208.40`; 5-cell: `210.86`)* | `227.5 tok/s` | `-10.41%` |
| `spec.x1.code2` | `175.28 / 176.86 tok/s` | `224.0 tok/s` | `-21.75%` |
| **`spec.x1.chat`** | **`120.92 / 123.92 tok/s`** | `113.0 tok/s` | **`+7.01%` (BEATS)** |
| **`spec.x1.chat2`** | **`115.91 / 116.22 tok/s`** | `97.0 tok/s` | **`+19.49%` (BEATS)** |
| **`copies.x4`** | **`569.74 / 575.38 tok/s`** | `220.2 tok/s` | **`+158.74%` (2.59× BEATS)** |
| **`copies.x16`** | **`1,253.46 / 1,257.01 tok/s`** | `579.5 tok/s` | **`+116.30%` (2.16× BEATS)** |
| **`distinct.n1`** | **`146.25 / 146.97 tok/s`** | `137.6 tok/s` | **`+6.29%` (BEATS)** |
| **`distinct.n8`** | **`337.50 / 348.06 tok/s`** | `328.3 tok/s` | **`+2.80%` (BEATS)** |
| `distinct.n16` | `452.72 / 455.05 tok/s` | `469.2 tok/s` | `-3.51%` |
| **`distinct.n32`** | **`628.49 / 640.86 tok/s`** | `624.9 tok/s` | **`+0.57%` (BEATS)** |
| **`sparkdash.c32.code`** | **`1,900.38 / 1,900.39 tok/s`** | `1,644.2 tok/s` | **`+15.58%` (BEATS)** |

See [GAP.md](GAP.md) for the full roofline model, A/B decision matrices, `Q4_PROFILE=2` kernel breakdowns, and Blood `v0.0.19` toolchain evaluation.
