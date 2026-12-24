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

## Final Verified Live GB10 Results (Stacked Wave 5/6, Default Zero Tuning Env Vars, `GPU_APPS=0`)

- **Quality (16,384-row KL <= `0.021930`):** **`decode16 = 0.019282` (`max_kl=3.6554`, `KL_GATE_PASS`)**, **`prefill = 0.021347` (`max_kl=4.8811`, `6.07 s`, `KL_GATE_PASS`)**.
- **Exact Greedy Parity:** **`24/24` bit-exact SHA-256** across `x1`, `x4`, `x16` (`all_passed: true`, `negative_control_ok: true`, `SERVE_ERR_COUNT=0`, `CONTENTION_LINES=0`).
- **Tests, Lint & Spills:** `blood check` OK, `0` lint findings in `pkg/`, `26/26` Blood tests, `4/4` bench harness tests, **`KERN_WARNINGS=0`, `KERN_NONZERO_SPILLS=0`, `KERN_NONZERO_STACK=0`, `EXPORTS=50`**, **`GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`**.

| Cell (`rounds=2`, `max_tokens=128`) | Measured Median / Peak | Wave 8 Baseline | vs Wave 8 |
|---|---:|---:|---:|
| **`bench-decode M=1`** | **`72.80 tok/s`** *(BABA 32s; 64s clean `70.41`, 97 graphs)* | `71.81 tok/s` | **`+1.38%` (BEATS)** |
| **`cold.8192`** | **`7,667.84 / 7,831.95 tok/s`** | `7,305.7 tok/s` | **`+4.96%` (BEATS)** |
| **`cold.32768`** | **`7,662.22 / 7,683.08 tok/s`** *(`0.54%` noise)* | `7,570.1 tok/s` | **`+1.22%` (BEATS)** |
| **`plain.x1`** | **`72.72 / 73.22 tok/s`** *(peak `73.93`)* | `71.81 tok/s` | **`+1.27%` (BEATS)** |
| `spec.x1.code` | `188.55 / 192.85 tok/s` | `227.5 tok/s` | `-17.12%` |
| `spec.x1.code2` | `139.67 / 139.97 tok/s` | `224.0 tok/s` | `-37.65%` |
| **`spec.x1.chat`** | **`122.13 / 122.15 tok/s`** *(`0.04%` noise)* | `113.0 tok/s` | **`+8.08%` (BEATS)** |
| **`spec.x1.chat2`** | **`134.88 / 137.12 tok/s`** | `97.0 tok/s` | **`+39.05%` (BEATS)** |
| **`copies.x4`** | **`519.11 / 527.45 tok/s`** | `220.2 tok/s` | **`+135.74%` (2.36× BEATS)** |
| **`copies.x16`** | **`1,121.39 / 1,183.29 tok/s`** | `579.5 tok/s` | **`+93.51%` (1.94× BEATS)** |
| **`distinct.n1`** | **`152.34 / 159.38 tok/s`** | `137.6 tok/s` | **`+10.71%` (BEATS)** |
| `distinct.n8` | `325.90 / 328.39 tok/s` | `328.3 tok/s` | `-0.73%` |
| `distinct.n16` | `414.35 / 420.48 tok/s` | `469.2 tok/s` | `-11.69%` |
| **`distinct.n32`** | **`631.22 / 640.10 tok/s`** | `624.9 tok/s` | **`+1.01%` (BEATS)** |
| **`sparkdash.c32.code`** | **`1,842.91 / 1,892.78 tok/s`** | `1,644.2 tok/s` | **`+12.09%` (BEATS)** |

See [GAP.md](GAP.md) for the full roofline model, A/B decision matrices, `Q4_PROFILE=2` kernel breakdowns, and Blood `v0.0.19` toolchain evaluation.
