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

## Final Verified Live GB10 Results (Stacked Wave 2 `45d43bc`, Default Zero Tuning Env Vars, `GPU_APPS=0`)

- **Quality (16,384-row KL <= `0.021930`):** `decode16 = 0.019385` (PASS), `prefill = 0.023206` on full stacked Wave 2 (`0.021926` PASS when isolating Wave 1 `q4_attn_glue`, attributing `+0.001280` strictly to Wave 2 Q8 attention).
- **Exact Greedy Parity:** `24/24` bit-exact SHA-256 across `x1`, `x4`, `x16` (`all_passed: true`, `negative_control_ok: true`).
- **Tests, Lint & Spills:** `blood check` OK, `0` lint findings, `26/26` Blood tests, `4/4` bench harness tests, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`, `EXPORTS=50`, `WARNINGS=0` (`KERN_NONZERO_SPILLS=1` in `k_hc_mxfp8_down_act_small_m<32>`).

| Cell (`rounds=2`, `max_tokens=128`) | Measured Median / Peak | Wave 8 Baseline | vs Wave 8 |
|---|---:|---:|---:|
| `bench-decode M=1` (64 steps) | `71.13 tok/s` (`14.06 ms`, 97 graphs) | `71.81 tok/s` | `-0.95%` |
| `cold.8192` | `6,376.06 / 6,383.85 tok/s` | `7,305.7 tok/s` | `-12.72%` |
| `cold.32768` | `6,458.61 / 6,471.13 tok/s` | `7,570.1 tok/s` | `-14.68%` |
| **`plain.x1`** | **`71.87 / 73.27 tok/s`** | `71.81 tok/s` | **`+0.08%` (BEATS)** |
| `spec.x1.code` | `181.24 / 184.55 tok/s` | `227.5 tok/s` | `-20.33%` |
| `spec.x1.code2` | `134.82 / 139.42 tok/s` | `224.0 tok/s` | `-39.81%` |
| **`spec.x1.chat`** | **`115.88 / 118.36 tok/s`** | `113.0 tok/s` | **`+2.55%` (BEATS)** |
| **`spec.x1.chat2`** | **`126.10 / 126.88 tok/s`** | `97.0 tok/s` | **`+30.00%` (BEATS)** |
| **`copies.x4`** | **`516.08 / 545.16 tok/s`** | `220.2 tok/s` | **`+134.37%` (2.34× BEATS)** |
| **`copies.x16`** | **`1,161.06 / 1,187.27 tok/s`** | `579.5 tok/s` | **`+100.36%` (2.00× BEATS)** |
| **`distinct.n8`** | **`329.43 / 334.88 tok/s`** | `328.3 tok/s` | **`+0.34%` (BEATS)** |
| `distinct.n16` | `437.22 / 446.58 tok/s` | `469.2 tok/s` | `-6.82%` |
| `distinct.n32` | `614.95 / 619.41 tok/s` | `624.9 tok/s` | `-1.59%` |
| **`sparkdash.c32.code`** | **`1,746.73 / 1,832.05 tok/s`** | `1,644.2 tok/s` | **`+6.24%` (BEATS)** |

See [GAP.md](GAP.md) for the full roofline model, A/B decision matrices, `Q4_PROFILE=2` kernel breakdowns, and Blood `v0.0.19` toolchain evaluation.
