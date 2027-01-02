<p align="center">
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&logoColor=white" alt="Follow @jayleaton"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee: Support"></a>
</p>

Follow me on X for more updates: https://x.com/jayleaton  
Support my work here: https://buymeacoffee.com/jayleaton

# `qwen4-blood-spark`

Native **[Blood](https://blood-lang.org) (`v0.0.19`, [anomalyco/blood](https://github.com/anomalyco/blood)) + `sm_121a` CUDA** inference engine for **[Qwen4-35B-A3B EXL3 (4.08v2)](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3)** with **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculative decoding**, targeting NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5x, CUDA 13.x).

## Quick Start (One Command)

```bash
git clone https://github.com/jayleaton/qwen4-blood-spark.git
cd qwen4-blood-spark
./run.sh start
```

`./run.sh start` downloads both checkpoints from Hugging Face into `$HOME/models` (`jayleaton/Qwen4-35B-A3B-EXL3` and `RadixArk/Qwen4-35B-A3B-Dflash2`, skipping optional unused files), compiles the `sm_121a` CUDA libraries and release `./qwen4-blood` binary (automatically handling ARM64 Linux `clang` builtin header detection), starts the OpenAI-compatible server on `http://127.0.0.1:8000/v1`, and waits until `/health` is ready.

> **Prerequisites (NVIDIA DGX Spark / Linux ARM64):** CUDA 13.x Toolkit (`nvcc`), `clang`, `make`, Blood `v0.0.19` (`./setup.sh` prints the exact install snippet if missing), Hugging Face CLI (`pip install -U 'huggingface_hub[cli]'`, optional if weights are pre-staged), `curl`, and `python3`.

### Managing the Server & Manual Steps

```bash
./run.sh check                     # verify GPU, nvcc, clang, Blood v0.0.19, hf CLI, weights, and build
./run.sh status                    # check PID, /health, /v1/models, and log path
./run.sh logs -f                   # stream server logs
./run.sh restart                   # cleanly restart the server
./run.sh stop                      # cleanly stop the server and release GPU memory

# Use pre-staged local checkpoints, bind externally, or run in the foreground
./run.sh start --model /path/to/Qwen4-35B-A3B-EXL3 --drafter /path/to/Qwen4-35B-A3B-Dflash2
./run.sh start --host 0.0.0.0 --port 8000
./run.sh start --foreground
./run.sh start --no-drafter

# Or run the individual stages manually
./fetch.sh "$HOME/models"          # download weights + DFlash2 drafter from Hugging Face
./setup.sh                         # build sm_121a CUDA libraries + release ./qwen4-blood binary
```

Override `HOST`, `PORT`, `MODELS_DIR`, `MODEL_DIR`, `DRAFTER_DIR`, `NVCC`, or `BLOOD` via environment variables (run `./run.sh --help`, `./setup.sh --help`, or `./fetch.sh --help` for all options).

### Smoke Test

```bash
# Check loaded model
curl -s http://127.0.0.1:8000/v1/models

# Chat completion (OpenAI-compatible)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-EXL3-408v2",
    "messages": [{"role": "user", "content": "Explain GPU matrix multiplication in two sentences."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 128,
    "temperature": 0
  }'
```

### API Features

`/v1/chat/completions` and `/v1/completions` follow the OpenAI format:

- **Streaming:** `"stream": true` sends tokens as they are generated. If the client disconnects, its request is cancelled.
- **Tool calls:** `tools`, `tool_choice` (`auto`, `none`, `required`, or a named function), and tool history in `messages`. `required` and named functions turn thinking off for that reply.
- **Sampling:** `temperature`, `top_p`, `top_k`, and `seed`. The default is greedy (`temperature` 0). The same seed gives the same text, with or without drafting.
- **JSON:** `response_format` of `json_object` or `json_schema` keeps the reply well-formed JSON, unless `max_tokens` cuts it short. A short instruction (with the schema, if any) is added to the system text. The schema itself is not enforced.
- **Other fields:** `stop`, and message `content` as a string or a list of text parts. Without `max_tokens`, a chat reply may use the rest of the 131,072-token context.
- **Prompt reuse:** up to 16 prompts stay in GPU memory, so a follow-up turn only runs its new tokens. A long shared start (1,024+ tokens, such as a system prompt or document) is saved when a second prompt repeats it, and reused from the third on. See `usage.prompt_tokens_details.cached_tokens`.
- **API key:** set `QWEN4_API_KEY` before `./run.sh start` to require `Authorization: Bearer <key>` on everything but `/health`.

All running requests share 131,072 tokens of KV memory. New requests wait for room, and if running replies outgrow it together, the newest one ends early with `finish_reason` `"length"`.

Not supported: image, audio, or video input, `n`, `logprobs`, frequency and presence penalties, `/v1/responses`, and `/v1/embeddings`.

## Architecture

- **`pkg/cuda_ffi`** — Zero-overhead CUDA Driver API (`libcuda.so.1`) + kernel ABI bridge (`cuda_shim.c`, companion `q4_glue.cu`), linear RAII device buffers/streams/graphs, and effect-typed `Cuda` service (`Live` / `Mock`).
- **`pkg/weights`** — Zero-copy `mmap` safetensors loader, resident PLE 3-gram embedding table prewarm, and load-time MXFP8/EXL3 weight upload.
- **`pkg/model`** — Full 40-layer Qwen4 hybrid engine: 30 GDN (Gated DeltaNet, `C=32` 1-wave WY prefill + native FP16 SSM decode + `ReplaySSM`) + 10 QSA sparse-attention layers, 81 Hyper-Connections, 256-expert top-8 EXL3 MoE + shared expert, certified 4-bit LM-head screen + exact 8-bit rescore, CUDA Graph capture/replay, and 5-layer DFlash2 drafter with 64K shortlist + Step-2 read-only chaining.
- **`pkg/tokenizer`** — Pure-Blood BPE tokenizer + Qwen4 chat template.
- **`pkg/spec`** — Option B continuous batching scheduler, greedy verification (`@budget(max_heap_allocs: 0)`), seeded sampling, JSON guide, `VL3` adaptive draft width, and `LiveWindow`.
- **`pkg/server`** — OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`, streaming & non-streaming), tool-call parsing, and token choice.
- **`pkg/app`** — CLI entrypoint (`inspect-checkpoint`, `bench-decode`, `kl-eval`, `serve`).
- **`kernels/`** — Hand-tuned `sm_121a` CUDA kernel library (`libq4_kernels.so`, ABI v1, 50 exported C entry points).
- **`bench/`** — Paired ABBA Wave-8 benchmark harness (`abba_bench.py`), 24/24 exact SHA-256 parity verifier (`parity_check.py`), and harness unit tests (`test_harness.py`).

## Manual Build, Benchmarks & Verification

### 1. Build (automated via `./setup.sh` or manual)
```bash
./setup.sh
```
Or step by step:
```bash
cd kernels
make -j"$(nproc)" build/libq4_kernels.so
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -gencode arch=compute_121a,code=compute_121a \
  --expt-relaxed-constexpr -Xcompiler -fPIC -Xptxas -v -lineinfo -shared \
  ../pkg/cuda_ffi/q4_glue.cu -o build/libq4_glue.so -lcudart
cd ..
blood pkg lock
blood build --release app.main -o qwen4-blood
rm -f package.lock
```

### 2. Local Checks & Unit Tests (Blood `v0.0.19`)
```bash
blood pkg lock
blood check
blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app
BLOOD_NO_VERDICT_CACHE=1 blood test
rm -f package.lock
python3 -B bench/test_harness.py
```

### 3. Benchmarks, Parity & Quality Gates
```bash
export LD_LIBRARY_PATH=$PWD/kernels/build:${LD_LIBRARY_PATH:-}

# Single-stream CUDA Graph decode benchmark (64 steps)
./qwen4-blood bench-decode <model_dir> kernels/build/libq4_kernels.so 64

# 16,384-row KL quality gate (decode16 & prefill, target <= 0.021930)
./qwen4-blood kl-eval <model_dir> kernels/build/libq4_kernels.so <ref_top128.safetensors>
./qwen4-blood kl-eval <model_dir> kernels/build/libq4_kernels.so <ref_top128.safetensors> prefill

# 24/24 exact SHA-256 greedy parity & 12-cell Wave-8 benchmark (with ./run.sh start running)
python3 -B bench/parity_check.py --url http://127.0.0.1:8000 --max-tokens 64
python3 -B bench/abba_bench.py --url-a http://127.0.0.1:8000 \
  --cells "cold.8192,cold.32768,plain.x1,spec.x1.code,spec.x1.code2,spec.x1.chat,spec.x1.chat2,copies.x4,copies.x16,distinct.n8,distinct.n32,sparkdash.c32.code" \
  --max-tokens 128 --rounds 2
```

## Final Verified Live GB10 Results (Isolated Paired ABBA `A1->B1->B2->A2`, Default Zero Tuning Env Vars, `GPU_APPS=0`)

- **Quality (16,384-row KL <= `0.021930`):** **`decode16 = 0.0202441` (`argmax_misses=670`, `32.08 s`, `KL_GATE_PASS`)**, **`prefill = 0.0205378` (`max_kl=2.6424`, `argmax_misses=731`, `6.01 s`, `KL_GATE_PASS`)**.
- **Exact Greedy Parity:** **`24/24` bit-exact SHA-256** across `x1`, `x4`, `x16` (`all_passed: true`, `negative_control_ok: true`, `SERVE_ERR_COUNT=0`).
- **Single-Stream `bench-decode 64` (warm):** **`77.67 tok/s`** (`12.88 ms/tok`, `graphs_replayed=97`, `BENCH_OK`, `+8.16%` vs published Wave 8 `71.81 tok/s`).
- **Tests, Lint & Spills:** `blood check` OK, `0` lint findings in `pkg/`, `26/26` Blood tests, `4/4` bench harness tests, `ABI_OK`, **`KERN_WARNINGS=0`, `KERN_NONZERO_SPILLS=0`, `KERN_NONZERO_STACK=0`, `EXPORTS=50`**, **`GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`**.
- **17/17 Serve Cells (+ `bench-decode 64`) in Live Isolated Paired ABBA (`--prompt-pack wave8`, `A1->B1->B2->A2` + OS page-cache drop between arms, `rounds_per_arm=2`, `max_tokens=128`, `blood_serve_err=0`):**

| Cell (`--prompt-pack wave8`, `max_tokens=128`) | Blood Median / Peak | Blood Noise | Live Wave 8 Median | vs Live Wave 8 |
|---|---:|---:|---:|---:|
| **`bench-decode 64` (warm)** | **`77.67 tok/s`** (`12.88 ms/tok`) | — | `71.81 tok/s` *(published)* | **`+8.16%` (BEATS)** |
| **`cold.8192`** | **`7,768.93 / 7,819.47 tok/s`** | `1.64%` | `6,211.01 tok/s` | **`+25.08%` (BEATS)** |
| **`cold.32768`** | **`7,666.64 / 7,708.12 tok/s`** | `0.79%` | `6,710.74 tok/s` | **`+14.24%` (BEATS)** |
| **`plain.x1`** | **`76.83 / 77.24 tok/s`** | `1.21%` | `72.23 tok/s` | **`+6.37%` (BEATS)** |
| **`spec.x1.code`** | **`194.03 / 195.61 tok/s`** | `1.24%` | `194.02 tok/s` | **`+0.01%` (within noise)**\* |
| **`spec.x1.code2`** | **`262.16 / 263.14 tok/s`** | `1.22%` | `255.51 tok/s` | **`+2.60%` (BEATS)** |
| **`spec.x1.chat`** | **`143.26 / 145.40 tok/s`** | `1.65%` | `114.45 tok/s` | **`+25.17%` (BEATS)** |
| **`spec.x1.chat2`** | **`116.38 / 116.73 tok/s`** | `0.58%` | `99.45 tok/s` | **`+17.02%` (BEATS)** |
| **`distinct.n1`** | **`167.26 / 175.19 tok/s`** | `8.26%` | `116.33 tok/s` | **`+43.78%` (BEATS)** |
| **`copies.x4`** | **`581.14 / 600.56 tok/s`** | `6.57%` | `429.52 tok/s` | **`+35.30%` (BEATS)** |
| **`copies.x16`** | **`1,019.38 / 1,102.10 tok/s`** | `16.00%` | `750.16 tok/s` | **`+35.89%` (BEATS)** |
| **`distinct.n8`** | **`378.97 / 386.31 tok/s`** | `14.63%` | `349.43 tok/s` | **`+8.45%` (BEATS)** |
| **`distinct.n16`** | **`486.65 / 490.15 tok/s`** | `2.63%` | `468.74 tok/s` | **`+3.82%` (BEATS)** |
| **`distinct.n32` (`--parallel 32`)** | **`645.60 / 649.28 tok/s`** *(p=16: `666.29`)* | `2.31%` | `548.42 tok/s` | **`+17.72%` (BEATS)** |
| **`sparkdash.c32.code`** | **`1,584.87 / 1,876.36 tok/s`** | `37.77%` | `639.42 tok/s` | **`+147.86%` (2.48× BEATS)** |
| **`sparkdash.c32.structured`** | **`1,970.41 / 2,010.10 tok/s`** | `3.06%` | `1,338.16 tok/s` | **`+47.25%` (BEATS)** |
| **`sparkdash.c32.json`** | **`968.67 / 1,058.45 tok/s`** | `13.32%` | `901.80 tok/s` | **`+7.42%` (BEATS)** |
| **`sparkdash.c32.prose`** | **`1,134.81 / 1,183.46 tok/s`** | `16.63%` | `767.72 tok/s` | **`+47.82%` (BEATS)** |

*\*Note on `spec.x1.code`: the `+0.01%` delta (`194.03` vs `194.02 tok/s`) sits well inside the `1.24%` run-to-run noise band and should be read as an effective tie with Live Wave 8.*

See [GAP.md](GAP.md) for the full roofline model, A/B decision matrices, `Q4_PROFILE` kernel breakdowns, and Blood `v0.0.19` toolchain evaluation.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). External model and drafter checkpoints are governed by their respective upstream licenses.
