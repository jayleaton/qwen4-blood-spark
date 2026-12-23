# Field Scan: Qwen4-35B-A3B on NVIDIA DGX Spark (GB10, `sm_121a`) & Blood Language (`FIELD.md`)

**Date:** 2026-12-23  
**Target pair:** Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, 40 layers, 256 experts / top-8, 30 GDN + 10 sparse full-attention, 4-stream hyper-connections, PLE n-gram table) × NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 128 GB unified LPDDR5x, `235.8 GB/s` raw DRAM read roof, `148–176 TFLOPS` MXFP8).

---

## 1. Public Engines, Checkpoints & Comparable GB10 Benchmarks

| Date | URL / Source | Hardware | Engine | Quant / Format | Prefill (tok/s) | Plain Decode x1 | Drafted Decode x1 + Drafter | Batched / x16 / c=32 | License | Reusable Code / Weights |
|---|---|---|---|---|---:|---:|---|---|---|
| 2026-12-12 | Internal baseline (`qwen4-spark-exl3-pr/spark/`, TensorFold `c05d9ff3b8` + patches `0001–0012` Wave 8) | 1× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB) | TensorFold CUDA (Zig 0.17.0 + CUDA 13.0) | EXL3 4.08 bpw v2 (`jayleaton/Qwen4-35B-A3B-EXL3` @ `e1bc8c635a79`) | 8K: **7,305.7** (peak 7,308.7) / 32K: **7,570.1** (peak 7,587.0) | **71.81** (peak 72.4; 1r 13.72 ms) | Option B (DFlash2 BF16 + MTP): code **227.5** (peak 229.6) / chat **113.0** (peak 117.4) | x4: 220.2 / x16: **579.5**; Distinct N=32: 624.9; `c=32` code **1,644.2** / struct 1,528.0 / json 1,035.6 / prose 761.2 | Apache-2.0 (engine + checkpoint); MIT (recipe); Drafter: **none declared** | Checkpoint weights (pre-staged locally, Apache-2.0); TensorFold Wave 1–8 algorithmic ideas (`union4`, certified 4-bit head screen, ReplaySSM, MXFP8 HC) |
| 2026-12-12 | `jayleaton/Qwen4-35B-A3B-EXL3` (`r9700/` & `mac/` folders in baseline repo, comparable reference) | Mac Studio M5 Ultra (1,148 GB/s DRAM roof) | TensorFold Metal RC13 | EXL3 4.08 bpw v2 + DFlash2 **Q4** (`--drafter-bits 4`) vs BF16 (`--drafter-bits 0`) | — | 147.9 (92% DRAM roof) | BF16 DF2: 342.0 code / 199.6 chat -> **Q4 DF2: 348.4 code / 208.5 chat (+1.9% / +4.5%)** | c=32: 1,347.4 code / 1,252.9 chat | Apache-2.0 | Proves DFlash2 Q4 quantization beats BF16 drafter with zero quality loss (strict target verification) |
| 2026-12 | `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b218715`) | Any | SGLang SpecForge v1 (`c19e9c7d`) / TensorFold | BF16 (0.79 GB, 5 sliding-window layers, `block_size=8`, taps `[19,23,27,31,35]`) | n/a | n/a | Drafter checkpoint only | n/a | **NONE DECLARED** (read-only local use; never redistribute) | Pre-staged locally for Option B parity & Q4/MXFP8 drafter quantization tests |
| 2026-12 | `https://github.com/turboderp-org/exllamav3` | NVIDIA SM80–SM120 | ExLlamaV3 (Python/C++/CUDA) | EXL3 (`mul1` trellis codebook, 16×16 tiles, FWHT-128) | Not measured on GB10 for Qwen4-35B-A3B | Not measured on GB10 (historically slower than TF on laptop: 38.6 vs 50.4 tok/s) | — | — | MIT | Reference `mul1` trellis dequant codebook & quantization spec |
| 2026-12 | `https://github.com/vllm-project/vllm` & `https://github.com/sgl-project/sglang` | NVIDIA GB10 / SM120 | vLLM / SGLang | FP8 / NVFP4 (no native EXL3 4.08bpw + PLE + QSA + HC support on GB10) | No measured GB10 Qwen4-35B-A3B EXL3 numbers (on 6000, vLLM excels on FP8 prefill, trails TF 1-stream decode 141 vs 313 tok/s) | No measured GB10 Qwen4-35B-A3B EXL3 numbers | SGLang originated DFlash2 SpecForge format | — | Apache-2.0 | SpecForge DFlash2 architecture spec |
| 2026-12 | `https://github.com/ggml-org/llama.cpp` | NVIDIA GB10 | llama.cpp (GGUF) | GGUF Q4_K_M / IQ4_XS (not EXL3) | No measured GB10 Qwen4-35B-A3B numbers; community reports ~40–55 tok/s plain on 35B-A3B GGUF class on GB10 | No public result above Wave 8 | — | — | MIT | None needed (EXL3 checkpoint is fixed) |

**Field takeaway:** Wave 8 (`qwen4-spark-exl3-pr/spark/`) is currently the **strongest known result** for Qwen4-35B-A3B on a single NVIDIA DGX Spark (GB10), by a wide margin over any public GGUF/vLLM/SGLang report. No public result exceeds our measured GB10 hardware roof (`235.8 GB/s` DRAM / `148–176 TFLOPS` MXFP8). Our floor to beat is therefore **Wave 8 itself**, and our ceiling target is **the GB10 silicon roof**.

---

## 2. Blood Language (`anomalyco/blood`, `v0.0.19`) Field & Capability Audit

**URL:** `https://github.com/anomalyco/blood`  
**Release audited:** `v0.0.19` (released 2026-12-22; verified binaries on both Linux `x86_64` `#5e13f0cd` and Linux `arm64` `#834b4810`, store vintage `#c0ae8ad1`).

### Strengths for a High-Performance LLM Runtime
1. **Zero-RC, zero-GC ownership:** 24-byte `Vec`/`buf`/`str` buffers with affine move semantics and `linear struct` handles — ideal for GPU device buffers (`DevBuf`), `CUstream`, `CUgraphExec`, and `std.ReadMap` (mmap) with compile-time leak prevention.
2. **Static hot-path allocation verification:** `@budget(max_heap_allocs: 0, max_buffer_copies: 0)` in test wrappers enforces zero heap churn on the decode loop.
3. **First-class C ABI FFI (`extern service`, `@repr(C)`, `c_sources`):** Compiles C11 shims via Clang 18+/23+ directly inside `package.blood` (`Ffi { symbols: [...], linux: Link { c_sources, libs } }`), with `@ptr` zero-overhead raw pointer passing and zero hidden marshaling.
4. **Effect-typed hardware abstraction:** `pub service Cuda` with `cuda_ffi.Live` (real GPU via `dlopen("libcuda.so.1")` + `libq4_kernels.so`) and `cuda_ffi.Mock` (pure CPU deterministic mock) lets the entire runtime, weight loader, KV tierer, scheduler, and speculator compile and pass unit tests on non-GPU x86_64 machines while running at zero-cost native speed on Spark aarch64.
5. **Built-in systems primitives:** `std.sys.Fs.mmap_ro_fd` (`std.ReadMap`), `std.sys.Poll` (`epoll`), `std.sys.Uring` (Linux `io_uring`), `std.json`, `std.perf.now_ns()`, `std.tasks.par_for_chunks_mut`, and first-party `pkg/http` / `pkg/gpu` / `pkg/blas` patterns.

### Honest Pre-Alpha (`v0.0.19`) Gaps & Workarounds
1. **No GPU / CUDA backend in the Blood compiler:** Blood emits CPU LLVM IR (x86-64 / arm64 / wasm32) only; it cannot compile `sm_121a` PTX/SASS or `mma.sync` / `L2::evict_first` / PDL kernels. **Resolution:** Write the host engine, safetensors/EXL3/PLE loader, KV cache + NVMe tierer, CUDA Graph manager, BPE tokenizer, DFlash2/MTP speculative orchestrator, and HTTP/SSE server in Blood; compile `sm_121a` CUDA kernels via `nvcc` 13.2 into `libq4_kernels.so` + `q4_kernels.fatbin` behind `pkg/cuda_ffi`.
2. **No `f16`/`bf16` primitive arithmetic type in Blood std:** Activations and weights in `F16`/`BF16` must be represented as `u16` bit patterns on host (converted via small pure-Blood `bf16_to_f32` / `f16_to_f32` helpers for unit tests) while staying native on GPU.
3. **No raw `madvise` / `POSIX_FADV_DONTNEED` / `pread` with `O_DIRECT` in `std.sys.Fs`:** `std.ReadMap` handles `mmap` cleanly, but GB10 unified-memory tuning (`madvise(MADV_WILLNEED)`, `cuMemHostRegister`, `posix_fadvise(DONTNEED)`, `io_uring` file reads for 40.96 GB PLE + NVMe KV spill) lives cleanly in our small C11 shim (`pkg/cuda_ffi/cuda_shim.c`) behind Blood's `Ffi` allowlist.
4. **Pre-alpha language ergonomics:** No `import` aliases (fully qualified package paths), no `/* */` comments, second-class closures only (no closures in struct fields — use tagged enum dispatch / explicit state structs for scheduler callbacks), checked integer arithmetic by default (use `@overflow(wrap)` on tight hash/BPE/n-gram inner loops).
5. **Untested `linux-arm64` + `c_sources` + `-ldl` + Clang 18.1.3 combination:** Must be explicitly verified on Spark aarch64 (including `BLOOD_CPU` flags on Grace CPU Neoverse V2 / Armv9) before claiming green.
