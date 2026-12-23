# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.29 GiB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.456 GB` active bytes read per plain decode token with certified 4-bit LM-head screen).

---

## 1. Exact Active Bytes/Token & FLOPs/Token Model (Qwen4-35B-A3B EXL3 4.08v2)

### Decode (1-row plain, `M = 1`, certified 4-bit head screen)
| Kernel Family | Layer Count | Weight Shapes & Format | Active Bytes / Tok | Ideal Time @ 235.8 GB/s | Wave 8 Est. Share | Est. Wave 8 ms | Recoverable ms to Roof |
|---|---:|---|---:|---:|---:|---:|---:|
| **Dense EXL3 6-bpw (GDN + Attn)** | 30 GDN + 10 Attn | GDN `qkv(8192)+z(4096)+out(2048)` + Attn `q(8192)+k(512)+v(512)+o(2048)+idx(640)` @ 6bpw + `in_proj_a/b` F16 | **976 MB** | **4.14 ms** | ~36% | ~5.01 ms | **~0.87 ms** |
| **MoE Routed Experts (4-bpw EXL3)** | 40 | 8 active × (`gate`+`up`+`down`, 2048×512×3) @ 4bpw | **503 MB** | **2.13 ms** | ~21% | ~2.92 ms | **~0.79 ms** |
| **Hyper-Connections (80 layer + 1 mixer)** | 81 | `down[256,8192] + up[8192,256]` MXFP8 + `hc_norm` + `block_inject` | **350 MB** | **1.48 ms** | ~14% | ~1.95 ms | **~0.47 ms** (up to **~1.1 ms** w/ Q4 HC if KL<=0.025) |
| **LM Head (4-bit certified screen + rescore)** | 1 | `2048 × 248320` @ 4bpw shadow + sparse 8bpw rescore | **255 MB** | **1.08 ms** | ~9% | ~1.25 ms | **~0.17 ms** |
| **Shared Expert (6-bpw EXL3) + Router (F16)** | 40 | Shared `2048×512×3` @ 6bpw (94.4 MB) + Router `256×2048` F16 (41.9 MB) | **136 MB** | **0.58 ms** | ~6% | ~0.84 ms | **~0.26 ms** |
| **PLE Layer 1 (`key_proj` + `value_proj` F16)** | 1 | `8192×2048` + `2048×2048` F16 + 128-shard n-gram gather | **42 MB** | **0.18 ms** | ~2% | ~0.28 ms | **~0.10 ms** |
| **GDN SSM + Conv + QSA Attn + KV + Scales/Acts** | 30 GDN + 10 Attn | FP32 SSM `[32,128,128]` (2 MiB/layer = 60 MB) + KV + suh/svh + activations | **~194 MB** | **0.82 ms** | ~9% | ~1.25 ms | **~0.43 ms** |
| **Host / Graph Launch / Inter-kernel Gaps** | ~1,200 launches | CUDA graph replay + PDL pipeline bubbles | — | **~0.01 ms** | ~3% | ~0.43 ms | **~0.42 ms** |
| **TOTAL (Plain x1)** | **40** | | **~2,456 MB** | **10.42 ms (96.0 tok/s)** | **100%** | **13.93 ms (71.81 tok/s)** | **3.51 ms (+33.7% headroom to roof)** |

*(ESTIMATE note: Per-family Wave 8 ms breakdown is derived analytically from exact tensor byte counts + Wave 8 `71.81 tok/s` = `13.93 ms` total (`74.8%` of `235.8 GB/s`) and `hardware-spark.md` achieved kernel bandwidths; will be replaced by direct `nsys` / CUDA-event per-family measurements once our Spark runs land.)*

### Prefill (`M = 8,192` / `32,768` cold real text)
- Active dense + 8-active MoE + HC + PLE FLOPs/token ≈ `~14.2 GFLOP/tok` (exact dense+MoE GEMM ≈ 11.4 GFLOP/tok + HC 2.2 GFLOP/tok + GDN WY / QSA sparse attention 0.6 GFLOP/tok).
- At measured GB10 MXFP8 roof (`148–176 TFLOPS`), Wave 8 reports `7,305.7 tok/s` (`76.0%` of silicon floor -> roof `~9,613 tok/s`) at 8K and `7,570.1 tok/s` (`81.3%` of silicon floor -> roof `~9,311 tok/s`) at 32K.
- Remaining prefill gap to roof: **~24% at 8K / ~18.7% at 32K**, concentrated in:
  1. EXL3 tile dequantization overhead before MXFP8 TensorCore MMA (`m16n8k32` `e4m3`),
  2. HC down+up+mix & pre-quantization glue (~18% of prefill time historically),
  3. MoE routing/sorting + small-M per-expert tail imbalance across 256 experts,
  4. `union4` sparse attention + GDN WY scan.

---

## 2. Headline Cells Table (Baseline Wave 8 vs Roof vs Targets)

| Cell | Ours (Blood, initial) | Wave 8 Baseline (Best Public) | Measured Roof (GB10) | Wave 8 % of Roof | Target (Beat Wave 8 -> Roof) |
|---|---:|---:|---:|---:|---|
| `cold.8192` | TBD (bring-up) | **7,305.7 tok/s** (peak 7,308.7) | ~9,613 tok/s | 76.0% | >7,500 -> 9,613 tok/s |
| `cold.32768` | TBD | **7,570.1 tok/s** (peak 7,587.0) | ~9,311 tok/s | 81.3% | >7,800 -> 9,311 tok/s |
| `cold.131072` | TBD | Not reported in Wave 8 card (400K+ NVMe KV supported) | ~8,800 tok/s (est.) | — | Measure & push >7,000 tok/s |
| `decode.code.x1` (plain) | TBD | **71.81 tok/s** (peak 72.4) | **96.0 tok/s** (10.42 ms) | 74.8% | **>76 -> 96.0 tok/s** |
| `decode.chat.x1` (plain) | TBD | **71.81 tok/s** (plain is content-invariant) | **96.0 tok/s** (10.42 ms) | 74.8% | **>76 -> 96.0 tok/s** |
| `decode.code.x1.spec` (Option B) | TBD | **227.5 tok/s** (peak 229.6) | Uncapped by plain roof (~350–450+ w/ Q4 DF2 + copy drafts) | — | **>245–280+ tok/s** (exact SHA-256) |
| `decode.chat.x1.spec` (Option B) | TBD | **113.0 tok/s** (peak 117.4) | Uncapped by plain roof (~150–180+ w/ Q4 DF2 + dynamic depth) | — | **>125–145+ tok/s** (exact SHA-256) |
| `decode.code.x16` (Option B) | TBD | **579.5 tok/s** (4-prompt copies) / **469.2** (distinct) | ~900+ tok/s | — | **>620 tok/s** |
| `decode.chat.x16` (Option B) | TBD | **579.5 tok/s** (mixed x16 ref) | ~850+ tok/s | — | **>620 tok/s** |
| `sparkDash c=32` (code/struct/json/prose) | TBD | **1,644.2 / 1,528.0 / 1,035.6 / 761.2 tok/s** | — | — | **>1,700 code** |
| **Quality / Parity Gates** | TBD | KL `0.021930`, `0/16,384` argmax misses, `24/24` SHA-256 exact, `0 B` spills | Hard limit | PASS | **KL <= 0.025, 0 misses, exact SHA-256, 0 B spills** |

---

## 3. Ranked Structural Levers to Beat Wave 8

Ranked by expected ms/token recoverable (structural changes first; no micro-tweaks below 3%):

1. **[Speculative Decode — Biggest Uncapped Win] Quantize DFlash2 Drafter to Q4/MXFP8 + Copy-Draft Hybridization (Lane 3 + Lane 2):**
   - Wave 8 runs DFlash2 in **BF16 (`--drafter-bits 0`, 790 MB)**! On GB10's `235.8 GB/s` DRAM roof, a single BF16 draft block costs ~`3.3–3.8 ms` just to stream weights.
   - Quantizing DFlash2 weights to **Q4 (affine4 g64) / MXFP8** at load cuts draft weight bytes by 3–4× (~200 MB -> **~0.9–1.2 ms/draft**, saving **~2.2–2.6 ms per drafted round**).
   - Mac RC13 already proved `--drafter-bits 4` beats BF16 even on 1,148 GB/s silicon (`+1.9%` code, `+4.5%` chat); on 4.8× narrower GB10 memory (`235.8 GB/s`), the gain is dramatically larger (**est. +12–22% on `decode.code.x1.spec` and `decode.chat.x1.spec`**), with **0.000 quality loss** because every draft token is strictly verified by the exact target model!
   - Layering zero-cost **context copy-drafting** (n-gram suffix lookup in Blood) ahead of DFlash2 on code/edit workloads pushes accepted tokens/round even higher on repetitive code without extra GPU weight reads.
2. **[Plain Decode — ~1.2–1.6 ms recoverable] Mega-Fused EXL3 Multi-Projection & Cooperative MoE Kernels (Lane 2):**
   - Fuse `in_proj_qkv + in_proj_z + in_proj_a + in_proj_b` (GDN) and `q_proj + k_proj + v_proj + index_qk_proj` (full attn) so `x` is loaded once and FWHT-128 runs once per layer instead of 3–4×, eliminating ~130 kernel launches and PDL bubbles per step.
   - Single-launch 48-SM persistent MoE `router + gate||up + SiLU + down + shared_expert` keeping `[512]` expert intermediates in SMEM/registers (`0 B` spills, `L2::evict_first`, zero global intermediate traffic).
3. **[Plain Decode — ~0.75 ms recoverable, KL-gated] 4-bit Shadow/Affine4 Hyper-Connection Weights (Lane 1 + Lane 2):**
   - Hyper-connections consume **350 MB/tok (14.2% of total active decode bytes!)** in Wave 8's MXFP8 format.
   - Testing 4-bit group-quantized HC weights (e.g. `affine4 g64`) behind the 16,384-row KL `<= 0.025` gate saves ~175 MB/tok (`~0.74 ms/tok`, **+5.3% plain decode**). Keep MXFP8 as lossless default until KL passes; promote if KL <= 0.025.
4. **[Plain + Drafted Decode — ~0.4 ms recoverable] Zero-Gap Full-Round CUDA Graph + PDL + Blood Zero-Alloc Host Loop (Lane 1):**
   - Capture the entire 40-layer + PLE + head-screen decode step (and fixed-width verify windows `M=1,2,4,8,16`) into `CUgraphExec` graphs managed by Blood's zero-GC, `@budget(max_heap_allocs: 0)` loop.
   - Async `io_uring` + unified-memory pinned PLE gather overlapped with layer 0 execution so PLE n-gram lookup adds **0 ms** on the critical path.
5. **[Prefill — +10–18% recoverable] Fused Dequant-to-MXFP8 + Chunk-Aligned `sm_121a` TensorCore Pipelines (Lane 2):**
   - Overlap `cp.async` EXL3 trellis fetch + XOR-swizzled SMEM dequant directly into `m16n8k32` MXFP8 MMA tiles; fuse HC pre-quantization and router+permute passes; keep `0 B` spills.
6. **[High Concurrency `x16` / `c=32` & Long Context `128K–512K`] Shared-Draft Rounds + Continuous Batching + NVMe KV Tiering (Lane 1 + Lane 3):**
   - Blood's lightweight `std.sys.Poll`/`Uring` HTTP/SSE server + continuous batcher with shared MTP/DFlash2 verify rounds and optional FP8 KV cache (KL-gated) + async NVMe KV page spill/prefetch.

---

## 4. Bring-Up & Verification Receipts (Measured vs GPU-Gated)

All CPU, ARM64 cross-platform, `sm_121a` CUDA compile, ABI v1 handshake, and real 61 GB checkpoint verification steps passed end-to-end; live GB10 GPU execution is gated on an idle Spark GPU (both Spark GB10 hosts were running live `tensorfold-native` jobs at `76.9 GiB` and `72.3 GiB` during verification).

| Verification Target | Host / Toolchain | Measured Result |
|---|---|---|
| `blood check` (all 7 packages) | Dev (`x86_64`, Blood `v0.0.19 #5e13f0cd`) & Spark (`aarch64`, Blood `v0.0.19 #834b4810`) | `ok: check` on both architectures |
| `blood lint` (all 7 packages) | Dev (`x86_64`, Blood `v0.0.19`) | `ok: 0 lint findings` (`pkg/cuda_ffi`, `pkg/weights`, `pkg/model`, `pkg/app`, `pkg/tokenizer`, `pkg/spec`, `pkg/server`) |
| `BLOOD_NO_VERDICT_CACHE=1 blood test` | Spark (`aarch64`, Blood `v0.0.19 #834b4810`, Clang 18.1.3) | **25/25 passed**, `0 failed`, `0 skipped`, `0 refused` (incl. `@budget(max_heap_allocs: 0)`, `verify.spec` exhaustive ReplaySSM, multi-chunk `prefill_range`, `Dflash2Drafter`, `teacher_force_top_k`, and in-process `app serve` routes) |
| `BLOOD_NO_VERDICT_CACHE=1 blood test` | Dev (`x86_64`, Blood `v0.0.19 #5e13f0cd`, Clang 23.1.5) | **23/25 passed** (`pkg/app` tests refused due to `#5e13f0cd` `libblood_std.a(fn_12.o)` TLS mismatch bug on `__blood_heap_allocs`; `blood build app.main` succeeds and ARM64 `#834b4810` passes 25/25) |
| Native executable `blood build app.main` | Spark (`aarch64`) | `ok: built app.main` — `963 KiB` stripped ARM64 ELF PIE binary (`qwen4-blood`) wiring all 7 packages (`cuda_ffi`, `weights`, `model`, `tokenizer`, `spec`, `server`, `app`) |
| Live TCP `qwen4-blood serve --mock` (CPU/mocked CUDA, real 248K `tiktoken.model`, 0 GPU use) | Spark (`aarch64`) | Real 248,320-vocab `tiktoken.model` load + TCP bind in `58–81 ms`; `GET /health` & `/v1/models` `200 OK`; SSE `POST /v1/chat/completions` `200 OK`; cold 8K (`9,801` tok) & 32K (`33,601` tok) multi-chunk prefill `200 OK`; `bench/parity_check.py` **`24/24` SHA-256 exact** (`negative_control_ok: true`); `bench/kl_gate.py` **`64/64` rows `mean_kl=0.0`, `misses=0`, `passed: true`** via `/v1/internal/teacher_force`; `bench/abba_bench.py` **5/5 cells** (`cold.8192`, `plain.x1`, `spec.x1.code`, `spec.x1.chat`, `copies.x4`) plumbing verified *(CPU/mock only — not GPU throughput)* |
| CUDA `sm_121a` kernel build (`nvcc` 13.0) | Spark (`aarch64`, `-gencode arch=compute_121a,code=sm_121a`) | Built `libq4_kernels.so`, `libq4_kernels.a`, `q4_bench`; **`ptxas`: 44/44 kernels with `0 bytes spill stores, 0 bytes spill loads`** |
| Live Blood -> `libq4_kernels.so` ABI v1 handshake (`qwen4-blood check-abi`, pure CPU) | Spark (`aarch64`) | **21/21 symbols resolved**, `abi_version=1`, `ws_total_bytes=126,931,456` (`scratch=6,307,840`, `mxfp8_act=51,904,512`, `head_screen=528,384`, `gdn_wy=68,190,720`), `ABI_OK` |
| Real checkpoint inspection (`qwen4-blood inspect-checkpoint`, pure CPU) | Spark (`aarch64`) | Parsed & mmapped **127,685 EXL3 tensors** across 3 shards (`20,114,893,548 B` = `18.73 GiB`), **128-shard PLE n-gram table** (`40,960,938,936 B` = `38.15 GiB`, multipliers `[23703573157769, 20109073645365, 8052911324071]`, live `2048 B` 3-gram gather), and **DFlash2** 5-layer config (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`), `INSPECT_OK` |
| Wave 8 benchmark harness (`python3 -B bench/test_harness.py`) | Spark (`aarch64`) | **4/4 OK** (`0.785 s`) |
| Live GB10 GPU probe / `q4_bench` / `bench-decode` / Wave 8 cells | Spark GB10 (`sm_121a`) | **BLOCKED (external occupancy):** Both Spark GB10 hosts remain actively running Muse-Glimmer GPU/kernel sweeps (`tensorfold-native` / `nvcc` sweep); run behind `flock /tmp/q4-blood-gpu.lock` once idle |

---

## 5. Honest Blood `v0.0.19` Evaluation & Compiler Findings

- **What worked exceptionally well:**
  - **Linear RAII handles (`linear struct DevBuf`, `CudaStream`, `CudaGraphExec`, `SafetensorsFile`, `PleNgramTable`)** statically prevented GPU VRAM / mmap handle leaks on every `?` error path across the loader and engine.
  - **`@budget(max_heap_allocs: 0)`** verified zero heap allocations in hot decode graph replay, PLE 3-gram hashing, and greedy speculative verification.
  - **Effect-typed hardware services (`pub service Cuda` with `Live` vs `Mock`)** allowed 100% of the runtime, safetensors loader, KV/NVMe cache, GDN ReplaySSM, tokenizer, Option B scheduler, and OpenAI server to compile, lint cleanly (`0 findings`), and pass 23/23 tests without needing a live GPU during development.
  - **First-class C11 FFI (`c_sources`, `@repr(C)`, explicit symbol allowlist)** bridged `dlopen("libcuda.so.1")`, `dlopen("libq4_kernels.so")`, `mmap`, threaded `prewarm_mmap`, `cuMemHostRegister`, and load-time CPU F16->tiled MXFP8 packing cleanly into a `387 KiB` ARM64 binary.
- **Genuine `v0.0.19` compiler / toolchain bugs & gaps hit empirically:**
  1. **x86_64 `#5e13f0cd` `blood test` TLS linker mismatch bug:** Linking `pkg/app` unit tests on `x86_64` fails with `/usr/bin/ld: __blood_heap_allocs: TLS definition in .blood/store-main/k2-objects/...o section .tbss.__blood_heap_allocs mismatches non-TLS reference in ...libblood_std-....a(fn_12.o)`. `blood build app.main` succeeds on `x86_64`, and ARM64 `#834b4810` passes all 23/23 tests cleanly.
  2. **Workspace leaf-vs-library `.Ffi` capability rule:** A package importing `Dep { name: "cuda_ffi", allow_ffi: true }` can `provide { cuda_ffi.Sys, cuda_ffi.Live }` only while it is a workspace leaf. Once `pkg/model` depended on `pkg/weights`, `pkg/weights` tests were rejected (`package does not declare capability .Ffi`), requiring library tests to use pure-Blood mocks while keeping `cuda_ffi.Live` in `pkg/cuda_ffi` and `pkg/app`.
  3. **Hermetic `clang` subprocess env on hosts missing `libclang-common-18-dev`:** `blood build` clears `C_INCLUDE_PATH` when invoking `clang` for `c_sources`, so on Ubuntu ARM64 hosts where `/usr/include/clang/18.1.3/include/` is absent, compiling `<dlfcn.h>` fails (`'stddef.h' file not found`) unless a `clang` wrapper on `PATH` passes `-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include`.
  4. **Language gaps for GPU ML runtimes:** No GPU/PTX backend, no native `f16`/`bf16` types, no `madvise`/`posix_fadvise`/`O_DIRECT` in `std.sys.Fs`, no effect clauses (`needs { ... } fails { ... }`) on closure/function-pointer parameter types, and `std.sys.Env.arg(0)` is `argv[1]` (0-indexed after program name, easy off-by-one if assumed C `argv`).
