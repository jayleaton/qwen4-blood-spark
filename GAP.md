# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.456 GB` active bytes read per plain decode token with certified 4-bit LM-head screen) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Kernel Baseline:** `libq4_kernels.so` built cleanly from `3aa847a3` (Phase 6 `sm_121a`, `73/73` kernels `0 B` spills) + companion `libq4_glue.so` (`0 B` spills) + `blood build --release app.main` (`target/qwen4-blood`, Blood `v0.0.19`). All live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU lock.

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

*(ESTIMATE note: Per-family Wave 8 ms breakdown is derived analytically from exact tensor byte counts + Wave 8 `71.81 tok/s` = `13.93 ms` total (`74.8%` of `235.8 GB/s`). Our measured Blood `bench-decode M=1` achieves `13.598 ms/tok` = **`73.54 tok/s`** (`76.6%` of `235.8 GB/s`), and end-to-end HTTP `plain.x1` achieves **`73.05 tok/s`** median (`73.07` peak).)*

### Prefill (`M = 8,192` / `32,768` cold real text)
- Active dense + 8-active MoE + HC + PLE FLOPs/token ≈ `~14.2 GFLOP/tok` (exact dense+MoE GEMM ≈ 11.4 GFLOP/tok + HC 2.2 GFLOP/tok + GDN WY / QSA sparse attention 0.6 GFLOP/tok).
- At measured GB10 MXFP8 roof (`148–176 TFLOPS`), Wave 8 reports `7,305.7 tok/s` (`76.0%` of silicon floor -> roof `~9,613 tok/s`) at 8K and `7,570.1 tok/s` (`81.3%` of silicon floor -> roof `~9,311 tok/s`) at 32K.
- Our current Blood prefill (`cold.8192 = 1,319.09 tok/s`, `cold.32768 = 1,244.25 tok/s`) jumped **2.45× / 2.38×** after wiring Phase 6 FA2 BF16 `q4_attn_prefill_union4`, MXFP8 TC prefill HC Down/Up, and slab-buffered (`slab=2816`) grouped MoE prefill. Remaining gap to Wave 8 is dominated by per-expert host-loop launch overhead (`256 × 3` calls/layer in `cuda_shim.c`, targeted by Lane 2 Phase 7 single-launch grouped MXFP8 TC MoE prefill) and `g_gdn_decode_sigmoid` pending Lane 2 sigmoid support in `k_gdn_wy_prefill`.

---

## 2. Headline Cells Table (Measured Live GB10 on `3aa847a3` vs Wave 8 Baseline)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` paired ABBA harness against live `qwen4-blood serve`, clean production build with zero diagnostic environment overrides):

| Cell | Ours (Blood `3aa847a3`, median / peak) | Mean Accept | Wave 8 Baseline | vs Wave 8 | Notes |
|---|---:|---:|---:|---:|---|
| **`bench-decode M=1` (64 steps, CUDA Graph)** | **`73.54 tok/s`** (`13.598 ms/tok`) | 1.000 | 71.81 tok/s | **`+2.41%`** | **Beats Wave 8** (`65` graph replays, `76.6%` of DRAM roof) |
| **`plain.x1` (HTTP `/v1/chat/completions`)** | **`73.05 / 73.07 tok/s`** (`0.04%` noise) | 1.000 | 71.81 tok/s | **`+1.73%`** | **Beats Wave 8** end-to-end over HTTP |
| **`spec.x1.chat2` (Option B DFlash2)** | **`100.51 / 100.57 tok/s`** (`0.12%` noise) | 3.122 | 97.0 tok/s | **`+3.62%`** | **Beats Wave 8** with exact SHA-256 parity |
| `spec.x1.chat` (Option B DFlash2) | `85.67 / 85.70 tok/s` (`0.07%` noise) | 2.510 | 113.0 tok/s | `-24.19%` | Ungraphed `draft_dflash2` + dual head-screen overhead |
| `spec.x1.code` (Option B DFlash2) | `150.84 / 150.99 tok/s` (`0.19%` noise) | 4.741 | 227.5 tok/s | `-33.70%` | Same; high accept length verified |
| `spec.x1.code2` (Option B DFlash2) | `86.84 / 86.95 tok/s` (`0.25%` noise) | 2.612 | 224.0 tok/s | `-61.23%` | Same + lower accept length on `code2` prompt |
| `cold.8192` (real-text cold prefill) | `1,319.09 / 1,322.12 tok/s` (`0.46%` noise) | — | 7,305.7 tok/s | `-81.94%` | **2.45× speedup** over initial `539.3`; coherent English verified |
| `cold.32768` (real-text cold prefill) | `1,244.25 / 1,244.55 tok/s` (`0.05%` noise) | — | 7,570.1 tok/s | `-83.56%` | **2.38× speedup** over initial `521.7` |
| `copies.x4` (4 concurrent clients) | `97.75 / 99.13 tok/s` (`2.82%` noise) | 4.741 | 220.2 tok/s | `-55.61%` | Sequential `serve_loop` (no multi-slot HTTP batching yet) |
| `copies.x16` (16 concurrent clients) | `99.27 / 99.29 tok/s` (`0.05%` noise) | 4.741 | 579.5 tok/s | `-82.87%` | Sequential `serve_loop` |
| `distinct.n32` (32 distinct concurrent) | `90.88 / 90.88 tok/s` (`0.00%` noise) | 3.045 | 624.9 tok/s | `-85.46%` | Sequential `serve_loop` |
| `sparkdash.c32.code` (32 concurrent code) | `110.49 / 110.51 tok/s` (`0.03%` noise) | **7.529** | 1,644.2 tok/s | `-93.28%` | Near-ceiling `7.529/8` accept length; gated on multi-slot batching |
| **Quality / Parity / Spill Gates** | **KL `0.019269` (`<=0.025`), `24/24` SHA-256 exact, `0 B` spills** | — | KL `0.021930`, `24/24` SHA-256, `0 B` spills | **PASS (beats KL by -12.1%)** | `16,384` rows vs BF16 HF ref; `negative_control_ok: true` |

---

## 3. Verbatim Live GB10 Receipts (`3aa847a3`, `GPU_APPS=0`)

### 3.1 Build & `0 B` Spill Verification
- **`libq4_kernels.so` (`3aa847a3`):** `ALL_KERNELS_0B_SPILLS` (`73/73` `sm_121a` kernels report `0 bytes spill stores, 0 bytes spill loads`).
- **`libq4_glue.so` (Lane 1 companion glue):** `ALL_GLUE_0B_SPILLS` (`0 bytes spill stores, 0 bytes spill loads` across all glue kernels).
- **`target/qwen4-blood`:** `blood build --release app.main -o target/qwen4-blood` (`1.1 MB` native ARM64 binary); `SERVE_READY in 33–35s`.
- **VRAM footprint (`loaded_vram_bytes`):** `weights=20088363424 kv=2685403136 gdn=4130340864 scratch=810436608` (`27.71 GB` total GPU allocation on 128 GB unified memory).

### 3.2 `bench-decode 64` (CUDA Graph `M=1`)
```text
loaded_vram_bytes: weights=20088363424 kv=2685403136 gdn=4130340864 scratch=810436608
bench_decode_m1: steps=64 total_ms=870.24713 ms_per_tok=13.597611 tok_s=73.54233 graphs_replayed=65 last_tok=72590
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py`)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `0f2cbb3d8f3f659dfb0c55aca0f1f82d18befb0e664efcb1fe1fe014ec6da957` (all 6 cells `match: true`)
- `code2`: `086c8f65361a7be0a2a0f88119e23784c3ea639ea51b9f47a6501b2ec4eb5612` (all 6 cells `match: true`)
- `chat`: `3fe6d93453ee0d4c10e34e6a4e1fe6e578a973b81df00451d8d01d4b0b7ff9c7` (all 6 cells `match: true`)
- `chat2`: `db011fa5e86c5a62e01e7f30a76fd7979e805952f9cf424ebe90d36f77b8cbdc` (all 6 cells `match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`)
```text
kl_eval_ref: seqs=8 seq_len=2048 total_rows=16384 k_ref=128
kl_seq[0]: rows=2048 mean_kl=0.022438065232811343 argmax_misses=107
kl_seq[1]: rows=2048 mean_kl=0.017282102505762096 argmax_misses=87
kl_seq[2]: rows=2048 mean_kl=0.01646294584776659 argmax_misses=61
kl_seq[3]: rows=2048 mean_kl=0.01262798073827964 argmax_misses=33
kl_seq[4]: rows=2048 mean_kl=0.013459242030354252 argmax_misses=72
kl_seq[5]: rows=2048 mean_kl=0.035649101672454254 argmax_misses=103
kl_seq[6]: rows=2048 mean_kl=0.016538073399888144 argmax_misses=92
kl_seq[7]: rows=2048 mean_kl=0.01969511329792556 argmax_misses=99
kl_eval_summary: rows=16384 mean_kl=0.019269078090655232 max_kl=8.94717788696289 argmax_misses=654 elapsed_s=42.238784328
KL_GATE_PASS
```
*(Note: `argmax_misses=654` above is quantized EXL3-4.08v2 top-1 vs BF16 HuggingFace reference = `96.01%` top-1 agreement; Wave 8's `0/16,384` miss figure is `head_screen=1` vs `head_screen=0` agreement.)*

### 3.5 Local Blood Toolchain & Harness Verification
- `blood check`: `ok: check` (all 7 packages)
- `blood lint`: `0` findings in workspace packages (`pkg/cuda_ffi`, `pkg/weights`, `pkg/model`, `pkg/app`, `pkg/tokenizer`, `pkg/spec`, `pkg/server`)
- `BLOOD_NO_VERDICT_CACHE=1 blood test`: `25/25 passed, 0 failed, 0 skipped, 0 refused` (incl. `@budget(max_heap_allocs: 0)` & `verify.spec` exhaustive ReplaySSM)
- `python3 -B bench/test_harness.py`: `4/4 OK (0.697s)`

---

## 4. Production Bug Found in Lane 2 `3aa847a3` (`q4_head_screen.cu`)

During live GB10 bring-up of Phase 6 (`3aa847a3`), binary search isolated a real production bug in `kernels/src/q4_head_screen.cu` (`k_head_select_compact`, lines 667–676):
- **Root Cause:** On real Qwen4-35B-A3B hidden states, `> 64` vocab blocks pass the screening bound `bub[r, b] >= row_lb[r]`. `k_head_select_compact` compacts passing blocks in **ascending block-ID order** (`b = 0, 1, 2, ...`) and truncates at `total_cap = min(nb, m * max_hot)` (`64` blocks at `M=1` vs `512` at `M=8`).
- **Symptom:** High-ID vocabulary tokens (`"Cache"`, `"Python"`, `"structures"`, `"Doubly"`, `"linked"`, etc.) are silently dropped, producing garbled low-ID fragments (`"# LRU (Least-Recenly-Usued) Cace in ythone"`) and breaking `M=1` vs `M=8` greedy parity at token 1 (`64`-block vs `512`-block cap).
- **Lane 1 Workaround (Verified):** Routing `q4_cuda_k_head_screen_and_rescore` in `pkg/cuda_ffi/cuda_shim.c` to the companion `g_glue.head_screen_and_rescore` (per-row top-32 `bmax` selection + exact EXL3-8b rescore) while keeping **all other Phase 6 `3aa847a3` kernels active** immediately restored coherent outputs, **`24/24` exact SHA-256 parity**, **`KL = 0.019269` (`KL_GATE_PASS`)**, and **`73.05 tok/s` `plain.x1` / `100.51 tok/s` `spec.x1.chat2`**.
- **Recommended Lane 2 Fix:** In `k_head_select_compact`, select top-`K` blocks per row by descending `bmax` (instead of truncating by ascending block ID) or tighten `block_err` and uncap `total_cap`.

---

## 5. Ranked Next Structural Levers (Post-`3aa847a3`)

1. **[Prefill `cold.8192` / `cold.32768`: `1,319 -> >7,300 tok/s`] Single-Launch Grouped MXFP8 TC MoE Prefill + Sigmoid GDN WY (`kernels/` Phase 7):**
   - `cuda_shim.c` currently dispatches `256 × 3` separate `exl3_dequant_to_mxfp8` + `mxfp8_quantize` + `mxfp8_gemm_prefill` triplets per layer (`30,720` triplets/chunk). Replacing this with a single-launch grouped MXFP8 TC MoE prefill kernel inside `libq4_kernels.so` + adding the sigmoid gate to `k_gdn_wy_prefill` (replacing `g_gdn_decode_sigmoid`, ~`172 ms/chunk`) unlocks the full `~5–6×` jump toward Wave 8's `7,305 / 7,570 tok/s`.
2. **[Multi-Client `copies.x4/x16`, `distinct.n32`, `sparkdash.c32`: `91–110 -> >600–1,644 tok/s`] Concurrent Multi-Slot HTTP Batching (Lane 1 / Lane 3):**
   - `pkg/server/http_server.blood` (`serve_loop`) currently serves HTTP connections sequentially 1-at-a-time and `verify_batch_slots` iterates over slots serially. Adding non-blocking multi-connection polling (`std.sys.Poll`) + true batched `M = sum(slot_drafts)` forward/verify across concurrent slots immediately unlocks linear scaling on `copies.x4/x16`, `distinct.n32`, and `sparkdash.c32.code` (where DFlash2 already hits **`7.529/8` accepted tokens/round**).
3. **[Speculative `spec.x1.*`: `+20–30%`] CUDA-Graph `draft_dflash2` + Restore Fixed Phase-6 Batched TC Head Screen:**
   - `draft_dflash2` currently runs ungraphed (`~75` kernel launches/round), and `g_glue.head_screen_and_rescore` (`~1.62 ms`) runs twice per round (drafter + target). Capturing `draft_dflash2` into a `CUgraphExec`, switching back to Phase 6's batched TC head screen once `k_head_select_compact` is fixed, and absorbing Lane 2 Phase 7's `M=8` HC MXFP8 speedup (`38.6 -> ~18–28 us`) recovers `~5–6 ms/round` (~`+20–30%` on `spec.x1.code/chat`).
4. **[Plain Decode `73.54 -> >80 tok/s`] Q4 Hyper-Connections (KL-Gated) + Mega-Fused EXL3 Multi-Projection:**
   - Plain `bench-decode M=1` (`73.54 tok/s`) and HTTP `plain.x1` (`73.05 tok/s`) already beat Wave 8 (`71.81 tok/s`). Pushing further toward the `96.0 tok/s` DRAM roof requires cutting active bytes (KL-gated Q4 HC weights saving `~175 MB/tok` = `~0.74 ms`) and fusing GDN/Attn input projections.

---

## 6. Honest Blood `v0.0.19` Evaluation & Compiler Findings

- **What worked exceptionally well:**
  - **Linear RAII handles (`linear struct DevBuf`, `CudaStream`, `CudaGraphExec`, `SafetensorsFile`, `PleNgramTable`)** statically prevented GPU VRAM / mmap handle leaks on every `?` error path across the loader and engine.
  - **`@budget(max_heap_allocs: 0)`** verified zero heap allocations in hot decode graph replay, PLE 3-gram hashing, and greedy speculative verification.
  - **Effect-typed hardware services (`pub service Cuda` with `Live` vs `Mock`)** allowed 100% of the runtime, safetensors loader, KV/NVMe cache, GDN ReplaySSM, tokenizer, Option B scheduler, and OpenAI server to compile, lint cleanly (`0 findings`), and pass `25/25` tests without needing a live GPU during development.
  - **First-class C11 FFI (`c_sources`, `@repr(C)`, explicit symbol allowlist)** bridged `dlopen("libcuda.so.1")`, `dlopen("libq4_kernels.so")`, `dlopen("libq4_glue.so")`, `mmap`, threaded `prewarm_mmap`, pinned HtoD staging ring (`<= 64 KB`), and load-time CPU F16->tiled MXFP8 packing cleanly into a `1.1 MB` ARM64 binary.
- **Genuine `v0.0.19` compiler / toolchain bugs & gaps hit empirically:**
  1. **x86_64 `#5e13f0cd` `blood test` TLS linker mismatch bug:** Linking `pkg/app` unit tests on older x86_64 builds hit `__blood_heap_allocs` TLS mismatch in `libblood_std.a(fn_12.o)`; resolved on updated builds (`25/25 passed` locally and on ARM64).
  2. **Workspace leaf-vs-library `.Ffi` capability rule:** A package importing `Dep { name: "cuda_ffi", allow_ffi: true }` can `provide { cuda_ffi.Sys, cuda_ffi.Live }` only while it is a workspace leaf. Once `pkg/model` depended on `pkg/weights`, `pkg/weights` tests required pure-Blood mocks while keeping `cuda_ffi.Live` in `pkg/cuda_ffi` and `pkg/app`.
  3. **Hermetic `clang` subprocess env on hosts missing `libclang-common-18-dev`:** `blood build` clears `C_INCLUDE_PATH` when invoking `clang` for `c_sources`, requiring a `clang` wrapper passing `-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include` on Ubuntu ARM64 hosts lacking `/usr/include/clang/18.1.3/include/`.
  4. **Language gaps for GPU ML runtimes:** No GPU/PTX backend, no native `f16`/`bf16` types, no `madvise`/`posix_fadvise`/`O_DIRECT` in `std.sys.Fs`, no effect clauses (`needs { ... } fails { ... }`) on closure/function-pointer parameter types, and `std.sys.Env.arg(0)` is `argv[1]`.
