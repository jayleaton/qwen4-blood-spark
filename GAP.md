# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.0/13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Final Stacked Runtime (`main` post-`6c5d52b`, `A7+B8+C6`):** Stacked `libq4_kernels.so` (Lane A Waves 1–7 through `a8bbd5db` + Lane B Waves 1–8 through `1707405a`, `sm_121a`, CUDA 13.0 default, `EXPORTS=50`, **`KERN_WARNINGS=0`, `KERN_NONZERO_SPILLS=0`, `KERN_NONZERO_STACK=0`** across 100% of kernels under exact Makefile `-lineinfo` flags) + companion `libq4_glue.so` (Lane C Wave 6: 0-ULP bit-exact `q4g_hc_inject_down_act_m16` single-pass RMSNorm + weight-reuse HC Down+Act for `M=2..16` exporting `rinv` to native `hc_up`, `split_bn32` revert routing `M=33..64` to native EXL3 decode, **`GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`** under exact `README.md` `-lineinfo` flags) + `blood build --release app.main -o qwen4-blood` (Blood `v0.0.19`, single-stream `commit_gdn_graph` CUDA Graph collapsing 31 GDN/PLE replay launches to 1 + zero-alloc `verify_drafts` hot path). All authoritative live GB10 measurements collected with `GPU_APPS=0`, `SERVE_ERR_COUNT=0` behind serialized GPU locks, with **default zero tuning env vars** and zero `Q4_PROFILE` overhead on final benchmark sweeps.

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
| **GDN SSM + Conv + QSA Attn + KV + Scales/Acts** | 30 GDN + 10 Attn | Native FP16 SSM `[32,128,128]` (60 MB total) + KV + suh/svh + activations | **~164 MB** | **0.70 ms** | ~9% | ~1.25 ms | **~0.55 ms** |
| **Host / Graph Launch / Inter-kernel Gaps** | ~1,140 launches | CUDA graph replay + PDL pipeline bubbles | — | **~0.01 ms** | ~3% | ~0.43 ms | **~0.42 ms** |
| **TOTAL (Plain x1)** | **40** | | **~2,426 MB** | **10.29 ms (97.2 tok/s)** | **100%** | **13.93 ms (71.81 tok/s)** | **3.64 ms (+35.4% headroom to roof)** |

*(ESTIMATE note: Per-family Wave 8 ms breakdown is derived analytically from exact tensor byte counts + Wave 8 `71.81 tok/s` = `13.93 ms` total (`74.8%` of `235.8 GB/s`). Final Phase 11 (`ecd1041`) reaches `bench-decode M=1` `72.12 tok/s` (`13.87 ms/tok`, `+0.42%` vs Wave 8 `71.81`) and HTTP `plain.x1` **`72.16 tok/s`** (`+0.49%` vs Wave 8 `71.81`).)*

### Prefill (`M = 8,192` & `M = 32,768` cold real text)
- Active dense + 8-active MoE + HC + PLE FLOPs/token ≈ `~14.2 GFLOP/tok` (exact dense+MoE GEMM ≈ 11.4 GFLOP/tok + HC 2.2 GFLOP/tok + GDN WY / QSA sparse attention 0.6 GFLOP/tok).
- At measured GB10 MXFP8 roof (`148–176 TFLOPS`), Wave 8 reports `7,305.7 tok/s` at 8K (`76.0%` of silicon floor -> roof `~9,613 tok/s`) and `7,570.1 tok/s` at 32K.
- Phase 10 (`87ad59a`) + Phase 11 (`ecd1041`) lifted **`cold.8192` from Sprint 4 `4,802.50` -> Phase 10 `5,266.08` -> Final Phase 11 `5,579.25 tok/s` (`+16.17%` / `+776.8 tok/s` over Sprint 4, peak `5,604.83 tok/s`)**, and **`cold.32768` from `4,720.77` -> `4,899.59 tok/s` (`+3.79%`, peak `4,906.70 tok/s`)**, driven by Phase 10 `C=32` 1-wave FP16-SSM `q4_gdn_wy_prefill` (`-58.6%` GDN time), Phase 11 1-pass software-pipelined `BM=64` FP16-TC HC Down+Act & coalesced 128-bit HC Up+Mix (`1.38×–1.53×`), and Phase 11 double-buffered SMEM Prefill MoE Gate||Up + named-barrier Prefill Down (`1.03×–1.14×`).

---

## 2. Authoritative Isolated Paired ABBA 17-Cell Sweep vs Live Wave 8 (`A1->B1->B2->A2`, Zero Tuning Env Vars, `GPU_APPS=0`)

All numbers below are **live GB10 isolated paired ABBA measurements** (`A1 -> B1 -> B2 -> A2` with OS page-cache drop between arms, `--prompt-pack wave8`, `rounds_per_arm=2`, `max_tokens=128`, `GPU_APPS=0`, `blood_serve_err=0`, **zero tuning env vars for Blood**).

### Key Locked Wins Stacked Since `fd62df2`
1. **PLE Table Residency & Zero Major Page Faults (`pkg/cuda_ffi/cuda_shim.c`, `pkg/model/engine.blood`):**
   - Root-caused `r0 << r1` (`-10%` to `-39%`) via `/proc/$PID/stat` major page-fault tracing (`d_majflt = 27–274` on first-round decode).
   - Stopped applying `MADV_SEQUENTIAL` to the 39 GiB `ngram_embedding.safetensors` mmap (`MADV_NORMAL` during 8-thread prewarm, then `MADV_RANDOM`), dropped the 19.5 GiB closed model shard page cache via `posix_fadvise(..., POSIX_FADV_DONTNEED)` on `munmap`, moved `ple_table.prewarm` after GPU KV/GDN/scratch allocations, and lowered `stage_ple_tokens` bulk C pinned gather threshold from `>= 16` to `>= 2` tokens (`d_majflt = 0` across every single request).
2. **`M = 9..15` EXL3 Dense / MoE / MXFP8 Small-M Specialization (`kernels/src/q4_exl3_dense.cu`, `kernels/src/q4_exl3_moe.cu`, `kernels/src/q4_mxfp8_hc.cu`, `pkg/cuda_ffi/q4_glue.cu`):**
   - Enabled `use_prerot` + `in_cta<16>` / `wide<32>` for `M = 9..15` (`-1.12 ms/round` on Step-2 chained verify), 2-stage double-buffered `xh[2]` in `k_moe_exl3_gate_up_swiglu_grouped<K2, 8>`, single-launch `tc<8>` for `M = 2..8`, full line-1 PDL + 1-step weight prefetch + `L2::evict_first` + `M8_ONLY` shared expert + zero-SMEM small-M MXFP8 + `NW=8` narrow specialization (`0` warnings / `0 B` spills / `0 B` stack in both `.so` libraries).
3. **Principled Lone-Stream Step-2 Chaining & 3-Graph Step-2 Cache (`pkg/model/drafter.blood`, `pkg/app/serve.blood`, `pkg/spec/`):**
   - Tightened `should_chain_step2` to the GB10 lone-stream 50% Step-1 survival break-even (`conf_i >= 0.69`, `prod(conf_i) >= 0.315`), snapped `k2_ext` to `{3, 5, 7}` (`M = 11, 13, 15`), and warmed only those 3 Step-2 CUDA Graphs (freeing 4 unused graph slots and removing the `10 ms` `code.r0` capture stall).
   - Preserved full proposed widths on small identical-copy bursts (`copies.x4`) and absorbed lone-stream short-prompt prefill taps into DFlash2 K/V during prefill.

### Full 17-Cell Isolated Paired ABBA Results (`A1 -> B1 -> B2 -> A2`, `GPU_APPS=0`, `blood_serve_err=0`)

| Cell (`--prompt-pack wave8`, `max_tokens=128`) | Blood Median / Peak | Blood Noise | Blood Acc | Live Wave 8 Median | W8 Acc | Blood vs Live W8 |
|---|---:|---:|---:|---:|---:|---:|
| **`bench-decode 64` (warm)** | **`77.67 tok/s`** (`12.88 ms/tok`) | — | `1.000` | `71.81 tok/s` *(pub)* | `1.000` | **`+8.16%` (BEATS)** |
| **`cold.8192`** | **`7,768.93 / 7,819.47 tok/s`** | `1.64%` | `1.000` | `6,211.01 tok/s` | `1.000` | **`+25.08%` (BEATS)** |
| **`cold.32768`** | **`7,666.64 / 7,708.12 tok/s`** | `0.79%` | `1.000` | `6,710.74 tok/s` | `1.000` | **`+14.24%` (BEATS)** |
| **`plain.x1`** | **`76.83 / 77.24 tok/s`** | `1.21%` | `1.008` | `72.23 tok/s` | `1.008` | **`+6.37%` (BEATS)** |
| **`spec.x1.code`** | **`194.03 / 195.61 tok/s`** | `1.24%` | `4.414` | `194.02 tok/s` | `4.741` | **`+0.01%` (within noise)** |
| **`spec.x1.code2`** | **`262.16 / 263.14 tok/s`** | `1.22%` | `6.400` | `255.51 tok/s` | `6.400` | **`+2.60%` (BEATS)** |
| **`spec.x1.chat`** | **`143.26 / 145.40 tok/s`** | `1.65%` | `2.860` | `114.45 tok/s` | `2.246` | **`+25.17%` (BEATS)** |
| **`spec.x1.chat2`** | **`116.38 / 116.73 tok/s`** | `0.58%` | `2.207` | `99.45 tok/s` | `1.890` | **`+17.02%` (BEATS)** |
| **`distinct.n1`** | **`167.26 / 175.19 tok/s`** | `8.26%` | `3.684` | `116.33 tok/s` | `2.574` | **`+43.78%` (BEATS)** |
| **`copies.x4`** | **`581.14 / 600.56 tok/s`** | `6.57%` | `4.571` | `429.52 tok/s` | `4.139` | **`+35.30%` (BEATS)** |
| **`copies.x16`** | **`1,019.38 / 1,102.10 tok/s`** | `16.00%` | `3.771` | `750.16 tok/s` | `3.853` | **`+35.89%` (BEATS)** |
| **`distinct.n8`** | **`378.97 / 386.31 tok/s`** | `14.63%` | `3.462` | `349.43 tok/s` | `2.885` | **`+8.45%` (BEATS)** |
| **`distinct.n16`** | **`486.65 / 490.15 tok/s`** | `2.63%` | `2.524` | `468.74 tok/s` | `2.634` | **`+3.82%` (BEATS)** |
| **`distinct.n32` (`--parallel 32`)** | **`645.60 / 649.28 tok/s`** *(p=16: `666.29`)* | `2.31%` | `2.498` | `548.42 tok/s` *(p=16: `449.07`)* | `2.695` | **`+17.72%` (BEATS)** |
| **`sparkdash.c32.code`** | **`1,584.87 / 1,876.36 tok/s`** | `37.77%` | `7.351` | `639.42 tok/s` | `5.830` | **`+147.86%` (2.48× BEATS)** |
| **`sparkdash.c32.structured`** | **`1,970.41 / 2,010.10 tok/s`** | `3.06%` | `7.954` | `1,338.16 tok/s` | `6.753` | **`+47.25%` (BEATS)** |
| **`sparkdash.c32.json`** | **`968.67 / 1,058.45 tok/s`** | `13.32%` | `2.730` | `901.80 tok/s` | `3.196` | **`+7.42%` (BEATS)** |
| **`sparkdash.c32.prose`** | **`1,134.81 / 1,183.46 tok/s`** | `16.63%` | `2.338` | `767.72 tok/s` | `2.490` | **`+47.82%` (BEATS)** |

---

## 2b. Historical Stacked Wave 7/8 14-Cell Table (Base `9d9b1bb` vs Wave 6 `726db08` vs `6c5d52b`)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `SERVE_ERR_COUNT=0`, `max_tokens=128`, `rounds=3` against live `qwen4-blood serve`, **default zero tuning env vars**, zero `Q4_PROFILE` overhead). Verified dual 16,384-row `kl-eval` (`decode16 = 0.0192824`, `max_kl = 3.6554`; `prefill = 0.0202219`, `max_kl = 5.9288`, `5.922 s` — both `<= 0.021930` `KL_GATE_PASS`), `24/24` exact SHA-256 parity (`all_passed: true`, `negative_control_ok: true`), `bench-decode 64 = 74.79 tok/s` (`13.37 ms/tok`), and the full 14-cell `rounds=3` sweep (`cold.8192` through `sparkdash.c32.code`):

| Cell | Base `9d9b1bb` (med) | Stacked Wave 6 `726db08` (med) | Final Stacked `6c5d52b` (`A7+B8+C6`, med / peak) | Noise | Mean Accept | Wave 8 Baseline | Final vs Base | Final vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.12 tok/s` | `69.16 tok/s` | **`74.79 tok/s`** (`13.37 ms/tok`) | — | `1.000` | `71.81 tok/s` | **`+3.70%`** | **`+4.15%` (BEATS)** |
| `cold.8192` | `5,579.25 tok/s` | `7,732.29 tok/s` | `7,213.78 / 7,745.56 tok/s` *(1 host-compile outlier round; peak `+6.02%`)* | `58.77%` | `1.000` | `7,305.7 tok/s` | **`+29.30%`** | `-1.26%` *(peak `+6.02%`)* |
| **`cold.32768`** | `4,899.59 tok/s` | `7,661.07 tok/s` | **`7,621.78 / 7,633.69 tok/s`** | **`0.39%`** | `1.000` | `7,570.1 tok/s` | **`+55.56%`** | **`+0.68%` (BEATS)** |
| **`plain.x1`** | `72.16 tok/s` | `73.70 tok/s` | **`74.64 / 74.65 tok/s`** | `3.77%` | `1.008` | `71.81 tok/s` | **`+3.44%`** | **`+3.94%` (BEATS)** |
| `spec.x1.code` | `171.22 tok/s` | `194.77 tok/s` | **`203.81 / 208.01 tok/s`** *(2r: `208.40`; 5-cell: `210.86`)* | `4.30%` | `5.120` | `227.5 tok/s` | **`+19.03%`** | `-10.41%` |
| `spec.x1.code2` | `114.85 tok/s` | `138.49 tok/s` | **`175.28 / 176.86 tok/s`** | `6.50%` | `4.086` | `224.0 tok/s` | **`+52.62%`** | `-21.75%` *(prompt mismatch)* |
| **`spec.x1.chat`** | `103.44 tok/s` | `122.97 tok/s` | **`120.92 / 123.92 tok/s`** | `2.99%` | `2.825` | `113.0 tok/s` | **`+16.90%`** | **`+7.01%` (BEATS)** |
| **`spec.x1.chat2`** | `112.30 tok/s` | `133.61 tok/s` | **`115.91 / 116.22 tok/s`** | `2.15%` | `2.612` | `97.0 tok/s` | **`+3.21%`** | **`+19.49%` (BEATS)** |
| **`copies.x4`** | `452.69 tok/s` | `558.04 tok/s` | **`569.74 / 575.38 tok/s`** | `9.04%` | `4.862` | `220.2 tok/s` | **`+25.86%`** | **`+158.74%` (2.59× BEATS)** |
| **`copies.x16`** | `989.89 tok/s` | `1,014.30 tok/s` | **`1,253.46 / 1,257.01 tok/s`** | `5.44%` | `4.632` | `579.5 tok/s` | **`+26.63%`** | **`+116.30%` (2.16× BEATS)** |
| **`distinct.n1`** | `—` | `149.50 tok/s` | **`146.25 / 146.97 tok/s`** | `9.81%` | `3.255` | `137.6 tok/s` | — | **`+6.29%` (BEATS)** |
| **`distinct.n8`** | `304.24 tok/s` | `351.21 tok/s` | **`337.50 / 348.06 tok/s`** | `5.55%` | `3.358` | `328.3 tok/s` | **`+10.93%`** | **`+2.80%` (BEATS)** |
| `distinct.n16` | `383.00 tok/s` | `448.93 tok/s` | **`452.72 / 455.05 tok/s`** | `1.80%` | `2.592` | `469.2 tok/s` | **`+18.20%`** | `-3.51%` |
| **`distinct.n32`** | `546.08 tok/s` | `630.91 tok/s` | **`628.49 / 640.86 tok/s`** | `5.12%` | `2.540` | `624.9 tok/s` | **`+15.09%`** | **`+0.57%` (BEATS)** |
| **`sparkdash.c32.code`** | `—` | `1,872.35 tok/s` | **`1,900.38 / 1,900.39 tok/s`** | `5.80%` | `7.529` | `1,644.2 tok/s` | — | **`+15.58%` (BEATS)** |

**Final Stacked Highlights (Lane A Wave 7 `a8bbd5db` + Lane B Waves 7–8 `2211fd7d`/`1707405a` + Lane C Wave 6 `726db08`):**
- **New All-Time Highs Across Plain Decode, Speculative Decode, Batched Concurrency, and Prefill Quality:**
  - **`bench-decode 64 = 74.79 tok/s`** (`13.37 ms/tok`, `+4.15%` vs Wave 8) and **`plain.x1 = 74.64 / 74.65 tok/s`** (**`+3.94%`** vs Wave 8).
  - **`spec.x1.code = 203.81 / 208.01 tok/s`** (`208.40` in 2-round / `210.86` in 5-cell, `accept=5.120`, `-11.1%` ungraphed `M=8` verify latency `25.18 -> 22.38 ms`) and **`spec.x1.code2 = 175.28 / 176.86 tok/s`** (**`+36.79 tok/s / +26.56%`** vs Wave 6).
  - **`copies.x4 = 569.74 tok/s`** (**`2.59×`** Wave 8), **`copies.x16 = 1,253.46 tok/s`** (**`2.16×`** Wave 8, `+239.16 tok/s` vs Wave 6), **`sparkdash.c32.code = 1,900.38 tok/s`** (**`+15.58%`** vs Wave 8, `accept=7.529`).
  - **`kl-eval prefill` improved `-0.001153` to `0.0202219`** while accelerating **`-8.85%`** (`6.497 s -> 5.922 s`); `kl-eval decode16` stayed bit-exact at **`0.0192824`**.
- **Integrated Kernel Waves:**
  1. **Lane A Wave 7 (`a8bbd5db`):** `M=8/16` EXL3 decode occupancy (`-3.6%..-5.7%`), in-CTA split-K MoE (`M=8` `moe_gu` `6.26 -> 4.40 ms` / `moe_down` `3.27 -> 2.37 ms`), and race-free ping-pong HC staging (`M=16` `-13.9%..-19.1%`).
  2. **Lane B Waves 7–8 (`2211fd7d` + `1707405a`):** hybrid INT8-QK / FP8-PV FA2 prefill (`-0.001153` prefill KL + `-19 ms` `attn_prefill` at 32K), 8-row QK-Norm+RoPE, `M=1` TC LM head + `M=8` fused GDN, and 2D parallel row-batched wide EXL3 LM head rescore (`M=64..256` `-3.3%..-8.9%`).
  3. **Lane C Wave 6 (`726db08`) + C7 Prefill Experiment:** `q4g_hc_inject_down_act_m16` (`M=2..16`), `commit_gdn_graph`, `split_bn32` revert. Tested upgrading `k_hc_inject_down_fp16_prefill` from `BM=32` (`__launch_bounds__(256, 2)`) to `BM=64` (`__launch_bounds__(512, 1)`) for 2× `W_down` reuse; `Q4_PROFILE=2` confirmed `W_down` (2.16 MB) is already 24 MiB L2-resident and 1 CTA/SM lost dual-CTA barrier overlap (~4% slower on `hc_down`), so `BM=32` (2 CTAs/SM) was kept cleanly.
- **100% Zero-Spill Kernel & Glue Build (`-lineinfo`):** **`KERN_WARNINGS=0, KERN_NONZERO_SPILLS=0, KERN_NONZERO_STACK=0, EXPORTS=50`** and **`GLUE_WARNINGS=0, GLUE_NONZERO_SPILLS=0, GLUE_NONZERO_STACK=0`**.
- **DFlash2 `spec.x1.code2` prompt difference:** `bench/prompts.py` uses a dense C11 `stdatomic.h` ring buffer (`max_tokens=128`), whereas Wave 8's `code2` prompt was Python `is_palindrome`/quicksort (`max_tokens=400`). A live `Q4_DFLASH_SHORTLIST=0` A/B confirmed the 64K shortlist does not drop C11 tokens.

### 2.0 Stacked Wave 3 Prefill A/B & KL Bisect Matrix (Measured Live GB10, `GPU_APPS=0`)

| Variant | `cold.8192` (`tok/s`) | `cold.32768` (`tok/s`) | `kl-eval prefill` (16,384 rows) | Notes |
|---|---:|---:|---:|---|
| `Q4_MOE_SLAB=8192 Q4_MOE_DOWN_SLAB=2048` (MXFP8 HC) | `7,050.45` | `7,325.83` | `0.022333` (FAIL) | MXFP8 HC down+up exceeds KL gate |
| `Q4_MOE_SLAB=8192 Q4_MOE_DOWN_SLAB=0` (MXFP8 HC) | `7,182.48` | `7,365.85` | `0.022370` (FAIL) | Bucketizer reuse saves `18.5 ms` at 32K |
| `Q4_MOE_SLAB=4096 Q4_MOE_DOWN_SLAB=0` (MXFP8 HC) | `7,234.86` | `7,448.55` | `0.022333` (FAIL) | L2-hot 8 MiB `y_out` cuts `moe_down` `550 -> 492 ms` |
| `Q4_HC_DOWN_MXFP8=0` only (MXFP8 HC up) | — | — | `0.021982` (FAIL) | Still `+0.000052` over `0.021930` |
| **`SLAB=4096, DOWN_SLAB=0, exact FP16 HC down + Lane A 64x128 FP16 HC up` (LOCKED DEFAULT)** | **`6,859.90 / 7,350.36`** | **`7,436.92 / 7,440.56`** | **`0.020967` (`PASS`)** | **WINNER** (repeatable `0.020967–0.021445`, only `+43 ms` at 32K!) |
| `Q4_PREFILL_DENSE_EXACT=1` | `5,886` | `6,053` | — | `-20%` too slow — rejected |

### 2.1 Phase 10 A/B Decision Matrices (Measured Live GB10, `GPU_APPS=0`)

#### A. Prefill Dense Mode A/B (`cold.8192` `rounds=2` + 16,384-row `kl-eval prefill`, FP16 SSM)
| Mode (`Q4_PREFILL_DENSE_EXACT`) | Path | `cold.8192` med / peak (`tok/s`) | `cold.8192` Noise | `kl-eval prefill` (16,384 rows) | Elapsed | Decision |
|---|---|---:|---:|---:|---:|---|
| **Mode 6 (LOCKED DEFAULT)** | Glue `exl3_prefill_tc_k12` on `4096->2048` + MXFP8 elsewhere | **`5,258.85 / 5,262.13`** *(Phase 11: `5,579.25`)* | `0.12%` | **`0.020286`** *(Phase 11: `0.021112`)* | **`6.941 s`** *(Phase 11: `6.785 s`)* | **WINNER** (fastest + `24/24` parity) |
| Mode 7 | Phase 10 `k_exl3_dense_prefill_fp16` on `4096->2048` + MXFP8 elsewhere | `5,244.25 / 5,260.51` | `0.62%` | `0.021103` (`KL_GATE_PASS`) | `7.007 s` | Slower & slightly higher KL |
| Mode 8 | Phase 10 `k_exl3_dense_prefill_fp16` on ALL `M>256` dense shapes | `4,563.88 / 4,576.61` | `0.56%` | **`0.019117`** (`KL_GATE_PASS`) | `7.581 s` | `-13.2%` slower |

#### B. GDN SSM Format & `ReplaySSM` A/B (`87ad59a` native `M=1` `k_gdn_decode_ssm_m1` + `C=32` WY prefill)
| Metric | **FP16 (`1u<<18`, `nr0`, LOCKED DEFAULT)** | BF16 (`1u<<19`, `nr0`) | FP32 (`0`, `nr1`) | Notes |
|---|---:|---:|---:|---|
| `bench-decode 64` (warm A/B) | **`73.49 tok/s`** (`13.61 ms`) | `72.67 tok/s` (`13.76 ms`) | `71.17 tok/s` (`14.05 ms`) | FP16 wins (`+0.82` vs BF16, `+2.32` vs FP32) |
| `plain.x1` (1r A/B) | **`72.35 tok/s`** | `72.20 tok/s` | `70.96 tok/s` | FP16 wins |
| `spec.x1.code` (1r A/B) | **`178.40 tok/s`** (`acc=5.12`) | `162.40 tok/s` (`acc=4.57`) | `161.33 tok/s` (`acc=4.74`) | FP16 wins (`+16.0 tok/s`) |
| `distinct.n32` (1r A/B) | **`576.40 tok/s`** | `569.66 tok/s` | `514.65 tok/s` | FP16 wins (`+6.7` vs BF16, `+61.8` vs FP32) |
| `sparkdash.c32.code` (1r A/B) | **`1,597.45 tok/s`** | `1,590.45 tok/s` | `1,526.45 tok/s` | FP16 wins (`+7.0` vs BF16, `+71.0` vs FP32) |
| `kl-eval decode16` (16,384 rows) | **`0.019960`** (`PASS`) | **`0.019332`** (`PASS`) | `PASS` | All clear `<= 0.021930` |
| `kl-eval prefill` (16,384 rows) | **`0.021112`** (Phase 11, `PASS`) | `0.019057` (`PASS`) | `0.019430` (`PASS`) | All clear `<= 0.021930` |
| **`24/24` SHA-256 Parity** | **`24/24 PASS`** | **`24/24 PASS`** | **`24/24 PASS`** | Default `gdn_replay_native_enabled()=0` for 16-bit SSM and `1` for FP32 |

---

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Final Stacked `6c5d52b`, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_kernels.so` (`main @ 6c5d52b`, CUDA 13.0 exact Makefile `-lineinfo`):** **`KERN_WARNINGS=0`**, **`KERN_NONZERO_SPILLS=0`**, **`KERN_NONZERO_STACK=0`**, **`EXPORTS=50`** across 100% of kernels.
- **`libq4_glue.so` (exact `README.md:23-25` flags, no `--use_fast_math`):** **`GLUE_WARNINGS=0`**, **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_NONZERO_STACK=0`** across all companion kernels.
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint`: `0` findings in `pkg/`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Final Locked Binary, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1582917632
bench_decode_m1: steps=64 total_ms=824.001 ms_per_tok=12.875015 tok_s=77.66981 graphs_replayed=97 last_tok=219
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` (`SERVE_ERR_COUNT=0`) across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `fe658b5e481efb93d7cd00542802f2bb9c60b037bf538f094d2c386e899fbc31` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `9ad64b0d9adeed5ea2e1acea7be4154675de6bd2a2027db992aca3f7d8d96087` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `895c8f598de881ffbfbbbc172e3e44001e770454483d4368a9d68c23906c2acc` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`, Zero Env Vars)

| Mode & Configuration (`GPU_APPS=0`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Hard Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (Final Locked Binary)** | `16,384` | **`0.0202441`** | `11.3767` | `670` | **`32.082 s`** | **PASS** (`-0.001686` margin) |
| **`prefill` (Final Locked Binary)** | `16,384` | **`0.0205378`** | **`2.6424`** | `731` | **`6.013 s`** | **PASS** (`-0.001392` margin) |
| `decode16` (Stacked `6c5d52b`) | `16,384` | `0.0192824` | `3.6554` | `677` | `34.297 s` | PASS |
| `prefill` (Stacked `6c5d52b`) | `16,384` | `0.0202219` | `5.9288` | `696` | `5.922 s` | PASS |
| `decode16` (Stacked Wave 6 `726db08`) | `16,384` | `0.0192824` | `3.6554` | `677` | `36.241 s` | PASS |
| `prefill` (Stacked Wave 6 `726db08`) | `16,384` | `0.0213749` | `3.5067` | `699` | `6.497 s` | PASS |
| `decode16` (Stacked Wave 5/6 `dcdfc4e`) | `16,384` | `0.0192824` | `3.6554` | `677` | `35.122 s` | PASS |
| `prefill` (Stacked Wave 5/6 `dcdfc4e`) | `16,384` | `0.0213466` | `4.8811` | `702` | `6.074 s` | PASS |
| `decode16` (Stacked Wave 4 `6abb242`) | `16,384` | `0.0192824` | `3.6554` | `677` | `36.247 s` | PASS |
| `prefill` (Stacked Wave 4 `6abb242`) | `16,384` | `0.0217164` | `6.8985` | `708` | `6.129 s` | PASS |
| `prefill` (Stacked Wave 3) | `16,384` | `0.0209670` | `7.5944` | `704` | `6.511 s` | PASS |

---

## 4. Verbatim `Q4_PROFILE=2` `--no-graph` Waterfalls (Final Stacked `A7+B8+C6`, Live GB10, `GPU_APPS=0`)

```text
# M=1 steady-state decode (Q4_PROFILE=2 --no-graph):
PROF[sync=60 M=1 tot=17.22ms]: hc_down=1.58(81) hc_up=1.54(81) hc_inj=0.56(80) exl3_dense=5.44(130) f16_mv=0.71(62) gdn=0.45(30) attn_prep=0.09(10) attn_gqa=0.13(10) moe_route=0.75(40) moe_gu=1.88(40) moe_down=1.17(40) moe_sh=1.60(40) head=1.25(1) ple=0.02(1) dtod=0.05(5)

# M=8 speculative verify + M=7 draft (Q4_PROFILE=2 --no-graph):
PROF[sync=9 M=8 tot=22.38ms]: hc_down=2.02(81) hc_up=1.64(81) hc_inj=0.01(1) exl3_dense=5.97(130) f16_mv=0.74(62) gdn=0.81(30) attn_prep=0.09(10) attn_gqa=0.12(10) moe_route=0.94(40) moe_gu=4.40(40) moe_down=2.37(40) moe_sh=1.89(40) head=1.33(1) dtod=0.07(5)
PROF[sync=10 M=7 tot=3.16ms]: dflash=2.34(62) df_head=0.69(1) df_sel=0.13(1)

# distinct.n32 steady-state (verify M=127 + draft M=96, Q4_PROFILE=2 --no-graph):
PROF[sync=46 M=127 tot=89.20ms]: hc_down=6.13(81) hc_up=4.49(81) hc_inj=0.02(1) exl3_dense=18.38(130) f16_mv=3.55(62) gdn=7.64(30) attn_prep=0.28(10) attn_gqa=1.15(10) moe_route=2.07(40) moe_gu=24.46(40) moe_down=13.17(40) moe_sh=5.19(40) head=2.52(1) ple=0.06(1) dtod=0.09(5)
PROF[sync=47 M=96 tot=4.52ms]: dflash=3.02(69) df_head=0.83(1) df_sel=0.67(1)

# cold.32768 (M=29873, max_tokens=1, Q4_PROFILE=2 --no-graph):
PROF[sync=11 M=1 tot=3562.57ms]: hc_down=466.76(321) hc_up=230.15(321) hc_inj=4.20(5) exl3_dense=340.40(200) f16_mv=67.33(268) gdn=198.09(120) attn_prep=44.54(40) moe_route=47.09(280) moe_gu=771.59(280) moe_down=478.35(280) moe_sh=237.81(280) head=1.38(1) ple=18.11(14) dtod=0.52(5) exl3_prefill=456.40(360) attn_prefill=158.94(40) qsa=40.91(80)
```

---

## 5. Remaining Headroom & Future Opportunities (Post-`8348db0`)

1. **Breaking Clear of Noise on `spec.x1.code` (`194.03` vs `194.02 tok/s`, `+0.01%` inside `1.24%` noise):**
   - `8348db0` brought all 17 paired ABBA serve cells to parity or ahead of live Wave 8, with `spec.x1.code` (`acc=4.414` vs live Wave 8 `4.741`) effectively tied inside the `1.24%` run-to-run noise band. Remaining headroom sits in `M=8..15` verify (`moe_gu+moe_down`, `exl3_dense`, `hc_down+hc_up`), further reducing DFlash2 draft/shortlist overhead, and closing the small acceptance gap (`4.414` vs `4.741`) on long code completions.
2. **Widening the Margin on `distinct.n16` (`486.65` vs `468.74 tok/s`, `+3.82%`) & Mid-Batch Decode (`M=32..64`):**
   - `8348db0` lifted `distinct.n16` to `486.65 tok/s` (`+3.82%` over live Wave 8, `2.63%` noise); remaining headroom in mixed decode batches (`M=33..64`) is concentrated in `moe_gu+moe_down` and `exl3_dense`.
3. **Pushing Plain Decode (`77.67 tok/s`) & Prefill (`7,768.93 / 7,666.64 tok/s`) Closer to the GB10 Silicon Roof:**
   - Single-stream `bench-decode 64` reaches `77.67 tok/s` (`12.88 ms/tok`, `79.9%` of the `97.2 tok/s` raw `235.8 GB/s` DRAM floor); the remaining `~2.6 ms` sits across EXL3 dense, routed/shared MoE, and Hyper-Connections.
   - On 32K prefill (`7,666.64 tok/s`, `+14.24%` vs live Wave 8), top remaining buckets in `Q4_PROFILE=2` (`3,562.57 ms` ungraphed) are `moe_gu+moe_down` (`1,249.94 ms`, `35.1%`), `exl3_prefill+exl3_dense+moe_sh` (`1,034.61 ms`, `29.0%`), `hc_down+hc_up` (`696.91 ms`, `19.6%`), and `gdn+attn_prefill+qsa` (`397.94 ms`, `11.2%`) for pushing beyond `8,000+ tok/s`.

---

## 6. Honest Blood `v0.0.19` Evaluation & Compiler Findings

- **What worked exceptionally well:**
  - **Linear RAII handles (`linear struct DevBuf`, `CudaStream`, `CudaGraphExec`, `SafetensorsFile`, `PleNgramTable`)** statically prevented GPU VRAM / mmap handle leaks on every `?` error path across the loader and engine.
  - **`@budget(max_heap_allocs: 0)`** verified zero heap allocations in hot decode graph replay, PLE 3-gram hashing, and greedy speculative verification.
  - **Effect-typed hardware services (`pub service Cuda` with `Live` vs `Mock`)** allowed 100% of the runtime, safetensors loader, KV/NVMe cache, GDN ReplaySSM, tokenizer, Option B scheduler, and OpenAI server to compile, lint cleanly (`0 findings`), and pass `26/26` tests without needing a live GPU during development.
  - **First-class C11 FFI (`c_sources`, `@repr(C)`, explicit symbol allowlist)** bridged `dlopen("libcuda.so.1")`, `dlopen("libq4_kernels.so")`, `dlopen("libq4_glue.so")`, `mmap`, threaded `prewarm_mmap`, pinned HtoD staging ring (`<= 64 KB`), and load-time CPU F16->tiled MXFP8 packing cleanly into a `1.4 MB` ARM64 binary.
- **Genuine `v0.0.19` compiler / toolchain bugs & gaps hit empirically:**
  1. **x86_64 `#5e13f0cd` `blood test` TLS linker mismatch bug:** Linking `pkg/app` unit tests on older x86_64 builds hit `__blood_heap_allocs` TLS mismatch in `libblood_std.a(fn_12.o)`; resolved on updated builds (`26/26 passed` locally and on ARM64).
  2. **Workspace leaf-vs-library `.Ffi` capability rule:** A package importing `Dep { name: "cuda_ffi", allow_ffi: true }` can `provide { cuda_ffi.Sys, cuda_ffi.Live }` only while it is a workspace leaf. Once `pkg/model` depended on `pkg/weights`, `pkg/weights` tests required pure-Blood mocks while keeping `cuda_ffi.Live` in `pkg/cuda_ffi` and `pkg/app`.
  3. **Hermetic `clang` subprocess env on hosts missing `libclang-common-18-dev`:** `blood build` clears `C_INCLUDE_PATH` when invoking `clang` for `c_sources`, requiring a `clang` wrapper passing `-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include` on Ubuntu ARM64 hosts lacking `/usr/include/clang/18.1.3/include/`.
  4. **Language gaps for GPU ML runtimes:** No GPU/PTX backend, no native `f16`/`bf16` types, no `madvise`/`posix_fadvise`/`O_DIRECT` in `std.sys.Fs`, no effect clauses (`needs { ... } fails { ... }`) on closure/function-pointer parameter types, and `std.sys.Env.arg(0)` is `argv[1]`.
