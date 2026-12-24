# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Final Measured Kernel Baseline (Phase 11 `ecd1041` + Final Integration):** `libq4_kernels.so` built cleanly via `kernels/Makefile` from committed Phase 11 `ecd1041` (`sm_121a`, `EXPORTS=50`, `KERN_WARNINGS=0`, `0 B` spills across all Phase 11 kernels; `KERN_NONZERO_SPILLS=1` solely on untouched Phase 10 `k_attn_prefill_fa2<16,32>` `8 B` stack/spill) + companion `libq4_glue.so` (`GLUE_NONZERO_SPILLS=0`, `GLUE_WARNINGS=0`) + `blood build --release app.main` (Blood `v0.0.19`). All authoritative live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU locks, default zero tuning env vars (`FP16` GDN SSM `1u<<18`, inter-row-rounded 16-bit `ReplaySSM`, `Q4_PREFILL_DENSE_EXACT=6`, short-prompt `<=256` 0-ULP prefill sub-batching), and zero `Q4_PROFILE` / diagnostic overhead.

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

## 2. Final Full 12-Cell Wave-8 Table (Measured Live GB10: Phase 10 `3d82e38` vs Final Phase 11 `ecd1041` vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` paired ABBA harness against live `qwen4-blood serve`, clean production build with **default zero tuning env vars** and zero `Q4_PROFILE` / diagnostic overhead):

| Cell | Phase 10 (`3d82e38`, med / peak) | Final Phase 11 (`ecd1041`, med / peak) | Phase 11 Noise | Phase 11 Mean Accept | Wave 8 Baseline | Phase 11 vs Phase 10 | Phase 11 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.27 tok/s` (`13.84 ms`) | **`72.12 tok/s`** (`13.87 ms`) | — | `1.000` | `71.81 tok/s` | `-0.21%` | **`+0.42%` (BEATS)** |
| **`cold.8192`** | `5,266.08 / 5,282.92 tok/s` | **`5,579.25 / 5,604.83 tok/s`** | `0.92%` | `1.000` | `7,305.7 tok/s` | **`+5.95%`** | `-23.63%` |
| **`cold.32768`** | `4,720.77 / 4,734.14 tok/s` | **`4,899.59 / 4,906.70 tok/s`** | `0.29%` | `1.000` | `7,570.1 tok/s` | **`+3.79%`** | `-35.28%` |
| **`plain.x1`** | `72.19 / 72.36 tok/s` | **`72.16 / 72.25 tok/s`** | `0.25%` | `1.008` | `71.81 tok/s` | `-0.04%` | **`+0.49%` (BEATS)** |
| `spec.x1.code` | `176.61 / 179.11 tok/s` | `171.22 / 173.01 tok/s` | `2.09%` | `4.923` | `227.5 tok/s` | `-3.05%` | `-24.74%` |
| `spec.x1.code2` | `115.68 / 116.10 tok/s` | `114.85 / 115.00 tok/s` | `0.26%` | `2.844` | `224.0 tok/s` | `-0.72%` | `-48.73%` |
| `spec.x1.chat` | `104.30 / 104.33 tok/s` | `103.44 / 103.45 tok/s` | `0.03%` | `2.667` | `113.0 tok/s` | `-0.82%` | `-8.46%` |
| **`spec.x1.chat2`** | `112.42 / 113.09 tok/s` | **`112.30 / 112.82 tok/s`** | `0.93%` | `2.844` | `97.0 tok/s` | `-0.11%` | **`+15.77%` (BEATS)** |
| **`copies.x4`** | `448.27 / 471.88 tok/s` | **`452.69 / 463.19 tok/s`** | `4.64%` | `4.656` | `220.2 tok/s` | **`+0.99%`** | **`+105.58%` (2.06× BEATS)** |
| **`copies.x16`** | `885.69 / 890.09 tok/s` | **`989.89 / 993.64 tok/s`** | `0.76%` | `4.198` | `579.5 tok/s` | **`+11.76%`** | **`+70.82%` (1.71× BEATS)** |
| `distinct.n8` | `310.64 / 313.89 tok/s` | `304.24 / 305.06 tok/s` | `0.54%` | `3.109` | `328.3 tok/s` | `-2.06%` | `-7.33%` |
| `distinct.n32` | `571.85 / 576.91 tok/s` | `546.08 / 549.65 tok/s` | `1.31%` | `2.618` | `624.9 tok/s` | `-4.51%` *(0-ULP prefill sub-batch)* | `-12.61%` |
| **`sparkdash.c32.code`** | `1,620.06 / 1,653.43 tok/s` | **`1,826.15 / 1,863.13 tok/s`** | `4.05%` | `7.529` | `1,644.2 tok/s` | **`+12.72%`** | **`+11.07%` (BEATS)** |

**Final Combined Phase 11 Highlights:**
- **Beats Wave 8 median on 5 of 12 Wave-8 cells (+ `bench-decode 64`):** **`sparkdash.c32.code` `+11.07%`** (`1,826.15` med / `1,863.13` peak vs `1,644.2`, jumping `+206.1 tok/s` from Phase 11's `2.03×` batched LM-Head + `1.20×` `M=256` MoE!), **`copies.x16` `+70.82%`** (`989.89` vs `579.5`, jumping `+104.2 tok/s`), **`copies.x4` `+105.58%`** (`452.69` vs `220.2`), **`spec.x1.chat2` `+15.77%`** (`112.30` vs `97.0`), **`plain.x1` `+0.49%`** (`72.16` vs `71.81`), and **`bench-decode 64` `+0.42%`** (`72.12` vs `71.81`).
- **Prefill gains:** **`cold.8192` `+5.95%`** over Phase 10 (`5,266.08 -> 5,579.25 med / 5,604.83 peak`, `+16.2%` over Sprint 4) and **`cold.32768` `+3.79%`** (`4,720.77 -> 4,899.59 med / 4,906.70 peak`), with 16,384-row `kl-eval prefill` elapsed dropping `7.107 s -> 6.785 s`.
- **Arrival-timing-independent `24/24` exact SHA-256 parity:** Capped short-prompt (`<= 256` tok) concurrent `prefill_batch_slots` sub-batches to `<= 256` rows in `pkg/app/serve.blood` and aligned `M <= 256` in `pkg/cuda_ffi/cuda_shim.c` so `x16` concurrent short prompts never accidentally cross into approximate `M > 256` MXFP8 prefill while single-request `plain` stays on `0-ULP` exact `M <= 256` (small `-4.5%` prefill-phase tradeoff on `distinct.n32` in exchange for deterministic `24/24` parity regardless of HTTP arrival jitter; zero impact on `cold.8192` / `cold.32768`).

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

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Final Phase 11 `ecd1041`, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_kernels.so` (built via `kernels/Makefile` from `ecd1041`):** `EXPORTS=50`, `KERN_WARNINGS=0`, **`0 B` spills across all Phase 11 kernels** (`q4_exl3_dense.cu`, `q4_exl3_moe.cu`, `q4_mxfp8_hc.cu`, `q4_head_screen.cu`, `q4_gdn.cu`, `q4_runtime.cu`); **`KERN_NONZERO_SPILLS=1`** solely on untouched Phase 10 `_ZN2q418k_attn_prefill_fa2ILi16ELi32EE...` (`8 B` stack frame / `8 B` spill stores / `8 B` spill loads in `q4_attn_glue.cu`).
- **`libq4_glue.so`:** **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_WARNINGS=0`**.
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app`: `ok: 0 lint findings`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Final Phase 11 `ecd1041`, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1101768704
bench_decode_m1: steps=64 total_ms=887.4698 ms_per_tok=13.866715 tok_s=72.11513 graphs_replayed=65 last_tok=126
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `eff031e198183cca26141b0608c3f16ec58832ecdd9b4d6505491751c76488a1` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `ca6d02c8277643e9ca74425d422b7defa5e4e7403d9f279b4c1232201f33e7e1` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `70f3bb0fbc65f78d13168ff845548464691ea84c6d4ea062903da5b5ebc55e15` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`) — BOTH Decode AND Prefill PASS!

| Mode & Configuration (Final Phase 11 `ecd1041`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`prefill` (`M=2048`, default zero env vars)** | `16,384` | **`0.0211116`** | `6.1816` | `702` | **`6.785 s`** | **`KL_GATE_PASS`** (`-0.000818` margin) |
| **`decode16` (`M=16`, default zero env vars)** | `16,384` | **`0.0199601`** | `9.1541` | `657` | **`35.496 s`** | **`KL_GATE_PASS`** (`-0.001970` margin) |

---

## 4. Exact `Q4_PROFILE=2` Breakdown Reference (Phase 10 `87ad59a` Baseline -> Phase 11 `ecd1041` Deltas)

All ms figures below were measured directly on GB10 with `Q4_PROFILE=2` (`GPU_APPS=0`):

### 4.1 `cold.8192` GPU Progression (`4,802.50 -> 5,266.08 -> 5,579.25 tok/s`)
| `cold.8192` Component (2 chunks combined) | Sprint 4 (`d8d92a9`) | Phase 10 (`87ad59a`) | Phase 10 Delta | Phase 11 (`ecd1041`) Measured Wall Gain |
|---|---:|---:|---:|---|
| **`gdn` (30L WY prefill, C=32 FP16 SSM)** | `196.43 ms` | **`81.32 ms`** | **`-115.11 ms` (-58.6%)** | Retained (`81.3 ms`) |
| **`moe_gu + moe_down` (40L routed MoE)** | `487.83 ms` | **`436.97 ms`** | **`-50.86 ms` (-10.4%)** | Double-buffered SMEM Gate\|\|Up + named-barrier Down (`1.03×–1.14×`) |
| **`hc_down + hc_up + hc_inj` (81L HC)** | `310.38 ms` | **`292.24 ms`** | **`-18.14 ms` (-5.8%)** | 1-pass pipelined BM=64 Down + coalesced 128-bit Up (`1.38×–1.53×`) |
| `exl3_prefill` (90L MXFP8) + `exl3_dense` (40L FP16-TC) | `281.13 ms` | `272.06 ms` | `-9.07 ms` (-3.2%) | Mode 6 (`4096->2048` exact FP16-TC) |
| `moe_sh` (40L) + `attn_prefill` (10L FA2 union4) | `131.67 ms` | `130.25 ms` | `-1.42 ms` | Retained |
| **Combined 8K Wall Throughput** | **`4,802.50 tok/s`** | **`5,266.08 tok/s`** | **`+9.65%`** | **`5,579.25 med / 5,604.83 peak tok/s` (`+5.95%` vs P10, `+16.2%` vs S4)** |

### 4.2 Batched Decode & Speculative Cells (`sparkdash.c32.code`, `copies.x16`, `distinct.n32`, `spec.x1.code`)
- **`sparkdash.c32.code`:** Phase 11's `BN=128` 2-stage `cp.async` FP16-TC LM-Head (`2.03×` at `M=122`, `1.74×` at `M=256`, `8.43 -> 4.84 ms`) + `2-nb` Gate||Up MoE decode (`1.20×` at `M=256`) lifted `sparkdash.c32.code` from `1,620.06` -> **`1,826.15 med / 1,863.13 peak tok/s` (`+11.07%` over Wave 8 `1,644.2`!)** and `copies.x16` from `885.69` -> **`989.89 med / 993.64 peak tok/s` (`+70.82%` over Wave 8 `579.5`!)**.
- **`spec.x1.code`:** `M=8` graphed DFlash2 draft is `2.83–3.01 ms`; `M=8` graphed target verify is `21.56–24.39 ms` (`171.22 tok/s`, `acc=4.923`).

---

## 5. Remaining Headroom & Next-Wave Opportunities

1. **`cold.8192` / `cold.32768` (`5,579 / 4,900` vs `7,306 / 7,570`):** Remaining gap is split between `moe_gu + moe_down` (~380–400 ms), `exl3_prefill + exl3_dense` (~272 ms), and host/PLE/chunk overhead between 4K prefill chunks.
2. **`spec.x1.code / code2` (`171.2 / 114.9` vs `227.5 / 224.0`):** `M=8` graphed verify (`~24 ms` vs `~18 ms` target) and adding inter-row 16-bit rounding inside `k_gdn_decode_ssm` (`Q4_FLAG_REPLAY_SSM`) so `M=2..16` can use native Phase 10 ReplaySSM directly.
3. **`distinct.n32` (`546.1` vs `624.9`):** Adding a 0-ULP batch-invariant `M > 256` exact prefill path (or prefix-independent batched short-prompt prefill) would recover the ~25 tok/s traded for arrival-timing-independent `24/24` parity.
4. **Spill hygiene in `kernels/`:** Eliminate the single remaining `8 B` stack/spill in `k_attn_prefill_fa2<16,32>` (`q4_attn_glue.cu`).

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
