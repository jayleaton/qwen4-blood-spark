# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Runtime + Glue Baseline (Wave 1 Lane C on base `9d9b1bb`):** Unmodified `libq4_kernels.so` (`sm_121a`, `EXPORTS=50`) + updated companion `libq4_glue.so` (`GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`) + `blood build --release -o qwen4-blood app.main` (Blood `v0.0.19`). All authoritative live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU locks, default zero tuning env vars (`Q4_PREFILL_DENSE_EXACT=9` cuBLASLt MXFP8/BF16, 2-stage `cp.async` fused `k_hc_inject_down_fp16_prefill`, fused `k_mxfp8_gate_up_swiglu_small_m_tc`, graphed DFlash2 absorb, zero-`dtod` ReplaySSM direct-write, `TM=4xTN=8` 0-ULP `k_f16_matvec_bf16_4w_tile`, and fast distinct-batch prefill), and zero `Q4_PROFILE` overhead on final benchmark sweeps.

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

## 2. Wave 1 Lane C Full 12-Cell Table (Measured Live GB10: Base `9d9b1bb` vs Wave-C3 Final vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` against live `qwen4-blood serve`, clean production build with **default zero tuning env vars** and zero `Q4_PROFILE` overhead):

| Cell | Base `9d9b1bb` (med / peak) | Wave-C3 Final (med / peak) | Wave-C3 Noise | Mean Accept | Wave 8 Baseline | Wave-C3 vs Base | Wave-C3 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.12 tok/s` (`13.87 ms`) | `67.36 tok/s` (`14.85 ms`, cold start) | — | `1.000` | `71.81 tok/s` | `-6.60%` | `-6.19%` |
| **`cold.8192`** | `5,579.25 / 5,604.83 tok/s` | **`6,221.40 / 6,333.05 tok/s`** | `3.59%` | `1.000` | `7,305.7 tok/s` | **`+11.51%`** | `-14.84%` |
| **`cold.32768`** | `4,899.59 / 4,906.70 tok/s` | **`5,600.96 / 5,613.04 tok/s`** | `0.43%` | `1.000` | `7,570.1 tok/s` | **`+14.32%`** | `-26.01%` |
| **`plain.x1`** | `72.16 / 72.25 tok/s` | **`73.10 / 73.93 tok/s`** | `2.27%` | `1.008` | `71.81 tok/s` | **`+1.30%`** | **`+1.80%` (BEATS)** |
| **`spec.x1.code`** | `171.22 / 173.01 tok/s` | **`181.57 / 184.33 tok/s`** *(C2 peak `187.23`)* | `3.04%` | `4.741` | `227.5 tok/s` | **`+6.04%`** | `-20.19%` |
| `spec.x1.code2` | `114.85 / 115.00 tok/s` | **`117.14 / 121.03 tok/s`** | `6.65%` | `2.977` | `224.0 tok/s` | **`+1.99%`** | `-47.71%` *(prompt mismatch)* |
| **`spec.x1.chat`** | `103.44 / 103.45 tok/s` | **`116.69 / 119.95 tok/s`** | `5.59%` | `2.977` | `113.0 tok/s` | **`+12.81%`** | **`+3.27%` (BEATS)** |
| **`spec.x1.chat2`** | `112.30 / 112.82 tok/s` | **`125.31 / 125.37 tok/s`** | `0.09%` | `3.200` | `97.0 tok/s` | **`+11.59%`** | **`+29.19%` (BEATS)** |
| **`copies.x4`** | `452.69 / 463.19 tok/s` | **`509.84 / 531.39 tok/s`** | `8.45%` | `4.741` | `220.2 tok/s` | **`+12.62%`** | **`+131.53%` (2.32× BEATS)** |
| **`copies.x16`** | `989.89 / 993.64 tok/s` | **`1,119.34 / 1,124.34 tok/s`** | `0.89%` | `4.571` | `579.5 tok/s` | **`+13.08%`** | **`+93.16%` (1.93× BEATS)** |
| **`distinct.n8`** | `304.24 / 305.06 tok/s` | **`335.97 / 347.39 tok/s`** | `6.80%` | `3.326` | `328.3 tok/s` | **`+10.43%`** | **`+2.34%` (BEATS)** |
| **`distinct.n16`** | `383 tok/s` | **`419.24 / 419.92 tok/s`** | `0.33%` | `2.724` | `469.2 tok/s` | **`+9.46%`** | `-10.65%` |
| **`distinct.n32`** | `546.08 / 549.65 tok/s` | **`589.03 / 594.35 tok/s`** | `1.81%` | `2.659` | `624.9 tok/s` | **`+7.87%`** | `-5.74%` |

**Wave 1 Lane C Highlights (zero edits to `kernels/`):**
- **Beats Wave 8 median on 6 of 12 Wave-8 cells:** **`copies.x4` `+131.53%`** (`509.84` vs `220.2`), **`copies.x16` `+93.16%`** (`1,119.34` vs `579.5`), **`spec.x1.chat2` `+29.19%`** (`125.31` vs `97.0`), **`spec.x1.chat` `+3.27%`** (`116.69` vs `113.0`), **`distinct.n8` `+2.34%`** (`335.97` vs `328.3`), and **`plain.x1` `+1.80%`** (`73.10` vs `71.81`).
- **Prefill gains (`pkg/` only):** 2-stage double-buffered `cp.async` raw-FP8 `k_hc_inject_down_fp16_prefill` (0 B spills) cut `hc_down` by **2.0×** (`263.14 -> 132.10 ms` at 8K, `913.99 -> 477.03 ms` at 32K), lifting `cold.8192` `+11.5%` (`5,579 -> 6,221.40 med / 6,333.05 peak`) and `cold.32768` `+14.3%` (`4,900 -> 5,600.96 med / 5,613.04 peak`) while keeping 16,384-row `kl-eval prefill = 0.021599 <= 0.021930`. Over 60% of remaining 8K/32K prefill time sits in `kernels/` (`moe_gu/down = 1,723 ms`, `attn_prefill = 854 ms`, `gdn = 323 ms` at 32K).
- **DFlash2 `spec.x1.code` / `code2` root-cause findings:**
  - Zero-`dtod` ReplaySSM direct-write (`0.68 ms (96) -> 0.05 ms (5)`), graphed `absorb_pending_taps`, fused `k_mxfp8_gate_up_swiglu_small_m_tc`, and register-unpacked `k_mxfp8_gemm_small_m_tc` cut ungraphed `dflash` from `2.75 ms (103)` to `2.31 ms (98)` and lifted `spec.x1.code` (`171.2 -> 181.57–185.74`) and `spec.x1.chat` (`103.4 -> 116.69–122.16`).
  - `spec.x1.code2` (`accept = 2.98`) vs Wave 8 (`224.0`, `accept = 5.97`) is caused by a prompt suite difference: `bench/prompts.py` uses a dense C11 `stdatomic.h` ring buffer (`max_tokens=128`), whereas Wave 8's `code2` prompt was Python `is_palindrome`/quicksort (`max_tokens=400`). A live `Q4_DFLASH_SHORTLIST=0` A/B measured `accept = 2.909` on `code2` and `4.741` on `code`, confirming the 64K shortlist does not drop C11 tokens and our tap/ring configuration matches Wave 8 exactly.
- **Batched distinct gains + `24/24` exact parity:** Raising the cuBLASLt threshold in `q4_cuda_g_f16_matvec_bf16` to `m > 256` with our 0-ULP `TM=4×TN=8` `k_f16_matvec_bf16_4w_tile` kernel restored `24/24` exact SHA-256 parity across `x1`/`x4`/`x16`, while enabling fast Tensor Core prefill + fused HC inject in `prefill_batch_slots` (distinct-only) lifted `distinct.n8` to **`335.97 tok/s`** (`+10.4%`, beating Wave 8) and `distinct.n32` to **`589.03 tok/s`** (`+7.9%`).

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

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Wave-C3 Final, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_glue.so`:** **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_NONZERO_STACK=0`** across all companion kernels (`k_hc_inject_down_fp16_prefill<0/1>` 128 regs / 0 B spill, `k_f16_matvec_bf16_4w_tile` 126 regs / 0 B spill, `k_mxfp8_gate_up_swiglu_small_m_tc` 88 regs / 0 B spill, `k_mxfp8_gemm_small_m_tc<8/16>` 71/89 regs / 0 B spill, `k_gdn_ssm_exact<4>` 72 regs / 0 B spill).
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app`: `ok: 0 lint findings`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Wave-C3 Final, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1561815040
bench_decode_m1: steps=64 total_ms=950.1053 ms_per_tok=14.845395 tok_s=67.360954 graphs_replayed=65 last_tok=126
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `35af824bc45a5615c7285d11cfb5920763d122a4d115849797e5e0b34090e3bb` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `ca6d02c8277643e9ca74425d422b7defa5e4e7403d9f279b4c1232201f33e7e1` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `9cc75e93178bbd8901124cc15e1d985472400d5af789f9833bb0b52674688035` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`) — BOTH Decode AND Prefill PASS!

| Mode & Configuration (Wave-C3 Final, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`prefill` (`M=2048`, default zero env vars)** | `16,384` | **`0.0215985`** | `7.3024` | `705` | **`6.590 s`** | **`KL_GATE_PASS`** (`-0.000331` margin) |
| **`decode16` (`M=16`, default zero env vars)** | `16,384` | **`0.0202454`** | `9.0708` | `689` | **`36.787 s`** | **`KL_GATE_PASS`** (`-0.001685` margin) |

---

## 4. Verbatim `Q4_PROFILE=2` Breakdown (Wave-C2/C3 Live GB10, `GPU_APPS=0`)

```text
# cold.8192 (M=7490, 1 chunk, Q4_PROFILE=2):
PROF[sync=10 M=1 tot=1073.79ms]: hc_down=132.10(81) hc_up=57.40(81) hc_inj=2.14(2) exl3_dense=81.40(40) f16_mv=26.14(68) gdn=80.58(30) attn_prep=11.26(10) moe_route=9.77(40) moe_gu=216.04(40) moe_down=215.26(40) moe_sh=59.84(40) head=1.53(1) ple=7.07(4) dtod=0.79(5) exl3_prefill=112.42(90) attn_prefill=60.07(10)

# cold.32768 (M=29873, 4 chunks, Q4_PROFILE=2):
PROF[sync=11 M=1 tot=4782.10ms]: hc_down=477.03(321) hc_up=226.79(321) hc_inj=4.52(5) exl3_dense=312.40(160) f16_mv=62.38(268) gdn=323.30(120) attn_prep=45.71(40) moe_route=37.47(160) moe_gu=866.23(160) moe_down=857.25(160) moe_sh=237.12(160) head=1.50(1) ple=27.90(14) dtod=0.50(5) exl3_prefill=447.53(360) attn_prefill=854.49(40)

# spec.x1.code M=8 verify + M=7 DFlash2 (--no-graph, Q4_PROFILE=2):
PROF[sync=36 M=8 tot=24.61ms]: hc_down=1.96(81) hc_up=1.74(81) hc_inj=0.55(80) exl3_dense=5.56(130) f16_mv=0.72(62) gdn=1.03(30) attn_prep=0.09(10) attn_gqa=0.24(10) moe_route=0.93(40) moe_gu=5.22(40) moe_down=3.03(40) moe_sh=1.80(40) head=1.70(1) dtod=0.05(5)
PROF[sync=35 M=7 tot=2.93ms]: dflash=2.31(98) df_head=0.52(1) df_sel=0.10(1)
```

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
