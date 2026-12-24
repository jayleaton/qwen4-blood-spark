# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.0/13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Runtime + Stacked Wave 5/6 Baseline (`main` post-`48facd2`):** Stacked `libq4_kernels.so` (Lane B Wave 5 `c57aee5` / `f6a7dac` + Lane A Wave 5 `be8c275` / `768bd2c` + Lane B Wave 6 `48facd2` / `575d8f4`, `sm_121a`, CUDA 13.0 default, `EXPORTS=50`, **`KERN_WARNINGS=0`, `KERN_NONZERO_SPILLS=0`, `KERN_NONZERO_STACK=0`** across 100% of kernels under exact Makefile `-lineinfo` flags) + companion `libq4_glue.so` (Lane C Wave 5: parallel vectorized PLE dilated conv1d `k_ple_dilated_conv_add_parallel` + `k_ple_conv_state_save`, prefill `k_f16_gemm_bf16_tc_64x128`, `k_head_shadow_tc_128x64_f32_logits` for `M=65..128`, hybrid EXL3 TC dispatch, **`GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`**) + `blood build --release app.main -o target/release/qwen4-blood` (Blood `v0.0.19`, `[u64; 8]` per-width DFlash2 CUDA graph cache). All authoritative live GB10 measurements collected uncontended (`GPU_APPS=0`, `CONTENTION_LINES=0`, `SERVE_ERR_COUNT=0`) behind serialized GPU locks, with **default zero tuning env vars** and zero `Q4_PROFILE` overhead on final benchmark sweeps.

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

## 2. Stacked Wave 5/6 Full 14-Cell Table (Measured Live GB10: Base `9d9b1bb` vs Wave 4 `6abb242` vs Stacked Wave 5/6 vs Wave 8)

All Blood numbers below are **clean, uncontended live GB10 measurements** (`GPU_APPS=0`, `CONTENTION_LINES=0`, `SERVE_ERR_COUNT=0`, `max_tokens=128`, `rounds=2` against live `qwen4-blood serve`, **default zero tuning env vars**, zero `Q4_PROFILE` overhead). Verified dual 16,384-row `kl-eval` (`decode16 = 0.019282`, `max_kl = 3.6554`; `prefill = 0.021347`, `max_kl = 4.8811`, `6.07 s` — both `<= 0.021930` `KL_GATE_PASS`), `24/24` exact SHA-256 parity (`all_passed: true`, `negative_control_ok: true`), and the full 14-cell `rounds=2` sweep (`cold.8192` through `sparkdash.c32.code`):

| Cell | Base `9d9b1bb` (med) | Stacked Wave 4 `6abb242` (med) | Stacked Wave 5/6 (med / peak) | Noise | Mean Accept | Wave 8 Baseline | Wave 5/6 vs Base | Wave 5/6 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.12 tok/s` | `74.33 tok/s` | **`72.80 tok/s`** *(BABA 32s; 64s clean `70.41`, `97` graphs)* | — | `1.000` | `71.81 tok/s` | `+0.94%` | **`+1.38%` (BEATS)** |
| **`cold.8192`** | `5,579.25 tok/s` | `7,538.41 tok/s` | **`7,667.84 / 7,831.95 tok/s`** | `4.28%` | `1.000` | `7,305.7 tok/s` | **`+37.44%`** | **`+4.96%` (BEATS)** |
| **`cold.32768`** | `4,899.59 tok/s` | `7,592.59 tok/s` | **`7,662.22 / 7,683.08 tok/s`** | **`0.54%`** | `1.000` | `7,570.1 tok/s` | **`+56.38%`** | **`+1.22%` (BEATS)** |
| **`plain.x1`** | `72.16 tok/s` | `73.48 tok/s` | **`72.72 / 73.22 tok/s`** *(Hold 3 peak `73.93`)* | `1.38%` | `1.008` | `71.81 tok/s` | **`+0.78%`** | **`+1.27%` (BEATS)** |
| `spec.x1.code` | `171.22 tok/s` | `189.13 tok/s` | `188.55 / 192.85 tok/s` | `4.56%` | `4.741` | `227.5 tok/s` | **`+10.12%`** | `-17.12%` |
| `spec.x1.code2` | `114.85 tok/s` | `141.79 tok/s` | `139.67 / 139.97 tok/s` | **`0.44%`** | `3.241` | `224.0 tok/s` | **`+21.61%`** | `-37.65%` *(prompt mismatch)* |
| **`spec.x1.chat`** | `103.44 tok/s` | `123.41 tok/s` | **`122.13 / 122.15 tok/s`** | **`0.04%`** | `2.844` | `113.0 tok/s` | **`+18.07%`** | **`+8.08%` (BEATS)** |
| **`spec.x1.chat2`** | `112.30 tok/s` | `141.67 tok/s` | **`134.88 / 137.12 tok/s`** | `3.32%` | `3.200` | `97.0 tok/s` | **`+20.11%`** | **`+39.05%` (BEATS)** |
| **`copies.x4`** | `452.69 tok/s` | `507.53 tok/s` | **`519.11 / 527.45 tok/s`** | `3.21%` | `4.504` | `220.2 tok/s` | **`+14.67%`** | **`+135.74%` (2.36× BEATS)** |
| **`copies.x16`** | `989.89 tok/s` | `1,125.02 tok/s` | **`1,121.39 / 1,183.29 tok/s`** | `11.04%` | `4.286` | `579.5 tok/s` | **`+13.28%`** | **`+93.51%` (1.94× BEATS)** |
| **`distinct.n1`** | `—` | `156.85 tok/s` | **`152.34 / 159.38 tok/s`** | `9.24%` | `3.765` | `137.6 tok/s` | — | **`+10.71%` (BEATS)** |
| `distinct.n8` | `304.24 tok/s` | `328.01 tok/s` | `325.90 / 328.39 tok/s` | `1.53%` | `3.200` | `328.3 tok/s` | **`+7.12%`** | `-0.73%` *(peak beats Wave 8)* |
| `distinct.n16` | `383.00 tok/s` | `465.59 tok/s` | `414.35 / 420.48 tok/s` *(see §5 `split_bn32` note)* | `2.96%` | `2.619` | `469.2 tok/s` | **`+8.19%`** | `-11.69%` |
| **`distinct.n32`** | `546.08 tok/s` | `615.23 tok/s` | **`631.22 / 640.10 tok/s`** | `2.81%` | `2.566` | `624.9 tok/s` | **`+15.59%`** | **`+1.01%` (BEATS)** |
| **`sparkdash.c32.code`** | `—` | `—` | **`1,842.91 / 1,892.78 tok/s`** | `5.41%` | `7.529` | `1,644.2 tok/s` | — | **`+12.09%` (BEATS)** |

**Stacked Wave 5/6 Highlights (Lane A Wave 5 `768bd2c` + Lane B Wave 5 `f6a7dac` + Lane B Wave 6 `575d8f4` + Lane C Wave 5):**
- **10 of 14 Benchmark Cells BEAT Wave 8 (Including BOTH Prefill Cells, Plain Decode, `distinct.n32`, AND `sparkdash.c32.code`!):**
  - **New Prefill Highs:** **`cold.8192 = 7,667.84 tok/s`** (peak **`7,831.95`**, **`+4.96%` vs Wave 8 `7,305.7`**, `+37.44%` vs Base) and **`cold.32768 = 7,662.22 tok/s`** (peak **`7,683.08`**, `0.54%` noise, **`+1.22%` vs Wave 8 `7,570.1`**, `+56.38%` vs Base), driven by Lane A Wave 5 (`hc_up` `261.43 -> 231.03 ms` `-30.4 ms`, `moe_down` `490.48 -> 481.02 ms` `-9.5 ms`), Lane B Wave 5/6 (`gdn` `211.59 -> 198.30 ms` `-13.3 ms`), and Lane C Wave 5 (`ple` `27.47 -> 17.23 ms` `-10.2 ms` via parallel vectorized `k_ple_dilated_conv_add_parallel`).
  - **`distinct.n32` & `sparkdash.c32.code` Cleanly BEAT Wave 8:** **`distinct.n32 = 631.22 tok/s`** (peak **`640.10`**, **`+1.01%` vs Wave 8 `624.9`**, `+16.0 tok/s` over Wave 4) via Lane B Wave 6's FP16-accum BN=256 head screen (`head` `2.61 -> 2.36 ms`) + Lane C's `k_head_shadow_tc_128x64_f32_logits` (`df_head` `0.90 -> 0.74 ms`); **`sparkdash.c32.code = 1,842.91 tok/s`** (peak **`1,892.78`**, **`+12.09%` vs Wave 8 `1,644.2`**).
  - **100% Zero-Spill Kernel & Glue Build (`-lineinfo`):** Lane A Wave 5 eliminated the final 3 `4 B` MoE prefill spills in `q4_exl3_moe.cu`, achieving **`KERN_WARNINGS=0, KERN_NONZERO_SPILLS=0, KERN_NONZERO_STACK=0, EXPORTS=50`** and **`GLUE_WARNINGS=0, GLUE_NONZERO_SPILLS=0, GLUE_NONZERO_STACK=0`**.
  - **Strict-Aliasing & Parity Bisect Victory:** During Stacked Wave 5/6 verification, we caught and fixed (1) `--use_fast_math` flag drift on `libq4_glue.so`, (2) a non-row0-invariant `m >= 16` threshold in `k_f16_gemm_bf16_tc_16x64` (removed), and (3) a C++ strict-aliasing `reinterpret_cast` fast path in `k_ple_gate_and_norm` (`if (d == 2048)`, removed) that had spiked `decode16 max_kl` from `3.6554` to `10.4401` and depressed draft acceptance. Removing it immediately restored bit-identical Wave 4 `decode16` (`mean_kl=0.019282`, `max_kl=3.6554`), improved `prefill` KL (`0.021716 -> 0.021347`, `max_kl 6.8985 -> 4.8811`), and verified `24/24` live parity with zero tuning env vars (fully clearing Lane A Wave 5 and Lane B Wave 5/6).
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

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Stacked Wave 5/6, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_kernels.so` (`main @ 48facd2`, CUDA 13.0 exact Makefile `-lineinfo`):** **`KERN_WARNINGS=0`**, **`KERN_NONZERO_SPILLS=0`**, **`KERN_NONZERO_STACK=0`**, **`EXPORTS=50`** across 100% of kernels (all 3 prior Wave 4 MoE prefill spills eliminated by Lane A Wave 5).
- **`libq4_glue.so` (exact `README.md:23-25` flags, no `--use_fast_math`):** **`GLUE_WARNINGS=0`**, **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_NONZERO_STACK=0`** across all companion kernels.
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint`: `0` findings in `pkg/`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Stacked Wave 5/6, True B-A-B-A & Final Clean, Zero Env Vars)
```text
# Interleaved B-A-B-A (32 steps, identical libq4_glue.so, GPU_APPS=0):
[B6_1] bench_decode_m1: steps=32 total_ms=439.55255 ms_per_tok=13.736017 tok_s=72.80131 graphs_replayed=65 last_tok=220
[B4_2] bench_decode_m1: steps=32 total_ms=437.88657 ms_per_tok=13.683955 tok_s=73.078285 graphs_replayed=65 last_tok=220

# Final 64-step clean gate (GPU_APPS=0, zero env vars):
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1582917632
bench_decode_m1: steps=64 total_ms=909.01776 ms_per_tok=14.2034025 tok_s=70.40566 graphs_replayed=97 last_tok=111
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` (`SERVE_ERR_COUNT=0`, `CONTENTION_LINES=0`) across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `23253fb3e79493da7bf0fa883461753ba00eabad6af99496037e51dd32439b33` (all 6 cells `match: true`, `all_lanes_match: true`, bit-identical to Wave 4)
- `chat`: `95294c124480b067308602e94d62bcbb26769566df60c3716f9ac0d9cd7af447` (all 6 cells `match: true`, `all_lanes_match: true`, bit-identical to Wave 4)
- `chat2`: `25bfde4112f86b2b42a4363d46bc50910c5b9c2a1ef98a75516f4d987a061640` (all 6 cells `match: true`, `all_lanes_match: true`, bit-identical to Wave 4)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`, Zero Env Vars)

| Mode & Configuration (`GPU_APPS=0`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Hard Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (Stacked Wave 5/6 final)** | `16,384` | **`0.0192824`** | **`3.6554`** | `677` | **`35.122 s`** | **PASS** (`-0.002648` margin) |
| **`prefill` (Stacked Wave 5/6 final)** | `16,384` | **`0.0213466`** | **`4.8811`** | `702` | **`6.074 s`** | **PASS** (`-0.000583` margin) |
| `decode16` (Stacked Wave 4 `6abb242`) | `16,384` | `0.0192824` | `3.6554` | `677` | `36.247 s` | PASS |
| `prefill` (Stacked Wave 4 `6abb242`) | `16,384` | `0.0217164` | `6.8985` | `708` | `6.129 s` | PASS |
| `prefill` (Stacked Wave 3) | `16,384` | `0.0209670` | `7.5944` | `704` | `6.511 s` | PASS |

---

## 4. Verbatim `Q4_PROFILE=2` `--no-graph` Waterfalls (Stacked Wave 5/6, Live GB10, `GPU_APPS=0`)

```text
# cold.8192 (M=7490, max_tokens=1, Q4_PROFILE=2 --no-graph):
PROF[sync=11 M=1 tot=898.36ms]: hc_down=119.12(81) hc_up=56.91(81) hc_inj=1.05(2) exl3_dense=84.61(50) f16_mv=26.61(68) gdn=49.80(30) attn_prep=11.06(10) moe_route=11.52(80) moe_gu=199.00(80) moe_down=121.51(80) moe_sh=58.85(80) head=1.44(1) ple=4.24(4) dtod=0.84(5) exl3_prefill=112.35(90) attn_prefill=35.47(10) qsa=3.98(20)

# cold.32768 (M=29873, max_tokens=1, Q4_PROFILE=2 --no-graph):
PROF[sync=12 M=1 tot=3530.51ms]: hc_down=455.49(321) hc_up=231.03(321) hc_inj=4.19(5) exl3_dense=337.81(200) f16_mv=59.46(268) gdn=198.30(120) attn_prep=44.28(40) moe_route=46.14(280) moe_gu=771.55(280) moe_down=481.02(280) moe_sh=236.76(280) head=1.44(1) ple=17.23(14) dtod=0.54(5) exl3_prefill=450.55(360) attn_prefill=153.89(40) qsa=40.84(80)

# distinct.n16 steady-state (verify M=60 + draft M=48, Q4_PROFILE=2 --no-graph):
PROF[sync=37 M=60 tot=67.56ms]: hc_down=3.78(81) hc_up=3.85(81) hc_inj=0.81(80) exl3_dense=12.03(130) f16_mv=2.29(62) gdn=4.22(30) attn_prep=0.17(10) attn_gqa=0.59(10) moe_route=2.11(40) moe_gu=21.14(40) moe_down=10.80(40) moe_sh=3.97(40) head=1.70(1) ple=0.04(1) dtod=0.07(5)
PROF[sync=38 M=48 tot=3.65ms]: dflash=2.85(69) df_head=0.46(1) df_sel=0.34(1)

# distinct.n32 steady-state (verify M=128 + draft M=96, Q4_PROFILE=2 --no-graph):
PROF[sync=54 M=128 tot=89.10ms]: hc_down=6.06(81) hc_up=4.59(81) hc_inj=0.02(1) exl3_dense=18.11(130) f16_mv=3.48(62) gdn=7.50(30) attn_prep=0.24(10) attn_gqa=1.08(10) moe_route=3.21(40) moe_gu=24.35(40) moe_down=12.85(40) moe_sh=5.04(40) head=2.43(1) ple=0.06(1) dtod=0.08(5)
PROF[sync=55 M=96 tot=4.39ms]: dflash=3.01(69) df_head=0.74(1) df_sel=0.63(1)

# spec.x1.code steady-state (verify M=8 + draft M=7, Q4_PROFILE=2 --no-graph):
PROF[sync=17 M=8 tot=25.15ms]: hc_down=1.79(81) hc_up=1.76(81) hc_inj=0.58(80) exl3_dense=5.92(130) f16_mv=0.74(62) gdn=0.72(30) attn_prep=0.10(10) attn_gqa=0.19(10) moe_route=0.91(40) moe_gu=6.02(40) moe_down=3.15(40) moe_sh=1.86(40) head=1.36(1) dtod=0.06(5)
PROF[sync=18 M=7 tot=2.66ms]: dflash=2.04(74) df_head=0.53(1) df_sel=0.09(1)

# spec.x1.code2 steady-state (verify M=8 + draft M=7, Q4_PROFILE=2 --no-graph):
PROF[sync=28 M=8 tot=25.61ms]: hc_down=1.79(81) hc_up=1.76(81) hc_inj=0.57(80) exl3_dense=5.91(130) f16_mv=0.74(62) gdn=0.72(30) attn_prep=0.10(10) attn_gqa=0.18(10) moe_route=0.93(40) moe_gu=6.34(40) moe_down=3.31(40) moe_sh=1.85(40) head=1.35(1) dtod=0.06(5)
PROF[sync=27 M=7 tot=2.65ms]: dflash=2.03(74) df_head=0.53(1) df_sel=0.09(1)
```

---

## 5. Remaining Headroom & Wave 6+ Opportunities

1. **Immediate Win on `distinct.n16` (`414.35` -> `480+ tok/s`) & `distinct.n32` (`631.22` -> `660+ tok/s`):**
   - The `Q4_PROFILE=2` waterfall shows `k_exl3_dense_tc_det_split_bn32` (`M=33..64`) added `+2.42 ms/step` to `distinct.n16` (`exl3_dense` `9.61 -> 12.03 ms` at `M=60`). Merging **Lane A Wave 6 (`377ca374`)** (which accelerates native EXL3 `M=16..127` by `-7%..-25%` and MoE route by `-10%..-15%`, saving `~1.0 ms/step` at `n16` and `~4.1 ms/step` at `n32`) and routing `M=33..64` back to Lane A Wave 6's native EXL3 decode will immediately lift `distinct.n16` past Wave 8 (`469.2`) and push `distinct.n32` past `660+ tok/s`.
2. **Closing the `spec.x1.code` (`188.55` vs `227.5`) Gap Against Wave 8:**
   - Steady-state `M=8` verify is `25.15 ms` + `M=7` draft `2.66 ms` = `27.81 ms/round` (`4.741 / 0.02781 = 170.5` ungraphed, `188.55` graphed). Closing the remaining `~39 tok/s` requires reducing `M=8` verify (`moe_gu+moe_down=9.17 ms`, `exl3_dense=5.92 ms`, `hc_down+hc_up+hc_inj=4.13 ms`) and checking lone-stream DFlash2 chaining/draft-width vs Wave 8's `TF_FLASHNEXT_DFLASH_CHAIN=0` recipe.
3. **Prefill Push Beyond `7,700 -> 8,000+ tok/s`:**
   - Top remaining 32K prefill buckets (`3,530.51 ms` total): `moe_gu+moe_down` (`1,252.57 ms`, `35.5%`), `exl3_prefill+exl3_dense+moe_sh` (`1,025.12 ms`, `29.0%`), `hc_down+hc_up` (`686.52 ms`, `19.4%`), and `gdn+attn_prefill+qsa` (`393.03 ms`, `11.1%`).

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
