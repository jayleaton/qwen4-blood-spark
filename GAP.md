# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Runtime + Stacked Wave 4 Baseline (`main` post-`00cc775`):** Stacked `libq4_kernels.so` (Lane B Wave 4 `a9d86b3` / `7f066ee` + Lane A Wave 4 `00cc775` / `3b313e9`, `sm_121a`, `EXPORTS=50`, `KERN_WARNINGS=0`, `KERN_NONZERO_SPILLS=3`, `KERN_NONZERO_STACK=3` in `k_moe_pf_{dn,gu}_fp16_80m_512n` under `-lineinfo`) + companion `libq4_glue.so` (Lane C Wave 4: upgraded FP16-TC `k_hc_inject_down_fp16_prefill` + 5 fused DFlash2 kernels `embed_rms` / `dyn_conv_rms` / `dyn_conv_mask_rms` / `qkv_norm_rope<0/1/2>` / `kv_absorb<0/1/2>`, `GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`) + `blood build app.main --release -o=target/release/qwen4-blood` (Blood `v0.0.19`, zero-copy packed DFlash2 `qkv_proj`/`kv_proj` + Wave 8 non-uniform VL3 bin calibration). All authoritative live GB10 measurements collected uncontended (`GPU_APPS=0`, `CONTENTION_LINES=0`, `SERVE_ERR_COUNT=0`) behind serialized GPU locks, with **default zero tuning env vars** and zero `Q4_PROFILE` overhead on final benchmark sweeps.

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

## 2. Stacked Wave 4 Full 13-Cell Table (Measured Live GB10: Base `9d9b1bb` vs Wave 2 `45d43bc` vs Stacked Wave 4 vs Wave 8)

All Blood numbers below are **clean, uncontended live GB10 measurements** (`GPU_APPS=0`, `CONTENTION_LINES=0`, `SERVE_ERR_COUNT=0`, `max_tokens=128`, `rounds=2` against live `qwen4-blood serve`, **default zero tuning env vars**, zero `Q4_PROFILE` overhead). Hold 1 verified dual 16,384-row `kl-eval` (`decode16 = 0.019282`, `prefill = 0.021716`, both `<= 0.021930` `KL_GATE_PASS`), `bench-decode M=1` (`74.33 tok/s`, `13.45 ms/tok`, `97` graphs), and `24/24` exact SHA-256 parity (`all_passed: true`, `negative_control_ok: true`); Hold 2 ran the full 13-cell `rounds=2` sweep (`cold.8192` through `distinct.n32`):

| Cell | Base `9d9b1bb` (med) | Stacked Wave 2 `45d43bc` (med) | Stacked Wave 4 (med / peak) | Noise | Mean Accept | Wave 8 Baseline | Wave 4 vs Base | Wave 4 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.12 tok/s` | `71.13 tok/s` | **`74.33 tok/s`** *(`13.45 ms`, 97 graphs)* | — | `1.000` | `71.81 tok/s` | **`+3.06%`** | **`+3.51%` (BEATS)** |
| **`cold.8192`** | `5,579.25 tok/s` | `6,376.06 tok/s` | **`7,538.41 / 7,603.27 tok/s`** | `1.72%` | `1.000` | `7,305.7 tok/s` | **`+35.12%`** | **`+3.19%` (BEATS)** |
| **`cold.32768`** | `4,899.59 tok/s` | `6,458.61 tok/s` | **`7,592.59 / 7,600.89 tok/s`** | **`0.22%`** | `1.000` | `7,570.1 tok/s` | **`+54.96%`** | **`+0.30%` (BEATS)** |
| **`plain.x1`** | `72.16 tok/s` | `71.87 tok/s` | **`73.48 / 73.53 tok/s`** | **`0.14%`** | `1.008` | `71.81 tok/s` | **`+1.83%`** | **`+2.33%` (BEATS)** |
| **`spec.x1.code`** | `171.22 tok/s` | `181.24 tok/s` | **`189.13 / 189.83 tok/s`** | `0.74%` | `4.571` | `227.5 tok/s` | **`+10.46%`** | `-16.87%` |
| **`spec.x1.code2`** | `114.85 tok/s` | `134.82 tok/s` | **`141.79 / 142.32 tok/s`** | `0.76%` | `3.282` | `224.0 tok/s` | **`+23.46%`** | `-36.70%` *(prompt mismatch)* |
| **`spec.x1.chat`** | `103.44 tok/s` | `115.88 tok/s` | **`123.41 / 123.70 tok/s`** | `0.47%` | `2.783` | `113.0 tok/s` | **`+19.31%`** | **`+9.21%` (BEATS)** |
| **`spec.x1.chat2`** | `112.30 tok/s` | `126.10 tok/s` | **`141.67 / 141.79 tok/s`** | **`0.17%`** | `3.282` | `97.0 tok/s` | **`+26.15%`** | **`+46.05%` (BEATS)** |
| **`copies.x4`** | `452.69 tok/s` | `516.08 tok/s` | **`507.53 / 524.42 tok/s`** | `6.65%` | `4.267` | `220.2 tok/s` | **`+12.11%`** | **`+130.49%` (2.30× BEATS)** |
| **`copies.x16`** | `989.89 tok/s` | `1,161.06 tok/s` | **`1,125.02 / 1,148.48 tok/s`** | `4.17%` | `4.350` | `579.5 tok/s` | **`+13.65%`** | **`+94.14%` (1.94× BEATS)** |
| **`distinct.n1`** | `—` | `—` | **`156.85 / 161.61 tok/s`** | `6.07%` | `3.879` | `137.6 tok/s` | — | **`+13.99%` (BEATS)** |
| **`distinct.n8`** | `304.24 tok/s` | `329.43 tok/s` | **`328.01 / 339.08 tok/s`** *(5-cell run: `347.94`)* | `6.75%` | `3.298` | `328.3 tok/s` | **`+7.81%`** | `-0.09%` |
| **`distinct.n16`** | `383.00 tok/s` | `437.22 tok/s` | **`465.59 / 475.53 tok/s`** | `4.27%` | `2.615` | `469.2 tok/s` | **`+21.56%`** | `-0.77%` *(peak beats Wave 8)* |
| **`distinct.n32`** | `546.08 tok/s` | `614.95 tok/s` | **`615.23 / 617.33 tok/s`** | **`0.68%`** | `2.533` | `624.9 tok/s` | **`+12.66%`** | `-1.55%` |

**Stacked Wave 4 Highlights (Lane B Wave 4 `a9d86b3` + Lane A Wave 4 `00cc775` + Lane C Wave 4 `hc_down` v2 & DFlash2 Fusions + VL3):**
- **8 of 13 Cells BEAT Wave 8 (Including BOTH 8K & 32K Prefill + Plain Decode!):**
  - **`cold.8192 = 7,538.41 tok/s`** (peak `7,603.27`, **`+3.19%` vs Wave 8 `7,305.7`**, `+35.12%` vs Base) and **`cold.32768 = 7,592.59 tok/s`** (peak `7,600.89`, `0.22%` noise, **`+0.30%` vs Wave 8 `7,570.1`**, `+54.96%` vs Base), propelled by Lane C's upgraded exact FP16-TC `k_hc_inject_down_fp16_prefill` (124/126 regs, 2 CTAs/SM, cutting `hc_down` `468.97 -> 434.10 ms` at 32K) stacked on Lanes A+B Wave 4 (`gdn` `-2.6 ms`, `attn_prefill` `-3.6 ms`, `moe_gu`/`moe_down` `774.55`/`490.48 ms`).
  - **New Plain Decode Highs:** `bench-decode M=1` hit **`74.33 tok/s`** (`13.45 ms/tok`, **`+3.51%` vs Wave 8**) and HTTP `plain.x1` hit **`73.48 tok/s`** (`0.14%` noise, **`+2.33%` vs Wave 8**).
  - **DFlash2 Kernel Fusions + Zero-Copy Packed `qkv_proj`/`kv_proj` + VL3 Wave 8 Bin Calibration:** 5 new zero-spill kernels (`k_dflash2_embed_rms`, `k_dflash2_dyn_conv_rms`, `k_dflash2_dyn_conv_mask_rms`, `k_dflash2_qkv_norm_rope<0/1/2>`, `k_dflash2_kv_absorb<0/1/2>`, `28–61` regs) + contiguous packed `qkv_proj`/`kv_proj` cut single-stream `dflash` from `2.32 ms (98 launches)` -> **`2.02–2.03 ms (74 launches)`** and batched `dflash` to **`2.89–3.09 ms (69 launches)`** with zero extra VRAM/scratch — lifting `spec.x1.chat` to **`123.41 tok/s` (`+9.21%` vs Wave 8)**, `spec.x1.chat2` to **`141.67 tok/s` (`+46.05%` vs Wave 8)**, `spec.x1.code` to **`189.13 tok/s`**, `spec.x1.code2` to **`141.79 tok/s`**, and `distinct.n1` to **`156.85 tok/s` (`+13.99%` vs Wave 8)**.
  - **Distinct Multi-User Scaling Within `0.09%–1.55%` of Wave 8:** `distinct.n8 = 328.01` (`-0.09%`, 5-cell run `347.94`), `distinct.n16 = 465.59` (peak `475.53`, `-0.77%`), `distinct.n32 = 615.23` (`-1.55%`, `0.68%` noise); `copies.x4 = 507.53` (`+130.49%`), `copies.x16 = 1,125.02` (`+94.14%`).
- **Dual 16,384-Row `kl-eval` PASS & `24/24` Exact SHA-256 Parity (Zero Env Vars):** `decode16 = 0.0192824` (`KL_GATE_PASS`), `prefill = 0.0217164` (`KL_GATE_PASS`, `6.13 s`), and `24/24` bit-exact SHA-256 plain-vs-drafted parity (`all_passed: true`, `negative_control_ok: true`).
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

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Stacked Wave 4, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_glue.so`:** **`GLUE_WARNINGS=0`**, **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_NONZERO_STACK=0`** across all companion kernels — including upgraded `k_hc_inject_down_fp16_prefill<0/1>` (124/126 regs, 2 CTAs/SM) and all 5 new fused DFlash2 kernels (`k_dflash2_embed_rms` 29 regs / 128 B smem, `k_dflash2_dyn_conv_rms` 61 regs / 128 B smem, `k_dflash2_dyn_conv_mask_rms` 60 regs / 128 B smem, `k_dflash2_qkv_norm_rope<0/1/2>` 28–30 regs / 0 barriers, `k_dflash2_kv_absorb<0/1/2>` 29 regs / 0 barriers — all `0 B` spill / `0 B` stack).
- **`libq4_kernels.so` (`main @ 00cc775`):** `KERN_WARNINGS=0`, `EXPORTS=50`, `KERN_NONZERO_SPILLS=3`, `KERN_NONZERO_STACK=3` under exact repo Makefile `-lineinfo` flags — strictly Lane A's `k_moe_pf_dn_fp16_80m_512n<8>`, `k_moe_pf_dn_fp16_80m_512n<12>`, and `k_moe_pf_gu_fp16_80m_512n<12>` in `kernels/src/q4_exl3_moe.cu` (`8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads`). All other kernels in `libq4_kernels.so` have `0 B` spills / `0 B` stack.
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint`: `0` findings in `pkg/`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Stacked Wave 4, Hold 1 Clean, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1582917632
bench_decode_m1: steps=64 total_ms=861.01074 ms_per_tok=13.453293 tok_s=74.331245 graphs_replayed=97 last_tok=111
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` (`SERVE_ERR_COUNT=0`, `CONTENTION_LINES=0`) across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `5d7ce05203fa3529ca87b15fe9860a582dad9850c83d891f3abaa904a9320f70` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `23253fb3e79493da7bf0fa883461753ba00eabad6af99496037e51dd32439b33` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `95294c124480b067308602e94d62bcbb26769566df60c3716f9ac0d9cd7af447` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `25bfde4112f86b2b42a4363d46bc50910c5b9c2a1ef98a75516f4d987a061640` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`, Zero Env Vars)

| Mode & Configuration (`GPU_APPS=0`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Hard Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (Stacked Wave 4 final)** | `16,384` | **`0.0192824`** | `3.6554` | `677` | **`36.247 s`** | **PASS** (`-0.002648` margin) |
| **`prefill` (Stacked Wave 4 final)** | `16,384` | **`0.0217164`** | `6.8985` | `708` | **`6.129 s`** | **PASS** (`-0.000214` margin) |
| `decode16` (Stacked Wave 3) | `16,384` | `0.0192824` | `3.6554` | `677` | `43.270 s` | PASS |
| `prefill` (Stacked Wave 3) | `16,384` | `0.0209670` | `7.5944` | `704` | `6.511 s` | PASS |
| `prefill` (Stacked Wave 2 `45d43bc`) | `16,384` | `0.0232058` | `7.0886` | `722` | `9.176 s` | FAIL (fixed in Wave 3) |

---

## 4. Verbatim `Q4_PROFILE=2` `--no-graph` Waterfalls (Stacked Wave 4, Live GB10, `GPU_APPS=0`)

```text
# cold.8192 (M=7490, max_tokens=1, Q4_PROFILE=2 --no-graph):
PROF[sync=11 M=1 tot=919.84ms]: hc_down=118.06(81) hc_up=65.02(81) hc_inj=1.05(2) exl3_dense=85.54(50) f16_mv=26.89(68) gdn=54.14(30) attn_prep=11.21(10) moe_route=10.83(80) moe_gu=199.92(80) moe_down=125.07(80) moe_sh=59.81(80) head=1.48(1) ple=6.88(4) dtod=0.83(5) exl3_prefill=114.45(90) attn_prefill=34.69(10) qsa=3.98(20)

# cold.32768 (M=29873, max_tokens=1, Q4_PROFILE=2 --no-graph):
PROF[sync=12 M=1 tot=3578.16ms]: hc_down=434.10(321) hc_up=261.43(321) hc_inj=4.22(5) exl3_dense=335.63(200) f16_mv=61.63(268) gdn=211.59(120) attn_prep=44.58(40) moe_route=43.84(280) moe_gu=774.55(280) moe_down=490.48(280) moe_sh=239.03(280) head=1.50(1) ple=27.47(14) dtod=0.52(5) exl3_prefill=452.74(360) attn_prefill=154.07(40) qsa=40.75(80)

# distinct.n16 steady-state (verify M=56 + draft M=48, Q4_PROFILE=2 --no-graph):
PROF[sync=22 M=56 tot=65.08ms]: hc_down=3.59(81) hc_up=3.68(81) hc_inj=0.75(80) exl3_dense=9.61(130) f16_mv=2.19(62) gdn=4.03(30) attn_prep=0.15(10) attn_gqa=0.57(10) moe_route=1.99(40) moe_gu=21.77(40) moe_down=11.22(40) moe_sh=3.70(40) head=1.72(1) ple=0.05(1) dtod=0.06(5)
PROF[sync=23 M=48 tot=3.70ms]: dflash=2.90(69) df_head=0.46(1) df_sel=0.34(1)

# distinct.n32 steady-state (verify M=127 + draft M=96, Q4_PROFILE=2 --no-graph):
PROF[sync=60 M=127 tot=95.72ms]: hc_down=6.03(81) hc_up=4.59(81) hc_inj=0.01(1) exl3_dense=18.48(130) f16_mv=3.43(62) gdn=8.09(30) attn_prep=0.23(10) attn_gqa=1.18(10) moe_route=3.15(40) moe_gu=27.59(40) moe_down=14.77(40) moe_sh=5.41(40) head=2.61(1) ple=0.06(1) dtod=0.09(5)
PROF[sync=61 M=96 tot=4.63ms]: dflash=3.09(69) df_head=0.90(1) df_sel=0.64(1)

# spec.x1.code steady-state (verify M=8 + draft M=7, Q4_PROFILE=2 --no-graph):
PROF[sync=94 M=8 tot=25.95ms]: hc_down=1.81(81) hc_up=1.77(81) hc_inj=0.58(80) exl3_dense=5.90(130) f16_mv=0.74(62) gdn=0.72(30) attn_prep=0.10(10) attn_gqa=0.20(10) moe_route=0.94(40) moe_gu=6.45(40) moe_down=3.36(40) moe_sh=1.88(40) head=1.45(1) dtod=0.05(5)
PROF[sync=95 M=7 tot=2.63ms]: dflash=2.02(74) df_head=0.52(1) df_sel=0.09(1)

# spec.x1.code2 steady-state (verify M=8 + draft M=7, Q4_PROFILE=2 --no-graph):
PROF[sync=108 M=8 tot=25.61ms]: hc_down=1.79(81) hc_up=1.75(81) hc_inj=0.57(80) exl3_dense=5.89(130) f16_mv=0.73(62) gdn=0.72(30) attn_prep=0.10(10) attn_gqa=0.18(10) moe_route=0.93(40) moe_gu=6.33(40) moe_down=3.30(40) moe_sh=1.86(40) head=1.43(1) dtod=0.05(5)
PROF[sync=109 M=7 tot=2.64ms]: dflash=2.03(74) df_head=0.52(1) df_sel=0.09(1)
```

---

## 5. Remaining Headroom & Wave 5 Opportunities

1. **Both Prefill Cells (`cold.8192 = 7,538.41` +3.19%, `cold.32768 = 7,592.59` +0.30%) Now BEAT Wave 8 — Next Push Toward `8,000+ tok/s`:**
   - **MoE Prefill (`moe_gu=774.55 ms + moe_down=490.48 ms = 1,265 ms`, 35.4% of 32K):** Clearing the 3 remaining `-lineinfo` `8 B stack / 4 B spill` frames in `k_moe_pf_{dn,gu}_fp16_80m_512n` and internally L2-tiling `y_out` at `M=8192` recovers `~55 ms` at 32K.
   - **Dense EXL3 Prefill + Shared Expert (`exl3_prefill=452.74 + exl3_dense=335.63 + moe_sh=239.03 = 1,027 ms`, 28.7% of 32K):** Highest remaining prefill compute target.
   - **GDN + Dense Attn + QSA (`gdn=211.59 + attn_prefill=154.07 + qsa=40.75 = 406 ms`, 11.4% of 32K):** Next Lane B prefill targets.
2. **Closing the Final `-0.09%..1.55%` on `distinct.n8/n16/n32` & Pushing `spec.x1.code`:**
   - **`distinct.n32` (`M=127`) `exl3_dense=18.48 ms` (130 launches) + `moe_gu/down=42.36 ms`:** Dispatching `M>=64..128` dense EXL3 projections to tiled TC kernels (instead of `exl3_dense` decode kernels) + optimizing `M=8..128` MoE is the #1 lever to push `distinct.n16` past `480+` and `distinct.n32` past `650+ tok/s`.
   - **`spec.x1.code` (`M=8` verify `25.95 ms` + `M=7` draft `2.63 ms`):** `moe_gu+moe_down` (`9.81 ms`) + `exl3_dense` (`5.90 ms`) + `hc_down+hc_up+hc_inj` (`4.16 ms`) represent `76.6%` of verify latency.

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
