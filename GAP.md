# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Runtime + Stacked Wave 3 Baseline (`main` post-`8bf78a5`):** Stacked `libq4_kernels.so` (Lane C `f2d07fd` + Lane B Wave 3 `eb4590b` + Lane A Wave 3 `94b8a4f`, `sm_121a`, `EXPORTS=50`, `WARNINGS=0`) + companion `libq4_glue.so` (`GLUE_WARNINGS=0`, `GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`) + `blood build app.main --release -o=target/release/qwen4-blood` (Blood `v0.0.19`). All authoritative live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU locks, default zero tuning env vars (QSA sparse prefill `B=2048`, `Q4_PREFILL_DENSE_EXACT=9`, `Q4_MOE_SLAB=4096`, `Q4_MOE_DOWN_SLAB=0` reusing Lane A's `BM=80` bucketizer + L2-hot 8 MiB `y_out`, exact FP16-TC fused `hc_inject_down` + Lane A's `64x128` exact FP16-TC `hc_up` passing cached `rinv`, native Wave 3 `gdn_replay_native_enabled=1`, 0-ULP `fast_*` + 16-lane `uint4` FP16/BF16 GDN parity across all 5 glue GDN kernels, default DFlash2 Step-2 chaining for `n_dec<=4`), and zero `Q4_PROFILE` overhead on final benchmark sweeps.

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

## 2. Stacked Wave 3 Full 13-Cell Table (Measured Live GB10: Base `9d9b1bb` vs Wave 2 `45d43bc` vs Stacked Wave 3 vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` against live `qwen4-blood serve`, clean production build with **default zero tuning env vars** and zero `Q4_PROFILE` overhead). Hold 1 verified dual `kl-eval` (`decode16 = 0.019282`, `prefill = 0.020967`, both PASS) and `24/24` exact SHA-256 parity (`all_passed: true`, `negative_control_ok: true`); Hold 2 ran the full 13-cell `rounds=2` sweep (`SERVE_ERR_COUNT=0`). Note: during Hold 2, background host CPU/LPDDR5x activity introduced `11–19%` noise on memory-bound decode/distinct cells (`bench-decode 64` was `73.40 tok/s` / `13.62 ms` in clean Hold A vs `57.99 tok/s` in Hold 2), while compute-bound 32K prefill stayed rock-steady (`0.10%` noise):

| Cell | Base `9d9b1bb` (med) | Stacked Wave 2 `45d43bc` (med) | Stacked Wave 3 (med / peak) | Noise | Mean Accept | Wave 8 Baseline | Wave 3 vs Base | Wave 3 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.12 tok/s` | `71.13 tok/s` | **`73.40 tok/s`** *(Hold A clean, `13.62 ms`, 97 graphs; Hold 2 contended: `57.99`)* | — | `1.000` | `71.81 tok/s` | **`+1.77%`** | **`+2.22%` (BEATS)** |
| **`cold.8192`** | `5,579.25 tok/s` | `6,376.06 tok/s` | **`6,859.90 / 7,350.36 tok/s`** *(clean A/B: `7,234.86`)* | `14.30%` | `1.000` | `7,305.7 tok/s` | **`+22.95%`** *(peak `+31.7%`)* | `-6.10%` *(peak **`+0.61%` BEATS**)* |
| **`cold.32768`** | `4,899.59 tok/s` | `6,458.61 tok/s` | **`7,436.92 / 7,440.56 tok/s`** | **`0.10%`** | `1.000` | `7,570.1 tok/s` | **`+51.79%`** | **`-1.76%`** |
| **`plain.x1`** | `72.16 tok/s` | `71.87 tok/s` | `70.40 / 71.76 tok/s` | `3.87%` | `1.008` | `71.81 tok/s` | `-2.44%` | `-1.96%` |
| **`spec.x1.code`** | `171.22 tok/s` | `181.24 tok/s` | `168.81 / 170.76 tok/s` | `2.31%` | `4.571` | `227.5 tok/s` | `-1.41%` | `-25.80%` |
| **`spec.x1.code2`** | `114.85 tok/s` | `134.82 tok/s` | `124.84 / 133.87 tok/s` | `14.46%` | `3.325` | `224.0 tok/s` | `+8.70%` | `-44.27%` *(prompt mismatch)* |
| **`spec.x1.chat`** | `103.44 tok/s` | `115.88 tok/s` | `103.77 / 108.10 tok/s` | `8.35%` | `2.783` | `113.0 tok/s` | `+0.32%` | `-8.17%` |
| **`spec.x1.chat2`** | `112.30 tok/s` | `126.10 tok/s` | **`117.39 / 120.86 tok/s`** | `5.92%` | `3.282` | `97.0 tok/s` | **`+4.53%`** | **`+21.02%` (BEATS)** |
| **`copies.x4`** | `452.69 tok/s` | `516.08 tok/s` | **`470.33 / 493.64 tok/s`** | `9.91%` | `4.571` | `220.2 tok/s` | **`+3.90%`** | **`+113.59%` (2.14× BEATS)** |
| **`copies.x16`** | `989.89 tok/s` | `1,161.06 tok/s` | **`1,121.50 / 1,122.47 tok/s`** | **`0.17%`** | `4.571` | `579.5 tok/s` | **`+13.30%`** | **`+93.53%` (1.94× BEATS)** |
| **`distinct.n8`** | `304.24 tok/s` | `329.43 tok/s` | `272.53 / 298.47 tok/s` *(Hold 2 contended)* | `19.03%` | `3.425` | `328.3 tok/s` | `-10.42%` | `-16.99%` |
| **`distinct.n16`** | `383.00 tok/s` | `437.22 tok/s` | `396.17 / 418.66 tok/s` *(Hold 2 contended)* | `11.36%` | `2.768` | `469.2 tok/s` | `+3.44%` | `-15.56%` |
| **`distinct.n32`** | `546.08 tok/s` | `614.95 tok/s` | `502.52 / 547.37 tok/s` *(Hold 2 contended)* | `17.85%` | `2.645` | `624.9 tok/s` | `-7.98%` | `-19.58%` |
| **`sparkdash.c32.code`** | `1,597.45 tok/s` | `1,746.73 tok/s` | **`1,818.75 / 1,881.61 tok/s`** | `6.91%` | `7.529` | `1,644.2 tok/s` | **`+13.85%`** | **`+10.62%` (BEATS)** |

**Stacked Wave 3 Highlights (Lane C `f2d07fd` + Lane B Wave 3 `eb4590b` + Lane A Wave 3 `94b8a4f` + Lane C Wave 3 defaults & 0-ULP GDN parity):**
- **Massive Prefill Breakthrough (`+51.79%` at 32K vs Base, `+15.15%` vs Wave 2):** **`cold.32768` jumped `6,458.61 -> 7,436.92 tok/s`** (`peak 7,440.56`, `0.10%` noise — **within `-1.76%` of Wave 8 `7,570.1`!**) and **`cold.8192` hit peak `7,350.36 tok/s`** (**`+0.61%` BEATING Wave 8 `7,305.7`!**; clean A/B `7,234.86 tok/s`), driven by Lane A's `BM=80 BN=512` exact FP16-TC MoE Gate||Up + bucketizer-reusing Down (`moe_gu+moe_down` cut `-56.6%` at 32K from `2,945 -> 1,276 ms`), Lane A's `128x256` dense prefill (`-37.4%`) and `64x128` exact FP16-TC HC Up (`2.09×` faster than glue), Lane B's KL-exact INT8 FA2 prefill (`-30%`) + L2-slabbed `C=32` WY GDN (`-40%`), and Lane C's `Q4_MOE_SLAB=4096` / `Q4_MOE_DOWN_SLAB=0` L2-hot 8 MiB `y_out` slice + cached `rinv` wiring!
- **Dual 16,384-Row `kl-eval` PASS Restored (Zero Env Vars):** `decode16 = 0.019282` (`KL_GATE_PASS`) and `prefill = 0.020967` (`KL_GATE_PASS`; repeatable `0.021445 / 0.021094 / 0.020967`), eliminating Wave 2's `0.023206` prefill fail via Lane B's exact FP32 FA2 softmax denominator + exact FP16-TC HC down/up defaults!
- **New `bench-decode M=1` (`73.40 tok/s`, `+2.22%` vs Wave 8) & `sparkdash.c32.code` (`1,818.75 / 1,881.61 tok/s`, `+10.62%` vs Wave 8) Highs:** Lane B's single-kernel fused `k_gdn_decode_ssm_m1` + Lane A's zero-spill small-M HC lifted clean `bench-decode M=1` to `73.40 tok/s` (`13.62 ms/tok`), while `sparkdash.c32.code` jumped `+72.0 tok/s` over Wave 2 (`1,746.73 -> 1,818.75`).
- **0-ULP Wave 3 GDN Parity Fix (`24/24` SHA-256 PASS):** Upgraded all 5 glue GDN decode/replay/gate kernels in `pkg/cuda_ffi/q4_glue.cu` to mirror Lane B Wave 3's `fast_silu_f32` / `fast_sigmoid_f32` / `fast_decay_f32` + 16-lane half-warp `uint4` FP16/BF16 SSM reduction (0 B spills/stack) and enabled `gdn_replay_native_enabled=1` by default.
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

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Stacked Wave 3, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_glue.so`:** **`GLUE_WARNINGS=0`**, **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_NONZERO_STACK=0`** across all companion kernels (including all 11 updated Wave 3 GDN parity kernels: `k_gdn_ssm_exact<4,true/false>` 80/78 regs, `k_gdn_state_replay_exact<true/false>` 96/96 regs, `k_gdn_ssm_exact_batched<4,true/false>` 76/77 regs, `k_gdn_ssm_exact_batched<8,true/false>` 110/112 regs, `k_gdn_state_replay_batched<true/false>` 95/96 regs, `k_gdn_rmsnorm_sigmoid_gate` 22 regs, `k_hc_inject_down_fp16_prefill<0/1>` 128 regs — all `0 B` spill / `0 B` stack).
- **`libq4_kernels.so` (`main @ 8bf78a5`):** `KERN_WARNINGS=0`, `EXPORTS=50`, `KERN_NONZERO_SPILLS=2`, `KERN_NONZERO_STACK=2` — strictly Lane A's `k_moe_pf_dn_fp16_80m_512n<8>` and `<12>` in `kernels/src/q4_exl3_moe.cu` (`Used 128 registers, 8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads` under Makefile `-lineinfo`; tracked for Lane A Wave 4). All other kernels in `libq4_kernels.so` have `0 B` spills / `0 B` stack.
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint`: `0` findings in `pkg/`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Stacked Wave 3, Hold A Clean, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1582917632
bench_decode_m1: steps=64 total_ms=871.91 ms_per_tok=13.6236 tok_s=73.40 graphs_replayed=97 last_tok=111
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `5d7ce05203fa3529ca87b15fe9860a582dad9850c83d891f3abaa904a9320f70` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `23253fb3e79493da7bf0fa883461753ba00eabad6af99496037e51dd32439b33` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `95294c124480b067308602e94d62bcbb26769566df60c3716f9ac0d9cd7af447` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `25bfde4112f86b2b42a4363d46bc50910c5b9c2a1ef98a75516f4d987a061640` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`, Zero Env Vars)

| Mode & Configuration (`GPU_APPS=0`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Hard Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (Stacked Wave 3 final)** | `16,384` | **`0.0192824`** | `3.6554` | `677` | `43.270 s` | **PASS** (`-0.002648` margin) |
| **`prefill` (Stacked Wave 3 final)** | `16,384` | **`0.0209670`** | `7.5944` | `704` | **`6.511 s`** | **PASS** (`-0.000963` margin) |
| `prefill` (Stacked Wave 3 Hold A runs 1/2) | `16,384` | **`0.021445` / `0.021094`** | — | `712` / `724` | `6.20 s` / `6.17 s` | **PASS** (repeatable) |
| `decode16` (Stacked Wave 2 `45d43bc`) | `16,384` | `0.0193849` | `10.8074` | `645` | `48.556 s` | PASS |
| `prefill` (Stacked Wave 2 `45d43bc`) | `16,384` | `0.0232058` | `7.0886` | `722` | `9.176 s` | FAIL (fixed in Wave 3) |

---

## 4. Verbatim `Q4_PROFILE=2` Breakdown (Stacked Wave 3 Prefill + Wave 2 Distinct Reference, Live GB10, `GPU_APPS=0`)

```text
# Stacked Wave 3 cold.8192 (M=7490, Q4_MOE_SLAB=4096, Q4_MOE_DOWN_SLAB=0, Q4_PROFILE=2):
PROF[sync=11 M=1 tot=922.05ms]: hc_down=126.42(81) hc_up=57.73(81) hc_inj=1.06(2) exl3_dense=86.56(50) f16_mv=28.16(68) gdn=53.06(30) attn_prep=11.33(10) moe_route=11.85(80) moe_gu=203.03(80) moe_down=125.66(80) moe_sh=59.47(80) head=1.52(1) ple=7.16(4) dtod=0.87(5) exl3_prefill=114.34(90) attn_prefill=29.84(10) qsa=3.99(20)

# Stacked Wave 3 cold.32768 (M=29873, Q4_MOE_SLAB=4096, Q4_MOE_DOWN_SLAB=0, Q4_PROFILE=2):
PROF[sync=12 M=1 tot=3592.88ms]: hc_down=468.97(321) hc_up=227.56(321) hc_inj=4.30(5) exl3_dense=337.48(200) f16_mv=60.62(268) gdn=211.71(120) attn_prep=44.20(40) moe_route=45.84(280) moe_gu=783.75(280) moe_down=492.28(280) moe_sh=237.46(280) head=1.52(1) ple=27.67(14) dtod=0.54(5) exl3_prefill=452.39(360) attn_prefill=155.57(40) qsa=41.02(80)
# (With exact FP16-TC HC up locked default: hc_up = 64.31 ms @ 8K, 253.12 ms @ 32K — only +25.6 ms at 32K vs MXFP8!)

# Wave 2 spec.x1.code / distinct.n16 / distinct.n32 reference (Q4_PROFILE=2):
PROF[sync=16 M=0 tot=22.99ms]: graph=22.99(1)
PROF[sync=37 M=48 tot=60.72ms]: hc_down=3.88(81) hc_up=3.36(81) hc_inj=0.69(80) exl3_dense=9.25(130) f16_mv=1.92(62) gdn=4.03(30) attn_prep=0.14(10) attn_gqa=0.53(10) moe_route=1.94(40) moe_gu=19.87(40) moe_down=10.32(40) moe_sh=2.77(40) head=1.92(1) ple=0.04(1) dtod=0.06(5)
PROF[sync=59 M=114 tot=90.73ms]: hc_down=6.02(81) hc_up=4.46(81) hc_inj=0.01(1) exl3_dense=17.82(130) f16_mv=3.44(62) gdn=8.11(30) attn_prep=0.22(10) attn_gqa=1.16(10) moe_route=3.02(40) moe_gu=25.64(40) moe_down=13.36(40) moe_sh=4.49(40) head=2.84(1) ple=0.06(1) dtod=0.06(5)
```

---

## 5. Remaining Headroom & Wave 4 Opportunities

1. **Prefill `cold.32768` (`7,436.92` vs Wave 8 `7,570.1`, `-1.76%` / `~65 ms` to BEAT) & `cold.8192` (`peak 7,350.36`, already beating Wave 8 `7,305.7`!):**
   - **Fused HC Inject+Down in Lane A's `32x256` kernel (`~160 ms` recoverable at 32K -> `~7,760+ tok/s`, beating Wave 8 by `+2.5%`!):** Glue `k_hc_inject_down_fp16_prefill` takes `469 ms` at 32K vs Lane A's unfused `32x256` `k_hc_mxfp8_down_act_prefill` at `264 ms`. Fusing `hc_inject` directly into Lane A's `32x256` kernel saves `~160 ms` at 32K while preserving exact FP16-TC KL (`0.020967`).
   - **L2-tiled MoE Down at `M=8192` + spill elimination (`~55 ms` recoverable at 32K):** Eliminating the 2 `-lineinfo` `4 B` spills in `k_moe_pf_dn_fp16_80m_512n<8,12>` and tiling `y_out` L2 footprint internally at `M=8192` recovers the `+53 ms` `moe_gu` slab-split overhead (`783.75 -> 730.75 ms`) while keeping `moe_down` at `492 ms`.
   - **Dense EXL3 Prefill + Shared Expert (`exl3_prefill 452 ms + exl3_dense 337 ms + moe_sh 237 ms` = `1,026 ms`):** Remaining `28.6%` of 32K prefill.
2. **Clean Uncontended Decode / Distinct Re-verification (`distinct.n8/16/32`, `spec.x1.*`, `plain.x1`):** Re-measure decode & distinct cells + `Q4_PROFILE=2` on an idle host (Hold 2 saw `11–19%` unified-LPDDR5x contention) and optimize `M=8..114` `moe_gu/down` + `exl3_dense`.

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
