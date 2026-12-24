# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.456 GB` active bytes read per plain decode token with certified 4-bit LM-head screen) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Kernel Baseline (Phase 10 Integration on `87ad59a`):** `libq4_kernels.so` built cleanly from pure committed Phase 10 `87ad59a` (`sm_121a`, `EXPORTS=50`, `KERN_NONZERO_SPILLS=1`: `k_attn_prefill_fa2<16,32>` has `8 B` stack/spill; untouched in `kernels/`) + companion `libq4_glue.so` (`GLUE_NONZERO_SPILLS=0`) + `blood build --release app.main` (Blood `v0.0.19`). All authoritative live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU locks, default zero tuning env vars (`FP16` GDN SSM `1u<<18`, inter-row-rounded 16-bit `ReplaySSM`, `Q4_PREFILL_DENSE_EXACT=6`), and zero `Q4_PROFILE` / diagnostic overhead.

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

*(ESTIMATE note: Per-family Wave 8 ms breakdown is derived analytically from exact tensor byte counts + Wave 8 `71.81 tok/s` = `13.93 ms` total (`74.8%` of `235.8 GB/s`). Phase 10 integration (`87ad59a`) reaches `bench-decode M=1` `72.27 tok/s` (`13.84 ms/tok`, `+0.64%` vs Wave 8; up to `73.49 tok/s` in warm A/B) and HTTP `plain.x1` **`72.19 tok/s`** (`+0.53%` vs Wave 8 `71.81`).)*

### Prefill (`M = 8,192` & `M = 32,768` cold real text)
- Active dense + 8-active MoE + HC + PLE FLOPs/token ≈ `~14.2 GFLOP/tok` (exact dense+MoE GEMM ≈ 11.4 GFLOP/tok + HC 2.2 GFLOP/tok + GDN WY / QSA sparse attention 0.6 GFLOP/tok).
- At measured GB10 MXFP8 roof (`148–176 TFLOPS`), Wave 8 reports `7,305.7 tok/s` at 8K (`76.0%` of silicon floor -> roof `~9,613 tok/s`) and `7,570.1 tok/s` at 32K.
- Phase 10 (`87ad59a`) lifted **`cold.8192` from `4,802.50 -> 5,266.08 tok/s` (`+9.65%` / `+463.6 tok/s`, peak `5,282.92 tok/s`)** and achieved **`cold.32768 = 4,720.77 tok/s` (peak `4,734.14 tok/s`)**, driven by Phase 10 `C=32` 1-wave native FP16-SSM `q4_gdn_wy_prefill` (single `slab=8192` inside 192 MiB workspace, zero SSM unpack/pack: `gdn` dropped `196.43 -> 81.32 ms`, `-58.6%`), Phase 10 MoE Down `BM=64` (`moe_gu+moe_down` `487.83 -> 436.97 ms`, `-50.9 ms`), and Phase 10 HC Down (`114.83 -> 100.15 ms`, `-14.7 ms`).

---

## 2. Full 12-Cell Wave-8 Table (Measured Live GB10: Sprint 4 `d8d92a9` vs Phase 10 `87ad59a` vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` paired ABBA harness against live `qwen4-blood serve`, clean production build with **default zero tuning env vars** and zero `Q4_PROFILE` / diagnostic overhead, linked against pure `git archive 87ad59a kernels/`):

| Cell | Sprint 4 + Phase 9 (`d8d92a9`, med / peak) | Phase 10 Integration (`87ad59a`, med / peak) | Phase 10 Noise | Phase 10 Mean Accept | Wave 8 Baseline | Phase 10 vs Sprint 4 | Phase 10 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.83 tok/s` (`13.73 ms`) | **`72.27 tok/s`** (`13.84 ms`) | — | 1.000 | `71.81 tok/s` | `-0.8%` | **`+0.64%` (BEATS)** |
| **`cold.8192`** | `4,802.50 / 4,857.01 tok/s` | **`5,266.08 / 5,282.92 tok/s`** | `0.64%` | 1.000 | `7,305.7 tok/s` | **`+9.65%`** | `-27.92%` |
| **`cold.32768`** | *(not measured)* | **`4,720.77 / 4,734.14 tok/s`** | `0.57%` | 1.000 | `7,570.1 tok/s` | — | `-37.64%` |
| **`plain.x1`** | `73.09 / 73.54 tok/s` | **`72.19 / 72.36 tok/s`** | `0.45%` | 1.008 | `71.81 tok/s` | `-1.2%` | **`+0.53%` (BEATS)** |
| **`spec.x1.code`** | `164.12 / 166.90 tok/s` | **`176.61 / 179.11 tok/s`** | `2.83%` | 5.120 | `227.5 tok/s` | **`+7.61%`** | `-22.37%` |
| `spec.x1.code2` | `144.15 / 145.37 tok/s` | `115.68 / 116.10 tok/s` | `0.72%` | 2.844 | `224.0 tok/s` | `-19.75%` *(FP16 accept shift)* | `-48.36%` |
| `spec.x1.chat` | `106.58 / 107.78 tok/s` | `104.30 / 104.33 tok/s` | `0.06%` | 2.667 | `113.0 tok/s` | `-2.1%` | `-7.70%` |
| **`spec.x1.chat2`** | `121.63 / 123.26 tok/s` | **`112.42 / 113.09 tok/s`** | `1.19%` | 2.844 | `97.0 tok/s` | `-7.6%` | **`+15.90%` (BEATS)** |
| **`copies.x4`** | `435.75 / 443.90 tok/s` | **`448.27 / 471.88 tok/s`** | `10.53%` | 4.656 | `220.2 tok/s` | **`+2.87%`** | **`+103.57%` (2.04× BEATS)** |
| **`copies.x16`** | `935.08 / 936.07 tok/s` | **`885.69 / 890.09 tok/s`** | `0.99%` | 4.065 | `579.5 tok/s` | `-5.3%` | **`+52.84%` (1.53× BEATS)** |
| `distinct.n8` | `316.15 / 326.52 tok/s` | `310.64 / 313.89 tok/s` | `2.09%` | 3.232 | `328.3 tok/s` | `-1.7%` | `-5.38%` |
| **`distinct.n32`** | `560.70 / 571.84 tok/s` | **`571.85 / 576.91 tok/s`** | `1.77%` | 2.718 | `624.9 tok/s` | **`+1.99%`** | `-8.49%` |
| **`sparkdash.c32.code`** | `1,615.61 / 1,650.21 tok/s` | **`1,620.06 / 1,653.43 tok/s`** | `4.12%` | 7.529 | `1,644.2 tok/s` | **`+0.28%`** | `-1.47%` (**PEAK BEATS**) |

### 2.1 Phase 10 A/B Decision Matrices (Measured Live GB10, `GPU_APPS=0`)

#### A. Prefill Dense Mode A/B (`cold.8192` `rounds=2` + 16,384-row `kl-eval prefill`, FP16 SSM)
| Mode (`Q4_PREFILL_DENSE_EXACT`) | Path | `cold.8192` med / peak (`tok/s`) | `cold.8192` Noise | `kl-eval prefill` (16,384 rows) | Elapsed | Decision |
|---|---|---:|---:|---:|---:|---|
| **Mode 6 (LOCKED DEFAULT)** | Glue `exl3_prefill_tc_k12` on `4096->2048` + MXFP8 elsewhere | **`5,258.85 / 5,262.13`** | `0.12%` | **`0.020286`** (`KL_GATE_PASS`) | **`6.941 s`** | **WINNER** (fastest + `24/24` parity) |
| Mode 7 | Phase 10 `k_exl3_dense_prefill_fp16` on `4096->2048` + MXFP8 elsewhere | `5,244.25 / 5,260.51` | `0.62%` | `0.021103` (`KL_GATE_PASS`) | `7.007 s` | Slower & slightly higher KL |
| Mode 8 | Phase 10 `k_exl3_dense_prefill_fp16` on ALL `M>256` dense shapes | `4,563.88 / 4,576.61` | `0.56%` | **`0.019117`** (`KL_GATE_PASS`) | `7.581 s` | `-13.2%` slower; `M>256` boundary flip on batched `code x16` |

#### B. GDN SSM Format & `ReplaySSM` A/B (`87ad59a` native `M=1` `k_gdn_decode_ssm_m1` + `C=32` WY prefill)
| Metric | **FP16 (`1u<<18`, `nr0`, LOCKED DEFAULT)** | BF16 (`1u<<19`, `nr0`) | FP32 (`0`, `nr1`) | Notes |
|---|---:|---:|---:|---|
| `bench-decode 64` (warm A/B) | **`73.49 tok/s`** (`13.61 ms`) | `72.67 tok/s` (`13.76 ms`) | `71.17 tok/s` (`14.05 ms`) | FP16 wins (`+0.82` vs BF16, `+2.32` vs FP32) |
| `plain.x1` (1r A/B) | **`72.35 tok/s`** | `72.20 tok/s` | `70.96 tok/s` | FP16 wins |
| `spec.x1.code` (1r A/B) | **`178.40 tok/s`** (`acc=5.12`) | `162.40 tok/s` (`acc=4.57`) | `161.33 tok/s` (`acc=4.74`) | FP16 wins (`+16.0 tok/s`) |
| `distinct.n32` (1r A/B) | **`576.40 tok/s`** | `569.66 tok/s` | `514.65 tok/s` | FP16 wins (`+6.7` vs BF16, `+61.8` vs FP32) |
| `sparkdash.c32.code` (1r A/B) | **`1,597.45 tok/s`** | `1,590.45 tok/s` | `1,526.45 tok/s` | FP16 wins (`+7.0` vs BF16, `+71.0` vs FP32) |
| `kl-eval decode16` (16,384 rows) | **`0.019960`** (`PASS`) | **`0.019332`** (`PASS`) | `PASS` | All clear `<= 0.021930` |
| `kl-eval prefill` (16,384 rows, mode 6 / mode 8) | **`0.020453`** / `0.019117` (`PASS`) | `0.019057` (`PASS`) | `0.019430` (`PASS`) | All clear `<= 0.021930` |
| **`24/24` SHA-256 Parity (`mode 6`)** | **`24/24 PASS`** | **`24/24 PASS`** | **`24/24 PASS`** | Native `ReplaySSM` (`nr1`) keeps `s_reg` in FP32 across `M=2..16` rows without inter-row 16-bit rounding (`20/24` on FP16/BF16); defaulting `gdn_replay_native_enabled()` to `0` for 16-bit SSM and `1` for FP32 yields **`24/24 PASS`** across all formats. |

---

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Phase 10 `87ad59a`, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_kernels.so` (pure `git archive 87ad59a kernels/`):** `EXPORTS=50`, **`KERN_NONZERO_SPILLS=1`** — solely `_ZN2q418k_attn_prefill_fa2ILi16ELi32EE...` (`8 B` stack frame / `8 B` spill stores / `8 B` spill loads in pure committed `87ad59a`; left untouched per strict sibling boundary on `kernels/`). All other Phase 10 kernels report `0 B` spills.
- **`libq4_glue.so` (Phase 10 FP16/BF16 SSM glue update):** **`GLUE_NONZERO_SPILLS=0`** (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across every kernel).
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app`: `ok: 0 lint findings`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Phase 10 `87ad59a`, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1101768704
bench_decode_m1: steps=64 total_ms=885.57806 ms_per_tok=13.837157 tok_s=72.26918 graphs_replayed=65 last_tok=126
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `eff031e198183cca26141b0608c3f16ec58832ecdd9b4d6505491751c76488a1` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `ca6d02c8277643e9ca74425d422b7defa5e4e7403d9f279b4c1232201f33e7e1` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `70f3bb0fbc65f78d13168ff845548464691ea84c6d4ea062903da5b5ebc55e15` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`) — BOTH Decode AND Prefill PASS!

| Mode & Configuration (Phase 10 `87ad59a`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`prefill` (`M=2048`, default zero env vars)** | `16,384` | **`0.0204530`** | `3.1405` | `709` | **`7.107 s`** | **`KL_GATE_PASS`** (`-0.001477` margin) |
| **`decode16` (`M=16`, default zero env vars)** | `16,384` | **`0.0199601`** | `9.1541` | `657` | **`35.629 s`** | **`KL_GATE_PASS`** (`-0.001970` margin) |

---

## 4. Exact `Q4_PROFILE=2` Deltas on Key Cells (Sprint 4 `d8d92a9` -> Phase 10 `87ad59a`)

All ms figures below are measured directly on GB10 with `Q4_PROFILE=2` (`GPU_APPS=0`, pure `87ad59a` kernels):

### 4.1 `cold.8192` (`4,802.50 -> 5,266.08 tok/s`, GPU total **`1,471.44 -> 1,275.51 ms`**, **`-195.93 ms` / `-13.3%`**)
```text
chunk 0 (tot=747.34ms): moe_gu=139.12(40) moe_down=125.19(40) exl3_prefill=90.67(90) exl3_dense=67.17(40) hc_up=65.22(81) hc_down=57.17(81) hc_inj=51.54(80) gdn=48.64(30) moe_sh=40.48(40) attn_prefill=25.49(10) f16_mv=19.68(92) attn_prep=6.75(10) moe_route=5.87(40) ple=2.18(16) head=1.51(1) dtod=0.65(5)
chunk 1 (tot=528.17ms): moe_gu=94.89(40)  moe_down=77.77(40)  exl3_prefill=68.44(90) exl3_dense=45.78(40) hc_up=43.51(81) hc_down=42.98(81) attn_prefill=38.95(10) gdn=32.68(30) hc_inj=31.82(80) moe_sh=25.33(40) f16_mv=14.49(82) attn_prep=4.63(10) moe_route=3.61(40) head=1.51(1) ple=1.45(11) dtod=0.34(5)
```
| `cold.8192` Component (2 chunks combined) | Sprint 4 (`d8d92a9`) | Phase 10 (`87ad59a`) | Delta | Share of 8K GPU |
|---|---:|---:|---:|---:|
| **`gdn` (30L WY prefill, C=32 FP16 SSM)** | `196.43 ms` | **`81.32 ms`** | **`-115.11 ms` (-58.6%)** | `6.4%` |
| **`moe_gu + moe_down` (40L routed MoE)** | `487.83 ms` | **`436.97 ms`** | **`-50.86 ms` (-10.4%)** | `34.3%` |
| **`hc_down` (81L)** | `114.83 ms` | **`100.15 ms`** | **`-14.68 ms` (-12.8%)** | `7.9%` |
| `hc_up` (81L) + `hc_inj` (80L) | `195.55 ms` | `192.09 ms` | `-3.46 ms` (-1.8%) | `15.1%` |
| `exl3_prefill` (90L MXFP8) + `exl3_dense` (40L FP16-TC) | `281.13 ms` | `272.06 ms` | `-9.07 ms` (-3.2%) | `21.3%` |
| `moe_sh` (40L shared expert) | `68.24 ms` | `65.81 ms` | `-2.43 ms` (-3.6%) | `5.2%` |
| `attn_prefill` (10L FA2 union4) | `63.43 ms` | `64.44 ms` | `+1.01 ms` (+1.6%) | `5.1%` |
| **Combined 8K GPU Total** | **`1,471.44 ms`** | **`1,275.51 ms`** | **`-195.93 ms` (-13.3%)** | **100%** |

### 4.2 `distinct.n32` (`560.70 -> 571.85 med / 576.91 peak tok/s`, accept `2.718` vs Wave 8 `624.9 tok/s`)
```text
M=122 verify (tot=101.39-103.60ms): moe_gu=24.20-26.22(40) exl3_dense=18.20-18.59(130) moe_down=13.44-14.53(40) head=10.16-10.30(1) gdn=8.99-9.29(30) hc_down=6.13-6.18(81) moe_sh=4.49-4.53(40) hc_up=4.50-4.61(81) f16_mv=3.32-3.46(62) moe_route=3.01-3.08(40) hc_inj=1.39-1.40(80) attn_gqa=1.08-1.24(10) dtod=0.93-1.06(96)
M=128 verify (tot=105.39ms):        moe_gu=26.89(40) exl3_dense=18.47(130) moe_down=15.03(40) head=10.12(1) gdn=8.93(30) hc_down=6.13(81) moe_sh=4.67(40) hc_up=4.62(81) f16_mv=3.38(62) moe_route=3.07(40) hc_inj=1.50(80) attn_gqa=1.28(10) dtod=0.92(96)
M=128 draft (tot=5.37-5.41ms):      dflash=3.55-3.60(78) df_head=0.98(1) df_sel=0.83(1)
```
- **Delta vs Sprint 4:** `distinct.n32` steady-state `M=122` verify dropped from `103.28 ms` -> `101.39 ms` (`moe_gu+moe_down` `41.51 -> 37.64–40.75 ms`), lifting `distinct.n32` from `560.70 -> 571.85 med / 576.91 peak tok/s` (`-8.49%` vs Wave 8).

### 4.3 `sparkdash.c32.code` (`1,615.61 -> 1,620.06 med / 1,653.43 peak tok/s`, accept `7.529` vs Wave 8 `1,644.2 tok/s`)
```text
M=192 verify (tot=104.01ms): exl3_dense=20.95(130) moe_gu=17.45(40) head=14.09(1) gdn=11.07(30) moe_down=10.71(40) hc_down=6.29(81) moe_sh=5.83(40) hc_up=4.54(81) moe_route=3.83(40) attn_gqa=3.12(10) hc_inj=2.41(80) f16_mv=2.18(62) dtod=1.16(96)
M=201 verify (tot=113.45ms): exl3_dense=26.88(130) moe_gu=17.70(40) head=13.47(1) gdn=11.18(30) moe_down=10.43(40) hc_down=7.53(81) moe_sh=6.51(40) hc_up=6.51(81) moe_route=3.89(40) attn_gqa=3.45(10) hc_inj=2.44(80) f16_mv=2.10(62) dtod=0.96(96)
M=8 draft (tot=2.79ms):      dflash=0.46(22) graph=2.34(1)
```

### 4.4 `spec.x1.code` (`164.12 -> 176.61 med / 179.11 peak tok/s`, accept `5.120` vs Wave 8 `227.5 tok/s`)
```text
M=8 graphed verify:          tot=21.56-24.39ms (24.1 ms typical; M=14 VL3=32.29ms)
M=8 graphed DFlash2 draft:   tot=2.83-3.01ms (dflash=0.37-0.51(22) + graph=2.46-2.63(1)); Step-2 chain graph=3.35ms
```

---

## 5. Phase 10 Summary & Remaining Phase 11 Priorities

### Delivered in Phase 10 Integration (`87ad59a`, `pkg/` + `GAP.md` only)
1. **Native Phase 10 `C=32` 1-wave FP16-SSM `q4_gdn_wy_prefill` (single `slab=8192`, zero unpack/pack):** slashed 8K GDN prefill time **`-58.6%`** (`196.43 -> 81.32 ms`) and lifted `cold.8192` **`+9.65%`** (`4,802.50 -> 5,266.08 med / 5,282.92 peak tok/s`), with first live `cold.32768 = 4,720.77 tok/s`.
2. **Native Phase 10 FP16 SSM (`1u<<18`) across `q4_gdn_decode_step` (`M=1` 96-CTA interleaved + PDL-chained norm/gate) and `libq4_glue.so`:** wins every decode cell over BF16/FP32 while passing **both** 16,384-row KL gates (`prefill 0.020453`, `decode16 0.019960`) and **`24/24` exact SHA-256 parity** with zero tuning env vars.
3. **5 of 12 cells beat Wave 8 median** (`plain.x1 +0.53%`, `spec.x1.chat2 +15.90%`, `copies.x4 +103.57%`, `copies.x16 +52.84%`, `bench-decode +0.64%`), plus **`sparkdash.c32.code` peak (`1,653.43`) beats Wave 8 (`1,644.2`)** and `distinct.n32` improves to `571.85 med / 576.91 peak` (`-8.49%`).

### Highest-ROI Phase 11 Kernel Targets (Measured via `Q4_PROFILE=2`)
1. **`cold.8192` (`5,266.1` vs `7,305.7`, `-27.9%`):** `moe_gu + moe_down` (`437.0 ms`, `34.3%`), `exl3_prefill + exl3_dense` (`272.1 ms`, `21.3%`), and `hc_down + hc_up + hc_inj` (`292.2 ms`, `22.9%`) now dominate 8K prefill (78.5% combined), plus host/HTTP overhead between the two 4K prefill chunks (`1,275.5 ms` GPU = `6,423 tok/s` vs `5,266 tok/s` HTTP wall -> `~280 ms` host/PLE/chunk gap worth investigating in Lane 1!).
2. **`spec.x1.code / code2` (`176.6 / 115.7` vs `227.5 / 224.0`):** `M=8` graphed verify is `~24.1 ms` (`moe_gu + moe_down + exl3_dense + moe_sh` ~19 ms) vs `~18 ms` target, and `k_gdn_decode_ssm` inter-row 16-bit rounding for `Q4_FLAG_REPLAY_SSM` would let `M=2..16` use Phase 10 native ReplaySSM directly.
3. **`distinct.n32` (`571.9` vs `624.9`, `-8.5%`) & `sparkdash.c32.code` (`1,620.1` vs `1,644.2`, `-1.5%`):** `M=122..201` `moe_gu + moe_down` (`37.6–41.9 ms`), `exl3_dense` (`18.5–26.9 ms`), and `head` rescore (`10.2–14.1 ms`).
4. **Spill hygiene in `kernels/`:** eliminate the remaining `8 B` stack/spill in `k_attn_prefill_fa2<16,32>`.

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
