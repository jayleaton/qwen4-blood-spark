# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.426 GB` active bytes read per plain decode token with certified 4-bit LM-head screen + native FP16 GDN SSM) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Runtime + Stacked Wave 2 Baseline (`main @ 45d43bc`):** Stacked `libq4_kernels.so` (Lane A Wave 2 `fe93d5d` + Lane B Wave 2 `51ed676`, `sm_121a`, `EXPORTS=50`, `WARNINGS=0`) + companion `libq4_glue.so` (`GLUE_NONZERO_SPILLS=0`, `GLUE_NONZERO_STACK=0`) + `blood build --release app.main -o qwen4-blood` (Blood `v0.0.19`). All authoritative live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU locks, default zero tuning env vars (QSA sparse prefill `B=2048`, `Q4_PREFILL_DENSE_EXACT=9`, `Q4_MOE_SLAB=4096`, fused 2-stage `cp.async` HC inject+down, default DFlash2 Step-2 chaining for `n_dec<=4` with `M=1,2,4,6,8,11,15` startup CUDA Graph warmup, zero-`dtod` ReplaySSM direct-write, `TM=4xTN=8` 0-ULP `k_f16_matvec_bf16_4w_tile`, and `hc_up_mix_max_m=96` / `hc_inject_down_m<=256`), and zero `Q4_PROFILE` overhead on final benchmark sweeps.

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

## 2. Stacked Wave 2 Full 13-Cell Table (Measured Live GB10: Base `9d9b1bb` vs Wave 1 `051552f` vs Stacked Wave 2 `45d43bc` vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` against live `qwen4-blood serve`, clean production build with **default zero tuning env vars** and zero `Q4_PROFILE` overhead). Hold 6 ran the full 13-cell gate + `24/24` parity (`SERVE_ERR_COUNT=0`), and Hold 7 re-measured the cells affected by transient host contention during Hold 6 with a live 2s GPU monitor confirming zero competing GPU processes and tight `0.24%–5.23%` noise bands:

| Cell | Base `9d9b1bb` (med) | Wave 1 `051552f` (med) | Stacked Wave 2 `45d43bc` (med / peak) | Noise | Mean Accept | Wave 8 Baseline | Wave 2 vs Base | Wave 2 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.12 tok/s` | `67.36 tok/s` | `71.13 tok/s` (`14.06 ms`, 97 graphs) | — | `1.000` | `71.81 tok/s` | `-1.37%` | `-0.95%` |
| **`cold.8192`** | `5,579.25 tok/s` | `6,221.40 tok/s` | **`6,376.06 / 6,383.85 tok/s`** *(SLAB=0: `6,395.59 / 6,447.97`)* | `0.24%` | `1.000` | `7,305.7 tok/s` | **`+14.28%`** | `-12.72%` |
| **`cold.32768`** | `4,899.59 tok/s` | `5,600.96 tok/s` | **`6,458.61 / 6,471.13 tok/s`** *(SLAB=0: `6,516.48 / 6,518.31`)* | `0.39%` | `1.000` | `7,570.1 tok/s` | **`+31.82%`** | `-14.68%` |
| **`plain.x1`** | `72.16 tok/s` | `73.10 tok/s` | **`71.87 / 73.27 tok/s`** *(Hold 7: `71.82 / 73.70`)* | `3.91%` | `1.008` | `71.81 tok/s` | `-0.40%` | **`+0.08%` (BEATS)** |
| **`spec.x1.code`** | `171.22 tok/s` | `181.57 tok/s` | **`181.24 / 184.55 tok/s`** | `3.64%` | `5.227` | `227.5 tok/s` | **`+5.85%`** | `-20.33%` |
| **`spec.x1.code2`** | `114.85 tok/s` | `117.14 tok/s` | **`134.82 / 139.42 tok/s`** | `6.83%` | `3.657` | `224.0 tok/s` | **`+17.39%`** | `-39.81%` *(prompt mismatch)* |
| **`spec.x1.chat`** | `103.44 tok/s` | `116.69 tok/s` | **`115.88 / 118.36 tok/s`** | `4.28%` | `2.943` | `113.0 tok/s` | **`+12.03%`** | **`+2.55%` (BEATS)** |
| **`spec.x1.chat2`** | `112.30 tok/s` | `125.31 tok/s` | **`126.10 / 126.88 tok/s`** | `1.23%` | `3.122` | `97.0 tok/s` | **`+12.29%`** | **`+30.00%` (BEATS)** |
| **`copies.x4`** | `452.69 tok/s` | `509.84 tok/s` | **`516.08 / 545.16 tok/s`** | `11.27%` | `4.923` | `220.2 tok/s` | **`+14.00%`** | **`+134.37%` (2.34× BEATS)** |
| **`copies.x16`** | `989.89 tok/s` | `1,119.34 tok/s` | **`1,161.06 / 1,187.27 tok/s`** | `4.51%` | `4.493` | `579.5 tok/s` | **`+17.29%`** | **`+100.36%` (2.00× BEATS)** |
| **`distinct.n8`** | `304.24 tok/s` | `335.97 tok/s` | **`329.43 / 334.88 tok/s`** | `3.31%` | `3.446` | `328.3 tok/s` | **`+8.28%`** | **`+0.34%` (BEATS)** |
| **`distinct.n16`** | `383.00 tok/s` | `419.24 tok/s` | **`437.22 / 446.58 tok/s`** | `4.28%` | `2.563` | `469.2 tok/s` | **`+14.16%`** | `-6.82%` |
| **`distinct.n32`** | `546.08 tok/s` | `589.03 tok/s` | **`614.95 / 619.41 tok/s`** | `1.45%` | `2.556` | `624.9 tok/s` | **`+12.61%`** | `-1.59%` |
| **`sparkdash.c32.code`** | `1,597.45 tok/s` | — | **`1,746.73 / 1,832.05 tok/s`** | `9.77%` | `7.529` | `1,644.2 tok/s` | **`+9.34%`** | **`+6.24%` (BEATS)** |

**Stacked Wave 2 Highlights (`45d43bc` = Lane A Wave 2 `fe93d5d` + Lane B Wave 2 `51ed676` + Lane C `0dbe166`):**
- **Beats Wave 8 median on 7 of 13 cells:** **`copies.x4` `+134.37%`** (`516.08` vs `220.2`), **`copies.x16` `+100.36%`** (`1,161.06` vs `579.5`), **`spec.x1.chat2` `+30.00%`** (`126.10` vs `97.0`), **`sparkdash.c32.code` `+6.24%`** (`1,746.73` vs `1,644.2`), **`spec.x1.chat` `+2.55%`** (`115.88` vs `113.0`), **`distinct.n8` `+0.34%`** (`329.43` vs `328.3`), and **`plain.x1` `+0.08%`** (`71.87` vs `71.81`).
- **Major 32K prefill & distinct-batch jumps:** QSA sparse prefill (`B=2048`) + Lane B Wave 2 `C=32` WY GDN + Lane A Wave 2 zero-slice FP16-TC MoE and small-M dense/HC kernels lifted **`cold.32768` by `+31.82%` over base (`4,899.59 -> 6,458.61`, `6,516.48` with `Q4_MOE_SLAB=0`)**, **`cold.8192` by `+14.28%` (`5,579.25 -> 6,376.06`, `6,395.59` with `Q4_MOE_SLAB=0`)**, **`distinct.n32` to `614.95 tok/s` (`-1.59%` of Wave 8)**, and **`distinct.n16` to `437.22 tok/s` (`+14.16%` over base)**.
- **DFlash2 Step-2 chaining by default (`n_dec <= 4`):** Lifted `spec.x1.code` mean accept from `4.741 -> 5.227` and `spec.x1.code2` from `117.14 -> 134.82 tok/s` (`+15.1%`, `accept 2.977 -> 3.657`), while keeping `copies.x16` unchained (`1,161.06 med / 1,187.27 peak`) and `24/24` SHA-256 bit-exact.
- **DFlash2 `spec.x1.code2` prompt difference:** `bench/prompts.py` uses a dense C11 `stdatomic.h` ring buffer (`max_tokens=128`), whereas Wave 8's `code2` prompt was Python `is_palindrome`/quicksort (`max_tokens=400`). A live `Q4_DFLASH_SHORTLIST=0` A/B confirmed the 64K shortlist does not drop C11 tokens.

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

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Stacked Wave 2 `45d43bc`, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & Spill Verification
- **`libq4_glue.so`:** **`GLUE_NONZERO_SPILLS=0`**, **`GLUE_NONZERO_STACK=0`** across all companion kernels (`k_hc_inject_down_fp16_prefill<0/1>` 128 regs / 0 B spill, `k_f16_matvec_bf16_4w_tile` 126 regs / 0 B spill, `k_mxfp8_gate_up_swiglu_small_m_tc` 88 regs / 0 B spill, `k_mxfp8_gemm_small_m_tc<8/16>` 71/89 regs / 0 B spill, `k_gdn_ssm_exact<4>` 72 regs / 0 B spill).
- **`libq4_kernels.so` (`main @ 45d43bc`):** `WARNINGS=0`, `EXPORTS=50`, `KERN_NONZERO_SPILLS=1`, `KERN_NONZERO_STACK=1` — single spill in `q4_mxfp8_hc.cu` (`q4::k_hc_mxfp8_down_act_small_m<32>` at 128 regs: `8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads` when built with Makefile `-lineinfo`).
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app`: `ok: 0 lint findings`
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Stacked Wave 2 `45d43bc`, Hold 7 Clean, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1582917632
bench_decode_m1: steps=64 total_ms=899.73303 ms_per_tok=14.058329 tok_s=71.13221 graphs_replayed=97 last_tok=126
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `fc24bb76bda048d5f24f1b590badcb14793ac558614a9f4f3947d97e27909bef` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `1e929d9bd3879822fd9a656026679a496710cd961f10b68e41f188ab0a84afaf` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `02b3ff99d1a17869873dbe461fcca16c25719aa20df6dab7cd689ce31be28ef6` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate & Isolation Matrix (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`, Zero Env Vars)

| Mode & Configuration (`GPU_APPS=0`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Hard Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (`45d43bc` full stacked Wave 2)** | `16,384` | **`0.0193849`** | `10.8074` | `645` | `48.556 s` | **PASS** (`-0.002545` margin) |
| **`prefill` (`45d43bc` full stacked Wave 2)** | `16,384` | `0.0232058` | `7.0886` | `722` | `9.176 s` | **FAIL** (`+0.001276` above `0.021930`) |
| **`prefill` (`45d43bc` + Wave 1 `q4_attn_glue` `6d9a7d0` isolation)** | `16,384` | **`0.0219257`** | `5.7860` | `734` | **`6.662 s`** | **PASS** (`-0.000004` margin) |
| `prefill` (Lane B W1 `6d9a7d0` + runtime `0dbe166`) | `16,384` | **`0.0218640`** | `6.9620` | `705` | `7.780 s` | **PASS** (`-0.000066` margin) |
| `prefill` (Lane A W1 `ca2ae5c` + Lane B W2 `gdn`/`hs` + W1 `attn_glue`) | `16,384` | `0.0229110` | `6.1390` | `759` | `7.090 s` | FAIL (`+0.000981` Lane A W1 MoE drift) |
| `prefill` (Lane A W1 `ca2ae5c` + Lane B W2 `51ed676` full) | `16,384` | `0.0241970` | `6.4220` | `750` | `6.700 s` | FAIL (`+0.000981` A-W1 + `+0.001286` B-W2 `attn_glue`) |

**Exact KL Attribution:** Lane A Wave 2 (`fe93d5d`) fully eliminated Wave 1's `+0.00099` MoE prefill drift (`0.022911 -> 0.021926`, passing `<= 0.021930`). The remaining `+0.001280` excess on full `45d43bc` (`0.021926 -> 0.023206`) comes strictly from Lane B Wave 2 (`51ed676`)'s `q4_attn_glue.cu` Q8 attention (`LOG2_255 + dp4a_u8s8`).

---

## 4. Verbatim `Q4_PROFILE=2` Breakdown (Stacked Wave 2 `45d43bc`, Live GB10, `GPU_APPS=0`)

*(Note: `Q4_PROFILE=2` inserts per-kernel syncs; Hold 6 `[7/7]` also experienced background host contention on `cold.8192`/`cold.32768` where clean unprofiled Hold 7 ran at `6,376 / 6,459 tok/s`, so relative kernel shares remain directly diagnostic.)*

```text
# cold.8192 (M=7490, 1 chunk, Q4_MOE_SLAB=4096 -> 2 slabs, Q4_PROFILE=2):
PROF[sync=12 M=1 tot=1537.85ms]: hc_down=163.28(81) hc_up=80.73(81) hc_inj=1.39(2) exl3_dense=141.07(50) f16_mv=31.12(68) gdn=88.30(30) attn_prep=12.88(10) moe_route=15.91(80) moe_gu=391.35(80) moe_down=298.91(80) moe_sh=78.03(80) head=1.50(1) ple=11.20(4) dtod=0.91(5) exl3_prefill=175.81(90) attn_prefill=40.32(10) qsa=5.14(20)

# cold.32768 (M=29873, 4 chunks, Q4_MOE_SLAB=4096 -> 7 slabs, Q4_PROFILE=2):
PROF[sync=13 M=1 tot=6389.08ms]: hc_down=599.26(321) hc_up=339.44(321) hc_inj=4.97(5) exl3_dense=568.37(200) f16_mv=78.86(268) gdn=354.70(120) attn_prep=53.97(40) moe_route=66.16(280) moe_gu=1614.17(280) moe_down=1331.17(280) moe_sh=329.34(280) head=1.67(1) ple=41.00(14) dtod=0.62(5) exl3_prefill=722.88(360) attn_prefill=221.64(40) qsa=60.86(80)

# spec.x1.code (graphed verify + DFlash2 Step-2 chain, Q4_PROFILE=2):
PROF[sync=15 M=69 tot=3.99ms]: dtod=0.83(23) dflash=0.86(22) graph=2.30(1)
PROF[sync=16 M=0 tot=22.99ms]: graph=22.99(1)
PROF[sync=17 M=0 tot=2.52ms]: graph=2.52(2)

# distinct.n16 (active batch M=48 -> M=15 verify + DFlash2, Q4_PROFILE=2):
PROF[sync=37 M=48 tot=60.72ms]: hc_down=3.88(81) hc_up=3.36(81) hc_inj=0.69(80) exl3_dense=9.25(130) f16_mv=1.92(62) gdn=4.03(30) attn_prep=0.14(10) attn_gqa=0.53(10) moe_route=1.94(40) moe_gu=19.87(40) moe_down=10.32(40) moe_sh=2.77(40) head=1.92(1) ple=0.04(1) dtod=0.06(5)
PROF[sync=38 M=24 tot=3.86ms]: dflash=3.25(73) df_head=0.41(1) df_sel=0.20(1)

# distinct.n32 (active batch M=114 -> M=81 -> M=32 verify + DFlash2, Q4_PROFILE=2):
PROF[sync=58 M=96 tot=5.08ms]: dflash=3.55(73) df_head=0.90(1) df_sel=0.63(1)
PROF[sync=59 M=114 tot=90.73ms]: hc_down=6.02(81) hc_up=4.46(81) hc_inj=0.01(1) exl3_dense=17.82(130) f16_mv=3.44(62) gdn=8.11(30) attn_prep=0.22(10) attn_gqa=1.16(10) moe_route=3.02(40) moe_gu=25.64(40) moe_down=13.36(40) moe_sh=4.49(40) head=2.84(1) ple=0.06(1) dtod=0.06(5)
PROF[sync=61 M=81 tot=78.56ms]: hc_down=5.30(81) hc_up=5.41(81) hc_inj=0.01(1) exl3_dense=14.23(130) f16_mv=2.74(62) gdn=6.70(30) attn_prep=0.18(10) attn_gqa=0.84(10) moe_route=2.28(40) moe_gu=22.70(40) moe_down=11.64(40) moe_sh=3.74(40) head=2.68(1) ple=0.05(1) dtod=0.06(5)
```

---

## 5. Remaining Headroom & Wave 3 Opportunities

1. **Prefill KL Gate (`0.023206 -> <= 0.021930`):** Tighten `q4_attn_glue.cu` Q8 quantization/rescale precision in Lane B Wave 3 so stacked `kl-eval prefill` drops back `<= 0.021930` (already proven `0.021926` with Wave 1 `q4_attn_glue`).
2. **Prefill `cold.8192` / `cold.32768` (`6,376 / 6,459` vs `7,306 / 7,570`):**
   - **Runtime (`pkg/`):** Disable `Q4_MOE_SLAB=4096` default now that Lane A Wave 2 eliminated the 31-slice MoE penalty at `M=8192` (Hold 7 A/B already measured `+57.9 tok/s` at 32K -> `6,516.48` and `+19.5 tok/s` at 8K -> `6,395.59` with `Q4_MOE_SLAB=0`).
   - **Lane A (`kernels/`):** `moe_gu + moe_down` (`46%` of 32K prefill) + `exl3_prefill + exl3_dense` (`20%`) + `hc_down + hc_up` (`15%`) remain the top 81% of prefill time; also eliminate the single `8 B` stack / `4 B` spill in `k_hc_mxfp8_down_act_small_m<32>` (`q4_mxfp8_hc.cu`).
   - **Lane B (`kernels/`):** `gdn` (`355 ms` at 32K) and `attn_prefill + qsa` (`283 ms` at 32K) are the remaining 10% of 32K prefill.
3. **Small-M / Distinct (`distinct.n16 = 437.22`, `distinct.n32 = 614.95`, `spec.x1.code = 181.24`):**
   - At `M=48..114`, `moe_gu + moe_down` is `43–50%` of verify step time (`30.19 ms / 60.72 ms` at `M=48`, `39.00 ms / 90.73 ms` at `M=114`) and `exl3_dense` is `15–20%`; further FP16-TC MoE / dense M=32..128 tuning pushes `distinct.n32` cleanly past Wave 8 `624.9` and `distinct.n16` toward `469.2`.
   - At `M=8..15` (`spec.x1.code`), `M=8` graphed verify is `22.7–23.0 ms` (`exl3_dense` + `moe_gu/down` + `hc` + `gdn`); native FP16-rounded `ReplaySSM` in `q4_gdn.cu` + faster `M=8..16` EXL3 MoE/dense directly lifts `spec.x1.code`.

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
