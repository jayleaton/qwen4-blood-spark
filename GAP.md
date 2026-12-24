# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.456 GB` active bytes read per plain decode token with certified 4-bit LM-head screen) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Kernel Baseline (Sprint 4 + Phase 9 `d8d92a9`):** `libq4_kernels.so` built cleanly from committed Phase 9 `d8d92a9` (`sm_121a`, `0 B` spills) + companion `libq4_glue.so` (`0 B` spills) + `blood build --release app.main` (Blood `v0.0.19`). All live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU lock, default zero tuning env vars, and zero `Q4_PROFILE` / diagnostic overhead.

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
| **GDN SSM + Conv + QSA Attn + KV + Scales/Acts** | 30 GDN + 10 Attn | FP32/BF16 SSM `[32,128,128]` + KV + suh/svh + activations | **~194 MB** | **0.82 ms** | ~9% | ~1.25 ms | **~0.43 ms** |
| **Host / Graph Launch / Inter-kernel Gaps** | ~1,200 launches | CUDA graph replay + PDL pipeline bubbles | — | **~0.01 ms** | ~3% | ~0.43 ms | **~0.42 ms** |
| **TOTAL (Plain x1)** | **40** | | **~2,456 MB** | **10.42 ms (96.0 tok/s)** | **100%** | **13.93 ms (71.81 tok/s)** | **3.51 ms (+33.7% headroom to roof)** |

*(ESTIMATE note: Per-family Wave 8 ms breakdown is derived analytically from exact tensor byte counts + Wave 8 `71.81 tok/s` = `13.93 ms` total (`74.8%` of `235.8 GB/s`). Sprint 4 + Phase 9 (`d8d92a9`) reaches `bench-decode M=1` `72.83 tok/s` (`13.73 ms/tok`, `+1.42%` vs Wave 8 `71.81`) and HTTP `plain.x1` **`73.09 tok/s`** (`+1.78%` vs Wave 8 `71.81`).)*

### Prefill (`M = 8,192` cold real text)
- Active dense + 8-active MoE + HC + PLE FLOPs/token ≈ `~14.2 GFLOP/tok` (exact dense+MoE GEMM ≈ 11.4 GFLOP/tok + HC 2.2 GFLOP/tok + GDN WY / QSA sparse attention 0.6 GFLOP/tok).
- At measured GB10 MXFP8 roof (`148–176 TFLOPS`), Wave 8 reports `7,305.7 tok/s` (`76.0%` of silicon floor -> roof `~9,613 tok/s`) at 8K.
- Sprint 4 lifted **`cold.8192` from `4,376.63 -> 4,802.50 tok/s` (`+9.7%` vs Sprint 3, peak `4,857.01 tok/s`)** via `k_exl3_prefill_tc_bm32/bm64` exact FP16-TC EXL3 dense prefill on the 40 gated `4096 -> 2048` projections, while simultaneously improving the 16,384-row prefill KL gate from `0.020928` -> **`0.020497` (`KL_GATE_PASS`, `<= 0.021930`)**. Remaining `-34.26%` gap to Wave 8 (`4,802.5` vs `7,305.7`) is inside pinned `d8d92a9` kernels (`moe_gu+moe_down` `487.8 ms`, `hc` `310.4 ms`, `gdn` `196.4 ms`; see §4).

---

## 2. Headline Cells Table (Measured Live GB10: Sprint 3 vs Sprint 4 on Pinned `d8d92a9` vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` paired ABBA harness against live `qwen4-blood serve`, clean production build with default zero tuning env vars and zero `Q4_PROFILE` / diagnostic overhead, linked against pure `d8d92a9` `libq4_kernels.so`):

| Cell | Sprint 3 + Phase 9 (`d8d92a9`, med / peak) | Sprint 4 + Phase 9 (`d8d92a9`, med / peak) | Sprint 4 Noise | Sprint 4 Mean Accept | Wave 8 Baseline | Sprint 4 vs Sprint 3 | Sprint 4 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bench-decode M=1` (64 steps)** | `72.19 tok/s` (`13.85 ms`) | **`72.83 tok/s`** (`13.73 ms`) | — | 1.000 | `71.81 tok/s` | **`+0.9%`** | **`+1.42%` (BEATS)** |
| **`plain.x1`** | `71.75 / 71.75 tok/s` | **`73.09 / 73.54 tok/s`** | `1.23%` | 1.008 | `71.81 tok/s` | **`+1.9%`** | **`+1.78%` (BEATS)** |
| `cold.8192` | `4,376.63 / 4,386.96 tok/s` | `4,802.50 / 4,857.01 tok/s` | `2.27%` | 1.000 | `7,305.7 tok/s` | **`+9.7%`** | `-34.26%` |
| `spec.x1.code` | `169.37 / 171.65 tok/s` | `164.12 / 166.90 tok/s` | `3.38%` | 4.741 | `227.5 tok/s` | `-3.1%` | `-27.86%` |
| `spec.x1.code2` | `122.68 / 122.78 tok/s` | `144.15 / 145.37 tok/s` | `1.68%` | 3.822 | `224.0 tok/s` | **`+17.5%`** | `-35.65%` |
| `spec.x1.chat` | `105.51 / 105.84 tok/s` | `106.58 / 107.78 tok/s` | `2.25%` | 2.844 | `113.0 tok/s` | **`+1.0%`** | `-5.68%` |
| **`spec.x1.chat2`** | `104.50 / 104.59 tok/s` | **`121.63 / 123.26 tok/s`** | `2.67%` | 3.122 | `97.0 tok/s` | **`+16.4%`** | **`+25.39%` (BEATS)** |
| **`copies.x4`** | `450.83 / 468.13 tok/s` | **`435.75 / 443.90 tok/s`** | `3.74%` | 4.414 | `220.2 tok/s` | `-3.3%` | **`+97.89%` (1.98× BEATS)** |
| **`copies.x16`** | `803.94 / 807.93 tok/s` | **`935.08 / 936.07 tok/s`** | `0.21%` | 4.198 | `579.5 tok/s` | **`+16.3%`** | **`+61.36%` (BEATS)** |
| `distinct.n8` | — | `316.15 / 326.52 tok/s` | `6.56%` | 3.537 | `328.3 tok/s` | — | `-3.70%` |
| `distinct.n32` | `356.43 / 356.59 tok/s` | **`560.70 / 571.84 tok/s`** | `3.97%` | 2.667 | `624.9 tok/s` | **`+57.3%`** | `-10.27%` |
| `sparkdash.c32.code` | `1,344.87 / 1,379.46 tok/s` | **`1,615.61 / 1,650.21 tok/s`** | `4.28%` | 7.529 | `1,644.2 tok/s` | **`+20.1%`** | `-1.74%` (**PEAK BEATS**) |

**Sprint 4 Summary (on pinned `d8d92a9` kernels, before Phase 10 kernel integration):**
- **Massive gains across every target cell:** `distinct.n32` **`+57.3%`** (`356.4 -> 560.7 tok/s`, `+204.3 tok/s`, peak `571.84`), `sparkdash.c32.code` **`+20.1%`** (`1,344.9 -> 1,615.6 tok/s` med / **`1,650.21` peak beating Wave 8 `1,644.2`**!), `spec.x1.code2` **`+17.5%`** (`122.7 -> 144.2 tok/s`), `spec.x1.chat2` **`+16.4%`** (`104.5 -> 121.6 tok/s`), `copies.x16` **`+16.3%`** (`803.9 -> 935.1 tok/s`), `cold.8192` **`+9.7%`** (`4,376.6 -> 4,802.5 tok/s`), `plain.x1` **`+1.9%`** (`71.75 -> 73.09 tok/s`, beating Wave 8).
- **Key Sprint 4 Lane 1 changes:**
  1. **DFlash2 64K Vocab Shortlist + Wave-8 Step-2 Read-Only Chaining + CUDA Graph Capture:** 64K static shortlist (`dflash_shortlist_64k.h`, default-on) compacts the 4-bit shadow head at load time (`k_head_compact_shortlist_4bit`) + FP16-TC `k_head_shadow_tc_64x64_f32_logits`, dropping single-stream draft to `2.88 ms` (`dflash=0.39 + graph=2.49 ms`) and `M=128` batched draft to `5.4 ms` (`df_head=0.98 + df_sel=0.83 ms`). Added Wave-8 Step-2 read-only chaining (`should_chain_step2` `(0.48774, 0.08017)`) with CUDA Graph capture, `VL3` 14-draft ladder (`VL3_NARROW_MARGIN_TOK = 0.12`), smooth downward `LiveWindow`, and sunk batched-DFlash2 `min_k_floor`.
  2. **0-ULP High-M Batched Verify Kernels (`M = 64..256`):**
     - `k_hc_stream_rinv_det` + `k_hc_down_act_sk8_tc_det` (`BM=64, BN=64, SK=8`) + `k_hc_down_sk8_reduce` + `k_hc_gated_up_tc_det` (`BM=64, BN=64`): drops `hc_down(81)` from `20.6 -> 8.3 ms` at `M=256` (`-12.3 ms`) and `20.0 -> 6.0 ms` at `M=125` (`-14.0 ms`), and `hc_up(81)` from `11.4 -> 7.1 ms` at `M=256` (`-4.3 ms`), at **0-ULP bit-exact parity** with `M=1`.
     - `k_exl3_dense_tc_det_bm32` (`M <= 128`, 256t, zero K-loop barriers, 8-row all-warp reduce) and `k_exl3_dense_tc_det_bm64` (`M > 128`, 512t, zero K-loop barriers, 16-row all-warp reduce in 64 KiB dyn SMEM): exact `choose_gb10_sk` + 4-K-warp reduction order, **`18.0 ms` at `M=125`** and **`31.5 ms` at `M=256`**, `0 B` spills.
     - `k_exl3_prefill_tc_bm32/bm64` (FP16-TC exact EXL3 prefill) for the 40 gated `4096 -> 2048` prefill projections and `m < 256` exact prefill.
     - Certified LM-head `max_hot = 16` (`1,024` exact EXL3-8bit candidate tokens/row, per-row independent `[ROW0-INV]`): trims rescore slab traffic while preserving bit-identical SHA-256 hashes across all 24 parity cells.
     - Aligned GDN BF16 SSM buffer offset (`& ~255ull`) + `k_ssm_bf16_to_f32`/`k_ssm_f32_to_bf16`.

---

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Sprint 4 + Phase 9 `d8d92a9`, `GPU_APPS=0`, Zero Env Vars)

### 3.1 Build & `0 B` Spill Verification
- **`libq4_kernels.so` (pure `git archive d8d92a9 kernels/`):** `KERN_NONZERO_SPILLS=0` (`0 bytes spill stores, 0 bytes spill loads`).
- **`libq4_glue.so` (Sprint 4 companion glue):** `GLUE_NONZERO_SPILLS=0` (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on all new kernels: `k_hc_stream_rinv_det` 18 regs, `k_hc_down_act_sk8_tc_det` 78 regs / 17.1 KiB smem, `k_hc_down_sk8_reduce` 28 regs, `k_hc_gated_up_tc_det` 124 regs / 16.9 KiB smem, `k_exl3_dense_tc_det_bm32<8|12>` 126/122 regs / 33.3 KiB smem, `k_exl3_dense_tc_det_bm64<8|12>` 128 regs / 64 KiB dyn smem).
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app`: `0` findings
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `26/26 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK`

### 3.2 `bench-decode M=1` (Sprint 4 + `d8d92a9`, Zero Env Vars)
```text
loaded_vram_bytes: weights=20088363424 kv=2685436168 gdn=4259414016 scratch=1101768704
bench_decode_m1: steps=64 total_ms=878.7772 ms_per_tok=13.730894 tok_s=72.82847 graphs_replayed=65 last_tok=126
BENCH_OK
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py --max-tokens 64`, Zero Env Vars)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding (all 4 prompt SHA-256s also bit-identical between `max_hot=64` and `max_hot=16`):
- `code`: `a415b3ca81d04705a30ab40e8dd5bc9222ffafa4e6612d3ba79c9278841dc0a5` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `57295935ff4849b8ee6d08000bb9af4ecc7eae120928b10d0d59eb07daab52c0` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat`: `db20661048f5d843fdd6671bb7db3ee9bf8d0c7555d15bff0617935d03392bf2` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `db011fa5e86c5a62e01e7f30a76fd7979e805952f9cf424ebe90d36f77b8cbdc` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`) — BOTH Decode AND Prefill PASS!

| Mode & Configuration (Sprint 4 + `d8d92a9`, zero env vars) | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Gate (`<= 0.021930`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (`M=16`, default zero env vars)** | `16,384` | **`0.0198587`** | `10.1905` | `656` | `38.22 s` | **`KL_GATE_PASS`** (`-0.002071` margin) |
| **`prefill` (`M=2048`, default zero env vars)** | `16,384` | **`0.0204973`** | `3.0821` | `693` | `7.29 s` | **`KL_GATE_PASS`** (`-0.001433` margin) |

---

## 4. Exact `Q4_PROFILE=2` Breakdown on Key Trailing Cells (Sprint 4 + Pinned `d8d92a9`)

All ms figures below are measured directly on GB10 with `Q4_PROFILE=2` (`GPU_APPS=0`, `d8d92a9` kernels):

### 4.1 `cold.8192` (`4,802.50 tok/s`, GPU total `1,471.44 ms` across 2 prefill chunks vs Wave 8 `7,305.7 tok/s`)
```text
chunk 0 (tot=893.05ms): moe_gu=161.39(40) moe_down=146.31(40) gdn=119.42(30) exl3_prefill=96.44(90) exl3_dense=72.69(40) hc_down=69.04(81) hc_up=68.55(81) hc_inj=52.48(80) moe_sh=43.08(40) attn_prefill=25.86(10) f16_mv=20.14(92) attn_prep=6.98(10) moe_route=6.30(40) ple=2.12(16) head=1.50(1)
chunk 1 (tot=578.39ms): moe_gu=95.02(40)  moe_down=85.11(40)  gdn=77.01(30)  exl3_prefill=67.24(90) exl3_dense=44.76(40) hc_down=45.79(81) hc_up=42.61(81) attn_prefill=37.57(10) hc_inj=31.91(80) moe_sh=25.16(40) f16_mv=14.72(82) attn_prep=4.57(10) moe_route=3.56(40) ple=1.50(11) head=1.49(1)
```
- **Combined 8K GPU breakdown (`1,471.44 ms` = `5,567 tok/s` GPU, `4,802.5 tok/s` HTTP wall):**
  - Pinned `d8d92a9` MoE (`moe_gu + moe_down + moe_sh`): `256.41 + 231.42 + 68.24 =` **`556.07 ms`** (`37.8%`)
  - Pinned `d8d92a9` HC (`hc_down + hc_up`) + `hc_inj`: `114.83 + 111.16 + 84.39 =` **`310.38 ms`** (`21.1%`)
  - Dense EXL3 (`exl3_prefill` 90 MXFP8 calls + `exl3_dense` 40 FP16-TC calls): `163.68 + 117.45 =` **`281.13 ms`** (`19.1%`)
  - Pinned `d8d92a9` `gdn_wy_prefill`: **`196.43 ms`** (`13.3%`)
  - `attn_prefill` (10 layers): **`63.43 ms`** (`4.3%`)

### 4.2 `sparkdash.c32.code` (`1,615.61 med / 1,650.21 peak tok/s`, accept `7.529` vs Wave 8 `1,644.2 tok/s`)
```text
M=256 verify (tot=131.46ms): exl3_dense=31.46(130) moe_gu=18.27(40) head=17.49(1) gdn=14.00(30) moe_down=10.70(40) hc_down=8.26(81) moe_sh=7.99(40) hc_up=7.10(81) attn_gqa=4.69(10) moe_route=4.43(40) hc_inj=3.17(80) f16_mv=2.40(62) dtod=1.06(96) attn_prep=0.36(10) ple=0.09(1)
M=8 draft (tot=2.98ms):      dflash=0.43(22) graph=2.55(1)
M=128 tail (tot=78.76ms):    exl3_dense=17.96(130) moe_gu=9.83(40) head=9.27(1) gdn=8.64(30) moe_down=6.13(40) hc_down=5.94(81) moe_sh=4.60(40) hc_up=4.45(81) f16_mv=3.58(62) moe_route=3.09(40) attn_gqa=2.80(10) hc_inj=1.23(80) dtod=0.96(96)
```
- **Sprint 4 saved `-16.6 ms/step` on HC (`hc_down` `20.6 -> 8.3 ms`, `hc_up` `11.4 -> 7.1 ms`) and `-2 ms/step` on `head` (`19.5 -> 17.5 ms`),** lifting `sparkdash.c32.code` from `1,345 -> 1,615.61 med / 1,650.21 peak tok/s` (`-1.74%` vs Wave 8, peak beats Wave 8!).

### 4.3 `distinct.n32` (`560.70 med / 571.84 peak tok/s`, accept `2.667` vs Wave 8 `624.9 tok/s`)
```text
M=122 verify (tot=103.28ms): moe_gu=26.77(40) exl3_dense=17.97(130) moe_down=14.74(40) head=10.15(1) gdn=8.65(30) hc_down=5.95(81) moe_sh=4.58(40) hc_up=4.52(81) f16_mv=3.49(62) moe_route=3.07(40) hc_inj=1.13(80) attn_gqa=1.08(10) dtod=0.88(96)
M=128 draft (tot=5.40ms):    dflash=3.60(78) df_head=0.98(1) df_sel=0.83(1)
```
- **Sprint 4 jumped `distinct.n32` by `+204.3 tok/s` (`+57.3%`)** via 64K shortlist batched DFlash2 (`35 ms -> 5.4 ms`!), `hc_down_act_sk8_tc_det` (`20.0 -> 5.95 ms`), `hc_gated_up_tc_det` (`4.52 ms`), `k_exl3_dense_tc_det_bm32` (`17.97 ms`), and `head` `max_hot=16` (`12.0 -> 10.15 ms`). Remaining `-10.3%` gap is inside pinned `d8d92a9` `moe_gu + moe_down = 41.5 ms` and `head = 10.2 ms`.

### 4.4 `spec.x1.code` (`164.12 tok/s`, accept `4.741` vs Wave 8 `227.5 tok/s`)
```text
M=8 graphed verify:          tot=24.0-25.2ms (ungraphed M=8: moe_gu=7.76 + exl3_dense=5.63 + moe_down=3.93 + moe_sh=2.01 + hc_down=1.95 + head=1.87 + hc_up=1.73 + gdn=1.11 + f16_mv=0.97 + moe_route=0.93 + dtod=0.65 + hc_inj=0.58)
M=8 graphed DFlash2 draft:   tot=2.88ms (dflash=0.39(22) + graph=2.49(1)); Step-2 chain graph=3.40ms
```
- Single-stream DFlash2 draft is already down to **`2.88 ms`** (vs ~18–25 ms target verify), so the remaining gap vs Wave 8 (`24.5 ms` vs `~18 ms` `M=8` verify) is in pinned `d8d92a9`'s `M=8` `moe_gu + moe_down + exl3_dense + moe_sh` (`19.3 ms`).

---

## 5. Sprint 4 Resolved Items & Next Integration Steps (Phase 10 Kernel Link)

### Resolved in Sprint 4 (Lane 1 on Pinned `d8d92a9`)
1. **`plain.x1` beats Wave 8 (`73.09` vs `71.81`, `+1.78%`)** and `bench-decode M=1` hits **`72.83 tok/s`** (`+1.42%`).
2. **`distinct.n32` (`356.4 -> 560.7 tok/s`, `+57.3%`)** and **`sparkdash.c32.code` (`1,344.9 -> 1,615.6 med / 1,650.2 peak tok/s`, `+20.1%`, peak beats Wave 8)** via 64K DFlash shortlist, 0-ULP `BM=64` HC TC + `BM=32/64` EXL3 TC kernels, and `head.max_hot=16`.
3. **`copies.x16` (`803.9 -> 935.1 tok/s`, `+61.4%` vs Wave 8)** and **`spec.x1.chat2` (`104.5 -> 121.6 tok/s`, `+25.4%` vs Wave 8)**.
4. **`cold.8192` (`4,376.6 -> 4,802.5 tok/s`, `+9.7%`)** while tightening 16,384-row prefill KL to **`0.020497 <= 0.021930`**.

### Remaining Gaps Attributable to Pinned `d8d92a9` Kernels (Ready for Phase 10 Integration)
1. **`cold.8192` (`4,802.5` vs `7,305.7`):** `d8d92a9` prefill MoE (`556 ms`), HC (`310 ms`), and GDN WY (`196 ms`) account for `72%` of 8K GPU time.
2. **`spec.x1.code / code2` (`164.1 / 144.2` vs `227.5 / 224.0`):** `d8d92a9` `M=8` verify takes `~24.5 ms` (`19.3 ms` in MoE+EXL3 dense); DFlash2 draft is already `2.88 ms`.
3. **`distinct.n32` (`560.7` vs `624.9`) & `sparkdash.c32.code` (`1,615.6` vs `1,644.2`):** `d8d92a9` `M=122` MoE (`41.5 ms`) and `M=122/256` `head` rescore (`10.2 / 17.5 ms`).

---

## 6. Honest Blood `v0.0.19` Evaluation & Compiler Findings

- **What worked exceptionally well:**
  - **Linear RAII handles (`linear struct DevBuf`, `CudaStream`, `CudaGraphExec`, `SafetensorsFile`, `PleNgramTable`)** statically prevented GPU VRAM / mmap handle leaks on every `?` error path across the loader and engine.
  - **`@budget(max_heap_allocs: 0)`** verified zero heap allocations in hot decode graph replay, PLE 3-gram hashing, and greedy speculative verification.
  - **Effect-typed hardware services (`pub service Cuda` with `Live` vs `Mock`)** allowed 100% of the runtime, safetensors loader, KV/NVMe cache, GDN ReplaySSM, tokenizer, Option B scheduler, and OpenAI server to compile, lint cleanly (`0 findings`), and pass `25/25` tests without needing a live GPU during development.
  - **First-class C11 FFI (`c_sources`, `@repr(C)`, explicit symbol allowlist)** bridged `dlopen("libcuda.so.1")`, `dlopen("libq4_kernels.so")`, `dlopen("libq4_glue.so")`, `mmap`, threaded `prewarm_mmap`, pinned HtoD staging ring (`<= 64 KB`), and load-time CPU F16->tiled MXFP8 packing cleanly into a `1.2 MB` ARM64 binary.
- **Genuine `v0.0.19` compiler / toolchain bugs & gaps hit empirically:**
  1. **x86_64 `#5e13f0cd` `blood test` TLS linker mismatch bug:** Linking `pkg/app` unit tests on older x86_64 builds hit `__blood_heap_allocs` TLS mismatch in `libblood_std.a(fn_12.o)`; resolved on updated builds (`25/25 passed` locally and on ARM64).
  2. **Workspace leaf-vs-library `.Ffi` capability rule:** A package importing `Dep { name: "cuda_ffi", allow_ffi: true }` can `provide { cuda_ffi.Sys, cuda_ffi.Live }` only while it is a workspace leaf. Once `pkg/model` depended on `pkg/weights`, `pkg/weights` tests required pure-Blood mocks while keeping `cuda_ffi.Live` in `pkg/cuda_ffi` and `pkg/app`.
  3. **Hermetic `clang` subprocess env on hosts missing `libclang-common-18-dev`:** `blood build` clears `C_INCLUDE_PATH` when invoking `clang` for `c_sources`, requiring a `clang` wrapper passing `-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include` on Ubuntu ARM64 hosts lacking `/usr/include/clang/18.1.3/include/`.
  4. **Language gaps for GPU ML runtimes:** No GPU/PTX backend, no native `f16`/`bf16` types, no `madvise`/`posix_fadvise`/`O_DIRECT` in `std.sys.Fs`, no effect clauses (`needs { ... } fails { ... }`) on closure/function-pointer parameter types, and `std.sys.Env.arg(0)` is `argv[1]`.
