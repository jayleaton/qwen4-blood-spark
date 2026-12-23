# Roofline & Gap Analysis: Qwen4-35B-A3B EXL3 on NVIDIA DGX Spark (`GAP.md`)

**Hardware:** 1× NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 128 GB unified LPDDR5x, ~121 GiB usable, CUDA 13.2).  
**Measured Silicon Roof:** `235.8 GB/s` raw DRAM streaming read bandwidth (`273 GB/s` nominal); `148–176 TFLOPS` MXFP8 tensor cores (`~110 TFLOPS` BF16 `mma.sync`); no `wgmma`/`tcgen05`.  
**Model:** `Qwen4-35B-A3B-EXL3-408v2` (`20.09 GB` GPU weight shards + `38.15 GiB` resident PLE n-gram table; `2.456 GB` active bytes read per plain decode token with certified 4-bit LM-head screen) + 5-layer `Qwen4-35B-A3B-Dflash2` drafter (`block_size=8`, `mask_id=248077`, `taps=[19,23,27,31,35]`).  
**Measured Kernel Baseline (Sprint 2 + Phase 8):** `libq4_kernels.so` built cleanly from committed Phase 8 `1ea63769` (`sm_121a`, `0 B` spills) + companion `libq4_glue.so` (`0 B` spills) + `blood build --release app.main` (`target/qwen4-blood`, Blood `v0.0.19`). All live GB10 measurements collected with `GPU_APPS=0` behind serialized GPU lock.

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

*(ESTIMATE note: Per-family Wave 8 ms breakdown is derived analytically from exact tensor byte counts + Wave 8 `71.81 tok/s` = `13.93 ms` total (`74.8%` of `235.8 GB/s`). Sprint 1 (`89a78fd3` / `3aa847a3`) hit `73.54 tok/s` `bench-decode M=1` (`73.05 tok/s` HTTP `plain.x1`); Sprint 2 + Phase 8 (`1ea63769`) hits `65.54–66.75 tok/s` `bench-decode M=1` (`67.18 tok/s` HTTP `plain.x1`) because Phase 8 `hc_mxfp8_down_act` does not export `rinv` to `g_glue.hc_gated_up_mix`, costing 81 extra RMSNorm reads of `H` (~`1.2 ms/tok`, detailed in §4 & §5).)*

### Prefill (`M = 8,192` / `32,768` cold real text)
- Active dense + 8-active MoE + HC + PLE FLOPs/token ≈ `~14.2 GFLOP/tok` (exact dense+MoE GEMM ≈ 11.4 GFLOP/tok + HC 2.2 GFLOP/tok + GDN WY / QSA sparse attention 0.6 GFLOP/tok).
- At measured GB10 MXFP8 roof (`148–176 TFLOPS`), Wave 8 reports `7,305.7 tok/s` (`76.0%` of silicon floor -> roof `~9,613 tok/s`) at 8K and `7,570.1 tok/s` (`81.3%` of silicon floor -> roof `~9,311 tok/s`) at 32K.
- Sprint 2 + Phase 8 jumped **`cold.8192` from `1,319.09` -> `3,563.59 tok/s` (`2.70×`)** and **`cold.32768` from `1,244.25` -> `3,318.61 tok/s` (`2.67×`)** via Phase 8 single-launch MXFP8 TC prefill MoE (`q4_moe_prefill_mxfp8`) + tiled `f16_gemm_bf16` + MXFP8 TC prefill HC. Remaining gap to Wave 8 (`-51.2%` / `-56.2%`) is profiled in §4.

---

## 2. Headline Cells Table (Measured Live GB10: Sprint 1 `89a78fd3` vs Sprint 2 + Phase 8 `1ea63769` vs Wave 8)

All Blood numbers below are **live GB10 measurements** (`GPU_APPS=0`, `max_tokens=128`, `rounds=2` paired ABBA harness against live `qwen4-blood serve`, clean production build with zero `Q4_PROFILE` / diagnostic overhead):

| Cell | Sprint 1 (`89a78fd3` / `3aa847a3`) | Sprint 2 + Phase 8 (`1ea63769`, med / peak) | Sprint 2 Noise | Sprint 2 Mean Accept | Wave 8 Baseline | Sprint 2 vs Sprint 1 | Sprint 2 vs Wave 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bench-decode M=1` (64 steps) | `73.54 tok/s` | `65.54 tok/s` (`15.26 ms/tok`; 16s: `66.75`) | — | 1.000 | `71.81 tok/s` | `-10.9%` | `-8.73%` |
| `plain.x1` | `73.05 / 73.07` | `67.18 / 68.05 tok/s` | `2.60%` | 1.008 | `71.81 tok/s` | `-8.0%` | `-6.45%` |
| `spec.x1.code` | `150.84 / 150.99` | `145.34 / 146.53 tok/s` | `1.64%` | 3.879 | `227.5 tok/s` | `-3.6%` | `-36.11%` |
| `spec.x1.code2` | `86.84 / 86.95` | `120.37 / 122.31 tok/s` | `3.21%` | 3.048 | `224.0 tok/s` | **`+38.6%`** | `-46.26%` |
| **`spec.x1.chat`** | `85.67 / 85.70` | **`117.64 / 117.98 tok/s`** | `0.59%` | 3.048 | `113.0 tok/s` | **`+37.3%`** | **`+4.11%` (BEATS)** |
| **`spec.x1.chat2`** | `100.51 / 100.57` | **`97.52 / 98.27 tok/s`** | `1.54%` | 2.438 | `97.0 tok/s` | `-3.0%` | **`+0.54%` (BEATS)** |
| `cold.8192` | `1,319.09 / 1,322.12` | `3,563.59 / 3,604.21 tok/s` | `2.28%` | — | `7,305.7 tok/s` | **`2.70×`** | `-51.22%` |
| `cold.32768` | `1,244.25 / 1,244.55` | `3,318.61 / 3,335.51 tok/s` | `1.02%` | — | `7,570.1 tok/s` | **`2.67×`** | `-56.16%` |
| **`copies.x4`** | `97.75 / 99.13` | **`348.81 / 358.74 tok/s`** | `5.70%` | 2.844 | `220.2 tok/s` | **`3.57×`** | **`+58.41%` (BEATS)** |
| **`copies.x16`** | `99.27 / 99.29` | **`749.96 / 754.92 tok/s`** | `1.32%` | 3.368 | `579.5 tok/s` | **`7.55×`** | **`+29.42%` (BEATS)** |
| `distinct.n32` | `90.88 / 90.88` | `272.16 / 285.38 tok/s` | `9.71%` | 1.802 | `624.9 tok/s` | **`2.99×`** | `-56.45%` |
| `sparkdash.c32.code` | `110.49 / 110.51` | `1,285.30 / 1,293.87 tok/s` | `1.33%` | **7.765** | `1,644.2 tok/s` | **`11.63×`** | `-21.83%` |

**Summary:** Sprint 2 + Phase 8 **beats Wave 8 on 4 of 11 cells** (`spec.x1.chat` `+4.11%`, `spec.x1.chat2` `+0.54%`, `copies.x4` **`+58.41%`**, `copies.x16` **`+29.42%`**) and delivers **`2.67×–11.63×` speedups** over Sprint 1 on all prefill and multi-client cells (`sparkdash.c32.code` `110.49 -> 1,285.30 tok/s` with `7.765/8` mean accept length).

---

## 3. Verbatim Live GB10 Quality, Parity & Spill Gates (Phase 8 `1ea63769`, `GPU_APPS=0`)

### 3.1 Build & `0 B` Spill Verification
- **`libq4_kernels.so` (Phase 8 `1ea63769`):** `KERN_SPILLS=0` (`0 bytes spill stores, 0 bytes spill loads`).
- **`libq4_glue.so` (Lane 1 companion glue w/ batched multi-slot + graphed DFlash2 + tiled F16 GEMM):** `GLUE_SPILLS=0` (`0 bytes spill stores, 0 bytes spill loads`).
- **`target/qwen4-blood`:** `blood build --release -o target/qwen4-blood app.main` (`1.2 MB` native ARM64 binary).
- **Local Toolchain & Harness Verification:**
  - `blood check`: `ok: check` (all 7 packages)
  - `blood lint pkg/cuda_ffi pkg/weights pkg/model pkg/tokenizer pkg/spec pkg/server pkg/app`: `0` findings
  - `BLOOD_NO_VERDICT_CACHE=1 blood test`: `25/25 passed, 0 failed, 0 skipped, 0 refused`
  - `python3 -B bench/test_harness.py`: `4/4 OK (0.697s)`

### 3.2 `bench-decode M=1` (Phase 8 `1ea63769`)
```text
bench_decode_m1 (64 steps): ms_per_tok=15.256766 tok_s=65.544685 graphs_replayed=65
bench_decode_m1 (16 steps): ms_per_tok=14.981032 tok_s=66.751076 graphs_replayed=17
```

### 3.3 Full `24/24` Exact SHA-256 Parity (`bench/parity_check.py`)
`passed: 24, total: 24, all_passed: true, negative_control_ok: true` across `x1`, `x4` (lanes `0, 3`), and `x16` (lanes `0, 8, 15`) comparing plain vs Option B DFlash2 speculative decoding:
- `chat`: `1e929d9bd3879822fd9a656026679a496710cd961f10b68e41f188ab0a84afaf` (all 6 cells `match: true`, `all_lanes_match: true`)
- `chat2`: `173e889960f904ba6264aa9efefb21bdc84b25141cece92d58bfcd76b92fa267` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code`: `a0c73a76f70676236d5813109b37ec41a45febeb918f21a0bae26645636a8af7` (all 6 cells `match: true`, `all_lanes_match: true`)
- `code2`: `ac8c77c6890a32d28656148074314c3f83e7f64300c10f88768d5c8d43266ad1` (all 6 cells `match: true`, `all_lanes_match: true`)

### 3.4 Full 16,384-Row KL Gate (`kl-eval` vs `hf_ref_top128_8x2048.safetensors`) — Decode PASS vs Prefill FAIL (A/B Isolated)

| Mode & Kernel Snapshot | Rows | `mean_kl` | `max_kl` | `argmax_misses` | Elapsed | Gate (`<= 0.021930` / `<= 0.025`) |
|---|---:|---:|---:|---:|---:|---|
| **`decode16` (`M=16`, Phase 8 `1ea63769`)** | `16,384` | **`0.0198613`** | `9.6550` | `681` | `37.74 s` | **`KL_GATE_PASS`** (`-9.4%` below Wave 8 `0.021930`) |
| `prefill` (`M=2048`, Phase 7 `e0480db4`) | `16,384` | `0.0253888` | `6.1520` | `792` | `9.26 s` | **`KL_GATE_FAIL`** (`+0.003459` above `0.021930`) |
| **`prefill` (`M=2048`, Phase 8 `1ea63769`)** | `16,384` | **`0.0265997`** | `3.9816` | `826` | `8.46 s` | **`KL_GATE_FAIL`** (**`+0.001211` KL / `+34` misses** vs Phase 7) |

**A/B Isolation Finding (Actionable for Lane 2 Phase 9):**
- Decode (`M <= 256`, 0-ULP decode kernels) passes cleanly at **`0.019861 <= 0.021930`**.
- Prefill (`M = 2048`) **fails** on both Phase 7 (`0.025389`) and Phase 8 (`0.026600`):
  1. Phase 7's MXFP8 prefill Dense/HC path already sat at `0.025389` (`> 0.021930` and `> 0.025`).
  2. Phase 8's `cos=0.9979` MXFP8 Prefill MoE (`q4_moe_prefill_mxfp8`) adds a further **`+0.001211` mean KL** and **`+34` argmax misses** (`0.025389 -> 0.026600`), pushing prefill further above the gate.

---

## 4. Exact `Q4_PROFILE=2` Breakdown on Every Trailing Cell (Phase 8 `1ea63769`)

All ms figures below are measured directly on GB10 with `Q4_PROFILE=2` (`GPU_APPS=0`):

### 4.1 `cold.8192` (`3,563.59 tok/s` = `~2,299 ms` wall time vs Wave 8 `7,305.7 tok/s` = `~1,121 ms`)
Instrumented ops across the two prefill chunks (`sync=32`: `524.67 ms` + `sync=33`: `348.69 ms` = **`873.36 ms`** = `38.0%` of total wall time):
```text
sync=32 (chunk 0, M=4096): tot=524.67ms | moe_gu=135.72(40) moe_down=123.90(40) f16_mv=116.42(92) hc_inj=52.04(80) hc_down=47.71(81) moe_sh=41.13(40) moe_route=5.95(40)
sync=33 (chunk 1, tail):   tot=348.69ms | moe_gu=93.44(40)  moe_down=76.27(40)  f16_mv=77.43(82)  hc_down=37.12(81) hc_inj=33.46(80) moe_sh=25.40(40) moe_route=3.81(40)
```
- **Phase 8 MXFP8 TC Prefill MoE (`moe_gu + moe_down + moe_sh`)**: `229.16 + 200.17 + 66.53 =` **`495.86 ms`** (`21.6%` of total `cold.8192`).
- **`f16_mv` (`in_proj_a/b` + `ple` + F16 projections, scalar FMA tile)**: **`193.85 ms`** (`8.4%`).
- **`hc_inj` (`g_glue.hc_apply_inject` at `M=4096`)**: **`85.50 ms`** (`3.7%`).
- **`hc_down` (MXFP8 prefill HC down)**: **`84.83 ms`** (`3.7%`).
- **Uninstrumented ops (`~1,425 ms`, `62.0%` of total `cold.8192`)**: sequential 30-layer `g_gdn_decode_sigmoid` (because `k_gdn_wy_prefill` lacks Qwen4 sigmoid gating), `q4_cuda_k_exl3_dense_prefill` (250 dense projections), `q4_cuda_k_hc_up_mix` (prefill branch), and 10-layer `q4_attn_prefill_union4`.

### 4.2 `sparkdash.c32.code` (`1,285.30 tok/s`, accept `7.765` vs Wave 8 `1,644.2 tok/s`)
Post-`f16_mv` fix steady-state steps (`sync=38`, `sync=40`, `sync=42`, `sync=44`):
```text
M=125 (1 slab):  tot=98.45ms  | exl3_dense=23.35(250) moe_gu=12.93(40) moe_down=7.54(40) head=11.13(1) gdn=10.09(30) hc_down=9.08(81) hc_up=7.20(81) moe_sh=5.53(40) f16_mv=3.48(62) moe_route=3.02(40) attn_gqa=2.28(10) hc_inj=1.49(80) dtod=1.04(96)
M=139 (2 slabs): tot=125.58ms | exl3_dense=28.93(370) moe_gu=20.94(80) moe_down=12.10(80) head=13.90(1) hc_down=10.67(81) moe_sh=8.53(80) hc_up=7.96(81) gdn=7.94(30) f16_mv=5.13(62) moe_route=4.21(80) attn_gqa=2.25(10) hc_inj=1.55(80) dtod=1.16(96)
M=88  (1 slab):  tot=76.84ms  | exl3_dense=18.84(250) moe_gu=10.12(40) head=8.16(1) gdn=7.59(30) hc_down=6.93(81) hc_up=5.92(81) moe_down=5.74(40) moe_sh=4.62(40) f16_mv=2.68(62) moe_route=2.28(40) attn_gqa=1.72(10) hc_inj=1.12(80)
```
- **2-Slab Split Tax (`M=139` vs `M=125`, `+27.13 ms/step`)**: Because Phase 8's `m > 128` MXFP8 prefill MoE/HC deadlocked on decode batch `M=162` (see §5), Lane 1 slabs `M=129..256` into 2×128 0-ULP decode calls — adding `+8.01 ms` (`moe_gu`) + `+4.56 ms` (`moe_down`) + `+3.00 ms` (`moe_sh`) + `+5.58 ms` (`exl3_dense`) + `+2.77 ms` (`head`).
- **LM Head Bottleneck (`head = 11.13–13.90 ms`, `11%` of step)**: `g_glue.head_screen_and_rescore` scales linearly with `M` instead of using a Tensor Core batched head screen.
- **Prompt-Cache Clone Fanout (`sync=35/37/39`, `M=0`)**: `13.10 + 23.32 + 21.56 = 57.98 ms` across `5,216` `cuMemcpyDtoDAsync` calls cloning `cache_slot` KV+GDN to 32 slots during burst arrival.

### 4.3 `distinct.n32` (`272.16 tok/s`, accept `1.802` vs Wave 8 `624.9 tok/s`)
```text
M=31  (plain, in-place): tot=79.08ms  | moe_gu=20.00(40) gdn=18.01(30) exl3_dense=12.22(250) moe_down=10.26(40) hc_down=3.75(81) moe_sh=3.69(40) hc_up=3.29(81) head=3.25(1)
M=115 (spec, RO):        tot=117.35ms | moe_gu=25.87(40) exl3_dense=22.77(250) moe_down=14.10(40) head=12.44(1) gdn=10.63(30) hc_down=8.61(81) hc_up=7.26(81) moe_sh=5.43(40)
```
- **MoE Expert Diversity (`39.97 ms` at `M=115`, `34%` of step)**: 32 distinct prompts activate nearly all 256 experts per layer.
- **GDN FP32 SSM Bandwidth (`18.01 ms` in-place, `10.63 ms` RO + `~18 ms` replay commit)**: 32 slots × 30 layers × `2 MiB` FP32 state = `1.92 GB` read + `1.92 GB` write = `3.84 GB` per step (`16.3 ms` ideal DRAM floor at `235.8 GB/s`!).
- **Low Mean Accept (`1.802`)**: With 32 diverse chat prompts, each round advances only `~57.7` tokens across 32 slots while paying `~117 ms` verify + `~18 ms` replay commit + `~35 ms` batched DFlash2 draft.

### 4.4 `plain.x1` (`67.18 tok/s` vs Sprint 1 `73.05` / Wave 8 `71.81`) & `spec.x1.code` (`145.34 tok/s` vs Wave 8 `227.5`)
- **`plain.x1` (`-1.20 ms/tok` vs Sprint 1)**: Switching `hc_down_act` to Phase 8 `g_kern.hc_mxfp8_down_act` eliminated the cached `rinv` handoff to `g_glue.hc_gated_up_mix`, forcing 81 extra RMSNorm reads of `H[4,2048]` per token (`~1.2–1.6 ms/tok`).
- **`spec.x1.code` (`145.34 tok/s`, accept `3.879`) & `spec.x1.code2` (`120.37 tok/s`, accept `3.048`)**: Combined effect of lower `plain.x1`/verify step speed (extra HC RMSNorm + `1.50 ms × 2` scalar head screens per round) and `3.05–3.88` mean accept length.

---

## 5. Phase 8 Production Issues Isolated & Prioritized Lane 2 Phase 9 Asks

### Production Bugs / Gaps Found in Phase 8 (`1ea63769`)
1. **GPU Deadlock on `m > 128` MXFP8 Prefill MoE / HC at Non-64-Multiple Decode Shapes (`M=162`):**
   - Reproducing `distinct.n32` (`max_tokens=128`) hung the GPU (`96% GPU, 0% MEM, 11.93 W` in `nvidia-smi`). `Q4_PROFILE=2` isolated the hang to `sync=115 M=162` (first decode batch crossing `M > 128` into Phase 8's MXFP8 prefill MoE/HC path).
   - **Lane 1 Mitigation (Verified):** `cuda_shim.c` slabs `M = 129..256` through 2×128 0-ULP decode calls (with PDL stripped), eliminating the deadlock completely and preserving `24/24` exact SHA-256 parity.
2. **Prefill `kl-eval` Fails Gate (`0.026600` on Phase 8 vs `0.025389` on Phase 7 vs `<= 0.021930`):**
   - Both MXFP8 prefill Dense/HC (`0.025389`) and Phase 8's `cos=0.9979` MXFP8 Prefill MoE (`+0.001211` / `+34` argmax misses -> `0.026600`) exceed `0.021930` and `0.025`.
3. **Phase 6 `k_head_select_compact` Ascending-ID Truncation (`q4_head_screen.cu`):**
   - Lane 1 remains on `g_glue.head_screen_and_rescore` (`11.13–13.90 ms` at `M=125–139`) until `k_head_select_compact` selects top-`K` by descending `bmax`.

### Ranked Phase 9 Kernel Asks (Ordered by Measured ms Recovery)
1. **[Quality Gate BLOCKER — Prefill KL `0.026600 -> <= 0.021930`] Tighten Prefill Dense/HC/MoE Precision:**
   - Fix Phase 8 MXFP8 prefill MoE accuracy (`+0.001211` regression) and prefill Dense/HC (`0.025389`) so `kl-eval ... prefill` clears `<= 0.021930` on `16,384` rows.
2. **[`cold.8192 / 32768`: `3,563 -> >7,300 tok/s`] Sigmoid Gating in `k_gdn_wy_prefill` + Faster Prefill MoE/Dense + Tensor Core `f16_gemm`:**
   - Adding Qwen4 sigmoid gating to `k_gdn_wy_prefill` eliminates the sequential 30-layer `g_gdn_decode_sigmoid` prefill loop (~`350–500 ms` on 8K).
   - Tightening Phase 8 MXFP8 Prefill MoE (`495.86 ms` on 8K) and replacing scalar `f16_mv` (`193.85 ms` on 8K) + `hc_inj` (`85.50 ms`) recovers the remaining gap to Wave 8's `7,305 / 7,570 tok/s`.
3. **[`sparkdash.c32.code`: `1,285 -> >1,800 tok/s` & `distinct.n32`: `272 -> >550 tok/s`] Native 0-ULP `M=256` EXL3 Dense/MoE/HC + Fixed Batched TC Head Screen + FP16/BF16 GDN SSM State:**
   - Eliminates the `+27 ms` 2-slab split tax at `M=129..256` (and fixes the `M=162` deadlock).
   - Fixed batched TC `q4_head_screen_and_rescore` cuts `head` from `11.13–13.90 ms` -> `~2.5 ms` (`~9–11 ms/step`).
   - FP16/BF16 GDN SSM state (or fused ReplaySSM) halves `distinct.n32`'s `3.84 GB` SSM traffic (`18.01 ms -> ~9 ms`).
4. **[`plain.x1`: `67.18 -> 74–76+ tok/s` & `spec.x1.*`: `+10–15%`] Native Qwen4 GatedResidual (`hc_norm_w` + `rinv`) in `k_hc_mxfp8_down_act` / `k_hc_mxfp8_up_mix_tc`:**
   - Eliminates the 81 redundant RMSNorm reads of `H` in `g_glue.hc_gated_up_mix`, immediately recovering `~1.2–1.6 ms/tok` on `plain.x1` (`67.18 -> ~74+ tok/s`) and lifting every decode cell.
5. **[Lane 1 Follow-Up] Copy-on-Write / Paged Prompt-Cache Sharing + Adaptive Speculation Disable on Low-Accept `distinct.n32`:**
   - Sharing read-only prefix KV blocks eliminates the `58 ms` `5,216`-call `DtoD` burst clone on `sparkdash.c32.code`.
   - Dynamically throttling `k` (or skipping DFlash2 draft when rolling accept `< 1.9` at `N >= 16`) avoids paying `~170 ms` for `1.80` accept on `distinct.n32`.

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
