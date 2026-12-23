# Qwen4-Blood-Spark Contracts (`CONTRACTS.md`)

Single source of truth for cross-lane interfaces across:
- **Lane 1 (Lead & Core Runtime):** repo root (`workspace.blood`, `FIELD.md`, `GAP.md`, `CONTRACTS.md`), `pkg/cuda_ffi/`, `pkg/weights/`, `pkg/model/`
- **Lane 2 (CUDA Kernels):** `kernels/` (`kernels/include/q4_kernels.h`, `kernels/src/*.cu`, `kernels/Makefile` -> `kernels/build/libq4_kernels.so` + `kernels/build/q4_kernels.fatbin`)
- **Lane 3 (Tokenizer, Speculative Decoding, Server, Bench):** `pkg/tokenizer/`, `pkg/spec/`, `pkg/server/`, `bench/`

Do not edit another lane's directory. If a contract change is required, propose it in a commit or note against this file before breaking an ABI.

---

## 1. Toolchain & Build Conventions

- **Blood compiler:** `v0.0.19` (`toolchain: "0.0.19"` in `workspace.blood`), Clang 16+ (`$BLOOD_CC`).
- **Workspace discovery:** `Workspace { toolchain: "0.0.19", members: ["pkg/*"] }`. Every package under `pkg/<name>/` MUST contain a valid `package.blood` with `name: "<name>"` and `src: "."`.
- **Blood v0.0.19 syntax & hygiene rules (mandatory across all packages):**
  - Comments: `//` and `///` only (`/* */` is a syntax error).
  - No `let mut`: all `let` bindings are mutable; pass `mut x` / `move x` explicitly at call sites.
  - No imports: reference workspace packages by package name (`cuda_ffi.*`, `weights.*`, `model.*`, `tokenizer.*`, `spec.*`).
  - No bare `Some(x)` / `Ok(x)`: write `.Some(x)` / `.None` / `.Ok(x)` / `.Err(e)`.
  - Return type precedes `needs` and `fails`: `pub fn f(x: T) -> U needs { S } fails { E }`.
  - No trailing semicolons unless separating inline statements (prefer one statement per line, omit `;`).
  - No `as` casts: use `.to_u64()`, `.to_i32()`, `.to_f32()`, etc.
  - Zero allocations on the decode hot path: validate hot loops with `@budget(max_heap_allocs: 0)` in test wrappers.
- **FFI & CPU/host testability rule:**
  - Only `pkg/cuda_ffi` declares `ffi: Ffi { ... }` in its `package.blood` (linked via `-ldl` + `dlopen("libcuda.so.1")` and `dlopen("libq4_kernels.so")`).
  - Downstream packages (`pkg/weights`, `pkg/model`, `pkg/spec`, `pkg/server`) declare `Dep { name: "cuda_ffi", allow_ffi: true }` and depend on the `cuda_ffi.Cuda` service so CPU/mock unit tests run cleanly on non-GPU x86_64 hosts via `provide { cuda_ffi.Mock }`.
- **CUDA build target (Lane 2):**
  - Target arch: `sm_121a` (`-gencode arch=compute_121a,code=sm_121a` or `-arch=sm_121a`), CUDA 13.0+ (`nvcc` at `/usr/local/cuda/bin/nvcc`), `-O3 --use_fast_math` only where bit-exact/KL-verified (never break `0 B` spill gate; verify via `--ptxas-options=-v`).
  - Outputs:
    1. `kernels/build/libq4_kernels.so` — C11-ABI shared library exporting all `q4_*` symbols in `kernels/include/q4_kernels.h`.
    2. `kernels/build/q4_kernels.fatbin` — optional fatbin for direct `cuModuleLoadData` / `cuLaunchKernelEx` inspection or microbenches.
  - Link rule: `libq4_kernels.so` MUST NOT require hard-linking `libcudart` symbols that conflict with `libcuda.so.1` driver contexts; use CUDA Runtime against primary context or pure Driver API, and accept raw `CUstream` (`void *stream`).
- **GPU execution lock on Spark:**
  - Never preempt or kill existing GPU processes. Never run `killall`.
  - Check `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader` is empty before taking the lock.
  - Serialize all GPU jobs behind `flock /tmp/q4-blood-gpu.lock` (`<= 10 min` per hold).
- **Hygiene:** Commit as `Jay Leaton <58495321+jayleaton@users.noreply.github.com>`. No AI trailers. No IPs, hostnames, usernames, or secrets in any repo file or receipt.

---

## 2. Target Model Geometry: Qwen4-35B-A3B EXL3 4.08v2 + DFlash2

Verified directly against `Qwen4-35B-A3B-EXL3-408v2/config.json`, safetensors headers, and `Qwen4-35B-A3B-Dflash2/config.json`:

| Parameter | Value | Notes |
|---|---|---|
| `vocab_size` | `248320` | `bos=248044`, `eos=248044` |
| `hidden_size` (`D`) | `2048` | BF16 activations |
| `num_hidden_layers` (`L`) | `40` | 30 `linear_attention` (GDN) + 10 `full_attention` (`i % 4 == 3`: layers 3,7,11,15,19,23,27,31,35,39) |
| Hyper-connections (`hc_count`, `hc_lowrank`) | `4`, `256` | Residual stream state `H` has shape `[M, 4, 2048]` (`[M, 8192]`, BF16); `attn_hyper_connection` + `mlp_hyper_connection` per layer + final `hyper_connection_mixer` |
| GDN (`linear_attention`) | `K_heads=16`, `V_heads=32`, `head_dim=128`, `conv_k=4` | `in_proj_qkv` `[2048->8192]` (6bpw), `in_proj_z` `[2048->4096]` (6bpw), `out_proj` `[4096->2048]` (6bpw), `in_proj_a`/`b` `[32, 2048]` F16, `conv1d` `[8192,1,4]` BF16, `A_log`/`dt_bias` `[32]` BF16, `norm` `[128]` BF16, SSM state FP32 `[32, 128, 128]` per stream |
| Full Attention (`full_attention`) | `Q_heads=16`, `KV_heads=2`, `head_dim=256`, `partial_rotary=0.25` (64 dims) | `rope_theta=10000000`, `q_proj` `[2048->8192]` (Q+gate interleaved, 6bpw), `k_proj`/`v_proj` `[2048->512]` (6bpw), `o_proj` `[4096->2048]` (6bpw), `q_norm`/`k_norm` `[256]` BF16 |
| Sparse Indexer (QSA on `full_attention`) | `indexer_budget=2048`, `compress=4`, `n_heads=4`, `kv_heads=1`, `head_dim=128` | `index_qk_proj` `[2048->640]` (6bpw), `q_layernorm`/`k_layernorm` `[128]` BF16 |
| MoE | `num_experts=256`, `top_k=8`, `moe_inter=512`, `shared_inter=512` | Routed experts: 4bpw EXL3 (`gate`/`up` `[128,32,64]`, `down` `[32,128,64]`). Shared expert: 6bpw EXL3 (`[128,32,96]`/`[32,128,96]`). Router `mlp.gate` `[256, 2048]` F16, `shared_expert_gate` `[1, 2048]` F16 |
| PLE n-gram (checkpoint `layers.1.ple`, injected before layer 2) | `ngram_size=3`, `split_ngram_parts=128`, `heads_per_ngram=8`, `conv_k=4`, `ple_embed_dim=2048` | `ngram_embedding.safetensors` (40.96 GB): 128 shards `[1250028, 128]` BF16 + `layer_multipliers` `I64 [3]`. Projections: `key_proj` `[8192,2048]` F16, `value_proj` `[2048,2048]` F16, `conv1d` `[8192,1,4]` F16, norms `[8192]` BF16 |
| `lm_head` | `[2048 -> 248320]` | 8bpw EXL3 (`trellis [128, 15520, 128]`), plus load-time 4-bit certified shadow screen |
| Native MTP head | 1 `full_attention` + MoE layer (`mtp.layers.0.*`) | `fc_embedding`/`fc_hidden` 5bpw EXL3 (`[128,128,80]`), `pre_fc_norm_embedding` `[2048]` BF16, `pre_fc_norm_hidden` `[8192]` F16, `mtp.hyper_connection_mixer` |
| DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) | 5 sliding-window (`W=2048`) Qwen3 layers, `D=2048`, `inter=6144`, `Q=16`, `KV=2`, `head_dim=128`, `block_size=8` | Taps target layers `[19, 23, 27, 31, 35]` (`fc.weight [2048, 10240]`), `mask_token_id=248077`, `candidate_selector` (`rank=256`, `top_k=16`), `attention_conv`/`mlp_conv` (`k=2`, `group=16`). Load-time quantizable to Q4/MXFP8 (zero quality loss: strictly verified by target model) |

### EXL3 Tensor Storage Layout
Every EXL3 linear projection `<prefix>` stores 4 tensors in safetensors:
- `<prefix>.trellis`: `I16 [K/16, N/16, 16 * bpw]` (`uint16_t` bit-packed 16x16 trellis tiles; `bpw` = 4 -> 64, 5 -> 80, 6 -> 96, 8 -> 128).
- `<prefix>.suh`: `F16 [K]` — input Hadamard sign/scale vector (applied with FWHT-128 before matmul).
- `<prefix>.svh`: `F16 [N]` — output Hadamard sign/scale vector (applied with FWHT-128 after matmul).
- `<prefix>.mul1`: `I32 []` — scalar codebook identifier (`mul1` trellis codebook).

---

## 3. Lane 2 C ABI Contract: `kernels/include/q4_kernels.h`

All device pointers are `uint64_t` (`CUdeviceptr`) so Blood passes them cleanly as `u64` without pointer-aliasing or `std.Unsafe` leaks. Every function returns `int32_t` (`0` = success, non-zero = CUDA/kernel error code) and enqueues asynchronously on `void *stream` (`CUstream`) without host synchronization.

### Common Descriptor Structs (`@repr(C)` in Blood)
```c
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum q4_status_t {
    Q4_OK = 0,
    Q4_ERR_INVALID_ARG = 1,
    Q4_ERR_UNSUPPORTED = 2,
    Q4_ERR_CUDA = 3,
    Q4_ERR_OOM = 4,
} q4_status_t;

// Launch flags bitmask
#define Q4_FLAG_NONE        0u
#define Q4_FLAG_PDL         (1u << 0)  // Use Programmatic Dependent Launch on sm_121a
#define Q4_FLAG_EVICT_FIRST (1u << 1)  // L2::evict_first streaming weight hints
#define Q4_FLAG_MXFP8_ACT   (1u << 2)  // Input activations already pre-quantized to MXFP8

typedef struct q4_exl3_mat_t {
    uint64_t trellis;  // device ptr: uint16_t[K/16, N/16, 16*bpw]
    uint64_t suh;      // device ptr: half[K]
    uint64_t svh;      // device ptr: half[N]
    uint32_t k;        // input dim (multiple of 128)
    uint32_t n;        // output dim (multiple of 16)
    uint32_t bpw;      // 4, 5, 6, or 8
    uint32_t mul1;     // EXL3 codebook selector (from .mul1 tensor)
} q4_exl3_mat_t;

typedef struct q4_mxfp8_mat_t {
    uint64_t codes;    // device ptr: uint8_t (E4M3) [N, K] or tiled
    uint64_t scales;   // device ptr: uint8_t (UE8M0) [N, K/32]
    uint32_t k;
    uint32_t n;
    uint32_t flags;
} q4_mxfp8_mat_t;

typedef struct q4_hc_weights_t {
    uint64_t hc_norm;          // half[8192]
    q4_mxfp8_mat_t down;       // [8192 -> 256] (MXFP8 or Q4 shadow)
    q4_mxfp8_mat_t up;         // [256 -> 8192]
    uint64_t block_inject;     // half[4, 8192] (0 if mixer-only)
    uint32_t has_inject;       // 1 for layer attn/mlp HC, 0 for final mixer
    uint32_t hc_count;         // 4
    uint32_t hc_lowrank;       // 256
    float    eps;              // 1e-6f
} q4_hc_weights_t;

typedef struct q4_moe_weights_t {
    uint64_t gate_trellis_table; // device ptr: uint64_t[256] or contiguous base + stride
    uint64_t gate_suh_table;
    uint64_t gate_svh_table;
    uint64_t up_trellis_table;
    uint64_t up_suh_table;
    uint64_t up_svh_table;
    uint64_t down_trellis_table;
    uint64_t down_suh_table;
    uint64_t down_svh_table;
    uint64_t router_w;           // half[256, 2048]
    uint64_t shared_gate_w;      // half[1, 2048]
    q4_exl3_mat_t shared_gate;   // [2048 -> 512] 6bpw
    q4_exl3_mat_t shared_up;     // [2048 -> 512] 6bpw
    q4_exl3_mat_t shared_down;   // [512 -> 2048] 6bpw
    uint32_t num_experts;        // 256
    uint32_t top_k;              // 8
    uint32_t hidden_size;        // 2048
    uint32_t inter_size;         // 512
    uint32_t expert_bpw;         // 4
    uint32_t expert_mul1;
} q4_moe_weights_t;

typedef struct q4_head_screen_t {
    uint64_t shadow_q4;       // 4-bit certified shadow weights
    uint64_t shadow_scales;   // per-group scales + error-bound radii
    q4_exl3_mat_t exact_head; // 8bpw EXL3 lm_head [2048 -> 248320]
    uint32_t shortlist_cap;   // max survivors per row for exact rescore
} q4_head_screen_t;
```

### Required Exported Kernel Entry Points (`q4_kernels.h`)

All functions take `void *stream` and `uint32_t flags` (`Q4_FLAG_*`).

1. **Capabilities & Diagnostics**
   - `int32_t q4_kernels_abi_version(void);` -> must return `1`
   - `int32_t q4_kernels_probe(int32_t *out_sm_major, int32_t *out_sm_minor, int32_t *out_sm_count);`
2. **Quantization / Load-Time Conversion**
   - `int32_t q4_f16_to_mxfp8(void *stream, uint64_t src_f16, const q4_mxfp8_mat_t *dst, uint32_t flags);`
   - `int32_t q4_build_head_screen(void *stream, const q4_exl3_mat_t *exact_head, const q4_head_screen_t *dst_screen, uint64_t scratch, uint64_t scratch_bytes);`
3. **Embeddings & PLE N-Gram**
   - `int32_t q4_embed_tokens(void *stream, uint64_t embed_bf16, uint64_t token_ids_u32, uint64_t out_h_bf16, uint32_t m, uint32_t hidden_size, uint32_t hc_count, uint32_t flags);`
   - `int32_t q4_ple_inject(void *stream, uint64_t h_bf16, uint64_t ngram_gathered_bf16, uint64_t key_proj_f16, uint64_t val_proj_f16, uint64_t conv1d_f16, uint64_t norm_q_bf16, uint64_t norm_k_bf16, uint64_t norm_c_bf16, uint64_t conv_state_bf16, uint64_t scratch, uint32_t m, uint32_t hidden_size, uint32_t flags);`
4. **Hyper-Connections (HC)**
   - `int32_t q4_hc_pre(void *stream, uint64_t h_bf16, const q4_hc_weights_t *w, uint64_t out_x_bf16, uint64_t out_inject_bf16, uint64_t scratch, uint32_t m, uint32_t flags);`
     - Fuses `hc_norm + input_mix_down + act + input_mix_up + mix` (and computes `block_inject` coefficients when `has_inject == 1`).
   - `int32_t q4_hc_post(void *stream, uint64_t h_bf16, uint64_t block_out_bf16, uint64_t inject_bf16, uint32_t m, uint32_t hidden_size, uint32_t hc_count, uint32_t flags);`
     - Applies residual writeback into `H[m, 4, 2048]`.
5. **EXL3 Dense GEMV / GEMM (Decode & Prefill)**
   - `int32_t q4_exl3_gemm(void *stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t scratch, uint32_t m, uint32_t flags);`
     - Automatically dispatches decode (`m <= 64`, `L2::evict_first` + PDL) vs `sm_121a` MXFP8/dequant TensorCore prefill (`m > 64`).
   - `int32_t q4_exl3_gemm_fused2(void *stream, const q4_exl3_mat_t *w0, const q4_exl3_mat_t *w1, uint64_t x_bf16, uint64_t y0_bf16, uint64_t y1_bf16, uint64_t scratch, uint32_t m, uint32_t flags);`
     - Reads `x` once for `in_proj_qkv + in_proj_z` (GDN) or `k_proj + v_proj` (full attn).
   - `int32_t q4_f16_gemm(void *stream, uint64_t w_f16, uint64_t x_bf16, uint64_t y_f32_or_bf16, uint32_t m, uint32_t k, uint32_t n, uint32_t out_is_f32, uint32_t flags);`
6. **GDN Linear Attention (30 layers) + ReplaySSM**
   - `int32_t q4_gdn_step(void *stream, uint64_t qkv_bf16, uint64_t z_bf16, uint64_t a_f32, uint64_t b_f32, uint64_t conv_w_bf16, uint64_t a_log_bf16, uint64_t dt_bias_bf16, uint64_t norm_w_bf16, uint64_t conv_state_bf16, uint64_t ssm_state_f32, uint64_t out_bf16, uint32_t m, uint32_t seq_count, uint32_t flags);`
     - Decode (`m <= 16` per seq, supports speculative verify rollback via ReplaySSM snapshot buffer) and chunked WY FP16 MMA prefill (`m > 16`).
   - `int32_t q4_gdn_snapshot(void *stream, uint64_t ssm_state_f32, uint64_t conv_state_bf16, uint64_t snap_ssm_f32, uint64_t snap_conv_bf16, uint32_t seq_slot, uint32_t restore, uint32_t flags);`
7. **Full Sparse Attention (QSA, 10 layers + MTP)**
   - `int32_t q4_qsa_attention(void *stream, uint64_t q_gate_bf16, uint64_t k_bf16, uint64_t v_bf16, uint64_t idx_qk_bf16, uint64_t q_norm_bf16, uint64_t k_norm_bf16, uint64_t idx_q_norm_bf16, uint64_t idx_k_norm_bf16, uint64_t kv_k_cache, uint64_t kv_v_cache, uint64_t kv_idx_k_cache, uint64_t page_table_u32, uint64_t seq_lens_u32, uint64_t pos_ids_u32, uint64_t out_bf16, uint64_t scratch, uint32_t m, uint32_t seq_count, uint32_t kv_page_size, uint32_t kv_is_fp8, uint32_t flags);`
     - Includes Q/K RMSNorm, partial RoPE (64/256 dims, `theta=1e7`), KV page write, indexer score + top-2048 sparse mask (`union4` 4-row sparse attention for prefill), and sigmoid output gating.
8. **MoE Router + Fused EXL3 Experts + Shared Expert**
   - `int32_t q4_moe_forward(void *stream, const q4_moe_weights_t *w, uint64_t x_bf16, uint64_t out_bf16, uint64_t scratch, uint64_t scratch_bytes, uint32_t m, uint32_t flags);`
     - Fuses router GEMV + top-8 softmax + token/expert routing + 4-bit EXL3 `gate||up` SiLU + `down` + 6-bit shared expert + sigmoid `shared_expert_gate` accumulate.
     - Single persistent/PDL path for `m <= 16` decode; sorted MXFP8 TensorCore path for prefill (`m > 16`).
9. **LM Head (Certified 4-bit Screen + Exact EXL3-8bit Rescore)**
   - `int32_t q4_lm_head_argmax(void *stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t out_token_u32, uint64_t out_logits_f32_opt, uint64_t scratch, uint32_t m, uint32_t flags);`
     - When `out_logits_f32_opt == 0`, runs certified lossless 4-bit shadow screen + exact 8bpw rescore on survivors (`0/16,384` argmax misses). When non-zero, computes exact logits (for KL verification or temperature sampling).
10. **DFlash2 Draft Helpers**
    - `int32_t q4_dflash2_selector(void *stream, uint64_t hidden_bf16, uint64_t proj_bf16, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16, uint64_t prev_tokens_u32, uint64_t out_shortlist_u32, uint32_t m, uint32_t top_k, uint32_t flags);`
    - `int32_t q4_dflash2_layer_conv(void *stream, uint64_t x_bf16, uint64_t base_k_bf16, uint64_t k_proj_bf16, uint64_t out_bf16, uint32_t m, uint32_t hidden_size, uint32_t flags);`

---

## 4. Lane 1 Blood Package Contracts (`pkg/cuda_ffi`, `pkg/weights`, `pkg/model`)

### `pkg/cuda_ffi` (`namespace cuda_ffi`)
- **Types:**
  - `@derive(Copy, Eq, Show) pub struct DevPtr { pub raw: u64 }` (`DevPtr.null()`, `is_null()`, `offset(bytes: u64)`)
  - `@derive(Copy, Eq, Show) pub struct StreamHandle { pub raw: u64 }`
  - `@derive(Copy, Eq, Show) pub struct EventHandle { pub raw: u64 }`
  - `@derive(Copy, Eq, Show) pub struct GraphHandle { pub raw: u64 }`
  - `@derive(Copy, Eq, Show) pub struct GraphExecHandle { pub raw: u64 }`
  - `@derive(Copy, Eq, Show) pub struct ModuleHandle { pub raw: u64 }`
  - `@derive(Copy, Eq, Show) pub struct FunctionHandle { pub raw: u64 }`
  - `@derive(Copy, Eq, Show) pub enum CudaError { NotAvailable, DriverError { code: i32, op: str }, KernelError { code: i32, op: str }, OutOfMemory { requested: u64 }, InvalidArg { msg: str } }`
  - `pub struct DeviceInfo { pub name: str, pub sm_major: i32, pub sm_minor: i32, pub sm_count: i32, pub total_mem: u64, pub free_mem: u64 }`
  - `@repr(C)` structs mirroring `q4_exl3_mat_t`, `q4_mxfp8_mat_t`, `q4_hc_weights_t`, `q4_moe_weights_t`, `q4_head_screen_t`.
- **Service:** `pub service Cuda` with two providers:
  - `pub layer Live: Cuda needs { Sys }` — real CUDA Driver API + `libq4_kernels.so` via `cuda_shim.c`.
  - `pub layer Mock: Cuda` — deterministic CPU-only mock tracking allocations, stream syncs, graph captures/replays, and kernel call counters (for x86_64 host tests).
- **RAII / Linear wrappers:** `linear struct DevBuf`, `linear struct CudaStream`, `linear struct CudaGraphExec` guaranteeing leak-free teardown.

### `pkg/weights` (`namespace weights`)
- **Safetensors parser:** Zero-copy mmap (`std.sys.Fs.mmap_ro_fd` / `std.ReadMap` + C `madvise`/`cuMemHostRegister` hook) parsing 8-byte LE header length + JSON tensor index (`dtype`, `shape`, `data_offsets`).
- **Model Config:** `pub struct Qwen4Config` parsed from `config.json` + `Dflash2Config` from drafter `config.json`.
- **EXL3 Loader:** `pub struct Qwen4Weights` loading `model-0000{1,2,3}-of-00003.safetensors` (~20.29 GiB) into GPU memory, converting F16 HC weights to `sm_121a` MXFP8 at load time, building the certified 4-bit `lm_head` shadow screen, and preparing per-layer `q4_moe_weights_t` descriptor tables.
- **PLE N-Gram Store:** `pub struct PleNgramTable` mmap-ing `ngram_embedding.safetensors` (40.96 GB, 128 shards `[1250028, 128]` BF16 + `layer_multipliers[3]`), supporting parallel sequential pre-warming (~1.06 s on GB10) and O(1) 3-gram hash gather into a pinned/unified staging buffer.

### `pkg/model` (`namespace model`)
- **KV & State Cache:** `pub struct KvPool` supporting paged full-attention KV (`K/V` + indexer `K`, page size 16 tokens, BF16 or FP8), GDN per-stream `ssm_state` (FP32) + `conv_state` (BF16) + ReplaySSM rollback snapshot, and NVMe spillover tier (`KvTierConfig`: device budget + NVMe spill directory for 400K+ contexts).
- **Engine:** `pub struct Qwen4Engine`:
  - `Qwen4Engine.load(model_dir: str, drafter_dir: Option<str>, cfg: EngineConfig) -> Qwen4Engine needs { std.sys.Fs, cuda_ffi.Cuda } fails { ModelError }`
  - `Qwen4Engine.prefill(mut self, slot: u32, tokens: [u32]) -> u32 needs { cuda_ffi.Cuda } fails { ModelError }` — returns next greedy token (or populates logits if requested).
  - `Qwen4Engine.decode_step(mut self, slots: [u32], tokens: [u32], mut out_tokens: [u32]) needs { cuda_ffi.Cuda } fails { ModelError }` — uses captured `CUgraphExec` for `m <= 16` decode rounds!
  - `Qwen4Engine.verify_drafts(mut self, slot: u32, draft_tokens: [u32], mut out_logits_or_tokens: [u32]) -> u32 needs { cuda_ffi.Cuda } fails { ModelError }` — verifies `K` candidate tokens in one forward pass, restores ReplaySSM / KV pos on rejection, and captures DFlash2 hidden taps `[19, 23, 27, 31, 35]`.
  - `Qwen4Engine.get_dflash_taps(self, slot: u32) -> [cuda_ffi.DevPtr; 5]` — exposes device pointers for Lane 3's DFlash2 drafter.
  - `Qwen4Engine.mtp_step(mut self, slot: u32, prev_token: u32, hidden: cuda_ffi.DevPtr) -> u32 needs { cuda_ffi.Cuda } fails { ModelError }` — runs native 1-layer MTP head.

---

## 5. Lane 3 Blood Package Contracts (`pkg/tokenizer`, `pkg/spec`, `pkg/server`, `bench`)

- **`pkg/tokenizer` (`namespace tokenizer`):**
  - Loads `tokenizer.json` / `vocab.json` + `merges.txt` + `tokenizer_config.json` (Qwen4 248,320 vocab, byte-level BPE + special tokens `<|im_start|>`, `<|im_end|>`, `<|MASK|>`=248077, `eos=248044`).
  - Exposes `Tokenizer.load(model_dir: str)`, `encode(text: str) -> Vec<u32>`, `decode(tokens: [u32]) -> str`, `decode_delta(prev_len: u64, tokens: [u32]) -> str`.
- **`pkg/spec` (`namespace spec`):**
  - Implements Option B speculative orchestration: DFlash2 (quantizable Q4/MXFP8/BF16, tapping target layers `[19, 23, 27, 31, 35]`, block size 8) + native MTP fallback (for shared multi-stream rounds) + context copy-draft n-gram matcher + calibrated confidence-priced draft depth.
  - Strict exactness invariant: greedy drafted output MUST be SHA-256 bit-identical to plain `--no-drafts` output (`24/24` parity gate).
- **`pkg/server` (`namespace server`):**
  - OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) built on Blood's `std.sys.Net` / `std.sys.Poll` + `std.json` (or Blood `http` pkg), continuous batching scheduler (`--context 65536 --parallel 16|32`, `--context 524288 --parallel 8`), and CLI entry `server.main`.
- **`bench/`:**
  - Reproducible benchmark harness measuring all 7 headline cells + drafted cells (`cold.8192`, `cold.32768`, `cold.131072`, `decode.code.x1`, `decode.chat.x1`, `decode.code.x1.spec`, `decode.chat.x1.spec`, `decode.code.x16`, `decode.chat.x16`, `c=32`), greedy SHA-256 parity verifier, and 16,384-row teacher-forced KL harness.
