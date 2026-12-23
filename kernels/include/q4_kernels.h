#ifndef Q4_KERNELS_H
#define Q4_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Qwen4-35B-A3B EXL3 sm_121a CUDA Kernel Suite — Flat C11 ABI for Blood FFI
 *
 * Design guarantees:
 *   1. All symbols use the `q4_` prefix (Blood `ffi: Ffi { symbols: ["q4_*"] }`).
 *   2. All structs are flat `@repr(C)` POD with fixed-width scalars + void*.
 *      No bitfields, no unions, no C++ types, no hidden heap/device allocations.
 *   3. Every kernel launch is 100% CUDA Graph capture safe and supports sm_121a
 *      Programmatic Dependent Launch (PDL) via `Q4_FLAG_PDL`.
 *   4. Return code: `0` (`Q4_OK`) on success, negative `Q4Status` on error.
 * ============================================================================ */

#define Q4_KERNEL_ABI_VERSION 1u

/* ---- Qwen4-35B-A3B Architectural Constants ---- */
#define Q4_HIDDEN            2048
#define Q4_HC_STREAMS        4
#define Q4_HC_WIDTH          8192   /* Q4_HC_STREAMS * Q4_HIDDEN */
#define Q4_HC_LOWRANK        256
#define Q4_HC_INJ_COLS       16     /* 4x4 hyper-connection inject matrix */
#define Q4_HC_DOWN_COLS      272    /* 256 + 16 fused down+inject readout */
#define Q4_NUM_LAYERS        40
#define Q4_NUM_GDN_LAYERS    30
#define Q4_NUM_ATTN_LAYERS   10
#define Q4_NUM_EXPERTS       256
#define Q4_TOP_K             8
#define Q4_MOE_INTER         512
#define Q4_SHARED_INTER      512
#define Q4_VOCAB             248320
#define Q4_HEAD_BLOCK        64
#define Q4_HEAD_NBLOCKS      3880   /* 248320 / 64 */
#define Q4_GDN_NK            16
#define Q4_GDN_NV            32
#define Q4_GDN_DK            128
#define Q4_GDN_DV            128
#define Q4_GDN_CONV_K        4
#define Q4_ATTN_NQ           16
#define Q4_ATTN_NKV          2
#define Q4_ATTN_HD           256
#define Q4_ATTN_ROPE_DIM     64     /* partial_rotary_factor = 0.25 */
#define Q4_QSA_INDEXER_H     4
#define Q4_QSA_INDEXER_D     128
#define Q4_GB10_SMS          48

/* ---- Status Codes ---- */
typedef enum Q4Status {
    Q4_OK                  =  0,
    Q4_ERR_INVALID_ARG     = -1,
    Q4_ERR_UNSUPPORTED     = -2,
    Q4_ERR_CUDA            = -3,
    Q4_ERR_WORKSPACE_SMALL = -4,
    Q4_ERR_ALIGNMENT       = -5,
    Q4_ERR_NOT_READY       = -6
} Q4Status;

/* ---- Data Types ---- */
typedef enum Q4DType {
    Q4_DTYPE_F16   = 0,
    Q4_DTYPE_BF16  = 1,
    Q4_DTYPE_F32   = 2,
    Q4_DTYPE_E4M3  = 3,
    Q4_DTYPE_I32   = 4
} Q4DType;

/* ---- EXL3 Codebooks ---- */
typedef enum Q4Codebook {
    Q4_CB_3INST = 0,
    Q4_CB_MCG   = 1,
    Q4_CB_MUL1  = 2   /* Used by Qwen4-35B-A3B EXL3 4.08bpw v2 */
} Q4Codebook;

/* ---- Kernel Launch Flags (bitmask) ---- */
typedef enum Q4Flags {
    Q4_FLAG_NONE            = 0u,
    Q4_FLAG_PDL             = 1u << 0, /* Enable sm_121a Programmatic Dependent Launch */
    Q4_FLAG_EVICT_FIRST     = 1u << 1, /* Stream weights with L2::evict_first cache hint */
    Q4_FLAG_FUSED_ROT_IN    = 1u << 2, /* Fuse x*suh + FWHT128 in SMEM (eliminates rot_in launch) */
    Q4_FLAG_FUSED_MXFP8_OUT = 1u << 3, /* Fuse H_128 + suh_o + swizzled MXFP8 output quant */
    Q4_FLAG_REPLAY_SSM      = 1u << 4, /* Deferred GDN state write for speculative verify windows */
    Q4_FLAG_LOGITS_FULL     = 1u << 5, /* Also materialize full [M, V] BF16 screen logits */
    Q4_FLAG_XSM_ELIDE       = 1u << 6, /* Elide XSM write in HC up+mix when has_inj==1 */
    Q4_FLAG_CAUSAL          = 1u << 7, /* Causal masking in attention */
    Q4_FLAG_ACCUM_OUT       = 1u << 8  /* Add into output buffer instead of overwriting */
} Q4Flags;

/* ============================================================================
 * 0. CUDA Runtime / Stream / Memory / Graph C ABI (zero C++ exposure for Blood)
 * ============================================================================ */

typedef void* Q4Stream;
typedef void* Q4Event;
typedef void* Q4Graph;
typedef void* Q4GraphExec;

typedef struct Q4DeviceInfo {
    int32_t  device_id;
    int32_t  sm_major;
    int32_t  sm_minor;
    int32_t  sm_count;
    int32_t  l2_cache_bytes;
    int32_t  max_smem_per_block;
    int32_t  supports_pdl;
    int32_t  supports_mxfp8;
    uint64_t total_mem_bytes;
    uint64_t free_mem_bytes;
} Q4DeviceInfo;

typedef struct Q4WorkspaceReq {
    uint64_t scratch_bytes;        /* General transient scratch (split-K Z, counters, sort) */
    uint64_t mxfp8_act_bytes;      /* Swizzled MXFP8 activation + UE8M0 scale staging */
    uint64_t head_screen_bytes;    /* Head screen bmax / hot / uni / umask / ucount buffers */
    uint64_t gdn_wy_bytes;         /* GDN WY prefill inter-CTA L2 sync + sub_buf + h32_buf */
    uint64_t total_bytes;          /* Sum with 256-byte alignment padding */
} Q4WorkspaceReq;

uint32_t q4_abi_version(void);
int32_t  q4_last_cuda_error(void);
const char* q4_status_str(int32_t status);

int32_t  q4_cuda_device_info(int32_t device_id, Q4DeviceInfo* out_info);
int32_t  q4_cuda_set_device(int32_t device_id);
int32_t  q4_cuda_malloc(void** out_ptr, uint64_t bytes);
int32_t  q4_cuda_malloc_managed(void** out_ptr, uint64_t bytes);
int32_t  q4_cuda_malloc_host(void** out_ptr, uint64_t bytes);
int32_t  q4_cuda_free(void* ptr);
int32_t  q4_cuda_free_host(void* ptr);
int32_t  q4_cuda_memset_async(void* ptr, int32_t value, uint64_t bytes, Q4Stream stream);
int32_t  q4_cuda_memcpy_h2d_async(void* dst, const void* src, uint64_t bytes, Q4Stream stream);
int32_t  q4_cuda_memcpy_d2h_async(void* dst, const void* src, uint64_t bytes, Q4Stream stream);
int32_t  q4_cuda_memcpy_d2d_async(void* dst, const void* src, uint64_t bytes, Q4Stream stream);

int32_t  q4_cuda_stream_create(Q4Stream* out_stream);
int32_t  q4_cuda_stream_destroy(Q4Stream stream);
int32_t  q4_cuda_stream_sync(Q4Stream stream);
int32_t  q4_cuda_event_create(Q4Event* out_event);
int32_t  q4_cuda_event_destroy(Q4Event event);
int32_t  q4_cuda_event_record(Q4Event event, Q4Stream stream);
int32_t  q4_cuda_event_sync(Q4Event event);
int32_t  q4_cuda_event_elapsed_ms(float* out_ms, Q4Event start_ev, Q4Event end_ev);

int32_t  q4_cuda_graph_begin_capture(Q4Stream stream);
int32_t  q4_cuda_graph_end_capture(Q4Stream stream, Q4Graph* out_graph);
int32_t  q4_cuda_graph_instantiate(Q4Graph graph, Q4GraphExec* out_exec);
int32_t  q4_cuda_graph_launch(Q4GraphExec exec, Q4Stream stream);
int32_t  q4_cuda_graph_exec_destroy(Q4GraphExec exec);
int32_t  q4_cuda_graph_destroy(Q4Graph graph);

/* Query pre-allocation requirements for a given max batch/chunk size (zero hidden allocs). */
int32_t  q4_workspace_query(int32_t max_decode_rows, int32_t max_prefill_rows, Q4WorkspaceReq* out_req);

/* ============================================================================
 * 1. EXL3 Dense Decode & Prefill Dequant (mul1 trellis, K2=8/12/16)
 *
 * Trellis layout (matching Qwen4-35B-A3B EXL3 safetensors):
 *   Raw safetensors shape [K/16, N/16, 4*K2] as uint16 (i.e. [K/16, N/16, 2*K2] uint32?
 *   WAIT: exact tensor shape in checkpoint is [K/16, N/16, 8*K2] int16 = [K/16, N/16, 4*K2] uint32!).
 *   Specifically for 16x16=256 values at b=K2/2 bits: 256*(K2/2) bits = 128*K2 bits = 16*K2 bytes
 *   = 8*K2 int16 = 4*K2 uint32 words per tile:
 *     K2=8  (4-bit): 64 int16  = 32 uint32 words/tile (128 B/tile)
 *     K2=12 (6-bit): 96 int16  = 48 uint32 words/tile (192 B/tile)
 *     K2=16 (8-bit): 128 int16 = 64 uint32 words/tile (256 B/tile)
 *   `stride_k`  = uint32 words between consecutive K-tiles (default: (N/16) * 4*K2).
 *   `stride_nb` = uint32 words between consecutive 128-col N-blocks (default: 8 * 4*K2 = 32*K2).
 * ============================================================================ */

typedef struct Q4Exl3DenseDesc {
    const void* x;          /* Input [M, K] (BF16/F16/F32 if FUSED_ROT_IN, else rotated F16 xh) */
    const void* trellis;    /* uint32_t trellis words [K/16, N/16, 4*K2] */
    const void* suh;        /* F16 [K] input Hadamard scales (required if FUSED_ROT_IN) */
    const void* svh;        /* F16 [N] output Hadamard scales */
    const void* bias;       /* Optional F16 [N] bias (NULL if none) */
    void*       y;          /* Output [M, N] in y_dtype */
    void*       split_z;    /* Optional FP32 [SK, M, N] partial buffer (NULL if SK==1) */
    void*       counters;   /* Optional int32 [ceil(M/16) * (N/128)] arrival counters (zeroed at init) */
    int64_t     stride_k;   /* uint32 words between K tiles (0 -> default (N/16)*4*K2) */
    int64_t     stride_nb;  /* uint32 words between 128-col blocks (0 -> default 32*K2) */
    int32_t     m;          /* Rows (1..128 for decode/verify) */
    int32_t     n;          /* Output columns (multiple of 128) */
    int32_t     k;          /* Input features (multiple of 128) */
    int32_t     k2;         /* 2 * bits: 8 (4-bit), 12 (6-bit), 16 (8-bit) */
    int32_t     codebook;   /* Q4Codebook (default Q4_CB_MUL1) */
    int32_t     x_dtype;    /* Q4DType */
    int32_t     y_dtype;    /* Q4DType */
    int32_t     sk;         /* Split-K (0 -> auto GB10 48-SM wave-aligned) */
    uint32_t    flags;      /* Q4Flags */
} Q4Exl3DenseDesc;

int32_t q4_exl3_rot_in(const void* x, const void* suh, void* xh,
                       int32_t m, int32_t k, int32_t x_dtype,
                       uint32_t flags, Q4Stream stream);

int32_t q4_exl3_dense_decode(const Q4Exl3DenseDesc* desc, Q4Stream stream);

/* Load-time XOR-swizzled 0-spill EXL3 -> MXFP8 weight cache converter for prefill GEMMs.
 * Produces W_fp8 [N/64, K/64, 4096] (E4M3) and W_sc [N/64, K/64, 128] (UE8M0, 32-elem blocks)
 * with H_128 * svh folded into the quantized weight so prefill only applies suh*H_128 on X. */
typedef struct Q4Exl3ToMxfp8Desc {
    const void* trellis;    /* uint32_t [K/16, N/16, 4*K2] */
    const void* svh;        /* F16 [N] output Hadamard scales (NULL to skip svh fold) */
    void*       w_fp8;      /* Out: uint8_t [N/64, K/64, 4096] tiled E4M3 */
    void*       w_sc;       /* Out: uint8_t [N/64, K/64, 128] tiled UE8M0 */
    int64_t     stride_k;   /* 0 -> default */
    int64_t     stride_nb;  /* 0 -> default */
    int32_t     n;          /* Multiple of 128 */
    int32_t     k;          /* Multiple of 128 */
    int32_t     k2;         /* 8, 12, or 16 */
    int32_t     codebook;   /* Q4Codebook */
    uint32_t    flags;
} Q4Exl3ToMxfp8Desc;

int32_t q4_exl3_dequant_to_mxfp8(const Q4Exl3ToMxfp8Desc* desc, Q4Stream stream);

/* ============================================================================
 * 2. MoE Split-Block Router & EXL3 Routed/Shared MoE (Decode + MXFP8 Prefill)
 * ============================================================================ */

typedef struct Q4MoeRouteDesc {
    const void* x;          /* BF16 [M, K] input hidden states (K=2048) */
    const void* gate_w;     /* F16 [E, K] router weights (E=256, K=2048) */
    void*       logits;     /* Optional FP32 [M, E] scratch (NULL -> fused in-register top-k) */
    void*       expert_ids; /* Out: int32_t [M, topk] selected expert indices */
    void*       expert_wts; /* Out: float [M, topk] normalized softmax weights */
    int32_t     m;          /* Rows (1..8192) */
    int32_t     k;          /* 2048 */
    int32_t     num_experts;/* 256 */
    int32_t     topk;       /* 8 */
    int32_t     norm_topk;  /* 1 = renormalize top-k softmax weights */
    uint32_t    flags;      /* Q4_FLAG_PDL, Q4_FLAG_EVICT_FIRST */
} Q4MoeRouteDesc;

int32_t q4_moe_route_topk(const Q4MoeRouteDesc* desc, Q4Stream stream);

/* Decode routed EXL3 MoE (M=1..32):
 *   Step A (`q4_moe_exl3_gate_up_swiglu`):
 *     Reads BF16 x [M, K], fuses per-expert suh_g/suh_u + FWHT128 in SMEM,
 *     computes K2=8 Gate||Up EXL3, applies SwiGLU + suh_d + FWHT128 -> F16 xd [M, topk, inter].
 *   Step B (`q4_moe_exl3_down`):
 *     Reads F16 xd [M, topk, inter], computes K2=8 Down EXL3 + svh_d,
 *     accumulates weighted sum into y [M, K] (BF16/F32) with zero global split-K Z. */
typedef struct Q4MoeExl3DecodeDesc {
    const void* x;              /* BF16 [M, K] (for gate_up) */
    const void* xd;             /* F16 [M, topk, inter] rotated SwiGLU activations */
    const void* expert_ids;     /* int32_t [M, topk] */
    const void* expert_wts;     /* float [M, topk] */
    const void* gate_trellis;   /* uint32_t [E, K/16, inter/16, 4*K2] */
    const void* gate_suh;       /* F16 [E, K] */
    const void* gate_svh;       /* F16 [E, inter] */
    const void* up_trellis;     /* uint32_t [E, K/16, inter/16, 4*K2] */
    const void* up_suh;         /* F16 [E, K] */
    const void* up_svh;         /* F16 [E, inter] */
    const void* down_trellis;   /* uint32_t [E, inter/16, K/16, 4*K2] */
    const void* down_suh;       /* F16 [E, inter] */
    const void* down_svh;       /* F16 [E, K] */
    void*       y;              /* Out: BF16 or F32 [M, K] */
    void*       scratch;        /* Optional FP32 [SK, M, topk, 2, inter] for SK>1 gate||up */
    void*       counters;       /* Optional int32_t [M * topk * (inter/128)] arrival counters */
    int32_t     m;              /* Rows (1..32) */
    int32_t     k;              /* 2048 */
    int32_t     inter;          /* 512 */
    int32_t     num_experts;    /* 256 */
    int32_t     topk;           /* 8 */
    int32_t     k2;             /* 8 (4-bit routed) or 12 (6-bit shared) */
    int32_t     sk;             /* Split-K for gate||up (0 -> auto 48-SM wave-aligned) */
    int32_t     y_dtype;        /* Q4_DTYPE_BF16 or Q4_DTYPE_F32 */
    uint32_t    flags;          /* Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_ACCUM_OUT */
} Q4MoeExl3DecodeDesc;

int32_t q4_moe_exl3_gate_up_swiglu(const Q4MoeExl3DecodeDesc* desc, Q4Stream stream);
int32_t q4_moe_exl3_down(const Q4MoeExl3DecodeDesc* desc, Q4Stream stream);

/* Prefill persistent all-K=512 SMEM MXFP8 MoE Down (sm_121a native mxf8f6f4):
 *   Reads pre-quantized E4M3 activations sorted by expert, runs native m16n8k32
 *   block-scaled MMA, and scatters via red.global.add.noftz.f16x2 (or BF16). */
typedef struct Q4MoeMxfp8PrefillDownDesc {
    const void* x_fp8;          /* uint8_t [total_slots, K] E4M3 */
    const void* x_sc;           /* uint8_t [total_slots, K/32] UE8M0 */
    const void* w_fp8;          /* uint8_t [E, N/64, K/64, 4096] tiled E4M3 */
    const void* w_sc;           /* uint8_t [E, N/64, K/64, 128] tiled UE8M0 */
    const void* token_idx;      /* int32_t [total_slots] original row index */
    const void* slot_wts;       /* float [total_slots] routing weight */
    const void* expert_offsets; /* int32_t [E + 1] CSR offsets into sorted slots */
    void*       y;              /* Out: F16 or F32 [M, N] */
    int32_t     m;
    int32_t     n;              /* 2048 */
    int32_t     k;              /* 512 */
    int32_t     num_experts;    /* 256 */
    int32_t     total_slots;    /* M * topk */
    int32_t     y_dtype;        /* Q4_DTYPE_F16 or Q4_DTYPE_F32 */
    uint32_t    flags;
} Q4MoeMxfp8PrefillDownDesc;

int32_t q4_moe_mxfp8_prefill_down(const Q4MoeMxfp8PrefillDownDesc* desc, Q4Stream stream);

/* ============================================================================
 * 3. Native sm_121a MXFP8 Prefill GEMM & Hyper-Connections (HC)
 *
 * MXFP8 Tile Layout (shared by prefill GEMMs and HC):
 *   A_fp8: [M, K] row-major E4M3, A_sc: [M, K/32] UE8M0 (32 elements per scale)
 *   W_fp8: [N/64, K/64, 64, 64] tiled E4M3 (4096 B per 64x64 tile, row=n_in_tile, col=k_in_tile)
 *   W_sc:  [N/64, K/64, 64, 2]  tiled UE8M0 (128 B per 64x64 tile, 2 k-blocks of 32 per row)
 * ============================================================================ */

typedef struct Q4Mxfp8QuantDesc {
    const void* x;          /* Input [M, K] BF16/F16/F32 */
    const void* suh;        /* Optional F16 [K] Hadamard scale (NULL -> plain MXFP8 quant) */
    void*       x_fp8;      /* Out: uint8_t [M, K] E4M3 */
    void*       x_sc;       /* Out: uint8_t [M, K/32] UE8M0 */
    int32_t     m;
    int32_t     k;          /* Multiple of 128 */
    int32_t     x_dtype;
    int32_t     apply_fwht; /* 1 = apply x*suh -> FWHT128 -> MXFP8 */
    uint32_t    flags;
} Q4Mxfp8QuantDesc;

int32_t q4_mxfp8_quantize(const Q4Mxfp8QuantDesc* desc, Q4Stream stream);

typedef struct Q4Mxfp8GemmDesc {
    const void* a_fp8;      /* uint8_t [M, K] E4M3 */
    const void* a_sc;       /* uint8_t [M, K/32] UE8M0 */
    const void* w_fp8;      /* uint8_t [N/64, K/64, 4096] tiled E4M3 */
    const void* w_sc;       /* uint8_t [N/64, K/64, 128] tiled UE8M0 */
    const void* bias;       /* Optional F16 [N] */
    void*       y;          /* Out: [M, N] BF16/F16/F32 */
    int32_t     m;
    int32_t     n;          /* Multiple of 64 */
    int32_t     k;          /* Multiple of 64 */
    int32_t     y_dtype;
    float       alpha;      /* Output scale (default 1.0f) */
    uint32_t    flags;
} Q4Mxfp8GemmDesc;

int32_t q4_mxfp8_gemm_prefill(const Q4Mxfp8GemmDesc* desc, Q4Stream stream);

/* Hyper-Connection (HC) MXFP8 Decode & Prefill:
 *   H: [M, 4, 2048] BF16 (4 residual streams concatenated = [M, 8192])
 *   Down+Act: RMSNorm(H) @ W_down[272, 8192] -> ACT[M, 256] (SiLU) + INJ[M, 16]
 *   Up+Mix:   ACT[M, 256] @ W_up[8192, 256] -> mix(H, INJ) -> X_layer[M, 2048] + H_next[M, 8192] */
typedef struct Q4HcMxfp8Desc {
    const void* h_in;       /* BF16 [M, 8192] (4 streams x 2048) */
    const void* hc_norm_w;  /* F32 or BF16 [8192] RMSNorm weight */
    const void* w_down_fp8; /* uint8_t [ceil(N_down/64), K/64, 4096] MXFP8 */
    const void* w_down_sc;  /* uint8_t [ceil(N_down/64), K/64, 128] UE8M0 */
    const void* w_up_fp8;   /* uint8_t [ceil(N_up/64), LOW/64, 4096] MXFP8 */
    const void* w_up_sc;    /* uint8_t [ceil(N_up/64), LOW/64, 128] UE8M0 */
    void*       act;        /* BF16 [M, 256] intermediate bottleneck */
    void*       inj;        /* BF16 [M, 16] inject weights (NULL if final mixer) */
    void*       x_out;      /* BF16 [M, 2048] layer input (or mixed readout) */
    void*       h_out;      /* Optional BF16 [M, 8192] updated residual streams */
    void*       split_part; /* FP32 [SK, M, N_down] scratch for SK>1 */
    void*       counters;   /* int32_t [N_tiles] atomic arrival counters (zeroed at init) */
    int32_t     m;
    int32_t     k;          /* 8192 */
    int32_t     low;        /* 256 */
    int32_t     n_down;     /* 272 (256 + 16) or 256 */
    int32_t     n_up;       /* 2048 or 8192 */
    int32_t     norm_dtype; /* Q4_DTYPE_F32 or Q4_DTYPE_BF16 */
    float       eps;        /* 1e-6f */
    uint32_t    flags;      /* Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_XSM_ELIDE */
} Q4HcMxfp8Desc;

int32_t q4_hc_mxfp8_down_act(const Q4HcMxfp8Desc* desc, Q4Stream stream);
int32_t q4_hc_mxfp8_up_mix(const Q4HcMxfp8Desc* desc, Q4Stream stream);

/* ============================================================================
 * 4. Gated DeltaNet (GDN) Recurrence (Decode/Verify ReplaySSM) & Prefill WY Scan
 *
 * Qwen4-35B-A3B GDN dimensions: NK=16, NV=32, DK=128, DV=128, CONV_K=4.
 * State S layout: [NV, DV, DK] float32 (2,097,152 B/layer = 2.00 MiB/layer).
 * Conv state layout: [CONV_K - 1, 2*NK*DK + NV*DV] BF16 (= [3, 8192] BF16).
 * ============================================================================ */

typedef struct Q4GdnDecodeDesc {
    const void* qkv;        /* BF16 [M, 8192] = concat(Q[2048], K[2048], V[4096]) */
    const void* z;          /* BF16 [M, 4096] output gate projection */
    const void* a_proj;     /* F16/BF16 [M, 32] decay projection */
    const void* b_proj;     /* F16/BF16 [M, 32] beta projection */
    const void* conv_w;     /* BF16 [8192, 4] depthwise conv1d weights */
    const void* a_log;      /* FP32 [32] log decay base */
    const void* dt_bias;    /* FP32 [32] decay bias */
    const void* norm_w;     /* BF16 [128] per-head RMSNorm weight */
    void*       conv_state; /* BF16 [3, 8192] in/out conv ring state */
    void*       ssm_state;  /* FP32 [32, 128, 128] in/out recurrent state */
    void*       ssm_commit; /* Optional FP32 [32, 128, 128] deferred state snapshot (REPLAY_SSM) */
    void*       y;          /* Out: BF16 [M, 4096] gated normed output */
    int32_t     m;          /* 1..16 (decode or speculative verify window) */
    int32_t     commit_len; /* <= M: row index whose state is committed (REPLAY_SSM) */
    int32_t     ab_dtype;   /* Q4_DTYPE_F16 or Q4_DTYPE_BF16 */
    float       eps;        /* 1e-6f */
    uint32_t    flags;      /* Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_REPLAY_SSM */
} Q4GdnDecodeDesc;

int32_t q4_gdn_decode_step(const Q4GdnDecodeDesc* desc, Q4Stream stream);

/* Prefill Chunked WY GDN Scan (C=64, FP16 m16n8k16 MMA + ldmatrix.x4(.trans)):
 *   Processes T tokens in chunks of 64. Optionally fuses suh_o + H_128 + swizzled MXFP8
 *   output directly for out_proj (`Q4_FLAG_FUSED_MXFP8_OUT`). */
typedef struct Q4GdnWyPrefillDesc {
    const void* qkv;        /* BF16 [T, 8192] */
    const void* z;          /* BF16 [T, 4096] */
    const void* a_proj;     /* F16/BF16 [T, 32] */
    const void* b_proj;     /* F16/BF16 [T, 32] */
    const void* conv_w;     /* BF16 [8192, 4] */
    const void* a_log;      /* FP32 [32] */
    const void* dt_bias;    /* FP32 [32] */
    const void* norm_w;     /* BF16 [128] */
    const void* suh_o;      /* Optional F16 [4096] for Q4_FLAG_FUSED_MXFP8_OUT */
    void*       conv_state; /* BF16 [3, 8192] in/out */
    void*       ssm_state;  /* FP32 [32, 128, 128] in/out */
    void*       y;          /* Out: BF16 [T, 4096] (if !FUSED_MXFP8_OUT) */
    void*       mx_fp8;     /* Out: uint8_t [T, 4096] E4M3 (if FUSED_MXFP8_OUT) */
    void*       mx_sc;      /* Out: uint8_t [T, 128] UE8M0 (if FUSED_MXFP8_OUT) */
    void*       workspace;  /* Pre-allocated GDN WY workspace from q4_workspace_query */
    int32_t     t;          /* Sequence chunk length */
    int32_t     ab_dtype;   /* Q4_DTYPE_F16 or Q4_DTYPE_BF16 */
    float       eps;
    uint32_t    flags;      /* Q4_FLAG_FUSED_MXFP8_OUT */
} Q4GdnWyPrefillDesc;

int32_t q4_gdn_wy_prefill(const Q4GdnWyPrefillDesc* desc, Q4Stream stream);

/* ============================================================================
 * 5. Certified-Lossless 4-bit Shadow LM-Head Screen + Exact EXL3-8b Rescore
 *
 * Mathematical guarantee:
 *   For every 64-column vocab block b in [0, 3880):
 *     exact_logit[r, c] <= screen_logit[r, c] + ||x[r]||_2 * block_err[b]
 *   where block_err[b] = max_{c in block b} ||W_exact[c] - W_q4[c]||_2 (computed once at load).
 *   Step 1 (`q4_head_screen_fused`):
 *     Streams 4-bit packed shadow weights (254.3 MB) with L2::evict_first across all M rows
 *     (M=1..16 verify window), computes register-level block max `bmax[r, b]` and certified
 *     upper bound `bub[r, b] = bmax[r, b] + x_norm[r] * block_err[b]`, plus lower bound `row_lb[r]`.
 *     Optionally writes full `[M, V]` BF16 logits if `Q4_FLAG_LOGITS_FULL` is set.
 *   Step 2 (`q4_head_select_compact`):
 *     Selects every block with `bub[r, b] >= row_lb[r]` (plus top-K hot blocks for sampling)
 *     into compacted `uni_blocks[]`, `uni_masks[]`, `*uni_count`.
 *   Step 3 (`q4_head_rescore_exl3`):
 *     Evaluates exact EXL3 8-bit (`K2=16`, `mul1`) dot products ONLY on `uni_blocks[0..*uni_count)`
 *     and updates exact argmax (`out_tokens[r]`, `out_scores[r]`) and/or `logits[r, c]`.
 * ============================================================================ */

typedef struct Q4HeadScreenDesc {
    const void* x;          /* BF16 [M, K] final hidden states (K=2048) */
    const void* xh;         /* F16 [M, K] Hadamard-rotated x for EXL3 exact rescore (NULL -> fused) */
    /* 4-bit affine shadow head (packed group-64):
     *   q4_w:  uint32_t [V/64, K/64, 64, 8] (4-bit nibbles, 64 cols x 64 K = 2048 B/tile)
     *   q4_sc: F16      [V/64, K/64, 64]    per-group scales
     *   q4_zr: F16      [V/64, K/64, 64]    per-group zero-points
     *   block_err: FP32 [V/64]              certified max L2 quant error per 64-col block */
    const void* q4_w;
    const void* q4_sc;
    const void* q4_zr;
    const void* block_err;
    /* Exact EXL3 8-bit lm_head for sparse rescore of certified hot blocks */
    const void* exl3_trellis; /* uint32_t [K/16, V/16, 64] (K2=16) */
    const void* exl3_suh;     /* F16 [K] */
    const void* exl3_svh;     /* F16 [V] */
    /* Scratch buffers (from q4_workspace_query.head_screen_bytes) */
    void*       bmax;       /* FP32 [M, V/64] */
    void*       bub;        /* FP32 [M, V/64] certified upper bounds */
    void*       row_lb;     /* FP32 [M] certified lower bound per row */
    void*       uni_blocks; /* uint32_t [max_hot_total] unique hot block IDs */
    void*       uni_masks;  /* uint32_t [max_hot_total] bitmask of active rows (M<=32) */
    void*       uni_count;  /* uint32_t [1] count of unique hot blocks */
    /* Outputs */
    void*       logits;     /* Optional BF16 [M, V] (required if Q4_FLAG_LOGITS_FULL) */
    void*       out_tokens; /* Out: int32_t [M] exact certified argmax token IDs */
    void*       out_scores; /* Out: float [M] exact certified top-1 logit */
    int32_t     m;          /* 1..16 (decode / verify window) */
    int32_t     v;          /* 248320 (multiple of 64) */
    int32_t     k;          /* 2048 (multiple of 128) */
    int32_t     min_hot;    /* Minimum hot blocks per row (default 16 = 1024 cols) */
    int32_t     max_hot;    /* Hard cap on hot blocks per row (e.g. 64) */
    uint32_t    flags;      /* Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_LOGITS_FULL */
} Q4HeadScreenDesc;

/* Build 4-bit shadow head + mathematically certified block_err[V/64] from exact EXL3 8-bit lm_head (load-time). */
int32_t q4_head_build_shadow_from_exl3(const void* exl3_trellis, const void* exl3_suh, const void* exl3_svh,
                                       void* q4_w, void* q4_sc, void* q4_zr, void* block_err,
                                       int32_t v, int32_t k, Q4Stream stream);

/* Full 3-stage certified-lossless LM-head screen + exact rescore (graph-capture safe, PDL chained). */
int32_t q4_head_screen_and_rescore(const Q4HeadScreenDesc* desc, Q4Stream stream);

/* ============================================================================
 * 6. Sparse QSA Attention (Decode Paged GQA + Prefill union4) & Glue Kernels
 * ============================================================================ */

typedef struct Q4AttnDecodeDesc {
    const void* q;          /* BF16 [M, NQ, HD] (16 heads x 256) */
    const void* q_gate;     /* Optional BF16 [M, NQ, HD] sigmoid output gate (NULL -> none) */
    const void* k_cache;    /* BF16 [num_pages, page_size, NKV, HD] */
    const void* v_cache;    /* BF16 [num_pages, page_size, NKV, HD] */
    const void* page_table; /* int32_t [max_pages] page indices for this sequence */
    void*       y;          /* Out: BF16 [M, NQ, HD] */
    int32_t     m;          /* 1..16 query rows (decode / verify window) */
    int32_t     seq_len;    /* Total KV length including the M new tokens */
    int32_t     page_size;  /* e.g. 16 or 64 */
    int32_t     nq;         /* 16 */
    int32_t     nkv;        /* 2 */
    int32_t     hd;         /* 256 */
    float       scale;      /* 1 / sqrt(256) = 0.0625f */
    uint32_t    flags;      /* Q4_FLAG_PDL | Q4_FLAG_CAUSAL */
} Q4AttnDecodeDesc;

int32_t q4_attn_decode_gqa(const Q4AttnDecodeDesc* desc, Q4Stream stream);

/* Prefill union4 4-Row Sparse QSA Attention (ex2.approx, vectorized bitmask, VS_STRIDE=264). */
typedef struct Q4AttnUnion4Desc {
    const void* q;          /* BF16 [T, NQ, HD] */
    const void* q_gate;     /* Optional BF16 [T, NQ, HD] */
    const void* k;          /* BF16 [S, NKV, HD] */
    const void* v;          /* BF16 [S, NKV, HD] */
    const void* block_mask; /* Optional uint32_t [ceil(T/4), ceil(S/(64*32))] bitmask (NULL -> dense causal) */
    void*       y;          /* Out: BF16 [T, NQ, HD] */
    int32_t     t;          /* Query rows */
    int32_t     s;          /* Key/Value rows */
    int32_t     q_offset;   /* Position offset of query row 0 */
    int32_t     nq;         /* 16 */
    int32_t     nkv;        /* 2 */
    int32_t     hd;         /* 256 */
    float       scale;      /* 0.0625f */
    uint32_t    flags;      /* Q4_FLAG_CAUSAL */
} Q4AttnUnion4Desc;

int32_t q4_attn_prefill_union4(const Q4AttnUnion4Desc* desc, Q4Stream stream);

/* ---- Essential Glue Kernels (PDL + CUDA Graph safe) ---- */

int32_t q4_rmsnorm(const void* x, const void* w, void* y,
                   int32_t m, int32_t d, int32_t w_dtype, float eps,
                   uint32_t flags, Q4Stream stream);

int32_t q4_qk_norm_rope(void* q, void* k, const void* q_norm_w, const void* k_norm_w,
                        const void* positions, int32_t m, int32_t nq, int32_t nkv,
                        int32_t hd, int32_t rope_dim, float rope_theta, float eps,
                        uint32_t flags, Q4Stream stream);

int32_t q4_embed_gather(const void* table_bf16, const void* token_ids_i32, void* y_bf16,
                        int32_t m, int32_t d, int32_t vocab_size,
                        uint32_t flags, Q4Stream stream);

int32_t q4_argmax_bf16(const void* logits_bf16, void* out_tokens_i32, void* out_scores_f32,
                       int32_t m, int32_t v, uint32_t flags, Q4Stream stream);

#ifdef __cplusplus
}
#endif

#endif /* Q4_KERNELS_H */
