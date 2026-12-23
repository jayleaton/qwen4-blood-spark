#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Minimal CUDA Driver API ABI definitions (no cuda.h dependency required on non-GPU hosts).
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef void *CUgraph;
typedef void *CUgraphExec;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0
#define CU_STREAM_NON_BLOCKING 0x1u
#define CU_EVENT_DISABLE_TIMING 0x2u
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL 1
#define CU_MEMHOSTREGISTER_PORTABLE 0x01u
#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02u

#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION 11

typedef union {
    uint8_t pad[64];
    int programmaticStreamSerializationAllowed;
} cu_launch_attr_val_t;

typedef struct {
    int id;
    int pad;
    cu_launch_attr_val_t value;
} cu_launch_attr_t;

typedef struct {
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    CUstream hStream;
    cu_launch_attr_t *attrs;
    unsigned int numAttrs;
} cu_launch_config_t;

typedef struct {
    void *lib;
    int initialized;
    CUdevice device;
    CUcontext ctx;

    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemHostRegister)(void *, size_t, unsigned int);
    CUresult (*cuMemHostUnregister)(void *);
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned int);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
    CUresult (*cuStreamBeginCapture)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*cuGraphInstantiateLegacy)(CUgraphExec *, CUgraph, void *, char *, size_t);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
    CUresult (*cuLaunchKernelEx)(const cu_launch_config_t *, CUfunction, void **, void **);
} cuda_drv_t;

static cuda_drv_t g_drv;
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;

// ---------- Blood-side descriptors (must match pkg/cuda_ffi/types.blood) ----------

typedef struct {
    uint64_t scratch_bytes;
    uint64_t mxfp8_act_bytes;
    uint64_t head_screen_bytes;
    uint64_t gdn_wy_bytes;
    uint64_t total_bytes;
} q4_ws_req_t;

typedef struct {
    uint64_t trellis;
    uint64_t suh;
    uint64_t svh;
    uint32_t k;
    uint32_t n;
    uint32_t bpw;
    uint32_t mul1;
} q4_exl3_mat_t;

typedef struct {
    uint64_t codes;
    uint64_t scales;
    uint32_t k;
    uint32_t n;
    uint32_t flags;
} q4_mxfp8_mat_t;

typedef struct {
    uint64_t hc_norm;
    q4_mxfp8_mat_t down;
    q4_mxfp8_mat_t up;
    uint64_t block_inject;
    uint32_t has_inject;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    float eps;
} q4_hc_weights_t;

typedef struct {
    uint64_t gate_trellis;
    uint64_t gate_suh;
    uint64_t gate_svh;
    uint64_t up_trellis;
    uint64_t up_suh;
    uint64_t up_svh;
    uint64_t down_trellis;
    uint64_t down_suh;
    uint64_t down_svh;
    uint64_t router_w;
    uint64_t shared_gate_w;
    q4_exl3_mat_t shared_gate;
    q4_exl3_mat_t shared_up;
    q4_exl3_mat_t shared_down;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t expert_bpw;
    uint32_t expert_mul1;
} q4_moe_weights_t;

typedef struct {
    uint64_t shadow_q4;
    uint64_t shadow_sc;
    uint64_t shadow_zr;
    uint64_t block_err;
    q4_exl3_mat_t exact_head;
    uint32_t min_hot;
    uint32_t max_hot;
} q4_head_screen_t;

// ---------- Lane 2 `kernels/include/q4_kernels.h` ABI v1 exact mirror ----------

typedef struct {
    const void *x;
    const void *trellis;
    const void *suh;
    const void *svh;
    const void *bias;
    void *y;
    void *split_z;
    void *counters;
    int64_t stride_k;
    int64_t stride_nb;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t k2;
    int32_t codebook;
    int32_t x_dtype;
    int32_t y_dtype;
    int32_t sk;
    uint32_t flags;
} k_exl3_dense_desc_t;

typedef struct {
    const void *trellis;
    const void *svh;
    void *w_fp8;
    void *w_sc;
    int64_t stride_k;
    int64_t stride_nb;
    int32_t n;
    int32_t k;
    int32_t k2;
    int32_t codebook;
    uint32_t flags;
} k_exl3_to_mxfp8_desc_t;

typedef struct {
    const void *x;
    const void *gate_w;
    void *logits;
    void *expert_ids;
    void *expert_wts;
    int32_t m;
    int32_t k;
    int32_t num_experts;
    int32_t topk;
    int32_t norm_topk;
    uint32_t flags;
} k_moe_route_desc_t;

typedef struct {
    const void *x;
    const void *xd;
    const void *expert_ids;
    const void *expert_wts;
    const void *gate_trellis;
    const void *gate_suh;
    const void *gate_svh;
    const void *up_trellis;
    const void *up_suh;
    const void *up_svh;
    const void *down_trellis;
    const void *down_suh;
    const void *down_svh;
    void *y;
    void *scratch;
    void *counters;
    int32_t m;
    int32_t k;
    int32_t inter;
    int32_t num_experts;
    int32_t topk;
    int32_t k2;
    int32_t sk;
    int32_t y_dtype;
    uint32_t flags;
} k_moe_exl3_decode_desc_t;

typedef struct {
    const void *x;
    const void *suh;
    void *x_fp8;
    void *x_sc;
    int32_t m;
    int32_t k;
    int32_t x_dtype;
    int32_t apply_fwht;
    uint32_t flags;
} k_mxfp8_quant_desc_t;

typedef struct {
    const void *a_fp8;
    const void *a_sc;
    const void *w_fp8;
    const void *w_sc;
    const void *bias;
    void *y;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t y_dtype;
    float alpha;
    uint32_t flags;
} k_mxfp8_gemm_desc_t;

typedef struct {
    const void *h_in;
    const void *hc_norm_w;
    const void *w_down_fp8;
    const void *w_down_sc;
    const void *w_up_fp8;
    const void *w_up_sc;
    void *act;
    void *inj;
    void *x_out;
    void *h_out;
    void *split_part;
    void *counters;
    int32_t m;
    int32_t k;
    int32_t low;
    int32_t n_down;
    int32_t n_up;
    int32_t norm_dtype;
    float eps;
    uint32_t flags;
} k_hc_mxfp8_desc_t;

typedef struct {
    const void *qkv;
    const void *z;
    const void *a_proj;
    const void *b_proj;
    const void *conv_w;
    const void *a_log;
    const void *dt_bias;
    const void *norm_w;
    void *conv_state;
    void *ssm_state;
    void *ssm_commit;
    void *y;
    int32_t m;
    int32_t commit_len;
    int32_t ab_dtype;
    float eps;
    uint32_t flags;
} k_gdn_decode_desc_t;

typedef struct {
    const void *qkv;
    const void *z;
    const void *a_proj;
    const void *b_proj;
    const void *conv_w;
    const void *a_log;
    const void *dt_bias;
    const void *norm_w;
    const void *suh_o;
    void *conv_state;
    void *ssm_state;
    void *y;
    void *mx_fp8;
    void *mx_sc;
    void *workspace;
    int32_t t;
    int32_t ab_dtype;
    float eps;
    uint32_t flags;
} k_gdn_wy_prefill_desc_t;

typedef struct {
    const void *x;
    const void *xh;
    const void *q4_w;
    const void *q4_sc;
    const void *q4_zr;
    const void *block_err;
    const void *exl3_trellis;
    const void *exl3_suh;
    const void *exl3_svh;
    void *bmax;
    void *bub;
    void *row_lb;
    void *uni_blocks;
    void *uni_masks;
    void *uni_count;
    void *logits;
    void *out_tokens;
    void *out_scores;
    int32_t m;
    int32_t v;
    int32_t k;
    int32_t min_hot;
    int32_t max_hot;
    uint32_t flags;
} k_head_screen_desc_t;

typedef struct {
    const void *q;
    const void *q_gate;
    const void *k_cache;
    const void *v_cache;
    const void *page_table;
    void *y;
    int32_t m;
    int32_t seq_len;
    int32_t page_size;
    int32_t nq;
    int32_t nkv;
    int32_t hd;
    float scale;
    uint32_t flags;
} k_attn_decode_desc_t;

typedef struct {
    const void *q;
    const void *q_gate;
    const void *k;
    const void *v;
    const void *block_mask;
    void *y;
    int32_t t;
    int32_t s;
    int32_t q_offset;
    int32_t nq;
    int32_t nkv;
    int32_t hd;
    float scale;
    uint32_t flags;
} k_attn_union4_desc_t;

typedef struct {
    void *lib;
    uint32_t (*abi_version)(void);
    int32_t (*workspace_query)(int32_t, int32_t, q4_ws_req_t *);
    int32_t (*exl3_dense_decode)(const k_exl3_dense_desc_t *, void *);
    int32_t (*exl3_dequant_to_mxfp8)(const k_exl3_to_mxfp8_desc_t *, void *);
    int32_t (*moe_route_topk)(const k_moe_route_desc_t *, void *);
    int32_t (*moe_exl3_gate_up_swiglu)(const k_moe_exl3_decode_desc_t *, void *);
    int32_t (*moe_exl3_down)(const k_moe_exl3_decode_desc_t *, void *);
    int32_t (*mxfp8_quantize)(const k_mxfp8_quant_desc_t *, void *);
    int32_t (*mxfp8_gemm_prefill)(const k_mxfp8_gemm_desc_t *, void *);
    int32_t (*hc_mxfp8_down_act)(const k_hc_mxfp8_desc_t *, void *);
    int32_t (*hc_mxfp8_up_mix)(const k_hc_mxfp8_desc_t *, void *);
    int32_t (*gdn_decode_step)(const k_gdn_decode_desc_t *, void *);
    int32_t (*gdn_wy_prefill)(const k_gdn_wy_prefill_desc_t *, void *);
    int32_t (*head_build_shadow_from_exl3)(const void *, const void *, const void *, void *, void *, void *, void *, int32_t, int32_t, void *);
    int32_t (*head_screen_and_rescore)(const k_head_screen_desc_t *, void *);
    int32_t (*attn_decode_gqa)(const k_attn_decode_desc_t *, void *);
    int32_t (*attn_prefill_union4)(const k_attn_union4_desc_t *, void *);
    int32_t (*rmsnorm)(const void *, const void *, void *, int32_t, int32_t, int32_t, float, uint32_t, void *);
    int32_t (*qk_norm_rope)(void *, void *, const void *, const void *, const void *, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, uint32_t, void *);
    int32_t (*embed_gather)(const void *, const void *, void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*argmax_bf16)(const void *, void *, void *, int32_t, int32_t, uint32_t, void *);
} q4_kern_t;

static q4_kern_t g_kern;

typedef struct {
    void *lib;
    int32_t (*embed_expand4)(const void *, const void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_gated_up_mix)(const void *, const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*hc_norm_4stream)(const void *, const void *, void *, void *, int32_t, int32_t, float, void *);
    int32_t (*hc_split_act_inj)(const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_apply_inject)(void *, const void *, const void *, int32_t, int32_t, void *);
    int32_t (*hc_stream_mean)(const void *, void *, int32_t, int32_t, void *);
    int32_t (*f16_matvec_bf16)(const void *, const void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*gdn_decode_sigmoid)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, void *, int32_t, int32_t, float, uint32_t, void *);
    int32_t (*full_attn_qkv_prep)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*attn_decode_gqa_dyn)(const void *, const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void *);
    int32_t (*kv_gather_paged)(const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*swiglu_mul)(const void *, const void *, void *, int32_t, void *);
    int32_t (*shared_expert_accum)(void *, const void *, const void *, int32_t, int32_t, void *);
    int32_t (*ple_apply)(void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, float, void *);
    int32_t (*gdn_state_replay)(const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, int32_t, uint32_t, void *);
    int32_t (*ple_conv_replay)(const void *, void *, int32_t, int32_t, void *);
    int32_t (*embed_bf16)(const void *, const void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*bf16_gemm)(const void *, const void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*dflash2_concat_taps)(const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, void *);
    int32_t (*dflash2_dyn_conv)(const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*dflash2_qk_norm_rope)(const void *, void *, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_ring_scatter)(const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*dflash2_block_attn)(const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*argmax_f32)(const void *, void *, void *, void *, int32_t, int32_t, void *);
    int32_t (*dflash2_selector_walk)(const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_down_act)(const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void *);
    int32_t (*moe_route_topk)(const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*shared_expert_accum_f32)(void *, const void *, const void *, const void *, int32_t, int32_t, void *);
    int32_t (*head_screen_and_rescore)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*head_shadow_f32_logits)(const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*mxfp8_gemm_small_m)(const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*kl_row_stats)(const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*moe_exl3_down_grouped_det)(const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*shared_expert_accum_slots_f32)(void *, const void *, const void *, const void *, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_gated_up_reduce)(const void *, const void *, void *, int32_t, int32_t, void *);
    int32_t (*moe_prefill_hist)(const void *, void *, int32_t, int32_t, void *);
    int32_t (*moe_prefill_permute)(const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*moe_prefill_unpermute_accum)(const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, void *);
} q4_glue_t;

static q4_glue_t g_glue;

// Lazy pinned host staging ring (1 MiB) so small decode/verify HtoD async transfers (PLE, token/pos IDs) never stall!
static uint8_t *g_pin_ring = NULL;
static size_t g_pin_ring_cap = 0;
static size_t g_pin_ring_off = 0;

static uint8_t *alloc_pinned_stage(size_t len) {
    if (len == 0 || len > 65536) return NULL;
    if (!g_pin_ring && g_drv.initialized && g_drv.cuMemHostRegister) {
        size_t cap = 1024u * 1024u;
        void *p = NULL;
        if (posix_memalign(&p, 4096, cap) == 0 && p) {
            if (g_drv.cuMemHostRegister(p, cap, CU_MEMHOSTREGISTER_PORTABLE) == CUDA_SUCCESS) {
                g_pin_ring = (uint8_t *)p;
                g_pin_ring_cap = cap;
                g_pin_ring_off = 0;
            } else {
                free(p);
            }
        }
    }
    if (!g_pin_ring) return NULL;
    size_t aligned = (len + 255u) & ~255u;
    if (g_pin_ring_off + aligned > g_pin_ring_cap) g_pin_ring_off = 0;
    uint8_t *dst = g_pin_ring + g_pin_ring_off;
    g_pin_ring_off += aligned;
    return dst;
}

// Lazy prefill device workspace (192 MiB) for Tensor Core HC & Grouped MoE prefill (0 bytes used during decode/mock!)
static uint64_t g_prefill_ws = 0;
static uint64_t g_prefill_ws_bytes = 0;

static uint64_t ensure_prefill_ws(uint64_t need) {
    if (g_prefill_ws != 0 && g_prefill_ws_bytes >= need) return g_prefill_ws;
    if (!g_drv.initialized || !g_drv.cuMemAlloc) return 0;
    uint64_t alloc_sz = need > (192ull * 1024ull * 1024ull) ? need : (192ull * 1024ull * 1024ull);
    if (g_prefill_ws != 0) {
        g_drv.cuMemFree((CUdeviceptr)g_prefill_ws);
        g_prefill_ws = 0;
        g_prefill_ws_bytes = 0;
    }
    CUdeviceptr p = 0;
    if (g_drv.cuMemAlloc(&p, (size_t)alloc_sz) != CUDA_SUCCESS) return 0;
    g_prefill_ws = (uint64_t)p;
    g_prefill_ws_bytes = alloc_sz;
    return g_prefill_ws;
}

static void *sym_req(void *lib, const char *name, int *missing) {
    void *p = dlsym(lib, name);
    if (!p && missing) *missing = 1;
    return p;
}

static int copy_cpath(const uint8_t *s, size_t n, char *buf, size_t cap) {
    if (!s || n == 0 || n >= cap) return -1;
    memcpy(buf, s, n);
    buf[n] = '\0';
    return 0;
}

// ---------- CUDA Driver API ----------

int32_t q4_cuda_init(int32_t device_ordinal) {
    pthread_mutex_lock(&g_init_mu);
    if (g_drv.initialized) {
        if (g_drv.cuCtxSetCurrent && g_drv.ctx) g_drv.cuCtxSetCurrent(g_drv.ctx);
        pthread_mutex_unlock(&g_init_mu);
        return 0;
    }

    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        pthread_mutex_unlock(&g_init_mu);
        return -1;
    }

    int missing = 0;
    g_drv.lib = lib;
    g_drv.cuInit = sym_req(lib, "cuInit", &missing);
    g_drv.cuDeviceGet = sym_req(lib, "cuDeviceGet", &missing);
    g_drv.cuDeviceGetName = sym_req(lib, "cuDeviceGetName", &missing);
    g_drv.cuDeviceGetAttribute = sym_req(lib, "cuDeviceGetAttribute", &missing);
    g_drv.cuDevicePrimaryCtxRetain = sym_req(lib, "cuDevicePrimaryCtxRetain", &missing);
    g_drv.cuCtxSetCurrent = sym_req(lib, "cuCtxSetCurrent", &missing);
    g_drv.cuMemGetInfo = sym_req(lib, "cuMemGetInfo_v2", &missing);
    g_drv.cuMemAlloc = sym_req(lib, "cuMemAlloc_v2", &missing);
    g_drv.cuMemFree = sym_req(lib, "cuMemFree_v2", &missing);
    g_drv.cuMemHostRegister = dlsym(lib, "cuMemHostRegister_v2");
    g_drv.cuMemHostUnregister = dlsym(lib, "cuMemHostUnregister");
    g_drv.cuMemHostGetDevicePointer = dlsym(lib, "cuMemHostGetDevicePointer_v2");
    g_drv.cuMemcpyHtoD = sym_req(lib, "cuMemcpyHtoD_v2", &missing);
    g_drv.cuMemcpyHtoDAsync = sym_req(lib, "cuMemcpyHtoDAsync_v2", &missing);
    g_drv.cuMemcpyDtoH = sym_req(lib, "cuMemcpyDtoH_v2", &missing);
    g_drv.cuMemcpyDtoHAsync = sym_req(lib, "cuMemcpyDtoHAsync_v2", &missing);
    g_drv.cuMemcpyDtoDAsync = sym_req(lib, "cuMemcpyDtoDAsync_v2", &missing);
    g_drv.cuMemsetD8Async = sym_req(lib, "cuMemsetD8Async", &missing);
    g_drv.cuStreamCreate = sym_req(lib, "cuStreamCreate", &missing);
    g_drv.cuStreamDestroy = sym_req(lib, "cuStreamDestroy_v2", &missing);
    g_drv.cuStreamSynchronize = sym_req(lib, "cuStreamSynchronize", &missing);
    g_drv.cuEventCreate = sym_req(lib, "cuEventCreate", &missing);
    g_drv.cuEventDestroy = sym_req(lib, "cuEventDestroy_v2", &missing);
    g_drv.cuEventRecord = sym_req(lib, "cuEventRecord", &missing);
    g_drv.cuEventSynchronize = sym_req(lib, "cuEventSynchronize", &missing);
    g_drv.cuEventElapsedTime = sym_req(lib, "cuEventElapsedTime", &missing);
    g_drv.cuStreamBeginCapture = sym_req(lib, "cuStreamBeginCapture_v2", &missing);
    g_drv.cuStreamEndCapture = sym_req(lib, "cuStreamEndCapture", &missing);
    g_drv.cuGraphInstantiateWithFlags = dlsym(lib, "cuGraphInstantiateWithFlags");
    g_drv.cuGraphInstantiateLegacy = dlsym(lib, "cuGraphInstantiate_v2");
    g_drv.cuGraphLaunch = sym_req(lib, "cuGraphLaunch", &missing);
    g_drv.cuGraphExecDestroy = sym_req(lib, "cuGraphExecDestroy", &missing);
    g_drv.cuGraphDestroy = sym_req(lib, "cuGraphDestroy", &missing);
    g_drv.cuModuleLoadData = sym_req(lib, "cuModuleLoadData", &missing);
    g_drv.cuModuleUnload = sym_req(lib, "cuModuleUnload", &missing);
    g_drv.cuModuleGetFunction = sym_req(lib, "cuModuleGetFunction", &missing);
    g_drv.cuLaunchKernel = sym_req(lib, "cuLaunchKernel", &missing);
    g_drv.cuLaunchKernelEx = dlsym(lib, "cuLaunchKernelEx");

    if (missing) {
        dlclose(lib);
        memset(&g_drv, 0, sizeof(g_drv));
        pthread_mutex_unlock(&g_init_mu);
        return -2;
    }

    CUresult rc = g_drv.cuInit(0);
    if (rc != CUDA_SUCCESS) { pthread_mutex_unlock(&g_init_mu); return rc; }
    rc = g_drv.cuDeviceGet(&g_drv.device, device_ordinal);
    if (rc != CUDA_SUCCESS) { pthread_mutex_unlock(&g_init_mu); return rc; }
    rc = g_drv.cuDevicePrimaryCtxRetain(&g_drv.ctx, g_drv.device);
    if (rc != CUDA_SUCCESS) { pthread_mutex_unlock(&g_init_mu); return rc; }
    rc = g_drv.cuCtxSetCurrent(g_drv.ctx);
    if (rc != CUDA_SUCCESS) { pthread_mutex_unlock(&g_init_mu); return rc; }

    g_drv.initialized = 1;
    pthread_mutex_unlock(&g_init_mu);
    return 0;
}

int32_t q4_cuda_device_info(
    uint8_t *name_buf, size_t name_cap, uint64_t *out_name_len,
    int32_t *out_sm_major, int32_t *out_sm_minor, int32_t *out_sm_count,
    uint64_t *out_free_mem, uint64_t *out_total_mem
) {
    if (!g_drv.initialized) return -1;
    char tmp[256];
    memset(tmp, 0, sizeof(tmp));
    CUresult rc = g_drv.cuDeviceGetName(tmp, (int)sizeof(tmp), g_drv.device);
    if (rc != CUDA_SUCCESS) return rc;
    size_t nlen = strlen(tmp);
    if (nlen > name_cap) nlen = name_cap;
    if (name_buf && nlen > 0) memcpy(name_buf, tmp, nlen);
    *out_name_len = (uint64_t)nlen;

    rc = g_drv.cuDeviceGetAttribute(out_sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_drv.device);
    if (rc != CUDA_SUCCESS) return rc;
    rc = g_drv.cuDeviceGetAttribute(out_sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_drv.device);
    if (rc != CUDA_SUCCESS) return rc;
    rc = g_drv.cuDeviceGetAttribute(out_sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, g_drv.device);
    if (rc != CUDA_SUCCESS) return rc;

    size_t free_b = 0, total_b = 0;
    rc = g_drv.cuMemGetInfo(&free_b, &total_b);
    if (rc != CUDA_SUCCESS) return rc;
    *out_free_mem = (uint64_t)free_b;
    *out_total_mem = (uint64_t)total_b;
    return 0;
}

int32_t q4_cuda_mem_alloc(uint64_t bytes, uint64_t *out_ptr) {
    if (!g_drv.initialized) return -1;
    CUdeviceptr p = 0;
    CUresult rc = g_drv.cuMemAlloc(&p, (size_t)bytes);
    if (rc == CUDA_SUCCESS) *out_ptr = (uint64_t)p;
    return rc;
}

int32_t q4_cuda_mem_free(uint64_t ptr) {
    if (!g_drv.initialized) return -1;
    if (ptr == 0) return 0;
    return g_drv.cuMemFree((CUdeviceptr)ptr);
}

int32_t q4_cuda_memcpy_htod_sync(uint64_t dst, const uint8_t *src, size_t len) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    return g_drv.cuMemcpyHtoD((CUdeviceptr)dst, src, len);
}

int32_t q4_cuda_memcpy_htod_async(uint64_t dst, const uint8_t *src, size_t len, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    uint8_t *pin = alloc_pinned_stage(len);
    if (pin) {
        memcpy(pin, src, len);
        return g_drv.cuMemcpyHtoDAsync((CUdeviceptr)dst, pin, len, (CUstream)(uintptr_t)stream);
    }
    return g_drv.cuMemcpyHtoDAsync((CUdeviceptr)dst, src, len, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_memcpy_htod_raw_async(uint64_t dst, uint64_t host_ptr, uint64_t len, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    return g_drv.cuMemcpyHtoDAsync((CUdeviceptr)dst, (const void *)(uintptr_t)host_ptr, (size_t)len, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_memcpy_dtoh_sync(uint8_t *dst, size_t len, uint64_t src) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    return g_drv.cuMemcpyDtoH(dst, (CUdeviceptr)src, len);
}

int32_t q4_cuda_memcpy_dtoh_async(uint8_t *dst, size_t len, uint64_t src, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    return g_drv.cuMemcpyDtoHAsync(dst, (CUdeviceptr)src, len, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_memcpy_dtod_async(uint64_t dst, uint64_t src, uint64_t len, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    return g_drv.cuMemcpyDtoDAsync((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)len, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_memset_async(uint64_t dst, uint8_t val, uint64_t len, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    if (len == 0) return 0;
    return g_drv.cuMemsetD8Async((CUdeviceptr)dst, val, (size_t)len, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_stream_create(uint64_t *out_stream) {
    if (!g_drv.initialized) return -1;
    CUstream s = NULL;
    CUresult rc = g_drv.cuStreamCreate(&s, CU_STREAM_NON_BLOCKING);
    if (rc == CUDA_SUCCESS) *out_stream = (uint64_t)(uintptr_t)s;
    return rc;
}

int32_t q4_cuda_stream_destroy(uint64_t stream) {
    if (!g_drv.initialized) return -1;
    if (stream == 0) return 0;
    return g_drv.cuStreamDestroy((CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_stream_sync(uint64_t stream) {
    if (!g_drv.initialized) return -1;
    return g_drv.cuStreamSynchronize((CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_event_create(uint32_t timing, uint64_t *out_event) {
    if (!g_drv.initialized) return -1;
    CUevent ev = NULL;
    unsigned int flags = timing ? 0u : CU_EVENT_DISABLE_TIMING;
    CUresult rc = g_drv.cuEventCreate(&ev, flags);
    if (rc == CUDA_SUCCESS) *out_event = (uint64_t)(uintptr_t)ev;
    return rc;
}

int32_t q4_cuda_event_destroy(uint64_t ev) {
    if (!g_drv.initialized) return -1;
    if (ev == 0) return 0;
    return g_drv.cuEventDestroy((CUevent)(uintptr_t)ev);
}

int32_t q4_cuda_event_record(uint64_t ev, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    return g_drv.cuEventRecord((CUevent)(uintptr_t)ev, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_event_elapsed_ms(uint64_t start_ev, uint64_t end_ev, float *out_ms) {
    if (!g_drv.initialized) return -1;
    CUresult rc = g_drv.cuEventSynchronize((CUevent)(uintptr_t)end_ev);
    if (rc != CUDA_SUCCESS) return rc;
    return g_drv.cuEventElapsedTime(out_ms, (CUevent)(uintptr_t)start_ev, (CUevent)(uintptr_t)end_ev);
}

int32_t q4_cuda_graph_begin_capture(uint64_t stream) {
    if (!g_drv.initialized) return -1;
    return g_drv.cuStreamBeginCapture((CUstream)(uintptr_t)stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}

int32_t q4_cuda_graph_end_capture(uint64_t stream, uint64_t *out_graph) {
    if (!g_drv.initialized) return -1;
    CUgraph g = NULL;
    CUresult rc = g_drv.cuStreamEndCapture((CUstream)(uintptr_t)stream, &g);
    if (rc == CUDA_SUCCESS) *out_graph = (uint64_t)(uintptr_t)g;
    return rc;
}

int32_t q4_cuda_graph_instantiate(uint64_t graph, uint64_t *out_exec) {
    if (!g_drv.initialized) return -1;
    CUgraphExec ex = NULL;
    CUresult rc = -1;
    if (g_drv.cuGraphInstantiateWithFlags) {
        rc = g_drv.cuGraphInstantiateWithFlags(&ex, (CUgraph)(uintptr_t)graph, 0ULL);
    } else if (g_drv.cuGraphInstantiateLegacy) {
        rc = g_drv.cuGraphInstantiateLegacy(&ex, (CUgraph)(uintptr_t)graph, NULL, NULL, 0);
    }
    if (rc == CUDA_SUCCESS) *out_exec = (uint64_t)(uintptr_t)ex;
    return rc;
}

int32_t q4_cuda_graph_launch(uint64_t exec, uint64_t stream) {
    if (!g_drv.initialized) return -1;
    return g_drv.cuGraphLaunch((CUgraphExec)(uintptr_t)exec, (CUstream)(uintptr_t)stream);
}

int32_t q4_cuda_graph_exec_destroy(uint64_t exec) {
    if (!g_drv.initialized) return -1;
    if (exec == 0) return 0;
    return g_drv.cuGraphExecDestroy((CUgraphExec)(uintptr_t)exec);
}

int32_t q4_cuda_graph_destroy(uint64_t graph) {
    if (!g_drv.initialized) return -1;
    if (graph == 0) return 0;
    return g_drv.cuGraphDestroy((CUgraph)(uintptr_t)graph);
}

int32_t q4_cuda_module_load_data(const uint8_t *image, size_t image_len, uint64_t *out_mod) {
    if (!g_drv.initialized) return -1;
    if (!image || image_len == 0) return -3;
    CUmodule m = NULL;
    CUresult rc = g_drv.cuModuleLoadData(&m, image);
    if (rc == CUDA_SUCCESS) *out_mod = (uint64_t)(uintptr_t)m;
    return rc;
}

int32_t q4_cuda_module_unload(uint64_t mod) {
    if (!g_drv.initialized) return -1;
    if (mod == 0) return 0;
    return g_drv.cuModuleUnload((CUmodule)(uintptr_t)mod);
}

int32_t q4_cuda_module_get_func(uint64_t mod, const uint8_t *name, size_t name_len, uint64_t *out_fn) {
    if (!g_drv.initialized) return -1;
    char cname[512];
    if (copy_cpath(name, name_len, cname, sizeof(cname)) != 0) return -3;
    CUfunction fn = NULL;
    CUresult rc = g_drv.cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)mod, cname);
    if (rc == CUDA_SUCCESS) *out_fn = (uint64_t)(uintptr_t)fn;
    return rc;
}

int32_t q4_cuda_launch_u64_ex(
    uint64_t fn,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem_bytes, uint64_t stream, uint32_t enable_pdl,
    const uint64_t *args, size_t arg_count
) {
    if (!g_drv.initialized) return -1;
    if (arg_count > 16) return -3;
    uint64_t local_args[16];
    void *ptrs[16];
    for (size_t i = 0; i < arg_count; i++) {
        local_args[i] = args[i];
        ptrs[i] = &local_args[i];
    }
    if (enable_pdl && g_drv.cuLaunchKernelEx) {
        cu_launch_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;

        cu_launch_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.gridDimX = gx; cfg.gridDimY = gy; cfg.gridDimZ = gz;
        cfg.blockDimX = bx; cfg.blockDimY = by; cfg.blockDimZ = bz;
        cfg.sharedMemBytes = smem_bytes;
        cfg.hStream = (CUstream)(uintptr_t)stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return g_drv.cuLaunchKernelEx(&cfg, (CUfunction)(uintptr_t)fn, ptrs, NULL);
    }
    return g_drv.cuLaunchKernel((CUfunction)(uintptr_t)fn, gx, gy, gz, bx, by, bz, smem_bytes, (CUstream)(uintptr_t)stream, ptrs, NULL);
}

// ---------- Host mmap / Unified-Memory Prewarm / Load-Time MXFP8 Tiling ----------

int32_t q4_cuda_host_mmap_ro(const uint8_t *path, size_t path_len, uint64_t *out_ptr, uint64_t *out_len) {
    char cpath[4096];
    if (copy_cpath(path, path_len, cpath, sizeof(cpath)) != 0) return -3;
    int fd = open(cpath, O_RDONLY);
    if (fd < 0) return -errno;
    struct stat st;
    if (fstat(fd, &st) != 0) { int e = errno; close(fd); return -e; }
    size_t sz = (size_t)st.st_size;
    if (sz == 0) { close(fd); *out_ptr = 0; *out_len = 0; return 0; }
    void *p = mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0);
    int e = errno;
    close(fd);
    if (p == MAP_FAILED) return -e;
    (void)madvise(p, sz, MADV_SEQUENTIAL);
    *out_ptr = (uint64_t)(uintptr_t)p;
    *out_len = (uint64_t)sz;
    return 0;
}

int32_t q4_cuda_host_munmap(uint64_t ptr, uint64_t len) {
    if (ptr == 0 || len == 0) return 0;
    if (munmap((void *)(uintptr_t)ptr, (size_t)len) != 0) return -errno;
    return 0;
}

int32_t q4_cuda_host_read_slice(uint64_t base_ptr, uint64_t total_len, uint64_t offset, uint8_t *dst, size_t dst_len) {
    if (offset > total_len || dst_len > total_len - offset) return -3;
    if (dst_len == 0) return 0;
    memcpy(dst, (const uint8_t *)(uintptr_t)base_ptr + offset, dst_len);
    return 0;
}

typedef struct {
    const volatile uint8_t *base;
    size_t start;
    size_t end;
    uint64_t acc;
} prewarm_task_t;

static void *prewarm_worker(void *arg) {
    prewarm_task_t *t = (prewarm_task_t *)arg;
    uint64_t sum = 0;
    for (size_t off = t->start; off < t->end; off += 4096) sum += t->base[off];
    t->acc = sum;
    return NULL;
}

int32_t q4_cuda_prewarm_mmap(uint64_t ptr, uint64_t len, uint32_t threads, uint64_t *out_checksum) {
    if (ptr == 0 || len == 0) { *out_checksum = 0; return 0; }
    uint32_t nt = threads < 1 ? 1 : (threads > 8 ? 8 : threads);
    pthread_t tids[16];
    prewarm_task_t tasks[16];
    size_t chunk = (((size_t)len + nt - 1) / nt + 4095) & ~(size_t)4095;
    uint32_t launched = 0;
    for (uint32_t i = 0; i < nt; i++) {
        size_t s = (size_t)i * chunk;
        if (s >= (size_t)len) break;
        size_t e = s + chunk;
        if (e > (size_t)len) e = (size_t)len;
        tasks[i].base = (const volatile uint8_t *)(uintptr_t)ptr;
        tasks[i].start = s; tasks[i].end = e; tasks[i].acc = 0;
        if (pthread_create(&tids[i], NULL, prewarm_worker, &tasks[i]) == 0) launched++;
        else prewarm_worker(&tasks[i]);
    }
    uint64_t total = 0;
    for (uint32_t i = 0; i < launched; i++) { pthread_join(tids[i], NULL); total += tasks[i].acc; }
    // Switch PLE mmap to MADV_RANDOM after prewarm so random token lookups don't trigger sequential eviction.
    (void)madvise((void *)(uintptr_t)ptr, (size_t)len, MADV_RANDOM);
    *out_checksum = total;
    return 0;
}

int32_t q4_cuda_host_register(uint64_t ptr, uint64_t len, uint64_t *out_dev_ptr) {
    if (!g_drv.initialized || !g_drv.cuMemHostRegister) return -1;
    CUresult rc = g_drv.cuMemHostRegister((void *)(uintptr_t)ptr, (size_t)len,
                                          CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
    if (rc != CUDA_SUCCESS) return rc;
    if (g_drv.cuMemHostGetDevicePointer) {
        CUdeviceptr dp = 0;
        rc = g_drv.cuMemHostGetDevicePointer(&dp, (void *)(uintptr_t)ptr, 0);
        if (rc == CUDA_SUCCESS) *out_dev_ptr = (uint64_t)dp;
        return rc;
    }
    *out_dev_ptr = ptr;
    return 0;
}

int32_t q4_cuda_host_unregister(uint64_t ptr) {
    if (!g_drv.initialized || !g_drv.cuMemHostUnregister) return -1;
    if (ptr == 0) return 0;
    return g_drv.cuMemHostUnregister((void *)(uintptr_t)ptr);
}

int32_t q4_cuda_drop_page_cache(const uint8_t *path, size_t path_len) {
    char cpath[4096];
    if (copy_cpath(path, path_len, cpath, sizeof(cpath)) != 0) return -3;
    int fd = open(cpath, O_RDONLY);
    if (fd < 0) return -errno;
    int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return rc == 0 ? 0 : -rc;
}

static float f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint8_t f32_to_e4m3(float x) {
    if (!(x == x)) return 0x7Fu;
    uint8_t sign = x < 0.0f ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.001953125f) return sign;
    uint32_t bits;
    memcpy(&bits, &ax, 4);
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        int shift = 1 - exp;
        uint32_t sub = (0x800000u | mant) >> (20 + shift);
        if (sub > 7u) sub = 7u;
        return (uint8_t)(sign | (uint8_t)sub);
    }
    uint32_t m3 = (mant + 0x080000u) >> 20;
    if (m3 >= 8u) { m3 = 0; exp++; }
    if (exp >= 15) {
        if (exp > 15 || m3 > 6u) return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)m3);
}

static uint8_t host_ue8m0_from_amax(float amax, float *inv_out) {
    if (!(amax > 1e-30f)) { *inv_out = 0.0f; return 127u; }
    float q = amax * (1.0f / 448.0f);
    uint32_t qb;
    memcpy(&qb, &q, 4);
    uint32_t e = (qb + 0x007FFFFFu) >> 23;
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
    uint32_t ib = (254u - e) << 23;
    memcpy(inv_out, &ib, 4);
    return (uint8_t)e;
}

static float bf16_to_f32_scalar(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static uint16_t f32_to_bf16_scalar(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding = 0x7FFFu + lsb;
    return (uint16_t)((bits + rounding) >> 16);
}

int32_t q4_cuda_upload_f16_plus_bias_to_f32(uint64_t dst_f32, uint64_t host_f16, uint64_t count, float bias) {
    if (!g_drv.initialized) return -1;
    if (count == 0) return 0;
    float *tmp = (float *)malloc((size_t)count * sizeof(float));
    if (!tmp) return -4;
    const uint16_t *src = (const uint16_t *)(uintptr_t)host_f16;
    for (uint64_t i = 0; i < count; i++) tmp[i] = f16_to_f32_scalar(src[i]) + bias;
    CUresult rc = g_drv.cuMemcpyHtoD((CUdeviceptr)dst_f32, tmp, (size_t)count * sizeof(float));
    free(tmp);
    return rc;
}

int32_t q4_cuda_upload_bf16_plus_bias_to_bf16(uint64_t dst_bf16, uint64_t host_bf16, uint64_t count, float bias) {
    if (!g_drv.initialized) return -1;
    if (count == 0) return 0;
    uint16_t *tmp = (uint16_t *)malloc((size_t)count * sizeof(uint16_t));
    if (!tmp) return -4;
    const uint16_t *src = (const uint16_t *)(uintptr_t)host_bf16;
    for (uint64_t i = 0; i < count; i++) tmp[i] = f32_to_bf16_scalar(bf16_to_f32_scalar(src[i]) + bias);
    CUresult rc = g_drv.cuMemcpyHtoD((CUdeviceptr)dst_bf16, tmp, (size_t)count * sizeof(uint16_t));
    free(tmp);
    return rc;
}

int32_t q4_cuda_upload_bf16_to_f32(uint64_t dst_f32, uint64_t host_bf16, uint64_t count) {
    if (!g_drv.initialized) return -1;
    if (count == 0) return 0;
    float *tmp = (float *)malloc((size_t)count * sizeof(float));
    if (!tmp) return -4;
    const uint16_t *src = (const uint16_t *)(uintptr_t)host_bf16;
    for (uint64_t i = 0; i < count; i++) tmp[i] = bf16_to_f32_scalar(src[i]);
    CUresult rc = g_drv.cuMemcpyHtoD((CUdeviceptr)dst_f32, tmp, (size_t)count * sizeof(float));
    free(tmp);
    return rc;
}

// Converts host F16 matrices A[rows_a, k] (and optional B[rows_b, k] appended vertically), multiplied by `scale`,
// directly into Lane 2's tiled MXFP8 layout [ceil(N/64), K/64, 64, 64] E4M3 + [ceil(N/64), K/64, 64, 2] UE8M0.
int32_t q4_cuda_host_f16_to_mxfp8_tiled_scaled(
    uint64_t host_f16_a, uint32_t rows_a,
    uint64_t host_f16_b, uint32_t rows_b,
    uint32_t k, float scale, uint64_t dst_fp8, uint64_t dst_sc, uint64_t stream
) {
    (void)stream;
    if (!g_drv.initialized) return -1;
    uint32_t n_tot = rows_a + rows_b;
    uint32_t n_tiles = (n_tot + 63u) / 64u;
    uint32_t k_tiles = k / 64u;
    size_t fp8_bytes = (size_t)n_tiles * k_tiles * 4096u;
    size_t sc_bytes = (size_t)n_tiles * k_tiles * 128u;
    uint8_t *h_fp8 = (uint8_t *)calloc(1, fp8_bytes);
    uint8_t *h_sc = (uint8_t *)malloc(sc_bytes);
    if (!h_fp8 || !h_sc) { free(h_fp8); free(h_sc); return -4; }
    memset(h_sc, 127, sc_bytes);

    const uint16_t *pa = (const uint16_t *)(uintptr_t)host_f16_a;
    const uint16_t *pb = (const uint16_t *)(uintptr_t)host_f16_b;

    for (uint32_t r = 0; r < n_tot; r++) {
        const uint16_t *row_ptr = (r < rows_a) ? (pa + (size_t)r * k) : (pb + (size_t)(r - rows_a) * k);
        uint32_t n64 = r >> 6;
        uint32_t n_loc = r & 63u;
        for (uint32_t kb = 0; kb < k_tiles; kb++) {
            size_t tile_idx = (size_t)n64 * k_tiles + kb;
            uint8_t *tile_fp8 = h_fp8 + tile_idx * 4096u + n_loc * 64u;
            uint8_t *tile_sc = h_sc + tile_idx * 128u + n_loc * 2u;
            for (uint32_t sub = 0; sub < 2u; sub++) {
                float vals[32];
                float amax = 0.0f;
                uint32_t k0 = kb * 64u + sub * 32u;
                for (uint32_t j = 0; j < 32u; j++) {
                    float v = f16_to_f32_scalar(row_ptr[k0 + j]) * scale;
                    vals[j] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float inv = 0.0f;
                tile_sc[sub] = host_ue8m0_from_amax(amax, &inv);
                for (uint32_t j = 0; j < 32u; j++) {
                    tile_fp8[sub * 32u + j] = f32_to_e4m3(vals[j] * inv);
                }
            }
        }
    }

    CUresult rc1 = g_drv.cuMemcpyHtoD((CUdeviceptr)dst_fp8, h_fp8, fp8_bytes);
    CUresult rc2 = (rc1 == CUDA_SUCCESS) ? g_drv.cuMemcpyHtoD((CUdeviceptr)dst_sc, h_sc, sc_bytes) : rc1;
    free(h_fp8);
    free(h_sc);
    return rc2;
}

int32_t q4_cuda_host_f16_to_mxfp8_tiled(
    uint64_t host_f16_a, uint32_t rows_a,
    uint64_t host_f16_b, uint32_t rows_b,
    uint32_t k, uint64_t dst_fp8, uint64_t dst_sc, uint64_t stream
) {
    return q4_cuda_host_f16_to_mxfp8_tiled_scaled(host_f16_a, rows_a, host_f16_b, rows_b, k, 1.0f, dst_fp8, dst_sc, stream);
}

int32_t q4_cuda_host_bf16_to_mxfp8_tiled(
    uint64_t host_bf16, uint32_t rows, uint32_t k,
    uint64_t dst_fp8, uint64_t dst_sc, uint64_t stream
) {
    (void)stream;
    if (!g_drv.initialized) return -1;
    uint32_t n_tiles = (rows + 63u) / 64u;
    uint32_t k_tiles = k / 64u;
    size_t fp8_bytes = (size_t)n_tiles * k_tiles * 4096u;
    size_t sc_bytes = (size_t)n_tiles * k_tiles * 128u;
    uint8_t *h_fp8 = (uint8_t *)calloc(1, fp8_bytes);
    uint8_t *h_sc = (uint8_t *)malloc(sc_bytes);
    if (!h_fp8 || !h_sc) { free(h_fp8); free(h_sc); return -4; }
    memset(h_sc, 127, sc_bytes);

    const uint16_t *src = (const uint16_t *)(uintptr_t)host_bf16;
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t *row_ptr = src + (size_t)r * k;
        uint32_t n64 = r >> 6;
        uint32_t n_loc = r & 63u;
        for (uint32_t kb = 0; kb < k_tiles; kb++) {
            size_t tile_idx = (size_t)n64 * k_tiles + kb;
            uint8_t *tile_fp8 = h_fp8 + tile_idx * 4096u + n_loc * 64u;
            uint8_t *tile_sc = h_sc + tile_idx * 128u + n_loc * 2u;
            for (uint32_t sub = 0; sub < 2u; sub++) {
                float vals[32];
                float amax = 0.0f;
                uint32_t k0 = kb * 64u + sub * 32u;
                for (uint32_t j = 0; j < 32u; j++) {
                    float v = bf16_to_f32_scalar(row_ptr[k0 + j]);
                    vals[j] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float inv = 0.0f;
                tile_sc[sub] = host_ue8m0_from_amax(amax, &inv);
                for (uint32_t j = 0; j < 32u; j++) {
                    tile_fp8[sub * 32u + j] = f32_to_e4m3(vals[j] * inv);
                }
            }
        }
    }

    CUresult rc1 = g_drv.cuMemcpyHtoD((CUdeviceptr)dst_fp8, h_fp8, fp8_bytes);
    CUresult rc2 = (rc1 == CUDA_SUCCESS) ? g_drv.cuMemcpyHtoD((CUdeviceptr)dst_sc, h_sc, sc_bytes) : rc1;
    free(h_fp8);
    free(h_sc);
    return rc2;
}

// ---------- Lane 2 Kernel Shared Library Bridge (libq4_kernels.so ABI v1) ----------

static void try_load_glue_near(const char *kernels_cpath) {
    if (g_glue.lib) return;
    char cand[4096];
    const char *env_p = getenv("Q4_GLUE_SO");
    void *glib = NULL;
    if (env_p && env_p[0]) glib = dlopen(env_p, RTLD_NOW | RTLD_LOCAL);
    if (!glib && kernels_cpath) {
        const char *slash = strrchr(kernels_cpath, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - kernels_cpath);
            if (dlen + 64 < sizeof(cand)) {
                snprintf(cand, sizeof(cand), "%.*s/libq4_glue.so", (int)dlen, kernels_cpath);
                glib = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            }
            if (!glib && dlen + 64 < sizeof(cand)) {
                snprintf(cand, sizeof(cand), "%.*s/../../pkg/cuda_ffi/libq4_glue.so", (int)dlen, kernels_cpath);
                glib = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            }
        }
    }
    if (!glib) glib = dlopen("pkg/cuda_ffi/libq4_glue.so", RTLD_NOW | RTLD_LOCAL);
    if (!glib) glib = dlopen("./libq4_glue.so", RTLD_NOW | RTLD_LOCAL);
    if (!glib) return;

    memset(&g_glue, 0, sizeof(g_glue));
    g_glue.lib = glib;
    g_glue.embed_expand4 = dlsym(glib, "q4g_embed_expand4");
    g_glue.hc_gated_up_mix = dlsym(glib, "q4g_hc_gated_up_mix");
    g_glue.hc_norm_4stream = dlsym(glib, "q4g_hc_norm_4stream");
    g_glue.hc_split_act_inj = dlsym(glib, "q4g_hc_split_act_inj");
    g_glue.hc_apply_inject = dlsym(glib, "q4g_hc_apply_inject");
    g_glue.hc_stream_mean = dlsym(glib, "q4g_hc_stream_mean");
    g_glue.f16_matvec_bf16 = dlsym(glib, "q4g_f16_matvec_bf16");
    g_glue.gdn_decode_sigmoid = dlsym(glib, "q4g_gdn_decode_sigmoid");
    g_glue.full_attn_qkv_prep = dlsym(glib, "q4g_full_attn_qkv_prep");
    g_glue.attn_decode_gqa_dyn = dlsym(glib, "q4g_attn_decode_gqa_dyn");
    g_glue.kv_gather_paged = dlsym(glib, "q4g_kv_gather_paged");
    g_glue.swiglu_mul = dlsym(glib, "q4g_swiglu_mul");
    g_glue.shared_expert_accum = dlsym(glib, "q4g_shared_expert_accum");
    g_glue.ple_apply = dlsym(glib, "q4g_ple_apply");
    g_glue.gdn_state_replay = dlsym(glib, "q4g_gdn_state_replay");
    g_glue.ple_conv_replay = dlsym(glib, "q4g_ple_conv_replay");
    g_glue.embed_bf16 = dlsym(glib, "q4g_embed_bf16");
    g_glue.bf16_gemm = dlsym(glib, "q4g_bf16_gemm");
    g_glue.dflash2_concat_taps = dlsym(glib, "q4g_dflash2_concat_taps");
    g_glue.dflash2_dyn_conv = dlsym(glib, "q4g_dflash2_dyn_conv");
    g_glue.dflash2_qk_norm_rope = dlsym(glib, "q4g_dflash2_qk_norm_rope");
    g_glue.dflash2_ring_scatter = dlsym(glib, "q4g_dflash2_ring_scatter");
    g_glue.dflash2_block_attn = dlsym(glib, "q4g_dflash2_block_attn");
    g_glue.argmax_f32 = dlsym(glib, "q4g_argmax_f32");
    g_glue.dflash2_selector_walk = dlsym(glib, "q4g_dflash2_selector_walk");
    g_glue.hc_down_act = dlsym(glib, "q4g_hc_down_act");
    g_glue.moe_route_topk = dlsym(glib, "q4g_moe_route_topk");
    g_glue.shared_expert_accum_f32 = dlsym(glib, "q4g_shared_expert_accum_f32");
    g_glue.head_screen_and_rescore = dlsym(glib, "q4g_head_screen_and_rescore");
    g_glue.head_shadow_f32_logits = dlsym(glib, "q4g_head_shadow_f32_logits");
    g_glue.mxfp8_gemm_small_m = dlsym(glib, "q4g_mxfp8_gemm_small_m");
    g_glue.kl_row_stats = dlsym(glib, "q4g_kl_row_stats");
    g_glue.moe_exl3_down_grouped_det = dlsym(glib, "q4g_moe_exl3_down_grouped_det");
    g_glue.shared_expert_accum_slots_f32 = dlsym(glib, "q4g_shared_expert_accum_slots_f32");
    g_glue.hc_gated_up_reduce = dlsym(glib, "q4g_hc_gated_up_reduce");
    g_glue.moe_prefill_hist = dlsym(glib, "q4g_moe_prefill_hist");
    g_glue.moe_prefill_permute = dlsym(glib, "q4g_moe_prefill_permute");
    g_glue.moe_prefill_unpermute_accum = dlsym(glib, "q4g_moe_prefill_unpermute_accum");
}

int32_t q4_cuda_load_kernels(const uint8_t *so_path, size_t so_path_len, int32_t *out_abi_ver) {
    char cpath[4096];
    if (copy_cpath(so_path, so_path_len, cpath, sizeof(cpath)) != 0) return -3;
    void *lib = dlopen(cpath, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return -1;

    memset(&g_kern, 0, sizeof(g_kern));
    g_kern.lib = lib;
    g_kern.abi_version = dlsym(lib, "q4_abi_version");
    g_kern.workspace_query = dlsym(lib, "q4_workspace_query");
    g_kern.exl3_dense_decode = dlsym(lib, "q4_exl3_dense_decode");
    g_kern.exl3_dequant_to_mxfp8 = dlsym(lib, "q4_exl3_dequant_to_mxfp8");
    g_kern.moe_route_topk = dlsym(lib, "q4_moe_route_topk");
    g_kern.moe_exl3_gate_up_swiglu = dlsym(lib, "q4_moe_exl3_gate_up_swiglu");
    g_kern.moe_exl3_down = dlsym(lib, "q4_moe_exl3_down");
    g_kern.mxfp8_quantize = dlsym(lib, "q4_mxfp8_quantize");
    g_kern.mxfp8_gemm_prefill = dlsym(lib, "q4_mxfp8_gemm_prefill");
    g_kern.hc_mxfp8_down_act = dlsym(lib, "q4_hc_mxfp8_down_act");
    g_kern.hc_mxfp8_up_mix = dlsym(lib, "q4_hc_mxfp8_up_mix");
    g_kern.gdn_decode_step = dlsym(lib, "q4_gdn_decode_step");
    g_kern.gdn_wy_prefill = dlsym(lib, "q4_gdn_wy_prefill");
    g_kern.head_build_shadow_from_exl3 = dlsym(lib, "q4_head_build_shadow_from_exl3");
    g_kern.head_screen_and_rescore = dlsym(lib, "q4_head_screen_and_rescore");
    g_kern.attn_decode_gqa = dlsym(lib, "q4_attn_decode_gqa");
    g_kern.attn_prefill_union4 = dlsym(lib, "q4_attn_prefill_union4");
    g_kern.rmsnorm = dlsym(lib, "q4_rmsnorm");
    g_kern.qk_norm_rope = dlsym(lib, "q4_qk_norm_rope");
    g_kern.embed_gather = dlsym(lib, "q4_embed_gather");
    g_kern.argmax_bf16 = dlsym(lib, "q4_argmax_bf16");

    try_load_glue_near(cpath);

    *out_abi_ver = g_kern.abi_version ? (int32_t)g_kern.abi_version() : 0;
    return 0;
}

int32_t q4_cuda_k_workspace_query(int32_t max_decode_rows, int32_t max_prefill_rows, q4_ws_req_t *out_req) {
    if (!g_kern.workspace_query) return -6;
    return g_kern.workspace_query(max_decode_rows, max_prefill_rows, out_req);
}

int32_t q4_cuda_k_build_head_screen(uint64_t stream, const q4_exl3_mat_t *exact_head, const q4_head_screen_t *dst_screen) {
    if (!g_kern.head_build_shadow_from_exl3) return -6;
    return g_kern.head_build_shadow_from_exl3(
        (const void *)(uintptr_t)exact_head->trellis,
        (const void *)(uintptr_t)exact_head->suh,
        (const void *)(uintptr_t)exact_head->svh,
        (void *)(uintptr_t)dst_screen->shadow_q4,
        (void *)(uintptr_t)dst_screen->shadow_sc,
        (void *)(uintptr_t)dst_screen->shadow_zr,
        (void *)(uintptr_t)dst_screen->block_err,
        (int32_t)exact_head->n,
        (int32_t)exact_head->k,
        (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_k_embed_gather(uint64_t stream, uint64_t embed_bf16, uint64_t token_ids_i32, uint64_t out_bf16, uint32_t m, uint32_t hidden_size, uint32_t vocab_size, uint32_t flags) {
    if (!g_kern.embed_gather) return -6;
    return g_kern.embed_gather(
        (const void *)(uintptr_t)embed_bf16, (const void *)(uintptr_t)token_ids_i32,
        (void *)(uintptr_t)out_bf16, (int32_t)m, (int32_t)hidden_size, (int32_t)vocab_size,
        flags, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_k_rmsnorm(uint64_t stream, uint64_t x, uint64_t w, uint64_t y, uint32_t m, uint32_t d, int32_t w_dtype, float eps, uint32_t flags) {
    if (!g_kern.rmsnorm) return -6;
    return g_kern.rmsnorm(
        (const void *)(uintptr_t)x, (const void *)(uintptr_t)w, (void *)(uintptr_t)y,
        (int32_t)m, (int32_t)d, w_dtype, eps, flags, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_k_qk_norm_rope(uint64_t stream, uint64_t q, uint64_t k, uint64_t q_norm_w, uint64_t k_norm_w, uint64_t positions, uint32_t m, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rope_dim, float rope_theta, float eps, uint32_t flags) {
    if (!g_kern.qk_norm_rope) return -6;
    return g_kern.qk_norm_rope(
        (void *)(uintptr_t)q, (void *)(uintptr_t)k,
        (const void *)(uintptr_t)q_norm_w, (const void *)(uintptr_t)k_norm_w,
        (const void *)(uintptr_t)positions,
        (int32_t)m, (int32_t)nq, (int32_t)nkv, (int32_t)hd, (int32_t)rope_dim,
        rope_theta, eps, flags, (void *)(uintptr_t)stream
    );
}

static uint64_t g_last_hc_h_ptr = 0;
static uint64_t g_last_hc_rinv_ptr = 0;
static uint32_t g_last_hc_m = 0;
static uint64_t g_last_hc_normed_h_ptr = 0;
static uint32_t g_last_hc_normed_m = 0;

int32_t q4_cuda_k_hc_down_act(uint64_t stream, uint64_t h_in, const q4_hc_weights_t *w, uint64_t act_out, uint64_t inj_out, uint64_t split_part, uint64_t counters, uint32_t m, uint32_t flags) {
    g_last_hc_rinv_ptr = 0;
    g_last_hc_normed_h_ptr = 0;

    // 1. Fast Tensor Core MXFP8 prefill HC Down for M >= 64 (32x faster than scalar decode kernel!)
    if (m >= 64u && g_glue.hc_norm_4stream && g_glue.hc_split_act_inj &&
        g_kern.mxfp8_quantize && g_kern.mxfp8_gemm_prefill && w->down.k == 8192u) {
        const uint32_t slab = 2816u;
        const uint32_t n_pad = ((w->down.n + 63u) / 64u) * 64u;
        const uint64_t rinv_sz = ((uint64_t)slab * 4u * 4u + 255u) & ~255ull;
        const uint64_t hnorm_sz = ((uint64_t)slab * w->down.k * 2u + 255u) & ~255ull;
        const uint64_t hfp8_sz  = ((uint64_t)slab * w->down.k + 255u) & ~255ull;
        const uint64_t hsc_sz   = ((uint64_t)slab * (w->down.k / 32u) + 255u) & ~255ull;
        const uint64_t raw_sz   = ((uint64_t)slab * n_pad * 2u + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(rinv_sz + hnorm_sz + hfp8_sz + hsc_sz + raw_sz);
        if (ws != 0) {
            uint64_t d_rinv  = ws;
            uint64_t d_hnorm = d_rinv + rinv_sz;
            uint64_t d_hfp8  = d_hnorm + hnorm_sz;
            uint64_t d_hsc   = d_hfp8 + hfp8_sz;
            uint64_t d_raw   = d_hsc + hsc_sz;
            uint32_t d_stream = w->down.k / w->hc_count;
            for (uint32_t r0 = 0; r0 < m; r0 += slab) {
                uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
                uint64_t h_sl = h_in + (uint64_t)r0 * w->down.k * 2u;
                uint64_t a_sl = act_out + (uint64_t)r0 * w->hc_lowrank * 2u;
                uint64_t i_sl = w->has_inject ? (inj_out + (uint64_t)r0 * (w->down.n - w->hc_lowrank) * 2u) : 0;
                int32_t rc = g_glue.hc_norm_4stream(
                    (const void *)(uintptr_t)h_sl, (const void *)(uintptr_t)w->hc_norm,
                    (void *)(uintptr_t)d_rinv, (void *)(uintptr_t)d_hnorm,
                    (int32_t)rm, (int32_t)d_stream, w->eps, (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;
                k_mxfp8_quant_desc_t qd;
                memset(&qd, 0, sizeof(qd));
                qd.x = (const void *)(uintptr_t)d_hnorm;
                qd.suh = NULL;
                qd.x_fp8 = (void *)(uintptr_t)d_hfp8;
                qd.x_sc = (void *)(uintptr_t)d_hsc;
                qd.m = (int32_t)rm;
                qd.k = (int32_t)w->down.k;
                qd.x_dtype = 1;
                qd.apply_fwht = 0;
                qd.flags = flags;
                rc = g_kern.mxfp8_quantize(&qd, (void *)(uintptr_t)stream);
                if (rc != 0) return rc;
                k_mxfp8_gemm_desc_t gd;
                memset(&gd, 0, sizeof(gd));
                gd.a_fp8 = (const void *)(uintptr_t)d_hfp8;
                gd.a_sc = (const void *)(uintptr_t)d_hsc;
                gd.w_fp8 = (const void *)(uintptr_t)w->down.codes;
                gd.w_sc = (const void *)(uintptr_t)w->down.scales;
                gd.y = (void *)(uintptr_t)d_raw;
                gd.m = (int32_t)rm;
                gd.n = (int32_t)n_pad;
                gd.k = (int32_t)w->down.k;
                gd.y_dtype = 1;
                gd.alpha = 1.0f;
                gd.flags = flags;
                rc = g_kern.mxfp8_gemm_prefill(&gd, (void *)(uintptr_t)stream);
                if (rc != 0) return rc;
                rc = g_glue.hc_split_act_inj(
                    (const void *)(uintptr_t)d_raw,
                    (void *)(uintptr_t)a_sl,
                    w->has_inject ? (void *)(uintptr_t)i_sl : NULL,
                    (int32_t)rm, (int32_t)w->down.n, (int32_t)n_pad, (int32_t)w->hc_lowrank,
                    (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;
            }
            if (m <= slab) {
                g_last_hc_normed_h_ptr = h_in;
                g_last_hc_normed_m = m;
            }
            return 0;
        }
    }

    // 2. Lane 2 Phase 6 batch-invariant 0-ULP HC Down+Act for M <= 16
    if (m <= 16u && g_kern.hc_mxfp8_down_act && split_part != 0 && counters != 0 && w->down.k == 8192u) {
        k_hc_mxfp8_desc_t d;
        memset(&d, 0, sizeof(d));
        d.h_in = (const void *)(uintptr_t)h_in;
        d.hc_norm_w = (const void *)(uintptr_t)w->hc_norm;
        d.w_down_fp8 = (const void *)(uintptr_t)w->down.codes;
        d.w_down_sc = (const void *)(uintptr_t)w->down.scales;
        d.w_up_fp8 = (const void *)(uintptr_t)w->up.codes;
        d.w_up_sc = (const void *)(uintptr_t)w->up.scales;
        d.act = (void *)(uintptr_t)act_out;
        d.inj = w->has_inject ? (void *)(uintptr_t)inj_out : NULL;
        d.split_part = (void *)(uintptr_t)split_part;
        d.counters = (void *)(uintptr_t)counters;
        d.m = (int32_t)m;
        d.k = (int32_t)w->down.k;
        d.low = (int32_t)w->hc_lowrank;
        d.n_down = (int32_t)w->down.n;
        d.n_up = (int32_t)w->up.n;
        d.norm_dtype = 2; // Q4_DTYPE_F32
        d.eps = w->eps;
        d.flags = flags;
        return g_kern.hc_mxfp8_down_act(&d, (void *)(uintptr_t)stream);
    }

    // 3. Fallback unified M=1..N companion HC down+act
    if (g_glue.hc_down_act && split_part != 0) {
        g_last_hc_h_ptr = h_in;
        g_last_hc_rinv_ptr = split_part;
        g_last_hc_m = m;
        return g_glue.hc_down_act(
            (const void *)(uintptr_t)h_in,
            (const void *)(uintptr_t)w->hc_norm,
            (const void *)(uintptr_t)w->down.codes,
            (const void *)(uintptr_t)w->down.scales,
            (void *)(uintptr_t)act_out,
            w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
            (void *)(uintptr_t)split_part,
            (int32_t)m, (int32_t)w->down.k, (int32_t)w->hc_lowrank, (int32_t)w->down.n,
            w->eps, flags, (void *)(uintptr_t)stream
        );
    }
    if (!g_kern.hc_mxfp8_down_act) return -6;
    for (uint32_t r0 = 0; r0 < m; r0 += 16u) {
        uint32_t rm = (m - r0 < 16u) ? (m - r0) : 16u;
        k_hc_mxfp8_desc_t d;
        memset(&d, 0, sizeof(d));
        d.h_in = (const void *)(uintptr_t)(h_in + (uint64_t)r0 * w->down.k * 2u);
        d.hc_norm_w = (const void *)(uintptr_t)w->hc_norm;
        d.w_down_fp8 = (const void *)(uintptr_t)w->down.codes;
        d.w_down_sc = (const void *)(uintptr_t)w->down.scales;
        d.w_up_fp8 = (const void *)(uintptr_t)w->up.codes;
        d.w_up_sc = (const void *)(uintptr_t)w->up.scales;
        d.act = (void *)(uintptr_t)(act_out + (uint64_t)r0 * w->hc_lowrank * 2u);
        d.inj = w->has_inject ? (void *)(uintptr_t)(inj_out + (uint64_t)r0 * (w->down.n - w->hc_lowrank) * 2u) : NULL;
        d.split_part = (void *)(uintptr_t)split_part;
        d.counters = (void *)(uintptr_t)counters;
        d.m = (int32_t)rm;
        d.k = (int32_t)w->down.k;
        d.low = (int32_t)w->hc_lowrank;
        d.n_down = (int32_t)w->down.n;
        d.n_up = (int32_t)w->up.n;
        d.norm_dtype = 2;
        d.eps = w->eps;
        d.flags = flags;
        int32_t rc = g_kern.hc_mxfp8_down_act(&d, (void *)(uintptr_t)stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int32_t q4_cuda_k_hc_up_mix(uint64_t stream, uint64_t h_in, const q4_hc_weights_t *w, uint64_t act_in, uint64_t inj_in, uint64_t x_out, uint64_t h_out, uint32_t m, uint32_t flags) {
    // 1. Fast Tensor Core MXFP8 prefill HC Up for M >= 64
    if (m >= 64u && g_glue.hc_norm_4stream && g_glue.hc_gated_up_reduce &&
        g_kern.mxfp8_quantize && g_kern.mxfp8_gemm_prefill && (w->up.n & 63u) == 0u && (w->hc_lowrank & 127u) == 0u) {
        const uint32_t slab = 2816u;
        const uint64_t rinv_sz  = ((uint64_t)slab * 4u * 4u + 255u) & ~255ull;
        const uint64_t hnorm_sz = ((uint64_t)slab * w->down.k * 2u + 255u) & ~255ull;
        const uint64_t afp8_sz  = ((uint64_t)slab * w->hc_lowrank + 255u) & ~255ull;
        const uint64_t asc_sz   = ((uint64_t)slab * (w->hc_lowrank / 32u) + 255u) & ~255ull;
        const uint64_t gate_sz  = ((uint64_t)slab * w->up.n * 2u + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(rinv_sz + hnorm_sz + afp8_sz + asc_sz + gate_sz);
        if (ws != 0) {
            uint64_t d_rinv  = ws;
            uint64_t d_hnorm = d_rinv + rinv_sz;
            uint64_t d_afp8  = d_hnorm + hnorm_sz;
            uint64_t d_asc   = d_afp8 + afp8_sz;
            uint64_t d_gate  = d_asc + asc_sz;
            uint32_t d_stream = w->down.k / w->hc_count;
            int reuse_hnorm = (m <= slab && g_last_hc_normed_h_ptr == h_in && g_last_hc_normed_m == m);
            g_last_hc_normed_h_ptr = 0;
            for (uint32_t r0 = 0; r0 < m; r0 += slab) {
                uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
                uint64_t h_sl = h_in + (uint64_t)r0 * w->down.k * 2u;
                uint64_t a_sl = act_in + (uint64_t)r0 * w->hc_lowrank * 2u;
                uint64_t x_sl = x_out + (uint64_t)r0 * d_stream * 2u;
                int32_t rc = 0;
                if (!reuse_hnorm) {
                    rc = g_glue.hc_norm_4stream(
                        (const void *)(uintptr_t)h_sl, (const void *)(uintptr_t)w->hc_norm,
                        (void *)(uintptr_t)d_rinv, (void *)(uintptr_t)d_hnorm,
                        (int32_t)rm, (int32_t)d_stream, w->eps, (void *)(uintptr_t)stream
                    );
                    if (rc != 0) return rc;
                }
                k_mxfp8_quant_desc_t qd;
                memset(&qd, 0, sizeof(qd));
                qd.x = (const void *)(uintptr_t)a_sl;
                qd.suh = NULL;
                qd.x_fp8 = (void *)(uintptr_t)d_afp8;
                qd.x_sc = (void *)(uintptr_t)d_asc;
                qd.m = (int32_t)rm;
                qd.k = (int32_t)w->hc_lowrank;
                qd.x_dtype = 1;
                qd.apply_fwht = 0;
                qd.flags = flags;
                rc = g_kern.mxfp8_quantize(&qd, (void *)(uintptr_t)stream);
                if (rc != 0) return rc;
                k_mxfp8_gemm_desc_t gd;
                memset(&gd, 0, sizeof(gd));
                gd.a_fp8 = (const void *)(uintptr_t)d_afp8;
                gd.a_sc = (const void *)(uintptr_t)d_asc;
                gd.w_fp8 = (const void *)(uintptr_t)w->up.codes;
                gd.w_sc = (const void *)(uintptr_t)w->up.scales;
                gd.y = (void *)(uintptr_t)d_gate;
                gd.m = (int32_t)rm;
                gd.n = (int32_t)w->up.n;
                gd.k = (int32_t)w->hc_lowrank;
                gd.y_dtype = 1;
                gd.alpha = 1.0f;
                gd.flags = flags;
                rc = g_kern.mxfp8_gemm_prefill(&gd, (void *)(uintptr_t)stream);
                if (rc != 0) return rc;
                rc = g_glue.hc_gated_up_reduce(
                    (const void *)(uintptr_t)d_hnorm,
                    (const void *)(uintptr_t)d_gate,
                    (void *)(uintptr_t)x_sl,
                    (int32_t)rm, (int32_t)d_stream, (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;
            }
            return 0;
        }
    }
    g_last_hc_normed_h_ptr = 0;

    // 2. Exact Qwen4 GatedResidual up-mix from companion libq4_glue.so (`h_out` carries rinv scratch ptr).
    if (g_glue.hc_gated_up_mix && h_out != 0) {
        (void)inj_in;
        uint32_t d_stream = w->down.k / w->hc_count;
        uint64_t rinv_ptr = h_out;
        uint32_t uflags = flags;
        if (g_last_hc_rinv_ptr != 0 && g_last_hc_h_ptr == h_in && g_last_hc_m == m) {
            rinv_ptr = g_last_hc_rinv_ptr;
            uflags |= 0x80000000u;
        }
        g_last_hc_rinv_ptr = 0;
        return g_glue.hc_gated_up_mix(
            (const void *)(uintptr_t)h_in,
            (const void *)(uintptr_t)w->hc_norm,
            (const void *)(uintptr_t)w->up.codes,
            (const void *)(uintptr_t)w->up.scales,
            (const void *)(uintptr_t)act_in,
            (void *)(uintptr_t)rinv_ptr,
            (void *)(uintptr_t)x_out,
            (int32_t)m, (int32_t)d_stream, (int32_t)w->hc_lowrank,
            uflags, (void *)(uintptr_t)stream
        );
    }
    if (!g_kern.hc_mxfp8_up_mix) return -6;
    k_hc_mxfp8_desc_t d;
    memset(&d, 0, sizeof(d));
    d.h_in = (const void *)(uintptr_t)h_in;
    d.hc_norm_w = (const void *)(uintptr_t)w->hc_norm;
    d.w_down_fp8 = (const void *)(uintptr_t)w->down.codes;
    d.w_down_sc = (const void *)(uintptr_t)w->down.scales;
    d.w_up_fp8 = (const void *)(uintptr_t)w->up.codes;
    d.w_up_sc = (const void *)(uintptr_t)w->up.scales;
    d.act = (void *)(uintptr_t)act_in;
    d.inj = w->has_inject ? (void *)(uintptr_t)inj_in : NULL;
    d.x_out = (void *)(uintptr_t)x_out;
    d.h_out = (void *)(uintptr_t)h_out;
    d.m = (int32_t)m;
    d.k = (int32_t)w->down.k;
    d.low = (int32_t)w->hc_lowrank;
    d.n_down = (int32_t)w->down.n;
    d.n_up = (int32_t)w->up.n;
    d.norm_dtype = 2;
    d.eps = w->eps;
    d.flags = flags;
    return g_kern.hc_mxfp8_up_mix(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_exl3_dense_decode_typed(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_out, uint64_t split_z, uint64_t counters, uint32_t m, int32_t y_dtype, uint32_t flags) {
    if (!g_kern.exl3_dense_decode) return -6;
    const uint32_t slab = 32u;
    uint64_t y_elem = (y_dtype == 2) ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < m; r0 += slab) {
        uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
        k_exl3_dense_desc_t d;
        memset(&d, 0, sizeof(d));
        d.x = (const void *)(uintptr_t)(x_bf16 + (uint64_t)r0 * w->k * 2u);
        d.trellis = (const void *)(uintptr_t)w->trellis;
        d.suh = (const void *)(uintptr_t)w->suh;
        d.svh = (const void *)(uintptr_t)w->svh;
        d.y = (void *)(uintptr_t)(y_out + (uint64_t)r0 * w->n * y_elem);
        d.split_z = (void *)(uintptr_t)split_z;
        d.counters = (void *)(uintptr_t)counters;
        d.m = (int32_t)rm;
        d.n = (int32_t)w->n;
        d.k = (int32_t)w->k;
        d.k2 = (int32_t)(w->bpw * 2u);
        d.codebook = 2; // Q4_CB_MUL1
        d.x_dtype = 1;  // BF16
        d.y_dtype = y_dtype;
        d.sk = (split_z && counters) ? 0 : 1;
        d.flags = flags | 4u; // Q4_FLAG_FUSED_ROT_IN
        int32_t rc = g_kern.exl3_dense_decode(&d, (void *)(uintptr_t)stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int32_t q4_cuda_k_exl3_dense_decode(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t split_z, uint64_t counters, uint32_t m, uint32_t flags) {
    return q4_cuda_k_exl3_dense_decode_typed(stream, w, x_bf16, y_bf16, split_z, counters, m, 1, flags);
}

int32_t q4_cuda_k_exl3_dequant_to_mxfp8(uint64_t stream, const q4_exl3_mat_t *w, const q4_mxfp8_mat_t *dst, uint32_t flags) {
    if (!g_kern.exl3_dequant_to_mxfp8) return -6;
    k_exl3_to_mxfp8_desc_t d;
    memset(&d, 0, sizeof(d));
    d.trellis = (const void *)(uintptr_t)w->trellis;
    d.svh = (const void *)(uintptr_t)w->svh;
    d.w_fp8 = (void *)(uintptr_t)dst->codes;
    d.w_sc = (void *)(uintptr_t)dst->scales;
    d.n = (int32_t)w->n;
    d.k = (int32_t)w->k;
    d.k2 = (int32_t)(w->bpw * 2u);
    d.codebook = 2;
    d.flags = flags;
    return g_kern.exl3_dequant_to_mxfp8(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_mxfp8_quantize(uint64_t stream, uint64_t x_bf16, uint64_t suh_opt, uint64_t x_fp8, uint64_t x_sc, uint32_t m, uint32_t k, uint32_t apply_fwht, uint32_t flags) {
    if (!g_kern.mxfp8_quantize) return -6;
    k_mxfp8_quant_desc_t d;
    memset(&d, 0, sizeof(d));
    d.x = (const void *)(uintptr_t)x_bf16;
    d.suh = (const void *)(uintptr_t)suh_opt;
    d.x_fp8 = (void *)(uintptr_t)x_fp8;
    d.x_sc = (void *)(uintptr_t)x_sc;
    d.m = (int32_t)m;
    d.k = (int32_t)k;
    d.x_dtype = 1;
    d.apply_fwht = (int32_t)apply_fwht;
    d.flags = flags;
    return g_kern.mxfp8_quantize(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_mxfp8_gemm_prefill(uint64_t stream, uint64_t a_fp8, uint64_t a_sc, const q4_mxfp8_mat_t *w, uint64_t y_bf16, uint32_t m, uint32_t flags) {
    if (!g_kern.mxfp8_gemm_prefill) return -6;
    k_mxfp8_gemm_desc_t d;
    memset(&d, 0, sizeof(d));
    d.a_fp8 = (const void *)(uintptr_t)a_fp8;
    d.a_sc = (const void *)(uintptr_t)a_sc;
    d.w_fp8 = (const void *)(uintptr_t)w->codes;
    d.w_sc = (const void *)(uintptr_t)w->scales;
    d.y = (void *)(uintptr_t)y_bf16;
    d.m = (int32_t)m;
    d.n = (int32_t)w->n;
    d.k = (int32_t)w->k;
    d.y_dtype = 1;
    d.alpha = 1.0f;
    d.flags = flags;
    return g_kern.mxfp8_gemm_prefill(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_gdn_decode_step(uint64_t stream, uint64_t qkv, uint64_t z, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t norm_w, uint64_t conv_state, uint64_t ssm_state, uint64_t ssm_commit, uint64_t y_out, uint32_t m, uint32_t commit_len, float eps, uint32_t flags) {
    if (!g_kern.gdn_decode_step) return -6;
    k_gdn_decode_desc_t d;
    memset(&d, 0, sizeof(d));
    d.qkv = (const void *)(uintptr_t)qkv;
    d.z = (const void *)(uintptr_t)z;
    d.a_proj = (const void *)(uintptr_t)a_proj;
    d.b_proj = (const void *)(uintptr_t)b_proj;
    d.conv_w = (const void *)(uintptr_t)conv_w;
    d.a_log = (const void *)(uintptr_t)a_log;
    d.dt_bias = (const void *)(uintptr_t)dt_bias;
    d.norm_w = (const void *)(uintptr_t)norm_w;
    d.conv_state = (void *)(uintptr_t)conv_state;
    d.ssm_state = (void *)(uintptr_t)ssm_state;
    d.ssm_commit = (void *)(uintptr_t)ssm_commit;
    d.y = (void *)(uintptr_t)y_out;
    d.m = (int32_t)m;
    d.commit_len = (int32_t)commit_len;
    d.ab_dtype = 1; // BF16
    d.eps = eps;
    d.flags = flags;
    return g_kern.gdn_decode_step(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_gdn_wy_prefill(uint64_t stream, uint64_t qkv, uint64_t z, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t norm_w, uint64_t suh_o, uint64_t conv_state, uint64_t ssm_state, uint64_t y_out, uint64_t mx_fp8, uint64_t mx_sc, uint64_t workspace, uint32_t t, float eps, uint32_t flags) {
    if (!g_kern.gdn_wy_prefill) return -6;
    k_gdn_wy_prefill_desc_t d;
    memset(&d, 0, sizeof(d));
    d.qkv = (const void *)(uintptr_t)qkv;
    d.z = (const void *)(uintptr_t)z;
    d.a_proj = (const void *)(uintptr_t)a_proj;
    d.b_proj = (const void *)(uintptr_t)b_proj;
    d.conv_w = (const void *)(uintptr_t)conv_w;
    d.a_log = (const void *)(uintptr_t)a_log;
    d.dt_bias = (const void *)(uintptr_t)dt_bias;
    d.norm_w = (const void *)(uintptr_t)norm_w;
    d.suh_o = (const void *)(uintptr_t)suh_o;
    d.conv_state = (void *)(uintptr_t)conv_state;
    d.ssm_state = (void *)(uintptr_t)ssm_state;
    d.y = (void *)(uintptr_t)y_out;
    d.mx_fp8 = (void *)(uintptr_t)mx_fp8;
    d.mx_sc = (void *)(uintptr_t)mx_sc;
    d.workspace = (void *)(uintptr_t)workspace;
    d.t = (int32_t)t;
    d.ab_dtype = 1;
    d.eps = eps;
    d.flags = flags;
    return g_kern.gdn_wy_prefill(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_attn_decode_gqa(uint64_t stream, uint64_t q, uint64_t q_gate, uint64_t k_cache, uint64_t v_cache, uint64_t page_table, uint64_t y_out, uint32_t m, uint32_t seq_len, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, float scale, uint32_t flags) {
    if (!g_kern.attn_decode_gqa) return -6;
    k_attn_decode_desc_t d;
    memset(&d, 0, sizeof(d));
    d.q = (const void *)(uintptr_t)q;
    d.q_gate = (const void *)(uintptr_t)q_gate;
    d.k_cache = (const void *)(uintptr_t)k_cache;
    d.v_cache = (const void *)(uintptr_t)v_cache;
    d.page_table = (const void *)(uintptr_t)page_table;
    d.y = (void *)(uintptr_t)y_out;
    d.m = (int32_t)m;
    d.seq_len = (int32_t)seq_len;
    d.page_size = (int32_t)page_size;
    d.nq = (int32_t)nq;
    d.nkv = (int32_t)nkv;
    d.hd = (int32_t)hd;
    d.scale = scale;
    d.flags = flags;
    return g_kern.attn_decode_gqa(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_attn_prefill_union4(uint64_t stream, uint64_t q, uint64_t q_gate, uint64_t k, uint64_t v, uint64_t block_mask, uint64_t y_out, uint32_t t, uint32_t s, uint32_t q_offset, uint32_t nq, uint32_t nkv, uint32_t hd, float scale, uint32_t flags) {
    if (!g_kern.attn_prefill_union4) return -6;
    k_attn_union4_desc_t d;
    memset(&d, 0, sizeof(d));
    d.q = (const void *)(uintptr_t)q;
    d.q_gate = (const void *)(uintptr_t)q_gate;
    d.k = (const void *)(uintptr_t)k;
    d.v = (const void *)(uintptr_t)v;
    d.block_mask = (const void *)(uintptr_t)block_mask;
    d.y = (void *)(uintptr_t)y_out;
    d.t = (int32_t)t;
    d.s = (int32_t)s;
    d.q_offset = (int32_t)q_offset;
    d.nq = (int32_t)nq;
    d.nkv = (int32_t)nkv;
    d.hd = (int32_t)hd;
    d.scale = scale;
    d.flags = flags;
    return g_kern.attn_prefill_union4(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_exl3_prefill_linear(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t mxfp8_ws, uint64_t mxfp8_ws_bytes, uint64_t split_z, uint64_t counters, uint32_t m, uint32_t flags);

// Full MoE (routed top-8 + sigmoid-gated shared expert):
// - Prefill (M >= 64): Tensor Core grouped MXFP8 MoE (15x+ faster than 16-row decode slabs!)
// - Decode/Verify (M <= 16): exact deterministic grouped EXL3 decode
int32_t q4_cuda_k_moe_decode(uint64_t stream, const q4_moe_weights_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t scratch, uint64_t scratch_bytes, uint32_t m, uint32_t flags) {
    if (!g_kern.moe_route_topk || !g_kern.moe_exl3_gate_up_swiglu || !g_kern.moe_exl3_down) return -6;

    // Fast Tensor Core Grouped MoE Prefill for M >= 64
    if (m >= 64u && g_glue.moe_route_topk && g_glue.moe_prefill_hist && g_glue.moe_prefill_permute &&
        g_glue.moe_prefill_unpermute_accum && g_glue.swiglu_mul && g_glue.f16_matvec_bf16 &&
        g_kern.exl3_dequant_to_mxfp8 && g_kern.mxfp8_quantize && g_kern.mxfp8_gemm_prefill &&
        w->num_experts <= 256u && w->top_k <= 8u) {
        const uint32_t slab = 2816u;
        const uint64_t k = w->hidden_size;
        const uint64_t inter = w->inter_size;
        const uint64_t topk = w->top_k;
        const uint64_t max_slots = (uint64_t)slab * topk;

        const uint64_t rlog_sz   = ((uint64_t)slab * w->num_experts * 4u + 255u) & ~255ull;
        const uint64_t ids_sz    = (max_slots * 4u + 255u) & ~255ull;
        const uint64_t wts_sz    = (max_slots * 4u + 255u) & ~255ull;
        const uint64_t inv_sz    = (max_slots * 4u + 255u) & ~255ull;
        const uint64_t meta_sz   = 4096u; // counts[256] + offsets[256] + cursors[256]
        const uint64_t xperm_sz  = (max_slots * k * 2u + 255u) & ~255ull;
        const uint64_t yperm_sz  = (max_slots * k * 2u + 255u) & ~255ull;
        const uint64_t shg_sz    = ((uint64_t)slab * w->shared_gate.n * 2u + 255u) & ~255ull;
        const uint64_t shu_sz    = ((uint64_t)slab * w->shared_up.n * 2u + 255u) & ~255ull;
        const uint64_t sho_sz    = ((uint64_t)slab * k * 2u + 255u) & ~255ull;
        const uint64_t sgw_sz    = ((uint64_t)slab * 2u + 255u) & ~255ull;
        const uint64_t eg_sz     = ((uint64_t)slab * inter * 2u + 255u) & ~255ull;
        const uint64_t eu_sz     = ((uint64_t)slab * inter * 2u + 255u) & ~255ull;
        const uint64_t mxfp8_sz  = 16ull * 1024ull * 1024ull;
        const uint64_t need = rlog_sz + ids_sz + wts_sz + inv_sz + meta_sz + xperm_sz + yperm_sz
                            + shg_sz + shu_sz + sho_sz + sgw_sz + eg_sz + eu_sz + mxfp8_sz;
        uint64_t ws = ensure_prefill_ws(need);
        if (ws != 0) {
            uint64_t off = ws;
            uint64_t r_logits   = off; off += rlog_sz;
            uint64_t expert_ids = off; off += ids_sz;
            uint64_t expert_wts = off; off += wts_sz;
            uint64_t inv_perm   = off; off += inv_sz;
            uint64_t d_counts   = off;
            uint64_t d_offsets  = off + 1024u;
            uint64_t d_cursors  = off + 2048u; off += meta_sz;
            uint64_t x_perm     = off; off += xperm_sz;
            uint64_t y_perm     = off; off += yperm_sz;
            uint64_t sh_g       = off; off += shg_sz;
            uint64_t sh_u       = off; off += shu_sz;
            uint64_t sh_out     = off; off += sho_sz;
            uint64_t sh_gate_raw = off; off += sgw_sz;
            uint64_t exp_g      = off; off += eg_sz;
            uint64_t exp_u      = off; off += eu_sz;
            uint64_t mx_ws      = off;

            const uint64_t tw = (uint64_t)w->expert_bpw * 8u; // 32 u32/tile for 4-bit
            const uint64_t exp_trellis_bytes = (k / 16u) * (inter / 16u) * tw * 4u;
            const uint64_t exp_suh_k_bytes = k * 2u;
            const uint64_t exp_suh_i_bytes = inter * 2u;

            for (uint32_t r0 = 0; r0 < m; r0 += slab) {
                uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
                uint64_t x_sl = x_bf16 + (uint64_t)r0 * k * 2u;
                uint64_t y_sl = y_bf16 + (uint64_t)r0 * k * 2u;
                int32_t rc = 0;

                // 1. Route all `rm` tokens once
                rc = g_glue.moe_route_topk(
                    (const void *)(uintptr_t)x_sl, (const void *)(uintptr_t)w->router_w,
                    (void *)(uintptr_t)r_logits, (void *)(uintptr_t)expert_ids, (void *)(uintptr_t)expert_wts,
                    (int32_t)rm, (int32_t)k, (int32_t)w->num_experts, (int32_t)topk, 1,
                    flags, (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;

                // 2. Shared expert once via Tensor Core MXFP8 prefill linear
                int has_sh = (w->shared_gate_w != 0 && w->shared_gate.trellis != 0);
                if (has_sh) {
                    rc = g_glue.f16_matvec_bf16((const void *)(uintptr_t)x_sl, (const void *)(uintptr_t)w->shared_gate_w,
                                                (void *)(uintptr_t)sh_gate_raw, (int32_t)rm, 1, (int32_t)k, (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                    rc = q4_cuda_k_exl3_prefill_linear(stream, &w->shared_gate, x_sl, sh_g, mx_ws, mxfp8_sz, 0, 0, rm, flags);
                    if (rc != 0) return rc;
                    rc = q4_cuda_k_exl3_prefill_linear(stream, &w->shared_up, x_sl, sh_u, mx_ws, mxfp8_sz, 0, 0, rm, flags);
                    if (rc != 0) return rc;
                    rc = g_glue.swiglu_mul((const void *)(uintptr_t)sh_g, (const void *)(uintptr_t)sh_u, (void *)(uintptr_t)sh_g,
                                           (int32_t)(rm * w->shared_gate.n), (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                    rc = q4_cuda_k_exl3_prefill_linear(stream, &w->shared_down, sh_g, sh_out, mx_ws, mxfp8_sz, 0, 0, rm, flags);
                    if (rc != 0) return rc;
                }

                // 3. Histogram expert counts -> host prefix-sum offsets[257] -> permute X by expert
                rc = g_glue.moe_prefill_hist(
                    (const void *)(uintptr_t)expert_ids, (void *)(uintptr_t)d_counts,
                    (int32_t)(rm * topk), (int32_t)w->num_experts, (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;
                int32_t h_counts[256];
                int32_t h_offsets[257];
                rc = g_drv.cuMemcpyDtoHAsync(h_counts, (CUdeviceptr)d_counts, (size_t)w->num_experts * sizeof(int32_t), (CUstream)(uintptr_t)stream);
                if (rc != CUDA_SUCCESS) return rc;
                rc = g_drv.cuStreamSynchronize((CUstream)(uintptr_t)stream);
                if (rc != CUDA_SUCCESS) return rc;
                int32_t run = 0;
                for (uint32_t e = 0; e < w->num_experts; ++e) {
                    h_offsets[e] = run;
                    run += h_counts[e];
                }
                h_offsets[w->num_experts] = run;
                rc = q4_cuda_memcpy_htod_async(d_offsets, (const uint8_t *)h_offsets, (size_t)w->num_experts * sizeof(int32_t), stream);
                if (rc != 0) return rc;

                rc = g_glue.moe_prefill_permute(
                    (const void *)(uintptr_t)x_sl, (const void *)(uintptr_t)expert_ids,
                    (const void *)(uintptr_t)d_offsets, (void *)(uintptr_t)d_cursors,
                    (void *)(uintptr_t)x_perm, (void *)(uintptr_t)inv_perm,
                    (int32_t)rm, (int32_t)k, (int32_t)topk, (int32_t)w->num_experts, (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;

                // 4. Per-expert batched GEMM (dequant each active expert ONCE!)
                for (uint32_t e = 0; e < w->num_experts; ++e) {
                    uint32_t cnt = (uint32_t)h_counts[e];
                    if (cnt == 0u) continue;
                    uint64_t xe = x_perm + (uint64_t)h_offsets[e] * k * 2u;
                    uint64_t ye = y_perm + (uint64_t)h_offsets[e] * k * 2u;

                    q4_exl3_mat_t gate_e, up_e, down_e;
                    gate_e.trellis = w->gate_trellis + (uint64_t)e * exp_trellis_bytes;
                    gate_e.suh     = w->gate_suh + (uint64_t)e * exp_suh_k_bytes;
                    gate_e.svh     = w->gate_svh + (uint64_t)e * exp_suh_i_bytes;
                    gate_e.k = (uint32_t)k; gate_e.n = (uint32_t)inter;
                    gate_e.bpw = w->expert_bpw; gate_e.mul1 = w->expert_mul1;

                    up_e.trellis = w->up_trellis + (uint64_t)e * exp_trellis_bytes;
                    up_e.suh     = w->up_suh + (uint64_t)e * exp_suh_k_bytes;
                    up_e.svh     = w->up_svh + (uint64_t)e * exp_suh_i_bytes;
                    up_e.k = (uint32_t)k; up_e.n = (uint32_t)inter;
                    up_e.bpw = w->expert_bpw; up_e.mul1 = w->expert_mul1;

                    down_e.trellis = w->down_trellis + (uint64_t)e * exp_trellis_bytes;
                    down_e.suh     = w->down_suh + (uint64_t)e * exp_suh_i_bytes;
                    down_e.svh     = w->down_svh + (uint64_t)e * exp_suh_k_bytes;
                    down_e.k = (uint32_t)inter; down_e.n = (uint32_t)k;
                    down_e.bpw = w->expert_bpw; down_e.mul1 = w->expert_mul1;

                    if (cnt >= 16u) {
                        // Direct Tensor Core MXFP8 prefill linear (cnt <= slab = 1024)
                        uint64_t g_wfp8 = mx_ws;
                        uint64_t g_wsc  = g_wfp8 + ((inter / 64u) * (k / 64u) * 4096u);
                        uint64_t g_xfp8 = (g_wsc + ((inter / 64u) * (k / 64u) * 128u) + 255u) & ~255ull;
                        uint64_t g_xsc  = (g_xfp8 + (uint64_t)cnt * k + 255u) & ~255ull;
                        q4_mxfp8_mat_t mw;
                        mw.codes = g_wfp8; mw.scales = g_wsc; mw.k = (uint32_t)k; mw.n = (uint32_t)inter; mw.flags = 1u;
                        rc = q4_cuda_k_exl3_dequant_to_mxfp8(stream, &gate_e, &mw, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_mxfp8_quantize(stream, xe, gate_e.suh, g_xfp8, g_xsc, cnt, (uint32_t)k, 1u, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_mxfp8_gemm_prefill(stream, g_xfp8, g_xsc, &mw, exp_g, cnt, flags);
                        if (rc != 0) return rc;

                        rc = q4_cuda_k_exl3_dequant_to_mxfp8(stream, &up_e, &mw, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_mxfp8_quantize(stream, xe, up_e.suh, g_xfp8, g_xsc, cnt, (uint32_t)k, 1u, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_mxfp8_gemm_prefill(stream, g_xfp8, g_xsc, &mw, exp_u, cnt, flags);
                        if (rc != 0) return rc;

                        rc = g_glue.swiglu_mul((const void *)(uintptr_t)exp_g, (const void *)(uintptr_t)exp_u,
                                               (void *)(uintptr_t)exp_g, (int32_t)(cnt * inter), (void *)(uintptr_t)stream);
                        if (rc != 0) return rc;

                        mw.k = (uint32_t)inter; mw.n = (uint32_t)k;
                        rc = q4_cuda_k_exl3_dequant_to_mxfp8(stream, &down_e, &mw, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_mxfp8_quantize(stream, exp_g, down_e.suh, g_xfp8, g_xsc, cnt, (uint32_t)inter, 1u, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_mxfp8_gemm_prefill(stream, g_xfp8, g_xsc, &mw, ye, cnt, flags);
                        if (rc != 0) return rc;
                    } else {
                        rc = q4_cuda_k_exl3_dense_decode_typed(stream, &gate_e, xe, exp_g, 0, 0, cnt, 1, flags);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_exl3_dense_decode_typed(stream, &up_e, xe, exp_u, 0, 0, cnt, 1, flags);
                        if (rc != 0) return rc;
                        rc = g_glue.swiglu_mul((const void *)(uintptr_t)exp_g, (const void *)(uintptr_t)exp_u,
                                               (void *)(uintptr_t)exp_g, (int32_t)(cnt * inter), (void *)(uintptr_t)stream);
                        if (rc != 0) return rc;
                        rc = q4_cuda_k_exl3_dense_decode_typed(stream, &down_e, exp_g, ye, 0, 0, cnt, 1, flags);
                        if (rc != 0) return rc;
                    }
                }

                // 5. Deterministic weighted unpermute + shared expert accumulate
                rc = g_glue.moe_prefill_unpermute_accum(
                    (const void *)(uintptr_t)y_perm,
                    (const void *)(uintptr_t)inv_perm,
                    (const void *)(uintptr_t)expert_wts,
                    has_sh ? (const void *)(uintptr_t)sh_out : NULL,
                    has_sh ? (const void *)(uintptr_t)sh_gate_raw : NULL,
                    (void *)(uintptr_t)y_sl,
                    (int32_t)rm, (int32_t)k, (int32_t)topk, (void *)(uintptr_t)stream
                );
                if (rc != 0) return rc;
            }
            return 0;
        }
    }

    const uint32_t slab = 16u;
    for (uint32_t r0 = 0; r0 < m; r0 += slab) {
        uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
        uint64_t x_sl = x_bf16 + (uint64_t)r0 * w->hidden_size * 2u;
        uint64_t y_sl = y_bf16 + (uint64_t)r0 * w->hidden_size * 2u;

        uint64_t off = scratch;
        uint64_t rlog_sz = ((uint64_t)rm * w->num_experts * 4u + 255u) & ~255ull;
        uint64_t ids_sz  = ((uint64_t)rm * w->top_k * 4u + 255u) & ~255ull;
        uint64_t wts_sz  = ((uint64_t)rm * w->top_k * 4u + 255u) & ~255ull;
        uint64_t xd_sz   = ((uint64_t)rm * w->top_k * w->inter_size * 2u + 255u) & ~255ull;
        uint64_t shg_sz  = ((uint64_t)rm * w->shared_gate.n * 2u + 255u) & ~255ull;
        uint64_t shu_sz  = ((uint64_t)rm * w->shared_up.n * 2u + 255u) & ~255ull;
        uint64_t sho_sz  = ((uint64_t)rm * w->hidden_size * 2u + 255u) & ~255ull;
        uint64_t sgw_sz  = ((uint64_t)rm * 2u + 255u) & ~255ull;
        uint64_t myf_sz  = ((uint64_t)rm * w->hidden_size * 4u + 255u) & ~255ull;
        uint64_t cnt_sz  = 8192u;
        if (rlog_sz + ids_sz + wts_sz + xd_sz + shg_sz + shu_sz + sho_sz + sgw_sz + myf_sz + cnt_sz > scratch_bytes) return -4;

        uint64_t r_logits     = off; off += rlog_sz;
        uint64_t expert_ids   = off; off += ids_sz;
        uint64_t expert_wts   = off; off += wts_sz;
        uint64_t xd           = off; off += xd_sz;
        uint64_t sh_g         = off; off += shg_sz;
        uint64_t sh_u         = off; off += shu_sz;
        uint64_t sh_out       = off; off += sho_sz;
        uint64_t sh_gate_raw  = off; off += sgw_sz;
        uint64_t moe_y_f32    = off; off += myf_sz;
        uint64_t rem_scratch  = off;
        uint64_t moe_counters = scratch + scratch_bytes - cnt_sz;

        // Avoid PDL hazard on M>=2 grouped router/MoE kernels that emit pdl_launch() before final global stores
        const uint32_t moe_flags = (rm >= 2u) ? (flags & ~1u) : flags;

        k_moe_route_desc_t r;
        memset(&r, 0, sizeof(r));
        r.x = (const void *)(uintptr_t)x_sl;
        r.gate_w = (const void *)(uintptr_t)w->router_w;
        r.logits = (void *)(uintptr_t)r_logits;
        r.expert_ids = (void *)(uintptr_t)expert_ids;
        r.expert_wts = (void *)(uintptr_t)expert_wts;
        r.m = (int32_t)rm;
        r.k = (int32_t)w->hidden_size;
        r.num_experts = (int32_t)w->num_experts;
        r.topk = (int32_t)w->top_k;
        r.norm_topk = 1;
        r.flags = moe_flags;
        int32_t rc = g_kern.moe_route_topk(&r, (void *)(uintptr_t)stream);
        if (rc != 0) return rc;

        const int use_f32_moe_y = (g_glue.shared_expert_accum_f32 != NULL);
        k_moe_exl3_decode_desc_t md;
        memset(&md, 0, sizeof(md));
        md.x = (const void *)(uintptr_t)x_sl;
        md.xd = (const void *)(uintptr_t)xd;
        md.expert_ids = (const void *)(uintptr_t)expert_ids;
        md.expert_wts = (const void *)(uintptr_t)expert_wts;
        md.gate_trellis = (const void *)(uintptr_t)w->gate_trellis;
        md.gate_suh = (const void *)(uintptr_t)w->gate_suh;
        md.gate_svh = (const void *)(uintptr_t)w->gate_svh;
        md.up_trellis = (const void *)(uintptr_t)w->up_trellis;
        md.up_suh = (const void *)(uintptr_t)w->up_suh;
        md.up_svh = (const void *)(uintptr_t)w->up_svh;
        md.down_trellis = (const void *)(uintptr_t)w->down_trellis;
        md.down_suh = (const void *)(uintptr_t)w->down_suh;
        md.down_svh = (const void *)(uintptr_t)w->down_svh;
        md.y = (void *)(uintptr_t)(use_f32_moe_y ? moe_y_f32 : y_sl);
        md.scratch = (void *)(uintptr_t)rem_scratch;
        md.counters = (void *)(uintptr_t)moe_counters;
        md.m = (int32_t)rm;
        md.k = (int32_t)w->hidden_size;
        md.inter = (int32_t)w->inter_size;
        md.num_experts = (int32_t)w->num_experts;
        md.topk = (int32_t)w->top_k;
        md.k2 = (int32_t)(w->expert_bpw * 2u);
        md.sk = 0;
        md.y_dtype = use_f32_moe_y ? 2 : 1;
        md.flags = moe_flags;

        rc = g_kern.moe_exl3_gate_up_swiglu(&md, (void *)(uintptr_t)stream);
        if (rc != 0) return rc;
        rc = g_kern.moe_exl3_down(&md, (void *)(uintptr_t)stream);
        if (rc != 0) return rc;

        // Shared expert: y = bf16(moe_y_f32 + sigmoid(x @ shared_gate_w^T) * down(silu(gate(x)) * up(x)))
        if (g_glue.f16_matvec_bf16 && g_glue.swiglu_mul && (g_glue.shared_expert_accum_f32 || g_glue.shared_expert_accum) && w->shared_gate_w != 0 && w->shared_gate.trellis != 0) {
            rc = g_glue.f16_matvec_bf16((const void *)(uintptr_t)x_sl, (const void *)(uintptr_t)w->shared_gate_w,
                                        (void *)(uintptr_t)sh_gate_raw, (int32_t)rm, 1, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
            if (rc != 0) return rc;
            rc = q4_cuda_k_exl3_dense_decode_typed(stream, &w->shared_gate, x_sl, sh_g, rem_scratch, moe_counters, rm, 1, flags);
            if (rc != 0) return rc;
            rc = q4_cuda_k_exl3_dense_decode_typed(stream, &w->shared_up, x_sl, sh_u, rem_scratch, moe_counters, rm, 1, flags);
            if (rc != 0) return rc;
            rc = g_glue.swiglu_mul((const void *)(uintptr_t)sh_g, (const void *)(uintptr_t)sh_u, (void *)(uintptr_t)sh_g,
                                   (int32_t)(rm * w->shared_gate.n), (void *)(uintptr_t)stream);
            if (rc != 0) return rc;
            rc = q4_cuda_k_exl3_dense_decode_typed(stream, &w->shared_down, sh_g, sh_out, rem_scratch, moe_counters, rm, 1, flags);
            if (rc != 0) return rc;
            if (use_f32_moe_y) {
                rc = g_glue.shared_expert_accum_f32((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)moe_y_f32,
                                                    (const void *)(uintptr_t)sh_out, (const void *)(uintptr_t)sh_gate_raw,
                                                    (int32_t)rm, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
            } else {
                rc = g_glue.shared_expert_accum((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)sh_out,
                                                (const void *)(uintptr_t)sh_gate_raw, (int32_t)rm, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
            }
            if (rc != 0) return rc;
        } else if (use_f32_moe_y) {
            rc = g_glue.shared_expert_accum_f32((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)moe_y_f32,
                                                NULL, NULL, (int32_t)rm, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

// ---------- Companion Qwen4 Glue Kernels (libq4_glue.so) ----------

int32_t q4_cuda_g_embed_expand4(uint64_t stream, uint64_t table_bf16, uint64_t ids_i32, uint64_t h_out_bf16, uint32_t m, uint32_t d, uint32_t vocab) {
    if (!g_glue.embed_expand4) return -6;
    return g_glue.embed_expand4((const void *)(uintptr_t)table_bf16, (const void *)(uintptr_t)ids_i32, (void *)(uintptr_t)h_out_bf16, (int32_t)m, (int32_t)d, (int32_t)vocab, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_hc_apply_inject(uint64_t stream, uint64_t h_inout, uint64_t y_in, uint64_t inj_raw, uint32_t m, uint32_t d) {
    if (!g_glue.hc_apply_inject) return -6;
    return g_glue.hc_apply_inject((void *)(uintptr_t)h_inout, (const void *)(uintptr_t)y_in, (const void *)(uintptr_t)inj_raw, (int32_t)m, (int32_t)d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_hc_stream_mean(uint64_t stream, uint64_t h_in, uint64_t tap_out, uint32_t m, uint32_t d) {
    if (!g_glue.hc_stream_mean) return -6;
    return g_glue.hc_stream_mean((const void *)(uintptr_t)h_in, (void *)(uintptr_t)tap_out, (int32_t)m, (int32_t)d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_f16_matvec_bf16(uint64_t stream, uint64_t x_bf16, uint64_t w_f16, uint64_t y_bf16, uint32_t m, uint32_t n, uint32_t k) {
    if (!g_glue.f16_matvec_bf16) return -6;
    return g_glue.f16_matvec_bf16((const void *)(uintptr_t)x_bf16, (const void *)(uintptr_t)w_f16, (void *)(uintptr_t)y_bf16, (int32_t)m, (int32_t)n, (int32_t)k, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_gdn_decode_sigmoid(uint64_t stream, uint64_t qkv, uint64_t z, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t norm_w, uint64_t conv_state, uint64_t ssm_state, uint64_t ssm_commit, uint64_t y_out, uint32_t m, uint32_t commit_len, float eps, uint32_t flags) {
    if (!g_glue.gdn_decode_sigmoid) return -6;
    return g_glue.gdn_decode_sigmoid(
        (const void *)(uintptr_t)qkv, (const void *)(uintptr_t)z,
        (const void *)(uintptr_t)a_proj, (const void *)(uintptr_t)b_proj,
        (const void *)(uintptr_t)conv_w, (const void *)(uintptr_t)a_log,
        (const void *)(uintptr_t)dt_bias, (const void *)(uintptr_t)norm_w,
        (void *)(uintptr_t)conv_state, (void *)(uintptr_t)ssm_state,
        (void *)(uintptr_t)ssm_commit, (void *)(uintptr_t)y_out,
        (int32_t)m, (int32_t)commit_len, eps, flags, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_full_attn_qkv_prep(uint64_t stream, uint64_t q_raw, uint64_t k_in, uint64_t v_in, uint64_t q_nw, uint64_t k_nw, uint64_t positions, uint64_t page_table, uint64_t k_cache, uint64_t v_cache, uint64_t q_out, uint64_t q_gate_out, uint32_t m, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rope_dim, float rope_theta, float eps) {
    if (!g_glue.full_attn_qkv_prep) return -6;
    return g_glue.full_attn_qkv_prep(
        (const void *)(uintptr_t)q_raw, (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (const void *)(uintptr_t)q_nw, (const void *)(uintptr_t)k_nw,
        (const void *)(uintptr_t)positions, (const void *)(uintptr_t)page_table,
        (void *)(uintptr_t)k_cache, (void *)(uintptr_t)v_cache,
        (void *)(uintptr_t)q_out, (void *)(uintptr_t)q_gate_out,
        (int32_t)m, (int32_t)page_size, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)rope_dim, rope_theta, eps, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_attn_decode_gqa_dyn(uint64_t stream, uint64_t q, uint64_t q_gate, uint64_t k_cache, uint64_t v_cache, uint64_t page_table, uint64_t positions, uint64_t y_out, uint32_t m, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, float scale, uint32_t flags) {
    if (!g_glue.attn_decode_gqa_dyn) return -6;
    return g_glue.attn_decode_gqa_dyn(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)q_gate,
        (const void *)(uintptr_t)k_cache, (const void *)(uintptr_t)v_cache,
        (const void *)(uintptr_t)page_table, (const void *)(uintptr_t)positions,
        (void *)(uintptr_t)y_out,
        (int32_t)m, (int32_t)page_size, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        scale, flags, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_kv_gather_paged(uint64_t stream, uint64_t k_cache, uint64_t v_cache, uint64_t page_table, uint64_t k_cont, uint64_t v_cont, uint32_t s_len, uint32_t page_size, uint32_t nkv, uint32_t hd) {
    if (!g_glue.kv_gather_paged) return -6;
    return g_glue.kv_gather_paged(
        (const void *)(uintptr_t)k_cache, (const void *)(uintptr_t)v_cache,
        (const void *)(uintptr_t)page_table,
        (void *)(uintptr_t)k_cont, (void *)(uintptr_t)v_cont,
        (int32_t)s_len, (int32_t)page_size, (int32_t)nkv, (int32_t)hd,
        (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_ple_apply(uint64_t stream, uint64_t h_inout, uint64_t key_raw, uint64_t val_in, uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv, uint64_t conv_w_f16, uint64_t conv_state, uint64_t tmp_gated, uint64_t tmp_normed, uint32_t m, uint32_t d, float eps) {
    if (!g_glue.ple_apply) return -6;
    return g_glue.ple_apply(
        (void *)(uintptr_t)h_inout, (const void *)(uintptr_t)key_raw, (const void *)(uintptr_t)val_in,
        (const void *)(uintptr_t)norm_key, (const void *)(uintptr_t)norm_query, (const void *)(uintptr_t)norm_conv,
        (const void *)(uintptr_t)conv_w_f16, (void *)(uintptr_t)conv_state,
        (void *)(uintptr_t)tmp_gated, (void *)(uintptr_t)tmp_normed,
        (int32_t)m, (int32_t)d, eps, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_swiglu_mul(uint64_t stream, uint64_t gate, uint64_t up, uint64_t out, uint32_t n_elems) {
    if (!g_glue.swiglu_mul) return -6;
    return g_glue.swiglu_mul((const void *)(uintptr_t)gate, (const void *)(uintptr_t)up, (void *)(uintptr_t)out, (int32_t)n_elems, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_gdn_state_replay(uint64_t stream, uint64_t qkv, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t conv_state, uint64_t ssm_state, uint32_t rows, uint32_t flags) {
    if (!g_glue.gdn_state_replay) return -6;
    return g_glue.gdn_state_replay(
        (const void *)(uintptr_t)qkv, (const void *)(uintptr_t)a_proj, (const void *)(uintptr_t)b_proj,
        (const void *)(uintptr_t)conv_w, (const void *)(uintptr_t)a_log, (const void *)(uintptr_t)dt_bias,
        (void *)(uintptr_t)conv_state, (void *)(uintptr_t)ssm_state, (int32_t)rows, flags, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_ple_conv_replay(uint64_t stream, uint64_t gated_key, uint64_t conv_state, uint32_t rows, uint32_t ch) {
    if (!g_glue.ple_conv_replay) return -6;
    return g_glue.ple_conv_replay((const void *)(uintptr_t)gated_key, (void *)(uintptr_t)conv_state, (int32_t)rows, (int32_t)ch, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_embed_bf16(uint64_t stream, uint64_t table_bf16, uint64_t ids_i32, uint64_t out_bf16, uint32_t m, uint32_t d, uint32_t vocab) {
    if (!g_glue.embed_bf16) return -6;
    return g_glue.embed_bf16((const void *)(uintptr_t)table_bf16, (const void *)(uintptr_t)ids_i32, (void *)(uintptr_t)out_bf16, (int32_t)m, (int32_t)d, (int32_t)vocab, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_bf16_gemm(uint64_t stream, uint64_t x_bf16, uint64_t w_bf16, uint64_t y_bf16, uint32_t m, uint32_t n, uint32_t k) {
    if (!g_glue.bf16_gemm) return -6;
    return g_glue.bf16_gemm((const void *)(uintptr_t)x_bf16, (const void *)(uintptr_t)w_bf16, (void *)(uintptr_t)y_bf16, (int32_t)m, (int32_t)n, (int32_t)k, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_g_dflash2_concat_taps(uint64_t stream, uint64_t t0, uint64_t t1, uint64_t t2, uint64_t t3, uint64_t t4, uint64_t out, uint32_t m, uint32_t d) {
    if (!g_glue.dflash2_concat_taps) return -6;
    return g_glue.dflash2_concat_taps(
        (const void *)(uintptr_t)t0, (const void *)(uintptr_t)t1, (const void *)(uintptr_t)t2,
        (const void *)(uintptr_t)t3, (const void *)(uintptr_t)t4, (void *)(uintptr_t)out,
        (int32_t)m, (int32_t)d, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_dyn_conv(uint64_t stream, uint64_t x, uint64_t dyn, uint64_t base_kernel, uint64_t residual, uint64_t out, uint32_t rows, uint32_t d, uint32_t group, uint32_t branch, uint32_t block_rows) {
    if (!g_glue.dflash2_dyn_conv) return -6;
    return g_glue.dflash2_dyn_conv(
        (const void *)(uintptr_t)x, (const void *)(uintptr_t)dyn, (const void *)(uintptr_t)base_kernel,
        (const void *)(uintptr_t)residual, (void *)(uintptr_t)out,
        (int32_t)rows, (int32_t)d, (int32_t)group, (int32_t)branch, (int32_t)block_rows, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_qk_norm_rope(uint64_t stream, uint64_t norm_w, uint64_t x_inout, uint32_t m, uint32_t n_heads, uint32_t hd, uint32_t start_pos, float rope_theta, float eps) {
    if (!g_glue.dflash2_qk_norm_rope) return -6;
    return g_glue.dflash2_qk_norm_rope(
        (const void *)(uintptr_t)norm_w, (void *)(uintptr_t)x_inout,
        (int32_t)m, (int32_t)n_heads, (int32_t)hd, (int32_t)start_pos, rope_theta, eps, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_ring_scatter(uint64_t stream, uint64_t k_in, uint64_t v_in, uint64_t ring_k, uint64_t ring_v, uint32_t m, uint32_t kv_width, uint32_t start_pos, uint32_t ring_rows) {
    if (!g_glue.dflash2_ring_scatter) return -6;
    return g_glue.dflash2_ring_scatter(
        (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (void *)(uintptr_t)ring_k, (void *)(uintptr_t)ring_v,
        (int32_t)m, (int32_t)kv_width, (int32_t)start_pos, (int32_t)ring_rows, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_block_attn(uint64_t stream, uint64_t q, uint64_t kb, uint64_t vb, uint64_t ring_k, uint64_t ring_v, uint64_t out, uint32_t block_rows, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t ring_begin, uint32_t ring_end, uint32_t ring_rows, uint32_t window, float scale) {
    if (!g_glue.dflash2_block_attn) return -6;
    return g_glue.dflash2_block_attn(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)kb, (const void *)(uintptr_t)vb,
        (const void *)(uintptr_t)ring_k, (const void *)(uintptr_t)ring_v, (void *)(uintptr_t)out,
        (int32_t)block_rows, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)ring_begin, (int32_t)ring_end, (int32_t)ring_rows, (int32_t)window, scale, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_selector_walk(uint64_t stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t gate_bf16, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16, uint64_t head_scratch, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint32_t anchor_token, uint32_t rows, uint32_t rank, uint32_t flags) {
    if (!g_glue.dflash2_selector_walk || !g_kern.exl3_dense_decode) return -6;
    uint64_t v = (uint64_t)head->exact_head.n;
    uint64_t logits_bytes = ((uint64_t)rows * v * 4u + 255u) & ~255ull;
    uint64_t logits_f32 = head_scratch;
    uint64_t sel_scratch = head_scratch + logits_bytes;
    int32_t rc = 0;
    // Use fast 4-bit shadow logits (254 MB vs 509 MB) for drafter candidates; target verify stays 100% exact EXL3-8b!
    if (g_glue.head_shadow_f32_logits && head->shadow_q4 != 0) {
        rc = g_glue.head_shadow_f32_logits(
            (const void *)(uintptr_t)x_bf16,
            (const void *)(uintptr_t)head->shadow_q4,
            (const void *)(uintptr_t)head->shadow_sc,
            (const void *)(uintptr_t)head->shadow_zr,
            (void *)(uintptr_t)logits_f32,
            (int32_t)rows, (int32_t)v, (int32_t)head->exact_head.k, flags, (void *)(uintptr_t)stream
        );
    } else {
        rc = q4_cuda_k_exl3_dense_decode_typed(
            stream, &head->exact_head, x_bf16, logits_f32, 0, 0, rows, 2 /* Q4_DTYPE_F32 */, flags
        );
    }
    if (rc != 0) return rc;
    return g_glue.dflash2_selector_walk(
        (const void *)(uintptr_t)logits_f32,
        (const void *)(uintptr_t)gate_bf16,
        (const void *)(uintptr_t)pred_cb_bf16,
        (const void *)(uintptr_t)succ_cb_bf16,
        (void *)(uintptr_t)sel_scratch,
        (void *)(uintptr_t)out_tokens_i32,
        (void *)(uintptr_t)out_scores_f32,
        (int32_t)anchor_token, (int32_t)rows, (int32_t)v, (int32_t)rank,
        (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_mxfp8_gemm(uint64_t stream, uint64_t x_bf16, const q4_mxfp8_mat_t *w, uint64_t y_bf16, uint32_t m, uint32_t flags) {
    if (!g_glue.mxfp8_gemm_small_m) return -6;
    return g_glue.mxfp8_gemm_small_m(
        (const void *)(uintptr_t)x_bf16,
        (const void *)(uintptr_t)w->codes,
        (const void *)(uintptr_t)w->scales,
        (void *)(uintptr_t)y_bf16,
        (int32_t)m, (int32_t)w->n, (int32_t)w->k, flags, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_kl_row_stats(uint64_t stream, uint64_t logits_f32, uint64_t ref_top_ix, uint64_t ref_top_lp, uint64_t ref_residual, uint64_t out_kl, uint64_t out_argmax, uint32_t m, uint32_t v, uint32_t k_ref) {
    if (!g_glue.kl_row_stats) return -6;
    return g_glue.kl_row_stats(
        (const void *)(uintptr_t)logits_f32,
        (const void *)(uintptr_t)ref_top_ix,
        (const void *)(uintptr_t)ref_top_lp,
        (const void *)(uintptr_t)ref_residual,
        (void *)(uintptr_t)out_kl,
        (void *)(uintptr_t)out_argmax,
        (int32_t)m, (int32_t)v, (int32_t)k_ref, (void *)(uintptr_t)stream
    );
}

// Fast MXFP8 prefill linear projection for M >= 64 (falls back to exact EXL3 decode slabs for M < 64)
int32_t q4_cuda_k_exl3_prefill_linear(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t mxfp8_ws, uint64_t mxfp8_ws_bytes, uint64_t split_z, uint64_t counters, uint32_t m, uint32_t flags) {
    if (m < 64u || !g_kern.exl3_dequant_to_mxfp8 || !g_kern.mxfp8_quantize || !g_kern.mxfp8_gemm_prefill) {
        return q4_cuda_k_exl3_dense_decode_typed(stream, w, x_bf16, y_bf16, split_z, counters, m, 1, flags);
    }
    uint64_t n_tiles = ((uint64_t)w->n + 63u) / 64u;
    uint64_t k_tiles = (uint64_t)w->k / 64u;
    uint64_t w_fp8_sz = (n_tiles * k_tiles * 4096u + 255u) & ~255ull;
    uint64_t w_sc_sz  = (n_tiles * k_tiles * 128u + 255u) & ~255ull;
    uint64_t x_fp8_sz = ((uint64_t)m * w->k + 255u) & ~255ull;
    uint64_t x_sc_sz  = ((uint64_t)m * (w->k / 32u) + 255u) & ~255ull;
    if (w_fp8_sz + w_sc_sz + x_fp8_sz + x_sc_sz > mxfp8_ws_bytes) {
        return q4_cuda_k_exl3_dense_decode_typed(stream, w, x_bf16, y_bf16, split_z, counters, m, 1, flags);
    }
    uint64_t off = mxfp8_ws;
    uint64_t w_fp8 = off; off += w_fp8_sz;
    uint64_t w_sc  = off; off += w_sc_sz;
    uint64_t x_fp8 = off; off += x_fp8_sz;
    uint64_t x_sc  = off;

    q4_mxfp8_mat_t mw;
    mw.codes = w_fp8; mw.scales = w_sc; mw.k = w->k; mw.n = w->n; mw.flags = 1u;
    int32_t rc = q4_cuda_k_exl3_dequant_to_mxfp8(stream, w, &mw, flags);
    if (rc != 0) return rc;
    rc = q4_cuda_k_mxfp8_quantize(stream, x_bf16, w->suh, x_fp8, x_sc, m, w->k, 1u, flags);
    if (rc != 0) return rc;
    return q4_cuda_k_mxfp8_gemm_prefill(stream, x_fp8, x_sc, &mw, y_bf16, m, flags);
}

int32_t q4_cuda_k_head_screen_and_rescore(uint64_t stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint64_t logits_opt, uint64_t head_scratch, uint32_t m, uint32_t flags) {
    // 1. Companion certified 4-bit shadow screen (top-32 bmax per row + exact EXL3-8b rescore, zero high-ID truncation).
    // Note: Lane 2 3aa847a3 k_head_select_compact truncates bub>=row_lb blocks in ascending block-ID order at m*max_hot,
    // dropping high-ID vocab blocks on real Qwen4 hidden states when >64 blocks pass Cauchy-Schwarz.
    if (g_glue.head_screen_and_rescore && head->shadow_q4 != 0 && logits_opt == 0 && m <= 16u) {
        return g_glue.head_screen_and_rescore(
            (const void *)(uintptr_t)x_bf16,
            (const void *)(uintptr_t)head->shadow_q4,
            (const void *)(uintptr_t)head->shadow_sc,
            (const void *)(uintptr_t)head->shadow_zr,
            (const void *)(uintptr_t)head->block_err,
            (const void *)(uintptr_t)head->exact_head.trellis,
            (const void *)(uintptr_t)head->exact_head.suh,
            (const void *)(uintptr_t)head->exact_head.svh,
            (void *)(uintptr_t)head_scratch,
            (void *)(uintptr_t)out_tokens_i32,
            (void *)(uintptr_t)out_scores_f32,
            (int32_t)m, (int32_t)head->exact_head.n, (int32_t)head->exact_head.k,
            flags, (void *)(uintptr_t)stream
        );
    }
    // 2. Fallback to exact EXL3 8-bit FP32 lm_head + deterministic race-free two-stage argmax
    if (g_glue.argmax_f32 && g_kern.exl3_dense_decode && logits_opt == 0) {
        uint64_t v = (uint64_t)head->exact_head.n;
        uint64_t logits_bytes = ((uint64_t)m * v * 4u + 255u) & ~255ull;
        uint64_t logits_f32 = head_scratch;
        uint64_t part_buf = head_scratch + logits_bytes;
        int32_t rc = q4_cuda_k_exl3_dense_decode_typed(
            stream, &head->exact_head, x_bf16, logits_f32, 0, 0, m, 2 /* Q4_DTYPE_F32 */, flags
        );
        if (rc != 0) return rc;
        return g_glue.argmax_f32(
            (const void *)(uintptr_t)logits_f32,
            (void *)(uintptr_t)part_buf,
            (void *)(uintptr_t)out_tokens_i32,
            (void *)(uintptr_t)out_scores_f32,
            (int32_t)m, (int32_t)v, (void *)(uintptr_t)stream
        );
    }
    return -6;
}

int32_t q4_cuda_k_argmax_bf16(uint64_t stream, uint64_t logits_bf16, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint32_t m, uint32_t v, uint32_t flags) {
    if (!g_kern.argmax_bf16) return -6;
    return g_kern.argmax_bf16(
        (const void *)(uintptr_t)logits_bf16, (void *)(uintptr_t)out_tokens_i32,
        (void *)(uintptr_t)out_scores_f32, (int32_t)m, (int32_t)v, flags, (void *)(uintptr_t)stream
    );
}
