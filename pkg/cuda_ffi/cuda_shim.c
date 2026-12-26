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
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <poll.h>
#include <time.h>
#include "dflash_shortlist_64k.h"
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
    int32_t (*shared_expert_accum_gated_f32)(void *, const void *, const void *, const void *, const void *, int32_t, int32_t, void *);
    int32_t (*exl3_shared_expert_fused_f32)(const void *, const void *, void *, const void *,
                                            const void *, const void *, const void *,
                                            const void *, const void *, const void *,
                                            const void *, const void *, const void *,
                                            void *, int32_t, int32_t, int32_t, int32_t, uint32_t, void *);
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
    int32_t (*dflash2_qk_norm_rope_dev)(const void *, void *, const void *, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_block_attn_dev)(const void *, const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*dflash2_selector_walk_dev)(const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*dflash2_selector_walk_shortlist)(const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*ple_apply_batched)(void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, const void *, const void *, const void *, int32_t, int32_t, int32_t, float, void *);
    int32_t (*ple_apply_ro)(void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, float, void *);
    int32_t (*ple_apply_batched_ro)(void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, const void *, const void *, const void *, int32_t, int32_t, int32_t, float, void *);
    int32_t (*gdn_decode_sigmoid_batched)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, const void *, const void *, const void *, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void *);
    int32_t (*full_attn_qkv_prep_batched)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*attn_decode_gqa_batched)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*gdn_state_replay_batched)(const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, const void *, const void *, const void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*ple_conv_replay_batched)(const void *, void *, const void *, const void *, const void *, int32_t, int32_t, void *);
    int32_t (*dflash2_qk_norm_rope_batched)(const void *, void *, const void *, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_ring_scatter_batched)(const void *, const void *, void *, void *, const void *, const void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*dflash2_block_attn_batched)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*dflash2_gather_masks)(const void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*dflash2_selector_walk_batched)(const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_gated_up_prefill_tc)(const void *, const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, float, void *);
    int32_t (*gdn_wy_prefill_sigmoid)(const void *, const void *, const void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, void *, int32_t, float, uint32_t, void *);
    int32_t (*compact_shadow_shortlist)(const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*exl3_prefill_tc_k12)(const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*exl3_prefill_tc)(const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*ssm_bf16_to_f32)(const void *, void *, int32_t, void *);
    int32_t (*ssm_f32_to_bf16)(const void *, void *, int32_t, void *);
    int32_t (*exl3_dense_tc_det)(const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_down_act_prefill_tc)(const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*bf16_to_mxfp8_swz)(const void *, const void *, void *, void *, int32_t, int32_t, void *);
    int32_t (*bf16_rot_in)(const void *, const void *, void *, int32_t, int32_t, void *);
    int32_t (*exl3_dequant_mxfp8_swz)(const void *, const void *, void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*exl3_dequant_bf16)(const void *, const void *, void *, int32_t, int32_t, int32_t, void *);
    int32_t (*f16_to_bf16)(const void *, void *, int64_t, void *);
    int32_t (*hc_inject_down_mxfp8_prefill)(void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, float, void *);
    int32_t (*hc_up_mxfp8_prefill)(const void *, const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, void *);
    int32_t (*dflash2_ring_scatter_dev)(const void *, const void *, void *, void *, const void *, int32_t, int32_t, int32_t, void *);
    int32_t (*mxfp8_gate_up_swiglu_small_m)(const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, uint32_t, void *);
    int32_t (*qsa_prep_pool)(const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*qsa_score_blockmask)(const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, void *);
    int32_t (*hc_inject_down_act)(void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void *);
    int32_t (*hc_inject_down_act_prefill_tc)(void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*dflash2_embed_rms)(const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, float, void *);
    int32_t (*dflash2_dyn_conv_rms)(const void *, const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*dflash2_dyn_conv_mask_rms)(const void *, const void *, const void *, const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void *);
    int32_t (*dflash2_qkv_norm_rope)(const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_qkv_norm_rope_dev)(const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_qkv_norm_rope_batched)(const void *, const void *, const void *, const void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_kv_absorb)(const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_kv_absorb_dev)(const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*dflash2_kv_absorb_batched)(const void *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, void *);
    int32_t (*hc_inject_down_act_m16)(void *, const void *, const void *, const void *, const void *, const void *, void *, void *, void *, void *, int32_t, int32_t, int32_t, int32_t, float, uint32_t, void *);
} q4_glue_t;

static q4_glue_t g_glue;

// Optional env-gated per-op GPU profiler (Q4_PROFILE=1). Zero overhead when unset.
enum {
    PROF_HC_DOWN = 0,
    PROF_HC_UP,
    PROF_HC_INJ,
    PROF_EXL3_DENSE,
    PROF_F16_MV,
    PROF_GDN,
    PROF_ATTN_PREP,
    PROF_ATTN_GQA,
    PROF_MOE_ROUTE,
    PROF_MOE_GU,
    PROF_MOE_DOWN,
    PROF_MOE_SH,
    PROF_HEAD,
    PROF_PLE,
    PROF_DTOD,
    PROF_DFLASH,
    PROF_DF_HEAD,
    PROF_DF_SEL,
    PROF_GRAPH,
    PROF_EXL3_PREFILL,
    PROF_ATTN_PREFILL,
    PROF_QSA,
    PROF_COUNT
};
static const char *g_prof_names[PROF_COUNT] = {
    "hc_down", "hc_up", "hc_inj", "exl3_dense", "f16_mv", "gdn",
    "attn_prep", "attn_gqa", "moe_route", "moe_gu", "moe_down", "moe_sh",
    "head", "ple", "dtod", "dflash", "df_head", "df_sel", "graph", "exl3_prefill", "attn_prefill", "qsa"
};
static int g_prof_mode = -1;
static int g_in_graph_capture = 0;
static int g_prof_depth = 0;
static double g_prof_us[PROF_COUNT];
static uint32_t g_prof_calls[PROF_COUNT];
static uint32_t g_prof_last_m = 0;
static uint32_t g_prof_sync_cnt = 0;

static inline int prof_active(void) {
    if (__builtin_expect(g_prof_mode < 0, 0)) {
        const char *e = getenv("Q4_PROFILE");
        g_prof_mode = (e && e[0] >= '1' && e[0] <= '9') ? (e[0] - '0') : 0;
    }
    return __builtin_expect(g_prof_mode && !g_in_graph_capture, 0);
}

static inline uint64_t prof_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint64_t prof_begin(uint64_t stream) {
    if (!prof_active() || g_prof_depth > 0) return 0;
    g_prof_depth = 1;
    g_drv.cuStreamSynchronize((CUstream)(uintptr_t)stream);
    return prof_now_ns();
}

static inline void prof_end(int bucket, uint64_t t0, uint64_t stream, uint32_t m_hint) {
    if (!t0) return;
    g_drv.cuStreamSynchronize((CUstream)(uintptr_t)stream);
    uint64_t dt = prof_now_ns() - t0;
    g_prof_us[bucket] += (double)dt * 1e-3;
    g_prof_calls[bucket] += 1u;
    if (m_hint > 0) g_prof_last_m = m_hint;
    g_prof_depth = 0;
}

static uint32_t hc_glue_max_m(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_GLUE_MAX_M");
        if (e && e[0]) {
            long long v = atoll(e);
            cached = (v >= 0 && v <= 256) ? (int32_t)v : 0;
        } else {
            cached = 0;
        }
    }
    return (uint32_t)cached;
}

// Phase 10 GDN SSM format mode: 0 = FP32, 1 = FP16 (1u << 18), 2 = BF16 (1u << 19).
static inline int ssm_fmt_mode(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_SSM_FMT");
        if (e && e[0]) {
            if (strcmp(e, "fp16") == 0 || strcmp(e, "f16") == 0 || strcmp(e, "16") == 0) cached = 1;
            else if (strcmp(e, "bf16") == 0) cached = 2;
            else cached = 0;
        } else {
            const char *b = getenv("Q4_SSM_BF16");
            if (b && b[0] == '0') cached = 0;
            else if (b && b[0] == '1') cached = 2;
            else cached = 1; // Default FP16 (1u << 18); A/B verified vs BF16 & FP32
        }
    }
    return cached;
}

static inline uint32_t ssm_bf16_flag(void) {
    int mode = ssm_fmt_mode();
    if (mode == 1) return (1u << 18); // Q4_FLAG_GDN_SSM_FP16
    if (mode == 2) return (1u << 19); // Q4_FLAG_GDN_SSM_BF16
    return 0u;
}

static inline int gdn_replay_native_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_GDN_REPLAY_NATIVE");
        if (e && e[0]) cached = (e[0] == '0') ? 0 : 1;
        else cached = 1; // Wave 3 native k_gdn_decode_ssm includes exact inter-row FP16/BF16 rounding
    }
    return cached;
}

static inline int hc_native_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_NATIVE");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static inline int gdn_native_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_GDN_NATIVE");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static uint32_t head_glue_max_m(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HEAD_GLUE_MAX_M");
        if (e && e[0]) {
            long long v = atoll(e);
            cached = (v >= 0 && v <= 32) ? (int32_t)v : 0;
        } else {
            cached = 0;
        }
    }
    return (uint32_t)cached;
}

static inline int gdn_wy_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_GDN_WY");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static inline int hc_up_tc_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_UP_TC");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static inline int hc_m16_fused_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_M16_FUSED");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static inline int dflash_tc_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_DFLASH_TC");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static inline int dflash_shortlist_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_DFLASH_SHORTLIST");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

static uint64_t g_sl_ids_dev = 0;
static uint64_t g_sl_q4 = 0;
static uint64_t g_sl_sc = 0;
static uint64_t g_sl_zr = 0;
static uint32_t g_sl_vocab = 0;
static uint32_t g_sl_k = 0;

static uint64_t dflash_draft_vocab(uint64_t full_v) {
    static int64_t cached = -1;
    if (cached < 0) {
        const char *e = getenv("Q4_DFLASH_V");
        if (e && e[0]) {
            long long v = atoll(e);
            cached = (v > 0 && (v & 63) == 0) ? (int64_t)v : 151680;
        } else {
            cached = 151680;
        }
    }
    return ((uint64_t)cached < full_v) ? (uint64_t)cached : full_v;
}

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
    if (g_drv.cuMemsetD8Async) g_drv.cuMemsetD8Async(p, 0, (size_t)alloc_sz, NULL);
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
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_drv.cuMemcpyDtoDAsync((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)len, (CUstream)(uintptr_t)stream);
    prof_end(PROF_DTOD, t0, stream, 0);
    return rc;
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
    int32_t rc = g_drv.cuStreamSynchronize((CUstream)(uintptr_t)stream);
    if (prof_active()) {
        double tot_ms = 0.0;
        for (int i = 0; i < PROF_COUNT; ++i) tot_ms += g_prof_us[i] * 1e-3;
        g_prof_sync_cnt++;
        if (tot_ms >= 2.0 && (g_prof_mode >= 2 || g_prof_sync_cnt <= 40 || (g_prof_sync_cnt % 16) == 0)) {
            fprintf(stderr, "PROF[sync=%u M=%u tot=%.2fms]:", g_prof_sync_cnt, g_prof_last_m, tot_ms);
            for (int i = 0; i < PROF_COUNT; ++i) {
                if (g_prof_calls[i] > 0) {
                    fprintf(stderr, " %s=%.2f(%u)", g_prof_names[i], g_prof_us[i] * 1e-3, g_prof_calls[i]);
                }
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }
        memset(g_prof_us, 0, sizeof(g_prof_us));
        memset(g_prof_calls, 0, sizeof(g_prof_calls));
        g_prof_last_m = 0;
    }
    return rc;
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
    g_in_graph_capture = 1;
    return g_drv.cuStreamBeginCapture((CUstream)(uintptr_t)stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
}

int32_t q4_cuda_graph_end_capture(uint64_t stream, uint64_t *out_graph) {
    if (!g_drv.initialized) return -1;
    CUgraph g = NULL;
    CUresult rc = g_drv.cuStreamEndCapture((CUstream)(uintptr_t)stream, &g);
    g_in_graph_capture = 0;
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
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_drv.cuGraphLaunch((CUgraphExec)(uintptr_t)exec, (CUstream)(uintptr_t)stream);
    prof_end(PROF_GRAPH, t0, stream, 0);
    return rc;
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

typedef struct {
    uint64_t ptr;
    uint64_t len;
    char path[1024];
} q4_mmap_entry_t;

static pthread_mutex_t g_mmap_mu = PTHREAD_MUTEX_INITIALIZER;
static q4_mmap_entry_t g_mmap_entries[32];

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
    // Never mark the 39 GiB resident n-gram table MADV_SEQUENTIAL (Linux drop-behind evicts it on scan).
    if (sz < (20ull << 30)) {
        (void)madvise(p, sz, MADV_SEQUENTIAL);
    } else {
        (void)madvise(p, sz, MADV_NORMAL);
    }
    uint64_t up = (uint64_t)(uintptr_t)p;
    pthread_mutex_lock(&g_mmap_mu);
    for (int i = 0; i < 32; ++i) {
        if (g_mmap_entries[i].ptr == 0) {
            g_mmap_entries[i].ptr = up;
            g_mmap_entries[i].len = (uint64_t)sz;
            size_t ncopy = strlen(cpath);
            if (ncopy >= sizeof(g_mmap_entries[i].path)) ncopy = sizeof(g_mmap_entries[i].path) - 1;
            memcpy(g_mmap_entries[i].path, cpath, ncopy);
            g_mmap_entries[i].path[ncopy] = '\0';
            break;
        }
    }
    pthread_mutex_unlock(&g_mmap_mu);
    *out_ptr = up;
    *out_len = (uint64_t)sz;
    return 0;
}

int32_t q4_cuda_host_munmap(uint64_t ptr, uint64_t len) {
    if (ptr == 0 || len == 0) return 0;
    char drop_path[1024];
    drop_path[0] = '\0';
    pthread_mutex_lock(&g_mmap_mu);
    for (int i = 0; i < 32; ++i) {
        if (g_mmap_entries[i].ptr == ptr) {
            if (len >= (64ull << 20) && len < (20ull << 30)) {
                memcpy(drop_path, g_mmap_entries[i].path, sizeof(drop_path));
            }
            g_mmap_entries[i].ptr = 0;
            g_mmap_entries[i].len = 0;
            g_mmap_entries[i].path[0] = '\0';
            break;
        }
    }
    pthread_mutex_unlock(&g_mmap_mu);
    if (munmap((void *)(uintptr_t)ptr, (size_t)len) != 0) return -errno;
    // Drop already-uploaded checkpoint shards (~19 GiB) from OS page cache to free unified memory for PLE.
    if (drop_path[0] != '\0') {
        int fd = open(drop_path, O_RDONLY);
        if (fd >= 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
    }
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
    // Ensure MADV_NORMAL during prewarm so Linux never drop-behinds scanned pages.
    (void)madvise((void *)(uintptr_t)ptr, (size_t)len, MADV_NORMAL);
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
    // Switch PLE mmap to MADV_RANDOM after prewarm so random token lookups don't trigger 128 KiB readahead churn.
    (void)madvise((void *)(uintptr_t)ptr, (size_t)len, MADV_RANDOM);
    *out_checksum = total;
    return 0;
}

// Fast multi-threaded C bulk PLE gather directly from mmap into double-buffered pinned host staging + async HtoD
typedef struct {
    const uint8_t *mmap_base;
    uint64_t mmap_len;
    const uint64_t *shard_file_offsets;
    const uint64_t *shard_rows;
    uint64_t n_shards;
    uint64_t shard0_rows;
    uint64_t shard_row_bytes;
    const uint64_t *head_offsets;
    const uint64_t *head_vocab_sizes;
    uint64_t n_heads;
    int64_t m0, m1, m2;
    uint32_t eos_token_id;
    uint32_t heads_per_ngram;
    uint32_t prev2, prev1;
    const uint32_t *tokens;
    size_t n_tokens;
    uint8_t *dst_buf;
    size_t tok_start;
    size_t tok_end;
} ple_bulk_task_t;

static inline uint64_t ple_hash_uid_c(
    uint32_t t_prev2, uint32_t t_prev1, uint32_t t_cur,
    uint32_t eos_token_id, int64_t m0, int64_t m1, int64_t m2,
    int is_trigram, uint64_t vocab_size, uint64_t offset
) {
    if (vocab_size == 0) return offset;
    uint64_t s0 = (uint64_t)t_cur;
    uint64_t s1 = (uint64_t)t_prev1;
    uint64_t s2 = (t_prev1 == eos_token_id) ? (uint64_t)eos_token_id : (uint64_t)t_prev2;
    uint64_t mixed2 = (s0 * (uint64_t)m0) ^ (s1 * (uint64_t)m1);
    int64_t mixed = (int64_t)(is_trigram ? (mixed2 ^ (s2 * (uint64_t)m2)) : mixed2);
    int64_t mi = (int64_t)vocab_size;
    int64_t r = mixed % mi;
    if (r < 0) r += mi;
    return (uint64_t)r + offset;
}

static void *ple_bulk_worker(void *arg) {
    const ple_bulk_task_t *t = (const ple_bulk_task_t *)arg;
    const size_t token_bytes = (size_t)(t->n_heads * t->shard_row_bytes);
    for (size_t i = t->tok_start; i < t->tok_end; ++i) {
        uint32_t cur = t->tokens[i];
        uint32_t p1 = (i == 0) ? t->prev1 : t->tokens[i - 1];
        uint32_t p2 = (i == 0) ? t->prev2 : ((i == 1) ? t->prev1 : t->tokens[i - 2]);
        uint8_t *dst = t->dst_buf + i * token_bytes;
        for (uint64_t h = 0; h < t->n_heads; ++h) {
            int is_tri = (h >= (uint64_t)t->heads_per_ngram);
            uint64_t vsz = t->head_vocab_sizes[h];
            uint64_t off = t->head_offsets[h];
            uint64_t uid = ple_hash_uid_c(p2, p1, cur, t->eos_token_id, t->m0, t->m1, t->m2, is_tri, vsz, off);
            uint64_t si = uid / t->shard0_rows;
            uint64_t local_row = uid % t->shard0_rows;
            if (si >= t->n_shards) si = t->n_shards - 1;
            uint64_t srows = t->shard_rows[si];
            if (local_row >= srows) local_row = srows - 1;
            uint64_t byte_off = t->shard_file_offsets[si] + local_row * t->shard_row_bytes;
            if (byte_off + t->shard_row_bytes <= t->mmap_len) {
                memcpy(dst + h * t->shard_row_bytes, t->mmap_base + byte_off, (size_t)t->shard_row_bytes);
            } else {
                memset(dst + h * t->shard_row_bytes, 0, (size_t)t->shard_row_bytes);
            }
        }
    }
    return NULL;
}

static uint8_t *g_ple_pin[2] = {NULL, NULL};
static size_t g_ple_pin_cap[2] = {0, 0};
static CUevent g_ple_pin_ev[2] = {NULL, NULL};
static int g_ple_pin_ev_live[2] = {0, 0};
static int g_ple_pin_idx = 0;

static uint8_t *ensure_ple_pin_buf(int slot, size_t need) {
    if (g_ple_pin[slot] && g_ple_pin_cap[slot] >= need) return g_ple_pin[slot];
    if (g_ple_pin[slot]) {
        if (g_ple_pin_ev_live[slot] && g_ple_pin_ev[slot] && g_drv.cuEventSynchronize) {
            g_drv.cuEventSynchronize(g_ple_pin_ev[slot]);
            g_ple_pin_ev_live[slot] = 0;
        }
        if (g_drv.cuMemHostUnregister) g_drv.cuMemHostUnregister(g_ple_pin[slot]);
        free(g_ple_pin[slot]);
        g_ple_pin[slot] = NULL;
        g_ple_pin_cap[slot] = 0;
    }
    size_t alloc_sz = need > (32ull * 1024ull * 1024ull) ? need : (32ull * 1024ull * 1024ull);
    void *p = NULL;
    if (posix_memalign(&p, 4096, alloc_sz) != 0 || !p) return NULL;
    if (g_drv.cuMemHostRegister) {
        (void)g_drv.cuMemHostRegister(p, alloc_sz, CU_MEMHOSTREGISTER_PORTABLE);
    }
    if (!g_ple_pin_ev[slot] && g_drv.cuEventCreate) {
        g_drv.cuEventCreate(&g_ple_pin_ev[slot], CU_EVENT_DISABLE_TIMING);
    }
    g_ple_pin[slot] = (uint8_t *)p;
    g_ple_pin_cap[slot] = alloc_sz;
    return g_ple_pin[slot];
}

int32_t q4_cuda_ple_gather_bulk_async(
    uint64_t mmap_base,
    uint64_t mmap_len,
    const uint64_t *shard_file_offsets, size_t n_shards,
    const uint64_t *shard_rows, size_t n_shard_rows,
    uint64_t shard_row_bytes,
    const uint64_t *head_offsets, size_t n_head_offsets,
    const uint64_t *head_vocab_sizes, size_t n_head_vocab_sizes,
    int64_t mult0, int64_t mult1, int64_t mult2,
    uint32_t eos_token_id,
    uint32_t heads_per_ngram,
    uint32_t prev2, uint32_t prev1,
    const uint32_t *tokens, size_t n_tokens,
    uint64_t dst_dev,
    uint64_t stream
) {
    if (!g_drv.initialized) return -1;
    if (n_tokens == 0 || n_shards == 0 || n_head_offsets == 0 || shard_row_bytes == 0) return 0;
    if (n_shard_rows < n_shards || n_head_vocab_sizes < n_head_offsets || shard_rows[0] == 0) return -3;
    size_t n_heads = n_head_offsets;
    size_t total_bytes = n_tokens * n_heads * (size_t)shard_row_bytes;

    int slot = g_ple_pin_idx;
    g_ple_pin_idx ^= 1;
    if (g_ple_pin_ev_live[slot] && g_ple_pin_ev[slot] && g_drv.cuEventSynchronize) {
        g_drv.cuEventSynchronize(g_ple_pin_ev[slot]);
        g_ple_pin_ev_live[slot] = 0;
    }
    uint8_t *dst_buf = ensure_ple_pin_buf(slot, total_bytes);
    if (!dst_buf) return -4;

    ple_bulk_task_t base;
    base.mmap_base = (const uint8_t *)(uintptr_t)mmap_base;
    base.mmap_len = mmap_len;
    base.shard_file_offsets = shard_file_offsets;
    base.shard_rows = shard_rows;
    base.n_shards = (uint64_t)n_shards;
    base.shard0_rows = shard_rows[0];
    base.shard_row_bytes = shard_row_bytes;
    base.head_offsets = head_offsets;
    base.head_vocab_sizes = head_vocab_sizes;
    base.n_heads = (uint64_t)n_heads;
    base.m0 = mult0; base.m1 = mult1; base.m2 = mult2;
    base.eos_token_id = eos_token_id;
    base.heads_per_ngram = heads_per_ngram;
    base.prev2 = prev2; base.prev1 = prev1;
    base.tokens = tokens;
    base.n_tokens = n_tokens;
    base.dst_buf = dst_buf;

    if (n_tokens >= 256) {
        const size_t nt = 8;
        pthread_t tids[8];
        ple_bulk_task_t tasks[8];
        size_t chunk = (n_tokens + nt - 1) / nt;
        size_t launched = 0;
        for (size_t i = 0; i < nt; ++i) {
            size_t s = i * chunk;
            if (s >= n_tokens) break;
            size_t e = s + chunk;
            if (e > n_tokens) e = n_tokens;
            tasks[i] = base;
            tasks[i].tok_start = s;
            tasks[i].tok_end = e;
            if (pthread_create(&tids[i], NULL, ple_bulk_worker, &tasks[i]) == 0) launched++;
            else ple_bulk_worker(&tasks[i]);
        }
        for (size_t i = 0; i < launched; ++i) pthread_join(tids[i], NULL);
    } else {
        base.tok_start = 0;
        base.tok_end = n_tokens;
        ple_bulk_worker(&base);
    }

    CUresult rc = g_drv.cuMemcpyHtoDAsync((CUdeviceptr)dst_dev, dst_buf, total_bytes, (CUstream)(uintptr_t)stream);
    if (rc == CUDA_SUCCESS && g_ple_pin_ev[slot] && g_drv.cuEventRecord) {
        if (g_drv.cuEventRecord(g_ple_pin_ev[slot], (CUstream)(uintptr_t)stream) == CUDA_SUCCESS) {
            g_ple_pin_ev_live[slot] = 1;
        }
    }
    return rc;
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
    g_glue.shared_expert_accum_gated_f32 = dlsym(glib, "q4g_shared_expert_accum_gated_f32");
    g_glue.exl3_shared_expert_fused_f32 = dlsym(glib, "q4g_exl3_shared_expert_fused_f32");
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
    g_glue.dflash2_qk_norm_rope_dev = dlsym(glib, "q4g_dflash2_qk_norm_rope_dev");
    g_glue.dflash2_block_attn_dev = dlsym(glib, "q4g_dflash2_block_attn_dev");
    g_glue.dflash2_selector_walk_dev = dlsym(glib, "q4g_dflash2_selector_walk_dev");
    g_glue.dflash2_selector_walk_shortlist = dlsym(glib, "q4g_dflash2_selector_walk_shortlist");
    g_glue.ple_apply_batched = dlsym(glib, "q4g_ple_apply_batched");
    g_glue.ple_apply_ro = dlsym(glib, "q4g_ple_apply_ro");
    g_glue.ple_apply_batched_ro = dlsym(glib, "q4g_ple_apply_batched_ro");
    g_glue.gdn_decode_sigmoid_batched = dlsym(glib, "q4g_gdn_decode_sigmoid_batched");
    g_glue.full_attn_qkv_prep_batched = dlsym(glib, "q4g_full_attn_qkv_prep_batched");
    g_glue.attn_decode_gqa_batched = dlsym(glib, "q4g_attn_decode_gqa_batched");
    g_glue.gdn_state_replay_batched = dlsym(glib, "q4g_gdn_state_replay_batched");
    g_glue.ple_conv_replay_batched = dlsym(glib, "q4g_ple_conv_replay_batched");
    g_glue.dflash2_qk_norm_rope_batched = dlsym(glib, "q4g_dflash2_qk_norm_rope_batched");
    g_glue.dflash2_ring_scatter_batched = dlsym(glib, "q4g_dflash2_ring_scatter_batched");
    g_glue.dflash2_block_attn_batched = dlsym(glib, "q4g_dflash2_block_attn_batched");
    g_glue.dflash2_gather_masks = dlsym(glib, "q4g_dflash2_gather_masks");
    g_glue.dflash2_selector_walk_batched = dlsym(glib, "q4g_dflash2_selector_walk_batched");
    g_glue.hc_gated_up_prefill_tc = dlsym(glib, "q4g_hc_gated_up_prefill_tc");
    g_glue.gdn_wy_prefill_sigmoid = dlsym(glib, "q4g_gdn_wy_prefill_sigmoid");
    g_glue.compact_shadow_shortlist = dlsym(glib, "q4g_compact_shadow_shortlist");
    g_glue.exl3_prefill_tc_k12 = dlsym(glib, "q4g_exl3_prefill_tc_k12");
    g_glue.exl3_prefill_tc = dlsym(glib, "q4g_exl3_prefill_tc");
    g_glue.ssm_bf16_to_f32 = dlsym(glib, "q4g_ssm_bf16_to_f32");
    g_glue.ssm_f32_to_bf16 = dlsym(glib, "q4g_ssm_f32_to_bf16");
    g_glue.exl3_dense_tc_det = dlsym(glib, "q4g_exl3_dense_tc_det");
    g_glue.hc_down_act_prefill_tc = dlsym(glib, "q4g_hc_down_act_prefill_tc");
    g_glue.bf16_to_mxfp8_swz = dlsym(glib, "q4g_bf16_to_mxfp8_swz");
    g_glue.bf16_rot_in = dlsym(glib, "q4g_bf16_rot_in");
    g_glue.exl3_dequant_mxfp8_swz = dlsym(glib, "q4g_exl3_dequant_mxfp8_swz");
    g_glue.exl3_dequant_bf16 = dlsym(glib, "q4g_exl3_dequant_bf16");
    g_glue.f16_to_bf16 = dlsym(glib, "q4g_f16_to_bf16");
    g_glue.hc_inject_down_mxfp8_prefill = dlsym(glib, "q4g_hc_inject_down_mxfp8_prefill");
    g_glue.hc_up_mxfp8_prefill = dlsym(glib, "q4g_hc_up_mxfp8_prefill");
    g_glue.dflash2_ring_scatter_dev = dlsym(glib, "q4g_dflash2_ring_scatter_dev");
    g_glue.mxfp8_gate_up_swiglu_small_m = dlsym(glib, "q4g_mxfp8_gate_up_swiglu_small_m");
    g_glue.qsa_prep_pool = dlsym(glib, "q4g_qsa_prep_pool");
    g_glue.qsa_score_blockmask = dlsym(glib, "q4g_qsa_score_blockmask");
    g_glue.hc_inject_down_act = dlsym(glib, "q4g_hc_inject_down_act");
    g_glue.hc_inject_down_act_prefill_tc = dlsym(glib, "q4g_hc_inject_down_act_prefill_tc");
    g_glue.dflash2_embed_rms = dlsym(glib, "q4g_dflash2_embed_rms");
    g_glue.dflash2_dyn_conv_rms = dlsym(glib, "q4g_dflash2_dyn_conv_rms");
    g_glue.dflash2_dyn_conv_mask_rms = dlsym(glib, "q4g_dflash2_dyn_conv_mask_rms");
    g_glue.dflash2_qkv_norm_rope = dlsym(glib, "q4g_dflash2_qkv_norm_rope");
    g_glue.dflash2_qkv_norm_rope_dev = dlsym(glib, "q4g_dflash2_qkv_norm_rope_dev");
    g_glue.dflash2_qkv_norm_rope_batched = dlsym(glib, "q4g_dflash2_qkv_norm_rope_batched");
    g_glue.dflash2_kv_absorb = dlsym(glib, "q4g_dflash2_kv_absorb");
    g_glue.dflash2_kv_absorb_dev = dlsym(glib, "q4g_dflash2_kv_absorb_dev");
    g_glue.dflash2_kv_absorb_batched = dlsym(glib, "q4g_dflash2_kv_absorb_batched");
    g_glue.hc_inject_down_act_m16 = dlsym(glib, "q4g_hc_inject_down_act_m16");
}

static void warmup_cublaslt_plans(void);
static int32_t run_cublaslt_bf16_exl3(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint32_t m);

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
    warmup_cublaslt_plans();
    return 0;
}

int32_t q4_cuda_k_workspace_query(int32_t max_decode_rows, int32_t max_prefill_rows, q4_ws_req_t *out_req) {
    if (!g_kern.workspace_query) return -6;
    return g_kern.workspace_query(max_decode_rows, max_prefill_rows, out_req);
}

int32_t q4_cuda_k_build_head_screen(uint64_t stream, const q4_exl3_mat_t *exact_head, const q4_head_screen_t *dst_screen) {
    if (!g_kern.head_build_shadow_from_exl3) return -6;
    int32_t rc = g_kern.head_build_shadow_from_exl3(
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
    if (rc != 0) return rc;
    // Build fixed 64K frequency-ordered DFlash2 shadow head (67 MB vs 155 MB, covers all 65,536 top tokens incl. >=151680)
    if (dflash_shortlist_enabled() && g_glue.compact_shadow_shortlist && g_drv.initialized &&
        exact_head->n == Q4_DFLASH_SHORTLIST_VOCAB && (exact_head->k & 63u) == 0u &&
        dst_screen->shadow_q4 != 0 && g_sl_q4 == 0) {
        int32_t *h_ids = (int32_t *)malloc((size_t)Q4_DFLASH_SHORTLIST_COUNT * sizeof(int32_t));
        if (h_ids) {
            uint32_t out_n = 0;
            for (uint32_t bi = 0; bi < Q4_DFLASH_SHORTLIST_MASK_BYTES; ++bi) {
                uint8_t b = k_dflash_shortlist_64k_mask[bi];
                while (b) {
                    int bit = __builtin_ctz((unsigned)b);
                    if (out_n < Q4_DFLASH_SHORTLIST_COUNT) {
                        h_ids[out_n++] = (int32_t)(bi * 8u + (uint32_t)bit);
                    }
                    b &= (uint8_t)(b - 1u);
                }
            }
            if (out_n == Q4_DFLASH_SHORTLIST_COUNT) {
                uint64_t nb_sl = (uint64_t)Q4_DFLASH_SHORTLIST_COUNT >> 6;
                uint64_t kg = (uint64_t)exact_head->k >> 6;
                size_t ids_bytes = (size_t)Q4_DFLASH_SHORTLIST_COUNT * sizeof(int32_t);
                size_t q4_bytes = (size_t)(nb_sl * kg * 64u * 8u * 4u);
                size_t sc_bytes = (size_t)(nb_sl * kg * 64u * 2u);
                CUdeviceptr d_ids = 0, d_q4 = 0, d_sc = 0, d_zr = 0;
                if (g_drv.cuMemAlloc(&d_ids, ids_bytes) == CUDA_SUCCESS &&
                    g_drv.cuMemAlloc(&d_q4, q4_bytes) == CUDA_SUCCESS &&
                    g_drv.cuMemAlloc(&d_sc, sc_bytes) == CUDA_SUCCESS &&
                    g_drv.cuMemAlloc(&d_zr, sc_bytes) == CUDA_SUCCESS &&
                    g_drv.cuMemcpyHtoD(d_ids, h_ids, ids_bytes) == CUDA_SUCCESS) {
                    int32_t crc = g_glue.compact_shadow_shortlist(
                        (const void *)(uintptr_t)dst_screen->shadow_q4,
                        (const void *)(uintptr_t)dst_screen->shadow_sc,
                        (const void *)(uintptr_t)dst_screen->shadow_zr,
                        (const void *)(uintptr_t)d_ids,
                        (void *)(uintptr_t)d_q4,
                        (void *)(uintptr_t)d_sc,
                        (void *)(uintptr_t)d_zr,
                        (int32_t)exact_head->n,
                        (int32_t)Q4_DFLASH_SHORTLIST_COUNT,
                        (int32_t)exact_head->k,
                        (void *)(uintptr_t)stream
                    );
                    if (crc == 0) {
                        g_sl_ids_dev = (uint64_t)d_ids;
                        g_sl_q4 = (uint64_t)d_q4;
                        g_sl_sc = (uint64_t)d_sc;
                        g_sl_zr = (uint64_t)d_zr;
                        g_sl_vocab = Q4_DFLASH_SHORTLIST_COUNT;
                        g_sl_k = exact_head->k;
                    } else {
                        g_drv.cuMemFree(d_ids); g_drv.cuMemFree(d_q4); g_drv.cuMemFree(d_sc); g_drv.cuMemFree(d_zr);
                    }
                } else {
                    if (d_ids) g_drv.cuMemFree(d_ids);
                    if (d_q4) g_drv.cuMemFree(d_q4);
                    if (d_sc) g_drv.cuMemFree(d_sc);
                    if (d_zr) g_drv.cuMemFree(d_zr);
                }
            }
            free(h_ids);
        }
    }
    return 0;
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
static int g_det_prefill_mode = 0;

static inline int hc_mxfp8_prefill_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_MXFP8_PF");
        cached = (e && e[0]) ? atoi(e) : 1;
    }
    return cached;
}

static inline int hc_up_mxfp8_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_UP_MXFP8");
        cached = (e && e[0]) ? atoi(e) : 0;
    }
    return cached;
}

static inline uint32_t hc_tc_min_m(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_TC_MIN_M");
        if (e && e[0]) {
            long long v = atoll(e);
            cached = (v >= 17 && v <= 256) ? (int32_t)v : 65;
        } else {
            cached = 65;
        }
    }
    return (uint32_t)cached;
}

static inline uint32_t hc_m16_max_m(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_M16_MAX_M");
        if (e && e[0]) {
            long long v = atoll(e);
            cached = (v >= 16 && v <= 64) ? (int32_t)v : 64;
        } else {
            cached = 64;
        }
    }
    return (uint32_t)cached;
}

int32_t q4_cuda_k_hc_down_act(uint64_t stream, uint64_t h_in, const q4_hc_weights_t *w, uint64_t act_out, uint64_t inj_out, uint64_t split_part, uint64_t counters, uint32_t m, uint32_t flags) {
    g_last_hc_rinv_ptr = 0;
    g_last_hc_normed_h_ptr = 0;
    g_det_prefill_mode = (flags & (1u << 18)) ? 1 : 0;

    // 0. Wave-9 native sm_121a MXFP8 TC prefill HC Down (M > 256, non-det): exports rinv directly to HC Up!
    if (m > 256u && !(flags & (1u << 18)) && !g_in_graph_capture && hc_mxfp8_prefill_enabled() &&
        w->down.k == 8192u && w->hc_lowrank == 256u && g_glue.hc_inject_down_mxfp8_prefill) {
        const uint64_t rinv_bytes = ((uint64_t)m * 4u * 4u + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(rinv_bytes);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            g_last_hc_h_ptr = h_in;
            g_last_hc_rinv_ptr = ws;
            g_last_hc_m = m;
            int32_t rc = g_glue.hc_inject_down_mxfp8_prefill(
                (void *)(uintptr_t)h_in, NULL, NULL,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->down.codes,
                (const void *)(uintptr_t)w->down.scales,
                (void *)(uintptr_t)act_out,
                w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
                (void *)(uintptr_t)ws,
                (int32_t)m, (int32_t)w->down.n, w->eps, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_DOWN, t0, stream, m);
            return rc;
        }
    }

    // 1. Small-M (default M <= 16) rinv-cached HC Down+Act so subsequent HC Up-Mix skips 81 k_hc_stream_rinv launches (~1.66 ms/tok win!).
    if (m <= hc_glue_max_m() && g_glue.hc_down_act && split_part != 0) {
        uint64_t t0 = prof_begin(stream);
        g_last_hc_h_ptr = h_in;
        g_last_hc_rinv_ptr = split_part;
        g_last_hc_m = m;
        int32_t rc = g_glue.hc_down_act(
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
        prof_end(PROF_HC_DOWN, t0, stream, m);
        return rc;
    }

    // 1a. Fused M=2..64 single-pass RMSNorm + weight-reuse HC Down+Act (0-ULP [ROW0-INV]):
    //     M=2..16 uses caller split_part (CUDA-Graph safe); M=17..64 uses prefill_ws (streams W_down ONCE!).
    if (m >= 2u && m <= hc_m16_max_m() && (m <= 16u || !g_in_graph_capture) &&
        hc_m16_fused_enabled() && g_glue.hc_inject_down_act_m16 &&
        w->down.k == 8192u && w->hc_lowrank == 256u && split_part != 0 && counters != 0) {
        uint64_t rinv_off = (m <= 16u) ? 262144ull : (((uint64_t)m * 8192ull * 2ull + 255ull) & ~255ull);
        uint64_t sp_ptr = split_part;
        if (m > 16u) {
            uint64_t split_off = rinv_off + (((uint64_t)m * 16ull + 255ull) & ~255ull);
            uint64_t need = split_off + 8ull * (uint64_t)m * (uint64_t)w->down.n * 4ull + 256ull;
            sp_ptr = ensure_prefill_ws(need);
        }
        if (sp_ptr != 0) {
            uint64_t t0 = prof_begin(stream);
            g_last_hc_h_ptr = h_in;
            g_last_hc_rinv_ptr = sp_ptr + rinv_off;
            g_last_hc_m = m;
            int32_t rc = g_glue.hc_inject_down_act_m16(
                (void *)(uintptr_t)h_in,
                NULL,
                NULL,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->down.codes,
                (const void *)(uintptr_t)w->down.scales,
                (void *)(uintptr_t)act_out,
                w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
                (void *)(uintptr_t)sp_ptr,
                (void *)(uintptr_t)counters,
                (int32_t)m, (int32_t)w->down.n, (int32_t)w->down.k, (int32_t)w->hc_lowrank,
                w->eps, flags, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_DOWN, t0, stream, m);
            return rc;
        }
    }

    // 1b. Medium/High-M batched verify (M = 32..256) and deterministic distinct-batch prefill (FLAG_DET_PREFILL):
    //     BM=64/BN=64/SK=8 0-ULP FP16-TC HC Down+Act (0-ULP bit-exact with M=1, shares rinv with HC Up!).
    if (m >= hc_tc_min_m() && (m <= 256u || (flags & (1u << 18))) && !g_in_graph_capture && hc_up_tc_enabled() && w->down.k == 8192u && w->hc_lowrank == 256u &&
        g_glue.hc_down_act_prefill_tc && g_glue.hc_gated_up_prefill_tc) {
        const uint64_t rinv_bytes = ((uint64_t)m * 4u * 4u + 255u) & ~255ull;
        const uint64_t sp_bytes = (uint64_t)m * 8u * (uint64_t)w->down.n * 4u + 256u;
        uint64_t ws = ensure_prefill_ws(rinv_bytes + sp_bytes);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            g_last_hc_h_ptr = h_in;
            g_last_hc_rinv_ptr = ws;
            g_last_hc_m = m;
            int32_t rc = g_glue.hc_down_act_prefill_tc(
                (const void *)(uintptr_t)h_in,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->down.codes,
                (const void *)(uintptr_t)w->down.scales,
                (void *)(uintptr_t)act_out,
                w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
                (void *)(uintptr_t)ws,
                (int32_t)m, (int32_t)w->down.n, (int32_t)w->down.k, (int32_t)w->hc_lowrank,
                w->eps, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_DOWN, t0, stream, m);
            return rc;
        }
    }

    // 2. Lane 2 Phase 9 unified sm_121a HC Down+Act with native Qwen4 GatedResidual (1u << 16):
    // - M = 1..256: native 0-ULP batch-invariant FP16 TC (Q4_HC_TC_MAX_M = 256) in ONE launch
    // - M > 256 (prefill, up to 8192): exact FP16-TC prefill HC Down (cos=0.999990, zero E4M3 act quant)
    // - Exports rinv[M, 4] to static .bss g_hc_rinv for zero-recompute consumption by q4_hc_mxfp8_up_mix!
    if (g_kern.hc_mxfp8_down_act && w->down.k == 8192u) {
        uint64_t t0 = prof_begin(stream);
        const uint32_t gated_flag = hc_native_enabled() ? (1u << 16) : 0u;
        const uint32_t slab = (m <= 8192u) ? m : 8192u;
        const uint32_t hflags = ((m > 256u) ? (flags & ~1u) : flags) | gated_flag;
        for (uint32_t r0 = 0; r0 < m; r0 += slab) {
            uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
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
            d.h_out = NULL; // Use static .bss g_hc_rinv[8192 * 4]
            d.split_part = (void *)(uintptr_t)split_part;
            d.counters = (void *)(uintptr_t)counters;
            d.m = (int32_t)rm;
            d.k = (int32_t)w->down.k;
            d.low = (int32_t)w->hc_lowrank;
            d.n_down = (int32_t)w->down.n;
            d.n_up = (int32_t)w->up.n;
            d.norm_dtype = 2; // Q4_DTYPE_F32
            d.eps = w->eps;
            d.flags = hflags;
            int32_t rc = g_kern.hc_mxfp8_down_act(&d, (void *)(uintptr_t)stream);
            if (rc != 0) return rc;
        }
        prof_end(PROF_HC_DOWN, t0, stream, m);
        return 0;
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

int32_t q4_cuda_g_hc_apply_inject(uint64_t stream, uint64_t h_inout, uint64_t y_in, uint64_t inj_raw, uint32_t m, uint32_t d);

static inline uint32_t hc_up_mix_max_m(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_HC_UP_MIX_MAX_M");
        if (e && e[0]) {
            long long v = atoll(e);
            cached = (v >= 0 && v <= 256) ? (int32_t)v : 96;
        } else {
            cached = 96;
        }
    }
    return (uint32_t)cached;
}

static inline uint32_t moe_prefill_slab(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_MOE_SLAB");
        if (e && e[0]) {
            long long v = atoll(e);
            if (v == 0) {
                cached = 4096;
            } else {
                cached = (v >= 512 && v <= 8192) ? (int32_t)v : 4096;
            }
        } else {
            cached = 4096;
        }
    }
    return (uint32_t)cached;
}

static inline uint32_t moe_prefill_down_slab(void) {
    static int32_t cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_MOE_DOWN_SLAB");
        if (e && e[0]) {
            long long v = atoll(e);
            if (v == 0) {
                cached = 0;
            } else {
                cached = (v >= 512 && v <= 8192) ? (int32_t)v : 0;
            }
        } else {
            cached = 0;
        }
    }
    return (uint32_t)cached;
}

int32_t q4_cuda_k_hc_inject_down_act(uint64_t stream, uint64_t h_inout, uint64_t y_prev, uint64_t inj_prev, const q4_hc_weights_t *w, uint64_t act_out, uint64_t inj_out, uint64_t split_part, uint64_t counters, uint32_t m, uint32_t flags) {
    g_last_hc_rinv_ptr = 0;
    g_last_hc_normed_h_ptr = 0;
    g_det_prefill_mode = (flags & (1u << 18)) ? 1 : 0;
    if (m > 256u && !(flags & (1u << 18)) && !g_in_graph_capture && hc_mxfp8_prefill_enabled() &&
        w->down.k == 8192u && w->hc_lowrank == 256u && g_glue.hc_inject_down_mxfp8_prefill) {
        const uint64_t rinv_bytes = ((uint64_t)m * 4u * 4u + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(rinv_bytes);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            g_last_hc_h_ptr = h_inout;
            g_last_hc_rinv_ptr = ws;
            g_last_hc_m = m;
            int32_t rc = g_glue.hc_inject_down_mxfp8_prefill(
                (void *)(uintptr_t)h_inout,
                (const void *)(uintptr_t)y_prev,
                (const void *)(uintptr_t)inj_prev,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->down.codes,
                (const void *)(uintptr_t)w->down.scales,
                (void *)(uintptr_t)act_out,
                w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
                (void *)(uintptr_t)ws,
                (int32_t)m, (int32_t)w->down.n, w->eps, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_DOWN, t0, stream, m);
            return rc;
        }
    }
    // Fused 0-ULP bit-exact inject + rinv + HC Down+Act for small-M glue path (CUDA-Graph safe).
    if (m <= hc_glue_max_m() && g_glue.hc_inject_down_act && split_part != 0) {
        uint64_t t0 = prof_begin(stream);
        g_last_hc_h_ptr = h_inout;
        g_last_hc_rinv_ptr = split_part;
        g_last_hc_m = m;
        int32_t rc = g_glue.hc_inject_down_act(
            (void *)(uintptr_t)h_inout,
            (const void *)(uintptr_t)y_prev,
            (const void *)(uintptr_t)inj_prev,
            (const void *)(uintptr_t)w->hc_norm,
            (const void *)(uintptr_t)w->down.codes,
            (const void *)(uintptr_t)w->down.scales,
            (void *)(uintptr_t)act_out,
            w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
            (void *)(uintptr_t)split_part,
            (int32_t)m, (int32_t)w->down.k, (int32_t)w->hc_lowrank, (int32_t)w->down.n,
            w->eps, flags, (void *)(uintptr_t)stream
        );
        prof_end(PROF_HC_DOWN, t0, stream, m);
        return rc;
    }
    // Fused 0-ULP bit-exact inject + single-pass RMSNorm + weight-reuse HC Down+Act for M = 2..64.
    // M=2..16 uses caller split_part (CUDA-Graph safe); M=17..64 uses prefill_ws (streams W_down ONCE!).
    if (m >= 2u && m <= hc_m16_max_m() && (m <= 16u || !g_in_graph_capture) &&
        hc_m16_fused_enabled() && g_glue.hc_inject_down_act_m16 &&
        w->down.k == 8192u && w->hc_lowrank == 256u && split_part != 0 && counters != 0) {
        uint64_t rinv_off = (m <= 16u) ? 262144ull : (((uint64_t)m * 8192ull * 2ull + 255ull) & ~255ull);
        uint64_t sp_ptr = split_part;
        if (m > 16u) {
            uint64_t split_off = rinv_off + (((uint64_t)m * 16ull + 255ull) & ~255ull);
            uint64_t need = split_off + 8ull * (uint64_t)m * (uint64_t)w->down.n * 4ull + 256ull;
            sp_ptr = ensure_prefill_ws(need);
        }
        if (sp_ptr != 0) {
            uint64_t t0 = prof_begin(stream);
            g_last_hc_h_ptr = h_inout;
            g_last_hc_rinv_ptr = sp_ptr + rinv_off;
            g_last_hc_m = m;
            int32_t rc = g_glue.hc_inject_down_act_m16(
                (void *)(uintptr_t)h_inout,
                (const void *)(uintptr_t)y_prev,
                (const void *)(uintptr_t)inj_prev,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->down.codes,
                (const void *)(uintptr_t)w->down.scales,
                (void *)(uintptr_t)act_out,
                w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
                (void *)(uintptr_t)sp_ptr,
                (void *)(uintptr_t)counters,
                (int32_t)m, (int32_t)w->down.n, (int32_t)w->down.k, (int32_t)w->hc_lowrank,
                w->eps, flags, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_DOWN, t0, stream, m);
            return rc;
        }
    }
    // Fused 0-ULP bit-exact inject + rinv_det + BM=64/BN=64/SK=8 HC Down+Act for batched verify (M = 32..256).
    if (m >= hc_tc_min_m() && (m <= 256u || (flags & (1u << 18))) && !g_in_graph_capture && hc_up_tc_enabled() &&
        w->down.k == 8192u && w->hc_lowrank == 256u && g_glue.hc_inject_down_act_prefill_tc &&
        g_glue.hc_gated_up_prefill_tc) {
        const uint64_t rinv_bytes = ((uint64_t)m * 4u * 4u + 255u) & ~255ull;
        const uint64_t sp_bytes = (uint64_t)m * 8u * (uint64_t)w->down.n * 4u + 256u;
        uint64_t ws = ensure_prefill_ws(rinv_bytes + sp_bytes);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            g_last_hc_h_ptr = h_inout;
            g_last_hc_rinv_ptr = ws;
            g_last_hc_m = m;
            int32_t rc = g_glue.hc_inject_down_act_prefill_tc(
                (void *)(uintptr_t)h_inout,
                (const void *)(uintptr_t)y_prev,
                (const void *)(uintptr_t)inj_prev,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->down.codes,
                (const void *)(uintptr_t)w->down.scales,
                (void *)(uintptr_t)act_out,
                w->has_inject ? (void *)(uintptr_t)inj_out : NULL,
                (void *)(uintptr_t)ws,
                (int32_t)m, (int32_t)w->down.n, (int32_t)w->down.k, (int32_t)w->hc_lowrank,
                w->eps, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_DOWN, t0, stream, m);
            return rc;
        }
    }
    int32_t rc = q4_cuda_g_hc_apply_inject(stream, h_inout, y_prev, inj_prev, m, w->down.k / w->hc_count);
    if (rc != 0) return rc;
    return q4_cuda_k_hc_down_act(stream, h_inout, w, act_out, inj_out, split_part, counters, m, flags);
}

int32_t q4_cuda_k_hc_up_mix(uint64_t stream, uint64_t h_in, const q4_hc_weights_t *w, uint64_t act_in, uint64_t inj_in, uint64_t x_out, uint64_t h_out, uint32_t m, uint32_t flags) {
    // 00. Wave-9 native sm_121a MXFP8 TC prefill HC Up (M > 256, non-det, opt-in via Q4_HC_UP_MXFP8=1)
    if (m > 256u && !(flags & (1u << 18)) && !g_in_graph_capture && hc_mxfp8_prefill_enabled() && hc_up_mxfp8_enabled() &&
        g_glue.hc_up_mxfp8_prefill && w->hc_lowrank == 256u && w->down.k == 8192u &&
        g_last_hc_rinv_ptr != 0 && g_last_hc_h_ptr == h_in && g_last_hc_m == m) {
        uint64_t t0 = prof_begin(stream);
        uint32_t d_stream = w->down.k / w->hc_count;
        uint64_t rinv_ptr = g_last_hc_rinv_ptr;
        g_last_hc_normed_h_ptr = 0;
        g_last_hc_rinv_ptr = 0;
        int32_t rc = g_glue.hc_up_mxfp8_prefill(
            (const void *)(uintptr_t)h_in,
            (const void *)(uintptr_t)rinv_ptr,
            (const void *)(uintptr_t)w->hc_norm,
            (const void *)(uintptr_t)w->up.codes,
            (const void *)(uintptr_t)w->up.scales,
            (const void *)(uintptr_t)act_in,
            (void *)(uintptr_t)x_out,
            (int32_t)m, (int32_t)d_stream, (void *)(uintptr_t)stream
        );
        prof_end(PROF_HC_UP, t0, stream, m);
        return rc;
    }

    // 00b. Wave-3 exact FP16-TC 64x128 GatedRes HC Up (M > 256, non-det, default Q4_HC_UP_MXFP8=0):
    //      Reuses cached rinv written by fused hc_inject_down_fp16_prefill (zero extra H RMSNorm,
    //      zero E4M3 act quant -> passes 16,384-row prefill KL <= 0.021930 at 253 ms/32K!).
    if (m > 256u && !(flags & (1u << 18)) && !g_in_graph_capture && hc_native_enabled() &&
        g_kern.hc_mxfp8_up_mix && w->hc_lowrank == 256u && w->down.k == 8192u &&
        g_last_hc_rinv_ptr != 0 && g_last_hc_h_ptr == h_in && g_last_hc_m == m) {
        uint64_t t0 = prof_begin(stream);
        uint64_t rinv_ptr = g_last_hc_rinv_ptr;
        g_last_hc_normed_h_ptr = 0;
        g_last_hc_rinv_ptr = 0;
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
        d.h_out = (void *)(uintptr_t)rinv_ptr;
        d.m = (int32_t)m;
        d.k = (int32_t)w->down.k;
        d.low = (int32_t)w->hc_lowrank;
        d.n_down = (int32_t)w->down.n;
        d.n_up = (int32_t)w->up.n;
        d.norm_dtype = 2; // Q4_DTYPE_F32
        d.eps = w->eps;
        d.flags = (flags & ~1u) | (1u << 16);
        int32_t rc = g_kern.hc_mxfp8_up_mix(&d, (void *)(uintptr_t)stream);
        prof_end(PROF_HC_UP, t0, stream, m);
        return rc;
    }

    // 0a. Exact 0-ULP FP16-TC HC Up (k_hc_gated_up_tc_det, 1.0x W_up read per 64 rows):
    //     Handles batched verify M = 32..256 (matching fused hc_inject_down_act_prefill_tc) and
    //     deterministic distinct-batch prefill (FLAG_DET_PREFILL), reusing cached rinv!
    if (m >= hc_tc_min_m() && (m > hc_up_mix_max_m() || (flags & (1u << 18)) || !hc_up_mxfp8_enabled()) &&
        (m <= 256u || (flags & (1u << 18)) || !hc_up_mxfp8_enabled()) && !g_in_graph_capture &&
        hc_up_tc_enabled() && g_glue.hc_gated_up_prefill_tc &&
        w->hc_lowrank == 256u && w->down.k == 8192u && g_last_hc_rinv_ptr != 0 && g_last_hc_h_ptr == h_in && g_last_hc_m == m) {
        uint64_t t0 = prof_begin(stream);
        uint32_t d_stream = w->down.k / w->hc_count;
        uint64_t rinv_ptr = g_last_hc_rinv_ptr;
        g_last_hc_normed_h_ptr = 0;
        g_last_hc_rinv_ptr = 0;
        int32_t rc = g_glue.hc_gated_up_prefill_tc(
            (const void *)(uintptr_t)h_in,
            (const void *)(uintptr_t)w->hc_norm,
            (const void *)(uintptr_t)w->up.codes,
            (const void *)(uintptr_t)w->up.scales,
            (const void *)(uintptr_t)act_in,
            (void *)(uintptr_t)rinv_ptr,
            (void *)(uintptr_t)x_out,
            (int32_t)m, (int32_t)d_stream, (int32_t)w->hc_lowrank,
            -1.0f, (void *)(uintptr_t)stream
        );
        prof_end(PROF_HC_UP, t0, stream, m);
        return rc;
    }

    // 0. Lane 2 Phase 9 Native Qwen4 GatedResidual HC Up+Mix (Q4_FLAG_HC_GATED_RESIDUAL = 1u << 16):
    //    Consumes either external rinv_ptr (written by fused M=1..16 hc_inject_down_act_m16 or M=32..96 prefill_tc)
    //    or static .bss g_hc_rinv written by q4_hc_mxfp8_down_act (zero extra H RMSNorm pass!).
    if (hc_native_enabled() && g_kern.hc_mxfp8_up_mix && m <= 8192u &&
        w->down.k == 8192u && w->hc_lowrank == 256u &&
        (g_last_hc_rinv_ptr == 0 || (m <= 256u && g_last_hc_h_ptr == h_in && g_last_hc_m == m))) {
        uint64_t t0 = prof_begin(stream);
        uint64_t rinv_ptr = (g_last_hc_rinv_ptr != 0 && g_last_hc_h_ptr == h_in && g_last_hc_m == m) ? g_last_hc_rinv_ptr : 0ull;
        g_last_hc_normed_h_ptr = 0;
        g_last_hc_rinv_ptr = 0;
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
        d.h_out = (void *)(uintptr_t)rinv_ptr; // External rinv (M<=16 fused) or NULL (static .bss g_hc_rinv)
        d.m = (int32_t)m;
        d.k = (int32_t)w->down.k;
        d.low = (int32_t)w->hc_lowrank;
        d.n_down = (int32_t)w->down.n;
        d.n_up = (int32_t)w->up.n;
        d.norm_dtype = 2; // Q4_DTYPE_F32
        d.eps = w->eps;
        d.flags = ((m > 256u) ? (flags & ~1u) : flags) | (1u << 16);
        int32_t rc = g_kern.hc_mxfp8_up_mix(&d, (void *)(uintptr_t)stream);
        prof_end(PROF_HC_UP, t0, stream, m);
        return rc;
    }

    // 0b. Fallback Zero-materialization Fused Tensor Core HC Up for M > 256 (when Q4_HC_NATIVE=0)
    if (m > 256u && hc_up_tc_enabled() && g_glue.hc_gated_up_prefill_tc &&
        w->hc_lowrank == 256u && ((w->down.k / w->hc_count) & 63u) == 0u) {
        const uint64_t rinv_sz = ((uint64_t)m * 4u * 4u + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(rinv_sz);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            uint32_t d_stream = w->down.k / w->hc_count;
            g_last_hc_normed_h_ptr = 0;
            g_last_hc_rinv_ptr = 0;
            int32_t rc = g_glue.hc_gated_up_prefill_tc(
                (const void *)(uintptr_t)h_in,
                (const void *)(uintptr_t)w->hc_norm,
                (const void *)(uintptr_t)w->up.codes,
                (const void *)(uintptr_t)w->up.scales,
                (const void *)(uintptr_t)act_in,
                (void *)(uintptr_t)ws,
                (void *)(uintptr_t)x_out,
                (int32_t)m, (int32_t)d_stream, (int32_t)w->hc_lowrank,
                w->eps, (void *)(uintptr_t)stream
            );
            prof_end(PROF_HC_UP, t0, stream, m);
            return rc;
        }
    }

    // 1. Fast Tensor Core MXFP8 prefill HC Up for M > 256 (fallback if fused TC disabled)
    if (m > 256u && g_glue.hc_norm_4stream && g_glue.hc_gated_up_reduce &&
        g_kern.mxfp8_quantize && g_kern.mxfp8_gemm_prefill && (w->up.n & 63u) == 0u && (w->hc_lowrank & 127u) == 0u) {
        const uint32_t slab = 2816u;
        const uint64_t rinv_sz  = ((uint64_t)slab * 4u * 4u + 255u) & ~255ull;
        const uint64_t hnorm_sz = ((uint64_t)slab * w->down.k * 2u + 255u) & ~255ull;
        const uint64_t afp8_sz  = ((uint64_t)slab * w->hc_lowrank + 255u) & ~255ull;
        const uint64_t asc_sz   = ((uint64_t)slab * (w->hc_lowrank / 32u) + 255u) & ~255ull;
        const uint64_t gate_sz  = ((uint64_t)slab * w->up.n * 2u + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(rinv_sz + hnorm_sz + afp8_sz + asc_sz + gate_sz);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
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
                qd.flags = flags & ~1u;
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
                gd.flags = flags & ~1u;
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
            prof_end(PROF_HC_UP, t0, stream, m);
            return 0;
        }
    }
    g_last_hc_normed_h_ptr = 0;

    // 2. Exact Qwen4 GatedResidual up-mix from companion libq4_glue.so (`h_out` carries rinv scratch ptr).
    if (g_glue.hc_gated_up_mix && h_out != 0) {
        (void)inj_in;
        uint32_t d_stream = w->down.k / w->hc_count;
        uint64_t rinv_ptr = h_out;
        uint32_t uflags = (m > 128u) ? (flags & ~1u) : flags;
        if (g_last_hc_rinv_ptr != 0 && g_last_hc_h_ptr == h_in && g_last_hc_m == m) {
            rinv_ptr = g_last_hc_rinv_ptr;
            uflags |= 0x80000000u;
        }
        g_last_hc_rinv_ptr = 0;
        uint64_t t0 = prof_begin(stream);
        int32_t rc = g_glue.hc_gated_up_mix(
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
        prof_end(PROF_HC_UP, t0, stream, m);
        return rc;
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
    d.flags = (m > 128u) ? (flags & ~1u) : flags;
    return g_kern.hc_mxfp8_up_mix(&d, (void *)(uintptr_t)stream);
}

int32_t q4_cuda_k_exl3_dense_decode_typed(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_out, uint64_t split_z, uint64_t counters, uint32_t m, int32_t y_dtype, uint32_t flags) {
    // Hybrid 0-ULP batch-invariant EXL3 FP16 TC dispatch:
    //   M = 1..64             : Lane A Wave 6 zero-split_z in-CTA native EXL3 decode
    //   M > 64,   N >= 2048   : single-pass BM=32/64 BN=128 (or native when Q4_EXL3_GLUE_MAX_M=0)
    if (y_dtype == 1 && !g_in_graph_capture &&
        split_z != 0 && counters != 0 &&
        (w->bpw == 4u || w->bpw == 6u) && (w->n & 127u) == 0u && (w->k & 127u) == 0u &&
        g_glue.exl3_dense_tc_det &&
        (m > 64u && w->n >= 2048u)) {
        uint64_t xh_bytes = ((uint64_t)m * (uint64_t)w->k * 2u + 255u) & ~255ull;
        uint64_t ws_xh = ensure_prefill_ws(xh_bytes);
        if (ws_xh != 0) {
            uint64_t t0 = prof_begin(stream);
            int32_t rc = g_glue.exl3_dense_tc_det(
                (const void *)(uintptr_t)x_bf16,
                (const void *)(uintptr_t)w->trellis,
                (const void *)(uintptr_t)w->suh,
                (const void *)(uintptr_t)w->svh,
                (void *)(uintptr_t)y_out,
                (void *)(uintptr_t)ws_xh,
                (int32_t)m, (int32_t)w->n, (int32_t)w->k, (int32_t)(w->bpw * 2u),
                (void *)(uintptr_t)stream
            );
            prof_end(PROF_EXL3_DENSE, t0, stream, m);
            return rc;
        }
    }
    if (!g_kern.exl3_dense_decode) return -6;
    // Lane 2 Phase 9 natively supports 0-ULP batch-invariant choose_gb10_sk & g_dense_xh through M = 256.
    const uint32_t slab = 256u;
    const uint32_t dflags = (m > slab) ? (flags & ~1u) : flags;
    const int32_t inv_sk = (split_z && counters) ? 0 : 1;
    uint64_t y_elem = (y_dtype == 2) ? 4u : 2u;
    uint64_t t0 = prof_begin(stream);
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
        d.sk = inv_sk;
        d.flags = dflags | 4u; // Q4_FLAG_FUSED_ROT_IN
        int32_t rc = g_kern.exl3_dense_decode(&d, (void *)(uintptr_t)stream);
        if (rc != 0) return rc;
    }
    prof_end(PROF_EXL3_DENSE, t0, stream, m);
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

static inline int qsa_sparse_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_QSA_SPARSE");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

int32_t q4_cuda_g_qsa_prep_pool(uint64_t stream, uint64_t idx_qk_bf16, uint64_t q_nw_bf16, uint64_t k_nw_bf16, uint64_t q_idx_out_bf16, uint64_t k_pool_out_bf16, uint32_t t, uint32_t start_pos, uint32_t rope_dim, float rope_theta, float eps) {
    if (!qsa_sparse_enabled()) return 0;
    if (!g_glue.qsa_prep_pool) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.qsa_prep_pool(
        (const void *)(uintptr_t)idx_qk_bf16,
        (const void *)(uintptr_t)q_nw_bf16,
        (const void *)(uintptr_t)k_nw_bf16,
        (void *)(uintptr_t)q_idx_out_bf16,
        (void *)(uintptr_t)k_pool_out_bf16,
        (int32_t)t, (int32_t)start_pos, (int32_t)rope_dim,
        rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_QSA, t0, stream, t);
    return rc;
}

int32_t q4_cuda_g_qsa_score_blockmask(uint64_t stream, uint64_t q_idx_bf16, uint64_t k_pool_bf16, uint64_t block_mask_u32, uint32_t t, uint32_t s, uint32_t q_offset, uint32_t budget_blocks) {
    if (!qsa_sparse_enabled()) return 0;
    if (!g_glue.qsa_score_blockmask) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.qsa_score_blockmask(
        (const void *)(uintptr_t)q_idx_bf16,
        (const void *)(uintptr_t)k_pool_bf16,
        (void *)(uintptr_t)block_mask_u32,
        (int32_t)t, (int32_t)s, (int32_t)q_offset,
        (int32_t)budget_blocks, (void *)(uintptr_t)stream
    );
    prof_end(PROF_QSA, t0, stream, t);
    return rc;
}

int32_t q4_cuda_k_attn_prefill_union4(uint64_t stream, uint64_t q, uint64_t q_gate, uint64_t k, uint64_t v, uint64_t block_mask, uint64_t y_out, uint32_t t, uint32_t s, uint32_t q_offset, uint32_t nq, uint32_t nkv, uint32_t hd, float scale, uint32_t flags) {
    if (!g_kern.attn_prefill_union4) return -6;
    k_attn_union4_desc_t d;
    memset(&d, 0, sizeof(d));
    d.q = (const void *)(uintptr_t)q;
    d.q_gate = (const void *)(uintptr_t)q_gate;
    d.k = (const void *)(uintptr_t)k;
    d.v = (const void *)(uintptr_t)v;
    d.block_mask = qsa_sparse_enabled() ? (const void *)(uintptr_t)block_mask : NULL;
    d.y = (void *)(uintptr_t)y_out;
    d.t = (int32_t)t;
    d.s = (int32_t)s;
    d.q_offset = (int32_t)q_offset;
    d.nq = (int32_t)nq;
    d.nkv = (int32_t)nkv;
    d.hd = (int32_t)hd;
    d.scale = scale;
    d.flags = flags;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_kern.attn_prefill_union4(&d, (void *)(uintptr_t)stream);
    prof_end(PROF_ATTN_PREFILL, t0, stream, t);
    return rc;
}

int32_t q4_cuda_k_exl3_prefill_linear(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t mxfp8_ws, uint64_t mxfp8_ws_bytes, uint64_t split_z, uint64_t counters, uint32_t m, uint32_t flags);

// Full MoE (routed top-8 + sigmoid-gated shared expert):
// - Prefill (M > 128): Lane 2 Phase 7 native sm_121a MXFP8 TC grouped MoE (1-pass, zero host syncs!)
// - Decode/Verify (M = 1..128): 1-pass grouped EXL3 decode (0-ULP deterministic for M <= 32, atomic F32 for M = 33..128)
int32_t q4_cuda_k_moe_decode(uint64_t stream, const q4_moe_weights_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t scratch, uint64_t scratch_bytes, uint32_t m, uint32_t flags) {
    if (!g_kern.moe_route_topk || !g_kern.moe_exl3_gate_up_swiglu || !g_kern.moe_exl3_down) return -6;

    // 1. Native sm_121a MXFP8 TC Grouped MoE Prefill for M > 256 (keeps M=1..256 decode 0-ULP exact!)
    if (m > 256u && !(flags & (1u << 18)) && g_glue.swiglu_mul && g_glue.f16_matvec_bf16 && g_glue.shared_expert_accum_f32 &&
        w->num_experts <= 256u && w->top_k <= 8u) {
        const uint32_t slab = moe_prefill_slab();
        const uint64_t k = w->hidden_size;
        const uint64_t inter = w->inter_size;
        const uint64_t topk = w->top_k;
        const uint64_t rlog_sz = ((uint64_t)slab * w->num_experts * 4u + 255u) & ~255ull;
        const uint64_t ids_sz  = ((uint64_t)slab * topk * 4u + 255u) & ~255ull;
        const uint64_t wts_sz  = ((uint64_t)slab * topk * 4u + 255u) & ~255ull;
        const uint64_t xd_sz   = ((uint64_t)slab * topk * inter * 2u + 255u) & ~255ull;
        const uint64_t myf_sz  = ((uint64_t)slab * k * 4u + 255u) & ~255ull;
        const uint64_t shg_sz  = ((uint64_t)slab * w->shared_gate.n * 2u + 255u) & ~255ull;
        const uint64_t shu_sz  = ((uint64_t)slab * w->shared_up.n * 2u + 255u) & ~255ull;
        const uint64_t sho_sz  = ((uint64_t)slab * k * 2u + 255u) & ~255ull;
        const uint64_t sgw_sz  = ((uint64_t)slab * 2u + 255u) & ~255ull;
        const uint64_t mx_sz   = 16ull * 1024ull * 1024ull;
        const uint64_t need = rlog_sz + ids_sz + wts_sz + xd_sz + myf_sz + shg_sz + shu_sz + sho_sz + sgw_sz + mx_sz;
        uint64_t ws = ensure_prefill_ws(need);
        if (ws != 0) {
            uint64_t off = ws;
            uint64_t r_logits    = off; off += rlog_sz;
            uint64_t expert_ids  = off; off += ids_sz;
            uint64_t expert_wts  = off; off += wts_sz;
            uint64_t xd          = off; off += xd_sz;
            uint64_t moe_y_f32   = off; off += myf_sz;
            uint64_t sh_g        = off; off += shg_sz;
            uint64_t sh_u        = off; off += shu_sz;
            uint64_t sh_out      = off; off += sho_sz;
            uint64_t sh_gate_raw = off; off += sgw_sz;
            uint64_t mx_ws       = off;
            const uint32_t moe_flags = flags & ~1u;

            for (uint32_t r0 = 0; r0 < m; r0 += slab) {
                uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
                uint64_t x_sl = x_bf16 + (uint64_t)r0 * k * 2u;
                uint64_t y_sl = y_bf16 + (uint64_t)r0 * k * 2u;

                k_moe_route_desc_t r;
                memset(&r, 0, sizeof(r));
                r.x = (const void *)(uintptr_t)x_sl;
                r.gate_w = (const void *)(uintptr_t)w->router_w;
                r.logits = (void *)(uintptr_t)r_logits;
                r.expert_ids = (void *)(uintptr_t)expert_ids;
                r.expert_wts = (void *)(uintptr_t)expert_wts;
                r.m = (int32_t)rm;
                r.k = (int32_t)k;
                r.num_experts = (int32_t)w->num_experts;
                r.topk = (int32_t)topk;
                r.norm_topk = 1;
                r.flags = moe_flags;
                uint64_t tr0 = prof_begin(stream);
                int32_t rc = g_kern.moe_route_topk(&r, (void *)(uintptr_t)stream);
                prof_end(PROF_MOE_ROUTE, tr0, stream, m);
                if (rc != 0) return rc;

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
                md.y = (void *)(uintptr_t)moe_y_f32;
                md.scratch = NULL;
                md.counters = NULL;
                md.m = (int32_t)rm;
                md.k = (int32_t)k;
                md.inter = (int32_t)inter;
                md.num_experts = (int32_t)w->num_experts;
                md.topk = (int32_t)topk;
                md.k2 = (int32_t)(w->expert_bpw * 2u);
                md.sk = 0;
                md.y_dtype = 2; // F32
                md.flags = moe_flags;

                uint64_t tgu0 = prof_begin(stream);
                rc = g_kern.moe_exl3_gate_up_swiglu(&md, (void *)(uintptr_t)stream);
                prof_end(PROF_MOE_GU, tgu0, stream, m);
                if (rc != 0) return rc;
                const uint32_t down_slab = moe_prefill_down_slab();
                uint64_t tdn0 = prof_begin(stream);
                if (down_slab > 0u && rm > down_slab) {
                    for (uint32_t d0 = 0; d0 < rm; d0 += down_slab) {
                        uint32_t dm = (rm - d0 < down_slab) ? (rm - d0) : down_slab;
                        k_moe_exl3_decode_desc_t mdd = md;
                        mdd.xd = (const void *)(uintptr_t)(xd + (uint64_t)d0 * topk * inter * 2u);
                        mdd.expert_ids = (const void *)(uintptr_t)(expert_ids + (uint64_t)d0 * topk * 4u);
                        mdd.expert_wts = (const void *)(uintptr_t)(expert_wts + (uint64_t)d0 * topk * 4u);
                        mdd.y = (void *)(uintptr_t)(moe_y_f32 + (uint64_t)d0 * k * 4u);
                        mdd.m = (int32_t)dm;
                        rc = g_kern.moe_exl3_down(&mdd, (void *)(uintptr_t)stream);
                        if (rc != 0) break;
                    }
                } else {
                    rc = g_kern.moe_exl3_down(&md, (void *)(uintptr_t)stream);
                }
                prof_end(PROF_MOE_DOWN, tdn0, stream, m);
                if (rc != 0) return rc;

                int has_sh = (w->shared_gate_w != 0 && w->shared_gate.trellis != 0);
                if (has_sh) {
                    uint64_t tsh0 = prof_begin(stream);
                    rc = g_glue.f16_matvec_bf16((const void *)(uintptr_t)x_sl, (const void *)(uintptr_t)w->shared_gate_w,
                                                (void *)(uintptr_t)sh_gate_raw, (int32_t)rm, 1, (int32_t)k, (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                    rc = q4_cuda_k_exl3_prefill_linear(stream, &w->shared_gate, x_sl, sh_g, mx_ws, mx_sz, 0, 0, rm, moe_flags);
                    if (rc != 0) return rc;
                    rc = q4_cuda_k_exl3_prefill_linear(stream, &w->shared_up, x_sl, sh_u, mx_ws, mx_sz, 0, 0, rm, moe_flags);
                    if (rc != 0) return rc;
                    rc = g_glue.swiglu_mul((const void *)(uintptr_t)sh_g, (const void *)(uintptr_t)sh_u, (void *)(uintptr_t)sh_g,
                                           (int32_t)(rm * w->shared_gate.n), (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                    rc = q4_cuda_k_exl3_prefill_linear(stream, &w->shared_down, sh_g, sh_out, mx_ws, mx_sz, 0, 0, rm, moe_flags);
                    if (rc != 0) return rc;
                    rc = g_glue.shared_expert_accum_f32((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)moe_y_f32,
                                                        (const void *)(uintptr_t)sh_out, (const void *)(uintptr_t)sh_gate_raw,
                                                        (int32_t)rm, (int32_t)k, (void *)(uintptr_t)stream);
                    prof_end(PROF_MOE_SH, tsh0, stream, m);
                    if (rc != 0) return rc;
                } else {
                    rc = g_glue.shared_expert_accum_f32((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)moe_y_f32,
                                                        NULL, NULL, (int32_t)rm, (int32_t)k, (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                }
            }
            return 0;
        }
    }

    // 2. Single-pass grouped EXL3 MoE for all M = 1..256:
    //    Lane 2 Phase 9 natively runs CUDA-Graph-safe deterministic FP32 reduction & PDL-safe router through M = 256 (Q4_MOE_DET_MAX_M=256).
    const uint32_t slab = 256u;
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

        const uint32_t moe_flags = (m > slab) ? (flags & ~1u) : flags;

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
        uint64_t tr0 = prof_begin(stream);
        int32_t rc = g_kern.moe_route_topk(&r, (void *)(uintptr_t)stream);
        prof_end(PROF_MOE_ROUTE, tr0, stream, m);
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

        uint64_t tgu0 = prof_begin(stream);
        rc = g_kern.moe_exl3_gate_up_swiglu(&md, (void *)(uintptr_t)stream);
        prof_end(PROF_MOE_GU, tgu0, stream, m);
        if (rc != 0) return rc;
        uint64_t tdn0 = prof_begin(stream);
        rc = g_kern.moe_exl3_down(&md, (void *)(uintptr_t)stream);
        prof_end(PROF_MOE_DOWN, tdn0, stream, m);
        if (rc != 0) return rc;

        // Shared expert: y = bf16(moe_y_f32 + sigmoid(x @ shared_gate_w^T) * down(silu(gate(x)) * up(x)))
        if (g_glue.f16_matvec_bf16 && g_glue.swiglu_mul && (g_glue.shared_expert_accum_f32 || g_glue.shared_expert_accum) && w->shared_gate_w != 0 && w->shared_gate.trellis != 0) {
            uint64_t tsh0 = prof_begin(stream);
            const uint64_t rem_bytes = (moe_counters > rem_scratch) ? (moe_counters - rem_scratch) : 0ull;
            const uint32_t sh_slab = (rm < 64u) ? rm : 64u;
            const uint64_t fused_need =
                2ull * (((uint64_t)sh_slab * w->hidden_size * 2u + 255u) & ~255ull) +
                ((2ull * (uint64_t)sh_slab * w->shared_gate.n * 4u + 255u) & ~255ull) +
                (((uint64_t)sh_slab * w->shared_gate.n * 2u + 255u) & ~255ull) +
                (((uint64_t)sh_slab * w->hidden_size * 4u + 255u) & ~255ull);
            if (use_f32_moe_y && g_glue.exl3_shared_expert_fused_f32 &&
                rm <= 256u && (w->shared_gate.bpw == 4u || w->shared_gate.bpw == 6u) &&
                w->shared_up.bpw == w->shared_gate.bpw && w->shared_down.bpw == w->shared_gate.bpw &&
                w->shared_gate.n == w->shared_up.n && w->shared_down.k == w->shared_gate.n &&
                w->shared_down.n == w->hidden_size &&
                (w->hidden_size & 127u) == 0u && (w->shared_gate.n & 127u) == 0u &&
                fused_need <= rem_bytes) {
                for (uint32_t sh_r0 = 0u; sh_r0 < rm; sh_r0 += 64u) {
                    const uint32_t sh_m = (rm - sh_r0 < 64u) ? (rm - sh_r0) : 64u;
                    const uint64_t sh_x = x_sl + (uint64_t)sh_r0 * w->hidden_size * 2u;
                    const uint64_t sh_moe = moe_y_f32 + (uint64_t)sh_r0 * w->hidden_size * 4u;
                    const uint64_t sh_y = y_sl + (uint64_t)sh_r0 * w->hidden_size * 2u;
                    const uint32_t sh_flags = (rm > 64u) ? (moe_flags & ~2u) : moe_flags;
                    rc = g_glue.exl3_shared_expert_fused_f32(
                        (const void *)(uintptr_t)sh_x, (const void *)(uintptr_t)sh_moe,
                        (void *)(uintptr_t)sh_y, (const void *)(uintptr_t)w->shared_gate_w,
                        (const void *)(uintptr_t)w->shared_gate.trellis, (const void *)(uintptr_t)w->shared_gate.suh, (const void *)(uintptr_t)w->shared_gate.svh,
                        (const void *)(uintptr_t)w->shared_up.trellis, (const void *)(uintptr_t)w->shared_up.suh, (const void *)(uintptr_t)w->shared_up.svh,
                        (const void *)(uintptr_t)w->shared_down.trellis, (const void *)(uintptr_t)w->shared_down.suh, (const void *)(uintptr_t)w->shared_down.svh,
                        (void *)(uintptr_t)rem_scratch, (int32_t)sh_m, (int32_t)w->hidden_size, (int32_t)w->shared_gate.n, (int32_t)(w->shared_gate.bpw * 2u),
                        sh_flags, (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                }
                prof_end(PROF_MOE_SH, tsh0, stream, m);
            } else {
                const int use_fused_gate_accum = (use_f32_moe_y && g_glue.shared_expert_accum_gated_f32 && (w->hidden_size & 31u) == 0u);
                if (!use_fused_gate_accum) {
                    rc = g_glue.f16_matvec_bf16((const void *)(uintptr_t)x_sl, (const void *)(uintptr_t)w->shared_gate_w,
                                                (void *)(uintptr_t)sh_gate_raw, (int32_t)rm, 1, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
                    if (rc != 0) return rc;
                }
                rc = q4_cuda_k_exl3_dense_decode_typed(stream, &w->shared_gate, x_sl, sh_g, rem_scratch, moe_counters, rm, 1, moe_flags);
                if (rc != 0) return rc;
                rc = q4_cuda_k_exl3_dense_decode_typed(stream, &w->shared_up, x_sl, sh_u, rem_scratch, moe_counters, rm, 1, moe_flags);
                if (rc != 0) return rc;
                rc = g_glue.swiglu_mul((const void *)(uintptr_t)sh_g, (const void *)(uintptr_t)sh_u, (void *)(uintptr_t)sh_g,
                                       (int32_t)(rm * w->shared_gate.n), (void *)(uintptr_t)stream);
                if (rc != 0) return rc;
                rc = q4_cuda_k_exl3_dense_decode_typed(stream, &w->shared_down, sh_g, sh_out, rem_scratch, moe_counters, rm, 1, moe_flags);
                if (rc != 0) return rc;
                if (use_fused_gate_accum) {
                    rc = g_glue.shared_expert_accum_gated_f32((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)moe_y_f32,
                                                              (const void *)(uintptr_t)sh_out, (const void *)(uintptr_t)x_sl,
                                                              (const void *)(uintptr_t)w->shared_gate_w,
                                                              (int32_t)rm, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
                } else if (use_f32_moe_y) {
                    rc = g_glue.shared_expert_accum_f32((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)moe_y_f32,
                                                        (const void *)(uintptr_t)sh_out, (const void *)(uintptr_t)sh_gate_raw,
                                                        (int32_t)rm, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
                } else {
                    rc = g_glue.shared_expert_accum((void *)(uintptr_t)y_sl, (const void *)(uintptr_t)sh_out,
                                                    (const void *)(uintptr_t)sh_gate_raw, (int32_t)rm, (int32_t)w->hidden_size, (void *)(uintptr_t)stream);
                }
                prof_end(PROF_MOE_SH, tsh0, stream, m);
                if (rc != 0) return rc;
            }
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
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.hc_apply_inject((void *)(uintptr_t)h_inout, (const void *)(uintptr_t)y_in, (const void *)(uintptr_t)inj_raw, (int32_t)m, (int32_t)d, (void *)(uintptr_t)stream);
    prof_end(PROF_HC_INJ, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_hc_stream_mean(uint64_t stream, uint64_t h_in, uint64_t tap_out, uint32_t m, uint32_t d) {
    if (!g_glue.hc_stream_mean) return -6;
    return g_glue.hc_stream_mean((const void *)(uintptr_t)h_in, (void *)(uintptr_t)tap_out, (int32_t)m, (int32_t)d, (void *)(uintptr_t)stream);
}

static int32_t run_cublaslt_bf16_gemm(uint64_t stream, uint64_t x_bf16, uint64_t w_bf16, uint64_t y_bf16, uint32_t m, uint32_t n, uint32_t k);
static uint64_t ensure_lt_scratch(uint64_t need);
static int ensure_cublaslt(void);

static inline int f16_mv_lt_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_F16_MV_LT");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached;
}

int32_t q4_cuda_g_f16_matvec_bf16(uint64_t stream, uint64_t x_bf16, uint64_t w_f16, uint64_t y_bf16, uint32_t m, uint32_t n, uint32_t k) {
    if (!g_glue.f16_matvec_bf16) return -6;
    if (m > 256u && n >= 8u && (k & 7u) == 0u && !g_in_graph_capture && !g_det_prefill_mode &&
        f16_mv_lt_enabled() && g_glue.f16_to_bf16 && ensure_cublaslt()) {
        uint64_t w_bytes = ((uint64_t)n * (uint64_t)k * 2ull + 255ull) & ~255ull;
        uint64_t w_bf16 = ensure_lt_scratch(w_bytes);
        if (w_bf16 != 0) {
            uint64_t t0 = prof_begin(stream);
            int32_t rc = g_glue.f16_to_bf16((const void *)(uintptr_t)w_f16, (void *)(uintptr_t)w_bf16,
                                            (int64_t)((uint64_t)n * (uint64_t)k), (void *)(uintptr_t)stream);
            if (rc == 0) {
                rc = run_cublaslt_bf16_gemm(stream, x_bf16, w_bf16, y_bf16, m, n, k);
            }
            prof_end(PROF_F16_MV, t0, stream, m);
            if (rc == 0) return 0;
        }
    }
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.f16_matvec_bf16((const void *)(uintptr_t)x_bf16, (const void *)(uintptr_t)w_f16, (void *)(uintptr_t)y_bf16, (int32_t)m, (int32_t)n, (int32_t)k, (void *)(uintptr_t)stream);
    prof_end(PROF_F16_MV, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_gdn_decode_sigmoid(uint64_t stream, uint64_t qkv, uint64_t z, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t norm_w, uint64_t conv_state, uint64_t ssm_state, uint64_t ssm_commit, uint64_t y_out, uint32_t m, uint32_t commit_len, float eps, uint32_t flags) {
    const uint32_t ssm_flag = ssm_bf16_flag();
    const uint32_t gflags = flags | ssm_flag;

    // 1. Lane 2 Phase 10 native Qwen4 sigmoid C=32 1-wave WY prefill with native FP16/BF16/FP32 SSM:
    //    (T=8192 fits in 98 MiB workspace -> single slab, zero SSM unpack/pack, 3.70-3.90 ms/L!)
    if (m >= 64u && !(gflags & 16u) && gdn_wy_enabled() && gdn_native_enabled() && g_kern.gdn_wy_prefill) {
        const uint32_t slab = 8192u;
        const uint32_t ws_t = (m < slab) ? m : slab;
        const uint64_t nchunks = ((uint64_t)ws_t + 31u) / 32u;
        const uint64_t wy_need = ((((uint64_t)ws_t * 16u * 128u * 2u + 255ull) & ~255ull) * 2ull)
                               + (((nchunks * 32u * 32u * 32u * 2u + 255ull) & ~255ull) * 2ull)
                               + ((((uint64_t)ws_t * 32u * 4u + 255ull) & ~255ull) * 2ull);
        uint64_t ws = ensure_prefill_ws(wy_need);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            const uint32_t wy_flags = (flags & ~1u) | (1u << 17) | ssm_flag;
            for (uint32_t r0 = 0; r0 < m; r0 += slab) {
                uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
                int32_t rc = q4_cuda_k_gdn_wy_prefill(
                    stream,
                    qkv + (uint64_t)r0 * 8192u * 2u,
                    z + (uint64_t)r0 * 4096u * 2u,
                    a_proj + (uint64_t)r0 * 32u * 2u,
                    b_proj + (uint64_t)r0 * 32u * 2u,
                    conv_w, a_log, dt_bias, norm_w, 0,
                    conv_state, ssm_state,
                    y_out + (uint64_t)r0 * 4096u * 2u,
                    0, 0, ws, rm, eps, wy_flags
                );
                if (rc != 0) { prof_end(PROF_GDN, t0, stream, m); return rc; }
            }
            prof_end(PROF_GDN, t0, stream, m);
            return 0;
        }
    }

    // 2. Fallback glue WY prefill (used only if Q4_GDN_NATIVE=0)
    if (m >= 64u && !(gflags & 16u) && gdn_wy_enabled() && g_glue.gdn_wy_prefill_sigmoid) {
        const uint32_t slab = 4096u;
        const uint32_t ws_t = (m < slab) ? m : slab;
        const uint64_t nchunks = ((uint64_t)ws_t + 63u) / 64u;
        const uint64_t need = ((uint64_t)ws_t * 16u * 128u * 2u + 255u) * 2u
                            + (nchunks * 32u * 64u * 64u * 2u + 255u) * 2u
                            + ((uint64_t)ws_t * 32u * 4u + 255u) * 2u;
        uint64_t ws = ensure_prefill_ws(need);
        if (ws != 0) {
            uint64_t t0 = prof_begin(stream);
            for (uint32_t r0 = 0; r0 < m; r0 += slab) {
                uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
                int32_t rc = g_glue.gdn_wy_prefill_sigmoid(
                    (const void *)(uintptr_t)(qkv + (uint64_t)r0 * 8192u * 2u),
                    (const void *)(uintptr_t)(z + (uint64_t)r0 * 4096u * 2u),
                    (const void *)(uintptr_t)(a_proj + (uint64_t)r0 * 32u * 2u),
                    (const void *)(uintptr_t)(b_proj + (uint64_t)r0 * 32u * 2u),
                    (const void *)(uintptr_t)conv_w,
                    (const void *)(uintptr_t)a_log,
                    (const void *)(uintptr_t)dt_bias,
                    (const void *)(uintptr_t)norm_w,
                    (void *)(uintptr_t)conv_state,
                    (void *)(uintptr_t)ssm_state,
                    (void *)(uintptr_t)(y_out + (uint64_t)r0 * 4096u * 2u),
                    (void *)(uintptr_t)ws,
                    (int32_t)rm, eps, gflags, (void *)(uintptr_t)stream
                );
                if (rc != 0) { prof_end(PROF_GDN, t0, stream, m); return rc; }
            }
            prof_end(PROF_GDN, t0, stream, m);
            return 0;
        }
    }

    // 3. Lane 2 Phase 10 native M=1..16 GDN decode & strictly non-mutating ReplaySSM (FP16/BF16/FP32 SSM):
    //    - M=1 non-replay: 96-CTA interleaved k_gdn_decode_ssm_m1 + PDL-chained k_gdn_rmsnorm_gate (2 launches/L).
    //    - Q4_FLAG_REPLAY_SSM (16u): conv_state untouched; when ssm_commit==0 (deferred replay), pass
    //      ssm_commit=ssm_state with commit_len=0 so neither ssm_commit nor ssm_state is written!
    if (m <= 16u && gdn_native_enabled() && g_kern.gdn_decode_step &&
        (!(gflags & 16u) || gdn_replay_native_enabled())) {
        uint64_t eff_commit = ssm_commit;
        uint32_t eff_clen = commit_len;
        if ((gflags & 16u) && eff_commit == 0) {
            eff_commit = ssm_state;
            eff_clen = 0u;
        }
        uint64_t t0 = prof_begin(stream);
        int32_t rc = q4_cuda_k_gdn_decode_step(
            stream, qkv, z, a_proj, b_proj, conv_w, a_log, dt_bias, norm_w,
            conv_state, ssm_state, eff_commit, y_out, m, eff_clen, eps,
            flags | (1u << 17) | ssm_flag
        );
        prof_end(PROF_GDN, t0, stream, m);
        return rc;
    }

    if (!g_glue.gdn_decode_sigmoid) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.gdn_decode_sigmoid(
        (const void *)(uintptr_t)qkv, (const void *)(uintptr_t)z,
        (const void *)(uintptr_t)a_proj, (const void *)(uintptr_t)b_proj,
        (const void *)(uintptr_t)conv_w, (const void *)(uintptr_t)a_log,
        (const void *)(uintptr_t)dt_bias, (const void *)(uintptr_t)norm_w,
        (void *)(uintptr_t)conv_state, (void *)(uintptr_t)ssm_state,
        (void *)(uintptr_t)ssm_commit, (void *)(uintptr_t)y_out,
        (int32_t)m, (int32_t)commit_len, eps, gflags, (void *)(uintptr_t)stream
    );
    prof_end(PROF_GDN, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_full_attn_qkv_prep(uint64_t stream, uint64_t q_raw, uint64_t k_in, uint64_t v_in, uint64_t q_nw, uint64_t k_nw, uint64_t positions, uint64_t page_table, uint64_t k_cache, uint64_t v_cache, uint64_t q_out, uint64_t q_gate_out, uint32_t m, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rope_dim, float rope_theta, float eps) {
    if (!g_glue.full_attn_qkv_prep) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.full_attn_qkv_prep(
        (const void *)(uintptr_t)q_raw, (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (const void *)(uintptr_t)q_nw, (const void *)(uintptr_t)k_nw,
        (const void *)(uintptr_t)positions, (const void *)(uintptr_t)page_table,
        (void *)(uintptr_t)k_cache, (void *)(uintptr_t)v_cache,
        (void *)(uintptr_t)q_out, (void *)(uintptr_t)q_gate_out,
        (int32_t)m, (int32_t)page_size, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)rope_dim, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_ATTN_PREP, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_attn_decode_gqa_dyn(uint64_t stream, uint64_t q, uint64_t q_gate, uint64_t k_cache, uint64_t v_cache, uint64_t page_table, uint64_t positions, uint64_t y_out, uint32_t m, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, float scale, uint32_t flags) {
    if (!g_glue.attn_decode_gqa_dyn) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.attn_decode_gqa_dyn(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)q_gate,
        (const void *)(uintptr_t)k_cache, (const void *)(uintptr_t)v_cache,
        (const void *)(uintptr_t)page_table, (const void *)(uintptr_t)positions,
        (void *)(uintptr_t)y_out,
        (int32_t)m, (int32_t)page_size, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        scale, flags, (void *)(uintptr_t)stream
    );
    prof_end(PROF_ATTN_GQA, t0, stream, m);
    return rc;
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
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.ple_apply(
        (void *)(uintptr_t)h_inout, (const void *)(uintptr_t)key_raw, (const void *)(uintptr_t)val_in,
        (const void *)(uintptr_t)norm_key, (const void *)(uintptr_t)norm_query, (const void *)(uintptr_t)norm_conv,
        (const void *)(uintptr_t)conv_w_f16, (void *)(uintptr_t)conv_state,
        (void *)(uintptr_t)tmp_gated, (void *)(uintptr_t)tmp_normed,
        (int32_t)m, (int32_t)d, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_PLE, t0, stream, m);
    return rc;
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
        (void *)(uintptr_t)conv_state, (void *)(uintptr_t)ssm_state, (int32_t)rows, flags | ssm_bf16_flag(), (void *)(uintptr_t)stream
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
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_concat_taps(
        (const void *)(uintptr_t)t0, (const void *)(uintptr_t)t1, (const void *)(uintptr_t)t2,
        (const void *)(uintptr_t)t3, (const void *)(uintptr_t)t4, (void *)(uintptr_t)out,
        (int32_t)m, (int32_t)d, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_dyn_conv(uint64_t stream, uint64_t x, uint64_t dyn, uint64_t base_kernel, uint64_t residual, uint64_t out, uint32_t rows, uint32_t d, uint32_t group, uint32_t branch, uint32_t block_rows) {
    if (!g_glue.dflash2_dyn_conv) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_dyn_conv(
        (const void *)(uintptr_t)x, (const void *)(uintptr_t)dyn, (const void *)(uintptr_t)base_kernel,
        (const void *)(uintptr_t)residual, (void *)(uintptr_t)out,
        (int32_t)rows, (int32_t)d, (int32_t)group, (int32_t)branch, (int32_t)block_rows, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, rows);
    return rc;
}

int32_t q4_cuda_g_dflash2_qk_norm_rope(uint64_t stream, uint64_t norm_w, uint64_t x_inout, uint32_t m, uint32_t n_heads, uint32_t hd, uint32_t start_pos, float rope_theta, float eps) {
    if (!g_glue.dflash2_qk_norm_rope) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_qk_norm_rope(
        (const void *)(uintptr_t)norm_w, (void *)(uintptr_t)x_inout,
        (int32_t)m, (int32_t)n_heads, (int32_t)hd, (int32_t)start_pos, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_ring_scatter(uint64_t stream, uint64_t k_in, uint64_t v_in, uint64_t ring_k, uint64_t ring_v, uint32_t m, uint32_t kv_width, uint32_t start_pos, uint32_t ring_rows) {
    if (!g_glue.dflash2_ring_scatter) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_ring_scatter(
        (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (void *)(uintptr_t)ring_k, (void *)(uintptr_t)ring_v,
        (int32_t)m, (int32_t)kv_width, (int32_t)start_pos, (int32_t)ring_rows, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_block_attn(uint64_t stream, uint64_t q, uint64_t kb, uint64_t vb, uint64_t ring_k, uint64_t ring_v, uint64_t out, uint32_t block_rows, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t ring_begin, uint32_t ring_end, uint32_t ring_rows, uint32_t window, float scale) {
    if (!g_glue.dflash2_block_attn) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_block_attn(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)kb, (const void *)(uintptr_t)vb,
        (const void *)(uintptr_t)ring_k, (const void *)(uintptr_t)ring_v, (void *)(uintptr_t)out,
        (int32_t)block_rows, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)ring_begin, (int32_t)ring_end, (int32_t)ring_rows, (int32_t)window, scale, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, block_rows);
    return rc;
}

int32_t q4_cuda_g_dflash2_selector_walk(uint64_t stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t gate_bf16, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16, uint64_t head_scratch, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint32_t anchor_token, uint32_t rows, uint32_t rank, uint32_t flags) {
    if (!g_glue.dflash2_selector_walk || !g_kern.exl3_dense_decode) return -6;
    uint64_t full_v = (uint64_t)head->exact_head.n;
    int use_shadow = (g_glue.head_shadow_f32_logits != NULL && head->shadow_q4 != 0);
    int use_sl = (use_shadow && g_sl_q4 != 0 && g_sl_k == head->exact_head.k && g_glue.dflash2_selector_walk_shortlist != NULL);
    uint64_t v_draft = use_sl ? (uint64_t)g_sl_vocab : ((use_shadow && g_glue.dflash2_selector_walk_shortlist != NULL) ? dflash_draft_vocab(full_v) : full_v);
    uint64_t q4_ptr = use_sl ? g_sl_q4 : head->shadow_q4;
    uint64_t sc_ptr = use_sl ? g_sl_sc : head->shadow_sc;
    uint64_t zr_ptr = use_sl ? g_sl_zr : head->shadow_zr;
    const void *ids_map = use_sl ? (const void *)(uintptr_t)g_sl_ids_dev : NULL;
    uint64_t logits_bytes = ((uint64_t)rows * v_draft * 4u + 255u) & ~255ull;
    uint64_t logits_f32 = head_scratch;
    uint64_t sel_scratch = head_scratch + logits_bytes;
    int32_t rc = 0;
    {
        uint64_t th = prof_begin(stream);
        if (use_shadow) {
            rc = g_glue.head_shadow_f32_logits(
                (const void *)(uintptr_t)x_bf16,
                (const void *)(uintptr_t)q4_ptr,
                (const void *)(uintptr_t)sc_ptr,
                (const void *)(uintptr_t)zr_ptr,
                (void *)(uintptr_t)logits_f32,
                (int32_t)rows, (int32_t)v_draft, (int32_t)head->exact_head.k, flags, (void *)(uintptr_t)stream
            );
        } else {
            rc = q4_cuda_k_exl3_dense_decode_typed(
                stream, &head->exact_head, x_bf16, logits_f32, 0, 0, rows, 2 /* Q4_DTYPE_F32 */, flags
            );
        }
        prof_end(PROF_DF_HEAD, th, stream, rows);
    }
    if (rc != 0) return rc;
    uint64_t ts = prof_begin(stream);
    if (g_glue.dflash2_selector_walk_shortlist) {
        rc = g_glue.dflash2_selector_walk_shortlist(
            (const void *)(uintptr_t)logits_f32,
            (const void *)(uintptr_t)gate_bf16,
            (const void *)(uintptr_t)pred_cb_bf16,
            (const void *)(uintptr_t)succ_cb_bf16,
            ids_map,
            (void *)(uintptr_t)sel_scratch,
            (void *)(uintptr_t)out_tokens_i32,
            (void *)(uintptr_t)out_scores_f32,
            (int32_t)anchor_token, (int32_t)rows, (int32_t)v_draft, (int32_t)full_v, (int32_t)rank,
            (void *)(uintptr_t)stream
        );
    } else {
        rc = g_glue.dflash2_selector_walk(
            (const void *)(uintptr_t)logits_f32,
            (const void *)(uintptr_t)gate_bf16,
            (const void *)(uintptr_t)pred_cb_bf16,
            (const void *)(uintptr_t)succ_cb_bf16,
            (void *)(uintptr_t)sel_scratch,
            (void *)(uintptr_t)out_tokens_i32,
            (void *)(uintptr_t)out_scores_f32,
            (int32_t)anchor_token, (int32_t)rows, (int32_t)v_draft, (int32_t)rank,
            (void *)(uintptr_t)stream
        );
    }
    prof_end(PROF_DF_SEL, ts, stream, rows);
    return rc;
}

int32_t q4_cuda_g_dflash2_qk_norm_rope_dev(uint64_t stream, uint64_t norm_w, uint64_t x_inout, uint64_t meta_dev, uint32_t m, uint32_t n_heads, uint32_t hd, float rope_theta, float eps) {
    if (!g_glue.dflash2_qk_norm_rope_dev) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_qk_norm_rope_dev(
        (const void *)(uintptr_t)norm_w, (void *)(uintptr_t)x_inout, (const void *)(uintptr_t)meta_dev,
        (int32_t)m, (int32_t)n_heads, (int32_t)hd, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_ring_scatter_dev(uint64_t stream, uint64_t k_in, uint64_t v_in, uint64_t ring_k, uint64_t ring_v, uint64_t meta_dev, uint32_t m, uint32_t kv_width, uint32_t ring_rows) {
    if (!g_glue.dflash2_ring_scatter_dev) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_ring_scatter_dev(
        (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (void *)(uintptr_t)ring_k, (void *)(uintptr_t)ring_v,
        (const void *)(uintptr_t)meta_dev,
        (int32_t)m, (int32_t)kv_width, (int32_t)ring_rows, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_mxfp8_gemm(uint64_t stream, uint64_t x_bf16, const q4_mxfp8_mat_t *w, uint64_t y_bf16, uint32_t m, uint32_t flags);

int32_t q4_cuda_g_mxfp8_gate_up_swiglu(uint64_t stream, uint64_t x_bf16, const q4_mxfp8_mat_t *w_gate, const q4_mxfp8_mat_t *w_up, uint64_t y_bf16, uint64_t tmp_up_bf16, uint32_t m, uint32_t flags) {
    if (m < 32u && g_glue.mxfp8_gate_up_swiglu_small_m && (w_gate->k & 63u) == 0u && w_gate->n == w_up->n && w_gate->k == w_up->k) {
        uint64_t tp = prof_begin(stream);
        int32_t rc = g_glue.mxfp8_gate_up_swiglu_small_m(
            (const void *)(uintptr_t)x_bf16,
            (const void *)(uintptr_t)w_gate->codes, (const void *)(uintptr_t)w_gate->scales,
            (const void *)(uintptr_t)w_up->codes, (const void *)(uintptr_t)w_up->scales,
            (void *)(uintptr_t)y_bf16,
            (int32_t)m, (int32_t)w_gate->n, (int32_t)w_gate->k, flags, (void *)(uintptr_t)stream
        );
        prof_end(PROF_DFLASH, tp, stream, m);
        return rc;
    }
    if (dflash_tc_enabled() && !g_in_graph_capture && m >= 32u &&
        (w_gate->n & 63u) == 0u && (w_gate->k & 63u) == 0u && w_gate->n == w_up->n && w_gate->k == w_up->k &&
        g_kern.mxfp8_quantize && g_kern.mxfp8_gemm_prefill && g_glue.swiglu_mul) {
        const uint64_t afp8_sz = ((uint64_t)m * (uint64_t)w_gate->k + 255u) & ~255ull;
        const uint64_t asc_sz  = ((uint64_t)m * (uint64_t)(w_gate->k / 32u) + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(afp8_sz + asc_sz);
        if (ws != 0) {
            const uint32_t qflags = flags & ~1u;
            k_mxfp8_quant_desc_t qd;
            memset(&qd, 0, sizeof(qd));
            qd.x = (const void *)(uintptr_t)x_bf16;
            qd.x_fp8 = (void *)(uintptr_t)ws;
            qd.x_sc = (void *)(uintptr_t)(ws + afp8_sz);
            qd.m = (int32_t)m;
            qd.k = (int32_t)w_gate->k;
            qd.x_dtype = 1;
            qd.flags = qflags;
            uint64_t tp = prof_begin(stream);
            int32_t rc = g_kern.mxfp8_quantize(&qd, (void *)(uintptr_t)stream);
            if (rc == 0) {
                k_mxfp8_gemm_desc_t gd;
                memset(&gd, 0, sizeof(gd));
                gd.a_fp8 = (const void *)(uintptr_t)ws;
                gd.a_sc = (const void *)(uintptr_t)(ws + afp8_sz);
                gd.w_fp8 = (const void *)(uintptr_t)w_gate->codes;
                gd.w_sc = (const void *)(uintptr_t)w_gate->scales;
                gd.y = (void *)(uintptr_t)y_bf16;
                gd.m = (int32_t)m;
                gd.n = (int32_t)w_gate->n;
                gd.k = (int32_t)w_gate->k;
                gd.y_dtype = 1;
                gd.alpha = 1.0f;
                gd.flags = qflags;
                rc = g_kern.mxfp8_gemm_prefill(&gd, (void *)(uintptr_t)stream);
                if (rc == 0) {
                    gd.w_fp8 = (const void *)(uintptr_t)w_up->codes;
                    gd.w_sc = (const void *)(uintptr_t)w_up->scales;
                    gd.y = (void *)(uintptr_t)tmp_up_bf16;
                    rc = g_kern.mxfp8_gemm_prefill(&gd, (void *)(uintptr_t)stream);
                }
                if (rc == 0) {
                    rc = g_glue.swiglu_mul((const void *)(uintptr_t)y_bf16, (const void *)(uintptr_t)tmp_up_bf16,
                                           (void *)(uintptr_t)y_bf16, (int32_t)(m * w_gate->n), (void *)(uintptr_t)stream);
                }
            }
            prof_end(PROF_DFLASH, tp, stream, m);
            return rc;
        }
    }
    int32_t rc = q4_cuda_g_mxfp8_gemm(stream, x_bf16, w_gate, y_bf16, m, flags);
    if (rc != 0) return rc;
    rc = q4_cuda_g_mxfp8_gemm(stream, x_bf16, w_up, tmp_up_bf16, m, flags);
    if (rc != 0) return rc;
    return q4_cuda_g_swiglu_mul(stream, y_bf16, tmp_up_bf16, y_bf16, m * w_gate->n);
}

int32_t q4_cuda_g_dflash2_block_attn_dev(uint64_t stream, uint64_t q, uint64_t kb, uint64_t vb, uint64_t ring_k, uint64_t ring_v, uint64_t meta_dev, uint64_t out, uint32_t block_rows, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t ring_rows, uint32_t window, float scale) {
    if (!g_glue.dflash2_block_attn_dev) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_block_attn_dev(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)kb, (const void *)(uintptr_t)vb,
        (const void *)(uintptr_t)ring_k, (const void *)(uintptr_t)ring_v, (const void *)(uintptr_t)meta_dev,
        (void *)(uintptr_t)out, (int32_t)block_rows, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)ring_rows, (int32_t)window, scale, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, block_rows);
    return rc;
}

int32_t q4_cuda_g_dflash2_selector_walk_dev(uint64_t stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t gate_bf16, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16, uint64_t meta_dev, uint64_t head_scratch, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint32_t rows, uint32_t rank, uint32_t flags) {
    if (!g_glue.dflash2_selector_walk_dev || !g_kern.exl3_dense_decode) return -6;
    uint64_t full_v = (uint64_t)head->exact_head.n;
    int use_shadow = (g_glue.head_shadow_f32_logits != NULL && head->shadow_q4 != 0);
    int use_sl = (use_shadow && g_sl_q4 != 0 && g_sl_k == head->exact_head.k);
    uint64_t v_draft = use_sl ? (uint64_t)g_sl_vocab : (use_shadow ? dflash_draft_vocab(full_v) : full_v);
    uint64_t q4_ptr = use_sl ? g_sl_q4 : head->shadow_q4;
    uint64_t sc_ptr = use_sl ? g_sl_sc : head->shadow_sc;
    uint64_t zr_ptr = use_sl ? g_sl_zr : head->shadow_zr;
    const void *ids_map = use_sl ? (const void *)(uintptr_t)g_sl_ids_dev : NULL;
    uint64_t logits_bytes = ((uint64_t)rows * v_draft * 4u + 255u) & ~255ull;
    uint64_t logits_f32 = head_scratch;
    uint64_t sel_scratch = head_scratch + logits_bytes;
    int32_t rc = 0;
    {
        uint64_t th = prof_begin(stream);
        if (use_shadow) {
            rc = g_glue.head_shadow_f32_logits(
                (const void *)(uintptr_t)x_bf16,
                (const void *)(uintptr_t)q4_ptr,
                (const void *)(uintptr_t)sc_ptr,
                (const void *)(uintptr_t)zr_ptr,
                (void *)(uintptr_t)logits_f32,
                (int32_t)rows, (int32_t)v_draft, (int32_t)head->exact_head.k, flags, (void *)(uintptr_t)stream
            );
        } else {
            rc = q4_cuda_k_exl3_dense_decode_typed(
                stream, &head->exact_head, x_bf16, logits_f32, 0, 0, rows, 2, flags
            );
        }
        prof_end(PROF_DF_HEAD, th, stream, rows);
    }
    if (rc != 0) return rc;
    uint64_t ts = prof_begin(stream);
    rc = g_glue.dflash2_selector_walk_dev(
        (const void *)(uintptr_t)logits_f32,
        (const void *)(uintptr_t)gate_bf16,
        (const void *)(uintptr_t)pred_cb_bf16,
        (const void *)(uintptr_t)succ_cb_bf16,
        (const void *)(uintptr_t)meta_dev,
        ids_map,
        (void *)(uintptr_t)sel_scratch,
        (void *)(uintptr_t)out_tokens_i32,
        (void *)(uintptr_t)out_scores_f32,
        (int32_t)rows, (int32_t)v_draft, (int32_t)full_v, (int32_t)rank,
        (void *)(uintptr_t)stream
    );
    prof_end(PROF_DF_SEL, ts, stream, rows);
    return rc;
}

int32_t q4_cuda_g_ple_apply_batched(uint64_t stream, uint64_t h_inout, uint64_t key_raw, uint64_t val_in, uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv, uint64_t conv_w_f16, uint64_t conv_state_base, uint64_t tmp_gated, uint64_t tmp_normed, uint64_t slot_ids, uint64_t slot_row_off, uint64_t slot_row_cnt, uint32_t n_slots, uint32_t m, uint32_t d, float eps) {
    if (!g_glue.ple_apply_batched) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.ple_apply_batched(
        (void *)(uintptr_t)h_inout, (const void *)(uintptr_t)key_raw, (const void *)(uintptr_t)val_in,
        (const void *)(uintptr_t)norm_key, (const void *)(uintptr_t)norm_query, (const void *)(uintptr_t)norm_conv,
        (const void *)(uintptr_t)conv_w_f16, (void *)(uintptr_t)conv_state_base,
        (void *)(uintptr_t)tmp_gated, (void *)(uintptr_t)tmp_normed,
        (const void *)(uintptr_t)slot_ids, (const void *)(uintptr_t)slot_row_off, (const void *)(uintptr_t)slot_row_cnt,
        (int32_t)n_slots, (int32_t)m, (int32_t)d, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_PLE, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_ple_apply_ro(uint64_t stream, uint64_t h_inout, uint64_t key_raw, uint64_t val_in, uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv, uint64_t conv_w_f16, uint64_t conv_state, uint64_t tmp_gated, uint64_t tmp_normed, uint32_t m, uint32_t d, float eps) {
    if (!g_glue.ple_apply_ro) return -6;
    return g_glue.ple_apply_ro(
        (void *)(uintptr_t)h_inout, (const void *)(uintptr_t)key_raw, (const void *)(uintptr_t)val_in,
        (const void *)(uintptr_t)norm_key, (const void *)(uintptr_t)norm_query, (const void *)(uintptr_t)norm_conv,
        (const void *)(uintptr_t)conv_w_f16, (void *)(uintptr_t)conv_state,
        (void *)(uintptr_t)tmp_gated, (void *)(uintptr_t)tmp_normed,
        (int32_t)m, (int32_t)d, eps, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_ple_apply_batched_ro(uint64_t stream, uint64_t h_inout, uint64_t key_raw, uint64_t val_in, uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv, uint64_t conv_w_f16, uint64_t conv_state_base, uint64_t tmp_gated, uint64_t tmp_normed, uint64_t slot_ids, uint64_t slot_row_off, uint64_t slot_row_cnt, uint32_t n_slots, uint32_t m, uint32_t d, float eps) {
    if (!g_glue.ple_apply_batched_ro) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.ple_apply_batched_ro(
        (void *)(uintptr_t)h_inout, (const void *)(uintptr_t)key_raw, (const void *)(uintptr_t)val_in,
        (const void *)(uintptr_t)norm_key, (const void *)(uintptr_t)norm_query, (const void *)(uintptr_t)norm_conv,
        (const void *)(uintptr_t)conv_w_f16, (void *)(uintptr_t)conv_state_base,
        (void *)(uintptr_t)tmp_gated, (void *)(uintptr_t)tmp_normed,
        (const void *)(uintptr_t)slot_ids, (const void *)(uintptr_t)slot_row_off, (const void *)(uintptr_t)slot_row_cnt,
        (int32_t)n_slots, (int32_t)m, (int32_t)d, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_PLE, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_gdn_state_replay_batched(uint64_t stream, uint64_t qkv, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t conv_base, uint64_t ssm_base, uint64_t slot_ids, uint64_t slot_row_off, uint64_t slot_acc_len, uint32_t n_slots, uint32_t num_gdn_layers, uint32_t gdn_layer, uint32_t flags) {
    if (!g_glue.gdn_state_replay_batched) return -6;
    return g_glue.gdn_state_replay_batched(
        (const void *)(uintptr_t)qkv, (const void *)(uintptr_t)a_proj, (const void *)(uintptr_t)b_proj,
        (const void *)(uintptr_t)conv_w, (const void *)(uintptr_t)a_log, (const void *)(uintptr_t)dt_bias,
        (void *)(uintptr_t)conv_base, (void *)(uintptr_t)ssm_base,
        (const void *)(uintptr_t)slot_ids, (const void *)(uintptr_t)slot_row_off, (const void *)(uintptr_t)slot_acc_len,
        (int32_t)n_slots, (int32_t)num_gdn_layers, (int32_t)gdn_layer, flags | ssm_bf16_flag(), (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_ple_conv_replay_batched(uint64_t stream, uint64_t gated_key, uint64_t conv_state_base, uint64_t slot_ids, uint64_t slot_row_off, uint64_t slot_acc_len, uint32_t n_slots, uint32_t ch) {
    if (!g_glue.ple_conv_replay_batched) return -6;
    return g_glue.ple_conv_replay_batched(
        (const void *)(uintptr_t)gated_key, (void *)(uintptr_t)conv_state_base,
        (const void *)(uintptr_t)slot_ids, (const void *)(uintptr_t)slot_row_off, (const void *)(uintptr_t)slot_acc_len,
        (int32_t)n_slots, (int32_t)ch, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_qk_norm_rope_batched(uint64_t stream, uint64_t norm_w, uint64_t x_inout, uint64_t pos_ids, uint32_t m, uint32_t n_heads, uint32_t hd, float rope_theta, float eps) {
    if (!g_glue.dflash2_qk_norm_rope_batched) return -6;
    return g_glue.dflash2_qk_norm_rope_batched(
        (const void *)(uintptr_t)norm_w, (void *)(uintptr_t)x_inout, (const void *)(uintptr_t)pos_ids,
        (int32_t)m, (int32_t)n_heads, (int32_t)hd, rope_theta, eps, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_ring_scatter_batched(uint64_t stream, uint64_t k_in, uint64_t v_in, uint64_t ring_k_base, uint64_t ring_v_base, uint64_t row_slot, uint64_t pos_ids, uint32_t m, uint32_t kv_width, uint32_t ring_slots, uint32_t num_layers, uint32_t layer, uint32_t ring_rows) {
    if (!g_glue.dflash2_ring_scatter_batched) return -6;
    return g_glue.dflash2_ring_scatter_batched(
        (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (void *)(uintptr_t)ring_k_base, (void *)(uintptr_t)ring_v_base,
        (const void *)(uintptr_t)row_slot, (const void *)(uintptr_t)pos_ids,
        (int32_t)m, (int32_t)kv_width, (int32_t)ring_slots, (int32_t)num_layers, (int32_t)layer, (int32_t)ring_rows,
        (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_block_attn_batched(uint64_t stream, uint64_t q, uint64_t kb, uint64_t vb, uint64_t ring_k_base, uint64_t ring_v_base, uint64_t slot_ids, uint64_t ring_begins, uint64_t ring_ends, uint64_t out, uint32_t n_slots, uint32_t block_rows, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t ring_slots, uint32_t num_layers, uint32_t layer, uint32_t ring_rows, uint32_t window, float scale) {
    if (!g_glue.dflash2_block_attn_batched) return -6;
    return g_glue.dflash2_block_attn_batched(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)kb, (const void *)(uintptr_t)vb,
        (const void *)(uintptr_t)ring_k_base, (const void *)(uintptr_t)ring_v_base,
        (const void *)(uintptr_t)slot_ids, (const void *)(uintptr_t)ring_begins, (const void *)(uintptr_t)ring_ends,
        (void *)(uintptr_t)out,
        (int32_t)n_slots, (int32_t)block_rows, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)ring_slots, (int32_t)num_layers, (int32_t)layer, (int32_t)ring_rows, (int32_t)window, scale,
        (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_gather_masks(uint64_t stream, uint64_t src, uint64_t dst, uint32_t n_slots, uint32_t block_rows, uint32_t k_drafts, uint32_t d) {
    if (!g_glue.dflash2_gather_masks) return -6;
    return g_glue.dflash2_gather_masks(
        (const void *)(uintptr_t)src, (void *)(uintptr_t)dst,
        (int32_t)n_slots, (int32_t)block_rows, (int32_t)k_drafts, (int32_t)d, (void *)(uintptr_t)stream
    );
}

int32_t q4_cuda_g_dflash2_embed_rms(uint64_t stream, uint64_t table_bf16, uint64_t ids_i32, uint64_t norm_w_bf16, uint64_t h_out, uint64_t x_out, uint32_t m, uint32_t d, uint32_t vocab, float eps) {
    if (!g_glue.dflash2_embed_rms) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_embed_rms(
        (const void *)(uintptr_t)table_bf16, (const void *)(uintptr_t)ids_i32, (const void *)(uintptr_t)norm_w_bf16,
        (void *)(uintptr_t)h_out, (void *)(uintptr_t)x_out,
        (int32_t)m, (int32_t)d, (int32_t)vocab, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_dyn_conv_rms(uint64_t stream, uint64_t x, uint64_t dyn, uint64_t base_kernel, uint64_t residual, uint64_t norm_w, uint64_t h_out, uint64_t x_out, uint32_t rows, uint32_t d, uint32_t group, uint32_t branch, uint32_t block_rows, float eps) {
    if (!g_glue.dflash2_dyn_conv_rms) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_dyn_conv_rms(
        (const void *)(uintptr_t)x, (const void *)(uintptr_t)dyn, (const void *)(uintptr_t)base_kernel,
        (const void *)(uintptr_t)residual, (const void *)(uintptr_t)norm_w,
        (void *)(uintptr_t)h_out, (void *)(uintptr_t)x_out,
        (int32_t)rows, (int32_t)d, (int32_t)group, (int32_t)branch, (int32_t)block_rows, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, rows);
    return rc;
}

int32_t q4_cuda_g_dflash2_dyn_conv_mask_rms(uint64_t stream, uint64_t x, uint64_t dyn, uint64_t base_kernel, uint64_t residual, uint64_t norm_w, uint64_t x_out, uint32_t n_streams, uint32_t block_rows, uint32_t skip_head, uint32_t per, uint32_t d, uint32_t group, uint32_t branch, float eps) {
    if (!g_glue.dflash2_dyn_conv_mask_rms) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_dyn_conv_mask_rms(
        (const void *)(uintptr_t)x, (const void *)(uintptr_t)dyn, (const void *)(uintptr_t)base_kernel,
        (const void *)(uintptr_t)residual, (const void *)(uintptr_t)norm_w, (void *)(uintptr_t)x_out,
        (int32_t)n_streams, (int32_t)block_rows, (int32_t)skip_head, (int32_t)per,
        (int32_t)d, (int32_t)group, (int32_t)branch, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, n_streams * per);
    return rc;
}

int32_t q4_cuda_g_dflash2_qkv_norm_rope(uint64_t stream, uint64_t qkv_in, uint64_t q_norm_w, uint64_t k_norm_w, uint64_t q_out, uint64_t k_out, uint64_t v_out, uint32_t m, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t start_pos, float rope_theta, float eps) {
    if (!g_glue.dflash2_qkv_norm_rope) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_qkv_norm_rope(
        (const void *)(uintptr_t)qkv_in, (const void *)(uintptr_t)q_norm_w, (const void *)(uintptr_t)k_norm_w,
        (void *)(uintptr_t)q_out, (void *)(uintptr_t)k_out, (void *)(uintptr_t)v_out,
        (int32_t)m, (int32_t)nq, (int32_t)nkv, (int32_t)hd, (int32_t)start_pos, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_qkv_norm_rope_dev(uint64_t stream, uint64_t qkv_in, uint64_t q_norm_w, uint64_t k_norm_w, uint64_t meta_dev, uint64_t q_out, uint64_t k_out, uint64_t v_out, uint32_t m, uint32_t nq, uint32_t nkv, uint32_t hd, float rope_theta, float eps) {
    if (!g_glue.dflash2_qkv_norm_rope_dev) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_qkv_norm_rope_dev(
        (const void *)(uintptr_t)qkv_in, (const void *)(uintptr_t)q_norm_w, (const void *)(uintptr_t)k_norm_w,
        (const void *)(uintptr_t)meta_dev,
        (void *)(uintptr_t)q_out, (void *)(uintptr_t)k_out, (void *)(uintptr_t)v_out,
        (int32_t)m, (int32_t)nq, (int32_t)nkv, (int32_t)hd, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_qkv_norm_rope_batched(uint64_t stream, uint64_t qkv_in, uint64_t q_norm_w, uint64_t k_norm_w, uint64_t pos_ids, uint64_t q_out, uint64_t k_out, uint64_t v_out, uint32_t m, uint32_t nq, uint32_t nkv, uint32_t hd, float rope_theta, float eps) {
    if (!g_glue.dflash2_qkv_norm_rope_batched) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_qkv_norm_rope_batched(
        (const void *)(uintptr_t)qkv_in, (const void *)(uintptr_t)q_norm_w, (const void *)(uintptr_t)k_norm_w,
        (const void *)(uintptr_t)pos_ids,
        (void *)(uintptr_t)q_out, (void *)(uintptr_t)k_out, (void *)(uintptr_t)v_out,
        (int32_t)m, (int32_t)nq, (int32_t)nkv, (int32_t)hd, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_kv_absorb(uint64_t stream, uint64_t kv_in, uint64_t k_norm_w, uint64_t ring_k, uint64_t ring_v, uint32_t m, uint32_t nkv, uint32_t hd, uint32_t start_pos, uint32_t ring_rows, float rope_theta, float eps) {
    if (!g_glue.dflash2_kv_absorb) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_kv_absorb(
        (const void *)(uintptr_t)kv_in, (const void *)(uintptr_t)k_norm_w,
        (void *)(uintptr_t)ring_k, (void *)(uintptr_t)ring_v,
        (int32_t)m, (int32_t)nkv, (int32_t)hd, (int32_t)start_pos, (int32_t)ring_rows, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_kv_absorb_dev(uint64_t stream, uint64_t kv_in, uint64_t k_norm_w, uint64_t meta_dev, uint64_t ring_k, uint64_t ring_v, uint32_t m, uint32_t nkv, uint32_t hd, uint32_t ring_rows, float rope_theta, float eps) {
    if (!g_glue.dflash2_kv_absorb_dev) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_kv_absorb_dev(
        (const void *)(uintptr_t)kv_in, (const void *)(uintptr_t)k_norm_w, (const void *)(uintptr_t)meta_dev,
        (void *)(uintptr_t)ring_k, (void *)(uintptr_t)ring_v,
        (int32_t)m, (int32_t)nkv, (int32_t)hd, (int32_t)ring_rows, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_kv_absorb_batched(uint64_t stream, uint64_t kv_in, uint64_t k_norm_w, uint64_t row_slot, uint64_t pos_ids, uint64_t ring_k_base, uint64_t ring_v_base, uint32_t m, uint32_t nkv, uint32_t hd, uint32_t ring_slots, uint32_t num_layers, uint32_t layer, uint32_t ring_rows, float rope_theta, float eps) {
    if (!g_glue.dflash2_kv_absorb_batched) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.dflash2_kv_absorb_batched(
        (const void *)(uintptr_t)kv_in, (const void *)(uintptr_t)k_norm_w,
        (const void *)(uintptr_t)row_slot, (const void *)(uintptr_t)pos_ids,
        (void *)(uintptr_t)ring_k_base, (void *)(uintptr_t)ring_v_base,
        (int32_t)m, (int32_t)nkv, (int32_t)hd,
        (int32_t)ring_slots, (int32_t)num_layers, (int32_t)layer, (int32_t)ring_rows,
        rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
}

int32_t q4_cuda_g_dflash2_selector_walk_batched(uint64_t stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t gate_bf16, uint64_t pred_cb_bf16, uint64_t succ_cb_bf16, uint64_t anchor_tokens, uint64_t head_scratch, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint32_t n_slots, uint32_t k_drafts, uint32_t rank, uint32_t flags) {
    if (!g_glue.dflash2_selector_walk_batched || !g_kern.exl3_dense_decode) return -6;
    uint32_t total_rows = n_slots * k_drafts;
    uint64_t full_v = (uint64_t)head->exact_head.n;
    int use_shadow = (g_glue.head_shadow_f32_logits != NULL && head->shadow_q4 != 0);
    int use_sl = (use_shadow && g_sl_q4 != 0 && g_sl_k == head->exact_head.k);
    uint64_t v_draft = use_sl ? (uint64_t)g_sl_vocab : (use_shadow ? dflash_draft_vocab(full_v) : full_v);
    uint64_t q4_ptr = use_sl ? g_sl_q4 : head->shadow_q4;
    uint64_t sc_ptr = use_sl ? g_sl_sc : head->shadow_sc;
    uint64_t zr_ptr = use_sl ? g_sl_zr : head->shadow_zr;
    const void *ids_map = use_sl ? (const void *)(uintptr_t)g_sl_ids_dev : NULL;
    uint64_t logits_bytes = ((uint64_t)total_rows * v_draft * 4u + 255u) & ~255ull;
    uint64_t sel_bytes = (((uint64_t)total_rows * (128u * 16u + 16u) * 8u) + 4095u) & ~255ull;
    uint64_t base_ws = ensure_prefill_ws(logits_bytes + sel_bytes);
    if (base_ws == 0) base_ws = head_scratch;
    uint64_t logits_f32 = base_ws;
    uint64_t sel_scratch = base_ws + logits_bytes;
    int32_t rc = 0;
    {
        uint64_t th = prof_begin(stream);
        if (use_shadow) {
            rc = g_glue.head_shadow_f32_logits(
                (const void *)(uintptr_t)x_bf16,
                (const void *)(uintptr_t)q4_ptr,
                (const void *)(uintptr_t)sc_ptr,
                (const void *)(uintptr_t)zr_ptr,
                (void *)(uintptr_t)logits_f32,
                (int32_t)total_rows, (int32_t)v_draft, (int32_t)head->exact_head.k, flags, (void *)(uintptr_t)stream
            );
        } else {
            rc = q4_cuda_k_exl3_dense_decode_typed(
                stream, &head->exact_head, x_bf16, logits_f32, 0, 0, total_rows, 2, flags
            );
        }
        prof_end(PROF_DF_HEAD, th, stream, total_rows);
    }
    if (rc != 0) return rc;
    uint64_t ts = prof_begin(stream);
    rc = g_glue.dflash2_selector_walk_batched(
        (const void *)(uintptr_t)logits_f32,
        (const void *)(uintptr_t)gate_bf16,
        (const void *)(uintptr_t)pred_cb_bf16,
        (const void *)(uintptr_t)succ_cb_bf16,
        (const void *)(uintptr_t)anchor_tokens,
        ids_map,
        (void *)(uintptr_t)sel_scratch,
        (void *)(uintptr_t)out_tokens_i32,
        (void *)(uintptr_t)out_scores_f32,
        (int32_t)n_slots, (int32_t)k_drafts, (int32_t)v_draft, (int32_t)full_v, (int32_t)rank,
        (void *)(uintptr_t)stream
    );
    prof_end(PROF_DF_SEL, ts, stream, total_rows);
    return rc;
}

int32_t q4_cuda_g_gdn_decode_sigmoid_batched(uint64_t stream, uint64_t qkv, uint64_t z, uint64_t a_proj, uint64_t b_proj, uint64_t conv_w, uint64_t a_log, uint64_t dt_bias, uint64_t norm_w, uint64_t conv_base, uint64_t ssm_base, uint64_t y_out, uint64_t slot_ids, uint64_t slot_row_off, uint64_t slot_row_cnt, uint32_t n_slots, uint32_t m, uint32_t num_gdn_layers, uint32_t gdn_layer, float eps, uint32_t flags) {
    if (!g_glue.gdn_decode_sigmoid_batched) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.gdn_decode_sigmoid_batched(
        (const void *)(uintptr_t)qkv, (const void *)(uintptr_t)z,
        (const void *)(uintptr_t)a_proj, (const void *)(uintptr_t)b_proj,
        (const void *)(uintptr_t)conv_w, (const void *)(uintptr_t)a_log,
        (const void *)(uintptr_t)dt_bias, (const void *)(uintptr_t)norm_w,
        (void *)(uintptr_t)conv_base, (void *)(uintptr_t)ssm_base, (void *)(uintptr_t)y_out,
        (const void *)(uintptr_t)slot_ids, (const void *)(uintptr_t)slot_row_off, (const void *)(uintptr_t)slot_row_cnt,
        (int32_t)n_slots, (int32_t)m, (int32_t)num_gdn_layers, (int32_t)gdn_layer,
        eps, flags | ssm_bf16_flag(), (void *)(uintptr_t)stream
    );
    prof_end(PROF_GDN, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_full_attn_qkv_prep_batched(uint64_t stream, uint64_t q_raw, uint64_t k_in, uint64_t v_in, uint64_t q_nw, uint64_t k_nw, uint64_t positions, uint64_t row_slot, uint64_t page_table_ptrs, uint64_t k_cache, uint64_t v_cache, uint64_t q_out, uint64_t q_gate_out, uint32_t m, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rope_dim, float rope_theta, float eps) {
    if (!g_glue.full_attn_qkv_prep_batched) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.full_attn_qkv_prep_batched(
        (const void *)(uintptr_t)q_raw, (const void *)(uintptr_t)k_in, (const void *)(uintptr_t)v_in,
        (const void *)(uintptr_t)q_nw, (const void *)(uintptr_t)k_nw,
        (const void *)(uintptr_t)positions, (const void *)(uintptr_t)row_slot, (const void *)(uintptr_t)page_table_ptrs,
        (void *)(uintptr_t)k_cache, (void *)(uintptr_t)v_cache,
        (void *)(uintptr_t)q_out, (void *)(uintptr_t)q_gate_out,
        (int32_t)m, (int32_t)page_size, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        (int32_t)rope_dim, rope_theta, eps, (void *)(uintptr_t)stream
    );
    prof_end(PROF_ATTN_PREP, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_attn_decode_gqa_batched(uint64_t stream, uint64_t q, uint64_t q_gate, uint64_t k_cache, uint64_t v_cache, uint64_t row_slot, uint64_t page_table_ptrs, uint64_t positions, uint64_t y_out, uint32_t m, uint32_t page_size, uint32_t nq, uint32_t nkv, uint32_t hd, float scale) {
    if (!g_glue.attn_decode_gqa_batched) return -6;
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_glue.attn_decode_gqa_batched(
        (const void *)(uintptr_t)q, (const void *)(uintptr_t)q_gate,
        (const void *)(uintptr_t)k_cache, (const void *)(uintptr_t)v_cache,
        (const void *)(uintptr_t)row_slot, (const void *)(uintptr_t)page_table_ptrs,
        (const void *)(uintptr_t)positions, (void *)(uintptr_t)y_out,
        (int32_t)m, (int32_t)page_size, (int32_t)nq, (int32_t)nkv, (int32_t)hd,
        scale, (void *)(uintptr_t)stream
    );
    prof_end(PROF_ATTN_GQA, t0, stream, m);
    return rc;
}

int32_t q4_cuda_g_mxfp8_gemm(uint64_t stream, uint64_t x_bf16, const q4_mxfp8_mat_t *w, uint64_t y_bf16, uint32_t m, uint32_t flags) {
    // DFlash2 drafter weights are uploaded in sm_121a tiled MXFP8 layout `[ceil(N/64), K/64, 64, 64]`.
    // For batched multi-slot drafting (M >= 32, e.g. copies.x4/x16, distinct.n32, sparkdash.c32.code),
    // dispatch to Lane 2's MXFP8 Tensor Core GEMM so drafter weights are read ONCE instead of M/8 times!
    if (dflash_tc_enabled() && !g_in_graph_capture && m >= 32u &&
        (w->n & 63u) == 0u && (w->k & 63u) == 0u &&
        g_kern.mxfp8_quantize && g_kern.mxfp8_gemm_prefill) {
        const uint64_t afp8_sz = ((uint64_t)m * (uint64_t)w->k + 255u) & ~255ull;
        const uint64_t asc_sz  = ((uint64_t)m * (uint64_t)(w->k / 32u) + 255u) & ~255ull;
        uint64_t ws = ensure_prefill_ws(afp8_sz + asc_sz);
        if (ws != 0) {
            const uint32_t qflags = flags & ~1u;
            k_mxfp8_quant_desc_t qd;
            memset(&qd, 0, sizeof(qd));
            qd.x = (const void *)(uintptr_t)x_bf16;
            qd.suh = NULL;
            qd.x_fp8 = (void *)(uintptr_t)ws;
            qd.x_sc = (void *)(uintptr_t)(ws + afp8_sz);
            qd.m = (int32_t)m;
            qd.k = (int32_t)w->k;
            qd.x_dtype = 1; // BF16
            qd.apply_fwht = 0;
            qd.flags = qflags;
            int32_t rc = 0;
            uint64_t tp = prof_begin(stream);
            rc = g_kern.mxfp8_quantize(&qd, (void *)(uintptr_t)stream);
            if (rc != 0) { prof_end(PROF_DFLASH, tp, stream, m); return rc; }
            k_mxfp8_gemm_desc_t gd;
            memset(&gd, 0, sizeof(gd));
            gd.a_fp8 = (const void *)(uintptr_t)ws;
            gd.a_sc = (const void *)(uintptr_t)(ws + afp8_sz);
            gd.w_fp8 = (const void *)(uintptr_t)w->codes;
            gd.w_sc = (const void *)(uintptr_t)w->scales;
            gd.y = (void *)(uintptr_t)y_bf16;
            gd.m = (int32_t)m;
            gd.n = (int32_t)w->n;
            gd.k = (int32_t)w->k;
            gd.y_dtype = 1; // BF16
            gd.alpha = 1.0f;
            gd.flags = qflags;
            rc = g_kern.mxfp8_gemm_prefill(&gd, (void *)(uintptr_t)stream);
            prof_end(PROF_DFLASH, tp, stream, m);
            return rc;
        }
    }
    if (!g_glue.mxfp8_gemm_small_m) return -6;
    uint64_t tp = prof_begin(stream);
    int32_t rc = g_glue.mxfp8_gemm_small_m(
        (const void *)(uintptr_t)x_bf16,
        (const void *)(uintptr_t)w->codes,
        (const void *)(uintptr_t)w->scales,
        (void *)(uintptr_t)y_bf16,
        (int32_t)m, (int32_t)w->n, (int32_t)w->k, flags, (void *)(uintptr_t)stream
    );
    prof_end(PROF_DFLASH, tp, stream, m);
    return rc;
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

// ---------- Dynamic cuBLASLt (SM121a MXFP8 & BF16 Tensor Core Prefill) ----------

#define Q4_CUDA_R_32F       0
#define Q4_CUDA_R_16BF      14
#define Q4_CUDA_R_8F_E4M3   28
#define Q4_CUBLAS_COMPUTE_32F 68
#define Q4_CUBLAS_OP_N      0
#define Q4_CUBLAS_OP_T      1
#define Q4_LT_DESC_TRANSA   3
#define Q4_LT_DESC_TRANSB   4
#define Q4_LT_DESC_A_SCALE_PTR  17
#define Q4_LT_DESC_B_SCALE_PTR  18
#define Q4_LT_DESC_A_SCALE_MODE 31
#define Q4_LT_DESC_B_SCALE_MODE 32
#define Q4_LT_SCALE_VEC32_UE8M0 2
#define Q4_LT_PREF_MAX_WS   1

typedef struct { uint64_t data[8]; } q4_lt_algo_t;
typedef struct {
    q4_lt_algo_t algo;
    size_t workspaceSize;
    int32_t state;
    float wavesCount;
    int32_t reserved[4];
} q4_lt_heuristic_t;

typedef struct {
    uint32_t m, n, k, ldd;
    int used;
    void *desc;
    void *a_lay;
    void *b_lay;
    void *c_lay;
    q4_lt_algo_t algo;
    size_t ws_need;
} q4_lt_plan_t;

#define Q4_LT_PLAN_CAP 128

typedef struct {
    int probed;
    int ready;
    void *lib;
    void *handle;
    int32_t (*create)(void **);
    int32_t (*destroy)(void *);
    int32_t (*matmulDescCreate)(void **, int32_t, int32_t);
    int32_t (*matmulDescDestroy)(void *);
    int32_t (*matmulDescSetAttr)(void *, int32_t, const void *, size_t);
    int32_t (*matrixLayoutCreate)(void **, int32_t, uint64_t, uint64_t, int64_t);
    int32_t (*matrixLayoutDestroy)(void *);
    int32_t (*prefCreate)(void **);
    int32_t (*prefDestroy)(void *);
    int32_t (*prefSetAttr)(void *, int32_t, const void *, size_t);
    int32_t (*getHeuristic)(void *, void *, void *, void *, void *, void *, void *, int32_t, q4_lt_heuristic_t *, int32_t *);
    int32_t (*matmul)(void *, void *, const void *, const void *, void *, const void *, void *, const void *, const void *, void *, void *, void *, const q4_lt_algo_t *, void *, size_t, void *);
    uint64_t ws_ptr;
    size_t ws_bytes;
    uint64_t scratch_ptr;
    uint64_t scratch_bytes;
    q4_lt_plan_t mx_plans[Q4_LT_PLAN_CAP];
    q4_lt_plan_t bf16_plans[Q4_LT_PLAN_CAP];
    uint32_t mx_evict;
    uint32_t bf16_evict;
} q4_cublaslt_t;

static q4_cublaslt_t g_lt;

static uint64_t ensure_lt_scratch(uint64_t need) {
    if (g_lt.scratch_ptr != 0 && g_lt.scratch_bytes >= need) return g_lt.scratch_ptr;
    if (!g_drv.initialized || !g_drv.cuMemAlloc) return 0;
    uint64_t alloc_sz = need > (96ull * 1024ull * 1024ull) ? need : (96ull * 1024ull * 1024ull);
    if (g_lt.scratch_ptr != 0) {
        g_drv.cuMemFree((CUdeviceptr)g_lt.scratch_ptr);
        g_lt.scratch_ptr = 0;
        g_lt.scratch_bytes = 0;
    }
    CUdeviceptr p = 0;
    if (g_drv.cuMemAlloc(&p, (size_t)alloc_sz) != CUDA_SUCCESS) return 0;
    g_lt.scratch_ptr = (uint64_t)p;
    g_lt.scratch_bytes = alloc_sz;
    return g_lt.scratch_ptr;
}

static int ensure_cublaslt(void) {
    if (__builtin_expect(g_lt.probed, 1)) return g_lt.ready;
    g_lt.probed = 1;
    if (!g_drv.initialized) return 0;
    void *lib = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return 0;
    int missing = 0;
    g_lt.lib = lib;
    g_lt.create = sym_req(lib, "cublasLtCreate", &missing);
    g_lt.destroy = sym_req(lib, "cublasLtDestroy", &missing);
    g_lt.matmulDescCreate = sym_req(lib, "cublasLtMatmulDescCreate", &missing);
    g_lt.matmulDescDestroy = sym_req(lib, "cublasLtMatmulDescDestroy", &missing);
    g_lt.matmulDescSetAttr = sym_req(lib, "cublasLtMatmulDescSetAttribute", &missing);
    g_lt.matrixLayoutCreate = sym_req(lib, "cublasLtMatrixLayoutCreate", &missing);
    g_lt.matrixLayoutDestroy = sym_req(lib, "cublasLtMatrixLayoutDestroy", &missing);
    g_lt.prefCreate = sym_req(lib, "cublasLtMatmulPreferenceCreate", &missing);
    g_lt.prefDestroy = sym_req(lib, "cublasLtMatmulPreferenceDestroy", &missing);
    g_lt.prefSetAttr = sym_req(lib, "cublasLtMatmulPreferenceSetAttribute", &missing);
    g_lt.getHeuristic = sym_req(lib, "cublasLtMatmulAlgoGetHeuristic", &missing);
    g_lt.matmul = sym_req(lib, "cublasLtMatmul", &missing);
    if (missing) return 0;
    if (g_lt.create(&g_lt.handle) != 0 || !g_lt.handle) return 0;
    CUdeviceptr ws = 0;
    size_t ws_sz = 32ull * 1024ull * 1024ull;
    if (g_drv.cuMemAlloc(&ws, ws_sz) != CUDA_SUCCESS) return 0;
    g_lt.ws_ptr = (uint64_t)ws;
    g_lt.ws_bytes = ws_sz;
    g_lt.ready = 1;
    return 1;
}

static void destroy_lt_plan(q4_lt_plan_t *p) {
    if (!p->used) return;
    if (p->c_lay) g_lt.matrixLayoutDestroy(p->c_lay);
    if (p->b_lay) g_lt.matrixLayoutDestroy(p->b_lay);
    if (p->a_lay) g_lt.matrixLayoutDestroy(p->a_lay);
    if (p->desc) g_lt.matmulDescDestroy(p->desc);
    memset(p, 0, sizeof(*p));
}

static q4_lt_plan_t *get_mxfp8_plan(uint32_t m, uint32_t n, uint32_t k, uint32_t ldd) {
    int free_idx = -1;
    for (int i = 0; i < Q4_LT_PLAN_CAP; ++i) {
        if (g_lt.mx_plans[i].used) {
            if (g_lt.mx_plans[i].m == m && g_lt.mx_plans[i].n == n &&
                g_lt.mx_plans[i].k == k && g_lt.mx_plans[i].ldd == ldd) {
                return &g_lt.mx_plans[i];
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    int idx = free_idx;
    if (idx < 0) {
        idx = (int)(g_lt.mx_evict++ % Q4_LT_PLAN_CAP);
        destroy_lt_plan(&g_lt.mx_plans[idx]);
    }
    q4_lt_plan_t p;
    memset(&p, 0, sizeof(p));
    int32_t ta = Q4_CUBLAS_OP_T, tb = Q4_CUBLAS_OP_N;
    int32_t sm = Q4_LT_SCALE_VEC32_UE8M0;
    const void *dummy = (const void *)(uintptr_t)0x1000;
    if (g_lt.matmulDescCreate(&p.desc, Q4_CUBLAS_COMPUTE_32F, Q4_CUDA_R_32F) != 0) return NULL;
    if (g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_TRANSA, &ta, sizeof(ta)) != 0 ||
        g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_TRANSB, &tb, sizeof(tb)) != 0 ||
        g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_A_SCALE_MODE, &sm, sizeof(sm)) != 0 ||
        g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_B_SCALE_MODE, &sm, sizeof(sm)) != 0 ||
        g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_A_SCALE_PTR, &dummy, sizeof(dummy)) != 0 ||
        g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_B_SCALE_PTR, &dummy, sizeof(dummy)) != 0 ||
        g_lt.matrixLayoutCreate(&p.a_lay, Q4_CUDA_R_8F_E4M3, k, n, (int64_t)k) != 0 ||
        g_lt.matrixLayoutCreate(&p.b_lay, Q4_CUDA_R_8F_E4M3, k, m, (int64_t)k) != 0 ||
        g_lt.matrixLayoutCreate(&p.c_lay, Q4_CUDA_R_16BF, n, m, (int64_t)ldd) != 0) {
        p.used = 1;
        destroy_lt_plan(&p);
        return NULL;
    }
    void *pref = NULL;
    if (g_lt.prefCreate(&pref) != 0) { p.used = 1; destroy_lt_plan(&p); return NULL; }
    uint64_t limit = (uint64_t)g_lt.ws_bytes;
    g_lt.prefSetAttr(pref, Q4_LT_PREF_MAX_WS, &limit, sizeof(limit));
    q4_lt_heuristic_t found[8];
    int32_t count = 0;
    int32_t rc = g_lt.getHeuristic(g_lt.handle, p.desc, p.a_lay, p.b_lay, p.c_lay, p.c_lay, pref, 8, found, &count);
    g_lt.prefDestroy(pref);
    if (rc != 0 || count < 1 || found[0].state != 0) { p.used = 1; destroy_lt_plan(&p); return NULL; }
    int pick = 0;
    // GB10 sm_121a verified cuBLASLt MXFP8 heuristic picks (Wave-8)
    if (m >= 2048u && count >= 2) {
        if ((k == 2048u && (n == 4096u || n == 2048u || n == 512u)) || (k == 512u && n == 2048u)) {
            for (int i = count - 1; i >= 0; --i) {
                if (found[i].state == 0 && found[i].workspaceSize <= g_lt.ws_bytes) { pick = i; break; }
            }
        } else if (k == 2048u && n == 8192u && found[1].state == 0 && found[1].workspaceSize <= g_lt.ws_bytes) {
            pick = 1;
        }
    }
    p.m = m; p.n = n; p.k = k; p.ldd = ldd;
    p.algo = found[pick].algo;
    p.ws_need = found[pick].workspaceSize;
    p.used = 1;
    g_lt.mx_plans[idx] = p;
    return &g_lt.mx_plans[idx];
}

static q4_lt_plan_t *get_bf16_plan(uint32_t m, uint32_t n, uint32_t k, uint32_t ldd) {
    int free_idx = -1;
    for (int i = 0; i < Q4_LT_PLAN_CAP; ++i) {
        if (g_lt.bf16_plans[i].used) {
            if (g_lt.bf16_plans[i].m == m && g_lt.bf16_plans[i].n == n &&
                g_lt.bf16_plans[i].k == k && g_lt.bf16_plans[i].ldd == ldd) {
                return &g_lt.bf16_plans[i];
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    int idx = free_idx;
    if (idx < 0) {
        idx = (int)(g_lt.bf16_evict++ % Q4_LT_PLAN_CAP);
        destroy_lt_plan(&g_lt.bf16_plans[idx]);
    }
    q4_lt_plan_t p;
    memset(&p, 0, sizeof(p));
    int32_t ta = Q4_CUBLAS_OP_T, tb = Q4_CUBLAS_OP_N;
    if (g_lt.matmulDescCreate(&p.desc, Q4_CUBLAS_COMPUTE_32F, Q4_CUDA_R_32F) != 0) return NULL;
    if (g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_TRANSA, &ta, sizeof(ta)) != 0 ||
        g_lt.matmulDescSetAttr(p.desc, Q4_LT_DESC_TRANSB, &tb, sizeof(tb)) != 0 ||
        g_lt.matrixLayoutCreate(&p.a_lay, Q4_CUDA_R_16BF, k, n, (int64_t)k) != 0 ||
        g_lt.matrixLayoutCreate(&p.b_lay, Q4_CUDA_R_16BF, k, m, (int64_t)k) != 0 ||
        g_lt.matrixLayoutCreate(&p.c_lay, Q4_CUDA_R_16BF, n, m, (int64_t)ldd) != 0) {
        p.used = 1;
        destroy_lt_plan(&p);
        return NULL;
    }
    void *pref = NULL;
    if (g_lt.prefCreate(&pref) != 0) { p.used = 1; destroy_lt_plan(&p); return NULL; }
    uint64_t limit = (uint64_t)g_lt.ws_bytes;
    g_lt.prefSetAttr(pref, Q4_LT_PREF_MAX_WS, &limit, sizeof(limit));
    q4_lt_heuristic_t found[1];
    int32_t count = 0;
    int32_t rc = g_lt.getHeuristic(g_lt.handle, p.desc, p.a_lay, p.b_lay, p.c_lay, p.c_lay, pref, 1, found, &count);
    g_lt.prefDestroy(pref);
    if (rc != 0 || count < 1 || found[0].state != 0) { p.used = 1; destroy_lt_plan(&p); return NULL; }
    p.m = m; p.n = n; p.k = k; p.ldd = ldd;
    p.algo = found[0].algo;
    p.ws_need = found[0].workspaceSize;
    p.used = 1;
    g_lt.bf16_plans[idx] = p;
    return &g_lt.bf16_plans[idx];
}

static int32_t run_cublaslt_bf16_gemm(uint64_t stream, uint64_t x_bf16, uint64_t w_bf16, uint64_t y_bf16, uint32_t m, uint32_t n, uint32_t k) {
    if (!ensure_cublaslt()) return -6;
    q4_lt_plan_t *plan = get_bf16_plan(m, n, k, n);
    if (!plan || plan->ws_need > g_lt.ws_bytes) return -6;
    float one = 1.0f, zero = 0.0f;
    return g_lt.matmul(
        g_lt.handle, plan->desc,
        &one,
        (const void *)(uintptr_t)w_bf16, plan->a_lay,
        (const void *)(uintptr_t)x_bf16, plan->b_lay,
        &zero,
        (const void *)(uintptr_t)y_bf16, plan->c_lay,
        (void *)(uintptr_t)y_bf16, plan->c_lay,
        &plan->algo,
        (void *)(uintptr_t)g_lt.ws_ptr, g_lt.ws_bytes,
        (void *)(uintptr_t)stream
    );
}

static int32_t run_cublaslt_mxfp8_exl3(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint32_t m) {
    if (!ensure_cublaslt() || !g_glue.bf16_to_mxfp8_swz || !g_glue.exl3_dequant_mxfp8_swz) return -6;
    q4_lt_plan_t *plan = get_mxfp8_plan(m, w->n, w->k, w->n);
    if (!plan || plan->ws_need > g_lt.ws_bytes) return -6;
    uint64_t m_pad = ((uint64_t)m + 127ull) & ~127ull;
    uint64_t x_fp8_sz = (m_pad * (uint64_t)w->k + 255ull) & ~255ull;
    uint64_t x_sc_sz  = (m_pad * (uint64_t)(w->k >> 5) + 255ull) & ~255ull;
    uint64_t w_fp8_sz = ((uint64_t)w->n * (uint64_t)w->k + 255ull) & ~255ull;
    uint64_t w_sc_sz  = ((uint64_t)w->n * (uint64_t)(w->k >> 5) + 255ull) & ~255ull;
    uint64_t sc = ensure_lt_scratch(x_fp8_sz + x_sc_sz + w_fp8_sz + w_sc_sz);
    if (sc == 0) return -4;
    uint64_t x_fp8 = sc;
    uint64_t x_sc  = x_fp8 + x_fp8_sz;
    uint64_t w_fp8 = x_sc  + x_sc_sz;
    uint64_t w_sc  = w_fp8 + w_fp8_sz;

    int32_t rc = g_glue.exl3_dequant_mxfp8_swz(
        (const void *)(uintptr_t)w->trellis, (const void *)(uintptr_t)w->svh,
        (void *)(uintptr_t)w_fp8, (void *)(uintptr_t)w_sc,
        (int32_t)w->n, (int32_t)w->k, (int32_t)(w->bpw * 2u), (void *)(uintptr_t)stream
    );
    if (rc != 0) return rc;
    rc = g_glue.bf16_to_mxfp8_swz(
        (const void *)(uintptr_t)x_bf16, (const void *)(uintptr_t)w->suh,
        (void *)(uintptr_t)x_fp8, (void *)(uintptr_t)x_sc,
        (int32_t)m, (int32_t)w->k, (void *)(uintptr_t)stream
    );
    if (rc != 0) return rc;
    const void *a_sc_ptr = (const void *)(uintptr_t)w_sc;
    const void *b_sc_ptr = (const void *)(uintptr_t)x_sc;
    if (g_lt.matmulDescSetAttr(plan->desc, Q4_LT_DESC_A_SCALE_PTR, &a_sc_ptr, sizeof(a_sc_ptr)) != 0 ||
        g_lt.matmulDescSetAttr(plan->desc, Q4_LT_DESC_B_SCALE_PTR, &b_sc_ptr, sizeof(b_sc_ptr)) != 0) return -6;
    float one = 1.0f, zero = 0.0f;
    return g_lt.matmul(
        g_lt.handle, plan->desc,
        &one,
        (const void *)(uintptr_t)w_fp8, plan->a_lay,
        (const void *)(uintptr_t)x_fp8, plan->b_lay,
        &zero,
        (const void *)(uintptr_t)y_bf16, plan->c_lay,
        (void *)(uintptr_t)y_bf16, plan->c_lay,
        &plan->algo,
        (void *)(uintptr_t)g_lt.ws_ptr, g_lt.ws_bytes,
        (void *)(uintptr_t)stream
    );
}

static int32_t run_cublaslt_bf16_exl3(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint32_t m) {
    if (!ensure_cublaslt() || !g_glue.bf16_rot_in || !g_glue.exl3_dequant_bf16) return -6;
    uint64_t x_sz = ((uint64_t)m * (uint64_t)w->k * 2ull + 255ull) & ~255ull;
    uint64_t w_sz = ((uint64_t)w->n * (uint64_t)w->k * 2ull + 255ull) & ~255ull;
    uint64_t sc = ensure_lt_scratch(x_sz + w_sz);
    if (sc == 0) return -4;
    uint64_t x_rot = sc;
    uint64_t w_bf16 = x_rot + x_sz;
    int32_t rc = g_glue.exl3_dequant_bf16(
        (const void *)(uintptr_t)w->trellis, (const void *)(uintptr_t)w->svh,
        (void *)(uintptr_t)w_bf16,
        (int32_t)w->n, (int32_t)w->k, (int32_t)(w->bpw * 2u), (void *)(uintptr_t)stream
    );
    if (rc != 0) return rc;
    rc = g_glue.bf16_rot_in(
        (const void *)(uintptr_t)x_bf16, (const void *)(uintptr_t)w->suh,
        (void *)(uintptr_t)x_rot, (int32_t)m, (int32_t)w->k, (void *)(uintptr_t)stream
    );
    if (rc != 0) return rc;
    return run_cublaslt_bf16_gemm(stream, x_rot, w_bf16, y_bf16, m, w->n, w->k);
}

static void warmup_cublaslt_plans(void) {
    static int warmed = 0;
    if (warmed || !g_drv.initialized) return;
    warmed = 1;
    if (!ensure_cublaslt()) return;
    // Pre-populate common 8K/4K/2K prefill heuristics and trigger cuBLASLt cubin init before request #1.
    static const uint32_t mx_shapes[][3] = {
        {8192u, 8192u, 2048u},
        {8192u, 4096u, 2048u},
        {8192u, 512u,  2048u},
        {8192u, 2048u, 512u},
        {4096u, 8192u, 2048u},
        {4096u, 4096u, 2048u},
        {4096u, 512u,  2048u},
        {4096u, 2048u, 512u},
        {2048u, 8192u, 2048u},
        {2048u, 4096u, 2048u},
        {2048u, 512u,  2048u},
        {2048u, 2048u, 512u},
        {128u,  128u,  128u},
    };
    static const uint32_t bf_shapes[][3] = {
        {8192u, 2048u, 4096u},
        {8192u, 1024u, 2048u},
        {8192u, 640u,  2048u},
        {8192u, 512u,  2048u},
        {8192u, 2048u, 512u},
        {8192u, 32u,   2048u},
        {4096u, 2048u, 4096u},
        {4096u, 1024u, 2048u},
        {4096u, 640u,  2048u},
        {4096u, 512u,  2048u},
        {4096u, 2048u, 512u},
        {4096u, 32u,   2048u},
        {2048u, 8192u, 256u},
        {2048u, 2048u, 256u},
        {2048u, 2048u, 4096u},
        {2048u, 1024u, 2048u},
        {2048u, 640u,  2048u},
        {2048u, 512u,  2048u},
        {2048u, 2048u, 512u},
        {2048u, 32u,   2048u},
        {128u,  128u,  128u},
    };
    for (size_t i = 0; i < sizeof(mx_shapes) / sizeof(mx_shapes[0]); ++i) {
        (void)get_mxfp8_plan(mx_shapes[i][0], mx_shapes[i][1], mx_shapes[i][2], mx_shapes[i][1]);
    }
    for (size_t i = 0; i < sizeof(bf_shapes) / sizeof(bf_shapes[0]); ++i) {
        (void)get_bf16_plan(bf_shapes[i][0], bf_shapes[i][1], bf_shapes[i][2], bf_shapes[i][1]);
    }
    // Pre-allocate prefill workspace (192 MiB) & pinned PLE double-buffers (2x32 MiB) before request #1
    // so cold.8192 round 1 pays zero lazy cuMemAlloc/cuMemHostRegister or unified-memory page-fault overhead.
    uint64_t pf_ws = ensure_prefill_ws(192ull * 1024ull * 1024ull);
    (void)ensure_ple_pin_buf(0, 32ull * 1024ull * 1024ull);
    (void)ensure_ple_pin_buf(1, 32ull * 1024ull * 1024ull);

    // Execute small + large-M (4096 & 8192) BF16 & MXFP8 GEMMs so cuBLASLt prefill cubins are loaded onto the GPU before request #1.
    const uint64_t warm_bytes = 112ull * 1024ull * 1024ull;
    uint64_t sc = ensure_lt_scratch(warm_bytes);
    if (sc != 0) {
        g_drv.cuMemsetD8Async((CUdeviceptr)sc, 0, warm_bytes, NULL);
        (void)run_cublaslt_bf16_gemm(0, sc, sc + 65536u, sc + 131072u, 128u, 128u, 128u);
        (void)run_cublaslt_bf16_gemm(0, sc, sc + 33554432ull, sc + 50331648ull, 4096u, 2048u, 4096u);
        (void)run_cublaslt_bf16_gemm(0, sc, sc + 16777216ull, sc + 20971520ull, 4096u, 640u, 2048u);
        (void)run_cublaslt_bf16_gemm(0, sc, sc + 67108864ull, sc + 83886080ull, 8192u, 2048u, 4096u);
        (void)run_cublaslt_bf16_gemm(0, sc, sc + 33554432ull, sc + 37748736ull, 8192u, 640u, 2048u);
        const uint32_t warm_mx[][3] = {
            {128u,  128u,  128u},
            {4096u, 8192u, 2048u},
            {4096u, 4096u, 2048u},
            {4096u, 512u,  2048u},
            {4096u, 2048u, 512u},
            {8192u, 8192u, 2048u},
            {8192u, 4096u, 2048u},
            {8192u, 512u,  2048u},
            {8192u, 2048u, 512u},
        };
        const void *a_sc = (const void *)(uintptr_t)(sc + 96ull * 1024ull * 1024ull);
        const void *b_sc = (const void *)(uintptr_t)(sc + 104ull * 1024ull * 1024ull);
        g_drv.cuMemsetD8Async((CUdeviceptr)(sc + 96ull * 1024ull * 1024ull), 127, 16ull * 1024ull * 1024ull, NULL);
        for (size_t wi = 0; wi < sizeof(warm_mx) / sizeof(warm_mx[0]); ++wi) {
            uint64_t y_dst = (warm_mx[wi][0] > 4096u && pf_ws != 0) ? pf_ws : (sc + 32ull * 1024ull * 1024ull);
            if (warm_mx[wi][0] > 4096u && pf_ws == 0) continue;
            q4_lt_plan_t *mp = get_mxfp8_plan(warm_mx[wi][0], warm_mx[wi][1], warm_mx[wi][2], warm_mx[wi][1]);
            if (mp && mp->ws_need <= g_lt.ws_bytes) {
                if (g_lt.matmulDescSetAttr(mp->desc, Q4_LT_DESC_A_SCALE_PTR, &a_sc, sizeof(a_sc)) == 0 &&
                    g_lt.matmulDescSetAttr(mp->desc, Q4_LT_DESC_B_SCALE_PTR, &b_sc, sizeof(b_sc)) == 0) {
                    float one = 1.0f, zero = 0.0f;
                    (void)g_lt.matmul(g_lt.handle, mp->desc, &one,
                        (const void *)(uintptr_t)sc, mp->a_lay,
                        (const void *)(uintptr_t)(sc + 16ull * 1024ull * 1024ull), mp->b_lay,
                        &zero, (const void *)(uintptr_t)y_dst, mp->c_lay,
                        (void *)(uintptr_t)y_dst, mp->c_lay,
                        &mp->algo, (void *)(uintptr_t)g_lt.ws_ptr, g_lt.ws_bytes, NULL);
                }
            }
        }
        g_drv.cuStreamSynchronize(NULL);
    }
}

static inline int prefill_dense_exact_mode(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_PREFILL_DENSE_EXACT");
        cached = (e && e[0]) ? atoi(e) : 9;
    }
    return cached;
}

static inline int use_exact_prefill_linear(const q4_exl3_mat_t *w) {
    int mode = prefill_dense_exact_mode();
    if (mode <= 0) return 0;
    if (mode == 1 || mode == 8) return 1;
    // Modes 6/7: keep GDN out_proj & FA2 o_proj (4096->2048) exact EXL3 to avoid E4M3 outlier clipping
    // on gated attention/GDN outputs (clears 16,384-row prefill KL <= 0.021930 at minimal prefill cost).
    if (mode == 6 || mode == 7) return (w->k == 4096u && w->n == 2048u);
    if (mode == 5) return (w->n <= 2048u || w->k <= 512u);
    return 0;
}

static int32_t call_p10_dense_prefill(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint32_t m, uint32_t flags) {
    k_exl3_dense_desc_t d;
    memset(&d, 0, sizeof(d));
    d.x = (const void *)(uintptr_t)x_bf16;
    d.trellis = (const void *)(uintptr_t)w->trellis;
    d.suh = (const void *)(uintptr_t)w->suh;
    d.svh = (const void *)(uintptr_t)w->svh;
    d.y = (void *)(uintptr_t)y_bf16;
    d.m = (int32_t)m;
    d.n = (int32_t)w->n;
    d.k = (int32_t)w->k;
    d.k2 = (int32_t)(w->bpw * 2u);
    d.codebook = 2; // Q4_CB_MUL1
    d.x_dtype = 1;  // BF16
    d.y_dtype = 1;  // BF16
    d.sk = 1;
    d.flags = (flags & ~1u) | 4u; // Q4_FLAG_FUSED_ROT_IN
    uint64_t t0 = prof_begin(stream);
    int32_t rc = g_kern.exl3_dense_decode(&d, (void *)(uintptr_t)stream);
    prof_end(PROF_EXL3_PREFILL, t0, stream, m);
    return rc;
}

// Fast prefill linear projection:
// - Mode 9 (default): Wave-9 hybrid cuBLASLt MXFP8 (N >= 4096) + cuBLASLt BF16 (4096->2048, K/V, shared expert).
// - Mode 10: Wave-9 aggressive cuBLASLt MXFP8 (N >= 4096 or K >= 4096 & N >= 2048) + cuBLASLt BF16 (smaller).
// - Mode 8 (Phase 10 native): exact FP16-TC EXL3 prefill (`k_exl3_dense_prefill_fp16`) for all M > 256 shapes.
// - Mode 7 (Phase 10 hybrid): native FP16-TC EXL3 on 4096->2048 (M > 256), MXFP8 elsewhere.
// - Mode 6 (Sprint 4 baseline): glue FP16-TC `exl3_prefill_tc_k12` on 4096->2048, MXFP8 elsewhere.
static inline int sh_mxfp8_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("Q4_SH_MXFP8");
        cached = (e && e[0]) ? atoi(e) : 1;
    }
    return cached;
}

int32_t q4_cuda_k_exl3_prefill_linear(uint64_t stream, const q4_exl3_mat_t *w, uint64_t x_bf16, uint64_t y_bf16, uint64_t mxfp8_ws, uint64_t mxfp8_ws_bytes, uint64_t split_z, uint64_t counters, uint32_t m, uint32_t flags) {
    if (flags & (1u << 18)) {
        return q4_cuda_k_exl3_dense_decode_typed(stream, w, x_bf16, y_bf16, split_z, counters, m, 1, flags);
    }
    const int mode = prefill_dense_exact_mode();
    if (m > 256u && mode == 11 && !g_in_graph_capture &&
        (w->bpw == 4u || w->bpw == 5u || w->bpw == 6u || w->bpw == 8u) &&
        (w->n & 127u) == 0u && (w->k & 127u) == 0u) {
        int is_sh = (w->n == 512u || w->k == 512u);
        int is_idx = (w->n == 640u && w->k == 2048u);
        int use_native_mx = (w->n >= 4096u || (is_sh && sh_mxfp8_enabled()) || is_idx) &&
                            g_kern.exl3_dense_decode && (w->bpw == 4u || w->bpw == 6u || w->bpw == 8u);
        if (use_native_mx) {
            return call_p10_dense_prefill(stream, w, x_bf16, y_bf16, m, flags);
        }
        if (ensure_cublaslt()) {
            uint64_t t0 = prof_begin(stream);
            int32_t rc = run_cublaslt_bf16_exl3(stream, w, x_bf16, y_bf16, m);
            prof_end(PROF_EXL3_DENSE, t0, stream, m);
            if (rc == 0) return 0;
        }
    }
    if (m > 256u && (mode == 9 || mode == 10) && !g_in_graph_capture &&
        (w->bpw == 4u || w->bpw == 5u || w->bpw == 6u || w->bpw == 8u) &&
        (w->n & 127u) == 0u && (w->k & 127u) == 0u && ensure_cublaslt()) {
        int is_sh = (w->n == 512u || w->k == 512u);
        int use_mx = (w->n >= 4096u) || (is_sh && sh_mxfp8_enabled()) || (mode == 10 && w->k >= 4096u && w->n >= 2048u);
        uint64_t t0 = prof_begin(stream);
        int32_t rc = use_mx ? run_cublaslt_mxfp8_exl3(stream, w, x_bf16, y_bf16, m)
                            : run_cublaslt_bf16_exl3(stream, w, x_bf16, y_bf16, m);
        prof_end(use_mx ? PROF_EXL3_PREFILL : PROF_EXL3_DENSE, t0, stream, m);
        if (rc == 0) return 0;
    }
    if (m > 256u && (mode == 8 || (mode == 7 && use_exact_prefill_linear(w))) &&
        g_kern.exl3_dense_decode && (w->bpw == 4u || w->bpw == 6u || w->bpw == 8u) &&
        (w->n & 127u) == 0u && (w->k & 127u) == 0u) {
        return call_p10_dense_prefill(stream, w, x_bf16, y_bf16, m, flags);
    }
    if (m > 256u && use_exact_prefill_linear(w) && w->bpw == 6u && (w->n & 127u) == 0u && (w->k & 127u) == 0u && g_glue.exl3_prefill_tc_k12) {
        uint64_t xh_bytes = ((uint64_t)m * (uint64_t)w->k * 2u + 255u) & ~255ull;
        uint64_t ws_xh = (xh_bytes <= mxfp8_ws_bytes) ? mxfp8_ws : ensure_prefill_ws(xh_bytes);
        if (ws_xh != 0) {
            uint64_t t0 = prof_begin(stream);
            int32_t rc = g_glue.exl3_prefill_tc_k12(
                (const void *)(uintptr_t)x_bf16,
                (const void *)(uintptr_t)w->trellis,
                (const void *)(uintptr_t)w->suh,
                (const void *)(uintptr_t)w->svh,
                (void *)(uintptr_t)y_bf16,
                (void *)(uintptr_t)ws_xh,
                (int32_t)m, (int32_t)w->n, (int32_t)w->k,
                (void *)(uintptr_t)stream
            );
            prof_end(PROF_EXL3_DENSE, t0, stream, m);
            return rc;
        }
    }
    if (m <= 256u || use_exact_prefill_linear(w) || !g_kern.exl3_dequant_to_mxfp8 || !g_kern.mxfp8_quantize || !g_kern.mxfp8_gemm_prefill) {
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
    uint64_t t0 = prof_begin(stream);
    int32_t rc = q4_cuda_k_exl3_dequant_to_mxfp8(stream, w, &mw, flags);
    if (rc != 0) { prof_end(PROF_EXL3_PREFILL, t0, stream, m); return rc; }
    rc = q4_cuda_k_mxfp8_quantize(stream, x_bf16, w->suh, x_fp8, x_sc, m, w->k, 1u, flags);
    if (rc != 0) { prof_end(PROF_EXL3_PREFILL, t0, stream, m); return rc; }
    rc = q4_cuda_k_mxfp8_gemm_prefill(stream, x_fp8, x_sc, &mw, y_bf16, m, flags);
    prof_end(PROF_EXL3_PREFILL, t0, stream, m);
    return rc;
}

int32_t q4_cuda_k_head_screen_and_rescore(uint64_t stream, const q4_head_screen_t *head, uint64_t x_bf16, uint64_t out_tokens_i32, uint64_t out_scores_f32, uint64_t logits_opt, uint64_t head_scratch, uint32_t m, uint32_t flags) {
    // 0. Optional small-M companion certified 4-bit shadow screen (A/B via Q4_HEAD_GLUE_MAX_M)
    if (m > 0u && m <= head_glue_max_m() && g_glue.head_screen_and_rescore && head->shadow_q4 != 0 && logits_opt == 0) {
        uint64_t t0 = prof_begin(stream);
        const uint32_t slab = 16u;
        for (uint32_t r0 = 0; r0 < m; r0 += slab) {
            uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
            uint64_t x_sl = x_bf16 + (uint64_t)r0 * head->exact_head.k * 2u;
            uint64_t tok_sl = out_tokens_i32 + (uint64_t)r0 * 4u;
            uint64_t sc_sl = out_scores_f32 ? (out_scores_f32 + (uint64_t)r0 * 4u) : 0;
            int32_t rc = g_glue.head_screen_and_rescore(
                (const void *)(uintptr_t)x_sl,
                (const void *)(uintptr_t)head->shadow_q4,
                (const void *)(uintptr_t)head->shadow_sc,
                (const void *)(uintptr_t)head->shadow_zr,
                (const void *)(uintptr_t)head->block_err,
                (const void *)(uintptr_t)head->exact_head.trellis,
                (const void *)(uintptr_t)head->exact_head.suh,
                (const void *)(uintptr_t)head->exact_head.svh,
                (void *)(uintptr_t)head_scratch,
                (void *)(uintptr_t)tok_sl,
                (void *)(uintptr_t)sc_sl,
                (int32_t)rm, (int32_t)head->exact_head.n, (int32_t)head->exact_head.k,
                flags, (void *)(uintptr_t)stream
            );
            if (rc != 0) return rc;
        }
        prof_end(PROF_HEAD, t0, stream, m);
        return 0;
    }

    // 1. Lane 2 Phase 9 certified 4-bit shadow screen + Wide Tensor Core M=1..256 fused exact EXL3-8b rescore
    //    (single pass over 255 MiB shadow head up to M=256: M=1/32/64/128/256 = 1.50/1.76/3.03/4.81/8.49 ms!).
    if (g_kern.head_screen_and_rescore && head->shadow_q4 != 0 && logits_opt == 0 && m > 0u) {
        uint64_t t0 = prof_begin(stream);
        const uint32_t slab = 256u;
        const uint64_t nb = (uint64_t)head->exact_head.n >> 6;
        const uint32_t hflags = (m > slab) ? (flags & ~1u) : flags;
        for (uint32_t r0 = 0; r0 < m; r0 += slab) {
            uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
            uint64_t off = head_scratch;
            uint64_t bmax_sz = ((uint64_t)rm * nb * 4u + 255u) & ~255ull;
            uint64_t bub_sz  = bmax_sz;
            uint64_t rlb_sz  = ((uint64_t)rm * 4u + 255u) & ~255ull;
            uint64_t ub_sz   = (nb * 4u + 255u) & ~255ull;
            uint64_t um_sz   = ub_sz;
            uint64_t d_bmax = off; off += bmax_sz;
            uint64_t d_bub  = off; off += bub_sz;
            uint64_t d_rlb  = off; off += rlb_sz;
            uint64_t d_ub   = off; off += ub_sz;
            uint64_t d_um   = off; off += um_sz;
            uint64_t d_uc   = off;

            k_head_screen_desc_t d;
            memset(&d, 0, sizeof(d));
            d.x = (const void *)(uintptr_t)(x_bf16 + (uint64_t)r0 * head->exact_head.k * 2u);
            d.xh = NULL;
            d.q4_w = (const void *)(uintptr_t)head->shadow_q4;
            d.q4_sc = (const void *)(uintptr_t)head->shadow_sc;
            d.q4_zr = (const void *)(uintptr_t)head->shadow_zr;
            d.block_err = (const void *)(uintptr_t)head->block_err;
            d.exl3_trellis = (const void *)(uintptr_t)head->exact_head.trellis;
            d.exl3_suh = (const void *)(uintptr_t)head->exact_head.suh;
            d.exl3_svh = (const void *)(uintptr_t)head->exact_head.svh;
            d.bmax = (void *)(uintptr_t)d_bmax;
            d.bub = (void *)(uintptr_t)d_bub;
            d.row_lb = (void *)(uintptr_t)d_rlb;
            d.uni_blocks = (void *)(uintptr_t)d_ub;
            d.uni_masks = (void *)(uintptr_t)d_um;
            d.uni_count = (void *)(uintptr_t)d_uc;
            d.logits = NULL;
            d.out_tokens = (void *)(uintptr_t)(out_tokens_i32 + (uint64_t)r0 * 4u);
            d.out_scores = out_scores_f32 ? (void *)(uintptr_t)(out_scores_f32 + (uint64_t)r0 * 4u) : NULL;
            d.m = (int32_t)rm;
            d.v = (int32_t)head->exact_head.n;
            d.k = (int32_t)head->exact_head.k;
            d.min_hot = (int32_t)(head->min_hot > 0u ? head->min_hot : 16u);
            d.max_hot = 16;
            d.flags = hflags;
            int32_t rc = g_kern.head_screen_and_rescore(&d, (void *)(uintptr_t)stream);
            if (rc != 0) return rc;
        }
        prof_end(PROF_HEAD, t0, stream, m);
        return 0;
    }
    // 2. Fallback companion certified 4-bit shadow screen
    if (g_glue.head_screen_and_rescore && head->shadow_q4 != 0 && logits_opt == 0 && m > 0u) {
        uint64_t t0 = prof_begin(stream);
        const uint32_t slab = 16u;
        for (uint32_t r0 = 0; r0 < m; r0 += slab) {
            uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
            uint64_t x_sl = x_bf16 + (uint64_t)r0 * head->exact_head.k * 2u;
            uint64_t tok_sl = out_tokens_i32 + (uint64_t)r0 * 4u;
            uint64_t sc_sl = out_scores_f32 ? (out_scores_f32 + (uint64_t)r0 * 4u) : 0;
            int32_t rc = g_glue.head_screen_and_rescore(
                (const void *)(uintptr_t)x_sl,
                (const void *)(uintptr_t)head->shadow_q4,
                (const void *)(uintptr_t)head->shadow_sc,
                (const void *)(uintptr_t)head->shadow_zr,
                (const void *)(uintptr_t)head->block_err,
                (const void *)(uintptr_t)head->exact_head.trellis,
                (const void *)(uintptr_t)head->exact_head.suh,
                (const void *)(uintptr_t)head->exact_head.svh,
                (void *)(uintptr_t)head_scratch,
                (void *)(uintptr_t)tok_sl,
                (void *)(uintptr_t)sc_sl,
                (int32_t)rm, (int32_t)head->exact_head.n, (int32_t)head->exact_head.k,
                flags, (void *)(uintptr_t)stream
            );
            if (rc != 0) return rc;
        }
        prof_end(PROF_HEAD, t0, stream, m);
        return 0;
    }
    // 2. Fallback to exact EXL3 8-bit FP32 lm_head + deterministic race-free two-stage argmax
    if (g_glue.argmax_f32 && g_kern.exl3_dense_decode && logits_opt == 0) {
        uint64_t v = (uint64_t)head->exact_head.n;
        const uint32_t slab = 16u;
        for (uint32_t r0 = 0; r0 < m; r0 += slab) {
            uint32_t rm = (m - r0 < slab) ? (m - r0) : slab;
            uint64_t x_sl = x_bf16 + (uint64_t)r0 * head->exact_head.k * 2u;
            uint64_t tok_sl = out_tokens_i32 + (uint64_t)r0 * 4u;
            uint64_t sc_sl = out_scores_f32 ? (out_scores_f32 + (uint64_t)r0 * 4u) : 0;
            uint64_t logits_bytes = ((uint64_t)rm * v * 4u + 255u) & ~255ull;
            uint64_t logits_f32 = head_scratch;
            uint64_t part_buf = head_scratch + logits_bytes;
            int32_t rc = q4_cuda_k_exl3_dense_decode_typed(
                stream, &head->exact_head, x_sl, logits_f32, 0, 0, rm, 2 /* Q4_DTYPE_F32 */, flags
            );
            if (rc != 0) return rc;
            rc = g_glue.argmax_f32(
                (const void *)(uintptr_t)logits_f32,
                (void *)(uintptr_t)part_buf,
                (void *)(uintptr_t)tok_sl,
                (void *)(uintptr_t)sc_sl,
                (int32_t)rm, (int32_t)v, (void *)(uintptr_t)stream
            );
            if (rc != 0) return rc;
        }
        return 0;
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

// ---------- Non-Blocking POSIX TCP Poller for Concurrent Multi-Client HTTP Serving ----------

int32_t q4_cuda_net_listen(const uint8_t *host, size_t host_len, uint16_t port, int32_t *out_fd) {
    char chost[128];
    if (host && host_len > 0 && host_len < sizeof(chost)) {
        memcpy(chost, host, host_len);
        chost[host_len] = '\0';
    } else {
        strcpy(chost, "127.0.0.1");
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -errno;
    int yes = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (strcmp(chost, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, chost, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        int err = -errno;
        close(fd);
        return err;
    }
    if (listen(fd, 128) < 0) {
        int err = -errno;
        close(fd);
        return err;
    }
    *out_fd = fd;
    return 0;
}

int32_t q4_cuda_net_accept_nb(int32_t listen_fd, int32_t *out_client_fd) {
    struct sockaddr_in caddr;
    socklen_t clen = sizeof(caddr);
    int cfd = accept(listen_fd, (struct sockaddr *)&caddr, &clen);
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            *out_client_fd = -1;
            return 0;
        }
        *out_client_fd = -1;
        return -errno;
    }
    int fl = fcntl(cfd, F_GETFL, 0);
    if (fl >= 0) (void)fcntl(cfd, F_SETFL, fl | O_NONBLOCK);
    int yes = 1;
    (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    *out_client_fd = cfd;
    return 0;
}

// Returns >= 0 bytes read, -1 on EAGAIN (no data yet), -2 on clean EOF, < -2 on error.
int32_t q4_cuda_net_recv_nb(int32_t fd, uint8_t *buf, size_t cap, int32_t *out_n) {
    ssize_t n = recv(fd, buf, cap, 0);
    if (n > 0) {
        *out_n = (int32_t)n;
        return 0;
    }
    if (n == 0) {
        *out_n = -2;
        return 0;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        *out_n = -1;
        return 0;
    }
    *out_n = -3;
    return -errno;
}

int32_t q4_cuda_net_send_all(int32_t fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, 5000);
            if (pr <= 0) return -ETIMEDOUT;
            continue;
        }
        return -errno;
    }
    return 0;
}

int32_t q4_cuda_net_poll(const int32_t *fds, size_t nfds, int32_t timeout_ms, int32_t *out_ready) {
    if (nfds == 0) {
        *out_ready = 0;
        return 0;
    }
    struct pollfd pfds[128];
    size_t n = (nfds > 128) ? 128 : nfds;
    for (size_t i = 0; i < n; ++i) {
        pfds[i].fd = fds[i];
        pfds[i].events = POLLIN;
        pfds[i].revents = 0;
    }
    int r = poll(pfds, (nfds_t)n, timeout_ms);
    if (r < 0) {
        if (errno == EINTR) { *out_ready = 0; return 0; }
        *out_ready = 0;
        return -errno;
    }
    *out_ready = r;
    return 0;
}

int32_t q4_cuda_net_close(int32_t fd) {
    if (fd >= 0) close(fd);
    return 0;
}
