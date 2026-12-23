#include "q4_common.cuh"
#include <algorithm>

namespace q4 {
thread_local cudaError_t g_last_cuda_err = cudaSuccess;
}

using namespace q4;

static inline uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

extern "C" {

uint32_t q4_abi_version(void) {
    return Q4_KERNEL_ABI_VERSION;
}

int32_t q4_last_cuda_error(void) {
    return static_cast<int32_t>(g_last_cuda_err);
}

const char* q4_status_str(int32_t status) {
    switch (status) {
        case Q4_OK:                  return "Q4_OK";
        case Q4_ERR_INVALID_ARG:     return "Q4_ERR_INVALID_ARG";
        case Q4_ERR_UNSUPPORTED:     return "Q4_ERR_UNSUPPORTED";
        case Q4_ERR_CUDA:            return cudaGetErrorString(g_last_cuda_err);
        case Q4_ERR_WORKSPACE_SMALL: return "Q4_ERR_WORKSPACE_SMALL";
        case Q4_ERR_ALIGNMENT:       return "Q4_ERR_ALIGNMENT";
        case Q4_ERR_NOT_READY:       return "Q4_ERR_NOT_READY";
        default:                     return "Q4_ERR_UNKNOWN";
    }
}

int32_t q4_cuda_device_info(int32_t device_id, Q4DeviceInfo* out_info) {
    if (!out_info) return Q4_ERR_INVALID_ARG;
    cudaDeviceProp prop{};
    if (check_cuda(cudaGetDeviceProperties(&prop, device_id)) != Q4_OK) return Q4_ERR_CUDA;
    size_t free_b = 0, total_b = 0;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(device_id);
    cudaMemGetInfo(&free_b, &total_b);
    cudaSetDevice(prev);

    out_info->device_id = device_id;
    out_info->sm_major = prop.major;
    out_info->sm_minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    out_info->l2_cache_bytes = prop.l2CacheSize;
    out_info->max_smem_per_block = static_cast<int32_t>(prop.sharedMemPerBlockOptin);
    out_info->supports_pdl = (prop.major >= 9) ? 1 : 0;
    out_info->supports_mxfp8 = (prop.major >= 12) ? 1 : 0;
    out_info->total_mem_bytes = static_cast<uint64_t>(total_b);
    out_info->free_mem_bytes = static_cast<uint64_t>(free_b);
    return Q4_OK;
}

int32_t q4_cuda_set_device(int32_t device_id) {
    return check_cuda(cudaSetDevice(device_id));
}

int32_t q4_cuda_malloc(void** out_ptr, uint64_t bytes) {
    if (!out_ptr) return Q4_ERR_INVALID_ARG;
    *out_ptr = nullptr;
    return check_cuda(cudaMalloc(out_ptr, static_cast<size_t>(bytes)));
}

int32_t q4_cuda_malloc_managed(void** out_ptr, uint64_t bytes) {
    if (!out_ptr) return Q4_ERR_INVALID_ARG;
    *out_ptr = nullptr;
    return check_cuda(cudaMallocManaged(out_ptr, static_cast<size_t>(bytes)));
}

int32_t q4_cuda_malloc_host(void** out_ptr, uint64_t bytes) {
    if (!out_ptr) return Q4_ERR_INVALID_ARG;
    *out_ptr = nullptr;
    return check_cuda(cudaMallocHost(out_ptr, static_cast<size_t>(bytes)));
}

int32_t q4_cuda_free(void* ptr) {
    if (!ptr) return Q4_OK;
    return check_cuda(cudaFree(ptr));
}

int32_t q4_cuda_free_host(void* ptr) {
    if (!ptr) return Q4_OK;
    return check_cuda(cudaFreeHost(ptr));
}

int32_t q4_cuda_memset_async(void* ptr, int32_t value, uint64_t bytes, Q4Stream stream) {
    return check_cuda(cudaMemsetAsync(ptr, value, static_cast<size_t>(bytes), static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_memcpy_h2d_async(void* dst, const void* src, uint64_t bytes, Q4Stream stream) {
    return check_cuda(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_memcpy_d2h_async(void* dst, const void* src, uint64_t bytes, Q4Stream stream) {
    return check_cuda(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_memcpy_d2d_async(void* dst, const void* src, uint64_t bytes, Q4Stream stream) {
    return check_cuda(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_stream_create(Q4Stream* out_stream) {
    if (!out_stream) return Q4_ERR_INVALID_ARG;
    cudaStream_t s = nullptr;
    int32_t rc = check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out_stream = static_cast<Q4Stream>(s);
    return rc;
}

int32_t q4_cuda_stream_destroy(Q4Stream stream) {
    if (!stream) return Q4_OK;
    return check_cuda(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_stream_sync(Q4Stream stream) {
    return check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_event_create(Q4Event* out_event) {
    if (!out_event) return Q4_ERR_INVALID_ARG;
    cudaEvent_t ev = nullptr;
    int32_t rc = check_cuda(cudaEventCreate(&ev));
    *out_event = static_cast<Q4Event>(ev);
    return rc;
}

int32_t q4_cuda_event_destroy(Q4Event event) {
    if (!event) return Q4_OK;
    return check_cuda(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
}

int32_t q4_cuda_event_record(Q4Event event, Q4Stream stream) {
    return check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_event_sync(Q4Event event) {
    return check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(event)));
}

int32_t q4_cuda_event_elapsed_ms(float* out_ms, Q4Event start_ev, Q4Event end_ev) {
    if (!out_ms) return Q4_ERR_INVALID_ARG;
    return check_cuda(cudaEventElapsedTime(out_ms, static_cast<cudaEvent_t>(start_ev), static_cast<cudaEvent_t>(end_ev)));
}

int32_t q4_cuda_graph_begin_capture(Q4Stream stream) {
    return check_cuda(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
}

int32_t q4_cuda_graph_end_capture(Q4Stream stream, Q4Graph* out_graph) {
    if (!out_graph) return Q4_ERR_INVALID_ARG;
    cudaGraph_t g = nullptr;
    int32_t rc = check_cuda(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &g));
    *out_graph = static_cast<Q4Graph>(g);
    return rc;
}

int32_t q4_cuda_graph_instantiate(Q4Graph graph, Q4GraphExec* out_exec) {
    if (!out_exec) return Q4_ERR_INVALID_ARG;
    cudaGraphExec_t e = nullptr;
    int32_t rc = check_cuda(cudaGraphInstantiate(&e, static_cast<cudaGraph_t>(graph), 0));
    *out_exec = static_cast<Q4GraphExec>(e);
    return rc;
}

int32_t q4_cuda_graph_launch(Q4GraphExec exec, Q4Stream stream) {
    return check_cuda(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

int32_t q4_cuda_graph_exec_destroy(Q4GraphExec exec) {
    if (!exec) return Q4_OK;
    return check_cuda(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

int32_t q4_cuda_graph_destroy(Q4Graph graph) {
    if (!graph) return Q4_OK;
    return check_cuda(cudaGraphDestroy(static_cast<cudaGraph_t>(graph)));
}

int32_t q4_workspace_query(int32_t max_decode_rows, int32_t max_prefill_rows, Q4WorkspaceReq* out_req) {
    if (!out_req || max_decode_rows <= 0 || max_prefill_rows < 0) return Q4_ERR_INVALID_ARG;
    const uint64_t md = static_cast<uint64_t>(max_decode_rows);
    const uint64_t mp = static_cast<uint64_t>(std::max(max_decode_rows, max_prefill_rows));

    // Split-K partials (max SK=12, N=8192, F32) + MoE gate/up scratch + counters
    const uint64_t split_z = align256(12ull * md * Q4_HC_WIDTH * sizeof(float));
    const uint64_t counters = align256(4096ull * sizeof(int32_t));
    const uint64_t scratch = split_z + counters;

    // MXFP8 activations: [mp, 8192] E4M3 + [mp, 256] UE8M0 + routed [mp * 8, 512]
    const uint64_t mxfp8_act = align256(mp * Q4_HC_WIDTH) + align256(mp * (Q4_HC_WIDTH / 32)) +
                               align256(mp * Q4_TOP_K * Q4_MOE_INTER) + align256(mp * Q4_TOP_K * (Q4_MOE_INTER / 32));

    // Certified Head Screen: bmax[md, 3880] + bub[md, 3880] + row_lb[md] + uni[3880]*2 + ucount
    const uint64_t head_screen = align256(md * Q4_HEAD_NBLOCKS * sizeof(float)) * 2 +
                                 align256(md * sizeof(float)) +
                                 align256(Q4_HEAD_NBLOCKS * sizeof(uint32_t)) * 2 + 256ull;

    // GDN WY prefill: Q_f16[mp, 2048] + K_f16[mp, 2048] + A_f16[mp, 64] + QKg_f16[mp, 64] + lg/beta + sub_buf + sync
    const uint64_t nchunks = (mp + 63ull) / 64ull;
    const uint64_t gdn_wy = align256(mp * Q4_GDN_NK * Q4_GDN_DK * sizeof(half)) * 2 +
                            align256(nchunks * Q4_GDN_NV * 64ull * 64ull * sizeof(half)) * 2 +
                            align256(mp * Q4_GDN_NV * sizeof(float)) * 2 +
                            align256(Q4_GDN_NV * 4ull * 64ull * sizeof(float)) +
                            align256(Q4_GDN_NV * 4ull * sizeof(uint32_t));

    out_req->scratch_bytes = scratch;
    out_req->mxfp8_act_bytes = mxfp8_act;
    out_req->head_screen_bytes = head_screen;
    out_req->gdn_wy_bytes = gdn_wy;
    out_req->total_bytes = scratch + mxfp8_act + head_screen + gdn_wy;
    return Q4_OK;
}

}  // extern "C"
