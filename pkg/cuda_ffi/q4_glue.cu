// Companion Qwen4-35B-A3B exact glue kernels for qwen4-blood-spark (Lane 1, pkg/cuda_ffi/).
// Compiled on GB10 to pkg/cuda_ffi/libq4_glue.so (-O3 -arch=sm_121a --ptxas-options=-v, 0 B spills)
// and auto-loaded by cuda_shim.c alongside Lane 2's libq4_kernels.so.
//
// Provides exact Qwen4 math where Lane 2's ABI v1 kernels diverge or leave glue to the caller:
//   1. q4g_embed_expand4       : ExpandStreams (embed[tok] broadcast to 4 HC streams [M, 4, D])
//   2. q4g_hc_gated_up_mix     : Exact GatedResidual up-mix (w = sigmoid(act @ W_up^T),
//                                mixed = 0.25 * sum_s(w[s] * rmsnorm_s(H[s]) * hc_norm[s]))
//   3. q4g_hc_down_exact       : Exact per-stream RMSNorm + W_down/W_inject for arbitrary M (prefill)
//   4. q4g_hc_apply_inject     : Exact GatedResidual apply (H[s] += 2 * sigmoid(inj[s]) * y)
//   5. q4g_hc_stream_mean      : 4-stream mean collapse for DFlash2 hidden taps [M, 2048]
//   6. q4g_f16_matvec_bf16     : Small BF16 x F16^T -> BF16 GEMV/GEMM (GDN a/b, shared gate, PLE proj)
//   7. q4g_gdn_decode_sigmoid  : Exact Qwen4 GDN recurrent step with SIGMOID output gate + ReplaySSM
//   8. q4g_full_attn_qkv_prep  : Fused de-interleave Q/Q_gate + QK-Norm + NeoX partial RoPE + paged KV scatter
//   9. q4g_attn_decode_gqa_dyn : CUDA-Graph-safe paged GQA decode reading seq_len = pos_ids[m-1] + 1 from device
//  10. q4g_kv_gather_paged     : Gather paged K/V [0..S) to contiguous scratch for union4 prefill
//  11. q4g_swiglu_mul          : silu(gate) * up for MoE shared expert
//  12. q4g_shared_expert_accum : y += sigmoid(shared_gate) * shared_out
//  13. q4g_ple_apply           : Exact Qwen4 PLE layer (grouped RMSNorm, signed-sqrt gate, dilated conv1d d=3, k=4)
//  14. q4g_attn_prefill_paged  : Exact causal paged GQA prefill (fallback/exact verification)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

#define Q4G_FLAG_PDL        1u
#define Q4G_FLAG_EVICT      2u
#define Q4G_FLAG_REPLAY_SSM 16u
#define Q4G_FLAG_CAUSAL     128u
#define Q4G_FLAG_SSM_BF16     256u
#define Q4G_FLAG_SSM_FP16     (1u << 18)
#define Q4G_FLAG_SSM_BF16_P10 (1u << 19)

namespace q4g {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    float ex, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + ex));
    return r;
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

__device__ __forceinline__ float fast_softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + ex2_approx_f32(x * 1.4426950408889634f));
}

__device__ __forceinline__ float fast_decay_f32(float alog_h, float a_val, float dtb_h) {
    constexpr float LOG2E = 1.4426950408889634f;
    return ex2_approx_f32(-ex2_approx_f32(alog_h * LOG2E) * fast_softplus_f32(a_val + dtb_h) * LOG2E);
}

__device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol = 0;
#if __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ uint16_t ld_u16_pdl(const void* p) {
    uint16_t v;
    asm volatile("ld.global.ca.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_pdl(const void* p) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_v2_pdl(const void* p) {
    uint2 v;
    asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_v4_pdl(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t bf162_to_f162_clamped_u32(uint32_t bf2_u) {
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2_u));
    const half2 hp = __floats2half2_rn(
        fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
        fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
    return *reinterpret_cast<const uint32_t*>(&hp);
}

template <typename KernelFn, typename... Args>
static inline int32_t q4g_launch_pdl(KernelFn kernel, dim3 grid, dim3 block, size_t smem,
                                     cudaStream_t st, uint32_t flags, Args... args) {
    if (flags & Q4G_FLAG_PDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = st;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return (cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess) ? 0 : -1;
    }
    kernel<<<grid, block, smem, st>>>(args...);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__device__ __forceinline__ uint4 ld_v4_evict(const void* ptr, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint2 ld_v2_evict(const void* ptr, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ float4 ld_f4_evict(const void* ptr, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const float4*>(ptr));
#endif
}

__device__ __forceinline__ void st_cs_f4(float4* ptr, float4 v) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_cs_u2(uint2* ptr, uint2 v) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void load_ssm_row4(const float* ssm_state, size_t elem_off, uint32_t flags, uint64_t pol, float out[4]) {
    if (flags & Q4G_FLAG_SSM_FP16) {
        const half* hp = reinterpret_cast<const half*>(ssm_state) + elem_off;
        const uint2 u = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(hp, pol)
                                                 : __ldg(reinterpret_cast<const uint2*>(hp));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else if (flags & (Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) {
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(ssm_state) + elem_off;
        const uint2 u = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(bp, pol)
                                                 : __ldg(reinterpret_cast<const uint2*>(bp));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        const float* sp_ptr = ssm_state + elem_off;
        const float4 u = (flags & Q4G_FLAG_EVICT) ? ld_f4_evict(sp_ptr, pol)
                                                  : __ldg(reinterpret_cast<const float4*>(sp_ptr));
        out[0] = u.x; out[1] = u.y; out[2] = u.z; out[3] = u.w;
    }
}

__device__ __forceinline__ void store_ssm_row4(float* ssm_state, size_t elem_off, uint32_t flags, const float in[4]) {
    if (flags & Q4G_FLAG_SSM_FP16) {
        const half2 h0 = __floats2half2_rn(fminf(fmaxf(in[0], -65504.0f), 65504.0f),
                                           fminf(fmaxf(in[1], -65504.0f), 65504.0f));
        const half2 h1 = __floats2half2_rn(fminf(fmaxf(in[2], -65504.0f), 65504.0f),
                                           fminf(fmaxf(in[3], -65504.0f), 65504.0f));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        half* hp = reinterpret_cast<half*>(ssm_state) + elem_off;
        st_cs_u2(reinterpret_cast<uint2*>(hp), u);
    } else if (flags & (Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(ssm_state) + elem_off;
        st_cs_u2(reinterpret_cast<uint2*>(bp), u);
    } else {
        st_cs_f4(reinterpret_cast<float4*>(ssm_state + elem_off),
                 make_float4(in[0], in[1], in[2], in[3]));
    }
}

__device__ __forceinline__ void round_ssm_row4_bf16(uint32_t flags, float s[4]) {
    if (flags & Q4G_FLAG_SSM_FP16) {
        const float2 f0 = __half22float2(__floats2half2_rn(fminf(fmaxf(s[0], -65504.0f), 65504.0f),
                                                           fminf(fmaxf(s[1], -65504.0f), 65504.0f)));
        const float2 f1 = __half22float2(__floats2half2_rn(fminf(fmaxf(s[2], -65504.0f), 65504.0f),
                                                           fminf(fmaxf(s[3], -65504.0f), 65504.0f)));
        s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
    } else if (flags & (Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) {
        const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(s[0], s[1]));
        const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(s[2], s[3]));
        s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
    }
}

__device__ __forceinline__ void load_ssm_row8(const float* ssm_state, size_t elem_off, uint32_t flags, uint64_t pol, float out[8]) {
    if (flags & Q4G_FLAG_SSM_FP16) {
        const half* hp = reinterpret_cast<const half*>(ssm_state) + elem_off;
        const uint4 u = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(hp, pol)
                                                 : __ldg(reinterpret_cast<const uint4*>(hp));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else {
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(ssm_state) + elem_off;
        const uint4 u = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(bp, pol)
                                                 : __ldg(reinterpret_cast<const uint4*>(bp));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    }
}

__device__ __forceinline__ void store_ssm_row8(float* ssm_state, size_t elem_off, uint32_t flags, const float in[8]) {
    if (flags & Q4G_FLAG_SSM_FP16) {
        const half2 h0 = __floats2half2_rn(fminf(fmaxf(in[0], -65504.0f), 65504.0f),
                                           fminf(fmaxf(in[1], -65504.0f), 65504.0f));
        const half2 h1 = __floats2half2_rn(fminf(fmaxf(in[2], -65504.0f), 65504.0f),
                                           fminf(fmaxf(in[3], -65504.0f), 65504.0f));
        const half2 h2 = __floats2half2_rn(fminf(fmaxf(in[4], -65504.0f), 65504.0f),
                                           fminf(fmaxf(in[5], -65504.0f), 65504.0f));
        const half2 h3 = __floats2half2_rn(fminf(fmaxf(in[6], -65504.0f), 65504.0f),
                                           fminf(fmaxf(in[7], -65504.0f), 65504.0f));
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        u.z = *reinterpret_cast<const uint32_t*>(&h2);
        u.w = *reinterpret_cast<const uint32_t*>(&h3);
        st_cs_u4(reinterpret_cast<uint4*>(reinterpret_cast<half*>(ssm_state) + elem_off), u);
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
        uint4 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        u.z = *reinterpret_cast<const uint32_t*>(&b2);
        u.w = *reinterpret_cast<const uint32_t*>(&b3);
        st_cs_u4(reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(ssm_state) + elem_off), u);
    }
}

__device__ __forceinline__ void round_ssm_row8(uint32_t flags, float s[8]) {
    if (flags & Q4G_FLAG_SSM_FP16) {
        const float2 f0 = __half22float2(__floats2half2_rn(fminf(fmaxf(s[0], -65504.0f), 65504.0f),
                                                           fminf(fmaxf(s[1], -65504.0f), 65504.0f)));
        const float2 f1 = __half22float2(__floats2half2_rn(fminf(fmaxf(s[2], -65504.0f), 65504.0f),
                                                           fminf(fmaxf(s[3], -65504.0f), 65504.0f)));
        const float2 f2 = __half22float2(__floats2half2_rn(fminf(fmaxf(s[4], -65504.0f), 65504.0f),
                                                           fminf(fmaxf(s[5], -65504.0f), 65504.0f)));
        const float2 f3 = __half22float2(__floats2half2_rn(fminf(fmaxf(s[6], -65504.0f), 65504.0f),
                                                           fminf(fmaxf(s[7], -65504.0f), 65504.0f)));
        s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
        s[4] = f2.x; s[5] = f2.y; s[6] = f3.x; s[7] = f3.y;
    } else if (flags & (Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) {
        const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(s[0], s[1]));
        const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(s[2], s[3]));
        const float2 f2 = __bfloat1622float2(__floats2bfloat162_rn(s[4], s[5]));
        const float2 f3 = __bfloat1622float2(__floats2bfloat162_rn(s[6], s[7]));
        s[0] = f0.x; s[1] = f0.y; s[2] = f1.x; s[3] = f1.y;
        s[4] = f2.x; s[5] = f2.y; s[6] = f3.x; s[7] = f3.y;
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16_g(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16_m16n8k16_m8_g(float (&d)[2], uint32_t a0, uint32_t a2, const uint32_t (&b)[2]) {
    float d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t smem_ptr_g(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_g(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_ptr_g(dst)), "l"(src));
}

__device__ __forceinline__ void cp16z_g(void* dst, const void* src, bool ok) {
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_ptr_g(dst)), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_commit_g() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait_g() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix4_g(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_ptr_g(p)));
}

__device__ __forceinline__ void ldmatrix4_trans_g(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_ptr_g(p)));
}

__device__ __forceinline__ void load4_bf16_g(const __nv_bfloat16* p, size_t idx, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p + idx);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void store4_f16_g(half* p, size_t idx, const float (&v)[4]) {
    const half2 a = __floats2half2_rn(v[0], v[1]);
    const half2 b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p + idx) = u;
}

__device__ __forceinline__ int imin_g(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax_g(int a, int b) { return a > b ? a : b; }

// ============================================================================
// 1. ExpandStreams: embed_tokens[tok] -> H[row, 0..3, 0..D-1]
// ============================================================================
__global__ void __launch_bounds__(256)
k_embed_expand4(const __nv_bfloat16* __restrict__ table,
                const int32_t* __restrict__ ids,
                __nv_bfloat16* __restrict__ h_out,
                int m, int d, int vocab) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = ids[row];
    if (tok < 0 || tok >= vocab) return;
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<size_t>(tok) * d);
    const int vec_d = d >> 3;  // 8 BF16s per uint4
    for (int i = tid; i < vec_d; i += 256) {
        const uint4 v = src[i];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4* dst = reinterpret_cast<uint4*>(h_out + (static_cast<size_t>(row) * 4 + s) * d);
            dst[i] = v;
        }
    }
}

// ============================================================================
// 2. Exact GatedResidual Up-Mix
//    normed[r, s, d] = H[r, s, d] * rinv[r, s] * hc_norm_f32[s*D + d]
//    w[r, s, d]      = sigmoid(dot(act[r, 0..255], W_up[s*D + d, 0..255]))
//    x_out[r, d]     = 0.25 * sum_{s=0..3} (w[r, s, d] * normed[r, s, d])
//
// Pass 2A: per-(row, stream) RMSNorm rinv[m, 4] (1 warp per stream!)
// Pass 2B: Grid (D/32, ceil(M/8)), 128 threads (warp s = stream s, lane = col in 0..31)
// ============================================================================
__global__ void __launch_bounds__(128)
k_hc_stream_rinv(const __nv_bfloat16* __restrict__ h_in,
                 float* __restrict__ rinv_out,
                 int m, int d, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3 -> stream s
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* hp = h_in + (static_cast<size_t>(row) * 4 + warp) * d;
    float ss = 0.0f;
    for (int idx = lane * 8; idx < d; idx += 32 * 8) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(hp + idx));
        const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
            ss = __fmaf_rn(f2.x, f2.x, ss);
            ss = __fmaf_rn(f2.y, f2.y, ss);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) {
        rinv_out[static_cast<size_t>(row) * 4 + warp] = rsqrtf(ss / static_cast<float>(d) + eps);
    }
}

// 0-ULP bit-exact fused H += 2*sigmoid(inj_prev)*y_prev + per-(row, stream) RMSNorm rinv[m, 4]
__global__ void __launch_bounds__(128)
k_hc_inject_and_rinv(__nv_bfloat16* __restrict__ h_inout,
                     const __nv_bfloat16* __restrict__ y_prev,
                     const __nv_bfloat16* __restrict__ inj_prev,
                     float* __restrict__ rinv_out,
                     int m, int d, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3 -> stream s
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float post = 2.0f * sigmoid_f32(__bfloat162float(__ldg(inj_prev + static_cast<size_t>(row) * 4 + warp)));
    __nv_bfloat16* hp = h_inout + (static_cast<size_t>(row) * 4 + warp) * d;
    const __nv_bfloat16* yp = y_prev + static_cast<size_t>(row) * d;
    float ss = 0.0f;
    for (int idx = lane * 8; idx < d; idx += 32 * 8) {
        const uint4 hu = __ldg(reinterpret_cast<const uint4*>(hp + idx));
        const uint4 yu = __ldg(reinterpret_cast<const uint4*>(yp + idx));
        const uint32_t hraw[4] = {hu.x, hu.y, hu.z, hu.w};
        const uint32_t yraw[4] = {yu.x, yu.y, yu.z, yu.w};
        uint32_t oraw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw[j]));
            const float2 yf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw[j]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                __fmaf_rn(post, yf.x, hf.x),
                __fmaf_rn(post, yf.y, hf.y));
            oraw[j] = *reinterpret_cast<const uint32_t*>(&o);
            const float2 f2 = __bfloat1622float2(o);
            ss = __fmaf_rn(f2.x, f2.x, ss);
            ss = __fmaf_rn(f2.y, f2.y, ss);
        }
        *reinterpret_cast<uint4*>(hp + idx) = make_uint4(oraw[0], oraw[1], oraw[2], oraw[3]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) {
        rinv_out[static_cast<size_t>(row) * 4 + warp] = rsqrtf(ss / static_cast<float>(d) + eps);
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 6)
k_hc_gated_up_mix(const __nv_bfloat16* __restrict__ h_in,
                  const float* __restrict__ rinv_in,
                  const float* __restrict__ hc_norm_f32,
                  const uint8_t* __restrict__ w_up_fp8,
                  const uint8_t* __restrict__ w_up_sc,
                  const __nv_bfloat16* __restrict__ act_in,
                  __nv_bfloat16* __restrict__ x_out,
                  int m, int d, int low, uint32_t flags) {
    // Grid: (d/2, ceil(m / MAX_M)), Block: 128 threads (4 warps = 4 HC streams, 2 cols/CTA -> 1024 CTAs!).
    const int col0 = static_cast<int>(blockIdx.x) * 2;
    const int r0 = static_cast<int>(blockIdx.y) * MAX_M;
    const int rn = (m - r0 < MAX_M) ? (m - r0) : MAX_M;
    if (col0 >= d || rn <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;

    const int row_w0 = s * d + col0;
    const int n64 = row_w0 >> 6;
    const int n_loc0 = row_w0 & 63;
    const int kg = low >> 6;
    const int kb = lane >> 3;
    const int sub = (lane >> 2) & 1;
    const int off8 = (lane & 7) * 8;

    const size_t tile_idx = static_cast<size_t>(n64) * kg + kb;
    const uint8_t* wp_base = w_up_fp8 + tile_idx * 4096 + off8;
    const uint8_t* sp_base = w_up_sc + tile_idx * 128 + sub;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;
    const int k_base = lane * 8;

    __shared__ float part_s[4][2][MAX_M];

    if constexpr (MAX_M == 1) {
        const uint4 au = __ldg(reinterpret_cast<const uint4*>(
            act_in + static_cast<size_t>(r0) * low + k_base));
        const uint32_t aw[4] = {au.x, au.y, au.z, au.w};
        float av[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
            av[2 * j + 0] = a2.x;
            av[2 * j + 1] = a2.y;
        }
        const float rinv_s = (lane == 0) ? __ldg(rinv_in + static_cast<size_t>(r0) * 4 + s) : 0.0f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int n_loc = n_loc0 + c;
            const uint8_t* wp = wp_base + n_loc * 64;
            const uint8_t* sp = sp_base + n_loc * 2;
            const uint2 w2 = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(wp, pol)
                                                      : __ldg(reinterpret_cast<const uint2*>(wp));
            const float wsc = ue8m0_to_f32(__ldg(sp));
            const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x & 0xFFFFu), __NV_E4M3));
            const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x >> 16), __NV_E4M3));
            const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y & 0xFFFFu), __NV_E4M3));
            const float2 f3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y >> 16), __NV_E4M3));
            float sum = 0.0f;
            sum = __fmaf_rn(av[0], f0.x * wsc, sum);
            sum = __fmaf_rn(av[1], f0.y * wsc, sum);
            sum = __fmaf_rn(av[2], f1.x * wsc, sum);
            sum = __fmaf_rn(av[3], f1.y * wsc, sum);
            sum = __fmaf_rn(av[4], f2.x * wsc, sum);
            sum = __fmaf_rn(av[5], f2.y * wsc, sum);
            sum = __fmaf_rn(av[6], f3.x * wsc, sum);
            sum = __fmaf_rn(av[7], f3.y * wsc, sum);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) {
                const int row_w = row_w0 + c;
                const float nw = __ldg(hc_norm_f32 + row_w);
                const float h_val = __bfloat162float(__ldg(h_in + static_cast<size_t>(r0) * (4 * d) + row_w));
                part_s[s][c][0] = sigmoid_f32(sum) * (h_val * rinv_s * nw);
            }
        }
        __syncthreads();
        if (tid < 2) {
            const float mixed = 0.25f * (part_s[0][tid][0] + part_s[1][tid][0] +
                                         part_s[2][tid][0] + part_s[3][tid][0]);
            x_out[static_cast<size_t>(r0) * d + col0 + tid] = __float2bfloat16_rn(mixed);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int n_loc = n_loc0 + c;
            const uint8_t* wp = wp_base + n_loc * 64;
            const uint8_t* sp = sp_base + n_loc * 2;
            const uint2 w2 = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(wp, pol)
                                                      : __ldg(reinterpret_cast<const uint2*>(wp));
            const float wsc = ue8m0_to_f32(__ldg(sp));
            float wv[8];
            {
                const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x & 0xFFFFu), __NV_E4M3));
                const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x >> 16), __NV_E4M3));
                const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y & 0xFFFFu), __NV_E4M3));
                const float2 f3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y >> 16), __NV_E4M3));
                wv[0] = f0.x * wsc; wv[1] = f0.y * wsc;
                wv[2] = f1.x * wsc; wv[3] = f1.y * wsc;
                wv[4] = f2.x * wsc; wv[5] = f2.y * wsc;
                wv[6] = f3.x * wsc; wv[7] = f3.y * wsc;
            }
            const int row_w = row_w0 + c;
            const float nw = (lane == 0) ? __ldg(hc_norm_f32 + row_w) : 0.0f;
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < rn) {
                    const uint4 au = __ldg(reinterpret_cast<const uint4*>(
                        act_in + static_cast<size_t>(r0 + r) * low + k_base));
                    const uint32_t aw[4] = {au.x, au.y, au.z, au.w};
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
                        sum = __fmaf_rn(a2.x, wv[2 * j + 0], sum);
                        sum = __fmaf_rn(a2.y, wv[2 * j + 1], sum);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
                    if (lane == 0) {
                        const float h_val = __bfloat162float(__ldg(
                            h_in + static_cast<size_t>(r0 + r) * (4 * d) + row_w));
                        const float normed = h_val * __ldg(rinv_in + static_cast<size_t>(r0 + r) * 4 + s) * nw;
                        part_s[s][c][r] = sigmoid_f32(sum) * normed;
                    }
                }
            }
        }
        __syncthreads();
        if (tid < 2 * rn) {
            const int r = tid >> 1;
            const int c = tid & 1;
            const float mixed = 0.25f * (part_s[0][c][r] + part_s[1][c][r] +
                                         part_s[2][c][r] + part_s[3][c][r]);
            x_out[static_cast<size_t>(r0 + r) * d + col0 + c] = __float2bfloat16_rn(mixed);
        }
    }
}

// ============================================================================
// 3. Exact 4-Stream Per-Stream RMSNorm for Prefill HC Down (M > 16)
//    Writes h_normed[r, s, d] = H[r, s, d] * rinv[r, s] * hc_norm_f32[s*D + d]
//    and splits GEMM output [M, n_down] -> silu(act[M, 256]) + raw(inj[M, 4])
// ============================================================================
__global__ void __launch_bounds__(256)
k_hc_norm_4stream(const __nv_bfloat16* __restrict__ h_in,
                  const float* __restrict__ rinv_in,
                  const float* __restrict__ hc_norm_f32,
                  __nv_bfloat16* __restrict__ h_normed_out,
                  int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int total = 4 * d;
    for (int idx = tid * 4; idx < total; idx += 256 * 4) {
        const int s = idx / d;
        const float rinv = __ldg(rinv_in + static_cast<size_t>(row) * 4 + s);
        const size_t off = static_cast<size_t>(row) * total + idx;
        const float4 nw = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + idx));
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(h_in + off);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(h_in + off + 2);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * rinv * nw.x, f0.y * rinv * nw.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * rinv * nw.z, f1.y * rinv * nw.w);
        *reinterpret_cast<__nv_bfloat162*>(h_normed_out + off) = o0;
        *reinterpret_cast<__nv_bfloat162*>(h_normed_out + off + 2) = o1;
    }
}

__global__ void __launch_bounds__(256)
k_hc_split_act_inj(const __nv_bfloat16* __restrict__ raw_down,
                   __nv_bfloat16* __restrict__ act_out,
                   __nv_bfloat16* __restrict__ inj_out,
                   int m, int n_down, int n_stride, int low) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid; c < n_down; c += 256) {
        const float v = __bfloat162float(raw_down[static_cast<size_t>(row) * n_stride + c]);
        if (c < low) {
            act_out[static_cast<size_t>(row) * low + c] = __float2bfloat16_rn(silu_f32(v));
        } else if (inj_out) {
            inj_out[static_cast<size_t>(row) * (n_down - low) + (c - low)] = __float2bfloat16_rn(v);
        }
    }
}

// Zero-materialization Fused Tensor Core HC Up-Mix for Prefill (M > 256, low == 256, D % 64 == 0):
// BM=128, BN=64 (8 warps 4x2, each 32x32), 24 KiB XOR-swizzled SMEM (0 bank conflicts),
// native FP16 __hmul2 dequant, 4x fewer W_up reloads vs BM=32.
// Eliminates BOTH d_hnorm (21.7 GB) and d_gate (10.9 GB) DRAM round-trips across cold.8192!
__global__ void __launch_bounds__(256, 2)
k_hc_gated_up_prefill_tc(const __nv_bfloat16* __restrict__ h_in,
                         const float* __restrict__ rinv_in,
                         const float* __restrict__ hc_norm_f32,
                         const uint8_t* __restrict__ w_up_fp8,
                         const uint8_t* __restrict__ w_up_sc,
                         const __nv_bfloat16* __restrict__ act_in,
                         __nv_bfloat16* __restrict__ x_out,
                         int m, int d, int low) {
    const int col0 = static_cast<int>(blockIdx.x) * 64;
    const int r0   = static_cast<int>(blockIdx.y) * 128;
    if (col0 >= d || r0 >= m) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> 4x2 warps (wm=0..3 x 32 rows, wn=0..1 x 32 cols)
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = low >> 6;   // 4 for low == 256

    __shared__ __align__(128) half A_s[128][64];  // 16 KiB (XOR-swizzled 8-half chunks)
    __shared__ __align__(128) half W_s[64][64];   //  8 KiB -> 24 KiB total!

    float out_acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) out_acc[mi][j][e] = 0.0f;

    const int c_ld = (lane >> 4) * 8;

    for (int s = 0; s < 4; ++s) {
        float gate_acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) gate_acc[mi][j][e] = 0.0f;

        const int n64 = (s * d + col0) >> 6;
        for (int kb = 0; kb < kg; ++kb) {
            // Stage A_s[128][64] (4 uint4 loads/thread, L2-resident 2 MiB act_in) with XOR swizzle
            for (int idx = tid; idx < 128 * 8; idx += 256) {
                const int r = idx >> 3;
                const int c_blk = idx & 7;
                const int sc_blk = c_blk ^ (r & 7);
                if (r0 + r < m) {
                    const uint4 u = __ldg(reinterpret_cast<const uint4*>(
                        act_in + static_cast<size_t>(r0 + r) * low + kb * 64 + c_blk * 8));
                    const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
                    uint32_t hout[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                        const half2 h2 = __floats2half2_rn(f2.x, f2.y);
                        hout[j] = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                    *reinterpret_cast<uint4*>(&A_s[r][sc_blk * 8]) = make_uint4(hout[0], hout[1], hout[2], hout[3]);
                } else {
                    *reinterpret_cast<uint4*>(&A_s[r][sc_blk * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            // Stage W_s[64][64] (ONLY 2 iterations/thread!) with native FP16 __hmul2 dequant + XOR swizzle
            const size_t tile_idx = static_cast<size_t>(n64) * kg + kb;
            const uint8_t* wp_tile = w_up_fp8 + tile_idx * 4096;
            const uint8_t* sp_tile = w_up_sc + tile_idx * 128;
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                const int n_loc = idx >> 3;
                const int c_blk = idx & 7;
                const int sub   = c_blk >> 2;
                const uint2 w2  = __ldg(reinterpret_cast<const uint2*>(wp_tile + n_loc * 64 + c_blk * 8));
                const half2 sc2 = __float2half2_rn(ue8m0_to_f32(__ldg(sp_tile + n_loc * 2 + sub)));
                const half2 h0  = __hmul2(static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x & 0xFFFFu), __NV_E4M3)), sc2);
                const half2 h1  = __hmul2(static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x >> 16), __NV_E4M3)), sc2);
                const half2 h2  = __hmul2(static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y & 0xFFFFu), __NV_E4M3)), sc2);
                const half2 h3  = __hmul2(static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y >> 16), __NV_E4M3)), sc2);
                uint4 ho;
                ho.x = *reinterpret_cast<const uint32_t*>(&h0);
                ho.y = *reinterpret_cast<const uint32_t*>(&h1);
                ho.z = *reinterpret_cast<const uint32_t*>(&h2);
                ho.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(&W_s[n_loc][(c_blk ^ (n_loc & 7)) * 8]) = ho;
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                const int c_blk = (kk + c_ld) >> 3;
                const int ar0 = wm * 32 + (lane & 15);
                const int ar1 = ar0 + 16;
                uint32_t af0[4], af1[4];
                ldmatrix4_g(af0, &A_s[ar0][(c_blk ^ (ar0 & 7)) * 8]);
                ldmatrix4_g(af1, &A_s[ar1][(c_blk ^ (ar1 & 7)) * 8]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    const int wr = wn * 32 + j16 * 16 + (lane & 15);
                    uint32_t bf[4];
                    ldmatrix4_g(bf, &W_s[wr][(c_blk ^ (wr & 7)) * 8]);
                    const uint32_t b0[2] = {bf[0], bf[2]};
                    const uint32_t b1[2] = {bf[1], bf[3]};
                    mma_f16_m16n8k16_g(gate_acc[0][j16 * 2 + 0], af0, b0);
                    mma_f16_m16n8k16_g(gate_acc[0][j16 * 2 + 1], af0, b1);
                    mma_f16_m16n8k16_g(gate_acc[1][j16 * 2 + 0], af1, b0);
                    mma_f16_m16n8k16_g(gate_acc[1][j16 * 2 + 1], af1, b1);
                }
            }
            __syncthreads();
        }

        const size_t nw_base = static_cast<size_t>(s) * d + col0 + wn * 32;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int rr0 = r0 + wm * 32 + mi * 16 + g;
            const int rr1 = rr0 + 8;
            const float rinv0 = (rr0 < m) ? __ldg(rinv_in + static_cast<size_t>(rr0) * 4 + s) : 0.0f;
            const float rinv1 = (rr1 < m) ? __ldg(rinv_in + static_cast<size_t>(rr1) * 4 + s) : 0.0f;
            const size_t h_off0 = (static_cast<size_t>(rr0) * 4 + s) * d + col0 + wn * 32;
            const size_t h_off1 = (static_cast<size_t>(rr1) * 4 + s) * d + col0 + wn * 32;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * t;
                const float2 nw2 = __ldg(reinterpret_cast<const float2*>(hc_norm_f32 + nw_base + c0));
                if (rr0 < m) {
                    const float2 h0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(h_in + h_off0 + c0)));
                    out_acc[mi][j][0] = __fmaf_rn(sigmoid_f32(gate_acc[mi][j][0]), h0.x * rinv0 * nw2.x, out_acc[mi][j][0]);
                    out_acc[mi][j][1] = __fmaf_rn(sigmoid_f32(gate_acc[mi][j][1]), h0.y * rinv0 * nw2.y, out_acc[mi][j][1]);
                }
                if (rr1 < m) {
                    const float2 h1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(h_in + h_off1 + c0)));
                    out_acc[mi][j][2] = __fmaf_rn(sigmoid_f32(gate_acc[mi][j][2]), h1.x * rinv1 * nw2.x, out_acc[mi][j][2]);
                    out_acc[mi][j][3] = __fmaf_rn(sigmoid_f32(gate_acc[mi][j][3]), h1.y * rinv1 * nw2.y, out_acc[mi][j][3]);
                }
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int rr0 = r0 + wm * 32 + mi * 16 + g;
        const int rr1 = rr0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 8 + 2 * t;
            if (rr0 < m) {
                const __nv_bfloat162 o0 = __floats2bfloat162_rn(out_acc[mi][j][0] * 0.25f, out_acc[mi][j][1] * 0.25f);
                *reinterpret_cast<__nv_bfloat162*>(x_out + static_cast<size_t>(rr0) * d + col0 + wn * 32 + c0) = o0;
            }
            if (rr1 < m) {
                const __nv_bfloat162 o1 = __floats2bfloat162_rn(out_acc[mi][j][2] * 0.25f, out_acc[mi][j][3] * 0.25f);
                *reinterpret_cast<__nv_bfloat162*>(x_out + static_cast<size_t>(rr1) * d + col0 + wn * 32 + c0) = o1;
            }
        }
    }
}

// 0-ULP bit-exact 4-warp per-stream RMSNorm matching d8d92a9 k_hc_mxfp8_down_act_tc (d_stream == 2048).
__global__ void __launch_bounds__(128, 4)
k_hc_stream_rinv_det(const __nv_bfloat16* __restrict__ h_in,
                     float* __restrict__ rinv_out,
                     int m, int d_stream, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y);
    if (row >= m) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* hp = h_in + static_cast<size_t>(row) * (4 * d_stream) + s * d_stream;
    const uint4 hu0 = __ldg(reinterpret_cast<const uint4*>(hp + tid * 8));
    const uint4 hu1 = __ldg(reinterpret_cast<const uint4*>(hp + 1024 + tid * 8));
    const uint32_t r0w[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
    const uint32_t r1w[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0w[j]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1w[j]));
        ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
        ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
    __shared__ float w_ss[4];
    if (lane == 0) w_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        rinv_out[static_cast<size_t>(row) * 4 + s] =
            rsqrtf((w_ss[0] + w_ss[1] + w_ss[2] + w_ss[3]) / static_cast<float>(d_stream) + eps);
    }
}

// 0-ULP bit-exact fused H += 2*sigmoid(inj_prev)*y_prev + 4-warp per-stream RMSNorm (d_stream == 2048).
__global__ void __launch_bounds__(128, 4)
k_hc_inject_and_rinv_det(__nv_bfloat16* __restrict__ h_inout,
                         const __nv_bfloat16* __restrict__ y_prev,
                         const __nv_bfloat16* __restrict__ inj_prev,
                         float* __restrict__ rinv_out,
                         int m, int d_stream, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y);
    if (row >= m) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float post = 2.0f * sigmoid_f32(__bfloat162float(__ldg(inj_prev + static_cast<size_t>(row) * 4 + s)));
    __nv_bfloat16* hp = h_inout + static_cast<size_t>(row) * (4 * d_stream) + s * d_stream;
    const __nv_bfloat16* yp = y_prev + static_cast<size_t>(row) * d_stream;
    const uint4 hu0 = __ldg(reinterpret_cast<const uint4*>(hp + tid * 8));
    const uint4 hu1 = __ldg(reinterpret_cast<const uint4*>(hp + 1024 + tid * 8));
    const uint4 yu0 = __ldg(reinterpret_cast<const uint4*>(yp + tid * 8));
    const uint4 yu1 = __ldg(reinterpret_cast<const uint4*>(yp + 1024 + tid * 8));
    const uint32_t h0w[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
    const uint32_t h1w[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
    const uint32_t y0w[4] = {yu0.x, yu0.y, yu0.z, yu0.w};
    const uint32_t y1w[4] = {yu1.x, yu1.y, yu1.z, yu1.w};
    uint32_t o0w[4], o1w[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0w[j]));
        const float2 yf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y0w[j]));
        const float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1w[j]));
        const float2 yf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y1w[j]));
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fmaf_rn(post, yf0.x, hf0.x), __fmaf_rn(post, yf0.y, hf0.y));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fmaf_rn(post, yf1.x, hf1.x), __fmaf_rn(post, yf1.y, hf1.y));
        o0w[j] = *reinterpret_cast<const uint32_t*>(&o0);
        o1w[j] = *reinterpret_cast<const uint32_t*>(&o1);
        const float2 f0 = __bfloat1622float2(o0);
        const float2 f1 = __bfloat1622float2(o1);
        ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
        ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
    }
    const uint4 out0 = make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]);
    const uint4 out1 = make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]);
    if (m <= 128) {
        *reinterpret_cast<uint4*>(hp + tid * 8) = out0;
        *reinterpret_cast<uint4*>(hp + 1024 + tid * 8) = out1;
    } else {
        st_cs_u4(reinterpret_cast<uint4*>(hp + tid * 8), out0);
        st_cs_u4(reinterpret_cast<uint4*>(hp + 1024 + tid * 8), out1);
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
    __shared__ float w_ss[4];
    if (lane == 0) w_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        rinv_out[static_cast<size_t>(row) * 4 + s] =
            rsqrtf((w_ss[0] + w_ss[1] + w_ss[2] + w_ss[3]) / static_cast<float>(d_stream) + eps);
    }
}

// 0-ULP bit-exact BM=64, BN=64 FP16-TC HC Gated Up-Mix for batched verify (M = 128..256):
// Matches d8d92a9 k_hc_mxfp8_gated_up_tc exact per-sub(32) FP32 scale accumulation +
// pairwise 0.25f * ((s0 + s1) + (s2 + s3)) reduction -> 0-ULP parity with M=1!
__global__ void __launch_bounds__(256, 2)
k_hc_gated_up_tc_det(const __nv_bfloat16* __restrict__ h_in,
                     const float* __restrict__ rinv_in,
                     const float* __restrict__ hc_norm_f32,
                     const uint8_t* __restrict__ w_up_fp8,
                     const uint8_t* __restrict__ w_up_sc,
                     const __nv_bfloat16* __restrict__ act_in,
                     __nv_bfloat16* __restrict__ x_out,
                     int m, int d, int low) {
    const int col0 = static_cast<int>(blockIdx.x) * 64;
    const int r0   = static_cast<int>(blockIdx.y) * 64;
    if (col0 >= d || r0 >= m) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> 4 M-warps (16 rows each) x 2 N-warps (32 cols each)
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3
    const int wn   = warp & 1;   // 0..1
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = low >> 6;   // 4 for low == 256

    __shared__ __align__(128) half  A_s[64][64];   // 8 KiB
    __shared__ __align__(128) half  W_s[64][64];   // 8 KiB
    __shared__ __align__(16)  float wsc_s[64][2];  // 512 B

    float out01[4][4];
    float out23[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) { out01[j][e] = 0.0f; out23[j][e] = 0.0f; }

    const int c_ld = (lane >> 4) * 8;
    const int rr0 = r0 + wm * 16 + g;
    const int rr1 = rr0 + 8;

#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float gate_acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) gate_acc[j][e] = 0.0f;

        const int n64 = (s * d + col0) >> 6;
        for (int kb = 0; kb < kg; ++kb) {
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                const int r = idx >> 3;
                const int c_blk = idx & 7;
                const int sc_blk = c_blk ^ (r & 7);
                if (r0 + r < m) {
                    const uint4 u = __ldg(reinterpret_cast<const uint4*>(
                        act_in + static_cast<size_t>(r0 + r) * low + kb * 64 + c_blk * 8));
                    const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
                    uint32_t hout[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                        const half2 h2 = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                           fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                        hout[j] = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                    *reinterpret_cast<uint4*>(&A_s[r][sc_blk * 8]) = make_uint4(hout[0], hout[1], hout[2], hout[3]);
                } else {
                    *reinterpret_cast<uint4*>(&A_s[r][sc_blk * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            const size_t tile_idx = static_cast<size_t>(n64) * kg + kb;
            const uint8_t* wp_tile = w_up_fp8 + tile_idx * 4096;
            const uint8_t* sp_tile = w_up_sc + tile_idx * 128;
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                const int n_loc = idx >> 3;
                const int c_blk = idx & 7;
                const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(wp_tile + n_loc * 64 + c_blk * 8));
                const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x & 0xFFFFu), __NV_E4M3);
                const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x >> 16), __NV_E4M3);
                const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y & 0xFFFFu), __NV_E4M3);
                const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y >> 16), __NV_E4M3);
                uint4 ho;
                ho.x = *reinterpret_cast<const uint32_t*>(&h0);
                ho.y = *reinterpret_cast<const uint32_t*>(&h1);
                ho.z = *reinterpret_cast<const uint32_t*>(&h2);
                ho.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(&W_s[n_loc][(c_blk ^ (n_loc & 7)) * 8]) = ho;
                if (c_blk == 0) {
                    const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(sp_tile + n_loc * 2));
                    wsc_s[n_loc][0] = ue8m0_to_f32(static_cast<uint8_t>(sc2 & 0xFFu));
                    wsc_s[n_loc][1] = ue8m0_to_f32(static_cast<uint8_t>(sc2 >> 8));
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    float blk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float blk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const int kk = sub * 32 + k16 * 16;
                        const int c_blk = (kk + c_ld) >> 3;
                        const int ar0 = wm * 16 + (lane & 15);
                        uint32_t af0[4];
                        ldmatrix4_g(af0, &A_s[ar0][(c_blk ^ (ar0 & 7)) * 8]);
                        const int wr = wn * 32 + j16 * 16 + (lane & 15);
                        uint32_t bf[4];
                        ldmatrix4_g(bf, &W_s[wr][(c_blk ^ (wr & 7)) * 8]);
                        const uint32_t b0[2] = {bf[0], bf[2]};
                        const uint32_t b1[2] = {bf[1], bf[3]};
                        mma_f16_m16n8k16_g(blk0, af0, b0);
                        mma_f16_m16n8k16_g(blk1, af0, b1);
                    }
                    const int j0 = j16 * 2;
                    const int wl0 = wn * 32 + j0 * 8 + 2 * t;
                    const int wl1 = wl0 + 8;
                    const float wsc0a = wsc_s[wl0][sub];
                    const float wsc0b = wsc_s[wl0 + 1][sub];
                    const float wsc1a = wsc_s[wl1][sub];
                    const float wsc1b = wsc_s[wl1 + 1][sub];
                    gate_acc[j0][0] = __fmaf_rn(blk0[0], wsc0a, gate_acc[j0][0]);
                    gate_acc[j0][1] = __fmaf_rn(blk0[1], wsc0b, gate_acc[j0][1]);
                    gate_acc[j0][2] = __fmaf_rn(blk0[2], wsc0a, gate_acc[j0][2]);
                    gate_acc[j0][3] = __fmaf_rn(blk0[3], wsc0b, gate_acc[j0][3]);
                    gate_acc[j0 + 1][0] = __fmaf_rn(blk1[0], wsc1a, gate_acc[j0 + 1][0]);
                    gate_acc[j0 + 1][1] = __fmaf_rn(blk1[1], wsc1b, gate_acc[j0 + 1][1]);
                    gate_acc[j0 + 1][2] = __fmaf_rn(blk1[2], wsc1a, gate_acc[j0 + 1][2]);
                    gate_acc[j0 + 1][3] = __fmaf_rn(blk1[3], wsc1b, gate_acc[j0 + 1][3]);
                }
            }
            __syncthreads();
        }

        const size_t nw_base = static_cast<size_t>(s) * d + col0 + wn * 32;
        const float rinv0 = (rr0 < m) ? __ldg(rinv_in + static_cast<size_t>(rr0) * 4 + s) : 0.0f;
        const float rinv1 = (rr1 < m) ? __ldg(rinv_in + static_cast<size_t>(rr1) * 4 + s) : 0.0f;
        const size_t h_off0 = (static_cast<size_t>(rr0) * 4 + s) * d + col0 + wn * 32;
        const size_t h_off1 = (static_cast<size_t>(rr1) * 4 + s) * d + col0 + wn * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 8 + 2 * t;
            const float2 nw2 = __ldg(reinterpret_cast<const float2*>(hc_norm_f32 + nw_base + c0));
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            if (rr0 < m) {
                const float2 h0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(h_in + h_off0 + c0)));
                t0 = __fmul_rn(sigmoid_f32(gate_acc[j][0]), __fmul_rn(__fmul_rn(h0.x, rinv0), nw2.x));
                t1 = __fmul_rn(sigmoid_f32(gate_acc[j][1]), __fmul_rn(__fmul_rn(h0.y, rinv0), nw2.y));
            }
            if (rr1 < m) {
                const float2 h1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(h_in + h_off1 + c0)));
                t2 = __fmul_rn(sigmoid_f32(gate_acc[j][2]), __fmul_rn(__fmul_rn(h1.x, rinv1), nw2.x));
                t3 = __fmul_rn(sigmoid_f32(gate_acc[j][3]), __fmul_rn(__fmul_rn(h1.y, rinv1), nw2.y));
            }
            if (s == 0) {
                out01[j][0] = t0; out01[j][1] = t1; out01[j][2] = t2; out01[j][3] = t3;
            } else if (s == 1) {
                out01[j][0] = __fadd_rn(out01[j][0], t0); out01[j][1] = __fadd_rn(out01[j][1], t1);
                out01[j][2] = __fadd_rn(out01[j][2], t2); out01[j][3] = __fadd_rn(out01[j][3], t3);
            } else if (s == 2) {
                out23[j][0] = t0; out23[j][1] = t1; out23[j][2] = t2; out23[j][3] = t3;
            } else {
                out23[j][0] = __fadd_rn(out23[j][0], t0); out23[j][1] = __fadd_rn(out23[j][1], t1);
                out23[j][2] = __fadd_rn(out23[j][2], t2); out23[j][3] = __fadd_rn(out23[j][3], t3);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c0 = j * 8 + 2 * t;
        if (rr0 < m) {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                0.25f * __fadd_rn(out01[j][0], out23[j][0]),
                0.25f * __fadd_rn(out01[j][1], out23[j][1]));
            *reinterpret_cast<__nv_bfloat162*>(x_out + static_cast<size_t>(rr0) * d + col0 + wn * 32 + c0) = o0;
        }
        if (rr1 < m) {
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                0.25f * __fadd_rn(out01[j][2], out23[j][2]),
                0.25f * __fadd_rn(out01[j][3], out23[j][3]));
            *reinterpret_cast<__nv_bfloat162*>(x_out + static_cast<size_t>(rr1) * d + col0 + wn * 32 + c0) = o1;
        }
    }
}

__global__ void __launch_bounds__(256)
k_hc_gated_up_reduce(const __nv_bfloat16* __restrict__ h_normed,
                     const __nv_bfloat16* __restrict__ gate_raw,
                     __nv_bfloat16* __restrict__ x_out,
                     int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * (4 * d);
    __nv_bfloat16* xo = x_out + static_cast<size_t>(row) * d;
    for (int c = tid * 4; c < d; c += 256 * 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t off = base + static_cast<size_t>(s) * d + c;
            const uint2 hu = *reinterpret_cast<const uint2*>(h_normed + off);
            const uint2 gu = *reinterpret_cast<const uint2*>(gate_raw + off);
            const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
            const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
            a0 = __fmaf_rn(sigmoid_f32(g0.x), h0.x, a0);
            a1 = __fmaf_rn(sigmoid_f32(g0.y), h0.y, a1);
            a2 = __fmaf_rn(sigmoid_f32(g1.x), h1.x, a2);
            a3 = __fmaf_rn(sigmoid_f32(g1.y), h1.y, a3);
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * 0.25f, a1 * 0.25f);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * 0.25f, a3 * 0.25f);
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(xo + c) = ou;
    }
}

// ============================================================================
// 4. Exact GatedResidual Apply Inject:
//    H[r, s, c] += (2.0 * sigmoid(inj_raw[r, s])) * y[r, c]
// ============================================================================
__global__ void __launch_bounds__(32, 8)
k_hc_apply_inject(__nv_bfloat16* __restrict__ h_inout,
                  const __nv_bfloat16* __restrict__ y_in,
                  const __nv_bfloat16* __restrict__ inj_raw,
                  int m, int d) {
    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x) * 8;
    if (row >= m || c >= d) return;

    float post[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        post[s] = 2.0f * sigmoid_f32(__bfloat162float(__ldg(inj_raw + static_cast<size_t>(row) * 4 + s)));
    }

    const __nv_bfloat16* yr = y_in + static_cast<size_t>(row) * d;
    const size_t h_row_base = static_cast<size_t>(row) * 4 * d;
    const uint4 yu = __ldg(reinterpret_cast<const uint4*>(yr + c));
    uint4 hu[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        hu[s] = __ldg(reinterpret_cast<const uint4*>(h_inout + h_row_base + static_cast<size_t>(s) * d + c));
    }
    const uint32_t yraw[4] = {yu.x, yu.y, yu.z, yu.w};
    float yv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw[j]));
        yv[2 * j] = f2.x;
        yv[2 * j + 1] = f2.y;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t hraw[4] = {hu[s].x, hu[s].y, hu[s].z, hu[s].w};
        uint32_t oraw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw[j]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                __fmaf_rn(post[s], yv[2 * j], hf.x),
                __fmaf_rn(post[s], yv[2 * j + 1], hf.y));
            oraw[j] = *reinterpret_cast<const uint32_t*>(&o);
        }
        __nv_bfloat16* hp = h_inout + h_row_base + static_cast<size_t>(s) * d + c;
        const uint4 out_u4 = make_uint4(oraw[0], oraw[1], oraw[2], oraw[3]);
        if (m <= 64) {
            *reinterpret_cast<uint4*>(hp) = out_u4;
        } else {
            st_cs_u4(reinterpret_cast<uint4*>(hp), out_u4);
        }
    }
}

// ============================================================================
// 5. 4-Stream Mean Collapse for DFlash2 Taps: tap[r, c] = 0.25 * sum_s H[r, s, c]
// ============================================================================
__global__ void __launch_bounds__(256)
k_hc_stream_mean(const __nv_bfloat16* __restrict__ h_in,
                 __nv_bfloat16* __restrict__ tap_out,
                 int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid * 2; c < d; c += 256 * 2) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float2 f = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(h_in + (static_cast<size_t>(row) * 4 + s) * d + c));
            a0 += f.x;
            a1 += f.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(tap_out + static_cast<size_t>(row) * d + c) =
            __floats2bfloat162_rn(a0 * 0.25f, a1 * 0.25f);
    }
}

// ============================================================================
// 6. Small BF16 x F16^T -> BF16 GEMV/GEMM (in_proj_a/b, shared_gate, PLE key/val)
//    Grid: (N, ceil(M / 8)), Block: 32 threads (1 warp per output col, streams W once!)
// ============================================================================
template <int MAX_M>
__global__ void __launch_bounds__(32, 8)
k_f16_matvec_bf16(const __nv_bfloat16* __restrict__ x,
                  const half* __restrict__ w,
                  __nv_bfloat16* __restrict__ y,
                  int m, int n, int k) {
    const int col = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * MAX_M;
    const int rn = (m - r0 < MAX_M) ? (m - r0) : MAX_M;
    if (col >= n || rn <= 0) return;
    const int lane = static_cast<int>(threadIdx.x);

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    const half* wr = w + static_cast<size_t>(col) * k;
    for (int kk = lane * 8; kk < k; kk += 256) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wr + kk));
        const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
            wv[2 * j] = f2.x;
            wv[2 * j + 1] = f2.y;
        }
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < rn) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + r) * k + kk));
                const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
                float d = acc[r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                    d = __fmaf_rn(f2.x, wv[2 * j], __fmaf_rn(f2.y, wv[2 * j + 1], d));
                }
                acc[r] = d;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < rn) {
            float s = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) y[static_cast<size_t>(r0 + r) * n + col] = __float2bfloat16_rn(s);
        }
    }
}

// 0-ULP bit-identical paired (in_proj_a + in_proj_b) 4-warp BF16 x F16^T -> BF16 matmul (n=32, k=2048).
// Coalesces two consecutive (n=32, k=2048) calls on identical x into ONE 64-CTA launch,
// reading each weight row ONCE across up to MAX_M rows while matching k_f16_matvec_bf16_4w bit-for-bit.
template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 6 : 4)
k_f16_matvec_bf16_pair_4w(const __nv_bfloat16* __restrict__ x,
                          const half* __restrict__ w_a,
                          __nv_bfloat16* __restrict__ y_a,
                          const half* __restrict__ w_b,
                          __nv_bfloat16* __restrict__ y_b,
                          int m, int n, int k) {
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_b = (bx >= n);
    const int col = is_b ? (bx - n) : bx;
    const int r0 = static_cast<int>(blockIdx.y) * MAX_M;
    const int rn = (m - r0 < MAX_M) ? (m - r0) : MAX_M;
    if (col >= n || rn <= 0) return;
    const half* wr = (is_b ? w_b : w_a) + static_cast<size_t>(col) * k;
    __nv_bfloat16* y_out = is_b ? y_b : y_a;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_q = k >> 2;
    const int k0 = warp * k_q;
    const int k1 = k0 + k_q;

    float d[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) d[r] = 0.0f;

    for (int kk = k0 + lane * 8; kk < k1; kk += 256) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wr + kk));
        const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
            wf[2 * j + 0] = f.x;
            wf[2 * j + 1] = f.y;
        }
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < rn) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + r) * k + kk));
                const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
                float sum = d[r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                    sum = __fmaf_rn(xf.x, wf[2 * j + 0], __fmaf_rn(xf.y, wf[2 * j + 1], sum));
                }
                d[r] = sum;
            }
        }
    }
    __shared__ float ws[4][MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < rn) {
            float v = d[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) ws[warp][r] = v;
        }
    }
    __syncthreads();
    if (tid < rn) {
        y_out[static_cast<size_t>(r0 + tid) * n + col] =
            __float2bfloat16_rn((ws[0][tid] + ws[1][tid]) + (ws[2][tid] + ws[3][tid]));
    }
}

// 4-warp per (col, row) BF16 x F16^T GEMV for small-N decode/verify (in_proj_a/b N=32, shared_gate N=1).
// 100% 0-ULP bit-identical across ALL M = 1..256 (each (col, row) CTA is independent of M).
__global__ void __launch_bounds__(128, 8)
k_f16_matvec_bf16_4w(const __nv_bfloat16* __restrict__ x,
                     const half* __restrict__ w,
                     __nv_bfloat16* __restrict__ y,
                     int m, int n, int k) {
    const int col = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (col >= n || row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_q = k >> 2;
    const int k0 = warp * k_q;
    const int k1 = k0 + k_q;

    const half* wr = w + static_cast<size_t>(col) * k;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * k;
    float d = 0.0f;
    for (int kk = k0 + lane * 8; kk < k1; kk += 256) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wr + kk));
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(xr + kk));
        const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
        const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
            d = __fmaf_rn(xf.x, wf.x, __fmaf_rn(xf.y, wf.y, d));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = d;
    __syncthreads();
    if (tid == 0) {
        y[static_cast<size_t>(row) * n + col] = __float2bfloat16_rn((ws[0] + ws[1]) + (ws[2] + ws[3]));
    }
}

// 0-ULP bit-identical TM x TN tiled 4-warp BF16 x F16^T -> BF16 matmul for decode/verify (N <= 64, K % 32 == 0).
// Every (row, col) accumulates in the EXACT same 4-warp quarter split and (ws[0]+ws[1])+(ws[2]+ws[3]) tree order
// as k_f16_matvec_bf16_4w (100% 0-ULP bit-identical to M=1), while cutting X DRAM reads by TNx and W reads by TMx.
template <int TM, int TN>
__global__ void __launch_bounds__(128, 2)
k_f16_matvec_bf16_4w_tile(const __nv_bfloat16* __restrict__ x,
                          const half* __restrict__ w,
                          __nv_bfloat16* __restrict__ y,
                          int m, int n, int k) {
    const int c0 = static_cast<int>(blockIdx.x) * TN;
    const int r0 = static_cast<int>(blockIdx.y) * TM;
    if (c0 >= n || r0 >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_q = k >> 2;
    const int k0 = warp * k_q;
    const int k1 = k0 + k_q;

    float d[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) d[i][j] = 0.0f;

    for (int kk = k0 + lane * 8; kk < k1; kk += 256) {
        uint4 xu[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rr = r0 + i;
            xu[i] = (rr < m) ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(rr) * k + kk))
                             : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int cc = c0 + j;
            if (cc >= n) continue;
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(cc) * k + kk));
            const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wraw[q]));
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const uint32_t xr = (q == 0) ? xu[i].x : (q == 1) ? xu[i].y : (q == 2) ? xu[i].z : xu[i].w;
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                    d[i][j] = __fmaf_rn(xf.x, wf.x, __fmaf_rn(xf.y, wf.y, d[i][j]));
                }
            }
        }
    }

    __shared__ float ws[4][TM * TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            float v = d[i][j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) ws[warp][i * TN + j] = v;
        }
    }
    __syncthreads();
    if (tid < TM * TN) {
        const int i = tid / TN;
        const int j = tid % TN;
        const int rr = r0 + i;
        const int cc = c0 + j;
        if (rr < m && cc < n) {
            const float sum = (ws[0][tid] + ws[1][tid]) + (ws[2][tid] + ws[3][tid]);
            y[static_cast<size_t>(rr) * n + cc] = __float2bfloat16_rn(sum);
        }
    }
}

// High-throughput double-buffered Tensor Core BF16 x F16^T -> BF16 GEMM for wide-N prefill
// (M > 256, N >= 128, K % 32 == 0 — e.g. PLE key_proj N=8192 & value_proj N=2048):
// BM=64, BN=128, BK=32, 256 threads (4 M-warps x 2 N-warps), 24 KiB XOR-swizzled SMEM (3 CTAs/SM),
// 4x fewer X DRAM reads vs BN=32, cp.async W prefetch + ldmatrix, 0 B spills.
__global__ void __launch_bounds__(256, 3)
k_f16_gemm_bf16_tc_64x128(const __nv_bfloat16* __restrict__ x,
                          const half* __restrict__ w,
                          __nv_bfloat16* __restrict__ y,
                          int m, int n, int k) {
    const int c0   = static_cast<int>(blockIdx.x) * 128;
    const int r0   = static_cast<int>(blockIdx.y) * 64;
    if (c0 >= n || r0 >= m) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3 -> 16 rows
    const int wn   = warp & 1;   // 0..1 -> 64 cols (8 x N8)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = lane >> 4;  // 0..1

    __shared__ __align__(128) half sx[2][64][32];   //  8,192 B
    __shared__ __align__(128) half sw[2][128][32];  // 16,384 B (total 24 KiB -> 3 CTAs/SM)

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    auto issue_w = [&](int stg, int kk) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx  = tid + p * 256;
            const int wr   = idx >> 2;  // 0..127
            const int wc4  = idx & 3;   // 0..3 -> 8 halfs each
            const int swz4 = wc4 ^ (wr & 3);
            const bool ok  = (c0 + wr < n);
            cp16z_g(&sw[stg][wr][swz4 * 8],
                    w + static_cast<size_t>(ok ? (c0 + wr) : 0) * k + kk + wc4 * 8, ok);
        }
        cp_commit_g();
    };

    auto stage_x = [&](int stg, int kk) {
        const int xr   = tid >> 2;  // 0..63
        const int xc4  = tid & 3;   // 0..3
        const int swz4 = xc4 ^ (xr & 3);
        if (r0 + xr < m) {
            const uint4 xu = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<size_t>(r0 + xr) * k + kk + xc4 * 8));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
            const half2 h0 = __floats2half2_rn(fminf(fmaxf(f0.x, -65504.0f), 65504.0f), fminf(fmaxf(f0.y, -65504.0f), 65504.0f));
            const half2 h1 = __floats2half2_rn(fminf(fmaxf(f1.x, -65504.0f), 65504.0f), fminf(fmaxf(f1.y, -65504.0f), 65504.0f));
            const half2 h2 = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f), fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
            const half2 h3 = __floats2half2_rn(fminf(fmaxf(f3.x, -65504.0f), 65504.0f), fminf(fmaxf(f3.y, -65504.0f), 65504.0f));
            *reinterpret_cast<uint4*>(&sx[stg][xr][swz4 * 8]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        } else {
            *reinterpret_cast<uint4*>(&sx[stg][xr][swz4 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_w(0, 0);
    stage_x(0, 0);
    cp_wait_g<0>();
    __syncthreads();

    for (int kk = 0, stg = 0; kk < k; kk += 32, stg ^= 1) {
        if (kk + 32 < k) {
            issue_w(stg ^ 1, kk + 32);
        }
        const int ar = wm * 16 + ld_r;
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t af[4];
            ldmatrix4_g(af, &sx[stg][ar][((ki * 2 + ld_c) ^ (ar & 3)) * 8]);
#pragma unroll
            for (int j16 = 0; j16 < 4; ++j16) {
                const int wr = wn * 64 + j16 * 16 + ld_r;
                uint32_t bf[4];
                ldmatrix4_g(bf, &sw[stg][wr][((ki * 2 + ld_c) ^ (wr & 3)) * 8]);
                const uint32_t b0[2] = {bf[0], bf[2]};
                const uint32_t b1[2] = {bf[1], bf[3]};
                mma_f16_m16n8k16_g(acc[j16 * 2 + 0], af, b0);
                mma_f16_m16n8k16_g(acc[j16 * 2 + 1], af, b1);
            }
        }
        if (kk + 32 < k) {
            stage_x(stg ^ 1, kk + 32);
            cp_wait_g<0>();
            __syncthreads();
        }
    }

    const int row0 = r0 + wm * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = c0 + wn * 64 + ni * 8 + 2 * t;
        if (row0 < m) {
            if (col + 1 < n) {
                *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(row0) * n + col) =
                    __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            } else if (col < n) {
                y[static_cast<size_t>(row0) * n + col] = __float2bfloat16_rn(acc[ni][0]);
            }
        }
        if (row1 < m) {
            if (col + 1 < n) {
                *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(row1) * n + col) =
                    __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
            } else if (col < n) {
                y[static_cast<size_t>(row1) * n + col] = __float2bfloat16_rn(acc[ni][2]);
            }
        }
    }
}

// 0-ULP [ROW0-INV] batch-invariant FP16-TC BF16 x F16^T -> BF16 GEMM for M=1..256, N >= 128, K % 32 == 0
// (e.g. PLE key_proj N=8192 & value_proj N=2048 across M=1..128): exact K-loop order for every row, 0 B spills!
// Fast Tensor Core BF16 x F16^T -> BF16 GEMM for prefill (M > 256, N >= 16, K % 32 == 0).
// Converts BF16 activations (7 mantissa bits) losslessly into FP16 (10 mantissa bits, clamped to FP16 finite range)
// in SMEM and executes mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with exact FP16 W and FP32 accumulators.
// Tile: BM=64, BN=32, BK=32, 128 threads (4 warps x 16x32), padded SMEM stride 40 (7.5 KiB), 0 B register spills.
__global__ void __launch_bounds__(128, 4)
k_f16_gemm_bf16_tile(const __nv_bfloat16* __restrict__ x,
                     const half* __restrict__ w,
                     __nv_bfloat16* __restrict__ y,
                     int m, int n, int k) {
    const int c0 = static_cast<int>(blockIdx.x) * 32;
    const int r0 = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> 16 rows each
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    __shared__ __align__(16) half sx[64][40];
    __shared__ __align__(16) half sw[32][40];

    float acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    const int w_col = tid >> 2;        // 0..31
    const int w_k8  = (tid & 3) * 8;   // 0, 8, 16, 24

    for (int kk = 0; kk < k; kk += 32) {
        // Stage X[64][32] (256 uint4 loads = 2/thread), converting BF16 -> FP16 cleanly
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int xr = idx >> 2;
            const int xk = (idx & 3) * 8;
            if (r0 + xr < m) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(r0 + xr) * k + kk + xk));
                const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
                uint32_t hraw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                    const half2 h2 = __floats2half2_rn(
                        fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                        fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                    hraw[j] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                *reinterpret_cast<uint4*>(&sx[xr][xk]) = make_uint4(hraw[0], hraw[1], hraw[2], hraw[3]);
            } else {
                *reinterpret_cast<uint4*>(&sx[xr][xk]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Stage W[32][32] (128 uint4 loads = 1/thread)
        if (c0 + w_col < n) {
            *reinterpret_cast<uint4*>(&sw[w_col][w_k8]) =
                __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(c0 + w_col) * k + kk + w_k8));
        } else {
            *reinterpret_cast<uint4*>(&sw[w_col][w_k8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const int rw = warp * 16;
#pragma unroll
        for (int ki = 0; ki < 32; ki += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sx[rw + g][ki + 2 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sx[rw + g + 8][ki + 2 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sx[rw + g][ki + 2 * t + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sx[rw + g + 8][ki + 2 * t + 8]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nb = ni * 8;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sw[nb + g][ki + 2 * t]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sw[nb + g][ki + 2 * t + 8]);
                mma_f16_m16n8k16_g(acc[ni], a, b);
            }
        }
        __syncthreads();
    }

    const int row0 = r0 + warp * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = c0 + ni * 8 + 2 * t;
        if (row0 < m) {
            if (col + 1 < n) {
                *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(row0) * n + col) =
                    __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            } else if (col < n) {
                y[static_cast<size_t>(row0) * n + col] = __float2bfloat16_rn(acc[ni][0]);
            }
        }
        if (row1 < m) {
            if (col + 1 < n) {
                *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(row1) * n + col) =
                    __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
            } else if (col < n) {
                y[static_cast<size_t>(row1) * n + col] = __float2bfloat16_rn(acc[ni][2]);
            }
        }
    }
}

// Fast 8-warp/CTA SMEM-cached BF16 x F16^T -> BF16 dot-product for N=1 prefill (e.g., MoE shared_gate_w).
__global__ void __launch_bounds__(256, 4)
k_f16_matvec_bf16_n1_prefill(const __nv_bfloat16* __restrict__ x,
                             const half* __restrict__ w,
                             __nv_bfloat16* __restrict__ y,
                             int m, int k) {
    __shared__ __align__(16) half sw[2048];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int kk = tid * 8; kk < k; kk += 256 * 8) {
        *reinterpret_cast<uint4*>(sw + kk) = __ldg(reinterpret_cast<const uint4*>(w + kk));
    }
    __syncthreads();
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= m) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * k;
    float d = 0.0f;
    for (int kk = lane * 8; kk < k; kk += 256) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(xr + kk));
        const uint4 wu = *reinterpret_cast<const uint4*>(sw + kk);
        const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
        const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
            const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
            d = __fmaf_rn(xf.x, wf.x, __fmaf_rn(xf.y, wf.y, d));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
    if (lane == 0) y[row] = __float2bfloat16_rn(d);
}

// ============================================================================
// 7. Exact Qwen4 GDN Recurrent Step with SIGMOID Output Gate (works for M=1..4096!)
//    Matches Qwen4 config "output_gate_type": "sigmoid" (fixes Lane 2 Bug #2).
// ============================================================================
template <int DV_PER_WARP, bool SSM16>
__global__ void __launch_bounds__(128, DV_PER_WARP <= 4 ? 6 : 3)
k_gdn_ssm_exact(const __nv_bfloat16* __restrict__ qkv,
                const __nv_bfloat16* __restrict__ a_proj,
                const __nv_bfloat16* __restrict__ b_proj,
                const __nv_bfloat16* __restrict__ conv_w,
                const float* __restrict__ a_log,
                const float* __restrict__ dt_bias,
                __nv_bfloat16* __restrict__ conv_state,
                float* __restrict__ ssm_state,
                float* __restrict__ ssm_commit,
                __nv_bfloat16* __restrict__ y_raw,
                int m, int commit_len, uint32_t flags) {
    constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int DV_CTA = 4 * DV_PER_WARP;
    constexpr int DV_PER_SUBW = DV_CTA / 8;

    const int sp = static_cast<int>(blockIdx.x);
    const int hv = static_cast<int>(blockIdx.y);   // 0..31
    const int hk = hv >> 1;
    const int dv0 = sp * DV_CTA;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;   // 0..31 -> 4 DK cols each
    const int dk_col = lane * 4;
    const int sub_w = tid >> 4;
    const int lane16 = tid & 15;
    const int dk_col8 = lane16 * 8;

    __shared__ float q_s[DK];
    __shared__ float k_s[DK];
    __shared__ float v_s[DV_CTA];
    __shared__ float conv_q[3][DK];
    __shared__ float conv_k[3][DK];
    __shared__ float conv_v[3][DV_CTA];
    __shared__ float wq_sq[4], wk_sq[4];

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float s_reg4[SSM16 ? 1 : DV_PER_WARP][4];
    float s_reg8[SSM16 ? DV_PER_SUBW : 1][8];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < DV_PER_SUBW; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            load_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, pol, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DV_PER_WARP; ++d) {
            const int dv = dv0 + warp * DV_PER_WARP + d;
            load_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, pol, s_reg4[d]);
        }
    }

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV + dv0;

    for (int tap = 0; tap < 3; ++tap) {
        conv_q[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + q_base + tid]);
        conv_k[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + k_base + tid]);
        if (tid < DV_CTA) {
            conv_v[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
        }
    }

    auto ld4_bf16 = [](const __nv_bfloat16* p, float out[4]) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p + 2));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    };
    float cw_q[4], cw_k[4], cw_v[4];
    ld4_bf16(conv_w + static_cast<size_t>(q_base + tid) * 4, cw_q);
    ld4_bf16(conv_w + static_cast<size_t>(k_base + tid) * 4, cw_k);
    if (tid < DV_CTA) ld4_bf16(conv_w + static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = a_log[hv];
    const float dtb_h  = dt_bias[hv];
    const float q_scale = rsqrtf(static_cast<float>(DK));
    __syncthreads();

    for (int r = 0; r < m; ++r) {
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(r) * CH;
        const float q_new = __bfloat162float(row_qkv[q_base + tid]);
        const float k_new = __bfloat162float(row_qkv[k_base + tid]);

        const float qc = fast_silu_f32(conv_q[0][tid] * cw_q[0] + conv_q[1][tid] * cw_q[1] +
                                       conv_q[2][tid] * cw_q[2] + q_new * cw_q[3]);
        const float kc = fast_silu_f32(conv_k[0][tid] * cw_k[0] + conv_k[1][tid] * cw_k[1] +
                                       conv_k[2][tid] * cw_k[2] + k_new * cw_k[3]);

        conv_q[0][tid] = conv_q[1][tid]; conv_q[1][tid] = conv_q[2][tid]; conv_q[2][tid] = q_new;
        conv_k[0][tid] = conv_k[1][tid]; conv_k[1][tid] = conv_k[2][tid]; conv_k[2][tid] = k_new;

        if (tid < DV_CTA) {
            const float v_new = __bfloat162float(row_qkv[v_base + tid]);
            const float vc = fast_silu_f32(conv_v[0][tid] * cw_v[0] + conv_v[1][tid] * cw_v[1] +
                                           conv_v[2][tid] * cw_v[2] + v_new * cw_v[3]);
            conv_v[0][tid] = conv_v[1][tid]; conv_v[1][tid] = conv_v[2][tid]; conv_v[2][tid] = v_new;
            v_s[tid] = vc;
        }

        float qsq = qc * qc;
        float ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
            ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        }
        if (lane == 0) { wq_sq[warp] = qsq; wk_sq[warp] = ksq; }
        __syncthreads();
        const float q_inv = rsqrtf(wq_sq[0] + wq_sq[1] + wq_sq[2] + wq_sq[3] + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f);
        q_s[tid] = qc * q_inv;
        k_s[tid] = kc * k_inv;
        __syncthreads();

        const float a_val = __bfloat162float(a_proj[static_cast<size_t>(r) * NV + hv]);
        const float b_val = __bfloat162float(b_proj[static_cast<size_t>(r) * NV + hv]);
        const float decay = fast_decay_f32(alog_h, a_val, dtb_h);
        const float beta  = fast_sigmoid_f32(b_val);

        if constexpr (SSM16) {
            const float4 q0 = *reinterpret_cast<const float4*>(q_s + dk_col8);
            const float4 q1 = *reinterpret_cast<const float4*>(q_s + dk_col8 + 4);
            const float4 k0 = *reinterpret_cast<const float4*>(k_s + dk_col8);
            const float4 k1 = *reinterpret_cast<const float4*>(k_s + dk_col8 + 4);
#pragma unroll
            for (int d = 0; d < DV_PER_SUBW; ++d) {
                const int dv_loc = sub_w + d * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_reg8[d][j] *= decay;
                float pred = (s_reg8[d][0] * k0.x + s_reg8[d][1] * k0.y + s_reg8[d][2] * k0.z + s_reg8[d][3] * k0.w) +
                             (s_reg8[d][4] * k1.x + s_reg8[d][5] * k1.y + s_reg8[d][6] * k1.z + s_reg8[d][7] * k1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg8[d][0] = __fmaf_rn(delta, k0.x, s_reg8[d][0]); s_reg8[d][1] = __fmaf_rn(delta, k0.y, s_reg8[d][1]);
                s_reg8[d][2] = __fmaf_rn(delta, k0.z, s_reg8[d][2]); s_reg8[d][3] = __fmaf_rn(delta, k0.w, s_reg8[d][3]);
                s_reg8[d][4] = __fmaf_rn(delta, k1.x, s_reg8[d][4]); s_reg8[d][5] = __fmaf_rn(delta, k1.y, s_reg8[d][5]);
                s_reg8[d][6] = __fmaf_rn(delta, k1.z, s_reg8[d][6]); s_reg8[d][7] = __fmaf_rn(delta, k1.w, s_reg8[d][7]);

                float out_v = (s_reg8[d][0] * q0.x + s_reg8[d][1] * q0.y + s_reg8[d][2] * q0.z + s_reg8[d][3] * q0.w) +
                              (s_reg8[d][4] * q1.x + s_reg8[d][5] * q1.y + s_reg8[d][6] * q1.z + s_reg8[d][7] * q1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

                if (lane16 == 0) {
                    y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv0 + dv_loc] = __float2bfloat16_rn(out_v);
                }
                round_ssm_row8(flags, s_reg8[d]);
            }
            if ((flags & Q4G_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
                for (int d = 0; d < DV_PER_SUBW; ++d) {
                    const int dv = dv0 + sub_w + d * 8;
                    store_ssm_row8(ssm_commit, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, s_reg8[d]);
                }
            }
        } else {
            const float4 q4 = *reinterpret_cast<const float4*>(q_s + dk_col);
            const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);
#pragma unroll
            for (int d = 0; d < DV_PER_WARP; ++d) {
                const int dv_loc = warp * DV_PER_WARP + d;
                s_reg4[d][0] *= decay; s_reg4[d][1] *= decay;
                s_reg4[d][2] *= decay; s_reg4[d][3] *= decay;

                float pred = s_reg4[d][0] * k4.x + s_reg4[d][1] * k4.y + s_reg4[d][2] * k4.z + s_reg4[d][3] * k4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg4[d][0] = __fmaf_rn(delta, k4.x, s_reg4[d][0]);
                s_reg4[d][1] = __fmaf_rn(delta, k4.y, s_reg4[d][1]);
                s_reg4[d][2] = __fmaf_rn(delta, k4.z, s_reg4[d][2]);
                s_reg4[d][3] = __fmaf_rn(delta, k4.w, s_reg4[d][3]);

                float out_v = s_reg4[d][0] * q4.x + s_reg4[d][1] * q4.y + s_reg4[d][2] * q4.z + s_reg4[d][3] * q4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

                if (lane == 0) {
                    y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv0 + dv_loc] = __float2bfloat16_rn(out_v);
                }
            }
            if ((flags & Q4G_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
                for (int d = 0; d < DV_PER_WARP; ++d) {
                    const int dv = dv0 + warp * DV_PER_WARP + d;
                    store_ssm_row4(ssm_commit, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, s_reg4[d]);
                }
            }
        }
        __syncthreads();
    }

    if (!(flags & Q4G_FLAG_REPLAY_SSM)) {
        if constexpr (SSM16) {
#pragma unroll
            for (int d = 0; d < DV_PER_SUBW; ++d) {
                const int dv = dv0 + sub_w + d * 8;
                store_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, s_reg8[d]);
            }
        } else {
#pragma unroll
            for (int d = 0; d < DV_PER_WARP; ++d) {
                const int dv = dv0 + warp * DV_PER_WARP + d;
                store_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, s_reg4[d]);
            }
        }
    }
}

// Race-free GDN conv_state shift (1 thread per channel across all 8192 QKV channels).
// Must run AFTER k_gdn_ssm_exact / k_gdn_state_replay_exact so all (sp, hv) blocks read
// the identical pre-step conv_state with zero inter-block race!
__global__ void __launch_bounds__(256)
k_gdn_conv_shift(const __nv_bfloat16* __restrict__ qkv,
                 __nv_bfloat16* __restrict__ conv_state,
                 int rows, int ch) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= ch || rows <= 0) return;
    __nv_bfloat16 s0 = conv_state[static_cast<size_t>(0) * ch + c];
    __nv_bfloat16 s1 = conv_state[static_cast<size_t>(1) * ch + c];
    __nv_bfloat16 s2 = conv_state[static_cast<size_t>(2) * ch + c];
    if (rows >= 3) {
        s0 = qkv[static_cast<size_t>(rows - 3) * ch + c];
        s1 = qkv[static_cast<size_t>(rows - 2) * ch + c];
        s2 = qkv[static_cast<size_t>(rows - 1) * ch + c];
    } else if (rows == 2) {
        s0 = s2;
        s1 = qkv[static_cast<size_t>(0) * ch + c];
        s2 = qkv[static_cast<size_t>(1) * ch + c];
    } else {
        s0 = s1;
        s1 = s2;
        s2 = qkv[static_cast<size_t>(0) * ch + c];
    }
    conv_state[static_cast<size_t>(0) * ch + c] = s0;
    conv_state[static_cast<size_t>(1) * ch + c] = s1;
    conv_state[static_cast<size_t>(2) * ch + c] = s2;
}

__global__ void __launch_bounds__(128)
k_gdn_rmsnorm_sigmoid_gate(const __nv_bfloat16* __restrict__ z,
                           const __nv_bfloat16* __restrict__ norm_w,
                           __nv_bfloat16* __restrict__ y,
                           int m, int nv, float eps) {
    const int head_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (head_idx >= m * nv) return;

    const size_t off = static_cast<size_t>(head_idx) * 128 + 4 * lane;
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + 4 * lane));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + 4 * lane + 2));
    pdl_wait();
    const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(y + off));
    const float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(y + off + 2));
    const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z + off));
    const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z + off + 2));

    float ss = y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(
        (y0.x * inv * w0.x) * fast_sigmoid_f32(z0.x),
        (y0.y * inv * w0.y) * fast_sigmoid_f32(z0.y));
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(
        (y1.x * inv * w1.x) * fast_sigmoid_f32(z1.x),
        (y1.y * inv * w1.y) * fast_sigmoid_f32(z1.y));
    *reinterpret_cast<__nv_bfloat162*>(y + off) = o0;
    *reinterpret_cast<__nv_bfloat162*>(y + off + 2) = o1;
    pdl_launch();
}

// ============================================================================
// 7B. Exact C=64 Tensor Core Chunked WY GDN Prefill with Qwen4 Sigmoid Gate
//     Supports both FP32 and BF16 ssm_state (Q4G_FLAG_SSM_BF16), 48 KiB SMEM, 0 B spills.
// ============================================================================
__global__ void __launch_bounds__(128)
k_gdn_wy_k1_dyn_g(const __nv_bfloat16* __restrict__ qkv,
                  const __nv_bfloat16* __restrict__ a_proj,
                  const __nv_bfloat16* __restrict__ b_proj,
                  const __nv_bfloat16* __restrict__ conv_w,
                  const float* __restrict__ a_log,
                  const float* __restrict__ dt_bias,
                  const __nv_bfloat16* __restrict__ conv_state,
                  half* __restrict__ q_out,
                  half* __restrict__ k_out,
                  half* __restrict__ a_mat_out,
                  half* __restrict__ qkg_out,
                  float* __restrict__ lg_out,
                  float* __restrict__ beta_out,
                  int T) {
    constexpr int C = 64, NK = 16, NV = 32, DK = 128, DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV;

    const int chunk = static_cast<int>(blockIdx.x);
    const int hv    = static_cast<int>(blockIdx.y);
    const int hk    = hv >> 1;
    const int t0    = chunk * C;
    const int rows  = imin_g(C, T - t0);
    if (rows <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(128) uint8_t smem[];
    half (*Q_s)[DK] = reinterpret_cast<half (*)[DK]>(smem);
    half (*K_s)[DK] = reinterpret_cast<half (*)[DK]>(smem + 16384);
    float (*A_s)[C] = reinterpret_cast<float (*)[C]>(smem + 32768);
    __shared__ float g_cum[C], b_s[C];

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const float q_scale = rsqrtf(static_cast<float>(DK));

    if (tid < C) {
        if (tid < rows) {
            const float a_val = __bfloat162float(a_proj[(t0 + tid) * NV + hv]);
            const float b_val = __bfloat162float(b_proj[(t0 + tid) * NV + hv]);
            g_cum[tid] = -__expf(a_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
            b_s[tid]   = sigmoid_f32(b_val);
        } else {
            g_cum[tid] = 0.0f;
            b_s[tid]   = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float run = 0.0f;
        for (int r = 0; r < C; ++r) {
            run += g_cum[r];
            g_cum[r] = run;
            if (r < rows) {
                lg_out[(t0 + r) * NV + hv]   = run;
                beta_out[(t0 + r) * NV + hv] = b_s[r];
            }
        }
    }

    {
        const int d4 = lane * 4;
        float cw_q4[4][4], cw_k4[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load4_bf16_g(conv_w, static_cast<size_t>(q_base + d4 + j) * 4, cw_q4[j]);
            load4_bf16_g(conv_w, static_cast<size_t>(k_base + d4 + j) * 4, cw_k4[j]);
        }
        auto read_hist4 = [&](int pos, int ch_off, float (&out)[4]) {
            if (pos < 0) {
                load4_bf16_g(conv_state, static_cast<size_t>(pos + 3) * CH + ch_off, out);
            } else {
                load4_bf16_g(qkv, static_cast<size_t>(pos) * CH + ch_off, out);
            }
        };
        const int r_begin = warp * 16;
        const int r_end   = imin_g(r_begin + 16, rows);
        float qh0[4], qh1[4], qh2[4], kh0[4], kh1[4], kh2[4];
        if (r_begin < rows) {
            read_hist4(t0 + r_begin - 3, q_base + d4, qh0);
            read_hist4(t0 + r_begin - 2, q_base + d4, qh1);
            read_hist4(t0 + r_begin - 1, q_base + d4, qh2);
            read_hist4(t0 + r_begin - 3, k_base + d4, kh0);
            read_hist4(t0 + r_begin - 2, k_base + d4, kh1);
            read_hist4(t0 + r_begin - 1, k_base + d4, kh2);
        }
        for (int r = r_begin; r < r_end; ++r) {
            float qn[4], kn[4], qc[4], kc[4];
            load4_bf16_g(qkv, static_cast<size_t>(t0 + r) * CH + q_base + d4, qn);
            load4_bf16_g(qkv, static_cast<size_t>(t0 + r) * CH + k_base + d4, kn);
            float qsq = 0.0f, ksq = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qc[j] = silu_f32(qh0[j] * cw_q4[j][0] + qh1[j] * cw_q4[j][1] + qh2[j] * cw_q4[j][2] + qn[j] * cw_q4[j][3]);
                kc[j] = silu_f32(kh0[j] * cw_k4[j][0] + kh1[j] * cw_k4[j][1] + kh2[j] * cw_k4[j][2] + kn[j] * cw_k4[j][3]);
                qh0[j] = qh1[j]; qh1[j] = qh2[j]; qh2[j] = qn[j];
                kh0[j] = kh1[j]; kh1[j] = kh2[j]; kh2[j] = kn[j];
                qsq = __fmaf_rn(qc[j], qc[j], qsq);
                ksq = __fmaf_rn(kc[j], kc[j], ksq);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
                ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
            }
            const float rq = rsqrtf(qsq + 1e-6f) * q_scale;
            const float rk = rsqrtf(ksq + 1e-6f);
#pragma unroll
            for (int j = 0; j < 4; ++j) { qc[j] *= rq; kc[j] *= rk; }
            store4_f16_g(&Q_s[r][0], d4, qc);
            store4_f16_g(&K_s[r][0], d4, kc);
            if ((hv & 1) == 0) {
                store4_f16_g(q_out, (static_cast<size_t>(t0 + r) * NK + hk) * DK + d4, qc);
                store4_f16_g(k_out, (static_cast<size_t>(t0 + r) * NK + hk) * DK + d4, kc);
            }
        }
        for (int r = imax_g(r_begin, rows); r < r_begin + 16; ++r) {
            *reinterpret_cast<uint2*>(&Q_s[r][d4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&K_s[r][d4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const size_t mat_base = (static_cast<size_t>(chunk) * NV + hv) * C * C;
    {
        constexpr float LOG2E = 1.4426950408889634f;
        const int g = lane >> 2;
        const int t = lane & 3;
        float qk_acc[8][4];
        float kk_acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) { qk_acc[j][e] = 0.0f; kk_acc[j][e] = 0.0f; }

        const int r_ld = warp * 16 + (lane & 15);
        const int c_ld = (lane >> 4) * 8;
        for (int dd = 0; dd < DK; dd += 16) {
            uint32_t aq[4], ak[4];
            ldmatrix4_g(aq, &Q_s[r_ld][dd + c_ld]);
            ldmatrix4_g(ak, &K_s[r_ld][dd + c_ld]);
#pragma unroll
            for (int j16 = 0; j16 < 4; ++j16) {
                if (j16 > warp) break;
                uint32_t bk[4];
                ldmatrix4_g(bk, &K_s[j16 * 16 + (lane & 15)][dd + c_ld]);
                const uint32_t b0[2] = {bk[0], bk[2]};
                const uint32_t b1[2] = {bk[1], bk[3]};
                mma_f16_m16n8k16_g(qk_acc[j16 * 2 + 0], aq, b0);
                mma_f16_m16n8k16_g(qk_acc[j16 * 2 + 1], aq, b1);
                mma_f16_m16n8k16_g(kk_acc[j16 * 2 + 0], ak, b0);
                mma_f16_m16n8k16_g(kk_acc[j16 * 2 + 1], ak, b1);
            }
        }
        const int i0 = warp * 16 + g;
        const int i1 = i0 + 8;
        const float gi0 = g_cum[i0], gi1 = g_cum[i1];
        const float bi0 = b_s[i0],   bi1 = b_s[i1];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c0 = j * 8 + 2 * t;
            const int c1 = c0 + 1;
            const float gj0 = g_cum[c0], gj1 = g_cum[c1];

            const bool ok00 = (i0 >= c0 && i0 < rows);
            const bool ok01 = (i0 >= c1 && i0 < rows);
            const bool ok10 = (i1 >= c0 && i1 < rows);
            const bool ok11 = (i1 >= c1 && i1 < rows);

            const float gd00 = ok00 ? ex2_approx_f32((gi0 - gj0) * LOG2E) : 0.0f;
            const float gd01 = ok01 ? ex2_approx_f32((gi0 - gj1) * LOG2E) : 0.0f;
            const float gd10 = ok10 ? ex2_approx_f32((gi1 - gj0) * LOG2E) : 0.0f;
            const float gd11 = ok11 ? ex2_approx_f32((gi1 - gj1) * LOG2E) : 0.0f;

            qkg_out[mat_base + i0 * C + c0] = __float2half_rn(ok00 ? qk_acc[j][0] * gd00 : 0.0f);
            qkg_out[mat_base + i0 * C + c1] = __float2half_rn(ok01 ? qk_acc[j][1] * gd01 : 0.0f);
            qkg_out[mat_base + i1 * C + c0] = __float2half_rn(ok10 ? qk_acc[j][2] * gd10 : 0.0f);
            qkg_out[mat_base + i1 * C + c1] = __float2half_rn(ok11 ? qk_acc[j][3] * gd11 : 0.0f);

            A_s[i0][c0] = (i0 > c0 && i0 < rows) ? (bi0 * gd00 * kk_acc[j][0]) : ((i0 == c0) ? 1.0f : 0.0f);
            A_s[i0][c1] = (i0 > c1 && i0 < rows) ? (bi0 * gd01 * kk_acc[j][1]) : ((i0 == c1) ? 1.0f : 0.0f);
            A_s[i1][c0] = (i1 > c0 && i1 < rows) ? (bi1 * gd10 * kk_acc[j][2]) : ((i1 == c0) ? 1.0f : 0.0f);
            A_s[i1][c1] = (i1 > c1 && i1 < rows) ? (bi1 * gd11 * kk_acc[j][3]) : ((i1 == c1) ? 1.0f : 0.0f);
        }
    }
    __syncthreads();

    {
        const int b0 = warp * 16;
        for (int i = 1; i < 16; ++i) {
            float inv_val = 0.0f;
            if (lane < i) {
                float sum = -A_s[b0 + i][b0 + lane];
                for (int km = lane + 1; km < i; ++km) {
                    sum = __fmaf_rn(-A_s[b0 + i][b0 + km], A_s[b0 + km][b0 + lane], sum);
                }
                inv_val = sum;
            }
            __syncwarp();
            if (lane < i) A_s[b0 + i][b0 + lane] = inv_val;
            __syncwarp();
        }
        __syncthreads();

        half (*Ah)[C] = reinterpret_cast<half (*)[C]>(smem);
        half (*Th)[C] = reinterpret_cast<half (*)[C]>(smem + 8192);
        for (int idx = tid; idx < C * C; idx += 128) {
            Ah[idx >> 6][idx & 63] = __float2half_rn(A_s[idx >> 6][idx & 63]);
        }
        __syncthreads();

        const int g = lane >> 2;
        const int t = lane & 3;
        const int r_ld = lane & 15;
        const int c_ld = (lane >> 4) * 8;

        auto mma_16x16_store = [&](half (*dst)[C], int dr, int dc,
                                   const half (*lhs)[C], int lr, int lc,
                                   const half (*rhs)[C], int rr, int rc,
                                   int k_blks, float sign_mul) {
            float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
            for (int kb = 0; kb < k_blks; ++kb) {
                uint32_t af[4], bf[4];
                ldmatrix4_g(af, &lhs[lr + r_ld][lc + kb * 16 + c_ld]);
                ldmatrix4_trans_g(bf, &rhs[rr + kb * 16 + r_ld][rc + c_ld]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16_g(c0, af, b0);
                mma_f16_m16n8k16_g(c1, af, b1);
            }
            const half2 p00 = __floats2half2_rn(sign_mul * c0[0], sign_mul * c0[1]);
            const half2 p01 = __floats2half2_rn(sign_mul * c1[0], sign_mul * c1[1]);
            const half2 p10 = __floats2half2_rn(sign_mul * c0[2], sign_mul * c0[3]);
            const half2 p11 = __floats2half2_rn(sign_mul * c1[2], sign_mul * c1[3]);
            *reinterpret_cast<uint32_t*>(&dst[dr + g][dc + 2 * t])         = *reinterpret_cast<const uint32_t*>(&p00);
            *reinterpret_cast<uint32_t*>(&dst[dr + g][dc + 8 + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p01);
            *reinterpret_cast<uint32_t*>(&dst[dr + g + 8][dc + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p10);
            *reinterpret_cast<uint32_t*>(&dst[dr + g + 8][dc + 8 + 2 * t]) = *reinterpret_cast<const uint32_t*>(&p11);
        };

        if (warp == 0) mma_16x16_store(Th, 16,  0, Ah, 16, 16, Ah, 16,  0, 1,  1.0f);
        if (warp == 1) mma_16x16_store(Th, 48, 32, Ah, 48, 48, Ah, 48, 32, 1,  1.0f);
        __syncthreads();
        if (warp == 0) mma_16x16_store(Ah, 16,  0, Th, 16,  0, Ah,  0,  0, 1, -1.0f);
        if (warp == 1) mma_16x16_store(Ah, 48, 32, Th, 48, 32, Ah, 32, 32, 1, -1.0f);
        __syncthreads();

        const int wr = warp >> 1;
        const int wc = warp & 1;
        mma_16x16_store(Th, 32 + wr * 16, wc * 16, Ah, 32 + wr * 16, 32, Ah, 32, wc * 16, 2,  1.0f);
        __syncthreads();
        mma_16x16_store(Ah, 32 + wr * 16, wc * 16, Th, 32 + wr * 16,  0, Ah,  0, wc * 16, 2, -1.0f);
        __syncthreads();

        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3, c8 = (i & 7) * 8;
            *reinterpret_cast<uint4*>(a_mat_out + mat_base + r * C + c8) = *reinterpret_cast<const uint4*>(&Ah[r][c8]);
        }
    }
}

__global__ void __launch_bounds__(128, 2)
k_gdn_wy_k2_g(const __nv_bfloat16* __restrict__ qkv,
              const __nv_bfloat16* __restrict__ conv_w,
              const __nv_bfloat16* __restrict__ conv_state,
              const half* __restrict__ q_in,
              const half* __restrict__ k_in,
              const half* __restrict__ a_mat_in,
              const half* __restrict__ qkg_in,
              const float* __restrict__ lg_in,
              const float* __restrict__ beta_in,
              float* __restrict__ ssm_state,
              __nv_bfloat16* __restrict__ y_raw,
              int T, uint32_t flags) {
    constexpr int C = 64, NK = 16, NV = 32, DK = 128, DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV;

    const int sp      = static_cast<int>(blockIdx.x);
    const int hv      = static_cast<int>(blockIdx.y);
    const int hk      = hv >> 1;
    const int dv0     = sp * 32;
    const int nchunks = (T + C - 1) / C;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wd   = warp >> 1;
    const int wk   = warp & 1;

    extern __shared__ __align__(128) uint8_t smem[];
    half (*K_s)[DK] = reinterpret_cast<half (*)[DK]>(smem);
    half (*Q_s)[DK] = reinterpret_cast<half (*)[DK]>(smem + 16384);
    half (*A_s)[C]  = reinterpret_cast<half (*)[C]>(smem + 32768);
    half (*U_s)[32] = reinterpret_cast<half (*)[32]>(smem + 40960);
    half (*W_s)[32] = reinterpret_cast<half (*)[32]>(smem + 45056);

    __shared__ float lg_s[C], b_s[C];
    __shared__ float cw_v[32][4];
    __shared__ float vh[3][32];

    const int v_base = 2 * NK * DK + hv * DV + dv0;
    if (tid < 32) {
        load4_bf16_g(conv_w, static_cast<size_t>(v_base + tid) * 4, cw_v[tid]);
        for (int tap = 0; tap < 3; ++tap)
            vh[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
    }

    float S_reg[8][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    if (flags & Q4G_FLAG_SSM_FP16) {
        const half* ssm_h = reinterpret_cast<const half*>(ssm_state);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = dv0 + wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            const float2 p0 = __half22float2(*reinterpret_cast<const half2*>(ssm_h + s_head_base + static_cast<size_t>(d0) * DK + c0));
            const float2 p1 = __half22float2(*reinterpret_cast<const half2*>(ssm_h + s_head_base + static_cast<size_t>(d0 + 8) * DK + c0));
            S_reg[k8][0] = p0.x; S_reg[k8][1] = p0.y;
            S_reg[k8][2] = p1.x; S_reg[k8][3] = p1.y;
        }
    } else if (flags & (Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) {
        const __nv_bfloat16* ssm_b = reinterpret_cast<const __nv_bfloat16*>(ssm_state);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = dv0 + wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ssm_b + s_head_base + static_cast<size_t>(d0) * DK + c0));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ssm_b + s_head_base + static_cast<size_t>(d0 + 8) * DK + c0));
            S_reg[k8][0] = p0.x; S_reg[k8][1] = p0.y;
            S_reg[k8][2] = p1.x; S_reg[k8][3] = p1.y;
        }
    } else {
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = dv0 + wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            S_reg[k8][0] = ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0];
            S_reg[k8][1] = ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0 + 1];
            S_reg[k8][2] = ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0];
            S_reg[k8][3] = ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0 + 1];
        }
    }
    __syncthreads();

    for (int ch = 0; ch < nchunks; ++ch) {
        const int t0 = ch * C;
        const int rows = imin_g(C, T - t0);
        const size_t mat_base = (static_cast<size_t>(ch) * NV + hv) * C * C;

        if (tid < C) {
            lg_s[tid] = (tid < rows) ? lg_in[(t0 + tid) * NV + hv] : 0.0f;
            b_s[tid]  = (tid < rows) ? beta_in[(t0 + tid) * NV + hv] : 0.0f;
        }
        __syncthreads();

        for (int i = tid; i < C * (DK / 8); i += 128) {
            const int r = i >> 4;
            const int c8 = (i & 15) * 8;
            cp16z_g(&Q_s[r][c8], q_in + (static_cast<size_t>(t0 + imin_g(r, rows - 1)) * NK + hk) * DK + c8, r < rows);
            cp16z_g(&K_s[r][c8], k_in + (static_cast<size_t>(t0 + imin_g(r, rows - 1)) * NK + hk) * DK + c8, r < rows);
        }
        __nv_bfloat16 (*V_in_s)[32] = reinterpret_cast<__nv_bfloat16 (*)[32]>(W_s);
        for (int i = tid; i < C * 4; i += 128) {
            const int r = i >> 2;
            const int c8 = (i & 3) * 8;
            cp16z_g(&V_in_s[r][c8], qkv + static_cast<size_t>(t0 + imin_g(r, rows - 1)) * CH + v_base + c8, r < rows);
        }
        cp_commit_g();

        half (*S_s)[DK] = reinterpret_cast<half (*)[DK]>(smem + 32768);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            const half2 p0 = __floats2half2_rn(S_reg[k8][0], S_reg[k8][1]);
            const half2 p1 = __floats2half2_rn(S_reg[k8][2], S_reg[k8][3]);
            *reinterpret_cast<uint32_t*>(&S_s[d0][c0])     = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(&S_s[d0 + 8][c0]) = *reinterpret_cast<const uint32_t*>(&p1);
        }
        cp_wait_g<0>();
        __syncthreads();

        if (tid < 32) {
            float v0 = vh[0][tid], v1 = vh[1][tid], v2 = vh[2][tid];
            const float c0 = cw_v[tid][0], c1 = cw_v[tid][1], c2 = cw_v[tid][2], c3 = cw_v[tid][3];
            for (int r = 0; r < rows; ++r) {
                const float vn = __bfloat162float(V_in_s[r][tid]);
                const float vc = silu_f32(v0 * c0 + v1 * c1 + v2 * c2 + vn * c3);
                v0 = v1; v1 = v2; v2 = vn;
                U_s[r][tid] = __float2half_rn(vc);
            }
            vh[0][tid] = v0; vh[1][tid] = v1; vh[2][tid] = v2;
            for (int r = rows; r < C; ++r) U_s[r][tid] = __float2half_rn(0.0f);
        }
        __syncthreads();

        const float g_end = lg_s[rows - 1];
        float (*Y_inter_s)[32] = reinterpret_cast<float (*)[32]>(smem + 16384);
        {
            constexpr float LOG2E = 1.4426950408889634f;
            float ks_acc[4][4], qs_acc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) { ks_acc[j][e] = 0.0f; qs_acc[j][e] = 0.0f; }

            const int r_ld = warp * 16 + (lane & 15);
            const int c_ld = (lane >> 4) * 8;
            for (int dd = 0; dd < DK; dd += 16) {
                uint32_t ak[4], aq[4];
                ldmatrix4_g(ak, &K_s[r_ld][dd + c_ld]);
                ldmatrix4_g(aq, &Q_s[r_ld][dd + c_ld]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bs[4];
                    ldmatrix4_g(bs, &S_s[j16 * 16 + (lane & 15)][dd + c_ld]);
                    const uint32_t b0[2] = {bs[0], bs[2]};
                    const uint32_t b1[2] = {bs[1], bs[3]};
                    mma_f16_m16n8k16_g(ks_acc[j16 * 2 + 0], ak, b0);
                    mma_f16_m16n8k16_g(ks_acc[j16 * 2 + 1], ak, b1);
                    mma_f16_m16n8k16_g(qs_acc[j16 * 2 + 0], aq, b0);
                    mma_f16_m16n8k16_g(qs_acc[j16 * 2 + 1], aq, b1);
                }
            }
            __syncthreads();
            const int r0 = warp * 16 + g;
            const int r1 = r0 + 8;
            const float ge0  = (r0 < rows) ? ex2_approx_f32(lg_s[r0] * LOG2E) : 0.0f;
            const float ge1  = (r1 < rows) ? ex2_approx_f32(lg_s[r1] * LOG2E) : 0.0f;
            const float b0_s = b_s[r0];
            const float b1_s = b_s[r1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * t;
                const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&U_s[r0][c0]));
                const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&U_s[r1][c0]));
                const half2 w0 = __floats2half2_rn(b0_s * (v0.x - ge0 * ks_acc[j][0]),
                                                   b0_s * (v0.y - ge0 * ks_acc[j][1]));
                const half2 w1 = __floats2half2_rn(b1_s * (v1.x - ge1 * ks_acc[j][2]),
                                                   b1_s * (v1.y - ge1 * ks_acc[j][3]));
                *reinterpret_cast<uint32_t*>(&W_s[r0][c0]) = *reinterpret_cast<const uint32_t*>(&w0);
                *reinterpret_cast<uint32_t*>(&W_s[r1][c0]) = *reinterpret_cast<const uint32_t*>(&w1);
                Y_inter_s[r0][c0]     = ge0 * qs_acc[j][0];
                Y_inter_s[r0][c0 + 1] = ge0 * qs_acc[j][1];
                Y_inter_s[r1][c0]     = ge1 * qs_acc[j][2];
                Y_inter_s[r1][c0 + 1] = ge1 * qs_acc[j][3];
            }
        }
        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3, c8 = (i & 7) * 8;
            cp16_g(&A_s[r][c8], a_mat_in + mat_base + r * C + c8);
        }
        cp_commit_g();
        cp_wait_g<0>();
        __syncthreads();

        {
            float u_acc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) u_acc[j][e] = 0.0f;

            const int r_a = warp * 16 + (lane & 15);
            const int c_a = (lane >> 4) * 8;
            for (int kk = 0; kk < C; kk += 16) {
                uint32_t af[4];
                ldmatrix4_g(af, &A_s[r_a][kk + c_a]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bf[4];
                    ldmatrix4_trans_g(bf, &W_s[kk + (lane & 15)][j16 * 16 + (lane >> 4) * 8]);
                    const uint32_t b0[2] = {bf[0], bf[1]};
                    const uint32_t b1[2] = {bf[2], bf[3]};
                    mma_f16_m16n8k16_g(u_acc[j16 * 2 + 0], af, b0);
                    mma_f16_m16n8k16_g(u_acc[j16 * 2 + 1], af, b1);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half2 u0 = __floats2half2_rn(u_acc[j][0], u_acc[j][1]);
                const half2 u1 = __floats2half2_rn(u_acc[j][2], u_acc[j][3]);
                *reinterpret_cast<uint32_t*>(&U_s[warp * 16 + g][j * 8 + 2 * t])     = *reinterpret_cast<const uint32_t*>(&u0);
                *reinterpret_cast<uint32_t*>(&U_s[warp * 16 + g + 8][j * 8 + 2 * t]) = *reinterpret_cast<const uint32_t*>(&u1);
            }
        }
        __syncthreads();

        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3, c8 = (i & 7) * 8;
            cp16_g(&A_s[r][c8], qkg_in + mat_base + r * C + c8);
        }
        cp_commit_g();
        cp_wait_g<0>();
        __syncthreads();
        {
            float o_acc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) o_acc[j][e] = 0.0f;

            const int r_a = warp * 16 + (lane & 15);
            const int c_a = (lane >> 4) * 8;
            for (int kk = 0; kk < C; kk += 16) {
                uint32_t af[4];
                ldmatrix4_g(af, &A_s[r_a][kk + c_a]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bf[4];
                    ldmatrix4_trans_g(bf, &U_s[kk + (lane & 15)][j16 * 16 + (lane >> 4) * 8]);
                    const uint32_t b0[2] = {bf[0], bf[1]};
                    const uint32_t b1[2] = {bf[2], bf[3]};
                    mma_f16_m16n8k16_g(o_acc[j16 * 2 + 0], af, b0);
                    mma_f16_m16n8k16_g(o_acc[j16 * 2 + 1], af, b1);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = warp * 16 + g, r1 = r0 + 8;
                const int c0 = j * 8 + 2 * t;
                if (r0 < rows) {
                    const __nv_bfloat162 y0 = __floats2bfloat162_rn(
                        Y_inter_s[r0][c0] + o_acc[j][0], Y_inter_s[r0][c0 + 1] + o_acc[j][1]);
                    *reinterpret_cast<uint32_t*>(y_raw + static_cast<size_t>(t0 + r0) * (NV * DV) + hv * DV + dv0 + c0) =
                        *reinterpret_cast<const uint32_t*>(&y0);
                }
                if (r1 < rows) {
                    const __nv_bfloat162 y1 = __floats2bfloat162_rn(
                        Y_inter_s[r1][c0] + o_acc[j][2], Y_inter_s[r1][c0 + 1] + o_acc[j][3]);
                    *reinterpret_cast<uint32_t*>(y_raw + static_cast<size_t>(t0 + r1) * (NV * DV) + hv * DV + dv0 + c0) =
                        *reinterpret_cast<const uint32_t*>(&y1);
                }
            }
        }
        __syncthreads();

        constexpr float LOG2E_P5 = 1.4426950408889634f;
        const float dec_end = ex2_approx_f32(g_end * LOG2E_P5);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            S_reg[k8][0] *= dec_end; S_reg[k8][1] *= dec_end;
            S_reg[k8][2] *= dec_end; S_reg[k8][3] *= dec_end;
        }
        for (int idx = tid; idx < rows * 32; idx += 128) {
            const int r = idx >> 5, c = idx & 31;
            W_s[r][c] = __float2half_rn(__half2float(U_s[r][c]) * ex2_approx_f32((g_end - lg_s[r]) * LOG2E_P5));
        }
        for (int idx = tid; idx < (C - rows) * 32; idx += 128) {
            const int r = rows + (idx >> 5), c = idx & 31;
            W_s[r][c] = __float2half_rn(0.0f);
        }
        __syncthreads();

        for (int r0 = 0; r0 < C; r0 += 16) {
            uint32_t af[4];
            const int ar = r0 + (lane & 7) + ((lane >> 4) & 1) * 8;
            const int ac = wd * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix4_trans_g(af, &W_s[ar][ac]);
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t bf[4];
                ldmatrix4_trans_g(bf, &K_s[r0 + (lane & 15)][wk * 64 + k16 * 16 + (lane >> 4) * 8]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16_g(S_reg[k16 * 2 + 0], af, b0);
                mma_f16_m16n8k16_g(S_reg[k16 * 2 + 1], af, b1);
            }
        }
        __syncthreads();
    }

    if (flags & Q4G_FLAG_SSM_FP16) {
        half* ssm_h = reinterpret_cast<half*>(ssm_state);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = dv0 + wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            *reinterpret_cast<half2*>(ssm_h + s_head_base + static_cast<size_t>(d0) * DK + c0) =
                __floats2half2_rn(fminf(fmaxf(S_reg[k8][0], -65504.0f), 65504.0f), fminf(fmaxf(S_reg[k8][1], -65504.0f), 65504.0f));
            *reinterpret_cast<half2*>(ssm_h + s_head_base + static_cast<size_t>(d0 + 8) * DK + c0) =
                __floats2half2_rn(fminf(fmaxf(S_reg[k8][2], -65504.0f), 65504.0f), fminf(fmaxf(S_reg[k8][3], -65504.0f), 65504.0f));
        }
    } else if (flags & (Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) {
        __nv_bfloat16* ssm_b = reinterpret_cast<__nv_bfloat16*>(ssm_state);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = dv0 + wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(ssm_b + s_head_base + static_cast<size_t>(d0) * DK + c0)     = __floats2bfloat162_rn(S_reg[k8][0], S_reg[k8][1]);
            *reinterpret_cast<__nv_bfloat162*>(ssm_b + s_head_base + static_cast<size_t>(d0 + 8) * DK + c0) = __floats2bfloat162_rn(S_reg[k8][2], S_reg[k8][3]);
        }
    } else {
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int d0 = dv0 + wd * 16 + g;
            const int c0 = wk * 64 + k8 * 8 + 2 * t;
            ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0]     = S_reg[k8][0];
            ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0 + 1] = S_reg[k8][1];
            ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0]     = S_reg[k8][2];
            ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0 + 1] = S_reg[k8][3];
        }
    }
}

// ============================================================================
// 8. Fused Full-Attention QKV Prep:
//    - De-interleaves q_raw [M, nq, 2, hd] -> Q [M, nq, hd] + Q_gate [M, nq, hd]
//    - Applies per-head RMSNorm (with +1.0 already folded into q_nw / k_nw at load!)
//    - Applies NeoX half-rotated partial RoPE on [0, rope_dim) pairing (d, d + rope_dim/2)
//    - Scatters K [M, nkv, hd] and V [M, nkv, hd] into paged k_cache / v_cache!
// ============================================================================
__global__ void __launch_bounds__(256)
k_full_attn_qkv_prep(const __nv_bfloat16* __restrict__ q_raw,
                     const __nv_bfloat16* __restrict__ k_in,
                     const __nv_bfloat16* __restrict__ v_in,
                     const __nv_bfloat16* __restrict__ q_nw,
                     const __nv_bfloat16* __restrict__ k_nw,
                     const int32_t* __restrict__ positions,
                     const int32_t* __restrict__ page_table,
                     __nv_bfloat16* __restrict__ k_cache,
                     __nv_bfloat16* __restrict__ v_cache,
                     __nv_bfloat16* __restrict__ q_out,
                     __nv_bfloat16* __restrict__ q_gate_out,
                     int m, int page_size, int nq, int nkv, int hd,
                     int rope_dim, float rope_theta, float eps) {
    // Grid: (nq + nkv, m), Block: 256 threads (1 thread = 1 head_dim element for hd=256!)
    const int head_idx = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= m || head_idx >= (nq + nkv) || tid >= hd) return;

    const bool is_k = (head_idx >= nq);
    const int h = is_k ? (head_idx - nq) : head_idx;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v_val = 0.0f;
    if (!is_k) {
        // q_raw layout: [M, nq, 2, hd] -> Q is slot 0, Q_gate is slot 1
        const size_t q_base = (static_cast<size_t>(row) * nq + h) * 2 * hd;
        v_val = __bfloat162float(q_raw[q_base + tid]);
        q_gate_out[(static_cast<size_t>(row) * nq + h) * hd + tid] = q_raw[q_base + hd + tid];
    } else {
        v_val = __bfloat162float(k_in[(static_cast<size_t>(row) * nkv + h) * hd + tid]);
    }

    float ss = v_val * v_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[8];
    __shared__ float normed_s[256];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(hd) + eps);
    }
    __syncthreads();

    const float nw = __bfloat162float((is_k ? k_nw : q_nw)[tid]);
    normed_s[tid] = v_val * ws[0] * nw;
    __syncthreads();

    // NeoX partial RoPE on [0, rope_dim): pairs (d, d + half_r) for d in 0..half_r-1
    const int half_r = rope_dim >> 1;
    float out_v = normed_s[tid];
    if (tid < rope_dim) {
        const float pos = static_cast<float>(positions[row]);
        const int pair_d = (tid < half_r) ? tid : (tid - half_r);
        const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) / static_cast<float>(rope_dim));
        float s_ang, c_ang;
        __sincosf(pos * freq, &s_ang, &c_ang);
        const float x0 = normed_s[pair_d];
        const float x1 = normed_s[pair_d + half_r];
        out_v = (tid < half_r) ? (x0 * c_ang - x1 * s_ang) : (x0 * s_ang + x1 * c_ang);
    }

    if (!is_k) {
        q_out[(static_cast<size_t>(row) * nq + h) * hd + tid] = __float2bfloat16_rn(out_v);
    } else {
        const int pos = positions[row];
        const int pg = page_table[pos / page_size];
        const int off = pos % page_size;
        const size_t dst_idx = ((static_cast<size_t>(pg) * page_size + off) * nkv + h) * hd + tid;
        k_cache[dst_idx] = __float2bfloat16_rn(out_v);
        v_cache[dst_idx] = v_in[(static_cast<size_t>(row) * nkv + h) * hd + tid];
    }
}

// ============================================================================
// 9. CUDA-Graph-Safe Paged GQA Decode (reads seq_len = positions[m-1] + 1 from device!)
//    Allows capturing ONE static CUDA Graph per M that works across ALL sequence lengths!
// ============================================================================
__global__ void __launch_bounds__(512, 2)
k_attn_decode_gqa_dyn(const __nv_bfloat16* __restrict__ q,
                      const __nv_bfloat16* __restrict__ q_gate,
                      const __nv_bfloat16* __restrict__ k_cache,
                      const __nv_bfloat16* __restrict__ v_cache,
                      const int32_t* __restrict__ page_table,
                      const int32_t* __restrict__ positions,
                      __nv_bfloat16* __restrict__ y_out,
                      int m, int page_size, int nq, int nkv, int hd,
                      float scale, uint32_t flags) {
    const int hq = static_cast<int>(blockIdx.x);
    const int qr = static_cast<int>(blockIdx.y);
    if (hq >= nq || qr >= m) return;

    const int group = nq / nkv;
    const int hkv = hq / group;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31 -> 8 HD elements per lane
    const int d0 = lane * 8;

    const int kv_limit = (flags & Q4G_FLAG_CAUSAL) ? (positions[qr] + 1) : (positions[m - 1] + 1);

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[8];
    {
        const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
            q + (static_cast<size_t>(qr) * nq + hq) * hd + d0));
        const uint32_t raw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
            qv[2 * j]     = f2.x * scale * LOG2E;
            qv[2 * j + 1] = f2.y * scale * LOG2E;
        }
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float row_m = -1e30f;
    float row_l = 0.0f;

    const int num_pages = (kv_limit + page_size - 1) / page_size;
    const size_t kv_stride = static_cast<size_t>(nkv) * hd;

    for (int pg_idx = 0; pg_idx < num_pages; ++pg_idx) {
        const int pg_id = __ldg(page_table + pg_idx);
        const int rem = kv_limit - pg_idx * page_size;
        const int pg_lim = (rem < page_size) ? rem : page_size;
        const size_t pg_base = (static_cast<size_t>(pg_id) * page_size * nkv + hkv) * hd + d0;

        for (int off = warp; off < pg_lim; off += 16) {
            const size_t kv_off = pg_base + static_cast<size_t>(off) * kv_stride;
            const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
            const uint4 vu = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));

            const uint32_t kraw[4] = {ku.x, ku.y, ku.z, ku.w};
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw[j]));
                dot = __fmaf_rn(qv[2 * j], kf.x, __fmaf_rn(qv[2 * j + 1], kf.y, dot));
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

            const float new_m = fmaxf(row_m, dot);
            const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
            const float p = ex2_approx_f32(dot - new_m);
            row_l = row_l * alpha + p;
            row_m = new_m;

            const uint32_t vraw[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw[j]));
                acc[2 * j]     = __fmaf_rn(p, vf.x, acc[2 * j] * alpha);
                acc[2 * j + 1] = __fmaf_rn(p, vf.y, acc[2 * j + 1] * alpha);
            }
        }
    }

    __shared__ float sm_m[16], sm_l[16];
    __shared__ float sm_o[16][256];
    if (lane == 0) { sm_m[warp] = row_m; sm_l[warp] = row_l; }
#pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][d0 + j] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gm = sm_m[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) gm = fmaxf(gm, sm_m[w]);
        float w_sc[16], gl = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            w_sc[w] = (sm_l[w] > 0.0f) ? ex2_approx_f32(sm_m[w] - gm) : 0.0f;
            gl += sm_l[w] * w_sc[w];
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        float out8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) s = __fmaf_rn(sm_o[w][d0 + j], w_sc[w], s);
            out8[j] = s * inv_l;
        }
        if (q_gate) {
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(
                q_gate + (static_cast<size_t>(qr) * nq + hq) * hd + d0));
            const uint32_t graw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw[j]));
                out8[2 * j]     *= sigmoid_f32(gf.x);
                out8[2 * j + 1] *= sigmoid_f32(gf.y);
            }
        }
        __nv_bfloat162 p0 = __floats2bfloat162_rn(out8[0], out8[1]);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(out8[2], out8[3]);
        __nv_bfloat162 p2 = __floats2bfloat162_rn(out8[4], out8[5]);
        __nv_bfloat162 p3 = __floats2bfloat162_rn(out8[6], out8[7]);
        uint4 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&p0);
        ou.y = *reinterpret_cast<const uint32_t*>(&p1);
        ou.z = *reinterpret_cast<const uint32_t*>(&p2);
        ou.w = *reinterpret_cast<const uint32_t*>(&p3);
        *reinterpret_cast<uint4*>(y_out + (static_cast<size_t>(qr) * nq + hq) * hd + d0) = ou;
    }
}

// ============================================================================
// 10. Gather Paged K/V [0..S) into Contiguous Buffers for Union4 Prefill
// ============================================================================
__global__ void __launch_bounds__(256)
k_kv_gather_paged(const __nv_bfloat16* __restrict__ k_cache,
                  const __nv_bfloat16* __restrict__ v_cache,
                  const int32_t* __restrict__ page_table,
                  __nv_bfloat16* __restrict__ k_cont,
                  __nv_bfloat16* __restrict__ v_cont,
                  int s_len, int page_size, int nkv, int hd) {
    const int pos = static_cast<int>(blockIdx.x);
    if (pos >= s_len) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int pg = page_table[pos / page_size];
    const int off = pos % page_size;
    const int row_elems = nkv * hd;  // 512
    const int vec_n = row_elems >> 3;
    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (static_cast<size_t>(pg) * page_size + off) * row_elems);
    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (static_cast<size_t>(pg) * page_size + off) * row_elems);
    uint4* kd = reinterpret_cast<uint4*>(k_cont + static_cast<size_t>(pos) * row_elems);
    uint4* vd = reinterpret_cast<uint4*>(v_cont + static_cast<size_t>(pos) * row_elems);
    for (int i = tid; i < vec_n; i += 256) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

// ============================================================================
// 11 & 12. MoE Shared Expert SwiGLU + Sigmoid Gate Accumulate
// ============================================================================
__global__ void __launch_bounds__(256)
k_swiglu_mul(const __nv_bfloat16* __restrict__ gate,
             const __nv_bfloat16* __restrict__ up,
             __nv_bfloat16* __restrict__ out,
             int n_elems) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_elems) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16_rn(silu_f32(g) * u);
}

__global__ void __launch_bounds__(256)
k_shared_expert_accum(__nv_bfloat16* __restrict__ y_inout,
                      const __nv_bfloat16* __restrict__ sh_out,
                      const __nv_bfloat16* __restrict__ sh_gate_raw,
                      int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float sg = sigmoid_f32(__bfloat162float(sh_gate_raw[row]));
    __nv_bfloat16* yr = y_inout + static_cast<size_t>(row) * d;
    const __nv_bfloat16* sr = sh_out + static_cast<size_t>(row) * d;
    for (int c = tid * 2; c < d; c += 256 * 2) {
        const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(yr + c));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + c));
        *reinterpret_cast<__nv_bfloat162*>(yr + c) =
            __floats2bfloat162_rn(__fmaf_rn(sg, s2.x, y2.x), __fmaf_rn(sg, s2.y, y2.y));
    }
}

// ============================================================================
// 13. Exact Qwen4 PLE Layer (Layer 1):
//     - key = grouped_rmsnorm(key_raw, norm_key)  [M, 4, 2048]
//     - query = grouped_rmsnorm(H, norm_query)    [M, 4, 2048]
//     - dot = dot(query[s], key[s]) / sqrt(2048)
//     - gated[s, d] = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6))) * val[d]
//     - normed[s, d] = grouped_rmsnorm(gated[s], norm_conv[s])
//     - conv_out = silu(dilated_causal_conv1d(ple_conv_state, normed, conv_w, k=4, d=3))
//     - H += gated + conv_out
// ============================================================================
__global__ void __launch_bounds__(256)
k_ple_gate_and_norm(const __nv_bfloat16* __restrict__ h_in,
                    const __nv_bfloat16* __restrict__ key_raw,
                    const __nv_bfloat16* __restrict__ val_in,
                    const __nv_bfloat16* __restrict__ norm_key,
                    const __nv_bfloat16* __restrict__ norm_query,
                    const __nv_bfloat16* __restrict__ norm_conv,
                    __nv_bfloat16* __restrict__ gated_out,
                    __nv_bfloat16* __restrict__ normed_out,
                    int m, int d, float eps) {
    // Grid: (4, m), Block: 256 threads (1 CTA = 1 (row, stream))
    const int s = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (s >= 4 || row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t h_off = (static_cast<size_t>(row) * 4 + s) * d;
    const size_t w_off = static_cast<size_t>(s) * d;
    __shared__ float wq[8], wk[8], wd[8], wg[8];

    float q_ss = 0.0f, k_ss = 0.0f;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_in + h_off + i));
        const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_in + h_off + i + 2));
        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(key_raw + h_off + i));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(key_raw + h_off + i + 2));
        q_ss += q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
        k_ss += k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
        k_ss += __shfl_xor_sync(0xffffffffu, k_ss, off);
    }
    if (lane == 0) { wq[warp] = q_ss; wk[warp] = k_ss; }
    __syncthreads();
    if (warp == 0) {
        float qs = (lane < 8) ? wq[lane] : 0.0f;
        float ks = (lane < 8) ? wk[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            qs += __shfl_xor_sync(0xffffffffu, qs, off);
            ks += __shfl_xor_sync(0xffffffffu, ks, off);
        }
        if (lane == 0) {
            wq[0] = rsqrtf(qs / static_cast<float>(d) + eps);
            wk[0] = rsqrtf(ks / static_cast<float>(d) + eps);
        }
    }
    __syncthreads();
    const float q_inv = wq[0], k_inv = wk[0];

    float dot = 0.0f;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_in + h_off + i));
        const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_in + h_off + i + 2));
        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(key_raw + h_off + i));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(key_raw + h_off + i + 2));
        const float2 qw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_query + w_off + i));
        const float2 qw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_query + w_off + i + 2));
        const float2 kw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_key + w_off + i));
        const float2 kw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_key + w_off + i + 2));
        dot += (q0.x * q_inv * qw0.x) * (k0.x * k_inv * kw0.x);
        dot += (q0.y * q_inv * qw0.y) * (k0.y * k_inv * kw0.y);
        dot += (q1.x * q_inv * qw1.x) * (k1.x * k_inv * kw1.x);
        dot += (q1.y * q_inv * qw1.y) * (k1.y * k_inv * kw1.y);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) wd[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float ds = (lane < 8) ? wd[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) ds += __shfl_xor_sync(0xffffffffu, ds, off);
        if (lane == 0) {
            const float g_in = ds * rsqrtf(static_cast<float>(d));
            const float mag = sqrtf(fmaxf(fabsf(g_in), 1e-6f));
            const float ss_val = (g_in >= 0.0f) ? mag : -mag;
            wd[0] = sigmoid_f32(ss_val);
        }
    }
    __syncthreads();
    const float gate_sc = wd[0];

    const __nv_bfloat16* vr = val_in + static_cast<size_t>(row) * d;
    float g_ss = 0.0f;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vr + i));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vr + i + 2));
        const float g0 = v0.x * gate_sc, g1 = v0.y * gate_sc, g2 = v1.x * gate_sc, g3 = v1.y * gate_sc;
        *reinterpret_cast<__nv_bfloat162*>(gated_out + h_off + i) = __floats2bfloat162_rn(g0, g1);
        *reinterpret_cast<__nv_bfloat162*>(gated_out + h_off + i + 2) = __floats2bfloat162_rn(g2, g3);
        g_ss += g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) g_ss += __shfl_xor_sync(0xffffffffu, g_ss, off);
    if (lane == 0) wg[warp] = g_ss;
    __syncthreads();
    if (warp == 0) {
        float gs = (lane < 8) ? wg[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) gs += __shfl_xor_sync(0xffffffffu, gs, off);
        if (lane == 0) wg[0] = rsqrtf(gs / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float g_inv = wg[0];

    for (int i = tid * 4; i < d; i += 256 * 4) {
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gated_out + h_off + i));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gated_out + h_off + i + 2));
        const float2 cw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_conv + w_off + i));
        const float2 cw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_conv + w_off + i + 2));
        *reinterpret_cast<__nv_bfloat162*>(normed_out + h_off + i) =
            __floats2bfloat162_rn(g0.x * g_inv * cw0.x, g0.y * g_inv * cw0.y);
        *reinterpret_cast<__nv_bfloat162*>(normed_out + h_off + i + 2) =
            __floats2bfloat162_rn(g1.x * g_inv * cw1.x, g1.y * g_inv * cw1.y);
    }
}

// Dilated causal conv1d (kernel=4, dilation=3, state_len=9, conv_w is F16 [8192, 4])
// + SiLU + H += gated + conv_out, updating ple_conv_state [9, 8192] BF16!
__global__ void __launch_bounds__(256)
k_ple_dilated_conv_add(__nv_bfloat16* __restrict__ h_inout,
                       const __nv_bfloat16* __restrict__ gated_in,
                       const __nv_bfloat16* __restrict__ normed_in,
                       const half* __restrict__ conv_w_f16,
                       __nv_bfloat16* __restrict__ conv_state,
                       int m, int ch, int read_only) {
    // 1 thread = 1 channel (ch = 8192 -> 32 CTAs of 256 threads)
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= ch) return;

    float w0 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 0]);
    float w1 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 1]);
    float w2 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 2]);
    float w3 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 3]);

    // Ring buffer of 9 previous normed values: st[0] = t-9, st[3] = t-6, st[6] = t-3, st[8] = t-1
    float st[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = __bfloat162float(conv_state[static_cast<size_t>(i) * ch + c]);
    }

    for (int r = 0; r < m; ++r) {
        const size_t idx = static_cast<size_t>(r) * ch + c;
        const float cur = __bfloat162float(normed_in[idx]);
        const float conv = st[0] * w0 + st[3] * w1 + st[6] * w2 + cur * w3;
        const float delta = __bfloat162float(gated_in[idx]) + silu_f32(conv);
        h_inout[idx] = __float2bfloat16_rn(__bfloat162float(h_inout[idx]) + delta);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
        st[8] = cur;
    }

    if (!read_only) {
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            conv_state[static_cast<size_t>(i) * ch + c] = __float2bfloat16_rn(st[i]);
        }
    }
}

// Parallel 128-bit vectorized dilated causal FIR conv1d (kernel=4, dilation=3, state_len=9)
// for M >= 32, ch % 8 == 0: 0-ULP identical to serial k_ple_dilated_conv_add, saturates all 48 SMs!
__global__ void __launch_bounds__(256, 4)
k_ple_dilated_conv_add_parallel(__nv_bfloat16* __restrict__ h_inout,
                                const __nv_bfloat16* __restrict__ gated_in,
                                const __nv_bfloat16* __restrict__ normed_in,
                                const half* __restrict__ conv_w_f16,
                                const __nv_bfloat16* __restrict__ conv_state,
                                int m, int ch) {
    const int c8 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
    const int r0 = static_cast<int>(blockIdx.y) * 32;
    if (c8 >= ch || r0 >= m) return;
    const int r1 = (r0 + 32 < m) ? (r0 + 32) : m;

    // Load 8 channels x 4 F16 taps = 32 halfs once via 8 uint2 loads (16 regs instead of 32 -> 0 B spills!)
    uint2 wu_arr[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        wu_arr[k] = __ldg(reinterpret_cast<const uint2*>(conv_w_f16 + static_cast<size_t>(c8 + k) * 4));
    }

    auto ld_tap = [&](int r, int lag) -> uint4 {
        const int src_r = r - lag;
        if (src_r >= 0) {
            return __ldg(reinterpret_cast<const uint4*>(normed_in + static_cast<size_t>(src_r) * ch + c8));
        }
        return __ldg(reinterpret_cast<const uint4*>(conv_state + static_cast<size_t>(9 + src_r) * ch + c8));
    };

    for (int r = r0; r < r1; ++r) {
        const size_t idx = static_cast<size_t>(r) * ch + c8;
        const uint4 t0 = ld_tap(r, 9);
        const uint4 t1 = ld_tap(r, 6);
        const uint4 t2 = ld_tap(r, 3);
        const uint4 t3 = __ldg(reinterpret_cast<const uint4*>(normed_in + idx));
        const uint4 gu = __ldg(reinterpret_cast<const uint4*>(gated_in + idx));
        const uint4 hu = *reinterpret_cast<const uint4*>(h_inout + idx);

        const uint32_t r0w[4] = {t0.x, t0.y, t0.z, t0.w};
        const uint32_t r1w[4] = {t1.x, t1.y, t1.z, t1.w};
        const uint32_t r2w[4] = {t2.x, t2.y, t2.z, t2.w};
        const uint32_t r3w[4] = {t3.x, t3.y, t3.z, t3.w};
        const uint32_t gw[4]  = {gu.x, gu.y, gu.z, gu.w};
        const uint32_t hw[4]  = {hu.x, hu.y, hu.z, hu.w};
        uint32_t ow[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0w[j]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1w[j]));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2w[j]));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3w[j]));
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
            const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[j]));
            const float2 wa01 = __half22float2(*reinterpret_cast<const half2*>(&wu_arr[2 * j].x));
            const float2 wa23 = __half22float2(*reinterpret_cast<const half2*>(&wu_arr[2 * j].y));
            const float2 wb01 = __half22float2(*reinterpret_cast<const half2*>(&wu_arr[2 * j + 1].x));
            const float2 wb23 = __half22float2(*reinterpret_cast<const half2*>(&wu_arr[2 * j + 1].y));
            const float cv_a = f0.x * wa01.x + f1.x * wa01.y + f2.x * wa23.x + f3.x * wa23.y;
            const float cv_b = f0.y * wb01.x + f1.y * wb01.y + f2.y * wb23.x + f3.y * wb23.y;
            const __nv_bfloat162 ob = __floats2bfloat162_rn(
                hf.x + (gf.x + silu_f32(cv_a)),
                hf.y + (gf.y + silu_f32(cv_b)));
            ow[j] = *reinterpret_cast<const uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(h_inout + idx) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

__global__ void __launch_bounds__(256)
k_ple_conv_state_save(const __nv_bfloat16* __restrict__ normed_in,
                      __nv_bfloat16* __restrict__ conv_state,
                      int m, int ch) {
    const int c8 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
    if (c8 >= ch) return;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(i) * ch + c8) =
            __ldg(reinterpret_cast<const uint4*>(normed_in + static_cast<size_t>(m - 9 + i) * ch + c8));
    }
}

// Fast Zero-W_s, Single-Sync, PDL-Overlapped FP16 Tensor Core Qwen4 GatedResidual HC Up-Mix
// for M <= 16 (M_CAP = 8 or 16). Eliminates 28 KiB SMEM (w_s + wsc_s + nw_s + act_s) so all
// 128 CTAs fit in a single wave (6 CTAs/SM for M<=8, 4 CTAs/SM for M<=16) with line-1 PDL overlap
// and 0-ULP [ROW0-INV] pairwise stream reduction.
template <int M_CAP>
__global__ void __launch_bounds__(128, M_CAP <= 8 ? 6 : 4)
k_hc_gated_up_mix_tc_m16(const __nv_bfloat16* __restrict__ h_in,
                         const float* __restrict__ rinv_in,
                         const float* __restrict__ hc_norm_f32,
                         const uint8_t* __restrict__ w_up_fp8,
                         const uint8_t* __restrict__ w_up_sc,
                         const __nv_bfloat16* __restrict__ act_in,
                         __nv_bfloat16* __restrict__ x_out,
                         int m, int d, int low, uint32_t flags) {
    const int col0 = static_cast<int>(blockIdx.x) * 16;
    if (col0 >= d) return;
    pdl_launch();

    const int tid   = static_cast<int>(threadIdx.x);
    const int s     = tid >> 5;       // 0..3 = HC stream
    const int lane  = tid & 31;       // 0..31
    const int g     = lane >> 2;      // 0..7
    const int t     = lane & 3;       // 0..3
    const int qbase = lane & ~3;

    __shared__ float part_s[4][M_CAP][16];  // 2 KiB (M_CAP=8) or 4 KiB (M_CAP=16)

    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w = [&](int kb, uint4 (&wu)[2], uint32_t (&sc_raw)[2]) {
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int row_w = s * d + col0 + nc * 8 + g;
            const int n64 = row_w >> 6;
            const int n_loc = row_w & 63;
            const size_t tile_idx = static_cast<size_t>(n64) * 4 + kb;
            const uint8_t* wp = w_up_fp8 + tile_idx * 4096 + n_loc * 64 + t * 16;
            wu[nc] = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc_raw[nc] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(
                    w_up_sc + tile_idx * 128 + n_loc * 2)));
            }
        }
    };

    // Prefetch first weight chunk BEFORE pdl_wait so static weight DRAM loads overlap upstream hc_down!
    uint4 wu_cur[2];
    uint32_t sc_cur[2] = {0x7F7Fu, 0x7F7Fu};
    load_w(0, wu_cur, sc_cur);
    pdl_wait();

    float acc[2][(M_CAP == 8) ? 2 : 4];
#pragma unroll
    for (int nc = 0; nc < 2; ++nc) {
        acc[nc][0] = 0.0f; acc[nc][1] = 0.0f;
        if constexpr (M_CAP == 16) { acc[nc][2] = 0.0f; acc[nc][3] = 0.0f; }
    }

    const int r_g0 = (g < m) ? g : 0;
    const int r_g1 = (g + 8 < m) ? (g + 8) : 0;

#pragma unroll 1
    for (int kb = 0; kb < 4; ++kb) {
        uint4 wu_nxt[2];
        uint32_t sc_nxt[2] = {0x7F7Fu, 0x7F7Fu};
        if (kb + 1 < 4) {
            load_w(kb + 1, wu_nxt, sc_nxt);
        }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float blk[2][(M_CAP == 8) ? 2 : 4];
#pragma unroll
            for (int nc = 0; nc < 2; ++nc) {
                blk[nc][0] = 0.0f; blk[nc][1] = 0.0f;
                if constexpr (M_CAP == 16) { blk[nc][2] = 0.0f; blk[nc][3] = 0.0f; }
            }
#pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const int k0 = kb * 64 + sub * 32 + k16 * 16 + 2 * t;
                uint32_t a0, a2;
                uint32_t af[4];
                if constexpr (M_CAP == 8) {
                    const __nv_bfloat16* ap0 = act_in + static_cast<size_t>(r_g0) * low + k0;
                    a0 = bf162_to_f162_clamped_u32(ld_u32_pdl(ap0));
                    a2 = bf162_to_f162_clamped_u32(ld_u32_pdl(ap0 + 8));
                } else {
                    const __nv_bfloat16* ap0 = act_in + static_cast<size_t>(r_g0) * low + k0;
                    const __nv_bfloat16* ap1 = act_in + static_cast<size_t>(r_g1) * low + k0;
                    af[0] = bf162_to_f162_clamped_u32(ld_u32_pdl(ap0));
                    af[1] = bf162_to_f162_clamped_u32(ld_u32_pdl(ap1));
                    af[2] = bf162_to_f162_clamped_u32(ld_u32_pdl(ap0 + 8));
                    af[3] = bf162_to_f162_clamped_u32(ld_u32_pdl(ap1 + 8));
                }
                const int src_lane = qbase + sub * 2 + k16;
#pragma unroll
                for (int nc = 0; nc < 2; ++nc) {
                    const uint32_t p0 = __shfl_sync(0xffffffffu, wu_cur[nc].x, src_lane);
                    const uint32_t p1 = __shfl_sync(0xffffffffu, wu_cur[nc].y, src_lane);
                    const uint32_t p2 = __shfl_sync(0xffffffffu, wu_cur[nc].z, src_lane);
                    const uint32_t p3 = __shfl_sync(0xffffffffu, wu_cur[nc].w, src_lane);
                    const uint32_t w_lo = (t & 2) ? p1 : p0;
                    const uint32_t w_hi = (t & 2) ? p3 : p2;
                    const uint16_t e0 = static_cast<uint16_t>((t & 1) ? (w_lo >> 16) : (w_lo & 0xFFFFu));
                    const uint16_t e1 = static_cast<uint16_t>((t & 1) ? (w_hi >> 16) : (w_hi & 0xFFFFu));
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3);
                    const uint32_t b[2] = {
                        *reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1)
                    };
                    if constexpr (M_CAP == 8) {
                        mma_f16_m16n8k16_m8_g(blk[nc], a0, a2, b);
                    } else {
                        mma_f16_m16n8k16_g(blk[nc], af, b);
                    }
                }
            }
#pragma unroll
            for (int nc = 0; nc < 2; ++nc) {
                const uint32_t sca_u = __shfl_sync(0xffffffffu, sc_cur[nc], (2 * t + 0) * 4);
                const uint32_t scb_u = __shfl_sync(0xffffffffu, sc_cur[nc], (2 * t + 1) * 4);
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sca_u & 0xFFu) : (sca_u >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (scb_u & 0xFFu) : (scb_u >> 8)));
                acc[nc][0] = __fmaf_rn(blk[nc][0], wsc0, acc[nc][0]);
                acc[nc][1] = __fmaf_rn(blk[nc][1], wsc1, acc[nc][1]);
                if constexpr (M_CAP == 16) {
                    acc[nc][2] = __fmaf_rn(blk[nc][2], wsc0, acc[nc][2]);
                    acc[nc][3] = __fmaf_rn(blk[nc][3], wsc1, acc[nc][3]);
                }
            }
        }

        if (kb + 1 < 4) {
            wu_cur[0] = wu_nxt[0]; wu_cur[1] = wu_nxt[1];
            sc_cur[0] = sc_nxt[0]; sc_cur[1] = sc_nxt[1];
        }
    }

    // Apply sigmoid(gate) * (h * rinv * nw) and stage into part_s[s][r][c]
    const float rinv0 = (g < m) ? __uint_as_float(ld_u32_pdl(rinv_in + static_cast<size_t>(g) * 4 + s)) : 0.0f;
    const float rinv1 = (M_CAP == 16 && (g + 8 < m))
        ? __uint_as_float(ld_u32_pdl(rinv_in + static_cast<size_t>(g + 8) * 4 + s)) : 0.0f;
#pragma unroll
    for (int nc = 0; nc < 2; ++nc) {
        const int c0 = nc * 8 + 2 * t;
        const int row_w = s * d + col0 + c0;
        const float nw0 = __ldg(hc_norm_f32 + row_w);
        const float nw1 = __ldg(hc_norm_f32 + row_w + 1);
        if (g < m) {
            const uint32_t hu = ld_u32_pdl(h_in + static_cast<size_t>(g) * (4 * d) + row_w);
            const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
            part_s[s][g][c0]     = sigmoid_f32(acc[nc][0]) * (hv.x * rinv0 * nw0);
            part_s[s][g][c0 + 1] = sigmoid_f32(acc[nc][1]) * (hv.y * rinv0 * nw1);
        }
        if constexpr (M_CAP == 16) {
            if (g + 8 < m) {
                const uint32_t hu = ld_u32_pdl(h_in + static_cast<size_t>(g + 8) * (4 * d) + row_w);
                const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                part_s[s][g + 8][c0]     = sigmoid_f32(acc[nc][2]) * (hv.x * rinv1 * nw0);
                part_s[s][g + 8][c0 + 1] = sigmoid_f32(acc[nc][3]) * (hv.y * rinv1 * nw1);
            }
        }
    }
    __syncthreads();

    // Reduce 4 streams -> x_out[r, col0+c..col0+c+1] (0-ULP pairwise sum matching M=1 native HC Up!)
    if (tid < m * 8) {
        const int r = tid >> 3;
        const int c = (tid & 7) * 2;
        const float mixed0 = 0.25f * ((part_s[0][r][c]     + part_s[1][r][c]) +
                                      (part_s[2][r][c]     + part_s[3][r][c]));
        const float mixed1 = 0.25f * ((part_s[0][r][c + 1] + part_s[1][r][c + 1]) +
                                      (part_s[2][r][c + 1] + part_s[3][r][c + 1]));
        *reinterpret_cast<__nv_bfloat162*>(x_out + static_cast<size_t>(r) * d + col0 + c) =
            __floats2bfloat162_rn(mixed0, mixed1);
    }
}

// Fast FP16 Tensor Core Qwen4 GatedResidual HC Up-Mix (0-ULP [ROW0-INV] for M=17..256, 1 weight sweep + PDL!)
__global__ void __launch_bounds__(128, 2)
k_hc_gated_up_mix_tc(const __nv_bfloat16* __restrict__ h_in,
                     const float* __restrict__ rinv_in,
                     const float* __restrict__ hc_norm_f32,
                     const uint8_t* __restrict__ w_up_fp8,
                     const uint8_t* __restrict__ w_up_sc,
                     const __nv_bfloat16* __restrict__ act_in,
                     __nv_bfloat16* __restrict__ x_out,
                     int m, int d, int low, uint32_t flags) {
    // Grid: (d/16, 1), Block: 128 threads (4 warps = 4 HC streams, 16 cols/CTA).
    // Reads W_up[4, 16, 256] ONCE into SMEM (before pdl_wait!) and loops r0 = 0..m by 16 using mma_f16_m16n8k16!
    const int col0 = static_cast<int>(blockIdx.x) * 16;
    if (col0 >= d) return;
    pdl_launch();

    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;       // 0..3 = HC stream
    const int lane = tid & 31;    // 0..31
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    __shared__ __align__(16) uint8_t w_s[4][16][256];   // 16,384 B
    __shared__ float wsc_s[4][16][8];                   //  2,048 B
    __shared__ float nw_s[4][16];                       //    256 B
    __shared__ __align__(16) half act_s[16][256];       //  8,192 B
    __shared__ float part_s[4][16][16];                 //  4,096 B (total = 30,976 B)

    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0) && (m <= 16);
    const uint64_t pol = use_evict ? l2_evict_first_pol() : 0ull;
    const int kg = low >> 6;  // 4

    // 1. Load W_up for all 16 cols of stream `s` across K=256 ONCE BEFORE pdl_wait!
    for (int idx = lane; idx < 256; idx += 32) {
        const int c = idx >> 4;            // 0..15
        const int k16 = idx & 15;          // 0..15 (16-byte chunk in 0..255)
        const int kb = k16 >> 2;           // 0..3
        const int off16 = (k16 & 3) * 16;  // 0, 16, 32, 48
        const int row_w = s * d + col0 + c;
        const int n64 = row_w >> 6;
        const int n_loc = row_w & 63;
        const uint8_t* wp = w_up_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + off16;
        *reinterpret_cast<uint4*>(&w_s[s][c][k16 * 16]) =
            use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    }
    if (lane < 16) {
        const int c = lane;
        const int row_w = s * d + col0 + c;
        const int n64 = row_w >> 6;
        const int n_loc = row_w & 63;
        nw_s[s][c] = __ldg(hc_norm_f32 + row_w);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const uint8_t* sp = w_up_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2;
            wsc_s[s][c][kb * 2 + 0] = ue8m0_to_f32(__ldg(sp + 0));
            wsc_s[s][c][kb * 2 + 1] = ue8m0_to_f32(__ldg(sp + 1));
        }
    }
    pdl_wait();

    // 2. Tile M in 16-row chunks, reusing W_up in SMEM across all chunks!
    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rn = (m - r0 < 16) ? (m - r0) : 16;
        // Collaboratively load act_in[r0..r0+rn-1, 0..255] -> FP16 act_s (4 warps -> 4 rows/warp!)
        for (int r = s; r < rn; r += 4) {
            const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(r0 + r) * low + lane * 8);
            const uint32_t aw[4] = {au.x, au.y, au.z, au.w};
            uint32_t out_w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out_w[j] = bf162_to_f162_clamped_u32(aw[j]);
            }
            *reinterpret_cast<uint4*>(&act_s[r][lane * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
        for (int r = rn + s; r < 16; r += 4) {
            *reinterpret_cast<uint4*>(&act_s[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int sc_idx = 0; sc_idx < 8; ++sc_idx) {
            const int k_sub = sc_idx * 32;
            float blk[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                const int k0 = k_sub + k16 * 16;
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&act_s[g][k0 + 2 * t]);
                a[1] = *reinterpret_cast<const uint32_t*>(&act_s[g + 8][k0 + 2 * t]);
                a[2] = *reinterpret_cast<const uint32_t*>(&act_s[g][k0 + 8 + 2 * t]);
                a[3] = *reinterpret_cast<const uint32_t*>(&act_s[g + 8][k0 + 8 + 2 * t]);
#pragma unroll
                for (int nc = 0; nc < 2; ++nc) {
                    const uint16_t e0 = *reinterpret_cast<const uint16_t*>(&w_s[s][nc * 8 + g][k0 + 2 * t]);
                    const uint16_t e1 = *reinterpret_cast<const uint16_t*>(&w_s[s][nc * 8 + g][k0 + 8 + 2 * t]);
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3);
                    const uint32_t b[2] = {
                        *reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1)
                    };
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(blk[nc][0]), "+f"(blk[nc][1]), "+f"(blk[nc][2]), "+f"(blk[nc][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
                }
            }
#pragma unroll
            for (int nc = 0; nc < 2; ++nc) {
                const int c0 = nc * 8 + 2 * t;
                const float wsc0 = wsc_s[s][c0][sc_idx];
                const float wsc1 = wsc_s[s][c0 + 1][sc_idx];
                acc[nc][0] = __fmaf_rn(blk[nc][0], wsc0, acc[nc][0]);
                acc[nc][1] = __fmaf_rn(blk[nc][1], wsc1, acc[nc][1]);
                acc[nc][2] = __fmaf_rn(blk[nc][2], wsc0, acc[nc][2]);
                acc[nc][3] = __fmaf_rn(blk[nc][3], wsc1, acc[nc][3]);
            }
        }

        // Apply sigmoid(gate) * (h * rinv * nw) and stage into part_s[s][r][c]
        const float rinv0 = (g < rn) ? __uint_as_float(ld_u32_pdl(rinv_in + static_cast<size_t>(r0 + g) * 4 + s)) : 0.0f;
        const float rinv1 = (g + 8 < rn) ? __uint_as_float(ld_u32_pdl(rinv_in + static_cast<size_t>(r0 + g + 8) * 4 + s)) : 0.0f;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = nc * 8 + 2 * t;
            const int row_w = s * d + col0 + c0;
            const float nw0 = nw_s[s][c0];
            const float nw1 = nw_s[s][c0 + 1];
            if (g < rn) {
                const uint32_t hu = ld_u32_pdl(h_in + static_cast<size_t>(r0 + g) * (4 * d) + row_w);
                const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                part_s[s][g][c0]     = sigmoid_f32(acc[nc][0]) * (hv.x * rinv0 * nw0);
                part_s[s][g][c0 + 1] = sigmoid_f32(acc[nc][1]) * (hv.y * rinv0 * nw1);
            }
            if (g + 8 < rn) {
                const uint32_t hu = ld_u32_pdl(h_in + static_cast<size_t>(r0 + g + 8) * (4 * d) + row_w);
                const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                part_s[s][g + 8][c0]     = sigmoid_f32(acc[nc][2]) * (hv.x * rinv1 * nw0);
                part_s[s][g + 8][c0 + 1] = sigmoid_f32(acc[nc][3]) * (hv.y * rinv1 * nw1);
            }
        }
        __syncthreads();

        // Reduce 4 streams -> x_out[r0+r, col0+c] (0-ULP pairwise sum matching M=1 native HC Up!)
        for (int idx = tid; idx < rn * 16; idx += 128) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const float mixed = 0.25f * ((part_s[0][r][c] + part_s[1][r][c]) +
                                         (part_s[2][r][c] + part_s[3][r][c]));
            x_out[static_cast<size_t>(r0 + r) * d + col0 + c] = __float2bfloat16_rn(mixed);
        }
        __syncthreads();
    }
}

}  // namespace q4g

using namespace q4g;

extern "C" {

int32_t q4g_embed_expand4(const void* table_bf16, const void* ids_i32, void* h_out_bf16,
                          int32_t m, int32_t d, int32_t vocab, void* stream) {
    if (!table_bf16 || !ids_i32 || !h_out_bf16 || m <= 0 || d <= 0) return -2;
    k_embed_expand4<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(table_bf16),
        static_cast<const int32_t*>(ids_i32),
        static_cast<__nv_bfloat16*>(h_out_bf16), m, d, vocab);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_gated_up_mix(const void* h_in_bf16, const void* hc_norm_f32,
                            const void* w_up_fp8, const void* w_up_sc,
                            const void* act_bf16, void* rinv_scratch_f32,
                            void* x_out_bf16, int32_t m, int32_t d, int32_t low,
                            uint32_t flags, void* stream) {
    if (!h_in_bf16 || !hc_norm_f32 || !w_up_fp8 || !w_up_sc || !act_bf16 || !rinv_scratch_f32 || !x_out_bf16) return -2;
    if (m <= 0 || d <= 0 || (d & 31) || low != 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!(flags & 0x80000000u)) {
        k_hc_stream_rinv<<<dim3(static_cast<unsigned>(m)), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in_bf16),
            static_cast<float*>(rinv_scratch_f32), m, d, 1e-6f);
    }
    const uint32_t kflags = flags & ~0x80000000u;
    if (m <= 8 && (d & 15) == 0 && low == 256) {
        return q4g_launch_pdl(
            k_hc_gated_up_mix_tc_m16<8>, dim3(static_cast<unsigned>(d >> 4), 1), dim3(128), 0, st, kflags,
            static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32), static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc), static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16), m, d, low, kflags);
    } else if (m <= 16 && (d & 15) == 0 && low == 256) {
        return q4g_launch_pdl(
            k_hc_gated_up_mix_tc_m16<16>, dim3(static_cast<unsigned>(d >> 4), 1), dim3(128), 0, st, kflags,
            static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32), static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc), static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16), m, d, low, kflags);
    } else if (m <= 256 && (d & 15) == 0 && low == 256) {
        return q4g_launch_pdl(
            k_hc_gated_up_mix_tc, dim3(static_cast<unsigned>(d >> 4), 1), dim3(128), 0, st, kflags,
            static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32), static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc), static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16), m, d, low, kflags);
    } else if (m == 1) {
        k_hc_gated_up_mix<1><<<dim3(static_cast<unsigned>(d >> 1), 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32), static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc), static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16), m, d, low, kflags);
    } else {
        dim3 grid(static_cast<unsigned>(d >> 1), static_cast<unsigned>((m + 7) / 8));
        k_hc_gated_up_mix<8><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32), static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc), static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16), m, d, low, kflags);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_gated_up_prefill_tc(const void* h_in_bf16, const void* hc_norm_f32,
                                   const void* w_up_fp8, const void* w_up_sc,
                                   const void* act_bf16, void* rinv_scratch_f32,
                                   void* x_out_bf16, int32_t m, int32_t d, int32_t low,
                                   float eps, void* stream) {
    if (!h_in_bf16 || !hc_norm_f32 || !w_up_fp8 || !w_up_sc || !act_bf16 || !rinv_scratch_f32 || !x_out_bf16)
        return -2;
    if (m <= 0 || d <= 0 || (d & 63) != 0 || low != 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (eps >= 0.0f) {
        k_hc_stream_rinv<<<dim3(static_cast<unsigned>(m)), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<float*>(rinv_scratch_f32), m, d, eps);
        dim3 grid(static_cast<unsigned>(d >> 6), static_cast<unsigned>((m + 127) / 128));
        k_hc_gated_up_prefill_tc<<<grid, dim3(256), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in_bf16),
            static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc),
            static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16),
            m, d, low);
    } else {
        dim3 grid(static_cast<unsigned>(d >> 6), static_cast<unsigned>((m + 63) / 64));
        k_hc_gated_up_tc_det<<<grid, dim3(256), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in_bf16),
            static_cast<const float*>(rinv_scratch_f32),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_up_fp8),
            static_cast<const uint8_t*>(w_up_sc),
            static_cast<const __nv_bfloat16*>(act_bf16),
            static_cast<__nv_bfloat16*>(x_out_bf16),
            m, d, low);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_gated_up_reduce(const void* h_normed_bf16, const void* gate_raw_bf16,
                               void* x_out_bf16, int32_t m, int32_t d, void* stream) {
    if (!h_normed_bf16 || !gate_raw_bf16 || !x_out_bf16 || m <= 0 || d <= 0 || (d & 3)) return -2;
    k_hc_gated_up_reduce<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(h_normed_bf16),
        static_cast<const __nv_bfloat16*>(gate_raw_bf16),
        static_cast<__nv_bfloat16*>(x_out_bf16), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_norm_4stream(const void* h_in_bf16, const void* hc_norm_f32,
                            void* rinv_scratch_f32, void* h_normed_bf16,
                            int32_t m, int32_t d, float eps, void* stream) {
    if (!h_in_bf16 || !hc_norm_f32 || !rinv_scratch_f32 || !h_normed_bf16 || m <= 0 || d <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_hc_stream_rinv<<<dim3(static_cast<unsigned>(m)), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<float*>(rinv_scratch_f32), m, d, eps);
    k_hc_norm_4stream<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_in_bf16), static_cast<const float*>(rinv_scratch_f32),
        static_cast<const float*>(hc_norm_f32), static_cast<__nv_bfloat16*>(h_normed_bf16), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_split_act_inj(const void* raw_down_bf16, void* act_out_bf16, void* inj_out_bf16,
                             int32_t m, int32_t n_down, int32_t n_stride, int32_t low, void* stream) {
    if (!raw_down_bf16 || !act_out_bf16 || m <= 0 || n_down <= 0) return -2;
    k_hc_split_act_inj<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(raw_down_bf16),
        static_cast<__nv_bfloat16*>(act_out_bf16),
        static_cast<__nv_bfloat16*>(inj_out_bf16),
        m, n_down, n_stride, low);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_apply_inject(void* h_inout_bf16, const void* y_in_bf16, const void* inj_raw_bf16,
                            int32_t m, int32_t d, void* stream) {
    if (!h_inout_bf16 || !y_in_bf16 || !inj_raw_bf16 || m <= 0 || d <= 0) return -2;
    dim3 grid(static_cast<unsigned>((d + 255) / 256), static_cast<unsigned>(m));
    k_hc_apply_inject<<<grid, dim3(32), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(h_inout_bf16),
        static_cast<const __nv_bfloat16*>(y_in_bf16),
        static_cast<const __nv_bfloat16*>(inj_raw_bf16), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_stream_mean(const void* h_in_bf16, void* tap_out_bf16, int32_t m, int32_t d, void* stream) {
    if (!h_in_bf16 || !tap_out_bf16 || m <= 0 || d <= 0) return -2;
    k_hc_stream_mean<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(h_in_bf16),
        static_cast<__nv_bfloat16*>(tap_out_bf16), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static int32_t q4g_f16_matvec_bf16_single(const void* x_bf16, const void* w_f16, void* y_bf16,
                                          int32_t m, int32_t n, int32_t k, cudaStream_t st) {
    const int gx = (n + 31) / 32;
    const int gy = (m + 63) / 64;
    if (m > 256 && n == 1 && k <= 2048) {
        k_f16_matvec_bf16_n1_prefill<<<dim3(static_cast<unsigned>((m + 7) / 8)), dim3(256), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, k);
    } else if (m > 256 && n >= 128 && (k & 31) == 0) {
        dim3 grid(static_cast<unsigned>((n + 127) / 128), static_cast<unsigned>(gy));
        k_f16_gemm_bf16_tc_64x128<<<grid, dim3(256), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else if (m > 256 && n >= 16 && (k & 31) == 0 && gx * gy >= 32) {
        dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
        k_f16_gemm_bf16_tile<<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else if (m > 16 && m <= 256 && n <= 64 && (k & 31) == 0) {
        dim3 grid(static_cast<unsigned>((n + 3) / 4), static_cast<unsigned>((m + 7) / 8));
        k_f16_matvec_bf16_4w_tile<8, 4><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else if (m <= 16 && n <= 64 && (k & 31) == 0) {
        dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(m));
        k_f16_matvec_bf16_4w<<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else if (m == 1) {
        k_f16_matvec_bf16<1><<<dim3(static_cast<unsigned>(n), 1), dim3(32), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else if (m >= 17 && m <= 256) {
        dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>((m + 31) / 32));
        k_f16_matvec_bf16<32><<<grid, dim3(32), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else {
        dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>((m + 7) / 8));
        k_f16_matvec_bf16<8><<<grid, dim3(32), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(w_f16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_f16_matvec_bf16(const void* x_bf16, const void* w_f16, void* y_bf16,
                            int32_t m, int32_t n, int32_t k, void* stream) {
    if (!x_bf16 || !w_f16 || !y_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 7)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Coalesce back-to-back GDN (in_proj_a, in_proj_b) pairs (n=32, k=2048, same x/m/stream)
    // into ONE 64-CTA paired launch (eliminates 30 launches + reads weights ONCE across up to 16 rows).
    static thread_local bool tl_has_pending = false;
    static thread_local const void* tl_x = nullptr;
    static thread_local const void* tl_w = nullptr;
    static thread_local void* tl_y = nullptr;
    static thread_local int32_t tl_m = 0;
    static thread_local int32_t tl_n = 0;
    static thread_local int32_t tl_k = 0;
    static thread_local cudaStream_t tl_st = nullptr;

    if (tl_has_pending) {
        if (n == 32 && k == 2048 && m <= 256 &&
            x_bf16 == tl_x && m == tl_m && n == tl_n && k == tl_k && st == tl_st) {
            tl_has_pending = false;
            const void* w_a = tl_w;
            void* y_a = tl_y;
            if (m == 1) {
                k_f16_matvec_bf16_pair_4w<1><<<dim3(64u, 1u), dim3(128), 0, st>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const half*>(w_a), static_cast<__nv_bfloat16*>(y_a),
                    static_cast<const half*>(w_f16), static_cast<__nv_bfloat16*>(y_bf16),
                    m, n, k);
            } else if (m <= 8) {
                k_f16_matvec_bf16_pair_4w<8><<<dim3(64u, 1u), dim3(128), 0, st>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const half*>(w_a), static_cast<__nv_bfloat16*>(y_a),
                    static_cast<const half*>(w_f16), static_cast<__nv_bfloat16*>(y_bf16),
                    m, n, k);
            } else {
                dim3 grid(64u, static_cast<unsigned>((m + 15) / 16));
                k_f16_matvec_bf16_pair_4w<16><<<grid, dim3(128), 0, st>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const half*>(w_a), static_cast<__nv_bfloat16*>(y_a),
                    static_cast<const half*>(w_f16), static_cast<__nv_bfloat16*>(y_bf16),
                    m, n, k);
            }
            return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
        }
        tl_has_pending = false;
        int32_t rc = q4g_f16_matvec_bf16_single(tl_x, tl_w, tl_y, tl_m, tl_n, tl_k, tl_st);
        if (rc != 0) return rc;
    }

    if (n == 32 && k == 2048 && m <= 256) {
        tl_has_pending = true;
        tl_x = x_bf16;
        tl_w = w_f16;
        tl_y = y_bf16;
        tl_m = m;
        tl_n = n;
        tl_k = k;
        tl_st = st;
        return 0;
    }
    return q4g_f16_matvec_bf16_single(x_bf16, w_f16, y_bf16, m, n, k, st);
}

int32_t q4g_gdn_wy_prefill_sigmoid(const void* qkv, const void* z, const void* a_proj, const void* b_proj,
                                   const void* conv_w, const void* a_log, const void* dt_bias, const void* norm_w,
                                   void* conv_state, void* ssm_state, void* y_out, void* workspace,
                                   int32_t t, float eps, uint32_t flags, void* stream) {
    if (!qkv || !z || !a_proj || !b_proj || !conv_w || !a_log || !dt_bias || !norm_w ||
        !conv_state || !ssm_state || !y_out || !workspace || t <= 0) return -2;

    static int s_wy_smem_set = 0;
    if (!s_wy_smem_set) {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(k_gdn_wy_k1_dyn_g),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
        cudaFuncSetAttribute(reinterpret_cast<const void*>(k_gdn_wy_k2_g),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
        s_wy_smem_set = 1;
    }

    const size_t T = static_cast<size_t>(t);
    const size_t nchunks = (T + 63) / 64;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };

    uint8_t* ws = static_cast<uint8_t*>(workspace);
    half* q_buf    = reinterpret_cast<half*>(ws);  ws += align256(T * 16 * 128 * sizeof(half));
    half* k_buf    = reinterpret_cast<half*>(ws);  ws += align256(T * 16 * 128 * sizeof(half));
    half* a_buf    = reinterpret_cast<half*>(ws);  ws += align256(nchunks * 32 * 64 * 64 * sizeof(half));
    half* qkg_buf  = reinterpret_cast<half*>(ws);  ws += align256(nchunks * 32 * 64 * 64 * sizeof(half));
    float* lg_buf  = reinterpret_cast<float*>(ws); ws += align256(T * 32 * sizeof(float));
    float* bet_buf = reinterpret_cast<float*>(ws);

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_gdn_wy_k1_dyn_g<<<dim3(static_cast<unsigned>(nchunks), 32, 1), dim3(128), 49152, st>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        static_cast<const __nv_bfloat16*>(a_proj),
        static_cast<const __nv_bfloat16*>(b_proj),
        static_cast<const __nv_bfloat16*>(conv_w),
        static_cast<const float*>(a_log),
        static_cast<const float*>(dt_bias),
        static_cast<const __nv_bfloat16*>(conv_state),
        q_buf, k_buf, a_buf, qkg_buf, lg_buf, bet_buf, t);
    k_gdn_wy_k2_g<<<dim3(4, 32, 1), dim3(128), 49152, st>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        static_cast<const __nv_bfloat16*>(conv_w),
        static_cast<const __nv_bfloat16*>(conv_state),
        q_buf, k_buf, a_buf, qkg_buf, lg_buf, bet_buf,
        static_cast<float*>(ssm_state),
        static_cast<__nv_bfloat16*>(y_out),
        t, flags);
    k_gdn_conv_shift<<<dim3(32), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        static_cast<__nv_bfloat16*>(conv_state),
        t, 8192);
    k_gdn_rmsnorm_sigmoid_gate<<<dim3(static_cast<unsigned>((t * 32 + 3) / 4)), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(z),
        static_cast<const __nv_bfloat16*>(norm_w),
        static_cast<__nv_bfloat16*>(y_out),
        t, 32, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_gdn_decode_sigmoid(const void* qkv, const void* z, const void* a_proj, const void* b_proj,
                               const void* conv_w, const void* a_log, const void* dt_bias, const void* norm_w,
                               void* conv_state, void* ssm_state, void* ssm_commit, void* y_out,
                               int32_t m, int32_t commit_len, float eps, uint32_t flags, void* stream) {
    if (!qkv || !z || !a_proj || !b_proj || !conv_w || !a_log || !dt_bias || !norm_w || !conv_state || !ssm_state || !y_out)
        return -2;
    if (m <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool ssm16 = (flags & (Q4G_FLAG_SSM_FP16 | Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) != 0u;
    if (ssm16) {
        k_gdn_ssm_exact<4, true><<<dim3(8, 32, 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_state),
            static_cast<float*>(ssm_state),
            static_cast<float*>(ssm_commit),
            static_cast<__nv_bfloat16*>(y_out),
            m, commit_len, flags);
    } else {
        k_gdn_ssm_exact<4, false><<<dim3(8, 32, 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_state),
            static_cast<float*>(ssm_state),
            static_cast<float*>(ssm_commit),
            static_cast<__nv_bfloat16*>(y_out),
            m, commit_len, flags);
    }
    if (!(flags & Q4G_FLAG_REPLAY_SSM)) {
        k_gdn_conv_shift<<<dim3(32), dim3(256), 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<__nv_bfloat16*>(conv_state),
            m, 8192);
    }
    k_gdn_rmsnorm_sigmoid_gate<<<dim3(static_cast<unsigned>((m * 32 + 3) / 4)), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(z),
        static_cast<const __nv_bfloat16*>(norm_w),
        static_cast<__nv_bfloat16*>(y_out),
        m, 32, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_full_attn_qkv_prep(const void* q_raw, const void* k_in, const void* v_in,
                               const void* q_nw, const void* k_nw,
                               const void* positions, const void* page_table,
                               void* k_cache, void* v_cache,
                               void* q_out, void* q_gate_out,
                               int32_t m, int32_t page_size, int32_t nq, int32_t nkv, int32_t hd,
                               int32_t rope_dim, float rope_theta, float eps, void* stream) {
    if (!q_raw || !k_in || !v_in || !q_nw || !k_nw || !positions || !page_table || !k_cache || !v_cache || !q_out || !q_gate_out)
        return -2;
    if (m <= 0 || hd > 256) return -2;
    dim3 grid(static_cast<unsigned>(nq + nkv), static_cast<unsigned>(m));
    k_full_attn_qkv_prep<<<grid, dim3(static_cast<unsigned>(hd)), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_raw),
        static_cast<const __nv_bfloat16*>(k_in),
        static_cast<const __nv_bfloat16*>(v_in),
        static_cast<const __nv_bfloat16*>(q_nw),
        static_cast<const __nv_bfloat16*>(k_nw),
        static_cast<const int32_t*>(positions),
        static_cast<const int32_t*>(page_table),
        static_cast<__nv_bfloat16*>(k_cache),
        static_cast<__nv_bfloat16*>(v_cache),
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(q_gate_out),
        m, page_size, nq, nkv, hd, rope_dim, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_attn_decode_gqa_dyn(const void* q, const void* q_gate,
                                const void* k_cache, const void* v_cache,
                                const void* page_table, const void* positions,
                                void* y_out, int32_t m, int32_t page_size,
                                int32_t nq, int32_t nkv, int32_t hd,
                                float scale, uint32_t flags, void* stream) {
    if (!q || !k_cache || !v_cache || !page_table || !positions || !y_out || m <= 0 || hd != 256) return -2;
    dim3 grid(static_cast<unsigned>(nq), static_cast<unsigned>(m));
    k_attn_decode_gqa_dyn<<<grid, dim3(512), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(q_gate),
        static_cast<const __nv_bfloat16*>(k_cache),
        static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<const int32_t*>(page_table),
        static_cast<const int32_t*>(positions),
        static_cast<__nv_bfloat16*>(y_out),
        m, page_size, nq, nkv, hd, scale, flags);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_kv_gather_paged(const void* k_cache, const void* v_cache, const void* page_table,
                            void* k_cont, void* v_cont, int32_t s_len, int32_t page_size,
                            int32_t nkv, int32_t hd, void* stream) {
    if (!k_cache || !v_cache || !page_table || !k_cont || !v_cont || s_len <= 0) return -2;
    k_kv_gather_paged<<<dim3(static_cast<unsigned>(s_len)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(k_cache),
        static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<const int32_t*>(page_table),
        static_cast<__nv_bfloat16*>(k_cont),
        static_cast<__nv_bfloat16*>(v_cont),
        s_len, page_size, nkv, hd);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_swiglu_mul(const void* gate, const void* up, void* out, int32_t n_elems, void* stream) {
    if (!gate || !up || !out || n_elems <= 0) return -2;
    k_swiglu_mul<<<dim3(static_cast<unsigned>((n_elems + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(out), n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_shared_expert_accum(void* y_inout, const void* sh_out, const void* sh_gate_raw,
                                int32_t m, int32_t d, void* stream) {
    if (!y_inout || !sh_out || !sh_gate_raw || m <= 0 || d <= 0) return -2;
    k_shared_expert_accum<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(y_inout),
        static_cast<const __nv_bfloat16*>(sh_out),
        static_cast<const __nv_bfloat16*>(sh_gate_raw), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_ple_apply(void* h_inout, const void* key_raw, const void* val_in,
                      const void* norm_key, const void* norm_query, const void* norm_conv,
                      const void* conv_w_f16, void* conv_state,
                      void* tmp_gated, void* tmp_normed,
                      int32_t m, int32_t d, float eps, void* stream) {
    if (!h_inout || !key_raw || !val_in || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state || !tmp_gated || !tmp_normed || m <= 0 || d <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_ple_gate_and_norm<<<dim3(4, static_cast<unsigned>(m)), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(key_raw),
        static_cast<const __nv_bfloat16*>(val_in),
        static_cast<const __nv_bfloat16*>(norm_key),
        static_cast<const __nv_bfloat16*>(norm_query),
        static_cast<const __nv_bfloat16*>(norm_conv),
        static_cast<__nv_bfloat16*>(tmp_gated),
        static_cast<__nv_bfloat16*>(tmp_normed),
        m, d, eps);
    const int ch = 4 * d;
    if (m >= 32 && (ch & 7) == 0) {
        k_ple_dilated_conv_add_parallel<<<dim3(static_cast<unsigned>((ch + 2047) / 2048), static_cast<unsigned>((m + 31) / 32)), dim3(256), 0, st>>>(
            static_cast<__nv_bfloat16*>(h_inout),
            static_cast<const __nv_bfloat16*>(tmp_gated),
            static_cast<const __nv_bfloat16*>(tmp_normed),
            static_cast<const half*>(conv_w_f16),
            static_cast<const __nv_bfloat16*>(conv_state),
            m, ch);
        k_ple_conv_state_save<<<dim3(static_cast<unsigned>((ch + 2047) / 2048)), dim3(256), 0, st>>>(
            static_cast<const __nv_bfloat16*>(tmp_normed),
            static_cast<__nv_bfloat16*>(conv_state),
            m, ch);
    } else {
        k_ple_dilated_conv_add<<<dim3(static_cast<unsigned>((ch + 255) / 256)), dim3(256), 0, st>>>(
            static_cast<__nv_bfloat16*>(h_inout),
            static_cast<const __nv_bfloat16*>(tmp_gated),
            static_cast<const __nv_bfloat16*>(tmp_normed),
            static_cast<const half*>(conv_w_f16),
            static_cast<__nv_bfloat16*>(conv_state),
            m, ch, 0);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_ple_apply_ro(void* h_inout, const void* key_raw, const void* val_in,
                         const void* norm_key, const void* norm_query, const void* norm_conv,
                         const void* conv_w_f16, void* conv_state,
                         void* tmp_gated, void* tmp_normed,
                         int32_t m, int32_t d, float eps, void* stream) {
    if (!h_inout || !key_raw || !val_in || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state || !tmp_gated || !tmp_normed || m <= 0 || d <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_ple_gate_and_norm<<<dim3(4, static_cast<unsigned>(m)), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(key_raw),
        static_cast<const __nv_bfloat16*>(val_in),
        static_cast<const __nv_bfloat16*>(norm_key),
        static_cast<const __nv_bfloat16*>(norm_query),
        static_cast<const __nv_bfloat16*>(norm_conv),
        static_cast<__nv_bfloat16*>(tmp_gated),
        static_cast<__nv_bfloat16*>(tmp_normed),
        m, d, eps);
    const int ch = 4 * d;
    if (m >= 32 && (ch & 7) == 0) {
        k_ple_dilated_conv_add_parallel<<<dim3(static_cast<unsigned>((ch + 2047) / 2048), static_cast<unsigned>((m + 31) / 32)), dim3(256), 0, st>>>(
            static_cast<__nv_bfloat16*>(h_inout),
            static_cast<const __nv_bfloat16*>(tmp_gated),
            static_cast<const __nv_bfloat16*>(tmp_normed),
            static_cast<const half*>(conv_w_f16),
            static_cast<const __nv_bfloat16*>(conv_state),
            m, ch);
    } else {
        k_ple_dilated_conv_add<<<dim3(static_cast<unsigned>((ch + 255) / 256)), dim3(256), 0, st>>>(
            static_cast<__nv_bfloat16*>(h_inout),
            static_cast<const __nv_bfloat16*>(tmp_gated),
            static_cast<const __nv_bfloat16*>(tmp_normed),
            static_cast<const half*>(conv_w_f16),
            static_cast<__nv_bfloat16*>(conv_state),
            m, ch, 1);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"


namespace q4g {

// ============================================================================
// 14. Exact Partial-Accept ReplaySSM State-Only Kernels (GDN + PLE Conv1D)
//     Replays ONLY `rows = actual_emitted` rows from pre-verify snapshot (~0.22 ms total!)
// ============================================================================
template <bool SSM16>
__global__ void __launch_bounds__(128, 2)
k_gdn_state_replay_exact(const __nv_bfloat16* __restrict__ qkv,
                         const __nv_bfloat16* __restrict__ a_proj,
                         const __nv_bfloat16* __restrict__ b_proj,
                         const __nv_bfloat16* __restrict__ conv_w,
                         const float* __restrict__ a_log,
                         const float* __restrict__ dt_bias,
                         __nv_bfloat16* __restrict__ conv_state,
                         float* __restrict__ ssm_state,
                         int rows, uint32_t flags) {
    constexpr int NK = 16;
    constexpr int NV = 32;
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV; // 8192

    const int sp = static_cast<int>(blockIdx.x);   // 0..3
    const int hv = static_cast<int>(blockIdx.y);   // 0..31
    const int hk = hv >> 1;                        // 0..15
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dk_col = lane * 4;
    const int sub_w = tid >> 4;
    const int lane16 = tid & 15;
    const int dk_col8 = lane16 * 8;
    const int dv0 = sp * 32;

    __shared__ float conv_q[3][128];
    __shared__ float conv_k[3][128];
    __shared__ float conv_v[3][32];
    __shared__ float k_s[128];
    __shared__ float v_s[32];
    __shared__ float wk_sq[4];

    uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float s_reg4[SSM16 ? 1 : 8][4];
    float s_reg8[SSM16 ? 4 : 1][8];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            load_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, pol, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dv = dv0 + warp * 8 + d;
            load_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, pol, s_reg4[d]);
        }
    }

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV + dv0;

    for (int tap = 0; tap < 3; ++tap) {
        conv_q[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + q_base + tid]);
        conv_k[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + k_base + tid]);
        if (tid < 32) {
            conv_v[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
        }
    }

    auto ld4_bf16 = [](const __nv_bfloat16* p, float out[4]) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p + 2));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    };
    float cw_k[4], cw_v[4];
    ld4_bf16(conv_w + static_cast<size_t>(k_base + tid) * 4, cw_k);
    if (tid < 32) ld4_bf16(conv_w + static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = a_log[hv];
    const float dtb_h  = dt_bias[hv];
    __syncthreads();

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(r) * CH;
        const float q_new = __bfloat162float(row_qkv[q_base + tid]);
        const float k_new = __bfloat162float(row_qkv[k_base + tid]);

        const float kc = fast_silu_f32(conv_k[0][tid] * cw_k[0] + conv_k[1][tid] * cw_k[1] +
                                       conv_k[2][tid] * cw_k[2] + k_new * cw_k[3]);

        conv_q[0][tid] = conv_q[1][tid]; conv_q[1][tid] = conv_q[2][tid]; conv_q[2][tid] = q_new;
        conv_k[0][tid] = conv_k[1][tid]; conv_k[1][tid] = conv_k[2][tid]; conv_k[2][tid] = k_new;

        if (tid < 32) {
            const float v_new = __bfloat162float(row_qkv[v_base + tid]);
            const float vc = fast_silu_f32(conv_v[0][tid] * cw_v[0] + conv_v[1][tid] * cw_v[1] +
                                           conv_v[2][tid] * cw_v[2] + v_new * cw_v[3]);
            conv_v[0][tid] = conv_v[1][tid]; conv_v[1][tid] = conv_v[2][tid]; conv_v[2][tid] = v_new;
            v_s[tid] = vc;
        }

        float ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        if (lane == 0) wk_sq[warp] = ksq;
        __syncthreads();
        const float k_inv = rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f);
        k_s[tid] = kc * k_inv;
        __syncthreads();

        const float a_val = __bfloat162float(a_proj[static_cast<size_t>(r) * NV + hv]);
        const float b_val = __bfloat162float(b_proj[static_cast<size_t>(r) * NV + hv]);
        const float decay = fast_decay_f32(alog_h, a_val, dtb_h);
        const float beta  = fast_sigmoid_f32(b_val);

        if constexpr (SSM16) {
            const float4 k0 = *reinterpret_cast<const float4*>(k_s + dk_col8);
            const float4 k1 = *reinterpret_cast<const float4*>(k_s + dk_col8 + 4);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int dv_loc = sub_w + d * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_reg8[d][j] *= decay;
                float pred = (s_reg8[d][0] * k0.x + s_reg8[d][1] * k0.y + s_reg8[d][2] * k0.z + s_reg8[d][3] * k0.w) +
                             (s_reg8[d][4] * k1.x + s_reg8[d][5] * k1.y + s_reg8[d][6] * k1.z + s_reg8[d][7] * k1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg8[d][0] = __fmaf_rn(delta, k0.x, s_reg8[d][0]); s_reg8[d][1] = __fmaf_rn(delta, k0.y, s_reg8[d][1]);
                s_reg8[d][2] = __fmaf_rn(delta, k0.z, s_reg8[d][2]); s_reg8[d][3] = __fmaf_rn(delta, k0.w, s_reg8[d][3]);
                s_reg8[d][4] = __fmaf_rn(delta, k1.x, s_reg8[d][4]); s_reg8[d][5] = __fmaf_rn(delta, k1.y, s_reg8[d][5]);
                s_reg8[d][6] = __fmaf_rn(delta, k1.z, s_reg8[d][6]); s_reg8[d][7] = __fmaf_rn(delta, k1.w, s_reg8[d][7]);
                round_ssm_row8(flags, s_reg8[d]);
            }
        } else {
            const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int dv_loc = warp * 8 + d;
                s_reg4[d][0] *= decay; s_reg4[d][1] *= decay;
                s_reg4[d][2] *= decay; s_reg4[d][3] *= decay;

                float pred = s_reg4[d][0] * k4.x + s_reg4[d][1] * k4.y + s_reg4[d][2] * k4.z + s_reg4[d][3] * k4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg4[d][0] = __fmaf_rn(delta, k4.x, s_reg4[d][0]);
                s_reg4[d][1] = __fmaf_rn(delta, k4.y, s_reg4[d][1]);
                s_reg4[d][2] = __fmaf_rn(delta, k4.z, s_reg4[d][2]);
                s_reg4[d][3] = __fmaf_rn(delta, k4.w, s_reg4[d][3]);
            }
        }
        __syncthreads();
    }

    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            store_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dv = dv0 + warp * 8 + d;
            store_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, s_reg4[d]);
        }
    }
}

__global__ void __launch_bounds__(256)
k_ple_conv_replay(const __nv_bfloat16* __restrict__ gated_key,
                  __nv_bfloat16* __restrict__ conv_state,
                  int rows, int ch) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= ch) return;
    float st[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        st[t] = __bfloat162float(conv_state[static_cast<size_t>(t) * ch + c]);
    }
    for (int r = 0; r < rows; ++r) {
        const float gk = __bfloat162float(gated_key[static_cast<size_t>(r) * ch + c]);
#pragma unroll
        for (int t = 0; t < 8; ++t) st[t] = st[t + 1];
        st[8] = gk;
    }
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        conv_state[static_cast<size_t>(t) * ch + c] = __float2bfloat16_rn(st[t]);
    }
}

// ============================================================================
// 15. Exact DFlash2 Drafter Kernels (BF16 GEMM, Embed, Tap Concat, Dynamic Conv,
//     Per-Head QK-Norm + Full NeoX RoPE, Ring Scatter, Sliding-Window Block GQA)
// ============================================================================
__global__ void __launch_bounds__(256)
k_embed_bf16(const __nv_bfloat16* __restrict__ table,
             const int32_t* __restrict__ ids,
             __nv_bfloat16* __restrict__ out,
             int m, int d, int vocab) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    int tid = ids[row];
    if (tid < 0 || tid >= vocab) tid = 0;
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<size_t>(tid) * d);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * d);
    const int vec_d = d >> 3;
    for (int j = static_cast<int>(threadIdx.x); j < vec_d; j += static_cast<int>(blockDim.x)) {
        dst[j] = src[j];
    }
}

template <int MR>
__global__ void __launch_bounds__(32)
k_bf16_gemm(const __nv_bfloat16* __restrict__ x,
            const __nv_bfloat16* __restrict__ w,
            __nv_bfloat16* __restrict__ y,
            int m, int n, int k) {
    const int col = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * MR;
    if (col >= n || row0 >= m) return;
    const int lane = static_cast<int>(threadIdx.x);

    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;

    const __nv_bfloat16* w_row = w + static_cast<size_t>(col) * k;
    for (int j = lane * 8; j < k; j += 256) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_row + j));
        const uint32_t wr[4] = {wu.x, wu.y, wu.z, wu.w};
        float wf[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr[p]));
            wf[2 * p] = f2.x; wf[2 * p + 1] = f2.y;
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            const int rr = row0 + r;
            if (rr < m) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(rr) * k + j));
                const uint32_t xr[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr[p]));
                    acc[r] = __fmaf_rn(xf.x, wf[2 * p], __fmaf_rn(xf.y, wf[2 * p + 1], acc[r]));
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        float s = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0 && (row0 + r) < m) {
            y[static_cast<size_t>(row0 + r) * n + col] = __float2bfloat16_rn(s);
        }
    }
}

__global__ void __launch_bounds__(256)
k_dflash2_concat_taps(const __nv_bfloat16* __restrict__ t0,
                      const __nv_bfloat16* __restrict__ t1,
                      const __nv_bfloat16* __restrict__ t2,
                      const __nv_bfloat16* __restrict__ t3,
                      const __nv_bfloat16* __restrict__ t4,
                      __nv_bfloat16* __restrict__ out,
                      int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const __nv_bfloat16* taps[5] = {t0, t1, t2, t3, t4};
    const int vec_d = d >> 3;
    uint4* dst_row = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * (5 * d));
    for (int ti = 0; ti < 5; ++ti) {
        const uint4* src = reinterpret_cast<const uint4*>(taps[ti] + static_cast<size_t>(row) * d);
        for (int j = static_cast<int>(threadIdx.x); j < vec_d; j += static_cast<int>(blockDim.x)) {
            dst_row[ti * vec_d + j] = src[j];
        }
    }
}

__global__ void __launch_bounds__(256)
k_dflash2_dyn_conv(const __nv_bfloat16* __restrict__ x,
                   const __nv_bfloat16* __restrict__ dyn,
                   const __nv_bfloat16* __restrict__ base_kernel,
                   const __nv_bfloat16* residual,
                   __nv_bfloat16* out,
                   int rows, int d, int group, int branch, int block_rows) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= rows || c >= d) return;
    pdl_launch();

    const int groups = d / group;
    const int g = c / group;
    const int local_r = row % block_rows;
    const size_t dyn_row_base = static_cast<size_t>(row) * (4 * groups);
    const float bf0 = __bfloat162float(__ldg(base_kernel + static_cast<size_t>(branch * 2 + 0) * d + c));
    const float bf1 = (local_r >= 1) ? __bfloat162float(__ldg(base_kernel + static_cast<size_t>(branch * 2 + 1) * d + c)) : 0.0f;
    pdl_wait();

    float acc = 0.0f;
    // lag 0
    {
        const uint16_t xu = ld_u16_pdl(x + static_cast<size_t>(row) * d + c);
        const uint16_t du = ld_u16_pdl(dyn + dyn_row_base + static_cast<size_t>(branch * 2 + 0) * groups + g);
        const float xf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xu));
        const float df = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&du));
        acc += (bf0 + df) * xf;
    }
    // lag 1 (only when local_r >= 1 within the block)
    if (local_r >= 1) {
        const uint16_t xu = ld_u16_pdl(x + static_cast<size_t>(row - 1) * d + c);
        const uint16_t du = ld_u16_pdl(dyn + dyn_row_base + static_cast<size_t>(branch * 2 + 1) * groups + g);
        const float xf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xu));
        const float df = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&du));
        acc += (bf1 + df) * xf;
    }
    if (residual) {
        const uint16_t ru = ld_u16_pdl(residual + static_cast<size_t>(row) * d + c);
        acc += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&ru));
    }
    out[static_cast<size_t>(row) * d + c] = __float2bfloat16_rn(acc);
}

__global__ void __launch_bounds__(128)
k_dflash2_qk_norm_rope(const __nv_bfloat16* __restrict__ norm_w,
                       __nv_bfloat16* __restrict__ x_inout,
                       int m, int n_heads, int hd, int start_pos,
                       float rope_theta, float eps) {
    // Grid: (n_heads, m), Block: 128 threads (hd == 128)
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= n_heads || row >= m || tid >= hd) return;

    const size_t base = (static_cast<size_t>(row) * n_heads + h) * hd;
    const float v = __bfloat162float(x_inout[base + tid]);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[4];
    __shared__ float ns[128];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? ws[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(hd) + eps);
    }
    __syncthreads();

    // DFlash2 uses standard RMSNorm (raw w, NOT 1+w)
    ns[tid] = v * ws[0] * __bfloat162float(norm_w[tid]);
    __syncthreads();

    // Full-dim NeoX RoPE: pair (d, d + hd/2)
    const int half = hd >> 1;
    const int pair_d = (tid < half) ? tid : (tid - half);
    const float pos = static_cast<float>(start_pos + row);
    const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) / static_cast<float>(hd));
    float s_ang, c_ang;
    __sincosf(pos * freq, &s_ang, &c_ang);
    const float x0 = ns[pair_d];
    const float x1 = ns[pair_d + half];
    const float out_v = (tid < half) ? (x0 * c_ang - x1 * s_ang) : (x0 * s_ang + x1 * c_ang);
    x_inout[base + tid] = __float2bfloat16_rn(out_v);
}

__global__ void __launch_bounds__(512)
k_dflash2_ring_scatter(const __nv_bfloat16* __restrict__ k_in,
                       const __nv_bfloat16* __restrict__ v_in,
                       __nv_bfloat16* __restrict__ ring_k,
                       __nv_bfloat16* __restrict__ ring_v,
                       int m, int kv_width, int start_pos, int ring_rows) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    if (row >= m || c >= kv_width) return;
    const int dst_slot = (start_pos + row) % ring_rows;
    const size_t src_off = static_cast<size_t>(row) * kv_width + c;
    const size_t dst_off = static_cast<size_t>(dst_slot) * kv_width + c;
    ring_k[dst_off] = k_in[src_off];
    ring_v[dst_off] = v_in[src_off];
}

__global__ void __launch_bounds__(512)
k_dflash2_ring_scatter_dev(const __nv_bfloat16* __restrict__ k_in,
                           const __nv_bfloat16* __restrict__ v_in,
                           __nv_bfloat16* __restrict__ ring_k,
                           __nv_bfloat16* __restrict__ ring_v,
                           const int32_t* __restrict__ meta_dev,
                           int m, int kv_width, int ring_rows) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    if (row >= m || c >= kv_width) return;
    const int start_pos = meta_dev[0];
    const int dst_slot = (start_pos + row) % ring_rows;
    const size_t src_off = static_cast<size_t>(row) * kv_width + c;
    const size_t dst_off = static_cast<size_t>(dst_slot) * kv_width + c;
    ring_k[dst_off] = k_in[src_off];
    ring_v[dst_off] = v_in[src_off];
}

__global__ void __launch_bounds__(256)
k_dflash2_block_attn(const __nv_bfloat16* __restrict__ q,
                     const __nv_bfloat16* __restrict__ kb,
                     const __nv_bfloat16* __restrict__ vb,
                     const __nv_bfloat16* __restrict__ ring_k,
                     const __nv_bfloat16* __restrict__ ring_v,
                     __nv_bfloat16* __restrict__ out,
                     int block_rows, int nq, int nkv, int hd,
                     int ring_begin, int ring_end, int ring_rows, int window,
                     float scale) {
    // Grid: (nq, block_rows), Block: 256 threads (8 warps, lane 0..31 -> 4 elems/lane for hd=128)
    const int hq = static_cast<int>(blockIdx.x);
    const int local = static_cast<int>(blockIdx.y);
    if (hq >= nq || local >= block_rows) return;

    const int hkv = hq / (nq / nkv);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int d0 = lane * 4;     // 4 elements per lane -> 128

    int first = ring_end + local + 1 - window;
    if (first < ring_begin) first = ring_begin;
    if (first > ring_end) first = ring_end;
    const int ring_keys = ring_end - first;
    // Qwen4-35B-A3B-Dflash2 sets is_causal = true: block row `local` attends strictly to past ring + block[0..local].
    const int total_keys = ring_keys + local + 1;

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[4];
    {
        const size_t qoff = (static_cast<size_t>(local) * nq + hq) * hd + d0;
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff + 2));
        qv[0] = a.x * scale * LOG2E; qv[1] = a.y * scale * LOG2E;
        qv[2] = b.x * scale * LOG2E; qv[3] = b.y * scale * LOG2E;
    }

    float acc[4] = {0, 0, 0, 0};
    float row_m = -1e30f;
    float row_l = 0.0f;
    const size_t kv_w = static_cast<size_t>(nkv) * hd;

    for (int ki = warp; ki < total_keys; ki += 8) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (ki < ring_keys) {
            const int rslot = (first + ki) % ring_rows;
            const size_t off = static_cast<size_t>(rslot) * kv_w + static_cast<size_t>(hkv) * hd + d0;
            kp = ring_k + off;
            vp = ring_v + off;
        } else {
            const int br = ki - ring_keys;
            const size_t off = static_cast<size_t>(br) * kv_w + static_cast<size_t>(hkv) * hd + d0;
            kp = kb + off;
            vp = vb + off;
        }
        const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
        const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
        float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

        const float new_m = fmaxf(row_m, dot);
        const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
        const float p = ex2_approx_f32(dot - new_m);
        row_l = row_l * alpha + p;
        row_m = new_m;

        const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
        const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));
        acc[0] = __fmaf_rn(p, va.x, acc[0] * alpha);
        acc[1] = __fmaf_rn(p, va.y, acc[1] * alpha);
        acc[2] = __fmaf_rn(p, vb2.x, acc[2] * alpha);
        acc[3] = __fmaf_rn(p, vb2.y, acc[3] * alpha);
    }

    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) { sm_m[warp] = row_m; sm_l[warp] = row_l; }
    for (int j = 0; j < 4; ++j) sm_o[warp][d0 + j] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gm = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm_m[w]);
        if (lane < 8) {
            sm_m[lane] = (sm_l[lane] > 0.0f) ? ex2_approx_f32(sm_m[lane] - gm) : 0.0f;
        }
        __syncwarp();
        float gl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gl += sm_l[w] * sm_m[w];
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s = __fmaf_rn(sm_o[w][d0 + j], sm_m[w], s);
            out4[j] = s * inv_l;
        }
        const size_t yoff = (static_cast<size_t>(local) * nq + hq) * hd + d0;
        *reinterpret_cast<__nv_bfloat162*>(out + yoff)     = __floats2bfloat162_rn(out4[0], out4[1]);
        *reinterpret_cast<__nv_bfloat162*>(out + yoff + 2) = __floats2bfloat162_rn(out4[2], out4[3]);
    }
}

}  // namespace q4g

using namespace q4g;

extern "C" {

int32_t q4g_gdn_state_replay(const void* qkv, const void* a_proj, const void* b_proj,
                             const void* conv_w, const void* a_log, const void* dt_bias,
                             void* conv_state, void* ssm_state,
                             int32_t rows, uint32_t flags, void* stream) {
    if (!qkv || !a_proj || !b_proj || !conv_w || !a_log || !dt_bias || !conv_state || !ssm_state) return -2;
    if (rows <= 0) return 0;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool ssm16 = (flags & (Q4G_FLAG_SSM_FP16 | Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) != 0u;
    if (ssm16) {
        k_gdn_state_replay_exact<true><<<dim3(4, 32, 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_state),
            static_cast<float*>(ssm_state),
            rows, flags);
    } else {
        k_gdn_state_replay_exact<false><<<dim3(4, 32, 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_state),
            static_cast<float*>(ssm_state),
            rows, flags);
    }
    k_gdn_conv_shift<<<dim3(32), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        static_cast<__nv_bfloat16*>(conv_state),
        rows, 8192);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_ple_conv_replay(const void* gated_key, void* conv_state, int32_t rows, int32_t ch, void* stream) {
    if (!gated_key || !conv_state || ch <= 0) return -2;
    if (rows <= 0) return 0;
    k_ple_conv_replay<<<dim3(static_cast<unsigned>((ch + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gated_key),
        static_cast<__nv_bfloat16*>(conv_state), rows, ch);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_embed_bf16(const void* table_bf16, const void* ids_i32, void* out_bf16,
                       int32_t m, int32_t d, int32_t vocab, void* stream) {
    if (!table_bf16 || !ids_i32 || !out_bf16 || m <= 0 || d <= 0 || (d & 7)) return -2;
    k_embed_bf16<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(table_bf16),
        static_cast<const int32_t*>(ids_i32),
        static_cast<__nv_bfloat16*>(out_bf16), m, d, vocab);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_bf16_gemm(const void* x_bf16, const void* w_bf16, void* y_bf16,
                      int32_t m, int32_t n, int32_t k, void* stream) {
    if (!x_bf16 || !w_bf16 || !y_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 7)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        k_bf16_gemm<1><<<dim3(static_cast<unsigned>(n), 1), dim3(32), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(w_bf16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    } else {
        dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>((m + 7) / 8));
        k_bf16_gemm<8><<<grid, dim3(32), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(w_bf16),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_concat_taps(const void* t0, const void* t1, const void* t2,
                                const void* t3, const void* t4, void* out,
                                int32_t m, int32_t d, void* stream) {
    if (!t0 || !t1 || !t2 || !t3 || !t4 || !out || m <= 0 || d <= 0 || (d & 7)) return -2;
    k_dflash2_concat_taps<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(t0), static_cast<const __nv_bfloat16*>(t1),
        static_cast<const __nv_bfloat16*>(t2), static_cast<const __nv_bfloat16*>(t3),
        static_cast<const __nv_bfloat16*>(t4), static_cast<__nv_bfloat16*>(out), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_dyn_conv(const void* x, const void* dyn, const void* base_kernel,
                             const void* residual, void* out,
                             int32_t rows, int32_t d, int32_t group, int32_t branch,
                             int32_t block_rows, void* stream) {
    if (!x || !dyn || !base_kernel || !out || rows <= 0 || d <= 0 || group <= 0 || block_rows <= 0) return -2;
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>((d + 255) / 256));
    return q4g_launch_pdl(
        k_dflash2_dyn_conv, grid, dim3(256), 0, static_cast<cudaStream_t>(stream), Q4G_FLAG_PDL,
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(dyn),
        static_cast<const __nv_bfloat16*>(base_kernel), static_cast<const __nv_bfloat16*>(residual),
        static_cast<__nv_bfloat16*>(out), rows, d, group, branch, block_rows);
}

int32_t q4g_dflash2_qk_norm_rope(const void* norm_w, void* x_inout,
                                 int32_t m, int32_t n_heads, int32_t hd,
                                 int32_t start_pos, float rope_theta, float eps, void* stream) {
    if (!norm_w || !x_inout || m <= 0 || n_heads <= 0 || hd != 128) return -2;
    dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(m));
    k_dflash2_qk_norm_rope<<<grid, dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(norm_w), static_cast<__nv_bfloat16*>(x_inout),
        m, n_heads, hd, start_pos, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_ring_scatter(const void* k_in, const void* v_in,
                                 void* ring_k, void* ring_v,
                                 int32_t m, int32_t kv_width, int32_t start_pos,
                                 int32_t ring_rows, void* stream) {
    if (!k_in || !v_in || !ring_k || !ring_v || m <= 0 || kv_width <= 0 || ring_rows <= 0) return -2;
    k_dflash2_ring_scatter<<<dim3(static_cast<unsigned>(m)), dim3(static_cast<unsigned>(kv_width)), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(k_in), static_cast<const __nv_bfloat16*>(v_in),
        static_cast<__nv_bfloat16*>(ring_k), static_cast<__nv_bfloat16*>(ring_v),
        m, kv_width, start_pos, ring_rows);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_ring_scatter_dev(const void* k_in, const void* v_in,
                                     void* ring_k, void* ring_v, const void* meta_dev,
                                     int32_t m, int32_t kv_width, int32_t ring_rows, void* stream) {
    if (!k_in || !v_in || !ring_k || !ring_v || !meta_dev || m <= 0 || kv_width <= 0 || ring_rows <= 0) return -2;
    k_dflash2_ring_scatter_dev<<<dim3(static_cast<unsigned>(m)), dim3(static_cast<unsigned>(kv_width)), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(k_in), static_cast<const __nv_bfloat16*>(v_in),
        static_cast<__nv_bfloat16*>(ring_k), static_cast<__nv_bfloat16*>(ring_v),
        static_cast<const int32_t*>(meta_dev), m, kv_width, ring_rows);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_block_attn(const void* q, const void* kb, const void* vb,
                               const void* ring_k, const void* ring_v, void* out,
                               int32_t block_rows, int32_t nq, int32_t nkv, int32_t hd,
                               int32_t ring_begin, int32_t ring_end, int32_t ring_rows,
                               int32_t window, float scale, void* stream) {
    if (!q || !kb || !vb || !ring_k || !ring_v || !out || block_rows <= 0 || hd != 128) return -2;
    dim3 grid(static_cast<unsigned>(nq), static_cast<unsigned>(block_rows));
    k_dflash2_block_attn<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(kb),
        static_cast<const __nv_bfloat16*>(vb), static_cast<const __nv_bfloat16*>(ring_k),
        static_cast<const __nv_bfloat16*>(ring_v), static_cast<__nv_bfloat16*>(out),
        block_rows, nq, nkv, hd, ring_begin, ring_end, ring_rows, window, scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"


namespace q4g {

// ============================================================================
// 16. Deterministic, Race-Free, Two-Stage FP32 Argmax (CUDA Graph Safe, 0 B spills)
//     Avoids Lane 2 Bug #5a (block-ID truncation) & #5b (non-atomic out_tokens race).
// ============================================================================
__global__ void __launch_bounds__(256)
k_argmax_f32_stage1(const float* __restrict__ logits,
                    float* __restrict__ part_val,
                    int32_t* __restrict__ part_idx,
                    int m, int v, int nblocks) {
    const int b = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (b >= nblocks || r >= m) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (v + nblocks - 1) / nblocks;
    const int start = b * chunk;
    int end = start + chunk;
    if (end > v) end = v;

    const float* row_p = logits + static_cast<size_t>(r) * v;
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;

    for (int i = start + tid; i < end; i += 256) {
        const float val = __ldg(row_p + i);
        if (val > bv || (val == bv && i < bi)) {
            bv = val;
            bi = i;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            part_val[static_cast<size_t>(r) * nblocks + b] = wv;
            part_idx[static_cast<size_t>(r) * nblocks + b] = wi;
        }
    }
}

__global__ void __launch_bounds__(64)
k_argmax_f32_stage2(const float* __restrict__ part_val,
                    const int32_t* __restrict__ part_idx,
                    int32_t* __restrict__ out_tokens,
                    float* __restrict__ out_scores,
                    int m, int nblocks) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float bv = (tid < nblocks) ? part_val[static_cast<size_t>(r) * nblocks + tid] : -INFINITY;
    int32_t bi = (tid < nblocks) ? part_idx[static_cast<size_t>(r) * nblocks + tid] : 0x7fffffff;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[2];
    __shared__ int32_t si[2];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float wv = sv[0];
        int32_t wi = si[0];
        if (sv[1] > wv || (sv[1] == wv && si[1] < wi)) { wv = sv[1]; wi = si[1]; }
        if (out_tokens) out_tokens[r] = (wi == 0x7fffffff) ? 0 : wi;
        if (out_scores) out_scores[r] = wv;
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_argmax_f32(const void* logits_f32, void* scratch_part,
                       void* out_tokens_i32, void* out_scores_f32,
                       int32_t m, int32_t v, void* stream) {
    if (!logits_f32 || !scratch_part || !out_tokens_i32 || m <= 0 || v <= 0) return -2;
    const int nblocks = 64;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    float* p_val = static_cast<float*>(scratch_part);
    int32_t* p_idx = reinterpret_cast<int32_t*>(p_val + static_cast<size_t>(m) * nblocks);
    k_argmax_f32_stage1<<<dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(m)), dim3(256), 0, st>>>(
        static_cast<const float*>(logits_f32), p_val, p_idx, m, v, nblocks);
    k_argmax_f32_stage2<<<dim3(static_cast<unsigned>(m)), dim3(64), 0, st>>>(
        p_val, p_idx, static_cast<int32_t*>(out_tokens_i32), static_cast<float*>(out_scores_f32), m, nblocks);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"


namespace q4g {

// ============================================================================
// 17. Exact Single-Pass FP32 Top-16 + DFlash2 Candidate Selector Chain Walk
//     Matches DFlash2Selector._walk_torch bit-for-bit on GPU (0 host trips, 0 B spills):
//       S_t(a, b) = unary[t, b] + sum_{r=0..rank-1} (pred_cb[a, r] * gate[t, r] * succ_cb[b, r])
// ============================================================================
__global__ void __launch_bounds__(256)
k_topk16_f32_stage1(const float* __restrict__ logits,
                    float* __restrict__ part_val,
                    int32_t* __restrict__ part_idx,
                    int m, int v, int nblocks) {
    const int b = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (b >= nblocks || r >= m) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (v + nblocks - 1) / nblocks;  // <= 1940 for v=248320, nblocks=128 -> <= 8/thread
    const int start = b * chunk;
    int end = start + chunk;
    if (end > v) end = v;

    const float* row_p = logits + static_cast<size_t>(r) * v;
    float rv[8];
    int32_t ri[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = start + tid + j * 256;
        if (idx < end) {
            rv[j] = __ldg(row_p + idx);
            ri[j] = idx;
        } else {
            rv[j] = -INFINITY;
            ri[j] = 0x7fffffff;
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t s_win_i;

    const size_t out_base = (static_cast<size_t>(r) * nblocks + b) * 16;
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (rv[j] > bv || (rv[j] == bv && ri[j] < bi)) {
                bv = rv[j];
                bi = ri[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sv[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                part_val[out_base + k] = wv;
                part_idx[out_base + k] = wi;
                s_win_i = wi;
            }
        }
        __syncthreads();
        const int32_t wi = s_win_i;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ri[j] == wi) rv[j] = -INFINITY;
        }
    }
}

__global__ void __launch_bounds__(256)
k_topk16_f32_stage2(const float* __restrict__ part_val,
                    const int32_t* __restrict__ part_idx,
                    float* __restrict__ unary_out,
                    int32_t* __restrict__ cands_out,
                    int m, int nblocks) {
    // Grid: (m), Block: 256 -> merges nblocks*16 == 2048 candidates (8 per thread) into exact top-16
    const int r = static_cast<int>(blockIdx.x);
    if (r >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = nblocks * 16;

    const float* pv = part_val + static_cast<size_t>(r) * total;
    const int32_t* pi = part_idx + static_cast<size_t>(r) * total;

    float rv[8];
    int32_t ri[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = tid + j * 256;
        if (idx < total) {
            rv[j] = pv[idx];
            ri[j] = pi[idx];
        } else {
            rv[j] = -INFINITY;
            ri[j] = 0x7fffffff;
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t s_win_i;

    const size_t out_base = static_cast<size_t>(r) * 16;
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (rv[j] > bv || (rv[j] == bv && ri[j] < bi)) {
                bv = rv[j];
                bi = ri[j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sv[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                unary_out[out_base + k] = wv;
                cands_out[out_base + k] = (wi == 0x7fffffff) ? 0 : wi;
                s_win_i = wi;
            }
        }
        __syncthreads();
        const int32_t wi = s_win_i;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ri[j] == wi) rv[j] = -INFINITY;
        }
    }
}

__global__ void __launch_bounds__(256)
k_dflash2_selector_walk(const float* __restrict__ unary,
                        const int32_t* __restrict__ cands,
                        const int32_t* __restrict__ ids_map,
                        const __nv_bfloat16* __restrict__ gate,
                        const __nv_bfloat16* __restrict__ pred_cb,
                        const __nv_bfloat16* __restrict__ succ_cb,
                        int32_t* __restrict__ out_tokens,
                        float* __restrict__ out_scores,
                        int32_t anchor_token, int rows, int vocab, int rank) {
    // Grid: (1), Block: 256 (8 warps, lane 0..31 -> 8 rank dims/lane = 256, 2 candidates/warp = 16)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base = lane * 8;

    __shared__ float s_scores[16];
    __shared__ float s_unary[16];
    __shared__ float s_edge[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    int32_t pred = (anchor_token >= 0 && anchor_token < vocab) ? anchor_token : 0;

    for (int step = 0; step < rows; ++step) {
        float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r_base + 7 < rank) {
            const uint4 au = __ldg(reinterpret_cast<const uint4*>(
                pred_cb + static_cast<size_t>(pred) * rank + r_base));
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(
                gate + static_cast<size_t>(step) * rank + r_base));
            const uint32_t aw[4] = {au.x, au.y, au.z, au.w};
            const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
                ag[2 * j + 0] = a2.x * g2.x;
                ag[2 * j + 1] = a2.y * g2.y;
            }
        }

#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
            const int ck = warp + cp * 8;
            const int32_t cid_raw = cands[static_cast<size_t>(step) * 16 + ck];
            const int32_t cid_m = (ids_map && cid_raw >= 0) ? __ldg(ids_map + cid_raw) : cid_raw;
            const int32_t cid = (cid_m >= 0 && cid_m < vocab) ? cid_m : 0;
            float dot = 0.0f;
            if (r_base + 7 < rank) {
                const uint4 bu = __ldg(reinterpret_cast<const uint4*>(
                    succ_cb + static_cast<size_t>(cid) * rank + r_base));
                const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw[j]));
                    dot = __fmaf_rn(ag[2 * j + 0], b2.x, dot);
                    dot = __fmaf_rn(ag[2 * j + 1], b2.y, dot);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0) {
                const float uval = unary[static_cast<size_t>(step) * 16 + ck];
                s_unary[ck] = uval;
                s_edge[ck] = dot;
                s_scores[ck] = uval + dot;
                s_cids[ck] = cid;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float bv = s_scores[0];
            int32_t bi = s_cids[0];
            int best_ck = 0;
#pragma unroll
            for (int ck = 1; ck < 16; ++ck) {
                if (s_scores[ck] > bv || (s_scores[ck] == bv && s_cids[ck] < bi)) {
                    bv = s_scores[ck];
                    bi = s_cids[ck];
                    best_ck = ck;
                }
            }
            // Wave 8 chainChances confidence probability over top-16 candidates (reuses s_scores -> 0 B spills)
            float mx = -1e30f;
#pragma unroll
            for (int ck = 0; ck < 16; ++ck) {
                const float lv = (s_unary[ck] + 0.6f * s_edge[ck]) * (1.0f / 1.5f);
                s_scores[ck] = lv;
                mx = fmaxf(mx, lv);
            }
            float total = 0.0f;
#pragma unroll
            for (int ck = 0; ck < 16; ++ck) {
                total += __expf(s_scores[ck] - mx);
            }
            float prob = (total > 0.0f) ? __expf((s_scores[best_ck] - mx) - __logf(total)) : 0.0f;
            if (prob < 0.0f) prob = 0.0f;
            if (prob > 1.0f) prob = 1.0f;
            s_pred = bi;
            out_tokens[step] = bi;
            if (out_scores) out_scores[step] = prob;
        }
        __syncthreads();
        pred = s_pred;
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_dflash2_selector_walk(const void* logits_f32, const void* gate_bf16,
                                  const void* pred_cb_bf16, const void* succ_cb_bf16,
                                  void* scratch_buf, void* out_tokens_i32, void* out_scores_f32,
                                  int32_t anchor_token, int32_t rows, int32_t vocab, int32_t rank,
                                  void* stream) {
    if (!logits_f32 || !gate_bf16 || !pred_cb_bf16 || !succ_cb_bf16 || !scratch_buf || !out_tokens_i32)
        return -2;
    if (rows <= 0 || vocab <= 0 || rank <= 0 || rank > 256 || (rank & 7)) return -2;
    const int nblocks = 128;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    size_t part_elems = static_cast<size_t>(rows) * nblocks * 16;
    size_t top_elems  = static_cast<size_t>(rows) * 16;
    float* p_val   = static_cast<float*>(scratch_buf);
    int32_t* p_idx = reinterpret_cast<int32_t*>(p_val + part_elems);
    float* unary   = reinterpret_cast<float*>(p_idx + part_elems);
    int32_t* cands = reinterpret_cast<int32_t*>(unary + top_elems);

    k_topk16_f32_stage1<<<dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(rows)), dim3(256), 0, st>>>(
        static_cast<const float*>(logits_f32), p_val, p_idx, rows, vocab, nblocks);
    k_topk16_f32_stage2<<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, st>>>(
        p_val, p_idx, unary, cands, rows, nblocks);
    k_dflash2_selector_walk<<<dim3(1), dim3(256), 0, st>>>(
        unary, cands, nullptr,
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(pred_cb_bf16),
        static_cast<const __nv_bfloat16*>(succ_cb_bf16),
        static_cast<int32_t*>(out_tokens_i32),
        static_cast<float*>(out_scores_f32),
        anchor_token, rows, vocab, rank);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"


// ============================================================================
// 18. Unified M=1..16 Bit-Identical HC Down+Act, MoE Router, FP32 MoE Shared
//     Accum, Certified Lossless 4-Bit Shadow LM Head (Fixes Bug #5a & #5b),
//     Fast 4-Bit Shadow Logits for DFlash2, Fast Coalesced MXFP8 Drafter GEMM,
//     and GPU KL-Gate Row Accumulator (all 0 B spills on sm_121a).
// ============================================================================

namespace q4g {

// --- 18A. Unified M=1..16 Bit-Identical HC Down+Act (260 CTAs = 5.4 CTAs/SM for full latency hiding!) ---
template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 6 : 4)
k_hc_down_act_unified(const __nv_bfloat16* __restrict__ h_in,
                      const float* __restrict__ rinv_in,
                      const float* __restrict__ hc_norm_f32,
                      const uint8_t* __restrict__ w_down_fp8,
                      const uint8_t* __restrict__ w_down_sc,
                      __nv_bfloat16* __restrict__ act_out,
                      __nv_bfloat16* __restrict__ inj_out,
                      int m, int k, int low, int n_down, uint32_t flags) {
    const int col = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * MAX_M;
    const int rn = (m - r0 < MAX_M) ? (m - r0) : MAX_M;
    if (col >= n_down || rn <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;

    const int d_stream = k >> 2;
    const int kg_total = k >> 6;
    const int kg_stream = d_stream >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;
    const int tile_off = lane >> 3;
    const int sub = (lane >> 2) & 1;
    const int off8 = (lane & 7) * 8;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    for (int kb_base = 0; kb_base < kg_stream; kb_base += 4) {
        const int kb_loc = kb_base + tile_off;
        if (kb_loc < kg_stream) {
            const int kb = s * kg_stream + kb_loc;
            const int k_idx = kb * 64 + off8;
            const size_t tile_idx = static_cast<size_t>(n64) * kg_total + kb;
            const uint8_t* wp = w_down_fp8 + tile_idx * 4096 + n_loc * 64 + off8;
            const uint8_t* sp = w_down_sc + tile_idx * 128 + n_loc * 2 + sub;

            const uint2 w2 = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(wp, pol)
                                                      : __ldg(reinterpret_cast<const uint2*>(wp));
            const float wsc = ue8m0_to_f32(__ldg(sp));
            const float4 nw0 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + k_idx));
            const float4 nw1 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + k_idx + 4));

            float wv[8];
            {
                const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x & 0xFFFFu), __NV_E4M3));
                const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x >> 16), __NV_E4M3));
                const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y & 0xFFFFu), __NV_E4M3));
                const float2 f3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y >> 16), __NV_E4M3));
                wv[0] = (f0.x * wsc) * nw0.x; wv[1] = (f0.y * wsc) * nw0.y;
                wv[2] = (f1.x * wsc) * nw0.z; wv[3] = (f1.y * wsc) * nw0.w;
                wv[4] = (f2.x * wsc) * nw1.x; wv[5] = (f2.y * wsc) * nw1.y;
                wv[6] = (f3.x * wsc) * nw1.z; wv[7] = (f3.y * wsc) * nw1.w;
            }

#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < rn) {
                    const uint4 hu = __ldg(reinterpret_cast<const uint4*>(
                        h_in + static_cast<size_t>(r0 + r) * k + k_idx));
                    const uint32_t hw[4] = {hu.x, hu.y, hu.z, hu.w};
                    float sum = acc[r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[j]));
                        sum = __fmaf_rn(h2.x, wv[2 * j + 0], sum);
                        sum = __fmaf_rn(h2.y, wv[2 * j + 1], sum);
                    }
                    acc[r] = sum;
                }
            }
        }
    }

    __shared__ float part_s[4][MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < rn) {
            float sum = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) {
                part_s[s][r] = sum * __ldg(rinv_in + static_cast<size_t>(r0 + r) * 4 + s);
            }
        }
    }
    __syncthreads();

    if (tid < rn) {
        const float v = part_s[0][tid] + part_s[1][tid] + part_s[2][tid] + part_s[3][tid];
        if (col < low) {
            act_out[static_cast<size_t>(r0 + tid) * low + col] = __float2bfloat16_rn(silu_f32(v));
        } else if (inj_out) {
            inj_out[static_cast<size_t>(r0 + tid) * (n_down - low) + (col - low)] = __float2bfloat16_rn(v);
        }
    }
}

// 0-ULP bit-identical 2-column tiled HC Down+Act for M=2..8 (130 CTAs, cuts h_in & hc_norm L2 reads in half!)
template <int MAX_M>
__global__ void __launch_bounds__(128, 4)
k_hc_down_act_unified_2col(const __nv_bfloat16* __restrict__ h_in,
                           const float* __restrict__ rinv_in,
                           const float* __restrict__ hc_norm_f32,
                           const uint8_t* __restrict__ w_down_fp8,
                           const uint8_t* __restrict__ w_down_sc,
                           __nv_bfloat16* __restrict__ act_out,
                           __nv_bfloat16* __restrict__ inj_out,
                           int m, int k, int low, int n_down, uint32_t flags) {
    const int col0 = static_cast<int>(blockIdx.x) * 2;
    const int col1 = col0 + 1;
    const int r0 = static_cast<int>(blockIdx.y) * MAX_M;
    const int rn = (m - r0 < MAX_M) ? (m - r0) : MAX_M;
    if (col0 >= n_down || rn <= 0) return;
    const bool has1 = (col1 < n_down);

    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;

    const int d_stream = k >> 2;
    const int kg_total = k >> 6;
    const int kg_stream = d_stream >> 6;
    const int n64 = col0 >> 6;
    const int n_loc0 = col0 & 63;
    const int n_loc1 = n_loc0 + 1;
    const int tile_off = lane >> 3;
    const int sub = (lane >> 2) & 1;
    const int off8 = (lane & 7) * 8;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float acc0[MAX_M];
    float acc1[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    for (int kb_base = 0; kb_base < kg_stream; kb_base += 4) {
        const int kb_loc = kb_base + tile_off;
        if (kb_loc < kg_stream) {
            const int kb = s * kg_stream + kb_loc;
            const int k_idx = kb * 64 + off8;
            const size_t tile_idx = static_cast<size_t>(n64) * kg_total + kb;
            const uint8_t* tile_w = w_down_fp8 + tile_idx * 4096 + off8;
            const uint8_t* tile_s = w_down_sc + tile_idx * 128 + sub;

            const uint8_t* wp0 = tile_w + n_loc0 * 64;
            const uint8_t* sp0 = tile_s + n_loc0 * 2;
            const uint2 w2_0 = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(wp0, pol)
                                                        : __ldg(reinterpret_cast<const uint2*>(wp0));
            const float wsc0 = ue8m0_to_f32(__ldg(sp0));

            uint2 w2_1 = make_uint2(0u, 0u);
            float wsc1 = 0.0f;
            if (has1) {
                const uint8_t* wp1 = tile_w + n_loc1 * 64;
                const uint8_t* sp1 = tile_s + n_loc1 * 2;
                w2_1 = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(wp1, pol)
                                                : __ldg(reinterpret_cast<const uint2*>(wp1));
                wsc1 = ue8m0_to_f32(__ldg(sp1));
            }

            const float4 nw0 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + k_idx));
            const float4 nw1 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + k_idx + 4));

            float wv0[8];
            {
                const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_0.x & 0xFFFFu), __NV_E4M3));
                const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_0.x >> 16), __NV_E4M3));
                const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_0.y & 0xFFFFu), __NV_E4M3));
                const float2 f3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_0.y >> 16), __NV_E4M3));
                wv0[0] = (f0.x * wsc0) * nw0.x; wv0[1] = (f0.y * wsc0) * nw0.y;
                wv0[2] = (f1.x * wsc0) * nw0.z; wv0[3] = (f1.y * wsc0) * nw0.w;
                wv0[4] = (f2.x * wsc0) * nw1.x; wv0[5] = (f2.y * wsc0) * nw1.y;
                wv0[6] = (f3.x * wsc0) * nw1.z; wv0[7] = (f3.y * wsc0) * nw1.w;
            }
            float wv1[8];
            {
                const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_1.x & 0xFFFFu), __NV_E4M3));
                const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_1.x >> 16), __NV_E4M3));
                const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_1.y & 0xFFFFu), __NV_E4M3));
                const float2 f3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2_1.y >> 16), __NV_E4M3));
                wv1[0] = (f0.x * wsc1) * nw0.x; wv1[1] = (f0.y * wsc1) * nw0.y;
                wv1[2] = (f1.x * wsc1) * nw0.z; wv1[3] = (f1.y * wsc1) * nw0.w;
                wv1[4] = (f2.x * wsc1) * nw1.x; wv1[5] = (f2.y * wsc1) * nw1.y;
                wv1[6] = (f3.x * wsc1) * nw1.z; wv1[7] = (f3.y * wsc1) * nw1.w;
            }

#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < rn) {
                    const uint4 hu = __ldg(reinterpret_cast<const uint4*>(
                        h_in + static_cast<size_t>(r0 + r) * k + k_idx));
                    const uint32_t hw[4] = {hu.x, hu.y, hu.z, hu.w};
                    float s0 = acc0[r];
                    float s1 = acc1[r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[j]));
                        s0 = __fmaf_rn(h2.x, wv0[2 * j + 0], s0);
                        s0 = __fmaf_rn(h2.y, wv0[2 * j + 1], s0);
                        s1 = __fmaf_rn(h2.x, wv1[2 * j + 0], s1);
                        s1 = __fmaf_rn(h2.y, wv1[2 * j + 1], s1);
                    }
                    acc0[r] = s0;
                    acc1[r] = s1;
                }
            }
        }
    }

    __shared__ float part_s[4][2][MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < rn) {
            float s0 = acc0[r];
            float s1 = acc1[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                s1 += __shfl_xor_sync(0xffffffffu, s1, off);
            }
            if (lane == 0) {
                const float ri = __ldg(rinv_in + static_cast<size_t>(r0 + r) * 4 + s);
                part_s[s][0][r] = s0 * ri;
                part_s[s][1][r] = s1 * ri;
            }
        }
    }
    __syncthreads();

    if (tid < 2 * rn) {
        const int t = tid / rn;
        const int r = tid - t * rn;
        const int col = col0 + t;
        if (col < n_down) {
            const float v = part_s[0][t][r] + part_s[1][t][r] + part_s[2][t][r] + part_s[3][t][r];
            if (col < low) {
                act_out[static_cast<size_t>(r0 + r) * low + col] = __float2bfloat16_rn(silu_f32(v));
            } else if (inj_out) {
                inj_out[static_cast<size_t>(r0 + r) * (n_down - low) + (col - low)] = __float2bfloat16_rn(v);
            }
        }
    }
}

// --- 18B. Unified M=1..16 Zero-SMEM/Zero-Barrier MoE Router (100% bit-identical across M=1..64) ---
template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 6 : 4)
k_moe_route_gemm_unified(const __nv_bfloat16* __restrict__ x,
                         const half* __restrict__ w,
                         float* __restrict__ logits,
                         int m, int k, int E, uint32_t flags) {
    const int r0 = static_cast<int>(blockIdx.y) * MAX_M;
    const int rn = (m - r0 < MAX_M) ? (m - r0) : MAX_M;
    if (rn <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * 4 + warp;
    if (e >= E) return;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    for (int kk = 0; kk < k; kk += 256) {
        const half* wp = w + static_cast<size_t>(e) * k + kk + lane * 8;
        const uint4 wu = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(wp, pol)
                                                  : __ldg(reinterpret_cast<const uint4*>(wp));
        const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
            wv[2 * j + 0] = wf.x;
            wv[2 * j + 1] = wf.y;
        }
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < rn) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(r0 + r) * k + kk + lane * 8));
                const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
                float sum = acc[r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                    sum = __fmaf_rn(xf.x, wv[2 * j + 0], sum);
                    sum = __fmaf_rn(xf.y, wv[2 * j + 1], sum);
                }
                acc[r] = sum;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < rn) {
            float sum = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) logits[static_cast<size_t>(r0 + r) * E + e] = sum;
        }
    }
}

__global__ void __launch_bounds__(32)
k_moe_softmax_topk_rows(const float* __restrict__ logits,
                        int32_t* __restrict__ out_ids,
                        float* __restrict__ out_wts,
                        int m, int E, int topk, int norm_topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* row_l = logits + static_cast<size_t>(row) * E;
    int32_t* o_ids = out_ids + static_cast<size_t>(row) * topk;
    float* o_wts = out_wts + static_cast<size_t>(row) * topk;

    constexpr float LOG2E = 1.4426950408889634f;
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane + j * 32;
        v[j] = (idx < E) ? row_l[idx] : -INFINITY;
        mx = fmaxf(mx, v[j]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane + j * 32;
        v[j] = (idx < E) ? ex2_approx_f32((v[j] - mx) * LOG2E) : 0.0f;
        sum += v[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sum;

    float my_w = 0.0f;
    int my_i = 0;
    float top_sum = 0.0f;
    unsigned used = 0u;
    for (int k_i = 0; k_i < topk; ++k_i) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            if (idx < E && !((used >> j) & 1u)) {
                if (v[j] > bv || (v[j] == bv && idx < bi)) { bv = v[j]; bi = idx; }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane) used |= (1u << (bi >> 5));
        if (lane == k_i) { my_w = bv; my_i = bi; }
        top_sum += bv;
    }

    if (lane < topk) {
        const float renorm = (norm_topk && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        o_ids[lane] = my_i;
        o_wts[lane] = my_w * renorm;
    }
}

// --- 18C. Fused FP32 MoE Output + Shared Expert Accum -> BF16 (128-bit vectorized + st.cs) ---
__global__ void __launch_bounds__(256)
k_shared_expert_accum_f32(__nv_bfloat16* __restrict__ y_out,
                          const float* __restrict__ moe_f32,
                          const __nv_bfloat16* __restrict__ sh_out,
                          const __nv_bfloat16* __restrict__ sh_gate_raw,
                          int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float gate = sh_gate_raw ? sigmoid_f32(__bfloat162float(__ldg(sh_gate_raw + row))) : 0.0f;
    const float* mr = moe_f32 + static_cast<size_t>(row) * d;
    const __nv_bfloat16* sr = sh_out ? (sh_out + static_cast<size_t>(row) * d) : nullptr;
    __nv_bfloat16* yr = y_out + static_cast<size_t>(row) * d;
    if ((d & 7) == 0) {
        for (int c = tid * 8; c < d; c += 256 * 8) {
            const float4 m0 = __ldg(reinterpret_cast<const float4*>(mr + c));
            const float4 m1 = __ldg(reinterpret_cast<const float4*>(mr + c + 4));
            float a[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
            if (sr) {
                const uint4 su = __ldg(reinterpret_cast<const uint4*>(sr + c));
                const uint32_t sraw[4] = {su.x, su.y, su.z, su.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw[j]));
                    a[2 * j + 0] = __fmaf_rn(gate, s2.x, a[2 * j + 0]);
                    a[2 * j + 1] = __fmaf_rn(gate, s2.y, a[2 * j + 1]);
                }
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(a[0], a[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(a[2], a[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(a[4], a[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(a[6], a[7]);
            st_cs_u4(reinterpret_cast<uint4*>(yr + c), make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3)));
        }
    } else {
        for (int c = tid * 2; c < d; c += 512) {
            const float2 m2 = *reinterpret_cast<const float2*>(mr + c);
            float a0 = m2.x, a1 = m2.y;
            if (sr) {
                const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + c));
                a0 = __fmaf_rn(gate, s2.x, a0);
                a1 = __fmaf_rn(gate, s2.y, a1);
            }
            *reinterpret_cast<__nv_bfloat162*>(yr + c) = __floats2bfloat162_rn(a0, a1);
        }
    }
}

// --- 18C2. Fused Shared-Expert Gate Dot + FP32 MoE Accum -> BF16 (0-ULP bit-identical to
// k_f16_matvec_bf16_4w(N=1) + k_shared_expert_accum_f32, eliminates 40 tiny launches/step) ---
__global__ void __launch_bounds__(256)
k_shared_expert_accum_gated_f32(__nv_bfloat16* __restrict__ y_out,
                                const float* __restrict__ moe_f32,
                                const __nv_bfloat16* __restrict__ sh_out,
                                const __nv_bfloat16* __restrict__ x_bf16,
                                const half* __restrict__ sh_gate_w,
                                int m, int d) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float ws[4];
    if (tid < 128) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int k_q = d >> 2;
        const int k0 = warp * k_q;
        const int k1 = k0 + k_q;
        const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(row) * d;
        float acc = 0.0f;
        for (int kk = k0 + lane * 8; kk < k1; kk += 256) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(sh_gate_w + kk));
            const uint4 xu = __ldg(reinterpret_cast<const uint4*>(xr + kk));
            const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
            const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                acc = __fmaf_rn(xf.x, wf.x, __fmaf_rn(xf.y, wf.y, acc));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) ws[warp] = acc;
    }
    __syncthreads();

    const float gate = sigmoid_f32(__bfloat162float(__float2bfloat16_rn((ws[0] + ws[1]) + (ws[2] + ws[3]))));
    const float* mr = moe_f32 + static_cast<size_t>(row) * d;
    const __nv_bfloat16* sr = sh_out + static_cast<size_t>(row) * d;
    __nv_bfloat16* yr = y_out + static_cast<size_t>(row) * d;
    for (int c = tid * 8; c < d; c += 256 * 8) {
        const float4 m0 = __ldg(reinterpret_cast<const float4*>(mr + c));
        const float4 m1 = __ldg(reinterpret_cast<const float4*>(mr + c + 4));
        float a[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        const uint4 su = __ldg(reinterpret_cast<const uint4*>(sr + c));
        const uint32_t sraw[4] = {su.x, su.y, su.z, su.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sraw[j]));
            a[2 * j + 0] = __fmaf_rn(gate, s2.x, a[2 * j + 0]);
            a[2 * j + 1] = __fmaf_rn(gate, s2.y, a[2 * j + 1]);
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a[0], a[1]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a[2], a[3]);
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(a[4], a[5]);
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(a[6], a[7]);
        st_cs_u4(reinterpret_cast<uint4*>(yr + c), make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3)));
    }
}

// --- 18D. Certified Lossless 4-Bit Shadow LM Head + Exact EXL3-8b Atomic Rescore ---
__device__ __forceinline__ void atomicMaxFloatG(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

__device__ __forceinline__ void fwht128_g(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

__device__ __forceinline__ uint32_t exl3_mul1_decode2_g(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = s0 * 0x83DCD12Du;
    const uint32_t x1 = s1 * 0x83DCD12Du;
    const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t hh = (h0 & 0xffffu) | (h1 << 16);
    const half2 r = __hfma2(*reinterpret_cast<const half2*>(&hh),
                            __half2half2(__ushort_as_half(0x1eee)),
                            __half2half2(__ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void exl3_decode_k2_16_mul1(const uint32_t* tp, int lane,
                                                       uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    // K2 = 16 -> TW = 64 u32/tile, LW = 3 u32/lane, stream_end(p) = (p+1)*8
    const int first = 64 * lane + 8 - 16 + 2048;
    const int word = (first >> 5) & 63;
    const int offset = first & 31;
    const uint32_t w0 = __ldg(tp + word);
    const uint32_t w1 = __ldg(tp + ((word + 1) & 63));
    const uint32_t w2 = __ldg(tp + ((word + 2) & 63));
    const uint32_t hi  = __funnelshift_l(w1, w0, offset);
    const uint32_t mid = __funnelshift_l(w2, w1, offset);
    const uint32_t lo  = w2 << offset;

    uint32_t s[8];
    s[0] = (hi >> 16) & 0xffffu;
    s[1] = (hi >> 8)  & 0xffffu;
    s[2] = hi & 0xffffu;
    s[3] = __funnelshift_l(mid, hi, 24) >> 16;
    s[4] = (mid >> 16) & 0xffffu;
    s[5] = (mid >> 8)  & 0xffffu;
    s[6] = mid & 0xffffu;
    s[7] = __funnelshift_l(lo, mid, 24) >> 16;

    b0[0] = exl3_mul1_decode2_g(s[0], s[1]);
    b0[1] = exl3_mul1_decode2_g(s[2], s[3]);
    b1[0] = exl3_mul1_decode2_g(s[4], s[5]);
    b1[1] = exl3_mul1_decode2_g(s[6], s[7]);
}

__global__ void __launch_bounds__(256)
k_head_init_buffers(uint32_t* __restrict__ blk_mask, uint64_t* __restrict__ packed_best, int m, int nb) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < nb) blk_mask[idx] = 0u;
    if (idx < m) packed_best[idx] = 0ull;
}

template <int MAX_M, bool WRITE_F32_LOGITS>
__global__ void __launch_bounds__(128, 3)
k_head_screen_4bit_safe(const __nv_bfloat16* __restrict__ x,
                        const uint32_t* __restrict__ q4_w,
                        const half* __restrict__ q4_sc,
                        const half* __restrict__ q4_zr,
                        float* __restrict__ bmax_out,
                        float* __restrict__ logits_f32_out,
                        int m, int v, int k, uint32_t flags) {
    const int blk = static_cast<int>(blockIdx.x);
    const int nb = v >> 6;
    if (blk >= nb) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_in_blk = warp * 16 + (lane >> 1);
    const int half_k = lane & 1;
    const int kg = k >> 6;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(16) float x_s[MAX_M][64];
    __shared__ float x_sum_s[MAX_M][2];
    __shared__ float warp_max[4];

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    for (int g_idx = 0; g_idx < kg; ++g_idx) {
        const int g_k = g_idx * 64;
        for (int idx = tid; idx < m * 32; idx += 128) {
            const int r = idx >> 5;
            const int c2 = (idx & 31) * 2;
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(r) * k + g_k + c2);
            const float2 f2 = __bfloat1622float2(b2);
            x_s[r][c2] = f2.x;
            x_s[r][c2 + 1] = f2.y;
            float hs = f2.x + f2.y;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) hs += __shfl_xor_sync(0xffffffffu, hs, off);
            if ((lane & 15) == 0) x_sum_s[r][lane >> 4] = hs;
        }

        const size_t tile_idx = static_cast<size_t>(blk) * kg + g_idx;
        const uint32_t* wp = q4_w + (tile_idx * 64 + col_in_blk) * 8 + half_k * 4;
        const uint4 w4 = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(wp, pol)
                                                  : __ldg(reinterpret_cast<const uint4*>(wp));
        const float sc = __half2float(__ldg(q4_sc + tile_idx * 64 + col_in_blk));
        const float zr = __half2float(__ldg(q4_zr + tile_idx * 64 + col_in_blk));
        __syncthreads();

        const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
        const int k_loc = half_k * 32;

        float raw_dot[MAX_M];
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) raw_dot[r] = 0.0f;

#pragma unroll
        for (int pw = 0; pw < 4; ++pw) {
            uint32_t nibs = ww[pw];
            float qv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                qv[j] = static_cast<float>(nibs & 0xFu);
                nibs >>= 4;
            }
            const int ko = k_loc + pw * 8;
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < m) {
                    const float4 x0 = *reinterpret_cast<const float4*>(&x_s[r][ko]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&x_s[r][ko + 4]);
                    float d = raw_dot[r];
                    d = __fmaf_rn(x0.x, qv[0], d);
                    d = __fmaf_rn(x0.y, qv[1], d);
                    d = __fmaf_rn(x0.z, qv[2], d);
                    d = __fmaf_rn(x0.w, qv[3], d);
                    d = __fmaf_rn(x1.x, qv[4], d);
                    d = __fmaf_rn(x1.y, qv[5], d);
                    d = __fmaf_rn(x1.z, qv[6], d);
                    d = __fmaf_rn(x1.w, qv[7], d);
                    raw_dot[r] = d;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < m) {
                acc[r] = __fmaf_rn(raw_dot[r], sc, __fmaf_rn(x_sum_s[r][half_k], zr, acc[r]));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < m) {
            const float score = acc[r] + __shfl_xor_sync(0xffffffffu, acc[r], 1);
            if constexpr (WRITE_F32_LOGITS) {
                if (half_k == 0) {
                    logits_f32_out[static_cast<size_t>(r) * v + blk * 64 + col_in_blk] = score;
                }
            } else {
                float mx = score;
#pragma unroll
                for (int off = 16; off >= 2; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                if (lane == 0) warp_max[warp] = mx;
                __syncthreads();
                if (tid == 0) {
                    const float bm = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
                    bmax_out[static_cast<size_t>(r) * nb + blk] = bm;
                }
                __syncthreads();
            }
        }
    }
}

// Per-row exact Top-32 block selector (grid = m CTAs of 1024 threads -> ~15 us total!)
// Selects the 32 highest-scoring 64-col blocks (= 2,048 vocab tokens) per row deterministically.
__global__ void __launch_bounds__(1024)
k_head_select_top32(const float* __restrict__ bmax,
                    uint32_t* __restrict__ blk_mask,
                    int m, int nb, int k_hot) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row_bm = bmax + static_cast<size_t>(r) * nb;
    float vals[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = tid * 4 + j;
        vals[j] = (b < nb) ? __ldg(row_bm + b) : -INFINITY;
    }

    __shared__ float w_val[32];
    __shared__ int32_t w_idx[32];
    __shared__ int32_t s_best_b;

    const uint32_t bit = 1u << r;
    for (int iter = 0; iter < k_hot; ++iter) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int32_t b = tid * 4 + j;
            if (b < nb && (vals[j] > bv || (vals[j] == bv && b < bi))) {
                bv = vals[j];
                bi = b;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_val[warp] = bv; w_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gv = w_val[lane];
            int32_t gi = w_idx[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                s_best_b = gi;
                if (gi < nb) atomicOr(&blk_mask[gi], bit);
            }
        }
        __syncthreads();
        const int32_t chosen = s_best_b;
        if ((chosen >> 2) == tid) {
            vals[chosen & 3] = -INFINITY;
        }
    }
}

__global__ void __launch_bounds__(1024)
k_head_compact_masks(const uint32_t* __restrict__ blk_mask,
                     uint32_t* __restrict__ uni_blocks,
                     uint32_t* __restrict__ uni_masks,
                     uint32_t* __restrict__ uni_count,
                     int nb) {
    __shared__ uint32_t warp_cnt[32];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t masks[4] = {0u, 0u, 0u, 0u};
    uint32_t local_cnt = 0u;
    for (int j = 0; j < 4; ++j) {
        const int b = tid * 4 + j;
        if (b < nb) {
            const uint32_t msk = blk_mask[b];
            masks[j] = msk;
            if (msk != 0u) ++local_cnt;
        }
    }

    uint32_t inc = local_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += t;
    }
    if (lane == 31) warp_cnt[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t s = warp_cnt[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t t = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s += t;
        }
        warp_cnt[lane] = s;
    }
    __syncthreads();

    uint32_t pos = inc - local_cnt + (warp ? warp_cnt[warp - 1] : 0u);
    for (int j = 0; j < 4; ++j) {
        const int b = tid * 4 + j;
        if (b < nb && masks[j] != 0u) {
            uni_blocks[pos] = static_cast<uint32_t>(b);
            uni_masks[pos] = masks[j];
            ++pos;
        }
    }
    if (tid == 0) *uni_count = warp_cnt[31];
}

__global__ void __launch_bounds__(128)
k_head_rescore_exl3_atomic(const __nv_bfloat16* __restrict__ x,
                           const uint32_t* __restrict__ trellis,
                           const half* __restrict__ suh,
                           const half* __restrict__ svh,
                           const uint32_t* __restrict__ uni_blocks,
                           const uint32_t* __restrict__ uni_masks,
                           const uint32_t* __restrict__ uni_count,
                           uint64_t* __restrict__ packed_best,
                           int m, int v, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = 64;

    const uint32_t ucnt = *uni_count;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_supers = k >> 7;
    const int64_t stride_k = static_cast<int64_t>(v >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;

    __shared__ __align__(128) half xh_s[128];
    __shared__ __align__(128) float red[4 * 128];

    for (uint32_t u_idx = blockIdx.x; u_idx < ucnt; u_idx += gridDim.x) {
        const uint32_t blk64 = uni_blocks[u_idx];
        const uint32_t rmask = uni_masks[u_idx];
        const uint32_t nb128 = blk64 >> 1;
        const int half64 = static_cast<int>(blk64 & 1u);
        const int col0 = static_cast<int>(nb128) * 128;
        const uint32_t* nb_base = trellis + static_cast<size_t>(nb128) * stride_nb;

        for (int row = 0; row < m; ++row) {
            if (!((rmask >> row) & 1u)) continue;

            float acc[8][2][4];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

            for (int ks = 0; ks < k_supers; ++ks) {
                if (warp == 0) {
                    const int kb = ks * 128 + 4 * lane;
                    const uint2 xu = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * k + kb);
                    const uint2 su = *reinterpret_cast<const uint2*>(suh + kb);
                    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                    const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
                    const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
                    float xv[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
                    fwht128_g(xv, lane);
                    const half2 ha = __floats2half2_rn(xv[0] * HAD_SCALE, xv[1] * HAD_SCALE);
                    const half2 hb = __floats2half2_rn(xv[2] * HAD_SCALE, xv[3] * HAD_SCALE);
                    uint2 ho;
                    ho.x = *reinterpret_cast<const uint32_t*>(&ha);
                    ho.y = *reinterpret_cast<const uint32_t*>(&hb);
                    *reinterpret_cast<uint2*>(xh_s + 4 * lane) = ho;
                }
                __syncthreads();

#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int sub_k = (p * 4 + warp) * 16;
                    const int kt = ks * 8 + p * 4 + warp;
                    const half* a0 = xh_s + sub_k + 2 * t;
                    uint32_t af[4];
                    af[0] = *reinterpret_cast<const uint32_t*>(a0);
                    af[1] = af[0];
                    af[2] = *reinterpret_cast<const uint32_t*>(a0 + 8);
                    af[3] = af[2];

                    const uint32_t* tp_row = nb_base + static_cast<size_t>(kt) * stride_k;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t b0[2], b1[2];
                        exl3_decode_k2_16_mul1(tp_row + i * TW, lane, b0, b1);
                        mma_f16_m16n8k16_g(acc[i][0], af, b0);
                        mma_f16_m16n8k16_g(acc[i][1], af, b1);
                    }
                }
                __syncthreads();
            }

            if (g == 0) {
                float* dst = red + warp * 128;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[i * 16 + 2 * t]         = acc[i][0][0];
                    dst[i * 16 + 2 * t + 1]     = acc[i][0][1];
                    dst[i * 16 + 8 + 2 * t]     = acc[i][1][0];
                    dst[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
                }
            }
            __syncthreads();

            if (warp == 0) {
                float fv[4] = {0, 0, 0, 0};
#pragma unroll
                for (int w_id = 0; w_id < 4; ++w_id) {
                    const float4 u = *reinterpret_cast<const float4*>(red + w_id * 128 + 4 * lane);
                    fv[0] += u.x; fv[1] += u.y; fv[2] += u.z; fv[3] += u.w;
                }
                fwht128_g(fv, lane);
                const uint2 svu = *reinterpret_cast<const uint2*>(svh + col0 + 4 * lane);
                const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
                const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
                fv[0] *= HAD_SCALE * sva.x;
                fv[1] *= HAD_SCALE * sva.y;
                fv[2] *= HAD_SCALE * svb.x;
                fv[3] *= HAD_SCALE * svb.y;

                const int in_half = ((4 * lane) >= half64 * 64) && ((4 * lane) < (half64 + 1) * 64);
                float bv = -INFINITY;
                int bi = 0x7fffffff;
                if (in_half) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tok = col0 + 4 * lane + j;
                        if (tok < v && (fv[j] > bv || (fv[j] == bv && tok < bi))) {
                            bv = fv[j]; bi = tok;
                        }
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0 && bi != 0x7fffffff) {
                    const uint32_t fb = __float_as_uint(bv);
                    const uint32_t ord_f = (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
                    const uint64_t key = (static_cast<uint64_t>(ord_f) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(bi));
                    atomicMax(reinterpret_cast<unsigned long long*>(&packed_best[row]), static_cast<unsigned long long>(key));
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(32)
k_head_unpack_best(const uint64_t* __restrict__ packed_best,
                   int32_t* __restrict__ out_tokens,
                   float* __restrict__ out_scores,
                   int m) {
    const int r = static_cast<int>(threadIdx.x);
    if (r >= m) return;
    const uint64_t k = packed_best[r];
    if (k == 0ull) {
        if (out_tokens) out_tokens[r] = 0;
        if (out_scores) out_scores[r] = -INFINITY;
        return;
    }
    const uint32_t ord_f = static_cast<uint32_t>(k >> 32);
    const uint32_t fb = (ord_f & 0x80000000u) ? (ord_f ^ 0x80000000u) : (~ord_f);
    if (out_tokens) out_tokens[r] = static_cast<int32_t>(~static_cast<uint32_t>(k & 0xFFFFFFFFu));
    if (out_scores) out_scores[r] = __uint_as_float(fb);
}

__device__ __forceinline__ void q4g_repack_fp8_to_slots(uint4 w, int t4, uint32_t (&slot)[4]) {
    const uint32_t w0 = __byte_perm(w.x, w.z, 0x5410u);
    const uint32_t w1 = __byte_perm(w.x, w.z, 0x7632u);
    const uint32_t w2 = __byte_perm(w.y, w.w, 0x5410u);
    const uint32_t w3 = __byte_perm(w.y, w.w, 0x7632u);
    const uint32_t p0 = (t4 & 1) ? w0 : w1;
    const uint32_t p1 = (t4 & 1) ? w2 : w3;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    const uint32_t r0 = (t4 & 1) ? q0 : w0;
    const uint32_t r1 = (t4 & 1) ? w1 : q0;
    const uint32_t r2 = (t4 & 1) ? q1 : w2;
    const uint32_t r3 = (t4 & 1) ? w3 : q1;
    const uint32_t s0 = (t4 & 2) ? r0 : r2;
    const uint32_t s1 = (t4 & 2) ? r1 : r3;
    const uint32_t t0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    const uint32_t t1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    slot[0] = (t4 & 2) ? t0 : r0;
    slot[1] = (t4 & 2) ? t1 : r1;
    slot[2] = (t4 & 2) ? r2 : t0;
    slot[3] = (t4 & 2) ? r3 : t1;
}

// --- 18E. Fast Tensor Core MXFP8 GEMM for DFlash2 Drafter (M=1..31, M_CAP=8 or 16, BN=8 or 16, NW=4 or 8) ---
// Direct register FP8->FP16 unpack via 4-shuffle butterfly repack (ZERO W_s/W_sc/A_s SMEM!) and direct L2
// register loads of X via ld_u32_pdl (ZERO K-loop __syncthreads() — only 1 sync in epilogue!),
// 1-step software weight prefetch overlapped with MMA, line-1 PDL weight prefetch before griddepcontrol.wait,
// L2::evict_first 128-bit weight loads, 0 B spills.
template <int BN, int M_CAP, int NW = 4>
__global__ void __launch_bounds__(NW * 32, (M_CAP <= 8 && NW == 4) ? 6 : 3)
k_mxfp8_gemm_small_m_tc(const __nv_bfloat16* __restrict__ x,
                        const uint8_t* __restrict__ w_fp8,
                        const uint8_t* __restrict__ w_sc,
                        __nv_bfloat16* __restrict__ y,
                        int m, int n, int k, uint32_t flags) {
    constexpr int NI = BN / 8;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int r0 = static_cast<int>(blockIdx.y) * M_CAP;
    const int rn = (m - r0 < M_CAP) ? (m - r0) : M_CAP;
    if (n0 >= n || rn <= 0) return;
    pdl_launch();

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    const int n64        = n0 >> 6;
    const int n_loc_base = n0 & 63;
    const int kg         = k >> 6;
    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(128) float red_s[NW][M_CAP][BN];  // 1..4 KiB (only epilogue reduction!)

    auto load_w = [&](int kb, uint4 (&wu)[NI], uint32_t (&sc_raw)[NI]) {
        if (kb < kg) {
            const size_t tile_idx = static_cast<size_t>(n64) * kg + kb;
            const uint8_t* wp_tile = w_fp8 + tile_idx * 4096;
            const uint8_t* sp_tile = w_sc  + tile_idx * 128;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int n_col = n0 + ni * 8 + g;
                const int n_loc = n_loc_base + ni * 8 + g;
                if (n_col < n) {
                    const uint8_t* wp = wp_tile + n_loc * 64 + t * 16;
                    wu[ni] = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
                    if (t == 0) {
                        sc_raw[ni] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sp_tile + n_loc * 2)));
                    }
                } else {
                    wu[ni] = make_uint4(0u, 0u, 0u, 0u);
                    sc_raw[ni] = 0x7F7Fu;
                }
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                wu[ni] = make_uint4(0u, 0u, 0u, 0u);
                sc_raw[ni] = 0x7F7Fu;
            }
        }
    };

    // Prefetch first weight tile BEFORE pdl_wait so static weight DRAM fetches overlap upstream epilogue!
    uint4 wu_cur[NI];
    uint32_t sc_cur[NI];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sc_cur[ni] = 0x7F7Fu;
    load_w(warp, wu_cur, sc_cur);
    pdl_wait();

    float acc[NI][(M_CAP == 8) ? 2 : 4];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
        acc[ni][0] = 0.f; acc[ni][1] = 0.f;
        if constexpr (M_CAP == 16) { acc[ni][2] = 0.f; acc[ni][3] = 0.f; }
    }

    const int r_g0 = (g < rn) ? (r0 + g) : r0;
    const int r_g1 = (g + 8 < rn) ? (r0 + g + 8) : r0;

    for (int kb_base = 0; kb_base < kg; kb_base += NW) {
        uint4 wu_nxt[NI];
        uint32_t sc_nxt[NI];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sc_nxt[ni] = 0x7F7Fu;
        if (kb_base + NW < kg) {
            load_w(kb_base + NW + warp, wu_nxt, sc_nxt);
        }

        const int kb = kb_base + warp;
        if (kb < kg) {
            uint32_t w_slot[NI][4];
            uint32_t sca_u[NI], scb_u[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                q4g_repack_fp8_to_slots(wu_cur[ni], t, w_slot[ni]);
                sca_u[ni] = __shfl_sync(0xffffffffu, sc_cur[ni], (2 * t + 0) * 4);
                scb_u[ni] = __shfl_sync(0xffffffffu, sc_cur[ni], (2 * t + 1) * 4);
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk[NI][(M_CAP == 8) ? 2 : 4];
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    blk[ni][0] = 0.f; blk[ni][1] = 0.f;
                    if constexpr (M_CAP == 16) { blk[ni][2] = 0.f; blk[ni][3] = 0.f; }
                }
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int k_off = kb * 64 + sub * 32 + k16 * 16 + 2 * t;
                    uint32_t a0, a2;
                    uint32_t af[4];
                    if constexpr (M_CAP == 8) {
                        const __nv_bfloat16* xp0 = x + static_cast<size_t>(r_g0) * k + k_off;
                        a0 = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0));
                        a2 = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0 + 8));
                    } else {
                        const __nv_bfloat16* xp0 = x + static_cast<size_t>(r_g0) * k + k_off;
                        const __nv_bfloat16* xp1 = x + static_cast<size_t>(r_g1) * k + k_off;
                        af[0] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0));
                        af[1] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp1));
                        af[2] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0 + 8));
                        af[3] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp1 + 8));
                    }
                    const int s_idx = sub * 2 + k16;
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        const uint32_t sw = w_slot[ni][s_idx];
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                        const uint32_t b[2] = {
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1)
                        };
                        if constexpr (M_CAP == 8) {
                            mma_f16_m16n8k16_m8_g(blk[ni], a0, a2, b);
                        } else {
                            mma_f16_m16n8k16_g(blk[ni], af, b);
                        }
                    }
                }
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    const float sca = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sca_u[ni] & 0xFFu) : (sca_u[ni] >> 8)));
                    const float scb = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (scb_u[ni] & 0xFFu) : (scb_u[ni] >> 8)));
                    acc[ni][0] = __fmaf_rn(blk[ni][0], sca, acc[ni][0]);
                    acc[ni][1] = __fmaf_rn(blk[ni][1], scb, acc[ni][1]);
                    if constexpr (M_CAP == 16) {
                        acc[ni][2] = __fmaf_rn(blk[ni][2], sca, acc[ni][2]);
                        acc[ni][3] = __fmaf_rn(blk[ni][3], scb, acc[ni][3]);
                    }
                }
            }
        }
        if (kb_base + NW < kg) {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                wu_cur[ni] = wu_nxt[ni];
                sc_cur[ni] = sc_nxt[ni];
            }
        }
    }

#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
        red_s[warp][g][ni * 8 + 2 * t + 0] = acc[ni][0];
        red_s[warp][g][ni * 8 + 2 * t + 1] = acc[ni][1];
        if constexpr (M_CAP == 16) {
            red_s[warp][g + 8][ni * 8 + 2 * t + 0] = acc[ni][2];
            red_s[warp][g + 8][ni * 8 + 2 * t + 1] = acc[ni][3];
        }
    }
    __syncthreads();

    if constexpr (BN == 16) {
        if (tid < M_CAP * 8) {
            const int rr = tid >> 3;
            const int cc = (tid & 7) * 2;
            if (rr < rn && n0 + cc < n) {
                float s0 = 0.f;
#pragma unroll
                for (int w = 0; w < NW; ++w) s0 += red_s[w][rr][cc];
                if (n0 + cc + 1 < n) {
                    float s1 = 0.f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) s1 += red_s[w][rr][cc + 1];
                    *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r0 + rr) * n + n0 + cc) =
                        __floats2bfloat162_rn(s0, s1);
                } else {
                    y[static_cast<size_t>(r0 + rr) * n + n0 + cc] = __float2bfloat16_rn(s0);
                }
            }
        }
    } else {
        if (tid < M_CAP * 4) {
            const int rr = tid >> 2;
            const int cc = (tid & 3) * 2;
            if (rr < rn && n0 + cc < n) {
                float s0 = 0.f;
#pragma unroll
                for (int w = 0; w < NW; ++w) s0 += red_s[w][rr][cc];
                if (n0 + cc + 1 < n) {
                    float s1 = 0.f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) s1 += red_s[w][rr][cc + 1];
                    *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r0 + rr) * n + n0 + cc) =
                        __floats2bfloat162_rn(s0, s1);
                } else {
                    y[static_cast<size_t>(r0 + rr) * n + n0 + cc] = __float2bfloat16_rn(s0);
                }
            }
        }
    }
}

// Fused DFlash2 MLP gate_proj + up_proj + SwiGLU (BN=8 or 16, loads X once, zero blk_up DRAM traffic!)
// Zero-A_s, zero K-loop __syncthreads() (direct L2 register loads via ld_u32_pdl), 1-step weight prefetch,
// and line-1 PDL overlap.
template <int BN, int M_CAP>
__global__ void __launch_bounds__(128, (M_CAP <= 8 && BN == 8) ? 6 : 4)
k_mxfp8_gate_up_swiglu_small_m_tc(const __nv_bfloat16* __restrict__ x,
                                  const uint8_t* __restrict__ wg_fp8,
                                  const uint8_t* __restrict__ wg_sc,
                                  const uint8_t* __restrict__ wu_fp8,
                                  const uint8_t* __restrict__ wu_sc,
                                  __nv_bfloat16* __restrict__ y,
                                  int m, int n, int k, uint32_t flags) {
    constexpr int NI = BN / 8;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int r0 = static_cast<int>(blockIdx.y) * M_CAP;
    const int rn = (m - r0 < M_CAP) ? (m - r0) : M_CAP;
    if (n0 >= n || rn <= 0) return;
    pdl_launch();

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    const int n64        = n0 >> 6;
    const int n_loc_base = n0 & 63;
    const int kg         = k >> 6;
    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    __shared__ struct {
        __align__(128) float g[4][M_CAP][BN];
        __align__(128) float u[4][M_CAP][BN];
    } red;

    auto load_wu = [&](int kb, uint4 (&wg4)[NI], uint4 (&wu4)[NI], uint32_t (&scg)[NI], uint32_t (&scu)[NI]) {
        if (kb < kg) {
            const size_t tile_idx = static_cast<size_t>(n64) * kg + kb;
            const uint8_t* wgp_tile = wg_fp8 + tile_idx * 4096;
            const uint8_t* wup_tile = wu_fp8 + tile_idx * 4096;
            const uint8_t* sgp_tile = wg_sc  + tile_idx * 128;
            const uint8_t* sup_tile = wu_sc  + tile_idx * 128;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int n_col = n0 + ni * 8 + g;
                const int n_loc = n_loc_base + ni * 8 + g;
                if (n_col < n) {
                    const uint8_t* wgp = wgp_tile + n_loc * 64 + t * 16;
                    const uint8_t* wup = wup_tile + n_loc * 64 + t * 16;
                    wg4[ni] = use_evict ? ld_v4_evict(wgp, pol) : __ldg(reinterpret_cast<const uint4*>(wgp));
                    wu4[ni] = use_evict ? ld_v4_evict(wup, pol) : __ldg(reinterpret_cast<const uint4*>(wup));
                    if (t == 0) {
                        scg[ni] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sgp_tile + n_loc * 2)));
                        scu[ni] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sup_tile + n_loc * 2)));
                    }
                } else {
                    wg4[ni] = make_uint4(0u, 0u, 0u, 0u);
                    wu4[ni] = make_uint4(0u, 0u, 0u, 0u);
                    scg[ni] = 0x7F7Fu;
                    scu[ni] = 0x7F7Fu;
                }
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                wg4[ni] = make_uint4(0u, 0u, 0u, 0u);
                wu4[ni] = make_uint4(0u, 0u, 0u, 0u);
                scg[ni] = 0x7F7Fu;
                scu[ni] = 0x7F7Fu;
            }
        }
    };

    uint4 wg_cur[NI], wu_cur[NI];
    uint32_t scg_cur[NI], scu_cur[NI];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) { scg_cur[ni] = 0x7F7Fu; scu_cur[ni] = 0x7F7Fu; }
    load_wu(warp, wg_cur, wu_cur, scg_cur, scu_cur);
    pdl_wait();

    float g_acc[NI][(M_CAP == 8) ? 2 : 4];
    float u_acc[NI][(M_CAP == 8) ? 2 : 4];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
        g_acc[ni][0] = 0.f; g_acc[ni][1] = 0.f; u_acc[ni][0] = 0.f; u_acc[ni][1] = 0.f;
        if constexpr (M_CAP == 16) { g_acc[ni][2] = 0.f; g_acc[ni][3] = 0.f; u_acc[ni][2] = 0.f; u_acc[ni][3] = 0.f; }
    }

    const int r_g0 = (g < rn) ? (r0 + g) : r0;
    const int r_g1 = (g + 8 < rn) ? (r0 + g + 8) : r0;

    for (int kb_base = 0; kb_base < kg; kb_base += 4) {
        uint4 wg_nxt[NI], wu_nxt[NI];
        uint32_t scg_nxt[NI], scu_nxt[NI];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) { scg_nxt[ni] = 0x7F7Fu; scu_nxt[ni] = 0x7F7Fu; }
        if (kb_base + 4 < kg) {
            load_wu(kb_base + 4 + warp, wg_nxt, wu_nxt, scg_nxt, scu_nxt);
        }

        const int kb = kb_base + warp;
        if (kb < kg) {
            uint32_t wg_slot[NI][4], wu_slot[NI][4];
            uint32_t ga_u[NI], gb_u[NI], ua_u[NI], ub_u[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                q4g_repack_fp8_to_slots(wg_cur[ni], t, wg_slot[ni]);
                q4g_repack_fp8_to_slots(wu_cur[ni], t, wu_slot[ni]);
                ga_u[ni] = __shfl_sync(0xffffffffu, scg_cur[ni], (2 * t + 0) * 4);
                gb_u[ni] = __shfl_sync(0xffffffffu, scg_cur[ni], (2 * t + 1) * 4);
                ua_u[ni] = __shfl_sync(0xffffffffu, scu_cur[ni], (2 * t + 0) * 4);
                ub_u[ni] = __shfl_sync(0xffffffffu, scu_cur[ni], (2 * t + 1) * 4);
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float gb[NI][(M_CAP == 8) ? 2 : 4];
                float ub[NI][(M_CAP == 8) ? 2 : 4];
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    gb[ni][0] = 0.f; gb[ni][1] = 0.f; ub[ni][0] = 0.f; ub[ni][1] = 0.f;
                    if constexpr (M_CAP == 16) { gb[ni][2] = 0.f; gb[ni][3] = 0.f; ub[ni][2] = 0.f; ub[ni][3] = 0.f; }
                }
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int k_off = kb * 64 + sub * 32 + k16 * 16 + 2 * t;
                    uint32_t a0, a2;
                    uint32_t af[4];
                    if constexpr (M_CAP == 8) {
                        const __nv_bfloat16* xp0 = x + static_cast<size_t>(r_g0) * k + k_off;
                        a0 = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0));
                        a2 = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0 + 8));
                    } else {
                        const __nv_bfloat16* xp0 = x + static_cast<size_t>(r_g0) * k + k_off;
                        const __nv_bfloat16* xp1 = x + static_cast<size_t>(r_g1) * k + k_off;
                        af[0] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0));
                        af[1] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp1));
                        af[2] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp0 + 8));
                        af[3] = bf162_to_f162_clamped_u32(ld_u32_pdl(xp1 + 8));
                    }
                    const int s_idx = sub * 2 + k16;
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        {
                            const uint32_t sw = wg_slot[ni][s_idx];
                            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                            const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                            if constexpr (M_CAP == 8) { mma_f16_m16n8k16_m8_g(gb[ni], a0, a2, b); }
                            else { mma_f16_m16n8k16_g(gb[ni], af, b); }
                        }
                        {
                            const uint32_t sw = wu_slot[ni][s_idx];
                            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                            const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                            if constexpr (M_CAP == 8) { mma_f16_m16n8k16_m8_g(ub[ni], a0, a2, b); }
                            else { mma_f16_m16n8k16_g(ub[ni], af, b); }
                        }
                    }
                }
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    const float gsa = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (ga_u[ni] & 0xFFu) : (ga_u[ni] >> 8)));
                    const float gsb = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (gb_u[ni] & 0xFFu) : (gb_u[ni] >> 8)));
                    g_acc[ni][0] = __fmaf_rn(gb[ni][0], gsa, g_acc[ni][0]);
                    g_acc[ni][1] = __fmaf_rn(gb[ni][1], gsb, g_acc[ni][1]);
                    if constexpr (M_CAP == 16) {
                        g_acc[ni][2] = __fmaf_rn(gb[ni][2], gsa, g_acc[ni][2]);
                        g_acc[ni][3] = __fmaf_rn(gb[ni][3], gsb, g_acc[ni][3]);
                    }

                    const float usa = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (ua_u[ni] & 0xFFu) : (ua_u[ni] >> 8)));
                    const float usb = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (ub_u[ni] & 0xFFu) : (ub_u[ni] >> 8)));
                    u_acc[ni][0] = __fmaf_rn(ub[ni][0], usa, u_acc[ni][0]);
                    u_acc[ni][1] = __fmaf_rn(ub[ni][1], usb, u_acc[ni][1]);
                    if constexpr (M_CAP == 16) {
                        u_acc[ni][2] = __fmaf_rn(ub[ni][2], usa, u_acc[ni][2]);
                        u_acc[ni][3] = __fmaf_rn(ub[ni][3], usb, u_acc[ni][3]);
                    }
                }
            }
        }
        if (kb_base + 4 < kg) {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                wg_cur[ni] = wg_nxt[ni]; wu_cur[ni] = wu_nxt[ni];
                scg_cur[ni] = scg_nxt[ni]; scu_cur[ni] = scu_nxt[ni];
            }
        }
    }

#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
        red.g[warp][g][ni * 8 + 2 * t + 0] = g_acc[ni][0];
        red.g[warp][g][ni * 8 + 2 * t + 1] = g_acc[ni][1];
        red.u[warp][g][ni * 8 + 2 * t + 0] = u_acc[ni][0];
        red.u[warp][g][ni * 8 + 2 * t + 1] = u_acc[ni][1];
        if constexpr (M_CAP == 16) {
            red.g[warp][g + 8][ni * 8 + 2 * t + 0] = g_acc[ni][2];
            red.g[warp][g + 8][ni * 8 + 2 * t + 1] = g_acc[ni][3];
            red.u[warp][g + 8][ni * 8 + 2 * t + 0] = u_acc[ni][2];
            red.u[warp][g + 8][ni * 8 + 2 * t + 1] = u_acc[ni][3];
        }
    }
    __syncthreads();

    if constexpr (BN == 16) {
        if (tid < M_CAP * 8) {
            const int rr = tid >> 3;
            const int cc = (tid & 7) * 2;
            if (rr < rn && n0 + cc < n) {
                const float g0 = red.g[0][rr][cc] + red.g[1][rr][cc] + red.g[2][rr][cc] + red.g[3][rr][cc];
                const float u0 = red.u[0][rr][cc] + red.u[1][rr][cc] + red.u[2][rr][cc] + red.u[3][rr][cc];
                const float o0 = silu_f32(g0) * u0;
                if (n0 + cc + 1 < n) {
                    const float g1 = red.g[0][rr][cc + 1] + red.g[1][rr][cc + 1] + red.g[2][rr][cc + 1] + red.g[3][rr][cc + 1];
                    const float u1 = red.u[0][rr][cc + 1] + red.u[1][rr][cc + 1] + red.u[2][rr][cc + 1] + red.u[3][rr][cc + 1];
                    const float o1 = silu_f32(g1) * u1;
                    *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r0 + rr) * n + n0 + cc) =
                        __floats2bfloat162_rn(o0, o1);
                } else {
                    y[static_cast<size_t>(r0 + rr) * n + n0 + cc] = __float2bfloat16_rn(o0);
                }
            }
        }
    } else {
        if (tid < M_CAP * 4) {
            const int rr = tid >> 2;
            const int cc = (tid & 3) * 2;
            if (rr < rn && n0 + cc < n) {
                const float g0 = red.g[0][rr][cc] + red.g[1][rr][cc] + red.g[2][rr][cc] + red.g[3][rr][cc];
                const float u0 = red.u[0][rr][cc] + red.u[1][rr][cc] + red.u[2][rr][cc] + red.u[3][rr][cc];
                const float o0 = silu_f32(g0) * u0;
                if (n0 + cc + 1 < n) {
                    const float g1 = red.g[0][rr][cc + 1] + red.g[1][rr][cc + 1] + red.g[2][rr][cc + 1] + red.g[3][rr][cc + 1];
                    const float u1 = red.u[0][rr][cc + 1] + red.u[1][rr][cc + 1] + red.u[2][rr][cc + 1] + red.u[3][rr][cc + 1];
                    const float o1 = silu_f32(g1) * u1;
                    *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r0 + rr) * n + n0 + cc) =
                        __floats2bfloat162_rn(o0, o1);
                } else {
                    y[static_cast<size_t>(r0 + rr) * n + n0 + cc] = __float2bfloat16_rn(o0);
                }
            }
        }
    }
}

// Fast Tensor Core 4-bit Shadow LM Head for DFlash2 (M <= 16, BN=64, BK=64, 4 warps x 16 cols/warp):
// Zero W_s SMEM (direct register Q4->FP16 via 4-lane shuffle + __hsub2/__hfma2), 1-step weight prefetch,
// PDL overlap, 1-2 KiB X_s SMEM (6+ CTAs/SM), coalesced float2 stores, 0 B spills.
template <int M_CAP>
__global__ void __launch_bounds__(128, 6)
k_head_shadow_tc_16x64_f32_logits(const __nv_bfloat16* __restrict__ x,
                                  const uint32_t* __restrict__ q4_w,
                                  const half* __restrict__ q4_sc,
                                  const half* __restrict__ q4_zr,
                                  float* __restrict__ logits_f32_out,
                                  int m, int v, int k, uint32_t flags) {
    const int blk = static_cast<int>(blockIdx.x);
    const int nb  = v >> 6;
    if (blk >= nb || m <= 0) return;
    pdl_launch();

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3
    const int qbase = lane & ~3;
    const int ar    = (M_CAP == 8) ? (lane & 7) : (lane & 15);
    const int c_ld  = (lane >> 4) * 8;
    (void)ar; (void)c_ld;
    const int kg    = k >> 6;
    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(128) half x_s[M_CAP][64];  // 1 KiB (M_CAP=8) or 2 KiB (M_CAP=16)

    const half2 kBias = __half2half2(__ushort_as_half(0x6400u));  // 1024.0h

    auto load_q4 = [&](int g_idx, uint2 (&w2)[2], half2 (&sc2)[2], half2 (&zr2)[2]) {
        const size_t tile_idx = static_cast<size_t>(blk) * kg + g_idx;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c_loc = warp * 16 + ni * 8 + g;
            const uint32_t* wp = q4_w + (tile_idx * 64 + c_loc) * 8 + t * 2;
            w2[ni] = use_evict ? ld_v2_evict(wp, pol) : __ldg(reinterpret_cast<const uint2*>(wp));
            sc2[ni] = __half2half2(__ldg(q4_sc + tile_idx * 64 + c_loc));
            zr2[ni] = __half2half2(__ldg(q4_zr + tile_idx * 64 + c_loc));
        }
    };

    // Prefetch first K-group of Q4 weights BEFORE pdl_wait to hide upstream drafter epilogue!
    uint2 w_cur[2];
    half2 sc_cur[2], zr_cur[2];
    load_q4(0, w_cur, sc_cur, zr_cur);
    pdl_wait();

    float acc[2][(M_CAP == 8) ? 2 : 4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f;
        if constexpr (M_CAP == 16) { acc[ni][2] = 0.0f; acc[ni][3] = 0.0f; }
    }

    for (int g_idx = 0; g_idx < kg; ++g_idx) {
        const int g_k = g_idx * 64;
        if constexpr (M_CAP == 8) {
            if (tid < 64) {
                const int r = tid >> 3;
                const int c8 = tid & 7;
                const int sc8 = c8 ^ (r & 7);
                if (r < m) {
                    const uint4 xu = ld_v4_pdl(x + static_cast<size_t>(r) * k + g_k + c8 * 8);
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
                    const half2 q0 = __floats2half2_rn(fminf(fmaxf(f0.x, -65504.0f), 65504.0f),
                                                       fminf(fmaxf(f0.y, -65504.0f), 65504.0f));
                    const half2 q1 = __floats2half2_rn(fminf(fmaxf(f1.x, -65504.0f), 65504.0f),
                                                       fminf(fmaxf(f1.y, -65504.0f), 65504.0f));
                    const half2 q2 = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                       fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                    const half2 q3 = __floats2half2_rn(fminf(fmaxf(f3.x, -65504.0f), 65504.0f),
                                                       fminf(fmaxf(f3.y, -65504.0f), 65504.0f));
                    *reinterpret_cast<uint4*>(&x_s[r][sc8 * 8]) = make_uint4(
                        *reinterpret_cast<const uint32_t*>(&q0), *reinterpret_cast<const uint32_t*>(&q1),
                        *reinterpret_cast<const uint32_t*>(&q2), *reinterpret_cast<const uint32_t*>(&q3));
                } else {
                    *reinterpret_cast<uint4*>(&x_s[r][sc8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int r = tid >> 3;
            const int c8 = tid & 7;
            const int sc8 = c8 ^ (r & 7);
            if (r < m) {
                const uint4 xu = ld_v4_pdl(x + static_cast<size_t>(r) * k + g_k + c8 * 8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
                const half2 q0 = __floats2half2_rn(fminf(fmaxf(f0.x, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f0.y, -65504.0f), 65504.0f));
                const half2 q1 = __floats2half2_rn(fminf(fmaxf(f1.x, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f1.y, -65504.0f), 65504.0f));
                const half2 q2 = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                const half2 q3 = __floats2half2_rn(fminf(fmaxf(f3.x, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f3.y, -65504.0f), 65504.0f));
                *reinterpret_cast<uint4*>(&x_s[r][sc8 * 8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&q0), *reinterpret_cast<const uint32_t*>(&q1),
                    *reinterpret_cast<const uint32_t*>(&q2), *reinterpret_cast<const uint32_t*>(&q3));
            } else {
                *reinterpret_cast<uint4*>(&x_s[r][sc8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint2 w_nxt[2];
        half2 sc_nxt[2], zr_nxt[2];
        if (g_idx + 1 < kg) {
            load_q4(g_idx + 1, w_nxt, sc_nxt, zr_nxt);
        }

        const int sh = t * 8;
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            uint32_t af[4];
            if constexpr (M_CAP == 8) {
                const int c0 = (k16 * 16 + 2 * t) >> 3;
                const int c1 = (k16 * 16 + 2 * t + 8) >> 3;
                af[0] = *reinterpret_cast<const uint32_t*>(&x_s[g][(c0 ^ (g & 7)) * 8 + ((2 * t) & 7)]);
                af[2] = *reinterpret_cast<const uint32_t*>(&x_s[g][(c1 ^ (g & 7)) * 8 + ((2 * t + 8) & 7)]);
            } else {
                const int c_blk = (k16 * 16 + c_ld) >> 3;
                ldmatrix4_g(af, &x_s[ar][(c_blk ^ (ar & 7)) * 8]);
            }
            const int src_lane = qbase + k16;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t p0 = __shfl_sync(0xffffffffu, w_cur[ni].x, src_lane);
                const uint32_t p1 = __shfl_sync(0xffffffffu, w_cur[ni].y, src_lane);
                const uint32_t b0_bits = (0x6400u | ((p0 >> sh) & 0xFu)) | ((0x6400u | ((p0 >> (sh + 4)) & 0xFu)) << 16);
                const uint32_t b1_bits = (0x6400u | ((p1 >> sh) & 0xFu)) | ((0x6400u | ((p1 >> (sh + 4)) & 0xFu)) << 16);
                const half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b0_bits), kBias), sc_cur[ni], zr_cur[ni]);
                const half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&b1_bits), kBias), sc_cur[ni], zr_cur[ni]);
                const uint32_t b[2] = {
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1)
                };
                if constexpr (M_CAP == 8) {
                    mma_f16_m16n8k16_m8_g(acc[ni], af[0], af[2], b);
                } else {
                    mma_f16_m16n8k16_g(acc[ni], af, b);
                }
            }
        }
        if (g_idx + 1 < kg) {
            w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
            sc_cur[0] = sc_nxt[0]; sc_cur[1] = sc_nxt[1];
            zr_cur[0] = zr_nxt[0]; zr_cur[1] = zr_nxt[1];
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = blk * 64 + warp * 16 + ni * 8 + 2 * t;
        if (g < m) {
            *reinterpret_cast<float2*>(&logits_f32_out[static_cast<size_t>(g) * v + col]) =
                make_float2(acc[ni][0], acc[ni][1]);
        }
        if constexpr (M_CAP == 16) {
            if (g + 8 < m) {
                *reinterpret_cast<float2*>(&logits_f32_out[static_cast<size_t>(g + 8) * v + col]) =
                    make_float2(acc[ni][2], acc[ni][3]);
            }
        }
    }
}

// --- 18F. Exact GPU Full-Vocab Log-Softmax + Top-128 KL & Argmax Stats ---
__global__ void __launch_bounds__(256)
k_kl_row_stats(const float* __restrict__ logits_f32,
               const int32_t* __restrict__ ref_top_ix,
               const float* __restrict__ ref_top_lp,
               const float* __restrict__ ref_residual,
               float* __restrict__ out_kl,
               int32_t* __restrict__ out_argmax,
               int m, int v, int k_ref) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* lr = logits_f32 + static_cast<size_t>(row) * v;
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    for (int i = tid; i < v; i += 256) {
        const float val = __ldg(lr + i);
        if (val > bv || (val == bv && i < bi)) { bv = val; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float s_max;
    __shared__ float s_lse;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            s_max = wv;
            out_argmax[row] = wi;
        }
    }
    __syncthreads();

    const float mx = s_max;
    double sum_exp = 0.0;
    for (int i = tid; i < v; i += 256) {
        const double diff = static_cast<double>(__ldg(lr + i)) - static_cast<double>(mx);
        if (diff > -80.0) sum_exp += exp(diff);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
    __shared__ double s_sum[8];
    if (lane == 0) s_sum[warp] = sum_exp;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        s_lse = static_cast<float>(static_cast<double>(mx) + log(tot));
    }
    __syncthreads();

    const float lse = s_lse;
    const int32_t* rix = ref_top_ix + static_cast<size_t>(row) * k_ref;
    const float* rlp = ref_top_lp + static_cast<size_t>(row) * k_ref;
    double kl_part = 0.0;
    float peng_part = 0.0f;
    for (int j = tid; j < k_ref; j += 256) {
        const int32_t idx = rix[j];
        const float lp_ref_f = rlp[j];
        const double lp_ref = static_cast<double>(lp_ref_f);
        const double p_ref = static_cast<double>(__expf(lp_ref_f));
        const float lp_eng_f = (idx >= 0 && idx < v) ? (lr[idx] - lse) : -40.0f;
        kl_part += p_ref * (lp_ref - static_cast<double>(lp_eng_f));
        peng_part += __expf(lp_eng_f);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kl_part += __shfl_xor_sync(0xffffffffu, kl_part, off);
        peng_part += __shfl_xor_sync(0xffffffffu, peng_part, off);
    }
    __shared__ float s_peng[8];
    if (lane == 0) {
        s_sum[warp] = kl_part;
        s_peng[warp] = peng_part;
    }
    __syncthreads();
    if (tid == 0) {
        double kl = 0.0;
        double p_eng_top = 0.0;
        for (int w = 0; w < 8; ++w) {
            kl += s_sum[w];
            p_eng_top += static_cast<double>(s_peng[w]);
        }
        if (ref_residual) {
            const double p_tail_ref = static_cast<double>(ref_residual[row]);
            if (p_tail_ref > 1e-12) {
                double p_tail_eng = 1.0 - p_eng_top;
                if (p_tail_eng < 1e-12) p_tail_eng = 1e-12;
                kl += p_tail_ref * log(p_tail_ref / p_tail_eng);
            }
        }
        out_kl[row] = static_cast<float>(kl > 0.0 ? kl : 0.0);
    }
}

// --- 18G. Deterministic Zero-Atomic Expert-Grouped EXL3-4b (K2=8, mul1) MoE Down ---
// Streams each active expert's down_trellis ONCE for up to 16 tokens on Tensor Core mma_f16_m16n8k16,
// writing each slot rp directly to slot_y_f32[rp, k_out] (ZERO atomics, ZERO memset, 100% deterministic
// and bit-identical to M=1 SCRATCH_RED once reduced in slot order 0..topk-1!).
constexpr int Q4G_MOE_MAX_TILES = 384;
__device__ int32_t g_det_num_tiles;
__device__ int32_t g_det_tile_exp[Q4G_MOE_MAX_TILES];
__device__ int32_t g_det_tile_cnt[Q4G_MOE_MAX_TILES];
__device__ int32_t g_det_tile_slots[Q4G_MOE_MAX_TILES][16];

__device__ __forceinline__ uint32_t ld_u32_nc_g(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void exl3_sh_decode_k2_8_mul1(const uint32_t* tile_smem, int lane,
                                                          uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    // K2 = 8 -> TW = 32 u32/tile, LW = 2 u32/lane, stream_end(j) - stream_end(0) = 4*j
    const int first = 32 * lane + 1012;
    const int word = (first >> 5) & 31;
    const int offset = first & 31;
    const uint32_t w0 = tile_smem[word];
    const uint32_t w1 = tile_smem[(word + 1) & 31];
    const uint32_t hi  = __funnelshift_l(w1, w0, offset);
    const uint32_t mid = w1 << offset;

    uint32_t s[8];
    s[0] = (hi >> 16) & 0xffffu;
    s[1] = (hi >> 12) & 0xffffu;
    s[2] = (hi >> 8)  & 0xffffu;
    s[3] = (hi >> 4)  & 0xffffu;
    s[4] = hi & 0xffffu;
    s[5] = __funnelshift_l(mid, hi, 20) >> 16;
    s[6] = __funnelshift_l(mid, hi, 24) >> 16;
    s[7] = __funnelshift_l(mid, hi, 28) >> 16;

    b0[0] = exl3_mul1_decode2_g(s[0], s[1]);
    b0[1] = exl3_mul1_decode2_g(s[2], s[3]);
    b1[0] = exl3_mul1_decode2_g(s[4], s[5]);
    b1[1] = exl3_mul1_decode2_g(s[6], s[7]);
}

__global__ void __launch_bounds__(256)
k_moe_group_experts_det(const int32_t* __restrict__ expert_ids, int total_slots) {
    __shared__ int32_t exp_cnt[256];
    __shared__ int32_t exp_off[256];
    __shared__ int32_t exp_pos[256];
    __shared__ int32_t tile_off[256];
    __shared__ int32_t s_slots[1024];

    const int tid = static_cast<int>(threadIdx.x);
    exp_cnt[tid] = 0;
    exp_pos[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < 256) atomicAdd(&exp_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int s_run = 0, t_run = 0;
        for (int e = 0; e < 256; ++e) {
            const int c = exp_cnt[e];
            exp_off[e] = s_run;
            tile_off[e] = t_run;
            s_run += c;
            t_run += (c + 15) >> 4;
        }
        g_det_num_tiles = t_run;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < 256) {
            const int pos = exp_off[e] + atomicAdd(&exp_pos[e], 1);
            s_slots[pos] = i;
        }
    }
    __syncthreads();

    const int c = exp_cnt[tid];
    if (c > 0) {
        const int base_s = exp_off[tid];
        const int base_t = tile_off[tid];
        const int nt = (c + 15) >> 4;
        for (int ti = 0; ti < nt; ++ti) {
            const int tidx = base_t + ti;
            if (tidx < Q4G_MOE_MAX_TILES) {
                const int cnt = (c - ti * 16 < 16) ? (c - ti * 16) : 16;
                g_det_tile_exp[tidx] = tid;
                g_det_tile_cnt[tidx] = cnt;
                for (int j = 0; j < cnt; ++j) {
                    g_det_tile_slots[tidx][j] = s_slots[base_s + ti * 16 + j];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 3)
k_moe_exl3_down_grouped_det_k8(const half* __restrict__ xd,
                               const float* __restrict__ expert_wts,
                               const uint32_t* __restrict__ down_t,
                               const half* __restrict__ down_svh,
                               float* __restrict__ slot_y_f32,
                               int k_out, int inter, uint32_t flags) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = 32;
    constexpr int STEP_W = 8 * TW;    // 256
    constexpr int V4_PER_LANE = 2;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[16];
    __shared__ float   s_wts[16];

    const int nb_cnt = k_out >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int tile_id = bid / nb_cnt;
    const int nb      = bid % nb_cnt;
    if (tile_id >= g_det_num_tiles) return;

    const int e   = g_det_tile_exp[tile_id];
    const int cnt = g_det_tile_cnt[tile_id];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (tid < cnt) {
        const int rp = g_det_tile_slots[tile_id][tid];
        s_slots[tid] = rp;
        s_wts[tid]   = __ldg(expert_wts + rp);
    }
    __syncthreads();

    uint32_t* my_w = reinterpret_cast<uint32_t*>(smem_raw) + warp * STEP_W;
    const int64_t stride_k = static_cast<int64_t>(k_out >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * stride_k;
    const uint32_t* t_ptr = down_t + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;
    const int k_tiles = inter >> 4;
    const int kt_per_warp = k_tiles >> 2;
    const int rp0 = s_slots[g < cnt ? g : (cnt - 1)];
    const int rp1 = s_slots[(g + 8) < cnt ? (g + 8) : (cnt - 1)];

    float acc[8][2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    uint4 pref_w[V4_PER_LANE];
    {
        const uint32_t* src = t_ptr + static_cast<size_t>(warp * kt_per_warp) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(ptr, pol)
                                                 : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    for (int p = 0; p < kt_per_warp; ++p) {
        const int kt = warp * kt_per_warp + p;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
        }
        if (p + 1 < kt_per_warp) {
            const uint32_t* nsrc = t_ptr + static_cast<size_t>(kt + 1) * stride_k;
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                pref_w[q] = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(ptr, pol)
                                                     : __ldg(reinterpret_cast<const uint4*>(ptr));
            }
        }
        __syncwarp();

        uint32_t af[4];
        const half* a0 = xd + static_cast<size_t>(rp0) * inter + kt * 16 + 2 * t;
        const half* a1 = xd + static_cast<size_t>(rp1) * inter + kt * 16 + 2 * t;
        af[0] = ld_u32_nc_g(a0);
        af[1] = ld_u32_nc_g(a1);
        af[2] = ld_u32_nc_g(a0 + 8);
        af[3] = ld_u32_nc_g(a1 + 8);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b0[2], b1[2];
            exl3_sh_decode_k2_8_mul1(my_w + i * TW, lane, b0, b1);
            mma_f16_m16n8k16_g(acc[i][0], af, b0);
            mma_f16_m16n8k16_g(acc[i][1], af, b1);
        }
        __syncwarp();
    }
    __syncthreads();

    float* red = reinterpret_cast<float*>(smem_raw);  // 4 warps * 8 rows * 128 floats = 16,384 B
    const int col0 = nb * 128;
    const uint2 svu = *reinterpret_cast<const uint2*>(down_svh + static_cast<size_t>(e) * k_out + col0 + 4 * lane);
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const float sv[4] = {sva.x, sva.y, svb.x, svb.y};

    for (int half_r = 0; half_r < 2; ++half_r) {
        const int r_base = half_r * 8;
        if (r_base >= cnt) break;
        const int r_cnt = (cnt - r_base < 8) ? (cnt - r_base) : 8;

        if (g < r_cnt) {
            float* dst_row = red + (warp * 8 + g) * 128;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_row[i * 16 + 2 * t]         = acc[i][0][half_r * 2 + 0];
                dst_row[i * 16 + 2 * t + 1]     = acc[i][0][half_r * 2 + 1];
                dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][half_r * 2 + 0];
                dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][half_r * 2 + 1];
            }
        }
        __syncthreads();

        for (int rr = warp; rr < r_cnt; rr += 4) {
            const int rp = s_slots[r_base + rr];
            const float wt = s_wts[r_base + rr];
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w_id = 0; w_id < 4; ++w_id) {
                const float4 u = *reinterpret_cast<const float4*>(red + (w_id * 8 + rr) * 128 + 4 * lane);
                v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
            }
            fwht128_g(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j] * wt;

            const size_t y_off = static_cast<size_t>(rp) * k_out + col0 + 4 * lane;
            *reinterpret_cast<float4*>(slot_y_f32 + y_off) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (half_r == 0 && cnt > 8) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
k_shared_expert_accum_slots_f32(__nv_bfloat16* __restrict__ y_out,
                                const float* __restrict__ slot_y_f32,
                                const __nv_bfloat16* __restrict__ sh_out,
                                const __nv_bfloat16* __restrict__ sh_gate_raw,
                                int m, int d, int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float gate = sh_gate_raw ? sigmoid_f32(__bfloat162float(sh_gate_raw[row])) : 0.0f;
    const __nv_bfloat16* sr = sh_out ? (sh_out + static_cast<size_t>(row) * d) : nullptr;
    __nv_bfloat16* yr = y_out + static_cast<size_t>(row) * d;
    const size_t base_slot = static_cast<size_t>(row) * topk;
    for (int c = tid * 2; c < d; c += 512) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int sl = 0; sl < topk; ++sl) {
            const float2 s2 = *reinterpret_cast<const float2*>(slot_y_f32 + (base_slot + sl) * d + c);
            a0 += s2.x;
            a1 += s2.y;
        }
        if (sr) {
            const float2 sh2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + c));
            a0 = __fmaf_rn(gate, sh2.x, a0);
            a1 = __fmaf_rn(gate, sh2.y, a1);
        }
        *reinterpret_cast<__nv_bfloat162*>(yr + c) = __floats2bfloat162_rn(a0, a1);
    }
}

__global__ void __launch_bounds__(256)
k_moe_prefill_hist(const int32_t* __restrict__ expert_ids,
                   int32_t* __restrict__ counts,
                   int total_slots, int num_experts) {
    __shared__ int32_t s_cnt[256];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 256) s_cnt[tid] = 0;
    __syncthreads();
    const int idx0 = static_cast<int>(blockIdx.x) * 256 + tid;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int i = idx0; i < total_slots; i += stride) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < num_experts && s_cnt[tid] > 0) {
        atomicAdd(&counts[tid], s_cnt[tid]);
    }
}

__global__ void __launch_bounds__(256)
k_moe_prefill_permute(const __nv_bfloat16* __restrict__ x_in,
                      const int32_t* __restrict__ expert_ids,
                      const int32_t* __restrict__ offsets,
                      int32_t* __restrict__ cursors,
                      __nv_bfloat16* __restrict__ x_perm,
                      int32_t* __restrict__ inv_perm,
                      int m, int k, int topk, int num_experts) {
    const int rp = static_cast<int>(blockIdx.x);
    const int total = m * topk;
    if (rp >= total) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_pos;
    if (tid == 0) {
        const int e = expert_ids[rp];
        int32_t pos = 0;
        if (e >= 0 && e < num_experts) {
            pos = offsets[e] + atomicAdd(&cursors[e], 1);
        }
        inv_perm[rp] = pos;
        s_pos = pos;
    }
    __syncthreads();
    const int pos = s_pos;
    const int row = rp / topk;
    const uint4* src = reinterpret_cast<const uint4*>(x_in + static_cast<size_t>(row) * k);
    uint4* dst = reinterpret_cast<uint4*>(x_perm + static_cast<size_t>(pos) * k);
    const int vec_k = k >> 3;
    for (int j = tid; j < vec_k; j += 256) {
        dst[j] = __ldg(src + j);
    }
}

__global__ void __launch_bounds__(256)
k_moe_prefill_unpermute_accum(const __nv_bfloat16* __restrict__ y_perm,
                              const int32_t* __restrict__ inv_perm,
                              const float* __restrict__ expert_wts,
                              const __nv_bfloat16* __restrict__ sh_out,
                              const __nv_bfloat16* __restrict__ sh_gate_raw,
                              __nv_bfloat16* __restrict__ y_out,
                              int m, int d, int topk) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float gate = sh_gate_raw ? sigmoid_f32(__bfloat162float(sh_gate_raw[row])) : 0.0f;
    const __nv_bfloat16* sr = sh_out ? (sh_out + static_cast<size_t>(row) * d) : nullptr;
    __nv_bfloat16* yr = y_out + static_cast<size_t>(row) * d;

    int32_t pos[8];
    float wt[8];
    const int lim = (topk < 8) ? topk : 8;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < lim) {
            pos[s] = inv_perm[row * topk + s];
            wt[s]  = expert_wts[row * topk + s];
        } else {
            pos[s] = 0;
            wt[s]  = 0.0f;
        }
    }

    for (int c = tid * 4; c < d; c += 256 * 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < lim) {
                const uint2 yu = __ldg(reinterpret_cast<const uint2*>(y_perm + static_cast<size_t>(pos[s]) * d + c));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yu.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yu.y));
                const float w = wt[s];
                a0 = __fmaf_rn(w, f0.x, a0);
                a1 = __fmaf_rn(w, f0.y, a1);
                a2 = __fmaf_rn(w, f1.x, a2);
                a3 = __fmaf_rn(w, f1.y, a3);
            }
        }
        if (sr) {
            const uint2 su = __ldg(reinterpret_cast<const uint2*>(sr + c));
            const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.x));
            const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.y));
            a0 = __fmaf_rn(gate, s0.x, a0);
            a1 = __fmaf_rn(gate, s0.y, a1);
            a2 = __fmaf_rn(gate, s1.x, a2);
            a3 = __fmaf_rn(gate, s1.y, a3);
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(yr + c) = ou;
    }
}

__global__ void __launch_bounds__(128, 3)
k_head_shadow_tc_64x64_f32_logits(const __nv_bfloat16* __restrict__ x,
                                  const uint32_t* __restrict__ q4_w,
                                  const half* __restrict__ q4_sc,
                                  const half* __restrict__ q4_zr,
                                  float* __restrict__ logits_f32_out,
                                  int m, int v, int k, uint32_t flags);

__global__ void __launch_bounds__(256, 3)
k_head_shadow_tc_128x64_f32_logits(const __nv_bfloat16* __restrict__ x,
                                   const uint32_t* __restrict__ q4_w,
                                   const half* __restrict__ q4_sc,
                                   const half* __restrict__ q4_zr,
                                   float* __restrict__ logits_f32_out,
                                   int m, int v, int k, uint32_t flags);

}  // namespace q4g

extern "C" {

int32_t q4g_hc_down_act(const void* h_in, const void* hc_norm_f32,
                        const void* w_down_fp8, const void* w_down_sc,
                        void* act_out, void* inj_out, void* rinv_scratch,
                        int32_t m, int32_t k, int32_t low, int32_t n_down,
                        float eps, uint32_t flags, void* stream) {
    if (!h_in || !hc_norm_f32 || !w_down_fp8 || !w_down_sc || !act_out || !rinv_scratch) return -2;
    if (m <= 0 || k <= 0 || (k & 255) || n_down <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int d_stream = k >> 2;
    k_hc_stream_rinv<<<dim3(static_cast<unsigned>(m)), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_in), static_cast<float*>(rinv_scratch), m, d_stream, eps);
    if (m == 1) {
        k_hc_down_act_unified<1><<<dim3(static_cast<unsigned>(n_down), 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in), static_cast<const float*>(rinv_scratch),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8), static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out), static_cast<__nv_bfloat16*>(inj_out),
            m, k, low, n_down, flags);
    } else if (m <= 8) {
        dim3 grid(static_cast<unsigned>((n_down + 1) / 2), 1u);
        k_hc_down_act_unified_2col<8><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in), static_cast<const float*>(rinv_scratch),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8), static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out), static_cast<__nv_bfloat16*>(inj_out),
            m, k, low, n_down, flags);
    } else {
        dim3 grid(static_cast<unsigned>(n_down), static_cast<unsigned>((m + 15) / 16));
        k_hc_down_act_unified<16><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_in), static_cast<const float*>(rinv_scratch),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8), static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out), static_cast<__nv_bfloat16*>(inj_out),
            m, k, low, n_down, flags);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_inject_down_act(void* h_inout, const void* y_prev, const void* inj_prev,
                               const void* hc_norm_f32, const void* w_down_fp8, const void* w_down_sc,
                               void* act_out, void* inj_out, void* rinv_scratch,
                               int32_t m, int32_t k, int32_t low, int32_t n_down,
                               float eps, uint32_t flags, void* stream) {
    if (!h_inout || !y_prev || !inj_prev || !hc_norm_f32 || !w_down_fp8 || !w_down_sc || !act_out || !rinv_scratch) return -2;
    if (m <= 0 || k <= 0 || (k & 255) || n_down <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int d_stream = k >> 2;
    k_hc_inject_and_rinv<<<dim3(static_cast<unsigned>(m)), dim3(128), 0, st>>>(
        static_cast<__nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(y_prev),
        static_cast<const __nv_bfloat16*>(inj_prev),
        static_cast<float*>(rinv_scratch), m, d_stream, eps);
    if (m == 1) {
        k_hc_down_act_unified<1><<<dim3(static_cast<unsigned>(n_down), 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_inout), static_cast<const float*>(rinv_scratch),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8), static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out), static_cast<__nv_bfloat16*>(inj_out),
            m, k, low, n_down, flags);
    } else if (m <= 8) {
        dim3 grid(static_cast<unsigned>((n_down + 1) / 2), 1u);
        k_hc_down_act_unified_2col<8><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_inout), static_cast<const float*>(rinv_scratch),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8), static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out), static_cast<__nv_bfloat16*>(inj_out),
            m, k, low, n_down, flags);
    } else {
        dim3 grid(static_cast<unsigned>(n_down), static_cast<unsigned>((m + 15) / 16));
        k_hc_down_act_unified<16><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(h_inout), static_cast<const float*>(rinv_scratch),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8), static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out), static_cast<__nv_bfloat16*>(inj_out),
            m, k, low, n_down, flags);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_moe_route_topk(const void* x, const void* w, void* logits,
                           void* out_ids, void* out_wts,
                           int32_t m, int32_t k, int32_t E, int32_t topk, int32_t norm_topk,
                           uint32_t flags, void* stream) {
    if (!x || !w || !logits || !out_ids || !out_wts || m <= 0 || k <= 0 || E <= 0 || E > 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (m == 1) {
        k_moe_route_gemm_unified<1><<<dim3(static_cast<unsigned>((E + 3) / 4), 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const half*>(w),
            static_cast<float*>(logits), m, k, E, flags);
    } else if (m <= 8) {
        k_moe_route_gemm_unified<8><<<dim3(static_cast<unsigned>((E + 3) / 4), 1), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const half*>(w),
            static_cast<float*>(logits), m, k, E, flags);
    } else {
        dim3 grid(static_cast<unsigned>((E + 3) / 4), static_cast<unsigned>((m + 15) / 16));
        k_moe_route_gemm_unified<16><<<grid, dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const half*>(w),
            static_cast<float*>(logits), m, k, E, flags);
    }
    k_moe_softmax_topk_rows<<<dim3(static_cast<unsigned>(m)), dim3(32), 0, st>>>(
        static_cast<const float*>(logits), static_cast<int32_t*>(out_ids),
        static_cast<float*>(out_wts), m, E, topk, norm_topk);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_shared_expert_accum_f32(void* y_out_bf16, const void* moe_f32,
                                    const void* sh_out_bf16, const void* sh_gate_raw_bf16,
                                    int32_t m, int32_t d, void* stream) {
    if (!y_out_bf16 || !moe_f32 || m <= 0 || d <= 0) return -2;
    k_shared_expert_accum_f32<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(y_out_bf16), static_cast<const float*>(moe_f32),
        static_cast<const __nv_bfloat16*>(sh_out_bf16), static_cast<const __nv_bfloat16*>(sh_gate_raw_bf16),
        m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_shared_expert_accum_gated_f32(void* y_out_bf16, const void* moe_f32,
                                          const void* sh_out_bf16, const void* x_bf16,
                                          const void* sh_gate_w_f16,
                                          int32_t m, int32_t d, void* stream) {
    if (!y_out_bf16 || !moe_f32 || !sh_out_bf16 || !x_bf16 || !sh_gate_w_f16 || m <= 0 || d <= 0 || (d & 31))
        return -2;
    k_shared_expert_accum_gated_f32<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(y_out_bf16), static_cast<const float*>(moe_f32),
        static_cast<const __nv_bfloat16*>(sh_out_bf16), static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const half*>(sh_gate_w_f16), m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_head_screen_and_rescore(const void* x_bf16,
                                    const void* q4_w, const void* q4_sc, const void* q4_zr,
                                    const void* block_err,
                                    const void* trellis, const void* suh, const void* svh,
                                    void* scratch, void* out_tokens_i32, void* out_scores_f32,
                                    int32_t m, int32_t v, int32_t k, uint32_t flags, void* stream) {
    if (!x_bf16 || !q4_w || !q4_sc || !q4_zr || !block_err || !trellis || !suh || !svh || !scratch || !out_tokens_i32)
        return -2;
    if (m <= 0 || m > 16 || v <= 0 || (v & 127) || k <= 0 || (k & 127)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int nb = v >> 6;

    uint8_t* ptr = static_cast<uint8_t*>(scratch);
    const size_t bmax_sz = (static_cast<size_t>(m) * nb * 4 + 255u) & ~255ull;
    const size_t uni_sz  = (static_cast<size_t>(nb) * 4 + 255u) & ~255ull;
    const size_t cnt_sz  = 256u;

    float* bmax         = reinterpret_cast<float*>(ptr); ptr += bmax_sz;
    uint32_t* blk_mask  = reinterpret_cast<uint32_t*>(ptr); ptr += uni_sz;
    uint32_t* uni_blk   = reinterpret_cast<uint32_t*>(ptr); ptr += uni_sz;
    uint32_t* uni_msk   = reinterpret_cast<uint32_t*>(ptr); ptr += uni_sz;
    uint32_t* uni_cnt   = reinterpret_cast<uint32_t*>(ptr); ptr += cnt_sz;
    uint64_t* p_best    = reinterpret_cast<uint64_t*>(ptr);

    (void)block_err;
    k_head_init_buffers<<<dim3(static_cast<unsigned>((nb + 255) / 256)), dim3(256), 0, st>>>(blk_mask, p_best, m, nb);
    if (m == 1) {
        k_head_screen_4bit_safe<1, false><<<dim3(static_cast<unsigned>(nb)), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
            static_cast<const half*>(q4_zr),
            bmax, nullptr, m, v, k, flags);
    } else if (m <= 8) {
        k_head_screen_4bit_safe<8, false><<<dim3(static_cast<unsigned>(nb)), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
            static_cast<const half*>(q4_zr),
            bmax, nullptr, m, v, k, flags);
    } else {
        k_head_screen_4bit_safe<16, false><<<dim3(static_cast<unsigned>(nb)), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
            static_cast<const half*>(q4_zr),
            bmax, nullptr, m, v, k, flags);
    }
    // Select exact Top-32 blocks (= 2,048 highest-scoring vocab tokens) per row -> ~0.04 ms rescore!
    k_head_select_top32<<<dim3(static_cast<unsigned>(m)), dim3(1024), 0, st>>>(bmax, blk_mask, m, nb, 32);
    k_head_compact_masks<<<dim3(1), dim3(1024), 0, st>>>(blk_mask, uni_blk, uni_msk, uni_cnt, nb);
    k_head_rescore_exl3_atomic<<<dim3(48), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint32_t*>(trellis), static_cast<const half*>(suh), static_cast<const half*>(svh),
        uni_blk, uni_msk, uni_cnt, p_best, m, v, k);
    k_head_unpack_best<<<dim3(1), dim3(32), 0, st>>>(
        p_best, static_cast<int32_t*>(out_tokens_i32), static_cast<float*>(out_scores_f32), m);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_head_shadow_f32_logits(const void* x_bf16,
                                   const void* q4_w, const void* q4_sc, const void* q4_zr,
                                   void* logits_f32_out,
                                   int32_t m, int32_t v, int32_t k, uint32_t flags, void* stream) {
    if (!x_bf16 || !q4_w || !q4_sc || !q4_zr || !logits_f32_out || m <= 0 || m > 256 || v <= 0 || (v & 63)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int nb = v >> 6;
    if (m <= 16 && (k & 63) == 0) {
        if (m <= 8) {
            return q4g_launch_pdl(
                k_head_shadow_tc_16x64_f32_logits<8>, dim3(static_cast<unsigned>(nb)), dim3(128), 0, st, flags,
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
                static_cast<const half*>(q4_zr), static_cast<float*>(logits_f32_out),
                m, v, k, flags);
        }
        return q4g_launch_pdl(
            k_head_shadow_tc_16x64_f32_logits<16>, dim3(static_cast<unsigned>(nb)), dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
            static_cast<const half*>(q4_zr), static_cast<float*>(logits_f32_out),
            m, v, k, flags);
    }
    if (m > 16 && (k & 63) == 0) {
        if (m > 64 && m <= 128) {
            k_head_shadow_tc_128x64_f32_logits<<<dim3(static_cast<unsigned>(nb), 1u), dim3(256), 0, st>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
                static_cast<const half*>(q4_zr), static_cast<float*>(logits_f32_out),
                m, v, k, flags);
            return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
        }
        k_head_shadow_tc_64x64_f32_logits<<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>((m + 63) / 64)), dim3(128), 0, st>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
            static_cast<const half*>(q4_zr), static_cast<float*>(logits_f32_out),
            m, v, k, flags);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rm = (m - r0 < 16) ? (m - r0) : 16;
        const __nv_bfloat16* x_sl = static_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(r0) * k;
        float* l_sl = static_cast<float*>(logits_f32_out) + static_cast<size_t>(r0) * v;
        if (rm <= 8) {
            k_head_screen_4bit_safe<8, true><<<dim3(static_cast<unsigned>(nb)), dim3(128), 0, st>>>(
                x_sl,
                static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
                static_cast<const half*>(q4_zr), nullptr,
                l_sl, rm, v, k, flags);
        } else {
            k_head_screen_4bit_safe<16, true><<<dim3(static_cast<unsigned>(nb)), dim3(128), 0, st>>>(
                x_sl,
                static_cast<const uint32_t*>(q4_w), static_cast<const half*>(q4_sc),
                static_cast<const half*>(q4_zr), nullptr,
                l_sl, rm, v, k, flags);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_mxfp8_gemm_small_m(const void* x_bf16, const void* w_fp8, const void* w_sc,
                               void* y_bf16, int32_t m, int32_t n, int32_t k,
                               uint32_t flags, void* stream) {
    if (!x_bf16 || !w_fp8 || !w_sc || !y_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 63)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (m <= 8) {
        if (n <= 256 && k >= 1024) {
            dim3 grid(static_cast<unsigned>((n + 7) / 8), 1u);
            return q4g_launch_pdl(
                k_mxfp8_gemm_small_m_tc<8, 8, 8>, grid, dim3(256), 0, st, flags,
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const uint8_t*>(w_fp8), static_cast<const uint8_t*>(w_sc),
                static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
        }
        if (n < 2048) {
            dim3 grid(static_cast<unsigned>((n + 7) / 8), 1u);
            return q4g_launch_pdl(
                k_mxfp8_gemm_small_m_tc<8, 8, 4>, grid, dim3(128), 0, st, flags,
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const uint8_t*>(w_fp8), static_cast<const uint8_t*>(w_sc),
                static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
        }
        dim3 grid(static_cast<unsigned>((n + 15) / 16), 1u);
        return q4g_launch_pdl(
            k_mxfp8_gemm_small_m_tc<16, 8, 4>, grid, dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint8_t*>(w_fp8), static_cast<const uint8_t*>(w_sc),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
    }
    if (n <= 256 && k >= 1024) {
        dim3 grid(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>((m + 15) / 16));
        return q4g_launch_pdl(
            k_mxfp8_gemm_small_m_tc<8, 16, 8>, grid, dim3(256), 0, st, flags,
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint8_t*>(w_fp8), static_cast<const uint8_t*>(w_sc),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
    }
    if (n <= 512) {
        dim3 grid(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>((m + 15) / 16));
        return q4g_launch_pdl(
            k_mxfp8_gemm_small_m_tc<8, 16, 4>, grid, dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint8_t*>(w_fp8), static_cast<const uint8_t*>(w_sc),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
    }
    dim3 grid(static_cast<unsigned>((n + 15) / 16), static_cast<unsigned>((m + 15) / 16));
    return q4g_launch_pdl(
        k_mxfp8_gemm_small_m_tc<16, 16, 4>, grid, dim3(128), 0, st, flags,
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint8_t*>(w_fp8), static_cast<const uint8_t*>(w_sc),
        static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
}

int32_t q4g_mxfp8_gate_up_swiglu_small_m(const void* x_bf16,
                                         const void* wg_fp8, const void* wg_sc,
                                         const void* wu_fp8, const void* wu_sc,
                                         void* y_bf16, int32_t m, int32_t n, int32_t k,
                                         uint32_t flags, void* stream) {
    if (!x_bf16 || !wg_fp8 || !wg_sc || !wu_fp8 || !wu_sc || !y_bf16 || m <= 0 || n <= 0 || k <= 0 || (k & 63)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (m <= 8) {
        if (n >= 1024) {
            dim3 grid(static_cast<unsigned>((n + 15) / 16), 1u);
            return q4g_launch_pdl(
                k_mxfp8_gate_up_swiglu_small_m_tc<16, 8>, grid, dim3(128), 0, st, flags,
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const uint8_t*>(wg_fp8), static_cast<const uint8_t*>(wg_sc),
                static_cast<const uint8_t*>(wu_fp8), static_cast<const uint8_t*>(wu_sc),
                static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
        }
        dim3 grid(static_cast<unsigned>((n + 7) / 8), 1u);
        return q4g_launch_pdl(
            k_mxfp8_gate_up_swiglu_small_m_tc<8, 8>, grid, dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const uint8_t*>(wg_fp8), static_cast<const uint8_t*>(wg_sc),
            static_cast<const uint8_t*>(wu_fp8), static_cast<const uint8_t*>(wu_sc),
            static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
    }
    dim3 grid(static_cast<unsigned>((n + 7) / 8), static_cast<unsigned>((m + 15) / 16));
    return q4g_launch_pdl(
        k_mxfp8_gate_up_swiglu_small_m_tc<8, 16>, grid, dim3(128), 0, st, flags,
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint8_t*>(wg_fp8), static_cast<const uint8_t*>(wg_sc),
        static_cast<const uint8_t*>(wu_fp8), static_cast<const uint8_t*>(wu_sc),
        static_cast<__nv_bfloat16*>(y_bf16), m, n, k, flags);
}

int32_t q4g_kl_row_stats(const void* logits_f32, const void* ref_top_ix,
                         const void* ref_top_lp, const void* ref_residual,
                         void* out_kl, void* out_argmax,
                         int32_t m, int32_t v, int32_t k_ref, void* stream) {
    if (!logits_f32 || !ref_top_ix || !ref_top_lp || !out_kl || !out_argmax || m <= 0 || v <= 0 || k_ref <= 0)
        return -2;
    k_kl_row_stats<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(logits_f32),
        static_cast<const int32_t*>(ref_top_ix),
        static_cast<const float*>(ref_top_lp),
        static_cast<const float*>(ref_residual),
        static_cast<float*>(out_kl),
        static_cast<int32_t*>(out_argmax),
        m, v, k_ref);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_moe_exl3_down_grouped_det(const void* xd, const void* expert_ids, const void* expert_wts,
                                      const void* down_t, const void* down_svh, void* slot_y_f32,
                                      int32_t m, int32_t k_out, int32_t inter, int32_t topk,
                                      uint32_t flags, void* stream) {
    if (!xd || !expert_ids || !expert_wts || !down_t || !down_svh || !slot_y_f32) return -2;
    const int total_slots = m * topk;
    if (m <= 0 || total_slots <= 0 || total_slots > 1024 || (k_out & 127) || (inter & 127)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_moe_group_experts_det<<<dim3(1), dim3(256), 0, st>>>(
        static_cast<const int32_t*>(expert_ids), total_slots);
    const int nb_cnt = k_out >> 7;
    const int max_tiles = (total_slots < Q4G_MOE_MAX_TILES) ? total_slots : Q4G_MOE_MAX_TILES;
    constexpr size_t smem = 16384;
    k_moe_exl3_down_grouped_det_k8<<<dim3(static_cast<unsigned>(max_tiles * nb_cnt)), dim3(128), smem, st>>>(
        static_cast<const half*>(xd), static_cast<const float*>(expert_wts),
        static_cast<const uint32_t*>(down_t), static_cast<const half*>(down_svh),
        static_cast<float*>(slot_y_f32), k_out, inter, flags);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_shared_expert_accum_slots_f32(void* y_out_bf16, const void* slot_y_f32,
                                          const void* sh_out_bf16, const void* sh_gate_raw_bf16,
                                          int32_t m, int32_t d, int32_t topk, void* stream) {
    if (!y_out_bf16 || !slot_y_f32 || m <= 0 || d <= 0 || topk <= 0) return -2;
    k_shared_expert_accum_slots_f32<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(y_out_bf16), static_cast<const float*>(slot_y_f32),
        static_cast<const __nv_bfloat16*>(sh_out_bf16), static_cast<const __nv_bfloat16*>(sh_gate_raw_bf16),
        m, d, topk);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_moe_prefill_hist(const void* expert_ids, void* counts_256,
                             int32_t total_slots, int32_t num_experts, void* stream) {
    if (!expert_ids || !counts_256 || total_slots <= 0 || num_experts <= 0 || num_experts > 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(counts_256, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), st);
    int blocks = (total_slots + 255) / 256;
    if (blocks > 96) blocks = 96;
    k_moe_prefill_hist<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0, st>>>(
        static_cast<const int32_t*>(expert_ids), static_cast<int32_t*>(counts_256),
        total_slots, num_experts);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_moe_prefill_permute(const void* x_bf16, const void* expert_ids,
                                const void* offsets_256, void* cursors_256,
                                void* x_perm_bf16, void* inv_perm_i32,
                                int32_t m, int32_t k, int32_t topk, int32_t num_experts, void* stream) {
    if (!x_bf16 || !expert_ids || !offsets_256 || !cursors_256 || !x_perm_bf16 || !inv_perm_i32) return -2;
    if (m <= 0 || k <= 0 || (k & 7) || topk <= 0 || num_experts <= 0 || num_experts > 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(cursors_256, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), st);
    k_moe_prefill_permute<<<dim3(static_cast<unsigned>(m * topk)), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const int32_t*>(expert_ids),
        static_cast<const int32_t*>(offsets_256), static_cast<int32_t*>(cursors_256),
        static_cast<__nv_bfloat16*>(x_perm_bf16), static_cast<int32_t*>(inv_perm_i32),
        m, k, topk, num_experts);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_moe_prefill_unpermute_accum(const void* y_perm_bf16, const void* inv_perm_i32,
                                        const void* expert_wts_f32,
                                        const void* sh_out_bf16, const void* sh_gate_raw_bf16,
                                        void* y_out_bf16,
                                        int32_t m, int32_t d, int32_t topk, void* stream) {
    if (!y_perm_bf16 || !inv_perm_i32 || !expert_wts_f32 || !y_out_bf16) return -2;
    if (m <= 0 || d <= 0 || (d & 3) || topk <= 0 || topk > 8) return -2;
    k_moe_prefill_unpermute_accum<<<dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(y_perm_bf16), static_cast<const int32_t*>(inv_perm_i32),
        static_cast<const float*>(expert_wts_f32),
        static_cast<const __nv_bfloat16*>(sh_out_bf16), static_cast<const __nv_bfloat16*>(sh_gate_raw_bf16),
        static_cast<__nv_bfloat16*>(y_out_bf16), m, d, topk);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"


// ============================================================================
// 19. Sprint 2: Graph-Capturable DFlash2 Kernels (device meta_dev = [start_pos,
//     ring_begin, ring_end, anchor_token]) + Bit-Exact Batched Multi-Slot
//     PLE, GDN, and Full-Attention Kernels (0 B spills on sm_121a).
// ============================================================================

namespace q4g {

__global__ void __launch_bounds__(128)
k_dflash2_qk_norm_rope_dev(const __nv_bfloat16* __restrict__ norm_w,
                           __nv_bfloat16* __restrict__ x_inout,
                           const int32_t* __restrict__ meta_dev,
                           int m, int n_heads, int hd,
                           float rope_theta, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= n_heads || row >= m || tid >= hd) return;

    const int start_pos = meta_dev[0];
    const size_t base = (static_cast<size_t>(row) * n_heads + h) * hd;
    const float v = __bfloat162float(x_inout[base + tid]);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[4];
    __shared__ float ns[128];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? ws[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(hd) + eps);
    }
    __syncthreads();

    ns[tid] = v * ws[0] * __bfloat162float(norm_w[tid]);
    __syncthreads();

    const int half = hd >> 1;
    const int pair_d = (tid < half) ? tid : (tid - half);
    const float pos = static_cast<float>(start_pos + row);
    const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) / static_cast<float>(hd));
    float s_ang, c_ang;
    __sincosf(pos * freq, &s_ang, &c_ang);
    const float x0 = ns[pair_d];
    const float x1 = ns[pair_d + half];
    const float out_v = (tid < half) ? (x0 * c_ang - x1 * s_ang) : (x0 * s_ang + x1 * c_ang);
    x_inout[base + tid] = __float2bfloat16_rn(out_v);
}

__global__ void __launch_bounds__(256, 4)
k_dflash2_block_attn_dev_gqa8(const __nv_bfloat16* __restrict__ q,
                              const __nv_bfloat16* __restrict__ kb,
                              const __nv_bfloat16* __restrict__ vb,
                              const __nv_bfloat16* __restrict__ ring_k,
                              const __nv_bfloat16* __restrict__ ring_v,
                              const int32_t* __restrict__ meta_dev,
                              __nv_bfloat16* __restrict__ out,
                              int block_rows, int nq, int nkv, int hd,
                              int ring_rows, int window, float scale) {
    const int hkv = static_cast<int>(blockIdx.x);
    const int local = static_cast<int>(blockIdx.y);
    if (hkv >= nkv || local >= block_rows) return;
    pdl_launch();

    const int ring_begin = meta_dev[1];
    const int ring_end   = meta_dev[2];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 -> 8 Q heads per KV head!
    const int lane = tid & 31;
    const int hq   = hkv * 8 + warp;
    const int d0   = lane * 4;

    int first = ring_end + local + 1 - window;
    if (first < ring_begin) first = ring_begin;
    if (first > ring_end) first = ring_end;
    const int ring_keys  = ring_end - first;
    const int total_keys = ring_keys + local + 1;
    pdl_wait();

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[4];
    {
        const size_t qoff = (static_cast<size_t>(local) * nq + hq) * hd + d0;
        const uint2 qu = ld_v2_pdl(q + qoff);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
        qv[0] = a.x * scale * LOG2E; qv[1] = a.y * scale * LOG2E;
        qv[2] = b.x * scale * LOG2E; qv[3] = b.y * scale * LOG2E;
    }

    __shared__ __align__(16) __nv_bfloat16 ks[8][128];
    __shared__ __align__(16) __nv_bfloat16 vs[8][128];

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float row_m = -1e30f;
    float row_l = 0.0f;
    const size_t kv_w = static_cast<size_t>(nkv) * hd;

    for (int k0 = 0; k0 < total_keys; k0 += 8) {
        const int ki = k0 + warp;
        if (ki < total_keys) {
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (ki < ring_keys) {
                const int rslot = (first + ki) % ring_rows;
                const size_t off = static_cast<size_t>(rslot) * kv_w + static_cast<size_t>(hkv) * hd + d0;
                kp = ring_k + off;
                vp = ring_v + off;
            } else {
                const int br = ki - ring_keys;
                const size_t off = static_cast<size_t>(br) * kv_w + static_cast<size_t>(hkv) * hd + d0;
                kp = kb + off;
                vp = vb + off;
            }
            *reinterpret_cast<uint2*>(&ks[warp][d0]) = __ldg(reinterpret_cast<const uint2*>(kp));
            *reinterpret_cast<uint2*>(&vs[warp][d0]) = __ldg(reinterpret_cast<const uint2*>(vp));
        }
        __syncthreads();

        const int klim = (total_keys - k0 < 8) ? (total_keys - k0) : 8;
        for (int j = 0; j < klim; ++j) {
            const uint2 ku = *reinterpret_cast<const uint2*>(&ks[j][d0]);
            const float2 ka  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
            const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
            float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

            const float new_m = fmaxf(row_m, dot);
            const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
            const float p = ex2_approx_f32(dot - new_m);
            row_l = row_l * alpha + p;
            row_m = new_m;

            const uint2 vu = *reinterpret_cast<const uint2*>(&vs[j][d0]);
            const float2 va  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
            const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
            acc[0] = __fmaf_rn(p, va.x,  acc[0] * alpha);
            acc[1] = __fmaf_rn(p, va.y,  acc[1] * alpha);
            acc[2] = __fmaf_rn(p, vb2.x, acc[2] * alpha);
            acc[3] = __fmaf_rn(p, vb2.y, acc[3] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    const size_t yoff = (static_cast<size_t>(local) * nq + hq) * hd + d0;
    *reinterpret_cast<__nv_bfloat162*>(out + yoff)     = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
    *reinterpret_cast<__nv_bfloat162*>(out + yoff + 2) = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
}

__global__ void __launch_bounds__(256)
k_dflash2_block_attn_dev(const __nv_bfloat16* __restrict__ q,
                         const __nv_bfloat16* __restrict__ kb,
                         const __nv_bfloat16* __restrict__ vb,
                         const __nv_bfloat16* __restrict__ ring_k,
                         const __nv_bfloat16* __restrict__ ring_v,
                         const int32_t* __restrict__ meta_dev,
                         __nv_bfloat16* __restrict__ out,
                         int block_rows, int nq, int nkv, int hd,
                         int ring_rows, int window, float scale) {
    const int hq = static_cast<int>(blockIdx.x);
    const int local = static_cast<int>(blockIdx.y);
    if (hq >= nq || local >= block_rows) return;

    const int ring_begin = meta_dev[1];
    const int ring_end   = meta_dev[2];
    const int hkv = hq / (nq / nkv);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    int first = ring_end + local + 1 - window;
    if (first < ring_begin) first = ring_begin;
    if (first > ring_end) first = ring_end;
    const int ring_keys = ring_end - first;
    const int total_keys = ring_keys + local + 1;

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[4];
    {
        const size_t qoff = (static_cast<size_t>(local) * nq + hq) * hd + d0;
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff + 2));
        qv[0] = a.x * scale * LOG2E; qv[1] = a.y * scale * LOG2E;
        qv[2] = b.x * scale * LOG2E; qv[3] = b.y * scale * LOG2E;
    }

    float acc[4] = {0, 0, 0, 0};
    float row_m = -1e30f;
    float row_l = 0.0f;
    const size_t kv_w = static_cast<size_t>(nkv) * hd;

    for (int ki = warp; ki < total_keys; ki += 8) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (ki < ring_keys) {
            const int rslot = (first + ki) % ring_rows;
            const size_t off = static_cast<size_t>(rslot) * kv_w + static_cast<size_t>(hkv) * hd + d0;
            kp = ring_k + off;
            vp = ring_v + off;
        } else {
            const int br = ki - ring_keys;
            const size_t off = static_cast<size_t>(br) * kv_w + static_cast<size_t>(hkv) * hd + d0;
            kp = kb + off;
            vp = vb + off;
        }
        const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
        const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
        float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

        const float new_m = fmaxf(row_m, dot);
        const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
        const float p = ex2_approx_f32(dot - new_m);
        row_l = row_l * alpha + p;
        row_m = new_m;

        const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
        const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));
        acc[0] = __fmaf_rn(p, va.x, acc[0] * alpha);
        acc[1] = __fmaf_rn(p, va.y, acc[1] * alpha);
        acc[2] = __fmaf_rn(p, vb2.x, acc[2] * alpha);
        acc[3] = __fmaf_rn(p, vb2.y, acc[3] * alpha);
    }

    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) { sm_m[warp] = row_m; sm_l[warp] = row_l; }
    for (int j = 0; j < 4; ++j) sm_o[warp][d0 + j] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gm = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm_m[w]);
        if (lane < 8) {
            sm_m[lane] = (sm_l[lane] > 0.0f) ? ex2_approx_f32(sm_m[lane] - gm) : 0.0f;
        }
        __syncwarp();
        float gl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gl += sm_l[w] * sm_m[w];
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s = __fmaf_rn(sm_o[w][d0 + j], sm_m[w], s);
            out4[j] = s * inv_l;
        }
        const size_t yoff = (static_cast<size_t>(local) * nq + hq) * hd + d0;
        *reinterpret_cast<__nv_bfloat162*>(out + yoff)     = __floats2bfloat162_rn(out4[0], out4[1]);
        *reinterpret_cast<__nv_bfloat162*>(out + yoff + 2) = __floats2bfloat162_rn(out4[2], out4[3]);
    }
}

__global__ void __launch_bounds__(256)
k_dflash2_selector_walk_dev(const float* __restrict__ unary,
                            const int32_t* __restrict__ cands,
                            const int32_t* __restrict__ ids_map,
                            const __nv_bfloat16* __restrict__ gate,
                            const __nv_bfloat16* __restrict__ pred_cb,
                            const __nv_bfloat16* __restrict__ succ_cb,
                            const int32_t* __restrict__ meta_dev,
                            int32_t* __restrict__ out_tokens,
                            float* __restrict__ out_scores,
                            int rows, int full_vocab, int rank) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base = lane * 8;

    __shared__ float s_scores[16];
    __shared__ float s_unary[16];
    __shared__ float s_edge[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    const int32_t anchor_token = meta_dev[3];
    int32_t pred = (anchor_token >= 0 && anchor_token < full_vocab) ? anchor_token : 0;

    for (int step = 0; step < rows; ++step) {
        float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r_base + 7 < rank) {
            const uint4 au = __ldg(reinterpret_cast<const uint4*>(
                pred_cb + static_cast<size_t>(pred) * rank + r_base));
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(
                gate + static_cast<size_t>(step) * rank + r_base));
            const uint32_t aw[4] = {au.x, au.y, au.z, au.w};
            const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
                ag[2 * j + 0] = a2.x * g2.x;
                ag[2 * j + 1] = a2.y * g2.y;
            }
        }

#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
            const int ck = warp + cp * 8;
            const int32_t cid_raw = cands[static_cast<size_t>(step) * 16 + ck];
            const int32_t cid_m = (ids_map && cid_raw >= 0) ? __ldg(ids_map + cid_raw) : cid_raw;
            const int32_t cid = (cid_m >= 0 && cid_m < full_vocab) ? cid_m : 0;
            float dot = 0.0f;
            if (r_base + 7 < rank) {
                const uint4 bu = __ldg(reinterpret_cast<const uint4*>(
                    succ_cb + static_cast<size_t>(cid) * rank + r_base));
                const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw[j]));
                    dot = __fmaf_rn(ag[2 * j + 0], b2.x, dot);
                    dot = __fmaf_rn(ag[2 * j + 1], b2.y, dot);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0) {
                const float uval = unary[static_cast<size_t>(step) * 16 + ck];
                s_unary[ck] = uval;
                s_edge[ck] = dot;
                s_scores[ck] = uval + dot;
                s_cids[ck] = cid;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float bv = s_scores[0];
            int32_t bi = s_cids[0];
            int best_ck = 0;
#pragma unroll
            for (int ck = 1; ck < 16; ++ck) {
                if (s_scores[ck] > bv || (s_scores[ck] == bv && s_cids[ck] < bi)) {
                    bv = s_scores[ck];
                    bi = s_cids[ck];
                    best_ck = ck;
                }
            }
            float mx = -1e30f;
#pragma unroll
            for (int ck = 0; ck < 16; ++ck) {
                const float lv = (s_unary[ck] + 0.6f * s_edge[ck]) * (1.0f / 1.5f);
                s_scores[ck] = lv;
                mx = fmaxf(mx, lv);
            }
            float total = 0.0f;
#pragma unroll
            for (int ck = 0; ck < 16; ++ck) {
                total += __expf(s_scores[ck] - mx);
            }
            float prob = (total > 0.0f) ? __expf((s_scores[best_ck] - mx) - __logf(total)) : 0.0f;
            if (prob < 0.0f) prob = 0.0f;
            if (prob > 1.0f) prob = 1.0f;
            s_pred = bi;
            out_tokens[step] = bi;
            if (out_scores) out_scores[step] = prob;
        }
        __syncthreads();
        pred = s_pred;
    }
}

// --- 19B. Batched Multi-Slot PLE Dilated Causal Conv + Add (1 launch for all N slots!) ---
__global__ void __launch_bounds__(256)
k_ple_dilated_conv_add_batched(__nv_bfloat16* __restrict__ h_inout,
                               const __nv_bfloat16* __restrict__ gated_in,
                               const __nv_bfloat16* __restrict__ normed_in,
                               const half* __restrict__ conv_w_f16,
                               __nv_bfloat16* __restrict__ conv_state_base,
                               const int32_t* __restrict__ slot_ids,
                               const int32_t* __restrict__ slot_row_off,
                               const int32_t* __restrict__ slot_row_cnt,
                               int n_slots, int ch, int read_only_spec) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (c >= ch || b >= n_slots) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rm = slot_row_cnt[b];
    if (rm <= 0) return;

    const size_t slot_conv_stride = static_cast<size_t>(9) * ch;
    __nv_bfloat16* conv_state = conv_state_base + static_cast<size_t>(slot_id) * slot_conv_stride;

    const float w0 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + 3]);

    float st[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = __bfloat162float(conv_state[static_cast<size_t>(i) * ch + c]);
    }

    for (int r = 0; r < rm; ++r) {
        const size_t idx = static_cast<size_t>(r0 + r) * ch + c;
        const float cur = __bfloat162float(normed_in[idx]);
        const float conv = st[0] * w0 + st[3] * w1 + st[6] * w2 + cur * w3;
        const float delta = __bfloat162float(gated_in[idx]) + silu_f32(conv);
        h_inout[idx] = __float2bfloat16_rn(__bfloat162float(h_inout[idx]) + delta);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
        st[8] = cur;
    }

    if (!read_only_spec) {
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            conv_state[static_cast<size_t>(i) * ch + c] = __float2bfloat16_rn(st[i]);
        }
    }
}

// --- 19C. Batched Multi-Slot GDN Sigmoid Recurrent Step (SP=8 for <=4 slots, SP=4 for >4 slots, bit-exact!) ---
template <int DV_PER_WARP, bool SSM16>
__global__ void __launch_bounds__(128, DV_PER_WARP <= 4 ? 6 : 3)
k_gdn_ssm_exact_batched(const __nv_bfloat16* __restrict__ qkv,
                        const __nv_bfloat16* __restrict__ a_proj,
                        const __nv_bfloat16* __restrict__ b_proj,
                        const __nv_bfloat16* __restrict__ conv_w,
                        const float* __restrict__ a_log,
                        const float* __restrict__ dt_bias,
                        __nv_bfloat16* __restrict__ conv_base,
                        float* __restrict__ ssm_base,
                        __nv_bfloat16* __restrict__ y_raw,
                        const int32_t* __restrict__ slot_ids,
                        const int32_t* __restrict__ slot_row_off,
                        const int32_t* __restrict__ slot_row_cnt,
                        int n_slots, int num_gdn_layers, int gdn_layer, uint32_t flags) {
    constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int DV_CTA = 4 * DV_PER_WARP;
    constexpr int DV_PER_SUBW = DV_CTA / 8;

    const int sp = static_cast<int>(blockIdx.x);
    const int hv = static_cast<int>(blockIdx.y);   // 0..31
    const int b  = static_cast<int>(blockIdx.z);   // 0..n_slots-1
    if (b >= n_slots) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rm = slot_row_cnt[b];
    if (rm <= 0) return;

    const size_t layer_idx = static_cast<size_t>(slot_id) * num_gdn_layers + gdn_layer;
    const size_t ssm_layer_floats = static_cast<size_t>(NV) * DV * DK;
    const size_t conv_layer_elems = static_cast<size_t>(3) * CH;
    float* ssm_state = ssm_base + layer_idx * ssm_layer_floats;
    __nv_bfloat16* conv_state = conv_base + layer_idx * conv_layer_elems;

    const int hk = hv >> 1;
    const int dv0 = sp * DV_CTA;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dk_col = lane * 4;
    const int sub_w = tid >> 4;
    const int lane16 = tid & 15;
    const int dk_col8 = lane16 * 8;

    __shared__ float q_s[DK];
    __shared__ float k_s[DK];
    __shared__ float v_s[DV_CTA];
    __shared__ float conv_q[3][DK];
    __shared__ float conv_k[3][DK];
    __shared__ float conv_v[3][DV_CTA];
    __shared__ float wq_sq[4], wk_sq[4];

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float s_reg4[SSM16 ? 1 : DV_PER_WARP][4];
    float s_reg8[SSM16 ? DV_PER_SUBW : 1][8];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < DV_PER_SUBW; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            load_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, pol, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DV_PER_WARP; ++d) {
            const int dv = dv0 + warp * DV_PER_WARP + d;
            load_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, pol, s_reg4[d]);
        }
    }

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV + dv0;

    for (int tap = 0; tap < 3; ++tap) {
        conv_q[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + q_base + tid]);
        conv_k[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + k_base + tid]);
        if (tid < DV_CTA) {
            conv_v[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
        }
    }

    auto ld4_bf16 = [](const __nv_bfloat16* p, float out[4]) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p + 2));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    };
    float cw_q[4], cw_k[4], cw_v[4];
    ld4_bf16(conv_w + static_cast<size_t>(q_base + tid) * 4, cw_q);
    ld4_bf16(conv_w + static_cast<size_t>(k_base + tid) * 4, cw_k);
    if (tid < DV_CTA) ld4_bf16(conv_w + static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = a_log[hv];
    const float dtb_h  = dt_bias[hv];
    const float q_scale = rsqrtf(static_cast<float>(DK));
    __syncthreads();
    pdl_wait();

    for (int r = 0; r < rm; ++r) {
        const int gr = r0 + r;
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(gr) * CH;
        const float q_new = __bfloat162float(row_qkv[q_base + tid]);
        const float k_new = __bfloat162float(row_qkv[k_base + tid]);

        const float qc = fast_silu_f32(conv_q[0][tid] * cw_q[0] + conv_q[1][tid] * cw_q[1] +
                                       conv_q[2][tid] * cw_q[2] + q_new * cw_q[3]);
        const float kc = fast_silu_f32(conv_k[0][tid] * cw_k[0] + conv_k[1][tid] * cw_k[1] +
                                       conv_k[2][tid] * cw_k[2] + k_new * cw_k[3]);

        conv_q[0][tid] = conv_q[1][tid]; conv_q[1][tid] = conv_q[2][tid]; conv_q[2][tid] = q_new;
        conv_k[0][tid] = conv_k[1][tid]; conv_k[1][tid] = conv_k[2][tid]; conv_k[2][tid] = k_new;

        if (tid < DV_CTA) {
            const float v_new = __bfloat162float(row_qkv[v_base + tid]);
            const float vc = fast_silu_f32(conv_v[0][tid] * cw_v[0] + conv_v[1][tid] * cw_v[1] +
                                           conv_v[2][tid] * cw_v[2] + v_new * cw_v[3]);
            conv_v[0][tid] = conv_v[1][tid]; conv_v[1][tid] = conv_v[2][tid]; conv_v[2][tid] = v_new;
            v_s[tid] = vc;
        }

        float qsq = qc * qc;
        float ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
            ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        }
        if (lane == 0) { wq_sq[warp] = qsq; wk_sq[warp] = ksq; }
        __syncthreads();
        const float q_inv = rsqrtf(wq_sq[0] + wq_sq[1] + wq_sq[2] + wq_sq[3] + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f);
        q_s[tid] = qc * q_inv;
        k_s[tid] = kc * k_inv;
        __syncthreads();

        const float a_val = __bfloat162float(a_proj[static_cast<size_t>(gr) * NV + hv]);
        const float b_val = __bfloat162float(b_proj[static_cast<size_t>(gr) * NV + hv]);
        const float decay = fast_decay_f32(alog_h, a_val, dtb_h);
        const float beta  = fast_sigmoid_f32(b_val);

        if constexpr (SSM16) {
            const float4 q0 = *reinterpret_cast<const float4*>(q_s + dk_col8);
            const float4 q1 = *reinterpret_cast<const float4*>(q_s + dk_col8 + 4);
            const float4 k0 = *reinterpret_cast<const float4*>(k_s + dk_col8);
            const float4 k1 = *reinterpret_cast<const float4*>(k_s + dk_col8 + 4);
#pragma unroll
            for (int d = 0; d < DV_PER_SUBW; ++d) {
                const int dv_loc = sub_w + d * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_reg8[d][j] *= decay;
                float pred = (s_reg8[d][0] * k0.x + s_reg8[d][1] * k0.y + s_reg8[d][2] * k0.z + s_reg8[d][3] * k0.w) +
                             (s_reg8[d][4] * k1.x + s_reg8[d][5] * k1.y + s_reg8[d][6] * k1.z + s_reg8[d][7] * k1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg8[d][0] = __fmaf_rn(delta, k0.x, s_reg8[d][0]); s_reg8[d][1] = __fmaf_rn(delta, k0.y, s_reg8[d][1]);
                s_reg8[d][2] = __fmaf_rn(delta, k0.z, s_reg8[d][2]); s_reg8[d][3] = __fmaf_rn(delta, k0.w, s_reg8[d][3]);
                s_reg8[d][4] = __fmaf_rn(delta, k1.x, s_reg8[d][4]); s_reg8[d][5] = __fmaf_rn(delta, k1.y, s_reg8[d][5]);
                s_reg8[d][6] = __fmaf_rn(delta, k1.z, s_reg8[d][6]); s_reg8[d][7] = __fmaf_rn(delta, k1.w, s_reg8[d][7]);

                float out_v = (s_reg8[d][0] * q0.x + s_reg8[d][1] * q0.y + s_reg8[d][2] * q0.z + s_reg8[d][3] * q0.w) +
                              (s_reg8[d][4] * q1.x + s_reg8[d][5] * q1.y + s_reg8[d][6] * q1.z + s_reg8[d][7] * q1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

                if (lane16 == 0) {
                    y_raw[static_cast<size_t>(gr) * (NV * DV) + hv * DV + dv0 + dv_loc] = __float2bfloat16_rn(out_v);
                }
                if (r + 1 < rm) {
                    round_ssm_row8(flags, s_reg8[d]);
                }
            }
        } else {
            const float4 q4 = *reinterpret_cast<const float4*>(q_s + dk_col);
            const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);
#pragma unroll
            for (int d = 0; d < DV_PER_WARP; ++d) {
                const int dv_loc = warp * DV_PER_WARP + d;
                s_reg4[d][0] *= decay; s_reg4[d][1] *= decay;
                s_reg4[d][2] *= decay; s_reg4[d][3] *= decay;

                float pred = s_reg4[d][0] * k4.x + s_reg4[d][1] * k4.y + s_reg4[d][2] * k4.z + s_reg4[d][3] * k4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg4[d][0] = __fmaf_rn(delta, k4.x, s_reg4[d][0]);
                s_reg4[d][1] = __fmaf_rn(delta, k4.y, s_reg4[d][1]);
                s_reg4[d][2] = __fmaf_rn(delta, k4.z, s_reg4[d][2]);
                s_reg4[d][3] = __fmaf_rn(delta, k4.w, s_reg4[d][3]);

                float out_v = s_reg4[d][0] * q4.x + s_reg4[d][1] * q4.y + s_reg4[d][2] * q4.z + s_reg4[d][3] * q4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

                if (lane == 0) {
                    y_raw[static_cast<size_t>(gr) * (NV * DV) + hv * DV + dv0 + dv_loc] = __float2bfloat16_rn(out_v);
                }
            }
        }
        __syncthreads();
    }

    if (!(flags & Q4G_FLAG_REPLAY_SSM)) {
        if constexpr (SSM16) {
#pragma unroll
            for (int d = 0; d < DV_PER_SUBW; ++d) {
                const int dv = dv0 + sub_w + d * 8;
                store_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, s_reg8[d]);
            }
        } else {
#pragma unroll
            for (int d = 0; d < DV_PER_WARP; ++d) {
                const int dv = dv0 + warp * DV_PER_WARP + d;
                store_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, s_reg4[d]);
            }
        }
    }
    pdl_launch();
}

__global__ void __launch_bounds__(256)
k_gdn_conv_shift_batched(const __nv_bfloat16* __restrict__ qkv,
                         __nv_bfloat16* __restrict__ conv_base,
                         const int32_t* __restrict__ slot_ids,
                         const int32_t* __restrict__ slot_row_off,
                         const int32_t* __restrict__ slot_row_cnt,
                         int n_slots, int num_gdn_layers, int gdn_layer, int ch, int skip_spec) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (c >= ch || b >= n_slots) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rows = slot_row_cnt[b];
    if (rows <= 0 || (skip_spec && rows > 1)) return;

    const size_t layer_idx = static_cast<size_t>(slot_id) * num_gdn_layers + gdn_layer;
    __nv_bfloat16* conv_state = conv_base + layer_idx * static_cast<size_t>(3) * ch;
    const __nv_bfloat16* qkv_s = qkv + static_cast<size_t>(r0) * ch;
    pdl_wait();

    __nv_bfloat16 s0 = conv_state[static_cast<size_t>(0) * ch + c];
    __nv_bfloat16 s1 = conv_state[static_cast<size_t>(1) * ch + c];
    __nv_bfloat16 s2 = conv_state[static_cast<size_t>(2) * ch + c];
    if (rows >= 3) {
        s0 = qkv_s[static_cast<size_t>(rows - 3) * ch + c];
        s1 = qkv_s[static_cast<size_t>(rows - 2) * ch + c];
        s2 = qkv_s[static_cast<size_t>(rows - 1) * ch + c];
    } else if (rows == 2) {
        s0 = s2;
        s1 = qkv_s[static_cast<size_t>(0) * ch + c];
        s2 = qkv_s[static_cast<size_t>(1) * ch + c];
    } else {
        s0 = s1;
        s1 = s2;
        s2 = qkv_s[static_cast<size_t>(0) * ch + c];
    }
    conv_state[static_cast<size_t>(0) * ch + c] = s0;
    conv_state[static_cast<size_t>(1) * ch + c] = s1;
    conv_state[static_cast<size_t>(2) * ch + c] = s2;
    pdl_launch();
}

// --- 19D. Batched Multi-Slot Full-Attention QKV Prep + Paged GQA Decode ---
__global__ void __launch_bounds__(256)
k_full_attn_qkv_prep_batched(const __nv_bfloat16* __restrict__ q_raw,
                             const __nv_bfloat16* __restrict__ k_in,
                             const __nv_bfloat16* __restrict__ v_in,
                             const __nv_bfloat16* __restrict__ q_nw,
                             const __nv_bfloat16* __restrict__ k_nw,
                             const int32_t* __restrict__ positions,
                             const int32_t* __restrict__ row_slot,
                             const uint64_t* __restrict__ page_table_ptrs,
                             __nv_bfloat16* __restrict__ k_cache,
                             __nv_bfloat16* __restrict__ v_cache,
                             __nv_bfloat16* __restrict__ q_out,
                             __nv_bfloat16* __restrict__ q_gate_out,
                             int m, int page_size, int nq, int nkv, int hd,
                             int rope_dim, float rope_theta, float eps) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= m || head_idx >= (nq + nkv) || tid >= hd) return;

    const bool is_k = (head_idx >= nq);
    const int h = is_k ? (head_idx - nq) : head_idx;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v_val = 0.0f;
    if (!is_k) {
        const size_t q_base = (static_cast<size_t>(row) * nq + h) * 2 * hd;
        v_val = __bfloat162float(q_raw[q_base + tid]);
        q_gate_out[(static_cast<size_t>(row) * nq + h) * hd + tid] = q_raw[q_base + hd + tid];
    } else {
        v_val = __bfloat162float(k_in[(static_cast<size_t>(row) * nkv + h) * hd + tid]);
    }

    float ss = v_val * v_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[8];
    __shared__ float normed_s[256];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(hd) + eps);
    }
    __syncthreads();

    const float nw = __bfloat162float((is_k ? k_nw : q_nw)[tid]);
    normed_s[tid] = v_val * ws[0] * nw;
    __syncthreads();

    const int half_r = rope_dim >> 1;
    float out_v = normed_s[tid];
    if (tid < rope_dim) {
        const float pos = static_cast<float>(positions[row]);
        const int pair_d = (tid < half_r) ? tid : (tid - half_r);
        const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) / static_cast<float>(rope_dim));
        float s_ang, c_ang;
        __sincosf(pos * freq, &s_ang, &c_ang);
        const float x0 = normed_s[pair_d];
        const float x1 = normed_s[pair_d + half_r];
        out_v = (tid < half_r) ? (x0 * c_ang - x1 * s_ang) : (x0 * s_ang + x1 * c_ang);
    }

    if (!is_k) {
        q_out[(static_cast<size_t>(row) * nq + h) * hd + tid] = __float2bfloat16_rn(out_v);
    } else {
        const int slot_id = row_slot[row];
        const int32_t* page_table = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(page_table_ptrs[slot_id]));
        const int pos = positions[row];
        const int pg = page_table[pos / page_size];
        const int off = pos % page_size;
        const size_t dst_idx = ((static_cast<size_t>(pg) * page_size + off) * nkv + h) * hd + tid;
        k_cache[dst_idx] = __float2bfloat16_rn(out_v);
        v_cache[dst_idx] = v_in[(static_cast<size_t>(row) * nkv + h) * hd + tid];
    }
}

__global__ void __launch_bounds__(512, 2)
k_attn_decode_gqa_batched(const __nv_bfloat16* __restrict__ q,
                          const __nv_bfloat16* __restrict__ q_gate,
                          const __nv_bfloat16* __restrict__ k_cache,
                          const __nv_bfloat16* __restrict__ v_cache,
                          const int32_t* __restrict__ row_slot,
                          const uint64_t* __restrict__ page_table_ptrs,
                          const int32_t* __restrict__ positions,
                          __nv_bfloat16* __restrict__ y_out,
                          int m, int page_size, int nq, int nkv, int hd,
                          float scale) {
    const int hq = static_cast<int>(blockIdx.x);
    const int qr = static_cast<int>(blockIdx.y);
    if (hq >= nq || qr >= m) return;

    const int slot_id = row_slot[qr];
    const int32_t* page_table = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(page_table_ptrs[slot_id]));
    const int group = nq / nkv;
    const int hkv = hq / group;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 8;

    const int kv_limit = positions[qr] + 1;

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[8];
    {
        const uint4 qu = __ldg(reinterpret_cast<const uint4*>(
            q + (static_cast<size_t>(qr) * nq + hq) * hd + d0));
        const uint32_t raw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
            qv[2 * j]     = f2.x * scale * LOG2E;
            qv[2 * j + 1] = f2.y * scale * LOG2E;
        }
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float row_m = -1e30f;
    float row_l = 0.0f;

    const int num_pages = (kv_limit + page_size - 1) / page_size;
    const size_t kv_stride = static_cast<size_t>(nkv) * hd;

    for (int pg_idx = 0; pg_idx < num_pages; ++pg_idx) {
        const int pg_id = __ldg(page_table + pg_idx);
        const int rem = kv_limit - pg_idx * page_size;
        const int pg_lim = (rem < page_size) ? rem : page_size;
        const size_t pg_base = (static_cast<size_t>(pg_id) * page_size * nkv + hkv) * hd + d0;

        for (int off = warp; off < pg_lim; off += 16) {
            const size_t kv_off = pg_base + static_cast<size_t>(off) * kv_stride;
            const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off));
            const uint4 vu = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off));

            const uint32_t kraw[4] = {ku.x, ku.y, ku.z, ku.w};
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw[j]));
                dot = __fmaf_rn(qv[2 * j], kf.x, __fmaf_rn(qv[2 * j + 1], kf.y, dot));
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

            const float new_m = fmaxf(row_m, dot);
            const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
            const float p = ex2_approx_f32(dot - new_m);
            row_l = row_l * alpha + p;
            row_m = new_m;

            const uint32_t vraw[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw[j]));
                acc[2 * j]     = __fmaf_rn(p, vf.x, acc[2 * j] * alpha);
                acc[2 * j + 1] = __fmaf_rn(p, vf.y, acc[2 * j + 1] * alpha);
            }
        }
    }

    __shared__ float sm_m[16], sm_l[16];
    __shared__ float sm_o[16][256];
    if (lane == 0) { sm_m[warp] = row_m; sm_l[warp] = row_l; }
#pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][d0 + j] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float gm = sm_m[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) gm = fmaxf(gm, sm_m[w]);
        float w_sc[16], gl = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            w_sc[w] = (sm_l[w] > 0.0f) ? ex2_approx_f32(sm_m[w] - gm) : 0.0f;
            gl += sm_l[w] * w_sc[w];
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        float out8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) s = __fmaf_rn(sm_o[w][d0 + j], w_sc[w], s);
            out8[j] = s * inv_l;
        }
        if (q_gate) {
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(
                q_gate + (static_cast<size_t>(qr) * nq + hq) * hd + d0));
            const uint32_t graw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw[j]));
                out8[2 * j]     *= sigmoid_f32(gf.x);
                out8[2 * j + 1] *= sigmoid_f32(gf.y);
            }
        }
        __nv_bfloat162 p0 = __floats2bfloat162_rn(out8[0], out8[1]);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(out8[2], out8[3]);
        __nv_bfloat162 p2 = __floats2bfloat162_rn(out8[4], out8[5]);
        __nv_bfloat162 p3 = __floats2bfloat162_rn(out8[6], out8[7]);
        uint4 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&p0);
        ou.y = *reinterpret_cast<const uint32_t*>(&p1);
        ou.z = *reinterpret_cast<const uint32_t*>(&p2);
        ou.w = *reinterpret_cast<const uint32_t*>(&p3);
        *reinterpret_cast<uint4*>(y_out + (static_cast<size_t>(qr) * nq + hq) * hd + d0) = ou;
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_dflash2_qk_norm_rope_dev(const void* norm_w, void* x_inout, const void* meta_dev,
                                     int32_t m, int32_t n_heads, int32_t hd,
                                     float rope_theta, float eps, void* stream) {
    if (!norm_w || !x_inout || !meta_dev || m <= 0 || n_heads <= 0 || hd != 128) return -2;
    dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(m));
    k_dflash2_qk_norm_rope_dev<<<grid, dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(norm_w), static_cast<__nv_bfloat16*>(x_inout),
        static_cast<const int32_t*>(meta_dev), m, n_heads, hd, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_block_attn_dev(const void* q, const void* kb, const void* vb,
                                   const void* ring_k, const void* ring_v, const void* meta_dev,
                                   void* out, int32_t block_rows, int32_t nq, int32_t nkv, int32_t hd,
                                   int32_t ring_rows, int32_t window, float scale, void* stream) {
    if (!q || !kb || !vb || !ring_k || !ring_v || !meta_dev || !out || block_rows <= 0 || hd != 128) return -2;
    if (nkv > 0 && nq == nkv * 8) {
        dim3 grid(static_cast<unsigned>(nkv), static_cast<unsigned>(block_rows));
        return q4g_launch_pdl(
            k_dflash2_block_attn_dev_gqa8, grid, dim3(256), 0, static_cast<cudaStream_t>(stream), Q4G_FLAG_PDL,
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(kb),
            static_cast<const __nv_bfloat16*>(vb), static_cast<const __nv_bfloat16*>(ring_k),
            static_cast<const __nv_bfloat16*>(ring_v), static_cast<const int32_t*>(meta_dev),
            static_cast<__nv_bfloat16*>(out), block_rows, nq, nkv, hd, ring_rows, window, scale);
    } else {
        dim3 grid(static_cast<unsigned>(nq), static_cast<unsigned>(block_rows));
        k_dflash2_block_attn_dev<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(kb),
            static_cast<const __nv_bfloat16*>(vb), static_cast<const __nv_bfloat16*>(ring_k),
            static_cast<const __nv_bfloat16*>(ring_v), static_cast<const int32_t*>(meta_dev),
            static_cast<__nv_bfloat16*>(out), block_rows, nq, nkv, hd, ring_rows, window, scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_selector_walk_dev(const void* logits_f32, const void* gate_bf16,
                                      const void* pred_cb_bf16, const void* succ_cb_bf16,
                                      const void* meta_dev, const void* ids_map_opt, void* scratch_buf,
                                      void* out_tokens_i32, void* out_scores_f32,
                                      int32_t rows, int32_t v_logits, int32_t full_vocab, int32_t rank,
                                      void* stream) {
    if (!logits_f32 || !gate_bf16 || !pred_cb_bf16 || !succ_cb_bf16 || !meta_dev || !scratch_buf || !out_tokens_i32)
        return -2;
    if (rows <= 0 || v_logits <= 0 || full_vocab <= 0 || rank <= 0 || rank > 256 || (rank & 7)) return -2;
    const int nblocks = 128;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    size_t part_elems = static_cast<size_t>(rows) * nblocks * 16;
    size_t top_elems  = static_cast<size_t>(rows) * 16;
    float* p_val   = static_cast<float*>(scratch_buf);
    int32_t* p_idx = reinterpret_cast<int32_t*>(p_val + part_elems);
    float* unary   = reinterpret_cast<float*>(p_idx + part_elems);
    int32_t* cands = reinterpret_cast<int32_t*>(unary + top_elems);

    k_topk16_f32_stage1<<<dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(rows)), dim3(256), 0, st>>>(
        static_cast<const float*>(logits_f32), p_val, p_idx, rows, v_logits, nblocks);
    k_topk16_f32_stage2<<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, st>>>(
        p_val, p_idx, unary, cands, rows, nblocks);
    k_dflash2_selector_walk_dev<<<dim3(1), dim3(256), 0, st>>>(
        unary, cands,
        static_cast<const int32_t*>(ids_map_opt),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(pred_cb_bf16),
        static_cast<const __nv_bfloat16*>(succ_cb_bf16),
        static_cast<const int32_t*>(meta_dev),
        static_cast<int32_t*>(out_tokens_i32),
        static_cast<float*>(out_scores_f32),
        rows, full_vocab, rank);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_selector_walk_shortlist(const void* logits_f32, const void* gate_bf16,
                                            const void* pred_cb_bf16, const void* succ_cb_bf16,
                                            const void* ids_map_opt, void* scratch_buf,
                                            void* out_tokens_i32, void* out_scores_f32,
                                            int32_t anchor_token, int32_t rows, int32_t v_logits,
                                            int32_t full_vocab, int32_t rank, void* stream) {
    if (!logits_f32 || !gate_bf16 || !pred_cb_bf16 || !succ_cb_bf16 || !scratch_buf || !out_tokens_i32)
        return -2;
    if (rows <= 0 || v_logits <= 0 || full_vocab <= 0 || rank <= 0 || rank > 256 || (rank & 7)) return -2;
    const int nblocks = 128;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    size_t part_elems = static_cast<size_t>(rows) * nblocks * 16;
    size_t top_elems  = static_cast<size_t>(rows) * 16;
    float* p_val   = static_cast<float*>(scratch_buf);
    int32_t* p_idx = reinterpret_cast<int32_t*>(p_val + part_elems);
    float* unary   = reinterpret_cast<float*>(p_idx + part_elems);
    int32_t* cands = reinterpret_cast<int32_t*>(unary + top_elems);

    k_topk16_f32_stage1<<<dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(rows)), dim3(256), 0, st>>>(
        static_cast<const float*>(logits_f32), p_val, p_idx, rows, v_logits, nblocks);
    k_topk16_f32_stage2<<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, st>>>(
        p_val, p_idx, unary, cands, rows, nblocks);
    k_dflash2_selector_walk<<<dim3(1), dim3(256), 0, st>>>(
        unary, cands,
        static_cast<const int32_t*>(ids_map_opt),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(pred_cb_bf16),
        static_cast<const __nv_bfloat16*>(succ_cb_bf16),
        static_cast<int32_t*>(out_tokens_i32),
        static_cast<float*>(out_scores_f32),
        anchor_token, rows, full_vocab, rank);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_ple_apply_batched(void* h_inout, const void* key_raw, const void* val_in,
                              const void* norm_key, const void* norm_query, const void* norm_conv,
                              const void* conv_w_f16, void* conv_state_base,
                              void* tmp_gated, void* tmp_normed,
                              const void* slot_ids, const void* slot_row_off, const void* slot_row_cnt,
                              int32_t n_slots, int32_t m, int32_t d, float eps, void* stream) {
    if (!h_inout || !key_raw || !val_in || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state_base || !tmp_gated || !tmp_normed ||
        !slot_ids || !slot_row_off || !slot_row_cnt || n_slots <= 0 || m <= 0 || d <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_ple_gate_and_norm<<<dim3(4, static_cast<unsigned>(m)), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(key_raw),
        static_cast<const __nv_bfloat16*>(val_in),
        static_cast<const __nv_bfloat16*>(norm_key),
        static_cast<const __nv_bfloat16*>(norm_query),
        static_cast<const __nv_bfloat16*>(norm_conv),
        static_cast<__nv_bfloat16*>(tmp_gated),
        static_cast<__nv_bfloat16*>(tmp_normed), m, d, eps);
    const int ch = d * 4;
    k_ple_dilated_conv_add_batched<<<dim3(static_cast<unsigned>((ch + 255) / 256), static_cast<unsigned>(n_slots)), dim3(256), 0, st>>>(
        static_cast<__nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(tmp_gated),
        static_cast<const __nv_bfloat16*>(tmp_normed),
        static_cast<const half*>(conv_w_f16),
        static_cast<__nv_bfloat16*>(conv_state_base),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const int32_t*>(slot_row_off),
        static_cast<const int32_t*>(slot_row_cnt), n_slots, ch, 0);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_ple_apply_batched_ro(void* h_inout, const void* key_raw, const void* val_in,
                                 const void* norm_key, const void* norm_query, const void* norm_conv,
                                 const void* conv_w_f16, void* conv_state_base,
                                 void* tmp_gated, void* tmp_normed,
                                 const void* slot_ids, const void* slot_row_off, const void* slot_row_cnt,
                                 int32_t n_slots, int32_t m, int32_t d, float eps, void* stream) {
    if (!h_inout || !key_raw || !val_in || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state_base || !tmp_gated || !tmp_normed ||
        !slot_ids || !slot_row_off || !slot_row_cnt || n_slots <= 0 || m <= 0 || d <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_ple_gate_and_norm<<<dim3(4, static_cast<unsigned>(m)), dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(key_raw),
        static_cast<const __nv_bfloat16*>(val_in),
        static_cast<const __nv_bfloat16*>(norm_key),
        static_cast<const __nv_bfloat16*>(norm_query),
        static_cast<const __nv_bfloat16*>(norm_conv),
        static_cast<__nv_bfloat16*>(tmp_gated),
        static_cast<__nv_bfloat16*>(tmp_normed), m, d, eps);
    const int ch = d * 4;
    k_ple_dilated_conv_add_batched<<<dim3(static_cast<unsigned>((ch + 255) / 256), static_cast<unsigned>(n_slots)), dim3(256), 0, st>>>(
        static_cast<__nv_bfloat16*>(h_inout),
        static_cast<const __nv_bfloat16*>(tmp_gated),
        static_cast<const __nv_bfloat16*>(tmp_normed),
        static_cast<const half*>(conv_w_f16),
        static_cast<__nv_bfloat16*>(conv_state_base),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const int32_t*>(slot_row_off),
        static_cast<const int32_t*>(slot_row_cnt), n_slots, ch, 1);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_gdn_decode_sigmoid_batched(const void* qkv, const void* z, const void* a_proj, const void* b_proj,
                                       const void* conv_w, const void* a_log, const void* dt_bias, const void* norm_w,
                                       void* conv_base, void* ssm_base, void* y_out,
                                       const void* slot_ids, const void* slot_row_off, const void* slot_row_cnt,
                                       int32_t n_slots, int32_t m, int32_t num_gdn_layers, int32_t gdn_layer,
                                       float eps, uint32_t flags, void* stream) {
    if (!qkv || !z || !a_proj || !b_proj || !conv_w || !a_log || !dt_bias || !norm_w ||
        !conv_base || !ssm_base || !y_out || !slot_ids || !slot_row_off || !slot_row_cnt ||
        n_slots <= 0 || m <= 0 || num_gdn_layers <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool ssm16 = (flags & (Q4G_FLAG_SSM_FP16 | Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) != 0u;
    int32_t rc = 0;
    if (ssm16) {
        rc = q4g_launch_pdl(
            k_gdn_ssm_exact_batched<4, true>, dim3(8, 32, static_cast<unsigned>(n_slots)), dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_base),
            static_cast<float*>(ssm_base),
            static_cast<__nv_bfloat16*>(y_out),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(slot_row_off),
            static_cast<const int32_t*>(slot_row_cnt),
            n_slots, num_gdn_layers, gdn_layer, flags);
    } else {
        rc = q4g_launch_pdl(
            k_gdn_ssm_exact_batched<4, false>, dim3(8, 32, static_cast<unsigned>(n_slots)), dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_base),
            static_cast<float*>(ssm_base),
            static_cast<__nv_bfloat16*>(y_out),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(slot_row_off),
            static_cast<const int32_t*>(slot_row_cnt),
            n_slots, num_gdn_layers, gdn_layer, flags);
    }
    if (rc != 0) return rc;
    if (!(flags & Q4G_FLAG_REPLAY_SSM)) {
        rc = q4g_launch_pdl(
            k_gdn_conv_shift_batched, dim3(32, static_cast<unsigned>(n_slots)), dim3(256), 0, st, flags,
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<__nv_bfloat16*>(conv_base),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(slot_row_off),
            static_cast<const int32_t*>(slot_row_cnt),
            n_slots, num_gdn_layers, gdn_layer, 8192, 0);
        if (rc != 0) return rc;
    }
    return q4g_launch_pdl(
        k_gdn_rmsnorm_sigmoid_gate, dim3(static_cast<unsigned>((m * 32 + 3) / 4)), dim3(128), 0, st, flags,
        static_cast<const __nv_bfloat16*>(z),
        static_cast<const __nv_bfloat16*>(norm_w),
        static_cast<__nv_bfloat16*>(y_out),
        m, 32, eps);
}

int32_t q4g_full_attn_qkv_prep_batched(const void* q_raw, const void* k_in, const void* v_in,
                                       const void* q_nw, const void* k_nw,
                                       const void* positions, const void* row_slot, const void* page_table_ptrs,
                                       void* k_cache, void* v_cache,
                                       void* q_out, void* q_gate_out,
                                       int32_t m, int32_t page_size, int32_t nq, int32_t nkv, int32_t hd,
                                       int32_t rope_dim, float rope_theta, float eps, void* stream) {
    if (!q_raw || !k_in || !v_in || !q_nw || !k_nw || !positions || !row_slot || !page_table_ptrs ||
        !k_cache || !v_cache || !q_out || !q_gate_out || m <= 0 || hd > 256) return -2;
    dim3 grid(static_cast<unsigned>(nq + nkv), static_cast<unsigned>(m));
    k_full_attn_qkv_prep_batched<<<grid, dim3(static_cast<unsigned>(hd)), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_raw),
        static_cast<const __nv_bfloat16*>(k_in),
        static_cast<const __nv_bfloat16*>(v_in),
        static_cast<const __nv_bfloat16*>(q_nw),
        static_cast<const __nv_bfloat16*>(k_nw),
        static_cast<const int32_t*>(positions),
        static_cast<const int32_t*>(row_slot),
        static_cast<const uint64_t*>(page_table_ptrs),
        static_cast<__nv_bfloat16*>(k_cache),
        static_cast<__nv_bfloat16*>(v_cache),
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(q_gate_out),
        m, page_size, nq, nkv, hd, rope_dim, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_attn_decode_gqa_batched(const void* q, const void* q_gate,
                                    const void* k_cache, const void* v_cache,
                                    const void* row_slot, const void* page_table_ptrs,
                                    const void* positions, void* y_out,
                                    int32_t m, int32_t page_size, int32_t nq, int32_t nkv, int32_t hd,
                                    float scale, void* stream) {
    if (!q || !k_cache || !v_cache || !row_slot || !page_table_ptrs || !positions || !y_out || m <= 0 || hd != 256)
        return -2;
    dim3 grid(static_cast<unsigned>(nq), static_cast<unsigned>(m));
    k_attn_decode_gqa_batched<<<grid, dim3(512), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(q_gate),
        static_cast<const __nv_bfloat16*>(k_cache),
        static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<const int32_t*>(row_slot),
        static_cast<const uint64_t*>(page_table_ptrs),
        static_cast<const int32_t*>(positions),
        static_cast<__nv_bfloat16*>(y_out),
        m, page_size, nq, nkv, hd, scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"

// ============================================================================
// 20. Zero-Copy Batched ReplaySSM Commit + Batched Multi-Slot DFlash2 Kernels
// ============================================================================

namespace q4g {

template <int DV_PER_WARP, bool SSM16>
__global__ void __launch_bounds__(128, DV_PER_WARP <= 4 ? 6 : 3)
k_gdn_state_replay_batched(const __nv_bfloat16* __restrict__ qkv,
                           const __nv_bfloat16* __restrict__ a_proj,
                           const __nv_bfloat16* __restrict__ b_proj,
                           const __nv_bfloat16* __restrict__ conv_w,
                           const float* __restrict__ a_log,
                           const float* __restrict__ dt_bias,
                           __nv_bfloat16* __restrict__ conv_base,
                           float* __restrict__ ssm_base,
                           const int32_t* __restrict__ slot_ids,
                           const int32_t* __restrict__ slot_row_off,
                           const int32_t* __restrict__ slot_acc_len,
                           int n_slots, int num_gdn_layers, int gdn_layer, uint32_t flags) {
    // Grid: (8, 32, n_slots) for DV_PER_WARP=4 (6 CTAs/SM = 50% occupancy), Block: 128 threads
    constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int DV_CTA = 4 * DV_PER_WARP;
    constexpr int DV_PER_SUBW = DV_CTA / 8;
    const int dv0 = static_cast<int>(blockIdx.x) * DV_CTA;
    const int hv  = static_cast<int>(blockIdx.y);
    const int b   = static_cast<int>(blockIdx.z);
    if (b >= n_slots) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rows = slot_acc_len[b];
    if (rows <= 0) return;

    const size_t layer_idx = static_cast<size_t>(slot_id) * num_gdn_layers + gdn_layer;
    __nv_bfloat16* conv_state = conv_base + layer_idx * static_cast<size_t>(3) * CH;
    float* ssm_state = ssm_base + layer_idx * static_cast<size_t>(NV) * DV * DK;

    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dk_col = lane * 4;
    const int sub_w = tid >> 4;
    const int lane16 = tid & 15;
    const int dk_col8 = lane16 * 8;

    __shared__ float k_s[DK];
    __shared__ float v_s[DV_CTA];
    __shared__ float conv_k[3][DK];
    __shared__ float conv_v[3][DV_CTA];
    __shared__ float wk_sq[4];

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float s_reg4[SSM16 ? 1 : DV_PER_WARP][4];
    float s_reg8[SSM16 ? DV_PER_SUBW : 1][8];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < DV_PER_SUBW; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            load_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, pol, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DV_PER_WARP; ++d) {
            const int dv = dv0 + warp * DV_PER_WARP + d;
            load_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, pol, s_reg4[d]);
        }
    }

    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV + dv0;

    for (int tap = 0; tap < 3; ++tap) {
        conv_k[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + k_base + tid]);
        if (tid < DV_CTA) {
            conv_v[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
        }
    }

    auto ld4_bf16 = [](const __nv_bfloat16* p, float out[4]) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p + 2));
        out[0] = a.x; out[1] = a.y; out[2] = b2.x; out[3] = b2.y;
    };
    float cw_k[4], cw_v[4];
    ld4_bf16(conv_w + static_cast<size_t>(k_base + tid) * 4, cw_k);
    if (tid < DV_CTA) ld4_bf16(conv_w + static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = a_log[hv];
    const float dtb_h  = dt_bias[hv];
    __syncthreads();
    pdl_wait();

    for (int r = 0; r < rows; ++r) {
        const int gr = r0 + r;
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(gr) * CH;
        const float k_new = __bfloat162float(row_qkv[k_base + tid]);
        const float kc = fast_silu_f32(conv_k[0][tid] * cw_k[0] + conv_k[1][tid] * cw_k[1] +
                                       conv_k[2][tid] * cw_k[2] + k_new * cw_k[3]);
        conv_k[0][tid] = conv_k[1][tid]; conv_k[1][tid] = conv_k[2][tid]; conv_k[2][tid] = k_new;

        if (tid < DV_CTA) {
            const float v_new = __bfloat162float(row_qkv[v_base + tid]);
            const float vc = fast_silu_f32(conv_v[0][tid] * cw_v[0] + conv_v[1][tid] * cw_v[1] +
                                           conv_v[2][tid] * cw_v[2] + v_new * cw_v[3]);
            conv_v[0][tid] = conv_v[1][tid]; conv_v[1][tid] = conv_v[2][tid]; conv_v[2][tid] = v_new;
            v_s[tid] = vc;
        }

        float ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        if (lane == 0) wk_sq[warp] = ksq;
        __syncthreads();
        const float k_inv = rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f);
        k_s[tid] = kc * k_inv;
        __syncthreads();

        const float a_val = __bfloat162float(a_proj[static_cast<size_t>(gr) * NV + hv]);
        const float b_val = __bfloat162float(b_proj[static_cast<size_t>(gr) * NV + hv]);
        const float decay = fast_decay_f32(alog_h, a_val, dtb_h);
        const float beta  = fast_sigmoid_f32(b_val);

        if constexpr (SSM16) {
            const float4 k0 = *reinterpret_cast<const float4*>(k_s + dk_col8);
            const float4 k1 = *reinterpret_cast<const float4*>(k_s + dk_col8 + 4);
#pragma unroll
            for (int d = 0; d < DV_PER_SUBW; ++d) {
                const int dv_loc = sub_w + d * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_reg8[d][j] *= decay;
                float pred = (s_reg8[d][0] * k0.x + s_reg8[d][1] * k0.y + s_reg8[d][2] * k0.z + s_reg8[d][3] * k0.w) +
                             (s_reg8[d][4] * k1.x + s_reg8[d][5] * k1.y + s_reg8[d][6] * k1.z + s_reg8[d][7] * k1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg8[d][0] = __fmaf_rn(delta, k0.x, s_reg8[d][0]); s_reg8[d][1] = __fmaf_rn(delta, k0.y, s_reg8[d][1]);
                s_reg8[d][2] = __fmaf_rn(delta, k0.z, s_reg8[d][2]); s_reg8[d][3] = __fmaf_rn(delta, k0.w, s_reg8[d][3]);
                s_reg8[d][4] = __fmaf_rn(delta, k1.x, s_reg8[d][4]); s_reg8[d][5] = __fmaf_rn(delta, k1.y, s_reg8[d][5]);
                s_reg8[d][6] = __fmaf_rn(delta, k1.z, s_reg8[d][6]); s_reg8[d][7] = __fmaf_rn(delta, k1.w, s_reg8[d][7]);
                if (r + 1 < rows) {
                    round_ssm_row8(flags, s_reg8[d]);
                }
            }
        } else {
            const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);
#pragma unroll
            for (int d = 0; d < DV_PER_WARP; ++d) {
                const int dv_loc = warp * DV_PER_WARP + d;
                s_reg4[d][0] *= decay; s_reg4[d][1] *= decay;
                s_reg4[d][2] *= decay; s_reg4[d][3] *= decay;
                float pred = s_reg4[d][0] * k4.x + s_reg4[d][1] * k4.y + s_reg4[d][2] * k4.z + s_reg4[d][3] * k4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg4[d][0] = __fmaf_rn(delta, k4.x, s_reg4[d][0]);
                s_reg4[d][1] = __fmaf_rn(delta, k4.y, s_reg4[d][1]);
                s_reg4[d][2] = __fmaf_rn(delta, k4.z, s_reg4[d][2]);
                s_reg4[d][3] = __fmaf_rn(delta, k4.w, s_reg4[d][3]);
            }
        }
        __syncthreads();
    }

    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < DV_PER_SUBW; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            store_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DV_PER_WARP; ++d) {
            const int dv = dv0 + warp * DV_PER_WARP + d;
            store_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, s_reg4[d]);
        }
    }
    pdl_launch();
}

// Fused all-layers (up to 32 GDN layers) ReplaySSM commit + conv shift in 2 kernel launches total
// (replaces 60 serial per-layer launches in commit_gdn_graph and eager multi-slot commits!).
// Passes layer pointer table by value (1536 B << 32 KiB SM121 parameter limit): 0 allocations, 100% Graph safe, 0-ULP exact!
struct GdnReplayPtrs32 {
    const __nv_bfloat16* qkv[32];
    const __nv_bfloat16* a_proj[32];
    const __nv_bfloat16* b_proj[32];
    const __nv_bfloat16* conv_w[32];
    const float* a_log[32];
    const float* dt_bias[32];
};

template <int DV_PER_WARP, bool SSM16>
__global__ void __launch_bounds__(128, DV_PER_WARP <= 4 ? 6 : 3)
k_gdn_state_replay_all_layers(GdnReplayPtrs32 ptrs,
                              __nv_bfloat16* __restrict__ conv_base,
                              float* __restrict__ ssm_base,
                              const int32_t* __restrict__ slot_ids,
                              const int32_t* __restrict__ slot_row_off,
                              const int32_t* __restrict__ slot_acc_len,
                              int n_slots, int num_gdn_layers, uint32_t flags) {
    // Grid: (8, 32, num_gdn_layers * n_slots), Block: 128 threads
    constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int DV_CTA = 4 * DV_PER_WARP;
    constexpr int DV_PER_SUBW = DV_CTA / 8;
    const int dv0 = static_cast<int>(blockIdx.x) * DV_CTA;
    const int hv  = static_cast<int>(blockIdx.y);
    const int bz  = static_cast<int>(blockIdx.z);
    const int gdn_layer = bz % num_gdn_layers;
    const int b         = bz / num_gdn_layers;
    if (b >= n_slots || gdn_layer >= num_gdn_layers) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rows = slot_acc_len[b];
    if (rows <= 0) return;

    const __nv_bfloat16* qkv    = ptrs.qkv[gdn_layer];
    const __nv_bfloat16* a_proj = ptrs.a_proj[gdn_layer];
    const __nv_bfloat16* b_proj = ptrs.b_proj[gdn_layer];
    const __nv_bfloat16* conv_w = ptrs.conv_w[gdn_layer];
    const float* a_log          = ptrs.a_log[gdn_layer];
    const float* dt_bias        = ptrs.dt_bias[gdn_layer];

    const size_t layer_idx = static_cast<size_t>(slot_id) * num_gdn_layers + gdn_layer;
    __nv_bfloat16* conv_state = conv_base + layer_idx * static_cast<size_t>(3) * CH;
    float* ssm_state = ssm_base + layer_idx * static_cast<size_t>(NV) * DV * DK;

    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dk_col = lane * 4;
    const int sub_w = tid >> 4;
    const int lane16 = tid & 15;
    const int dk_col8 = lane16 * 8;

    __shared__ float k_s[DK];
    __shared__ float v_s[DV_CTA];
    __shared__ float conv_k[3][DK];
    __shared__ float conv_v[3][DV_CTA];
    __shared__ float wk_sq[4];

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    float s_reg4[SSM16 ? 1 : DV_PER_WARP][4];
    float s_reg8[SSM16 ? DV_PER_SUBW : 1][8];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < DV_PER_SUBW; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            load_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, pol, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DV_PER_WARP; ++d) {
            const int dv = dv0 + warp * DV_PER_WARP + d;
            load_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, pol, s_reg4[d]);
        }
    }

    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV + dv0;

    for (int tap = 0; tap < 3; ++tap) {
        conv_k[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + k_base + tid]);
        if (tid < DV_CTA) {
            conv_v[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
        }
    }

    auto ld4_bf16 = [](const __nv_bfloat16* p, float out[4]) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p + 2));
        out[0] = a.x; out[1] = a.y; out[2] = b2.x; out[3] = b2.y;
    };
    float cw_k[4], cw_v[4];
    ld4_bf16(conv_w + static_cast<size_t>(k_base + tid) * 4, cw_k);
    if (tid < DV_CTA) ld4_bf16(conv_w + static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = a_log[hv];
    const float dtb_h  = dt_bias[hv];
    __syncthreads();

    for (int r = 0; r < rows; ++r) {
        const int gr = r0 + r;
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(gr) * CH;
        const float k_new = __bfloat162float(row_qkv[k_base + tid]);
        const float kc = fast_silu_f32(conv_k[0][tid] * cw_k[0] + conv_k[1][tid] * cw_k[1] +
                                       conv_k[2][tid] * cw_k[2] + k_new * cw_k[3]);
        conv_k[0][tid] = conv_k[1][tid]; conv_k[1][tid] = conv_k[2][tid]; conv_k[2][tid] = k_new;

        if (tid < DV_CTA) {
            const float v_new = __bfloat162float(row_qkv[v_base + tid]);
            const float vc = fast_silu_f32(conv_v[0][tid] * cw_v[0] + conv_v[1][tid] * cw_v[1] +
                                           conv_v[2][tid] * cw_v[2] + v_new * cw_v[3]);
            conv_v[0][tid] = conv_v[1][tid]; conv_v[1][tid] = conv_v[2][tid]; conv_v[2][tid] = v_new;
            v_s[tid] = vc;
        }

        float ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        if (lane == 0) wk_sq[warp] = ksq;
        __syncthreads();
        const float k_inv = rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f);
        k_s[tid] = kc * k_inv;
        __syncthreads();

        const float a_val = __bfloat162float(a_proj[static_cast<size_t>(gr) * NV + hv]);
        const float b_val = __bfloat162float(b_proj[static_cast<size_t>(gr) * NV + hv]);
        const float decay = fast_decay_f32(alog_h, a_val, dtb_h);
        const float beta  = fast_sigmoid_f32(b_val);

        if constexpr (SSM16) {
            const float4 k0 = *reinterpret_cast<const float4*>(k_s + dk_col8);
            const float4 k1 = *reinterpret_cast<const float4*>(k_s + dk_col8 + 4);
#pragma unroll
            for (int d = 0; d < DV_PER_SUBW; ++d) {
                const int dv_loc = sub_w + d * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_reg8[d][j] *= decay;
                float pred = (s_reg8[d][0] * k0.x + s_reg8[d][1] * k0.y + s_reg8[d][2] * k0.z + s_reg8[d][3] * k0.w) +
                             (s_reg8[d][4] * k1.x + s_reg8[d][5] * k1.y + s_reg8[d][6] * k1.z + s_reg8[d][7] * k1.w);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg8[d][0] = __fmaf_rn(delta, k0.x, s_reg8[d][0]); s_reg8[d][1] = __fmaf_rn(delta, k0.y, s_reg8[d][1]);
                s_reg8[d][2] = __fmaf_rn(delta, k0.z, s_reg8[d][2]); s_reg8[d][3] = __fmaf_rn(delta, k0.w, s_reg8[d][3]);
                s_reg8[d][4] = __fmaf_rn(delta, k1.x, s_reg8[d][4]); s_reg8[d][5] = __fmaf_rn(delta, k1.y, s_reg8[d][5]);
                s_reg8[d][6] = __fmaf_rn(delta, k1.z, s_reg8[d][6]); s_reg8[d][7] = __fmaf_rn(delta, k1.w, s_reg8[d][7]);
                if (r + 1 < rows) {
                    round_ssm_row8(flags, s_reg8[d]);
                }
            }
        } else {
            const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);
#pragma unroll
            for (int d = 0; d < DV_PER_WARP; ++d) {
                const int dv_loc = warp * DV_PER_WARP + d;
                s_reg4[d][0] *= decay; s_reg4[d][1] *= decay;
                s_reg4[d][2] *= decay; s_reg4[d][3] *= decay;
                float pred = s_reg4[d][0] * k4.x + s_reg4[d][1] * k4.y + s_reg4[d][2] * k4.z + s_reg4[d][3] * k4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
                const float delta = beta * (v_s[dv_loc] - pred);
                s_reg4[d][0] = __fmaf_rn(delta, k4.x, s_reg4[d][0]);
                s_reg4[d][1] = __fmaf_rn(delta, k4.y, s_reg4[d][1]);
                s_reg4[d][2] = __fmaf_rn(delta, k4.z, s_reg4[d][2]);
                s_reg4[d][3] = __fmaf_rn(delta, k4.w, s_reg4[d][3]);
            }
        }
        __syncthreads();
    }

    if constexpr (SSM16) {
#pragma unroll
        for (int d = 0; d < DV_PER_SUBW; ++d) {
            const int dv = dv0 + sub_w + d * 8;
            store_ssm_row8(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col8, flags, s_reg8[d]);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DV_PER_WARP; ++d) {
            const int dv = dv0 + warp * DV_PER_WARP + d;
            store_ssm_row4(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, flags, s_reg4[d]);
        }
    }
    pdl_launch();
}

__global__ void __launch_bounds__(256)
k_gdn_conv_shift_all_layers(GdnReplayPtrs32 ptrs,
                            __nv_bfloat16* __restrict__ conv_base,
                            const int32_t* __restrict__ slot_ids,
                            const int32_t* __restrict__ slot_row_off,
                            const int32_t* __restrict__ slot_row_cnt,
                            int n_slots, int num_gdn_layers, int ch) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int gdn_layer = by % num_gdn_layers;
    const int b         = by / num_gdn_layers;
    if (c >= ch || b >= n_slots || gdn_layer >= num_gdn_layers) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rows = slot_row_cnt[b];
    if (rows <= 0) return;

    const size_t layer_idx = static_cast<size_t>(slot_id) * num_gdn_layers + gdn_layer;
    __nv_bfloat16* conv_state = conv_base + layer_idx * static_cast<size_t>(3) * ch;
    const __nv_bfloat16* qkv_s = ptrs.qkv[gdn_layer] + static_cast<size_t>(r0) * ch;
    pdl_wait();

    __nv_bfloat16 s0 = conv_state[static_cast<size_t>(0) * ch + c];
    __nv_bfloat16 s1 = conv_state[static_cast<size_t>(1) * ch + c];
    __nv_bfloat16 s2 = conv_state[static_cast<size_t>(2) * ch + c];
    if (rows >= 3) {
        s0 = qkv_s[static_cast<size_t>(rows - 3) * ch + c];
        s1 = qkv_s[static_cast<size_t>(rows - 2) * ch + c];
        s2 = qkv_s[static_cast<size_t>(rows - 1) * ch + c];
    } else if (rows == 2) {
        s0 = s2;
        s1 = qkv_s[static_cast<size_t>(0) * ch + c];
        s2 = qkv_s[static_cast<size_t>(1) * ch + c];
    } else {
        s0 = s1;
        s1 = s2;
        s2 = qkv_s[static_cast<size_t>(0) * ch + c];
    }
    conv_state[static_cast<size_t>(0) * ch + c] = s0;
    conv_state[static_cast<size_t>(1) * ch + c] = s1;
    conv_state[static_cast<size_t>(2) * ch + c] = s2;
    pdl_launch();
}

__global__ void __launch_bounds__(256)
k_ple_conv_replay_batched(const __nv_bfloat16* __restrict__ gated_key,
                          __nv_bfloat16* __restrict__ conv_state_base,
                          const int32_t* __restrict__ slot_ids,
                          const int32_t* __restrict__ slot_row_off,
                          const int32_t* __restrict__ slot_acc_len,
                          int n_slots, int ch) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (c >= ch || b >= n_slots) return;

    const int slot_id = slot_ids[b];
    const int r0 = slot_row_off[b];
    const int rows = slot_acc_len[b];
    if (rows <= 0) return;

    __nv_bfloat16* conv_state = conv_state_base + static_cast<size_t>(slot_id) * 9 * ch;
    __nv_bfloat16 st[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = conv_state[static_cast<size_t>(i) * ch + c];
    }
    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16 x = gated_key[static_cast<size_t>(r0 + r) * ch + c];
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
        st[8] = x;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        conv_state[static_cast<size_t>(i) * ch + c] = st[i];
    }
}

__global__ void __launch_bounds__(128)
k_dflash2_qk_norm_rope_batched(const __nv_bfloat16* __restrict__ norm_w,
                               __nv_bfloat16* __restrict__ x_inout,
                               const int32_t* __restrict__ pos_ids,
                               int m, int n_heads, int hd,
                               float rope_theta, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= n_heads || row >= m || tid >= hd) return;

    const size_t base = (static_cast<size_t>(row) * n_heads + h) * hd;
    const float v = __bfloat162float(x_inout[base + tid]);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[4];
    __shared__ float normed[128];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? ws[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(hd) + eps);
    }
    __syncthreads();
    normed[tid] = v * ws[0] * __bfloat162float(norm_w[tid]);
    __syncthreads();

    const int half_d = hd >> 1;
    const int pair_d = (tid < half_d) ? tid : (tid - half_d);
    const float pos = static_cast<float>(pos_ids[row]);
    const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) / static_cast<float>(hd));
    float s_ang, c_ang;
    __sincosf(pos * freq, &s_ang, &c_ang);
    const float x0 = normed[pair_d];
    const float x1 = normed[pair_d + half_d];
    const float out_v = (tid < half_d) ? (x0 * c_ang - x1 * s_ang) : (x0 * s_ang + x1 * c_ang);
    x_inout[base + tid] = __float2bfloat16_rn(out_v);
}

__global__ void __launch_bounds__(256)
k_dflash2_ring_scatter_batched(const __nv_bfloat16* __restrict__ k_in,
                               const __nv_bfloat16* __restrict__ v_in,
                               __nv_bfloat16* __restrict__ ring_k_base,
                               __nv_bfloat16* __restrict__ ring_v_base,
                               const int32_t* __restrict__ row_slot,
                               const int32_t* __restrict__ pos_ids,
                               int m, int kv_width, int ring_slots, int num_layers, int layer, int ring_rows) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (c >= kv_width || row >= m) return;
    const int p = pos_ids[row];
    if (p < 0) return;
    const int slot = row_slot[row] % ring_slots;
    const int rslot = p % ring_rows;
    const size_t layer_idx = static_cast<size_t>(slot) * num_layers + layer;
    const size_t src = static_cast<size_t>(row) * kv_width + c;
    const size_t dst = (layer_idx * ring_rows + rslot) * kv_width + c;
    ring_k_base[dst] = k_in[src];
    ring_v_base[dst] = v_in[src];
}

__global__ void __launch_bounds__(256, 4)
k_dflash2_block_attn_batched_gqa8(const __nv_bfloat16* __restrict__ q,
                                  const __nv_bfloat16* __restrict__ kb,
                                  const __nv_bfloat16* __restrict__ vb,
                                  const __nv_bfloat16* __restrict__ ring_k_base,
                                  const __nv_bfloat16* __restrict__ ring_v_base,
                                  const int32_t* __restrict__ slot_ids,
                                  const int32_t* __restrict__ ring_begins,
                                  const int32_t* __restrict__ ring_ends,
                                  __nv_bfloat16* __restrict__ out,
                                  int n_slots, int block_rows, int nq, int nkv, int hd,
                                  int ring_slots, int num_layers, int layer, int ring_rows, int window,
                                  float scale) {
    const int hkv = static_cast<int>(blockIdx.x);
    const int grow = static_cast<int>(blockIdx.y);
    const int total_rows = n_slots * block_rows;
    if (hkv >= nkv || grow >= total_rows) return;

    const int b = grow / block_rows;
    const int local = grow - b * block_rows;
    const int slot = slot_ids[b] % ring_slots;
    const int ring_begin = ring_begins[b];
    const int ring_end = ring_ends[b];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + warp;
    const int d0 = lane * 4;

    int first = ring_end + local + 1 - window;
    if (first < ring_begin) first = ring_begin;
    if (first > ring_end) first = ring_end;
    const int ring_keys = ring_end - first;
    const int total_keys = ring_keys + local + 1;

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[4];
    {
        const size_t qoff = (static_cast<size_t>(grow) * nq + hq) * hd + d0;
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff + 2));
        qv[0] = a.x * scale * LOG2E; qv[1] = a.y * scale * LOG2E;
        qv[2] = b2.x * scale * LOG2E; qv[3] = b2.y * scale * LOG2E;
    }

    __shared__ __align__(16) __nv_bfloat16 ks[8][128];
    __shared__ __align__(16) __nv_bfloat16 vs[8][128];

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float row_m = -1e30f;
    float row_l = 0.0f;
    const size_t kv_w = static_cast<size_t>(nkv) * hd;
    const size_t layer_idx = static_cast<size_t>(slot) * num_layers + layer;
    const __nv_bfloat16* ring_k = ring_k_base + layer_idx * ring_rows * kv_w;
    const __nv_bfloat16* ring_v = ring_v_base + layer_idx * ring_rows * kv_w;
    const __nv_bfloat16* kb_slot = kb + static_cast<size_t>(b * block_rows) * kv_w;
    const __nv_bfloat16* vb_slot = vb + static_cast<size_t>(b * block_rows) * kv_w;

    for (int k0 = 0; k0 < total_keys; k0 += 8) {
        const int ki = k0 + warp;
        if (ki < total_keys) {
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (ki < ring_keys) {
                const int rslot = (first + ki) % ring_rows;
                const size_t off = static_cast<size_t>(rslot) * kv_w + static_cast<size_t>(hkv) * hd + d0;
                kp = ring_k + off;
                vp = ring_v + off;
            } else {
                const int br = ki - ring_keys;
                const size_t off = static_cast<size_t>(br) * kv_w + static_cast<size_t>(hkv) * hd + d0;
                kp = kb_slot + off;
                vp = vb_slot + off;
            }
            *reinterpret_cast<uint2*>(&ks[warp][d0]) = __ldg(reinterpret_cast<const uint2*>(kp));
            *reinterpret_cast<uint2*>(&vs[warp][d0]) = __ldg(reinterpret_cast<const uint2*>(vp));
        }
        __syncthreads();

        const int klim = (total_keys - k0 < 8) ? (total_keys - k0) : 8;
        for (int j = 0; j < klim; ++j) {
            const uint2 ku = *reinterpret_cast<const uint2*>(&ks[j][d0]);
            const float2 ka  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
            const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
            float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

            const float new_m = fmaxf(row_m, dot);
            const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
            const float p = ex2_approx_f32(dot - new_m);
            row_l = row_l * alpha + p;
            row_m = new_m;

            const uint2 vu = *reinterpret_cast<const uint2*>(&vs[j][d0]);
            const float2 va  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
            const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
            acc[0] = __fmaf_rn(p, va.x,  acc[0] * alpha);
            acc[1] = __fmaf_rn(p, va.y,  acc[1] * alpha);
            acc[2] = __fmaf_rn(p, vb2.x, acc[2] * alpha);
            acc[3] = __fmaf_rn(p, vb2.y, acc[3] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    const size_t ooff = (static_cast<size_t>(grow) * nq + hq) * hd + d0;
    *reinterpret_cast<__nv_bfloat162*>(out + ooff)     = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
    *reinterpret_cast<__nv_bfloat162*>(out + ooff + 2) = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
}

__global__ void __launch_bounds__(256)
k_dflash2_block_attn_batched(const __nv_bfloat16* __restrict__ q,
                             const __nv_bfloat16* __restrict__ kb,
                             const __nv_bfloat16* __restrict__ vb,
                             const __nv_bfloat16* __restrict__ ring_k_base,
                             const __nv_bfloat16* __restrict__ ring_v_base,
                             const int32_t* __restrict__ slot_ids,
                             const int32_t* __restrict__ ring_begins,
                             const int32_t* __restrict__ ring_ends,
                             __nv_bfloat16* __restrict__ out,
                             int n_slots, int block_rows, int nq, int nkv, int hd,
                             int ring_slots, int num_layers, int layer, int ring_rows, int window,
                             float scale) {
    const int hq = static_cast<int>(blockIdx.x);
    const int grow = static_cast<int>(blockIdx.y);
    const int total_rows = n_slots * block_rows;
    if (hq >= nq || grow >= total_rows) return;

    const int b = grow / block_rows;
    const int local = grow - b * block_rows;
    const int slot = slot_ids[b] % ring_slots;
    const int ring_begin = ring_begins[b];
    const int ring_end = ring_ends[b];

    const int hkv = hq / (nq / nkv);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    int first = ring_end + local + 1 - window;
    if (first < ring_begin) first = ring_begin;
    if (first > ring_end) first = ring_end;
    const int ring_keys = ring_end - first;
    const int total_keys = ring_keys + local + 1;

    constexpr float LOG2E = 1.4426950408889634f;
    float qv[4];
    {
        const size_t qoff = (static_cast<size_t>(grow) * nq + hq) * hd + d0;
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q + qoff + 2));
        qv[0] = a.x * scale * LOG2E; qv[1] = a.y * scale * LOG2E;
        qv[2] = b2.x * scale * LOG2E; qv[3] = b2.y * scale * LOG2E;
    }

    float acc[4] = {0, 0, 0, 0};
    float row_m = -1e30f;
    float row_l = 0.0f;
    const size_t kv_w = static_cast<size_t>(nkv) * hd;
    const size_t layer_idx = static_cast<size_t>(slot) * num_layers + layer;
    const __nv_bfloat16* ring_k = ring_k_base + layer_idx * ring_rows * kv_w;
    const __nv_bfloat16* ring_v = ring_v_base + layer_idx * ring_rows * kv_w;
    const __nv_bfloat16* kb_slot = kb + static_cast<size_t>(b * block_rows) * kv_w;
    const __nv_bfloat16* vb_slot = vb + static_cast<size_t>(b * block_rows) * kv_w;

    for (int ki = warp; ki < total_keys; ki += 8) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (ki < ring_keys) {
            const int rslot = (first + ki) % ring_rows;
            const size_t off = static_cast<size_t>(rslot) * kv_w + static_cast<size_t>(hkv) * hd + d0;
            kp = ring_k + off;
            vp = ring_v + off;
        } else {
            const int br = ki - ring_keys;
            const size_t off = static_cast<size_t>(br) * kv_w + static_cast<size_t>(hkv) * hd + d0;
            kp = kb_slot + off;
            vp = vb_slot + off;
        }
        const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
        const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
        float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);

        const float new_m = fmaxf(row_m, dot);
        const float alpha = (row_l > 0.0f) ? ex2_approx_f32(row_m - new_m) : 0.0f;
        const float p = ex2_approx_f32(dot - new_m);
        row_l = row_l * alpha + p;
        row_m = new_m;

        const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
        const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));
        acc[0] = __fmaf_rn(p, va.x, acc[0] * alpha);
        acc[1] = __fmaf_rn(p, va.y, acc[1] * alpha);
        acc[2] = __fmaf_rn(p, vb2.x, acc[2] * alpha);
        acc[3] = __fmaf_rn(p, vb2.y, acc[3] * alpha);
    }

    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) { sm_m[warp] = row_m; sm_l[warp] = row_l; }
    sm_o[warp][d0 + 0] = acc[0]; sm_o[warp][d0 + 1] = acc[1];
    sm_o[warp][d0 + 2] = acc[2]; sm_o[warp][d0 + 3] = acc[3];
    __syncthreads();

    if (warp == 0) {
        float gm = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm_m[w]);
        if (lane < 8) {
            sm_m[lane] = (sm_l[lane] > 0.0f) ? ex2_approx_f32(sm_m[lane] - gm) : 0.0f;
        }
        __syncwarp();
        float gl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gl += sm_l[w] * sm_m[w];
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float ov[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s = __fmaf_rn(sm_o[w][d0 + j], sm_m[w], s);
            ov[j] = s * inv_l;
        }
        const size_t ooff = (static_cast<size_t>(grow) * nq + hq) * hd + d0;
        *reinterpret_cast<__nv_bfloat162*>(out + ooff)     = __floats2bfloat162_rn(ov[0], ov[1]);
        *reinterpret_cast<__nv_bfloat162*>(out + ooff + 2) = __floats2bfloat162_rn(ov[2], ov[3]);
    }
}

__global__ void __launch_bounds__(256)
k_dflash2_gather_masks(const __nv_bfloat16* __restrict__ src,
                       __nv_bfloat16* __restrict__ dst,
                       int n_slots, int block_rows, int k_drafts, int d) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int out_row = static_cast<int>(blockIdx.y);
    if (c >= d || out_row >= n_slots * k_drafts) return;
    const int b = out_row / k_drafts;
    const int j = out_row - b * k_drafts;
    const int src_row = b * block_rows + 1 + j;
    dst[static_cast<size_t>(out_row) * d + c] = src[static_cast<size_t>(src_row) * d + c];
}

__global__ void __launch_bounds__(256)
k_dflash2_selector_walk_batched(const float* __restrict__ unary,
                                const int32_t* __restrict__ cands,
                                const int32_t* __restrict__ ids_map,
                                const __nv_bfloat16* __restrict__ gate,
                                const __nv_bfloat16* __restrict__ pred_cb,
                                const __nv_bfloat16* __restrict__ succ_cb,
                                const int32_t* __restrict__ anchor_tokens,
                                int32_t* __restrict__ out_tokens,
                                float* __restrict__ out_scores,
                                int n_slots, int k_drafts, int vocab, int rank) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= n_slots) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base = lane * 8;
    const int row_base = b * k_drafts;

    __shared__ float s_scores[16];
    __shared__ float s_unary[16];
    __shared__ float s_edge[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    const int32_t anchor_raw = anchor_tokens[b];
    int32_t pred = (anchor_raw >= 0 && anchor_raw < vocab) ? anchor_raw : 0;

    for (int step = 0; step < k_drafts; ++step) {
        const int gr = row_base + step;
        float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r_base + 7 < rank) {
            const uint4 au = __ldg(reinterpret_cast<const uint4*>(
                pred_cb + static_cast<size_t>(pred) * rank + r_base));
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(
                gate + static_cast<size_t>(gr) * rank + r_base));
            const uint32_t aw[4] = {au.x, au.y, au.z, au.w};
            const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[j]));
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
                ag[2 * j + 0] = a2.x * g2.x;
                ag[2 * j + 1] = a2.y * g2.y;
            }
        }

#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
            const int ck = warp + cp * 8;
            const int32_t cid_raw = cands[static_cast<size_t>(gr) * 16 + ck];
            const int32_t cid_m = (ids_map && cid_raw >= 0) ? __ldg(ids_map + cid_raw) : cid_raw;
            const int32_t cid = (cid_m >= 0 && cid_m < vocab) ? cid_m : 0;
            float dot = 0.0f;
            if (r_base + 7 < rank) {
                const uint4 bu = __ldg(reinterpret_cast<const uint4*>(
                    succ_cb + static_cast<size_t>(cid) * rank + r_base));
                const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw[j]));
                    dot = __fmaf_rn(ag[2 * j + 0], b2.x, dot);
                    dot = __fmaf_rn(ag[2 * j + 1], b2.y, dot);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0) {
                const float uval = unary[static_cast<size_t>(gr) * 16 + ck];
                s_unary[ck] = uval;
                s_edge[ck] = dot;
                s_scores[ck] = uval + dot;
                s_cids[ck] = cid;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float bv = s_scores[0];
            int32_t bi = s_cids[0];
            int best_ck = 0;
#pragma unroll
            for (int ck = 1; ck < 16; ++ck) {
                if (s_scores[ck] > bv || (s_scores[ck] == bv && s_cids[ck] < bi)) {
                    bv = s_scores[ck];
                    bi = s_cids[ck];
                    best_ck = ck;
                }
            }
            float mx = -1e30f;
#pragma unroll
            for (int ck = 0; ck < 16; ++ck) {
                const float lv = (s_unary[ck] + 0.6f * s_edge[ck]) * (1.0f / 1.5f);
                s_scores[ck] = lv;
                mx = fmaxf(mx, lv);
            }
            float total = 0.0f;
#pragma unroll
            for (int ck = 0; ck < 16; ++ck) {
                total += __expf(s_scores[ck] - mx);
            }
            float prob = (total > 0.0f) ? __expf((s_scores[best_ck] - mx) - __logf(total)) : 0.0f;
            if (prob < 0.0f) prob = 0.0f;
            if (prob > 1.0f) prob = 1.0f;
            s_pred = bi;
            out_tokens[gr] = bi;
            if (out_scores) out_scores[gr] = prob;
        }
        __syncthreads();
        pred = s_pred;
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_gdn_state_replay_batched(const void* qkv, const void* a_proj, const void* b_proj,
                                     const void* conv_w, const void* a_log, const void* dt_bias,
                                     void* conv_base, void* ssm_base,
                                     const void* slot_ids, const void* slot_row_off, const void* slot_acc_len,
                                     int32_t n_slots, int32_t num_gdn_layers, int32_t gdn_layer,
                                     uint32_t flags, void* stream) {
    if (!qkv || !a_proj || !b_proj || !conv_w || !a_log || !dt_bias ||
        !conv_base || !ssm_base || !slot_ids || !slot_row_off || !slot_acc_len ||
        n_slots <= 0 || num_gdn_layers <= 0) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool ssm16 = (flags & (Q4G_FLAG_SSM_FP16 | Q4G_FLAG_SSM_BF16 | Q4G_FLAG_SSM_BF16_P10)) != 0u;

    // Coalesce sequential 0..(num_gdn_layers-1) calls into 2 fused all-layer launches (state replay + conv shift)
    // replacing 60 serial per-layer launches in commit_gdn_graph and eager multi-slot commits!
    static thread_local GdnReplayPtrs32 tl_ptrs;
    static thread_local int32_t tl_next_layer = 0;
    static thread_local int32_t tl_num_layers = 0;
    static thread_local int32_t tl_n_slots = 0;
    static thread_local uint32_t tl_flags = 0;
    static thread_local void* tl_conv_base = nullptr;
    static thread_local void* tl_ssm_base = nullptr;
    static thread_local const void* tl_slot_ids = nullptr;
    static thread_local const void* tl_slot_row_off = nullptr;
    static thread_local const void* tl_slot_acc_len = nullptr;
    static thread_local void* tl_stream = nullptr;

    if (num_gdn_layers > 1 && num_gdn_layers <= 32) {
        if (gdn_layer == 0) {
            tl_next_layer = 0;
            tl_num_layers = num_gdn_layers;
            tl_n_slots = n_slots;
            tl_flags = flags;
            tl_conv_base = conv_base;
            tl_ssm_base = ssm_base;
            tl_slot_ids = slot_ids;
            tl_slot_row_off = slot_row_off;
            tl_slot_acc_len = slot_acc_len;
            tl_stream = stream;
        }
        if (gdn_layer == tl_next_layer && num_gdn_layers == tl_num_layers &&
            n_slots == tl_n_slots && flags == tl_flags &&
            conv_base == tl_conv_base && ssm_base == tl_ssm_base &&
            slot_ids == tl_slot_ids && slot_row_off == tl_slot_row_off &&
            slot_acc_len == tl_slot_acc_len && stream == tl_stream) {
            tl_ptrs.qkv[gdn_layer]     = static_cast<const __nv_bfloat16*>(qkv);
            tl_ptrs.a_proj[gdn_layer]  = static_cast<const __nv_bfloat16*>(a_proj);
            tl_ptrs.b_proj[gdn_layer]  = static_cast<const __nv_bfloat16*>(b_proj);
            tl_ptrs.conv_w[gdn_layer]  = static_cast<const __nv_bfloat16*>(conv_w);
            tl_ptrs.a_log[gdn_layer]   = static_cast<const float*>(a_log);
            tl_ptrs.dt_bias[gdn_layer] = static_cast<const float*>(dt_bias);
            tl_next_layer = gdn_layer + 1;
            if (tl_next_layer < num_gdn_layers) {
                return 0;
            }
            tl_next_layer = 0;
            const unsigned nz = static_cast<unsigned>(num_gdn_layers * n_slots);
            int32_t rc = 0;
            if (ssm16) {
                rc = q4g_launch_pdl(
                    k_gdn_state_replay_all_layers<4, true>, dim3(8, 32, nz), dim3(128), 0, st, flags,
                    tl_ptrs, static_cast<__nv_bfloat16*>(conv_base), static_cast<float*>(ssm_base),
                    static_cast<const int32_t*>(slot_ids), static_cast<const int32_t*>(slot_row_off),
                    static_cast<const int32_t*>(slot_acc_len), n_slots, num_gdn_layers, flags);
            } else {
                rc = q4g_launch_pdl(
                    k_gdn_state_replay_all_layers<4, false>, dim3(8, 32, nz), dim3(128), 0, st, flags,
                    tl_ptrs, static_cast<__nv_bfloat16*>(conv_base), static_cast<float*>(ssm_base),
                    static_cast<const int32_t*>(slot_ids), static_cast<const int32_t*>(slot_row_off),
                    static_cast<const int32_t*>(slot_acc_len), n_slots, num_gdn_layers, flags);
            }
            if (rc != 0) return rc;
            return q4g_launch_pdl(
                k_gdn_conv_shift_all_layers, dim3(32, nz), dim3(256), 0, st, flags,
                tl_ptrs, static_cast<__nv_bfloat16*>(conv_base),
                static_cast<const int32_t*>(slot_ids), static_cast<const int32_t*>(slot_row_off),
                static_cast<const int32_t*>(slot_acc_len), n_slots, num_gdn_layers, 8192);
        }
        tl_next_layer = 0;
    }

    int32_t rc = 0;
    if (ssm16) {
        rc = q4g_launch_pdl(
            k_gdn_state_replay_batched<4, true>, dim3(8, 32, static_cast<unsigned>(n_slots)), dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_base),
            static_cast<float*>(ssm_base),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(slot_row_off),
            static_cast<const int32_t*>(slot_acc_len),
            n_slots, num_gdn_layers, gdn_layer, flags);
    } else {
        rc = q4g_launch_pdl(
            k_gdn_state_replay_batched<4, false>, dim3(8, 32, static_cast<unsigned>(n_slots)), dim3(128), 0, st, flags,
            static_cast<const __nv_bfloat16*>(qkv),
            static_cast<const __nv_bfloat16*>(a_proj),
            static_cast<const __nv_bfloat16*>(b_proj),
            static_cast<const __nv_bfloat16*>(conv_w),
            static_cast<const float*>(a_log),
            static_cast<const float*>(dt_bias),
            static_cast<__nv_bfloat16*>(conv_base),
            static_cast<float*>(ssm_base),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(slot_row_off),
            static_cast<const int32_t*>(slot_acc_len),
            n_slots, num_gdn_layers, gdn_layer, flags);
    }
    if (rc != 0) return rc;
    return q4g_launch_pdl(
        k_gdn_conv_shift_batched, dim3(32, static_cast<unsigned>(n_slots)), dim3(256), 0, st, flags,
        static_cast<const __nv_bfloat16*>(qkv),
        static_cast<__nv_bfloat16*>(conv_base),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const int32_t*>(slot_row_off),
        static_cast<const int32_t*>(slot_acc_len),
        n_slots, num_gdn_layers, gdn_layer, 8192, 0);
}

int32_t q4g_ple_conv_replay_batched(const void* gated_key, void* conv_state_base,
                                    const void* slot_ids, const void* slot_row_off, const void* slot_acc_len,
                                    int32_t n_slots, int32_t ch, void* stream) {
    if (!gated_key || !conv_state_base || !slot_ids || !slot_row_off || !slot_acc_len ||
        n_slots <= 0 || ch <= 0) return -2;
    k_ple_conv_replay_batched<<<dim3(static_cast<unsigned>((ch + 255) / 256), static_cast<unsigned>(n_slots)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gated_key),
        static_cast<__nv_bfloat16*>(conv_state_base),
        static_cast<const int32_t*>(slot_ids),
        static_cast<const int32_t*>(slot_row_off),
        static_cast<const int32_t*>(slot_acc_len),
        n_slots, ch);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_qk_norm_rope_batched(const void* norm_w, void* x_inout, const void* pos_ids,
                                         int32_t m, int32_t n_heads, int32_t hd,
                                         float rope_theta, float eps, void* stream) {
    if (!norm_w || !x_inout || !pos_ids || m <= 0 || n_heads <= 0 || hd != 128) return -2;
    k_dflash2_qk_norm_rope_batched<<<dim3(static_cast<unsigned>(n_heads), static_cast<unsigned>(m)), dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(norm_w),
        static_cast<__nv_bfloat16*>(x_inout),
        static_cast<const int32_t*>(pos_ids),
        m, n_heads, hd, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_ring_scatter_batched(const void* k_in, const void* v_in,
                                         void* ring_k_base, void* ring_v_base,
                                         const void* row_slot, const void* pos_ids,
                                         int32_t m, int32_t kv_width, int32_t ring_slots,
                                         int32_t num_layers, int32_t layer, int32_t ring_rows, void* stream) {
    if (!k_in || !v_in || !ring_k_base || !ring_v_base || !row_slot || !pos_ids ||
        m <= 0 || kv_width <= 0 || ring_slots <= 0 || num_layers <= 0 || ring_rows <= 0) return -2;
    k_dflash2_ring_scatter_batched<<<dim3(static_cast<unsigned>((kv_width + 255) / 256), static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(k_in),
        static_cast<const __nv_bfloat16*>(v_in),
        static_cast<__nv_bfloat16*>(ring_k_base),
        static_cast<__nv_bfloat16*>(ring_v_base),
        static_cast<const int32_t*>(row_slot),
        static_cast<const int32_t*>(pos_ids),
        m, kv_width, ring_slots, num_layers, layer, ring_rows);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_block_attn_batched(const void* q, const void* kb, const void* vb,
                                       const void* ring_k_base, const void* ring_v_base,
                                       const void* slot_ids, const void* ring_begins, const void* ring_ends,
                                       void* out, int32_t n_slots, int32_t block_rows,
                                       int32_t nq, int32_t nkv, int32_t hd,
                                       int32_t ring_slots, int32_t num_layers, int32_t layer,
                                       int32_t ring_rows, int32_t window, float scale, void* stream) {
    if (!q || !kb || !vb || !ring_k_base || !ring_v_base || !slot_ids || !ring_begins || !ring_ends || !out ||
        n_slots <= 0 || block_rows <= 0 || hd != 128) return -2;
    if (nkv > 0 && nq == nkv * 8) {
        k_dflash2_block_attn_batched_gqa8<<<dim3(static_cast<unsigned>(nkv), static_cast<unsigned>(n_slots * block_rows)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(kb),
            static_cast<const __nv_bfloat16*>(vb),
            static_cast<const __nv_bfloat16*>(ring_k_base),
            static_cast<const __nv_bfloat16*>(ring_v_base),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(ring_begins),
            static_cast<const int32_t*>(ring_ends),
            static_cast<__nv_bfloat16*>(out),
            n_slots, block_rows, nq, nkv, hd, ring_slots, num_layers, layer, ring_rows, window, scale);
    } else {
        k_dflash2_block_attn_batched<<<dim3(static_cast<unsigned>(nq), static_cast<unsigned>(n_slots * block_rows)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(kb),
            static_cast<const __nv_bfloat16*>(vb),
            static_cast<const __nv_bfloat16*>(ring_k_base),
            static_cast<const __nv_bfloat16*>(ring_v_base),
            static_cast<const int32_t*>(slot_ids),
            static_cast<const int32_t*>(ring_begins),
            static_cast<const int32_t*>(ring_ends),
            static_cast<__nv_bfloat16*>(out),
            n_slots, block_rows, nq, nkv, hd, ring_slots, num_layers, layer, ring_rows, window, scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_gather_masks(const void* src, void* dst,
                                 int32_t n_slots, int32_t block_rows, int32_t k_drafts, int32_t d, void* stream) {
    if (!src || !dst || n_slots <= 0 || block_rows <= 1 || k_drafts <= 0 || d <= 0) return -2;
    k_dflash2_gather_masks<<<dim3(static_cast<unsigned>((d + 255) / 256), static_cast<unsigned>(n_slots * k_drafts)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src),
        static_cast<__nv_bfloat16*>(dst),
        n_slots, block_rows, k_drafts, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_selector_walk_batched(const void* logits_f32, const void* gate_bf16,
                                          const void* pred_cb_bf16, const void* succ_cb_bf16,
                                          const void* anchor_tokens, const void* ids_map_opt, void* scratch_buf,
                                          void* out_tokens_i32, void* out_scores_f32,
                                          int32_t n_slots, int32_t k_drafts, int32_t v_logits,
                                          int32_t full_vocab, int32_t rank, void* stream) {
    if (!logits_f32 || !gate_bf16 || !pred_cb_bf16 || !succ_cb_bf16 || !anchor_tokens || !scratch_buf || !out_tokens_i32)
        return -2;
    if (n_slots <= 0 || k_drafts <= 0 || v_logits <= 0 || full_vocab <= 0 || rank <= 0 || rank > 256 || (rank & 7))
        return -2;
    const int total_rows = n_slots * k_drafts;
    const int nblocks = 128;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    size_t part_elems = static_cast<size_t>(total_rows) * nblocks * 16;
    size_t top_elems  = static_cast<size_t>(total_rows) * 16;
    float* p_val   = static_cast<float*>(scratch_buf);
    int32_t* p_idx = reinterpret_cast<int32_t*>(p_val + part_elems);
    float* unary   = reinterpret_cast<float*>(p_idx + part_elems);
    int32_t* cands = reinterpret_cast<int32_t*>(unary + top_elems);

    k_topk16_f32_stage1<<<dim3(static_cast<unsigned>(nblocks), static_cast<unsigned>(total_rows)), dim3(256), 0, st>>>(
        static_cast<const float*>(logits_f32), p_val, p_idx, total_rows, v_logits, nblocks);
    k_topk16_f32_stage2<<<dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, st>>>(
        p_val, p_idx, unary, cands, total_rows, nblocks);
    k_dflash2_selector_walk_batched<<<dim3(static_cast<unsigned>(n_slots)), dim3(256), 0, st>>>(
        unary, cands,
        static_cast<const int32_t*>(ids_map_opt),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(pred_cb_bf16),
        static_cast<const __nv_bfloat16*>(succ_cb_bf16),
        static_cast<const int32_t*>(anchor_tokens),
        static_cast<int32_t*>(out_tokens_i32),
        static_cast<float*>(out_scores_f32),
        n_slots, k_drafts, full_vocab, rank);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"

namespace q4g {

// ============================================================================
// 20. Sprint 4 Kernels:
//     (A) 64K Frequency-Ordered Shadow Head Compaction (1 launch at load, <0.6 ms)
//     (B) Wide-M FP16 Tensor Core 4-bit Shadow Head GEMM (BM=64, BN=64, BK=64 -> ~0.45 ms @ M=64!)
//     (C) Exact EXL3-6b (K2=12, mul1) FP16 Tensor Core Prefill GEMM (out_proj/o_proj 4096->2048)
//         Zero E4M3 quantization -> preserves 0.0205 KL while cutting 4K chunk by ~120 ms!
// ============================================================================
__global__ void __launch_bounds__(128)
k_head_compact_shortlist_4bit(const uint32_t* __restrict__ q4_w_src,
                              const half* __restrict__ q4_sc_src,
                              const half* __restrict__ q4_zr_src,
                              const int32_t* __restrict__ ids_dev,
                              uint32_t* __restrict__ q4_w_dst,
                              half* __restrict__ q4_sc_dst,
                              half* __restrict__ q4_zr_dst,
                              int v_full, int v_sl, int kg) {
    const int blk_sl = static_cast<int>(blockIdx.x);
    const int g_idx  = static_cast<int>(blockIdx.y);
    if (blk_sl >= (v_sl >> 6) || g_idx >= kg) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = warp * 16 + (lane >> 1);
    const int half_k = lane & 1;

    const int32_t tok_raw = __ldg(ids_dev + blk_sl * 64 + col);
    const int32_t tok = (tok_raw >= 0 && tok_raw < v_full) ? tok_raw : 0;
    const int src_blk = tok >> 6;
    const int src_col = tok & 63;

    const size_t src_tile = static_cast<size_t>(src_blk) * kg + g_idx;
    const size_t dst_tile = static_cast<size_t>(blk_sl) * kg + g_idx;

    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(
        q4_w_src + (src_tile * 64 + src_col) * 8 + half_k * 4));
    *reinterpret_cast<uint4*>(
        q4_w_dst + (dst_tile * 64 + col) * 8 + half_k * 4) = w4;
    if (half_k == 0) {
        q4_sc_dst[dst_tile * 64 + col] = __ldg(q4_sc_src + src_tile * 64 + src_col);
        q4_zr_dst[dst_tile * 64 + col] = __ldg(q4_zr_src + src_tile * 64 + src_col);
    }
}

__global__ void __launch_bounds__(128, 3)
k_head_shadow_tc_64x64_f32_logits(const __nv_bfloat16* __restrict__ x,
                                  const uint32_t* __restrict__ q4_w,
                                  const half* __restrict__ q4_sc,
                                  const half* __restrict__ q4_zr,
                                  float* __restrict__ logits_f32_out,
                                  int m, int v, int k, uint32_t flags) {
    const int blk = static_cast<int>(blockIdx.x);
    const int r0  = static_cast<int>(blockIdx.y) * 64;
    const int nb  = v >> 6;
    if (blk >= nb || r0 >= m) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = k >> 6;
    const int col_in_blk = warp * 16 + (lane >> 1);
    const int half_k     = lane & 1;

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(16) half x_s[64][72];
    __shared__ __align__(16) half w_s[64][72];

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    for (int g_idx = 0; g_idx < kg; ++g_idx) {
        const int g_k = g_idx * 64;
        // Stage X[64][64] (512 uint4 loads -> 4/thread)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int xr = idx >> 3;
            const int xk = (idx & 7) * 8;
            if (r0 + xr < m) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(r0 + xr) * k + g_k + xk));
                const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
                uint32_t hraw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                    const half2 h2 = __floats2half2_rn(
                        fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                        fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                    hraw[j] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                *reinterpret_cast<uint4*>(&x_s[xr][xk]) = make_uint4(hraw[0], hraw[1], hraw[2], hraw[3]);
            } else {
                *reinterpret_cast<uint4*>(&x_s[xr][xk]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Dequantize W[64][64] (128 threads = 64 cols x 2 halves of 32 nibbles)
        const size_t tile_idx = static_cast<size_t>(blk) * kg + g_idx;
        const uint32_t* wp = q4_w + (tile_idx * 64 + col_in_blk) * 8 + half_k * 4;
        const uint4 w4 = (flags & Q4G_FLAG_EVICT) ? ld_v4_evict(wp, pol)
                                                  : __ldg(reinterpret_cast<const uint4*>(wp));
        const float sc = __half2float(__ldg(q4_sc + tile_idx * 64 + col_in_blk));
        const float zr = __half2float(__ldg(q4_zr + tile_idx * 64 + col_in_blk));
        const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
        const int k_loc = half_k * 32;
#pragma unroll
        for (int pw = 0; pw < 4; ++pw) {
            uint32_t nibs = ww[pw];
            uint32_t hraw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = __fmaf_rn(static_cast<float>(nibs & 0xFu), sc, zr);
                nibs >>= 4;
                const float v1 = __fmaf_rn(static_cast<float>(nibs & 0xFu), sc, zr);
                nibs >>= 4;
                const half2 h2 = __floats2half2_rn(v0, v1);
                hraw[j] = *reinterpret_cast<const uint32_t*>(&h2);
            }
            *reinterpret_cast<uint4*>(&w_s[col_in_blk][k_loc + pw * 8]) = make_uint4(hraw[0], hraw[1], hraw[2], hraw[3]);
        }
        __syncthreads();

        const int rw = warp * 16;
#pragma unroll
        for (int ki = 0; ki < 64; ki += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g][ki + 2 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g + 8][ki + 2 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g][ki + 2 * t + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g + 8][ki + 2 * t + 8]);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int nb8 = ni * 8;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&w_s[nb8 + g][ki + 2 * t]);
                b[1] = *reinterpret_cast<const uint32_t*>(&w_s[nb8 + g][ki + 2 * t + 8]);
                mma_f16_m16n8k16_g(acc[ni], a, b);
            }
        }
        __syncthreads();
    }

    const int row0 = r0 + warp * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = blk * 64 + ni * 8 + 2 * t;
        if (row0 < m) {
            logits_f32_out[static_cast<size_t>(row0) * v + col]     = acc[ni][0];
            logits_f32_out[static_cast<size_t>(row0) * v + col + 1] = acc[ni][1];
        }
        if (row1 < m) {
            logits_f32_out[static_cast<size_t>(row1) * v + col]     = acc[ni][2];
            logits_f32_out[static_cast<size_t>(row1) * v + col + 1] = acc[ni][3];
        }
    }
}

__global__ void __launch_bounds__(256, 3)
k_head_shadow_tc_128x64_f32_logits(const __nv_bfloat16* __restrict__ x,
                                   const uint32_t* __restrict__ q4_w,
                                   const half* __restrict__ q4_sc,
                                   const half* __restrict__ q4_zr,
                                   float* __restrict__ logits_f32_out,
                                   int m, int v, int k, uint32_t flags) {
    const int blk = static_cast<int>(blockIdx.x);
    const int nb  = v >> 6;
    if (blk >= nb || m <= 0) return;
    pdl_launch();

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> 8 M-warps x 16 rows = 128 rows in 1 CTA (1.0x weight reads!)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = k >> 6;
    const int col_in_blk = tid >> 2;  // 0..63
    const int q_k        = tid & 3;   // 0..3 -> 16 nibbles (2 u32) per thread

    const uint64_t pol = (flags & Q4G_FLAG_EVICT) ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(16) half x_s[128][72];  // 18,432 B
    __shared__ __align__(16) half w_s[64][72];   //  9,216 B -> 27,648 B total (3 CTAs/SM)

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    for (int g_idx = 0; g_idx < kg; ++g_idx) {
        const int g_k = g_idx * 64;
        // Stage X[128][64] (1024 uint4 loads -> 4/thread)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int xr = idx >> 3;
            const int xk = (idx & 7) * 8;
            if (xr < m) {
                const uint4 xu = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(xr) * k + g_k + xk));
                const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
                uint32_t hraw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                    const half2 h2 = __floats2half2_rn(
                        fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                        fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                    hraw[j] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                *reinterpret_cast<uint4*>(&x_s[xr][xk]) = make_uint4(hraw[0], hraw[1], hraw[2], hraw[3]);
            } else {
                *reinterpret_cast<uint4*>(&x_s[xr][xk]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Dequantize W[64][64] (256 threads = 64 cols x 4 quarters of 16 nibbles)
        const size_t tile_idx = static_cast<size_t>(blk) * kg + g_idx;
        const uint32_t* wp = q4_w + (tile_idx * 64 + col_in_blk) * 8 + q_k * 2;
        const uint2 w2 = (flags & Q4G_FLAG_EVICT) ? ld_v2_evict(wp, pol)
                                                  : __ldg(reinterpret_cast<const uint2*>(wp));
        const float sc = __half2float(__ldg(q4_sc + tile_idx * 64 + col_in_blk));
        const float zr = __half2float(__ldg(q4_zr + tile_idx * 64 + col_in_blk));
        const uint32_t ww[2] = {w2.x, w2.y};
        const int k_loc = q_k * 16;
#pragma unroll
        for (int pw = 0; pw < 2; ++pw) {
            uint32_t nibs = ww[pw];
            uint32_t hraw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = __fmaf_rn(static_cast<float>(nibs & 0xFu), sc, zr);
                nibs >>= 4;
                const float v1 = __fmaf_rn(static_cast<float>(nibs & 0xFu), sc, zr);
                nibs >>= 4;
                const half2 h2 = __floats2half2_rn(v0, v1);
                hraw[j] = *reinterpret_cast<const uint32_t*>(&h2);
            }
            *reinterpret_cast<uint4*>(&w_s[col_in_blk][k_loc + pw * 8]) = make_uint4(hraw[0], hraw[1], hraw[2], hraw[3]);
        }
        __syncthreads();

        const int rw = warp * 16;
#pragma unroll
        for (int ki = 0; ki < 64; ki += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g][ki + 2 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g + 8][ki + 2 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g][ki + 2 * t + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&x_s[rw + g + 8][ki + 2 * t + 8]);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int nb8 = ni * 8;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&w_s[nb8 + g][ki + 2 * t]);
                b[1] = *reinterpret_cast<const uint32_t*>(&w_s[nb8 + g][ki + 2 * t + 8]);
                mma_f16_m16n8k16_g(acc[ni], a, b);
            }
        }
        __syncthreads();
    }

    const int row0 = warp * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = blk * 64 + ni * 8 + 2 * t;
        if (row0 < m) {
            logits_f32_out[static_cast<size_t>(row0) * v + col]     = acc[ni][0];
            logits_f32_out[static_cast<size_t>(row0) * v + col + 1] = acc[ni][1];
        }
        if (row1 < m) {
            logits_f32_out[static_cast<size_t>(row1) * v + col]     = acc[ni][2];
            logits_f32_out[static_cast<size_t>(row1) * v + col + 1] = acc[ni][3];
        }
    }
}

__device__ __forceinline__ void exl3_sh_decode_k2_12_mul1(const uint32_t* tile_smem, int lane,
                                                           uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    // 1.5 LDS.32 (48 unique reads/warp, ZERO %48 branches) + 2 __shfl_sync + 2 SHF.L
    const int half_l = lane >> 1;
    const int odd    = lane & 1;
    const uint32_t a = tile_smem[half_l * 3 + (odd << 1)];
    const uint32_t b = odd ? 0u : tile_smem[half_l * 3 + 1];
    const uint32_t prev_a = __shfl_sync(0xffffffffu, a, (lane + 31) & 31);
    const uint32_t prev_b = __shfl_sync(0xffffffffu, b, lane ^ 1);
    const uint32_t w0 = odd ? prev_b : prev_a;
    const uint32_t w1 = a;
    const uint32_t w2 = b;
    const int off = odd ? 6 : 22;
    const uint32_t hi  = __funnelshift_l(w1, w0, off);
    const uint32_t mid = __funnelshift_l(w2, w1, off);

    b0[0] = exl3_mul1_decode2_g((hi >> 16) & 0xffffu, (hi >> 10) & 0xffffu);
    b0[1] = exl3_mul1_decode2_g((hi >>  4) & 0xffffu, __funnelshift_l(mid, hi, 18) >> 16);
    b1[0] = exl3_mul1_decode2_g(__funnelshift_l(mid, hi, 24) >> 16, __funnelshift_l(mid, hi, 30) >> 16);
    b1[1] = exl3_mul1_decode2_g((mid >> 12) & 0xffffu, (mid >> 6) & 0xffffu);
}

__global__ void __launch_bounds__(128)
k_exl3_fwht_x_fp16(const __nv_bfloat16* __restrict__ x,
                   const half* __restrict__ suh,
                   half* __restrict__ xh_out,
                   int m, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int ks   = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.y) * 4 + warp;
    if (ks >= (k >> 7) || row >= m) return;

    const int kb = ks * 128 + 4 * lane;
    const uint2 xu = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * k + kb));
    const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + kb));
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
    const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
    float xv[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
    fwht128_g(xv, lane);
    const half2 ha = __floats2half2_rn(
        fminf(fmaxf(xv[0] * HAD_SCALE, -65504.0f), 65504.0f),
        fminf(fmaxf(xv[1] * HAD_SCALE, -65504.0f), 65504.0f));
    const half2 hb = __floats2half2_rn(
        fminf(fmaxf(xv[2] * HAD_SCALE, -65504.0f), 65504.0f),
        fminf(fmaxf(xv[3] * HAD_SCALE, -65504.0f), 65504.0f));
    uint2 ho;
    ho.x = *reinterpret_cast<const uint32_t*>(&ha);
    ho.y = *reinterpret_cast<const uint32_t*>(&hb);
    *reinterpret_cast<uint2*>(xh_out + static_cast<size_t>(row) * k + kb) = ho;
}

__global__ void __launch_bounds__(256)
k_ssm_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n_elems) {
    const int i = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (i + 3 >= n_elems) return;
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(src + i));
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    *reinterpret_cast<float4*>(dst + i) = make_float4(a.x, a.y, b.x, b.y);
}

__global__ void __launch_bounds__(256)
k_ssm_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n_elems) {
    const int i = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (i + 3 >= n_elems) return;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src + i));
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(dst + i) = u;
}

template <int K2>
__device__ __forceinline__ void exl3_sh_decode_mul1_dispatch(const uint32_t* tile_smem, int lane,
                                                              uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    if constexpr (K2 == 12) {
        exl3_sh_decode_k2_12_mul1(tile_smem, lane, b0, b1);
    } else {
        exl3_sh_decode_k2_8_mul1(tile_smem, lane, b0, b1);
    }
}

template <int K2>
__global__ void __launch_bounds__(128, 3)
k_exl3_prefill_tc_bm32(const half* __restrict__ xh,
                       const uint32_t* __restrict__ trellis,
                       const half* __restrict__ svh,
                       __nv_bfloat16* __restrict__ y_out,
                       int m, int n, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_P = 2 * TW;

    const int nb = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * 32;
    if (nb >= (n >> 7) || r0 >= m) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int w_row = warp >> 1;   // 0..1 -> 16 rows each
    const int w_col = warp & 1;    // 0..1 -> 4 EXL3 16-col tiles (64 cols) each

    __shared__ union {
        struct {
            __align__(16) half xh[32][40];
            __align__(16) uint32_t tr[2][8][TW];
        } ml;
        __align__(16) float ep[32][128];
    } sm;

    float acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* nb_base = trellis + static_cast<size_t>(nb) * 8 * TW;
    const int k_tiles = k >> 4;
    const int xr = tid >> 2;
    const int xk = (tid & 3) * 8;

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 2) {
        if (r0 + xr < m) {
            *reinterpret_cast<uint4*>(&sm.ml.xh[xr][xk]) =
                __ldg(reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r0 + xr) * k + kt0 * 16 + xk));
        } else {
            *reinterpret_cast<uint4*>(&sm.ml.xh[xr][xk]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < V4_PER_P) {
            const uint32_t* src0 = nb_base + static_cast<size_t>(kt0) * stride_k + tid * 4;
            *reinterpret_cast<uint4*>(&sm.ml.tr[0][0][0] + tid * 4) =
                __ldg(reinterpret_cast<const uint4*>(src0));
            const uint32_t* src1 = nb_base + static_cast<size_t>(kt0 + 1) * stride_k + tid * 4;
            *reinterpret_cast<uint4*>(&sm.ml.tr[1][0][0] + tid * 4) =
                __ldg(reinterpret_cast<const uint4*>(src1));
        }
        __syncthreads();

        const int row_off = w_row * 16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k_off = p * 16;
            uint32_t af[4];
            af[0] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_off + g][k_off + 2 * t]);
            af[1] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_off + g + 8][k_off + 2 * t]);
            af[2] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_off + g][k_off + 2 * t + 8]);
            af[3] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_off + g + 8][k_off + 2 * t + 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t b0[2], b1[2];
                exl3_sh_decode_mul1_dispatch<K2>(sm.ml.tr[p][w_col * 4 + i], lane, b0, b1);
                mma_f16_m16n8k16_g(acc[i][0], af, b0);
                mma_f16_m16n8k16_g(acc[i][1], af, b1);
            }
        }
        __syncthreads();
    }

    const int er0 = w_row * 16 + g;
    const int er1 = er0 + 8;
    const int ec0 = w_col * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = ec0 + i * 16 + 2 * t;
        sm.ep[er0][c]     = acc[i][0][0];
        sm.ep[er0][c + 1] = acc[i][0][1];
        sm.ep[er0][c + 8] = acc[i][1][0];
        sm.ep[er0][c + 9] = acc[i][1][1];
        sm.ep[er1][c]     = acc[i][0][2];
        sm.ep[er1][c + 1] = acc[i][0][3];
        sm.ep[er1][c + 8] = acc[i][1][2];
        sm.ep[er1][c + 9] = acc[i][1][3];
    }
    __syncthreads();

    const int col0 = nb * 128;
    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + col0 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const float sv0 = HAD_SCALE * sva.x;
    const float sv1 = HAD_SCALE * sva.y;
    const float sv2 = HAD_SCALE * svb.x;
    const float sv3 = HAD_SCALE * svb.y;

    for (int rr = 0; rr < 8; ++rr) {
        const int r = warp * 8 + rr;
        if (r0 + r < m) {
            const float4 u = *reinterpret_cast<const float4*>(&sm.ep[r][4 * lane]);
            float fv[4] = {u.x, u.y, u.z, u.w};
            fwht128_g(fv, lane);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv[0] * sv0, fv[1] * sv1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv[2] * sv2, fv[3] * sv3);
            uint2 bo;
            bo.x = *reinterpret_cast<const uint32_t*>(&b0);
            bo.y = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(r0 + r) * n + col0 + 4 * lane) = bo;
        }
    }
}

// High-throughput BM=64, BN=128, BK=32 exact EXL3 (K2=8 or K2=12, mul1) FP16 Tensor Core GEMM:
// 256 threads (2 warps M x 4 warps N), each warp computes 32 rows x 32 cols so EVERY decoded EXL3
// trellis tile is reused across 2 M16 tiles (halving trellis dequant ALU & global weight traffic),
// while phased 16 KiB epilogue SMEM preserves full occupancy with 0 B register spills!
template <int K2>
__global__ void __launch_bounds__(256, 2)
k_exl3_prefill_tc_bm64(const half* __restrict__ xh,
                       const uint32_t* __restrict__ trellis,
                       const half* __restrict__ svh,
                       __nv_bfloat16* __restrict__ y_out,
                       int m, int n, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_P = 2 * TW;

    const int nb = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * 64;
    if (nb >= (n >> 7) || r0 >= m) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;    // 0..7
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int w_row = warp >> 2;   // 0..1 -> 32 rows each (2 x M16)
    const int w_col = warp & 3;    // 0..3 -> 2 EXL3 16-col tiles (32 cols) each

    __shared__ union {
        struct {
            __align__(16) half xh[64][40];
            __align__(16) uint32_t tr[2][8][TW];
        } ml;
        __align__(16) float ep[32][128];
    } sm;

    float acc[2][2][2][4];
#pragma unroll
    for (int mr = 0; mr < 2; ++mr)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mr][ni][h][c] = 0.0f;

    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* nb_base = trellis + static_cast<size_t>(nb) * 8 * TW;
    const int k_tiles = k >> 4;
    const int xr = tid >> 2;       // 0..63
    const int xk = (tid & 3) * 8;  // 0, 8, 16, 24

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 2) {
        if (r0 + xr < m) {
            *reinterpret_cast<uint4*>(&sm.ml.xh[xr][xk]) =
                __ldg(reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r0 + xr) * k + kt0 * 16 + xk));
        } else {
            *reinterpret_cast<uint4*>(&sm.ml.xh[xr][xk]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < V4_PER_P) {
            const uint32_t* src0 = nb_base + static_cast<size_t>(kt0) * stride_k + tid * 4;
            *reinterpret_cast<uint4*>(&sm.ml.tr[0][0][0] + tid * 4) =
                __ldg(reinterpret_cast<const uint4*>(src0));
        } else if (tid < 2 * V4_PER_P) {
            const int lt = tid - V4_PER_P;
            const uint32_t* src1 = nb_base + static_cast<size_t>(kt0 + 1) * stride_k + lt * 4;
            *reinterpret_cast<uint4*>(&sm.ml.tr[1][0][0] + lt * 4) =
                __ldg(reinterpret_cast<const uint4*>(src1));
        }
        __syncthreads();

        const int row_base = w_row * 32;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k_off = p * 16;
            uint32_t af0[4], af1[4];
            af0[0] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + g][k_off + 2 * t]);
            af0[1] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + g + 8][k_off + 2 * t]);
            af0[2] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + g][k_off + 2 * t + 8]);
            af0[3] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + g + 8][k_off + 2 * t + 8]);
            af1[0] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + 16 + g][k_off + 2 * t]);
            af1[1] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + 16 + g + 8][k_off + 2 * t]);
            af1[2] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + 16 + g][k_off + 2 * t + 8]);
            af1[3] = *reinterpret_cast<const uint32_t*>(&sm.ml.xh[row_base + 16 + g + 8][k_off + 2 * t + 8]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                uint32_t b0[2], b1[2];
                exl3_sh_decode_mul1_dispatch<K2>(sm.ml.tr[p][w_col * 2 + ni], lane, b0, b1);
                mma_f16_m16n8k16_g(acc[0][ni][0], af0, b0);
                mma_f16_m16n8k16_g(acc[0][ni][1], af0, b1);
                mma_f16_m16n8k16_g(acc[1][ni][0], af1, b0);
                mma_f16_m16n8k16_g(acc[1][ni][1], af1, b1);
            }
        }
        __syncthreads();
    }

    const int col0 = nb * 128;
    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + col0 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const float sv0 = HAD_SCALE * sva.x;
    const float sv1 = HAD_SCALE * sva.y;
    const float sv2 = HAD_SCALE * svb.x;
    const float sv3 = HAD_SCALE * svb.y;

    const int ec0 = w_col * 32;
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        if (w_row == ph) {
#pragma unroll
            for (int mr = 0; mr < 2; ++mr) {
                const int er0 = mr * 16 + g;
                const int er1 = er0 + 8;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c = ec0 + ni * 16 + 2 * t;
                    sm.ep[er0][c]     = acc[mr][ni][0][0];
                    sm.ep[er0][c + 1] = acc[mr][ni][0][1];
                    sm.ep[er0][c + 8] = acc[mr][ni][1][0];
                    sm.ep[er0][c + 9] = acc[mr][ni][1][1];
                    sm.ep[er1][c]     = acc[mr][ni][0][2];
                    sm.ep[er1][c + 1] = acc[mr][ni][0][3];
                    sm.ep[er1][c + 8] = acc[mr][ni][1][2];
                    sm.ep[er1][c + 9] = acc[mr][ni][1][3];
                }
            }
        }
        __syncthreads();

        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            const int gr = r0 + ph * 32 + r;
            if (gr < m) {
                const float4 u = *reinterpret_cast<const float4*>(&sm.ep[r][4 * lane]);
                float fv[4] = {u.x, u.y, u.z, u.w};
                fwht128_g(fv, lane);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv[0] * sv0, fv[1] * sv1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv[2] * sv2, fv[3] * sv3);
                uint2 bo;
                bo.x = *reinterpret_cast<const uint32_t*>(&b0);
                bo.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(gr) * n + col0 + 4 * lane) = bo;
            }
        }
        if (ph == 0) __syncthreads();
    }
}

__device__ __host__ __forceinline__ int choose_gb10_sk_g(int n, int k) {
    const int nb = n >> 7;
    const int k_supers = k >> 7;
    if (nb >= 96) return 1;
    if (nb == 64 && k_supers >= 6) return 3;
    if (nb == 32 && k_supers >= 6) return 6;
    if (nb == 16 && k_supers >= 12) return 12;
    if (nb == 16 && k_supers >= 4) return 4;
    if (nb == 4 && k_supers >= 16) return 16;
    if (nb == 4 && k_supers >= 12) return 12;
    if (nb < 48 && k_supers >= 3) {
        int sk = (96 + nb - 1) / nb;
        if (sk > k_supers) sk = k_supers;
        if (sk > 12) sk = 12;
        return sk < 1 ? 1 : sk;
    }
    return 1;
}

// Single-read 0-ULP batch-invariant BN=32 split-K exact EXL3 FP16 Tensor Core GEMM:
// 256 threads = 2 N-tiles (16 cols each) x 4 K-warps (exact wk=0..3 + choose_gb10_sk order!).
// 1.0x trellis reads across M <= 64 (M_TILES=4, 2 CTAs/SM) or M = 65..128 (M_TILES=8), 8 KiB static SMEM,
// ZERO __syncthreads() in K-loop, 256..768 CTAs on GB10, 0 B spills, 24/24 bit-exact SHA-256 parity!
template <int K2, int M_TILES>
__global__ void __launch_bounds__(256, M_TILES <= 4 ? 2 : 1)
k_exl3_dense_tc_det_split_bn32(const half* __restrict__ xh,
                               const uint32_t* __restrict__ trellis,
                               float* __restrict__ split_part,
                               int m_loc, int n, int k, int sk) {
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_1T = TW >> 2;  // 8 (K2=8) or 12 (K2=12) uint4s

    const int n32   = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (n32 >= (n >> 5) || split >= sk || m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int ni   = warp >> 2;  // 0..1 -> 16 cols (1 EXL3 tile)
    const int wk   = warp & 3;   // 0..3 -> exact 4 K-warps
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __align__(16) uint32_t tr[4][2][TW];   // <= 1,536 B
        __align__(16) float red[4][16][32];    //  8,192 B
    } sm;

    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* n32_base = trellis + static_cast<size_t>(n32 * 2 + ni) * TW;
    const int k_tiles = k >> 4;
    const int kt0 = (k_tiles * split) / sk;
    const int kt1 = (k_tiles * (split + 1)) / sk;

    float acc[M_TILES][2][4];
#pragma unroll
    for (int mr = 0; mr < M_TILES; ++mr)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mr][h][c] = 0.0f;

    uint32_t* my_tr = &sm.tr[wk][ni][0];

#pragma unroll 1
    for (int my_kt = kt0 + wk; my_kt < kt1; my_kt += 4) {
        if (lane < V4_PER_1T) {
            const uint32_t* src = n32_base + static_cast<size_t>(my_kt) * stride_k;
            *reinterpret_cast<uint4*>(my_tr + lane * 4) = __ldg(reinterpret_cast<const uint4*>(src + lane * 4));
        }
        __syncwarp();

        uint32_t b0[2], b1[2];
        exl3_sh_decode_mul1_dispatch<K2>(my_tr, lane, b0, b1);

        const int gk = my_kt * 16 + 2 * t;
#pragma unroll
        for (int mr = 0; mr < M_TILES; ++mr) {
            const int a = mr * 16 + g;
            const int b = a + 8;
            const int ra = (a < m_loc) ? a : (m_loc - 1);
            const int rb = (b < m_loc) ? b : (m_loc - 1);
            uint32_t af[4];
            af[0] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(ra) * k + gk));
            af[1] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(rb) * k + gk));
            af[2] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(ra) * k + gk + 8));
            af[3] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(rb) * k + gk + 8));
            mma_f16_m16n8k16_g(acc[mr][0], af, b0);
            mma_f16_m16n8k16_g(acc[mr][1], af, b1);
        }
        __syncwarp();
    }
    __syncthreads();

    const size_t split_base = static_cast<size_t>(split) * m_loc;
#pragma unroll
    for (int mr = 0; mr < M_TILES; ++mr) {
        const int rb = mr * 16;
        if (rb >= m_loc) break;
        float* dst0 = &sm.red[wk][g][ni * 16];
        float* dst1 = &sm.red[wk][g + 8][ni * 16];
        dst0[2 * t]         = acc[mr][0][0];
        dst0[2 * t + 1]     = acc[mr][0][1];
        dst0[8 + 2 * t]     = acc[mr][1][0];
        dst0[8 + 2 * t + 1] = acc[mr][1][1];
        dst1[2 * t]         = acc[mr][0][2];
        dst1[2 * t + 1]     = acc[mr][0][3];
        dst1[8 + 2 * t]     = acc[mr][1][2];
        dst1[8 + 2 * t + 1] = acc[mr][1][3];
        __syncthreads();

#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int r_loc = hr * 8 + warp;
            if (rb + r_loc < m_loc) {
                float v = 0.0f;
#pragma unroll
                for (int w_id = 0; w_id < 4; ++w_id) {
                    v += sm.red[w_id][r_loc][lane];
                }
                split_part[(split_base + (rb + r_loc)) * n + n32 * 32 + lane] = v;
            }
        }
        if (mr + 1 < M_TILES) __syncthreads();
    }
}

__global__ void __launch_bounds__(128, 4)
k_exl3_dense_split_fwht_epilogue(const float* __restrict__ split_part,
                                 const half* __restrict__ svh,
                                 __nv_bfloat16* __restrict__ y_out,
                                 int r0, int m_loc, int n, int sk) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int nb   = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.y) * 4 + warp;
    if (nb >= (n >> 7) || r >= m_loc) return;

    const int col0 = nb * 128;
    const size_t row_base = static_cast<size_t>(r) * n + col0 + 4 * lane;
    const size_t split_stride = static_cast<size_t>(m_loc) * n;

    float fv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int sp = 0; sp < sk; ++sp) {
        const float4 q = __ldg(reinterpret_cast<const float4*>(
            split_part + static_cast<size_t>(sp) * split_stride + row_base));
        fv[0] += q.x;
        fv[1] += q.y;
        fv[2] += q.z;
        fv[3] += q.w;
    }

    fwht128_g(fv, lane);
    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + col0 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn((fv[0] * HAD_SCALE) * sva.x, (fv[1] * HAD_SCALE) * sva.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn((fv[2] * HAD_SCALE) * svb.x, (fv[3] * HAD_SCALE) * svb.y);
    uint2 bo;
    bo.x = *reinterpret_cast<const uint32_t*>(&b0);
    bo.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(r0 + r) * n + col0 + 4 * lane) = bo;
}

// --- Fused 4-bit/6-bit EXL3 Shared Expert Pipeline for M = 1..64 (0-ULP batch-invariant, full PDL + prefetch + L2::evict_first) ---
__global__ void __launch_bounds__(128, 4)
k_shared_rot_in_pair(const __nv_bfloat16* __restrict__ x,
                     const half* __restrict__ g_suh,
                     const half* __restrict__ u_suh,
                     half* __restrict__ xh_g,
                     half* __restrict__ xh_u,
                     int m, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int ks   = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.y) * 4 + warp;
    if (ks >= (k >> 7) || row >= m) return;

    // x, g_suh, u_suh are all immutable during moe_exl3_down -> compute BOTH rotations BEFORE pdl_wait()!
    const int kb = ks * 128 + 4 * lane;
    const uint2 xu = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * k + kb));
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));

    uint2 ho_g, ho_u;
    {
        const uint2 su = __ldg(reinterpret_cast<const uint2*>(g_suh + kb));
        const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
        const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
        float xv[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
        fwht128_g(xv, lane);
        const half2 ha = __floats2half2_rn(
            fminf(fmaxf(xv[0] * HAD_SCALE, -65504.0f), 65504.0f),
            fminf(fmaxf(xv[1] * HAD_SCALE, -65504.0f), 65504.0f));
        const half2 hb = __floats2half2_rn(
            fminf(fmaxf(xv[2] * HAD_SCALE, -65504.0f), 65504.0f),
            fminf(fmaxf(xv[3] * HAD_SCALE, -65504.0f), 65504.0f));
        ho_g.x = *reinterpret_cast<const uint32_t*>(&ha);
        ho_g.y = *reinterpret_cast<const uint32_t*>(&hb);
    }
    {
        const uint2 su = __ldg(reinterpret_cast<const uint2*>(u_suh + kb));
        const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
        const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
        float xv[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
        fwht128_g(xv, lane);
        const half2 ha = __floats2half2_rn(
            fminf(fmaxf(xv[0] * HAD_SCALE, -65504.0f), 65504.0f),
            fminf(fmaxf(xv[1] * HAD_SCALE, -65504.0f), 65504.0f));
        const half2 hb = __floats2half2_rn(
            fminf(fmaxf(xv[2] * HAD_SCALE, -65504.0f), 65504.0f),
            fminf(fmaxf(xv[3] * HAD_SCALE, -65504.0f), 65504.0f));
        ho_u.x = *reinterpret_cast<const uint32_t*>(&ha);
        ho_u.y = *reinterpret_cast<const uint32_t*>(&hb);
    }

    // Wait for moe_exl3_down to finish using shared scratch before storing xh_g/xh_u!
    pdl_wait();
    *reinterpret_cast<uint2*>(xh_g + static_cast<size_t>(row) * k + kb) = ho_g;
    *reinterpret_cast<uint2*>(xh_u + static_cast<size_t>(row) * k + kb) = ho_u;
    pdl_launch();
}

template <int K2, int M_TILES, bool M8_ONLY>
__global__ void __launch_bounds__(256, (M_TILES <= 1) ? 4 : 2)
k_shared_gu_bn16(const half* __restrict__ xh_g,
                 const uint32_t* __restrict__ g_trellis,
                 const half* __restrict__ xh_u,
                 const uint32_t* __restrict__ u_trellis,
                 float* __restrict__ gu_pre,
                 int m, int inter, int k, uint32_t flags) {
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_1T = TW >> 2;  // 8 (K2=8) or 12 (K2=12)
    constexpr int RED_ROWS = M8_ONLY ? 8 : 16;
    const int n16   = static_cast<int>(blockIdx.x);
    const int is_up = static_cast<int>(blockIdx.y);
    if (n16 >= (inter >> 4) || m <= 0) return;

    const half* xh = is_up ? xh_u : xh_g;
    const uint32_t* tr = is_up ? u_trellis : g_trellis;
    float* out_base = gu_pre + (is_up ? static_cast<size_t>(m) * inter : 0ull);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wk   = tid >> 5;   // 0..7 K-warps
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __align__(16) uint32_t tr[8][TW];
        __align__(16) float red[8][RED_ROWS][16];
    } sm;

    const int64_t stride_k = static_cast<int64_t>(inter >> 4) * TW;
    const uint32_t* col_base = tr + static_cast<size_t>(n16) * TW;
    const int k_tiles = k >> 4;
    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: prefetch first trellis tile BEFORE pdl_wait()!
    uint4 pref_w = make_uint4(0u, 0u, 0u, 0u);
    if (wk < k_tiles && lane < V4_PER_1T) {
        const uint32_t* ptr = col_base + static_cast<size_t>(wk) * stride_k + lane * 4;
        pref_w = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
    }
    pdl_wait();

    constexpr int ACC_C = M8_ONLY ? 2 : 4;
    float acc[M_TILES][2][ACC_C];
#pragma unroll
    for (int mr = 0; mr < M_TILES; ++mr)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < ACC_C; ++c) acc[mr][h][c] = 0.0f;

    uint32_t* my_tr = &sm.tr[wk][0];

#pragma unroll 1
    for (int my_kt = wk; my_kt < k_tiles; my_kt += 8) {
        if (lane < V4_PER_1T) {
            *reinterpret_cast<uint4*>(my_tr + lane * 4) = pref_w;
        }
        const int next_kt = my_kt + 8;
        if (next_kt < k_tiles && lane < V4_PER_1T) {
            const uint32_t* ptr = col_base + static_cast<size_t>(next_kt) * stride_k + lane * 4;
            pref_w = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
        __syncwarp();

        uint32_t b0[2], b1[2];
        exl3_sh_decode_mul1_dispatch<K2>(my_tr, lane, b0, b1);

        const int gk = my_kt * 16 + 2 * t;
        if constexpr (M8_ONLY) {
            const int ra = (g < m) ? g : (m - 1);
            const half* xp = xh + static_cast<size_t>(ra) * k + gk;
            const uint32_t a0 = ld_u32_pdl(xp);
            const uint32_t a2 = ld_u32_pdl(xp + 8);
            mma_f16_m16n8k16_m8_g(acc[0][0], a0, a2, b0);
            mma_f16_m16n8k16_m8_g(acc[0][1], a0, a2, b1);
        } else {
#pragma unroll
            for (int mr = 0; mr < M_TILES; ++mr) {
                const int a = mr * 16 + g;
                const int b = a + 8;
                const int ra = (a < m) ? a : (m - 1);
                const int rb = (b < m) ? b : (m - 1);
                const half* xpa = xh + static_cast<size_t>(ra) * k + gk;
                const half* xpb = xh + static_cast<size_t>(rb) * k + gk;
                uint32_t af[4];
                af[0] = ld_u32_pdl(xpa);
                af[1] = ld_u32_pdl(xpb);
                af[2] = ld_u32_pdl(xpa + 8);
                af[3] = ld_u32_pdl(xpb + 8);
                mma_f16_m16n8k16_g(acc[mr][0], af, b0);
                mma_f16_m16n8k16_g(acc[mr][1], af, b1);
            }
        }
        __syncwarp();
    }
    pdl_launch();
    __syncthreads();

    const int r_loc = tid >> 4;  // 0..15
    const int c_loc = tid & 15;  // 0..15
#pragma unroll
    for (int mr = 0; mr < M_TILES; ++mr) {
        const int rb = mr * 16;
        if (rb >= m) break;
        float* dst0 = &sm.red[wk][g][0];
        dst0[2 * t]         = acc[mr][0][0];
        dst0[2 * t + 1]     = acc[mr][0][1];
        dst0[8 + 2 * t]     = acc[mr][1][0];
        dst0[8 + 2 * t + 1] = acc[mr][1][1];
        if constexpr (!M8_ONLY) {
            float* dst1 = &sm.red[wk][g + 8][0];
            dst1[2 * t]         = acc[mr][0][2];
            dst1[2 * t + 1]     = acc[mr][0][3];
            dst1[8 + 2 * t]     = acc[mr][1][2];
            dst1[8 + 2 * t + 1] = acc[mr][1][3];
        }
        __syncthreads();

        if (r_loc < RED_ROWS && rb + r_loc < m) {
            float v = 0.0f;
#pragma unroll
            for (int w_id = 0; w_id < 8; ++w_id) v += sm.red[w_id][r_loc][c_loc];
            out_base[static_cast<size_t>(rb + r_loc) * inter + n16 * 16 + c_loc] = v;
        }
        if (mr + 1 < M_TILES) __syncthreads();
    }
}

__global__ void __launch_bounds__(128, 4)
k_shared_fwht_swiglu_rot_down(const float* __restrict__ gu_pre,
                              const half* __restrict__ g_svh,
                              const half* __restrict__ u_svh,
                              const half* __restrict__ d_suh,
                              half* __restrict__ xh_down,
                              int m, int inter) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int nb   = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.y) * 4 + warp;
    if (nb >= (inter >> 7) || r >= m) return;

    const int col = nb * 128 + 4 * lane;
    // Prefetch static svh/suh scales BEFORE pdl_wait()!
    const uint2 gsu = __ldg(reinterpret_cast<const uint2*>(g_svh + col));
    const uint2 usu = __ldg(reinterpret_cast<const uint2*>(u_svh + col));
    const uint2 dsu = __ldg(reinterpret_cast<const uint2*>(d_suh + col));
    const float2 gsa = __half22float2(*reinterpret_cast<const half2*>(&gsu.x));
    const float2 gsb = __half22float2(*reinterpret_cast<const half2*>(&gsu.y));
    const float2 usa = __half22float2(*reinterpret_cast<const half2*>(&usu.x));
    const float2 usb = __half22float2(*reinterpret_cast<const half2*>(&usu.y));
    const float2 dsa = __half22float2(*reinterpret_cast<const half2*>(&dsu.x));
    const float2 dsb = __half22float2(*reinterpret_cast<const half2*>(&dsu.y));

    pdl_wait();
    const size_t roff = static_cast<size_t>(r) * inter + col;
    const uint4 gq_u = ld_v4_pdl(gu_pre + roff);
    const uint4 uq_u = ld_v4_pdl(gu_pre + static_cast<size_t>(m) * inter + roff);
    float gv[4] = {__uint_as_float(gq_u.x), __uint_as_float(gq_u.y), __uint_as_float(gq_u.z), __uint_as_float(gq_u.w)};
    float uv[4] = {__uint_as_float(uq_u.x), __uint_as_float(uq_u.y), __uint_as_float(uq_u.z), __uint_as_float(uq_u.w)};
    fwht128_g(gv, lane);
    fwht128_g(uv, lane);

    const float g0 = __bfloat162float(__float2bfloat16_rn((gv[0] * HAD_SCALE) * gsa.x));
    const float g1 = __bfloat162float(__float2bfloat16_rn((gv[1] * HAD_SCALE) * gsa.y));
    const float g2 = __bfloat162float(__float2bfloat16_rn((gv[2] * HAD_SCALE) * gsb.x));
    const float g3 = __bfloat162float(__float2bfloat16_rn((gv[3] * HAD_SCALE) * gsb.y));
    const float u0 = __bfloat162float(__float2bfloat16_rn((uv[0] * HAD_SCALE) * usa.x));
    const float u1 = __bfloat162float(__float2bfloat16_rn((uv[1] * HAD_SCALE) * usa.y));
    const float u2 = __bfloat162float(__float2bfloat16_rn((uv[2] * HAD_SCALE) * usb.x));
    const float u3 = __bfloat162float(__float2bfloat16_rn((uv[3] * HAD_SCALE) * usb.y));

    float hv[4] = {
        __bfloat162float(__float2bfloat16_rn(silu_f32(g0) * u0)) * dsa.x,
        __bfloat162float(__float2bfloat16_rn(silu_f32(g1) * u1)) * dsa.y,
        __bfloat162float(__float2bfloat16_rn(silu_f32(g2) * u2)) * dsb.x,
        __bfloat162float(__float2bfloat16_rn(silu_f32(g3) * u3)) * dsb.y
    };
    fwht128_g(hv, lane);
    const half2 ha = __floats2half2_rn(
        fminf(fmaxf(hv[0] * HAD_SCALE, -65504.0f), 65504.0f),
        fminf(fmaxf(hv[1] * HAD_SCALE, -65504.0f), 65504.0f));
    const half2 hb = __floats2half2_rn(
        fminf(fmaxf(hv[2] * HAD_SCALE, -65504.0f), 65504.0f),
        fminf(fmaxf(hv[3] * HAD_SCALE, -65504.0f), 65504.0f));
    uint2 ho;
    ho.x = *reinterpret_cast<const uint32_t*>(&ha);
    ho.y = *reinterpret_cast<const uint32_t*>(&hb);
    *reinterpret_cast<uint2*>(xh_down + roff) = ho;
    pdl_launch();
}

template <int K2, int M_TILES, bool M8_ONLY>
__global__ void __launch_bounds__(256, (M_TILES <= 1) ? 4 : 2)
k_shared_down_bn32(const half* __restrict__ xh_down,
                   const uint32_t* __restrict__ d_trellis,
                   float* __restrict__ down_pre,
                   int m, int d, int inter, uint32_t flags) {
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_1T = TW >> 2;
    constexpr int RED_ROWS = M8_ONLY ? 8 : 16;

    const int n32 = static_cast<int>(blockIdx.x);
    if (n32 >= (d >> 5) || m <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int ni   = warp >> 2;  // 0..1 -> 16 cols (1 EXL3 tile)
    const int wk   = warp & 3;   // 0..3 -> exact 4 K-warps
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ union {
        __align__(16) uint32_t tr[4][2][TW];
        __align__(16) float red[4][RED_ROWS][32];
    } sm;

    const int64_t stride_k = static_cast<int64_t>(d >> 4) * TW;
    const uint32_t* n32_base = d_trellis + static_cast<size_t>(n32 * 2 + ni) * TW;
    const int k_tiles = inter >> 4;
    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: prefetch first trellis tile BEFORE pdl_wait()!
    uint4 pref_w = make_uint4(0u, 0u, 0u, 0u);
    if (wk < k_tiles && lane < V4_PER_1T) {
        const uint32_t* ptr = n32_base + static_cast<size_t>(wk) * stride_k + lane * 4;
        pref_w = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
    }
    pdl_wait();

    constexpr int ACC_C = M8_ONLY ? 2 : 4;
    float acc[M_TILES][2][ACC_C];
#pragma unroll
    for (int mr = 0; mr < M_TILES; ++mr)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < ACC_C; ++c) acc[mr][h][c] = 0.0f;

    uint32_t* my_tr = &sm.tr[wk][ni][0];

#pragma unroll 1
    for (int my_kt = wk; my_kt < k_tiles; my_kt += 4) {
        if (lane < V4_PER_1T) {
            *reinterpret_cast<uint4*>(my_tr + lane * 4) = pref_w;
        }
        const int next_kt = my_kt + 4;
        if (next_kt < k_tiles && lane < V4_PER_1T) {
            const uint32_t* ptr = n32_base + static_cast<size_t>(next_kt) * stride_k + lane * 4;
            pref_w = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
        __syncwarp();

        uint32_t b0[2], b1[2];
        exl3_sh_decode_mul1_dispatch<K2>(my_tr, lane, b0, b1);

        const int gk = my_kt * 16 + 2 * t;
        if constexpr (M8_ONLY) {
            const int ra = (g < m) ? g : (m - 1);
            const half* xp = xh_down + static_cast<size_t>(ra) * inter + gk;
            const uint32_t a0 = ld_u32_pdl(xp);
            const uint32_t a2 = ld_u32_pdl(xp + 8);
            mma_f16_m16n8k16_m8_g(acc[0][0], a0, a2, b0);
            mma_f16_m16n8k16_m8_g(acc[0][1], a0, a2, b1);
        } else {
#pragma unroll
            for (int mr = 0; mr < M_TILES; ++mr) {
                const int a = mr * 16 + g;
                const int b = a + 8;
                const int ra = (a < m) ? a : (m - 1);
                const int rb = (b < m) ? b : (m - 1);
                const half* xpa = xh_down + static_cast<size_t>(ra) * inter + gk;
                const half* xpb = xh_down + static_cast<size_t>(rb) * inter + gk;
                uint32_t af[4];
                af[0] = ld_u32_pdl(xpa);
                af[1] = ld_u32_pdl(xpb);
                af[2] = ld_u32_pdl(xpa + 8);
                af[3] = ld_u32_pdl(xpb + 8);
                mma_f16_m16n8k16_g(acc[mr][0], af, b0);
                mma_f16_m16n8k16_g(acc[mr][1], af, b1);
            }
        }
        __syncwarp();
    }
    pdl_launch();
    __syncthreads();

#pragma unroll
    for (int mr = 0; mr < M_TILES; ++mr) {
        const int rb = mr * 16;
        if (rb >= m) break;
        float* dst0 = &sm.red[wk][g][ni * 16];
        dst0[2 * t]         = acc[mr][0][0];
        dst0[2 * t + 1]     = acc[mr][0][1];
        dst0[8 + 2 * t]     = acc[mr][1][0];
        dst0[8 + 2 * t + 1] = acc[mr][1][1];
        if constexpr (!M8_ONLY) {
            float* dst1 = &sm.red[wk][g + 8][ni * 16];
            dst1[2 * t]         = acc[mr][0][2];
            dst1[2 * t + 1]     = acc[mr][0][3];
            dst1[8 + 2 * t]     = acc[mr][1][2];
            dst1[8 + 2 * t + 1] = acc[mr][1][3];
        }
        __syncthreads();

        constexpr int HR_MAX = M8_ONLY ? 1 : 2;
#pragma unroll
        for (int hr = 0; hr < HR_MAX; ++hr) {
            const int r_loc = hr * 8 + warp;
            if (rb + r_loc < m) {
                float v = 0.0f;
#pragma unroll
                for (int w_id = 0; w_id < 4; ++w_id) v += sm.red[w_id][r_loc][lane];
                down_pre[static_cast<size_t>(rb + r_loc) * d + n32 * 32 + lane] = v;
            }
        }
        if (mr + 1 < M_TILES) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
k_shared_down_fwht_accum_gated(__nv_bfloat16* __restrict__ y_out,
                               const float* __restrict__ moe_f32,
                               const float* __restrict__ down_pre,
                               const half* __restrict__ d_svh,
                               const __nv_bfloat16* __restrict__ x_bf16,
                               const half* __restrict__ sh_gate_w,
                               int m, int d) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Overlap the ENTIRE x @ sh_gate_w dot product + sigmoid BEFORE pdl_wait()!
    __shared__ float ws[4];
    if (tid < 128) {
        const int k_q = d >> 2;
        const int k0 = warp * k_q;
        const int k1 = k0 + k_q;
        const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(row) * d;
        float acc = 0.0f;
        for (int kk = k0 + lane * 8; kk < k1; kk += 256) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(sh_gate_w + kk));
            const uint4 xu = __ldg(reinterpret_cast<const uint4*>(xr + kk));
            const uint32_t wraw[4] = {wu.x, wu.y, wu.z, wu.w};
            const uint32_t xraw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw[j]));
                acc = __fmaf_rn(xf.x, wf.x, __fmaf_rn(xf.y, wf.y, acc));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) ws[warp] = acc;
    }
    __syncthreads();

    const float gate = sigmoid_f32(__bfloat162float(__float2bfloat16_rn((ws[0] + ws[1]) + (ws[2] + ws[3]))));
    const float* mr = moe_f32 + static_cast<size_t>(row) * d;
    const float* dr = down_pre + static_cast<size_t>(row) * d;
    __nv_bfloat16* yr = y_out + static_cast<size_t>(row) * d;
    const int nb_tot = d >> 7;
    pdl_wait();
    for (int nb = warp; nb < nb_tot; nb += 8) {
        const int col = nb * 128 + 4 * lane;
        const uint4 dq_u = ld_v4_pdl(dr + col);
        float fv[4] = {__uint_as_float(dq_u.x), __uint_as_float(dq_u.y), __uint_as_float(dq_u.z), __uint_as_float(dq_u.w)};
        fwht128_g(fv, lane);
        const uint2 svu = __ldg(reinterpret_cast<const uint2*>(d_svh + col));
        const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
        const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
        const __nv_bfloat162 sb0 = __floats2bfloat162_rn((fv[0] * HAD_SCALE) * sva.x, (fv[1] * HAD_SCALE) * sva.y);
        const __nv_bfloat162 sb1 = __floats2bfloat162_rn((fv[2] * HAD_SCALE) * svb.x, (fv[3] * HAD_SCALE) * svb.y);
        const float2 s0 = __bfloat1622float2(sb0);
        const float2 s1 = __bfloat1622float2(sb1);
        const float4 mq = __ldg(reinterpret_cast<const float4*>(mr + col));
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fmaf_rn(gate, s0.x, mq.x), __fmaf_rn(gate, s0.y, mq.y));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fmaf_rn(gate, s1.x, mq.z), __fmaf_rn(gate, s1.y, mq.w));
        uint2 bo;
        bo.x = *reinterpret_cast<const uint32_t*>(&o0);
        bo.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(yr + col) = bo;
    }
    pdl_launch();
}

// 0-ULP batch-invariant BM=32, BN=128 exact EXL3 FP16 Tensor Core GEMM (256 threads = 2 N-halves x 4 K-warps):
// Used for M = 65..128 (zero split_part DRAM round-trip, 2 CTAs/SM, 0 B spills, 24/24 bit-exact SHA-256 parity!).
template <int K2>
__global__ void __launch_bounds__(256, 2)
k_exl3_dense_tc_det_bm32(const half* __restrict__ xh,
                         const uint32_t* __restrict__ trellis,
                         const half* __restrict__ svh,
                         __nv_bfloat16* __restrict__ y_out,
                         int m, int n, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_4T = TW;  // 4 * TW / 4 = TW uint4s (32 for K2=8, 48 for K2=12)

    const int nb = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * 32;
    const int m_loc = (m - r0 < 32) ? (m - r0) : 32;
    if (nb >= (n >> 7) || m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int nh   = warp >> 2;  // 0..1 -> 64 cols (4 EXL3 tiles) each
    const int wk   = warp & 3;   // 0..3 -> exact 4 K-warps of q4_exl3_dense_decode
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __align__(16) float tot_s[32][128];   // 16 KiB
    __shared__ union {
        __align__(16) uint32_t tr[4][8][TW];         //  6 KiB (K2=12)
        __align__(16) float red[4][8][132];          // 16.9 KiB (8 rows x 4 warps, all 8 warps active!)
    } u;

    for (int idx = tid; idx < 32 * 128; idx += 256) {
        tot_s[idx >> 7][idx & 127] = 0.0f;
    }
    __syncthreads();

    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* nb_base = trellis + static_cast<size_t>(nb) * 8 * TW;
    const int k_tiles = k >> 4;
    const int sk = choose_gb10_sk_g(n, k);

    const int ra0 = (g < m_loc) ? (r0 + g) : (r0 + m_loc - 1);
    const int rb0 = ((g + 8) < m_loc) ? (r0 + g + 8) : (r0 + m_loc - 1);
    const int ra1 = ((g + 16) < m_loc) ? (r0 + g + 16) : (r0 + m_loc - 1);
    const int rb1 = ((g + 24) < m_loc) ? (r0 + g + 24) : (r0 + m_loc - 1);
    const bool has_mr1 = (m_loc > 16);

    uint32_t* my_tr = &u.tr[wk][nh * 4][0];

#pragma unroll 1
    for (int split = 0; split < sk; ++split) {
        const int kt0 = (k_tiles * split) / sk;
        const int kt1 = (k_tiles * (split + 1)) / sk;
        if (kt0 >= kt1) continue;

        float acc[2][4][2][4];
#pragma unroll
        for (int mr = 0; mr < 2; ++mr)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[mr][ni][h][c] = 0.0f;

#pragma unroll 1
        for (int my_kt = kt0 + wk; my_kt < kt1; my_kt += 4) {
            const uint32_t* src = nb_base + static_cast<size_t>(my_kt) * stride_k + static_cast<size_t>(nh * 4 * TW);
            for (int q = lane; q < V4_PER_4T; q += 32) {
                *reinterpret_cast<uint4*>(my_tr + q * 4) = __ldg(reinterpret_cast<const uint4*>(src + q * 4));
            }
            __syncwarp();

            const int gk = my_kt * 16 + 2 * t;
            uint32_t af0[4], af1[4];
            af0[0] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(ra0) * k + gk));
            af0[1] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(rb0) * k + gk));
            af0[2] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(ra0) * k + gk + 8));
            af0[3] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(rb0) * k + gk + 8));
            if (has_mr1) {
                af1[0] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(ra1) * k + gk));
                af1[1] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(rb1) * k + gk));
                af1[2] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(ra1) * k + gk + 8));
                af1[3] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(rb1) * k + gk + 8));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0[2], b1[2];
                exl3_sh_decode_mul1_dispatch<K2>(my_tr + ni * TW, lane, b0, b1);
                mma_f16_m16n8k16_g(acc[0][ni][0], af0, b0);
                mma_f16_m16n8k16_g(acc[0][ni][1], af0, b1);
                if (has_mr1) {
                    mma_f16_m16n8k16_g(acc[1][ni][0], af1, b0);
                    mma_f16_m16n8k16_g(acc[1][ni][1], af1, b1);
                }
            }
            __syncwarp();
        }
        __syncthreads();

#pragma unroll
        for (int mr = 0; mr < 2; ++mr) {
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int rb = mr * 16 + hr * 8;
                if (rb >= m_loc) continue;
                float* dst = &u.red[wk][g][nh * 64];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    dst[ni * 16 + 2 * t]         = acc[mr][ni][0][hr * 2 + 0];
                    dst[ni * 16 + 2 * t + 1]     = acc[mr][ni][0][hr * 2 + 1];
                    dst[ni * 16 + 8 + 2 * t]     = acc[mr][ni][1][hr * 2 + 0];
                    dst[ni * 16 + 8 + 2 * t + 1] = acc[mr][ni][1][hr * 2 + 1];
                }
                __syncthreads();

                if (rb + warp < m_loc) {
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int w_id = 0; w_id < 4; ++w_id) {
                        const float4 q = *reinterpret_cast<const float4*>(&u.red[w_id][warp][4 * lane]);
                        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                    }
                    float4 cur = *reinterpret_cast<const float4*>(&tot_s[rb + warp][4 * lane]);
                    cur.x += v[0]; cur.y += v[1]; cur.z += v[2]; cur.w += v[3];
                    *reinterpret_cast<float4*>(&tot_s[rb + warp][4 * lane]) = cur;
                }
                __syncthreads();
            }
        }
    }

    const int col0 = nb * 128;
    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + col0 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    for (int rr = 0; rr < 4; ++rr) {
        const int r = warp * 4 + rr;
        if (r < m_loc) {
            const float4 q = *reinterpret_cast<const float4*>(&tot_s[r][4 * lane]);
            float fv[4] = {q.x, q.y, q.z, q.w};
            fwht128_g(fv, lane);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn((fv[0] * HAD_SCALE) * sva.x, (fv[1] * HAD_SCALE) * sva.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn((fv[2] * HAD_SCALE) * svb.x, (fv[3] * HAD_SCALE) * svb.y);
            uint2 bo;
            bo.x = *reinterpret_cast<const uint32_t*>(&b0);
            bo.y = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(r0 + r) * n + col0 + 4 * lane) = bo;
        }
    }
}

// 0-ULP batch-invariant BM=64, BN=128 exact EXL3 FP16 Tensor Core GEMM (512 threads = 4 N-quarters x 4 K-warps):
// Used for M = 129..256 (zero split_part DRAM round-trip, 64 KiB dynamic SMEM, 0 B spills, 24/24 bit-exact parity!).
template <int K2>
__global__ void __launch_bounds__(512, 1)
k_exl3_dense_tc_det_bm64(const half* __restrict__ xh,
                         const uint32_t* __restrict__ trellis,
                         const half* __restrict__ svh,
                         __nv_bfloat16* __restrict__ y_out,
                         int m, int n, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = K2 * 4;
    constexpr int V4_PER_2T = (2 * TW) >> 2;

    const int nb = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * 64;
    const int m_loc = (m - r0 < 64) ? (m - r0) : 64;
    if (nb >= (n >> 7) || m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int nq   = warp >> 2;  // 0..3 -> 32 cols (2 EXL3 tiles) each
    const int wk   = warp & 3;   // 0..3 -> exact 4 K-warps of q4_exl3_dense_decode
    const int g    = lane >> 2;
    const int t    = lane & 3;

    extern __shared__ __align__(128) uint8_t smem_dyn[];
    float (*tot_s)[128] = reinterpret_cast<float (*)[128]>(smem_dyn);                    // 32 KiB
    float (*red)[16][128] = reinterpret_cast<float (*)[16][128]>(smem_dyn + 32768);      // 32 KiB (aliased with tr)
    uint32_t* tr_base = reinterpret_cast<uint32_t*>(smem_dyn + 32768);
    uint32_t* my_tr = tr_base + static_cast<size_t>(wk * 8 + nq * 2) * TW;

    for (int idx = tid; idx < 64 * 128; idx += 512) {
        tot_s[idx >> 7][idx & 127] = 0.0f;
    }
    __syncthreads();

    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* nb_base = trellis + static_cast<size_t>(nb) * 8 * TW;
    const int k_tiles = k >> 4;
    const int sk = choose_gb10_sk_g(n, k);

    int row_a[4], row_b[4];
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int a = mr * 16 + g;
        const int b = a + 8;
        row_a[mr] = r0 + ((a < m_loc) ? a : (m_loc - 1));
        row_b[mr] = r0 + ((b < m_loc) ? b : (m_loc - 1));
    }

#pragma unroll 1
    for (int split = 0; split < sk; ++split) {
        const int kt0 = (k_tiles * split) / sk;
        const int kt1 = (k_tiles * (split + 1)) / sk;
        if (kt0 >= kt1) continue;

        float acc[4][2][2][4];
#pragma unroll
        for (int mr = 0; mr < 4; ++mr)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[mr][ni][h][c] = 0.0f;

#pragma unroll 1
        for (int my_kt = kt0 + wk; my_kt < kt1; my_kt += 4) {
            if (lane < V4_PER_2T) {
                const uint32_t* src = nb_base + static_cast<size_t>(my_kt) * stride_k + static_cast<size_t>(nq * 2 * TW);
                *reinterpret_cast<uint4*>(my_tr + lane * 4) = __ldg(reinterpret_cast<const uint4*>(src + lane * 4));
            }
            __syncwarp();

            const int gk = my_kt * 16 + 2 * t;
            uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            exl3_sh_decode_mul1_dispatch<K2>(my_tr, lane, b0_0, b1_0);
            exl3_sh_decode_mul1_dispatch<K2>(my_tr + TW, lane, b0_1, b1_1);
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                uint32_t af[4];
                af[0] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(row_a[mr]) * k + gk));
                af[1] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(row_b[mr]) * k + gk));
                af[2] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(row_a[mr]) * k + gk + 8));
                af[3] = __ldg(reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(row_b[mr]) * k + gk + 8));
                mma_f16_m16n8k16_g(acc[mr][0][0], af, b0_0);
                mma_f16_m16n8k16_g(acc[mr][0][1], af, b1_0);
                mma_f16_m16n8k16_g(acc[mr][1][0], af, b0_1);
                mma_f16_m16n8k16_g(acc[mr][1][1], af, b1_1);
            }
            __syncwarp();
        }
        __syncthreads();

#pragma unroll
        for (int mr = 0; mr < 4; ++mr) {
            const int rb = mr * 16;
            if (rb >= m_loc) break;
            float* dst0 = &red[wk][g][nq * 32];
            float* dst1 = &red[wk][g + 8][nq * 32];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                dst0[ni * 16 + 2 * t]         = acc[mr][ni][0][0];
                dst0[ni * 16 + 2 * t + 1]     = acc[mr][ni][0][1];
                dst0[ni * 16 + 8 + 2 * t]     = acc[mr][ni][1][0];
                dst0[ni * 16 + 8 + 2 * t + 1] = acc[mr][ni][1][1];
                dst1[ni * 16 + 2 * t]         = acc[mr][ni][0][2];
                dst1[ni * 16 + 2 * t + 1]     = acc[mr][ni][0][3];
                dst1[ni * 16 + 8 + 2 * t]     = acc[mr][ni][1][2];
                dst1[ni * 16 + 8 + 2 * t + 1] = acc[mr][ni][1][3];
            }
            __syncthreads();

            if (rb + warp < m_loc) {
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int w_id = 0; w_id < 4; ++w_id) {
                    const float4 q = *reinterpret_cast<const float4*>(&red[w_id][warp][4 * lane]);
                    v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                }
                float4 cur = *reinterpret_cast<const float4*>(&tot_s[rb + warp][4 * lane]);
                cur.x += v[0]; cur.y += v[1]; cur.z += v[2]; cur.w += v[3];
                *reinterpret_cast<float4*>(&tot_s[rb + warp][4 * lane]) = cur;
            }
            __syncthreads();
        }
    }

    const int col0 = nb * 128;
    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + col0 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    for (int rr = 0; rr < 4; ++rr) {
        const int r = warp * 4 + rr;
        if (r < m_loc) {
            const float4 q = *reinterpret_cast<const float4*>(&tot_s[r][4 * lane]);
            float fv[4] = {q.x, q.y, q.z, q.w};
            fwht128_g(fv, lane);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn((fv[0] * HAD_SCALE) * sva.x, (fv[1] * HAD_SCALE) * sva.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn((fv[2] * HAD_SCALE) * svb.x, (fv[3] * HAD_SCALE) * svb.y);
            uint2 bo;
            bo.x = *reinterpret_cast<const uint32_t*>(&b0);
            bo.y = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(y_out + static_cast<size_t>(r0 + r) * n + col0 + 4 * lane) = bo;
        }
    }
}

// High-throughput 0-ULP BM=64, BN=64, SK=8 FP16-TC HC Down (M = 64..256):
// 256 threads (4 M-warps x 2 N-warps), 16.9 KiB XOR-swizzled SMEM, 0 B spills.
// Grid: (ceil(N_down/64)=5, ceil(M/64)=1..4, SK=8) -> 40..160 CTAs, L2-shared H across 5 N-tiles,
// 4x fewer W_down reads vs M_CAP=16, exact kbi<8 / kbi>=8 split order matching d8d92a9!
__global__ void __launch_bounds__(256, 2)
k_hc_down_act_sk8_tc_det(const __nv_bfloat16* __restrict__ h_in,
                         const float* __restrict__ hc_norm_f32,
                         const float* __restrict__ rinv_in,
                         const uint8_t* __restrict__ w_fp8,
                         const uint8_t* __restrict__ w_sc,
                         float* __restrict__ split_part_f32,
                         int m, int n_down, int k) {
    const int c0    = static_cast<int>(blockIdx.x) * 64;
    const int r0    = static_cast<int>(blockIdx.y) * 64;
    const int split = static_cast<int>(blockIdx.z);  // 0..7
    if (c0 >= n_down || r0 >= m) return;
    const int m_loc = (m - r0 < 64) ? (m - r0) : 64;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3 -> 16 rows
    const int wn   = warp & 1;   // 0..1 -> 32 cols (4 x N8)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int c_ld = (lane >> 4) * 8;

    __shared__ __align__(128) half  A_s[64][64];   // 8 KiB
    __shared__ __align__(128) half  W_s[64][64];   // 8 KiB
    __shared__ __align__(16)  float wsc_s[64][2];  // 512 B
    __shared__ float rinv_s[64];                   // 256 B

    const int s = split >> 1;
    if (tid < 64) {
        rinv_s[tid] = (tid < m_loc) ? __ldg(rinv_in + static_cast<size_t>(r0 + tid) * 4 + s) : 0.0f;
    }

    float part0[4][4];
    float part1[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) { part0[j][e] = 0.0f; part1[j][e] = 0.0f; }

    const int kg = k >> 6;
    const int n64 = c0 >> 6;
    const int kb_start = split * 16;

#pragma unroll 1
    for (int kbi = 0; kbi < 16; ++kbi) {
        const int kb = kb_start + kbi;
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int r = idx >> 3;
            const int c_blk = idx & 7;
            const int sc_blk = c_blk ^ (r & 7);
            if (r < m_loc) {
                const int k_off = kb * 64 + c_blk * 8;
                const uint4 hu = __ldg(reinterpret_cast<const uint4*>(h_in + static_cast<size_t>(r0 + r) * k + k_off));
                const float4 nw0 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + k_off));
                const float4 nw1 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + k_off + 4));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
                const half2 q0 = __floats2half2_rn(fminf(fmaxf(f0.x * nw0.x, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f0.y * nw0.y, -65504.0f), 65504.0f));
                const half2 q1 = __floats2half2_rn(fminf(fmaxf(f1.x * nw0.z, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f1.y * nw0.w, -65504.0f), 65504.0f));
                const half2 q2 = __floats2half2_rn(fminf(fmaxf(f2.x * nw1.x, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f2.y * nw1.y, -65504.0f), 65504.0f));
                const half2 q3 = __floats2half2_rn(fminf(fmaxf(f3.x * nw1.z, -65504.0f), 65504.0f),
                                                   fminf(fmaxf(f3.y * nw1.w, -65504.0f), 65504.0f));
                *reinterpret_cast<uint4*>(&A_s[r][sc_blk * 8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&q0), *reinterpret_cast<const uint32_t*>(&q1),
                    *reinterpret_cast<const uint32_t*>(&q2), *reinterpret_cast<const uint32_t*>(&q3));
            } else {
                *reinterpret_cast<uint4*>(&A_s[r][sc_blk * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const size_t tile_idx = static_cast<size_t>(n64) * kg + kb;
        const uint8_t* wp_tile = w_fp8 + tile_idx * 4096;
        const uint8_t* sp_tile = w_sc + tile_idx * 128;
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            const int n_loc = idx >> 3;
            const int c_blk = idx & 7;
            if (c0 + n_loc < n_down) {
                const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(wp_tile + n_loc * 64 + c_blk * 8));
                const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x & 0xFFFFu), __NV_E4M3);
                const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.x >> 16), __NV_E4M3);
                const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y & 0xFFFFu), __NV_E4M3);
                const __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w2.y >> 16), __NV_E4M3);
                *reinterpret_cast<uint4*>(&W_s[n_loc][(c_blk ^ (n_loc & 7)) * 8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                if (c_blk == 0) {
                    const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(sp_tile + n_loc * 2));
                    wsc_s[n_loc][0] = ue8m0_to_f32(static_cast<uint8_t>(sc2 & 0xFFu));
                    wsc_s[n_loc][1] = ue8m0_to_f32(static_cast<uint8_t>(sc2 >> 8));
                }
            } else {
                *reinterpret_cast<uint4*>(&W_s[n_loc][(c_blk ^ (n_loc & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                if (c_blk == 0) { wsc_s[n_loc][0] = 0.0f; wsc_s[n_loc][1] = 0.0f; }
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
            for (int j16 = 0; j16 < 2; ++j16) {
                float blk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float blk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int kk = sub * 32 + k16 * 16;
                    const int c_blk = (kk + c_ld) >> 3;
                    const int ar0 = wm * 16 + (lane & 15);
                    uint32_t af0[4];
                    ldmatrix4_g(af0, &A_s[ar0][(c_blk ^ (ar0 & 7)) * 8]);
                    const int wr = wn * 32 + j16 * 16 + (lane & 15);
                    uint32_t bf[4];
                    ldmatrix4_g(bf, &W_s[wr][(c_blk ^ (wr & 7)) * 8]);
                    const uint32_t b0[2] = {bf[0], bf[2]};
                    const uint32_t b1[2] = {bf[1], bf[3]};
                    mma_f16_m16n8k16_g(blk0, af0, b0);
                    mma_f16_m16n8k16_g(blk1, af0, b1);
                }
                const int j0 = j16 * 2;
                const int wl0 = wn * 32 + j0 * 8 + 2 * t;
                const int wl1 = wl0 + 8;
                const float wsc0a = wsc_s[wl0][sub];
                const float wsc0b = wsc_s[wl0 + 1][sub];
                const float wsc1a = wsc_s[wl1][sub];
                const float wsc1b = wsc_s[wl1 + 1][sub];
                if (kbi < 8) {
                    part0[j0][0] = __fmaf_rn(blk0[0], wsc0a, part0[j0][0]);
                    part0[j0][1] = __fmaf_rn(blk0[1], wsc0b, part0[j0][1]);
                    part0[j0][2] = __fmaf_rn(blk0[2], wsc0a, part0[j0][2]);
                    part0[j0][3] = __fmaf_rn(blk0[3], wsc0b, part0[j0][3]);
                    part0[j0 + 1][0] = __fmaf_rn(blk1[0], wsc1a, part0[j0 + 1][0]);
                    part0[j0 + 1][1] = __fmaf_rn(blk1[1], wsc1b, part0[j0 + 1][1]);
                    part0[j0 + 1][2] = __fmaf_rn(blk1[2], wsc1a, part0[j0 + 1][2]);
                    part0[j0 + 1][3] = __fmaf_rn(blk1[3], wsc1b, part0[j0 + 1][3]);
                } else {
                    part1[j0][0] = __fmaf_rn(blk0[0], wsc0a, part1[j0][0]);
                    part1[j0][1] = __fmaf_rn(blk0[1], wsc0b, part1[j0][1]);
                    part1[j0][2] = __fmaf_rn(blk0[2], wsc0a, part1[j0][2]);
                    part1[j0][3] = __fmaf_rn(blk0[3], wsc0b, part1[j0][3]);
                    part1[j0 + 1][0] = __fmaf_rn(blk1[0], wsc1a, part1[j0 + 1][0]);
                    part1[j0 + 1][1] = __fmaf_rn(blk1[1], wsc1b, part1[j0 + 1][1]);
                    part1[j0 + 1][2] = __fmaf_rn(blk1[2], wsc1a, part1[j0 + 1][2]);
                    part1[j0 + 1][3] = __fmaf_rn(blk1[3], wsc1b, part1[j0 + 1][3]);
                }
            }
        }
        __syncthreads();
    }

    const int mr0 = wm * 16 + g;
    const int mr1 = mr0 + 8;
    const float ri0 = rinv_s[mr0];
    const float ri1 = rinv_s[mr1];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = c0 + wn * 32 + j * 8 + 2 * t;
        if (col + 1 < n_down) {
            if (mr0 < m_loc) {
                *reinterpret_cast<float2*>(split_part_f32 + (static_cast<size_t>(split) * m + (r0 + mr0)) * n_down + col) =
                    make_float2(__fmul_rn(__fadd_rn(part0[j][0], part1[j][0]), ri0),
                                __fmul_rn(__fadd_rn(part0[j][1], part1[j][1]), ri0));
            }
            if (mr1 < m_loc) {
                *reinterpret_cast<float2*>(split_part_f32 + (static_cast<size_t>(split) * m + (r0 + mr1)) * n_down + col) =
                    make_float2(__fmul_rn(__fadd_rn(part0[j][2], part1[j][2]), ri1),
                                __fmul_rn(__fadd_rn(part0[j][3], part1[j][3]), ri1));
            }
        } else if (col < n_down) {
            if (mr0 < m_loc) {
                split_part_f32[(static_cast<size_t>(split) * m + (r0 + mr0)) * n_down + col] =
                    __fmul_rn(__fadd_rn(part0[j][0], part1[j][0]), ri0);
            }
            if (mr1 < m_loc) {
                split_part_f32[(static_cast<size_t>(split) * m + (r0 + mr1)) * n_down + col] =
                    __fmul_rn(__fadd_rn(part0[j][2], part1[j][2]), ri1);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_hc_down_sk8_reduce(const float* __restrict__ split_part_f32,
                     __nv_bfloat16* __restrict__ act_out,
                     __nv_bfloat16* __restrict__ inj_out,
                     int m, int n_down, int low) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = m * n_down;
    if (idx >= total) return;
    const int row = idx / n_down;
    const int col = idx - row * n_down;
    const size_t stride = static_cast<size_t>(m) * n_down;
    float s = 0.0f;
#pragma unroll
    for (int sp = 0; sp < 8; ++sp) {
        s = __fadd_rn(s, __ldg(split_part_f32 + static_cast<size_t>(sp) * stride + idx));
    }
    if (col < low) {
        act_out[static_cast<size_t>(row) * low + col] = __float2bfloat16_rn(silu_f32(s));
    } else if (inj_out) {
        inj_out[static_cast<size_t>(row) * (n_down - low) + (col - low)] = __float2bfloat16_rn(s);
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_ssm_bf16_to_f32(const void* src_bf16, void* dst_f32, int32_t n_elems, void* stream) {
    if (!src_bf16 || !dst_f32 || n_elems <= 0 || (n_elems & 3)) return -2;
    const int n4 = n_elems >> 2;
    k_ssm_bf16_to_f32<<<dim3(static_cast<unsigned>((n4 + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<float*>(dst_f32), n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_ssm_f32_to_bf16(const void* src_f32, void* dst_bf16, int32_t n_elems, void* stream) {
    if (!src_f32 || !dst_bf16 || n_elems <= 0 || (n_elems & 3)) return -2;
    const int n4 = n_elems >> 2;
    k_ssm_f32_to_bf16<<<dim3(static_cast<unsigned>((n4 + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(src_f32), static_cast<__nv_bfloat16*>(dst_bf16), n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_compact_shadow_shortlist(const void* q4_w_src, const void* q4_sc_src, const void* q4_zr_src,
                                     const void* ids_dev,
                                     void* q4_w_dst, void* q4_sc_dst, void* q4_zr_dst,
                                     int32_t v_full, int32_t v_sl, int32_t k, void* stream) {
    if (!q4_w_src || !q4_sc_src || !q4_zr_src || !ids_dev || !q4_w_dst || !q4_sc_dst || !q4_zr_dst) return -2;
    if (v_full <= 0 || v_sl <= 0 || (v_sl & 63) || k <= 0 || (k & 63)) return -2;
    const int nb_sl = v_sl >> 6;
    const int kg = k >> 6;
    k_head_compact_shortlist_4bit<<<dim3(static_cast<unsigned>(nb_sl), static_cast<unsigned>(kg)), dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(q4_w_src),
        static_cast<const half*>(q4_sc_src),
        static_cast<const half*>(q4_zr_src),
        static_cast<const int32_t*>(ids_dev),
        static_cast<uint32_t*>(q4_w_dst),
        static_cast<half*>(q4_sc_dst),
        static_cast<half*>(q4_zr_dst),
        v_full, v_sl, kg);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_exl3_prefill_tc(const void* x_bf16, const void* trellis, const void* suh, const void* svh,
                            void* y_bf16, void* ws_xh_f16,
                            int32_t m, int32_t n, int32_t k, int32_t k2, void* stream) {
    if (!x_bf16 || !trellis || !suh || !svh || !y_bf16 || !ws_xh_f16) return -2;
    if (m <= 0 || n <= 0 || k <= 0 || (n & 127) || (k & 127) || (k2 != 8 && k2 != 12)) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_exl3_fwht_x_fp16<<<dim3(static_cast<unsigned>(k >> 7), static_cast<unsigned>((m + 3) / 4)), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const half*>(suh),
        static_cast<half*>(ws_xh_f16),
        m, k);
    const int n_tiles = n >> 7;
    const int use_bm64 = (m >= 128) || (n_tiles * ((m + 63) / 64) >= 48);
    if (k2 == 12) {
        if (use_bm64) {
            k_exl3_prefill_tc_bm64<12><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 63) / 64)), dim3(256), 0, st>>>(
                static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
        } else {
            k_exl3_prefill_tc_bm32<12><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 31) / 32)), dim3(128), 0, st>>>(
                static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
        }
    } else {
        if (use_bm64) {
            k_exl3_prefill_tc_bm64<8><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 63) / 64)), dim3(256), 0, st>>>(
                static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
        } else {
            k_exl3_prefill_tc_bm32<8><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 31) / 32)), dim3(128), 0, st>>>(
                static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_exl3_prefill_tc_k12(const void* x_bf16, const void* trellis, const void* suh, const void* svh,
                                void* y_bf16, void* ws_xh_f16,
                                int32_t m, int32_t n, int32_t k, void* stream) {
    return q4g_exl3_prefill_tc(x_bf16, trellis, suh, svh, y_bf16, ws_xh_f16, m, n, k, 12, stream);
}

int32_t q4g_exl3_dense_tc_det(const void* x_bf16, const void* trellis, const void* suh, const void* svh,
                              void* y_bf16, void* ws_xh_f16,
                              int32_t m, int32_t n, int32_t k, int32_t k2, void* stream) {
    if (!x_bf16 || !trellis || !suh || !svh || !y_bf16 || !ws_xh_f16) return -2;
    if (m <= 0 || n <= 0 || k <= 0 || (n & 127) || (k & 127) || (k2 != 8 && k2 != 12)) return -2;
    static int s_det64_smem_set = 0;
    if (!s_det64_smem_set) {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(k_exl3_dense_tc_det_bm64<8>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(reinterpret_cast<const void*>(k_exl3_dense_tc_det_bm64<12>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        s_det64_smem_set = 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_exl3_fwht_x_fp16<<<dim3(static_cast<unsigned>(k >> 7), static_cast<unsigned>((m + 3) / 4)), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const half*>(suh),
        static_cast<half*>(ws_xh_f16),
        m, k);
    if (m <= 64) {
        const size_t xh_bytes = (static_cast<size_t>(m) * static_cast<size_t>(k) * 2u + 255u) & ~255ull;
        float* split_part = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_xh_f16) + xh_bytes);
        const int sk = choose_gb10_sk_g(n, k);
        dim3 grid(static_cast<unsigned>(n >> 5), static_cast<unsigned>(sk));
        if (k2 == 12) {
            k_exl3_dense_tc_det_split_bn32<12, 4><<<grid, dim3(256), 0, st>>>(
                static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis), split_part, m, n, k, sk);
        } else {
            k_exl3_dense_tc_det_split_bn32<8, 4><<<grid, dim3(256), 0, st>>>(
                static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis), split_part, m, n, k, sk);
        }
        k_exl3_dense_split_fwht_epilogue<<<dim3(static_cast<unsigned>(n >> 7), static_cast<unsigned>((m + 3) >> 2)), dim3(128), 0, st>>>(
            split_part, static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), 0, m, n, sk);
    } else {
        const int n_tiles = n >> 7;
        const int use_bm64 = (m > 128);
        if (k2 == 12) {
            if (use_bm64) {
                k_exl3_dense_tc_det_bm64<12><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 63) / 64)), dim3(512), 65536, st>>>(
                    static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                    static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
            } else {
                k_exl3_dense_tc_det_bm32<12><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 31) / 32)), dim3(256), 0, st>>>(
                    static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                    static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
            }
        } else {
            if (use_bm64) {
                k_exl3_dense_tc_det_bm64<8><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 63) / 64)), dim3(512), 65536, st>>>(
                    static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                    static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
            } else {
                k_exl3_dense_tc_det_bm32<8><<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 31) / 32)), dim3(256), 0, st>>>(
                    static_cast<const half*>(ws_xh_f16), static_cast<const uint32_t*>(trellis),
                    static_cast<const half*>(svh), static_cast<__nv_bfloat16*>(y_bf16), m, n, k);
            }
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_exl3_shared_expert_fused_f32(
    const void* x_bf16, const void* moe_f32, void* y_out_bf16, const void* sh_gate_w_f16,
    const void* g_trellis, const void* g_suh, const void* g_svh,
    const void* u_trellis, const void* u_suh, const void* u_svh,
    const void* d_trellis, const void* d_suh, const void* d_svh,
    void* scratch, int32_t m, int32_t d, int32_t inter, int32_t k2, uint32_t flags, void* stream) {
    if (!x_bf16 || !moe_f32 || !y_out_bf16 || !sh_gate_w_f16 ||
        !g_trellis || !g_suh || !g_svh || !u_trellis || !u_suh || !u_svh ||
        !d_trellis || !d_suh || !d_svh || !scratch) return -2;
    if (m <= 0 || m > 64 || d <= 0 || inter <= 0 || (d & 127) || (inter & 127) || (k2 != 8 && k2 != 12)) return -2;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t xh_bytes   = (static_cast<size_t>(m) * static_cast<size_t>(d) * 2u + 255u) & ~255ull;
    const size_t gu_bytes   = (static_cast<size_t>(2) * static_cast<size_t>(m) * static_cast<size_t>(inter) * 4u + 255u) & ~255ull;
    const size_t xhd_bytes  = (static_cast<size_t>(m) * static_cast<size_t>(inter) * 2u + 255u) & ~255ull;

    uint8_t* ptr = static_cast<uint8_t*>(scratch);
    half*  xh_g     = reinterpret_cast<half*>(ptr);  ptr += xh_bytes;
    half*  xh_u     = reinterpret_cast<half*>(ptr);  ptr += xh_bytes;
    float* gu_pre   = reinterpret_cast<float*>(ptr); ptr += gu_bytes;
    half*  xh_down  = reinterpret_cast<half*>(ptr);  ptr += xhd_bytes;
    float* down_pre = reinterpret_cast<float*>(ptr);

    int32_t rc = q4g_launch_pdl(
        k_shared_rot_in_pair, dim3(static_cast<unsigned>(d >> 7), static_cast<unsigned>((m + 3) >> 2)), dim3(128), 0, st, flags,
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const half*>(g_suh), static_cast<const half*>(u_suh),
        xh_g, xh_u, m, d);
    if (rc != 0) return rc;

    const dim3 gu_grid(static_cast<unsigned>(inter >> 4), 2u);
    if (k2 == 12) {
        if (m <= 8) {
            rc = q4g_launch_pdl(k_shared_gu_bn16<12, 1, true>, gu_grid, dim3(256), 0, st, flags,
                                xh_g, static_cast<const uint32_t*>(g_trellis),
                                xh_u, static_cast<const uint32_t*>(u_trellis), gu_pre, m, inter, d, flags);
        } else if (m <= 16) {
            rc = q4g_launch_pdl(k_shared_gu_bn16<12, 1, false>, gu_grid, dim3(256), 0, st, flags,
                                xh_g, static_cast<const uint32_t*>(g_trellis),
                                xh_u, static_cast<const uint32_t*>(u_trellis), gu_pre, m, inter, d, flags);
        } else {
            rc = q4g_launch_pdl(k_shared_gu_bn16<12, 4, false>, gu_grid, dim3(256), 0, st, flags,
                                xh_g, static_cast<const uint32_t*>(g_trellis),
                                xh_u, static_cast<const uint32_t*>(u_trellis), gu_pre, m, inter, d, flags);
        }
    } else {
        if (m <= 8) {
            rc = q4g_launch_pdl(k_shared_gu_bn16<8, 1, true>, gu_grid, dim3(256), 0, st, flags,
                                xh_g, static_cast<const uint32_t*>(g_trellis),
                                xh_u, static_cast<const uint32_t*>(u_trellis), gu_pre, m, inter, d, flags);
        } else if (m <= 16) {
            rc = q4g_launch_pdl(k_shared_gu_bn16<8, 1, false>, gu_grid, dim3(256), 0, st, flags,
                                xh_g, static_cast<const uint32_t*>(g_trellis),
                                xh_u, static_cast<const uint32_t*>(u_trellis), gu_pre, m, inter, d, flags);
        } else {
            rc = q4g_launch_pdl(k_shared_gu_bn16<8, 4, false>, gu_grid, dim3(256), 0, st, flags,
                                xh_g, static_cast<const uint32_t*>(g_trellis),
                                xh_u, static_cast<const uint32_t*>(u_trellis), gu_pre, m, inter, d, flags);
        }
    }
    if (rc != 0) return rc;

    rc = q4g_launch_pdl(
        k_shared_fwht_swiglu_rot_down, dim3(static_cast<unsigned>(inter >> 7), static_cast<unsigned>((m + 3) >> 2)), dim3(128), 0, st, flags,
        gu_pre, static_cast<const half*>(g_svh), static_cast<const half*>(u_svh),
        static_cast<const half*>(d_suh), xh_down, m, inter);
    if (rc != 0) return rc;

    const dim3 dn_grid(static_cast<unsigned>(d >> 5), 1u);
    if (k2 == 12) {
        if (m <= 8) {
            rc = q4g_launch_pdl(k_shared_down_bn32<12, 1, true>, dn_grid, dim3(256), 0, st, flags,
                                xh_down, static_cast<const uint32_t*>(d_trellis), down_pre, m, d, inter, flags);
        } else if (m <= 16) {
            rc = q4g_launch_pdl(k_shared_down_bn32<12, 1, false>, dn_grid, dim3(256), 0, st, flags,
                                xh_down, static_cast<const uint32_t*>(d_trellis), down_pre, m, d, inter, flags);
        } else {
            rc = q4g_launch_pdl(k_shared_down_bn32<12, 4, false>, dn_grid, dim3(256), 0, st, flags,
                                xh_down, static_cast<const uint32_t*>(d_trellis), down_pre, m, d, inter, flags);
        }
    } else {
        if (m <= 8) {
            rc = q4g_launch_pdl(k_shared_down_bn32<8, 1, true>, dn_grid, dim3(256), 0, st, flags,
                                xh_down, static_cast<const uint32_t*>(d_trellis), down_pre, m, d, inter, flags);
        } else if (m <= 16) {
            rc = q4g_launch_pdl(k_shared_down_bn32<8, 1, false>, dn_grid, dim3(256), 0, st, flags,
                                xh_down, static_cast<const uint32_t*>(d_trellis), down_pre, m, d, inter, flags);
        } else {
            rc = q4g_launch_pdl(k_shared_down_bn32<8, 4, false>, dn_grid, dim3(256), 0, st, flags,
                                xh_down, static_cast<const uint32_t*>(d_trellis), down_pre, m, d, inter, flags);
        }
    }
    if (rc != 0) return rc;

    return q4g_launch_pdl(
        k_shared_down_fwht_accum_gated, dim3(static_cast<unsigned>(m)), dim3(256), 0, st, flags,
        static_cast<__nv_bfloat16*>(y_out_bf16), static_cast<const float*>(moe_f32),
        down_pre, static_cast<const half*>(d_svh),
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const half*>(sh_gate_w_f16),
        m, d);
}

int32_t q4g_hc_down_act_prefill_tc(const void* h_in_bf16, const void* hc_norm_f32,
                                   const void* w_fp8, const void* w_sc,
                                   void* act_out_bf16, void* inj_out_bf16,
                                   void* rinv_scratch_f32,
                                   int32_t m, int32_t n_down, int32_t k, int32_t low,
                                   float eps, void* stream) {
    if (!h_in_bf16 || !hc_norm_f32 || !w_fp8 || !w_sc || !act_out_bf16 || !rinv_scratch_f32) return -2;
    if (m <= 0 || n_down <= 0 || k != 8192 || low != 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t rinv_floats = (static_cast<size_t>(m) * 4u + 63u) & ~63ull;
    float* rinv_ptr = static_cast<float*>(rinv_scratch_f32);
    float* sp_ptr   = rinv_ptr + rinv_floats;
    k_hc_stream_rinv_det<<<dim3(static_cast<unsigned>(m), 4u), dim3(128), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_in_bf16), rinv_ptr, m, k >> 2, eps);
    dim3 grid(static_cast<unsigned>((n_down + 63) / 64), static_cast<unsigned>((m + 63) / 64), 8u);
    k_hc_down_act_sk8_tc_det<<<grid, dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_in_bf16),
        static_cast<const float*>(hc_norm_f32),
        rinv_ptr,
        static_cast<const uint8_t*>(w_fp8),
        static_cast<const uint8_t*>(w_sc),
        sp_ptr,
        m, n_down, k);
    k_hc_down_sk8_reduce<<<dim3(static_cast<unsigned>((m * n_down + 255) / 256)), dim3(256), 0, st>>>(
        sp_ptr,
        static_cast<__nv_bfloat16*>(act_out_bf16),
        static_cast<__nv_bfloat16*>(inj_out_bf16),
        m, n_down, low);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_inject_down_act_prefill_tc(void* h_inout_bf16, const void* y_prev_bf16, const void* inj_prev_bf16,
                                          const void* hc_norm_f32, const void* w_fp8, const void* w_sc,
                                          void* act_out_bf16, void* inj_out_bf16, void* rinv_scratch_f32,
                                          int32_t m, int32_t n_down, int32_t k, int32_t low,
                                          float eps, void* stream) {
    if (!h_inout_bf16 || !y_prev_bf16 || !inj_prev_bf16 || !hc_norm_f32 || !w_fp8 || !w_sc || !act_out_bf16 || !rinv_scratch_f32) return -2;
    if (m <= 0 || n_down <= 0 || k != 8192 || low != 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t rinv_floats = (static_cast<size_t>(m) * 4u + 63u) & ~63ull;
    float* rinv_ptr = static_cast<float*>(rinv_scratch_f32);
    float* sp_ptr   = rinv_ptr + rinv_floats;
    k_hc_inject_and_rinv_det<<<dim3(static_cast<unsigned>(m), 4u), dim3(128), 0, st>>>(
        static_cast<__nv_bfloat16*>(h_inout_bf16),
        static_cast<const __nv_bfloat16*>(y_prev_bf16),
        static_cast<const __nv_bfloat16*>(inj_prev_bf16),
        rinv_ptr, m, k >> 2, eps);
    dim3 grid(static_cast<unsigned>((n_down + 63) / 64), static_cast<unsigned>((m + 63) / 64), 8u);
    k_hc_down_act_sk8_tc_det<<<grid, dim3(256), 0, st>>>(
        static_cast<const __nv_bfloat16*>(h_inout_bf16),
        static_cast<const float*>(hc_norm_f32),
        rinv_ptr,
        static_cast<const uint8_t*>(w_fp8),
        static_cast<const uint8_t*>(w_sc),
        sp_ptr,
        m, n_down, k);
    k_hc_down_sk8_reduce<<<dim3(static_cast<unsigned>((m * n_down + 255) / 256)), dim3(256), 0, st>>>(
        sp_ptr,
        static_cast<__nv_bfloat16*>(act_out_bf16),
        static_cast<__nv_bfloat16*>(inj_out_bf16),
        m, n_down, low);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"

namespace q4g {

// ============================================================================
// 21. Wave-9 Hybrid cuBLASLt MXFP8/BF16 Dense Prefill + Fast F16->BF16 Helpers
//     - q4g_bf16_to_mxfp8_swz    : BF16 (* suh + FWHT128) -> E4M3 + cuBLASLt 128x4 swizzled UE8M0 scales
//     - q4g_bf16_rot_in          : BF16 * suh + FWHT128 -> BF16
//     - q4g_exl3_dequant_mxfp8_swz : Standard EXL3 trellis (K2=8,10,12,16, mul1) -> [N, K] E4M3 + 128x4 swizzled scales
//     - q4g_exl3_dequant_bf16    : Standard EXL3 trellis (K2=8,10,12,16, mul1) -> [N, K] BF16
//     - q4g_f16_to_bf16          : Vectorized F16 -> BF16 weight conversion for cuBLASLt BF16 GEMM
// ============================================================================

__device__ __forceinline__ uint8_t q4g_ue8m0_from_amax(float amax, float& inv) {
    if (amax < 1e-30f) {
        inv = 0.0f;
        return 127u;
    }
    const float q = amax * (1.0f / 448.0f);
    uint32_t e = (__float_as_uint(q) + 0x007FFFFFu) >> 23;
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
    inv = __uint_as_float((254u - e) << 23);
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ uint32_t q4g_pack4_e4m3(const float (&v)[4], float inv) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// cuBLASLt 128x4 swizzled block-scale offset for [Rows, K] with k_tiles = (K/32)/4 = K >> 7.
__device__ __forceinline__ size_t q4g_sf_off_swz(int r, int ksc, int k_tiles) {
    const int r_tile = r >> 7;
    const int r_in   = r & 127;
    const int r_grp  = r_in >> 5;
    const int r_row  = r_in & 31;
    const int k_tile = ksc >> 2;
    const int k_col  = ksc & 3;
    return ((static_cast<size_t>(r_tile * k_tiles + k_tile) * 32 + r_row) * 16) + r_grp * 4 + k_col;
}

__device__ __forceinline__ int q4g_deq_swz128(int kl, int nl) {
    return nl ^ ((kl & 31) << 2);
}

template <int K2>
__device__ __forceinline__ constexpr int q4g_exl3_tile_words() { return K2 * 4; }

template <int K2>
__device__ __forceinline__ constexpr int q4g_exl3_lane_words() { return (K2 <= 8) ? 2 : 3; }

template <int K2>
__device__ __forceinline__ constexpr int q4g_exl3_stream_end(int j) { return (j * K2 + K2) / 2; }

template <int K2>
__device__ __forceinline__ void q4g_exl3_lane_start(int lane, int& word, int& offset) {
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
    word = (first >> 5) % q4g_exl3_tile_words<K2>();
    offset = first & 31;
}

__device__ __forceinline__ uint32_t q4g_exl3_window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
    if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
    if (d < 32)  return __funnelshift_l(mid, hi, d) >> 16;
    if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
    return __funnelshift_l(lo, mid, d - 32) >> 16;
}

template <int K2>
__device__ __forceinline__ void q4g_exl3_decode_tile_mul1(const uint32_t* __restrict__ tp, int lane,
                                                          uint32_t (&raw)[4]) {
    constexpr int TW = q4g_exl3_tile_words<K2>();
    constexpr int LW = q4g_exl3_lane_words<K2>();
    int word, offset;
    q4g_exl3_lane_start<K2>(lane, word, offset);
    uint32_t w[LW];
#pragma unroll
    for (int q = 0; q < LW; ++q) {
        int idx = word + q;
        if (idx >= TW) idx -= TW;
        w[q] = __ldg(tp + idx);
    }
    const uint32_t c = (LW > 2) ? w[LW > 2 ? 2 : 0] : 0u;
    const uint32_t hi  = __funnelshift_l(w[1], w[0], offset);
    const uint32_t mid = __funnelshift_l(c, w[1], offset);
    const uint32_t lo  = c << offset;
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = q4g_exl3_window16(hi, mid, lo, q4g_exl3_stream_end<K2>(j) - q4g_exl3_stream_end<K2>(0));
    }
    raw[0] = exl3_mul1_decode2_g(s[0], s[1]);
    raw[1] = exl3_mul1_decode2_g(s[2], s[3]);
    raw[2] = exl3_mul1_decode2_g(s[4], s[5]);
    raw[3] = exl3_mul1_decode2_g(s[6], s[7]);
}

__global__ void __launch_bounds__(256)
k_bf16_to_mxfp8_swz(const __nv_bfloat16* __restrict__ x,
                    const half* __restrict__ suh,
                    uint8_t* __restrict__ x_fp8,
                    uint8_t* __restrict__ x_sc,
                    int m, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int pk   = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.y) * 8 + warp;
    const int k_tiles = k >> 7;
    if (row >= m) {
        if (row < ((m + 127) & ~127) && lane == 0) {
            *reinterpret_cast<uint32_t*>(x_sc + q4g_sf_off_swz(row, pk << 2, k_tiles)) = 0x7f7f7f7fu;
        }
        return;
    }
    const int k0 = pk * 128 + 4 * lane;
    const uint2 xu = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * k + k0));
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    float v[4] = {xa.x, xa.y, xb.x, xb.y};
    if (suh != nullptr) {
        const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + k0));
        const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
        const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
        v[0] *= sa.x; v[1] *= sa.y; v[2] *= sb.x; v[3] *= sb.y;
        fwht128_g(v, lane);
        v[0] *= HAD_SCALE; v[1] *= HAD_SCALE; v[2] *= HAD_SCALE; v[3] *= HAD_SCALE;
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv;
    const uint8_t e = q4g_ue8m0_from_amax(amax, inv);
    const uint32_t q4 = q4g_pack4_e4m3(v, inv);
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(x_fp8 + static_cast<size_t>(row) * k + k0), "r"(q4));
    const uint32_t e0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 0);
    const uint32_t e1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 8);
    const uint32_t e2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 16);
    const uint32_t e3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(x_sc + q4g_sf_off_swz(row, pk << 2, k_tiles)) =
            e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
    }
}

__global__ void __launch_bounds__(256)
k_bf16_rot_in(const __nv_bfloat16* __restrict__ x,
              const half* __restrict__ suh,
              __nv_bfloat16* __restrict__ x_rot,
              int m, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    const int pk   = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.y) * 8 + warp;
    if (row >= m) return;
    const int k0 = pk * 128 + 4 * lane;
    const uint2 xu = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * k + k0));
    const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + k0));
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
    const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
    float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
    fwht128_g(v, lane);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&lo);
    u.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(row) * k + k0) = u;
}

template <int K2>
__global__ void __launch_bounds__(256, 3)
k_exl3_dequant_mxfp8_swz(const uint32_t* __restrict__ trellis,
                         const half* __restrict__ svh,
                         uint8_t* __restrict__ w_fp8,
                         uint8_t* __restrict__ w_sc,
                         int n, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = q4g_exl3_tile_words<K2>();
    __shared__ __align__(16) uint16_t W_sh[128 * 128]; // 32,768 B -> 3 CTAs/SM, 0 bank conflicts

    const int pn   = static_cast<int>(blockIdx.x);
    const int pk   = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int kt = pk * 8 + warp;
    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* tile_base = trellis + static_cast<size_t>(kt) * stride_k + static_cast<size_t>(pn * 8) * TW;

    // Phase 1: Decode 8 16x16 EXL3 tiles per warp -> 128x128 FP16 in XOR-swizzled SMEM
#pragma unroll
    for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
        uint32_t raw[4];
        q4g_exl3_decode_tile_mul1<K2>(tile_base + nt_loc * TW, lane, raw);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int r0 = warp * 16 + 2 * (lane & 3) + 8 * (h & 1);
            const int c0 = nt_loc * 16 + (lane >> 2) + 8 * (h >> 1);
            W_sh[r0 * 128 + q4g_deq_swz128(r0, c0)] = static_cast<uint16_t>(raw[h] & 0xffffu);
            W_sh[(r0 + 1) * 128 + q4g_deq_swz128(r0 + 1, c0)] = static_cast<uint16_t>(raw[h] >> 16);
        }
    }
    __syncthreads();

    // Phase 2: N-FWHT128 * HAD_SCALE * svh -> store BF16 in SMEM
    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + pn * 128 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const float sv[4] = {sva.x * HAD_SCALE, sva.y * HAD_SCALE, svb.x * HAD_SCALE, svb.y * HAD_SCALE};

    for (int kl = warp; kl < 128; kl += 8) {
        const int off = q4g_deq_swz128(kl, 4 * lane);
        const uint2 raw = *reinterpret_cast<const uint2*>(W_sh + kl * 128 + off);
        const float2 fa = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 fb = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float v[4] = {fa.x, fa.y, fb.x, fb.y};
        fwht128_g(v, lane);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0] * sv[0], v[1] * sv[1]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2] * sv[2], v[3] * sv[3]);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(W_sh + kl * 128 + off) = out;
    }
    __syncthreads();

    // Phase 3: Conflict-free transpose -> streaming MXFP8 [N, K] + packed 4B swizzled 128x4 scales
    const int k_tiles = k >> 7;
    const int n0 = pn * 128 + warp * 16;
    const int k0 = pk * 128 + 4 * lane;
    for (int i = 0; i < 16; ++i) {
        const int nl = warp * 16 + i;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kl = 4 * lane + j;
            v[j] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(W_sh + kl * 128 + q4g_deq_swz128(kl, nl)));
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv;
        const uint8_t e = q4g_ue8m0_from_amax(amax, inv);
        const uint32_t q4 = q4g_pack4_e4m3(v, inv);
        asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(w_fp8 + static_cast<size_t>(n0 + i) * k + k0), "r"(q4));
        const uint32_t e0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 0);
        const uint32_t e1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 8);
        const uint32_t e2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 16);
        const uint32_t e3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e), 24);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(w_sc + q4g_sf_off_swz(n0 + i, pk << 2, k_tiles)) =
                e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }
}

template <int K2>
__global__ void __launch_bounds__(256, 3)
k_exl3_dequant_bf16(const uint32_t* __restrict__ trellis,
                    const half* __restrict__ svh,
                    __nv_bfloat16* __restrict__ w_bf16,
                    int n, int k) {
    constexpr float HAD_SCALE = 0.08838834764831845f;
    constexpr int TW = q4g_exl3_tile_words<K2>();
    __shared__ __align__(16) uint16_t W_sh[128 * 128]; // 32,768 B -> 3 CTAs/SM

    const int pn   = static_cast<int>(blockIdx.x);
    const int pk   = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int kt = pk * 8 + warp;
    const int64_t stride_k = static_cast<int64_t>(n >> 4) * TW;
    const uint32_t* tile_base = trellis + static_cast<size_t>(kt) * stride_k + static_cast<size_t>(pn * 8) * TW;

#pragma unroll
    for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
        uint32_t raw[4];
        q4g_exl3_decode_tile_mul1<K2>(tile_base + nt_loc * TW, lane, raw);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int r0 = warp * 16 + 2 * (lane & 3) + 8 * (h & 1);
            const int c0 = nt_loc * 16 + (lane >> 2) + 8 * (h >> 1);
            W_sh[r0 * 128 + q4g_deq_swz128(r0, c0)] = static_cast<uint16_t>(raw[h] & 0xffffu);
            W_sh[(r0 + 1) * 128 + q4g_deq_swz128(r0 + 1, c0)] = static_cast<uint16_t>(raw[h] >> 16);
        }
    }
    __syncthreads();

    const uint2 svu = __ldg(reinterpret_cast<const uint2*>(svh + pn * 128 + 4 * lane));
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const float sv[4] = {sva.x * HAD_SCALE, sva.y * HAD_SCALE, svb.x * HAD_SCALE, svb.y * HAD_SCALE};

    for (int kl = warp; kl < 128; kl += 8) {
        const int off = q4g_deq_swz128(kl, 4 * lane);
        const uint2 raw = *reinterpret_cast<const uint2*>(W_sh + kl * 128 + off);
        const float2 fa = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 fb = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float v[4] = {fa.x, fa.y, fb.x, fb.y};
        fwht128_g(v, lane);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0] * sv[0], v[1] * sv[1]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2] * sv[2], v[3] * sv[3]);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(W_sh + kl * 128 + off) = out;
    }
    __syncthreads();

    const int n0 = pn * 128 + warp * 16;
    const int k0 = pk * 128 + 4 * lane;
    for (int i = 0; i < 16; ++i) {
        const int nl = warp * 16 + i;
        const uint32_t b0 = W_sh[(4 * lane + 0) * 128 + q4g_deq_swz128(4 * lane + 0, nl)];
        const uint32_t b1 = W_sh[(4 * lane + 1) * 128 + q4g_deq_swz128(4 * lane + 1, nl)];
        const uint32_t b2 = W_sh[(4 * lane + 2) * 128 + q4g_deq_swz128(4 * lane + 2, nl)];
        const uint32_t b3 = W_sh[(4 * lane + 3) * 128 + q4g_deq_swz128(4 * lane + 3, nl)];
        uint2 u;
        u.x = b0 | (b1 << 16);
        u.y = b2 | (b3 << 16);
        *reinterpret_cast<uint2*>(w_bf16 + static_cast<size_t>(n0 + i) * k + k0) = u;
    }
}

__global__ void __launch_bounds__(256)
k_f16_to_bf16(const half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n_elems) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x)) * 8;
    if (i + 7 < n_elems) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(src + i));
        const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw[j]));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
            out[j] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(dst + i) = make_uint4(out[0], out[1], out[2], out[3]);
    } else {
        for (int64_t idx = i; idx < n_elems && idx < i + 8; ++idx) {
            dst[idx] = __float2bfloat16_rn(__half2float(__ldg(src + idx)));
        }
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_bf16_to_mxfp8_swz(const void* x_bf16, const void* suh_opt,
                              void* x_fp8, void* x_sc,
                              int32_t m, int32_t k, void* stream) {
    if (!x_bf16 || !x_fp8 || !x_sc || m <= 0 || k <= 0 || (k & 127)) return -2;
    const int m_pad = (m + 127) & ~127;
    dim3 grid(static_cast<unsigned>(k >> 7), static_cast<unsigned>(m_pad / 8));
    q4g::k_bf16_to_mxfp8_swz<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const half*>(suh_opt),
        static_cast<uint8_t*>(x_fp8),
        static_cast<uint8_t*>(x_sc),
        m, k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_bf16_rot_in(const void* x_bf16, const void* suh, void* x_rot_bf16,
                        int32_t m, int32_t k, void* stream) {
    if (!x_bf16 || !suh || !x_rot_bf16 || m <= 0 || k <= 0 || (k & 127)) return -2;
    dim3 grid(static_cast<unsigned>(k >> 7), static_cast<unsigned>((m + 7) / 8));
    q4g::k_bf16_rot_in<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const half*>(suh),
        static_cast<__nv_bfloat16*>(x_rot_bf16),
        m, k);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_exl3_dequant_mxfp8_swz(const void* trellis, const void* svh,
                                   void* w_fp8, void* w_sc,
                                   int32_t n, int32_t k, int32_t k2, void* stream) {
    if (!trellis || !svh || !w_fp8 || !w_sc || n <= 0 || k <= 0 || (n & 127) || (k & 127)) return -2;
    dim3 grid(static_cast<unsigned>(n >> 7), static_cast<unsigned>(k >> 7));
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (k2) {
        case 8:
            q4g::k_exl3_dequant_mxfp8_swz<8><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<uint8_t*>(w_fp8), static_cast<uint8_t*>(w_sc), n, k);
            break;
        case 10:
            q4g::k_exl3_dequant_mxfp8_swz<10><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<uint8_t*>(w_fp8), static_cast<uint8_t*>(w_sc), n, k);
            break;
        case 12:
            q4g::k_exl3_dequant_mxfp8_swz<12><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<uint8_t*>(w_fp8), static_cast<uint8_t*>(w_sc), n, k);
            break;
        case 16:
            q4g::k_exl3_dequant_mxfp8_swz<16><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<uint8_t*>(w_fp8), static_cast<uint8_t*>(w_sc), n, k);
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_exl3_dequant_bf16(const void* trellis, const void* svh,
                              void* w_bf16,
                              int32_t n, int32_t k, int32_t k2, void* stream) {
    if (!trellis || !svh || !w_bf16 || n <= 0 || k <= 0 || (n & 127) || (k & 127)) return -2;
    dim3 grid(static_cast<unsigned>(n >> 7), static_cast<unsigned>(k >> 7));
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (k2) {
        case 8:
            q4g::k_exl3_dequant_bf16<8><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<__nv_bfloat16*>(w_bf16), n, k);
            break;
        case 10:
            q4g::k_exl3_dequant_bf16<10><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<__nv_bfloat16*>(w_bf16), n, k);
            break;
        case 12:
            q4g::k_exl3_dequant_bf16<12><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<__nv_bfloat16*>(w_bf16), n, k);
            break;
        case 16:
            q4g::k_exl3_dequant_bf16<16><<<grid, dim3(256), 0, st>>>(
                static_cast<const uint32_t*>(trellis), static_cast<const half*>(svh),
                static_cast<__nv_bfloat16*>(w_bf16), n, k);
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_f16_to_bf16(const void* src_f16, void* dst_bf16, int64_t n_elems, void* stream) {
    if (!src_f16 || !dst_bf16 || n_elems <= 0) return -2;
    const unsigned blocks = static_cast<unsigned>((n_elems + 2047) / 2048);
    q4g::k_f16_to_bf16<<<dim3(blocks), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(src_f16),
        static_cast<__nv_bfloat16*>(dst_bf16),
        n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
}  // extern "C"

namespace q4g {

// ============================================================================
// 22. Wave-9 Native sm_121a MXFP8 Prefill HC Kernels:
//     - q4g_hc_inject_down_mxfp8_prefill : Fused optional (H += 2*sigmoid(inj_prev)*y_prev)
//                                          + stream RMSNorm rinv + sm_121a mxf8f6f4 HC Down+Act+Inj
//     - q4g_hc_up_mxfp8_prefill          : sm_121a mxf8f6f4 HC Up+Mix consuming cached rinv
// ============================================================================

__device__ __forceinline__ int q4g_swz4_u16(int r, int c) { return c ^ ((r >> 1) & 3); }

__device__ __forceinline__ uint4 q4g_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 q4g_pack8_e4m3(const float (&v)[8], float inv) {
    const uint32_t p0 =
        static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3)) |
        (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
    const uint32_t p1 =
        static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3)) |
        (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
    return make_uint2(p0, p1);
}

__device__ __forceinline__ void q4g_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                       uint32_t b0, uint32_t b1,
                                                       uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <bool DO_INJECT>
__global__ void __launch_bounds__(512, 1)
k_hc_inject_down_mxfp8_prefill(__nv_bfloat16* __restrict__ h_inout,
                               const __nv_bfloat16* __restrict__ y_prev,
                               const __nv_bfloat16* __restrict__ inj_prev,
                               const float* __restrict__ hc_norm_f32,
                               const uint8_t* __restrict__ w_down_fp8,
                               const uint8_t* __restrict__ w_down_sc,
                               __nv_bfloat16* __restrict__ act_out,
                               __nv_bfloat16* __restrict__ inj_out,
                               float* __restrict__ rinv_out,
                               int m, int n_down, float eps) {
    constexpr int BM = 64;
    constexpr int D = 2048;
    constexpr int LOW = 256;
    constexpr int KG = 128; // 8192 / 64

    const int r0 = static_cast<int>(blockIdx.x) * BM;
    if (r0 >= m) return;
    const int m_loc = (m - r0 < BM) ? (m - r0) : BM;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int wm   = warp >> 3;  // 0..1 -> 32 rows each (2 x m16)
    const int wn   = warp & 7;   // 0..7 -> 32 cols each (4 x n8)
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3
    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = lane >> 4;

    const int r_q     = tid >> 3; // 0..63
    const int c8      = tid & 7;  // 0..7 -> 8 elems each = 64 cols
    const int swz_off = q4g_swz4_u16(r_q, c8 >> 1) * 16 + (c8 & 1) * 8;
    const int sc_sub  = c8 >> 2;  // 0..1

    const bool do_inj_out = (inj_out != nullptr && n_down > LOW);

    // 47,744 B dynamic SMEM (<48 KiB): 2-stage cp.async raw-FP8 W (0-way bank-conflict swz) + 2-stage MXFP8 X_s!
    extern __shared__ unsigned char smem_raw[];
    uint8_t* w_s      = smem_raw;                                    // 2 * 272 * 64 = 34,816 B
    uint8_t* w_sc     = w_s + 34816;                                 // 2 * 272 * 2  =  1,088 B (pad -> 1,152)
    uint8_t* xs_fp8   = w_sc + 1152;                                 // 2 * 64 * 64  =  8,192 B
    uint8_t* xs_sc    = xs_fp8 + 8192;                               // 2 * 64 * 2   =    256 B
    float*   inj_s    = reinterpret_cast<float*>(xs_sc + 256);       // 64 * 4f      =  1,024 B
    float*   ex_tot_s = inj_s + 256;                                 // 64 * 4f      =  1,024 B
    float*   ex_acc_s = ex_tot_s + 256;                              // 64 * 4f      =  1,024 B
    float*   rinv_s   = ex_acc_s + 256;                              // 64f          =    256 B

    if constexpr (DO_INJECT) {
        if (tid < BM * 4) {
            const int rr = tid >> 2;
            const int ss = tid & 3;
            inj_s[tid] = (rr < m_loc)
                ? 2.0f * sigmoid_f32(__bfloat162float(__ldg(inj_prev + static_cast<size_t>(r0 + rr) * 4 + ss)))
                : 0.0f;
        }
    }
    if (do_inj_out && tid < BM * 4) {
        ex_tot_s[tid] = 0.0f;
    }
    __syncthreads();

    auto issue_w_stage = [&](int stg, int kb) {
        uint8_t* ws_dst = w_s + stg * 17408;
        uint8_t* sc_dst = w_sc + stg * 544;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx   = tid + p * 512;
            const int row   = idx >> 2;   // 0..255
            const int c16   = idx & 3;    // 0..3
            const int n64   = row >> 6;   // 0..3
            const int r_loc = row & 63;
            const uint8_t* src = w_down_fp8 + (static_cast<size_t>(n64) * KG + kb) * 4096 + r_loc * 64 + c16 * 16;
            cp16_g(ws_dst + row * 64 + q4g_swz4_u16(row, c16) * 16, src);
        }
        if (tid < 32) {
            const int n64  = tid >> 3;
            const int c_sc = tid & 7;
            const uint8_t* src = w_down_sc + (static_cast<size_t>(n64) * KG + kb) * 128 + c_sc * 16;
            cp16_g(sc_dst + tid * 16, src);
        }
        if (do_inj_out) {
            if (tid < 32) {
                const int er  = tid >> 2; // 0..7
                const int c16 = tid & 3;
                const bool ok = (LOW + er < n_down);
                const uint8_t* src = w_down_fp8 + (static_cast<size_t>(4) * KG + kb) * 4096 + er * 64 + c16 * 16;
                cp16z_g(ws_dst + (LOW + er) * 64 + q4g_swz4_u16(er, c16) * 16, src, ok);
            }
            if (tid == 32) {
                const uint8_t* src = w_down_sc + (static_cast<size_t>(4) * KG + kb) * 128;
                cp16z_g(sc_dst + LOW * 2, src, (LOW < n_down));
            }
        }
        cp_commit_g();
    };

    auto stage_a_step = [&](int stg, int s, int dg, float& ss_reg) {
        const int d_col = dg * 64 + c8 * 8;
        float xv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float sq8 = 0.0f;
        if (r_q < m_loc) {
            const size_t row_g = static_cast<size_t>(r0 + r_q);
            __nv_bfloat16* hp = h_inout + (row_g * 4 + s) * D + d_col;
            const uint4 hu = q4g_ld_cs_u4(reinterpret_cast<const uint4*>(hp));
            const uint32_t hr[4] = {hu.x, hu.y, hu.z, hu.w};
            const float4 nw0 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + s * D + d_col));
            const float4 nw1 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + s * D + d_col + 4));
            const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
            if constexpr (DO_INJECT) {
                const float post_s = inj_s[r_q * 4 + s];
                const uint4 yu = __ldg(reinterpret_cast<const uint4*>(y_prev + row_g * D + d_col));
                const uint32_t yr[4] = {yu.x, yu.y, yu.z, yu.w};
                uint32_t oraw[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[q]));
                    const float2 yf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr[q]));
                    const __nv_bfloat162 ob = __floats2bfloat162_rn(
                        __fmaf_rn(post_s, yf.x, hf.x),
                        __fmaf_rn(post_s, yf.y, hf.y));
                    oraw[q] = *reinterpret_cast<const uint32_t*>(&ob);
                    const float2 hv = __bfloat1622float2(ob);
                    sq8 = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, sq8));
                    xv[2 * q + 0] = hv.x * nw[2 * q + 0];
                    xv[2 * q + 1] = hv.y * nw[2 * q + 1];
                }
                st_cs_u4(reinterpret_cast<uint4*>(hp), make_uint4(oraw[0], oraw[1], oraw[2], oraw[3]));
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[q]));
                    sq8 = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, sq8));
                    xv[2 * q + 0] = hv.x * nw[2 * q + 0];
                    xv[2 * q + 1] = hv.y * nw[2 * q + 1];
                }
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(xv[e]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float inv;
        const uint8_t ae = q4g_ue8m0_from_amax(amax, inv);
        const uint2 q8 = q4g_pack8_e4m3(xv, inv);
        *reinterpret_cast<uint2*>(xs_fp8 + (stg * BM + r_q) * 64 + swz_off) = q8;
        if ((c8 & 3) == 0) {
            xs_sc[(stg * BM + r_q) * 2 + sc_sub] = ae;
        }
        sq8 += __shfl_xor_sync(0xffffffffu, sq8, 1);
        sq8 += __shfl_xor_sync(0xffffffffu, sq8, 2);
        sq8 += __shfl_xor_sync(0xffffffffu, sq8, 4);
        if (c8 == 0) ss_reg += sq8;
    };

    float tot[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) tot[mi][j][e] = 0.0f;

    const int ar0 = wm * 32 + ld_r_a;
    const int ar1 = ar0 + 16;
    const int sr0 = wm * 32 + g + (t & 1) * 8;
    const int sr1 = sr0 + 16;

#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mi][j][e] = 0.0f;

        if (do_inj_out && tid < BM * 4) {
            ex_acc_s[tid] = 0.0f;
        }
        float ss_reg = 0.0f;

        // Prologue: prefetch dg = 0 into stage 0
        issue_w_stage(0, s * 32);
        stage_a_step(0, s, 0, ss_reg);
        cp_wait_g<0>();
        __syncthreads();

#pragma unroll 1
        for (int dg = 0; dg < 32; ++dg) {
            const int cur = dg & 1;
            const int nxt = cur ^ 1;
            if (dg + 1 < 32) {
                issue_w_stage(nxt, s * 32 + dg + 1);
            }

            const uint8_t* as_cur  = xs_fp8 + cur * 4096;
            const uint8_t* asc_cur = xs_sc  + cur * 128;
            const uint8_t* ws_cur  = w_s    + cur * 17408;
            const uint8_t* sc_cur  = w_sc   + cur * 544;

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t af0[4], af1[4];
                ldmatrix4_g(af0, as_cur + ar0 * 64 + q4g_swz4_u16(ar0, sub * 2 + ld_c_a) * 16);
                ldmatrix4_g(af1, as_cur + ar1 * 64 + q4g_swz4_u16(ar1, sub * 2 + ld_c_a) * 16);
                const uint32_t sfa0 = static_cast<uint32_t>(asc_cur[sr0 * 2 + sub]);
                const uint32_t sfa1 = static_cast<uint32_t>(asc_cur[sr1 * 2 + sub]);

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int w_row = wn * 32 + j * 8 + g;
                    const uint8_t* wrp = ws_cur + w_row * 64;
                    const uint32_t b0  = *reinterpret_cast<const uint32_t*>(wrp + q4g_swz4_u16(w_row, sub * 2 + 0) * 16 + t * 4);
                    const uint32_t b1  = *reinterpret_cast<const uint32_t*>(wrp + q4g_swz4_u16(w_row, sub * 2 + 1) * 16 + t * 4);
                    const uint32_t sfb = static_cast<uint32_t>(sc_cur[w_row * 2 + sub]);
                    q4g_mma_mxfp8_m16n8k32(acc[0][j], af0, b0, b1, sfa0, sfb);
                    q4g_mma_mxfp8_m16n8k32(acc[1][j], af1, b0, b1, sfa1, sfb);
                }

                if (wn == 0 && do_inj_out) {
                    const uint8_t* wrp = ws_cur + (LOW + g) * 64;
                    const uint32_t be0  = *reinterpret_cast<const uint32_t*>(wrp + q4g_swz4_u16(g, sub * 2 + 0) * 16 + t * 4);
                    const uint32_t be1  = *reinterpret_cast<const uint32_t*>(wrp + q4g_swz4_u16(g, sub * 2 + 1) * 16 + t * 4);
                    const uint32_t sfbe = static_cast<uint32_t>(sc_cur[(LOW + g) * 2 + sub]);
                    float ex0[4] = {0.f, 0.f, 0.f, 0.f};
                    float ex1[4] = {0.f, 0.f, 0.f, 0.f};
                    q4g_mma_mxfp8_m16n8k32(ex0, af0, be0, be1, sfa0, sfbe);
                    q4g_mma_mxfp8_m16n8k32(ex1, af1, be0, be1, sfa1, sfbe);
                    if (t < 2) {
                        const int mr0 = wm * 32 + g;
                        const int mr1 = mr0 + 8;
                        const int mr2 = mr0 + 16;
                        const int mr3 = mr0 + 24;
                        ex_acc_s[mr0 * 4 + 2 * t + 0] += ex0[0];
                        ex_acc_s[mr0 * 4 + 2 * t + 1] += ex0[1];
                        ex_acc_s[mr1 * 4 + 2 * t + 0] += ex0[2];
                        ex_acc_s[mr1 * 4 + 2 * t + 1] += ex0[3];
                        ex_acc_s[mr2 * 4 + 2 * t + 0] += ex1[0];
                        ex_acc_s[mr2 * 4 + 2 * t + 1] += ex1[1];
                        ex_acc_s[mr3 * 4 + 2 * t + 0] += ex1[2];
                        ex_acc_s[mr3 * 4 + 2 * t + 1] += ex1[3];
                    }
                }
            }

            if (dg + 1 < 32) {
                stage_a_step(nxt, s, dg + 1, ss_reg);
                cp_wait_g<0>();
                __syncthreads();
            }
        }

        if (c8 == 0) {
            const float rv = rsqrtf(ss_reg * (1.0f / static_cast<float>(D)) + eps);
            rinv_s[r_q] = rv;
            if (r_q < m_loc && rinv_out) {
                rinv_out[static_cast<size_t>(r0 + r_q) * 4 + s] = rv;
            }
        }
        __syncthreads();

        const float rv0 = rinv_s[wm * 32 + g];
        const float rv1 = rinv_s[wm * 32 + g + 8];
        const float rv2 = rinv_s[wm * 32 + 16 + g];
        const float rv3 = rinv_s[wm * 32 + 16 + g + 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tot[0][j][0] = __fmaf_rn(acc[0][j][0], rv0, tot[0][j][0]);
            tot[0][j][1] = __fmaf_rn(acc[0][j][1], rv0, tot[0][j][1]);
            tot[0][j][2] = __fmaf_rn(acc[0][j][2], rv1, tot[0][j][2]);
            tot[0][j][3] = __fmaf_rn(acc[0][j][3], rv1, tot[0][j][3]);
            tot[1][j][0] = __fmaf_rn(acc[1][j][0], rv2, tot[1][j][0]);
            tot[1][j][1] = __fmaf_rn(acc[1][j][1], rv2, tot[1][j][1]);
            tot[1][j][2] = __fmaf_rn(acc[1][j][2], rv3, tot[1][j][2]);
            tot[1][j][3] = __fmaf_rn(acc[1][j][3], rv3, tot[1][j][3]);
        }
        if (wn == 0 && do_inj_out && t < 2) {
            const int mr0 = wm * 32 + g;
            const int mr1 = mr0 + 8;
            const int mr2 = mr0 + 16;
            const int mr3 = mr0 + 24;
            ex_tot_s[mr0 * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[mr0 * 4 + 2 * t + 0], rv0, ex_tot_s[mr0 * 4 + 2 * t + 0]);
            ex_tot_s[mr0 * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[mr0 * 4 + 2 * t + 1], rv0, ex_tot_s[mr0 * 4 + 2 * t + 1]);
            ex_tot_s[mr1 * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[mr1 * 4 + 2 * t + 0], rv1, ex_tot_s[mr1 * 4 + 2 * t + 0]);
            ex_tot_s[mr1 * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[mr1 * 4 + 2 * t + 1], rv1, ex_tot_s[mr1 * 4 + 2 * t + 1]);
            ex_tot_s[mr2 * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[mr2 * 4 + 2 * t + 0], rv2, ex_tot_s[mr2 * 4 + 2 * t + 0]);
            ex_tot_s[mr2 * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[mr2 * 4 + 2 * t + 1], rv2, ex_tot_s[mr2 * 4 + 2 * t + 1]);
            ex_tot_s[mr3 * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[mr3 * 4 + 2 * t + 0], rv3, ex_tot_s[mr3 * 4 + 2 * t + 0]);
            ex_tot_s[mr3 * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[mr3 * 4 + 2 * t + 1], rv3, ex_tot_s[mr3 * 4 + 2 * t + 1]);
        }
        __syncthreads();
    }

    const int mr0 = wm * 32 + g;
    const int mr1 = mr0 + 8;
    const int mr2 = mr0 + 16;
    const int mr3 = mr0 + 24;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = wn * 32 + j * 8 + 2 * t;
        if (mr0 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(act_out + static_cast<size_t>(r0 + mr0) * LOW + col) =
                __floats2bfloat162_rn(silu_f32(tot[0][j][0]), silu_f32(tot[0][j][1]));
        }
        if (mr1 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(act_out + static_cast<size_t>(r0 + mr1) * LOW + col) =
                __floats2bfloat162_rn(silu_f32(tot[0][j][2]), silu_f32(tot[0][j][3]));
        }
        if (mr2 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(act_out + static_cast<size_t>(r0 + mr2) * LOW + col) =
                __floats2bfloat162_rn(silu_f32(tot[1][j][0]), silu_f32(tot[1][j][1]));
        }
        if (mr3 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(act_out + static_cast<size_t>(r0 + mr3) * LOW + col) =
                __floats2bfloat162_rn(silu_f32(tot[1][j][2]), silu_f32(tot[1][j][3]));
        }
    }
    if (wn == 0 && do_inj_out && t < 2) {
        const int col = 2 * t;
        if (mr0 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(inj_out + static_cast<size_t>(r0 + mr0) * 4 + col) =
                __floats2bfloat162_rn(ex_tot_s[mr0 * 4 + col], ex_tot_s[mr0 * 4 + col + 1]);
        }
        if (mr1 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(inj_out + static_cast<size_t>(r0 + mr1) * 4 + col) =
                __floats2bfloat162_rn(ex_tot_s[mr1 * 4 + col], ex_tot_s[mr1 * 4 + col + 1]);
        }
        if (mr2 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(inj_out + static_cast<size_t>(r0 + mr2) * 4 + col) =
                __floats2bfloat162_rn(ex_tot_s[mr2 * 4 + col], ex_tot_s[mr2 * 4 + col + 1]);
        }
        if (mr3 < m_loc) {
            *reinterpret_cast<__nv_bfloat162*>(inj_out + static_cast<size_t>(r0 + mr3) * 4 + col) =
                __floats2bfloat162_rn(ex_tot_s[mr3 * 4 + col], ex_tot_s[mr3 * 4 + col + 1]);
        }
    }
}

template <bool DO_INJECT>
__global__ void __launch_bounds__(256, 2)
k_hc_inject_down_fp16_prefill(__nv_bfloat16* __restrict__ h_inout,
                              const __nv_bfloat16* __restrict__ y_prev,
                              const __nv_bfloat16* __restrict__ inj_prev,
                              const float* __restrict__ hc_norm_f32,
                              const uint8_t* __restrict__ w_down_fp8,
                              const uint8_t* __restrict__ w_down_sc,
                              __nv_bfloat16* __restrict__ act_out,
                              __nv_bfloat16* __restrict__ inj_out,
                              float* __restrict__ rinv_out,
                              int m, int n_down, float eps) {
    constexpr int BM = 32;
    constexpr int D = 2048;
    constexpr int LOW = 256;
    constexpr int W_ROWS = 264;
    constexpr int KG = 128; // 8192 / 64

    const int r0 = static_cast<int>(blockIdx.x) * BM;
    if (r0 >= m) return;
    const int m_loc = (m - r0 < BM) ? (m - r0) : BM;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> all 32 rows (2 x m16) x 32 cols (4 x n8) each
    const int lane = tid & 31;
    const int wn   = warp;       // 0..7 -> 256 cols total
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3
    const int ld_r = lane & 15;
    const int ld_c8 = lane >> 4; // 0..1

    const int r_q  = tid >> 3;   // 0..31 (1 row x 8-elem chunk per thread!)
    const int c8   = tid & 7;    // 0..7 -> 64 cols
    const int sc8  = c8 ^ (r_q & 7);

    const bool do_inj_out = (inj_out != nullptr && n_down > LOW);

    // 44,800 B dynamic SMEM (<= 49.5 KiB -> 2 CTAs/SM in 99 KiB opt-in SMEM!):
    //   w_s[2][264][64]  u8    = 33,792 B (stage stride 16,896 B)
    //   w_sc[2][288][2]  u8    =  1,152 B (stage stride    576 B)
    //   a_s[2][32][64]   half  =  8,192 B (stage stride  2,048 halfs)
    //   inj_s[32][4]     f32   =    512 B
    //   ex_tot_s[32][4]  f32   =    512 B
    //   ex_acc_s[32][4]  f32   =    512 B
    //   rinv_s[32]       f32   =    128 B
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint8_t* w_s      = smem_raw;                                    // 33,792 B
    uint8_t* w_sc     = w_s + 2 * W_ROWS * 64;                       //  1,152 B
    half*    a_s      = reinterpret_cast<half*>(w_sc + 1152);        //  8,192 B
    float*   inj_s    = reinterpret_cast<float*>(a_s + 4096);        //    512 B
    float*   ex_tot_s = inj_s + BM * 4;                              //    512 B
    float*   ex_acc_s = ex_tot_s + BM * 4;                           //    512 B
    float*   rinv_s   = ex_acc_s + BM * 4;                           //    128 B

    if constexpr (DO_INJECT) {
        if (tid < BM * 4) {
            const int rr = tid >> 2;
            const int ss = tid & 3;
            inj_s[tid] = (rr < m_loc)
                ? 2.0f * sigmoid_f32(__bfloat162float(__ldg(inj_prev + static_cast<size_t>(r0 + rr) * 4 + ss)))
                : 0.0f;
        }
    }
    if (do_inj_out && tid < BM * 4) {
        ex_tot_s[tid] = 0.0f;
        ex_acc_s[tid] = 0.0f;
    }

    auto issue_w_stage = [&](int stg, int kb) {
        uint8_t* ws_dst = w_s + stg * (W_ROWS * 64);
        uint8_t* sc_dst = w_sc + stg * 576;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx   = tid + p * 256;
            const int row   = idx >> 2;   // 0..255
            const int c16   = idx & 3;    // 0..3
            const int n64   = row >> 6;   // 0..3
            const int r_loc = row & 63;
            const uint8_t* src = w_down_fp8 + (static_cast<size_t>(n64) * KG + kb) * 4096 + r_loc * 64 + c16 * 16;
            cp16_g(ws_dst + row * 64 + (c16 ^ (row & 3)) * 16, src);
        }
        if (tid < 32) {
            const int n64  = tid >> 3;
            const int c_sc = tid & 7;
            const uint8_t* src = w_down_sc + (static_cast<size_t>(n64) * KG + kb) * 128 + c_sc * 16;
            cp16_g(sc_dst + tid * 16, src);
        }
        if (do_inj_out) {
            if (tid < 32) {
                const int er  = tid >> 2; // 0..7
                const int c16 = tid & 3;
                const bool ok = (LOW + er < n_down);
                const uint8_t* src = w_down_fp8 + (static_cast<size_t>(4) * KG + kb) * 4096 + er * 64 + c16 * 16;
                cp16z_g(ws_dst + (LOW + er) * 64 + (c16 ^ (er & 3)) * 16, src, ok);
            }
            if (tid == 32) {
                const uint8_t* src = w_down_sc + (static_cast<size_t>(4) * KG + kb) * 128;
                cp16z_g(sc_dst + LOW * 2, src, (LOW < n_down));
            }
        }
        cp_commit_g();
    };

    auto ld_h_async = [&](int kb) -> uint4 {
        if (r_q < m_loc) {
            const int s = kb >> 5;
            const int d_col = (kb & 31) * 64 + c8 * 8;
            const __nv_bfloat16* hp = h_inout + (static_cast<size_t>(r0 + r_q) * 4 + s) * D + d_col;
            return q4g_ld_cs_u4(reinterpret_cast<const uint4*>(hp));
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto ld_y_async = [&](int kb) -> uint4 {
        if constexpr (DO_INJECT) {
            if (r_q < m_loc) {
                const int d_col = (kb & 31) * 64 + c8 * 8;
                return __ldg(reinterpret_cast<const uint4*>(y_prev + static_cast<size_t>(r0 + r_q) * D + d_col));
            }
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_a_from_h = [&](int stg, int kb, const uint4& hu, const uint4& yu, float& my_ss) {
        half* adst = a_s + stg * 2048 + r_q * 64 + sc8 * 8;
        if (r_q < m_loc) {
            const int s = kb >> 5;
            const int d_col = (kb & 31) * 64 + c8 * 8;
            const float4 nw0 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + s * D + d_col));
            const float4 nw1 = __ldg(reinterpret_cast<const float4*>(hc_norm_f32 + s * D + d_col + 4));
            uint32_t qraw[4];
            if constexpr (DO_INJECT) {
                const float post_s = inj_s[r_q * 4 + s];
                uint32_t oraw[4];
                auto proc_pair = [&](uint32_t hr, uint32_t yr, float nw_a, float nw_b, uint32_t& out_o, uint32_t& out_q) {
                    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr));
                    const float2 yf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr));
                    const __nv_bfloat162 ob = __floats2bfloat162_rn(__fmaf_rn(post_s, yf.x, hf.x), __fmaf_rn(post_s, yf.y, hf.y));
                    out_o = *reinterpret_cast<const uint32_t*>(&ob);
                    const float2 hv = __bfloat1622float2(ob);
                    my_ss = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, my_ss));
                    const half2 qh = __floats2half2_rn(
                        fminf(fmaxf(hv.x * nw_a, -65504.0f), 65504.0f),
                        fminf(fmaxf(hv.y * nw_b, -65504.0f), 65504.0f));
                    out_q = *reinterpret_cast<const uint32_t*>(&qh);
                };
                proc_pair(hu.x, yu.x, nw0.x, nw0.y, oraw[0], qraw[0]);
                proc_pair(hu.y, yu.y, nw0.z, nw0.w, oraw[1], qraw[1]);
                proc_pair(hu.z, yu.z, nw1.x, nw1.y, oraw[2], qraw[2]);
                proc_pair(hu.w, yu.w, nw1.z, nw1.w, oraw[3], qraw[3]);
                __nv_bfloat16* hp = h_inout + (static_cast<size_t>(r0 + r_q) * 4 + s) * D + d_col;
                st_cs_u4(reinterpret_cast<uint4*>(hp), make_uint4(oraw[0], oraw[1], oraw[2], oraw[3]));
            } else {
                auto proc_pair = [&](uint32_t hr, float nw_a, float nw_b, uint32_t& out_q) {
                    const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr));
                    my_ss = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, my_ss));
                    const half2 qh = __floats2half2_rn(
                        fminf(fmaxf(hv.x * nw_a, -65504.0f), 65504.0f),
                        fminf(fmaxf(hv.y * nw_b, -65504.0f), 65504.0f));
                    out_q = *reinterpret_cast<const uint32_t*>(&qh);
                };
                proc_pair(hu.x, nw0.x, nw0.y, qraw[0]);
                proc_pair(hu.y, nw0.z, nw0.w, qraw[1]);
                proc_pair(hu.z, nw1.x, nw1.y, qraw[2]);
                proc_pair(hu.w, nw1.z, nw1.w, qraw[3]);
            }
            *reinterpret_cast<uint4*>(adst) = make_uint4(qraw[0], qraw[1], qraw[2], qraw[3]);
        } else {
            *reinterpret_cast<uint4*>(adst) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float tot[2][4][4];
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                tot[mi][j][e] = 0.0f;
                acc[mi][j][e] = 0.0f;
            }

    // Prologue: ensure inj_s/ex_* are visible, prefetch kb=0 weights + h_inout + y_prev!
    issue_w_stage(0, 0);
    __syncthreads();
    float my_ss = 0.0f;
    uint4 hu_cur = ld_h_async(0);
    uint4 yu_cur = ld_y_async(0);
    store_a_from_h(0, 0, hu_cur, yu_cur, my_ss);
    cp_wait_g<0>();
    __syncthreads();

    for (int s = 0; s < 4; ++s) {
        const int kb_start = s * 32;
        for (int kbi = 0; kbi < 32; ++kbi) {
            const int kb  = kb_start + kbi;
            const int cur = kb & 1;
            const int nxt = cur ^ 1;

            // Overlap cp.async W[kb+1] AND DRAM h_inout[kb+1]/y_prev[kb+1] with all 32 FP16 MMAs!
            uint4 hu_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 yu_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kb + 1 < KG) {
                issue_w_stage(nxt, kb + 1);
                hu_nxt = ld_h_async(kb + 1);
                yu_nxt = ld_y_async(kb + 1);
            }

            const half*    as_cur = a_s  + cur * 2048;
            const uint8_t* ws_cur = w_s  + cur * (W_ROWS * 64);
            const uint8_t* sc_cur = w_sc + cur * 576;

            float ex0[4] = {0.f, 0.f, 0.f, 0.f};
            float ex1[4] = {0.f, 0.f, 0.f, 0.f};
            if (wn == 0 && do_inj_out && t < 2) {
                ex0[0] = ex_acc_s[(g + 0)  * 4 + 2 * t + 0];
                ex0[1] = ex_acc_s[(g + 0)  * 4 + 2 * t + 1];
                ex0[2] = ex_acc_s[(g + 8)  * 4 + 2 * t + 0];
                ex0[3] = ex_acc_s[(g + 8)  * 4 + 2 * t + 1];
                ex1[0] = ex_acc_s[(g + 16) * 4 + 2 * t + 0];
                ex1[1] = ex_acc_s[(g + 16) * 4 + 2 * t + 1];
                ex1[2] = ex_acc_s[(g + 24) * 4 + 2 * t + 0];
                ex1[3] = ex_acc_s[(g + 24) * 4 + 2 * t + 1];
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                half2 h_sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int w_row = wn * 32 + j * 8 + g;
                    h_sc[j] = __float2half2_rn(ue8m0_to_f32(sc_cur[w_row * 2 + sub]));
                }
                const half2 h_sc_ex = (wn == 0 && do_inj_out && (LOW + g < n_down))
                    ? __float2half2_rn(ue8m0_to_f32(sc_cur[(LOW + g) * 2 + sub]))
                    : __float2half2_rn(0.0f);

#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int c8_swz = ((sub * 4 + k16 * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                    uint32_t af0[4], af1[4];
                    ldmatrix4_g(af0, as_cur + ld_r * 64 + c8_swz);
                    ldmatrix4_g(af1, as_cur + (16 + ld_r) * 64 + c8_swz);

#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int w_row = wn * 32 + j * 8 + g;
                        const uint8_t* wp = ws_cur + w_row * 64 + ((sub * 2 + k16) ^ (w_row & 3)) * 16;
                        const half2 h0 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const uint16_t*>(wp + 2 * t), __NV_E4M3)), h_sc[j]);
                        const half2 h1 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const uint16_t*>(wp + 2 * t + 8), __NV_E4M3)), h_sc[j]);
                        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                        mma_f16_m16n8k16_g(acc[0][j], af0, b);
                        mma_f16_m16n8k16_g(acc[1][j], af1, b);
                    }
                    if (wn == 0 && do_inj_out) {
                        const uint8_t* wp = ws_cur + (LOW + g) * 64 + ((sub * 2 + k16) ^ (g & 3)) * 16;
                        const half2 h0 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const uint16_t*>(wp + 2 * t), __NV_E4M3)), h_sc_ex);
                        const half2 h1 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const uint16_t*>(wp + 2 * t + 8), __NV_E4M3)), h_sc_ex);
                        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                        mma_f16_m16n8k16_g(ex0, af0, b);
                        mma_f16_m16n8k16_g(ex1, af1, b);
                    }
                }
            }

            if (wn == 0 && do_inj_out && t < 2) {
                ex_acc_s[(g + 0)  * 4 + 2 * t + 0] = ex0[0];
                ex_acc_s[(g + 0)  * 4 + 2 * t + 1] = ex0[1];
                ex_acc_s[(g + 8)  * 4 + 2 * t + 0] = ex0[2];
                ex_acc_s[(g + 8)  * 4 + 2 * t + 1] = ex0[3];
                ex_acc_s[(g + 16) * 4 + 2 * t + 0] = ex1[0];
                ex_acc_s[(g + 16) * 4 + 2 * t + 1] = ex1[1];
                ex_acc_s[(g + 24) * 4 + 2 * t + 0] = ex1[2];
                ex_acc_s[(g + 24) * 4 + 2 * t + 1] = ex1[3];
            }

            if (kbi + 1 < 32) {
                store_a_from_h(nxt, kb + 1, hu_nxt, yu_nxt, my_ss);
                cp_wait_g<0>();
                __syncthreads();
            } else {
                // End of stream s: 3-shuffle RMS reduction ONCE per stream!
                float ss = my_ss;
                ss += __shfl_xor_sync(0xffffffffu, ss, 4);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                if (c8 == 0 && r_q < m_loc) {
                    const float rv = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
                    rinv_s[r_q] = rv;
                    if (rinv_out) rinv_out[static_cast<size_t>(r0 + r_q) * 4 + s] = rv;
                }
                my_ss = 0.0f;
                if (kb + 1 < KG) {
                    store_a_from_h(nxt, kb + 1, hu_nxt, yu_nxt, my_ss);
                    cp_wait_g<0>();
                }
                __syncthreads();

                const float rv0 = (g < m_loc) ? rinv_s[g] : 0.0f;
                const float rv1 = (g + 8 < m_loc) ? rinv_s[g + 8] : 0.0f;
                const float rv2 = (g + 16 < m_loc) ? rinv_s[g + 16] : 0.0f;
                const float rv3 = (g + 24 < m_loc) ? rinv_s[g + 24] : 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tot[0][j][0] = __fmaf_rn(acc[0][j][0], rv0, tot[0][j][0]);
                    tot[0][j][1] = __fmaf_rn(acc[0][j][1], rv0, tot[0][j][1]);
                    tot[0][j][2] = __fmaf_rn(acc[0][j][2], rv1, tot[0][j][2]);
                    tot[0][j][3] = __fmaf_rn(acc[0][j][3], rv1, tot[0][j][3]);
                    tot[1][j][0] = __fmaf_rn(acc[1][j][0], rv2, tot[1][j][0]);
                    tot[1][j][1] = __fmaf_rn(acc[1][j][1], rv2, tot[1][j][1]);
                    tot[1][j][2] = __fmaf_rn(acc[1][j][2], rv3, tot[1][j][2]);
                    tot[1][j][3] = __fmaf_rn(acc[1][j][3], rv3, tot[1][j][3]);
                    acc[0][j][0] = 0.0f; acc[0][j][1] = 0.0f; acc[0][j][2] = 0.0f; acc[0][j][3] = 0.0f;
                    acc[1][j][0] = 0.0f; acc[1][j][1] = 0.0f; acc[1][j][2] = 0.0f; acc[1][j][3] = 0.0f;
                }
                if (wn == 0 && do_inj_out && t < 2) {
                    ex_tot_s[(g + 0)  * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[(g + 0)  * 4 + 2 * t + 0], rv0, ex_tot_s[(g + 0)  * 4 + 2 * t + 0]);
                    ex_tot_s[(g + 0)  * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[(g + 0)  * 4 + 2 * t + 1], rv0, ex_tot_s[(g + 0)  * 4 + 2 * t + 1]);
                    ex_tot_s[(g + 8)  * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[(g + 8)  * 4 + 2 * t + 0], rv1, ex_tot_s[(g + 8)  * 4 + 2 * t + 0]);
                    ex_tot_s[(g + 8)  * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[(g + 8)  * 4 + 2 * t + 1], rv1, ex_tot_s[(g + 8)  * 4 + 2 * t + 1]);
                    ex_tot_s[(g + 16) * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[(g + 16) * 4 + 2 * t + 0], rv2, ex_tot_s[(g + 16) * 4 + 2 * t + 0]);
                    ex_tot_s[(g + 16) * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[(g + 16) * 4 + 2 * t + 1], rv2, ex_tot_s[(g + 16) * 4 + 2 * t + 1]);
                    ex_tot_s[(g + 24) * 4 + 2 * t + 0] = __fmaf_rn(ex_acc_s[(g + 24) * 4 + 2 * t + 0], rv3, ex_tot_s[(g + 24) * 4 + 2 * t + 0]);
                    ex_tot_s[(g + 24) * 4 + 2 * t + 1] = __fmaf_rn(ex_acc_s[(g + 24) * 4 + 2 * t + 1], rv3, ex_tot_s[(g + 24) * 4 + 2 * t + 1]);
                    ex_acc_s[(g + 0)  * 4 + 2 * t + 0] = 0.0f; ex_acc_s[(g + 0)  * 4 + 2 * t + 1] = 0.0f;
                    ex_acc_s[(g + 8)  * 4 + 2 * t + 0] = 0.0f; ex_acc_s[(g + 8)  * 4 + 2 * t + 1] = 0.0f;
                    ex_acc_s[(g + 16) * 4 + 2 * t + 0] = 0.0f; ex_acc_s[(g + 16) * 4 + 2 * t + 1] = 0.0f;
                    ex_acc_s[(g + 24) * 4 + 2 * t + 0] = 0.0f; ex_acc_s[(g + 24) * 4 + 2 * t + 1] = 0.0f;
                }
            }
        }
    }

    // Coalesced 128-bit streaming epilogue through dead SMEM (16,384 B <= 43,648 B; ex_tot_s untouched!)
    __syncthreads();
    __nv_bfloat16* ep_s = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r_a = m16 * 16 + g;
        const int r_b = r_a + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_l = wn * 32 + j * 8 + 2 * t;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(silu_f32(tot[m16][j][0]), silu_f32(tot[m16][j][1]));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(silu_f32(tot[m16][j][2]), silu_f32(tot[m16][j][3]));
            *reinterpret_cast<uint32_t*>(ep_s + r_a * LOW + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(ep_s + r_b * LOW + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
        }
    }
    __syncthreads();

    const int c8_ep = tid & 31;  // 32 lanes/row = 256 cols = 512B contiguous!
    const int r_ep  = tid >> 5;  // 0..7
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rr = r_ep + p * 8;
        if (rr < m_loc) {
            const uint4 v = *reinterpret_cast<const uint4*>(ep_s + rr * LOW + c8_ep * 8);
            st_cs_u4(reinterpret_cast<uint4*>(act_out + static_cast<size_t>(r0 + rr) * LOW + c8_ep * 8), v);
        }
    }
    if (do_inj_out && tid < m_loc) {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(ex_tot_s[tid * 4 + 0], ex_tot_s[tid * 4 + 1]);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(ex_tot_s[tid * 4 + 2], ex_tot_s[tid * 4 + 3]);
        uint2 v2;
        v2.x = *reinterpret_cast<const uint32_t*>(&p0);
        v2.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(inj_out + static_cast<size_t>(r0 + tid) * 4) = v2;
    }
}

__global__ void __launch_bounds__(512, 2)
k_hc_up_mxfp8_prefill(const __nv_bfloat16* __restrict__ h_in,
                      const float* __restrict__ rinv_in,
                      const float* __restrict__ hc_norm_f32,
                      const uint8_t* __restrict__ w_up_fp8,
                      const uint8_t* __restrict__ w_up_sc,
                      const __nv_bfloat16* __restrict__ act_in,
                      __nv_bfloat16* __restrict__ x_out,
                      int m, int d) {
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int LOW = 256;
    constexpr int KG = 4;

    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int r0   = static_cast<int>(blockIdx.y) * BM;
    if (col0 >= d || r0 >= m) return;
    const int m_loc = (m - r0 < BM) ? (m - r0) : BM;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15 -> 2 (M: 16 rows) x 8 (N: 16 cols = 128 cols total)
    const int lane = tid & 31;
    const int wm   = warp >> 3;  // 0..1
    const int wn   = warp & 7;   // 0..7
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3
    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = lane >> 4;

    const int hr = tid >> 4;     // 0..31 (row for H_s / x_out / act_in)
    const int hc = tid & 15;     // 0..15 (16 x 8 elems = 128 cols)

    __shared__ __align__(128) uint8_t A_fp8[KG * BM * 64];     //  8,192 B
    __shared__ __align__(16)  uint8_t A_sc[BM * 8];            //    256 B
    __shared__ __align__(128) __nv_bfloat16 H_s[2][BM][BN];    // 16,384 B (double-buffered!)
    __shared__ __align__(16)  float   rinv_s[BM * 4];          //    512 B
    __shared__ __align__(16)  float   nw_s[4][BN];             //  2,048 B

    // 1. Quantize act_in[32, 256] once per CTA (2x less redundant re-quant than BN=64!)
    const int c8 = hc & 7;
    const int kb_half = hc >> 3; // 0..1
    const int row_g = r0 + hr;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int kb = p * 2 + kb_half;
        float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (hr < m_loc) {
            const uint4 au = __ldg(reinterpret_cast<const uint4*>(
                act_in + static_cast<size_t>(row_g) * LOW + kb * 64 + c8 * 8));
            const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[q]));
                f[2 * q + 0] = f2.x;
                f[2 * q + 1] = f2.y;
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(f[e]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float inv;
        const uint8_t ae = q4g_ue8m0_from_amax(amax, inv);
        const uint2 q8 = q4g_pack8_e4m3(f, inv);
        *reinterpret_cast<uint2*>(A_fp8 + (kb * BM + hr) * 64 + q4g_swz4_u16(hr, c8 >> 1) * 16 + (c8 & 1) * 8) = q8;
        if ((c8 & 3) == 0) {
            A_sc[hr * 8 + kb * 2 + (c8 >> 2)] = ae;
        }
    }
    if (tid < BM * 4) {
        const int rr = tid >> 2;
        const int ss = tid & 3;
        rinv_s[tid] = (rr < m_loc) ? __ldg(rinv_in + static_cast<size_t>(r0 + rr) * 4 + ss) : 0.0f;
    }
    // Load all 4 streams' hc_norm_f32 (exact 512 threads = 4 x 128 floats)
    nw_s[tid >> 7][tid & 127] = __ldg(hc_norm_f32 + (tid >> 7) * d + col0 + (tid & 127));
    // Preload stream 0 of H_in (exact 512 threads = 32 x 16 uint4s, 100% coalesced 128B streaming reads)
    if (hr < m_loc) {
        *reinterpret_cast<uint4*>(&H_s[0][hr][hc * 8]) = q4g_ld_cs_u4(reinterpret_cast<const uint4*>(
            h_in + (static_cast<size_t>(row_g) * 4 + 0) * d + col0 + hc * 8));
    } else {
        *reinterpret_cast<uint4*>(&H_s[0][hr][hc * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float out_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int mr0 = wm * 16 + g;
    const int mr1 = mr0 + 8;
    const int ra  = wm * 16 + ld_r_a;

    // 2. 4-stream loop with ZERO inner-loop barriers (direct L2 __ldg of W_up + double-buffered H_s)
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        if (s + 1 < 4) {
            if (hr < m_loc) {
                *reinterpret_cast<uint4*>(&H_s[nxt][hr][hc * 8]) = q4g_ld_cs_u4(reinterpret_cast<const uint4*>(
                    h_in + (static_cast<size_t>(row_g) * 4 + (s + 1)) * d + col0 + hc * 8));
            } else {
                *reinterpret_cast<uint4*>(&H_s[nxt][hr][hc * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        float gate_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const int ng0   = s * d + col0 + wn * 16 + g;
        const int ng1   = ng0 + 8;
        const int n64_0 = ng0 >> 6;
        const int rl_0  = ng0 & 63;
        const int n64_1 = ng1 >> 6;
        const int rl_1  = ng1 & 63;
        const uint8_t* wfp8_0 = w_up_fp8 + static_cast<size_t>(n64_0) * KG * 4096 + rl_0 * 64 + t * 4;
        const uint8_t* wsc_0  = w_up_sc  + static_cast<size_t>(n64_0) * KG * 128  + rl_0 * 2;
        const uint8_t* wfp8_1 = w_up_fp8 + static_cast<size_t>(n64_1) * KG * 4096 + rl_1 * 64 + t * 4;
        const uint8_t* wsc_1  = w_up_sc  + static_cast<size_t>(n64_1) * KG * 128  + rl_1 * 2;

#pragma unroll
        for (int kb = 0; kb < KG; ++kb) {
            const uint16_t sp0 = __ldg(reinterpret_cast<const uint16_t*>(wsc_0 + kb * 128));
            const uint16_t sp1 = __ldg(reinterpret_cast<const uint16_t*>(wsc_1 + kb * 128));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t af[4];
                ldmatrix4_g(af, A_fp8 + (kb * BM + ra) * 64 + q4g_swz4_u16(ra, sub * 2 + ld_c_a) * 16);
                const uint32_t sfa = static_cast<uint32_t>(A_sc[(wm * 16 + g + (t & 1) * 8) * 8 + kb * 2 + sub]);

                const uint32_t b00 = __ldg(reinterpret_cast<const uint32_t*>(wfp8_0 + kb * 4096 + sub * 32));
                const uint32_t b01 = __ldg(reinterpret_cast<const uint32_t*>(wfp8_0 + kb * 4096 + sub * 32 + 16));
                const uint32_t sfb0 = (sub == 0) ? (sp0 & 0xFFu) : (sp0 >> 8);
                q4g_mma_mxfp8_m16n8k32(gate_acc[0], af, b00, b01, sfa, sfb0);

                const uint32_t b10 = __ldg(reinterpret_cast<const uint32_t*>(wfp8_1 + kb * 4096 + sub * 32));
                const uint32_t b11 = __ldg(reinterpret_cast<const uint32_t*>(wfp8_1 + kb * 4096 + sub * 32 + 16));
                const uint32_t sfb1 = (sub == 0) ? (sp1 & 0xFFu) : (sp1 >> 8);
                q4g_mma_mxfp8_m16n8k32(gate_acc[1], af, b10, b11, sfa, sfb1);
            }
        }

        const float rv0 = rinv_s[mr0 * 4 + s];
        const float rv1 = rinv_s[mr1 * 4 + s];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c_loc = wn * 16 + j * 8 + 2 * t;
            const float nw0 = nw_s[s][c_loc];
            const float nw1 = nw_s[s][c_loc + 1];
            const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&H_s[cur][mr0][c_loc]));
            const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&H_s[cur][mr1][c_loc]));
            out_acc[j][0] = __fmaf_rn(sigmoid_f32(gate_acc[j][0]), h0.x * rv0 * nw0, out_acc[j][0]);
            out_acc[j][1] = __fmaf_rn(sigmoid_f32(gate_acc[j][1]), h0.y * rv0 * nw1, out_acc[j][1]);
            out_acc[j][2] = __fmaf_rn(sigmoid_f32(gate_acc[j][2]), h1.x * rv1 * nw0, out_acc[j][2]);
            out_acc[j][3] = __fmaf_rn(sigmoid_f32(gate_acc[j][3]), h1.y * rv1 * nw1, out_acc[j][3]);
        }
        if (s + 1 < 4) {
            __syncthreads();
        }
    }

    // 3. Reuse H_s[0] (already free after s=2 barrier since s=3 read H_s[1]) for 100% coalesced 128B streaming store
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c_loc = wn * 16 + j * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&H_s[0][mr0][c_loc]) =
            __floats2bfloat162_rn(out_acc[j][0] * 0.25f, out_acc[j][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(&H_s[0][mr1][c_loc]) =
            __floats2bfloat162_rn(out_acc[j][2] * 0.25f, out_acc[j][3] * 0.25f);
    }
    __syncthreads();

    if (hr < m_loc) {
        const uint4 xu = *reinterpret_cast<const uint4*>(&H_s[0][hr][hc * 8]);
        st_cs_u4(reinterpret_cast<uint4*>(x_out + static_cast<size_t>(row_g) * d + col0 + hc * 8), xu);
    }
}


// ============================================================================
// 23. Wave-2 Native Qwen4 QSA Sparse Prefill Indexer (B = 2048 = 32 x 64-tok blocks)
//     - k_qsa_prep_pool      : RMSNorm + NeoX partial RoPE on Q_idx[T,4,128] & 4x mean-pooled K_idx[T/4,128]
//     - k_qsa_score_blockmask: BF16 m16n8k16 TC scoring Q_idx[4r,4h,128] @ K_pool[16,128]^T -> top-32 bitmask
// ============================================================================

__device__ __forceinline__ void mma_bf16_m16n8k16_g(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix2_g(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_ptr_g(p)));
}

__global__ void __launch_bounds__(128, 4)
k_qsa_prep_pool(const __nv_bfloat16* __restrict__ idx_qk,
                const __nv_bfloat16* __restrict__ q_nw,
                const __nv_bfloat16* __restrict__ k_nw,
                __nv_bfloat16* __restrict__ q_idx_out,
                __nv_bfloat16* __restrict__ k_pool_out,
                int t, int start_pos, int rope_dim, float rope_theta, float eps) {
    // Grid: (t, 5), Block: 128 threads (1 thread = 1 head_dim element, hd_idx = 128).
    // blockIdx.y = 0..3 -> Q heads 0..3; blockIdx.y = 4 -> K pooled (only active when (r & 3) == 0).
    constexpr int DI = 128;
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= t || h >= 5 || d >= DI) return;

    const bool is_k = (h == 4);
    if (is_k && (r & 3) != 0) return;

    float v_val = 0.0f;
    float pos_f = static_cast<float>(start_pos + r);
    if (!is_k) {
        v_val = __bfloat162float(idx_qk[static_cast<size_t>(r) * 640 + h * DI + d]);
    } else {
        const int rem = imin_g(4, t - r);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < rem) {
                sum += __bfloat162float(idx_qk[static_cast<size_t>(r + i) * 640 + 4 * DI + d]);
            }
        }
        v_val = sum / static_cast<float>(rem);
        pos_f = static_cast<float>(start_pos + r);
    }

    const int warp = d >> 5;
    const int lane = d & 31;
    float ss = v_val * v_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[4];
    __shared__ float normed_s[DI];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? ws[lane] : 0.0f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (lane == 0) ws[0] = rsqrtf(s * (1.0f / static_cast<float>(DI)) + eps);
    }
    __syncthreads();

    const float nw = __bfloat162float((is_k ? k_nw : q_nw)[d]);
    normed_s[d] = v_val * ws[0] * nw;
    __syncthreads();

    const int half_r = rope_dim >> 1;
    float out_v = normed_s[d];
    if (d < rope_dim) {
        const int pair_d = (d < half_r) ? d : (d - half_r);
        const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) / static_cast<float>(rope_dim));
        float s_ang, c_ang;
        __sincosf(pos_f * freq, &s_ang, &c_ang);
        const float x0 = normed_s[pair_d];
        const float x1 = normed_s[pair_d + half_r];
        out_v = (d < half_r) ? (x0 * c_ang - x1 * s_ang) : (x0 * s_ang + x1 * c_ang);
    }

    if (!is_k) {
        q_idx_out[(static_cast<size_t>(r) * 4 + h) * DI + d] = __float2bfloat16_rn(out_v);
    } else {
        const int cg = (start_pos + r) >> 2;
        k_pool_out[static_cast<size_t>(cg) * DI + d] = __float2bfloat16_rn(out_v);
    }
}

__global__ void __launch_bounds__(128, 3)
k_qsa_score_blockmask(const __nv_bfloat16* __restrict__ q_idx,
                      const __nv_bfloat16* __restrict__ k_pool,
                      uint32_t* __restrict__ block_mask,
                      int t, int s, int q_offset, int budget_blocks) {
    // Grid: n_qgrps = (t + 3) / 4, Block: 128 threads (4 warps).
    // Scores Q_idx[4 rows x 4 heads, 128] against K_pool[16 compressed keys/block, 128] via BF16 m16n8k16 TC.
    constexpr int DI = 128;
    constexpr int MAX_BLKS = 512; // supports S <= 32768 (512 * 64-tok blocks)

    const int g4 = static_cast<int>(blockIdx.x);
    const int n_qgrps = (t + 3) >> 2;
    if (g4 >= n_qgrps) return;

    const int n_blks     = (s + 63) >> 6;
    const int mask_words = (n_blks + 31) >> 5;
    const int last_q     = imin_g(t - 1, g4 * 4 + 3);
    const int max_key    = imin_g(s - 1, q_offset + last_q);
    const int max_blk    = (max_key >= 0) ? imin_g(n_blks, (max_key >> 6) + 1) : 0;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5; // 0..3
    const int lane = tid & 31;

    uint32_t* dst_mask = block_mask + static_cast<size_t>(g4) * mask_words;

    // Fast path: all causal blocks fit in budget (e.g., pos < 2048) -> mark all valid blocks 1!
    if (max_blk <= budget_blocks) {
        if (tid < mask_words) {
            const int rem = max_blk - (tid << 5);
            uint32_t w = 0u;
            if (rem >= 32) w = 0xffffffffu;
            else if (rem > 0) w = (1u << rem) - 1u;
            dst_mask[tid] = w;
        }
        return;
    }

    __shared__ __align__(128) __nv_bfloat16 Q_s[16][DI];     //  4,096 B (swizzled by 16B chunks)
    __shared__ __align__(128) __nv_bfloat16 K_s[4][16][DI];  // 16,384 B (1 warp-private 16x128 tile each)
    __shared__ float blk_scores[MAX_BLKS];                   //  2,048 B
    __shared__ uint32_t mask_s[16];                          //     64 B
    __shared__ float red_v[4];
    __shared__ int   red_i[4];

    // 1. Load 4 query rows x 4 heads = 16 rows x 128 BF16 into Q_s with bank-free 16B swizzle
    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int qr  = idx >> 4;  // 0..15 -> (r_loc = qr>>2, h = qr&3)
        const int c16 = idx & 15;  // 0..15 -> 8 BF16 each
        const int r_abs = g4 * 4 + (qr >> 2);
        const int swz_c = c16 ^ (qr & 7);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r_abs < t) {
            v = __ldg(reinterpret_cast<const uint4*>(
                q_idx + (static_cast<size_t>(r_abs) * 4 + (qr & 3)) * DI + c16 * 8));
        }
        *reinterpret_cast<uint4*>(&Q_s[qr][swz_c * 8]) = v;
    }
    if (tid < 16) mask_s[tid] = 0u;
    __syncthreads();

    // 2. Each warp scores kb = warp, warp+4, ... < max_blk using BF16 m16n8k16 Tensor Core
    const int s_pool = (s + 3) >> 2;
    const int ra     = lane & 15;       // 0..15 for ldmatrix.x4 A
    const int ca_sub = lane >> 4;       // 0..1
    const int rb     = lane & 7;        // 0..7 for ldmatrix.x2 B
    const int cb_sub = (lane >> 3) & 1; // 0..1

    for (int kb = warp; kb < max_blk; kb += 4) {
        // Load 16 compressed keys (16 x 128 BF16 = 256 uint4 = 8 uint4/lane) into warp's K_s[warp]
        const int cg0 = kb * 16;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = lane + p * 32;
            const int kr  = idx >> 4;  // 0..15
            const int c16 = idx & 15;  // 0..15
            const int cg  = cg0 + kr;
            const int swz_c = c16 ^ (kr & 7);
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (cg < s_pool) {
                kv = __ldg(reinterpret_cast<const uint4*>(k_pool + static_cast<size_t>(cg) * DI + c16 * 8));
            }
            *reinterpret_cast<uint4*>(&K_s[warp][kr][swz_c * 8]) = kv;
        }
        __syncwarp();

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            uint32_t af[4], bf0[2], bf1[2];
            const int ac = (k16 * 2 + ca_sub) ^ (ra & 7);
            ldmatrix4_g(af, &Q_s[ra][ac * 8]);
            const int bc0 = (k16 * 2 + cb_sub) ^ (rb & 7);
            ldmatrix2_g(bf0, &K_s[warp][rb][bc0 * 8]);
            const int bc1 = (k16 * 2 + cb_sub) ^ ((rb + 8) & 7);
            ldmatrix2_g(bf1, &K_s[warp][rb + 8][bc1 * 8]);
            mma_bf16_m16n8k16_g(acc[0], af, bf0);
            mma_bf16_m16n8k16_g(acc[1], af, bf1);
        }

        // ReLU then sum over the 4 indexer heads (g = 0..3 for row 0/2, g = 4..7 for row 1/3 -> xor 4 & xor 8!)
        float best = -1e30f;
#pragma unroll
        for (int n8 = 0; n8 < 2; ++n8) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = fmaxf(0.0f, acc[n8][e]);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                best = fmaxf(best, v);
            }
        }
        // Max over all 4 query rows (xor 16) and all 16 compressed keys (xor 1, 2)
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 1));
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 16));
        if (lane == 0 && kb < MAX_BLKS) {
            blk_scores[kb] = best;
        }
    }
    __syncthreads();

    // 3. Force sink block 0 and local causal blocks (max_blk-1, max_blk-2), then exact top-K selection
    const int eff_blks = imin_g(max_blk, MAX_BLKS);
    if (tid == 0) {
        if (eff_blks > 0) blk_scores[0] = 1e30f;
        if (eff_blks > 1) blk_scores[eff_blks - 1] = 1e30f;
        if (eff_blks > 2) blk_scores[eff_blks - 2] = 1e30f;
    }
    __syncthreads();

    float sv[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int kb = tid + u * 128;
        sv[u] = (kb < eff_blks) ? blk_scores[kb] : -1e30f;
    }

    const int k_pick = imin_g(budget_blocks, eff_blks);
    for (int it = 0; it < k_pick; ++it) {
        float lv = -1e30f;
        int   li = -1;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int kb = tid + u * 128;
            if (sv[u] > lv) { lv = sv[u]; li = kb; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, li, off);
            if (ov > lv || (ov == lv && oi >= 0 && (li < 0 || oi < li))) { lv = ov; li = oi; }
        }
        if (lane == 0) {
            red_v[warp] = lv;
            red_i[warp] = li;
        }
        __syncthreads();

        int win = -1;
        if (warp == 0) {
            float wv = (lane < 4) ? red_v[lane] : -1e30f;
            int   wi = (lane < 4) ? red_i[lane] : -1;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                red_i[0] = wi;
                if (wi >= 0) mask_s[wi >> 5] |= (1u << (wi & 31));
            }
        }
        __syncthreads();
        win = red_i[0];
        if (win >= 0 && (win & 127) == tid) {
            sv[win >> 7] = -1e30f;
        }
    }

    if (tid < mask_words) {
        dst_mask[tid] = (tid < 16) ? mask_s[tid] : 0u;
    }
}

// ============================================================================
// 24. Wave-4 Fused DFlash2 Kernels (0-spill, warp-shuffle RoPE, single-pass)
//     - k_dflash2_embed_rms          : embed_bf16 + layers[0].input_ln
//     - k_dflash2_dyn_conv_rms       : dyn_conv(branch=1) + residual + next RMSNorm
//     - k_dflash2_dyn_conv_mask_rms  : layer-4 dyn_conv + residual + gather_masks + final_norm
//     - k_dflash2_qkv_norm_rope      : split fused [Q|K|V] + warp-shuffle Q/K RMSNorm + NeoX RoPE
//     - k_dflash2_kv_absorb          : split fused [K|V] + warp-shuffle K RMSNorm + NeoX RoPE + ring scatter
// ============================================================================

__device__ __forceinline__ float q4g_bf16_round_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void __launch_bounds__(256, 4)
k_dflash2_embed_rms(const __nv_bfloat16* __restrict__ table_bf16,
                    const int32_t* __restrict__ ids_i32,
                    const __nv_bfloat16* __restrict__ norm_w_bf16,
                    __nv_bfloat16* __restrict__ h_out,
                    __nv_bfloat16* __restrict__ x_out,
                    int m, int d, int vocab, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok  = ids_i32[row];
    const bool valid = (tok >= 0 && tok < vocab);
    const size_t row_off = static_cast<size_t>(row) * d;

    __shared__ float ws[8];

    if (d == 2048) {
        const int c = tid * 8;
        uint4 ev = valid ? __ldg(reinterpret_cast<const uint4*>(
                               table_bf16 + static_cast<size_t>(tok) * d + c))
                         : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(h_out + row_off + c) = ev;

        const uint32_t raw[4] = {ev.x, ev.y, ev.z, ev.w};
        float v[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
            v[2 * j + 0] = f2.x;
            v[2 * j + 1] = f2.y;
            ss = __fmaf_rn(f2.x, f2.x, __fmaf_rn(f2.y, f2.y, ss));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) ws[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) ws[0] = rsqrtf(s * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float rinv = ws[0];

        const uint4 nw_u = __ldg(reinterpret_cast<const uint4*>(norm_w_bf16 + c));
        const uint32_t nw_raw[4] = {nw_u.x, nw_u.y, nw_u.z, nw_u.w};
        uint32_t out_raw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw[j]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                v[2 * j + 0] * rinv * nf.x,
                v[2 * j + 1] * rinv * nf.y);
            out_raw[j] = *reinterpret_cast<const uint32_t*>(&o);
        }
        *reinterpret_cast<uint4*>(x_out + row_off + c) =
            make_uint4(out_raw[0], out_raw[1], out_raw[2], out_raw[3]);
        pdl_launch();
        return;
    }

    float ss = 0.0f;
    for (int c = tid; c < d; c += 256) {
        const __nv_bfloat16 bv = valid ? table_bf16[static_cast<size_t>(tok) * d + c] : __float2bfloat16_rn(0.0f);
        h_out[row_off + c] = bv;
        const float fv = __bfloat162float(bv);
        ss = __fmaf_rn(fv, fv, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float rinv = ws[0];
    for (int c = tid; c < d; c += 256) {
        const float fv = __bfloat162float(h_out[row_off + c]);
        const float nw = __bfloat162float(norm_w_bf16[c]);
        x_out[row_off + c] = __float2bfloat16_rn(fv * rinv * nw);
    }
}

__global__ void __launch_bounds__(256, 4)
k_dflash2_dyn_conv_rms(const __nv_bfloat16* __restrict__ x,
                       const __nv_bfloat16* __restrict__ dyn,
                       const __nv_bfloat16* __restrict__ base_kernel,
                       const __nv_bfloat16* residual,
                       const __nv_bfloat16* __restrict__ norm_w,
                       __nv_bfloat16* h_out,
                       __nv_bfloat16* __restrict__ x_out,
                       int rows, int d, int group, int branch, int block_rows, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    pdl_launch();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groups = d / group;
    const int local_r = row % block_rows;
    const size_t row_off = static_cast<size_t>(row) * d;
    const size_t dyn_row_base = static_cast<size_t>(row) * (4 * groups);
    const size_t b0_off = static_cast<size_t>(branch * 2 + 0) * d;
    const size_t b1_off = static_cast<size_t>(branch * 2 + 1) * d;
    const size_t d0_off = dyn_row_base + static_cast<size_t>(branch * 2 + 0) * groups;
    const size_t d1_off = dyn_row_base + static_cast<size_t>(branch * 2 + 1) * groups;

    __shared__ float ws[8];

    if (d == 2048 && group == 16) {
        const int c = tid * 8;
        const int g = tid >> 1;  // all 8 elements share the same group (16 elems/group)
        const uint4 bk0u = __ldg(reinterpret_cast<const uint4*>(base_kernel + b0_off + c));
        const uint4 bk1u = (local_r >= 1)
            ? __ldg(reinterpret_cast<const uint4*>(base_kernel + b1_off + c))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 nwu = __ldg(reinterpret_cast<const uint4*>(norm_w + c));
        pdl_wait();

        const uint16_t d0_raw = ld_u16_pdl(dyn + d0_off + g);
        const float df0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&d0_raw));
        const uint16_t d1_raw = (local_r >= 1) ? ld_u16_pdl(dyn + d1_off + g) : 0u;
        const float df1 = (local_r >= 1) ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&d1_raw)) : 0.0f;

        const uint4 x0u = ld_v4_pdl(x + row_off + c);
        const uint4 x1u = (local_r >= 1)
            ? ld_v4_pdl(x + static_cast<size_t>(row - 1) * d + c)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 resu = residual
            ? ld_v4_pdl(residual + row_off + c)
            : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t x0r[4] = {x0u.x, x0u.y, x0u.z, x0u.w};
        const uint32_t bk0r[4] = {bk0u.x, bk0u.y, bk0u.z, bk0u.w};
        const uint32_t x1r[4] = {x1u.x, x1u.y, x1u.z, x1u.w};
        const uint32_t bk1r[4] = {bk1u.x, bk1u.y, bk1u.z, bk1u.w};
        const uint32_t resr[4] = {resu.x, resu.y, resu.z, resu.w};

        uint32_t h_raw[4];
        float hv[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0r[j]));
            const float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bk0r[j]));
            float a0 = (bf0.x + df0) * xf0.x;
            float a1 = (bf0.y + df0) * xf0.y;
            if (local_r >= 1) {
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1r[j]));
                const float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bk1r[j]));
                a0 += (bf1.x + df1) * xf1.x;
                a1 += (bf1.y + df1) * xf1.y;
            }
            if (residual) {
                const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&resr[j]));
                a0 += rf.x;
                a1 += rf.y;
            }
            const __nv_bfloat162 hb = __floats2bfloat162_rn(a0, a1);
            h_raw[j] = *reinterpret_cast<const uint32_t*>(&hb);
            const float2 hr = __bfloat1622float2(hb);
            hv[2 * j + 0] = hr.x;
            hv[2 * j + 1] = hr.y;
            ss = __fmaf_rn(hr.x, hr.x, __fmaf_rn(hr.y, hr.y, ss));
        }
        *reinterpret_cast<uint4*>(h_out + row_off + c) =
            make_uint4(h_raw[0], h_raw[1], h_raw[2], h_raw[3]);

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) ws[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) ws[0] = rsqrtf(s * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float rinv = ws[0];

        const uint32_t nwr[4] = {nwu.x, nwu.y, nwu.z, nwu.w};
        uint32_t xr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr[j]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                hv[2 * j + 0] * rinv * nf.x,
                hv[2 * j + 1] * rinv * nf.y);
            xr[j] = *reinterpret_cast<const uint32_t*>(&o);
        }
        *reinterpret_cast<uint4*>(x_out + row_off + c) =
            make_uint4(xr[0], xr[1], xr[2], xr[3]);
        return;
    }

    pdl_wait();
    float ss = 0.0f;
    for (int c = tid; c < d; c += 256) {
        const int g = c / group;
        float acc = (__bfloat162float(base_kernel[b0_off + c]) + __bfloat162float(dyn[d0_off + g])) *
                    __bfloat162float(x[row_off + c]);
        if (local_r >= 1) {
            acc += (__bfloat162float(base_kernel[b1_off + c]) + __bfloat162float(dyn[d1_off + g])) *
                   __bfloat162float(x[static_cast<size_t>(row - 1) * d + c]);
        }
        if (residual) acc += __bfloat162float(residual[row_off + c]);
        const __nv_bfloat16 hb = __float2bfloat16_rn(acc);
        h_out[row_off + c] = hb;
        const float hr = __bfloat162float(hb);
        ss = __fmaf_rn(hr, hr, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float rinv = ws[0];
    for (int c = tid; c < d; c += 256) {
        const float hr = __bfloat162float(h_out[row_off + c]);
        x_out[row_off + c] = __float2bfloat16_rn(hr * rinv * __bfloat162float(norm_w[c]));
    }
}

__global__ void __launch_bounds__(256, 4)
k_dflash2_dyn_conv_mask_rms(const __nv_bfloat16* __restrict__ x,
                            const __nv_bfloat16* __restrict__ dyn,
                            const __nv_bfloat16* __restrict__ base_kernel,
                            const __nv_bfloat16* __restrict__ residual,
                            const __nv_bfloat16* __restrict__ norm_w,
                            __nv_bfloat16* __restrict__ x_out,
                            int n_streams, int block_rows, int skip_head, int per,
                            int d, int group, int branch, float eps) {
    const int out_idx = static_cast<int>(blockIdx.x);
    if (out_idx >= n_streams * per) return;
    pdl_launch();
    const int st_idx  = out_idx / per;
    const int j_idx   = out_idx % per;
    const int local_r = skip_head + j_idx;
    const int row     = st_idx * block_rows + local_r;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groups = d / group;
    const size_t row_off = static_cast<size_t>(row) * d;
    const size_t out_off = static_cast<size_t>(out_idx) * d;
    const size_t dyn_row_base = static_cast<size_t>(row) * (4 * groups);
    const size_t b0_off = static_cast<size_t>(branch * 2 + 0) * d;
    const size_t b1_off = static_cast<size_t>(branch * 2 + 1) * d;
    const size_t d0_off = dyn_row_base + static_cast<size_t>(branch * 2 + 0) * groups;
    const size_t d1_off = dyn_row_base + static_cast<size_t>(branch * 2 + 1) * groups;

    __shared__ float ws[8];

    if (d == 2048 && group == 16) {
        const int c = tid * 8;
        const int g = tid >> 1;
        const uint4 bk0u = __ldg(reinterpret_cast<const uint4*>(base_kernel + b0_off + c));
        const uint4 bk1u = (local_r >= 1)
            ? __ldg(reinterpret_cast<const uint4*>(base_kernel + b1_off + c))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 nwu = __ldg(reinterpret_cast<const uint4*>(norm_w + c));
        pdl_wait();

        const uint16_t d0_raw = ld_u16_pdl(dyn + d0_off + g);
        const float df0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&d0_raw));
        const uint16_t d1_raw = (local_r >= 1) ? ld_u16_pdl(dyn + d1_off + g) : 0u;
        const float df1 = (local_r >= 1) ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&d1_raw)) : 0.0f;

        const uint4 x0u = ld_v4_pdl(x + row_off + c);
        const uint4 x1u = (local_r >= 1)
            ? ld_v4_pdl(x + static_cast<size_t>(row - 1) * d + c)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 resu = residual
            ? ld_v4_pdl(residual + row_off + c)
            : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t x0r[4] = {x0u.x, x0u.y, x0u.z, x0u.w};
        const uint32_t bk0r[4] = {bk0u.x, bk0u.y, bk0u.z, bk0u.w};
        const uint32_t x1r[4] = {x1u.x, x1u.y, x1u.z, x1u.w};
        const uint32_t bk1r[4] = {bk1u.x, bk1u.y, bk1u.z, bk1u.w};
        const uint32_t resr[4] = {resu.x, resu.y, resu.z, resu.w};

        float hv[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0r[j]));
            const float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bk0r[j]));
            float a0 = (bf0.x + df0) * xf0.x;
            float a1 = (bf0.y + df0) * xf0.y;
            if (local_r >= 1) {
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1r[j]));
                const float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bk1r[j]));
                a0 += (bf1.x + df1) * xf1.x;
                a1 += (bf1.y + df1) * xf1.y;
            }
            if (residual) {
                const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&resr[j]));
                a0 += rf.x;
                a1 += rf.y;
            }
            const __nv_bfloat162 hb = __floats2bfloat162_rn(a0, a1);
            const float2 hr = __bfloat1622float2(hb);
            hv[2 * j + 0] = hr.x;
            hv[2 * j + 1] = hr.y;
            ss = __fmaf_rn(hr.x, hr.x, __fmaf_rn(hr.y, hr.y, ss));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) ws[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) ws[0] = rsqrtf(s * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float rinv = ws[0];

        const uint32_t nwr[4] = {nwu.x, nwu.y, nwu.z, nwu.w};
        uint32_t xr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr[j]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                hv[2 * j + 0] * rinv * nf.x,
                hv[2 * j + 1] * rinv * nf.y);
            xr[j] = *reinterpret_cast<const uint32_t*>(&o);
        }
        *reinterpret_cast<uint4*>(x_out + out_off + c) =
            make_uint4(xr[0], xr[1], xr[2], xr[3]);
        return;
    }

    pdl_wait();
    float ss = 0.0f;
    for (int c = tid; c < d; c += 256) {
        const int g = c / group;
        float acc = (__bfloat162float(base_kernel[b0_off + c]) + __bfloat162float(dyn[d0_off + g])) *
                    __bfloat162float(x[row_off + c]);
        if (local_r >= 1) {
            acc += (__bfloat162float(base_kernel[b1_off + c]) + __bfloat162float(dyn[d1_off + g])) *
                   __bfloat162float(x[static_cast<size_t>(row - 1) * d + c]);
        }
        if (residual) acc += __bfloat162float(residual[row_off + c]);
        const __nv_bfloat16 hb = __float2bfloat16_rn(acc);
        x_out[out_off + c] = hb;
        const float hr = __bfloat162float(hb);
        ss = __fmaf_rn(hr, hr, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float rinv = ws[0];
    for (int c = tid; c < d; c += 256) {
        const float hr = __bfloat162float(x_out[out_off + c]);
        x_out[out_off + c] = __float2bfloat16_rn(hr * rinv * __bfloat162float(norm_w[c]));
    }
}

// Warp-shuffle hd=128 RMSNorm + NeoX RoPE helper (zero SMEM, 1 warp = 32 lanes x 4 elems):
// lane 0..15 holds dims 0..63, lane 16..31 holds dims 64..127 -> lane ^ 16 is the exact NeoX pair!
__device__ __forceinline__ uint2 q4g_hd128_norm_rope_warp(
    const __nv_bfloat16* src_head,
    const __nv_bfloat16* norm_w,
    int lane,
    float pos,
    float rope_theta,
    float eps) {
    const int d0 = lane * 4;
    const uint2 vu = ld_v2_pdl(src_head + d0);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
    float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rinv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const uint2 nwu = __ldg(reinterpret_cast<const uint2*>(norm_w + d0));
    const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.x));
    const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.y));

    float nv[4] = {
        f0.x * rinv * nw0.x,
        f0.y * rinv * nw0.y,
        f1.x * rinv * nw1.x,
        f1.y * rinv * nw1.y
    };
    float ov[4];
    const bool is_hi = (lane >= 16);
    const int base_pair = (lane & 15) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float partner = __shfl_xor_sync(0xffffffffu, nv[j], 16);
        const float x0 = is_hi ? partner : nv[j];
        const float x1 = is_hi ? nv[j] : partner;
        const int pair_d = base_pair + j;
        const float freq = powf(rope_theta, -static_cast<float>(2 * pair_d) * (1.0f / 128.0f));
        float s_ang, c_ang;
        __sincosf(pos * freq, &s_ang, &c_ang);
        ov[j] = is_hi ? (x0 * s_ang + x1 * c_ang) : (x0 * c_ang - x1 * s_ang);
    }
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(ov[0], ov[1]);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(ov[2], ov[3]);
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&p0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&p1);
    return out_u;
}

template <int POS_MODE>
__global__ void __launch_bounds__(32, 16)
k_dflash2_qkv_norm_rope(const __nv_bfloat16* __restrict__ qkv_in,
                        const __nv_bfloat16* __restrict__ q_norm_w,
                        const __nv_bfloat16* __restrict__ k_norm_w,
                        const int32_t* __restrict__ pos_ptr,
                        __nv_bfloat16* __restrict__ q_out,
                        __nv_bfloat16* __restrict__ k_out,
                        __nv_bfloat16* __restrict__ v_out,
                        int m, int nq, int nkv, int hd, int start_pos,
                        float rope_theta, float eps) {
    // Grid: (nq + 2 * nkv, m), Block: 32 threads (1 warp = 1 head, hd == 128)
    const int h   = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int tot_h = nq + 2 * nkv;
    if (h >= tot_h || row >= m || hd != 128) return;
    pdl_launch();
    pdl_wait();

    const __nv_bfloat16* src = qkv_in + (static_cast<size_t>(row) * tot_h + h) * 128;
    if (h >= nq + nkv) {
        const int hv = h - (nq + nkv);
        const uint2 vu = ld_v2_pdl(src + lane * 4);
        *reinterpret_cast<uint2*>(v_out + (static_cast<size_t>(row) * nkv + hv) * 128 + lane * 4) = vu;
        return;
    }

    int p_i = 0;
    if constexpr (POS_MODE == 0) {
        p_i = start_pos + row;
    } else if constexpr (POS_MODE == 1) {
        p_i = pos_ptr[0] + row;
    } else {
        p_i = pos_ptr[row];
        if (p_i < 0) return;
    }
    const float pos = static_cast<float>(p_i);

    if (h < nq) {
        const uint2 ou = q4g_hd128_norm_rope_warp(src, q_norm_w, lane, pos, rope_theta, eps);
        *reinterpret_cast<uint2*>(q_out + (static_cast<size_t>(row) * nq + h) * 128 + lane * 4) = ou;
    } else {
        const int hk = h - nq;
        const uint2 ou = q4g_hd128_norm_rope_warp(src, k_norm_w, lane, pos, rope_theta, eps);
        *reinterpret_cast<uint2*>(k_out + (static_cast<size_t>(row) * nkv + hk) * 128 + lane * 4) = ou;
    }
}

template <int POS_MODE>
__global__ void __launch_bounds__(32, 16)
k_dflash2_kv_absorb(const __nv_bfloat16* __restrict__ kv_in,
                    const __nv_bfloat16* __restrict__ k_norm_w,
                    const int32_t* __restrict__ row_slot,
                    const int32_t* __restrict__ pos_ptr,
                    __nv_bfloat16* __restrict__ ring_k,
                    __nv_bfloat16* __restrict__ ring_v,
                    int m, int nkv, int hd, int start_pos,
                    int ring_slots, int num_layers, int layer, int ring_rows,
                    float rope_theta, float eps) {
    // Grid: (2 * nkv, m), Block: 32 threads (1 warp = 1 K or V head, hd == 128)
    const int h   = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (h >= 2 * nkv || row >= m || hd != 128) return;

    int p_i = 0;
    if constexpr (POS_MODE == 0) {
        p_i = start_pos + row;
    } else if constexpr (POS_MODE == 1) {
        p_i = pos_ptr[0] + row;
    } else {
        p_i = pos_ptr[row];
        if (p_i < 0) return;
    }
    const int rslot = p_i % ring_rows;
    size_t dst_row_off = 0;
    if constexpr (POS_MODE == 2) {
        const int slot = row_slot[row] % ring_slots;
        const size_t layer_idx = static_cast<size_t>(slot) * num_layers + layer;
        dst_row_off = (layer_idx * ring_rows + rslot) * (nkv * 128);
    } else {
        dst_row_off = static_cast<size_t>(rslot) * (nkv * 128);
    }

    const __nv_bfloat16* src = kv_in + (static_cast<size_t>(row) * (2 * nkv) + h) * 128;
    if (h < nkv) {
        const uint2 ou = q4g_hd128_norm_rope_warp(src, k_norm_w, lane, static_cast<float>(p_i), rope_theta, eps);
        *reinterpret_cast<uint2*>(ring_k + dst_row_off + h * 128 + lane * 4) = ou;
    } else {
        const int hv = h - nkv;
        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(src + lane * 4));
        *reinterpret_cast<uint2*>(ring_v + dst_row_off + hv * 128 + lane * 4) = vu;
    }
}

// ============================================================================
// 26. Wave 6 Lane C Fused M=1..16 HC Inject + RMSNorm + Down+Act (0-ULP [ROW0-INV],
//     CUDA-Graph safe, 0 B spills) & Fused 3-Kernel Shared Expert (9 -> 3 launches)
// ============================================================================
__device__ __forceinline__ float ld_f32_cg_g(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ float4 ld_f4_cg_g(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

template <bool DO_INJECT>
__global__ void __launch_bounds__(128, 4)
k_hc_inject_and_hnorm_m16(__nv_bfloat16* __restrict__ h_inout,
                          const __nv_bfloat16* __restrict__ y_prev,
                          const __nv_bfloat16* __restrict__ inj_prev,
                          const float* __restrict__ hc_norm_w,
                          half* __restrict__ h_norm_out,
                          float* __restrict__ rinv_out,
                          int m, int k, float eps) {
    __shared__ float w_ss[4];
    const int stream_id = static_cast<int>(blockIdx.x);  // 0..3
    const int row       = static_cast<int>(blockIdx.y);  // 0..m-1
    if (row >= m) return;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int d_stream  = k >> 2;  // 2048
    const int s_base    = stream_id * d_stream;

    const float* np = hc_norm_w + s_base;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(np + tid * 8));
    const float4 a1 = __ldg(reinterpret_cast<const float4*>(np + tid * 8 + 4));
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(np + 1024 + tid * 8));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(np + 1024 + tid * 8 + 4));
    const float nw0[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float nw1[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    pdl_wait();
    __nv_bfloat16* hp = h_inout + static_cast<size_t>(row) * k + s_base;
    const uint4 hu0 = ld_v4_pdl(hp + tid * 8);
    const uint4 hu1 = ld_v4_pdl(hp + 1024 + tid * 8);
    uint32_t h0w[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
    uint32_t h1w[4] = {hu1.x, hu1.y, hu1.z, hu1.w};

    if constexpr (DO_INJECT) {
        const uint16_t inj_raw = ld_u16_pdl(inj_prev + static_cast<size_t>(row) * 4 + stream_id);
        const float post_s = 2.0f * sigmoid_f32(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&inj_raw)));
        const __nv_bfloat16* yp = y_prev + static_cast<size_t>(row) * d_stream;
        const uint4 yu0 = ld_v4_pdl(yp + tid * 8);
        const uint4 yu1 = ld_v4_pdl(yp + 1024 + tid * 8);
        const uint32_t y0w[4] = {yu0.x, yu0.y, yu0.z, yu0.w};
        const uint32_t y1w[4] = {yu1.x, yu1.y, yu1.z, yu1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0w[j]));
            const float2 yf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y0w[j]));
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fmaf_rn(post_s, yf0.x, hf0.x),
                                                             __fmaf_rn(post_s, yf0.y, hf0.y));
            h0w[j] = *reinterpret_cast<const uint32_t*>(&o0);

            const float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1w[j]));
            const float2 yf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y1w[j]));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fmaf_rn(post_s, yf1.x, hf1.x),
                                                             __fmaf_rn(post_s, yf1.y, hf1.y));
            h1w[j] = *reinterpret_cast<const uint32_t*>(&o1);
        }
        *reinterpret_cast<uint4*>(hp + tid * 8)        = make_uint4(h0w[0], h0w[1], h0w[2], h0w[3]);
        *reinterpret_cast<uint4*>(hp + 1024 + tid * 8) = make_uint4(h1w[0], h1w[1], h1w[2], h1w[3]);
    }

    float ss = 0.0f;
    uint32_t out0[4], out1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0w[j]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1w[j]));
        ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
        ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
        const half2 p0 = __floats2half2_rn(fminf(fmaxf(f0.x * nw0[2 * j], -65504.0f), 65504.0f),
                                           fminf(fmaxf(f0.y * nw0[2 * j + 1], -65504.0f), 65504.0f));
        const half2 p1 = __floats2half2_rn(fminf(fmaxf(f1.x * nw1[2 * j], -65504.0f), 65504.0f),
                                           fminf(fmaxf(f1.y * nw1[2 * j + 1], -65504.0f), 65504.0f));
        out0[j] = *reinterpret_cast<const uint32_t*>(&p0);
        out1[j] = *reinterpret_cast<const uint32_t*>(&p1);
    }
    half* dst = h_norm_out + static_cast<size_t>(row) * k + s_base;
    *reinterpret_cast<uint4*>(dst + tid * 8)        = make_uint4(out0[0], out0[1], out0[2], out0[3]);
    *reinterpret_cast<uint4*>(dst + 1024 + tid * 8) = make_uint4(out1[0], out1[1], out1[2], out1[3]);

#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
    if (lane == 0) w_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        rinv_out[static_cast<size_t>(row) * 4 + stream_id] =
            rsqrtf((w_ss[0] + w_ss[1] + w_ss[2] + w_ss[3]) / static_cast<float>(d_stream) + eps);
    }
    pdl_launch();
}

template <int M_CAP>
__global__ void __launch_bounds__(128, M_CAP <= 8 ? 6 : (M_CAP <= 32 ? 4 : 3))
k_hc_down_act_from_hnorm_m16(const half* __restrict__ h_norm,
                             const float* __restrict__ rinv,
                             const uint8_t* __restrict__ w_fp8,
                             const uint8_t* __restrict__ w_sc,
                             __nv_bfloat16* __restrict__ act_out,
                             __nv_bfloat16* __restrict__ inj_out,
                             float* __restrict__ split_f32,
                             int* __restrict__ counters,
                             int m, int n_down, int k, int low, uint32_t flags) {
    constexpr int SK = 8;
    __shared__ float kred[2][8][16];
    __shared__ int is_last;

    const int n_tiles   = (n_down + 15) >> 4;
    const int bid       = static_cast<int>(blockIdx.x);
    const int nt        = bid % n_tiles;
    const int split     = bid / n_tiles;             // 0..7
    if (split >= SK) return;
    pdl_launch();

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;                  // 0..3
    const int lane      = tid & 31;
    const int wn        = warp >> 1;                 // 0..1 -> 8 cols each
    const int wk        = warp & 1;                  // 0..1 -> 512 K-half each
    const int g         = lane >> 2;                 // 0..7
    const int t         = lane & 3;                  // 0..3
    const int qbase     = lane & ~3;

    const int col       = nt * 16 + wn * 8 + g;
    const int stream_id = split >> 1;
    const int k_start   = split * 1024 + wk * 512;
    const int kg        = k >> 6;                    // 128
    const int kb0       = split * 16 + wk * 8;
    const int n64       = col >> 6;
    const int n_loc     = col & 63;

    const bool use_evict = ((flags & Q4G_FLAG_EVICT) != 0);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64 = [&](int kb, uint4& wu, uint16_t& sc2) {
        if (col < n_down) {
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_cur = 0x7F7Fu;
    load_w64(kb0, w_cur, sc_cur);
    pdl_wait();

    if constexpr (M_CAP == 8) {
        float acc[2] = {0.0f, 0.0f};
        const int rr0 = (g < m) ? g : 0;
#pragma unroll 1
        for (int ki = 0; ki < 8; ++ki) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc_nxt = 0x7F7Fu;
            if (ki + 1 < 8) load_w64(kb0 + ki + 1, w_nxt, sc_nxt);

            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int ks_off = k_start + ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                    const half* hp = h_norm + static_cast<size_t>(rr0) * k + ks_off;
                    const uint32_t a0 = ld_u32_pdl(hp);
                    const uint32_t a2 = ld_u32_pdl(hp + 8);

                    const int src_lane = qbase + sub * 2 + k16;
                    const uint32_t p0 = __shfl_sync(0xffffffffu, w_cur.x, src_lane);
                    const uint32_t p1 = __shfl_sync(0xffffffffu, w_cur.y, src_lane);
                    const uint32_t p2 = __shfl_sync(0xffffffffu, w_cur.z, src_lane);
                    const uint32_t p3 = __shfl_sync(0xffffffffu, w_cur.w, src_lane);
                    const uint32_t w_lo = (t & 2) ? p1 : p0;
                    const uint32_t w_hi = (t & 2) ? p3 : p2;
                    const uint16_t e0 = static_cast<uint16_t>((t & 1) ? (w_lo >> 16) : (w_lo & 0xFFFFu));
                    const uint16_t e1 = static_cast<uint16_t>((t & 1) ? (w_hi >> 16) : (w_hi & 0xFFFFu));
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                    mma_f16_m16n8k16_m8_g(blk2, a0, a2, b);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                acc[0] = __fmaf_rn(blk2[0], wsc0, acc[0]);
                acc[1] = __fmaf_rn(blk2[1], wsc1, acc[1]);
            }
            w_cur = w_nxt; sc_cur = sc_nxt;
        }
        if (g < m) {
            kred[wk][g][wn * 8 + 2 * t + 0] = acc[0];
            kred[wk][g][wn * 8 + 2 * t + 1] = acc[1];
        }
        __syncthreads();
        if (wk == 0 && g < m) {
            const int c_out = nt * 16 + wn * 8 + 2 * t;
            const int l_off = wn * 8 + 2 * t;
            const float ri = __uint_as_float(ld_u32_pdl(rinv + static_cast<size_t>(g) * 4 + stream_id));
            const float v0 = (kred[0][g][l_off]     + kred[1][g][l_off])     * ri;
            const float v1 = (kred[0][g][l_off + 1] + kred[1][g][l_off + 1]) * ri;
            if (c_out + 1 < n_down) {
                *reinterpret_cast<float2*>(&split_f32[(static_cast<size_t>(split) * m + g) * n_down + c_out]) = make_float2(v0, v1);
            } else if (c_out < n_down) {
                split_f32[(static_cast<size_t>(split) * m + g) * n_down + c_out] = v0;
            }
        }
    } else {
        constexpr int RT = M_CAP / 16;
        float acc[RT][4];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            acc[rt][0] = 0.0f; acc[rt][1] = 0.0f; acc[rt][2] = 0.0f; acc[rt][3] = 0.0f;
        }
#pragma unroll 1
        for (int ki = 0; ki < 8; ++ki) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc_nxt = 0x7F7Fu;
            if (ki + 1 < 8) load_w64(kb0 + ki + 1, w_nxt, sc_nxt);

            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t b0[2], b1[2];
                {
                    const int src0 = qbase + sub * 2 + 0;
                    const uint32_t p00 = __shfl_sync(0xffffffffu, w_cur.x, src0);
                    const uint32_t p01 = __shfl_sync(0xffffffffu, w_cur.y, src0);
                    const uint32_t p02 = __shfl_sync(0xffffffffu, w_cur.z, src0);
                    const uint32_t p03 = __shfl_sync(0xffffffffu, w_cur.w, src0);
                    const uint32_t w_lo0 = (t & 2) ? p01 : p00;
                    const uint32_t w_hi0 = (t & 2) ? p03 : p02;
                    const __half2_raw h00 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>((t & 1) ? (w_lo0 >> 16) : (w_lo0 & 0xFFFFu)), __NV_E4M3);
                    const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>((t & 1) ? (w_hi0 >> 16) : (w_hi0 & 0xFFFFu)), __NV_E4M3);
                    b0[0] = *reinterpret_cast<const uint32_t*>(&h00);
                    b0[1] = *reinterpret_cast<const uint32_t*>(&h01);

                    const int src1 = qbase + sub * 2 + 1;
                    const uint32_t p10 = __shfl_sync(0xffffffffu, w_cur.x, src1);
                    const uint32_t p11 = __shfl_sync(0xffffffffu, w_cur.y, src1);
                    const uint32_t p12 = __shfl_sync(0xffffffffu, w_cur.z, src1);
                    const uint32_t p13 = __shfl_sync(0xffffffffu, w_cur.w, src1);
                    const uint32_t w_lo1 = (t & 2) ? p11 : p10;
                    const uint32_t w_hi1 = (t & 2) ? p13 : p12;
                    const __half2_raw h10 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>((t & 1) ? (w_lo1 >> 16) : (w_lo1 & 0xFFFFu)), __NV_E4M3);
                    const __half2_raw h11 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>((t & 1) ? (w_hi1 >> 16) : (w_hi1 & 0xFFFFu)), __NV_E4M3);
                    b1[0] = *reinterpret_cast<const uint32_t*>(&h10);
                    b1[1] = *reinterpret_cast<const uint32_t*>(&h11);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                const int ks_sub = k_start + ki * 64 + sub * 32 + 2 * t;
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const int rb = rt * 16;
                    if (rb < m) {
                        const int r0 = (rb + g < m) ? (rb + g) : 0;
                        const int r1 = (rb + g + 8 < m) ? (rb + g + 8) : 0;
                        const half* p0 = h_norm + static_cast<size_t>(r0) * k + ks_sub;
                        const half* p1 = h_norm + static_cast<size_t>(r1) * k + ks_sub;
                        float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        uint32_t af0[4] = { ld_u32_pdl(p0), ld_u32_pdl(p1), ld_u32_pdl(p0 + 8), ld_u32_pdl(p1 + 8) };
                        mma_f16_m16n8k16_g(blk, af0, b0);
                        uint32_t af1[4] = { ld_u32_pdl(p0 + 16), ld_u32_pdl(p1 + 16), ld_u32_pdl(p0 + 24), ld_u32_pdl(p1 + 24) };
                        mma_f16_m16n8k16_g(blk, af1, b1);
                        acc[rt][0] = __fmaf_rn(blk[0], wsc0, acc[rt][0]);
                        acc[rt][1] = __fmaf_rn(blk[1], wsc1, acc[rt][1]);
                        acc[rt][2] = __fmaf_rn(blk[2], wsc0, acc[rt][2]);
                        acc[rt][3] = __fmaf_rn(blk[3], wsc1, acc[rt][3]);
                    }
                }
            }
            w_cur = w_nxt; sc_cur = sc_nxt;
        }
        const int c_out = nt * 16 + wn * 8 + 2 * t;
        const int l_off = wn * 8 + 2 * t;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int r_base = rt * 16 + hf * 8;
                if (r_base >= m) break;
                const int rr = r_base + g;
                if (rr < m) {
                    kred[wk][g][l_off + 0] = hf ? acc[rt][2] : acc[rt][0];
                    kred[wk][g][l_off + 1] = hf ? acc[rt][3] : acc[rt][1];
                }
                __syncthreads();
                if (wk == 0 && rr < m) {
                    const float ri = __uint_as_float(ld_u32_pdl(rinv + static_cast<size_t>(rr) * 4 + stream_id));
                    const float v0 = (kred[0][g][l_off + 0] + kred[1][g][l_off + 0]) * ri;
                    const float v1 = (kred[0][g][l_off + 1] + kred[1][g][l_off + 1]) * ri;
                    if (c_out + 1 < n_down) {
                        *reinterpret_cast<float2*>(&split_f32[(static_cast<size_t>(split) * m + rr) * n_down + c_out]) = make_float2(v0, v1);
                    } else if (c_out < n_down) {
                        split_f32[(static_cast<size_t>(split) * m + rr) * n_down + c_out] = v0;
                    }
                }
                if (r_base + 8 < m) __syncthreads();
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(&counters[nt], 1) + 1;
        is_last = (arr == SK) ? 1 : 0;
        if (is_last) counters[nt] = 0;
    }
    __syncthreads();

    if (is_last) {
        const int c_loc = lane & 15;
        const int r_sub = lane >> 4;
        const int c_w   = nt * 16 + c_loc;
        if (c_w < n_down) {
            for (int rr = warp * 2 + r_sub; rr < m; rr += 8) {
                float sv[SK];
#pragma unroll
                for (int sp = 0; sp < SK; ++sp) {
                    sv[sp] = ld_f32_cg_g(&split_f32[(static_cast<size_t>(sp) * m + rr) * n_down + c_w]);
                }
                float s = 0.0f;
#pragma unroll
                for (int sp = 0; sp < SK; ++sp) s += sv[sp];
                if (c_w < low) {
                    act_out[static_cast<size_t>(rr) * low + c_w] = __float2bfloat16_rn(silu_f32(s));
                } else if (inj_out) {
                    inj_out[static_cast<size_t>(rr) * (n_down - low) + (c_w - low)] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

}  // namespace q4g

extern "C" {

int32_t q4g_hc_inject_down_mxfp8_prefill(void* h_inout_bf16,
                                         const void* y_prev_opt,
                                         const void* inj_prev_opt,
                                         const void* hc_norm_f32,
                                         const void* w_down_fp8,
                                         const void* w_down_sc,
                                         void* act_out_bf16,
                                         void* inj_out_opt,
                                         void* rinv_out_f32,
                                         int32_t m, int32_t n_down, float eps, void* stream) {
    if (!h_inout_bf16 || !hc_norm_f32 || !w_down_fp8 || !w_down_sc || !act_out_bf16 || !rinv_out_f32 || m <= 0 || n_down < 256) return -2;
    static int s_hc_down_mxfp8 = -1;
    if (s_hc_down_mxfp8 < 0) {
        const char* e = getenv("Q4_HC_DOWN_MXFP8");
        s_hc_down_mxfp8 = (e && e[0] == '1') ? 1 : 0;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (s_hc_down_mxfp8) {
        constexpr size_t kHcDownMxSmem = 47744;
        dim3 grid(static_cast<unsigned>((m + 63) / 64));
        if (y_prev_opt && inj_prev_opt) {
            q4g::k_hc_inject_down_mxfp8_prefill<true><<<grid, dim3(512), kHcDownMxSmem, st>>>(
                static_cast<__nv_bfloat16*>(h_inout_bf16),
                static_cast<const __nv_bfloat16*>(y_prev_opt),
                static_cast<const __nv_bfloat16*>(inj_prev_opt),
                static_cast<const float*>(hc_norm_f32),
                static_cast<const uint8_t*>(w_down_fp8),
                static_cast<const uint8_t*>(w_down_sc),
                static_cast<__nv_bfloat16*>(act_out_bf16),
                static_cast<__nv_bfloat16*>(inj_out_opt),
                static_cast<float*>(rinv_out_f32),
                m, n_down, eps);
        } else {
            q4g::k_hc_inject_down_mxfp8_prefill<false><<<grid, dim3(512), kHcDownMxSmem, st>>>(
                static_cast<__nv_bfloat16*>(h_inout_bf16),
                nullptr, nullptr,
                static_cast<const float*>(hc_norm_f32),
                static_cast<const uint8_t*>(w_down_fp8),
                static_cast<const uint8_t*>(w_down_sc),
                static_cast<__nv_bfloat16*>(act_out_bf16),
                static_cast<__nv_bfloat16*>(inj_out_opt),
                static_cast<float*>(rinv_out_f32),
                m, n_down, eps);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
    constexpr size_t kHcDownSmem = 44800;
    static int s_hc_down_smem_set = 0;
    if (!s_hc_down_smem_set) {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(q4g::k_hc_inject_down_fp16_prefill<true>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kHcDownSmem));
        cudaFuncSetAttribute(reinterpret_cast<const void*>(q4g::k_hc_inject_down_fp16_prefill<false>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kHcDownSmem));
        s_hc_down_smem_set = 1;
    }
    dim3 grid(static_cast<unsigned>((m + 31) / 32));
    if (y_prev_opt && inj_prev_opt) {
        q4g::k_hc_inject_down_fp16_prefill<true><<<grid, dim3(256), kHcDownSmem, st>>>(
            static_cast<__nv_bfloat16*>(h_inout_bf16),
            static_cast<const __nv_bfloat16*>(y_prev_opt),
            static_cast<const __nv_bfloat16*>(inj_prev_opt),
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8),
            static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out_bf16),
            static_cast<__nv_bfloat16*>(inj_out_opt),
            static_cast<float*>(rinv_out_f32),
            m, n_down, eps);
    } else {
        q4g::k_hc_inject_down_fp16_prefill<false><<<grid, dim3(256), kHcDownSmem, st>>>(
            static_cast<__nv_bfloat16*>(h_inout_bf16),
            nullptr, nullptr,
            static_cast<const float*>(hc_norm_f32),
            static_cast<const uint8_t*>(w_down_fp8),
            static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out_bf16),
            static_cast<__nv_bfloat16*>(inj_out_opt),
            static_cast<float*>(rinv_out_f32),
            m, n_down, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_up_mxfp8_prefill(const void* h_in_bf16,
                                const void* rinv_in_f32,
                                const void* hc_norm_f32,
                                const void* w_up_fp8,
                                const void* w_up_sc,
                                const void* act_in_bf16,
                                void* x_out_bf16,
                                int32_t m, int32_t d, void* stream) {
    if (!h_in_bf16 || !rinv_in_f32 || !hc_norm_f32 || !w_up_fp8 || !w_up_sc || !act_in_bf16 || !x_out_bf16 || m <= 0 || d <= 0 || (d & 127)) return -2;
    dim3 grid(static_cast<unsigned>(d >> 7), static_cast<unsigned>((m + 31) / 32));
    q4g::k_hc_up_mxfp8_prefill<<<grid, dim3(512), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(h_in_bf16),
        static_cast<const float*>(rinv_in_f32),
        static_cast<const float*>(hc_norm_f32),
        static_cast<const uint8_t*>(w_up_fp8),
        static_cast<const uint8_t*>(w_up_sc),
        static_cast<const __nv_bfloat16*>(act_in_bf16),
        static_cast<__nv_bfloat16*>(x_out_bf16),
        m, d);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}


int32_t q4g_qsa_prep_pool(const void* idx_qk_bf16,
                          const void* q_nw_bf16,
                          const void* k_nw_bf16,
                          void* q_idx_out_bf16,
                          void* k_pool_out_bf16,
                          int32_t t, int32_t start_pos, int32_t rope_dim,
                          float rope_theta, float eps, void* stream) {
    if (!idx_qk_bf16 || !q_nw_bf16 || !k_nw_bf16 || !q_idx_out_bf16 || !k_pool_out_bf16 || t <= 0 || start_pos < 0) return -2;
    dim3 grid(static_cast<unsigned>(t), 5u);
    q4g::k_qsa_prep_pool<<<grid, dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(idx_qk_bf16),
        static_cast<const __nv_bfloat16*>(q_nw_bf16),
        static_cast<const __nv_bfloat16*>(k_nw_bf16),
        static_cast<__nv_bfloat16*>(q_idx_out_bf16),
        static_cast<__nv_bfloat16*>(k_pool_out_bf16),
        t, start_pos, rope_dim, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_qsa_score_blockmask(const void* q_idx_bf16,
                                const void* k_pool_bf16,
                                void* block_mask_u32,
                                int32_t t, int32_t s, int32_t q_offset,
                                int32_t budget_blocks, void* stream) {
    if (!q_idx_bf16 || !k_pool_bf16 || !block_mask_u32 || t <= 0 || s <= 0 || budget_blocks <= 0) return -2;
    const unsigned n_qgrps = static_cast<unsigned>((t + 3) >> 2);
    q4g::k_qsa_score_blockmask<<<dim3(n_qgrps), dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16),
        static_cast<const __nv_bfloat16*>(k_pool_bf16),
        static_cast<uint32_t*>(block_mask_u32),
        t, s, q_offset, budget_blocks);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_embed_rms(const void* table_bf16, const void* ids_i32, const void* norm_w_bf16,
                              void* h_out, void* x_out, int32_t m, int32_t d, int32_t vocab,
                              float eps, void* stream) {
    if (!table_bf16 || !ids_i32 || !norm_w_bf16 || !h_out || !x_out || m <= 0 || d <= 0) return -2;
    return q4g::q4g_launch_pdl(
        q4g::k_dflash2_embed_rms, dim3(static_cast<unsigned>(m)), dim3(256), 0, static_cast<cudaStream_t>(stream), Q4G_FLAG_PDL,
        static_cast<const __nv_bfloat16*>(table_bf16),
        static_cast<const int32_t*>(ids_i32),
        static_cast<const __nv_bfloat16*>(norm_w_bf16),
        static_cast<__nv_bfloat16*>(h_out),
        static_cast<__nv_bfloat16*>(x_out),
        m, d, vocab, eps);
}

int32_t q4g_dflash2_dyn_conv_rms(const void* x, const void* dyn, const void* base_kernel,
                                 const void* residual, const void* norm_w,
                                 void* h_out, void* x_out,
                                 int32_t rows, int32_t d, int32_t group, int32_t branch,
                                 int32_t block_rows, float eps, void* stream) {
    if (!x || !dyn || !base_kernel || !norm_w || !h_out || !x_out || rows <= 0 || d <= 0 || group <= 0 || block_rows <= 0) return -2;
    return q4g::q4g_launch_pdl(
        q4g::k_dflash2_dyn_conv_rms, dim3(static_cast<unsigned>(rows)), dim3(256), 0, static_cast<cudaStream_t>(stream), Q4G_FLAG_PDL,
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(dyn),
        static_cast<const __nv_bfloat16*>(base_kernel),
        static_cast<const __nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(norm_w),
        static_cast<__nv_bfloat16*>(h_out),
        static_cast<__nv_bfloat16*>(x_out),
        rows, d, group, branch, block_rows, eps);
}

int32_t q4g_dflash2_dyn_conv_mask_rms(const void* x, const void* dyn, const void* base_kernel,
                                      const void* residual, const void* norm_w, void* x_out,
                                      int32_t n_streams, int32_t block_rows, int32_t skip_head, int32_t per,
                                      int32_t d, int32_t group, int32_t branch, float eps, void* stream) {
    if (!x || !dyn || !base_kernel || !norm_w || !x_out || n_streams <= 0 || per <= 0 || d <= 0 || group <= 0) return -2;
    return q4g::q4g_launch_pdl(
        q4g::k_dflash2_dyn_conv_mask_rms, dim3(static_cast<unsigned>(n_streams * per)), dim3(256), 0, static_cast<cudaStream_t>(stream), Q4G_FLAG_PDL,
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(dyn),
        static_cast<const __nv_bfloat16*>(base_kernel),
        static_cast<const __nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(norm_w),
        static_cast<__nv_bfloat16*>(x_out),
        n_streams, block_rows, skip_head, per, d, group, branch, eps);
}

int32_t q4g_dflash2_qkv_norm_rope(const void* qkv_in, const void* q_norm_w, const void* k_norm_w,
                                  void* q_out, void* k_out, void* v_out,
                                  int32_t m, int32_t nq, int32_t nkv, int32_t hd, int32_t start_pos,
                                  float rope_theta, float eps, void* stream) {
    if (!qkv_in || !q_norm_w || !k_norm_w || !q_out || !k_out || !v_out || m <= 0 || hd != 128) return -2;
    dim3 grid(static_cast<unsigned>(nq + 2 * nkv), static_cast<unsigned>(m));
    q4g::k_dflash2_qkv_norm_rope<0><<<grid, dim3(32), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv_in),
        static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        nullptr,
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(k_out),
        static_cast<__nv_bfloat16*>(v_out),
        m, nq, nkv, hd, start_pos, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_qkv_norm_rope_dev(const void* qkv_in, const void* q_norm_w, const void* k_norm_w,
                                      const void* meta_dev, void* q_out, void* k_out, void* v_out,
                                      int32_t m, int32_t nq, int32_t nkv, int32_t hd,
                                      float rope_theta, float eps, void* stream) {
    if (!qkv_in || !q_norm_w || !k_norm_w || !meta_dev || !q_out || !k_out || !v_out || m <= 0 || hd != 128) return -2;
    dim3 grid(static_cast<unsigned>(nq + 2 * nkv), static_cast<unsigned>(m));
    return q4g::q4g_launch_pdl(
        q4g::k_dflash2_qkv_norm_rope<1>, grid, dim3(32), 0, static_cast<cudaStream_t>(stream), Q4G_FLAG_PDL,
        static_cast<const __nv_bfloat16*>(qkv_in),
        static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        static_cast<const int32_t*>(meta_dev),
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(k_out),
        static_cast<__nv_bfloat16*>(v_out),
        m, nq, nkv, hd, 0, rope_theta, eps);
}

int32_t q4g_dflash2_qkv_norm_rope_batched(const void* qkv_in, const void* q_norm_w, const void* k_norm_w,
                                          const void* pos_ids, void* q_out, void* k_out, void* v_out,
                                          int32_t m, int32_t nq, int32_t nkv, int32_t hd,
                                          float rope_theta, float eps, void* stream) {
    if (!qkv_in || !q_norm_w || !k_norm_w || !pos_ids || !q_out || !k_out || !v_out || m <= 0 || hd != 128) return -2;
    dim3 grid(static_cast<unsigned>(nq + 2 * nkv), static_cast<unsigned>(m));
    q4g::k_dflash2_qkv_norm_rope<2><<<grid, dim3(32), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv_in),
        static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        static_cast<const int32_t*>(pos_ids),
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(k_out),
        static_cast<__nv_bfloat16*>(v_out),
        m, nq, nkv, hd, 0, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_kv_absorb(const void* kv_in, const void* k_norm_w,
                              void* ring_k, void* ring_v,
                              int32_t m, int32_t nkv, int32_t hd, int32_t start_pos, int32_t ring_rows,
                              float rope_theta, float eps, void* stream) {
    if (!kv_in || !k_norm_w || !ring_k || !ring_v || m <= 0 || hd != 128 || ring_rows <= 0) return -2;
    dim3 grid(static_cast<unsigned>(2 * nkv), static_cast<unsigned>(m));
    q4g::k_dflash2_kv_absorb<0><<<grid, dim3(32), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(kv_in),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        nullptr, nullptr,
        static_cast<__nv_bfloat16*>(ring_k),
        static_cast<__nv_bfloat16*>(ring_v),
        m, nkv, hd, start_pos, 1, 1, 0, ring_rows, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_kv_absorb_dev(const void* kv_in, const void* k_norm_w, const void* meta_dev,
                                  void* ring_k, void* ring_v,
                                  int32_t m, int32_t nkv, int32_t hd, int32_t ring_rows,
                                  float rope_theta, float eps, void* stream) {
    if (!kv_in || !k_norm_w || !meta_dev || !ring_k || !ring_v || m <= 0 || hd != 128 || ring_rows <= 0) return -2;
    dim3 grid(static_cast<unsigned>(2 * nkv), static_cast<unsigned>(m));
    q4g::k_dflash2_kv_absorb<1><<<grid, dim3(32), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(kv_in),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        nullptr,
        static_cast<const int32_t*>(meta_dev),
        static_cast<__nv_bfloat16*>(ring_k),
        static_cast<__nv_bfloat16*>(ring_v),
        m, nkv, hd, 0, 1, 1, 0, ring_rows, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_dflash2_kv_absorb_batched(const void* kv_in, const void* k_norm_w,
                                      const void* row_slot, const void* pos_ids,
                                      void* ring_k_base, void* ring_v_base,
                                      int32_t m, int32_t nkv, int32_t hd,
                                      int32_t ring_slots, int32_t num_layers, int32_t layer, int32_t ring_rows,
                                      float rope_theta, float eps, void* stream) {
    if (!kv_in || !k_norm_w || !row_slot || !pos_ids || !ring_k_base || !ring_v_base || m <= 0 || hd != 128 || ring_rows <= 0) return -2;
    dim3 grid(static_cast<unsigned>(2 * nkv), static_cast<unsigned>(m));
    q4g::k_dflash2_kv_absorb<2><<<grid, dim3(32), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(kv_in),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        static_cast<const int32_t*>(row_slot),
        static_cast<const int32_t*>(pos_ids),
        static_cast<__nv_bfloat16*>(ring_k_base),
        static_cast<__nv_bfloat16*>(ring_v_base),
        m, nkv, hd, 0, ring_slots, num_layers, layer, ring_rows, rope_theta, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t q4g_hc_inject_down_act_m16(void* h_inout_bf16,
                                   const void* y_prev_opt,
                                   const void* inj_prev_opt,
                                   const void* hc_norm_f32,
                                   const void* w_down_fp8,
                                   const void* w_down_sc,
                                   void* act_out_bf16,
                                   void* inj_out_opt,
                                   void* split_part,
                                   void* counters,
                                   int32_t m, int32_t n_down, int32_t k, int32_t low,
                                   float eps, uint32_t flags, void* stream) {
    if (!h_inout_bf16 || !hc_norm_f32 || !w_down_fp8 || !w_down_sc || !act_out_bf16 ||
        !split_part || !counters || m <= 0 || m > 64 || k != 8192 || low != 256 || n_down < 256) return -2;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    uint8_t* sp_base = static_cast<uint8_t*>(split_part);
    const size_t rinv_off  = (m <= 16) ? 262144u : ((static_cast<size_t>(m) * 8192u * 2u + 255u) & ~255ull);
    const size_t split_off = (m <= 16) ? 262400u : (rinv_off + ((static_cast<size_t>(m) * 16u + 255u) & ~255ull));
    half* h_norm = reinterpret_cast<half*>(sp_base);
    float* rinv = reinterpret_cast<float*>(sp_base + rinv_off);
    float* split_f32 = reinterpret_cast<float*>(sp_base + split_off);

    dim3 g_norm(4u, static_cast<unsigned>(m));
    int32_t rc = 0;
    if (y_prev_opt && inj_prev_opt) {
        rc = q4g::q4g_launch_pdl(
            q4g::k_hc_inject_and_hnorm_m16<true>, g_norm, dim3(128), 0, st, flags,
            static_cast<__nv_bfloat16*>(h_inout_bf16),
            static_cast<const __nv_bfloat16*>(y_prev_opt),
            static_cast<const __nv_bfloat16*>(inj_prev_opt),
            static_cast<const float*>(hc_norm_f32),
            h_norm, rinv, m, k, eps);
    } else {
        rc = q4g::q4g_launch_pdl(
            q4g::k_hc_inject_and_hnorm_m16<false>, g_norm, dim3(128), 0, st, flags,
            static_cast<__nv_bfloat16*>(h_inout_bf16),
            static_cast<const __nv_bfloat16*>(nullptr),
            static_cast<const __nv_bfloat16*>(nullptr),
            static_cast<const float*>(hc_norm_f32),
            h_norm, rinv, m, k, eps);
    }
    if (rc != 0) return rc;

    const int n_tiles = (n_down + 15) >> 4;
    dim3 g_down(static_cast<unsigned>(n_tiles * 8), 1u, 1u);
    if (m <= 8) {
        return q4g::q4g_launch_pdl(
            q4g::k_hc_down_act_from_hnorm_m16<8>, g_down, dim3(128), 0, st, flags,
            static_cast<const half*>(h_norm), static_cast<const float*>(rinv),
            static_cast<const uint8_t*>(w_down_fp8),
            static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out_bf16),
            static_cast<__nv_bfloat16*>(inj_out_opt),
            split_f32, static_cast<int*>(counters),
            m, n_down, k, low, flags);
    }
    if (m <= 16) {
        return q4g::q4g_launch_pdl(
            q4g::k_hc_down_act_from_hnorm_m16<16>, g_down, dim3(128), 0, st, flags,
            static_cast<const half*>(h_norm), static_cast<const float*>(rinv),
            static_cast<const uint8_t*>(w_down_fp8),
            static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out_bf16),
            static_cast<__nv_bfloat16*>(inj_out_opt),
            split_f32, static_cast<int*>(counters),
            m, n_down, k, low, flags);
    }
    if (m <= 32) {
        return q4g::q4g_launch_pdl(
            q4g::k_hc_down_act_from_hnorm_m16<32>, g_down, dim3(128), 0, st, flags,
            static_cast<const half*>(h_norm), static_cast<const float*>(rinv),
            static_cast<const uint8_t*>(w_down_fp8),
            static_cast<const uint8_t*>(w_down_sc),
            static_cast<__nv_bfloat16*>(act_out_bf16),
            static_cast<__nv_bfloat16*>(inj_out_opt),
            split_f32, static_cast<int*>(counters),
            m, n_down, k, low, flags);
    }
    return q4g::q4g_launch_pdl(
        q4g::k_hc_down_act_from_hnorm_m16<64>, g_down, dim3(128), 0, st, flags,
        static_cast<const half*>(h_norm), static_cast<const float*>(rinv),
        static_cast<const uint8_t*>(w_down_fp8),
        static_cast<const uint8_t*>(w_down_sc),
        static_cast<__nv_bfloat16*>(act_out_bf16),
        static_cast<__nv_bfloat16*>(inj_out_opt),
        split_f32, static_cast<int*>(counters),
        m, n_down, k, low, flags);
}

}  // extern "C"
