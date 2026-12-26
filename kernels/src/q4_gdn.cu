#include "q4_common.cuh"

namespace q4 {

// Opt-in GDN flags (ABI v1 compatible, zero collision with Q4Flags bits 0..8 or HC bit 16):
//   bit 17: Qwen4 sigmoid(z) gate instead of SiLU(z)
//   bit 18: Compact FP16 ssm_state / ssm_commit storage (1.0 MiB/layer, FP32 register math)
//   bit 19: Compact BF16 ssm_state / ssm_commit storage (1.0 MiB/layer, FP32 register math)
constexpr uint32_t Q4_FLAG_GDN_SIGMOID_GATE = (1u << 17);
constexpr uint32_t Q4_FLAG_GDN_SSM_FP16     = (1u << 18);
constexpr uint32_t Q4_FLAG_GDN_SSM_BF16     = (1u << 19);

enum GdnSsmFmt : int {
    GDN_SSM_F32  = 0,
    GDN_SSM_F16  = 1,
    GDN_SSM_BF16 = 2
};

__device__ __forceinline__ float rcp_approx_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + ex2_approx_f32(x * 1.4426950408889634f));
}

__device__ __forceinline__ float fast_decay_f32(float alog_h, float a_val, float dtb_h) {
    constexpr float LOG2E = 1.4426950408889634f;
    return ex2_approx_f32(-ex2_approx_f32(alog_h * LOG2E) * fast_softplus_f32(a_val + dtb_h) * LOG2E);
}

__device__ __forceinline__ uint2 ld_v2_cg(const void* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// Coherent (non-.nc) PDL-safe streaming loads with L2::evict_first cache hint
__device__ __forceinline__ uint4 ld_v4_pdl_evict(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return ld_v4_pdl(p);
#endif
}

__device__ __forceinline__ uint2 ld_v2_pdl_evict(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return ld_v2_pdl(p);
#endif
}

__device__ __forceinline__ void gdn_st_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void cp16z_evict(void* dst, const void* src, bool ok, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(smem_ptr(dst)), "l"(src), "r"(n), "l"(pol) : "memory");
#else
    (void)pol;
    cp16z(dst, src, ok);
#endif
}

__device__ __forceinline__ void ld8_bf16_pdl_evict(const __nv_bfloat16* p, size_t off, uint64_t pol, float out[8]) {
    const uint4 u = ld_v4_pdl_evict(p + off, pol);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void ld8_bf16_pdl(const __nv_bfloat16* p, size_t off, float out[8]) {
    const uint4 u = ld_v4_pdl(p + off);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void load4_bf16_pdl_evict(const __nv_bfloat16* p, size_t off, uint64_t pol, float out[4]) {
    const uint2 u = ld_v2_pdl_evict(p + off, pol);
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    out[0] = fa.x; out[1] = fa.y; out[2] = fb.x; out[3] = fb.y;
}

template <int SSM_FMT>
__device__ __forceinline__ float2 ld_ssm2_pdl(const void* base, size_t elem_off) {
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const uint2 u = ld_v2_pdl(static_cast<const float*>(base) + elem_off);
        return make_float2(__uint_as_float(u.x), __uint_as_float(u.y));
    } else if constexpr (SSM_FMT == GDN_SSM_F16) {
        const uint32_t u = ld_u32_pdl(static_cast<const half*>(base) + elem_off);
        return __half22float2(*reinterpret_cast<const half2*>(&u));
    } else {
        const uint32_t u = ld_u32_pdl(static_cast<const __nv_bfloat16*>(base) + elem_off);
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    }
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t raw) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}

__device__ __forceinline__ float f16_u16_to_f32(uint16_t raw) {
    return __half2float(*reinterpret_cast<const half*>(&raw));
}

__device__ __forceinline__ void load4_bf16_pdl(const __nv_bfloat16* p, size_t off, float out[4]) {
    const uint2 u = ld_v2_pdl(p + off);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    out[0] = fa.x; out[1] = fa.y; out[2] = fb.x; out[3] = fb.y;
}

template <int SSM_FMT>
__device__ __forceinline__ float4 ld_ssm4(const void* base, size_t elem_off, bool evict, uint64_t pol) {
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const float* p = static_cast<const float*>(base) + elem_off;
        return evict ? ld_f4_evict(p, pol) : __ldg(reinterpret_cast<const float4*>(p));
    } else if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half* p = static_cast<const half*>(base) + elem_off;
        const uint2 u = evict ? ld_v2_evict(p, pol) : __ldg(reinterpret_cast<const uint2*>(p));
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(base) + elem_off;
        const uint2 u = evict ? ld_v2_evict(p, pol) : __ldg(reinterpret_cast<const uint2*>(p));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
}

template <int SSM_FMT>
__device__ __forceinline__ void st_ssm4(void* base, size_t elem_off, float4 v) {
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        st_cs_f4(reinterpret_cast<float4*>(static_cast<float*>(base) + elem_off), v);
    } else if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half2 a = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f),
                                          fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        const half2 b = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f),
                                          fminf(fmaxf(v.w, -65504.0f), 65504.0f));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&a);
        u.y = *reinterpret_cast<const uint32_t*>(&b);
        st_cs_u2(static_cast<half*>(base) + elem_off, u);
    } else {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&a);
        u.y = *reinterpret_cast<const uint32_t*>(&b);
        st_cs_u2(static_cast<__nv_bfloat16*>(base) + elem_off, u);
    }
}

template <int SSM_FMT>
__device__ __forceinline__ void round_ssm4(float s[4]) {
    if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half2 a = __floats2half2_rn(fminf(fmaxf(s[0], -65504.0f), 65504.0f),
                                          fminf(fmaxf(s[1], -65504.0f), 65504.0f));
        const half2 b = __floats2half2_rn(fminf(fmaxf(s[2], -65504.0f), 65504.0f),
                                          fminf(fmaxf(s[3], -65504.0f), 65504.0f));
        const float2 fa = __half22float2(a);
        const float2 fb = __half22float2(b);
        s[0] = fa.x; s[1] = fa.y; s[2] = fb.x; s[3] = fb.y;
    } else if constexpr (SSM_FMT == GDN_SSM_BF16) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(s[0], s[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(s[2], s[3]);
        const float2 fa = __bfloat1622float2(a);
        const float2 fb = __bfloat1622float2(b);
        s[0] = fa.x; s[1] = fa.y; s[2] = fb.x; s[3] = fb.y;
    }
}

template <int SSM_FMT>
__device__ __forceinline__ float2 ld_ssm2(const void* base, size_t elem_off) {
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const float* p = static_cast<const float*>(base) + elem_off;
        return *reinterpret_cast<const float2*>(p);
    } else if constexpr (SSM_FMT == GDN_SSM_F16) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const half*>(base) + elem_off);
        return __half22float2(*reinterpret_cast<const half2*>(&u));
    } else {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const __nv_bfloat16*>(base) + elem_off);
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    }
}

template <int SSM_FMT>
__device__ __forceinline__ void st_ssm2(void* base, size_t elem_off, float a, float b) {
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        *reinterpret_cast<float2*>(static_cast<float*>(base) + elem_off) = make_float2(a, b);
    } else if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                                          fminf(fmaxf(b, -65504.0f), 65504.0f));
        *reinterpret_cast<uint32_t*>(static_cast<half*>(base) + elem_off) =
            *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __nv_bfloat162 bf = __floats2bfloat162_rn(a, b);
        *reinterpret_cast<uint32_t*>(static_cast<__nv_bfloat16*>(base) + elem_off) =
            *reinterpret_cast<const uint32_t*>(&bf);
    }
}

template <int SSM_FMT>
__device__ __forceinline__ void ld_ssm8(const void* base, size_t elem_off, bool evict, uint64_t pol, float out[8]) {
    static_assert(SSM_FMT != GDN_SSM_F32, "ld_ssm8 is for 16-bit SSM formats");
    if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half* p = static_cast<const half*>(base) + elem_off;
        const uint4 u = evict ? ld_v4_evict(p, pol) : __ldg(reinterpret_cast<const uint4*>(p));
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 d = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
        out[4] = c.x; out[5] = c.y; out[6] = d.x; out[7] = d.y;
    } else {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(base) + elem_off;
        const uint4 u = evict ? ld_v4_evict(p, pol) : __ldg(reinterpret_cast<const uint4*>(p));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
        out[4] = c.x; out[5] = c.y; out[6] = d.x; out[7] = d.y;
    }
}

template <int SSM_FMT>
__device__ __forceinline__ void st_ssm8(void* base, size_t elem_off, const float s[8]) {
    static_assert(SSM_FMT != GDN_SSM_F32, "st_ssm8 is for 16-bit SSM formats");
    if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half2 a = __floats2half2_rn(fminf(fmaxf(s[0], -65504.0f), 65504.0f), fminf(fmaxf(s[1], -65504.0f), 65504.0f));
        const half2 b = __floats2half2_rn(fminf(fmaxf(s[2], -65504.0f), 65504.0f), fminf(fmaxf(s[3], -65504.0f), 65504.0f));
        const half2 c = __floats2half2_rn(fminf(fmaxf(s[4], -65504.0f), 65504.0f), fminf(fmaxf(s[5], -65504.0f), 65504.0f));
        const half2 d = __floats2half2_rn(fminf(fmaxf(s[6], -65504.0f), 65504.0f), fminf(fmaxf(s[7], -65504.0f), 65504.0f));
        st_cs_u4(static_cast<half*>(base) + elem_off, make_uint4(
            *reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b),
            *reinterpret_cast<const uint32_t*>(&c), *reinterpret_cast<const uint32_t*>(&d)));
    } else {
        const __nv_bfloat162 a = __floats2bfloat162_rn(s[0], s[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(s[2], s[3]);
        const __nv_bfloat162 c = __floats2bfloat162_rn(s[4], s[5]);
        const __nv_bfloat162 d = __floats2bfloat162_rn(s[6], s[7]);
        st_cs_u4(static_cast<__nv_bfloat16*>(base) + elem_off, make_uint4(
            *reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b),
            *reinterpret_cast<const uint32_t*>(&c), *reinterpret_cast<const uint32_t*>(&d)));
    }
}

template <int SSM_FMT>
__device__ __forceinline__ void round_ssm8(float s[8]) {
    if constexpr (SSM_FMT == GDN_SSM_F16) {
        const half2 a = __floats2half2_rn(fminf(fmaxf(s[0], -65504.0f), 65504.0f), fminf(fmaxf(s[1], -65504.0f), 65504.0f));
        const half2 b = __floats2half2_rn(fminf(fmaxf(s[2], -65504.0f), 65504.0f), fminf(fmaxf(s[3], -65504.0f), 65504.0f));
        const half2 c = __floats2half2_rn(fminf(fmaxf(s[4], -65504.0f), 65504.0f), fminf(fmaxf(s[5], -65504.0f), 65504.0f));
        const half2 d = __floats2half2_rn(fminf(fmaxf(s[6], -65504.0f), 65504.0f), fminf(fmaxf(s[7], -65504.0f), 65504.0f));
        const float2 fa = __half22float2(a), fb = __half22float2(b), fc = __half22float2(c), fd = __half22float2(d);
        s[0] = fa.x; s[1] = fa.y; s[2] = fb.x; s[3] = fb.y;
        s[4] = fc.x; s[5] = fc.y; s[6] = fd.x; s[7] = fd.y;
    } else if constexpr (SSM_FMT == GDN_SSM_BF16) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(s[0], s[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(s[2], s[3]);
        const __nv_bfloat162 c = __floats2bfloat162_rn(s[4], s[5]);
        const __nv_bfloat162 d = __floats2bfloat162_rn(s[6], s[7]);
        const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b), fc = __bfloat1622float2(c), fd = __bfloat1622float2(d);
        s[0] = fa.x; s[1] = fa.y; s[2] = fb.x; s[3] = fb.y;
        s[4] = fc.x; s[5] = fc.y; s[6] = fd.x; s[7] = fd.y;
    }
}

// Static L2-resident scratch for fused single-launch GDN decode (128 KiB, 100% CUDA Graph safe)
__device__ __align__(16) __nv_bfloat16 g_gdn_m1_y[Q4_GDN_NV][Q4_GDN_DV];
__device__ __align__(16) __nv_bfloat16 g_gdn_m_y[16][Q4_GDN_NV][Q4_GDN_DV];
__device__ int g_gdn_m1_hdone[Q4_GDN_NV];
__device__ int g_gdn_m1_hkdone[Q4_GDN_NK];

// ============================================================================
// 4A. Fused Single-Launch GDN Decode & Multi-Row ReplaySSM Verify (M=1..16)
//
// Qwen4-35B-A3B GDN: NK=16, NV=32, DK=128, DV=128, CONV_K=4.
// Supports FP32 (default), FP16 (bit 18), and BF16 (bit 19) ssm_state storage
// with full FP32 register recurrence arithmetic.
// Wave 3:
//   - Single-launch M=1 fuses SSM + per-head exact 32-lane RMSNorm(y)*gate(z)
//     + race-free uint4 conv_state shift (eliminates 2nd launch & global y RMW!)
//   - 16-lane x 8-elem (16B uint4) SSM loads/stores & 4-step shuffle for FP16/BF16
//     in BOTH M=1 and M=2..16 (0-ULP [ROW0-INV], CALL=0!)
// ============================================================================

template <int SSM_FMT, bool SIGMOID_GATE>
__global__ void __launch_bounds__(128, 6)
k_gdn_decode_ssm_m1(const __nv_bfloat16* __restrict__ qkv,
                    const __nv_bfloat16* __restrict__ z,
                    const void* __restrict__ a_proj,
                    const void* __restrict__ b_proj,
                    const __nv_bfloat16* __restrict__ conv_w,
                    const float* __restrict__ a_log,
                    const float* __restrict__ dt_bias,
                    const __nv_bfloat16* __restrict__ norm_w,
                    __nv_bfloat16* __restrict__ conv_state,
                    void* __restrict__ ssm_state,
                    __nv_bfloat16* __restrict__ y_out,
                    int ab_dtype, float eps, uint32_t flags) {
    constexpr int NK = Q4_GDN_NK;   // 16
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int SPLITS = (SSM_FMT == GDN_SSM_F32) ? 6 : 8;

    const int sp     = static_cast<int>(blockIdx.x);   // 0..SPLITS-1
    const int hv     = static_cast<int>(blockIdx.y);   // 0..31
    const int hk     = hv >> 1;                        // 0..15
    const int tid    = static_cast<int>(threadIdx.x);  // 0..127
    const int warp   = tid >> 5;                       // 0..3
    const int lane   = tid & 31;

    const int dv_start = (DV * sp) / SPLITS;
    const int dv_end   = (DV * (sp + 1)) / SPLITS;     // F32: 21-22 rows/CTA; FP16/BF16: exact 16 rows/CTA!
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    const bool evict   = (flags & Q4_FLAG_EVICT_FIRST) != 0u;
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(16) float q_s[DK];
    __shared__ __align__(16) float k_s[DK];
    __shared__ __align__(16) float v_s[DV];
    __shared__ float wq_sq[4], wk_sq[4];
    __shared__ int s_last_head, s_last_hk;

    // Start streaming the first 2 rows of S[hv, dv, dk] BEFORE pdl_wait()!
    float4 s4_cur = make_float4(0, 0, 0, 0), s4_nxt = make_float4(0, 0, 0, 0);
    float s8_cur[8] = {}, s8_nxt[8] = {};
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const int dk_col = lane * 4;
        const int dv0 = dv_start + warp;
        const int dv1 = dv0 + 4;
        if (dv0 < dv_end) s4_cur = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, evict, pol);
        if (dv1 < dv_end) s4_nxt = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, evict, pol);
    } else {
        const int sub_w  = tid >> 4;        // 0..7 half-warps
        const int lane16 = tid & 15;        // 0..15 -> 8 DK-elems/lane (16B uint4!)
        const int dk_col = lane16 * 8;
        const int dv0 = dv_start + sub_w;
        const int dv1 = dv0 + 8;
        if (dv0 < dv_end) ld_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, evict, pol, s8_cur);
        if (dv1 < dv_end) ld_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, evict, pol, s8_nxt);
    }

    // Load static conv_w, a_log, dt_bias before pdl_wait() (independent of upstream writes)
    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV;
    float cw_q[4], cw_k[4], cw_v[4];
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + tid) * 4, cw_q);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + tid) * 4, cw_k);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v);
    const float alog_h = __ldg(a_log + hv);
    const float dtb_h  = __ldg(dt_bias + hv);
    const float q_scale = rsqrtf(static_cast<float>(DK));

    pdl_wait();

    // 1. Conv1D + fast SiLU + L2-norm for single token (conv_state is read-only until s_last_grid!)
    const float cq0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + q_base + tid));
    const float cq1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + q_base + tid));
    const float cq2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + q_base + tid));
    const float ck0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + k_base + tid));
    const float ck1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + k_base + tid));
    const float ck2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + k_base + tid));
    const float cv0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + v_base + tid));
    const float cv1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + v_base + tid));
    const float cv2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + v_base + tid));
    const float q_new = bf16_u16_to_f32(ld_u16_pdl(qkv + q_base + tid));
    const float k_new = bf16_u16_to_f32(ld_u16_pdl(qkv + k_base + tid));
    const float v_new = bf16_u16_to_f32(ld_u16_pdl(qkv + v_base + tid));
    const float qc = fast_silu_f32(cq0 * cw_q[0] + cq1 * cw_q[1] + cq2 * cw_q[2] + q_new * cw_q[3]);
    const float kc = fast_silu_f32(ck0 * cw_k[0] + ck1 * cw_k[1] + ck2 * cw_k[2] + k_new * cw_k[3]);
    const float vc = fast_silu_f32(cv0 * cw_v[0] + cv1 * cw_v[1] + cv2 * cw_v[2] + v_new * cw_v[3]);
    v_s[tid] = vc;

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

    const uint16_t ar16 = ld_u16_pdl(static_cast<const uint16_t*>(a_proj) + hv);
    const uint16_t br16 = ld_u16_pdl(static_cast<const uint16_t*>(b_proj) + hv);
    const float a_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(ar16) : bf16_u16_to_f32(ar16);
    const float b_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(br16) : bf16_u16_to_f32(br16);
    const float decay = fast_decay_f32(alog_h, a_val, dtb_h);
    const float beta  = fast_sigmoid_f32(b_val);

    // 2. Interleaved read(d+2) + compute(d) + write(d): overlaps DRAM reads & writes!
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const int dk_col = lane * 4;
        const float4 q4 = *reinterpret_cast<const float4*>(q_s + dk_col);
        const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);
        for (int dv = dv_start + warp; dv < dv_end; dv += 4) {
            const int dv_pf = dv + 8;
            float4 s_pf = make_float4(0, 0, 0, 0);
            if (dv_pf < dv_end) {
                s_pf = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv_pf) * DK + dk_col, evict, pol);
            }
            s4_cur.x *= decay; s4_cur.y *= decay; s4_cur.z *= decay; s4_cur.w *= decay;
            float pred = s4_cur.x * k4.x + s4_cur.y * k4.y + s4_cur.z * k4.z + s4_cur.w * k4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

            const float delta = beta * (v_s[dv] - pred);
            s4_cur.x = __fmaf_rn(delta, k4.x, s4_cur.x);
            s4_cur.y = __fmaf_rn(delta, k4.y, s4_cur.y);
            s4_cur.z = __fmaf_rn(delta, k4.z, s4_cur.z);
            s4_cur.w = __fmaf_rn(delta, k4.w, s4_cur.w);

            float out_v = s4_cur.x * q4.x + s4_cur.y * q4.y + s4_cur.z * q4.z + s4_cur.w * q4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

            if (lane == 0) g_gdn_m1_y[hv][dv] = __float2bfloat16_rn(out_v);
            st_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, s4_cur);
            s4_cur = s4_nxt;
            s4_nxt = s_pf;
        }
    } else {
        // SPLITS=8 -> exact 16 dv rows/CTA -> exact 2 rows (dv0, dv1) per half-warp, BOTH prefetched before pdl_wait()!
        // Parallel 2-row butterfly hides shfl_xor latency, eliminates outer loop & branch, 0-ULP bit-exact!
        const int sub_w  = tid >> 4;
        const int lane16 = tid & 15;
        const int dk_col = lane16 * 8;
        const uint32_t hmask = (sub_w & 1) ? 0xFFFF0000u : 0x0000FFFFu;
        const int dv0 = dv_start + sub_w;
        const int dv1 = dv0 + 8;
        const float4 q0 = *reinterpret_cast<const float4*>(q_s + dk_col);
        const float4 q1 = *reinterpret_cast<const float4*>(q_s + dk_col + 4);
        const float4 k0 = *reinterpret_cast<const float4*>(k_s + dk_col);
        const float4 k1 = *reinterpret_cast<const float4*>(k_s + dk_col + 4);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s8_cur[j] *= decay;
            s8_nxt[j] *= decay;
        }
        float pred0 = (s8_cur[0] * k0.x + s8_cur[1] * k0.y + s8_cur[2] * k0.z + s8_cur[3] * k0.w) +
                      (s8_cur[4] * k1.x + s8_cur[5] * k1.y + s8_cur[6] * k1.z + s8_cur[7] * k1.w);
        float pred1 = (s8_nxt[0] * k0.x + s8_nxt[1] * k0.y + s8_nxt[2] * k0.z + s8_nxt[3] * k0.w) +
                      (s8_nxt[4] * k1.x + s8_nxt[5] * k1.y + s8_nxt[6] * k1.z + s8_nxt[7] * k1.w);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            pred0 += __shfl_xor_sync(hmask, pred0, off);
            pred1 += __shfl_xor_sync(hmask, pred1, off);
        }

        const float delta0 = beta * (v_s[dv0] - pred0);
        const float delta1 = beta * (v_s[dv1] - pred1);
        s8_cur[0] = __fmaf_rn(delta0, k0.x, s8_cur[0]); s8_cur[1] = __fmaf_rn(delta0, k0.y, s8_cur[1]);
        s8_cur[2] = __fmaf_rn(delta0, k0.z, s8_cur[2]); s8_cur[3] = __fmaf_rn(delta0, k0.w, s8_cur[3]);
        s8_cur[4] = __fmaf_rn(delta0, k1.x, s8_cur[4]); s8_cur[5] = __fmaf_rn(delta0, k1.y, s8_cur[5]);
        s8_cur[6] = __fmaf_rn(delta0, k1.z, s8_cur[6]); s8_cur[7] = __fmaf_rn(delta0, k1.w, s8_cur[7]);
        s8_nxt[0] = __fmaf_rn(delta1, k0.x, s8_nxt[0]); s8_nxt[1] = __fmaf_rn(delta1, k0.y, s8_nxt[1]);
        s8_nxt[2] = __fmaf_rn(delta1, k0.z, s8_nxt[2]); s8_nxt[3] = __fmaf_rn(delta1, k0.w, s8_nxt[3]);
        s8_nxt[4] = __fmaf_rn(delta1, k1.x, s8_nxt[4]); s8_nxt[5] = __fmaf_rn(delta1, k1.y, s8_nxt[5]);
        s8_nxt[6] = __fmaf_rn(delta1, k1.z, s8_nxt[6]); s8_nxt[7] = __fmaf_rn(delta1, k1.w, s8_nxt[7]);

        float out0 = (s8_cur[0] * q0.x + s8_cur[1] * q0.y + s8_cur[2] * q0.z + s8_cur[3] * q0.w) +
                     (s8_cur[4] * q1.x + s8_cur[5] * q1.y + s8_cur[6] * q1.z + s8_cur[7] * q1.w);
        float out1 = (s8_nxt[0] * q0.x + s8_nxt[1] * q0.y + s8_nxt[2] * q0.z + s8_nxt[3] * q0.w) +
                     (s8_nxt[4] * q1.x + s8_nxt[5] * q1.y + s8_nxt[6] * q1.z + s8_nxt[7] * q1.w);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            out0 += __shfl_xor_sync(hmask, out0, off);
            out1 += __shfl_xor_sync(hmask, out1, off);
        }

        if (lane16 == 0) {
            g_gdn_m1_y[hv][dv0] = __float2bfloat16_rn(out0);
            g_gdn_m1_y[hv][dv1] = __float2bfloat16_rn(out1);
        }
        st_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, s8_cur);
        st_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, s8_nxt);
    }

    // 3. Fused per-head exact 32-lane RMSNorm(y)*gate(z) + parallel per-head/per-hk uint4 conv_state shift!
    //    Signal PDL right after ssm_state writes are fenced (100% race-free even on back-to-back GDN calls,
    //    overlaps downstream o_proj weight prefetch with the RMSNorm + conv_state shift epilogue!).
    __threadfence();
    __syncthreads();
    pdl_launch();
    if (tid == 0) {
        const int harr = atomicAdd(&g_gdn_m1_hdone[hv], 1) + 1;
        s_last_head = (harr == SPLITS) ? 1 : 0;
        if (s_last_head) g_gdn_m1_hdone[hv] = 0;

        const int hkarr = atomicAdd(&g_gdn_m1_hkdone[hk], 1) + 1;
        s_last_hk = (hkarr == 2 * SPLITS) ? 1 : 0;
        if (s_last_hk) g_gdn_m1_hkdone[hk] = 0;
    }
    __syncthreads();

    if (s_last_head && warp == 0) {
        const size_t off = static_cast<size_t>(hv) * 128 + 4 * lane;
        float nw[4], zv[4], yv[4];
        load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);
        load4_bf16_pdl(z, off, zv);
        {
            const uint2 u = ld_v2_cg(&g_gdn_m1_y[hv][4 * lane]);
            const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            yv[0] = fa.x; yv[1] = fa.y; yv[2] = fb.x; yv[3] = fb.y;
        }
        float ss = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g_val = SIGMOID_GATE ? fast_sigmoid_f32(zv[j]) : fast_silu_f32(zv[j]);
            yv[j] = (yv[j] * inv * nw[j]) * g_val;
        }
        store4_typed(y_out, Q4_DTYPE_BF16, off, yv);
    }

    if (s_last_head && warp == 1 && lane < 16) {
        const size_t c_off = static_cast<size_t>(v_base) + static_cast<size_t>(lane) * 8;
        const uint4 n0 = ld_v4_pdl(conv_state + static_cast<size_t>(1) * CH + c_off);
        const uint4 n1 = ld_v4_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
        const uint4 n2 = ld_v4_pdl(qkv + c_off);
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(0) * CH + c_off) = n0;
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(1) * CH + c_off) = n1;
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(2) * CH + c_off) = n2;
    }

    if (s_last_hk && warp == 2) {
        const size_t c_off = static_cast<size_t>((lane < 16) ? q_base : k_base) + static_cast<size_t>(lane & 15) * 8;
        const uint4 n0 = ld_v4_pdl(conv_state + static_cast<size_t>(1) * CH + c_off);
        const uint4 n1 = ld_v4_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
        const uint4 n2 = ld_v4_pdl(qkv + c_off);
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(0) * CH + c_off) = n0;
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(1) * CH + c_off) = n1;
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(2) * CH + c_off) = n2;
    }
}

// Single-Launch Fused Multi-Row GDN Decode / ReplaySSM (M=1..8, FP16/BF16: 256 CTAs = 1 wave @ 6 CTAs/SM, 0 B spills, 0-ULP [ROW0-INV]!):
//   - Fuses 2-barrier Conv1D + L2-norm + parallel 2-row butterfly ReplaySSM (both DV rows prefetched before pdl_wait!)
//     + exact 32-lane RMSNorm(y)*gate(z) + race-free conv_state shift into ONE kernel launch!
template <int SSM_FMT, bool SIGMOID_GATE>
__global__ void __launch_bounds__(128, (SSM_FMT == GDN_SSM_F32) ? 4 : 6)
k_gdn_decode_ssm_fused_m(const __nv_bfloat16* __restrict__ qkv,
                         const __nv_bfloat16* __restrict__ z,
                         const void* __restrict__ a_proj,
                         const void* __restrict__ b_proj,
                         const __nv_bfloat16* __restrict__ conv_w,
                         const float* __restrict__ a_log,
                         const float* __restrict__ dt_bias,
                         const __nv_bfloat16* __restrict__ norm_w,
                         __nv_bfloat16* __restrict__ conv_state,
                         void* __restrict__ ssm_state,
                         void* __restrict__ ssm_commit,
                         __nv_bfloat16* __restrict__ y_out,
                         int m, int commit_len, int ab_dtype, float eps, uint32_t flags) {
    constexpr int NK = Q4_GDN_NK;   // 16
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int SPLITS = (SSM_FMT == GDN_SSM_F32) ? 6 : 8;

    const int sp     = static_cast<int>(blockIdx.x);   // 0..SPLITS-1
    const int hv     = static_cast<int>(blockIdx.y);   // 0..31
    const int hk     = hv >> 1;                        // 0..15
    const int tid    = static_cast<int>(threadIdx.x);  // 0..127
    const int warp   = tid >> 5;                       // 0..3
    const int lane   = tid & 31;

    const int dv_start = (DV * sp) / SPLITS;
    const int dv_end   = (DV * (sp + 1)) / SPLITS;
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    const bool evict   = (flags & Q4_FLAG_EVICT_FIRST) != 0u;
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;
    const bool replay  = (flags & Q4_FLAG_REPLAY_SSM) != 0u;

    // Dynamic SMEM: q_s[m][128] + k_s[m][128] + v_s[m][128] (<= 12 KiB at m=8 -> 6 CTAs/SM!)
    extern __shared__ __align__(16) float smem_f[];
    float* q_s = smem_f;
    float* k_s = q_s + static_cast<size_t>(m) * DK;
    float* v_s = k_s + static_cast<size_t>(m) * DK;

    __shared__ float wq_sq[2][4], wk_sq[2][4];
    __shared__ float decay_s[16], beta_s[16];
    __shared__ int s_last_head, s_last_hk;

    // Weight-first PDL: start streaming first 2 rows of S[hv, dv, dk] BEFORE pdl_wait()!
    // For FP16/BF16 (SPLITS=8), each half-warp owns EXACTLY 2 rows (dv0, dv1) -> prefetch BOTH before pdl_wait()!
    float4 s4_cur = make_float4(0, 0, 0, 0), s4_nxt = make_float4(0, 0, 0, 0);
    float s8_0[8] = {}, s8_1[8] = {};
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const int dk_col = lane * 4;
        const int dv0 = dv_start + warp;
        const int dv1 = dv0 + 4;
        if (dv0 < dv_end) s4_cur = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, evict, pol);
        if (dv1 < dv_end) s4_nxt = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, evict, pol);
    } else {
        const int sub_w  = tid >> 4;
        const int lane16 = tid & 15;
        const int dk_col = lane16 * 8;
        const int dv0 = dv_start + sub_w;
        const int dv1 = dv0 + 8;
        ld_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, evict, pol, s8_0);
        ld_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, evict, pol, s8_1);
    }

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV;
    float cw_q[4], cw_k[4], cw_v[4];
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + tid) * 4, cw_q);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + tid) * 4, cw_k);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v);
    const float alog_h  = __ldg(a_log + hv);
    const float dtb_h   = __ldg(dt_bias + hv);
    const float q_scale = rsqrtf(static_cast<float>(DK));

    pdl_wait();

    // 1. Precompute decay & beta for all m rows in parallel
    if (tid < m) {
        const uint16_t ar16 = ld_u16_pdl(static_cast<const uint16_t*>(a_proj) + tid * NV + hv);
        const uint16_t br16 = ld_u16_pdl(static_cast<const uint16_t*>(b_proj) + tid * NV + hv);
        const float a_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(ar16) : bf16_u16_to_f32(ar16);
        const float b_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(br16) : bf16_u16_to_f32(br16);
        decay_s[tid] = fast_decay_f32(alog_h, a_val, dtb_h);
        beta_s[tid]  = fast_sigmoid_f32(b_val);
    }

    // 2. Conv1D + fast SiLU + L2-norm for rows r = 0..m-1 into SMEM (bit-exact with M=1 at r=0!)
    float cq0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + q_base + tid));
    float cq1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + q_base + tid));
    float cq2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + q_base + tid));
    float ck0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + k_base + tid));
    float ck1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + k_base + tid));
    float ck2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + k_base + tid));
    float cv0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + v_base + tid));
    float cv1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + v_base + tid));
    float cv2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + v_base + tid));

    for (int r = 0; r < m; ++r) {
        const int buf = r & 1;
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(r) * CH;
        const float q_new = bf16_u16_to_f32(ld_u16_pdl(row_qkv + q_base + tid));
        const float k_new = bf16_u16_to_f32(ld_u16_pdl(row_qkv + k_base + tid));
        const float v_new = bf16_u16_to_f32(ld_u16_pdl(row_qkv + v_base + tid));
        const float qc = fast_silu_f32(cq0 * cw_q[0] + cq1 * cw_q[1] + cq2 * cw_q[2] + q_new * cw_q[3]);
        const float kc = fast_silu_f32(ck0 * cw_k[0] + ck1 * cw_k[1] + ck2 * cw_k[2] + k_new * cw_k[3]);
        const float vc = fast_silu_f32(cv0 * cw_v[0] + cv1 * cw_v[1] + cv2 * cw_v[2] + v_new * cw_v[3]);
        cq0 = cq1; cq1 = cq2; cq2 = q_new;
        ck0 = ck1; ck1 = ck2; ck2 = k_new;
        cv0 = cv1; cv1 = cv2; cv2 = v_new;
        v_s[r * DV + tid] = vc;

        float qsq = qc * qc;
        float ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
            ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        }
        if (lane == 0) { wq_sq[buf][warp] = qsq; wk_sq[buf][warp] = ksq; }
        __syncthreads();

        const float q_inv = rsqrtf(wq_sq[buf][0] + wq_sq[buf][1] + wq_sq[buf][2] + wq_sq[buf][3] + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(wk_sq[buf][0] + wk_sq[buf][1] + wk_sq[buf][2] + wk_sq[buf][3] + 1e-6f);
        q_s[r * DK + tid] = qc * q_inv;
        k_s[r * DK + tid] = kc * k_inv;
    }
    __syncthreads();

    // 3. Prefetched single-pass SSM recurrence reading Q/K/V/decay/beta from SMEM (ZERO global reads in loop!)
    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const int dk_col = lane * 4;
        for (int dv = dv_start + warp; dv < dv_end; dv += 4) {
            const int dv_pf = dv + 8;
            float4 s4_pf = make_float4(0, 0, 0, 0);
            if (dv_pf < dv_end) {
                s4_pf = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv_pf) * DK + dk_col, evict, pol);
            }
            for (int r = 0; r < m; ++r) {
                const float4 q4   = *reinterpret_cast<const float4*>(q_s + r * DK + dk_col);
                const float4 k4   = *reinterpret_cast<const float4*>(k_s + r * DK + dk_col);
                const float decay = decay_s[r];
                const float beta  = beta_s[r];

                s4_cur.x *= decay; s4_cur.y *= decay; s4_cur.z *= decay; s4_cur.w *= decay;
                float pred = s4_cur.x * k4.x + s4_cur.y * k4.y + s4_cur.z * k4.z + s4_cur.w * k4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

                const float delta = beta * (v_s[r * DV + dv] - pred);
                s4_cur.x = __fmaf_rn(delta, k4.x, s4_cur.x);
                s4_cur.y = __fmaf_rn(delta, k4.y, s4_cur.y);
                s4_cur.z = __fmaf_rn(delta, k4.z, s4_cur.z);
                s4_cur.w = __fmaf_rn(delta, k4.w, s4_cur.w);

                float out_v = s4_cur.x * q4.x + s4_cur.y * q4.y + s4_cur.z * q4.z + s4_cur.w * q4.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

                if (lane == 0) g_gdn_m_y[r][hv][dv] = __float2bfloat16_rn(out_v);
                if (replay && ssm_commit && (r + 1 == commit_len)) {
                    st_ssm4<SSM_FMT>(ssm_commit, s_head_base + static_cast<size_t>(dv) * DK + dk_col, s4_cur);
                }
            }
            if (!replay || !ssm_commit) {
                st_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, s4_cur);
            }
            s4_cur = s4_nxt;
            s4_nxt = s4_pf;
        }
    } else {
        // SPLITS=8 -> exact 16 dv rows/CTA -> exact 2 rows (dv0, dv1) per half-warp, BOTH prefetched before pdl_wait()!
        // Parallel 2-row butterfly: 2x fewer SMEM Q/K loads, 2x shuffle ILP, zero wasted half-warps, 0-ULP bit-exact!
        const int sub_w  = tid >> 4;
        const int lane16 = tid & 15;
        const int dk_col = lane16 * 8;
        const uint32_t hmask = (sub_w & 1) ? 0xFFFF0000u : 0x0000FFFFu;
        const int dv0 = dv_start + sub_w;
        const int dv1 = dv0 + 8;

        for (int r = 0; r < m; ++r) {
            const float4 q0   = *reinterpret_cast<const float4*>(q_s + r * DK + dk_col);
            const float4 q1   = *reinterpret_cast<const float4*>(q_s + r * DK + dk_col + 4);
            const float4 k0   = *reinterpret_cast<const float4*>(k_s + r * DK + dk_col);
            const float4 k1   = *reinterpret_cast<const float4*>(k_s + r * DK + dk_col + 4);
            const float decay = decay_s[r];
            const float beta  = beta_s[r];

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s8_0[j] *= decay;
                s8_1[j] *= decay;
            }
            float pred0 = (s8_0[0] * k0.x + s8_0[1] * k0.y + s8_0[2] * k0.z + s8_0[3] * k0.w) +
                          (s8_0[4] * k1.x + s8_0[5] * k1.y + s8_0[6] * k1.z + s8_0[7] * k1.w);
            float pred1 = (s8_1[0] * k0.x + s8_1[1] * k0.y + s8_1[2] * k0.z + s8_1[3] * k0.w) +
                          (s8_1[4] * k1.x + s8_1[5] * k1.y + s8_1[6] * k1.z + s8_1[7] * k1.w);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                pred0 += __shfl_xor_sync(hmask, pred0, off);
                pred1 += __shfl_xor_sync(hmask, pred1, off);
            }

            const float delta0 = beta * (v_s[r * DV + dv0] - pred0);
            const float delta1 = beta * (v_s[r * DV + dv1] - pred1);
            s8_0[0] = __fmaf_rn(delta0, k0.x, s8_0[0]); s8_0[1] = __fmaf_rn(delta0, k0.y, s8_0[1]);
            s8_0[2] = __fmaf_rn(delta0, k0.z, s8_0[2]); s8_0[3] = __fmaf_rn(delta0, k0.w, s8_0[3]);
            s8_0[4] = __fmaf_rn(delta0, k1.x, s8_0[4]); s8_0[5] = __fmaf_rn(delta0, k1.y, s8_0[5]);
            s8_0[6] = __fmaf_rn(delta0, k1.z, s8_0[6]); s8_0[7] = __fmaf_rn(delta0, k1.w, s8_0[7]);
            s8_1[0] = __fmaf_rn(delta1, k0.x, s8_1[0]); s8_1[1] = __fmaf_rn(delta1, k0.y, s8_1[1]);
            s8_1[2] = __fmaf_rn(delta1, k0.z, s8_1[2]); s8_1[3] = __fmaf_rn(delta1, k0.w, s8_1[3]);
            s8_1[4] = __fmaf_rn(delta1, k1.x, s8_1[4]); s8_1[5] = __fmaf_rn(delta1, k1.y, s8_1[5]);
            s8_1[6] = __fmaf_rn(delta1, k1.z, s8_1[6]); s8_1[7] = __fmaf_rn(delta1, k1.w, s8_1[7]);

            float out0 = (s8_0[0] * q0.x + s8_0[1] * q0.y + s8_0[2] * q0.z + s8_0[3] * q0.w) +
                         (s8_0[4] * q1.x + s8_0[5] * q1.y + s8_0[6] * q1.z + s8_0[7] * q1.w);
            float out1 = (s8_1[0] * q0.x + s8_1[1] * q0.y + s8_1[2] * q0.z + s8_1[3] * q0.w) +
                         (s8_1[4] * q1.x + s8_1[5] * q1.y + s8_1[6] * q1.z + s8_1[7] * q1.w);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                out0 += __shfl_xor_sync(hmask, out0, off);
                out1 += __shfl_xor_sync(hmask, out1, off);
            }

            if (lane16 == 0) {
                g_gdn_m_y[r][hv][dv0] = __float2bfloat16_rn(out0);
                g_gdn_m_y[r][hv][dv1] = __float2bfloat16_rn(out1);
            }
            if (replay && ssm_commit && (r + 1 == commit_len)) {
                st_ssm8<SSM_FMT>(ssm_commit, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, s8_0);
                st_ssm8<SSM_FMT>(ssm_commit, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, s8_1);
            }
            if (r + 1 < m) {
                round_ssm8<SSM_FMT>(s8_0);
                round_ssm8<SSM_FMT>(s8_1);
            }
        }
        if (!replay || !ssm_commit) {
            st_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, s8_0);
            st_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, s8_1);
        }
    }

    // 4. Fused per-head exact 32-lane RMSNorm(y)*gate(z) across all m rows + race-free conv_state shift!
    //    Signal PDL right after ssm_state writes are fenced (100% race-free, overlaps downstream o_proj weight prefetch!).
    __threadfence();
    __syncthreads();
    pdl_launch();
    if (tid == 0) {
        const int harr = atomicAdd(&g_gdn_m1_hdone[hv], 1) + 1;
        s_last_head = (harr == SPLITS) ? 1 : 0;
        if (s_last_head) g_gdn_m1_hdone[hv] = 0;

        if (!replay) {
            const int hkarr = atomicAdd(&g_gdn_m1_hkdone[hk], 1) + 1;
            s_last_hk = (hkarr == 2 * SPLITS) ? 1 : 0;
            if (s_last_hk) g_gdn_m1_hkdone[hk] = 0;
        } else {
            s_last_hk = 0;
        }
    }
    __syncthreads();

    auto shift_conv_u4 = [&](size_t c_off) {
        uint4 n0, n1, n2;
        if (m == 1) {
            n0 = ld_v4_pdl(conv_state + static_cast<size_t>(1) * CH + c_off);
            n1 = ld_v4_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
            n2 = ld_v4_pdl(qkv + c_off);
        } else if (m == 2) {
            n0 = ld_v4_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
            n1 = ld_v4_pdl(qkv + static_cast<size_t>(0) * CH + c_off);
            n2 = ld_v4_pdl(qkv + static_cast<size_t>(1) * CH + c_off);
        } else {
            n0 = ld_v4_pdl(qkv + static_cast<size_t>(m - 3) * CH + c_off);
            n1 = ld_v4_pdl(qkv + static_cast<size_t>(m - 2) * CH + c_off);
            n2 = ld_v4_pdl(qkv + static_cast<size_t>(m - 1) * CH + c_off);
        }
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(0) * CH + c_off) = n0;
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(1) * CH + c_off) = n1;
        *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(2) * CH + c_off) = n2;
    };

    if (s_last_head) {
        float nw[4];
        load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);
        for (int r = warp; r < m; r += 4) {
            const size_t off = (static_cast<size_t>(r) * NV + hv) * 128 + 4 * lane;
            float zv[4], yv[4];
            load4_bf16_pdl(z, off, zv);
            {
                const uint2 u = ld_v2_cg(&g_gdn_m_y[r][hv][4 * lane]);
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                yv[0] = fa.x; yv[1] = fa.y; yv[2] = fb.x; yv[3] = fb.y;
            }
            float ss = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g_val = SIGMOID_GATE ? fast_sigmoid_f32(zv[j]) : fast_silu_f32(zv[j]);
                yv[j] = (yv[j] * inv * nw[j]) * g_val;
            }
            store4_typed(y_out, Q4_DTYPE_BF16, off, yv);
        }
        if (!replay && warp == 0 && lane < 16) {
            shift_conv_u4(static_cast<size_t>(v_base) + static_cast<size_t>(lane) * 8);
        }
    }

    if (s_last_hk && warp == 1) {
        shift_conv_u4(static_cast<size_t>((lane < 16) ? q_base : k_base) + static_cast<size_t>(lane & 15) * 8);
    }
}

// Static .bss L2-resident scratch for multi-row GDN decode/ReplaySSM (M=2..16):
// 516 KiB total (0 B in .so, 100% L2-resident on GB10 24 MiB L2, 100% CUDA Graph safe!).
// Lets k_gdn_decode_prep (48 CTAs = 1 wave) compute Q/K/V Conv1D+L2norm+decay/beta ONCE,
// then k_gdn_decode_ssm_fast (512 CTAs, 0 SMEM, 0 barriers in loop) streams S with full occupancy!
__device__ __align__(16) float g_gdn_q[16][Q4_GDN_NK][Q4_GDN_DK];
__device__ __align__(16) float g_gdn_k[16][Q4_GDN_NK][Q4_GDN_DK];
__device__ __align__(16) float g_gdn_v[16][Q4_GDN_NV][Q4_GDN_DV];
__device__ __align__(16) float g_gdn_decay[16][Q4_GDN_NV];
__device__ __align__(16) float g_gdn_beta[16][Q4_GDN_NV];

__device__ __forceinline__ float4 ld_f4_pdl_local(const float* p) {
    const uint4 u = ld_v4_pdl(p);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

// Pass 1a (M=2..16): 48-CTA (16 QK + 32 V+a+b = exact 1.00 wave!) single-pass Conv1D + L2-norm + decay/beta.
// Strictly read-only on conv_state (exact same FP32 reduction order as M=1 -> 0-ULP bit-exact!).
__global__ void __launch_bounds__(128, 4)
k_gdn_decode_prep(const __nv_bfloat16* __restrict__ qkv,
                  const void* __restrict__ a_proj,
                  const void* __restrict__ b_proj,
                  const __nv_bfloat16* __restrict__ conv_w,
                  const float* __restrict__ a_log,
                  const float* __restrict__ dt_bias,
                  const __nv_bfloat16* __restrict__ conv_state,
                  int m, int ab_dtype) {
    pdl_launch();
    constexpr int NK = Q4_GDN_NK;   // 16
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192

    const int bid  = static_cast<int>(blockIdx.x);   // 0..15 = QK heads, 16..47 = V+a+b heads
    const int tid  = static_cast<int>(threadIdx.x);  // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (bid < NK) {
        const int hk = bid;
        const int q_base = hk * DK;
        const int k_base = NK * DK + hk * DK;
        const float q_scale = rsqrtf(static_cast<float>(DK));
        float cw_q[4], cw_k[4];
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + tid) * 4, cw_q);
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + tid) * 4, cw_k);

        __shared__ float wq_sq[2][4], wk_sq[2][4];
        pdl_wait();

        float cq0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + q_base + tid));
        float cq1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + q_base + tid));
        float cq2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + q_base + tid));
        float ck0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + k_base + tid));
        float ck1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + k_base + tid));
        float ck2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + k_base + tid));

        for (int r = 0; r < m; ++r) {
            const int buf = r & 1;
            const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(r) * CH;
            const float q_new = bf16_u16_to_f32(ld_u16_pdl(row_qkv + q_base + tid));
            const float k_new = bf16_u16_to_f32(ld_u16_pdl(row_qkv + k_base + tid));
            const float qc = fast_silu_f32(cq0 * cw_q[0] + cq1 * cw_q[1] + cq2 * cw_q[2] + q_new * cw_q[3]);
            const float kc = fast_silu_f32(ck0 * cw_k[0] + ck1 * cw_k[1] + ck2 * cw_k[2] + k_new * cw_k[3]);
            cq0 = cq1; cq1 = cq2; cq2 = q_new;
            ck0 = ck1; ck1 = ck2; ck2 = k_new;

            float qsq = qc * qc;
            float ksq = kc * kc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
                ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
            }
            if (lane == 0) { wq_sq[buf][warp] = qsq; wk_sq[buf][warp] = ksq; }
            __syncthreads();

            const float q_inv = rsqrtf(wq_sq[buf][0] + wq_sq[buf][1] + wq_sq[buf][2] + wq_sq[buf][3] + 1e-6f) * q_scale;
            const float k_inv = rsqrtf(wk_sq[buf][0] + wk_sq[buf][1] + wk_sq[buf][2] + wk_sq[buf][3] + 1e-6f);
            g_gdn_q[r][hk][tid] = qc * q_inv;
            g_gdn_k[r][hk][tid] = kc * k_inv;
        }
    } else {
        const int hv = bid - NK;
        const int v_base = 2 * NK * DK + hv * DV;
        float cw_v[4];
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v);
        const float alog_h = __ldg(a_log + hv);
        const float dtb_h  = __ldg(dt_bias + hv);
        pdl_wait();

        if (tid < m) {
            const uint16_t ar16 = ld_u16_pdl(static_cast<const uint16_t*>(a_proj) + tid * NV + hv);
            const uint16_t br16 = ld_u16_pdl(static_cast<const uint16_t*>(b_proj) + tid * NV + hv);
            const float a_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(ar16) : bf16_u16_to_f32(ar16);
            const float b_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(br16) : bf16_u16_to_f32(br16);
            g_gdn_decay[tid][hv] = fast_decay_f32(alog_h, a_val, dtb_h);
            g_gdn_beta[tid][hv]  = fast_sigmoid_f32(b_val);
        }

        float cv0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + v_base + tid));
        float cv1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + v_base + tid));
        float cv2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + v_base + tid));
        for (int r = 0; r < m; ++r) {
            const float v_new = bf16_u16_to_f32(ld_u16_pdl(qkv + static_cast<size_t>(r) * CH + v_base + tid));
            g_gdn_v[r][hv][tid] = fast_silu_f32(cv0 * cw_v[0] + cv1 * cw_v[1] + cv2 * cw_v[2] + v_new * cw_v[3]);
            cv0 = cv1; cv1 = cv2; cv2 = v_new;
        }
    }
}

// Pass 1b (M=5..16 FP16/BF16, M=9..16 F32): Zero-SMEM, Zero-Barrier-In-Loop, High-Occupancy Parallel-Butterfly ReplaySSM!
// Streams ssm_state BEFORE pdl_wait() (hiding 100% of k_gdn_decode_prep!), then replays M rows
// with exact inter-row FP16/BF16 state rounding (0-ULP bit-exact with sequential M=1 decode!).
// For SSM_FMT != F32, uses 8 half-warps x 16 lanes x 8 elems (16B uint4 + 4-step shuffle!).
template <int SSM_FMT, int ROWS_PER_WARP = 2>
__global__ void __launch_bounds__(128, (ROWS_PER_WARP <= 2) ? 8 : 6)
k_gdn_decode_ssm(void* __restrict__ ssm_state,
                 void* __restrict__ ssm_commit,
                 __nv_bfloat16* __restrict__ y_raw,
                 int m, int commit_len, uint32_t flags) {
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int GROUPS = (SSM_FMT == GDN_SSM_F32) ? 4 : 8;
    constexpr int DV_CTA = GROUPS * ROWS_PER_WARP;

    const int sp     = static_cast<int>(blockIdx.x);
    const int hv     = static_cast<int>(blockIdx.y);
    const int hk     = hv >> 1;
    const int tid    = static_cast<int>(threadIdx.x);
    const int dv_start = sp * DV_CTA;

    const bool evict   = (flags & Q4_FLAG_EVICT_FIRST) != 0u;
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;

    if constexpr (SSM_FMT == GDN_SSM_F32) {
        const int warp   = tid >> 5;
        const int lane   = tid & 31;
        const int dk_col = lane * 4;

        float s_reg[ROWS_PER_WARP][4];
#pragma unroll
        for (int d = 0; d < ROWS_PER_WARP; ++d) {
            const int dv = dv_start + warp + d * 4;
            const float4 u = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, evict, pol);
            s_reg[d][0] = u.x; s_reg[d][1] = u.y; s_reg[d][2] = u.z; s_reg[d][3] = u.w;
        }

        pdl_wait();

        for (int r = 0; r < m; ++r) {
            const float4 q4   = ld_f4_pdl_local(&g_gdn_q[r][hk][dk_col]);
            const float4 k4   = ld_f4_pdl_local(&g_gdn_k[r][hk][dk_col]);
            const float decay = ld_f32_pdl(&g_gdn_decay[r][hv]);
            const float beta  = ld_f32_pdl(&g_gdn_beta[r][hv]);

            float pred[ROWS_PER_WARP];
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                s_reg[d][0] *= decay; s_reg[d][1] *= decay;
                s_reg[d][2] *= decay; s_reg[d][3] *= decay;
                pred[d] = s_reg[d][0] * k4.x + s_reg[d][1] * k4.y + s_reg[d][2] * k4.z + s_reg[d][3] * k4.w;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) pred[d] += __shfl_xor_sync(0xffffffffu, pred[d], off);
            }

            float out_v[ROWS_PER_WARP];
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                const int dv = dv_start + warp + d * 4;
                const float vc = ld_f32_pdl(&g_gdn_v[r][hv][dv]);
                const float delta = beta * (vc - pred[d]);
                s_reg[d][0] = __fmaf_rn(delta, k4.x, s_reg[d][0]);
                s_reg[d][1] = __fmaf_rn(delta, k4.y, s_reg[d][1]);
                s_reg[d][2] = __fmaf_rn(delta, k4.z, s_reg[d][2]);
                s_reg[d][3] = __fmaf_rn(delta, k4.w, s_reg[d][3]);
                out_v[d] = s_reg[d][0] * q4.x + s_reg[d][1] * q4.y + s_reg[d][2] * q4.z + s_reg[d][3] * q4.w;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) out_v[d] += __shfl_xor_sync(0xffffffffu, out_v[d], off);
            }

            if (lane == 0) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) {
                    const int dv = dv_start + warp + d * 4;
                    y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv] = __float2bfloat16_rn(out_v[d]);
                }
            }

            if ((flags & Q4_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) {
                    const int dv = dv_start + warp + d * 4;
                    st_ssm4<SSM_FMT>(ssm_commit, s_head_base + static_cast<size_t>(dv) * DK + dk_col,
                                     make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
                }
            }
        }

        if (!(flags & Q4_FLAG_REPLAY_SSM) || !ssm_commit) {
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                const int dv = dv_start + warp + d * 4;
                st_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col,
                                 make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
            }
        }
    } else {
        const int sub_w  = tid >> 4;        // 0..7 half-warps
        const int lane16 = tid & 15;        // 0..15 -> 8 DK-elems/lane (16B uint4!)
        const int dk_col = lane16 * 8;

        float s_reg[ROWS_PER_WARP][8];
#pragma unroll
        for (int d = 0; d < ROWS_PER_WARP; ++d) {
            const int dv = dv_start + sub_w + d * 8;
            ld_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, evict, pol, s_reg[d]);
        }

        pdl_wait();

        for (int r = 0; r < m; ++r) {
            const float4 q0   = ld_f4_pdl_local(&g_gdn_q[r][hk][dk_col]);
            const float4 q1   = ld_f4_pdl_local(&g_gdn_q[r][hk][dk_col + 4]);
            const float4 k0   = ld_f4_pdl_local(&g_gdn_k[r][hk][dk_col]);
            const float4 k1   = ld_f4_pdl_local(&g_gdn_k[r][hk][dk_col + 4]);
            const float decay = ld_f32_pdl(&g_gdn_decay[r][hv]);
            const float beta  = ld_f32_pdl(&g_gdn_beta[r][hv]);

            float pred[ROWS_PER_WARP];
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
#pragma unroll
                for (int j = 0; j < 8; ++j) s_reg[d][j] *= decay;
                pred[d] = (s_reg[d][0] * k0.x + s_reg[d][1] * k0.y + s_reg[d][2] * k0.z + s_reg[d][3] * k0.w) +
                          (s_reg[d][4] * k1.x + s_reg[d][5] * k1.y + s_reg[d][6] * k1.z + s_reg[d][7] * k1.w);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) pred[d] += __shfl_xor_sync(0xffffffffu, pred[d], off);
            }

            float out_v[ROWS_PER_WARP];
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                const int dv = dv_start + sub_w + d * 8;
                const float vc = ld_f32_pdl(&g_gdn_v[r][hv][dv]);
                const float delta = beta * (vc - pred[d]);
                s_reg[d][0] = __fmaf_rn(delta, k0.x, s_reg[d][0]); s_reg[d][1] = __fmaf_rn(delta, k0.y, s_reg[d][1]);
                s_reg[d][2] = __fmaf_rn(delta, k0.z, s_reg[d][2]); s_reg[d][3] = __fmaf_rn(delta, k0.w, s_reg[d][3]);
                s_reg[d][4] = __fmaf_rn(delta, k1.x, s_reg[d][4]); s_reg[d][5] = __fmaf_rn(delta, k1.y, s_reg[d][5]);
                s_reg[d][6] = __fmaf_rn(delta, k1.z, s_reg[d][6]); s_reg[d][7] = __fmaf_rn(delta, k1.w, s_reg[d][7]);
                out_v[d] = (s_reg[d][0] * q0.x + s_reg[d][1] * q0.y + s_reg[d][2] * q0.z + s_reg[d][3] * q0.w) +
                           (s_reg[d][4] * q1.x + s_reg[d][5] * q1.y + s_reg[d][6] * q1.z + s_reg[d][7] * q1.w);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) out_v[d] += __shfl_xor_sync(0xffffffffu, out_v[d], off);
            }

            if (lane16 == 0) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) {
                    const int dv = dv_start + sub_w + d * 8;
                    y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv] = __float2bfloat16_rn(out_v[d]);
                }
            }

            if ((flags & Q4_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) {
                    const int dv = dv_start + sub_w + d * 8;
                    st_ssm8<SSM_FMT>(ssm_commit, s_head_base + static_cast<size_t>(dv) * DK + dk_col, s_reg[d]);
                }
            }

            if (r + 1 < m) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) round_ssm8<SSM_FMT>(s_reg[d]);
            }
        }

        if (!(flags & Q4_FLAG_REPLAY_SSM) || !ssm_commit) {
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                const int dv = dv_start + sub_w + d * 8;
                st_ssm8<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, s_reg[d]);
            }
        }
    }
    pdl_launch();
}

// Pass 2: Fused per-head RMSNorm(y) * gate(z) + race-free decode conv_state shift!
// Default: SiLU(z); when Q4_FLAG_GDN_SIGMOID_GATE (bit 17) is set: Qwen4 sigmoid(z).
// When Q4_FLAG_REPLAY_SSM is set, host passes qkv=nullptr, conv_state=nullptr -> non-mutating!
template <bool SIGMOID_GATE>
__global__ void __launch_bounds__(128)
k_gdn_rmsnorm_gate(const __nv_bfloat16* __restrict__ z,
                   const __nv_bfloat16* __restrict__ norm_w,
                   __nv_bfloat16* __restrict__ y,
                   const __nv_bfloat16* __restrict__ qkv,
                   __nv_bfloat16* __restrict__ conv_state,
                   int m, int nv, float eps) {
    pdl_launch();
    constexpr int CH = 2 * Q4_GDN_NK * Q4_GDN_DK + Q4_GDN_NV * Q4_GDN_DV;  // 8192
    const int head_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;

    float nw[4];
    load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);
    pdl_wait();

    if (head_idx < m * nv) {
        const size_t off = static_cast<size_t>(head_idx) * 128 + 4 * lane;
        float zv[4], yv[4];
        load4_bf16_pdl(z, off, zv);
        load4_bf16_pdl(y, off, yv);

        float ss = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g_val = SIGMOID_GATE ? fast_sigmoid_f32(zv[j]) : fast_silu_f32(zv[j]);
            yv[j] = (yv[j] * inv * nw[j]) * g_val;
        }
        store4_typed(y, Q4_DTYPE_BF16, off, yv);
    }

    if (conv_state && qkv) {
        const int stride = static_cast<int>(gridDim.x) * 128;
        for (int ch8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
             ch8 < CH / 8; ch8 += stride) {
            const size_t c_off = static_cast<size_t>(ch8) * 8;
            uint4 n0, n1, n2;
            if (m == 1) {
                n0 = ld_v4_pdl(conv_state + static_cast<size_t>(1) * CH + c_off);
                n1 = ld_v4_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
                n2 = ld_v4_pdl(qkv + c_off);
            } else if (m == 2) {
                n0 = ld_v4_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
                n1 = ld_v4_pdl(qkv + static_cast<size_t>(0) * CH + c_off);
                n2 = ld_v4_pdl(qkv + static_cast<size_t>(1) * CH + c_off);
            } else {
                n0 = ld_v4_pdl(qkv + static_cast<size_t>(m - 3) * CH + c_off);
                n1 = ld_v4_pdl(qkv + static_cast<size_t>(m - 2) * CH + c_off);
                n2 = ld_v4_pdl(qkv + static_cast<size_t>(m - 1) * CH + c_off);
            }
            *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(0) * CH + c_off) = n0;
            *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(1) * CH + c_off) = n1;
            *reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(2) * CH + c_off) = n2;
        }
    }
}

// ============================================================================
// 4B. Wave-2 L2-Resident Slabbed C=32 Prefill Chunked WY GDN Scan
//
// Upgrades over Wave 1 (~94.7 ms/30L @ 8K -> ~68.1 ms/30L @ 8K, 1.39x faster!):
//   - T_SLAB=512 L2-resident slabbing: entire inter-stage working set (Q, K, A,
//     QKg, lg, beta, y_slab = 15.0 MiB) stays 100% resident in GB10's 24 MiB L2!
//   - PDL-safe L2::evict_first on streaming qkv & z reads + st.global.cs on final
//     y/mx_fp8 writes prevents streaming tensors from evicting hot slab buffers.
//   - k1: 128t (4 CTAs/SM), 0 CALLs, 8-elem/lane split-Q/K Conv1D + 1-row
//     register-resident 16x16 inverse + 2-MMA 32x32 merge, coalesced uint4 STG.
//   - k2: 64t (2 warps, 3 CTAs/SM -> 128 CTAs in 1 wave), 0 CALLs, full-DK
//     S_reg[16][4] (eliminates wk=0/1 SMEM roundtrip), vectorized bfloat162
//     V Conv1D+SiLU, Sa packed before cp_wait<2>, zero-conflict Y_out_s swizzle.
//   - epilogue: vectorized uint4 16B BF16 & L2-evicting MXFP8 paths, 0 CALLs.
// ============================================================================

__device__ __forceinline__ int gdn_swz_c8(int row, int c8) {
    return (c8 ^ (row & 7)) * 8;
}

__device__ __forceinline__ int gdn_swz_32(int row, int col) {
    return col ^ (((row >> 1) & 3) * 8);
}

__device__ __forceinline__ uint32_t gdn_pack_f16x2(float a, float b) {
    const half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Paired NK=16 Stage 1 (128t, 4 CTAs/SM -> 24 KiB SMEM, 0 B spills, 0 CALLs!)
__global__ void __launch_bounds__(128, 4)
k_gdn_wy_k1_c32(const __nv_bfloat16* __restrict__ qkv,
                const void* __restrict__ a_proj,
                const void* __restrict__ b_proj,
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
                int t_off, int T_slab, int ab_dtype) {
    pdl_launch();
    constexpr int C = 32, NK = Q4_GDN_NK, NV = Q4_GDN_NV, DK = Q4_GDN_DK;
    constexpr int CH = 2 * NK * DK + NV * Q4_GDN_DV;
    constexpr float LOG2E = 1.4426950408889634f;

    const int chunk = static_cast<int>(blockIdx.x);
    const int hk    = static_cast<int>(blockIdx.y);  // 0..15
    const int hv0   = hk * 2;
    const int hv1   = hv0 + 1;
    const int t_loc = chunk * C;
    const int t0    = t_off + t_loc;
    const int rows  = imin(C, T_slab - t_loc);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_base    = hk * DK;
    const int k_base    = NK * DK + hk * DK;
    const float q_scale = rsqrtf(static_cast<float>(DK));
    const uint64_t pol  = l2_evict_first_pol();

    // Load static read-only conv_w / a_log / dt_bias before pdl_wait()
    const int is_k   = lane >> 4;
    const int c8     = lane & 15;
    const int d8     = c8 * 8;
    const int ch_off = (is_k ? k_base : q_base) + d8;
    float cw[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(ch_off + j) * 4, cw[j]);
    }
    const float alog_w = (warp < 2) ? __ldg(a_log + hv0 + warp) : 0.0f;
    const float dtb_w  = (warp < 2) ? __ldg(dt_bias + hv0 + warp) : 0.0f;

    pdl_wait();
    if (rows <= 0) {
        return;
    }

    // Dynamic SMEM (24,576 B) + Static SMEM (512 B) = 25,088 B -> 4 CTAs/SM on GB10!
    // Halo_s[4][3][256] bf16 (6,144 B) aliases dead A_s0+A_s1 (8,192 B) during Steps 1-2!
    extern __shared__ __align__(128) uint8_t smem[];
    half  (*Q_s)[DK] = reinterpret_cast<half  (*)[DK]>(smem);
    half  (*K_s)[DK] = reinterpret_cast<half  (*)[DK]>(smem + 8192);
    float (*A_s0)[C] = reinterpret_cast<float (*)[C]>(smem + 16384);
    float (*A_s1)[C] = reinterpret_cast<float (*)[C]>(smem + 20480);
    __nv_bfloat16 (*Halo_s)[3][2 * DK] = reinterpret_cast<__nv_bfloat16 (*)[3][2 * DK]>(smem + 16384);
    __shared__ float g_cum[2][C], b_s[2][C];

    // Prefetch 12 shared halo/boundary rows (3/warp) into Halo_s via cp.async overlapped with Step 1:
    //   warps 0..2 -> rows 5..7, 13..15, 21..23 (reused by both warp w and warp w+1!)
    //   warp 3     -> chunk-start halo rows -3..-1 (from conv_state or qkv)
    // Eliminates 9 redundant global QKV row reads/CTA (44 -> 35 rows, -20.5% DRAM/L2 traffic)!
    const int halo_col = is_k * DK + d8;
    if (warp < 3) {
        const int r_base_h = warp * 8 + 5;
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const int rh = r_base_h + tap;
            const bool ok = (rh < rows);
            cp16z_evict(&Halo_s[warp][tap][halo_col],
                        qkv + static_cast<size_t>(t0 + (ok ? rh : 0)) * CH + ch_off,
                        ok, pol);
        }
    } else {
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const int pos = t0 + tap - 3;
            if (pos < 0) {
                cp16z(&Halo_s[3][tap][halo_col],
                      conv_state + static_cast<size_t>(pos + 3) * CH + ch_off, true);
            } else {
                cp16z_evict(&Halo_s[3][tap][halo_col],
                            qkv + static_cast<size_t>(pos) * CH + ch_off, true, pol);
            }
        }
    }
    cp_commit();

    // 1. Warps 0..1 parallel inclusive scan for hv0 and hv1 g_cum & beta
    if (warp < 2) {
        const int hv = hv0 + warp;
        float g_step = 0.0f, bv = 0.0f;
        if (lane < rows) {
            const uint16_t ar = ld_u16_pdl(static_cast<const uint16_t*>(a_proj) + (t0 + lane) * NV + hv);
            const uint16_t br = ld_u16_pdl(static_cast<const uint16_t*>(b_proj) + (t0 + lane) * NV + hv);
            const float a_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(ar) : bf16_u16_to_f32(ar);
            const float b_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(br) : bf16_u16_to_f32(br);
            g_step = -ex2_approx_f32(alog_w * LOG2E) * fast_softplus_f32(a_val + dtb_w);
            bv     = fast_sigmoid_f32(b_val);
        }
        float run = g_step;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, run, off);
            if (lane >= off) run += up;
        }
        g_cum[warp][lane] = run * LOG2E;
        b_s[warp][lane]   = bv;
        if (lane < rows) {
            lg_out[(t_loc + lane) * NV + hv]   = run;
            beta_out[(t_loc + lane) * NV + hv] = bv;
        }
    }

    cp_wait<0>();
    __syncthreads();

    // 2. 8-elem/lane half-warp Q/K Conv1D + SiLU + L2-norm (0 redundant halo loads!)
    {
        const float sc    = is_k ? 1.0f : q_scale;
        half (*Dst_s)[DK] = is_k ? K_s : Q_s;
        half* dst_g       = is_k ? k_out : q_out;

        auto unpack_bf16x8 = [](uint4 u, float (&out)[8]) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
            out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
        };
        const int r_begin   = warp * 8;
        const int r_end     = imin(r_begin + 8, rows);
        const int prev_slot = (warp + 3) & 3;
        auto read_row8 = [&](int r_local, float (&out)[8]) {
            if (warp < 3 && r_local >= r_begin + 5) {
                unpack_bf16x8(*reinterpret_cast<const uint4*>(&Halo_s[warp][r_local - (r_begin + 5)][halo_col]), out);
            } else {
                ld8_bf16_pdl_evict(qkv, static_cast<size_t>(t0 + r_local) * CH + ch_off, pol, out);
            }
        };
        float h0[8], h1[8], h2[8], cur[8];
        if (r_begin < r_end) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&Halo_s[prev_slot][0][halo_col]), h0);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&Halo_s[prev_slot][1][halo_col]), h1);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&Halo_s[prev_slot][2][halo_col]), h2);
            read_row8(r_begin, cur);
        }
        for (int r = r_begin; r < r_end; ++r) {
            float nxt[8];
            if (r + 1 < r_end) read_row8(r + 1, nxt);
            float cv[8], sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                cv[j] = fast_silu_f32(__fmaf_rn(h0[j], cw[j][0],
                                      __fmaf_rn(h1[j], cw[j][1],
                                      __fmaf_rn(h2[j], cw[j][2], cur[j] * cw[j][3]))));
                h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = cur[j];
                if (r + 1 < r_end) cur[j] = nxt[j];
                sq = __fmaf_rn(cv[j], cv[j], sq);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            const float inv = rsqrtf(sq + 1e-6f) * sc;
            const half2 p0 = __floats2half2_rn(cv[0] * inv, cv[1] * inv);
            const half2 p1 = __floats2half2_rn(cv[2] * inv, cv[3] * inv);
            const half2 p2 = __floats2half2_rn(cv[4] * inv, cv[5] * inv);
            const half2 p3 = __floats2half2_rn(cv[6] * inv, cv[7] * inv);
            const uint4 out4 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
            *reinterpret_cast<uint4*>(&Dst_s[r][gdn_swz_c8(r, c8)]) = out4;
            *reinterpret_cast<uint4*>(dst_g + (static_cast<size_t>(t_loc + r) * NK + hk) * DK + d8) = out4;
        }
        for (int r = imax(r_begin, rows); r < r_begin + 8; ++r) {
            *reinterpret_cast<uint4*>(&Dst_s[r][gdn_swz_c8(r, c8)]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    // 3. Fused 4-warp lower-triangular Q@K^T + K@K^T (shares K_s B-tile & ex2_approx_f32 across BOTH!)
    //   warp 0: rows  0..15, cols  0..15 (2 tiles, lower-tri)
    //   warp 1: rows 16..31, cols 16..31 (2 tiles, lower-tri)
    //   warp 2: rows 16..31, cols  0.. 7 (1 tile, strictly lower-tri) + zeros QKg_h[0..15][16..23]
    //   warp 3: rows 16..31, cols  8..15 (1 tile, strictly lower-tri) + zeros QKg_h[0..15][24..31]
    // Cuts CTA ex2_approx_f32 calls 2x (32 -> 16 on critical-path warp) and K_s B loads 1.5x!
    const size_t mat_base0 = (static_cast<size_t>(chunk) * NV + hv0) * C * C;
    const size_t mat_base1 = (static_cast<size_t>(chunk) * NV + hv1) * C * C;
    float qk_acc[2][4] = {};
    float kk_acc[2][4] = {};
    const int r_blk  = (warp == 0) ? 0 : 1;
    const int b_base = (warp == 1) ? 16 : 0;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    {
        const int r_ld    = r_blk * 16 + (lane & 15);
        const int c8_l    = lane >> 4;
        const int b_row16 = b_base + (((lane >> 4) << 3) | (lane & 7));
        const int b_c8    = (lane >> 3) & 1;
#pragma unroll
        for (int dd8 = 0; dd8 < 16; dd8 += 2) {
            uint32_t aq[4], ak[4], bk[4];
            ldmatrix4(aq, &Q_s[r_ld][gdn_swz_c8(r_ld, dd8 + c8_l)]);
            ldmatrix4(ak, &K_s[r_ld][gdn_swz_c8(r_ld, dd8 + c8_l)]);
            ldmatrix4(bk, &K_s[b_row16][gdn_swz_c8(b_row16, dd8 + b_c8)]);
            if (warp < 2) {
                const uint32_t b0m[2] = {bk[0], bk[1]};
                const uint32_t b1m[2] = {bk[2], bk[3]};
                mma_f16_m16n8k16(qk_acc[0], aq, b0m);
                mma_f16_m16n8k16(qk_acc[1], aq, b1m);
                mma_f16_m16n8k16(kk_acc[0], ak, b0m);
                mma_f16_m16n8k16(kk_acc[1], ak, b1m);
            } else {
                const uint32_t bm[2] = { (warp == 2) ? bk[0] : bk[2],
                                         (warp == 2) ? bk[1] : bk[3] };
                mma_f16_m16n8k16(qk_acc[0], aq, bm);
                mma_f16_m16n8k16(kk_acc[0], ak, bm);
            }
        }
    }
    __syncthreads();  // Q_s & K_s are now dead -> reuse K_s as QKg_h0/1 for coalesced uint4 STG!

    half (*QKg_h0)[C] = reinterpret_cast<half (*)[C]>(smem + 8192);
    half (*QKg_h1)[C] = reinterpret_cast<half (*)[C]>(smem + 10240);
    {
        const int i0 = r_blk * 16 + g;
        const int i1 = i0 + 8;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float gi0 = g_cum[p][i0], gi1 = g_cum[p][i1];
            const float bi0 = b_s[p][i0],   bi1 = b_s[p][i1];
            float (*A_s)[C]   = p ? A_s1   : A_s0;
            half  (*QKg_h)[C] = p ? QKg_h1 : QKg_h0;
            if (warp < 2) {
                const int col_base = warp * 16;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c0i = col_base + j * 8 + 2 * t;
                    const int c1i = c0i + 1;
                    const float2 gj = *reinterpret_cast<const float2*>(&g_cum[p][c0i]);
                    const bool ok00 = (i0 >= c0i && i0 < rows);
                    const bool ok01 = (i0 >= c1i && i0 < rows);
                    const bool ok10 = (i1 >= c0i && i1 < rows);
                    const bool ok11 = (i1 >= c1i && i1 < rows);
                    const float gd00 = ok00 ? ex2_approx_f32(gi0 - gj.x) : 0.0f;
                    const float gd01 = ok01 ? ex2_approx_f32(gi0 - gj.y) : 0.0f;
                    const float gd10 = ok10 ? ex2_approx_f32(gi1 - gj.x) : 0.0f;
                    const float gd11 = ok11 ? ex2_approx_f32(gi1 - gj.y) : 0.0f;
                    const half2 p0 = __floats2half2_rn(ok00 ? qk_acc[j][0] * gd00 : 0.0f,
                                                       ok01 ? qk_acc[j][1] * gd01 : 0.0f);
                    const half2 p1 = __floats2half2_rn(ok10 ? qk_acc[j][2] * gd10 : 0.0f,
                                                       ok11 ? qk_acc[j][3] * gd11 : 0.0f);
                    *reinterpret_cast<uint32_t*>(&QKg_h[i0][c0i]) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(&QKg_h[i1][c0i]) = *reinterpret_cast<const uint32_t*>(&p1);
                    const float a00 = (i0 > c0i && i0 < rows) ? (bi0 * gd00 * kk_acc[j][0]) : ((i0 == c0i) ? 1.0f : 0.0f);
                    const float a01 = (i0 > c1i && i0 < rows) ? (bi0 * gd01 * kk_acc[j][1]) : ((i0 == c1i) ? 1.0f : 0.0f);
                    const float a10 = (i1 > c0i && i1 < rows) ? (bi1 * gd10 * kk_acc[j][2]) : ((i1 == c0i) ? 1.0f : 0.0f);
                    const float a11 = (i1 > c1i && i1 < rows) ? (bi1 * gd11 * kk_acc[j][3]) : ((i1 == c1i) ? 1.0f : 0.0f);
                    *reinterpret_cast<float2*>(&A_s[i0][c0i]) = make_float2(a00, a01);
                    *reinterpret_cast<float2*>(&A_s[i1][c0i]) = make_float2(a10, a11);
                }
            } else {
                const int c0i = (warp - 2) * 8 + 2 * t;
                const float2 gj = *reinterpret_cast<const float2*>(&g_cum[p][c0i]);
                const bool ok0 = (i0 < rows);
                const bool ok1 = (i1 < rows);
                const float gd00 = ok0 ? ex2_approx_f32(gi0 - gj.x) : 0.0f;
                const float gd01 = ok0 ? ex2_approx_f32(gi0 - gj.y) : 0.0f;
                const float gd10 = ok1 ? ex2_approx_f32(gi1 - gj.x) : 0.0f;
                const float gd11 = ok1 ? ex2_approx_f32(gi1 - gj.y) : 0.0f;
                const half2 p0 = __floats2half2_rn(ok0 ? qk_acc[0][0] * gd00 : 0.0f,
                                                   ok0 ? qk_acc[0][1] * gd01 : 0.0f);
                const half2 p1 = __floats2half2_rn(ok1 ? qk_acc[0][2] * gd10 : 0.0f,
                                                   ok1 ? qk_acc[0][3] * gd11 : 0.0f);
                *reinterpret_cast<uint32_t*>(&QKg_h[i0][c0i]) = *reinterpret_cast<const uint32_t*>(&p0);
                *reinterpret_cast<uint32_t*>(&QKg_h[i1][c0i]) = *reinterpret_cast<const uint32_t*>(&p1);
                *reinterpret_cast<float2*>(&A_s[i0][c0i]) = make_float2(ok0 ? (bi0 * gd00 * kk_acc[0][0]) : 0.0f,
                                                                        ok0 ? (bi0 * gd01 * kk_acc[0][1]) : 0.0f);
                *reinterpret_cast<float2*>(&A_s[i1][c0i]) = make_float2(ok1 ? (bi1 * gd10 * kk_acc[0][2]) : 0.0f,
                                                                        ok1 ? (bi1 * gd11 * kk_acc[0][3]) : 0.0f);
                // Zero upper-right quadrant of QKg_h[0..15][16..31] (A_s[0..15][16..31] is never read!)
                const int cz = 16 + c0i;
                *reinterpret_cast<uint32_t*>(&QKg_h[g][cz])     = 0u;
                *reinterpret_cast<uint32_t*>(&QKg_h[g + 8][cz]) = 0u;
            }
        }
    }
    __syncthreads();
    {
        const int r   = tid >> 2;
        const int c8i = (tid & 3) * 8;
        *reinterpret_cast<uint4*>(qkg_out + mat_base0 + r * C + c8i) = *reinterpret_cast<const uint4*>(&QKg_h0[r][c8i]);
        *reinterpret_cast<uint4*>(qkg_out + mat_base1 + r * C + c8i) = *reinterpret_cast<const uint4*>(&QKg_h1[r][c8i]);
    }
    // 4. Register-cached 16x16 unit lower-triangular inverse (0 SMEM reads in O(N^3) loop!)
    //    + 4-warp parallel 32x32 merge (0 idle warps, 2x fewer MMAs/warp!)
    half (*Ah0)[C] = reinterpret_cast<half (*)[C]>(smem);
    half (*Ah1)[C] = reinterpret_cast<half (*)[C]>(smem + 2048);
    half (*Th0)[C] = reinterpret_cast<half (*)[C]>(smem + 4096);
    half (*Th1)[C] = reinterpret_cast<half (*)[C]>(smem + 6144);
    {
        float (*A_my)[C] = (warp < 2) ? A_s0 : A_s1;
        half (*Ah_my)[C] = (warp < 2) ? Ah0  : Ah1;
        const int b0     = (warp & 1) * 16;
        // Full-warp (0xFFFFFFFFu) register-cached 16x16 unit lower-triangular inverse:
        //   0 SMEM reads in O(N^3) loop, 0 WARPSYNC, 0 ENDCOLLECTIVE, 0 inner FSEL!
        {
            const int c16 = lane & 15;
            float L_col[16], inv_c[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                L_col[r] = A_my[b0 + r][b0 + c16];
                inv_c[r] = (r == c16) ? 1.0f : 0.0f;
            }
#pragma unroll
            for (int i = 1; i < 16; ++i) {
                float sum = 0.0f;
#pragma unroll
                for (int km = 0; km < i; ++km) {
                    const float l_ik = __shfl_sync(0xFFFFFFFFu, L_col[i], km);
                    sum = __fmaf_rn(-l_ik, inv_c[km], sum);
                }
                if (c16 < i) inv_c[i] = sum;
            }
            if (lane < 16) {
#pragma unroll
                for (int r = 0; r < 16; ++r) Ah_my[b0 + r][b0 + lane] = __float2half_rn(inv_c[r]);
            } else if ((warp & 1) == 0) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    Ah_my[16 + r][c16] = __float2half_rn(A_my[16 + r][c16]);
                    Ah_my[r][16 + c16] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // 4-warp parallel 32x32 merge: warps 0&2 split hv0 (cols 0..7 & 8..15), warps 1&3 split hv1!
        {
            const int head_p = warp & 1;
            const int col_hi = (warp >> 1) * 8;   // 0 or 8
            half (*Ah)[C] = head_p ? Ah1 : Ah0;
            half (*Th)[C] = head_p ? Th1 : Th0;
            const int r_ld = lane & 15;
            const int c_ld = (lane >> 4) * 8;
            {
                float cv[4] = {0, 0, 0, 0};
                uint32_t af[4], bf[4];
                ldmatrix4(af, &Ah[16 + r_ld][16 + c_ld]);
                ldmatrix4_trans(bf, &Ah[16 + r_ld][c_ld]);
                const uint32_t bm[2] = { col_hi ? bf[2] : bf[0], col_hi ? bf[3] : bf[1] };
                mma_f16_m16n8k16(cv, af, bm);
                const half2 p0 = __floats2half2_rn(cv[0], cv[1]);
                const half2 p1 = __floats2half2_rn(cv[2], cv[3]);
                *reinterpret_cast<uint32_t*>(&Th[16 + g][col_hi + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p0);
                *reinterpret_cast<uint32_t*>(&Th[16 + g + 8][col_hi + 2 * t]) = *reinterpret_cast<const uint32_t*>(&p1);
            }
            __syncthreads();
            {
                float cv[4] = {0, 0, 0, 0};
                uint32_t af[4], bf[4];
                ldmatrix4(af, &Th[16 + r_ld][c_ld]);
                ldmatrix4_trans(bf, &Ah[r_ld][c_ld]);
                const uint32_t bm[2] = { col_hi ? bf[2] : bf[0], col_hi ? bf[3] : bf[1] };
                mma_f16_m16n8k16(cv, af, bm);
                const half2 p0 = __floats2half2_rn(-cv[0], -cv[1]);
                const half2 p1 = __floats2half2_rn(-cv[2], -cv[3]);
                *reinterpret_cast<uint32_t*>(&Ah[16 + g][col_hi + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p0);
                *reinterpret_cast<uint32_t*>(&Ah[16 + g + 8][col_hi + 2 * t]) = *reinterpret_cast<const uint32_t*>(&p1);
            }
        }
        __syncthreads();
        const int r   = tid >> 2;
        const int c8i = (tid & 3) * 8;
        *reinterpret_cast<uint4*>(a_mat_out + mat_base0 + r * C + c8i) = *reinterpret_cast<const uint4*>(&Ah0[r][c8i]);
        *reinterpret_cast<uint4*>(a_mat_out + mat_base1 + r * C + c8i) = *reinterpret_cast<const uint4*>(&Ah1[r][c8i]);
    }
}

// Stage 2: 128-thread (4-warp = 2 DV-halves x 2 DK-halves, grid(4,32)=128 CTAs,
//          3 CTAs/SM = 12 active warps/SM, 2x warp occupancy!) Full-DK WY Scan
//   - Splits DK=128 across 2 warps (wk=0,1): halves S_reg (64->32f) & Sa (32->16u32),
//     doubles cp.async, V_Conv1D, Phase 1/2/3/4 MMA throughput, and eliminates
//     register pressure while staying <= 33,792 B SMEM (3 CTAs/SM on GB10!).
//   - Non-overlapping half-exchange in bank-conflict-free P1_red[32][36] (4,608 B)
//     synchronized with lightweight 64-thread named barriers (bar.sync 1/2, 64).
//   - Y_out_s[32][32] aliases ONLY dead A_s (smem+16384, leaving QKg_s untouched!).
template <int SSM_FMT>
__global__ void __launch_bounds__(128, 3)
k_gdn_wy_k2_c32(const __nv_bfloat16* __restrict__ qkv,
                const __nv_bfloat16* __restrict__ conv_w,
                const __nv_bfloat16* __restrict__ conv_state,
                const half* __restrict__ q_in,
                const half* __restrict__ k_in,
                const half* __restrict__ a_mat_in,
                const half* __restrict__ qkg_in,
                const float* __restrict__ lg_in,
                const float* __restrict__ beta_in,
                void* __restrict__ ssm_state,
                __nv_bfloat16* __restrict__ y_slab,
                int t_off, int T_slab) {
    pdl_launch();
    constexpr int C = 32, NK = Q4_GDN_NK, NV = Q4_GDN_NV, DK = Q4_GDN_DK, DV = Q4_GDN_DV;
    constexpr int CH = 2 * NK * DK + NV * DV;
    constexpr int DV_STRIDE  = 40;   // 32 + 8 pad -> 80 B = 20 banks -> cuts ldmatrix4_trans bank conflicts!
    constexpr int RED_STRIDE = 36;   // 32 + 4 pad -> 144 B = +4 banks/row -> 0 bank conflicts on float2!
    constexpr float LOG2E = 1.4426950408889634f;

    const int sp      = static_cast<int>(blockIdx.x);   // 0..3 -> dv0 = 0, 32, 64, 96
    const int hv      = static_cast<int>(blockIdx.y);   // 0..31
    const int hk      = hv >> 1;
    const int dv0     = sp * 32;
    const int nchunks = (T_slab + C - 1) / C;

    const int tid  = static_cast<int>(threadIdx.x);     // 0..127
    const int warp = tid >> 5;                          // 0..3
    const int wd   = warp >> 1;                         // 0 -> dv 0..15, 1 -> dv 16..31
    const int wk   = warp & 1;                          // 0 -> dk 0..63, 1 -> dk 64..127
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint64_t pol = l2_evict_first_pol();

    // Dynamic SMEM (27,648 B) + Static SMEM (3,200 B) = 30,848 B -> GUARANTEED 3 CTAs/SM = 12 warps/SM!
    // P1_red (4,608 B, live ONLY in Phase 1a/1b) aliases dead U_s (2,560 B, live ONLY in Phase 2/3)!
    extern __shared__ __align__(128) uint8_t smem[];
    half          (*K_s)[DK]            = reinterpret_cast<half          (*)[DK]>(smem + 0);
    half          (*Q_s)[DK]            = reinterpret_cast<half          (*)[DK]>(smem + 8192);
    half          (*A_s)[C]             = reinterpret_cast<half          (*)[C]>(smem + 16384);
    half          (*QKg_s)[C]           = reinterpret_cast<half          (*)[C]>(smem + 18432);
    half          (*W_s)[DV_STRIDE]     = reinterpret_cast<half          (*)[DV_STRIDE]>(smem + 20480);
    half          (*U_s)[DV_STRIDE]     = reinterpret_cast<half          (*)[DV_STRIDE]>(smem + 23040);
    float         (*P1_red)[RED_STRIDE] = reinterpret_cast<float         (*)[RED_STRIDE]>(smem + 23040);
    __nv_bfloat16 (*Y_out_s)[C]         = reinterpret_cast<__nv_bfloat16 (*)[C]>(smem + 16384);  // aliases ONLY dead A_s (2048 B)!

    __shared__ float ge_s[C], sc_s[C], b_s[C], cw_v[32][4];
    __shared__ __align__(16) __nv_bfloat16 V_raw[C + 3][32];

    const int v_base = 2 * NK * DK + hv * DV + dv0;
    if (tid < 32) {
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v[tid]);
    }

    pdl_wait();

    if (tid < 3 * 32) {
        const int tap = tid >> 5, d = tid & 31;
        const int pos = t_off + tap - 3;
        const uint16_t raw = (pos < 0)
            ? ld_u16_pdl(conv_state + static_cast<size_t>(pos + 3) * CH + v_base + d)
            : ld_u16_pdl(qkv + static_cast<size_t>(pos) * CH + v_base + d);
        V_raw[tap][d] = *reinterpret_cast<const __nv_bfloat16*>(&raw);
    }

    // Load half-DK S_reg[8][4] coherently after pdl_wait() (chain across slabs!)
    float S_reg[8][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    const int s_d0 = dv0 + wd * 16 + g;
    const int s_d1 = s_d0 + 8;
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
        const int c0 = wk * 64 + k8 * 8 + 2 * t;
        const float2 p0 = ld_ssm2_pdl<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(s_d0) * DK + c0);
        const float2 p1 = ld_ssm2_pdl<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(s_d1) * DK + c0);
        S_reg[k8][0] = p0.x; S_reg[k8][1] = p0.y;
        S_reg[k8][2] = p1.x; S_reg[k8][3] = p1.y;
    }
    __syncthreads();

    // Vectorized 2-col V_Conv1D mapping: 16 col-pairs x 8 row-blocks (4 rows/thread -> 2x faster!)
    const int vc_c2 = (tid & 15) * 2;
    const int vc_r0 = (tid >> 4) * 4;
    const float w0x = cw_v[vc_c2][0],     w1x = cw_v[vc_c2][1],     w2x = cw_v[vc_c2][2],     w3x = cw_v[vc_c2][3];
    const float w0y = cw_v[vc_c2 + 1][0], w1y = cw_v[vc_c2 + 1][1], w2y = cw_v[vc_c2 + 1][2], w3y = cw_v[vc_c2 + 1][3];

    auto issue_qv = [&](int ch_idx, int rows_c) {
        const int t_loc = ch_idx * C;
        const int t_glb = t_off + t_loc;
#pragma unroll
        for (int i = tid; i < C * 16; i += 128) {
            const int r = i >> 4, c8 = i & 15;
            cp16z(&Q_s[r][gdn_swz_c8(r, c8)],
                  q_in + (static_cast<size_t>(t_loc + imin(r, rows_c - 1)) * NK + hk) * DK + c8 * 8,
                  r < rows_c);
        }
        {
            const int r = tid >> 2, c8 = (tid & 3) * 8;
            cp16z_evict(&V_raw[3 + r][c8],
                        qkv + static_cast<size_t>(t_glb + imin(r, rows_c - 1)) * CH + v_base + c8,
                        r < rows_c, pol);
        }
        cp_commit();
    };

    if (nchunks > 0) issue_qv(0, imin(C, T_slab));
    const int r_ld    = lane & 15;
    const int c8_l    = lane >> 4;
    const int c_ld    = c8_l * 8;
    const int b_row16 = ((lane >> 4) << 3) | (lane & 7);
    const int b_c8    = (lane >> 3) & 1;
    const int b_c_ld  = b_c8 * 8;
    const int d0      = wd * 16 + g;
    const int d1      = d0 + 8;

    for (int ch = 0; ch < nchunks; ++ch) {
        const int t_loc = ch * C;
        const int rows  = imin(C, T_slab - t_loc);
        const size_t mat_base = (static_cast<size_t>(ch) * NV + hv) * C * C;

#pragma unroll
        for (int i = tid; i < C * 16; i += 128) {
            const int r = i >> 4, c8 = i & 15;
            cp16z(&K_s[r][gdn_swz_c8(r, c8)],
                  k_in + (static_cast<size_t>(t_loc + imin(r, rows - 1)) * NK + hk) * DK + c8 * 8,
                  r < rows);
        }
        cp_commit();

        {
            const int r = tid >> 2, c8 = (tid & 3) * 8;
            cp16(&A_s[r][c8],   a_mat_in + mat_base + r * C + c8);
            cp16(&QKg_s[r][c8], qkg_in   + mat_base + r * C + c8);
        }
        cp_commit();

        const float g_end = ld_f32_pdl(lg_in + (t_loc + rows - 1) * NV + hv);
        if (tid < C) {
            const float lg_v = (tid < rows) ? ld_f32_pdl(lg_in + (t_loc + tid) * NV + hv) : 0.0f;
            ge_s[tid] = (tid < rows) ? ex2_approx_f32(lg_v * LOG2E) : 0.0f;
            sc_s[tid] = (tid < rows) ? ex2_approx_f32((g_end - lg_v) * LOG2E) : 0.0f;
            b_s[tid]  = (tid < rows) ? ld_f32_pdl(beta_in + (t_loc + tid) * NV + hv) : 0.0f;
        }

        // Pack S_reg BEFORE cp_wait<2>() (only 4 k16 tiles/warp -> 2x faster!)
        uint32_t Sa[4][4];
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            Sa[k16][0] = gdn_pack_f16x2(S_reg[2 * k16][0],     S_reg[2 * k16][1]);
            Sa[k16][1] = gdn_pack_f16x2(S_reg[2 * k16][2],     S_reg[2 * k16][3]);
            Sa[k16][2] = gdn_pack_f16x2(S_reg[2 * k16 + 1][0], S_reg[2 * k16 + 1][1]);
            Sa[k16][3] = gdn_pack_f16x2(S_reg[2 * k16 + 1][2], S_reg[2 * k16 + 1][3]);
        }

        cp_wait<2>();
        __syncthreads();

        // Vectorized 2-col (bfloat162 -> half2) V Conv1D + SiLU (4 rows/thread!)
        {
            float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&V_raw[vc_r0 + 0][vc_c2]));
            float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&V_raw[vc_r0 + 1][vc_c2]));
            float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&V_raw[vc_r0 + 2][vc_c2]));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&V_raw[vc_r0 + k + 3][vc_c2]));
                const float sx = fast_silu_f32(__fmaf_rn(v0.x, w0x, __fmaf_rn(v1.x, w1x, __fmaf_rn(v2.x, w2x, v3.x * w3x))));
                const float sy = fast_silu_f32(__fmaf_rn(v0.y, w0y, __fmaf_rn(v1.y, w1y, __fmaf_rn(v2.y, w2y, v3.y * w3y))));
                const half2 h2 = __floats2half2_rn(sx, sy);
                *reinterpret_cast<uint32_t*>(&W_s[vc_r0 + k][vc_c2]) = *reinterpret_cast<const uint32_t*>(&h2);
                v0 = v1; v1 = v2; v2 = v3;
            }
        }
        __nv_bfloat16 tail0 = __float2bfloat16_rn(0.0f);
        if (ch + 1 < nchunks && tid < 96) {
            tail0 = V_raw[C + (tid >> 5)][tid & 31];
        }

        // Phase 1a: Split-DK S_reg @ Q_s^T (ldmatrix4-pipelined!) + non-overlapping half-exchange
        float qs_t[4][4] = {};
        {
            uint32_t qb_cur[4], qb_nxt[4];
            ldmatrix4(qb_cur, &Q_s[b_row16][gdn_swz_c8(b_row16, wk * 8 + b_c8)]);
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int kc8 = wk * 8 + k16 * 2 + b_c8;
                const int rr1 = 16 + b_row16;
                ldmatrix4(qb_nxt, &Q_s[rr1][gdn_swz_c8(rr1, kc8)]);
                {
                    const uint32_t q0m[2] = {qb_cur[0], qb_cur[1]};
                    const uint32_t q1m[2] = {qb_cur[2], qb_cur[3]};
                    mma_f16_m16n8k16(qs_t[0], Sa[k16], q0m);
                    mma_f16_m16n8k16(qs_t[1], Sa[k16], q1m);
                }
                if (k16 + 1 < 4) {
                    ldmatrix4(qb_cur, &Q_s[b_row16][gdn_swz_c8(b_row16, kc8 + 2)]);
                }
                {
                    const uint32_t q0m[2] = {qb_nxt[0], qb_nxt[1]};
                    const uint32_t q1m[2] = {qb_nxt[2], qb_nxt[3]};
                    mma_f16_m16n8k16(qs_t[2], Sa[k16], q0m);
                    mma_f16_m16n8k16(qs_t[3], Sa[k16], q1m);
                }
            }
        }
        // Write the OTHER half (wk==0 -> rows 16..31; wk==1 -> rows 0..15) into P1_red (compile-time indices -> 0 stack!)
        if (wk == 0) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r0 = (2 + j) * 8 + 2 * t;
                *reinterpret_cast<float2*>(&P1_red[d0][r0]) = make_float2(qs_t[2 + j][0], qs_t[2 + j][1]);
                *reinterpret_cast<float2*>(&P1_red[d1][r0]) = make_float2(qs_t[2 + j][2], qs_t[2 + j][3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r0 = j * 8 + 2 * t;
                *reinterpret_cast<float2*>(&P1_red[d0][r0]) = make_float2(qs_t[j][0], qs_t[j][1]);
                *reinterpret_cast<float2*>(&P1_red[d1][r0]) = make_float2(qs_t[j][2], qs_t[j][3]);
            }
        }

        cp_wait<1>();
        __syncthreads();

        // Complete Phase 1a reduction: each warp owns 16 rows (wk==0 -> 0..15, wk==1 -> 16..31)!
        float qs_my[2][4];
        if (wk == 0) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r0 = j * 8 + 2 * t;
                const float2 p0 = *reinterpret_cast<const float2*>(&P1_red[d0][r0]);
                const float2 p1 = *reinterpret_cast<const float2*>(&P1_red[d1][r0]);
                const float2 ge = *reinterpret_cast<const float2*>(&ge_s[r0]);
                qs_my[j][0] = (qs_t[j][0] + p0.x) * ge.x;
                qs_my[j][1] = (qs_t[j][1] + p0.y) * ge.y;
                qs_my[j][2] = (qs_t[j][2] + p1.x) * ge.x;
                qs_my[j][3] = (qs_t[j][3] + p1.y) * ge.y;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r0 = (2 + j) * 8 + 2 * t;
                const float2 p0 = *reinterpret_cast<const float2*>(&P1_red[d0][r0]);
                const float2 p1 = *reinterpret_cast<const float2*>(&P1_red[d1][r0]);
                const float2 ge = *reinterpret_cast<const float2*>(&ge_s[r0]);
                qs_my[j][0] = (qs_t[2 + j][0] + p0.x) * ge.x;
                qs_my[j][1] = (qs_t[2 + j][1] + p0.y) * ge.y;
                qs_my[j][2] = (qs_t[2 + j][2] + p1.x) * ge.x;
                qs_my[j][3] = (qs_t[2 + j][3] + p1.y) * ge.y;
            }
        }

        if (ch + 1 < nchunks) {
            if (tid < 96) V_raw[tid >> 5][tid & 31] = tail0;
            issue_qv(ch + 1, imin(C, T_slab - (ch + 1) * C));
        }

        // Phase 1b: Split-DK S_reg @ K_s^T (ldmatrix4-pipelined + zero-WAR same-slice P1_red exchange -> -1 barrier!)
        {
            float ks_t[4][4] = {};
            uint32_t kb_cur[4], kb_nxt[4];
            ldmatrix4(kb_cur, &K_s[b_row16][gdn_swz_c8(b_row16, wk * 8 + b_c8)]);
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int kc8 = wk * 8 + k16 * 2 + b_c8;
                const int rr1 = 16 + b_row16;
                ldmatrix4(kb_nxt, &K_s[rr1][gdn_swz_c8(rr1, kc8)]);
                {
                    const uint32_t k0m[2] = {kb_cur[0], kb_cur[1]};
                    const uint32_t k1m[2] = {kb_cur[2], kb_cur[3]};
                    mma_f16_m16n8k16(ks_t[0], Sa[k16], k0m);
                    mma_f16_m16n8k16(ks_t[1], Sa[k16], k1m);
                }
                if (k16 + 1 < 4) {
                    ldmatrix4(kb_cur, &K_s[b_row16][gdn_swz_c8(b_row16, kc8 + 2)]);
                }
                {
                    const uint32_t k0m[2] = {kb_nxt[0], kb_nxt[1]};
                    const uint32_t k1m[2] = {kb_nxt[2], kb_nxt[3]};
                    mma_f16_m16n8k16(ks_t[2], Sa[k16], k0m);
                    mma_f16_m16n8k16(ks_t[3], Sa[k16], k1m);
                }
            }
            // Each wk overwrites ONLY the P1_red half ITSELF just finished reading in Phase 1a -> 0 WAR hazard!
            if (wk == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r0 = j * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&P1_red[d0][r0]) = make_float2(ks_t[j][0], ks_t[j][1]);
                    *reinterpret_cast<float2*>(&P1_red[d1][r0]) = make_float2(ks_t[j][2], ks_t[j][3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r0 = (2 + j) * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&P1_red[d0][r0]) = make_float2(ks_t[2 + j][0], ks_t[2 + j][1]);
                    *reinterpret_cast<float2*>(&P1_red[d1][r0]) = make_float2(ks_t[2 + j][2], ks_t[2 + j][3]);
                }
            }
            if (wd == 0) asm volatile("bar.sync 1, 64;" ::: "memory");
            else         asm volatile("bar.sync 2, 64;" ::: "memory");

            if (wk == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r0 = (2 + j) * 8 + 2 * t;
                    const int r1 = r0 + 1;
                    const float2 p0 = *reinterpret_cast<const float2*>(&P1_red[d0][r0]);
                    const float2 p1 = *reinterpret_cast<const float2*>(&P1_red[d1][r0]);
                    const float2 ge = *reinterpret_cast<const float2*>(&ge_s[r0]);
                    const float2 bv = *reinterpret_cast<const float2*>(&b_s[r0]);
                    W_s[r0][d0] = __float2half_rn(bv.x * __fmaf_rn(-(ks_t[2 + j][0] + p0.x), ge.x, __half2float(W_s[r0][d0])));
                    W_s[r1][d0] = __float2half_rn(bv.y * __fmaf_rn(-(ks_t[2 + j][1] + p0.y), ge.y, __half2float(W_s[r1][d0])));
                    W_s[r0][d1] = __float2half_rn(bv.x * __fmaf_rn(-(ks_t[2 + j][2] + p1.x), ge.x, __half2float(W_s[r0][d1])));
                    W_s[r1][d1] = __float2half_rn(bv.y * __fmaf_rn(-(ks_t[2 + j][3] + p1.y), ge.y, __half2float(W_s[r1][d1])));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r0 = j * 8 + 2 * t;
                    const int r1 = r0 + 1;
                    const float2 p0 = *reinterpret_cast<const float2*>(&P1_red[d0][r0]);
                    const float2 p1 = *reinterpret_cast<const float2*>(&P1_red[d1][r0]);
                    const float2 ge = *reinterpret_cast<const float2*>(&ge_s[r0]);
                    const float2 bv = *reinterpret_cast<const float2*>(&b_s[r0]);
                    W_s[r0][d0] = __float2half_rn(bv.x * __fmaf_rn(-(ks_t[j][0] + p0.x), ge.x, __half2float(W_s[r0][d0])));
                    W_s[r1][d0] = __float2half_rn(bv.y * __fmaf_rn(-(ks_t[j][1] + p0.y), ge.y, __half2float(W_s[r1][d0])));
                    W_s[r0][d1] = __float2half_rn(bv.x * __fmaf_rn(-(ks_t[j][2] + p1.x), ge.x, __half2float(W_s[r0][d1])));
                    W_s[r1][d1] = __float2half_rn(bv.y * __fmaf_rn(-(ks_t[j][3] + p1.y), ge.y, __half2float(W_s[r1][d1])));
                }
            }
        }

        if (ch + 1 < nchunks) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();

        // Phase 2: U_s = A_s @ W_s (lower-triangular zero-skip on wk==0: A_s[0..15][16..31] == 0!)
        {
            const int d_base = wd * 16;
            const int r_base = wk * 16;
            const int kk_lim = wk ? C : 16;
            float u_acc[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < kk_lim; kk += 16) {
                uint32_t af[4], bf[4];
                ldmatrix4(af, &A_s[r_base + r_ld][kk + c_ld]);
                ldmatrix4_trans(bf, &W_s[kk + r_ld][d_base + c_ld]);
                const uint32_t b0m[2] = {bf[0], bf[1]};
                const uint32_t b1m[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(u_acc[0], af, b0m);
                mma_f16_m16n8k16(u_acc[1], af, b1m);
            }
            const half2 p00 = __floats2half2_rn(u_acc[0][0], u_acc[0][1]);
            const half2 p01 = __floats2half2_rn(u_acc[1][0], u_acc[1][1]);
            const half2 p10 = __floats2half2_rn(u_acc[0][2], u_acc[0][3]);
            const half2 p11 = __floats2half2_rn(u_acc[1][2], u_acc[1][3]);
            *reinterpret_cast<uint32_t*>(&U_s[r_base + g][d_base + 2 * t])         = *reinterpret_cast<const uint32_t*>(&p00);
            *reinterpret_cast<uint32_t*>(&U_s[r_base + g][d_base + 8 + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p01);
            *reinterpret_cast<uint32_t*>(&U_s[r_base + g + 8][d_base + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p10);
            *reinterpret_cast<uint32_t*>(&U_s[r_base + g + 8][d_base + 8 + 2 * t]) = *reinterpret_cast<const uint32_t*>(&p11);
        }
        __syncthreads();  // A_s is now 100% dead; QKg_s stays untouched!

        // Phase 3: U_s^T @ QKg_s^T (lower-triangular zero-skip on wk==0: QKg_s[0..15][16..31] == 0!) + Y_out_s + W_s scale
        {
            const int d_base = wd * 16;
            const int r16 = wk;
            const int kk_lim = wk ? C : 16;
#pragma unroll
            for (int kk = 0; kk < kk_lim; kk += 16) {
                uint32_t af[4], bf[4];
                ldmatrix4_trans(af, &U_s[kk + (lane & 7) + ((lane >> 4) & 1) * 8][d_base + ((lane >> 3) & 1) * 8]);
                ldmatrix4(bf, &QKg_s[r16 * 16 + b_row16][kk + b_c_ld]);
                const uint32_t b0m[2] = {bf[0], bf[1]};
                const uint32_t b1m[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(qs_my[0], af, b0m);
                mma_f16_m16n8k16(qs_my[1], af, b1m);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r0 = (r16 * 2 + j) * 8 + 2 * t;
                const int r1 = r0 + 1;
                Y_out_s[r0][gdn_swz_32(r0, d0)] = __float2bfloat16_rn(qs_my[j][0]);
                Y_out_s[r1][gdn_swz_32(r1, d0)] = __float2bfloat16_rn(qs_my[j][1]);
                Y_out_s[r0][gdn_swz_32(r0, d1)] = __float2bfloat16_rn(qs_my[j][2]);
                Y_out_s[r1][gdn_swz_32(r1, d1)] = __float2bfloat16_rn(qs_my[j][3]);
            }
        }
        {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = vc_r0 + k;
                const half2 u2 = *reinterpret_cast<const half2*>(&U_s[r][vc_c2]);
                *reinterpret_cast<half2*>(&W_s[r][vc_c2]) = __hmul2(u2, __float2half2_rn(sc_s[r]));
            }
        }
        __syncthreads();

        {
            const int yr = tid >> 2, c8 = (tid & 3) * 8;
            if (yr < rows) {
                *reinterpret_cast<uint4*>(y_slab + static_cast<size_t>(t_loc + yr) * (NV * DV) + hv * DV + dv0 + c8) =
                    *reinterpret_cast<const uint4*>(&Y_out_s[yr][gdn_swz_32(yr, c8)]);
            }
        }

        // Phase 4: State update S_reg = exp(g_end)*S_reg + W_s^T @ K_s (ldmatrix4-pipelined, 0 comm!)
        {
            const float dec_end = ex2_approx_f32(g_end * LOG2E);
#pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
                S_reg[k8][0] *= dec_end; S_reg[k8][1] *= dec_end;
                S_reg[k8][2] *= dec_end; S_reg[k8][3] *= dec_end;
            }
#pragma unroll
            for (int c0 = 0; c0 < C; c0 += 16) {
                uint32_t af[4], bf_cur[4], bf_nxt[4];
                const int ar = c0 + (lane & 7) + ((lane >> 4) & 1) * 8;
                const int ac = wd * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix4_trans(af, &W_s[ar][ac]);
                const int rk = c0 + r_ld;
                ldmatrix4_trans(bf_cur, &K_s[rk][gdn_swz_c8(rk, (wk * 4) * 2 + c8_l)]);
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    if (k16 + 1 < 4) {
                        ldmatrix4_trans(bf_nxt, &K_s[rk][gdn_swz_c8(rk, (wk * 4 + k16 + 1) * 2 + c8_l)]);
                    }
                    const uint32_t b0m[2] = {bf_cur[0], bf_cur[1]};
                    const uint32_t b1m[2] = {bf_cur[2], bf_cur[3]};
                    mma_f16_m16n8k16(S_reg[k16 * 2 + 0], af, b0m);
                    mma_f16_m16n8k16(S_reg[k16 * 2 + 1], af, b1m);
                    if (k16 + 1 < 4) {
                        bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                        bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                    }
                }
            }
        }
        if (ch + 1 < nchunks) __syncthreads();
    }

    // Store final half-DK S_reg out to ssm_state (FP32, FP16, or BF16)
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
        const int c0 = wk * 64 + k8 * 8 + 2 * t;
        st_ssm2<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(s_d0) * DK + c0, S_reg[k8][0], S_reg[k8][1]);
        st_ssm2<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(s_d1) * DK + c0, S_reg[k8][2], S_reg[k8][3]);
    }
}

// Vectorized 16B BF16 WY Prefill Epilogue (16 threads/head x 8 elems, L2::evict_first on z, st.cs on y, 0 CALLs)
template <bool SIGMOID_GATE>
__global__ void __launch_bounds__(256)
k_gdn_wy_epilogue_bf16(const __nv_bfloat16* __restrict__ z,
                       const __nv_bfloat16* __restrict__ norm_w,
                       __nv_bfloat16* __restrict__ y,
                       int T_slab, float eps) {
    pdl_launch();
    const int tid   = static_cast<int>(threadIdx.x);
    const int h_idx = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    const int lane16 = tid & 15;
    if (h_idx >= T_slab * Q4_GDN_NV) return;

    const uint64_t pol = l2_evict_first_pol();
    float nw[8];
    {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(norm_w + lane16 * 8));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        nw[0] = f0.x; nw[1] = f0.y; nw[2] = f1.x; nw[3] = f1.y;
        nw[4] = f2.x; nw[5] = f2.y; nw[6] = f3.x; nw[7] = f3.y;
    }

    pdl_wait();
    const size_t off = static_cast<size_t>(h_idx) * 128 + lane16 * 8;
    float yv[8], zv[8];
    ld8_bf16_pdl(y, off, yv);
    ld8_bf16_pdl_evict(z, off, pol, zv);

    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = __fmaf_rn(yv[j], yv[j], ss);
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g_val = SIGMOID_GATE ? fast_sigmoid_f32(zv[j]) : fast_silu_f32(zv[j]);
        yv[j] = (yv[j] * inv * nw[j]) * g_val;
    }
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(yv[0], yv[1]);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(yv[2], yv[3]);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(yv[4], yv[5]);
    const __nv_bfloat162 p3 = __floats2bfloat162_rn(yv[6], yv[7]);
    st_cs_u4(y + off, make_uint4(
        *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
        *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3)));
}

// Race-free Conv1D state writeback for WY prefill (handles ANY T >= 1, including T < 3).
// Runs after all slabs finish reading conv_state; each thread owns 1 channel of 8192.
__global__ void __launch_bounds__(256)
k_gdn_wy_conv_shift(const __nv_bfloat16* __restrict__ qkv,
                    __nv_bfloat16* __restrict__ conv_state,
                    int T) {
    pdl_launch();
    constexpr int CH = 2 * Q4_GDN_NK * Q4_GDN_DK + Q4_GDN_NV * Q4_GDN_DV;  // 8192
    const int ch = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    pdl_wait();
    if (ch < CH) {
        const uint16_t old0 = ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + ch);
        const uint16_t old1 = ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + ch);
        const uint16_t old2 = ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + ch);
        auto pick = [&](int pos) -> uint16_t {
            if (pos >= 0) return ld_u16_pdl(qkv + static_cast<size_t>(pos) * CH + ch);
            const int idx = pos + 3;
            return (idx == 0) ? old0 : ((idx == 1) ? old1 : old2);
        };
        const uint16_t n0 = pick(T - 3);
        const uint16_t n1 = pick(T - 2);
        const uint16_t n2 = pick(T - 1);
        *reinterpret_cast<uint16_t*>(conv_state + static_cast<size_t>(0) * CH + ch) = n0;
        *reinterpret_cast<uint16_t*>(conv_state + static_cast<size_t>(1) * CH + ch) = n1;
        *reinterpret_cast<uint16_t*>(conv_state + static_cast<size_t>(2) * CH + ch) = n2;
    }
}

// Fused GDN Prefill Epilogue: RMSNorm(y) * gate(z) + suh_o * H_128 -> MXFP8
// L2::evict_first on streaming z & dead y_slab, st.cs on mx_fp8, 0 CALLs!
template <bool SIGMOID_GATE>
__global__ void __launch_bounds__(256)
k_gdn_wy_epilogue_mxfp8(const __nv_bfloat16* __restrict__ y_slab,
                        const __nv_bfloat16* __restrict__ z_slab,
                        const __nv_bfloat16* __restrict__ norm_w,
                        const half* __restrict__ suh_o,
                        uint8_t* __restrict__ mx_fp8,
                        uint8_t* __restrict__ mx_sc,
                        int T_slab, float eps) {
    pdl_launch();
    const int head_idx = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total = T_slab * Q4_GDN_NV;
    if (head_idx >= total) return;

    const int row = head_idx / Q4_GDN_NV;
    const int hv  = head_idx % Q4_GDN_NV;
    const size_t off = static_cast<size_t>(head_idx) * 128 + 4 * lane;
    const uint64_t pol = l2_evict_first_pol();

    float yv[4], zv[4], nw[4], su[4];
    load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);
    load4_typed(suh_o, Q4_DTYPE_F16, static_cast<size_t>(hv) * 128 + 4 * lane, su);
    pdl_wait();
    load4_bf16_pdl_evict(z_slab, off, pol, zv);
    load4_bf16_pdl_evict(y_slab, off, pol, yv);

    float ss = __fmaf_rn(yv[0], yv[0], __fmaf_rn(yv[1], yv[1], __fmaf_rn(yv[2], yv[2], yv[3] * yv[3])));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g_val = SIGMOID_GATE ? fast_sigmoid_f32(zv[j]) : fast_silu_f32(zv[j]);
        yv[j] = (yv[j] * inv_rms * nw[j]) * g_val * su[j];
    }
    fwht128(yv, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) yv[j] *= HAD_SCALE;

    float amax = fmaxf(fmaxf(fabsf(yv[0]), fabsf(yv[1])), fmaxf(fabsf(yv[2]), fabsf(yv[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv_q = 0.0f;
    const uint8_t sc = ue8m0_from_amax(amax, inv_q);
    gdn_st_cs_u32(mx_fp8 + off, pack4_e4m3(yv[0], yv[1], yv[2], yv[3], inv_q));
    if ((lane & 7) == 0) {
        mx_sc[static_cast<size_t>(row) * (Q4_GDN_NV * 4) + hv * 4 + (lane >> 3)] = sc;
    }
}

template <int SSM_FMT>
static int32_t dispatch_gdn_decode_pass1(const Q4GdnDecodeDesc* d, Q4Stream stream, bool& fused_done) {
    fused_done = false;
    if (d->m == 1 && !(d->flags & Q4_FLAG_REPLAY_SSM)) {
        fused_done = true;
        const dim3 grid1((SSM_FMT == GDN_SSM_F32) ? 6u : 8u, Q4_GDN_NV, 1);
        const bool use_sigmoid = (d->flags & Q4_FLAG_GDN_SIGMOID_GATE) != 0u;
        if (use_sigmoid) {
            return launch_kernel(k_gdn_decode_ssm_m1<SSM_FMT, true>, grid1, dim3(128), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->qkv), static_cast<const __nv_bfloat16*>(d->z),
                                 d->a_proj, d->b_proj,
                                 static_cast<const __nv_bfloat16*>(d->conv_w),
                                 static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                                 static_cast<const __nv_bfloat16*>(d->norm_w),
                                 static_cast<__nv_bfloat16*>(d->conv_state),
                                 d->ssm_state,
                                 static_cast<__nv_bfloat16*>(d->y),
                                 d->ab_dtype, d->eps, d->flags);
        }
        return launch_kernel(k_gdn_decode_ssm_m1<SSM_FMT, false>, grid1, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->qkv), static_cast<const __nv_bfloat16*>(d->z),
                             d->a_proj, d->b_proj,
                             static_cast<const __nv_bfloat16*>(d->conv_w),
                             static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             static_cast<__nv_bfloat16*>(d->conv_state),
                             d->ssm_state,
                             static_cast<__nv_bfloat16*>(d->y),
                             d->ab_dtype, d->eps, d->flags);
    }
    // Hybrid Wave-7 Decode/ReplaySSM Dispatch:
    //   - M=1..8 (all formats): single-launch k_gdn_decode_ssm_fused_m (192 CTAs = 4 CTAs/SM, 1 launch!)
    //   - M=9..16: high-occupancy 3-launch k_gdn_decode_prep -> k_gdn_decode_ssm (8 CTAs/SM) -> k_gdn_rmsnorm_gate!
    const bool use_fused_m = (d->m <= 8);
    if (use_fused_m) {
        fused_done = true;
        const bool use_sigmoid = (d->flags & Q4_FLAG_GDN_SIGMOID_GATE) != 0u;
        const dim3 gridm((SSM_FMT == GDN_SSM_F32) ? 6u : 8u, Q4_GDN_NV, 1);
        const size_t smem_m = static_cast<size_t>(d->m) * 3u * Q4_GDN_DK * sizeof(float);
        if (use_sigmoid) {
            return launch_kernel(k_gdn_decode_ssm_fused_m<SSM_FMT, true>, gridm, dim3(128), smem_m, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->qkv), static_cast<const __nv_bfloat16*>(d->z),
                                 d->a_proj, d->b_proj,
                                 static_cast<const __nv_bfloat16*>(d->conv_w),
                                 static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                                 static_cast<const __nv_bfloat16*>(d->norm_w),
                                 static_cast<__nv_bfloat16*>(d->conv_state),
                                 d->ssm_state, d->ssm_commit,
                                 static_cast<__nv_bfloat16*>(d->y),
                                 d->m, d->commit_len, d->ab_dtype, d->eps, d->flags);
        }
        return launch_kernel(k_gdn_decode_ssm_fused_m<SSM_FMT, false>, gridm, dim3(128), smem_m, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->qkv), static_cast<const __nv_bfloat16*>(d->z),
                             d->a_proj, d->b_proj,
                             static_cast<const __nv_bfloat16*>(d->conv_w),
                             static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             static_cast<__nv_bfloat16*>(d->conv_state),
                             d->ssm_state, d->ssm_commit,
                             static_cast<__nv_bfloat16*>(d->y),
                             d->m, d->commit_len, d->ab_dtype, d->eps, d->flags);
    }

    const dim3 grid_prep(Q4_GDN_NK + Q4_GDN_NV, 1, 1);  // 48 CTAs = exact 1.00 wave on GB10!
    int32_t rc = launch_kernel(k_gdn_decode_prep, grid_prep, dim3(128), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                               static_cast<const __nv_bfloat16*>(d->conv_w),
                               static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                               static_cast<const __nv_bfloat16*>(d->conv_state),
                               d->m, d->ab_dtype);
    if (rc != Q4_OK) return rc;

    const dim3 grid1((SSM_FMT == GDN_SSM_F32) ? 16 : 8, Q4_GDN_NV, 1);
    return launch_kernel(k_gdn_decode_ssm<SSM_FMT, 2>, grid1, dim3(128), 0, stream, d->flags,
                         d->ssm_state, d->ssm_commit,
                         static_cast<__nv_bfloat16*>(d->y),
                         d->m, d->commit_len, d->flags);
}

template <int SSM_FMT>
static int32_t dispatch_gdn_wy_k2(const Q4GdnWyPrefillDesc* d,
                                  const half* q_buf, const half* k_buf,
                                  const half* a_buf, const half* qkg_buf,
                                  const float* lg_buf, const float* b_buf,
                                  __nv_bfloat16* y_slab, int t_off, int t_slab, Q4Stream stream) {
    const dim3 grid2(4, Q4_GDN_NV, 1);  // 128 CTAs (3 CTAs/SM = 12 active warps/SM, 1 wave!)
    constexpr size_t smem_k2 = 27648;   // 27,648 B dynamic + 4,224 B static = 31,872 B -> exact 3 CTAs/SM!
    return launch_kernel(k_gdn_wy_k2_c32<SSM_FMT>, grid2, dim3(128), smem_k2, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->qkv),
                         static_cast<const __nv_bfloat16*>(d->conv_w),
                         static_cast<const __nv_bfloat16*>(d->conv_state),
                         q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf,
                         d->ssm_state, y_slab, t_off, t_slab);
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_gdn_decode_step(const Q4GdnDecodeDesc* d, Q4Stream stream) {
    if (!d || !d->qkv || !d->z || !d->a_proj || !d->b_proj || !d->conv_w ||
        !d->a_log || !d->dt_bias || !d->norm_w || !d->conv_state || !d->ssm_state || !d->y)
        return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 16) return Q4_ERR_INVALID_ARG;

    const bool ssm_fp16 = (d->flags & Q4_FLAG_GDN_SSM_FP16) != 0u;
    const bool ssm_bf16 = (d->flags & Q4_FLAG_GDN_SSM_BF16) != 0u;
    if (ssm_fp16 && ssm_bf16) return Q4_ERR_INVALID_ARG;

    bool fused_done = false;
    int32_t rc;
    if (ssm_fp16)      rc = dispatch_gdn_decode_pass1<GDN_SSM_F16>(d, stream, fused_done);
    else if (ssm_bf16) rc = dispatch_gdn_decode_pass1<GDN_SSM_BF16>(d, stream, fused_done);
    else               rc = dispatch_gdn_decode_pass1<GDN_SSM_F32>(d, stream, fused_done);
    if (rc != Q4_OK || fused_done) return rc;

    // Pass 2: PDL-chained per-head RMSNorm(y) * gate(z) + race-free conv_state shift
    // When Q4_FLAG_REPLAY_SSM is set, conv_state is NEVER mutated (strictly non-mutating verify!).
    const bool skip_conv_shift = (d->flags & Q4_FLAG_REPLAY_SSM) != 0u;
    const __nv_bfloat16* qkv_shift = skip_conv_shift ? nullptr : static_cast<const __nv_bfloat16*>(d->qkv);
    __nv_bfloat16* cs_shift        = skip_conv_shift ? nullptr : static_cast<__nv_bfloat16*>(d->conv_state);

    const dim3 grid2(static_cast<unsigned>((d->m * Q4_GDN_NV + 3) / 4), 1, 1);
    const bool use_sigmoid = (d->flags & Q4_FLAG_GDN_SIGMOID_GATE) != 0u;
    if (use_sigmoid) {
        return launch_kernel(k_gdn_rmsnorm_gate<true>, grid2, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->z),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             static_cast<__nv_bfloat16*>(d->y),
                             qkv_shift, cs_shift, d->m, Q4_GDN_NV, d->eps);
    }
    return launch_kernel(k_gdn_rmsnorm_gate<false>, grid2, dim3(128), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->z),
                         static_cast<const __nv_bfloat16*>(d->norm_w),
                         static_cast<__nv_bfloat16*>(d->y),
                         qkv_shift, cs_shift, d->m, Q4_GDN_NV, d->eps);
}

int32_t q4_gdn_wy_prefill(const Q4GdnWyPrefillDesc* d, Q4Stream stream) {
    if (!d || !d->qkv || !d->z || !d->a_proj || !d->b_proj || !d->conv_w ||
        !d->a_log || !d->dt_bias || !d->norm_w || !d->conv_state || !d->ssm_state || !d->workspace)
        return Q4_ERR_INVALID_ARG;
    if (d->t <= 0) return Q4_ERR_INVALID_ARG;

    const bool ssm_fp16 = (d->flags & Q4_FLAG_GDN_SSM_FP16) != 0u;
    const bool ssm_bf16 = (d->flags & Q4_FLAG_GDN_SSM_BF16) != 0u;
    if (ssm_fp16 && ssm_bf16) return Q4_ERR_INVALID_ARG;

    const bool fused_mx8   = (d->flags & Q4_FLAG_FUSED_MXFP8_OUT) && d->suh_o && d->mx_fp8 && d->mx_sc;
    const bool use_sigmoid = (d->flags & Q4_FLAG_GDN_SIGMOID_GATE) != 0u;

    // L2-resident slab sizing: T_SLAB=512 keeps all intermediates inside 24 MiB L2 with zero tail slab at T=2048/8192!
    const int T_SLAB = (fused_mx8 && d->t < 1024) ? 256 : 512;
    const size_t max_slab = static_cast<size_t>((d->t < T_SLAB) ? d->t : T_SLAB);
    const size_t max_chunks = (max_slab + 31) / 32;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };

    uint8_t* ws   = static_cast<uint8_t*>(d->workspace);
    half* q_buf   = reinterpret_cast<half*>(ws); ws += align256(max_slab * Q4_GDN_NK * Q4_GDN_DK * sizeof(half));
    half* k_buf   = reinterpret_cast<half*>(ws); ws += align256(max_slab * Q4_GDN_NK * Q4_GDN_DK * sizeof(half));
    half* a_buf   = reinterpret_cast<half*>(ws); ws += align256(max_chunks * Q4_GDN_NV * 32 * 32 * sizeof(half));
    half* qkg_buf = reinterpret_cast<half*>(ws); ws += align256(max_chunks * Q4_GDN_NV * 32 * 32 * sizeof(half));
    float* lg_buf = reinterpret_cast<float*>(ws); ws += align256(max_slab * Q4_GDN_NV * sizeof(float));
    float* b_buf  = reinterpret_cast<float*>(ws); ws += align256(max_slab * Q4_GDN_NV * sizeof(float));
    __nv_bfloat16* y_ws = reinterpret_cast<__nv_bfloat16*>(ws);

    for (int t_off = 0; t_off < d->t; t_off += T_SLAB) {
        const int t_slab  = (d->t - t_off < T_SLAB) ? (d->t - t_off) : T_SLAB;
        const int nchunks = (t_slab + 31) / 32;
        __nv_bfloat16* y_slab = (!fused_mx8 && d->y)
            ? (static_cast<__nv_bfloat16*>(d->y) + static_cast<size_t>(t_off) * (Q4_GDN_NV * Q4_GDN_DV))
            : y_ws;
        const __nv_bfloat16* z_slab =
            static_cast<const __nv_bfloat16*>(d->z) + static_cast<size_t>(t_off) * (Q4_GDN_NV * Q4_GDN_DV);

        const dim3 grid1(static_cast<unsigned>(nchunks), Q4_GDN_NK, 1);
        int32_t rc = launch_kernel(k_gdn_wy_k1_c32, grid1, dim3(128), 24576, stream, d->flags,
                                   static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                                   static_cast<const __nv_bfloat16*>(d->conv_w),
                                   static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                                   static_cast<const __nv_bfloat16*>(d->conv_state),
                                   q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, t_off, t_slab, d->ab_dtype);
        if (rc != Q4_OK) return rc;

        if (ssm_fp16)      rc = dispatch_gdn_wy_k2<GDN_SSM_F16>(d, q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, y_slab, t_off, t_slab, stream);
        else if (ssm_bf16) rc = dispatch_gdn_wy_k2<GDN_SSM_BF16>(d, q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, y_slab, t_off, t_slab, stream);
        else               rc = dispatch_gdn_wy_k2<GDN_SSM_F32>(d, q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, y_slab, t_off, t_slab, stream);
        if (rc != Q4_OK) return rc;

        if (fused_mx8) {
            const dim3 grid3(static_cast<unsigned>((t_slab * Q4_GDN_NV + 7) / 8), 1, 1);
            uint8_t* mx_fp8_slab = static_cast<uint8_t*>(d->mx_fp8) + static_cast<size_t>(t_off) * (Q4_GDN_NV * Q4_GDN_DV);
            uint8_t* mx_sc_slab  = static_cast<uint8_t*>(d->mx_sc)  + static_cast<size_t>(t_off) * (Q4_GDN_NV * 4);
            if (use_sigmoid) {
                rc = launch_kernel(k_gdn_wy_epilogue_mxfp8<true>, grid3, dim3(256), 0, stream, d->flags,
                                   y_slab, z_slab,
                                   static_cast<const __nv_bfloat16*>(d->norm_w),
                                   static_cast<const half*>(d->suh_o),
                                   mx_fp8_slab, mx_sc_slab, t_slab, d->eps);
            } else {
                rc = launch_kernel(k_gdn_wy_epilogue_mxfp8<false>, grid3, dim3(256), 0, stream, d->flags,
                                   y_slab, z_slab,
                                   static_cast<const __nv_bfloat16*>(d->norm_w),
                                   static_cast<const half*>(d->suh_o),
                                   mx_fp8_slab, mx_sc_slab, t_slab, d->eps);
            }
        } else {
            const dim3 grid3(static_cast<unsigned>((t_slab * Q4_GDN_NV + 15) / 16), 1, 1);
            if (use_sigmoid) {
                rc = launch_kernel(k_gdn_wy_epilogue_bf16<true>, grid3, dim3(256), 0, stream, d->flags,
                                   z_slab, static_cast<const __nv_bfloat16*>(d->norm_w),
                                   y_slab, t_slab, d->eps);
            } else {
                rc = launch_kernel(k_gdn_wy_epilogue_bf16<false>, grid3, dim3(256), 0, stream, d->flags,
                                   z_slab, static_cast<const __nv_bfloat16*>(d->norm_w),
                                   y_slab, t_slab, d->eps);
            }
        }
        if (rc != Q4_OK) return rc;
    }

    // Race-free Conv1D state shift ONCE at end (32 CTAs x 256 threads = 8192 channels, handles any T >= 1)
    constexpr int CH = 2 * Q4_GDN_NK * Q4_GDN_DK + Q4_GDN_NV * Q4_GDN_DV;
    const dim3 grid_conv(static_cast<unsigned>((CH + 255) / 256), 1, 1);
    return launch_kernel(k_gdn_wy_conv_shift, grid_conv, dim3(256), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->qkv),
                         static_cast<__nv_bfloat16*>(d->conv_state), d->t);
}

}  // extern "C"
