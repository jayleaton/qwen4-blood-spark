#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

#include "q4_kernels.h"

namespace q4 {

// ---- Host PDL Launch Helper (CUDA 13.0 sm_121a) ----

extern thread_local cudaError_t g_last_cuda_err;

inline int32_t check_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
        g_last_cuda_err = err;
        return Q4_ERR_CUDA;
    }
    return Q4_OK;
}

template <typename KernelFn, typename... Args>
inline int32_t launch_kernel(KernelFn kernel, dim3 grid, dim3 block, size_t smem_bytes,
                             Q4Stream stream_raw, uint32_t flags, Args... args) {
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    if (smem_bytes > 32768) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (attr_err != cudaSuccess) return check_cuda(attr_err);
    }
    if (flags & Q4_FLAG_PDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return check_cuda(cudaLaunchKernelEx(&cfg, kernel, args...));
    } else {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        return check_cuda(cudaGetLastError());
    }
}

// ---- Device PTX Primitives (sm_121a / Hopper+) ----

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

__device__ __forceinline__ uint64_t l2_evict_first_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_v4_evict(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ float4 ld_f4_evict(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const float4*>(p));
#endif
}

__device__ __forceinline__ uint2 ld_v2_evict(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ uint32_t ld_u32_nc(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// Coherent, non-hoistable global loads for buffers written by an upstream PDL kernel
// (plain `const T* __restrict__` compiles to `ld.global.nc`, which sm_121a ptxas can hoist above `ACQBULK`!).
__device__ __forceinline__ uint16_t ld_u16_pdl(const void* p) {
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_pdl(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_v2_pdl(const void* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_v4_pdl(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float ld_f32_pdl(const void* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint2 ld_v2_evict_pdl(const void* p, uint64_t pol) {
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

__device__ __forceinline__ uint4 ld_v4_evict_pdl(const void* p, uint64_t pol) {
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

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void store4_f16_cs(half* dst, size_t idx, const float v[4]) {
    const half2 h0 = __floats2half2_rn(v[0], v[1]);
    const half2 h1 = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    st_cs_u2(dst + idx, u);
}

__device__ __forceinline__ void red_add_f32(float* p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
#else
    atomicAdd(p, v);
#endif
}

__device__ __forceinline__ void red_add_f32x4(float* p, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
    atomicAdd(p + 0, v0);
    atomicAdd(p + 1, v1);
    atomicAdd(p + 2, v2);
    atomicAdd(p + 3, v3);
#endif
}

__device__ __forceinline__ void red_add_f16x2(half2* p, half2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&v);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(p), "r"(raw) : "memory");
#else
    atomicAdd(p, v);
#endif
}

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* p, __nv_bfloat162 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&v);
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(p), "r"(raw) : "memory");
#else
    atomicAdd(p, v);
#endif
}

__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_ptr(dst)), "l"(src));
}

__device__ __forceinline__ void cp16z(void* dst, const void* src, bool ok) {
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_ptr(dst)), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_ptr(p)));
}

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_ptr(p)));
}

__device__ __forceinline__ void ldmatrix4_trans(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_ptr(p)));
}

// ---- Tensor Core MMA Instructions (sm_121a) ----

__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16_m16n8k16_f16acc(uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Row 0..7 only (M <= 8 / M=1) FP16 Tensor Core MMA: half the accumulator regs (2 vs 4), zero H2F!
__device__ __forceinline__ void mma_f16_m16n8k16_m8(float (&d)[2], uint32_t a0, uint32_t a2, const uint32_t (&b)[2]) {
    float z2, z3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%11};\n"
        : "+f"(d[0]), "+f"(d[1]), "=f"(z2), "=f"(z3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f));
    asm volatile("" :: "f"(z2), "f"(z3));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Native sm_121a / sm_120a block-scaled MXFP8 MMA (m16n8k32, UE8M0 scale per 32 elements)
template <int SUB>
__device__ __forceinline__ void mma_mxfp8_m16n8k32_sub(float (&d)[4], const uint32_t (&a)[4],
                                                       uint32_t b0, uint32_t b1,
                                                       uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if constexpr (SUB == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {1, 0}, {%11}, {1, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
#else
    (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) {
    mma_mxfp8_m16n8k32_sub<0>(d, a, b0, b1, sfa, sfb);
}

// ---- Vector Load / Store & Math Helpers ----

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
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

__device__ __forceinline__ void load4_typed_pdl(const void* p, int dtype, size_t idx, float (&v)[4]) {
    if (dtype == Q4_DTYPE_F32) {
        const uint4 u = ld_v4_pdl(static_cast<const float*>(p) + idx);
        v[0] = __uint_as_float(u.x); v[1] = __uint_as_float(u.y);
        v[2] = __uint_as_float(u.z); v[3] = __uint_as_float(u.w);
    } else if (dtype == Q4_DTYPE_BF16) {
        const uint2 u = ld_v2_pdl(static_cast<const __nv_bfloat16*>(p) + idx);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = ld_v2_pdl(static_cast<const half*>(p) + idx);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void load4_typed_evict_pdl(const void* p, int dtype, size_t idx, float (&v)[4], uint64_t pol) {
    if (dtype == Q4_DTYPE_F32) {
        const uint4 u = ld_v4_evict_pdl(static_cast<const float*>(p) + idx, pol);
        v[0] = __uint_as_float(u.x); v[1] = __uint_as_float(u.y);
        v[2] = __uint_as_float(u.z); v[3] = __uint_as_float(u.w);
    } else if (dtype == Q4_DTYPE_BF16) {
        const uint2 u = ld_v2_evict_pdl(static_cast<const __nv_bfloat16*>(p) + idx, pol);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = ld_v2_evict_pdl(static_cast<const half*>(p) + idx, pol);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void load4_typed(const void* p, int dtype, size_t idx, float (&v)[4]) {
    if (dtype == Q4_DTYPE_F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == Q4_DTYPE_BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + idx);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + idx);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4_typed(void* p, int dtype, size_t idx, const float (&v)[4]) {
    if (dtype == Q4_DTYPE_F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == Q4_DTYPE_BF16) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&a);
        u.y = *reinterpret_cast<const uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + idx) = u;
    } else {
        const half2 a = __floats2half2_rn(v[0], v[1]);
        const half2 b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&a);
        u.y = *reinterpret_cast<const uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + idx) = u;
    }
}

__device__ __forceinline__ uint8_t ue8m0_from_amax(float amax, float& inv_out) {
    if (!(amax > 1e-30f)) {
        inv_out = 0.0f;
        return 127u;
    }
    const float q = amax * (1.0f / 448.0f);
    uint32_t e = (__float_as_uint(q) + 0x007FFFFFu) >> 23;
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
    inv_out = __uint_as_float((254u - e) << 23);
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : (b == 255 ? 0x7FC00000u : (uint32_t(b) << 23)));
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3, float inv) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv, v1 * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v2 * inv, v3 * inv), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint2 pack8_e4m3(const float (&f)[8], float inv) {
    return make_uint2(pack4_e4m3(f[0], f[1], f[2], f[3], inv),
                      pack4_e4m3(f[4], f[5], f[6], f[7], inv));
}

// 4-shuffle register transpose: unpacks 8 rows x 64 K-bytes loaded as uint4 per lane
// (row = lane >> 2, 16B chunk = lane & 3) directly into mma_mxfp8_m16n8k32 B operands
// for sub=0 (k=0..31: b0_0, b1_0) and sub=1 (k=32..63: b0_1, b1_1). Zero SMEM!
__device__ __forceinline__ void mxfp8_repack_b_u4(uint4 w, int t4,
                                                  uint32_t& b0_0, uint32_t& b1_0,
                                                  uint32_t& b0_1, uint32_t& b1_1) {
    const uint32_t p0 = (t4 & 1) ? w.x : w.y;
    const uint32_t p1 = (t4 & 1) ? w.z : w.w;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    const uint32_t r0 = (t4 & 1) ? q0 : w.x;
    const uint32_t r1 = (t4 & 1) ? w.y : q0;
    const uint32_t r2 = (t4 & 1) ? q1 : w.z;
    const uint32_t r3 = (t4 & 1) ? w.w : q1;
    const uint32_t s0 = (t4 & 2) ? r0 : r2;
    const uint32_t s1 = (t4 & 2) ? r1 : r3;
    const uint32_t t0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    const uint32_t t1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    b0_0 = (t4 & 2) ? t0 : r0;
    b1_0 = (t4 & 2) ? t1 : r1;
    b0_1 = (t4 & 2) ? r2 : t0;
    b1_1 = (t4 & 2) ? r3 : t1;
}

// ---- Exact EXL3 Trellis Primitives (mul1 / mcg / 3inst + FWHT128) ----

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

template <int K2>
__host__ __device__ constexpr int exl3_tile_words() { return 4 * K2; }

template <int K2>
__host__ __device__ constexpr int exl3_stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

template <int K2>
__host__ __device__ constexpr int exl3_lane_words() {
    int most = 0;
    for (int l = 0; l < 32; ++l) {
        const int first = (exl3_stream_end<K2>(8 * l) - 16 + 128 * K2) % 32;
        const int need = first + exl3_stream_end<K2>(8 * l + 7) - exl3_stream_end<K2>(8 * l) + 16;
        if (need > most) most = need;
    }
    return (most + 31) / 32;
}

template <int K2>
__device__ __forceinline__ void exl3_lane_start(int lane, int& word, int& offset) {
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
    word = (first >> 5) % exl3_tile_words<K2>();
    offset = first & 31;
}

__device__ __forceinline__ uint32_t exl3_window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
    if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
    if (d < 32)  return __funnelshift_l(mid, hi, d) >> 16;
    if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
    return __funnelshift_l(lo, mid, d - 32) >> 16;
}

template <int K2>
__device__ __forceinline__ void exl3_lane_states(const uint32_t (&w)[exl3_lane_words<K2>()], int lane, uint32_t (&s)[8]) {
    int word, offset;
    exl3_lane_start<K2>(lane, word, offset);
    const uint32_t c = exl3_lane_words<K2>() > 2 ? w[exl3_lane_words<K2>() > 2 ? 2 : 0] : 0u;
    const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
    const uint32_t mid = __funnelshift_l(c, w[1], offset);
    const uint32_t lo = c << offset;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        s[j] = exl3_window16(hi, mid, lo, exl3_stream_end<K2>(j) - exl3_stream_end<K2>(0));
}

template <int CB>
__device__ __forceinline__ uint32_t exl3_decode2(uint32_t s0, uint32_t s1) {
    if constexpr (CB == Q4_CB_MUL1) {
        const uint32_t x0 = s0 * 0x83DCD12Du;
        const uint32_t x1 = s1 * 0x83DCD12Du;
        const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t hh = (h0 & 0xffffu) | (h1 << 16);
        const half2 r = __hfma2(*reinterpret_cast<const half2*>(&hh),
                                __half2half2(__ushort_as_half(0x1eee)),
                                __half2half2(__ushort_as_half(0xc931)));
        return *reinterpret_cast<const uint32_t*>(&r);
    } else {
        uint32_t x0, x1;
        if constexpr (CB == Q4_CB_MCG) {
            x0 = s0 * 0xCBAC1FEDu;
            x1 = s1 * 0xCBAC1FEDu;
        } else {
            x0 = s0 * 89226354u + 64248484u;
            x1 = s1 * 89226354u + 64248484u;
        }
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        const uint32_t lo = __byte_perm(x0, x1, 0x5410);
        const uint32_t hi = __byte_perm(x0, x1, 0x7632);
        const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
        return *reinterpret_cast<const uint32_t*>(&r);
    }
}

// Fused * 128.0f (2^7) Q4_CB_MUL1 decode for direct E4M3 quantization with constant UE8M0 scale 120 (2^-7):
// Exact MUL1 range is [-3.453, +3.449] -> * 128 lies in [-442.0, +441.5] <= 448.0 (0 saturation, 0 dynamic scale!).
__device__ __forceinline__ __half2_raw exl3_decode2_mul1_x128(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = s0 * 0x83DCD12Du;
    const uint32_t x1 = s1 * 0x83DCD12Du;
    const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t hh = (h0 & 0xffffu) | (h1 << 16);
    const half2 r = __hfma2(*reinterpret_cast<const half2*>(&hh),
                            __half2half2(__ushort_as_half(0x3aee)),
                            __half2half2(__ushort_as_half(0xe531)));
    return static_cast<__half2_raw>(r);
}

// Fused * 128.0f (2^7) decode -> packed 2x E4M3 (constant UE8M0 scale 120 = 2^-7, 0 saturation!)
template <int CB>
__device__ __forceinline__ uint16_t exl3_decode2_x128_e4m3(uint32_t s0, uint32_t s1) {
    if constexpr (CB == Q4_CB_MUL1) {
        const __half2_raw h2 = exl3_decode2_mul1_x128(s0, s1);
        return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(h2, __NV_SATFINITE, __NV_E4M3));
    } else {
        const uint32_t u = exl3_decode2<CB>(s0, s1);
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
        return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f.x * 128.0f, f.y * 128.0f), __NV_SATFINITE, __NV_E4M3));
    }
}

// Repack 4-lane EXL3 K=16 E4M3 column (2x row-pairs/lane) into mma_mxfp8_m16n8k32 B operand (4 contiguous K bytes/lane)
__device__ __forceinline__ uint32_t exl3_repack_k16_e4m3(uint32_t p, int lane) {
    const int s0 = (lane & ~3) | ((lane & 1) << 1);
    const uint32_t v0 = __shfl_sync(0xffffffffu, p, s0);
    const uint32_t v1 = __shfl_sync(0xffffffffu, p, s0 | 1);
    return (lane & 2) ? __byte_perm(v0, v1, 0x7632u) : __byte_perm(v0, v1, 0x5410u);
}

// Decode a single 16x16 EXL3 tile directly into 2 mma_mxfp8_m16n8k32 K=16 halves (lo=cols 0..7, hi=cols 8..15)
template <int K2, int CB>
__device__ __forceinline__ void exl3_decode_k16_e4m3(const uint32_t (&w)[exl3_lane_words<K2>()], int lane,
                                                     uint32_t& b_lo, uint32_t& b_hi) {
    uint32_t s[8];
    exl3_lane_states<K2>(w, lane, s);
    const uint32_t p_lo = static_cast<uint32_t>(exl3_decode2_x128_e4m3<CB>(s[0], s[1])) |
                         (static_cast<uint32_t>(exl3_decode2_x128_e4m3<CB>(s[2], s[3])) << 16);
    const uint32_t p_hi = static_cast<uint32_t>(exl3_decode2_x128_e4m3<CB>(s[4], s[5])) |
                         (static_cast<uint32_t>(exl3_decode2_x128_e4m3<CB>(s[6], s[7])) << 16);
    b_lo = exl3_repack_k16_e4m3(p_lo, lane);
    b_hi = exl3_repack_k16_e4m3(p_hi, lane);
}

template <int K2, int CB>
__device__ __forceinline__ void exl3_decode_lane(const uint32_t (&w)[exl3_lane_words<K2>()], int lane,
                                                 uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t s[8];
    exl3_lane_states<K2>(w, lane, s);
    b0[0] = exl3_decode2<CB>(s[0], s[1]);
    b0[1] = exl3_decode2<CB>(s[2], s[3]);
    b1[0] = exl3_decode2<CB>(s[4], s[5]);
    b1[1] = exl3_decode2<CB>(s[6], s[7]);
}

// Fused * 0.25f (2^-2) EXL3 decode (exact power-of-2 exponent shift on Q4_CB_MUL1 constants:
// 0x1eee -> 0x16ee, 0xc931 -> 0xc131 -> ZERO extra instructions, 0 precision loss, 4x FP16-acc headroom!)
template <int CB>
__device__ __forceinline__ uint32_t exl3_decode2_div4(uint32_t s0, uint32_t s1) {
    if constexpr (CB == Q4_CB_MUL1) {
        const uint32_t x0 = s0 * 0x83DCD12Du;
        const uint32_t x1 = s1 * 0x83DCD12Du;
        const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t hh = (h0 & 0xffffu) | (h1 << 16);
        const half2 r = __hfma2(*reinterpret_cast<const half2*>(&hh),
                                __half2half2(__ushort_as_half(0x16ee)),
                                __half2half2(__ushort_as_half(0xc131)));
        return *reinterpret_cast<const uint32_t*>(&r);
    } else {
        const uint32_t u = exl3_decode2<CB>(s0, s1);
        const half2 r = __hmul2(*reinterpret_cast<const half2*>(&u), __float2half2_rn(0.25f));
        return *reinterpret_cast<const uint32_t*>(&r);
    }
}

template <int K2, int CB>
__device__ __forceinline__ void exl3_decode_lane_div4(const uint32_t (&w)[exl3_lane_words<K2>()], int lane,
                                                      uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t s[8];
    exl3_lane_states<K2>(w, lane, s);
    b0[0] = exl3_decode2_div4<CB>(s[0], s[1]);
    b0[1] = exl3_decode2_div4<CB>(s[2], s[3]);
    b1[0] = exl3_decode2_div4<CB>(s[4], s[5]);
    b1[1] = exl3_decode2_div4<CB>(s[6], s[7]);
}

template <int K2>
__device__ __forceinline__ void exl3_sh_lane_words(const uint32_t* tile_smem, int lane,
                                                   uint32_t (&w)[exl3_lane_words<K2>()]) {
    int word, offset;
    exl3_lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int i = 0; i < exl3_lane_words<K2>(); ++i)
        w[i] = tile_smem[(word + i) % exl3_tile_words<K2>()];
}

// Fast register-shuffle EXL3 tile decode directly from SMEM (bit-exact 0-ULP vs exl3_sh_lane_words + exl3_decode_lane!):
//   - K2 == 8:  1 LDS.32 + 1 __shfl_sync + 1 SHF.L (replaces 2 LDS.32 + %32 + 5 SHF.L!)
//   - K2 == 12: 1.5 LDS.32 (48 unique reads/warp, ZERO %48!) + 2 __shfl_sync + 2 SHF.L
template <int K2, int CB>
__device__ __forceinline__ void exl3_decode_sh_tile(const uint32_t* tile_smem, int lane,
                                                    uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    if constexpr (K2 == 8) {
        const uint32_t w1 = tile_smem[lane];
        const uint32_t w0 = __shfl_sync(0xffffffffu, w1, (lane + 31) & 31);
        const uint32_t hi = __funnelshift_l(w1, w0, 20);
        b0[0] = exl3_decode2<CB>((hi >> 16) & 0xffffu, (hi >> 12) & 0xffffu);
        b0[1] = exl3_decode2<CB>((hi >>  8) & 0xffffu, (hi >>  4) & 0xffffu);
        b1[0] = exl3_decode2<CB>((w1 >> 12) & 0xffffu, (w1 >>  8) & 0xffffu);
        b1[1] = exl3_decode2<CB>((w1 >>  4) & 0xffffu,  w1        & 0xffffu);
    } else if constexpr (K2 == 12) {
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
        b0[0] = exl3_decode2<CB>((hi >> 16) & 0xffffu, (hi >> 10) & 0xffffu);
        b0[1] = exl3_decode2<CB>((hi >>  4) & 0xffffu, __funnelshift_l(mid, hi, 18) >> 16);
        b1[0] = exl3_decode2<CB>(__funnelshift_l(mid, hi, 24) >> 16, __funnelshift_l(mid, hi, 30) >> 16);
        b1[1] = exl3_decode2<CB>((mid >> 12) & 0xffffu, (mid >> 6) & 0xffffu);
    } else {
        uint32_t lw[exl3_lane_words<K2>()];
        exl3_sh_lane_words<K2>(tile_smem, lane, lw);
        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
    }
}

template <int K2, int CB>
__device__ __forceinline__ void exl3_decode_sh_tile_div4(const uint32_t* tile_smem, int lane,
                                                         uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    if constexpr (K2 == 8) {
        const uint32_t w1 = tile_smem[lane];
        const uint32_t w0 = __shfl_sync(0xffffffffu, w1, (lane + 31) & 31);
        const uint32_t hi = __funnelshift_l(w1, w0, 20);
        b0[0] = exl3_decode2_div4<CB>((hi >> 16) & 0xffffu, (hi >> 12) & 0xffffu);
        b0[1] = exl3_decode2_div4<CB>((hi >>  8) & 0xffffu, (hi >>  4) & 0xffffu);
        b1[0] = exl3_decode2_div4<CB>((w1 >> 12) & 0xffffu, (w1 >>  8) & 0xffffu);
        b1[1] = exl3_decode2_div4<CB>((w1 >>  4) & 0xffffu,  w1        & 0xffffu);
    } else if constexpr (K2 == 12) {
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
        b0[0] = exl3_decode2_div4<CB>((hi >> 16) & 0xffffu, (hi >> 10) & 0xffffu);
        b0[1] = exl3_decode2_div4<CB>((hi >>  4) & 0xffffu, __funnelshift_l(mid, hi, 18) >> 16);
        b1[0] = exl3_decode2_div4<CB>(__funnelshift_l(mid, hi, 24) >> 16, __funnelshift_l(mid, hi, 30) >> 16);
        b1[1] = exl3_decode2_div4<CB>((mid >> 12) & 0xffffu, (mid >> 6) & 0xffffu);
    } else {
        uint32_t lw[exl3_lane_words<K2>()];
        exl3_sh_lane_words<K2>(tile_smem, lane, lw);
        exl3_decode_lane_div4<K2, CB>(lw, lane, b0, b1);
    }
}

__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

}  // namespace q4
