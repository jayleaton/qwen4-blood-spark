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

// ============================================================================
// 4A. Fused Single-Launch GDN Decode & Multi-Row ReplaySSM Verify (M=1..16)
//
// Qwen4-35B-A3B GDN: NK=16, NV=32, DK=128, DV=128, CONV_K=4.
// Supports FP32 (default), FP16 (bit 18), and BF16 (bit 19) ssm_state storage
// with full FP32 register recurrence arithmetic.
// ============================================================================

template <int SSM_FMT>
__global__ void __launch_bounds__(128, 6)
k_gdn_decode_ssm_m1(const __nv_bfloat16* __restrict__ qkv,
                    const void* __restrict__ a_proj,
                    const void* __restrict__ b_proj,
                    const __nv_bfloat16* __restrict__ conv_w,
                    const float* __restrict__ a_log,
                    const float* __restrict__ dt_bias,
                    const __nv_bfloat16* __restrict__ conv_state,
                    void* __restrict__ ssm_state,
                    __nv_bfloat16* __restrict__ y_raw,
                    int ab_dtype, uint32_t flags) {
    constexpr int NK = Q4_GDN_NK;   // 16
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192
    constexpr int SPLITS = 3;       // 3 * 32 = 96 CTAs = exact 2.00 waves on 48 SMs!

    const int sp     = static_cast<int>(blockIdx.x);   // 0..2
    const int hv     = static_cast<int>(blockIdx.y);   // 0..31
    const int hk     = hv >> 1;                        // 0..15
    const int tid    = static_cast<int>(threadIdx.x);  // 0..127
    const int warp   = tid >> 5;                       // 0..3
    const int lane   = tid & 31;                       // 0..31 -> 4 DK-elems/lane
    const int dk_col = lane * 4;

    const int dv_start = (DV * sp) / SPLITS;
    const int dv_end   = (DV * (sp + 1)) / SPLITS;     // 42 or 43 rows/CTA -> 10 or 11 rows/warp
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
    const bool evict   = (flags & Q4_FLAG_EVICT_FIRST) != 0u;
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;

    __shared__ __align__(16) float q_s[DK];
    __shared__ __align__(16) float k_s[DK];
    __shared__ __align__(16) float v_s[DV];
    __shared__ float wq_sq[4], wk_sq[4];

    // Start streaming the first 2 rows of S[hv, dv, dk] BEFORE pdl_wait()!
    const int dv0 = dv_start + warp;
    const int dv1 = dv0 + 4;
    float4 s_cur = make_float4(0, 0, 0, 0);
    float4 s_nxt = make_float4(0, 0, 0, 0);
    if (dv0 < dv_end) {
        s_cur = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv0) * DK + dk_col, evict, pol);
    }
    if (dv1 < dv_end) {
        s_nxt = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv1) * DK + dk_col, evict, pol);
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

    // 1. Conv1D + SiLU + L2-norm for single token (non-hoistable coherent loads after pdl_wait;
    //    conv_state is strictly read-only here and shifted race-free in k_gdn_rmsnorm_gate!)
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
    const float qc = silu_f32(cq0 * cw_q[0] + cq1 * cw_q[1] + cq2 * cw_q[2] + q_new * cw_q[3]);
    const float kc = silu_f32(ck0 * cw_k[0] + ck1 * cw_k[1] + ck2 * cw_k[2] + k_new * cw_k[3]);
    const float vc = silu_f32(cv0 * cw_v[0] + cv1 * cw_v[1] + cv2 * cw_v[2] + v_new * cw_v[3]);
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
    const float decay = __expf(-__expf(alog_h) * softplus_f32(a_val + dtb_h));
    const float beta  = sigmoid_f32(b_val);

    const float4 q4 = *reinterpret_cast<const float4*>(q_s + dk_col);
    const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);

    // 2. Interleaved read(d+2) + compute(d) + write(d): overlaps DRAM reads & writes!
    for (int dv = dv_start + warp; dv < dv_end; dv += 4) {
        const int dv_pf = dv + 8;
        float4 s_pf = make_float4(0, 0, 0, 0);
        if (dv_pf < dv_end) {
            s_pf = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv_pf) * DK + dk_col, evict, pol);
        }

        s_cur.x *= decay; s_cur.y *= decay; s_cur.z *= decay; s_cur.w *= decay;
        float pred = s_cur.x * k4.x + s_cur.y * k4.y + s_cur.z * k4.z + s_cur.w * k4.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

        const float delta = beta * (v_s[dv] - pred);
        s_cur.x = __fmaf_rn(delta, k4.x, s_cur.x);
        s_cur.y = __fmaf_rn(delta, k4.y, s_cur.y);
        s_cur.z = __fmaf_rn(delta, k4.z, s_cur.z);
        s_cur.w = __fmaf_rn(delta, k4.w, s_cur.w);

        float out_v = s_cur.x * q4.x + s_cur.y * q4.y + s_cur.z * q4.z + s_cur.w * q4.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

        if (lane == 0) {
            y_raw[hv * DV + dv] = __float2bfloat16_rn(out_v);
        }
        st_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, s_cur);

        s_cur = s_nxt;
        s_nxt = s_pf;
    }

    __syncthreads();
    pdl_launch();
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
            const float qc = silu_f32(cq0 * cw_q[0] + cq1 * cw_q[1] + cq2 * cw_q[2] + q_new * cw_q[3]);
            const float kc = silu_f32(ck0 * cw_k[0] + ck1 * cw_k[1] + ck2 * cw_k[2] + k_new * cw_k[3]);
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
            g_gdn_decay[tid][hv] = __expf(-__expf(alog_h) * softplus_f32(a_val + dtb_h));
            g_gdn_beta[tid][hv]  = sigmoid_f32(b_val);
        }

        float cv0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + v_base + tid));
        float cv1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + v_base + tid));
        float cv2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + v_base + tid));
        for (int r = 0; r < m; ++r) {
            const float v_new = bf16_u16_to_f32(ld_u16_pdl(qkv + static_cast<size_t>(r) * CH + v_base + tid));
            g_gdn_v[r][hv][tid] = silu_f32(cv0 * cw_v[0] + cv1 * cw_v[1] + cv2 * cw_v[2] + v_new * cw_v[3]);
            cv0 = cv1; cv1 = cv2; cv2 = v_new;
        }
    }
    __syncthreads();
    pdl_launch();
}

// Pass 1b (M=2..16): Zero-SMEM, Zero-Barrier-In-Loop, High-Occupancy Parallel-Butterfly ReplaySSM!
// Streams ssm_state BEFORE pdl_wait() (hiding 100% of k_gdn_decode_prep!), then replays M rows
// with exact inter-row FP16/BF16 state rounding (0-ULP bit-exact with sequential M=1 decode!).
template <int SSM_FMT, int ROWS_PER_WARP = 2>
__global__ void __launch_bounds__(128, (ROWS_PER_WARP <= 2) ? 8 : 6)
k_gdn_decode_ssm(void* __restrict__ ssm_state,
                 void* __restrict__ ssm_commit,
                 __nv_bfloat16* __restrict__ y_raw,
                 int m, int commit_len, uint32_t flags) {
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int DV_CTA = 4 * ROWS_PER_WARP;  // 8 (512 CTAs) or 16 (256 CTAs)

    const int sp     = static_cast<int>(blockIdx.x);   // 0..(DV/DV_CTA - 1)
    const int hv     = static_cast<int>(blockIdx.y);   // 0..31
    const int hk     = hv >> 1;                        // 0..15
    const int tid    = static_cast<int>(threadIdx.x);  // 0..127
    const int warp   = tid >> 5;                       // 0..3
    const int lane   = tid & 31;                       // 0..31 -> 4 DK-elems/lane
    const int dk_col = lane * 4;
    const int dv_start = sp * DV_CTA;

    const bool evict   = (flags & Q4_FLAG_EVICT_FIRST) != 0u;
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;

    // State-first PDL: stream ssm_state BEFORE pdl_wait() (overlaps k_gdn_decode_prep!)
    float s_reg[ROWS_PER_WARP][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
#pragma unroll
    for (int d = 0; d < ROWS_PER_WARP; ++d) {
        const int dv = dv_start + warp + d * 4;
        const float4 u = ld_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col, evict, pol);
        s_reg[d][0] = u.x; s_reg[d][1] = u.y; s_reg[d][2] = u.z; s_reg[d][3] = u.w;
    }

    pdl_wait();

    for (int r = 0; r < m; ++r) {
        // Non-hoistable coherent L2 loads of precomputed q, k, v, decay, beta (ZERO barriers!)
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
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                pred[d] += __shfl_xor_sync(0xffffffffu, pred[d], off);
            }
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
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                out_v[d] += __shfl_xor_sync(0xffffffffu, out_v[d], off);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                const int dv = dv_start + warp + d * 4;
                y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv] = __float2bfloat16_rn(out_v[d]);
            }
        }

        // ReplaySSM: commit snapshot at commit_len - 1 if requested (leaves ssm_state & conv_state untouched!)
        if ((flags & Q4_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
            for (int d = 0; d < ROWS_PER_WARP; ++d) {
                const int dv = dv_start + warp + d * 4;
                st_ssm4<SSM_FMT>(ssm_commit, s_head_base + static_cast<size_t>(dv) * DK + dk_col,
                                 make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
            }
        }

        // Exact inter-row FP16/BF16 state rounding (bit-for-bit 0-ULP match with sequential M=1 decode!)
        if constexpr (SSM_FMT != GDN_SSM_F32) {
            if (r + 1 < m) {
#pragma unroll
                for (int d = 0; d < ROWS_PER_WARP; ++d) {
                    round_ssm4<SSM_FMT>(s_reg[d]);
                }
            }
        }
    }

    // Stream final S out ONCE unless deferred ReplaySSM with ssm_commit (non-mutating verify!)
    if (!(flags & Q4_FLAG_REPLAY_SSM) || !ssm_commit) {
#pragma unroll
        for (int d = 0; d < ROWS_PER_WARP; ++d) {
            const int dv = dv_start + warp + d * 4;
            st_ssm4<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(dv) * DK + dk_col,
                             make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
        }
    }
    __syncthreads();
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
            const float g_val = SIGMOID_GATE ? sigmoid_f32(zv[j]) : silu_f32(zv[j]);
            yv[j] = (yv[j] * inv * nw[j]) * g_val;
        }
        store4_typed(y, Q4_DTYPE_BF16, off, yv);
    }

    if (conv_state && qkv) {
        const int stride = static_cast<int>(gridDim.x) * 128;
        for (int ch4 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
             ch4 < CH / 4; ch4 += stride) {
            const size_t c_off = static_cast<size_t>(ch4) * 4;
            uint2 n0, n1, n2;
            if (m == 1) {
                n0 = ld_v2_pdl(conv_state + static_cast<size_t>(1) * CH + c_off);
                n1 = ld_v2_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
                n2 = ld_v2_pdl(qkv + c_off);
            } else if (m == 2) {
                n0 = ld_v2_pdl(conv_state + static_cast<size_t>(2) * CH + c_off);
                n1 = ld_v2_pdl(qkv + static_cast<size_t>(0) * CH + c_off);
                n2 = ld_v2_pdl(qkv + static_cast<size_t>(1) * CH + c_off);
            } else {
                n0 = ld_v2_pdl(qkv + static_cast<size_t>(m - 3) * CH + c_off);
                n1 = ld_v2_pdl(qkv + static_cast<size_t>(m - 2) * CH + c_off);
                n2 = ld_v2_pdl(qkv + static_cast<size_t>(m - 1) * CH + c_off);
            }
            *reinterpret_cast<uint2*>(conv_state + static_cast<size_t>(0) * CH + c_off) = n0;
            *reinterpret_cast<uint2*>(conv_state + static_cast<size_t>(1) * CH + c_off) = n1;
            *reinterpret_cast<uint2*>(conv_state + static_cast<size_t>(2) * CH + c_off) = n2;
        }
    }

    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 4B. High-Occupancy C=32 Prefill Chunked WY GDN Scan (FP16 m16n8k16 MMA)
//
// Upgrades over legacy C=64 path (10.57 ms/L -> ~2.5 ms/L at T=8192!):
//   - C=32 cuts A_mat + QKg workspace & DRAM traffic in HALF and halves k1 FLOPs!
//   - k1: 20.8 KiB SMEM (4 CTAs/SM!), warp-shuffle g_cum scan (0 serial loops),
//     all 4 warps compute Q@K^T & K@K^T in parallel, 2-MMA 32x32 inversion.
//   - k2: 30.9 KiB total SMEM -> 3 CTAs/SM (ALL 128 CTAs resident in 1 wave!),
//     register-direct S_reg Phase 1 MMA (0 S_s SMEM roundtrip!), 4-warp parallel
//     V Conv1D (8 steps vs 64!), overlapped cp.async(A_s, QKg_s) during Phase 1,
//     and native FP32/FP16/BF16 ssm_state load/store!
// ============================================================================

__device__ __forceinline__ int gdn_swz_c8(int row, int c8) {
    return (c8 ^ (row & 7)) * 8;
}

__device__ __forceinline__ uint32_t gdn_pack_f16x2(float a, float b) {
    const half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Paired NK=16 Stage 1: processes BOTH hv0 = 2*hk and hv1 = 2*hk + 1 in 1 CTA!
// Halves Q/K DRAM reads, Q/K Conv1D+SiLU+L2norm, and Q@K^T + K@K^T Tensor Core MMAs,
// and inverts both 32x32 matrices in parallel across all 4 warps!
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
                int T, int ab_dtype) {
    constexpr int C = 32, NK = Q4_GDN_NK, NV = Q4_GDN_NV, DK = Q4_GDN_DK;
    constexpr int CH = 2 * NK * DK + NV * Q4_GDN_DV;

    const int chunk = static_cast<int>(blockIdx.x);
    const int hk    = static_cast<int>(blockIdx.y);  // 0..15
    const int hv0   = hk * 2;
    const int hv1   = hv0 + 1;
    const int t0    = chunk * C;
    const int rows  = imin(C, T - t0);
    pdl_wait();
    if (rows <= 0) {
        pdl_launch();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Dynamic SMEM (24,576 B) + Static SMEM (512 B) = 25,088 B -> 4 CTAs/SM on GB10 (101,376 B SMEM/SM)!
    extern __shared__ __align__(128) uint8_t smem[];
    half  (*Q_s)[DK]   = reinterpret_cast<half  (*)[DK]>(smem);
    half  (*K_s)[DK]   = reinterpret_cast<half  (*)[DK]>(smem + 8192);
    float (*A_s0)[C]   = reinterpret_cast<float (*)[C]>(smem + 16384);
    float (*A_s1)[C]   = reinterpret_cast<float (*)[C]>(smem + 20480);
    __shared__ float g_cum[2][C], b_s[2][C];

    const int q_base    = hk * DK;
    const int k_base    = NK * DK + hk * DK;
    const float q_scale = rsqrtf(static_cast<float>(DK));

    // 1. Warps 0..1 parallel inclusive scan for hv0 and hv1 g_cum & beta simultaneously!
    if (warp < 2) {
        const int hv = hv0 + warp;
        const float alog_h = __ldg(a_log + hv);
        const float dtb_h  = __ldg(dt_bias + hv);
        float g_step = 0.0f, bv = 0.0f;
        if (lane < rows) {
            const uint16_t ar = ld_u16_pdl(static_cast<const uint16_t*>(a_proj) + (t0 + lane) * NV + hv);
            const uint16_t br = ld_u16_pdl(static_cast<const uint16_t*>(b_proj) + (t0 + lane) * NV + hv);
            const float a_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(ar) : bf16_u16_to_f32(ar);
            const float b_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(br) : bf16_u16_to_f32(br);
            g_step = -__expf(alog_h) * softplus_f32(a_val + dtb_h);
            bv     = sigmoid_f32(b_val);
        }
        float run = g_step;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, run, off);
            if (lane >= off) run += up;
        }
        g_cum[warp][lane] = run;
        b_s[warp][lane]   = bv;
        if (lane < rows) {
            lg_out[(t0 + lane) * NV + hv]   = run;
            beta_out[(t0 + lane) * NV + hv] = bv;
        }
    }

    // 2. Single-pass 4-warp parallel Conv1D + SiLU + L2-norm for shared Q & K (2x less DRAM & ALU!)
    {
        const int d4   = lane * 4;
        const int c8   = lane >> 1;
        const int sub4 = (lane & 1) * 4;
        float cw_q4[4][4], cw_k4[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + d4 + j) * 4, cw_q4[j]);
            load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + d4 + j) * 4, cw_k4[j]);
        }
        auto read_hist4 = [&](int pos, int ch_off, float (&out)[4]) {
            if (pos < 0) {
                load4_bf16_pdl(conv_state, static_cast<size_t>(pos + 3) * CH + ch_off, out);
            } else {
                load4_bf16_pdl(qkv, static_cast<size_t>(pos) * CH + ch_off, out);
            }
        };
        const int r_begin = warp * 8;
        const int r_end   = imin(r_begin + 8, rows);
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
            load4_bf16_pdl(qkv, static_cast<size_t>(t0 + r) * CH + q_base + d4, qn);
            load4_bf16_pdl(qkv, static_cast<size_t>(t0 + r) * CH + k_base + d4, kn);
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
            const int dst_col = gdn_swz_c8(r, c8) + sub4;
            store4_typed(&Q_s[r][0], Q4_DTYPE_F16, dst_col, qc);
            store4_typed(&K_s[r][0], Q4_DTYPE_F16, dst_col, kc);
            store4_typed(q_out, Q4_DTYPE_F16, (static_cast<size_t>(t0 + r) * NK + hk) * DK + d4, qc);
            store4_typed(k_out, Q4_DTYPE_F16, (static_cast<size_t>(t0 + r) * NK + hk) * DK + d4, kc);
        }
        for (int r = imax(r_begin, rows); r < r_begin + 8; ++r) {
            const int dst_col = gdn_swz_c8(r, c8) + sub4;
            *reinterpret_cast<uint2*>(&Q_s[r][dst_col]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&K_s[r][dst_col]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 3. Single-pass Q@K^T (warps 0..1) and K@K^T (warps 2..3), emitting BOTH hv0 and hv1 from same acc!
    const size_t mat_base0 = (static_cast<size_t>(chunk) * NV + hv0) * C * C;
    const size_t mat_base1 = (static_cast<size_t>(chunk) * NV + hv1) * C * C;
    {
        constexpr float LOG2E = 1.4426950408889634f;
        const int is_kk = warp >> 1;   // 0 = Q@K^T, 1 = K@K^T
        const int r_blk = warp & 1;    // 0 = rows 0..15, 1 = rows 16..31
        const int g     = lane >> 2;
        const int t     = lane & 3;

        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

        const half (*LHS_s)[DK] = is_kk ? K_s : Q_s;
        const int r_ld = r_blk * 16 + (lane & 15);
        const int c8_l = lane >> 4;
#pragma unroll
        for (int dd8 = 0; dd8 < 16; dd8 += 2) {
            uint32_t af[4];
            ldmatrix4(af, &LHS_s[r_ld][gdn_swz_c8(r_ld, dd8 + c8_l)]);
            const int r_k0 = lane & 15;
            uint32_t bk0[4];
            ldmatrix4(bk0, &K_s[r_k0][gdn_swz_c8(r_k0, dd8 + c8_l)]);
            const uint32_t b0[2] = {bk0[0], bk0[2]};
            const uint32_t b1[2] = {bk0[1], bk0[3]};
            mma_f16_m16n8k16(acc[0], af, b0);
            mma_f16_m16n8k16(acc[1], af, b1);
            if (r_blk == 1) {
                const int r_k1 = 16 + (lane & 15);
                uint32_t bk1[4];
                ldmatrix4(bk1, &K_s[r_k1][gdn_swz_c8(r_k1, dd8 + c8_l)]);
                const uint32_t b2[2] = {bk1[0], bk1[2]};
                const uint32_t b3[2] = {bk1[1], bk1[3]};
                mma_f16_m16n8k16(acc[2], af, b2);
                mma_f16_m16n8k16(acc[3], af, b3);
            }
        }

        const int i0 = r_blk * 16 + g;
        const int i1 = i0 + 8;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float gi0 = g_cum[p][i0], gi1 = g_cum[p][i1];
            const float bi0 = b_s[p][i0],   bi1 = b_s[p][i1];
            const size_t mat_base = p ? mat_base1 : mat_base0;
            float (*A_s)[C] = p ? A_s1 : A_s0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = j * 8 + 2 * t;
                const int c1 = c0 + 1;
                const float gj0 = g_cum[p][c0], gj1 = g_cum[p][c1];
                const bool ok00 = (i0 >= c0 && i0 < rows);
                const bool ok01 = (i0 >= c1 && i0 < rows);
                const bool ok10 = (i1 >= c0 && i1 < rows);
                const bool ok11 = (i1 >= c1 && i1 < rows);
                const float gd00 = ok00 ? ex2_approx_f32((gi0 - gj0) * LOG2E) : 0.0f;
                const float gd01 = ok01 ? ex2_approx_f32((gi0 - gj1) * LOG2E) : 0.0f;
                const float gd10 = ok10 ? ex2_approx_f32((gi1 - gj0) * LOG2E) : 0.0f;
                const float gd11 = ok11 ? ex2_approx_f32((gi1 - gj1) * LOG2E) : 0.0f;

                if (!is_kk) {
                    const half2 p0 = __floats2half2_rn(ok00 ? acc[j][0] * gd00 : 0.0f,
                                                       ok01 ? acc[j][1] * gd01 : 0.0f);
                    const half2 p1 = __floats2half2_rn(ok10 ? acc[j][2] * gd10 : 0.0f,
                                                       ok11 ? acc[j][3] * gd11 : 0.0f);
                    *reinterpret_cast<uint32_t*>(qkg_out + mat_base + i0 * C + c0) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(qkg_out + mat_base + i1 * C + c0) = *reinterpret_cast<const uint32_t*>(&p1);
                } else {
                    A_s[i0][c0] = (i0 > c0 && i0 < rows) ? (bi0 * gd00 * acc[j][0]) : ((i0 == c0) ? 1.0f : 0.0f);
                    A_s[i0][c1] = (i0 > c1 && i0 < rows) ? (bi0 * gd01 * acc[j][1]) : ((i0 == c1) ? 1.0f : 0.0f);
                    A_s[i1][c0] = (i1 > c0 && i1 < rows) ? (bi1 * gd10 * acc[j][2]) : ((i1 == c0) ? 1.0f : 0.0f);
                    A_s[i1][c1] = (i1 > c1 && i1 < rows) ? (bi1 * gd11 * acc[j][3]) : ((i1 == c1) ? 1.0f : 0.0f);
                }
            }
        }
    }
    __syncthreads();

    // 4. Parallel 2-head 32x32 unit lower-triangular inversion (ALL 4 warps active!):
    //    4a) Warps 0..1 invert A_s0's two 16x16 blocks; Warps 2..3 invert A_s1's two 16x16 blocks!
    //    4b) Warps 0 and 1 run the 2-MMA off-diagonal merge for hv0 and hv1 in parallel!
    {
        float (*A_my)[C] = (warp < 2) ? A_s0 : A_s1;
        const int b0 = (warp & 1) * 16;
        for (int i = 1; i < 16; ++i) {
            float inv_val = 0.0f;
            if (lane < i) {
                float sum = -A_my[b0 + i][b0 + lane];
                for (int km = lane + 1; km < i; ++km) {
                    sum = __fmaf_rn(-A_my[b0 + i][b0 + km], A_my[b0 + km][b0 + lane], sum);
                }
                inv_val = sum;
            }
            __syncwarp();
            if (lane < i) A_my[b0 + i][b0 + lane] = inv_val;
            __syncwarp();
        }
        __syncthreads();

        // Reuse dead Q_s SMEM for Ah[2][32][32] (4 KiB) + Th[2][32][32] (4 KiB) = 8 KiB
        half (*Ah0)[C] = reinterpret_cast<half (*)[C]>(smem);
        half (*Ah1)[C] = reinterpret_cast<half (*)[C]>(smem + 2048);
        half (*Th0)[C] = reinterpret_cast<half (*)[C]>(smem + 4096);
        half (*Th1)[C] = reinterpret_cast<half (*)[C]>(smem + 6144);
        for (int idx = tid; idx < C * C; idx += 128) {
            const int r = idx >> 5, c = idx & 31;
            Ah0[r][c] = __float2half_rn(A_s0[r][c]);
            Ah1[r][c] = __float2half_rn(A_s1[r][c]);
        }
        __syncthreads();

        if (warp < 2) {
            half (*Ah)[C] = warp ? Ah1 : Ah0;
            half (*Th)[C] = warp ? Th1 : Th0;
            const int g    = lane >> 2;
            const int t    = lane & 3;
            const int r_ld = lane & 15;
            const int c_ld = (lane >> 4) * 8;

            // Step 1: Th[16..31, 0..15] = D1 @ M10
            {
                float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                uint32_t af[4], bf[4];
                ldmatrix4(af, &Ah[16 + r_ld][16 + c_ld]);
                ldmatrix4_trans(bf, &Ah[16 + r_ld][c_ld]);
                const uint32_t b0m[2] = {bf[0], bf[1]};
                const uint32_t b1m[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(c0, af, b0m);
                mma_f16_m16n8k16(c1, af, b1m);
                const half2 p00 = __floats2half2_rn(c0[0], c0[1]);
                const half2 p01 = __floats2half2_rn(c1[0], c1[1]);
                const half2 p10 = __floats2half2_rn(c0[2], c0[3]);
                const half2 p11 = __floats2half2_rn(c1[2], c1[3]);
                *reinterpret_cast<uint32_t*>(&Th[16 + g][2 * t])         = *reinterpret_cast<const uint32_t*>(&p00);
                *reinterpret_cast<uint32_t*>(&Th[16 + g][8 + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p01);
                *reinterpret_cast<uint32_t*>(&Th[16 + g + 8][2 * t])     = *reinterpret_cast<const uint32_t*>(&p10);
                *reinterpret_cast<uint32_t*>(&Th[16 + g + 8][8 + 2 * t]) = *reinterpret_cast<const uint32_t*>(&p11);
            }
            __syncwarp();
            // Step 2: Ah[16..31, 0..15] = -(Th[16..31, 0..15] @ D0)
            {
                float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                uint32_t af[4], bf[4];
                ldmatrix4(af, &Th[16 + r_ld][c_ld]);
                ldmatrix4_trans(bf, &Ah[r_ld][c_ld]);
                const uint32_t b0m[2] = {bf[0], bf[1]};
                const uint32_t b1m[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(c0, af, b0m);
                mma_f16_m16n8k16(c1, af, b1m);
                const half2 p00 = __floats2half2_rn(-c0[0], -c0[1]);
                const half2 p01 = __floats2half2_rn(-c1[0], -c1[1]);
                const half2 p10 = __floats2half2_rn(-c0[2], -c0[3]);
                const half2 p11 = __floats2half2_rn(-c1[2], -c1[3]);
                *reinterpret_cast<uint32_t*>(&Ah[16 + g][2 * t])         = *reinterpret_cast<const uint32_t*>(&p00);
                *reinterpret_cast<uint32_t*>(&Ah[16 + g][8 + 2 * t])     = *reinterpret_cast<const uint32_t*>(&p01);
                *reinterpret_cast<uint32_t*>(&Ah[16 + g + 8][2 * t])     = *reinterpret_cast<const uint32_t*>(&p10);
                *reinterpret_cast<uint32_t*>(&Ah[16 + g + 8][8 + 2 * t]) = *reinterpret_cast<const uint32_t*>(&p11);
            }
        }
        __syncthreads();

        // 128 threads x 2 uint4 = exact 2 x (32x32) half matrix writes!
        const int r  = tid >> 2;
        const int c8 = (tid & 3) * 8;
        *reinterpret_cast<uint4*>(a_mat_out + mat_base0 + r * C + c8) = *reinterpret_cast<const uint4*>(&Ah0[r][c8]);
        *reinterpret_cast<uint4*>(a_mat_out + mat_base1 + r * C + c8) = *reinterpret_cast<const uint4*>(&Ah1[r][c8]);
    }
    pdl_launch();
}

// Stage 2: High-Occupancy C=32 FP16 MMA Chunked WY Scan (4 CTAs/head = 128 CTAs, 3 CTAs/SM = 1 single wave!)
//   - Chunk-ahead cp.async of Q_s[ch+1] + V_raw[ch+1] overlaps DRAM fetch across Phases 2..4 (0 extra barriers!)
//   - Coalesced uint4 stores for y_raw (100% cache-line utilization, stays L2-warm for epilogue!)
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
                __nv_bfloat16* __restrict__ y_raw,
                int T) {
    constexpr int C = 32, NK = Q4_GDN_NK, NV = Q4_GDN_NV, DK = Q4_GDN_DK, DV = Q4_GDN_DV;
    constexpr int CH = 2 * NK * DK + NV * DV;
    constexpr float LOG2E = 1.4426950408889634f;

    const int sp      = static_cast<int>(blockIdx.x);   // 0..3 -> dv0 = sp * 32
    const int hv      = static_cast<int>(blockIdx.y);   // 0..31
    const int hk      = hv >> 1;
    const int dv0     = sp * 32;
    const int nchunks = (T + C - 1) / C;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wd   = warp >> 1;   // 0..1 -> 16 DV cols each
    const int wk   = warp & 1;    // 0..1 -> 64 DK cols each

    // Dynamic SMEM (28,672 B) + Static SMEM (3,072 B) = 31,744 B -> EXACT 3 CTAs/SM on GB10!
    //   K_s[32][128]      f16 = 8,192 B  (XOR-swizzled c8 ^ (r & 7))
    //   Q_s[32][128]      f16 = 8,192 B  (XOR-swizzled; Q_s[0..15] reused as ks_final[32][32] f32 after Phase 1!)
    //   A_s[32][32]       f16 = 2,048 B
    //   QKg_s[32][32]     f16 = 2,048 B
    //   U_s[32][32]       f16 = 2,048 B  \_ combined 4,096 B = ks_buf[32][32] f32 during Phase 1!
    //   W_s[32][32]       f16 = 2,048 B  /
    //   Y_inter_s[32][32] f32 = 4,096 B  (also holds Y_bf16[32][32] = 2,048 B in Phase 3 for coalesced uint4 STG!)
    extern __shared__ __align__(128) uint8_t smem[];
    half          (*K_s)[DK]       = reinterpret_cast<half          (*)[DK]>(smem);
    half          (*Q_s)[DK]       = reinterpret_cast<half          (*)[DK]>(smem + 8192);
    half          (*A_s)[C]        = reinterpret_cast<half          (*)[C]>(smem + 16384);
    half          (*QKg_s)[C]      = reinterpret_cast<half          (*)[C]>(smem + 18432);
    half          (*U_s)[32]       = reinterpret_cast<half          (*)[32]>(smem + 20480);
    half          (*W_s)[32]       = reinterpret_cast<half          (*)[32]>(smem + 22528);
    float         (*Y_inter_s)[32] = reinterpret_cast<float         (*)[32]>(smem + 24576);
    __nv_bfloat16 (*Y_out_s)[32]   = reinterpret_cast<__nv_bfloat16 (*)[32]>(smem + 16384);  // aliases dead A_s in Phase 3!
    float         (*ks_buf)[32]    = reinterpret_cast<float         (*)[32]>(smem + 20480);  // aliases U_s + W_s during Phase 1
    float         (*ks_final)[32]  = reinterpret_cast<float         (*)[32]>(smem + 8192);   // aliases dead Q_s after Phase 1

    __shared__ float lg_s[C], b_s[C];
    __shared__ float cw_v[32][4];
    __shared__ __nv_bfloat16 V_raw[C + 3][32];  // 3 history taps [0..2] + 32 new tokens [3..34]

    const int v_base = 2 * NK * DK + hv * DV + dv0;
    if (tid < 32) {
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v[tid]);
    }

    // Load S_reg[8][4] (16 DV rows x 64 DK cols per warp in MMA C-fragment layout!)
    float S_reg[8][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
        const int d0 = dv0 + wd * 16 + g;
        const int c0 = wk * 64 + k8 * 8 + 2 * t;
        const float2 p0 = ld_ssm2<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(d0) * DK + c0);
        const float2 p1 = ld_ssm2<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(d0 + 8) * DK + c0);
        S_reg[k8][0] = p0.x; S_reg[k8][1] = p0.y;
        S_reg[k8][2] = p1.x; S_reg[k8][3] = p1.y;
    }

    pdl_wait();

    if (tid < 96) {
        const int tap = tid >> 5;
        const int d   = tid & 31;
        const uint16_t raw = ld_u16_pdl(conv_state + static_cast<size_t>(tap) * CH + v_base + d);
        V_raw[tap][d] = *reinterpret_cast<const __nv_bfloat16*>(&raw);
    }
    __syncthreads();

    const int vc_d  = tid & 31;
    const int vc_r0 = (tid >> 5) * 8;
    const float vc_w0 = cw_v[vc_d][0];
    const float vc_w1 = cw_v[vc_d][1];
    const float vc_w2 = cw_v[vc_d][2];
    const float vc_w3 = cw_v[vc_d][3];

    // Group 0 prologue cp.async for chunk 0: Q_s[32][128] + V_raw[3..34][32]
    {
        const int rows0 = imin(C, T);
#pragma unroll
        for (int i = tid; i < C * 16; i += 128) {
            const int r  = i >> 4;
            const int c8 = i & 15;
            const int col_swz = gdn_swz_c8(r, c8);
            const size_t qk_off = (static_cast<size_t>(imin(r, rows0 - 1)) * NK + hk) * DK + c8 * 8;
            cp16z(&Q_s[r][col_swz], q_in + qk_off, r < rows0);
        }
        {
            const int r  = tid >> 2;
            const int c8 = (tid & 3) * 8;
            cp16z(&V_raw[3 + r][c8], qkv + static_cast<size_t>(imin(r, rows0 - 1)) * CH + v_base + c8, r < rows0);
        }
        cp_commit();
    }

    for (int ch = 0; ch < nchunks; ++ch) {
        const int t0   = ch * C;
        const int rows = imin(C, T - t0);
        const size_t mat_base = (static_cast<size_t>(ch) * NV + hv) * C * C;

        // K_s[32][128] cp.async (Q_s & V_raw for chunk ch were already prefetched in chunk ch-1!)
#pragma unroll
        for (int i = tid; i < C * 16; i += 128) {
            const int r  = i >> 4;
            const int c8 = i & 15;
            const int col_swz = gdn_swz_c8(r, c8);
            const size_t qk_off = (static_cast<size_t>(t0 + imin(r, rows - 1)) * NK + hk) * DK + c8 * 8;
            cp16z(&K_s[r][col_swz], k_in + qk_off, r < rows);
        }
        cp_commit();

        // A_s[32][32] + QKg_s[32][32] cp.async (overlaps 100% with Phase 1 + V Conv1D!)
        {
            const int r  = tid >> 2;
            const int c8 = (tid & 3) * 8;
            cp16(&A_s[r][c8],   a_mat_in + mat_base + r * C + c8);
            cp16(&QKg_s[r][c8], qkg_in   + mat_base + r * C + c8);
        }
        cp_commit();

        if (tid < C) {
            lg_s[tid] = (tid < rows) ? ld_f32_pdl(lg_in   + (t0 + tid) * NV + hv) : 0.0f;
            b_s[tid]  = (tid < rows) ? ld_f32_pdl(beta_in + (t0 + tid) * NV + hv) : 0.0f;
        }

        // Wait until only (A_s, QKg_s) remains in flight -> Q_s, V_raw, K_s are all ready!
        cp_wait<1>();
        __syncthreads();

        // 4-warp parallel V Conv1D + SiLU in registers (8 steps/thread vs 64 serial steps!)
        float vc_reg[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = vc_r0 + k;
            const float x0 = __bfloat162float(V_raw[r + 0][vc_d]);
            const float x1 = __bfloat162float(V_raw[r + 1][vc_d]);
            const float x2 = __bfloat162float(V_raw[r + 2][vc_d]);
            const float x3 = __bfloat162float(V_raw[r + 3][vc_d]);
            vc_reg[k] = silu_f32(x0 * vc_w0 + x1 * vc_w1 + x2 * vc_w2 + x3 * vc_w3);
        }
        __nv_bfloat16 tail_v = __float2bfloat16_rn(0.0f);
        if (ch + 1 < nchunks && tid < 96) {
            tail_v = V_raw[C + (tid >> 5)][tid & 31];
        }

        // Phase 1: Register-direct S_reg @ K_s^T and S_reg @ Q_s^T via FP16 MMA (ZERO S_s SMEM roundtrip!)
        float ks_t[4][4] = {}, qs_t[4][4] = {};
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            const uint32_t a[4] = {
                gdn_pack_f16x2(S_reg[2 * k16][0],     S_reg[2 * k16][1]),
                gdn_pack_f16x2(S_reg[2 * k16][2],     S_reg[2 * k16][3]),
                gdn_pack_f16x2(S_reg[2 * k16 + 1][0], S_reg[2 * k16 + 1][1]),
                gdn_pack_f16x2(S_reg[2 * k16 + 1][2], S_reg[2 * k16 + 1][3])
            };
            const int kc8 = (wk * 64 + k16 * 16) >> 3;
#pragma unroll
            for (int c8 = 0; c8 < 4; ++c8) {
                const int rr = c8 * 8 + g;
                const int c0 = gdn_swz_c8(rr, kc8)     + 2 * t;
                const int c1 = gdn_swz_c8(rr, kc8 + 1) + 2 * t;
                const uint32_t kb[2] = {
                    *reinterpret_cast<const uint32_t*>(&K_s[rr][c0]),
                    *reinterpret_cast<const uint32_t*>(&K_s[rr][c1])
                };
                const uint32_t qb[2] = {
                    *reinterpret_cast<const uint32_t*>(&Q_s[rr][c0]),
                    *reinterpret_cast<const uint32_t*>(&Q_s[rr][c1])
                };
                mma_f16_m16n8k16(ks_t[c8], a, kb);
                mma_f16_m16n8k16(qs_t[c8], a, qb);
            }
        }

        if (wk == 0) {
            const int d0 = wd * 16 + g;
            const int d1 = d0 + 8;
#pragma unroll
            for (int c8 = 0; c8 < 4; ++c8) {
                const int r0 = c8 * 8 + 2 * t;
                ks_buf[r0][d0]        = ks_t[c8][0];
                ks_buf[r0 + 1][d0]    = ks_t[c8][1];
                ks_buf[r0][d1]        = ks_t[c8][2];
                ks_buf[r0 + 1][d1]    = ks_t[c8][3];
                Y_inter_s[r0][d0]     = qs_t[c8][0];
                Y_inter_s[r0 + 1][d0] = qs_t[c8][1];
                Y_inter_s[r0][d1]     = qs_t[c8][2];
                Y_inter_s[r0 + 1][d1] = qs_t[c8][3];
            }
        }
        __syncthreads();  // Q_s and V_raw are now dead; ks_buf/Y_inter_s from wk=0 are visible!

        if (ch + 1 < nchunks && tid < 96) {
            V_raw[tid >> 5][tid & 31] = tail_v;
        }
        if (wk == 1) {
            const int d0 = wd * 16 + g;
            const int d1 = d0 + 8;
#pragma unroll
            for (int c8 = 0; c8 < 4; ++c8) {
                const int r0 = c8 * 8 + 2 * t;
                const float ge0 = (r0 < rows)     ? ex2_approx_f32(lg_s[r0]     * LOG2E) : 0.0f;
                const float ge1 = (r0 + 1 < rows) ? ex2_approx_f32(lg_s[r0 + 1] * LOG2E) : 0.0f;
                ks_final[r0][d0]      = (ks_buf[r0][d0]     + ks_t[c8][0]) * ge0;
                ks_final[r0 + 1][d0]  = (ks_buf[r0 + 1][d0] + ks_t[c8][1]) * ge1;
                ks_final[r0][d1]      = (ks_buf[r0][d1]     + ks_t[c8][2]) * ge0;
                ks_final[r0 + 1][d1]  = (ks_buf[r0 + 1][d1] + ks_t[c8][3]) * ge1;
                Y_inter_s[r0][d0]     = (Y_inter_s[r0][d0]     + qs_t[c8][0]) * ge0;
                Y_inter_s[r0 + 1][d0] = (Y_inter_s[r0 + 1][d0] + qs_t[c8][1]) * ge1;
                Y_inter_s[r0][d1]     = (Y_inter_s[r0][d1]     + qs_t[c8][2]) * ge0;
                Y_inter_s[r0 + 1][d1] = (Y_inter_s[r0 + 1][d1] + qs_t[c8][3]) * ge1;
            }
        }
        cp_wait<0>();  // A_s and QKg_s are now ready!
        __syncthreads();

        // Form W_s[32][32] = beta * (v_conv - exp(g) * (K @ S^T))
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = vc_r0 + k;
            const float val = (r < rows) ? (b_s[r] * (vc_reg[k] - ks_final[r][vc_d])) : 0.0f;
            W_s[r][vc_d] = __float2half_rn(val);
        }
        __syncthreads();

        // Q_s (ks_final) and V_raw[3..34] are now 100% dead: prefetch chunk ch+1 Q_s & V_raw across Phases 2..4!
        if (ch + 1 < nchunks) {
            const int t_nxt    = (ch + 1) * C;
            const int rows_nxt = imin(C, T - t_nxt);
#pragma unroll
            for (int i = tid; i < C * 16; i += 128) {
                const int r  = i >> 4;
                const int c8 = i & 15;
                const int col_swz = gdn_swz_c8(r, c8);
                const size_t qk_off = (static_cast<size_t>(t_nxt + imin(r, rows_nxt - 1)) * NK + hk) * DK + c8 * 8;
                cp16z(&Q_s[r][col_swz], q_in + qk_off, r < rows_nxt);
            }
            {
                const int r  = tid >> 2;
                const int c8 = (tid & 3) * 8;
                cp16z(&V_raw[3 + r][c8], qkv + static_cast<size_t>(t_nxt + imin(r, rows_nxt - 1)) * CH + v_base + c8, r < rows_nxt);
            }
            cp_commit();
        }

        // Phase 2: U_s[32][32] = A_s[32][32] @ W_s[32][32] (4 warps = 2x2 grid of 16x16 tiles!)
        {
            float u_acc[2][4] = {};
            const int r_base = wk * 16;
            const int d_base = wd * 16;
            const int r_ld   = lane & 15;
            const int c_ld   = (lane >> 4) * 8;
#pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                uint32_t af[4], bf[4];
                ldmatrix4(af, &A_s[r_base + r_ld][kk + c_ld]);
                ldmatrix4_trans(bf, &W_s[kk + r_ld][d_base + c_ld]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(u_acc[0], af, b0);
                mma_f16_m16n8k16(u_acc[1], af, b1);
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
        __syncthreads();  // A_s is now dead (reused as Y_out_s[32][32] bf16 below!); U_s ready!

        // Phase 3: Y_out = Y_inter_s + QKg_s[32][32] @ U_s[32][32] -> Y_out_s (coalesced uint4 STG!) + scale U_s -> W_s!
        const float g_end = lg_s[rows - 1];
        {
            float o_acc[2][4] = {};
            const int r_base = wk * 16;
            const int d_base = wd * 16;
            const int r_ld   = lane & 15;
            const int c_ld   = (lane >> 4) * 8;
#pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                uint32_t af[4], bf[4];
                ldmatrix4(af, &QKg_s[r_base + r_ld][kk + c_ld]);
                ldmatrix4_trans(bf, &U_s[kk + r_ld][d_base + c_ld]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(o_acc[0], af, b0);
                mma_f16_m16n8k16(o_acc[1], af, b1);
            }
            const int r0 = r_base + g;
            const int r1 = r0 + 8;
            const int c0 = d_base + 2 * t;
            const int c1 = c0 + 8;
            const __nv_bfloat162 y00 = __floats2bfloat162_rn(Y_inter_s[r0][c0] + o_acc[0][0],
                                                             Y_inter_s[r0][c0 + 1] + o_acc[0][1]);
            const __nv_bfloat162 y01 = __floats2bfloat162_rn(Y_inter_s[r0][c1] + o_acc[1][0],
                                                             Y_inter_s[r0][c1 + 1] + o_acc[1][1]);
            const __nv_bfloat162 y10 = __floats2bfloat162_rn(Y_inter_s[r1][c0] + o_acc[0][2],
                                                             Y_inter_s[r1][c0 + 1] + o_acc[0][3]);
            const __nv_bfloat162 y11 = __floats2bfloat162_rn(Y_inter_s[r1][c1] + o_acc[1][2],
                                                             Y_inter_s[r1][c1 + 1] + o_acc[1][3]);
            *reinterpret_cast<uint32_t*>(&Y_out_s[r0][c0]) = *reinterpret_cast<const uint32_t*>(&y00);
            *reinterpret_cast<uint32_t*>(&Y_out_s[r0][c1]) = *reinterpret_cast<const uint32_t*>(&y01);
            *reinterpret_cast<uint32_t*>(&Y_out_s[r1][c0]) = *reinterpret_cast<const uint32_t*>(&y10);
            *reinterpret_cast<uint32_t*>(&Y_out_s[r1][c1]) = *reinterpret_cast<const uint32_t*>(&y11);

            // Scale U_s rows by exp(g_end - lg_s[r]) into free W_s[32][32]
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = vc_r0 + k;
                const float sc = (r < rows) ? ex2_approx_f32((g_end - lg_s[r]) * LOG2E) : 0.0f;
                W_s[r][vc_d] = __float2half_rn(__half2float(U_s[r][vc_d]) * sc);
            }
        }
        __syncthreads();

        // Coalesced 128-bit STG of Y_out_s[32][32] (4 consecutive threads write 1 full 64B contiguous row!)
        {
            const int yr = tid >> 2;
            const int yc = (tid & 3) * 8;
            if (yr < rows) {
                *reinterpret_cast<uint4*>(y_raw + static_cast<size_t>(t0 + yr) * (NV * DV) + hv * DV + dv0 + yc) =
                    *reinterpret_cast<const uint4*>(&Y_out_s[yr][yc]);
            }
        }

        // Phase 4: State update S_reg = exp(g_end)*S_reg + W_s^T[16 x 32] @ K_s[32 x 64] via FP16 MMA!
        const float dec_end = ex2_approx_f32(g_end * LOG2E);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            S_reg[k8][0] *= dec_end; S_reg[k8][1] *= dec_end;
            S_reg[k8][2] *= dec_end; S_reg[k8][3] *= dec_end;
        }
        const int r_ld = lane & 15;
        const int c8_l = lane >> 4;
#pragma unroll
        for (int c0 = 0; c0 < C; c0 += 16) {
            uint32_t af[4];
            const int ar = c0 + (lane & 7) + ((lane >> 4) & 1) * 8;
            const int ac = wd * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix4_trans(af, &W_s[ar][ac]);
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t bf[4];
                const int rk = c0 + r_ld;
                const int kc8 = ((wk * 64 + k16 * 16) >> 3) + c8_l;
                ldmatrix4_trans(bf, &K_s[rk][gdn_swz_c8(rk, kc8)]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(S_reg[k16 * 2 + 0], af, b0);
                mma_f16_m16n8k16(S_reg[k16 * 2 + 1], af, b1);
            }
        }
        if (ch + 1 < nchunks) __syncthreads();
    }

    // Store final S_reg out to ssm_state (FP32, FP16, or BF16)
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
        const int d0 = dv0 + wd * 16 + g;
        const int c0 = wk * 64 + k8 * 8 + 2 * t;
        st_ssm2<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(d0) * DK + c0,     S_reg[k8][0], S_reg[k8][1]);
        st_ssm2<SSM_FMT>(ssm_state, s_head_base + static_cast<size_t>(d0 + 8) * DK + c0, S_reg[k8][2], S_reg[k8][3]);
    }
    pdl_launch();
}

// Race-free Conv1D state writeback for WY prefill (handles ANY T >= 1, including T < 3).
// Runs after k_gdn_wy_k2 finishes reading conv_state; each thread owns 1 channel of 8192.
__global__ void __launch_bounds__(256)
k_gdn_wy_conv_shift(const __nv_bfloat16* __restrict__ qkv,
                    __nv_bfloat16* __restrict__ conv_state,
                    int T) {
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
    pdl_launch();
}

// Fused GDN Prefill Epilogue: RMSNorm(y) * gate(z) + suh_o * H_128 -> MXFP8
// Default: SiLU(z); when Q4_FLAG_GDN_SIGMOID_GATE (bit 17) is set: Qwen4 sigmoid(z).
template <bool SIGMOID_GATE>
__global__ void __launch_bounds__(128)
k_gdn_wy_epilogue_mxfp8(const __nv_bfloat16* __restrict__ y_raw,
                        const __nv_bfloat16* __restrict__ z,
                        const __nv_bfloat16* __restrict__ norm_w,
                        const half* __restrict__ suh_o,
                        uint8_t* __restrict__ mx_fp8,
                        uint8_t* __restrict__ mx_sc,
                        int T, float eps) {
    const int head_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total = T * Q4_GDN_NV;
    if (head_idx >= total) return;

    const int row = head_idx / Q4_GDN_NV;
    const int hv  = head_idx % Q4_GDN_NV;
    const size_t off = static_cast<size_t>(head_idx) * 128 + 4 * lane;

    float yv[4], zv[4], nw[4], su[4];
    load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);
    load4_typed(suh_o, Q4_DTYPE_F16, static_cast<size_t>(hv) * 128 + 4 * lane, su);
    pdl_wait();
    load4_bf16_pdl(z, off, zv);
    load4_bf16_pdl(y_raw, off, yv);

    float ss = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g_val = SIGMOID_GATE ? sigmoid_f32(zv[j]) : silu_f32(zv[j]);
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
    *reinterpret_cast<uint32_t*>(mx_fp8 + off) = pack4_e4m3(yv[0], yv[1], yv[2], yv[3], inv_q);
    if ((lane & 7) == 0) {
        mx_sc[static_cast<size_t>(row) * (Q4_GDN_NV * 4) + hv * 4 + (lane >> 3)] = sc;
    }
    pdl_launch();
}

template <int SSM_FMT>
static int32_t dispatch_gdn_decode_pass1(const Q4GdnDecodeDesc* d, Q4Stream stream) {
    if (d->m == 1 && !(d->flags & Q4_FLAG_REPLAY_SSM)) {
        const dim3 grid1(3, Q4_GDN_NV, 1);
        return launch_kernel(k_gdn_decode_ssm_m1<SSM_FMT>, grid1, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                             static_cast<const __nv_bfloat16*>(d->conv_w),
                             static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                             static_cast<const __nv_bfloat16*>(d->conv_state),
                             d->ssm_state,
                             static_cast<__nv_bfloat16*>(d->y),
                             d->ab_dtype, d->flags);
    }
    // Pass 1a: 48-CTA single-pass Q/K/V Conv1D + L2-norm + decay/beta -> L2-resident scratch
    const dim3 grid_prep(Q4_GDN_NK + Q4_GDN_NV, 1, 1);  // 48 CTAs = exact 1.00 wave on GB10!
    int32_t rc = launch_kernel(k_gdn_decode_prep, grid_prep, dim3(128), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                               static_cast<const __nv_bfloat16*>(d->conv_w),
                               static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                               static_cast<const __nv_bfloat16*>(d->conv_state),
                               d->m, d->ab_dtype);
    if (rc != Q4_OK) return rc;

    // Pass 1b: 512-CTA (ROWS_PER_WARP=2) zero-SMEM, zero-barrier 2-row parallel-butterfly ReplaySSM!
    const dim3 grid1(16, Q4_GDN_NV, 1);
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
                                  __nv_bfloat16* y_tmp, Q4Stream stream) {
    const dim3 grid2(4, Q4_GDN_NV, 1);
    constexpr size_t smem_k2 = 28672;  // 28 KiB dynamic + 3,072 B static = 31,744 B -> 3 CTAs/SM!
    return launch_kernel(k_gdn_wy_k2_c32<SSM_FMT>, grid2, dim3(128), smem_k2, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->qkv),
                         static_cast<const __nv_bfloat16*>(d->conv_w),
                         static_cast<const __nv_bfloat16*>(d->conv_state),
                         q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf,
                         d->ssm_state, y_tmp, d->t);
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

    int32_t rc;
    if (ssm_fp16)      rc = dispatch_gdn_decode_pass1<GDN_SSM_F16>(d, stream);
    else if (ssm_bf16) rc = dispatch_gdn_decode_pass1<GDN_SSM_BF16>(d, stream);
    else               rc = dispatch_gdn_decode_pass1<GDN_SSM_F32>(d, stream);
    if (rc != Q4_OK) return rc;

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

    const size_t T = static_cast<size_t>(d->t);
    const size_t nchunks = (T + 31) / 32;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };

    uint8_t* ws = static_cast<uint8_t*>(d->workspace);
    half* q_buf    = reinterpret_cast<half*>(ws); ws += align256(T * Q4_GDN_NK * Q4_GDN_DK * sizeof(half));
    half* k_buf    = reinterpret_cast<half*>(ws); ws += align256(T * Q4_GDN_NK * Q4_GDN_DK * sizeof(half));
    half* a_buf    = reinterpret_cast<half*>(ws); ws += align256(nchunks * Q4_GDN_NV * 32 * 32 * sizeof(half));
    half* qkg_buf  = reinterpret_cast<half*>(ws); ws += align256(nchunks * Q4_GDN_NV * 32 * 32 * sizeof(half));
    float* lg_buf  = reinterpret_cast<float*>(ws); ws += align256(T * Q4_GDN_NV * sizeof(float));
    float* b_buf   = reinterpret_cast<float*>(ws); ws += align256(T * Q4_GDN_NV * sizeof(float));
    __nv_bfloat16* y_tmp = d->y ? static_cast<__nv_bfloat16*>(d->y) : reinterpret_cast<__nv_bfloat16*>(ws);

    const dim3 grid1(static_cast<unsigned>(nchunks), Q4_GDN_NK, 1);
    int32_t rc = launch_kernel(k_gdn_wy_k1_c32, grid1, dim3(128), 24576, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                               static_cast<const __nv_bfloat16*>(d->conv_w),
                               static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                               static_cast<const __nv_bfloat16*>(d->conv_state),
                               q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, d->t, d->ab_dtype);
    if (rc != Q4_OK) return rc;

    if (ssm_fp16)      rc = dispatch_gdn_wy_k2<GDN_SSM_F16>(d, q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, y_tmp, stream);
    else if (ssm_bf16) rc = dispatch_gdn_wy_k2<GDN_SSM_BF16>(d, q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, y_tmp, stream);
    else               rc = dispatch_gdn_wy_k2<GDN_SSM_F32>(d, q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, y_tmp, stream);
    if (rc != Q4_OK) return rc;

    // Race-free Conv1D state shift (32 CTAs x 256 threads = 8192 channels, handles any T >= 1)
    constexpr int CH = 2 * Q4_GDN_NK * Q4_GDN_DK + Q4_GDN_NV * Q4_GDN_DV;
    const dim3 grid_conv(static_cast<unsigned>((CH + 255) / 256), 1, 1);
    rc = launch_kernel(k_gdn_wy_conv_shift, grid_conv, dim3(256), 0, stream, d->flags,
                       static_cast<const __nv_bfloat16*>(d->qkv),
                       static_cast<__nv_bfloat16*>(d->conv_state), d->t);
    if (rc != Q4_OK) return rc;

    const dim3 grid3(static_cast<unsigned>((d->t * Q4_GDN_NV + 3) / 4), 1, 1);
    const bool use_sigmoid = (d->flags & Q4_FLAG_GDN_SIGMOID_GATE) != 0u;
    if ((d->flags & Q4_FLAG_FUSED_MXFP8_OUT) && d->suh_o && d->mx_fp8 && d->mx_sc) {
        if (use_sigmoid) {
            return launch_kernel(k_gdn_wy_epilogue_mxfp8<true>, grid3, dim3(128), 0, stream, d->flags,
                                 y_tmp, static_cast<const __nv_bfloat16*>(d->z),
                                 static_cast<const __nv_bfloat16*>(d->norm_w),
                                 static_cast<const half*>(d->suh_o),
                                 static_cast<uint8_t*>(d->mx_fp8), static_cast<uint8_t*>(d->mx_sc),
                                 d->t, d->eps);
        }
        return launch_kernel(k_gdn_wy_epilogue_mxfp8<false>, grid3, dim3(128), 0, stream, d->flags,
                             y_tmp, static_cast<const __nv_bfloat16*>(d->z),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             static_cast<const half*>(d->suh_o),
                             static_cast<uint8_t*>(d->mx_fp8), static_cast<uint8_t*>(d->mx_sc),
                             d->t, d->eps);
    }
    if (use_sigmoid) {
        return launch_kernel(k_gdn_rmsnorm_gate<true>, grid3, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->z),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             y_tmp,
                             static_cast<const __nv_bfloat16*>(nullptr),
                             static_cast<__nv_bfloat16*>(nullptr),
                             d->t, Q4_GDN_NV, d->eps);
    }
    return launch_kernel(k_gdn_rmsnorm_gate<false>, grid3, dim3(128), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->z),
                         static_cast<const __nv_bfloat16*>(d->norm_w),
                         y_tmp,
                         static_cast<const __nv_bfloat16*>(nullptr),
                         static_cast<__nv_bfloat16*>(nullptr),
                         d->t, Q4_GDN_NV, d->eps);
}

}  // extern "C"
