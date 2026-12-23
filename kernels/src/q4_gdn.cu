#include "q4_common.cuh"

namespace q4 {

constexpr uint32_t Q4_FLAG_GDN_SIGMOID_GATE = (1u << 17);

// ============================================================================
// 4A. Fused Single-Launch GDN Decode & Multi-Row ReplaySSM Verify (M=1..16)
//
// Qwen4-35B-A3B GDN: NK=16, NV=32, DK=128, DV=128, CONV_K=4.
// Grid: (4, 32) = 128 CTAs (each CTA owns 32 DV-rows of 1 V-head).
// Block: 128 threads (4 warps; each warp owns 8 DV-rows; each lane holds 4 DK-elems!).
// State S[hv, dv, dk] (32 floats/thread) stays 100% in registers across all M verify rows!
//   - Streams S in ONCE with float4 L2::evict_first
//   - Loops over r = 0..M-1: conv1d + SiLU + L2-norm(Q,K) + decay + beta + delta-rule
//   - Computes exact RMSNorm(y) * SiLU(z) via L2 subgroup exchange (or 1-head 4-split atomic-free norm)
//   - Snapshots S to ssm_commit at commit_len-1 if Q4_FLAG_REPLAY_SSM
//   - Streams S out ONCE with st.global.cs.v4.f32
// ============================================================================

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

// Pass 1 for decode/verify: fused conv1d + SiLU + L2-norm + state update + y_raw [M, 32, 128]
// Wait: we can fuse the RMSNorm across all 128 DV-elements directly if 1 CTA owns all 128 DV-rows?
// Let's check: 1 CTA/head = 32 CTAs (underutilizes 48 SMs!). 4 CTAs/head = 128 CTAs (2.67 waves on 48 SMs)!
// With 4 CTAs/head (32 DV-rows/CTA) and 1-CTA-per-row RMSNorm*SiLU epilogue OR L2 sub-sum sync,
// wait: 128 CTAs with tiny 32-head post-norm (1 launch of 32*M warps = ~2 us) OR in-kernel 4-CTA L2 sync!
// Wait: with 4 CTAs/head and in-kernel L2 sub-sum sync, ZERO extra launches! Let's check if 128 CTAs fits
// concurrently on 48 SMs: 48 SMs * 3 CTAs/SM = 144 resident CTAs >= 128! Wait: if a user runs M=16 in a
// graph alongside other work, spinlocks across CTAs can deadlock if occupancy drops!
// Safe & fast design:
//   - Pass 1 (`k_gdn_decode_ssm`): 128 CTAs (4 splits x 32 heads), 128 threads, ZERO spinlocks,
//     streams 62.9 MiB S once at >220 GB/s, computes raw delta-net output into y[M, 4096] (BF16).
//   - Pass 2 (`k_gdn_rmsnorm_gate`): PDL-chained 32*M warps (1 warp per 128-dim head, 4 elems/lane,
//     0 SMEM, 0 barriers, ~2.5 us!), reads y + z + norm_w -> writes final gated y!
//   Total overhead of Pass 2 with PDL: <2.5 us (0.07 ms across 30 layers), 100% deadlock-free!

// Interleaved Read-Compute-Write M=1 GDN Decode (3 splits x 32 heads = 96 CTAs = exact 2.00 waves on 48 SMs!)
//   - Double-buffers only 2 float4 rows (8 state regs vs 24 -> high occupancy, 0 B spills)
//   - Pipelines ld_f4_evict(d+1) with compute(d) + st_cs_f4(d) to overlap LPDDR5X reads & writes
//   - Half the duplicate Conv1D/L2-norm work vs SPLITS=6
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

__global__ void __launch_bounds__(128, 6)
k_gdn_decode_ssm_m1(const __nv_bfloat16* __restrict__ qkv,
                    const void* __restrict__ a_proj,
                    const void* __restrict__ b_proj,
                    const __nv_bfloat16* __restrict__ conv_w,
                    const float* __restrict__ a_log,
                    const float* __restrict__ dt_bias,
                    const __nv_bfloat16* __restrict__ conv_state,
                    float* __restrict__ ssm_state,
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
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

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
        const float* p0 = ssm_state + s_head_base + static_cast<size_t>(dv0) * DK + dk_col;
        s_cur = (flags & Q4_FLAG_EVICT_FIRST) ? ld_f4_evict(p0, pol) : __ldg(reinterpret_cast<const float4*>(p0));
    }
    if (dv1 < dv_end) {
        const float* p1 = ssm_state + s_head_base + static_cast<size_t>(dv1) * DK + dk_col;
        s_nxt = (flags & Q4_FLAG_EVICT_FIRST) ? ld_f4_evict(p1, pol) : __ldg(reinterpret_cast<const float4*>(p1));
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
            const float* pf_ptr = ssm_state + s_head_base + static_cast<size_t>(dv_pf) * DK + dk_col;
            s_pf = (flags & Q4_FLAG_EVICT_FIRST) ? ld_f4_evict(pf_ptr, pol)
                                                 : __ldg(reinterpret_cast<const float4*>(pf_ptr));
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
        st_cs_f4(reinterpret_cast<float4*>(ssm_state + s_head_base + static_cast<size_t>(dv) * DK + dk_col), s_cur);

        s_cur = s_nxt;
        s_nxt = s_pf;
    }

    __syncthreads();
    pdl_launch();
}

// Atomic-free 128-CTA (4 splits x 32 V-heads, exact 32 DV-rows/CTA = 8 rows/warp!) GDN verify/ReplaySSM:
//   - Zero dv < dv_end branch divergence, 33% less duplicate Conv1D/L2-norm across M=2..16 verify rows!
//   - Register-resident 3-tap conv_state (read-only here; shifted race-free in k_gdn_rmsnorm_gate!) + 8 DV-rows/warp -> 0 B spills
//   - Streams S in ONCE (evict_first) and out ONCE (st.global.cs.v4), PDL-chaining directly into k_gdn_rmsnorm_gate!
__global__ void __launch_bounds__(128, 3)
k_gdn_decode_ssm(const __nv_bfloat16* __restrict__ qkv,
                 const void* __restrict__ a_proj,
                 const void* __restrict__ b_proj,
                 const __nv_bfloat16* __restrict__ conv_w,
                 const float* __restrict__ a_log,
                 const float* __restrict__ dt_bias,
                 const __nv_bfloat16* __restrict__ conv_state,
                 float* __restrict__ ssm_state,
                 float* __restrict__ ssm_commit,
                 __nv_bfloat16* __restrict__ y_raw,
                 int m, int commit_len, int ab_dtype, uint32_t flags) {
    constexpr int NK = Q4_GDN_NK;   // 16
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192

    const int sp   = static_cast<int>(blockIdx.x);   // 0..3
    const int hv   = static_cast<int>(blockIdx.y);   // 0..31
    const int hk   = hv >> 1;                        // 0..15

    const int tid  = static_cast<int>(threadIdx.x);  // 0..127
    const int warp = tid >> 5;                       // 0..3
    const int lane = tid & 31;                       // 0..31 -> 4 DK-elems/lane
    const int dk_col = lane * 4;

    const int dv_start = sp * 32;                    // exact 32 rows/CTA = 8 rows/warp

    __shared__ __align__(16) float q_s[2][DK];
    __shared__ __align__(16) float k_s[2][DK];
    __shared__ __align__(16) float v_s[2][DV];
    __shared__ float wq_sq[2][4], wk_sq[2][4];

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

    // State-first PDL: stream 8 x float4 of S[hv, dv, dk] BEFORE waiting!
    float s_reg[8][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        const int dv = dv_start + warp + d * 4;
        const float* sp_ptr = ssm_state + s_head_base + static_cast<size_t>(dv) * DK + dk_col;
        const float4 u = (flags & Q4_FLAG_EVICT_FIRST) ? ld_f4_evict(sp_ptr, pol)
                                                       : __ldg(reinterpret_cast<const float4*>(sp_ptr));
        s_reg[d][0] = u.x; s_reg[d][1] = u.y; s_reg[d][2] = u.z; s_reg[d][3] = u.w;
    }

    pdl_wait();

    // Thread-private 3-tap conv_state in registers (128 threads = exact 1 elem/thread for Q, K, V!)
    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const int v_base = 2 * NK * DK + hv * DV;

    float cq0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + q_base + tid));
    float cq1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + q_base + tid));
    float cq2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + q_base + tid));
    float ck0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + k_base + tid));
    float ck1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + k_base + tid));
    float ck2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + k_base + tid));
    float cv0 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(0) * CH + v_base + tid));
    float cv1 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(1) * CH + v_base + tid));
    float cv2 = bf16_u16_to_f32(ld_u16_pdl(conv_state + static_cast<size_t>(2) * CH + v_base + tid));
    float cw_q[4], cw_k[4], cw_v[4];
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + tid) * 4, cw_q);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + tid) * 4, cw_k);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = __ldg(a_log + hv);
    const float dtb_h  = __ldg(dt_bias + hv);
    const float q_scale = rsqrtf(static_cast<float>(DK));  // 1 / sqrt(128)

    for (int r = 0; r < m; ++r) {
        const int buf = r & 1;
        // 1. Depthwise Conv1D (k=4) + SiLU + L2-norm on Q, K, V
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(r) * CH;
        const uint16_t qr16 = ld_u16_pdl(row_qkv + q_base + tid);
        const uint16_t kr16 = ld_u16_pdl(row_qkv + k_base + tid);
        const uint16_t vr16 = ld_u16_pdl(row_qkv + v_base + tid);
        const float q_new = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&qr16));
        const float k_new = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kr16));
        const float v_new = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vr16));

        const float qc = silu_f32(cq0 * cw_q[0] + cq1 * cw_q[1] + cq2 * cw_q[2] + q_new * cw_q[3]);
        const float kc = silu_f32(ck0 * cw_k[0] + ck1 * cw_k[1] + ck2 * cw_k[2] + k_new * cw_k[3]);
        const float vc = silu_f32(cv0 * cw_v[0] + cv1 * cw_v[1] + cv2 * cw_v[2] + v_new * cw_v[3]);

        cq0 = cq1; cq1 = cq2; cq2 = q_new;
        ck0 = ck1; ck1 = ck2; ck2 = k_new;
        cv0 = cv1; cv1 = cv2; cv2 = v_new;
        v_s[buf][tid] = vc;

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
        q_s[buf][tid] = qc * q_inv;
        k_s[buf][tid] = kc * k_inv;
        __syncthreads();

        // 2. Decay exp(g) and beta = sigmoid(b)
        const uint16_t ar16 = ld_u16_pdl(static_cast<const uint16_t*>(a_proj) + r * NV + hv);
        const uint16_t br16 = ld_u16_pdl(static_cast<const uint16_t*>(b_proj) + r * NV + hv);
        const float a_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(ar16) : bf16_u16_to_f32(ar16);
        const float b_val = (ab_dtype == Q4_DTYPE_F16) ? f16_u16_to_f32(br16) : bf16_u16_to_f32(br16);
        const float decay = __expf(-__expf(alog_h) * softplus_f32(a_val + dtb_h));
        const float beta  = sigmoid_f32(b_val);

        // 3. Delta-rule state update & readout in registers (all 48 SMs active, ZERO atomics!)
        const float4 q4 = *reinterpret_cast<const float4*>(q_s[buf] + dk_col);
        const float4 k4 = *reinterpret_cast<const float4*>(k_s[buf] + dk_col);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dv = dv_start + warp + d * 4;
            s_reg[d][0] *= decay; s_reg[d][1] *= decay;
            s_reg[d][2] *= decay; s_reg[d][3] *= decay;

            float pred = s_reg[d][0] * k4.x + s_reg[d][1] * k4.y + s_reg[d][2] * k4.z + s_reg[d][3] * k4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

            const float delta = beta * (v_s[buf][dv] - pred);
            s_reg[d][0] = __fmaf_rn(delta, k4.x, s_reg[d][0]);
            s_reg[d][1] = __fmaf_rn(delta, k4.y, s_reg[d][1]);
            s_reg[d][2] = __fmaf_rn(delta, k4.z, s_reg[d][2]);
            s_reg[d][3] = __fmaf_rn(delta, k4.w, s_reg[d][3]);

            float out_v = s_reg[d][0] * q4.x + s_reg[d][1] * q4.y + s_reg[d][2] * q4.z + s_reg[d][3] * q4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

            if (lane == 0) {
                y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv] = __float2bfloat16_rn(out_v);
            }
        }

        // ReplaySSM: commit snapshot at commit_len - 1 if requested
        if ((flags & Q4_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int dv = dv_start + warp + d * 4;
                st_cs_f4(reinterpret_cast<float4*>(ssm_commit + s_head_base + static_cast<size_t>(dv) * DK + dk_col),
                         make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
            }
        }
    }

    // Stream final S out ONCE with non-allocating st.global.cs.v4.f32
    // (conv_state is shifted race-free in Pass 2 k_gdn_rmsnorm_gate after all CTAs finish!)
    if (!(flags & Q4_FLAG_REPLAY_SSM) || !ssm_commit) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dv = dv_start + warp + d * 4;
            st_cs_f4(reinterpret_cast<float4*>(ssm_state + s_head_base + static_cast<size_t>(dv) * DK + dk_col),
                     make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
        }
    }
    __syncthreads();
    pdl_launch();
}

// Pass 2: Fused per-head RMSNorm(y) * gate(z) + race-free decode conv_state shift!
// Default: SiLU(z); when Q4_FLAG_GDN_SIGMOID_GATE (bit 17) is set: Qwen4 sigmoid(z).
// Runs after all Pass-1 CTAs finish reading conv_state via pdl_wait(), eliminating all cross-CTA races!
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
// 4B. Prefill Chunked WY GDN Scan (C=64, FP16 m16n8k16 MMA + ldmatrix.x4(.trans))
//
// Stage 1 (`k_gdn_wy_k1`): Conv1D+SiLU+L2norm Q/K + chunked g/beta + triangular WY
//         factor A_inv[64,64] (FP16) & QKg[64,64] (FP16) per chunk.
// Stage 2 (`k_gdn_wy_k2`): 4 CTAs/head (32 DV-cols/CTA), FP16 MMA with ldmatrix.x4
//         and ldmatrix.x4.trans across all chunks, plus optional fused H_128 + suh_o
//         + MXFP8 quant straight for out_proj!
// ============================================================================

// Dynamic-SMEM implementation of k_gdn_wy_k1_dyn (48 KiB SMEM, 0 B spills)
__global__ void __launch_bounds__(128)
k_gdn_wy_k1_dyn(const __nv_bfloat16* __restrict__ qkv,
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
    constexpr int C = 64, NK = Q4_GDN_NK, NV = Q4_GDN_NV, DK = Q4_GDN_DK;
    constexpr int CH = 2 * NK * DK + NV * Q4_GDN_DV;

    const int chunk = static_cast<int>(blockIdx.x);
    const int hv = static_cast<int>(blockIdx.y);
    const int hk = hv >> 1;
    const int t0 = chunk * C;
    const int rows = imin(C, T - t0);
    pdl_wait();
    if (rows <= 0) {
        pdl_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Dynamic SMEM: Q_s[64][128] f16 (16 KiB) + K_s[64][128] f16 (16 KiB) + A_s[64][64] f32 (16 KiB) = 48 KiB!
    extern __shared__ __align__(128) uint8_t smem[];
    half (*Q_s)[DK] = reinterpret_cast<half (*)[DK]>(smem);
    half (*K_s)[DK] = reinterpret_cast<half (*)[DK]>(smem + 16384);
    float (*A_s)[C] = reinterpret_cast<float (*)[C]>(smem + 32768);
    __shared__ float g_cum[C], b_s[C];

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const float q_scale = rsqrtf(static_cast<float>(DK));

    // 1. Compute g_cum and beta for this chunk (threads 0..63)
    if (tid < C) {
        if (tid < rows) {
            float a_val, b_val;
            if (ab_dtype == Q4_DTYPE_F16) {
                a_val = __half2float(static_cast<const half*>(a_proj)[(t0 + tid) * NV + hv]);
                b_val = __half2float(static_cast<const half*>(b_proj)[(t0 + tid) * NV + hv]);
            } else {
                a_val = __bfloat162float(static_cast<const __nv_bfloat16*>(a_proj)[(t0 + tid) * NV + hv]);
                b_val = __bfloat162float(static_cast<const __nv_bfloat16*>(b_proj)[(t0 + tid) * NV + hv]);
            }
            const float g_step = -__expf(a_log[hv]) * softplus_f32(a_val + dt_bias[hv]);
            g_cum[tid] = g_step;
            b_s[tid] = sigmoid_f32(b_val);
        } else {
            g_cum[tid] = 0.0f;
            b_s[tid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float run = 0.0f;
        for (int r = 0; r < C; ++r) {
            run += g_cum[r];
            g_cum[r] = run;
            if (r < rows) {
                lg_out[(t0 + r) * NV + hv] = run;
                beta_out[(t0 + r) * NV + hv] = b_s[r];
            }
        }
    }

    // 2. Zero-barrier warp-parallel Conv1D + SiLU + L2-norm for Q and K!
    //    Each warp owns 16 rows (4 warps = 64 rows); each lane owns 4 DK-elements (32*4 = 128).
    //    Eliminates 128 CTA barriers -> 1 barrier total + 64-bit vectorized loads!
    {
        const int d4 = lane * 4;
        float cw_q4[4][4], cw_k4[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + d4 + j) * 4, cw_q4[j]);
            load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + d4 + j) * 4, cw_k4[j]);
        }
        auto read_hist4 = [&](int pos, int ch_off, float (&out)[4]) {
            if (pos < 0) {
                load4_typed(conv_state, Q4_DTYPE_BF16, static_cast<size_t>(pos + 3) * CH + ch_off, out);
            } else {
                load4_typed(qkv, Q4_DTYPE_BF16, static_cast<size_t>(pos) * CH + ch_off, out);
            }
        };
        const int r_begin = warp * 16;
        const int r_end   = imin(r_begin + 16, rows);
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
            load4_typed(qkv, Q4_DTYPE_BF16, static_cast<size_t>(t0 + r) * CH + q_base + d4, qn);
            load4_typed(qkv, Q4_DTYPE_BF16, static_cast<size_t>(t0 + r) * CH + k_base + d4, kn);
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
            store4_typed(&Q_s[r][0], Q4_DTYPE_F16, d4, qc);
            store4_typed(&K_s[r][0], Q4_DTYPE_F16, d4, kc);
            if ((hv & 1) == 0) {
                store4_typed(q_out, Q4_DTYPE_F16, (static_cast<size_t>(t0 + r) * NK + hk) * DK + d4, qc);
                store4_typed(k_out, Q4_DTYPE_F16, (static_cast<size_t>(t0 + r) * NK + hk) * DK + d4, kc);
            }
        }
        for (int r = imax(r_begin, rows); r < r_begin + 16; ++r) {
            *reinterpret_cast<uint2*>(&Q_s[r][d4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&K_s[r][d4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 3. Tensor-Core FP16 MMA for causal Q @ K^T and strict lower-triangular K @ K^T!
    //    Each warp owns 16 rows (warp*16..warp*16+15) x causal j16 <= warp (saves 50% FLOPs!).
    const size_t mat_base = (static_cast<size_t>(chunk) * NV + hv) * C * C;
    {
        constexpr float LOG2E = 1.4426950408889634f;
        const int g = lane >> 2;
        const int t = lane & 3;
        float qk_acc[8][4];
        float kk_acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { qk_acc[j][e] = 0.0f; kk_acc[j][e] = 0.0f; }
        }
        const int r_ld = warp * 16 + (lane & 15);
        const int c_ld = (lane >> 4) * 8;
        for (int dd = 0; dd < DK; dd += 16) {
            uint32_t aq[4], ak[4];
            ldmatrix4(aq, &Q_s[r_ld][dd + c_ld]);
            ldmatrix4(ak, &K_s[r_ld][dd + c_ld]);
#pragma unroll
            for (int j16 = 0; j16 < 4; ++j16) {
                if (j16 > warp) break;
                uint32_t bk[4];
                ldmatrix4(bk, &K_s[j16 * 16 + (lane & 15)][dd + c_ld]);
                const uint32_t b0[2] = {bk[0], bk[2]};
                const uint32_t b1[2] = {bk[1], bk[3]};
                mma_f16_m16n8k16(qk_acc[j16 * 2 + 0], aq, b0);
                mma_f16_m16n8k16(qk_acc[j16 * 2 + 1], aq, b1);
                mma_f16_m16n8k16(kk_acc[j16 * 2 + 0], ak, b0);
                mma_f16_m16n8k16(kk_acc[j16 * 2 + 1], ak, b1);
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

    // 4. Block-recursive unit lower-triangular inversion (I + M)^-1 -> a_mat_out:
    //    4a) 4 warps invert their 16x16 diagonal blocks in parallel (15 warp-only iters, 0 CTA barriers!)
    //    4b) Merge 16->32->64 using 4 Tensor Core FP16 MMAs (reusing dead Q_s/K_s SMEM)!
    //    Replaces 126 CTA barriers with 4 barriers + Tensor Core MMA!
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

        // Reuse dead Q_s/K_s SMEM [0..16384] for Ah[64][64] (8 KiB) and Th[64][64] (8 KiB)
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
                ldmatrix4(af, &lhs[lr + r_ld][lc + kb * 16 + c_ld]);
                ldmatrix4_trans(bf, &rhs[rr + kb * 16 + r_ld][rc + c_ld]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(c0, af, b0);
                mma_f16_m16n8k16(c1, af, b1);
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

        // Level 1 (16 -> 32): A10 = -(D1 @ M10) @ D0 and A32 = -(D3 @ M32) @ D2
        if (warp == 0) mma_16x16_store(Th, 16,  0, Ah, 16, 16, Ah, 16,  0, 1,  1.0f);
        if (warp == 1) mma_16x16_store(Th, 48, 32, Ah, 48, 48, Ah, 48, 32, 1,  1.0f);
        __syncthreads();
        if (warp == 0) mma_16x16_store(Ah, 16,  0, Th, 16,  0, Ah,  0,  0, 1, -1.0f);
        if (warp == 1) mma_16x16_store(Ah, 48, 32, Th, 48, 32, Ah, 32, 32, 1, -1.0f);
        __syncthreads();

        // Level 2 (32 -> 64): A[32..63, 0..31] = -(L_bot^-1 @ B) @ L_top^-1 (all 4 warps active!)
        const int wr = warp >> 1;
        const int wc = warp & 1;
        mma_16x16_store(Th, 32 + wr * 16, wc * 16, Ah, 32 + wr * 16, 32, Ah, 32, wc * 16, 2,  1.0f);
        __syncthreads();
        mma_16x16_store(Ah, 32 + wr * 16, wc * 16, Th, 32 + wr * 16,  0, Ah,  0, wc * 16, 2, -1.0f);
        __syncthreads();

        // Vectorized 16B write of Ah[64][64] -> a_mat_out
        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3, c8 = (i & 7) * 8;
            *reinterpret_cast<uint4*>(a_mat_out + mat_base + r * C + c8) = *reinterpret_cast<const uint4*>(&Ah[r][c8]);
        }
    }
    pdl_launch();
}

// Stage 2: FP16 m16n8k16 MMA + ldmatrix.x4(.trans) Chunked WY Recurrence Scan (4 CTAs/head = 128 CTAs!)
__global__ void __launch_bounds__(128, 2)
k_gdn_wy_k2(const __nv_bfloat16* __restrict__ qkv,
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
            int T) {
    constexpr int C = 64, NK = Q4_GDN_NK, NV = Q4_GDN_NV, DK = Q4_GDN_DK, DV = Q4_GDN_DV;
    constexpr int CH = 2 * NK * DK + NV * DV;

    const int sp = static_cast<int>(blockIdx.x);   // 0..3 -> dv0 = sp * 32
    const int hv = static_cast<int>(blockIdx.y);   // 0..31
    const int hk = hv >> 1;
    const int dv0 = sp * 32;
    const int nchunks = (T + C - 1) / C;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wd = warp >> 1;   // 0..1 -> 16 DV cols each
    const int wk = warp & 1;    // 0..1 -> 64 DK cols each

    // Dynamic SMEM:
    //   K_s[64][128] f16 = 16,384 B
    //   Q_s[64][128] f16 = 16,384 B
    //   A_s[64][64]  f16 =  8,192 B
    //   U_s[64][32]  f16 =  4,096 B
    //   W_s[64][32]  f16 =  4,096 B (used for W_mat and S_staging)
    // Total = 49,152 B (fits cleanly in 48 KiB!)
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
        load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v[tid]);
        for (int tap = 0; tap < 3; ++tap)
            vh[tap][tid] = __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + v_base + tid]);
    }

    // Load S_reg[8][4] (16 DV rows x 64 DK cols per warp in MMA C-fragment layout!)
    float S_reg[8][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
        const int d0 = dv0 + wd * 16 + g;
        const int c0 = wk * 64 + k8 * 8 + 2 * t;
        S_reg[k8][0] = ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0];
        S_reg[k8][1] = ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0 + 1];
        S_reg[k8][2] = ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0];
        S_reg[k8][3] = ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0 + 1];
    }
    pdl_wait();
    __syncthreads();

    for (int ch = 0; ch < nchunks; ++ch) {
        const int t0 = ch * C;
        const int rows = imin(C, T - t0);
        const size_t mat_base = (static_cast<size_t>(ch) * NV + hv) * C * C;

        if (tid < C) {
            lg_s[tid] = (tid < rows) ? lg_in[(t0 + tid) * NV + hv] : 0.0f;
            b_s[tid]  = (tid < rows) ? beta_in[(t0 + tid) * NV + hv] : 0.0f;
        }
        __syncthreads();

        // Load Q, K via cp.async + coalesced 128-thread V load into W_s[64][32], then SMEM Conv1D into U_s!
        for (int i = tid; i < C * (DK / 8); i += 128) {
            const int r = i >> 4;
            const int c8 = (i & 15) * 8;
            cp16z(&Q_s[r][c8], q_in + (static_cast<size_t>(t0 + imin(r, rows - 1)) * NK + hk) * DK + c8, r < rows);
            cp16z(&K_s[r][c8], k_in + (static_cast<size_t>(t0 + imin(r, rows - 1)) * NK + hk) * DK + c8, r < rows);
        }
        // Coalesced 128-thread load of V[64][32] BF16 -> W_s[64][32] (exact 4 uint4s/row = 256 uint4s = 2/thread!)
        __nv_bfloat16 (*V_in_s)[32] = reinterpret_cast<__nv_bfloat16 (*)[32]>(W_s);
        for (int i = tid; i < C * 4; i += 128) {
            const int r = i >> 2;
            const int c8 = (i & 3) * 8;
            cp16z(&V_in_s[r][c8], qkv + static_cast<size_t>(t0 + imin(r, rows - 1)) * CH + v_base + c8, r < rows);
        }
        cp_commit();
        // Stage S_reg[8][4] -> S_s[32][128] (aliases A_s[64][64] = exact 8,192 B!) while cp.async runs!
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
        cp_wait<0>();
        __syncthreads();

        // Fast SMEM Conv1D + SiLU on V into U_s[64][32] (zero global latency!)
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

        // Fused Tensor Core Phase 2: K_s[64][128] @ S_s[32][128]^T and Q_s[64][128] @ S_s[32][128]^T!
        // Keep y_inter[64][32] in registers -> stash into dead Q_s SMEM (ZERO global y_raw RMW!).
        const float g_end = lg_s[rows - 1];
        float (*Y_inter_s)[32] = reinterpret_cast<float (*)[32]>(smem + 16384);  // aliases dead Q_s[64][128] (8 KiB <= 16 KiB)!
        {
            constexpr float LOG2E = 1.4426950408889634f;
            float ks_acc[4][4], qs_acc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { ks_acc[j][e] = 0.0f; qs_acc[j][e] = 0.0f; }
            }
            const int r_ld = warp * 16 + (lane & 15);
            const int c_ld = (lane >> 4) * 8;
            for (int dd = 0; dd < DK; dd += 16) {
                uint32_t ak[4], aq[4];
                ldmatrix4(ak, &K_s[r_ld][dd + c_ld]);
                ldmatrix4(aq, &Q_s[r_ld][dd + c_ld]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bs[4];
                    ldmatrix4(bs, &S_s[j16 * 16 + (lane & 15)][dd + c_ld]);
                    const uint32_t b0[2] = {bs[0], bs[2]};
                    const uint32_t b1[2] = {bs[1], bs[3]};
                    mma_f16_m16n8k16(ks_acc[j16 * 2 + 0], ak, b0);
                    mma_f16_m16n8k16(ks_acc[j16 * 2 + 1], ak, b1);
                    mma_f16_m16n8k16(qs_acc[j16 * 2 + 0], aq, b0);
                    mma_f16_m16n8k16(qs_acc[j16 * 2 + 1], aq, b1);
                }
            }
            __syncthreads();  // Q_s is now 100% dead -> safe to alias Y_inter_s!
            const int r0 = warp * 16 + g;
            const int r1 = r0 + 8;
            const float ge0 = (r0 < rows) ? ex2_approx_f32(lg_s[r0] * LOG2E) : 0.0f;
            const float ge1 = (r1 < rows) ? ex2_approx_f32(lg_s[r1] * LOG2E) : 0.0f;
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
        // Load A_s via cp.async while finishing Phase 2 stores!
        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) * 8;
            cp16(&A_s[r][c8], a_mat_in + mat_base + r * C + c8);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        // Fused Phase 1+3: U_net[64][32] = A_s[64][64] @ W_s[64][32] via FP16 MMA!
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
                ldmatrix4(af, &A_s[r_a][kk + c_a]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bf[4];
                    const int rb = kk + (lane & 15);
                    const int cb = j16 * 16 + (lane >> 4) * 8;
                    ldmatrix4_trans(bf, &W_s[rb][cb]);
                    const uint32_t b0[2] = {bf[0], bf[1]};
                    const uint32_t b1[2] = {bf[2], bf[3]};
                    mma_f16_m16n8k16(u_acc[j16 * 2 + 0], af, b0);
                    mma_f16_m16n8k16(u_acc[j16 * 2 + 1], af, b1);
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

        // Phase 4: Intra-chunk attention O_intra = QKg[64][64] @ U_net[64][32] + Y_inter_s -> ONE vectorized y_raw write!
        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3, c8 = (i & 7) * 8;
            cp16(&A_s[r][c8], qkg_in + mat_base + r * C + c8);
        }
        cp_commit();
        cp_wait<0>();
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
                ldmatrix4(af, &A_s[r_a][kk + c_a]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bf[4];
                    ldmatrix4_trans(bf, &U_s[kk + (lane & 15)][j16 * 16 + (lane >> 4) * 8]);
                    const uint32_t b0[2] = {bf[0], bf[1]};
                    const uint32_t b1[2] = {bf[2], bf[3]};
                    mma_f16_m16n8k16(o_acc[j16 * 2 + 0], af, b0);
                    mma_f16_m16n8k16(o_acc[j16 * 2 + 1], af, b1);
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

        // Phase 5: State update S_reg = exp(g_end)*S_reg + (U_net * exp(g_end - g))^T @ K_s via FP16 MMA!
        constexpr float LOG2E_P5 = 1.4426950408889634f;
        const float dec_end = ex2_approx_f32(g_end * LOG2E_P5);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            S_reg[k8][0] *= dec_end; S_reg[k8][1] *= dec_end;
            S_reg[k8][2] *= dec_end; S_reg[k8][3] *= dec_end;
        }
        // Scale U_s rows by exp(g_end - lg_s[r]) into W_s using fast ex2.approx
        for (int idx = tid; idx < rows * 32; idx += 128) {
            const int r = idx >> 5, c = idx & 31;
            W_s[r][c] = __float2half_rn(__half2float(U_s[r][c]) * ex2_approx_f32((g_end - lg_s[r]) * LOG2E_P5));
        }
        for (int idx = tid; idx < (C - rows) * 32; idx += 128) {
            const int r = rows + (idx >> 5), c = idx & 31;
            W_s[r][c] = __float2half_rn(0.0f);
        }
        __syncthreads();

        // Accumulate W_s^T[16 x 64] @ K_s[64 x 64] directly into S_reg[8][4] via FP16 MMA!
        for (int r0 = 0; r0 < C; r0 += 16) {
            // Load 16x16 A = W_s[r0..r0+15, wd*16..+15]^T via ldmatrix4_trans
            uint32_t af[4];
            const int ar = r0 + (lane & 7) + ((lane >> 4) & 1) * 8;
            const int ac = wd * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix4_trans(af, &W_s[ar][ac]);
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t bf[4];
                ldmatrix4_trans(bf, &K_s[r0 + (lane & 15)][wk * 64 + k16 * 16 + (lane >> 4) * 8]);
                const uint32_t b0[2] = {bf[0], bf[1]};
                const uint32_t b1[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(S_reg[k16 * 2 + 0], af, b0);
                mma_f16_m16n8k16(S_reg[k16 * 2 + 1], af, b1);
            }
        }
        __syncthreads();
    }

    // Store final S_reg out to ssm_state
#pragma unroll
    for (int k8 = 0; k8 < 8; ++k8) {
        const int d0 = dv0 + wd * 16 + g;
        const int c0 = wk * 64 + k8 * 8 + 2 * t;
        ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0]     = S_reg[k8][0];
        ssm_state[s_head_base + static_cast<size_t>(d0) * DK + c0 + 1] = S_reg[k8][1];
        ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0]     = S_reg[k8][2];
        ssm_state[s_head_base + static_cast<size_t>(d0 + 8) * DK + c0 + 1] = S_reg[k8][3];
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
        const __nv_bfloat16 old0 = conv_state[static_cast<size_t>(0) * CH + ch];
        const __nv_bfloat16 old1 = conv_state[static_cast<size_t>(1) * CH + ch];
        const __nv_bfloat16 old2 = conv_state[static_cast<size_t>(2) * CH + ch];
        auto pick = [&](int pos) -> __nv_bfloat16 {
            if (pos >= 0) return qkv[static_cast<size_t>(pos) * CH + ch];
            const int idx = pos + 3;
            return (idx == 0) ? old0 : ((idx == 1) ? old1 : old2);
        };
        const __nv_bfloat16 n0 = pick(T - 3);
        const __nv_bfloat16 n1 = pick(T - 2);
        const __nv_bfloat16 n2 = pick(T - 1);
        conv_state[static_cast<size_t>(0) * CH + ch] = n0;
        conv_state[static_cast<size_t>(1) * CH + ch] = n1;
        conv_state[static_cast<size_t>(2) * CH + ch] = n2;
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

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_gdn_decode_step(const Q4GdnDecodeDesc* d, Q4Stream stream) {
    if (!d || !d->qkv || !d->z || !d->a_proj || !d->b_proj || !d->conv_w ||
        !d->a_log || !d->dt_bias || !d->norm_w || !d->conv_state || !d->ssm_state || !d->y)
        return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 16) return Q4_ERR_INVALID_ARG;

    int32_t rc;
    if (d->m == 1 && !(d->flags & Q4_FLAG_REPLAY_SSM)) {
        // Interleaved read-compute-write M=1 path: 96 CTAs (exact 2.00 waves on 48 SMs), 8 state regs
        const dim3 grid1(3, Q4_GDN_NV, 1);
        rc = launch_kernel(k_gdn_decode_ssm_m1, grid1, dim3(128), 0, stream, d->flags,
                           static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                           static_cast<const __nv_bfloat16*>(d->conv_w),
                           static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                           static_cast<const __nv_bfloat16*>(d->conv_state),
                           static_cast<float*>(d->ssm_state),
                           static_cast<__nv_bfloat16*>(d->y),
                           d->ab_dtype, d->flags);
    } else {
        // Pass 1: 128 CTAs (4 splits x 32 V-heads, exact 32 DV-rows/CTA, zero atomics!) x 128 threads
        const dim3 grid1(4, Q4_GDN_NV, 1);
        rc = launch_kernel(k_gdn_decode_ssm, grid1, dim3(128), 0, stream, d->flags,
                           static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                           static_cast<const __nv_bfloat16*>(d->conv_w),
                           static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                           static_cast<const __nv_bfloat16*>(d->conv_state),
                           static_cast<float*>(d->ssm_state), static_cast<float*>(d->ssm_commit),
                           static_cast<__nv_bfloat16*>(d->y),
                           d->m, d->commit_len, d->ab_dtype, d->flags);
    }
    if (rc != Q4_OK) return rc;

    // Pass 2: PDL-chained per-head RMSNorm(y) * gate(z) + race-free conv_state shift
    const dim3 grid2(static_cast<unsigned>((d->m * Q4_GDN_NV + 3) / 4), 1, 1);
    const bool use_sigmoid = (d->flags & Q4_FLAG_GDN_SIGMOID_GATE) != 0u;
    if (use_sigmoid) {
        return launch_kernel(k_gdn_rmsnorm_gate<true>, grid2, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->z),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             static_cast<__nv_bfloat16*>(d->y),
                             static_cast<const __nv_bfloat16*>(d->qkv),
                             static_cast<__nv_bfloat16*>(d->conv_state),
                             d->m, Q4_GDN_NV, d->eps);
    }
    return launch_kernel(k_gdn_rmsnorm_gate<false>, grid2, dim3(128), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->z),
                         static_cast<const __nv_bfloat16*>(d->norm_w),
                         static_cast<__nv_bfloat16*>(d->y),
                         static_cast<const __nv_bfloat16*>(d->qkv),
                         static_cast<__nv_bfloat16*>(d->conv_state),
                         d->m, Q4_GDN_NV, d->eps);
}

int32_t q4_gdn_wy_prefill(const Q4GdnWyPrefillDesc* d, Q4Stream stream) {
    if (!d || !d->qkv || !d->z || !d->a_proj || !d->b_proj || !d->conv_w ||
        !d->a_log || !d->dt_bias || !d->norm_w || !d->conv_state || !d->ssm_state || !d->workspace)
        return Q4_ERR_INVALID_ARG;
    if (d->t <= 0) return Q4_ERR_INVALID_ARG;

    const size_t T = static_cast<size_t>(d->t);
    const size_t nchunks = (T + 63) / 64;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };

    uint8_t* ws = static_cast<uint8_t*>(d->workspace);
    half* q_buf    = reinterpret_cast<half*>(ws); ws += align256(T * Q4_GDN_NK * Q4_GDN_DK * sizeof(half));
    half* k_buf    = reinterpret_cast<half*>(ws); ws += align256(T * Q4_GDN_NK * Q4_GDN_DK * sizeof(half));
    half* a_buf    = reinterpret_cast<half*>(ws); ws += align256(nchunks * Q4_GDN_NV * 64 * 64 * sizeof(half));
    half* qkg_buf  = reinterpret_cast<half*>(ws); ws += align256(nchunks * Q4_GDN_NV * 64 * 64 * sizeof(half));
    float* lg_buf  = reinterpret_cast<float*>(ws); ws += align256(T * Q4_GDN_NV * sizeof(float));
    float* b_buf   = reinterpret_cast<float*>(ws); ws += align256(T * Q4_GDN_NV * sizeof(float));
    __nv_bfloat16* y_tmp = d->y ? static_cast<__nv_bfloat16*>(d->y) : reinterpret_cast<__nv_bfloat16*>(ws);

    const dim3 grid1(static_cast<unsigned>(nchunks), Q4_GDN_NV, 1);
    int32_t rc = launch_kernel(k_gdn_wy_k1_dyn, grid1, dim3(128), 49152, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                               static_cast<const __nv_bfloat16*>(d->conv_w),
                               static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                               static_cast<const __nv_bfloat16*>(d->conv_state),
                               q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf, d->t, d->ab_dtype);
    if (rc != Q4_OK) return rc;

    const dim3 grid2(4, Q4_GDN_NV, 1);
    rc = launch_kernel(k_gdn_wy_k2, grid2, dim3(128), 49152, stream, d->flags,
                       static_cast<const __nv_bfloat16*>(d->qkv),
                       static_cast<const __nv_bfloat16*>(d->conv_w),
                       static_cast<const __nv_bfloat16*>(d->conv_state),
                       q_buf, k_buf, a_buf, qkg_buf, lg_buf, b_buf,
                       static_cast<float*>(d->ssm_state), y_tmp, d->t);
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
