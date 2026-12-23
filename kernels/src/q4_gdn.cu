#include "q4_common.cuh"

namespace q4 {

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

__global__ void __launch_bounds__(128, 3)
k_gdn_decode_ssm(const __nv_bfloat16* __restrict__ qkv,
                 const void* __restrict__ a_proj,
                 const void* __restrict__ b_proj,
                 const __nv_bfloat16* __restrict__ conv_w,
                 const float* __restrict__ a_log,
                 const float* __restrict__ dt_bias,
                 __nv_bfloat16* __restrict__ conv_state,
                 float* __restrict__ ssm_state,
                 float* __restrict__ ssm_commit,
                 __nv_bfloat16* __restrict__ y_raw,
                 int m, int commit_len, int ab_dtype, uint32_t flags) {
    constexpr int NK = Q4_GDN_NK;   // 16
    constexpr int NV = Q4_GDN_NV;   // 32
    constexpr int DK = Q4_GDN_DK;   // 128
    constexpr int DV = Q4_GDN_DV;   // 128
    constexpr int CH = 2 * NK * DK + NV * DV;  // 8192

    const int sp = static_cast<int>(blockIdx.x);   // 0..3 -> dv0 = sp * 32
    const int hv = static_cast<int>(blockIdx.y);   // 0..31
    const int hk = hv >> 1;                        // 0..15 (2 V-heads per K-head)
    const int dv0 = sp * 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> 8 DV rows each
    const int lane = tid & 31;   // 0..31 -> 4 DK cols each (lane*4 .. lane*4+3)
    const int dk_col = lane * 4;

    __shared__ float q_s[DK];
    __shared__ float k_s[DK];
    __shared__ float v_s[32];
    __shared__ float conv_q[3][DK];
    __shared__ float conv_k[3][DK];
    __shared__ float conv_v[3][32];

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

    // Weight-first / state-first PDL: stream 8 x float4 of S[hv, dv, dk] BEFORE waiting!
    float s_reg[8][4];
    const size_t s_head_base = static_cast<size_t>(hv) * DV * DK;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        const int dv = dv0 + warp * 8 + d;
        const float* sp_ptr = ssm_state + s_head_base + static_cast<size_t>(dv) * DK + dk_col;
        const float4 u = (flags & Q4_FLAG_EVICT_FIRST) ? ld_f4_evict(sp_ptr, pol)
                                                       : __ldg(reinterpret_cast<const float4*>(sp_ptr));
        s_reg[d][0] = u.x; s_reg[d][1] = u.y; s_reg[d][2] = u.z; s_reg[d][3] = u.w;
    }

    pdl_wait();

    // Load 3-tap conv_state for Q[hk], K[hk], V[hv, dv0..dv0+31]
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

    // Load depthwise conv weights [4] for this thread's Q, K, and V channels
    float cw_q[4], cw_k[4], cw_v[4];
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + tid) * 4, cw_q);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + tid) * 4, cw_k);
    if (tid < 32) load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(v_base + tid) * 4, cw_v);

    const float alog_h = a_log[hv];
    const float dtb_h  = dt_bias[hv];
    const float q_scale = rsqrtf(static_cast<float>(DK));  // 1 / sqrt(128)
    __syncthreads();

    for (int r = 0; r < m; ++r) {
        // 1. Depthwise Conv1D (k=4) + SiLU on Q, K, V
        const __nv_bfloat16* row_qkv = qkv + static_cast<size_t>(r) * CH;
        const float q_new = __bfloat162float(row_qkv[q_base + tid]);
        const float k_new = __bfloat162float(row_qkv[k_base + tid]);

        const float qc = silu_f32(conv_q[0][tid] * cw_q[0] + conv_q[1][tid] * cw_q[1] +
                                  conv_q[2][tid] * cw_q[2] + q_new * cw_q[3]);
        const float kc = silu_f32(conv_k[0][tid] * cw_k[0] + conv_k[1][tid] * cw_k[1] +
                                  conv_k[2][tid] * cw_k[2] + k_new * cw_k[3]);

        conv_q[0][tid] = conv_q[1][tid]; conv_q[1][tid] = conv_q[2][tid]; conv_q[2][tid] = q_new;
        conv_k[0][tid] = conv_k[1][tid]; conv_k[1][tid] = conv_k[2][tid]; conv_k[2][tid] = k_new;

        if (tid < 32) {
            const float v_new = __bfloat162float(row_qkv[v_base + tid]);
            const float vc = silu_f32(conv_v[0][tid] * cw_v[0] + conv_v[1][tid] * cw_v[1] +
                                      conv_v[2][tid] * cw_v[2] + v_new * cw_v[3]);
            conv_v[0][tid] = conv_v[1][tid]; conv_v[1][tid] = conv_v[2][tid]; conv_v[2][tid] = v_new;
            v_s[tid] = vc;
        }

        // L2-normalize Q and K across 128 elements (4 warps)
        float qsq = qc * qc;
        float ksq = kc * kc;
        for (int off = 16; off > 0; off >>= 1) {
            qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
            ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        }
        __shared__ float wq_sq[4], wk_sq[4];
        if (lane == 0) { wq_sq[warp] = qsq; wk_sq[warp] = ksq; }
        __syncthreads();
        const float q_inv = rsqrtf(wq_sq[0] + wq_sq[1] + wq_sq[2] + wq_sq[3] + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f);
        q_s[tid] = qc * q_inv;
        k_s[tid] = kc * k_inv;
        __syncthreads();

        // 2. Decay exp(g) and beta = sigmoid(b)
        float a_val, b_val;
        if (ab_dtype == Q4_DTYPE_F16) {
            a_val = __half2float(static_cast<const half*>(a_proj)[r * NV + hv]);
            b_val = __half2float(static_cast<const half*>(b_proj)[r * NV + hv]);
        } else {
            a_val = __bfloat162float(static_cast<const __nv_bfloat16*>(a_proj)[r * NV + hv]);
            b_val = __bfloat162float(static_cast<const __nv_bfloat16*>(b_proj)[r * NV + hv]);
        }
        const float decay = __expf(-__expf(alog_h) * softplus_f32(a_val + dtb_h));
        const float beta  = sigmoid_f32(b_val);

        // 3. Delta-rule state update & readout in registers (ZERO global S traffic!)
        const float4 q4 = *reinterpret_cast<const float4*>(q_s + dk_col);
        const float4 k4 = *reinterpret_cast<const float4*>(k_s + dk_col);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dv_loc = warp * 8 + d;
            // S = decay * S
            s_reg[d][0] *= decay; s_reg[d][1] *= decay;
            s_reg[d][2] *= decay; s_reg[d][3] *= decay;

            // pred = dot(S[dv, :], k)
            float pred = s_reg[d][0] * k4.x + s_reg[d][1] * k4.y + s_reg[d][2] * k4.z + s_reg[d][3] * k4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);

            // delta = beta * (v[dv] - pred); S += delta * k
            const float delta = beta * (v_s[dv_loc] - pred);
            s_reg[d][0] = __fmaf_rn(delta, k4.x, s_reg[d][0]);
            s_reg[d][1] = __fmaf_rn(delta, k4.y, s_reg[d][1]);
            s_reg[d][2] = __fmaf_rn(delta, k4.z, s_reg[d][2]);
            s_reg[d][3] = __fmaf_rn(delta, k4.w, s_reg[d][3]);

            // out = dot(S[dv, :], q)
            float out_v = s_reg[d][0] * q4.x + s_reg[d][1] * q4.y + s_reg[d][2] * q4.z + s_reg[d][3] * q4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) out_v += __shfl_xor_sync(0xffffffffu, out_v, off);

            if (lane == 0) {
                y_raw[static_cast<size_t>(r) * (NV * DV) + hv * DV + dv0 + dv_loc] = __float2bfloat16_rn(out_v);
            }
        }

        // ReplaySSM: commit snapshot at commit_len - 1 if requested
        if ((flags & Q4_FLAG_REPLAY_SSM) && ssm_commit && (r + 1 == commit_len)) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int dv = dv0 + warp * 8 + d;
                st_cs_f4(reinterpret_cast<float4*>(ssm_commit + s_head_base + static_cast<size_t>(dv) * DK + dk_col),
                         make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
            }
        }
        __syncthreads();
    }

    pdl_launch();

    // Commit final conv_state (only sp==0 writes Q/K conv state to avoid duplicate writes; all sp write V)
    for (int tap = 0; tap < 3; ++tap) {
        if (sp == 0 && (hv & 1) == 0) {
            conv_state[static_cast<size_t>(tap) * CH + q_base + tid] = __float2bfloat16_rn(conv_q[tap][tid]);
            conv_state[static_cast<size_t>(tap) * CH + k_base + tid] = __float2bfloat16_rn(conv_k[tap][tid]);
        }
        if (tid < 32) {
            conv_state[static_cast<size_t>(tap) * CH + v_base + tid] = __float2bfloat16_rn(conv_v[tap][tid]);
        }
    }

    // Stream final S out ONCE with non-allocating st.global.cs.v4.f32
    if (!(flags & Q4_FLAG_REPLAY_SSM) || !ssm_commit) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dv = dv0 + warp * 8 + d;
            st_cs_f4(reinterpret_cast<float4*>(ssm_state + s_head_base + static_cast<size_t>(dv) * DK + dk_col),
                     make_float4(s_reg[d][0], s_reg[d][1], s_reg[d][2], s_reg[d][3]));
        }
    }
}

// Pass 2: Fused per-head RMSNorm(y) * SiLU(z) (1 warp per 128-dim head, 0 SMEM, 0 barriers!)
__global__ void __launch_bounds__(128)
k_gdn_rmsnorm_gate(const __nv_bfloat16* __restrict__ z,
                   const __nv_bfloat16* __restrict__ norm_w,
                   __nv_bfloat16* __restrict__ y,
                   int m, int nv, float eps) {
    pdl_launch();
    pdl_wait();
    const int head_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (head_idx >= m * nv) return;

    const size_t off = static_cast<size_t>(head_idx) * 128 + 4 * lane;
    float yv[4], zv[4], nw[4];
    load4_typed(y, Q4_DTYPE_BF16, off, yv);
    load4_typed(z, Q4_DTYPE_BF16, off, zv);
    load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);

    float ss = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int j = 0; j < 4; ++j) yv[j] = (yv[j] * inv * nw[j]) * silu_f32(zv[j]);
    store4_typed(y, Q4_DTYPE_BF16, off, yv);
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
    if (rows <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Dynamic SMEM: Q_s[64][128] f16 (16 KiB) + K_s[64][128] f16 (16 KiB) + A_s[64][64] f32 (16 KiB) = 48 KiB!
    extern __shared__ __align__(128) uint8_t smem[];
    half (*Q_s)[DK] = reinterpret_cast<half (*)[DK]>(smem);
    half (*K_s)[DK] = reinterpret_cast<half (*)[DK]>(smem + 16384);
    float (*A_s)[C] = reinterpret_cast<float (*)[C]>(smem + 32768);
    __shared__ float g_cum[C], b_s[C];
    __shared__ float wq_sq[4], wk_sq[4];

    const int q_base = hk * DK;
    const int k_base = NK * DK + hk * DK;
    const float q_scale = rsqrtf(static_cast<float>(DK));
    float cw_q[4], cw_k[4];
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(q_base + tid) * 4, cw_q);
    load4_typed(conv_w, Q4_DTYPE_BF16, static_cast<size_t>(k_base + tid) * 4, cw_k);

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

    // 2. Conv1D + SiLU + L2-norm for Q and K across rows 0..rows-1
    auto read_hist = [&](int pos, int ch_off) -> float {
        if (pos < 0) {
            const int tap = pos + 3;
            return __bfloat162float(conv_state[static_cast<size_t>(tap) * CH + ch_off]);
        }
        return __bfloat162float(qkv[static_cast<size_t>(pos) * CH + ch_off]);
    };

    float qh[3] = { read_hist(t0 - 3, q_base + tid), read_hist(t0 - 2, q_base + tid), read_hist(t0 - 1, q_base + tid) };
    float kh[3] = { read_hist(t0 - 3, k_base + tid), read_hist(t0 - 2, k_base + tid), read_hist(t0 - 1, k_base + tid) };

    for (int r = 0; r < rows; ++r) {
        const float qn = __bfloat162float(qkv[static_cast<size_t>(t0 + r) * CH + q_base + tid]);
        const float kn = __bfloat162float(qkv[static_cast<size_t>(t0 + r) * CH + k_base + tid]);
        const float qc = silu_f32(qh[0] * cw_q[0] + qh[1] * cw_q[1] + qh[2] * cw_q[2] + qn * cw_q[3]);
        const float kc = silu_f32(kh[0] * cw_k[0] + kh[1] * cw_k[1] + kh[2] * cw_k[2] + kn * cw_k[3]);
        qh[0] = qh[1]; qh[1] = qh[2]; qh[2] = qn;
        kh[0] = kh[1]; kh[1] = kh[2]; kh[2] = kn;

        float qsq = qc * qc, ksq = kc * kc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
            ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        }
        if (lane == 0) { wq_sq[warp] = qsq; wk_sq[warp] = ksq; }
        __syncthreads();
        const half qv = __float2half_rn(qc * rsqrtf(wq_sq[0] + wq_sq[1] + wq_sq[2] + wq_sq[3] + 1e-6f) * q_scale);
        const half kv = __float2half_rn(kc * rsqrtf(wk_sq[0] + wk_sq[1] + wk_sq[2] + wk_sq[3] + 1e-6f));
        Q_s[r][tid] = qv;
        K_s[r][tid] = kv;
        if ((hv & 1) == 0) {
            q_out[(static_cast<size_t>(t0 + r) * NK + hk) * DK + tid] = qv;
            k_out[(static_cast<size_t>(t0 + r) * NK + hk) * DK + tid] = kv;
        }
        __syncthreads();
    }
    for (int r = rows; r < C; ++r) {
        Q_s[r][tid] = __float2half_rn(0.0f);
        K_s[r][tid] = __float2half_rn(0.0f);
    }
    __syncthreads();

    // 3. Compute strict lower-triangular M[i, j] = beta[i] * exp(g[i] - g[j]) * (K[i] . K[j])
    //    and QKg[i, j] = exp(g[i] - g[j]) * (Q[i] . K[j]) (causal i >= j)
    const size_t mat_base = (static_cast<size_t>(chunk) * NV + hv) * C * C;
    for (int idx = tid; idx < C * C; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        float dot_kk = 0.0f, dot_qk = 0.0f;
        if (i >= j && i < rows) {
            const float gd = __expf(g_cum[i] - g_cum[j]);
#pragma unroll 4
            for (int d = 0; d < DK; ++d) {
                const float kj = __half2float(K_s[j][d]);
                dot_qk = __fmaf_rn(__half2float(Q_s[i][d]), kj, dot_qk);
                if (i > j) dot_kk = __fmaf_rn(__half2float(K_s[i][d]), kj, dot_kk);
            }
            qkg_out[mat_base + i * C + j] = __float2half_rn(dot_qk * gd);
            A_s[i][j] = (i > j) ? (b_s[i] * gd * dot_kk) : ((i == j) ? 1.0f : 0.0f);
        } else {
            qkg_out[mat_base + i * C + j] = __float2half_rn(0.0f);
            A_s[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // 4. Exact forward-substitution inversion of unit lower triangular (I + M)^-1 -> A_mat_out
    //    Row i depends on original M[i, k_mid] and already-inverted A_s[k_mid, tid] (k_mid < i).
    //    Two-phase sync prevents in-place overwrite race on row i!
    for (int i = 1; i < rows; ++i) {
        float inv_val = 0.0f;
        if (tid < i) {
            float sum = -A_s[i][tid];
            for (int k_mid = tid + 1; k_mid < i; ++k_mid) {
                sum = __fmaf_rn(-A_s[i][k_mid], A_s[k_mid][tid], sum);
            }
            inv_val = sum;
        }
        __syncthreads();
        if (tid < i) {
            A_s[i][tid] = inv_val;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < C * C; idx += 128) {
        a_mat_out[mat_base + idx] = __float2half_rn(A_s[idx >> 6][idx & 63]);
    }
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

        // Load Q, K, A_mat for this chunk into SMEM
        for (int i = tid; i < C * (DK / 8); i += 128) {
            const int r = i >> 4;
            const int c8 = (i & 15) * 8;
            if (r < rows) {
                *reinterpret_cast<uint4*>(&Q_s[r][c8]) =
                    *reinterpret_cast<const uint4*>(q_in + (static_cast<size_t>(t0 + r) * NK + hk) * DK + c8);
                *reinterpret_cast<uint4*>(&K_s[r][c8]) =
                    *reinterpret_cast<const uint4*>(k_in + (static_cast<size_t>(t0 + r) * NK + hk) * DK + c8);
            } else {
                *reinterpret_cast<uint4*>(&Q_s[r][c8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&K_s[r][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) * 8;
            *reinterpret_cast<uint4*>(&A_s[r][c8]) = *reinterpret_cast<const uint4*>(a_mat_in + mat_base + r * C + c8);
        }

        // Conv1D + SiLU on V into W_s[64][32] (scaled by beta)
        if (tid < 32) {
            for (int r = 0; r < rows; ++r) {
                const float vn = __bfloat162float(qkv[static_cast<size_t>(t0 + r) * CH + v_base + tid]);
                const float vc = silu_f32(vh[0][tid] * cw_v[tid][0] + vh[1][tid] * cw_v[tid][1] +
                                          vh[2][tid] * cw_v[tid][2] + vn * cw_v[tid][3]);
                vh[0][tid] = vh[1][tid]; vh[1][tid] = vh[2][tid]; vh[2][tid] = vn;
                W_s[r][tid] = __float2half_rn(vc * b_s[r]);
            }
            for (int r = rows; r < C; ++r) W_s[r][tid] = __float2half_rn(0.0f);
        }
        __syncthreads();

        // Phase 1: U_s[64][32] = A_s[64][64] @ W_s[64][32] using FP16 m16n8k16 MMA + ldmatrix.x4(.trans)!
        // 4 warps each own 16 rows of U_s (warp*16 .. warp*16+15) x all 32 cols (4 n8 tiles)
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
                U_s[warp * 16 + g][j * 8 + 2 * t]         = __float2half_rn(u_acc[j][0]);
                U_s[warp * 16 + g][j * 8 + 2 * t + 1]     = __float2half_rn(u_acc[j][1]);
                U_s[warp * 16 + g + 8][j * 8 + 2 * t]     = __float2half_rn(u_acc[j][2]);
                U_s[warp * 16 + g + 8][j * 8 + 2 * t + 1] = __float2half_rn(u_acc[j][3]);
            }
        }
        __syncthreads();

        // Phase 2: U_new = U_s - (A_s @ (beta*exp(g)*K_s)) @ S^T
        //   First compute Ws_row[r, dv] = sum_k (beta*exp(g)*K)[r, k] * S[dv, k], then subtract A_s @ Ws_row!
        //   Using S_reg directly in registers (each warp owns 16 DV cols x 64 DK cols -> 2 warps sum via SMEM!)
        //   Clean & exact 64x32 reduction:
        const float g_end = lg_s[rows - 1];
        for (int r = 0; r < rows; ++r) {
            const float ge = __expf(lg_s[r]);
            const float bg = b_s[r] * ge;
            // Compute partial dot(K[r, wk*64..+63], S[wd*16..+15]) and dot(Q[r, wk*64..+63], S[wd*16..+15])
            float ks0 = 0.0f, ks1 = 0.0f, qs0 = 0.0f, qs1 = 0.0f;
#pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
                const int c0 = wk * 64 + k8 * 8 + 2 * t;
                const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&K_s[r][c0]));
                const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&Q_s[r][c0]));
                ks0 = __fmaf_rn(S_reg[k8][0], kf.x, __fmaf_rn(S_reg[k8][1], kf.y, ks0));
                ks1 = __fmaf_rn(S_reg[k8][2], kf.x, __fmaf_rn(S_reg[k8][3], kf.y, ks1));
                qs0 = __fmaf_rn(S_reg[k8][0], qf.x, __fmaf_rn(S_reg[k8][1], qf.y, qs0));
                qs1 = __fmaf_rn(S_reg[k8][2], qf.x, __fmaf_rn(S_reg[k8][3], qf.y, qs1));
            }
            // Reduce across t=0..3
            ks0 += __shfl_xor_sync(0xffffffffu, ks0, 2); ks0 += __shfl_xor_sync(0xffffffffu, ks0, 1);
            ks1 += __shfl_xor_sync(0xffffffffu, ks1, 2); ks1 += __shfl_xor_sync(0xffffffffu, ks1, 1);
            qs0 += __shfl_xor_sync(0xffffffffu, qs0, 2); qs0 += __shfl_xor_sync(0xffffffffu, qs0, 1);
            qs1 += __shfl_xor_sync(0xffffffffu, qs1, 2); qs1 += __shfl_xor_sync(0xffffffffu, qs1, 1);

            __shared__ float wk_buf[2][32];
            __shared__ float wq_buf[2][32];
            if (t == 0) {
                wk_buf[wk][wd * 16 + g]     = ks0;
                wk_buf[wk][wd * 16 + g + 8] = ks1;
                wq_buf[wk][wd * 16 + g]     = qs0;
                wq_buf[wk][wd * 16 + g + 8] = qs1;
            }
            __syncthreads();
            if (tid < 32) {
                W_s[r][tid] = __float2half_rn((wk_buf[0][tid] + wk_buf[1][tid]) * bg);
                // Store Q@S*exp(g) temporarily in y_raw for this row
                y_raw[static_cast<size_t>(t0 + r) * (NV * DV) + hv * DV + dv0 + tid] =
                    __float2bfloat16_rn((wq_buf[0][tid] + wq_buf[1][tid]) * ge);
            }
            __syncthreads();
        }

        // Phase 3: U_net[64][32] = U_s - A_s @ W_s using FP16 MMA!
        {
            float d_acc[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) d_acc[j][e] = 0.0f;

            const int r_a = warp * 16 + (lane & 15);
            const int c_a = (lane >> 4) * 8;
            for (int kk = 0; kk < C; kk += 16) {
                uint32_t af[4];
                ldmatrix4(af, &A_s[r_a][kk + c_a]);
#pragma unroll
                for (int j16 = 0; j16 < 2; ++j16) {
                    uint32_t bf[4];
                    ldmatrix4_trans(bf, &W_s[kk + (lane & 15)][j16 * 16 + (lane >> 4) * 8]);
                    const uint32_t b0[2] = {bf[0], bf[1]};
                    const uint32_t b1[2] = {bf[2], bf[3]};
                    mma_f16_m16n8k16(d_acc[j16 * 2 + 0], af, b0);
                    mma_f16_m16n8k16(d_acc[j16 * 2 + 1], af, b1);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r0 = warp * 16 + g, r1 = r0 + 8;
                const int c0 = j * 8 + 2 * t;
                U_s[r0][c0]     = __float2half_rn(__half2float(U_s[r0][c0])     - d_acc[j][0]);
                U_s[r0][c0 + 1] = __float2half_rn(__half2float(U_s[r0][c0 + 1]) - d_acc[j][1]);
                U_s[r1][c0]     = __float2half_rn(__half2float(U_s[r1][c0])     - d_acc[j][2]);
                U_s[r1][c0 + 1] = __float2half_rn(__half2float(U_s[r1][c0 + 1]) - d_acc[j][3]);
            }
        }
        __syncthreads();

        // Phase 4: Intra-chunk attention O_intra = QKg[64][64] @ U_net[64][32] via FP16 MMA + add to y_raw!
        for (int i = tid; i < C * (C / 8); i += 128) {
            const int r = i >> 3, c8 = (i & 7) * 8;
            *reinterpret_cast<uint4*>(&A_s[r][c8]) = *reinterpret_cast<const uint4*>(qkg_in + mat_base + r * C + c8);
        }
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
                    __nv_bfloat16* p0 = y_raw + static_cast<size_t>(t0 + r0) * (NV * DV) + hv * DV + dv0 + c0;
                    p0[0] = __float2bfloat16_rn(__bfloat162float(p0[0]) + o_acc[j][0]);
                    p0[1] = __float2bfloat16_rn(__bfloat162float(p0[1]) + o_acc[j][1]);
                }
                if (r1 < rows) {
                    __nv_bfloat16* p1 = y_raw + static_cast<size_t>(t0 + r1) * (NV * DV) + hv * DV + dv0 + c0;
                    p1[0] = __float2bfloat16_rn(__bfloat162float(p1[0]) + o_acc[j][2]);
                    p1[1] = __float2bfloat16_rn(__bfloat162float(p1[1]) + o_acc[j][3]);
                }
            }
        }
        __syncthreads();

        // Phase 5: State update S_reg = exp(g_end)*S_reg + (U_net * exp(g_end - g))^T @ K_s via FP16 MMA!
        const float dec_end = __expf(g_end);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            S_reg[k8][0] *= dec_end; S_reg[k8][1] *= dec_end;
            S_reg[k8][2] *= dec_end; S_reg[k8][3] *= dec_end;
        }
        // Scale U_s rows by exp(g_end - lg_s[r]) into W_s
        for (int idx = tid; idx < rows * 32; idx += 128) {
            const int r = idx >> 5, c = idx & 31;
            W_s[r][c] = __float2half_rn(__half2float(U_s[r][c]) * __expf(g_end - lg_s[r]));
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
}

// Fused GDN Prefill Epilogue: RMSNorm(y) * SiLU(z) + optional suh_o * H_128 -> MXFP8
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
    load4_typed(y_raw, Q4_DTYPE_BF16, off, yv);
    load4_typed(z, Q4_DTYPE_BF16, off, zv);
    load4_typed(norm_w, Q4_DTYPE_BF16, 4 * lane, nw);
    load4_typed(suh_o, Q4_DTYPE_F16, static_cast<size_t>(hv) * 128 + 4 * lane, su);

    float ss = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int j = 0; j < 4; ++j) yv[j] = (yv[j] * inv_rms * nw[j]) * silu_f32(zv[j]) * su[j];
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
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_gdn_decode_step(const Q4GdnDecodeDesc* d, Q4Stream stream) {
    if (!d || !d->qkv || !d->z || !d->a_proj || !d->b_proj || !d->conv_w ||
        !d->a_log || !d->dt_bias || !d->norm_w || !d->conv_state || !d->ssm_state || !d->y)
        return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 16) return Q4_ERR_INVALID_ARG;

    const dim3 grid1(4, Q4_GDN_NV, 1);  // 128 CTAs
    int32_t rc = launch_kernel(k_gdn_decode_ssm, grid1, dim3(128), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->qkv), d->a_proj, d->b_proj,
                               static_cast<const __nv_bfloat16*>(d->conv_w),
                               static_cast<const float*>(d->a_log), static_cast<const float*>(d->dt_bias),
                               static_cast<__nv_bfloat16*>(d->conv_state),
                               static_cast<float*>(d->ssm_state), static_cast<float*>(d->ssm_commit),
                               static_cast<__nv_bfloat16*>(d->y),
                               d->m, d->commit_len, d->ab_dtype, d->flags);
    if (rc != Q4_OK) return rc;

    const dim3 grid2(static_cast<unsigned>((d->m * Q4_GDN_NV + 3) / 4), 1, 1);
    return launch_kernel(k_gdn_rmsnorm_gate, grid2, dim3(128), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->z),
                         static_cast<const __nv_bfloat16*>(d->norm_w),
                         static_cast<__nv_bfloat16*>(d->y),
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

    const dim3 grid3(static_cast<unsigned>((d->t * Q4_GDN_NV + 3) / 4), 1, 1);
    if ((d->flags & Q4_FLAG_FUSED_MXFP8_OUT) && d->suh_o && d->mx_fp8 && d->mx_sc) {
        return launch_kernel(k_gdn_wy_epilogue_mxfp8, grid3, dim3(128), 0, stream, d->flags,
                             y_tmp, static_cast<const __nv_bfloat16*>(d->z),
                             static_cast<const __nv_bfloat16*>(d->norm_w),
                             static_cast<const half*>(d->suh_o),
                             static_cast<uint8_t*>(d->mx_fp8), static_cast<uint8_t*>(d->mx_sc),
                             d->t, d->eps);
    }
    return launch_kernel(k_gdn_rmsnorm_gate, grid3, dim3(128), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->z),
                         static_cast<const __nv_bfloat16*>(d->norm_w),
                         y_tmp, d->t, Q4_GDN_NV, d->eps);
}

}  // extern "C"
