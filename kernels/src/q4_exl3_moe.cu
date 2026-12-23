#include "q4_common.cuh"

namespace q4 {

// ============================================================================
// 2A. Split-Block 0-Barrier PDL MoE Router (256x2048 -> Top-8 Softmax)
//
// Wave-aligned on GB10 48 SMs:
//   Step 1: 2 experts/CTA (128 CTAs for E=256), 1 warp (32t), 0 barriers,
//           L2::evict_first weight-first PDL, handles M=1..16 rows in one sweep!
//   Step 2: 1 warp/row fused softmax + top-8 selection (0 barriers, 0 B spills).
// ============================================================================

template <int MAX_M>
__global__ void __launch_bounds__(32, 8)
k_moe_router_logits(const __nv_bfloat16* __restrict__ x,
                    const half* __restrict__ w,
                    float* __restrict__ logits,
                    int m, int k, int E, uint32_t flags) {
    // 1 warp (32 threads) = 1 expert -> 256 CTAs (5.33 CTAs/SM on GB10!)
    // Streams gate_w (1.0 MB) STRICTLY ONCE across all M<=MAX_M rows (0 barriers, 0 B spills!)
    const int e = static_cast<int>(blockIdx.x);
    if (e >= E) return;
    const int lane = static_cast<int>(threadIdx.x);
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: issue first weight chunk before waiting on predecessor
    const half* wp0 = w + static_cast<size_t>(e) * k + lane * 8;
    const uint4 w_pref = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp0, pol)
                                                       : __ldg(reinterpret_cast<const uint4*>(wp0));
    pdl_wait();

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    for (int kk = 0; kk < k; kk += 256) {
        const uint4 w_cur = (kk == 0) ? w_pref
            : ((flags & Q4_FLAG_EVICT_FIRST)
                   ? ld_v4_evict(w + static_cast<size_t>(e) * k + kk + lane * 8, pol)
                   : __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(e) * k + kk + lane * 8)));
        const uint32_t wraw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wraw[j]));
            wv[2 * j]     = f2.x;
            wv[2 * j + 1] = f2.y;
        }
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < m) {
                const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * k + kk + lane * 8));
                const uint32_t raw[4] = {xr.x, xr.y, xr.z, xr.w};
                float d = acc[r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                    d = __fmaf_rn(f2.x, wv[2 * j], __fmaf_rn(f2.y, wv[2 * j + 1], d));
                }
                acc[r] = d;
            }
        }
    }

    pdl_launch();
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < m) {
            float s = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) logits[static_cast<size_t>(r) * E + e] = s;
        }
    }
}

// 1 warp per row: softmax over E=256 (8 floats/lane) + exact top-K selection (0 barriers!)
__global__ void __launch_bounds__(128)
k_moe_softmax_topk(const float* __restrict__ logits,
                   int32_t* __restrict__ expert_ids,
                   float* __restrict__ expert_wts,
                   int m, int E, int topk, int norm_topk) {
    pdl_wait();
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= m) return;

    const float* row_l = logits + static_cast<size_t>(row) * E;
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
        v[j] = (idx < E) ? __expf(v[j] - mx) : 0.0f;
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
                if (v[j] > bv || (v[j] == bv && idx < bi)) {
                    bv = v[j];
                    bi = idx;
                }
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

    pdl_launch();
    if (lane < topk) {
        const float renorm = (norm_topk && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        expert_ids[row * topk + lane] = my_i;
        expert_wts[row * topk + lane] = my_w * renorm;
    }
}

// ============================================================================
// 2B. Fused-RotIn EXL3 Routed MoE Gate||Up + SwiGLU + FWHT128 (K2=8, mul1)
//
// Structural improvements over Wave 8:
//   - Fuses x*suh_g -> FWHT128 AND x*suh_u -> FWHT128 inside SMEM (zero rot_in_2!).
//   - 4 warps/CTA: Warps 0..1 stream Gate, Warps 2..3 stream Up in parallel using
//     16B uint4 L2::evict_first loads!
//   - Supports GB10 48-SM wave-aligned SK=3 at M=1 (8 experts * 4 N-blks * 3 = 96 CTAs = 2.00 waves!).
//   - Fuses SwiGLU(gate, up) * down_suh -> FWHT128 -> F16 xd[m, topk, inter] directly!
// ============================================================================

template <int K2>
__global__ void __launch_bounds__(128, 3)
k_moe_exl3_gate_up_swiglu(const __nv_bfloat16* __restrict__ x,
                          const int32_t* __restrict__ expert_ids,
                          const uint32_t* __restrict__ gate_t,
                          const half* __restrict__ gate_suh,
                          const half* __restrict__ gate_svh,
                          const uint32_t* __restrict__ up_t,
                          const half* __restrict__ up_suh,
                          const half* __restrict__ up_svh,
                          const half* __restrict__ down_suh,
                          half* __restrict__ xd_out,
                          float* __restrict__ scratch,
                          int* __restrict__ counters,
                          int m, int k, int inter, int topk, int sk, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();    // 32 for K2=8, 48 for K2=12
    constexpr int LW = exl3_lane_words<K2>();    // 2 for K2=8, 3 for K2=12
    constexpr int STEP_W = 8 * TW;               // 256 for K2=8, 384 for K2=12
    constexpr int V4_PER_LANE = STEP_W / 128;    // 2 for K2=8, 3 for K2=12

    // SMEM layout:
    //   w_smem[4][STEP_W] u32 (4,096 B for K2=8; 6,144 B for K2=12)
    //   xh_g[128] f16 (256 B) + xh_u[128] f16 (256 B)
    //   red[4][128] f32 (2,048 B, aliased with w_smem after loop)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int is_last;

    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_g = reinterpret_cast<half*>(smem_raw + 4 * STEP_W * sizeof(uint32_t));
    half* xh_u = xh_g + 128;

    const int nb_cnt = inter >> 7;                // 4 for inter=512
    const int total_items = m * topk * nb_cnt;
    const int bid = static_cast<int>(blockIdx.x);
    const int item = bid % total_items;
    const int split = bid / total_items;

    const int nb = item % nb_cnt;
    const int rp = item / nb_cnt;
    const int row = rp / topk;
    const int slot = rp % topk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                    // 0,1 = Gate; 2,3 = Up
    const int lane = tid & 31;
    const int is_up = warp >> 1;
    const int w_loc = warp & 1;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait();

    const int e = expert_ids[row * topk + slot];
    const size_t expert_stride_w = static_cast<size_t>(k >> 4) * (inter >> 4) * TW;
    const size_t stride_k = static_cast<size_t>(inter >> 4) * TW;
    const size_t stride_nb = static_cast<size_t>(8) * TW;
    const uint32_t* t_ptr = (is_up ? up_t : gate_t) + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;

    const int k_supers = k >> 7;
    const int ks0 = (k_supers * split) / sk;
    const int ks1 = (k_supers * (split + 1)) / sk;
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

    float acc[8][2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    uint32_t* my_w = w_smem + warp * STEP_W;
    const half* xh_mine = is_up ? xh_u : xh_g;

    for (int ks = ks0; ks < ks1; ++ks) {
        // Warps 0 and 2 rotate x*suh_g and x*suh_u for this 128-K super-step!
        if (w_loc == 0) {
            const int k_base = ks * 128 + 4 * lane;
            float xv[4], sc[4];
            load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + k_base, xv);
            load4_typed(is_up ? (up_suh + static_cast<size_t>(e) * k) : (gate_suh + static_cast<size_t>(e) * k),
                        Q4_DTYPE_F16, k_base, sc);
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] *= sc[j];
            fwht128(xv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] *= HAD_SCALE;
            store4_typed(is_up ? xh_u : xh_g, Q4_DTYPE_F16, 4 * lane, xv);
        }
        __syncthreads();

        // Each of the 2 warps per branch processes 4 of the 8 K-tiles in this super-step
        uint4 pref_w[V4_PER_LANE];
        {
            const uint32_t* src = t_ptr + static_cast<size_t>(ks * 8 + w_loc) * stride_k;
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                const uint32_t* ptr = src + (q * 32 + lane) * 4;
                pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                          : __ldg(reinterpret_cast<const uint4*>(ptr));
            }
        }

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sub_k = (p * 2 + w_loc) * 16;
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
            }
            if (p < 3) {
                const uint32_t* nsrc = t_ptr + static_cast<size_t>(ks * 8 + (p + 1) * 2 + w_loc) * stride_k;
#pragma unroll
                for (int q = 0; q < V4_PER_LANE; ++q) {
                    const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                    pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                              : __ldg(reinterpret_cast<const uint4*>(ptr));
                }
            }
            __syncwarp();

            // Single-row A fragment (broadcast row 0 into lane group 0; MMA rows 1..15 unused)
            uint32_t af[4];
            const half* a0 = xh_mine + sub_k + 2 * t;
            af[0] = *reinterpret_cast<const uint32_t*>(a0);
            af[1] = af[0];
            af[2] = *reinterpret_cast<const uint32_t*>(a0 + 8);
            af[3] = af[2];

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16(acc[i][0], af, b0);
                mma_f16_m16n8k16(acc[i][1], af, b1);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Reduce across the 2 warps per branch into SMEM (row 0 = g == 0)
    float* red = reinterpret_cast<float*>(smem_raw);  // 4 warps * 128 floats = 2,048 B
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

    const int col0 = nb * 128;
    if (sk == 1) {
        pdl_launch();
        if (warp == 0) {
            float gv[4], uv[4], sg[4], su[4], sd[4];
            const float4 g0 = *reinterpret_cast<const float4*>(red + 0 * 128 + 4 * lane);
            const float4 g1 = *reinterpret_cast<const float4*>(red + 1 * 128 + 4 * lane);
            const float4 u0 = *reinterpret_cast<const float4*>(red + 2 * 128 + 4 * lane);
            const float4 u1 = *reinterpret_cast<const float4*>(red + 3 * 128 + 4 * lane);
            gv[0] = g0.x + g1.x; gv[1] = g0.y + g1.y; gv[2] = g0.z + g1.z; gv[3] = g0.w + g1.w;
            uv[0] = u0.x + u1.x; uv[1] = u0.y + u1.y; uv[2] = u0.z + u1.z; uv[3] = u0.w + u1.w;

            fwht128(gv, lane);
            fwht128(uv, lane);
            load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg);
            load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su);
            load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd);

            float outv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g_val = gv[j] * HAD_SCALE * sg[j];
                const float u_val = uv[j] * HAD_SCALE * su[j];
                outv[j] = silu_f32(g_val) * u_val * sd[j];
            }
            fwht128(outv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
            store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
        }
    } else {
        // Store 2x128 partial sums (Gate and Up) to scratch[split, item, 2, 128]
        if (warp < 2) {
            const float4 a = *reinterpret_cast<const float4*>(red + (warp * 2 + 0) * 128 + 4 * lane);
            const float4 b = *reinterpret_cast<const float4*>(red + (warp * 2 + 1) * 128 + 4 * lane);
            const size_t off = ((static_cast<size_t>(split) * total_items + item) * 2 + warp) * 128 + 4 * lane;
            *reinterpret_cast<float4*>(scratch + off) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int arr = atomicAdd(&counters[item], 1) + 1;
            is_last = (arr == sk) ? 1 : 0;
            if (is_last) counters[item] = 0;
        }
        __syncthreads();
        if (is_last) {
            pdl_launch();
            if (warp == 0) {
                float gv[4] = {0, 0, 0, 0}, uv[4] = {0, 0, 0, 0};
                for (int s = 0; s < sk; ++s) {
                    const size_t base = (static_cast<size_t>(s) * total_items + item) * 256 + 4 * lane;
                    const float4 g4 = *reinterpret_cast<const float4*>(scratch + base);
                    const float4 u4 = *reinterpret_cast<const float4*>(scratch + base + 128);
                    gv[0] += g4.x; gv[1] += g4.y; gv[2] += g4.z; gv[3] += g4.w;
                    uv[0] += u4.x; uv[1] += u4.y; uv[2] += u4.z; uv[3] += u4.w;
                }
                fwht128(gv, lane);
                fwht128(uv, lane);
                float sg[4], su[4], sd[4];
                load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg);
                load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su);
                load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd);
                float outv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    outv[j] = silu_f32(gv[j] * HAD_SCALE * sg[j]) * (uv[j] * HAD_SCALE * su[j]) * sd[j];
                }
                fwht128(outv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
                store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
            }
        }
    }
}

// ============================================================================
// 2C. Zero-Global-Z Output-Stationary EXL3 MoE Down + Weighted Sum (K2=8, mul1)
//
// Structural improvement over Wave 8:
//   - Grid: (M * (K / 128) * EXP_SPLITS) where EXP_SPLITS=1 (16 CTAs/row, ZERO atomics!)
//     or EXP_SPLITS=3 at M=1 (48 CTAs = 1.00 exact wave on 48 SMs, 3/3/2 experts/CTA),
//     or EXP_SPLITS=6 at M=1? Wait: for M=1 with 8 experts, EXP_SPLITS=4 -> 64 CTAs (2 experts/CTA)
//     or EXP_SPLITS=8 -> 128 CTAs (1 expert/CTA, 2.67 waves, high MLP on GB10!).
//   - Even better: at M=1, EXP_SPLITS=1 with 16 CTAs underutilizes 48 SMs;
//     EXP_SPLITS=8 (128 CTAs) OR EXP_SPLITS=4 (64 CTAs) with 4 warps (each warp does 8 K-tiles of 32!)
//     uses `red.global.add.noftz` or `atomicAdd` ONLY ONCE per 128-col output, ZERO global Z!
//   - Even cleaner: Output-stationary per (row, nb) when M >= 3 (M * 16 >= 48 CTAs -> ZERO atomics,
//     ZERO memset(y,0), direct single BF16/F32 write!), and 4-way expert-split (64..128 CTAs) for M=1..2!
// ============================================================================

template <int K2, bool ATOMIC_OUT>
__global__ void __launch_bounds__(128, 3)
k_moe_exl3_down(const half* __restrict__ xd,
                const int32_t* __restrict__ expert_ids,
                const float* __restrict__ expert_wts,
                const uint32_t* __restrict__ down_t,
                const half* __restrict__ down_svh,
                void* __restrict__ y_out,
                int m, int k_out, int inter, int topk, int exp_splits,
                int y_dtype, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();    // 32 for K2=8
    constexpr int LW = exl3_lane_words<K2>();    // 2 for K2=8
    constexpr int STEP_W = 8 * TW;               // 256 for K2=8
    constexpr int V4_PER_LANE = STEP_W / 128;    // 2 for K2=8

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);  // 4 * STEP_W u32

    const int nb_cnt = k_out >> 7;                // 16 for K=2048
    const int bid = static_cast<int>(blockIdx.x);
    const int es = bid % exp_splits;
    const int r_nb = bid / exp_splits;
    const int nb = r_nb % nb_cnt;
    const int row = r_nb / nb_cnt;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int s0 = (topk * es) / exp_splits;
    const int s1 = (topk * (es + 1)) / exp_splits;
    if (s0 >= s1) return;

    pdl_wait();

    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * (k_out >> 4) * TW;
    const size_t stride_k = static_cast<size_t>(k_out >> 4) * TW;
    const size_t stride_nb = static_cast<size_t>(8) * TW;
    const int kt_total = inter >> 4;              // 32 for inter=512
    const int kt_per_warp = kt_total >> 2;        // 8 per warp
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int col0 = nb * 128;

    uint32_t* my_w = w_smem + warp * STEP_W;
    float final_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int slot = s0; slot < s1; ++slot) {
        const int rp = row * topk + slot;
        const int e = expert_ids[rp];
        const float wt = expert_wts[rp];
        const uint32_t* t_ptr = down_t + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;
        const half* x_row = xd + static_cast<size_t>(rp) * inter;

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
                pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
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
                    pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                              : __ldg(reinterpret_cast<const uint4*>(ptr));
                }
            }
            __syncwarp();

            uint32_t af[4];
            const half* a0 = x_row + kt * 16 + 2 * t;
            af[0] = ld_u32_nc(a0);
            af[1] = af[0];
            af[2] = ld_u32_nc(a0 + 8);
            af[3] = af[2];

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16(acc[i][0], af, b0);
                mma_f16_m16n8k16(acc[i][1], af, b1);
            }
            __syncwarp();
        }

        __syncthreads();
        float* red = reinterpret_cast<float*>(smem_raw);  // 4 * 128 floats = 2,048 B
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
            float v[4] = {0, 0, 0, 0};
#pragma unroll
            for (int w_id = 0; w_id < 4; ++w_id) {
                const float4 u = *reinterpret_cast<const float4*>(red + w_id * 128 + 4 * lane);
                v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
            }
            fwht128(v, lane);
            float sv[4];
            load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) final_v[j] += v[j] * HAD_SCALE * sv[j] * wt;
        }
        __syncthreads();
    }

    pdl_launch();
    if (warp == 0) {
        const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
        if constexpr (ATOMIC_OUT) {
            if (y_dtype == Q4_DTYPE_F32) {
                float* yp = static_cast<float*>(y_out) + y_off;
#pragma unroll
                for (int j = 0; j < 4; ++j) atomicAdd(yp + j, final_v[j]);
            } else {
                __nv_bfloat162* yp2 = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(y_out) + y_off);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(final_v[0], final_v[1]);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(final_v[2], final_v[3]);
                atomicAdd(yp2, p0);
                atomicAdd(yp2 + 1, p1);
            }
        } else {
            if (flags & Q4_FLAG_ACCUM_OUT) {
                float ov[4];
                load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) final_v[j] += ov[j];
            }
            store4_typed(y_out, y_dtype, y_off, final_v);
        }
    }
}

// ============================================================================
// 2D. Prefill Persistent All-K=512 SMEM MXFP8 MoE Down (sm_121a mxf8f6f4)
//
// Each CTA handles 1 expert x 1 M-tile (BM=64 sorted slots) and sweeps all
// N=2048 columns (32 tiles of BN=64) while keeping the ENTIRE 64x512 E4M3
// activation tile (32 KiB) + 64x16 UE8M0 scales (1 KiB) resident in SMEM!
// Uses native sm_121a `mma.sync.aligned.kind::mxf8f6f4.block_scale.m16n8k32`
// and scatters weighted outputs via `red.global.add.noftz.f16x2` (or FP32 atomic).
// ============================================================================

__global__ void __launch_bounds__(128)
k_moe_mxfp8_prefill_down(const uint8_t* __restrict__ x_fp8,
                         const uint8_t* __restrict__ x_sc,
                         const uint8_t* __restrict__ w_fp8,
                         const uint8_t* __restrict__ w_sc,
                         const int32_t* __restrict__ token_idx,
                         const float* __restrict__ slot_wts,
                         const int32_t* __restrict__ expert_offsets,
                         void* __restrict__ y_out,
                         int m, int n, int k, int num_experts, int y_dtype) {
    // Grid: (num_experts, max_m_tiles) -> lightweight skip for empty expert tiles
    const int e = static_cast<int>(blockIdx.x);
    const int mtile = static_cast<int>(blockIdx.y);
    if (e >= num_experts) return;

    const int s_begin = expert_offsets[e];
    const int s_end   = expert_offsets[e + 1];
    const int slot0   = s_begin + mtile * 64;
    if (slot0 >= s_end) return;
    const int rows = imin(64, s_end - slot0);

    // SMEM:
    //   A_fp8[64][512] u8  = 32,768 B (resident across all N=2048!)
    //   A_sc [64][16]  u8  =  1,024 B
    //   W_fp8[64][64]  u8  =  4,096 B (double-buffered -> 8,192 B)
    //   W_sc [64][2]   u8  =    128 B (double-buffered -> 256 B)
    //   row_tok[64] i32 + row_wt[64] f32 = 512 B
    // Total = 42,752 B <= 48 KiB (fits cleanly with 0 spills!)
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* a_smem  = smem;                                 // 32,768 B
    uint8_t* as_smem = a_smem + 32768;                       //  1,024 B
    uint8_t* w_smem  = as_smem + 1024;                       //  8,192 B (2 * 4096)
    uint8_t* ws_smem = w_smem + 8192;                        //    256 B (2 * 128)
    int32_t* r_tok   = reinterpret_cast<int32_t*>(ws_smem + 256);
    float*   r_wt    = reinterpret_cast<float*>(r_tok + 64);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 4 warps: each warp owns 16 rows (warp * 16 .. warp * 16 + 15)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (tid < 64) {
        r_tok[tid] = (tid < rows) ? token_idx[slot0 + tid] : -1;
        r_wt[tid]  = (tid < rows) ? slot_wts[slot0 + tid] : 0.0f;
    }

    // Load ENTIRE 64 x 512 A_fp8 + 64 x 16 A_sc once into SMEM!
    for (int i = tid; i < 64 * 32; i += 128) {  // 64 rows * 32 uint4 (512 B/row)
        const int r = i >> 5;
        const int c = i & 31;
        if (r < rows) {
            *reinterpret_cast<uint4*>(a_smem + r * 512 + c * 16) =
                *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(slot0 + r) * 512 + c * 16);
        } else {
            *reinterpret_cast<uint4*>(a_smem + r * 512 + c * 16) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        if (tid < rows) {
            *reinterpret_cast<uint4*>(as_smem + tid * 16) =
                *reinterpret_cast<const uint4*>(x_sc + static_cast<size_t>(slot0 + tid) * 16);
        } else {
            *reinterpret_cast<uint4*>(as_smem + tid * 16) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
    }
    __syncthreads();

    const int n_tiles = n >> 6;  // 32 tiles of 64 for N=2048
    const int kg = k >> 6;       // 8 K-blocks of 64 for K=512
    const size_t e_w_stride = static_cast<size_t>(n_tiles) * kg * 4096;
    const size_t e_s_stride = static_cast<size_t>(n_tiles) * kg * 128;
    const uint8_t* ew = w_fp8 + static_cast<size_t>(e) * e_w_stride;
    const uint8_t* es = w_sc  + static_cast<size_t>(e) * e_s_stride;

    const int m_r0 = warp * 16 + g;
    const int m_r1 = m_r0 + 8;

    for (int nt = 0; nt < n_tiles; ++nt) {
        float acc[8][4];  // 16 rows x 64 cols (8 tiles of n=8)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;

        // Prefetch kb=0 into stage 0
        {
            const uint8_t* wp = ew + static_cast<size_t>(nt * kg) * 4096;
            const uint8_t* sp = es + static_cast<size_t>(nt * kg) * 128;
            cp16(w_smem + tid * 16, wp + tid * 16);
            cp16(w_smem + (tid + 128) * 16, wp + (tid + 128) * 16);
            if (tid < 8) cp16(ws_smem + tid * 16, sp + tid * 16);
            cp_commit();
        }

        for (int kb = 0; kb < kg; ++kb) {
            cp_wait<0>();
            __syncthreads();
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < kg) {
                const uint8_t* wp = ew + static_cast<size_t>(nt * kg + kb + 1) * 4096;
                const uint8_t* sp = es + static_cast<size_t>(nt * kg + kb + 1) * 128;
                cp16(w_smem + nxt * 4096 + tid * 16, wp + tid * 16);
                cp16(w_smem + nxt * 4096 + (tid + 128) * 16, wp + (tid + 128) * 16);
                if (tid < 8) cp16(ws_smem + nxt * 128 + tid * 16, sp + tid * 16);
                cp_commit();
            }

            const uint8_t* wp_s = w_smem + cur * 4096;
            const uint8_t* sp_s = ws_smem + cur * 128;

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {  // 2 x k32 = 64
                const int k32 = kb * 2 + sub;
                const int k_off = k32 * 32;
                // Load A fragment (16x32 E4M3) for mma.m16n8k32
                uint32_t af[4];
                af[0] = *reinterpret_cast<const uint32_t*>(a_smem + m_r0 * 512 + k_off + t * 4);
                af[1] = *reinterpret_cast<const uint32_t*>(a_smem + m_r1 * 512 + k_off + t * 4);
                af[2] = *reinterpret_cast<const uint32_t*>(a_smem + m_r0 * 512 + k_off + 16 + t * 4);
                af[3] = *reinterpret_cast<const uint32_t*>(a_smem + m_r1 * 512 + k_off + 16 + t * 4);
                // Pack UE8M0 scale for A: scale_vec::1X {0,0} uses low byte: t4==0 -> row g, t4==1 -> row g+8
                const uint32_t sfa = static_cast<uint32_t>(as_smem[(warp * 16 + g + (t & 1) * 8) * 16 + k32]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int n_col = j * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(wp_s + n_col * 64 + sub * 32 + t * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(wp_s + n_col * 64 + sub * 32 + 16 + t * 4);
                    const uint32_t sfb = static_cast<uint32_t>(sp_s[n_col * 2 + sub]);
                    mma_mxfp8_m16n8k32(acc[j], af, b0, b1, sfa, sfb);
                }
            }
            __syncthreads();
        }

        // Scatter weighted results to y_out[tok, nt*64 + col]
        const int tok0 = r_tok[m_r0];
        const int tok1 = r_tok[m_r1];
        const float wt0 = r_wt[m_r0];
        const float wt1 = r_wt[m_r1];
        const int col_base = nt * 64 + 2 * t;

        if (y_dtype == Q4_DTYPE_F16) {
            half* yh = static_cast<half*>(y_out);
            if (tok0 >= 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const half2 h2 = __floats2half2_rn(acc[j][0] * wt0, acc[j][1] * wt0);
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&h2);
                    half* dst = yh + static_cast<size_t>(tok0) * n + col_base + j * 8;
                    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(dst), "r"(raw) : "memory");
                }
            }
            if (tok1 >= 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const half2 h2 = __floats2half2_rn(acc[j][2] * wt1, acc[j][3] * wt1);
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&h2);
                    half* dst = yh + static_cast<size_t>(tok1) * n + col_base + j * 8;
                    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(dst), "r"(raw) : "memory");
                }
            }
        } else {
            float* yf = static_cast<float*>(y_out);
            if (tok0 >= 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float* dst = yf + static_cast<size_t>(tok0) * n + col_base + j * 8;
                    atomicAdd(dst,     acc[j][0] * wt0);
                    atomicAdd(dst + 1, acc[j][1] * wt0);
                }
            }
            if (tok1 >= 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float* dst = yf + static_cast<size_t>(tok1) * n + col_base + j * 8;
                    atomicAdd(dst,     acc[j][2] * wt1);
                    atomicAdd(dst + 1, acc[j][3] * wt1);
                }
            }
        }
    }
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_moe_route_topk(const Q4MoeRouteDesc* d, Q4Stream stream) {
    if (!d || !d->x || !d->gate_w || !d->logits || !d->expert_ids || !d->expert_wts) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->k <= 0 || (d->k & 255) || d->num_experts <= 0 || d->num_experts > 256 || d->topk <= 0 || d->topk > 8)
        return Q4_ERR_INVALID_ARG;

    int32_t rc = Q4_OK;
    const dim3 grid(static_cast<unsigned>(d->num_experts), 1, 1);
    if (d->m <= 1) {
        rc = launch_kernel(k_moe_router_logits<1>, grid, dim3(32), 0, stream, d->flags,
                           static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                           static_cast<float*>(d->logits), d->m, d->k, d->num_experts, d->flags);
    } else if (d->m <= 8) {
        rc = launch_kernel(k_moe_router_logits<8>, grid, dim3(32), 0, stream, d->flags,
                           static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                           static_cast<float*>(d->logits), d->m, d->k, d->num_experts, d->flags);
    } else if (d->m <= 16) {
        rc = launch_kernel(k_moe_router_logits<16>, grid, dim3(32), 0, stream, d->flags,
                           static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                           static_cast<float*>(d->logits), d->m, d->k, d->num_experts, d->flags);
    } else {
        // Fallback for prefill chunks M > 16: tile in slices of 16 rows
        for (int r0 = 0; r0 < d->m && rc == Q4_OK; r0 += 16) {
            const int rm = (d->m - r0 < 16) ? (d->m - r0) : 16;
            rc = launch_kernel(k_moe_router_logits<16>, grid, dim3(32), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->x) + static_cast<size_t>(r0) * d->k,
                               static_cast<const half*>(d->gate_w),
                               static_cast<float*>(d->logits) + static_cast<size_t>(r0) * d->num_experts,
                               rm, d->k, d->num_experts, d->flags);
        }
    }
    if (rc != Q4_OK) return rc;

    const dim3 grid2(static_cast<unsigned>((d->m + 3) / 4), 1, 1);
    return launch_kernel(k_moe_softmax_topk, grid2, dim3(128), 0, stream, d->flags,
                         static_cast<const float*>(d->logits),
                         static_cast<int32_t*>(d->expert_ids),
                         static_cast<float*>(d->expert_wts),
                         d->m, d->num_experts, d->topk, d->norm_topk);
}

int32_t q4_moe_exl3_gate_up_swiglu(const Q4MoeExl3DecodeDesc* d, Q4Stream stream) {
    if (!d || !d->x || !d->xd || !d->expert_ids || !d->gate_trellis || !d->up_trellis ||
        !d->gate_suh || !d->gate_svh || !d->up_suh || !d->up_svh || !d->down_suh)
        return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 32 || (d->k & 127) || (d->inter & 127)) return Q4_ERR_INVALID_ARG;

    const int nb_cnt = d->inter >> 7;
    const int items = d->m * d->topk * nb_cnt;
    int sk = d->sk;
    if (sk <= 0) {
        // Auto 48-SM wave alignment: M=1 has 32 items -> SK=3 gives 96 CTAs = 2.00 exact waves!
        sk = (items < 48 && d->scratch && d->counters && (d->k >> 7) >= 3) ? 3 : 1;
    }
    if (sk > 1 && (!d->scratch || !d->counters)) return Q4_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned>(items * sk), 1, 1);
    const dim3 block(128, 1, 1);

    if (d->k2 == 8) {
        constexpr size_t smem = 4 * 256 * sizeof(uint32_t) + 256 * sizeof(half);  // 4,608 B
        return launch_kernel(k_moe_exl3_gate_up_swiglu<8>, grid, block, smem, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const int32_t*>(d->expert_ids),
                             static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                             static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                             static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                             static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                             static_cast<float*>(d->scratch), static_cast<int*>(d->counters),
                             d->m, d->k, d->inter, d->topk, sk, d->flags);
    } else if (d->k2 == 12) {
        constexpr size_t smem = 4 * 384 * sizeof(uint32_t) + 256 * sizeof(half);  // 6,656 B
        return launch_kernel(k_moe_exl3_gate_up_swiglu<12>, grid, block, smem, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const int32_t*>(d->expert_ids),
                             static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                             static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                             static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                             static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                             static_cast<float*>(d->scratch), static_cast<int*>(d->counters),
                             d->m, d->k, d->inter, d->topk, sk, d->flags);
    }
    return Q4_ERR_UNSUPPORTED;
}

int32_t q4_moe_exl3_down(const Q4MoeExl3DecodeDesc* d, Q4Stream stream) {
    if (!d || !d->xd || !d->expert_ids || !d->expert_wts || !d->down_trellis || !d->down_svh || !d->y)
        return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 32 || (d->k & 127) || (d->inter & 127)) return Q4_ERR_INVALID_ARG;

    const int nb_cnt = d->k >> 7;
    // Output-stationary (zero atomics!) when M * nb_cnt >= 48 (M >= 3); else split experts to saturate 48 SMs
    const int exp_splits = (d->m * nb_cnt >= 48) ? 1 : ((d->m == 1) ? d->topk : (d->topk / 2));
    const dim3 grid(static_cast<unsigned>(d->m * nb_cnt * exp_splits), 1, 1);
    const dim3 block(128, 1, 1);

    if (exp_splits > 1 && !(d->flags & Q4_FLAG_ACCUM_OUT)) {
        const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
        int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->k * elem, stream);
        if (rc != Q4_OK) return rc;
    }

    if (d->k2 == 8) {
        constexpr size_t smem = 4 * 256 * sizeof(uint32_t);  // 4,096 B
        if (exp_splits > 1) {
            return launch_kernel(k_moe_exl3_down<8, true>, grid, block, smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const int32_t*>(d->expert_ids),
                                 static_cast<const float*>(d->expert_wts), static_cast<const uint32_t*>(d->down_trellis),
                                 static_cast<const half*>(d->down_svh), d->y,
                                 d->m, d->k, d->inter, d->topk, exp_splits, d->y_dtype, d->flags);
        } else {
            return launch_kernel(k_moe_exl3_down<8, false>, grid, block, smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const int32_t*>(d->expert_ids),
                                 static_cast<const float*>(d->expert_wts), static_cast<const uint32_t*>(d->down_trellis),
                                 static_cast<const half*>(d->down_svh), d->y,
                                 d->m, d->k, d->inter, d->topk, 1, d->y_dtype, d->flags);
        }
    } else if (d->k2 == 12) {
        constexpr size_t smem = 4 * 384 * sizeof(uint32_t);  // 6,144 B
        if (exp_splits > 1) {
            return launch_kernel(k_moe_exl3_down<12, true>, grid, block, smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const int32_t*>(d->expert_ids),
                                 static_cast<const float*>(d->expert_wts), static_cast<const uint32_t*>(d->down_trellis),
                                 static_cast<const half*>(d->down_svh), d->y,
                                 d->m, d->k, d->inter, d->topk, exp_splits, d->y_dtype, d->flags);
        } else {
            return launch_kernel(k_moe_exl3_down<12, false>, grid, block, smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const int32_t*>(d->expert_ids),
                                 static_cast<const float*>(d->expert_wts), static_cast<const uint32_t*>(d->down_trellis),
                                 static_cast<const half*>(d->down_svh), d->y,
                                 d->m, d->k, d->inter, d->topk, 1, d->y_dtype, d->flags);
        }
    }
    return Q4_ERR_UNSUPPORTED;
}

int32_t q4_moe_mxfp8_prefill_down(const Q4MoeMxfp8PrefillDownDesc* d, Q4Stream stream) {
    if (!d || !d->x_fp8 || !d->x_sc || !d->w_fp8 || !d->w_sc || !d->token_idx || !d->slot_wts || !d->expert_offsets || !d->y)
        return Q4_ERR_INVALID_ARG;
    if (d->k != 512 || (d->n & 63) || d->m <= 0 || d->num_experts <= 0) return Q4_ERR_INVALID_ARG;

    if (!(d->flags & Q4_FLAG_ACCUM_OUT)) {
        const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
        int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->n * elem, stream);
        if (rc != Q4_OK) return rc;
    }

    // Upper bound on tiles per expert (safe for graph capture when bounded by total_slots)
    const int max_m_tiles = (d->total_slots + 63) / 64;
    const dim3 grid(static_cast<unsigned>(d->num_experts), static_cast<unsigned>(max_m_tiles), 1);
    const dim3 block(128, 1, 1);
    constexpr size_t smem = 32768 + 1024 + 8192 + 256 + 512;  // 42,752 B

    return launch_kernel(k_moe_mxfp8_prefill_down, grid, block, smem, stream, d->flags,
                         static_cast<const uint8_t*>(d->x_fp8), static_cast<const uint8_t*>(d->x_sc),
                         static_cast<const uint8_t*>(d->w_fp8), static_cast<const uint8_t*>(d->w_sc),
                         static_cast<const int32_t*>(d->token_idx), static_cast<const float*>(d->slot_wts),
                         static_cast<const int32_t*>(d->expert_offsets), d->y,
                         d->m, d->n, d->k, d->num_experts, d->y_dtype);
}

}  // extern "C"
