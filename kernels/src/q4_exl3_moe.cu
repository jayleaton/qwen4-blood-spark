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

// Static .bss completion counter for single-launch fused MoE Router (4 B, auto-reset by last CTA!)
__device__ int g_router_done = 0;

// In-warp exact softmax + top-K selection over E <= 256 logits (1 warp per row, 0 barriers!)
__device__ __forceinline__ void warp_softmax_topk(const float* __restrict__ row_l,
                                                  int32_t* __restrict__ out_ids,
                                                  float* __restrict__ out_wts,
                                                  int E, int topk, int norm_topk, int lane) {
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
        out_ids[lane] = my_i;
        out_wts[lane] = my_w * renorm;
    }
}

// Single-launch fused M=1 MoE Router: 64 CTAs (exact 4 experts/CTA for E=256, 0% imbalance!), 4 warps (128t):
//   - Holds entire warp slice of x[512] (16 floats/lane) IN REGISTERS -> ZERO x_s SMEM, ZERO pre-loop barrier!
//   - Each CTA processes exact 4 experts across 4 K-warps (512 K-elems/warp) with 2-ahead weight prefetch
//   - Last arriving CTA runs warp_softmax_topk!
__global__ void __launch_bounds__(128, 6)
k_moe_route_fused_m1(const __nv_bfloat16* __restrict__ x,
                     const half* __restrict__ w,
                     float* __restrict__ logits,
                     int32_t* __restrict__ expert_ids,
                     float* __restrict__ expert_wts,
                     int k, int E, int topk, int norm_topk, uint32_t flags) {
    __shared__ float w_part[6][4];
    __shared__ int is_last;

    const int n_ctas = static_cast<int>(gridDim.x);
    const int bid    = static_cast<int>(blockIdx.x);
    const int e_start = (E * bid) / n_ctas;
    const int e_end   = (E * (bid + 1)) / n_ctas;  // exact 4 experts/CTA for E=256, grid=64!
    const int n_exp   = e_end - e_start;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> splits K=2048 into 4 quarters (512 each = 2 uint4/lane!)
    const int lane = tid & 31;
    const int k0   = warp * 512;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    auto ld_w = [&](int e, int kk) -> uint4 {
        const half* wp = w + static_cast<size_t>(e) * k + kk + lane * 8;
        return (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    };

    // Weight-first PDL: prefetch first expert's 2 uint4 weights BEFORE pdl_wait()!
    uint4 w_p0 = (n_exp > 0) ? ld_w(e_start, k0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_p1 = (n_exp > 0) ? ld_w(e_start, k0 + 256) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    // Load this lane's 16 BF16 elements of x ONCE directly into registers (ZERO SMEM, ZERO barrier!)
    const uint4 xu0 = __ldg(reinterpret_cast<const uint4*>(x + k0 + lane * 8));
    const uint4 xu1 = __ldg(reinterpret_cast<const uint4*>(x + k0 + 256 + lane * 8));
    const uint32_t xr0[4] = {xu0.x, xu0.y, xu0.z, xu0.w};
    const uint32_t xr1[4] = {xu1.x, xu1.y, xu1.z, xu1.w};
    float2 xf0[4], xf1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        xf0[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr0[j]));
        xf1[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr1[j]));
    }

    for (int ei = 0; ei < n_exp; ++ei) {
        const int e = e_start + ei;
        uint4 w_n0 = (ei + 1 < n_exp) ? ld_w(e + 1, k0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w_n1 = (ei + 1 < n_exp) ? ld_w(e + 1, k0 + 256) : make_uint4(0u, 0u, 0u, 0u);

        float acc = 0.0f;
        const uint32_t wraw0[4] = {w_p0.x, w_p0.y, w_p0.z, w_p0.w};
        const uint32_t wraw1[4] = {w_p1.x, w_p1.y, w_p1.z, w_p1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wraw0[j]));
            acc = __fmaf_rn(xf0[j].x, wf0.x, __fmaf_rn(xf0[j].y, wf0.y, acc));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wraw1[j]));
            acc = __fmaf_rn(xf1[j].x, wf1.x, __fmaf_rn(xf1[j].y, wf1.y, acc));
        }
        w_p0 = w_n0;
        w_p1 = w_n1;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) w_part[ei][warp] = acc;
    }
    __syncthreads();

    if (tid < n_exp) {
        logits[e_start + tid] = w_part[tid][0] + w_part[tid][1] + w_part[tid][2] + w_part[tid][3];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(&g_router_done, 1) + 1;
        is_last = (arr == n_ctas) ? 1 : 0;
        if (is_last) g_router_done = 0;
    }
    __syncthreads();

    if (is_last && warp == 0) {
        warp_softmax_topk(logits, expert_ids, expert_wts, E, topk, norm_topk, lane);
        pdl_launch();
    }
}

// Single-launch fused M=2..8192 MoE Router: 64 CTAs per 16-row slice (4 experts/CTA, 4 warps = 128t),
// SMEM x_s[MAX_M][256] shared across all 4 experts + last CTA per m_blk runs softmax+top-K!
__device__ int g_router_done_blk[512];

// Wave 6 4-Expert Simultaneous Register-Resident MoE Router Logits (M=9..256, K=2048, 0-ULP [ROW0-INV] vs M=1!):
//   - 128t (4 K-warps = exact 512-K quarter split matching k_moe_route_fused_m1 bit-for-bit!), ZERO K-loop barriers!
//   - Holds 4 experts unpacked in registers, loops r = 0..m_loc-1 ONCE:
//     4x fewer x loads, 4x fewer BF16->FP32 converts, 4 independent FMA chains, coalesced float4 logit stores!
//   - ZERO __threadfence(), ZERO g_router_done_blk atomics: PDL-chains directly into parallel k_moe_softmax_topk (1 warp/row)!
template <int MAX_M>
__global__ void __launch_bounds__(128, 4)
k_moe_route_logits_k2048_sim4(const __nv_bfloat16* __restrict__ x,
                              const half* __restrict__ w,
                              float* __restrict__ logits,
                              int m, int E, uint32_t flags) {
    __shared__ float w_part[MAX_M][4][4];

    const int m_blk = static_cast<int>(blockIdx.y);
    const int r0    = m_blk * MAX_M;
    const int m_loc = imin(MAX_M, m - r0);
    if (m_loc <= 0) {
        pdl_launch();
        return;
    }

    const int bid     = static_cast<int>(blockIdx.x);
    const int e_start = bid * 4;
    const int n_exp   = imin(4, E - e_start);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k0   = warp * 512;

    const bool use_evict = (flags & Q4_FLAG_EVICT_FIRST) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;
    auto ld_w = [&](int e, int kk) -> uint4 {
        if (e >= E) return make_uint4(0u, 0u, 0u, 0u);
        const half* wp = w + static_cast<size_t>(e) * 2048 + kk + lane * 8;
        return use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    };

    // Weight-first PDL: fetch all 4 experts BEFORE pdl_wait()!
    uint4 w_p0[4], w_p1[4];
#pragma unroll
    for (int ei = 0; ei < 4; ++ei) {
        w_p0[ei] = ld_w(e_start + ei, k0);
        w_p1[ei] = ld_w(e_start + ei, k0 + 256);
    }
    pdl_wait();

    float2 wf0[4][4], wf1[4][4];
#pragma unroll
    for (int ei = 0; ei < 4; ++ei) {
        const uint32_t r0w[4] = {w_p0[ei].x, w_p0[ei].y, w_p0[ei].z, w_p0[ei].w};
        const uint32_t r1w[4] = {w_p1[ei].x, w_p1[ei].y, w_p1[ei].z, w_p1[ei].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[ei][j] = __half22float2(*reinterpret_cast<const half2*>(&r0w[j]));
            wf1[ei][j] = __half22float2(*reinterpret_cast<const half2*>(&r1w[j]));
        }
    }

    for (int r = 0; r < m_loc; ++r) {
        const __nv_bfloat16* xr = x + static_cast<size_t>(r0 + r) * 2048 + k0 + lane * 8;
        const uint4 xu0 = __ldg(reinterpret_cast<const uint4*>(xr));
        const uint4 xu1 = __ldg(reinterpret_cast<const uint4*>(xr + 256));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        {
            const uint32_t xr0[4] = {xu0.x, xu0.y, xu0.z, xu0.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr0[j]));
                a0 = __fmaf_rn(xf.x, wf0[0][j].x, __fmaf_rn(xf.y, wf0[0][j].y, a0));
                a1 = __fmaf_rn(xf.x, wf0[1][j].x, __fmaf_rn(xf.y, wf0[1][j].y, a1));
                a2 = __fmaf_rn(xf.x, wf0[2][j].x, __fmaf_rn(xf.y, wf0[2][j].y, a2));
                a3 = __fmaf_rn(xf.x, wf0[3][j].x, __fmaf_rn(xf.y, wf0[3][j].y, a3));
            }
        }
        {
            const uint32_t xr1[4] = {xu1.x, xu1.y, xu1.z, xu1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr1[j]));
                a0 = __fmaf_rn(xf.x, wf1[0][j].x, __fmaf_rn(xf.y, wf1[0][j].y, a0));
                a1 = __fmaf_rn(xf.x, wf1[1][j].x, __fmaf_rn(xf.y, wf1[1][j].y, a1));
                a2 = __fmaf_rn(xf.x, wf1[2][j].x, __fmaf_rn(xf.y, wf1[2][j].y, a2));
                a3 = __fmaf_rn(xf.x, wf1[3][j].x, __fmaf_rn(xf.y, wf1[3][j].y, a3));
            }
        }
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, sh);
            a1 += __shfl_xor_sync(0xffffffffu, a1, sh);
            a2 += __shfl_xor_sync(0xffffffffu, a2, sh);
            a3 += __shfl_xor_sync(0xffffffffu, a3, sh);
        }
        if (lane == 0) {
            w_part[r][0][warp] = a0;
            w_part[r][1][warp] = a1;
            w_part[r][2][warp] = a2;
            w_part[r][3][warp] = a3;
        }
    }
    __syncthreads();

    if (tid < m_loc) {
        const float s0 = w_part[tid][0][0] + w_part[tid][0][1] + w_part[tid][0][2] + w_part[tid][0][3];
        const float s1 = w_part[tid][1][0] + w_part[tid][1][1] + w_part[tid][1][2] + w_part[tid][1][3];
        const float s2 = w_part[tid][2][0] + w_part[tid][2][1] + w_part[tid][2][2] + w_part[tid][2][3];
        const float s3 = w_part[tid][3][0] + w_part[tid][3][1] + w_part[tid][3][2] + w_part[tid][3][3];
        float* dst = logits + static_cast<size_t>(r0 + tid) * E + e_start;
        if (((E & 3) == 0) && (n_exp == 4)) {
            *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
        } else {
            if (n_exp > 0) dst[0] = s0;
            if (n_exp > 1) dst[1] = s1;
            if (n_exp > 2) dst[2] = s2;
            if (n_exp > 3) dst[3] = s3;
        }
    }
    __syncthreads();
    pdl_launch();
}

// Fast 4-K-quarter M=2..8192 MoE Router for K=2048:
//   - EXP_PER_CTA=2 (128 CTAs/m_blk) for M<=32, EXP_PER_CTA=4 (64 CTAs/m_blk) for M>32 (higher L1 x reuse!)
//   - 4 K-warps (exact 512-K quarter split matching k_moe_route_fused_m1 -> 0-ULP!), 0 K-loop barriers!
template <int MAX_M, int EXP_PER_CTA>
__global__ void __launch_bounds__(128, 8)
k_moe_route_fused_batch_k2048(const __nv_bfloat16* __restrict__ x,
                              const half* __restrict__ w,
                              float* __restrict__ logits,
                              int32_t* __restrict__ expert_ids,
                              float* __restrict__ expert_wts,
                              int m, int E, int topk, int norm_topk, uint32_t flags) {
    __shared__ float w_part[EXP_PER_CTA][MAX_M][4];
    __shared__ int is_last;

    const int m_blk = static_cast<int>(blockIdx.y);
    const int r0    = m_blk * MAX_M;
    const int m_loc = imin(MAX_M, m - r0);
    if (m_loc <= 0) return;

    const int bid     = static_cast<int>(blockIdx.x);
    const int e_start = bid * EXP_PER_CTA;
    const int n_exp   = imin(EXP_PER_CTA, E - e_start);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k0   = warp * 512;

    const bool use_evict = (flags & Q4_FLAG_EVICT_FIRST) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;
    auto ld_w = [&](int e, int kk) -> uint4 {
        const half* wp = w + static_cast<size_t>(e) * 2048 + kk + lane * 8;
        return use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    };

    uint4 w_p0 = (n_exp > 0) ? ld_w(e_start, k0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_p1 = (n_exp > 0) ? ld_w(e_start, k0 + 256) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    for (int ei = 0; ei < n_exp; ++ei) {
        const int e = e_start + ei;
        uint4 w_n0 = (ei + 1 < n_exp) ? ld_w(e + 1, k0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w_n1 = (ei + 1 < n_exp) ? ld_w(e + 1, k0 + 256) : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t wraw0[4] = {w_p0.x, w_p0.y, w_p0.z, w_p0.w};
        const uint32_t wraw1[4] = {w_p1.x, w_p1.y, w_p1.z, w_p1.w};
        float2 wf0[4], wf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = __half22float2(*reinterpret_cast<const half2*>(&wraw0[j]));
            wf1[j] = __half22float2(*reinterpret_cast<const half2*>(&wraw1[j]));
        }

        for (int r = 0; r < m_loc; ++r) {
            const __nv_bfloat16* xr = x + static_cast<size_t>(r0 + r) * 2048 + k0 + lane * 8;
            const uint4 xu0 = __ldg(reinterpret_cast<const uint4*>(xr));
            const uint4 xu1 = __ldg(reinterpret_cast<const uint4*>(xr + 256));
            const uint32_t xr0[4] = {xu0.x, xu0.y, xu0.z, xu0.w};
            const uint32_t xr1[4] = {xu1.x, xu1.y, xu1.z, xu1.w};
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr0[j]));
                acc = __fmaf_rn(xf0.x, wf0[j].x, __fmaf_rn(xf0.y, wf0[j].y, acc));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr1[j]));
                acc = __fmaf_rn(xf1.x, wf1[j].x, __fmaf_rn(xf1.y, wf1[j].y, acc));
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
            if (lane == 0) w_part[ei][r][warp] = acc;
        }
        w_p0 = w_n0;
        w_p1 = w_n1;
    }
    __syncthreads();

    if (tid < n_exp * m_loc) {
        const int ei = tid / m_loc;
        const int r  = tid % m_loc;
        logits[static_cast<size_t>(r0 + r) * E + (e_start + ei)] =
            w_part[ei][r][0] + w_part[ei][r][1] + w_part[ei][r][2] + w_part[ei][r][3];
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(&g_router_done_blk[m_blk], 1) + 1;
        is_last = (arr == static_cast<int>(gridDim.x)) ? 1 : 0;
        if (is_last) g_router_done_blk[m_blk] = 0;
    }
    __syncthreads();

    if (is_last) {
        for (int r = warp; r < m_loc; r += 4) {
            warp_softmax_topk(logits + static_cast<size_t>(r0 + r) * E,
                              expert_ids + (r0 + r) * topk, expert_wts + (r0 + r) * topk,
                              E, topk, norm_topk, lane);
        }
        pdl_launch();
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 4 : 2)
k_moe_route_fused_batch(const __nv_bfloat16* __restrict__ x,
                        const half* __restrict__ w,
                        float* __restrict__ logits,
                        int32_t* __restrict__ expert_ids,
                        float* __restrict__ expert_wts,
                        int m, int k, int E, int topk, int norm_topk, uint32_t flags) {
    __shared__ __align__(16) __nv_bfloat16 x_s[MAX_M][256];
    __shared__ float tot_s[4][MAX_M];
    __shared__ int is_last;

    const int m_blk = static_cast<int>(blockIdx.y);
    const int r0    = m_blk * MAX_M;
    const int m_loc = imin(MAX_M, m - r0);
    if (m_loc <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * 4 + warp;
    const bool valid_e = (e < E);

    const bool use_evict = (flags & Q4_FLAG_EVICT_FIRST) && (gridDim.y == 1);
    const uint64_t pol = use_evict ? l2_evict_first_pol() : 0ull;
    auto ld_w = [&](int kk) -> uint4 {
        if (!valid_e) return make_uint4(0u, 0u, 0u, 0u);
        const half* wp = w + static_cast<size_t>(e) * k + kk + lane * 8;
        return use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    };

    if (lane < MAX_M) tot_s[warp][lane] = 0.0f;
    __syncwarp();

    uint4 w_cur = ld_w(0);
    pdl_wait();

    // 4-quarter K-reduction matching k_moe_route_fused_m1 bit-for-bit (512 elems/quarter -> 0-ULP!)
    float acc[MAX_M];

    for (int kk = 0; kk < k; kk += 256) {
        if ((kk & 511) == 0) {
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;
        }
        for (int r = warp; r < m_loc; r += 4) {
            *reinterpret_cast<uint4*>(&x_s[r][lane * 8]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + r) * k + kk + lane * 8));
        }
        uint4 w_nxt = (kk + 256 < k) ? ld_w(kk + 256) : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        if (valid_e) {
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
                if (r < m_loc) {
                    const uint4 xr = *reinterpret_cast<const uint4*>(&x_s[r][lane * 8]);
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
            if (((kk & 511) == 256) || (kk + 256 >= k)) {
#pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < m_loc) {
                        float s = acc[r];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (lane == 0) tot_s[warp][r] += s;
                    }
                }
            }
        }
        w_cur = w_nxt;
        if (kk + 256 < k) __syncthreads();
    }

    __syncwarp();
    if (valid_e && lane < m_loc) {
        logits[static_cast<size_t>(r0 + lane) * E + e] = tot_s[warp][lane];
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(&g_router_done_blk[m_blk], 1) + 1;
        is_last = (arr == static_cast<int>(gridDim.x)) ? 1 : 0;
        if (is_last) g_router_done_blk[m_blk] = 0;
    }
    __syncthreads();

    if (is_last) {
        for (int r = warp; r < m_loc; r += 4) {
            warp_softmax_topk(logits + static_cast<size_t>(r0 + r) * E,
                              expert_ids + (r0 + r) * topk, expert_wts + (r0 + r) * topk,
                              E, topk, norm_topk, lane);
        }
        pdl_launch();
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 4 : 2)
k_moe_router_logits(const __nv_bfloat16* __restrict__ x,
                    const half* __restrict__ w,
                    float* __restrict__ logits,
                    int m, int k, int E, uint32_t flags) {
    // 4 warps (128t) = 4 experts/CTA, 1 warp/expert -> 64 CTAs for E=256 (0 SMEM, 0 barriers!)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * 4 + warp;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    auto ld_w = [&](int kk) -> uint4 {
        const half* wp = w + static_cast<size_t>(e) * k + kk + lane * 8;
        return (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    };

    __shared__ float tot_s[4][MAX_M];
    if (lane < MAX_M) tot_s[warp][lane] = 0.0f;
    __syncwarp();

    // Weight-first PDL: issue first TWO uint4 weight loads per lane BEFORE waiting on predecessor!
    uint4 w_p0 = (e < E) ? ld_w(0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_p1 = (e < E && k > 256) ? ld_w(256) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    if (e < E) {
        float acc[MAX_M];

        auto accum_chunk = [&](int kk, const uint4& w_cur) {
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
                    const uint4 xr = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * k + kk + lane * 8);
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
        };

        for (int kk = 0; kk < k; kk += 256) {
            if ((kk & 511) == 0) {
#pragma unroll
                for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;
            }
            uint4 w_nxt = (kk + 512 < k) ? ld_w(kk + 512) : make_uint4(0u, 0u, 0u, 0u);
            accum_chunk(kk, w_p0);
            if (((kk & 511) == 256) || (kk + 256 >= k)) {
#pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < m) {
                        float s = acc[r];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (lane == 0) tot_s[warp][r] += s;
                    }
                }
            }
            w_p0 = w_p1;
            w_p1 = w_nxt;
        }

        if (lane == 0) {
            for (int r = 0; r < m; ++r) logits[static_cast<size_t>(r) * E + e] = tot_s[warp][r];
        }
    }
    __syncthreads();
    pdl_launch();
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
    if (row < m) {
        constexpr float LOG2E = 1.4426950408889634f;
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

        if (lane < topk) {
            const float renorm = (norm_topk && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
            expert_ids[row * topk + lane] = my_i;
            expert_wts[row * topk + lane] = my_w * renorm;
        }
    }
    __syncthreads();
    pdl_launch();
}

// Prefill Tensor Core Router Logits (M > 256, BM=64 x BN=64 x BK=64, 128t, 16 KiB XOR-swizzled SMEM, 0 B spills):
// Runs 10x-15x faster than scalar K-loop on M=512/2048/4096/8192 while keeping exact FP32 MMA accumulation!
// Uses cp.async for gate_w overlapped with BF16->FP16 x conversion + ldmatrix4 on both A and B (halves B LDS!).
__global__ void __launch_bounds__(128, 4)
k_moe_router_logits_tc_prefill(const __nv_bfloat16* __restrict__ x,
                               const half* __restrict__ gate_w,
                               float* __restrict__ logits,
                               int m, int k, int E) {
    __shared__ __align__(128) half x_s[64 * 64];  // 8,192 B (XOR-swizzled 16B chunks)
    __shared__ __align__(128) half w_s[64 * 64];  // 8,192 B (XOR-swizzled 16B chunks)

    const int e0   = static_cast<int>(blockIdx.x) * 64;
    const int m0   = static_cast<int>(blockIdx.y) * 64;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    pdl_wait();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;

    const int a_r   = warp * 16 + (lane & 15);
    const int a_k8h = lane >> 4;
    const int b_e0  = ((lane >> 4) * 8) + (lane & 7);
    const int b_k8h = (lane >> 3) & 1;

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += 64) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i  = tid + it * 128;
            const int r  = i >> 3;
            const int k8 = i & 7;
            const int c8 = k8 ^ (r & 7);
            const bool ok = (e0 + r < E);
            cp16z(w_s + r * 64 + c8 * 8,
                  gate_w + static_cast<size_t>(ok ? (e0 + r) : 0) * k + k0 + k8 * 8,
                  ok);
        }
        cp_commit();

        uint4 xb[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i  = tid + it * 128;
            const int r  = i >> 3;
            const int k8 = i & 7;
            xb[it] = (m0 + r < m)
                ? ld_v4_pdl(x + static_cast<size_t>(m0 + r) * k + k0 + k8 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i  = tid + it * 128;
            const int r  = i >> 3;
            const int k8 = i & 7;
            const int c8 = k8 ^ (r & 7);
            uint4 xv_h = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < m) {
                auto b2h = [](uint32_t u) -> uint32_t {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
                    const half2 h2  = __floats2half2_rn(f2.x, f2.y);
                    return *reinterpret_cast<const uint32_t*>(&h2);
                };
                xv_h = make_uint4(b2h(xb[it].x), b2h(xb[it].y), b2h(xb[it].z), b2h(xb[it].w));
            }
            *reinterpret_cast<uint4*>(x_s + r * 64 + c8 * 8) = xv_h;
        }
        cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            uint32_t af[4];
            const int a_c8 = (k16 * 2 + a_k8h) ^ (a_r & 7);
            ldmatrix4(af, x_s + a_r * 64 + a_c8 * 8);
            const int b_c8 = (k16 * 2 + b_k8h) ^ (b_e0 & 7);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t bf[4];
                ldmatrix4(bf, w_s + (b_e0 + p * 16) * 64 + b_c8 * 8);
                const uint32_t b_lo[2] = {bf[0], bf[1]};
                const uint32_t b_hi[2] = {bf[2], bf[3]};
                mma_f16_m16n8k16(acc[p * 2 + 0], af, b_lo);
                mma_f16_m16n8k16(acc[p * 2 + 1], af, b_hi);
            }
        }
        __syncthreads();
    }

    const int row0 = m0 + warp * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ec = e0 + j * 8 + 2 * t;
        if (ec + 1 < E) {
            if (row0 < m) {
                *reinterpret_cast<float2*>(logits + static_cast<size_t>(row0) * E + ec) =
                    make_float2(acc[j][0], acc[j][1]);
            }
            if (row1 < m) {
                *reinterpret_cast<float2*>(logits + static_cast<size_t>(row1) * E + ec) =
                    make_float2(acc[j][2], acc[j][3]);
            }
        } else if (ec < E) {
            if (row0 < m) logits[static_cast<size_t>(row0) * E + ec] = acc[j][0];
            if (row1 < m) logits[static_cast<size_t>(row1) * E + ec] = acc[j][2];
        }
    }
    __syncthreads();
    pdl_launch();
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
__global__ void __launch_bounds__(128, 4)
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

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int is_last;

    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_g = reinterpret_cast<half*>(smem_raw + 4 * STEP_W * sizeof(uint32_t));
    half* xh_u = xh_g + 512;  // 4 x 128 f16 each -> supports 1-barrier pre-rot when ks1-ks0 <= 4!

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

    // Half-reg Tensor Core HMMA accumulators (32 regs vs 64, ZERO H2F conversions!)
    float acc[8][2][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i][0][0] = 0.0f; acc[i][0][1] = 0.0f;
        acc[i][1][0] = 0.0f; acc[i][1][1] = 0.0f;
    }

    uint32_t* my_w = w_smem + warp * STEP_W;
    const half* xh_base = is_up ? xh_u : xh_g;

    uint4 pref_w[V4_PER_LANE];
    if (ks0 < ks1) {
        const uint32_t* src = t_ptr + static_cast<size_t>(ks0 * 8 + w_loc) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    const bool pre_rot = ((ks1 - ks0) <= 4);
    if (pre_rot) {
        const half* suh_ptr = is_up ? (up_suh + static_cast<size_t>(e) * k) : (gate_suh + static_cast<size_t>(e) * k);
        half* xh_dst = is_up ? xh_u : xh_g;
        for (int s_off = w_loc; s_off < (ks1 - ks0); s_off += 2) {
            const int k_base = (ks0 + s_off) * 128 + 4 * lane;
            float xv[4], sc[4];
            load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + k_base, xv);
            load4_typed(suh_ptr, Q4_DTYPE_F16, k_base, sc);
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] *= sc[j];
            fwht128(xv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] *= HAD_SCALE;
            store4_typed(xh_dst + s_off * 128, Q4_DTYPE_F16, 4 * lane, xv);
        }
        __syncthreads();
    }

    for (int ks = ks0; ks < ks1; ++ks) {
        const int buf = pre_rot ? (ks - ks0) : ((ks - ks0) & 1);
        if (!pre_rot) {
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
                store4_typed((is_up ? xh_u : xh_g) + buf * 128, Q4_DTYPE_F16, 4 * lane, xv);
            }
            __syncthreads();
        }

        const half* xh_mine = xh_base + buf * 128;

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sub_k = (p * 2 + w_loc) * 16;
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
            }
            const int next_ks = (p == 3) ? (ks + 1) : ks;
            const int next_kt = (p == 3) ? (next_ks * 8 + w_loc) : (ks * 8 + (p + 1) * 2 + w_loc);
            if (next_ks < ks1) {
                const uint32_t* nsrc = t_ptr + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                for (int q = 0; q < V4_PER_LANE; ++q) {
                    const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                    pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                              : __ldg(reinterpret_cast<const uint4*>(ptr));
                }
            }
            __syncwarp();

            const half* ap = xh_mine + sub_k + 2 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ap);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ap + 8);

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
            }
            __syncwarp();
        }
    }

    pdl_launch();
    __syncthreads();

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

template <int K2, bool ATOMIC_OUT, bool SCRATCH_RED>
__global__ void __launch_bounds__(128, 3)
k_moe_exl3_down(const half* __restrict__ xd,
                const int32_t* __restrict__ expert_ids,
                const float* __restrict__ expert_wts,
                const uint32_t* __restrict__ down_t,
                const half* __restrict__ down_svh,
                void* __restrict__ y_out,
                float* __restrict__ scratch,
                int* __restrict__ counters,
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

    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * (k_out >> 4) * TW;
    const size_t stride_k = static_cast<size_t>(k_out >> 4) * TW;
    const size_t stride_nb = static_cast<size_t>(8) * TW;
    const int kt_total = inter >> 4;              // 32 for inter=512
    const int kt_per_warp = kt_total >> 2;        // 8 per warp
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int col0 = nb * 128;

    // Weight-first PDL: expert_ids were written by Router (before Gate||Up!), so prefetch
    // the VERY FIRST down_trellis tile into pref_w BEFORE griddepcontrol.wait on Gate||Up!
    const int e_first = expert_ids[row * topk + s0];
    const uint32_t* t_first = down_t + static_cast<size_t>(e_first) * expert_stride_w + nb * stride_nb;
    uint4 pref_w[V4_PER_LANE];
    {
        const uint32_t* src = t_first + static_cast<size_t>(warp * kt_per_warp) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    pdl_wait();

    uint32_t* my_w = w_smem + warp * STEP_W;
    float final_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int slot = s0; slot < s1; ++slot) {
        const int rp = row * topk + slot;
        const int e = (slot == s0) ? e_first : expert_ids[rp];
        const float wt = expert_wts[rp];
        const uint32_t* t_ptr = down_t + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;
        const half* x_row = xd + static_cast<size_t>(rp) * inter;

        // Full Tensor Core HMMA accumulators (zero extra 0.0f moves at 3 CTAs/SM)
        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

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

            const half* ap = x_row + kt * 16 + 2 * t;
            const uint32_t a0 = ld_u32_pdl(ap);
            const uint32_t a2 = ld_u32_pdl(ap + 8);
            const uint32_t af[4] = {a0, a0, a2, a2};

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
        if (slot + 1 < s1) {
            const int e_nxt = expert_ids[row * topk + slot + 1];
            const uint32_t* t_nxt = down_t + static_cast<size_t>(e_nxt) * expert_stride_w + nb * stride_nb;
            const uint32_t* nsrc = t_nxt + static_cast<size_t>(warp * kt_per_warp) * stride_k;
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                          : __ldg(reinterpret_cast<const uint4*>(ptr));
            }
        }
        if (slot + 1 < s1) __syncthreads();
    }

    pdl_launch();
    if constexpr (SCRATCH_RED) {
        if (warp != 0) return;
        const size_t s_off = (static_cast<size_t>(es) * m + row) * k_out + col0 + 4 * lane;
        *reinterpret_cast<float4*>(scratch + s_off) = make_float4(final_v[0], final_v[1], final_v[2], final_v[3]);
        __threadfence();
        __syncwarp();
        int last_f = 0;
        if (lane == 0) {
            const int arr = atomicAdd(&counters[r_nb], 1) + 1;
            last_f = (arr == exp_splits) ? 1 : 0;
            if (last_f) counters[r_nb] = 0;
        }
        if (__shfl_sync(0xffffffffu, last_f, 0)) {
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sp = 0; sp < exp_splits; ++sp) {
                const size_t sp_off = (static_cast<size_t>(sp) * m + row) * k_out + col0 + 4 * lane;
                const float4 u = *reinterpret_cast<const float4*>(scratch + sp_off);
                sum[0] += u.x; sum[1] += u.y; sum[2] += u.z; sum[3] += u.w;
            }
            const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
            if (flags & Q4_FLAG_ACCUM_OUT) {
                float ov[4];
                load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[j] += ov[j];
            }
            store4_typed(y_out, y_dtype, y_off, sum);
        }
        return;
    }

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
// 2C-grouped. Expert-Grouped EXL3 Routed MoE (M=2..256, up to 16 tokens/expert/CTA!)
//
// Streams each active expert's EXL3 trellis weights ONCE for up to 16 tokens simultaneously
// on Tensor Core mma_f16_m16n8k16 -> 2x-4x less DRAM traffic for DFlash2 verify & c=32!
// 100% CUDA Graph safe via static .bss work-tile table (zero host sync!).
// ============================================================================

constexpr int Q4_MOE_MAX_TILES = 512;  // >= 256 + 2048/16 = 384 for M<=256, topk<=8, E<=256
__device__ int32_t g_moe_num_tiles;
__device__ int32_t g_moe_tile_exp[Q4_MOE_MAX_TILES];
__device__ int32_t g_moe_tile_cnt[Q4_MOE_MAX_TILES];
__device__ int32_t g_moe_tile_slots[Q4_MOE_MAX_TILES][16];

// Static .bss L2-resident FP32 slot buffer for deterministic slot-order (0..topk-1) MoE Down reduction
// (16.0 MiB .bss, 0 B in .so, zero BF16 atomicAdd, zero cudaMemsetAsync, 0-ULP vs M=1 through M=256!).
constexpr int Q4_MOE_DET_MAX_M    = 256;
constexpr int Q4_MOE_DET_MAX_TOPK = 8;
constexpr int Q4_MOE_DET_MAX_K    = 2048;
__device__ __align__(16) float   g_moe_down_slots[Q4_MOE_DET_MAX_M * Q4_MOE_DET_MAX_TOPK * Q4_MOE_DET_MAX_K];
__device__               int32_t g_moe_down_done[Q4_MOE_DET_MAX_M * (Q4_MOE_DET_MAX_K >> 7)];

// Host-side one-shot handoff (CUDA Graph safe: skips duplicate k_moe_group_experts in paired GU -> Down)
static const void* g_moe_grp_last_eids   = nullptr;
static const void* g_moe_grp_last_xd     = nullptr;
static Q4Stream    g_moe_grp_last_stream = nullptr;
static int         g_moe_grp_last_slots  = 0;
static int         g_moe_grp_last_tcap   = 0;

__device__ __forceinline__ float4 moe_ld_f4_cg(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

// 1-CTA (256 threads) SMEM expert bucketizer (<2 us, 0 B spills, 100% CUDA Graph safe!)
template <int TILE_CAP>
__global__ void __launch_bounds__(256)
k_moe_group_experts(const int32_t* __restrict__ expert_ids, int total_slots) {
    __shared__ int32_t exp_cnt[256];
    __shared__ int32_t exp_off[256];
    __shared__ int32_t exp_pos[256];
    __shared__ int32_t tile_off[256];
    __shared__ int32_t s_slots[2048];

    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait();
    exp_cnt[tid] = 0;
    exp_pos[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < 256) atomicAdd(&exp_cnt[e], 1);
    }
    __syncthreads();

    // Exclusive prefix sum over 256 experts (done by thread 0 in ~200 ns — 256 ops in SMEM!)
    if (tid == 0) {
        int s_run = 0, t_run = 0;
        for (int e = 0; e < 256; ++e) {
            const int c = exp_cnt[e];
            exp_off[e] = s_run;
            tile_off[e] = t_run;
            s_run += c;
            t_run += (c + TILE_CAP - 1) / TILE_CAP;
        }
        g_moe_num_tiles = t_run;
    }
    __syncthreads();

    // Bucket-scatter slot indices rp = 0..total_slots-1 into s_slots
    for (int i = tid; i < total_slots; i += 256) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < 256) {
            const int pos = exp_off[e] + atomicAdd(&exp_pos[e], 1);
            s_slots[pos] = i;
        }
    }
    __syncthreads();

    // Thread tid = expert e writes its (c+TILE_CAP-1)/TILE_CAP tiles into global work table
    const int c = exp_cnt[tid];
    if (c > 0) {
        const int base_s = exp_off[tid];
        const int base_t = tile_off[tid];
        const int nt = (c + TILE_CAP - 1) / TILE_CAP;
        for (int ti = 0; ti < nt; ++ti) {
            const int tidx = base_t + ti;
            if (tidx < Q4_MOE_MAX_TILES) {
                const int cnt = imin(TILE_CAP, c - ti * TILE_CAP);
                g_moe_tile_exp[tidx] = tid;
                g_moe_tile_cnt[tidx] = cnt;
                for (int j = 0; j < cnt; ++j) {
                    g_moe_tile_slots[tidx][j] = s_slots[base_s + ti * TILE_CAP + j];
                }
            }
        }
    }
    pdl_launch();
}

template <int K2, int TILE_CAP>
__global__ void __launch_bounds__(128, (TILE_CAP <= 8) ? 4 : 3)
k_moe_exl3_gate_up_swiglu_grouped(const __nv_bfloat16* __restrict__ x,
                                  const uint32_t* __restrict__ gate_t,
                                  const half* __restrict__ gate_suh,
                                  const half* __restrict__ gate_svh,
                                  const uint32_t* __restrict__ up_t,
                                  const half* __restrict__ up_suh,
                                  const half* __restrict__ up_svh,
                                  const half* __restrict__ down_suh,
                                  half* __restrict__ xd_out,
                                  int k, int inter, int topk, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();
    constexpr int LW = exl3_lane_words<K2>();
    constexpr int STEP_W = 8 * TW;
    constexpr int V4_PER_LANE = STEP_W / 128;
    constexpr int ACC_C = (TILE_CAP <= 8) ? 2 : 4;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[TILE_CAP];
    __shared__ int32_t s_rows[TILE_CAP];

    pdl_wait();
    const int nb_cnt = inter >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int tile_id = bid / nb_cnt;
    const int nb      = bid % nb_cnt;
    if (tile_id >= g_moe_num_tiles) return;

    const int e   = g_moe_tile_exp[tile_id];
    const int cnt = g_moe_tile_cnt[tile_id];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..1 = Gate, 2..3 = Up
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool is_up = (warp >= 2);
    const int w_loc  = warp & 1;

    if (tid < cnt) {
        const int rp = g_moe_tile_slots[tile_id][tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
    }
    __syncthreads();

    // SMEM layout:
    //   TILE_CAP=8:  WORK=16 KiB (red[4][8][128], 1-pass epilogue!) + part_s[2][8][128]=8 KiB -> 24 KiB (4 CTAs/SM!)
    //   TILE_CAP=16: WORK=12/14 KiB + part_s[2][16][128]=16 KiB -> 28/30 KiB (3 CTAs/SM!)
    constexpr size_t RED_BYTES  = (TILE_CAP <= 8) ? (4 * 8 * 128 * sizeof(float)) : (4 * 4 * 128 * sizeof(float));
    constexpr size_t COMP_BYTES = 4 * STEP_W * sizeof(uint32_t) + 2 * TILE_CAP * 128 * sizeof(half);
    constexpr size_t WORK_BYTES = (COMP_BYTES > RED_BYTES) ? COMP_BYTES : RED_BYTES;
    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_g = reinterpret_cast<half*>(smem_raw + 4 * STEP_W * sizeof(uint32_t));
    half* xh_u = xh_g + TILE_CAP * 128;
    float* part_s = reinterpret_cast<float*>(smem_raw + WORK_BYTES);  // [2][TILE_CAP][128]

    const int64_t stride_k = static_cast<int64_t>(inter >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(k >> 4) * stride_k;
    const uint32_t* t_ptr = (is_up ? up_t : gate_t) + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;
    const half* g_suh_e = gate_suh + static_cast<size_t>(e) * k;
    const half* u_suh_e = up_suh   + static_cast<size_t>(e) * k;
    half* my_xh = is_up ? xh_u : xh_g;
    uint32_t* my_w = w_smem + warp * STEP_W;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int k_supers = k >> 7;
    const int n_chunks = ((k_supers >= 4) && ((k_supers & 3) == 0)) ? 4 : ((k_supers >= 3) ? 3 : 1);
    const int r0 = g < cnt ? g : (cnt - 1);
    const int r1 = (TILE_CAP > 8) ? ((g + 8) < cnt ? (g + 8) : (cnt - 1)) : 0;

    uint4 pref_w[V4_PER_LANE];
    {
        const uint32_t* src = t_ptr + static_cast<size_t>(w_loc) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    // Chunked K-super-step reduction matching M=1 SK=4 exact FP32 summation order -> 0-ULP!
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int ks0 = (k_supers * ch) / n_chunks;
        const int ks1 = (k_supers * (ch + 1)) / n_chunks;

        float acc[8][2][ACC_C];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < ACC_C; ++c) acc[i][h][c] = 0.0f;

        for (int ks = ks0; ks < ks1; ++ks) {
            const int k_base = ks * 128 + 4 * lane;
            float sg_in[4], su_in[4];
            load4_typed(g_suh_e, Q4_DTYPE_F16, k_base, sg_in);
            load4_typed(u_suh_e, Q4_DTYPE_F16, k_base, su_in);
            // All 4 warps cooperate: load x ONCE per row -> produce BOTH xh_g and xh_u (2x fewer x loads!)
            for (int rr = warp; rr < cnt; rr += 4) {
                const int row = s_rows[rr];
                float xv[4], uv[4];
                load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + k_base, xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uv[j] = xv[j] * su_in[j];
                    xv[j] *= sg_in[j];
                }
                fwht128(xv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] *= HAD_SCALE;
                store4_typed(xh_g, Q4_DTYPE_F16, static_cast<size_t>(rr) * 128 + 4 * lane, xv);
                fwht128(uv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) uv[j] *= HAD_SCALE;
                store4_typed(xh_u, Q4_DTYPE_F16, static_cast<size_t>(rr) * 128 + 4 * lane, uv);
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int sub_k = (p * 2 + w_loc) * 16;
#pragma unroll
                for (int q = 0; q < V4_PER_LANE; ++q) {
                    *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
                }
                const int next_ks = (p == 3) ? (ks + 1) : ks;
                const int next_kt = (p == 3) ? (next_ks * 8 + w_loc) : (ks * 8 + (p + 1) * 2 + w_loc);
                if (next_ks < k_supers) {
                    const uint32_t* nsrc = t_ptr + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                    for (int q = 0; q < V4_PER_LANE; ++q) {
                        const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                        pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                                  : __ldg(reinterpret_cast<const uint4*>(ptr));
                    }
                }
                __syncwarp();

                if constexpr (TILE_CAP <= 8) {
                    const half* a0p = my_xh + static_cast<size_t>(r0) * 128 + sub_k + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t lw[LW];
                        exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                        uint32_t b0[2], b1[2];
                        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                        mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                        mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
                    }
                } else {
                    uint32_t af[4];
                    const half* a0 = my_xh + static_cast<size_t>(r0) * 128 + sub_k + 2 * t;
                    const half* a1 = my_xh + static_cast<size_t>(r1) * 128 + sub_k + 2 * t;
                    af[0] = *reinterpret_cast<const uint32_t*>(a0);
                    af[1] = *reinterpret_cast<const uint32_t*>(a1);
                    af[2] = *reinterpret_cast<const uint32_t*>(a0 + 8);
                    af[3] = *reinterpret_cast<const uint32_t*>(a1 + 8);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t lw[LW];
                        exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                        uint32_t b0[2], b1[2];
                        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                        mma_f16_m16n8k16(acc[i][0], af, b0);
                        mma_f16_m16n8k16(acc[i][1], af, b1);
                    }
                }
                __syncwarp();
            }
            __syncthreads();
        }

        // Accumulate chunk partial (g0+g1, u0+u1) into part_s[2][TILE_CAP][128]
        // TILE_CAP<=8: 1-pass 8-row red[4][8][128] (16 KiB) and break on last chunk so acc+pref_w are dead before SwiGLU+FWHT (0 B spills!)
        // TILE_CAP=16: 4-row slices (8 KiB red) with fused last chunk (already 0 B spills at 3 CTAs/SM).
        float* red = reinterpret_cast<float*>(smem_raw);
        const bool is_last_ch = (ch == n_chunks - 1);
        if constexpr (TILE_CAP <= 8) {
            if (g < cnt) {
                float* dst_row = red + (warp * 8 + g) * 128;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_row[i * 16 + 2 * t]         = acc[i][0][0];
                    dst_row[i * 16 + 2 * t + 1]     = acc[i][0][1];
                    dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0];
                    dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
                }
            }
            __syncthreads();
            if (is_last_ch) break;
            for (int rr = warp; rr < cnt; rr += 4) {
                const float4 g0 = *reinterpret_cast<const float4*>(red + (0 * 8 + rr) * 128 + 4 * lane);
                const float4 g1 = *reinterpret_cast<const float4*>(red + (1 * 8 + rr) * 128 + 4 * lane);
                const float4 u0 = *reinterpret_cast<const float4*>(red + (2 * 8 + rr) * 128 + 4 * lane);
                const float4 u1 = *reinterpret_cast<const float4*>(red + (3 * 8 + rr) * 128 + 4 * lane);
                float4* pg = reinterpret_cast<float4*>(part_s + (0 * TILE_CAP + rr) * 128 + 4 * lane);
                float4* pu = reinterpret_cast<float4*>(part_s + (1 * TILE_CAP + rr) * 128 + 4 * lane);
                const float cg0 = g0.x + g1.x, cg1 = g0.y + g1.y, cg2 = g0.z + g1.z, cg3 = g0.w + g1.w;
                const float cu0 = u0.x + u1.x, cu1 = u0.y + u1.y, cu2 = u0.z + u1.z, cu3 = u0.w + u1.w;
                if (ch == 0) {
                    *pg = make_float4(cg0, cg1, cg2, cg3);
                    *pu = make_float4(cu0, cu1, cu2, cu3);
                } else {
                    const float4 og = *pg;
                    const float4 ou = *pu;
                    *pg = make_float4(og.x + cg0, og.y + cg1, og.z + cg2, og.w + cg3);
                    *pu = make_float4(ou.x + cu0, ou.y + cu1, ou.z + cu2, ou.w + cu3);
                }
            }
            __syncthreads();
        } else {
            const int col0 = nb * 128;
            float sg[4], su[4], sd[4];
            if (is_last_ch) {
                load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg);
                load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su);
                load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd);
            }
            for (int q_base = 0; q_base < cnt; q_base += 4) {
                const int q_cnt = imin(4, cnt - q_base);
                const int half_r = q_base >> 3;
                const int g_lo = q_base & 7;
                if (g >= g_lo && g < g_lo + q_cnt) {
                    float* dst_row = red + (warp * 4 + (g - g_lo)) * 128;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst_row[i * 16 + 2 * t]         = half_r ? acc[i][0][2] : acc[i][0][0];
                        dst_row[i * 16 + 2 * t + 1]     = half_r ? acc[i][0][3] : acc[i][0][1];
                        dst_row[i * 16 + 8 + 2 * t]     = half_r ? acc[i][1][2] : acc[i][1][0];
                        dst_row[i * 16 + 8 + 2 * t + 1] = half_r ? acc[i][1][3] : acc[i][1][1];
                    }
                }
                __syncthreads();
                if (warp < q_cnt) {
                    const int rr = q_base + warp;
                    const float4 g0 = *reinterpret_cast<const float4*>(red + (0 * 4 + warp) * 128 + 4 * lane);
                    const float4 g1 = *reinterpret_cast<const float4*>(red + (1 * 4 + warp) * 128 + 4 * lane);
                    const float4 u0 = *reinterpret_cast<const float4*>(red + (2 * 4 + warp) * 128 + 4 * lane);
                    const float4 u1 = *reinterpret_cast<const float4*>(red + (3 * 4 + warp) * 128 + 4 * lane);
                    float4* pg = reinterpret_cast<float4*>(part_s + (0 * TILE_CAP + rr) * 128 + 4 * lane);
                    float4* pu = reinterpret_cast<float4*>(part_s + (1 * TILE_CAP + rr) * 128 + 4 * lane);
                    const float cg0 = g0.x + g1.x, cg1 = g0.y + g1.y, cg2 = g0.z + g1.z, cg3 = g0.w + g1.w;
                    const float cu0 = u0.x + u1.x, cu1 = u0.y + u1.y, cu2 = u0.z + u1.z, cu3 = u0.w + u1.w;
                    if (is_last_ch) {
                        float gv[4] = {cg0, cg1, cg2, cg3};
                        float uv[4] = {cu0, cu1, cu2, cu3};
                        if (ch > 0) {
                            const float4 og = *pg;
                            const float4 ou = *pu;
                            gv[0] = og.x + gv[0]; gv[1] = og.y + gv[1]; gv[2] = og.z + gv[2]; gv[3] = og.w + gv[3];
                            uv[0] = ou.x + uv[0]; uv[1] = ou.y + uv[1]; uv[2] = ou.z + uv[2]; uv[3] = ou.w + uv[3];
                        }
                        fwht128(gv, lane);
                        fwht128(uv, lane);
                        float outv[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            outv[j] = silu_f32(gv[j] * HAD_SCALE * sg[j]) * (uv[j] * HAD_SCALE * su[j]) * sd[j];
                        }
                        fwht128(outv, lane);
#pragma unroll
                        for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
                        const int rp = s_slots[rr];
                        store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
                    } else if (ch == 0) {
                        *pg = make_float4(cg0, cg1, cg2, cg3);
                        *pu = make_float4(cu0, cu1, cu2, cu3);
                    } else {
                        const float4 og = *pg;
                        const float4 ou = *pu;
                        *pg = make_float4(og.x + cg0, og.y + cg1, og.z + cg2, og.w + cg3);
                        *pu = make_float4(ou.x + cu0, ou.y + cu1, ou.z + cu2, ou.w + cu3);
                    }
                }
                if (q_base + 4 < cnt || !is_last_ch) __syncthreads();
            }
        }
    }
    if constexpr (TILE_CAP <= 8) {
        // Epilogue outside ch loop: acc & pref_w are dead -> <96 regs (0 B spills at 4 CTAs/SM!)
        float* red = reinterpret_cast<float*>(smem_raw);
        const int col0 = nb * 128;
        float sg[4], su[4], sd[4];
        load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg);
        load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su);
        load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd);
        for (int rr = warp; rr < cnt; rr += 4) {
            const float4 g0 = *reinterpret_cast<const float4*>(red + (0 * 8 + rr) * 128 + 4 * lane);
            const float4 g1 = *reinterpret_cast<const float4*>(red + (1 * 8 + rr) * 128 + 4 * lane);
            const float4 u0 = *reinterpret_cast<const float4*>(red + (2 * 8 + rr) * 128 + 4 * lane);
            const float4 u1 = *reinterpret_cast<const float4*>(red + (3 * 8 + rr) * 128 + 4 * lane);
            float gv[4] = {g0.x + g1.x, g0.y + g1.y, g0.z + g1.z, g0.w + g1.w};
            float uv[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
            if (n_chunks > 1) {
                const float4 og = *reinterpret_cast<const float4*>(part_s + (0 * TILE_CAP + rr) * 128 + 4 * lane);
                const float4 ou = *reinterpret_cast<const float4*>(part_s + (1 * TILE_CAP + rr) * 128 + 4 * lane);
                gv[0] = og.x + gv[0]; gv[1] = og.y + gv[1]; gv[2] = og.z + gv[2]; gv[3] = og.w + gv[3];
                uv[0] = ou.x + uv[0]; uv[1] = ou.y + uv[1]; uv[2] = ou.z + uv[2]; uv[3] = ou.w + uv[3];
            }
            fwht128(gv, lane);
            fwht128(uv, lane);
            float outv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                outv[j] = silu_f32(gv[j] * HAD_SCALE * sg[j]) * (uv[j] * HAD_SCALE * su[j]) * sd[j];
            }
            fwht128(outv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
            const int rp = s_slots[rr];
            store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
        }
    }
    __syncthreads();
    pdl_launch();
}

// Phase 11 / Wave 4: 2-nb fused grouped Gate||Up for M=8..256 (K2=8, 256t, 0-ULP!):
//   - TILE_CAP=8  (M=8..16):  32 KiB SMEM, mma_m8 (half acc regs, 0 B spills at 2 CTAs/SM)!
//   - TILE_CAP=16 (M=17..256): 48 KiB SMEM -> 2 CTAs/SM = 16 warps/SM!
// Cuts redundant x gather + FWHT128 across nb blocks in HALF while preserving exact 4-chunk K-order (0-ULP)!
template <int K2, int TILE_CAP = 16>
__global__ void __launch_bounds__(256, 2)
k_moe_exl3_gate_up_swiglu_grouped_2nb(const __nv_bfloat16* __restrict__ x,
                                      const uint32_t* __restrict__ gate_t,
                                      const half* __restrict__ gate_suh,
                                      const half* __restrict__ gate_svh,
                                      const uint32_t* __restrict__ up_t,
                                      const half* __restrict__ up_suh,
                                      const half* __restrict__ up_svh,
                                      const half* __restrict__ down_suh,
                                      half* __restrict__ xd_out,
                                      int k, int inter, int topk, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();
    constexpr int LW = exl3_lane_words<K2>();
    constexpr int STEP_W = 8 * TW;
    constexpr int V4_PER_LANE = STEP_W / 128;
    constexpr int ACC_C = (TILE_CAP <= 8) ? 2 : 4;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[TILE_CAP];
    __shared__ int32_t s_rows[TILE_CAP];

    pdl_wait();
    const int nb_pairs = inter >> 8;  // 2 pairs for inter=512
    const int bid      = static_cast<int>(blockIdx.x);
    const int tile_id  = bid / nb_pairs;
    const int nb_pair  = bid % nb_pairs;
    if (tile_id >= g_moe_num_tiles) return;

    const int e   = g_moe_tile_exp[tile_id];
    const int cnt = g_moe_tile_cnt[tile_id];
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;   // 0..7
    const int nb_loc = warp >> 2;  // 0..1
    const int sub_w  = warp & 3;   // 0..1 = Gate, 2..3 = Up
    const int lane   = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool is_up = (sub_w >= 2);
    const int w_loc  = sub_w & 1;
    const int my_nb  = nb_pair * 2 + nb_loc;

    if (tid < cnt) {
        const int rp = g_moe_tile_slots[tile_id][tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
    }
    __syncthreads();

    // Dynamic SMEM:
    //   [0..WORK_BYTES): aliased between {w_smem[8][STEP_W] + xh_g/xh_u[TILE_CAP][128]} and red[2][4][4][128] (16 KiB)
    //   [WORK_BYTES..):  part_s[2][2][TILE_CAP][128] (16 KiB for TILE_CAP=8, 32 KiB for TILE_CAP=16)
    constexpr size_t RAW_WORK   = 8 * STEP_W * sizeof(uint32_t) + 2 * TILE_CAP * 128 * sizeof(half);
    constexpr size_t RED_BYTES  = 2 * 4 * 4 * 128 * sizeof(float);  // 16,384 B
    constexpr size_t WORK_BYTES = (RAW_WORK > RED_BYTES) ? RAW_WORK : RED_BYTES;
    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_g       = reinterpret_cast<half*>(smem_raw + 8 * STEP_W * sizeof(uint32_t));
    half* xh_u       = xh_g + TILE_CAP * 128;
    float* part_s    = reinterpret_cast<float*>(smem_raw + WORK_BYTES);  // [2 nb][2 g/u][TILE_CAP][128]

    const int64_t stride_k = static_cast<int64_t>(inter >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(k >> 4) * stride_k;
    const uint32_t* t_ptr = (is_up ? up_t : gate_t) + static_cast<size_t>(e) * expert_stride_w + my_nb * stride_nb;
    const half* g_suh_e = gate_suh + static_cast<size_t>(e) * k;
    const half* u_suh_e = up_suh   + static_cast<size_t>(e) * k;
    half* my_xh = is_up ? xh_u : xh_g;
    uint32_t* my_w = w_smem + warp * STEP_W;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int k_supers = k >> 7;
    const int n_chunks = ((k_supers >= 4) && ((k_supers & 3) == 0)) ? 4 : ((k_supers >= 3) ? 3 : 1);
    const int r0 = g < cnt ? g : (cnt - 1);
    const int r1 = (g + 8) < cnt ? (g + 8) : (cnt - 1);

    uint4 pref_w[V4_PER_LANE];
    {
        const uint32_t* src = t_ptr + static_cast<size_t>(w_loc) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int ks0 = (k_supers * ch) / n_chunks;
        const int ks1 = (k_supers * (ch + 1)) / n_chunks;

        float acc[8][2][ACC_C];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < ACC_C; ++c) acc[i][h][c] = 0.0f;

        for (int ks = ks0; ks < ks1; ++ks) {
            const int k_base = ks * 128 + 4 * lane;
            float sg_in[4], su_in[4];
            load4_typed(g_suh_e, Q4_DTYPE_F16, k_base, sg_in);
            load4_typed(u_suh_e, Q4_DTYPE_F16, k_base, su_in);
            // All 8 warps cooperate on x gather + FWHT128 -> shared by BOTH nb blocks!
            for (int rr = warp; rr < cnt; rr += 8) {
                const int row = s_rows[rr];
                float xv[4], gv[4], uv[4];
                load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + k_base, xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gv[j] = xv[j] * sg_in[j];
                    uv[j] = xv[j] * su_in[j];
                }
                fwht128(gv, lane);
                fwht128(uv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gv[j] *= HAD_SCALE;
                    uv[j] *= HAD_SCALE;
                }
                store4_typed(xh_g, Q4_DTYPE_F16, static_cast<size_t>(rr) * 128 + 4 * lane, gv);
                store4_typed(xh_u, Q4_DTYPE_F16, static_cast<size_t>(rr) * 128 + 4 * lane, uv);
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int sub_k = (p * 2 + w_loc) * 16;
#pragma unroll
                for (int q = 0; q < V4_PER_LANE; ++q) {
                    *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
                }
                const int next_ks = (p == 3) ? (ks + 1) : ks;
                const int next_kt = (p == 3) ? (next_ks * 8 + w_loc) : (ks * 8 + (p + 1) * 2 + w_loc);
                if (next_ks < k_supers) {
                    const uint32_t* nsrc = t_ptr + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                    for (int q = 0; q < V4_PER_LANE; ++q) {
                        const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                        pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                                  : __ldg(reinterpret_cast<const uint4*>(ptr));
                    }
                }
                __syncwarp();

                if constexpr (TILE_CAP <= 8) {
                    const half* a0p = my_xh + static_cast<size_t>(r0) * 128 + sub_k + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t lw[LW];
                        exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                        uint32_t b0[2], b1[2];
                        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                        mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                        mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
                    }
                } else {
                    uint32_t af[4];
                    const half* a0 = my_xh + static_cast<size_t>(r0) * 128 + sub_k + 2 * t;
                    const half* a1 = my_xh + static_cast<size_t>(r1) * 128 + sub_k + 2 * t;
                    af[0] = *reinterpret_cast<const uint32_t*>(a0);
                    af[1] = *reinterpret_cast<const uint32_t*>(a1);
                    af[2] = *reinterpret_cast<const uint32_t*>(a0 + 8);
                    af[3] = *reinterpret_cast<const uint32_t*>(a1 + 8);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t lw[LW];
                        exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                        uint32_t b0[2], b1[2];
                        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                        mma_f16_m16n8k16(acc[i][0], af, b0);
                        mma_f16_m16n8k16(acc[i][1], af, b1);
                    }
                }
                __syncwarp();
            }
            __syncthreads();
        }

        // Chunk partial reduction in 4-row slices (red[2 nb][4 warps][4 rows][128] = 16 KiB <= WORK_BYTES!)
        // ch==0: direct store; ch==n_chunks-1: fused SwiGLU+FWHT+store directly in regs (0 final part_s round-trip!)
        float* my_red = reinterpret_cast<float*>(smem_raw) + nb_loc * (4 * 4 * 128);
        const bool is_last_ch = (ch == n_chunks - 1);
        const int col0 = my_nb * 128;
        float sg[4], su[4], sd[4];
        if (is_last_ch) {
            load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg);
            load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su);
            load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd);
        }
        for (int q_base = 0; q_base < cnt; q_base += 4) {
            const int q_cnt = imin(4, cnt - q_base);
            const int half_r = (TILE_CAP <= 8) ? 0 : (q_base >> 3);
            const int g_lo = q_base & 7;
            if (g >= g_lo && g < g_lo + q_cnt) {
                float* dst_row = my_red + (sub_w * 4 + (g - g_lo)) * 128;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (TILE_CAP <= 8) {
                        dst_row[i * 16 + 2 * t]         = acc[i][0][0];
                        dst_row[i * 16 + 2 * t + 1]     = acc[i][0][1];
                        dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0];
                        dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
                    } else {
                        dst_row[i * 16 + 2 * t]         = half_r ? acc[i][0][2] : acc[i][0][0];
                        dst_row[i * 16 + 2 * t + 1]     = half_r ? acc[i][0][3] : acc[i][0][1];
                        dst_row[i * 16 + 8 + 2 * t]     = half_r ? acc[i][1][2] : acc[i][1][0];
                        dst_row[i * 16 + 8 + 2 * t + 1] = half_r ? acc[i][1][3] : acc[i][1][1];
                    }
                }
            }
            __syncthreads();
            if (sub_w < q_cnt) {
                const int rr = q_base + sub_w;
                const float4 g0 = *reinterpret_cast<const float4*>(my_red + (0 * 4 + sub_w) * 128 + 4 * lane);
                const float4 g1 = *reinterpret_cast<const float4*>(my_red + (1 * 4 + sub_w) * 128 + 4 * lane);
                const float4 u0 = *reinterpret_cast<const float4*>(my_red + (2 * 4 + sub_w) * 128 + 4 * lane);
                const float4 u1 = *reinterpret_cast<const float4*>(my_red + (3 * 4 + sub_w) * 128 + 4 * lane);
                float4* pg = reinterpret_cast<float4*>(part_s + ((nb_loc * 2 + 0) * TILE_CAP + rr) * 128 + 4 * lane);
                float4* pu = reinterpret_cast<float4*>(part_s + ((nb_loc * 2 + 1) * TILE_CAP + rr) * 128 + 4 * lane);
                const float cg0 = g0.x + g1.x, cg1 = g0.y + g1.y, cg2 = g0.z + g1.z, cg3 = g0.w + g1.w;
                const float cu0 = u0.x + u1.x, cu1 = u0.y + u1.y, cu2 = u0.z + u1.z, cu3 = u0.w + u1.w;
                if (is_last_ch) {
                    float gv[4] = {cg0, cg1, cg2, cg3};
                    float uv[4] = {cu0, cu1, cu2, cu3};
                    if (ch > 0) {
                        const float4 og = *pg;
                        const float4 ou = *pu;
                        gv[0] = og.x + gv[0]; gv[1] = og.y + gv[1]; gv[2] = og.z + gv[2]; gv[3] = og.w + gv[3];
                        uv[0] = ou.x + uv[0]; uv[1] = ou.y + uv[1]; uv[2] = ou.z + uv[2]; uv[3] = ou.w + uv[3];
                    }
                    fwht128(gv, lane);
                    fwht128(uv, lane);
                    float outv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        outv[j] = silu_f32(gv[j] * HAD_SCALE * sg[j]) * (uv[j] * HAD_SCALE * su[j]) * sd[j];
                    }
                    fwht128(outv, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
                    const int rp = s_slots[rr];
                    store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
                } else if (ch == 0) {
                    *pg = make_float4(cg0, cg1, cg2, cg3);
                    *pu = make_float4(cu0, cu1, cu2, cu3);
                } else {
                    const float4 og = *pg;
                    const float4 ou = *pu;
                    *pg = make_float4(og.x + cg0, og.y + cg1, og.z + cg2, og.w + cg3);
                    *pu = make_float4(ou.x + cu0, ou.y + cu1, ou.z + cu2, ou.w + cu3);
                }
            }
            if (q_base + 4 < cnt || !is_last_ch) __syncthreads();
        }
    }
    __syncthreads();
    pdl_launch();
}

template <int K2, bool DET_REDUCE, int TILE_CAP>
__global__ void __launch_bounds__(128, (TILE_CAP <= 8) ? 4 : 3)
k_moe_exl3_down_grouped(const half* __restrict__ xd,
                        const float* __restrict__ expert_wts,
                        const uint32_t* __restrict__ down_t,
                        const half* __restrict__ down_svh,
                        void* __restrict__ y_out,
                        int k_out, int inter, int topk, int y_dtype, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();
    constexpr int LW = exl3_lane_words<K2>();
    constexpr int STEP_W = 8 * TW;
    constexpr int V4_PER_LANE = STEP_W / 128;
    constexpr int ACC_C = (TILE_CAP <= 8) ? 2 : 4;
    constexpr int N_HALVES = (TILE_CAP <= 8) ? 1 : 2;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[TILE_CAP];
    __shared__ int32_t s_rows[TILE_CAP];
    __shared__ float   s_wts[TILE_CAP];

    pdl_wait();
    const int nb_cnt = k_out >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int tile_id = bid / nb_cnt;
    const int nb      = bid % nb_cnt;
    if (tile_id >= g_moe_num_tiles) return;

    const int e   = g_moe_tile_exp[tile_id];
    const int cnt = g_moe_tile_cnt[tile_id];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (tid < cnt) {
        const int rp = g_moe_tile_slots[tile_id][tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
        s_wts[tid]   = expert_wts[rp];
    }
    __syncthreads();

    uint32_t* my_w = reinterpret_cast<uint32_t*>(smem_raw) + warp * STEP_W;
    const int64_t stride_k = static_cast<int64_t>(k_out >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * stride_k;
    const uint32_t* t_ptr = down_t + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int k_tiles = inter >> 4;
    const int kt_per_warp = k_tiles >> 2;
    const int rp0 = s_slots[g < cnt ? g : (cnt - 1)];
    const int rp1 = (TILE_CAP > 8) ? s_slots[(g + 8) < cnt ? (g + 8) : (cnt - 1)] : 0;

    float acc[8][2][ACC_C];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < ACC_C; ++c) acc[i][h][c] = 0.0f;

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

        if constexpr (TILE_CAP <= 8) {
            const half* a0p = xd + static_cast<size_t>(rp0) * inter + kt * 16 + 2 * t;
            const uint32_t a0 = ld_u32_pdl(a0p);
            const uint32_t a2 = ld_u32_pdl(a0p + 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
            }
        } else {
            uint32_t af[4];
            const half* a0 = xd + static_cast<size_t>(rp0) * inter + kt * 16 + 2 * t;
            const half* a1 = xd + static_cast<size_t>(rp1) * inter + kt * 16 + 2 * t;
            af[0] = ld_u32_pdl(a0);
            af[1] = ld_u32_pdl(a1);
            af[2] = ld_u32_pdl(a0 + 8);
            af[3] = ld_u32_pdl(a1 + 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16(acc[i][0], af, b0);
                mma_f16_m16n8k16(acc[i][1], af, b1);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    float* red = reinterpret_cast<float*>(smem_raw);  // 4 warps * 8 rows * 128 floats = 16,384 B
    const int col0 = nb * 128;
    float sv[4];
    load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);

    // Phase 1: reduce across 4 warps, apply FWHT128 * sv * wt, and store all rows first!
    for (int half_r = 0; half_r < N_HALVES; ++half_r) {
        const int r_base = half_r * 8;
        if (r_base >= cnt) break;
        const int r_cnt = imin(8, cnt - r_base);

        if (g < r_cnt) {
            float* dst_row = red + (warp * 8 + g) * 128;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (TILE_CAP <= 8) {
                    dst_row[i * 16 + 2 * t]         = acc[i][0][0];
                    dst_row[i * 16 + 2 * t + 1]     = acc[i][0][1];
                    dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0];
                    dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
                } else {
                    dst_row[i * 16 + 2 * t]         = half_r ? acc[i][0][2] : acc[i][0][0];
                    dst_row[i * 16 + 2 * t + 1]     = half_r ? acc[i][0][3] : acc[i][0][1];
                    dst_row[i * 16 + 8 + 2 * t]     = half_r ? acc[i][1][2] : acc[i][1][0];
                    dst_row[i * 16 + 8 + 2 * t + 1] = half_r ? acc[i][1][3] : acc[i][1][1];
                }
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
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j] * wt;

            if constexpr (DET_REDUCE) {
                *reinterpret_cast<float4*>(g_moe_down_slots + static_cast<size_t>(rp) * k_out + col0 + 4 * lane) =
                    make_float4(v[0], v[1], v[2], v[3]);
            } else {
                const int row = s_rows[r_base + rr];
                const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
                if (y_dtype == Q4_DTYPE_F32) {
                    float* yp = static_cast<float*>(y_out) + y_off;
#pragma unroll
                    for (int j = 0; j < 4; ++j) atomicAdd(yp + j, v[j]);
                } else if (y_dtype == Q4_DTYPE_F16) {
                    half2* yp2 = reinterpret_cast<half2*>(static_cast<half*>(y_out) + y_off);
                    atomicAdd(yp2,     __floats2half2_rn(v[0], v[1]));
                    atomicAdd(yp2 + 1, __floats2half2_rn(v[2], v[3]));
                } else {
                    __nv_bfloat162* yp2 = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(y_out) + y_off);
                    atomicAdd(yp2,     __floats2bfloat162_rn(v[0], v[1]));
                    atomicAdd(yp2 + 1, __floats2bfloat162_rn(v[2], v[3]));
                }
            }
        }
        if constexpr (N_HALVES > 1) {
            if (half_r == 0 && cnt > 8) __syncthreads();
        }
    }

    // Phase 2 (DET_REDUCE): ONE single __threadfence() for the entire CTA, then deterministic slot-order sums!
    if constexpr (DET_REDUCE) {
        __threadfence();
        __syncthreads();
        for (int r = warp; r < cnt; r += 4) {
            const int row = s_rows[r];
            int is_last_row = 0;
            if (lane == 0) {
                const int d_idx = row * nb_cnt + nb;
                const int arr = atomicAdd(&g_moe_down_done[d_idx], 1) + 1;
                is_last_row = (arr == topk) ? 1 : 0;
                if (is_last_row) g_moe_down_done[d_idx] = 0;
            }
            if (__shfl_sync(0xffffffffu, is_last_row, 0)) {
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int sp = 0; sp < topk; ++sp) {
                    const float4 u = moe_ld_f4_cg(
                        g_moe_down_slots + static_cast<size_t>(row * topk + sp) * k_out + col0 + 4 * lane);
                    sum[0] += u.x; sum[1] += u.y; sum[2] += u.z; sum[3] += u.w;
                }
                const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
                if (flags & Q4_FLAG_ACCUM_OUT) {
                    float ov[4];
                    load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                    for (int j = 0; j < 4; ++j) sum[j] += ov[j];
                }
                store4_typed(y_out, y_dtype, y_off, sum);
            }
        }
    }
    __syncthreads();
    pdl_launch();
}

// 2-nb fused grouped MoE Down (256t = 2 nb-halves x 4 K-warps, 16/32 KiB SMEM -> 2 CTAs/SM, 0-ULP!).
template <int K2, bool DET_REDUCE, int TILE_CAP>
__global__ void __launch_bounds__(256, 2)
k_moe_exl3_down_grouped_2nb(const half* __restrict__ xd,
                            const float* __restrict__ expert_wts,
                            const uint32_t* __restrict__ down_t,
                            const half* __restrict__ down_svh,
                            void* __restrict__ y_out,
                            int k_out, int inter, int topk, int y_dtype, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();
    constexpr int LW = exl3_lane_words<K2>();
    constexpr int STEP_W = 8 * TW;
    constexpr int V4_PER_LANE = STEP_W / 128;
    constexpr int ACC_C = (TILE_CAP <= 8) ? 2 : 4;
    constexpr int EP_ROWS = (TILE_CAP <= 8) ? 4 : 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[TILE_CAP];
    __shared__ int32_t s_rows[TILE_CAP];
    __shared__ float   s_wts[TILE_CAP];

    pdl_wait();
    const int nb_cnt   = k_out >> 7;
    const int nb_pairs = nb_cnt >> 1;
    const int bid      = static_cast<int>(blockIdx.x);
    const int tile_id  = bid / nb_pairs;
    const int nb_pair  = bid % nb_pairs;
    if (tile_id >= g_moe_num_tiles) return;

    const int e   = g_moe_tile_exp[tile_id];
    const int cnt = g_moe_tile_cnt[tile_id];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int half_id = warp >> 2;  // 0 or 1
    const int kwarp   = warp & 3;   // 0..3 exact K-order matching M=1
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int nb      = nb_pair * 2 + half_id;

    if (tid < cnt) {
        const int rp = g_moe_tile_slots[tile_id][tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
        s_wts[tid]   = expert_wts[rp];
    }
    __syncthreads();

    uint32_t* my_w = reinterpret_cast<uint32_t*>(smem_raw) + warp * STEP_W;
    const int64_t stride_k = static_cast<int64_t>(k_out >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * stride_k;
    const uint32_t* t_ptr = down_t + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int k_tiles = inter >> 4;
    const int kt_per_warp = k_tiles >> 2;
    const int rp0 = s_slots[g < cnt ? g : (cnt - 1)];
    const int rp1 = (TILE_CAP > 8) ? s_slots[(g + 8) < cnt ? (g + 8) : (cnt - 1)] : 0;

    float acc[8][2][ACC_C];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < ACC_C; ++c) acc[i][h][c] = 0.0f;

    uint4 pref_w[V4_PER_LANE];
    {
        const uint32_t* src = t_ptr + static_cast<size_t>(kwarp * kt_per_warp) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

#pragma unroll 1
    for (int p = 0; p < kt_per_warp; ++p) {
        const int kt = kwarp * kt_per_warp + p;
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

        if constexpr (TILE_CAP <= 8) {
            const half* a0p = xd + static_cast<size_t>(rp0) * inter + kt * 16 + 2 * t;
            const uint32_t a0 = ld_u32_pdl(a0p);
            const uint32_t a2 = ld_u32_pdl(a0p + 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
            }
        } else {
            uint32_t af[4];
            const half* a0 = xd + static_cast<size_t>(rp0) * inter + kt * 16 + 2 * t;
            const half* a1 = xd + static_cast<size_t>(rp1) * inter + kt * 16 + 2 * t;
            af[0] = ld_u32_pdl(a0);
            af[1] = ld_u32_pdl(a1);
            af[2] = ld_u32_pdl(a0 + 8);
            af[3] = ld_u32_pdl(a1 + 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                mma_f16_m16n8k16(acc[i][0], af, b0);
                mma_f16_m16n8k16(acc[i][1], af, b1);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    float* red = reinterpret_cast<float*>(smem_raw) + half_id * (4 * EP_ROWS * 128);
    const int col0 = nb * 128;
    float sv[4];
    load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);

    for (int q_base = 0; q_base < cnt; q_base += EP_ROWS) {
        const int q_cnt  = imin(EP_ROWS, cnt - q_base);
        const int half_r = (TILE_CAP <= 8) ? 0 : (q_base >> 3);
        const int g_lo   = (EP_ROWS == 8) ? 0 : (q_base & 7);

        if (g >= g_lo && g < g_lo + q_cnt) {
            float* dst_row = red + (kwarp * EP_ROWS + (g - g_lo)) * 128;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (TILE_CAP <= 8) {
                    dst_row[i * 16 + 2 * t]         = acc[i][0][0];
                    dst_row[i * 16 + 2 * t + 1]     = acc[i][0][1];
                    dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0];
                    dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
                } else {
                    dst_row[i * 16 + 2 * t]         = half_r ? acc[i][0][2] : acc[i][0][0];
                    dst_row[i * 16 + 2 * t + 1]     = half_r ? acc[i][0][3] : acc[i][0][1];
                    dst_row[i * 16 + 8 + 2 * t]     = half_r ? acc[i][1][2] : acc[i][1][0];
                    dst_row[i * 16 + 8 + 2 * t + 1] = half_r ? acc[i][1][3] : acc[i][1][1];
                }
            }
        }
        __syncthreads();

        for (int r_loc = kwarp; r_loc < q_cnt; r_loc += 4) {
            const int rr = q_base + r_loc;
            const int rp = s_slots[rr];
            const float wt = s_wts[rr];
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w_id = 0; w_id < 4; ++w_id) {
                const float4 u = *reinterpret_cast<const float4*>(red + (w_id * EP_ROWS + r_loc) * 128 + 4 * lane);
                v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j] * wt;

            if constexpr (DET_REDUCE) {
                *reinterpret_cast<float4*>(g_moe_down_slots + static_cast<size_t>(rp) * k_out + col0 + 4 * lane) =
                    make_float4(v[0], v[1], v[2], v[3]);
            } else {
                const int row = s_rows[rr];
                const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
                if (y_dtype == Q4_DTYPE_F32) {
                    float* yp = static_cast<float*>(y_out) + y_off;
#pragma unroll
                    for (int j = 0; j < 4; ++j) atomicAdd(yp + j, v[j]);
                } else if (y_dtype == Q4_DTYPE_F16) {
                    half2* yp2 = reinterpret_cast<half2*>(static_cast<half*>(y_out) + y_off);
                    atomicAdd(yp2,     __floats2half2_rn(v[0], v[1]));
                    atomicAdd(yp2 + 1, __floats2half2_rn(v[2], v[3]));
                } else {
                    __nv_bfloat162* yp2 = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(y_out) + y_off);
                    atomicAdd(yp2,     __floats2bfloat162_rn(v[0], v[1]));
                    atomicAdd(yp2 + 1, __floats2bfloat162_rn(v[2], v[3]));
                }
            }
        }
        if (q_base + EP_ROWS < cnt) __syncthreads();
    }

    if constexpr (DET_REDUCE) {
        __threadfence();
        __syncthreads();
        for (int r = kwarp; r < cnt; r += 4) {
            const int row = s_rows[r];
            int is_last_row = 0;
            if (lane == 0) {
                const int d_idx = row * nb_cnt + nb;
                const int arr = atomicAdd(&g_moe_down_done[d_idx], 1) + 1;
                is_last_row = (arr == topk) ? 1 : 0;
                if (is_last_row) g_moe_down_done[d_idx] = 0;
            }
            if (__shfl_sync(0xffffffffu, is_last_row, 0)) {
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int sp = 0; sp < topk; ++sp) {
                    const float4 u = moe_ld_f4_cg(
                        g_moe_down_slots + static_cast<size_t>(row * topk + sp) * k_out + col0 + 4 * lane);
                    sum[0] += u.x; sum[1] += u.y; sum[2] += u.z; sum[3] += u.w;
                }
                const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
                if (flags & Q4_FLAG_ACCUM_OUT) {
                    float ov[4];
                    load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                    for (int j = 0; j < 4; ++j) sum[j] += ov[j];
                }
                store4_typed(y_out, y_dtype, y_off, sum);
            }
        }
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 2C-prefill. Exact FP16 Tensor Core Prefill MoE (M > 256, up to M = 8192)
//
// Uses hardware `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` directly
// on exact EXL3 FP16 tile decodes (`exl3_decode_lane`), eliminating ALL E4M3
// activation/weight quantization noise (`cos = 1.000000` vs decode!):
//   - Gate||Up (512t, BM=32, BN=512): warps 0..7=Gate, warps 8..15=Up,
//     streams each expert's weights ONCE per 32-row tile, padded-stride FP16 SMEM!
//   - Down (512t, BM=64, up to 2048 cols/CTA in 8 passes x 2 parallel nbs):
//     keeps ENTIRE 64x512 FP16 activation tile (64 KiB, XOR-swizzled) resident
//     in SMEM across all 16 nb blocks (1.0x xd read, 0 bank conflicts, 0 B spills!).
// ============================================================================

constexpr int Q4_MOE_PF_MAX_SLOTS    = 65536;  // M <= 8192, topk <= 8
constexpr int Q4_MOE_PF_MAX_TILES    = 2560;   // E <= 256 + 65536 / 32 = 2304 exact worst case
__device__ int32_t g_moe_pf_num_tiles;
__device__ int32_t g_moe_pf_exp_off[257];
__device__ int32_t g_moe_pf_slots[Q4_MOE_PF_MAX_SLOTS];
__device__ int32_t g_moe_pf_tile_exp[Q4_MOE_PF_MAX_TILES];
__device__ int32_t g_moe_pf_tile_off[Q4_MOE_PF_MAX_TILES];
__device__ int32_t g_moe_pf_tile_cnt[Q4_MOE_PF_MAX_TILES];

// One-shot host-side prefill bucketizer handoff: skips duplicate k_moe_pf_group_experts in paired GU -> Down!
static const void* g_moe_pf_last_eids   = nullptr;
static const void* g_moe_pf_last_xd     = nullptr;
static Q4Stream    g_moe_pf_last_stream = nullptr;
static int         g_moe_pf_last_slots  = 0;
static int         g_moe_pf_last_inter  = 0;

// Single-CTA (256t) prefill expert bucketizer up to 65,536 slots into balanced BM-row tiles (~15 us, 0 B spills).
// Splits multi-tile experts EVENLY (e.g. 234 -> 117+117, 165 -> 83+82) to eliminate tiny tail chunks!
template <int BM>
__global__ void __launch_bounds__(256)
k_moe_pf_group_experts(const int32_t* __restrict__ expert_ids, int total_slots) {
    __shared__ int32_t exp_cnt[256];
    __shared__ int32_t exp_off[256];
    __shared__ int32_t exp_pos[256];
    __shared__ int32_t tile_off[256];

    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait();
    exp_cnt[tid] = 0;
    exp_pos[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < 256) atomicAdd(&exp_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int s_run = 0;
        int t_run = 0;
        for (int e = 0; e < 256; ++e) {
            const int c = exp_cnt[e];
            exp_off[e] = s_run;
            tile_off[e] = t_run;
            g_moe_pf_exp_off[e] = s_run;
            s_run += c;
            t_run += (c + BM - 1) / BM;
        }
        g_moe_pf_exp_off[256] = s_run;
        g_moe_pf_num_tiles = t_run;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = __ldg(expert_ids + i);
        if (e >= 0 && e < 256) {
            const int pos = exp_off[e] + atomicAdd(&exp_pos[e], 1);
            g_moe_pf_slots[pos] = i;
        }
    }
    __syncthreads();

    const int c = exp_cnt[tid];
    if (c > 0) {
        const int base_s = exp_off[tid];
        const int base_t = tile_off[tid];
        const int nt     = (c + BM - 1) / BM;
        const int q_base = c / nt;
        const int q_rem  = c - q_base * nt;
        int cur_off = base_s;
        for (int ti = 0; ti < nt; ++ti) {
            const int tc   = q_base + ((ti < q_rem) ? 1 : 0);
            const int tidx = base_t + ti;
            if (tidx < Q4_MOE_PF_MAX_TILES) {
                g_moe_pf_tile_exp[tidx] = tid;
                g_moe_pf_tile_off[tidx] = cur_off;
                g_moe_pf_tile_cnt[tidx] = tc;
            }
            cur_off += tc;
        }
    }
    pdl_launch();
}

// Phase 11: Exact FP16 Tensor Core (m16n8k16) Prefill Gate||Up+SwiGLU (BM=32, BN=512, 512t):
//   - 1.0x x gather + 1.0x FWHT128 across ALL 512 inter cols (4 nbs), 100% full-warp uint4 weight loads!
//   - 2-stage double-buffered a_g/a_u SMEM (43/47 KiB <= 48 KiB -> 16 barriers instead of 32!)
//   - Branchless full_m fast path + 16-warp parallel epilogue (4 rows x 4 nbs) -> exact cos=1.000000!
template <int K2>
__global__ void __launch_bounds__(512, 1)
k_moe_exl3_gate_up_swiglu_prefill_fp16(const __nv_bfloat16* __restrict__ x,
                                       const uint32_t* __restrict__ gate_t,
                                       const half* __restrict__ gate_suh,
                                       const half* __restrict__ gate_svh,
                                       const uint32_t* __restrict__ up_t,
                                       const half* __restrict__ up_suh,
                                       const half* __restrict__ up_svh,
                                       const half* __restrict__ down_suh,
                                       half* __restrict__ xd_out,
                                       int k, int inter, int topk, uint32_t flags) {
    constexpr int CB      = Q4_CB_MUL1;
    constexpr int TW      = exl3_tile_words<K2>();          // 32 (K2=8) or 48 (K2=12)
    constexpr int LW      = exl3_lane_words<K2>();          // 2  (K2=8) or 3  (K2=12)
    constexpr int W_U32   = 4 * TW;                         // 128 (K2=8) or 192 (K2=12)
    constexpr int V4_LOAD = W_U32 / 4;                      // 32 (K2=8) or 48 (K2=12) uint4s/warp!
    constexpr int A_STRIDE = 136;                           // 128 + 8 half pad -> 0 bank conflicts on ldmatrix4!
    constexpr size_t A_STAGE_H = 32 * A_STRIDE;             // 4,352 halfs = 8,704 B

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_rows[32];

    pdl_wait();
    const int nb_cnt    = inter >> 7;
    const int nb_groups = (nb_cnt + 3) >> 2;  // 4 nb blocks = 512 cols/CTA!
    const int bid       = static_cast<int>(blockIdx.x);
    const int tile_id   = bid / nb_groups;
    const int nb_grp    = bid % nb_groups;
    if (tile_id >= g_moe_pf_num_tiles) return;

    const int e      = g_moe_pf_tile_exp[tile_id];
    const int off    = g_moe_pf_tile_off[tile_id];
    const int cnt    = g_moe_pf_tile_cnt[tile_id];
    const bool evict = (flags & Q4_FLAG_EVICT_FIRST) != 0;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;   // 0..7 = Gate, 8..15 = Up
    const int is_up  = warp >> 3;
    const int w_col  = warp & 7;   // 0..7 -> 64 cols (4 EXL3 tiles) each -> 512 cols/CTA!
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;

    if (tid < cnt) {
        const int rp = g_moe_pf_slots[off + tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
    }
    __syncthreads();

    // Dynamic SMEM (43,008 B for K2=8, 47,104 B for K2=12 <= 48 KiB!):
    //   a_g_f16[2][32][136] half (17,408 B) + a_u_f16[2][32][136] half (17,408 B)
    //   w_tmp[16][4*TW] u32      (8,192 / 12,288 B)
    half* a_g_all  = reinterpret_cast<half*>(smem_raw);
    half* a_u_all  = a_g_all + 2 * A_STAGE_H;
    uint32_t* my_w = reinterpret_cast<uint32_t*>(a_u_all + 2 * A_STAGE_H) + warp * W_U32;
    const half* my_a_all = is_up ? a_u_all : a_g_all;

    const int nb_start           = nb_grp * 4;
    const int tile_col0          = nb_start * 8 + w_col * 4;
    const bool active_w          = (tile_col0 < (inter >> 4));
    const size_t stride_k        = static_cast<size_t>(inter >> 4) * TW;
    const size_t expert_stride_w = static_cast<size_t>(k >> 4) * stride_k;
    const uint32_t* w_base = (is_up ? up_t : gate_t) +
                             static_cast<size_t>(e) * expert_stride_w +
                             static_cast<size_t>(tile_col0) * TW;
    const half* g_suh_e = gate_suh + static_cast<size_t>(e) * k;
    const half* u_suh_e = up_suh   + static_cast<size_t>(e) * k;
    const uint64_t pol  = evict ? l2_evict_first_pol() : 0ull;

    float acc[2][8][4];  // 2 m16 tiles (32 rows) x 8 n8 tiles (64 cols) = 64 FP32 regs, 0 B spills!
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m16][h][c] = 0.0f;

    const bool full_m = (cnt > 16);

    auto prefetch_kt = [&](int kt, uint4& p0, uint4& p1) {
        if (!active_w) {
            p0 = make_uint4(0u, 0u, 0u, 0u);
            p1 = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const uint32_t* base = w_base + static_cast<size_t>(kt) * stride_k;
        p0 = evict ? ld_v4_evict(base + lane * 4, pol) : __ldg(reinterpret_cast<const uint4*>(base + lane * 4));
        if constexpr (V4_LOAD > 32) {
            if (lane < (V4_LOAD - 32)) {
                p1 = evict ? ld_v4_evict(base + (32 + lane) * 4, pol)
                           : __ldg(reinterpret_cast<const uint4*>(base + (32 + lane) * 4));
            }
        }
    };

    uint4 pf0, pf1;
    prefetch_kt(0, pf0, pf1);

    const int k_supers = k >> 7;
    const int k_tiles  = k >> 4;
    const int ld_r     = lane & 15;
    const int ld_c8    = (lane >> 4) * 8;

#pragma unroll 1
    for (int ks = 0; ks < k_supers; ++ks) {
        const int stg = ks & 1;
        half* a_g_cur = a_g_all + stg * A_STAGE_H;
        half* a_u_cur = a_u_all + stg * A_STAGE_H;
        const half* my_a = my_a_all + stg * A_STAGE_H;

        const int k_base = ks * 128 + 4 * lane;
        float sg_in[4], su_in[4];
        load4_typed(g_suh_e, Q4_DTYPE_F16, k_base, sg_in);
        load4_typed(u_suh_e, Q4_DTYPE_F16, k_base, su_in);

        // 2 rows/warp per 128-K super-step; exact FWHT128 -> FP16 into stage (ks & 1) -> 1 barrier/ks!
        for (int rr = warp; rr < 32; rr += 16) {
            if (rr < cnt) {
                const int row = s_rows[rr];
                float xv[4], gv[4], uv[4];
                load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + k_base, xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gv[j] = xv[j] * sg_in[j];
                    uv[j] = xv[j] * su_in[j];
                }
                fwht128(gv, lane);
                fwht128(uv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gv[j] *= HAD_SCALE;
                    uv[j] *= HAD_SCALE;
                }
                store4_typed(a_g_cur, Q4_DTYPE_F16, static_cast<size_t>(rr) * A_STRIDE + 4 * lane, gv);
                store4_typed(a_u_cur, Q4_DTYPE_F16, static_cast<size_t>(rr) * A_STRIDE + 4 * lane, uv);
            } else {
                *reinterpret_cast<uint2*>(a_g_cur + rr * A_STRIDE + 4 * lane) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(a_u_cur + rr * A_STRIDE + 4 * lane) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (active_w) {
#pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                const int kt = ks * 8 + k16;
                *reinterpret_cast<uint4*>(my_w + lane * 4) = pf0;
                if constexpr (V4_LOAD > 32) {
                    if (lane < (V4_LOAD - 32)) *reinterpret_cast<uint4*>(my_w + (32 + lane) * 4) = pf1;
                }
                if (kt + 1 < k_tiles) prefetch_kt(kt + 1, pf0, pf1);
                __syncwarp();

                uint32_t af0[4], af1[4];
                ldmatrix4(af0, my_a + ld_r * A_STRIDE + k16 * 16 + ld_c8);
                if (full_m) ldmatrix4(af1, my_a + (16 + ld_r) * A_STRIDE + k16 * 16 + ld_c8);

#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    uint32_t lw[LW];
                    exl3_sh_lane_words<K2>(my_w + tn * TW, lane, lw);
                    uint32_t b0[2], b1[2];
                    exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                    mma_f16_m16n8k16(acc[0][tn * 2 + 0], af0, b0);
                    mma_f16_m16n8k16(acc[0][tn * 2 + 1], af0, b1);
                    if (full_m) {
                        mma_f16_m16n8k16(acc[1][tn * 2 + 0], af1, b0);
                        mma_f16_m16n8k16(acc[1][tn * 2 + 1], af1, b1);
                    }
                }
                __syncwarp();
            }
        }
    }

    // Epilogue: reuse SMEM as ep_g[8][512] + ep_u[8][512] (32,768 B <= 43 KiB) -> ALL 16 warps busy (4 rows x 4 nbs)!
    const int ep_nb_loc  = warp & 3;   // 0..3
    const int ep_rr_base = warp >> 2;  // 0..3
    const int ep_nb      = nb_start + ep_nb_loc;
    const bool active_ep = (ep_nb < nb_cnt);
    const int ep_col0    = ep_nb * 128;

    float sg_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float su_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sd_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_ep) {
        load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, ep_col0 + 4 * lane, sg_o);
        load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, ep_col0 + 4 * lane, su_o);
        load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, ep_col0 + 4 * lane, sd_o);
    }

    float* ep_g  = reinterpret_cast<float*>(smem_raw);
    float* ep_u  = ep_g + 8 * 512;
    float* my_ep = is_up ? ep_u : ep_g;
    __syncthreads();

#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        if (m16 * 16 >= cnt) break;
#pragma unroll
        for (int half_r = 0; half_r < 2; ++half_r) {
            const int r_base = m16 * 16 + half_r * 8;
            if (r_base >= cnt) break;
            const int r_cnt = imin(8, cnt - r_base);
            if (active_w && g < r_cnt) {
                float* row_ep = my_ep + g * 512 + w_col * 64;
#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    row_ep[tn * 16 + 2 * t]         = acc[m16][tn * 2 + 0][half_r * 2 + 0];
                    row_ep[tn * 16 + 2 * t + 1]     = acc[m16][tn * 2 + 0][half_r * 2 + 1];
                    row_ep[tn * 16 + 8 + 2 * t]     = acc[m16][tn * 2 + 1][half_r * 2 + 0];
                    row_ep[tn * 16 + 8 + 2 * t + 1] = acc[m16][tn * 2 + 1][half_r * 2 + 1];
                }
            }
            __syncthreads();

            if (active_ep) {
                for (int ep_rr = ep_rr_base; ep_rr < r_cnt; ep_rr += 4) {
                    const int rp = s_slots[r_base + ep_rr];
                    const float4 gf = *reinterpret_cast<const float4*>(ep_g + ep_rr * 512 + ep_nb_loc * 128 + 4 * lane);
                    const float4 uf = *reinterpret_cast<const float4*>(ep_u + ep_rr * 512 + ep_nb_loc * 128 + 4 * lane);
                    float gv[4] = {gf.x, gf.y, gf.z, gf.w};
                    float uv[4] = {uf.x, uf.y, uf.z, uf.w};
                    fwht128(gv, lane);
                    fwht128(uv, lane);
                    float outv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        outv[j] = silu_f32(gv[j] * HAD_SCALE * sg_o[j]) * (uv[j] * HAD_SCALE * su_o[j]) * sd_o[j];
                    }
                    fwht128(outv, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
                    store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + ep_col0 + 4 * lane, outv);
                }
            }
            __syncthreads();
        }
    }
    pdl_launch();
}

// Exact FP16 Tensor Core (m16n8k16) Prefill Down (BM=64, 4 parallel nbs/pass -> 4 passes for 2048 cols!):
//   - Keeps ENTIRE 64x512 FP16 xd tile (64 KiB, XOR-swizzled) resident across ALL 16 nb blocks (1.0x xd read!)
//   - Each warp holds 2 EXL3 tiles (32 cols -> acc[4][4][4] = 64 regs, 0 B spills):
//     2x fewer a_f16 ldmatrix4 reads, 2x wider coalesced uint4 loads, branchless full-tile fast path!
template <int K2>
__global__ void __launch_bounds__(512, 1)
k_moe_exl3_down_prefill_fp16(const half* __restrict__ xd,
                             const float* __restrict__ expert_wts,
                             const uint32_t* __restrict__ down_t,
                             const half* __restrict__ down_svh,
                             void* __restrict__ y_out,
                             int k_out, int inter, int topk, int y_dtype, uint32_t flags) {
    constexpr int CB      = Q4_CB_MUL1;
    constexpr int TW      = exl3_tile_words<K2>();          // 32 (K2=8) or 48 (K2=12)
    constexpr int LW      = exl3_lane_words<K2>();          // 2  (K2=8) or 3  (K2=12)
    constexpr int V4_LOAD = (2 * TW) / 4;                   // 16 (K2=8) or 24 (K2=12) uint4s/warp!

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[64];
    __shared__ int32_t s_rows[64];
    __shared__ float   s_wts[64];

    pdl_wait();
    const int nb_cnt    = k_out >> 7;
    const int nb_groups = (nb_cnt + 15) >> 4;  // 16 nb blocks = 2048 cols/CTA (1.0x xd read!)
    const int bid       = static_cast<int>(blockIdx.x);
    const int tile_id   = bid / nb_groups;
    const int nb_grp    = bid % nb_groups;
    if (tile_id >= g_moe_pf_num_tiles) return;

    const int e      = g_moe_pf_tile_exp[tile_id];
    const int off    = g_moe_pf_tile_off[tile_id];
    const int cnt    = g_moe_pf_tile_cnt[tile_id];
    const bool evict = (flags & Q4_FLAG_EVICT_FIRST) != 0;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;   // 0..15
    const int nb_side = warp >> 2;  // 0..3 (4 parallel nb blocks/pass!)
    const int w_col   = warp & 3;   // 0..3 -> 32 cols (2 EXL3 tiles) each -> 128 cols/nb!
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    if (tid < cnt) {
        const int rp = g_moe_pf_slots[off + tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
        s_wts[tid]   = ld_f32_pdl(expert_wts + rp);
    }
    __syncthreads();

    // Dynamic SMEM (86,016 B for K2=8, 88,064 B for K2=12 <= 99 KiB opt-in):
    //   a_f16[64][512] half  (65,536 B, XOR-swizzled 16B chunks: c16_swz = c16 ^ (rr & 7))
    //   w_tmp[16][2*TW] u32  (4,096 / 6,144 B)
    //   ep_s[4][8][128] f32  (16,384 B -> 4 parallel nbs x 8 rows!)
    half* a_f16     = reinterpret_cast<half*>(smem_raw);
    uint32_t* w_all = reinterpret_cast<uint32_t*>(a_f16 + 64 * 512);
    uint32_t* my_w  = w_all + warp * (2 * TW);
    float* ep_all   = reinterpret_cast<float*>(w_all + 16 * 2 * TW);
    float* my_ep    = ep_all + nb_side * (8 * 128);

    const size_t stride_k        = static_cast<size_t>(k_out >> 4) * TW;
    const size_t stride_nb       = static_cast<size_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * stride_k;
    const uint32_t* e_base       = down_t + static_cast<size_t>(e) * expert_stride_w;
    const uint64_t pol           = evict ? l2_evict_first_pol() : 0ull;

    const int ld_r   = lane & 15;
    const int ld_c8  = lane >> 4;
    const int n_m16  = (cnt + 15) >> 4;
    const bool full_m = (n_m16 == 4);
    const bool do_ld = (lane < V4_LOAD);

    auto load_k_blk = [&](int k_blk, int k_len) {
        const int n_c16 = k_len >> 3;
        for (int rr = warp; rr < 64; rr += 16) {
            const int row_swz = rr & 7;
            if (rr < cnt) {
                const int rp = s_slots[rr];
                const half* src_r = xd + static_cast<size_t>(rp) * inter + k_blk;
                for (int c16 = lane; c16 < n_c16; c16 += 32) {
                    const int c16_swz = c16 ^ row_swz;
                    *reinterpret_cast<uint4*>(a_f16 + rr * 512 + c16_swz * 8) = ld_v4_pdl(src_r + c16 * 8);
                }
            } else {
                for (int c16 = lane; c16 < n_c16; c16 += 32) {
                    const int c16_swz = c16 ^ row_swz;
                    *reinterpret_cast<uint4*>(a_f16 + rr * 512 + c16_swz * 8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();
    };

    const bool resident_all_k = (inter <= 512);
    if (resident_all_k) load_k_blk(0, inter);

    const int nb_start = nb_grp * 16;
    const int nb_end   = imin(nb_cnt, nb_start + 16);
    const int k_tiles  = inter >> 4;

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int nb_p0 = nb_start + pass * 4;
        if (nb_p0 >= nb_end) break;
        const int my_nb      = nb_p0 + nb_side;
        const bool active_nb = (my_nb < nb_end);
        const uint32_t* t_base = active_nb ? (e_base + my_nb * stride_nb + static_cast<size_t>(w_col * 2) * TW) : e_base;

        float acc[4][4][4];  // 4 m16 tiles (64 rows) x 4 n8 tiles (32 cols) = 64 FP32 regs!
#pragma unroll
        for (int m16 = 0; m16 < 4; ++m16)
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m16][h][c] = 0.0f;

        auto prefetch_kt = [&](int kt) -> uint4 {
            if (!do_ld || !active_nb) return make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* ptr = t_base + static_cast<size_t>(kt) * stride_k + lane * 4;
            return evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
        };

        uint4 pf = prefetch_kt(0);

#pragma unroll 1
        for (int k_blk = 0; k_blk < inter; k_blk += 512) {
            const int k_len = imin(512, inter - k_blk);
            const int n_kt  = k_len >> 4;
            if (!resident_all_k) load_k_blk(k_blk, k_len);

            if (active_nb) {
#pragma unroll 1
                for (int kt_loc = 0; kt_loc < n_kt; ++kt_loc) {
                    const int kt = (k_blk >> 4) + kt_loc;
                    if (do_ld) *reinterpret_cast<uint4*>(my_w + lane * 4) = pf;
                    if (kt + 1 < k_tiles) pf = prefetch_kt(kt + 1);
                    __syncwarp();

                    const int c16_swz = (kt_loc * 2 + ld_c8) ^ (ld_r & 7);
                    uint32_t af[4][4];
#pragma unroll
                    for (int m16 = 0; m16 < 4; ++m16) {
                        if (full_m || m16 < n_m16) {
                            ldmatrix4(af[m16], a_f16 + (m16 * 16 + ld_r) * 512 + c16_swz * 8);
                        }
                    }

#pragma unroll
                    for (int tn = 0; tn < 2; ++tn) {
                        uint32_t lw[LW];
                        exl3_sh_lane_words<K2>(my_w + tn * TW, lane, lw);
                        uint32_t b0[2], b1[2];
                        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                        if (full_m) {
#pragma unroll
                            for (int m16 = 0; m16 < 4; ++m16) {
                                mma_f16_m16n8k16(acc[m16][tn * 2 + 0], af[m16], b0);
                                mma_f16_m16n8k16(acc[m16][tn * 2 + 1], af[m16], b1);
                            }
                        } else {
#pragma unroll
                            for (int m16 = 0; m16 < 4; ++m16) {
                                if (m16 < n_m16) {
                                    mma_f16_m16n8k16(acc[m16][tn * 2 + 0], af[m16], b0);
                                    mma_f16_m16n8k16(acc[m16][tn * 2 + 1], af[m16], b1);
                                }
                            }
                        }
                    }
                    __syncwarp();
                }
            }
            if (!resident_all_k && k_blk + 512 < inter) __syncthreads();
        }

    // Epilogue for 4 parallel nb blocks in ep_s[4][8][128]
    // Use per-nb_side named 4-warp barriers (bar.sync nb_side+1, 128) -> zero cross-nb stalls!
        const int col0 = my_nb * 128;
        float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_nb) load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);

        const int c_off = w_col * 32 + 2 * t;
        const int bar_id = nb_side + 1;
#pragma unroll
        for (int m16 = 0; m16 < 4; ++m16) {
            if (m16 * 16 >= cnt) break;
#pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                const int r_base = m16 * 16 + half_r * 8;
                if (r_base >= cnt) break;
                const int r_cnt = imin(8, cnt - r_base);
                if (active_nb && g < r_cnt) {
                    float* row_ep = my_ep + g * 128 + c_off;
#pragma unroll
                    for (int tn = 0; tn < 2; ++tn) {
                        row_ep[tn * 16 + 0] = acc[m16][tn * 2 + 0][half_r * 2 + 0];
                        row_ep[tn * 16 + 1] = acc[m16][tn * 2 + 0][half_r * 2 + 1];
                        row_ep[tn * 16 + 8] = acc[m16][tn * 2 + 1][half_r * 2 + 0];
                        row_ep[tn * 16 + 9] = acc[m16][tn * 2 + 1][half_r * 2 + 1];
                    }
                }
                asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");

                if (active_nb) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int rr = h * 4 + w_col;
                        if (rr < r_cnt) {
                            const int row  = s_rows[r_base + rr];
                            const float wt = s_wts[r_base + rr];
                            const float4 u = *reinterpret_cast<const float4*>(my_ep + rr * 128 + 4 * lane);
                            float v[4] = {u.x, u.y, u.z, u.w};
                            fwht128(v, lane);
#pragma unroll
                            for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j] * wt;

                            const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
                            if (y_dtype == Q4_DTYPE_F32) {
                                float* yp = static_cast<float*>(y_out) + y_off;
#pragma unroll
                                for (int j = 0; j < 4; ++j) atomicAdd(yp + j, v[j]);
                            } else if (y_dtype == Q4_DTYPE_F16) {
                                half2* yp2 = reinterpret_cast<half2*>(static_cast<half*>(y_out) + y_off);
                                atomicAdd(yp2,     __floats2half2_rn(v[0], v[1]));
                                atomicAdd(yp2 + 1, __floats2half2_rn(v[2], v[3]));
                            } else {
                                __nv_bfloat162* yp2 = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(y_out) + y_off);
                                atomicAdd(yp2,     __floats2bfloat162_rn(v[0], v[1]));
                                atomicAdd(yp2 + 1, __floats2bfloat162_rn(v[2], v[3]));
                            }
                        }
                    }
                }
                asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
            }
        }
        if (!resident_all_k) __syncthreads();
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 2C-prefill-80m. Wave 3 Zero-Slice Exact FP16 Tensor Core MoE Prefill (BM=80, BN=512)
// ============================================================================

template <int NM, int A_STRIDE, int H_OFF>
__device__ __forceinline__ void moe_pf_mma4_pipe_off(uint32_t (&acc)[5][8][2], const half* a_ptr,
                                                     const uint32_t (&b0)[2], const uint32_t (&b1)[2],
                                                     const uint32_t (&b2)[2], const uint32_t (&b3)[2],
                                                     int ld_r, int c8_swz) {
    uint32_t af_cur[4], af_nxt[4];
    ldmatrix4(af_cur, a_ptr + ld_r * A_STRIDE + c8_swz);
#pragma unroll
    for (int m16 = 0; m16 < NM; ++m16) {
        if (m16 + 1 < NM) ldmatrix4(af_nxt, a_ptr + ((m16 + 1) * 16 + ld_r) * A_STRIDE + c8_swz);
        mma_f16_m16n8k16_f16acc(acc[m16][H_OFF + 0], af_cur, b0);
        mma_f16_m16n8k16_f16acc(acc[m16][H_OFF + 1], af_cur, b1);
        mma_f16_m16n8k16_f16acc(acc[m16][H_OFF + 2], af_cur, b2);
        mma_f16_m16n8k16_f16acc(acc[m16][H_OFF + 3], af_cur, b3);
        if (m16 + 1 < NM) {
            af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
            af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
        }
    }
}

// Wave 3 Full-Inter Exact FP16-TC Prefill Gate||Up+SwiGLU (BM=80, BN=512 = ALL 4 nbs/CTA, 512t):
//   - 1.0x x gather + 1.0x FWHT128 across ALL 512 inter cols (2.0x less x traffic & FWHT128!)
//   - Double-buffered a_g[2][80][128] + a_u[2][80][128] (80 KiB) overlaps cp.async x[ks+1] with ks's MMAs!
//   - 4 EXL3 tiles/warp -> 100% full-warp uint4 weight loads (32/32 lanes for K2=8), 1:8 ldmatrix4:mma ratio!
//   - Exact same 80 acc regs (acc[5][8][2] -> <=128 regs, 0 B spills) + double-buffered 4-nb epilogue (5 syncs)!
template <int K2>
__global__ void __launch_bounds__(512, 1)
k_moe_pf_gu_fp16_80m_512n(const __nv_bfloat16* __restrict__ x,
                          const uint32_t* __restrict__ gate_t,
                          const half* __restrict__ gate_suh,
                          const half* __restrict__ gate_svh,
                          const uint32_t* __restrict__ up_t,
                          const half* __restrict__ up_suh,
                          const half* __restrict__ up_svh,
                          const half* __restrict__ down_suh,
                          half* __restrict__ xd_out,
                          int k, int inter, int topk, uint32_t flags) {
    constexpr int CB      = Q4_CB_MUL1;
    constexpr int TW      = exl3_tile_words<K2>();   // 32 (K2=8) or 48 (K2=12)
    constexpr int LW      = exl3_lane_words<K2>();   // 2  (K2=8) or 3  (K2=12)
    constexpr int W_U32   = 4 * TW;                  // 128 (K2=8) or 192 (K2=12)
    constexpr int V4_LOAD = W_U32 / 4;               // 32 (K2=8) or 48 (K2=12) uint4s/warp!

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[80];
    __shared__ int32_t s_rows[80];

    pdl_wait();
    const int nb_cnt    = inter >> 7;
    const int nb_groups = (nb_cnt + 3) >> 2;
    const int bid       = static_cast<int>(blockIdx.x);
    const int tile_id   = bid / nb_groups;
    const int nb_grp    = bid % nb_groups;
    const int num_tiles = static_cast<int>(ld_u32_pdl(&g_moe_pf_num_tiles));
    if (tile_id >= num_tiles) {
        pdl_launch();
        return;
    }

    const int e   = static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_exp[tile_id]));
    const int off = static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_off[tile_id]));
    const int cnt = static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_cnt[tile_id]));
    const bool evict_w = (tile_id + 1 >= num_tiles) ||
                         (static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_exp[tile_id + 1])) != e);
    (void)flags;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;    // 0..15
    const int is_up   = warp >> 3;   // 0 = Gate, 1 = Up
    const int w_col   = warp & 7;    // 0..7 -> 4 EXL3 tiles (64 cols) each -> 512 cols/CTA!
    const int nb_loc  = w_col >> 1;  // 0..3
    const int tn_half = w_col & 1;   // 0..1 -> EXL3 tiles 0..3 or 4..7 within my_nb
    const int w_nb    = is_up * 2 + tn_half;  // 0..3 unique warp id per nb_loc for epilogue
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int my_nb   = nb_grp * 4 + nb_loc;
    const bool nb_ok  = (my_nb < nb_cnt);

    if (tid < cnt) {
        const int rp = static_cast<int>(ld_u32_pdl(&g_moe_pf_slots[off + tid]));
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
    }
    __syncthreads();

    // Dynamic SMEM (90,112 B for K2=8, 94,208 B for K2=12; + 640 B static <= 99 KiB!):
    //   a_g[2][80][128] half  (40,960 B, double-buffered XOR-swizzled)
    //   a_u[2][80][128] half  (40,960 B, double-buffered XOR-swizzled)
    //   w_tmp[16][4*TW] u32   ( 8,192 / 12,288 B)
    half* a_g_all   = reinterpret_cast<half*>(smem_raw);
    half* a_u_all   = a_g_all + 2 * 80 * 128;
    const half* a_my_all = is_up ? a_u_all : a_g_all;
    uint32_t* my_w  = reinterpret_cast<uint32_t*>(a_u_all + 2 * 80 * 128) + warp * W_U32;

    const size_t stride_k        = static_cast<size_t>(inter >> 4) * TW;
    const size_t expert_stride_w = static_cast<size_t>(k >> 4) * stride_k;
    const int tile_col0          = (nb_ok ? my_nb : 0) * 8 + tn_half * 4;
    const uint32_t* w_base       = (is_up ? up_t : gate_t) +
                                   static_cast<size_t>(e) * expert_stride_w +
                                   static_cast<size_t>(tile_col0) * TW;
    const half* g_suh_e = gate_suh + static_cast<size_t>(e) * k;
    const half* u_suh_e = up_suh   + static_cast<size_t>(e) * k;
    const uint64_t pol  = evict_w ? l2_evict_first_pol() : 0ull;

    auto prefetch_w4 = [&](int kt, uint4& p0) {
        if (!nb_ok) {
            p0 = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const uint32_t* base = w_base + static_cast<size_t>(kt) * stride_k;
        p0 = evict_w ? ld_v4_evict(base + lane * 4, pol)
                     : __ldg(reinterpret_cast<const uint4*>(base + lane * 4));
    };

    uint4 pf0;
    prefetch_w4(0, pf0);

    uint32_t acc[5][8][2];  // 80 regs (5 m16 x 8 n8 x 2 half2 -> <=128 regs, 0 B spills!)
#pragma unroll
    for (int m16 = 0; m16 < 5; ++m16)
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[m16][h][0] = 0u;
            acc[m16][h][1] = 0u;
        }

    const int n_m16    = (cnt + 15) >> 4;
    const int rows_pad = n_m16 * 16;
    const int k_supers = k >> 7;
    const int k_tiles  = k >> 4;
    const int c8_in    = lane >> 1;
    const int sub4     = (lane & 1) * 4;
    const int ld_r     = lane & 15;
    const int ld_c8    = lane >> 4;

    // Warp-local row striping matches run_fwht -> cp_wait<0>() only needs __syncwarp() (16 fewer CTA barriers!)
    auto issue_cp_x = [&](int ks, int st) {
        half* a_dst = a_g_all + st * (80 * 128);
        const int k_off = ks * 128;
        if (lane < 16) {
            const int c8 = lane;
            for (int rr = warp; rr < rows_pad; rr += 16) {
                const int c_dst = (c8 ^ (rr & 7)) * 8;
                const bool ok   = (rr < cnt);
                const int row   = ok ? s_rows[rr] : 0;
                cp16z(a_dst + rr * 128 + c_dst, x + static_cast<size_t>(row) * k + k_off + c8 * 8, ok);
            }
        }
        cp_commit();
    };

    auto run_fwht = [&](int ks, int st) {
        half* a_g = a_g_all + st * (80 * 128);
        half* a_u = a_u_all + st * (80 * 128);
        const int k_off = ks * 128;
        float sg_in[4], su_in[4];
        load4_typed(g_suh_e, Q4_DTYPE_F16, k_off + 4 * lane, sg_in);
        load4_typed(u_suh_e, Q4_DTYPE_F16, k_off + 4 * lane, su_in);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sg_in[j] *= HAD_SCALE;
            su_in[j] *= HAD_SCALE;
        }
        for (int rr = warp; rr < rows_pad; rr += 16) {
            const int c_dst = ((c8_in ^ (rr & 7)) * 8) + sub4;
            if (rr < cnt) {
                const uint2 raw = *reinterpret_cast<const uint2*>(a_g + rr * 128 + c_dst);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float gv[4] = {f0.x * sg_in[0], f0.y * sg_in[1], f1.x * sg_in[2], f1.y * sg_in[3]};
                float uv[4] = {f0.x * su_in[0], f0.y * su_in[1], f1.x * su_in[2], f1.y * su_in[3]};
                fwht128(gv, lane);
                fwht128(uv, lane);
                const half2 gh0 = __floats2half2_rn(gv[0], gv[1]);
                const half2 gh1 = __floats2half2_rn(gv[2], gv[3]);
                const half2 uh0 = __floats2half2_rn(uv[0], uv[1]);
                const half2 uh1 = __floats2half2_rn(uv[2], uv[3]);
                uint2 gu, uu;
                gu.x = *reinterpret_cast<const uint32_t*>(&gh0); gu.y = *reinterpret_cast<const uint32_t*>(&gh1);
                uu.x = *reinterpret_cast<const uint32_t*>(&uh0); uu.y = *reinterpret_cast<const uint32_t*>(&uh1);
                *reinterpret_cast<uint2*>(a_g + rr * 128 + c_dst) = gu;
                *reinterpret_cast<uint2*>(a_u + rr * 128 + c_dst) = uu;
            } else {
                *reinterpret_cast<uint2*>(a_u + rr * 128 + c_dst) = make_uint2(0u, 0u);
            }
        }
    };

    issue_cp_x(0, 0);
    cp_wait<0>();
    __syncwarp();
    run_fwht(0, 0);
    __syncthreads();

#pragma unroll 1
    for (int ks = 0; ks < k_supers; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < k_supers) issue_cp_x(ks + 1, nxt);

        if (nb_ok) {
            const half* a_my = a_my_all + cur * (80 * 128);
#pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                const int kt = ks * 8 + k16;
                *reinterpret_cast<uint4*>(my_w + lane * 4) = pf0;
                if constexpr (V4_LOAD > 32) {
                    if (lane < (V4_LOAD - 32)) {
                        const uint32_t* base = w_base + static_cast<size_t>(kt) * stride_k;
                        *reinterpret_cast<uint4*>(my_w + (32 + lane) * 4) =
                            evict_w ? ld_v4_evict(base + (32 + lane) * 4, pol)
                                    : __ldg(reinterpret_cast<const uint4*>(base + (32 + lane) * 4));
                    }
                }
                if (kt + 1 < k_tiles) prefetch_w4(kt + 1, pf0);
                __syncwarp();

                uint32_t lw[LW];
                uint32_t b0[2], b1[2], b2[2], b3[2];
                const int c8_swz = ((k16 * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                exl3_sh_lane_words<K2>(my_w + 0 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b0, b1);
                exl3_sh_lane_words<K2>(my_w + 1 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b2, b3);
                if (n_m16 == 1)      moe_pf_mma4_pipe_off<1, 128, 0>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 2) moe_pf_mma4_pipe_off<2, 128, 0>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 3) moe_pf_mma4_pipe_off<3, 128, 0>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 4) moe_pf_mma4_pipe_off<4, 128, 0>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else                 moe_pf_mma4_pipe_off<5, 128, 0>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);

                exl3_sh_lane_words<K2>(my_w + 2 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b0, b1);
                exl3_sh_lane_words<K2>(my_w + 3 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b2, b3);
                if (n_m16 == 1)      moe_pf_mma4_pipe_off<1, 128, 4>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 2) moe_pf_mma4_pipe_off<2, 128, 4>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 3) moe_pf_mma4_pipe_off<3, 128, 4>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 4) moe_pf_mma4_pipe_off<4, 128, 4>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                else                 moe_pf_mma4_pipe_off<5, 128, 4>(acc, a_my, b0, b1, b2, b3, ld_r, c8_swz);
                __syncwarp();
            }
        }

        if (ks + 1 < k_supers) {
            cp_wait<0>();
            __syncwarp();
            run_fwht(ks + 1, nxt);
            __syncthreads();
        }
    }

    // Double-buffered 4-nb epilogue (ep[2][2][4][16][136] half = 69,632 B <= dead 81,920 B a_g+a_u!):
    const int col0 = my_nb * 128;
    float sg_o[4] = {0.f, 0.f, 0.f, 0.f};
    float su_o[4] = {0.f, 0.f, 0.f, 0.f};
    float sd_o[4] = {0.f, 0.f, 0.f, 0.f};
    if (nb_ok) {
        load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg_o);
        load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su_o);
        load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd_o);
    }

    half* ep_base = reinterpret_cast<half*>(smem_raw);
    const int c_off0 = tn_half * 64 + 2 * t;
    constexpr float SC_O = 4.0f * HAD_SCALE;
    __syncthreads();

#pragma unroll 1
    for (int m16 = 0; m16 < n_m16; ++m16) {
        const int r_base = m16 * 16;
        const int r_cnt  = imin(16, cnt - r_base);
        const int buf    = m16 & 1;

        if (nb_ok) {
            uint32_t d[8][2];
            switch (m16) {
                case 0:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[0][h][0]; d[h][1] = acc[0][h][1]; }
                    break;
                case 1:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[1][h][0]; d[h][1] = acc[1][h][1]; }
                    break;
                case 2:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[2][h][0]; d[h][1] = acc[2][h][1]; }
                    break;
                case 3:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[3][h][0]; d[h][1] = acc[3][h][1]; }
                    break;
                default:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[4][h][0]; d[h][1] = acc[4][h][1]; }
                    break;
            }
            half* ep_my = ep_base + (buf * 8 + is_up * 4 + nb_loc) * (16 * 136);
            if (g < r_cnt) {
#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    *reinterpret_cast<uint32_t*>(ep_my + g * 136 + c_off0 + tn * 16 + 0) = d[tn * 2 + 0][0];
                    *reinterpret_cast<uint32_t*>(ep_my + g * 136 + c_off0 + tn * 16 + 8) = d[tn * 2 + 1][0];
                }
            }
            if (g + 8 < r_cnt) {
#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    *reinterpret_cast<uint32_t*>(ep_my + (g + 8) * 136 + c_off0 + tn * 16 + 0) = d[tn * 2 + 0][1];
                    *reinterpret_cast<uint32_t*>(ep_my + (g + 8) * 136 + c_off0 + tn * 16 + 8) = d[tn * 2 + 1][1];
                }
            }
        }
        __syncthreads();

        if (nb_ok) {
            const half* ep_g_cur = ep_base + (buf * 8 + 0 * 4 + nb_loc) * (16 * 136);
            const half* ep_u_cur = ep_base + (buf * 8 + 1 * 4 + nb_loc) * (16 * 136);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int rr = w_nb * 4 + h;
                if (rr < r_cnt) {
                    const int rp = s_slots[r_base + rr];
                    float gv[4], uv[4];
                    load4_typed(ep_g_cur + rr * 136, Q4_DTYPE_F16, 4 * lane, gv);
                    load4_typed(ep_u_cur + rr * 136, Q4_DTYPE_F16, 4 * lane, uv);
                    fwht128(gv, lane);
                    fwht128(uv, lane);
                    float outv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        outv[j] = fast_silu_f32(gv[j] * SC_O * sg_o[j]) * (uv[j] * SC_O * su_o[j]) * sd_o[j];
                    }
                    fwht128(outv, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) outv[j] *= HAD_SCALE;
                    store4_f16_cs(xd_out, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
                }
            }
        }
    }
    __syncthreads();
    pdl_launch();
}

// Wave 3 High-Occupancy L2-Resident 4-nb Prefill Down (256t, 2 CTAs/SM, BM=80, BN=512, nb_grp OUTER):
//   - Reuses BM=80 expert tiles from Gate||Up (zero second bucketizer launch!)
//   - 256t (8 warps, 4 EXL3 tiles/warp) -> 100% full-warp uint4 weight loads, 1:8 ldmatrix4:mma, 2 CTAs/SM!
//   - grid(max_tiles, nb_groups): nb_grp OUTER pins active F32 y_out slice in GB10 24 MiB L2;
//     cp16z_evict on xd + L2::evict_first on W_down keeps 100% of L2 clean for y_out!
//   - red_add_f32x4 cuts F32 atomic ops 4x + double-buffered 4-nb epilogue (34,816 B -> 2 CTAs/SM, 5 syncs)!
template <int K2>
__global__ void __launch_bounds__(256, 2)
k_moe_pf_dn_fp16_80m_512n(const half* __restrict__ xd,
                          const float* __restrict__ expert_wts,
                          const uint32_t* __restrict__ down_t,
                          const half* __restrict__ down_svh,
                          void* __restrict__ y_out,
                          int k_out, int inter, int topk, int y_dtype, uint32_t flags) {
    constexpr int CB      = Q4_CB_MUL1;
    constexpr int TW      = exl3_tile_words<K2>();   // 32 (K2=8) or 48 (K2=12)
    constexpr int LW      = exl3_lane_words<K2>();   // 2  (K2=8) or 3  (K2=12)
    constexpr int W_U32   = 4 * TW;                  // 128 (K2=8) or 192 (K2=12)
    constexpr int V4_LOAD = W_U32 / 4;               // 32 (K2=8) or 48 (K2=12) uint4s/warp!

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[80];
    __shared__ int32_t s_rows[80];
    __shared__ float   s_wts[80];
    __shared__ int32_t s_meta[2];

    pdl_wait();
    const int nb_cnt    = k_out >> 7;
    const int tile_id   = static_cast<int>(blockIdx.x);
    const int nb_grp    = static_cast<int>(blockIdx.y);
    const int num_tiles = static_cast<int>(ld_u32_pdl(&g_moe_pf_num_tiles));
    if (tile_id >= num_tiles) {
        pdl_launch();
        return;
    }

    const int e_init   = static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_exp[tile_id]));
    const int off      = static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_off[tile_id]));
    const int cnt_init = static_cast<int>(ld_u32_pdl(&g_moe_pf_tile_cnt[tile_id]));
    (void)flags;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const bool nb_ok = (nb_grp * 4 + (warp >> 1)) < nb_cnt;

    if (tid == 0) {
        s_meta[0] = e_init;
        s_meta[1] = cnt_init;
    }
    if (tid < cnt_init) {
        const int rp = static_cast<int>(ld_u32_pdl(&g_moe_pf_slots[off + tid]));
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
        s_wts[tid]   = ld_f32_pdl(expert_wts + rp);
    }
    __syncthreads();

    // Dynamic SMEM: max(a_s[2][80][64] + w_tmp[8][4*TW], ep[2][4][16][136]) = 34,816 B -> 2 CTAs/SM!
    uint32_t* my_w = reinterpret_cast<uint32_t*>(reinterpret_cast<half*>(smem_raw) + 2 * 80 * 64) + warp * W_U32;

    const size_t stride_k        = static_cast<size_t>(k_out >> 4) * TW;
    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * stride_k;
    const int my_nb_init         = nb_grp * 4 + (warp >> 1);
    const int tile_col0          = (nb_ok ? my_nb_init : 0) * 8 + (warp & 1) * 4;
    const uint32_t* w_cur        = down_t + static_cast<size_t>(e_init) * expert_stride_w +
                                   static_cast<size_t>(tile_col0) * TW;
    const uint64_t pol_evict     = l2_evict_first_pol();

    auto prefetch_w4 = [&](const uint32_t* base, uint4& p0, uint4& p1) {
        if (!nb_ok) {
            p0 = make_uint4(0u, 0u, 0u, 0u);
            p1 = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        p0 = ld_v4_evict(base + lane * 4, pol_evict);
        if constexpr (V4_LOAD > 32) {
            if (lane < (V4_LOAD - 32)) {
                p1 = ld_v4_evict(base + (32 + lane) * 4, pol_evict);
            }
        }
    };

    uint4 pf0, pf1;
    prefetch_w4(w_cur, pf0, pf1);

    uint32_t acc[5][8][2];  // 80 regs (5 m16 x 8 n8 x 2 half2 -> <=128 regs, 2 CTAs/SM, 0 B spills!)
#pragma unroll
    for (int m16 = 0; m16 < 5; ++m16)
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[m16][h][0] = 0u;
            acc[m16][h][1] = 0u;
        }

    const int n_m16   = (cnt_init + 15) >> 4;
    const int cp_lim  = n_m16 * 128;
    const int k_blks  = inter >> 6;
    const int k_tiles = inter >> 4;

    // Interleaved 1-uint4-per-sub L2::evict_first prefetch for xd:
    //   Uses only 4 regs (0 B spills for K2=8/12), hides 100% of LDG.E.EF.128 latency behind 40 MMAs,
    //   and keeps GB10's 24 MiB L2 clean for the active F32 y_out slice!
    auto load_xd_one = [&](int kb, int i) -> uint4 {
        const int idx = tid + i * 256;
        const int rr  = idx >> 3;
        const int c8  = idx & 7;
        if (idx < cp_lim && rr < cnt_init) {
            const int rp = s_slots[rr];
            return ld_v4_evict(xd + static_cast<size_t>(rp) * inter + kb * 64 + c8 * 8, pol_evict);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_xd_one = [&](int st, int i, uint4 v) {
        const int idx = tid + i * 256;
        if (idx < cp_lim) {
            const int rr    = idx >> 3;
            const int c8    = idx & 7;
            const int c_dst = (c8 ^ (rr & 7)) * 8;
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(smem_raw) + st * (80 * 64) + rr * 64 + c_dst) = v;
        }
    };

    {
        uint4 v0 = load_xd_one(0, 0);
        uint4 v1 = load_xd_one(0, 1);
        uint4 v2 = load_xd_one(0, 2);
        store_xd_one(0, 0, v0);
        store_xd_one(0, 1, v1);
        store_xd_one(0, 2, v2);
    }
    __syncthreads();

#pragma unroll 1
    for (int kb = 0; kb < k_blks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (kb + 1 < k_blks);
        const half* a_cur  = reinterpret_cast<const half*>(smem_raw) + cur * (80 * 64);

#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            uint4 xd_v = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (K2 <= 8) {
                if (has_nxt && sub < 3) xd_v = load_xd_one(kb + 1, sub);
            }

            if (nb_ok) {
                const int kt = kb * 4 + sub;
                *reinterpret_cast<uint4*>(my_w + lane * 4) = pf0;
                if constexpr (V4_LOAD > 32) {
                    if (lane < (V4_LOAD - 32)) *reinterpret_cast<uint4*>(my_w + (32 + lane) * 4) = pf1;
                }
                w_cur += stride_k;
                if (kt + 1 < k_tiles) prefetch_w4(w_cur, pf0, pf1);
                __syncwarp();

                uint32_t lw[LW];
                uint32_t b0[2], b1[2], b2[2], b3[2];
                const int ld_r   = lane & 15;
                const int ld_c8  = lane >> 4;
                const int c8_swz = ((sub * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                exl3_sh_lane_words<K2>(my_w + 0 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b0, b1);
                exl3_sh_lane_words<K2>(my_w + 1 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b2, b3);
                if (n_m16 == 1)      moe_pf_mma4_pipe_off<1, 64, 0>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 2) moe_pf_mma4_pipe_off<2, 64, 0>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 3) moe_pf_mma4_pipe_off<3, 64, 0>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 4) moe_pf_mma4_pipe_off<4, 64, 0>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else                 moe_pf_mma4_pipe_off<5, 64, 0>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);

                exl3_sh_lane_words<K2>(my_w + 2 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b0, b1);
                exl3_sh_lane_words<K2>(my_w + 3 * TW, lane, lw);
                exl3_decode_lane_div4<K2, CB>(lw, lane, b2, b3);
                if (n_m16 == 1)      moe_pf_mma4_pipe_off<1, 64, 4>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 2) moe_pf_mma4_pipe_off<2, 64, 4>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 3) moe_pf_mma4_pipe_off<3, 64, 4>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else if (n_m16 == 4) moe_pf_mma4_pipe_off<4, 64, 4>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                else                 moe_pf_mma4_pipe_off<5, 64, 4>(acc, a_cur, b0, b1, b2, b3, ld_r, c8_swz);
                __syncwarp();
            }
            if constexpr (K2 <= 8) {
                if (has_nxt && sub < 3) store_xd_one(nxt, sub, xd_v);
            } else {
                if (has_nxt && sub < 3) store_xd_one(nxt, sub, load_xd_one(kb + 1, sub));
            }
        }
        if (has_nxt) __syncthreads();
    }

    // Double-buffered 4-nb epilogue: ep[2][4][16][136] half (34,816 B -> 2 CTAs/SM, 5 syncs total!)
    const int e       = s_meta[0];
    const int cnt     = s_meta[1];
    const int nb_loc  = warp >> 1;
    const int tn_half = warp & 1;
    const int my_nb   = static_cast<int>(blockIdx.y) * 4 + nb_loc;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int col0    = my_nb * 128;
    float sv[4] = {0.f, 0.f, 0.f, 0.f};
    if (nb_ok) load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);

    half* ep_base = reinterpret_cast<half*>(smem_raw);
    const int c_off0 = tn_half * 64 + 2 * t;
    constexpr float SC_O = 4.0f * HAD_SCALE;
    __syncthreads();

#pragma unroll 1
    for (int m16 = 0; m16 < n_m16; ++m16) {
        const int r_base = m16 * 16;
        const int r_cnt  = imin(16, cnt - r_base);
        const int buf    = m16 & 1;

        if (nb_ok) {
            uint32_t d[8][2];
            switch (m16) {
                case 0:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[0][h][0]; d[h][1] = acc[0][h][1]; }
                    break;
                case 1:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[1][h][0]; d[h][1] = acc[1][h][1]; }
                    break;
                case 2:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[2][h][0]; d[h][1] = acc[2][h][1]; }
                    break;
                case 3:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[3][h][0]; d[h][1] = acc[3][h][1]; }
                    break;
                default:
#pragma unroll
                    for (int h = 0; h < 8; ++h) { d[h][0] = acc[4][h][0]; d[h][1] = acc[4][h][1]; }
                    break;
            }
            half* ep_my = ep_base + (buf * 4 + nb_loc) * (16 * 136);
            if (g < r_cnt) {
#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    *reinterpret_cast<uint32_t*>(ep_my + g * 136 + c_off0 + tn * 16 + 0) = d[tn * 2 + 0][0];
                    *reinterpret_cast<uint32_t*>(ep_my + g * 136 + c_off0 + tn * 16 + 8) = d[tn * 2 + 1][0];
                }
            }
            if (g + 8 < r_cnt) {
#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    *reinterpret_cast<uint32_t*>(ep_my + (g + 8) * 136 + c_off0 + tn * 16 + 0) = d[tn * 2 + 0][1];
                    *reinterpret_cast<uint32_t*>(ep_my + (g + 8) * 136 + c_off0 + tn * 16 + 8) = d[tn * 2 + 1][1];
                }
            }
        }
        __syncthreads();

        if (nb_ok) {
            const half* ep_my = ep_base + (buf * 4 + nb_loc) * (16 * 136);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int rr = tn_half * 8 + h;
                if (rr < r_cnt) {
                    const int row  = s_rows[r_base + rr];
                    const float wt = s_wts[r_base + rr];
                    float v[4];
                    load4_typed(ep_my + rr * 136, Q4_DTYPE_F16, 4 * lane, v);
                    fwht128(v, lane);
                    const float sw = SC_O * wt;
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = v[j] * sw * sv[j];
                    const size_t y_off = static_cast<size_t>(row) * k_out + col0 + 4 * lane;
                    if (y_dtype == Q4_DTYPE_F32) {
                        red_add_f32x4(static_cast<float*>(y_out) + y_off, v[0], v[1], v[2], v[3]);
                    } else if (y_dtype == Q4_DTYPE_F16) {
                        half2* yp2 = reinterpret_cast<half2*>(static_cast<half*>(y_out) + y_off);
                        red_add_f16x2(yp2,     __floats2half2_rn(v[0], v[1]));
                        red_add_f16x2(yp2 + 1, __floats2half2_rn(v[2], v[3]));
                    } else {
                        __nv_bfloat162* yp2 = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(y_out) + y_off);
                        red_add_bf16x2(yp2,     __floats2bfloat162_rn(v[0], v[1]));
                        red_add_bf16x2(yp2 + 1, __floats2bfloat162_rn(v[2], v[3]));
                    }
                }
            }
        }
    }
    __syncthreads();
    pdl_launch();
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
    pdl_wait();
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

    if (d->m == 1 && d->k == 2048 && d->num_experts <= 256) {
        const unsigned n_ctas = (d->num_experts >= 64) ? 64u : static_cast<unsigned>(d->num_experts);
        return launch_kernel(k_moe_route_fused_m1, dim3(n_ctas), dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                             static_cast<float*>(d->logits), static_cast<int32_t*>(d->expert_ids),
                             static_cast<float*>(d->expert_wts),
                             d->k, d->num_experts, d->topk, d->norm_topk, d->flags);
    }

    // Wave 4 4-CTA/SM Double-Buffered cp.async Tensor Core Router (M > 256):
    //   16 KiB SMEM (4 CTAs/SM!) + 2-stage cp.async gate_w + ldmatrix4 on BOTH A & B + softmax_topk!
    if (d->m > 256 && (d->k & 63) == 0) {
        const dim3 grid_tc(static_cast<unsigned>((d->num_experts + 63) / 64),
                           static_cast<unsigned>((d->m + 63) / 64), 1);
        int32_t rc = launch_kernel(k_moe_router_logits_tc_prefill, grid_tc, dim3(128), 0, stream, d->flags,
                                   static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                                   static_cast<float*>(d->logits), d->m, d->k, d->num_experts);
        if (rc != Q4_OK) return rc;
        const dim3 grid2(static_cast<unsigned>((d->m + 3) / 4), 1, 1);
        return launch_kernel(k_moe_softmax_topk, grid2, dim3(128), 0, stream, d->flags,
                             static_cast<const float*>(d->logits),
                             static_cast<int32_t*>(d->expert_ids),
                             static_cast<float*>(d->expert_wts),
                             d->m, d->num_experts, d->topk, d->norm_topk);
    }

    if (d->k == 2048 && d->m <= 256) {
        if (d->m <= 8) {
            const unsigned n_ctas = static_cast<unsigned>((d->num_experts + 1) / 2);
            return launch_kernel(k_moe_route_fused_batch_k2048<8, 2>, dim3(n_ctas, 1, 1), dim3(128), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                                 static_cast<float*>(d->logits), static_cast<int32_t*>(d->expert_ids),
                                 static_cast<float*>(d->expert_wts),
                                 d->m, d->num_experts, d->topk, d->norm_topk, d->flags);
        }
        int32_t rc = Q4_OK;
        const unsigned e_ctas = static_cast<unsigned>((d->num_experts + 3) / 4);
        if (d->m <= 32) {
            const dim3 grid_l(e_ctas, static_cast<unsigned>((d->m + 15) / 16), 1);
            rc = launch_kernel(k_moe_route_logits_k2048_sim4<16>, grid_l, dim3(128), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                               static_cast<float*>(d->logits), d->m, d->num_experts, d->flags);
        } else if (d->m <= 64) {
            const dim3 grid_l(e_ctas, static_cast<unsigned>((d->m + 31) / 32), 1);
            rc = launch_kernel(k_moe_route_logits_k2048_sim4<32>, grid_l, dim3(128), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                               static_cast<float*>(d->logits), d->m, d->num_experts, d->flags);
        } else {
            const dim3 grid_l(e_ctas, static_cast<unsigned>((d->m + 63) / 64), 1);
            rc = launch_kernel(k_moe_route_logits_k2048_sim4<64>, grid_l, dim3(128), 0, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                               static_cast<float*>(d->logits), d->m, d->num_experts, d->flags);
        }
        if (rc != Q4_OK) return rc;
        const dim3 grid2(static_cast<unsigned>((d->m + 3) / 4), 1, 1);
        return launch_kernel(k_moe_softmax_topk, grid2, dim3(128), 0, stream, d->flags,
                             static_cast<const float*>(d->logits),
                             static_cast<int32_t*>(d->expert_ids),
                             static_cast<float*>(d->expert_wts),
                             d->m, d->num_experts, d->topk, d->norm_topk);
    }

    const dim3 grid(static_cast<unsigned>((d->num_experts + 3) / 4), 1, 1);
    if (d->m <= 8) {
        return launch_kernel(k_moe_route_fused_batch<8>, grid, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                             static_cast<float*>(d->logits), static_cast<int32_t*>(d->expert_ids),
                             static_cast<float*>(d->expert_wts),
                             d->m, d->k, d->num_experts, d->topk, d->norm_topk, d->flags);
    }
    if (d->m <= 8192) {
        const dim3 grid_b(static_cast<unsigned>((d->num_experts + 3) / 4),
                          static_cast<unsigned>((d->m + 15) / 16), 1);
        return launch_kernel(k_moe_route_fused_batch<16>, grid_b, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                             static_cast<float*>(d->logits), static_cast<int32_t*>(d->expert_ids),
                             static_cast<float*>(d->expert_wts),
                             d->m, d->k, d->num_experts, d->topk, d->norm_topk, d->flags);
    }

    // Fallback for prefill chunks M > 16: tile in slices of 16 rows + topk kernel
    int32_t rc = Q4_OK;
    for (int r0 = 0; r0 < d->m && rc == Q4_OK; r0 += 16) {
        const int rm = (d->m - r0 < 16) ? (d->m - r0) : 16;
        rc = launch_kernel(k_moe_router_logits<16>, grid, dim3(128), 0, stream, d->flags,
                           static_cast<const __nv_bfloat16*>(d->x) + static_cast<size_t>(r0) * d->k,
                           static_cast<const half*>(d->gate_w),
                           static_cast<float*>(d->logits) + static_cast<size_t>(r0) * d->num_experts,
                           rm, d->k, d->num_experts, d->flags);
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
    if (d->m <= 0 || d->m > 8192 || (d->k & 127) || (d->inter & 127)) return Q4_ERR_INVALID_ARG;

    const int nb_cnt = d->inter >> 7;
    const int total_slots = d->m * d->topk;

    // Prefill MoE for M > 256:
    //   BM=80, BN=512 (1.0x x + 1.0x FWHT128, double-buffered cp.async x, smart L2 W sharing across multi-tile experts)!
    if (d->m > 256) {
        if (total_slots > Q4_MOE_PF_MAX_SLOTS || d->num_experts > 256) return Q4_ERR_INVALID_ARG;
        if (d->k2 != 8 && d->k2 != 12) return Q4_ERR_UNSUPPORTED;

        int32_t rc = launch_kernel(k_moe_pf_group_experts<80>, dim3(1), dim3(256), 0, stream, d->flags,
                                   static_cast<const int32_t*>(d->expert_ids), total_slots);
        if (rc != Q4_OK) return rc;

        g_moe_pf_last_eids   = d->expert_ids;
        g_moe_pf_last_xd     = d->xd;
        g_moe_pf_last_stream = stream;
        g_moe_pf_last_slots  = total_slots;
        g_moe_pf_last_inter  = d->inter;

        const int e_cap = (d->num_experts > 0 && d->num_experts <= 256) ? d->num_experts : 256;
        const int max_t_est = e_cap + (total_slots / 80);
        const int max_tiles = (max_t_est < Q4_MOE_PF_MAX_TILES) ? max_t_est : Q4_MOE_PF_MAX_TILES;
        const int nb_groups = (nb_cnt + 3) >> 2;
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_groups), 1, 1);
        if (d->k2 == 8) {
            constexpr size_t smem8 = 2 * 2 * 80 * 128 * sizeof(half) + 16 * 4 * 32 * sizeof(uint32_t);  // 90,112 B
            return launch_kernel(k_moe_pf_gu_fp16_80m_512n<8>, grid, dim3(512), smem8, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x),
                                 static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                 static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                 static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                 static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                 d->k, d->inter, d->topk, d->flags);
        }
        constexpr size_t smem12 = 2 * 2 * 80 * 128 * sizeof(half) + 16 * 4 * 48 * sizeof(uint32_t);  // 94,208 B
        return launch_kernel(k_moe_pf_gu_fp16_80m_512n<12>, grid, dim3(512), smem12, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x),
                             static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                             static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                             static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                             static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                             d->k, d->inter, d->topk, d->flags);
    }

    // Expert-grouped path for M >= 2 (up to M=256):
    //   M=2..16:  TILE_CAP=8 (32 acc regs, 2-nb fused 32 KiB -> 3 CTAs/SM for M>=8 -> 2x fewer x/FWHT128!)
    //   M=17..256: TILE_CAP=16 (2-nb fused 256t for K2=8 even nb_cnt -> 2x fewer x/FWHT128, 48 KiB -> 2 CTAs/SM!)
    if (d->m >= 2 && total_slots <= 2048 && (d->k2 == 8 || d->k2 == 12)) {
        const bool use_t8 = (d->m <= 8);
        int32_t rc = use_t8
            ? launch_kernel(k_moe_group_experts<8>, dim3(1), dim3(256), 0, stream, d->flags,
                            static_cast<const int32_t*>(d->expert_ids), total_slots)
            : launch_kernel(k_moe_group_experts<16>, dim3(1), dim3(256), 0, stream, d->flags,
                            static_cast<const int32_t*>(d->expert_ids), total_slots);
        if (rc != Q4_OK) return rc;
        g_moe_grp_last_eids   = d->expert_ids;
        g_moe_grp_last_xd     = d->xd;
        g_moe_grp_last_stream = stream;
        g_moe_grp_last_slots  = total_slots;
        g_moe_grp_last_tcap   = use_t8 ? 8 : 16;

        const int e_cap = (d->num_experts > 0 && d->num_experts <= 256) ? d->num_experts : 256;
        const int tcap_gu = use_t8 ? 8 : 16;
        const int t_bound = e_cap + (total_slots / tcap_gu);
        int max_tiles = (total_slots < t_bound) ? total_slots : t_bound;
        if (max_tiles > Q4_MOE_MAX_TILES) max_tiles = Q4_MOE_MAX_TILES;
        if (d->k2 == 8 && (nb_cnt & 1) == 0 && !use_t8) {
            const dim3 grid2(static_cast<unsigned>(max_tiles * (nb_cnt >> 1)), 1, 1);
            constexpr size_t smem2 = (8 * 256 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half)) +
                                     2 * 2 * 16 * 128 * sizeof(float);  // exact 49,152 B = 48 KiB (0 B spills!)
            return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped_2nb<8, 16>, grid2, dim3(256), smem2, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x),
                                 static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                 static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                 static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                 static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                 d->k, d->inter, d->topk, d->flags);
        }
        if (use_t8) {
            const dim3 grid(static_cast<unsigned>(max_tiles * nb_cnt), 1, 1);
            constexpr size_t smem8 = 4 * 8 * 128 * sizeof(float) + 2 * 8 * 128 * sizeof(float);  // 24,576 B (4 CTAs/SM!)
            if (d->k2 == 8) {
                return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped<8, 8>, grid, dim3(128), smem8, stream, d->flags,
                                     static_cast<const __nv_bfloat16*>(d->x),
                                     static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                     static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                     static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                     static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                     d->k, d->inter, d->topk, d->flags);
            }
            return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped<12, 8>, grid, dim3(128), smem8, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x),
                                 static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                 static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                 static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                 static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                 d->k, d->inter, d->topk, d->flags);
        }
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_cnt), 1, 1);
        if (d->k2 == 8) {
            constexpr size_t smem = (4 * 256 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half)) + 2 * 16 * 128 * sizeof(float);  // 28,672 B
            return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped<8, 16>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x),
                                 static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                 static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                 static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                 static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                 d->k, d->inter, d->topk, d->flags);
        }
        constexpr size_t smem12 = (4 * 384 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half)) + 2 * 16 * 128 * sizeof(float);  // 30,720 B
        return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped<12, 16>, grid, dim3(128), smem12, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x),
                             static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                             static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                             static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                             static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                             d->k, d->inter, d->topk, d->flags);
    }

    const int items = total_slots * nb_cnt;
    const int k_supers = d->k >> 7;
    int sk = d->sk;
    if (sk <= 0) {
        // Exact divisor SK=4 at M=1 (32 * 4 = 128 CTAs in 1 resident wave, 16/4=4 exact super-steps!)
        if (items < 48 && d->scratch && d->counters && (k_supers >= 4) && ((k_supers & 3) == 0)) sk = 4;
        else if (items < 48 && d->scratch && d->counters && k_supers >= 3) sk = 3;
        else sk = 1;
    }
    if (sk > 1 && (!d->scratch || !d->counters)) return Q4_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned>(items * sk), 1, 1);
    const dim3 block(128, 1, 1);

    if (d->k2 == 8) {
        constexpr size_t smem = 4 * 256 * sizeof(uint32_t) + 1024 * sizeof(half);  // 6,144 B
        return launch_kernel(k_moe_exl3_gate_up_swiglu<8>, grid, block, smem, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const int32_t*>(d->expert_ids),
                             static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                             static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                             static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                             static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                             static_cast<float*>(d->scratch), static_cast<int*>(d->counters),
                             d->m, d->k, d->inter, d->topk, sk, d->flags);
    } else if (d->k2 == 12) {
        constexpr size_t smem = 4 * 384 * sizeof(uint32_t) + 1024 * sizeof(half);  // 8,192 B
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
    if (d->m <= 0 || d->m > 8192 || (d->k & 127) || (d->inter & 127)) return Q4_ERR_INVALID_ARG;

    const int nb_cnt = d->k >> 7;
    const int total_slots = d->m * d->topk;

    // Prefill Down for M > 256:
    //   - Exact FP16 TC BM=160 (2 K-half CTAs/chunk, 1.0x xd + 1.0x W_down) for served inter == 512 (reuses GU bucketizer!)
    //   - Exact FP16 TC BM=64 fallback for non-512 inter synthetic tests!
    if (d->m > 256) {
        if (total_slots > Q4_MOE_PF_MAX_SLOTS || d->num_experts > 256) return Q4_ERR_INVALID_ARG;
        if (d->k2 != 8 && d->k2 != 12) return Q4_ERR_UNSUPPORTED;

        if (!(d->flags & Q4_FLAG_ACCUM_OUT)) {
            const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
            int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->k * elem, stream);
            if (rc != Q4_OK) return rc;
        }
        const int e_cap = (d->num_experts > 0 && d->num_experts <= 256) ? d->num_experts : 256;
        const bool reuse_pf_grp = (d->expert_ids == g_moe_pf_last_eids) &&
                                  (d->xd == g_moe_pf_last_xd) &&
                                  (stream == g_moe_pf_last_stream) &&
                                  (total_slots == g_moe_pf_last_slots) &&
                                  (d->inter == g_moe_pf_last_inter);
        g_moe_pf_last_eids = nullptr;

        if (!reuse_pf_grp) {
            int32_t rc = launch_kernel(k_moe_pf_group_experts<80>, dim3(1), dim3(256), 0, stream, d->flags,
                                       static_cast<const int32_t*>(d->expert_ids), total_slots);
            if (rc != Q4_OK) return rc;
        }
        const int nb_groups = (nb_cnt + 3) >> 2;
        const int max_t_est = e_cap + (total_slots / 80);
        const int max_tiles = (max_t_est < Q4_MOE_PF_MAX_TILES) ? max_t_est : Q4_MOE_PF_MAX_TILES;
        const dim3 grid_dn(static_cast<unsigned>(max_tiles), static_cast<unsigned>(nb_groups), 1);
        constexpr size_t smem_dn = 2 * 4 * 16 * 136 * sizeof(half);  // 34,816 B >= 26,624 B -> 2 CTAs/SM!
        if (d->k2 == 8) {
            return launch_kernel(k_moe_pf_dn_fp16_80m_512n<8>, grid_dn, dim3(256), smem_dn, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        return launch_kernel(k_moe_pf_dn_fp16_80m_512n<12>, grid_dn, dim3(256), smem_dn, stream, d->flags,
                             static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                             static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                             d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
    }

    // Expert-grouped path for M >= 2 (up to M=256):
    //   M=2..16:  TILE_CAP=8 (32 acc regs, 2-nb fused 32 KiB -> 3 CTAs/SM, 1-pass epilogue, single __threadfence!)
    //   M=17..256: TILE_CAP=16 (single __threadfence per CTA -> up to 16x fewer fences, 0-ULP vs M=1!)
    if (d->m >= 2 && total_slots <= 2048 && (d->k2 == 8 || d->k2 == 12)) {
        const bool det_red = (d->m <= Q4_MOE_DET_MAX_M) && (d->topk <= Q4_MOE_DET_MAX_TOPK) && (d->k <= Q4_MOE_DET_MAX_K);
        if (!det_red && !(d->flags & Q4_FLAG_ACCUM_OUT)) {
            const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
            int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->k * elem, stream);
            if (rc != Q4_OK) return rc;
        }
        const bool use_t8 = (d->m <= 8);
        const int  tcap   = use_t8 ? 8 : 16;
        const bool reuse_grp = (d->expert_ids == g_moe_grp_last_eids) &&
                               (d->xd == g_moe_grp_last_xd) &&
                               (stream == g_moe_grp_last_stream) &&
                               (total_slots == g_moe_grp_last_slots) &&
                               (tcap == g_moe_grp_last_tcap);
        g_moe_grp_last_eids = nullptr;
        if (!reuse_grp) {
            int32_t rc = use_t8
                ? launch_kernel(k_moe_group_experts<8>, dim3(1), dim3(256), 0, stream, d->flags,
                                static_cast<const int32_t*>(d->expert_ids), total_slots)
                : launch_kernel(k_moe_group_experts<16>, dim3(1), dim3(256), 0, stream, d->flags,
                                static_cast<const int32_t*>(d->expert_ids), total_slots);
            if (rc != Q4_OK) return rc;
        }

        const int e_cap = (d->num_experts > 0 && d->num_experts <= 256) ? d->num_experts : 256;
        const int t_bound = e_cap + (total_slots / tcap);
        int max_tiles = (total_slots < t_bound) ? total_slots : t_bound;
        if (max_tiles > Q4_MOE_MAX_TILES) max_tiles = Q4_MOE_MAX_TILES;
        if ((nb_cnt & 1) == 0 && d->m >= 4 && d->m <= 256) {
            const dim3 grid2(static_cast<unsigned>(max_tiles * (nb_cnt >> 1)), 1, 1);
            const size_t smem2 = use_t8 ? 16384u : 32768u;
            if (use_t8) {
                if (d->k2 == 8) {
                    if (det_red) {
                        return launch_kernel(k_moe_exl3_down_grouped_2nb<8, true, 8>, grid2, dim3(256), smem2, stream, d->flags,
                                             static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                             static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                             d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
                    }
                    return launch_kernel(k_moe_exl3_down_grouped_2nb<8, false, 8>, grid2, dim3(256), smem2, stream, d->flags,
                                         static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                         static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                         d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
                }
                if (det_red) {
                    return launch_kernel(k_moe_exl3_down_grouped_2nb<12, true, 8>, grid2, dim3(256), smem2, stream, d->flags,
                                         static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                         static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                         d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
                }
                return launch_kernel(k_moe_exl3_down_grouped_2nb<12, false, 8>, grid2, dim3(256), smem2, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            if (d->k2 == 8) {
                if (det_red) {
                    return launch_kernel(k_moe_exl3_down_grouped_2nb<8, true, 16>, grid2, dim3(256), smem2, stream, d->flags,
                                         static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                         static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                         d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
                }
                return launch_kernel(k_moe_exl3_down_grouped_2nb<8, false, 16>, grid2, dim3(256), smem2, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            if (det_red) {
                return launch_kernel(k_moe_exl3_down_grouped_2nb<12, true, 16>, grid2, dim3(256), smem2, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            return launch_kernel(k_moe_exl3_down_grouped_2nb<12, false, 16>, grid2, dim3(256), smem2, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_cnt), 1, 1);
        constexpr size_t smem = 16384;
        if (use_t8) {
            if (d->k2 == 8) {
                if (det_red) {
                    return launch_kernel(k_moe_exl3_down_grouped<8, true, 8>, grid, dim3(128), smem, stream, d->flags,
                                         static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                         static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                         d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
                }
                return launch_kernel(k_moe_exl3_down_grouped<8, false, 8>, grid, dim3(128), smem, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            if (det_red) {
                return launch_kernel(k_moe_exl3_down_grouped<12, true, 8>, grid, dim3(128), smem, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            return launch_kernel(k_moe_exl3_down_grouped<12, false, 8>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        if (d->k2 == 8) {
            if (det_red) {
                return launch_kernel(k_moe_exl3_down_grouped<8, true, 16>, grid, dim3(128), smem, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            return launch_kernel(k_moe_exl3_down_grouped<8, false, 16>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        if (det_red) {
            return launch_kernel(k_moe_exl3_down_grouped<12, true, 16>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        return launch_kernel(k_moe_exl3_down_grouped<12, false, 16>, grid, dim3(128), smem, stream, d->flags,
                             static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                             static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                             d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
    }
    // Saturate GB10 48 SMs (128-256 CTAs across M=1..8) using zero-memset scratch reduction!
    const bool has_sc_cap = d->scratch && d->counters && (d->topk * (d->inter >> 7) >= nb_cnt);
    int exp_splits = 1;
    if (d->m == 1) exp_splits = d->topk;
    else if (d->m <= 4 && has_sc_cap && (3 * d->topk * 2 * d->inter >= 4 * d->k)) exp_splits = (d->topk >= 4) ? 4 : d->topk;
    else if (d->m <= 8 && has_sc_cap && (3 * d->topk * 2 * d->inter >= 2 * d->k)) exp_splits = (d->topk >= 2) ? 2 : 1;
    else if (d->m * nb_cnt < 48) exp_splits = (d->topk / 2 > 1) ? (d->topk / 2) : 1;
    // Prefer zero-memset, zero-atomic FP32 scratch reduction when caller provided scratch & counters
    const bool use_scratch_red = (exp_splits > 1) && has_sc_cap &&
                                 (3 * d->topk * 2 * d->inter >= exp_splits * d->k);
    const dim3 grid(static_cast<unsigned>(d->m * nb_cnt * exp_splits), 1, 1);
    const dim3 block(128, 1, 1);

    if (exp_splits > 1 && !use_scratch_red && !(d->flags & Q4_FLAG_ACCUM_OUT)) {
        const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
        int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->k * elem, stream);
        if (rc != Q4_OK) return rc;
    }

    auto dispatch = [&](auto fn, size_t smem) {
        return launch_kernel(fn, grid, block, smem, stream, d->flags,
                             static_cast<const half*>(d->xd), static_cast<const int32_t*>(d->expert_ids),
                             static_cast<const float*>(d->expert_wts), static_cast<const uint32_t*>(d->down_trellis),
                             static_cast<const half*>(d->down_svh), d->y,
                             static_cast<float*>(d->scratch), static_cast<int*>(d->counters),
                             d->m, d->k, d->inter, d->topk, exp_splits, d->y_dtype, d->flags);
    };

    if (d->k2 == 8) {
        constexpr size_t smem = 4 * 256 * sizeof(uint32_t);  // 4,096 B
        if (use_scratch_red) return dispatch(k_moe_exl3_down<8, false, true>, smem);
        if (exp_splits > 1)  return dispatch(k_moe_exl3_down<8, true, false>, smem);
        return dispatch(k_moe_exl3_down<8, false, false>, smem);
    } else if (d->k2 == 12) {
        constexpr size_t smem = 4 * 384 * sizeof(uint32_t);  // 6,144 B
        if (use_scratch_red) return dispatch(k_moe_exl3_down<12, false, true>, smem);
        if (exp_splits > 1)  return dispatch(k_moe_exl3_down<12, true, false>, smem);
        return dispatch(k_moe_exl3_down<12, false, false>, smem);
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
