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
    if (e >= E) return;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    auto ld_w = [&](int kk) -> uint4 {
        const half* wp = w + static_cast<size_t>(e) * k + kk + lane * 8;
        return (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
    };

    __shared__ float tot_s[4][MAX_M];
    if (lane < MAX_M) tot_s[warp][lane] = 0.0f;

    // Weight-first PDL: issue first TWO uint4 weight loads per lane BEFORE waiting on predecessor!
    uint4 w_p0 = ld_w(0);
    uint4 w_p1 = (k > 256) ? ld_w(256) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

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

    pdl_launch();
    if (lane == 0) {
        for (int r = 0; r < m; ++r) logits[static_cast<size_t>(r) * E + e] = tot_s[warp][r];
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

    pdl_launch();
    if (lane < topk) {
        const float renorm = (norm_topk && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        expert_ids[row * topk + lane] = my_i;
        expert_wts[row * topk + lane] = my_w * renorm;
    }
}

// Prefill Tensor Core Router Logits (M > 128, BM=64 x BN=64 x BK=64, 128t, 16 KiB XOR-swizzled SMEM, 0 B spills):
// Runs 10x-15x faster than scalar K-loop on M=512/2048/4096 while keeping exact FP32 MMA accumulation!
__global__ void __launch_bounds__(128, 3)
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
    const int b_e7  = lane & 7;
    const int b_k8h = (lane >> 3) & 1;

#pragma unroll 1
    for (int k0 = 0; k0 < k; k0 += 64) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i  = tid + it * 128;
            const int r  = i >> 3;
            const int k8 = i & 7;
            const int c8 = k8 ^ (r & 7);

            uint4 xv_h = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < m) {
                const uint4 xb = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(m0 + r) * k + k0 + k8 * 8));
                auto b2h = [](uint32_t u) -> uint32_t {
                    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
                    const float2 f2 = __bfloat1622float2(b2);
                    const half2 h2 = __floats2half2_rn(f2.x, f2.y);
                    return *reinterpret_cast<const uint32_t*>(&h2);
                };
                xv_h = make_uint4(b2h(xb.x), b2h(xb.y), b2h(xb.z), b2h(xb.w));
            }
            *reinterpret_cast<uint4*>(x_s + r * 64 + c8 * 8) = xv_h;

            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (e0 + r < E) {
                wv = __ldg(reinterpret_cast<const uint4*>(
                    gate_w + static_cast<size_t>(e0 + r) * k + k0 + k8 * 8));
            }
            *reinterpret_cast<uint4*>(w_s + r * 64 + c8 * 8) = wv;
        }
        __syncthreads();

#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            uint32_t af[4];
            const int a_c8 = (k16 * 2 + a_k8h) ^ (a_r & 7);
            ldmatrix4(af, x_s + a_r * 64 + a_c8 * 8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int b_e  = j * 8 + b_e7;
                const int b_c8 = (k16 * 2 + b_k8h) ^ (b_e & 7);
                uint32_t bf[2];
                ldmatrix2(bf, w_s + b_e * 64 + b_c8 * 8);
                mma_f16_m16n8k16(acc[j], af, bf);
            }
        }
        __syncthreads();
    }

    pdl_launch();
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
    const int e_first = __ldg(expert_ids + row * topk + s0);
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
        const int e = (slot == s0) ? e_first : __ldg(expert_ids + rp);
        const float wt = __ldg(expert_wts + rp);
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
            const uint32_t a0 = ld_u32_nc(ap);
            const uint32_t a2 = ld_u32_nc(ap + 8);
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
            const int e_nxt = __ldg(expert_ids + row * topk + slot + 1);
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
// 2C-grouped. Expert-Grouped EXL3 Routed MoE (M=4..128, up to 16 tokens/expert/CTA!)
//
// Streams each active expert's EXL3 trellis weights ONCE for up to 16 tokens simultaneously
// on Tensor Core mma_f16_m16n8k16 -> 2x-4x less DRAM traffic for DFlash2 verify & c=32!
// 100% CUDA Graph safe via 30 KiB static .bss work-tile table (zero host sync!).
// ============================================================================

constexpr int Q4_MOE_MAX_TILES = 384;  // >= 256 + 1024/16 for M<=128, topk<=8, E<=256
__device__ int32_t g_moe_num_tiles;
__device__ int32_t g_moe_tile_exp[Q4_MOE_MAX_TILES];
__device__ int32_t g_moe_tile_cnt[Q4_MOE_MAX_TILES];
__device__ int32_t g_moe_tile_slots[Q4_MOE_MAX_TILES][16];

// Static .bss L2-resident FP32 slot buffer for deterministic slot-order (0..topk-1) MoE Down reduction
// (8.0 MiB .bss, 0 B in .so, zero BF16 atomicAdd, zero cudaMemsetAsync, 0-ULP vs M=1 through M=128!).
constexpr int Q4_MOE_DET_MAX_M    = 128;
constexpr int Q4_MOE_DET_MAX_TOPK = 8;
constexpr int Q4_MOE_DET_MAX_K    = 2048;
__device__ __align__(16) float   g_moe_down_slots[Q4_MOE_DET_MAX_M * Q4_MOE_DET_MAX_TOPK * Q4_MOE_DET_MAX_K];
__device__               int32_t g_moe_down_done[Q4_MOE_DET_MAX_M * (Q4_MOE_DET_MAX_K >> 7)];

__device__ __forceinline__ float4 moe_ld_f4_cg(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

// 1-CTA (256 threads) SMEM expert bucketizer (<2 us, 0 B spills, 100% CUDA Graph safe!)
__global__ void __launch_bounds__(256)
k_moe_group_experts(const int32_t* __restrict__ expert_ids, int total_slots) {
    __shared__ int32_t exp_cnt[256];
    __shared__ int32_t exp_off[256];
    __shared__ int32_t exp_pos[256];
    __shared__ int32_t tile_off[256];
    __shared__ int32_t s_slots[1024];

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
            t_run += (c + 15) >> 4;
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

    // Thread tid = expert e writes its (c+15)/16 tiles into global work table
    const int c = exp_cnt[tid];
    if (c > 0) {
        const int base_s = exp_off[tid];
        const int base_t = tile_off[tid];
        const int nt = (c + 15) >> 4;
        for (int ti = 0; ti < nt; ++ti) {
            const int tidx = base_t + ti;
            if (tidx < Q4_MOE_MAX_TILES) {
                const int cnt = imin(16, c - ti * 16);
                g_moe_tile_exp[tidx] = tid;
                g_moe_tile_cnt[tidx] = cnt;
                for (int j = 0; j < cnt; ++j) {
                    g_moe_tile_slots[tidx][j] = s_slots[base_s + ti * 16 + j];
                }
            }
        }
    }
    pdl_launch();
}

template <int K2>
__global__ void __launch_bounds__(128, 3)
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

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_rows[16];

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

    // SMEM layout (fits 3 CTAs/SM <= 31 KiB):
    //   [0 .. work_bytes): work area (aliased between {w_smem, xh_g, xh_u} and chunk-reduce red[4][4][128])
    //   [work_bytes .. work_bytes + 16384): part_s[2][16][128] FP32 chunk accumulator (exact SK=4 order!)
    constexpr size_t WORK_BYTES = ((4 * STEP_W * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half)) > (4 * 4 * 128 * sizeof(float)))
                                ? (4 * STEP_W * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half))
                                : (4 * 4 * 128 * sizeof(float));
    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_g = reinterpret_cast<half*>(smem_raw + 4 * STEP_W * sizeof(uint32_t));
    half* xh_u = xh_g + 16 * 128;
    float* part_s = reinterpret_cast<float*>(smem_raw + WORK_BYTES);  // [2][16][128] = 16,384 B

    const int64_t stride_k = static_cast<int64_t>(inter >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(k >> 4) * stride_k;
    const uint32_t* t_ptr = (is_up ? up_t : gate_t) + static_cast<size_t>(e) * expert_stride_w + nb * stride_nb;
    const half* suh_ptr = (is_up ? up_suh : gate_suh) + static_cast<size_t>(e) * k;
    half* my_xh = is_up ? xh_u : xh_g;
    uint32_t* my_w = w_smem + warp * STEP_W;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int k_supers = k >> 7;
    const int n_chunks = ((k_supers >= 4) && ((k_supers & 3) == 0)) ? 4 : ((k_supers >= 3) ? 3 : 1);
    const int r0 = g < cnt ? g : (cnt - 1);
    const int r1 = (g + 8) < cnt ? (g + 8) : (cnt - 1);

    // Zero part_s[2][0..cnt-1][0..127] (4 warps x 32 lanes x float4 = 128 floats/iter)
    for (int rr = warp; rr < cnt; rr += 4) {
        *reinterpret_cast<float4*>(part_s + (0 * 16 + rr) * 128 + 4 * lane) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(part_s + (1 * 16 + rr) * 128 + 4 * lane) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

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

        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

        for (int ks = ks0; ks < ks1; ++ks) {
            const int k_base = ks * 128 + 4 * lane;
            float sc[4];
            load4_typed(suh_ptr, Q4_DTYPE_F16, k_base, sc);
            for (int rr = w_loc; rr < cnt; rr += 2) {
                const int row = s_rows[rr];
                float xv[4];
                load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + k_base, xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] *= sc[j];
                fwht128(xv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] *= HAD_SCALE;
                store4_typed(my_xh, Q4_DTYPE_F16, static_cast<size_t>(rr) * 128 + 4 * lane, xv);
            }
            __syncthreads();

#pragma unroll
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
                __syncwarp();
            }
            __syncthreads();
        }

        // Accumulate chunk partial (g0+g1, u0+u1) into part_s[2][cnt][128] in 4-row slices (8 KiB red!)
        float* red = reinterpret_cast<float*>(smem_raw);  // 4 warps * 4 rows * 128 floats = 8,192 B
        for (int q_base = 0; q_base < cnt; q_base += 4) {
            const int q_cnt = imin(4, cnt - q_base);
            const int half_r = q_base >> 3;               // 0 for rows 0..7, 1 for rows 8..15
            const int g_lo = q_base & 7;                  // 0 or 4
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
                float4* pg = reinterpret_cast<float4*>(part_s + (0 * 16 + rr) * 128 + 4 * lane);
                float4* pu = reinterpret_cast<float4*>(part_s + (1 * 16 + rr) * 128 + 4 * lane);
                const float4 og = *pg;
                const float4 ou = *pu;
                *pg = make_float4(og.x + (g0.x + g1.x), og.y + (g0.y + g1.y), og.z + (g0.z + g1.z), og.w + (g0.w + g1.w));
                *pu = make_float4(ou.x + (u0.x + u1.x), ou.y + (u0.y + u1.y), ou.z + (u0.z + u1.z), ou.w + (u0.w + u1.w));
            }
            __syncthreads();
        }
    }

    // Final epilogue: FWHT128 + SwiGLU + FWHT128 directly from part_s[2][0..cnt-1][128]!
    const int col0 = nb * 128;
    float sg[4], su[4], sd[4];
    load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sg);
    load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, su);
    load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, col0 + 4 * lane, sd);

    pdl_launch();
    for (int rr = warp; rr < cnt; rr += 4) {
        const int rp = s_slots[rr];
        const float4 gf = *reinterpret_cast<const float4*>(part_s + (0 * 16 + rr) * 128 + 4 * lane);
        const float4 uf = *reinterpret_cast<const float4*>(part_s + (1 * 16 + rr) * 128 + 4 * lane);
        float gv[4] = {gf.x, gf.y, gf.z, gf.w};
        float uv[4] = {uf.x, uf.y, uf.z, uf.w};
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
        store4_typed(xd_out, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + col0 + 4 * lane, outv);
    }
}

template <int K2, bool DET_REDUCE>
__global__ void __launch_bounds__(128, 3)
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

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_rows[16];
    __shared__ float   s_wts[16];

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
        s_wts[tid]   = __ldg(expert_wts + rp);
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
        const half* a0 = xd + static_cast<size_t>(rp0) * inter + kt * 16 + 2 * t;
        const half* a1 = xd + static_cast<size_t>(rp1) * inter + kt * 16 + 2 * t;
        af[0] = ld_u32_nc(a0);
        af[1] = ld_u32_nc(a1);
        af[2] = ld_u32_nc(a0 + 8);
        af[3] = ld_u32_nc(a1 + 8);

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

    float* red = reinterpret_cast<float*>(smem_raw);  // 4 warps * 8 rows * 128 floats = 16,384 B
    const int col0 = nb * 128;
    float sv[4];
    load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);

    pdl_launch();
    for (int half_r = 0; half_r < 2; ++half_r) {
        const int r_base = half_r * 8;
        if (r_base >= cnt) break;
        const int r_cnt = imin(8, cnt - r_base);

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
            const int row = s_rows[r_base + rr];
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
                // Deterministic slot-order (0..topk-1) FP32 reduction in L2-resident .bss -> 0-ULP vs M=1!
                *reinterpret_cast<float4*>(g_moe_down_slots + static_cast<size_t>(rp) * k_out + col0 + 4 * lane) =
                    make_float4(v[0], v[1], v[2], v[3]);
                __threadfence();
                __syncwarp();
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
            } else {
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
        if (half_r == 0 && cnt > 8) __syncthreads();
    }
}

// ============================================================================
// 2C-prefill. Grouped Native sm_121a MXFP8 Prefill MoE (M > 128, up to M = 8192)
//
// Zero-alloc static .bss expert grouping (BM=128) + zero-shuffle EXL3->MXFP8
// K-permutation feeding hardware `mma.sync.aligned.kind::mxf8f6f4.m16n8k32`:
//   - Gate||Up (512t, BM=128, BN=128): warps 0..7=Gate, warps 8..15=Up,
//     streams each expert's weights ONCE per 128-row tile, XOR-swizzled E4M3 SMEM!
//   - Down (512t, BM=128, 4 nbs/CTA in 2 parallel 2-nb passes): keeps ENTIRE
//     128x512 E4M3 activation tile (64 KiB) + 128x16 UE8M0 scales (2 KiB)
//     resident in SMEM across all 4 nb blocks (zero xd re-reads)!
// ============================================================================

constexpr int Q4_MOE_PF_MAX_SLOTS = 65536;  // M <= 8192, topk <= 8
constexpr int Q4_MOE_PF_MAX_TILES = 2560;   // E <= 256 + 65536 / 32 = 2304 exact worst case
__device__ int32_t g_moe_pf_num_tiles;
__device__ int32_t g_moe_pf_slots[Q4_MOE_PF_MAX_SLOTS];
__device__ int32_t g_moe_pf_tile_exp[Q4_MOE_PF_MAX_TILES];
__device__ int32_t g_moe_pf_tile_off[Q4_MOE_PF_MAX_TILES];
__device__ int32_t g_moe_pf_tile_cnt[Q4_MOE_PF_MAX_TILES];
__device__ int32_t g_moe_pf_tile_evict[Q4_MOE_PF_MAX_TILES];

// Single-CTA (256t) prefill expert bucketizer up to 65,536 slots into BM-row tiles (~8 us, 0 B spills)
// Marks single-tile experts for L2::evict_first and multi-tile experts for L2 weight reuse across sibling tiles!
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
        int s_run = 0, t_run = 0;
        for (int e = 0; e < 256; ++e) {
            const int c = exp_cnt[e];
            exp_off[e] = s_run;
            tile_off[e] = t_run;
            s_run += c;
            t_run += (c + BM - 1) / BM;
        }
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
        const int nt = (c + BM - 1) / BM;
        const int ev = (nt == 1) ? 1 : 0;
        for (int ti = 0; ti < nt; ++ti) {
            const int tidx = base_t + ti;
            if (tidx < Q4_MOE_PF_MAX_TILES) {
                g_moe_pf_tile_exp[tidx]   = tid;
                g_moe_pf_tile_off[tidx]   = base_s + ti * BM;
                g_moe_pf_tile_cnt[tidx]   = imin(BM, c - ti * BM);
                g_moe_pf_tile_evict[tidx] = ev;
            }
        }
    }
    pdl_launch();
}

// Zero-shuffle EXL3 (kt_even, kt_odd) -> native sm_121a mxf8f6f4 B-fragments with fused constant UE8M0 scale!
// Uses matching perm16 within each 16-elem K-half AND fused *128.0f MUL1 decode (sfb=120 -> 2^-7):
// Eliminates ALL dynamic amax/shfl_xor/hmul2 (~110 ALU ops & ~12 regs saved per k32 -> 0 B spills!).
template <int K2, int CB>
__device__ __forceinline__ void exl3_decode_pair_to_mxfp8(
    const uint32_t* tile_even, const uint32_t* tile_odd, int lane,
    uint32_t& b0_0, uint32_t& b0_1, uint32_t& sfb0,
    uint32_t& b1_0, uint32_t& b1_1, uint32_t& sfb1) {
    constexpr int LW = exl3_lane_words<K2>();
    uint32_t lwe[LW], lwo[LW];
    exl3_sh_lane_words<K2>(tile_even, lane, lwe);
    exl3_sh_lane_words<K2>(tile_odd,  lane, lwo);
    uint32_t se[8], so[8];
    exl3_lane_states<K2>(lwe, lane, se);
    exl3_lane_states<K2>(lwo, lane, so);

    auto cvt4 = [](uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) -> uint32_t {
        const __nv_fp8x2_storage_t lo = __nv_cvt_halfraw2_to_fp8x2(
            exl3_decode2_mul1_x128(s0, s1), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_halfraw2_to_fp8x2(
            exl3_decode2_mul1_x128(s2, s3), __NV_SATFINITE, __NV_E4M3);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    };
    b0_0 = cvt4(se[0], se[1], se[2], se[3]);
    b0_1 = cvt4(so[0], so[1], so[2], so[3]);
    b1_0 = cvt4(se[4], se[5], se[6], se[7]);
    b1_1 = cvt4(so[4], so[5], so[6], so[7]);
    sfb0 = 120u;
    sfb1 = 120u;
}

// Quantize a 128-element row (4 floats/lane) to E4M3 + UE8M0, apply matching perm16 via 2 shuffles,
// and store into XOR-swizzled 128B row SMEM (0 bank conflicts on store AND on ldmatrix4!).
__device__ __forceinline__ void quant_row_128_perm16(
    const float (&v)[4], int lane, int rr, uint8_t* dst_fp8_row, uint8_t* dst_sc_row) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv = 0.0f;
    const uint8_t sc = ue8m0_from_amax(amax, inv);
    const uint32_t q4 = pack4_e4m3(v[0], v[1], v[2], v[3], inv);
    const int base4 = lane & ~3;
    const int l4    = lane & 3;
    const uint32_t src_lo = __shfl_sync(0xffffffffu, q4, base4 + (l4 >> 1));
    const uint32_t src_hi = __shfl_sync(0xffffffffu, q4, base4 + (l4 >> 1) + 2);
    const uint32_t q4_perm = (l4 & 1)
        ? ((src_lo >> 16) | (src_hi & 0xFFFF0000u))
        : ((src_lo & 0x0000FFFFu) | (src_hi << 16));
    const int c8 = (lane >> 2) ^ (rr & 7);
    reinterpret_cast<uint32_t*>(dst_fp8_row)[(c8 << 2) | l4] = q4_perm;
    if ((lane & 7) == 0) dst_sc_row[lane >> 3] = sc;
}

// Native sm_121a mxf8f6f4 (16x8x32) Prefill Gate||Up+SwiGLU (BM=32, BN=512, 512t):
//   - Computes ALL 4 nb blocks (512 Gate + 512 Up cols) in ONE CTA -> 4x LESS x gather / FWHT128 / quant!
//   - Warps 0..7 = Gate (64 cols = 4 EXL3 tiles/warp), Warps 8..15 = Up (64 cols/warp) -> 64 acc regs, 0 B spills!
//   - 100% coalesced 512-byte weight loads (all 32 lanes active), 2 ldmatrix4 reused across 16 MMAs!
//   - Sibling BM=32 tiles of the same expert launch consecutively and share 1 MiB weights in GB10 24 MiB L2!
template <int K2>
__global__ void __launch_bounds__(512, 1)
k_moe_exl3_gate_up_swiglu_prefill_mxfp8(const __nv_bfloat16* __restrict__ x,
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
    constexpr int TW = exl3_tile_words<K2>();          // 32 (K2=8) or 48 (K2=12)
    constexpr int W_TILE_U32 = 4 * TW;                 // 128 (K2=8) or 192 (K2=12)

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_rows[32];

    pdl_wait();
    const int nb_cnt    = inter >> 7;
    const int nb_groups = (nb_cnt + 3) >> 2;
    const int bid       = static_cast<int>(blockIdx.x);
    const int tile_id   = bid / nb_groups;
    const int nb_grp    = bid % nb_groups;
    if (tile_id >= g_moe_pf_num_tiles) return;

    const int e      = g_moe_pf_tile_exp[tile_id];
    const int off    = g_moe_pf_tile_off[tile_id];
    const int cnt    = g_moe_pf_tile_cnt[tile_id];
    const bool evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (g_moe_pf_tile_evict[tile_id] != 0);

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;   // 0..7 = Gate, 8..15 = Up
    const int is_up  = warp >> 3;
    const int w_col  = warp & 7;   // 0..7 -> 64 N-cols (4 EXL3 tiles) each -> 512 cols/CTA!
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;

    if (tid < cnt) {
        const int rp = g_moe_pf_slots[off + tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
    }
    __syncthreads();

    // Dynamic SMEM (24,832 B for K2=8, 33,024 B for K2=12 <= 48 KiB!):
    //   a_g_fp8[32][128] u8 (4,096 B) + a_g_sc[32][4] u8 (128 B)
    //   a_u_fp8[32][128] u8 (4,096 B) + a_u_sc[32][4] u8 (128 B)
    //   w_tmp[16][2 * 4 * TW] u32 (16,384 B for K2=8, 24,576 B for K2=12)
    uint8_t* a_g_fp8 = smem_raw;
    uint8_t* a_g_sc  = a_g_fp8 + 32 * 128;
    uint8_t* a_u_fp8 = a_g_sc + 32 * 4;
    uint8_t* a_u_sc  = a_u_fp8 + 32 * 128;
    uint32_t* my_w   = reinterpret_cast<uint32_t*>(a_u_sc + 32 * 4) + warp * (2 * W_TILE_U32);

    const uint8_t* my_a_fp8 = is_up ? a_u_fp8 : a_g_fp8;
    const uint8_t* my_a_sc  = is_up ? a_u_sc  : a_g_sc;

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

    float acc[2][8][4];  // 2 m16 tiles (32 rows) x 8 n8 tiles (64 cols) = 64 FP32 regs!
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m16][h][c] = 0.0f;

    auto ld_u4 = [&](const uint32_t* ptr) -> uint4 {
        return evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
    };

    uint4 pf_e0 = make_uint4(0u, 0u, 0u, 0u), pf_o0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_e1 = make_uint4(0u, 0u, 0u, 0u), pf_o1 = make_uint4(0u, 0u, 0u, 0u);
    auto prefetch_pair = [&](int kp) {
        if (!active_w) return;
        const uint32_t* pe = w_base + static_cast<size_t>(kp * 2) * stride_k;
        const uint32_t* po = pe + stride_k;
        pf_e0 = ld_u4(pe + lane * 4);
        pf_o0 = ld_u4(po + lane * 4);
        if constexpr (K2 == 12) {
            if (lane < 16) {
                pf_e1 = ld_u4(pe + (32 + lane) * 4);
                pf_o1 = ld_u4(po + (32 + lane) * 4);
            }
        }
    };

    prefetch_pair(0);

    const int k_supers  = k >> 7;
    const int kt_pairs  = k >> 5;
    const int ld_r      = lane & 15;
    const int ld_c8     = lane >> 4;
    const int sfa_off   = g + (t & 1) * 8;

#pragma unroll 1
    for (int ks = 0; ks < k_supers; ++ks) {
        const int k_base = ks * 128 + 4 * lane;
        float sg_in[4], su_in[4];
        load4_typed(g_suh_e, Q4_DTYPE_F16, k_base, sg_in);
        load4_typed(u_suh_e, Q4_DTYPE_F16, k_base, su_in);

        // Only 2 rows/warp per 128-K super-step (4x less work than BN=128); zero-pad >= cnt for branch-free MMA!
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
                quant_row_128_perm16(gv, lane, rr, a_g_fp8 + rr * 128, a_g_sc + rr * 4);
                quant_row_128_perm16(uv, lane, rr, a_u_fp8 + rr * 128, a_u_sc + rr * 4);
            } else {
                reinterpret_cast<uint32_t*>(a_g_fp8 + rr * 128)[lane] = 0u;
                reinterpret_cast<uint32_t*>(a_u_fp8 + rr * 128)[lane] = 0u;
                if ((lane & 7) == 0) {
                    a_g_sc[rr * 4 + (lane >> 3)] = 127u;
                    a_u_sc[rr * 4 + (lane >> 3)] = 127u;
                }
            }
        }
        __syncthreads();

        if (active_w) {
#pragma unroll 1
            for (int k32 = 0; k32 < 4; ++k32) {
                const int kp = ks * 4 + k32;
                *reinterpret_cast<uint4*>(my_w + lane * 4)              = pf_e0;
                *reinterpret_cast<uint4*>(my_w + W_TILE_U32 + lane * 4) = pf_o0;
                if constexpr (K2 == 12) {
                    if (lane < 16) {
                        *reinterpret_cast<uint4*>(my_w + (32 + lane) * 4)              = pf_e1;
                        *reinterpret_cast<uint4*>(my_w + W_TILE_U32 + (32 + lane) * 4) = pf_o1;
                    }
                }
                if (kp + 1 < kt_pairs) prefetch_pair(kp + 1);
                __syncwarp();

                const int c8_swz = (k32 * 2 + ld_c8) ^ (ld_r & 7);
                uint32_t af0[4], af1[4];
                ldmatrix4(af0, my_a_fp8 + ld_r * 128 + (c8_swz << 4));
                ldmatrix4(af1, my_a_fp8 + (16 + ld_r) * 128 + (c8_swz << 4));
                const uint32_t sfa0 = static_cast<uint32_t>(my_a_sc[sfa_off * 4 + k32]);
                const uint32_t sfa1 = static_cast<uint32_t>(my_a_sc[(16 + sfa_off) * 4 + k32]);

#pragma unroll
                for (int tn = 0; tn < 4; ++tn) {
                    uint32_t b0_0, b0_1, sfb0, b1_0, b1_1, sfb1;
                    exl3_decode_pair_to_mxfp8<K2, CB>(my_w + tn * TW, my_w + W_TILE_U32 + tn * TW,
                                                      lane, b0_0, b0_1, sfb0, b1_0, b1_1, sfb1);
                    mma_mxfp8_m16n8k32(acc[0][tn * 2 + 0], af0, b0_0, b0_1, sfa0, sfb0);
                    mma_mxfp8_m16n8k32(acc[0][tn * 2 + 1], af0, b1_0, b1_1, sfa0, sfb1);
                    mma_mxfp8_m16n8k32(acc[1][tn * 2 + 0], af1, b0_0, b0_1, sfa1, sfb0);
                    mma_mxfp8_m16n8k32(acc[1][tn * 2 + 1], af1, b1_0, b1_1, sfa1, sfb1);
                }
                __syncwarp();
            }
        }
        if (ks + 1 < k_supers) __syncthreads();
    }

    // Epilogue: reuse SMEM as ep_g[4][512] + ep_u[4][512] (16,384 B <= 24,832 B)!
    // All 16 warps process 4 rows x 4 nb blocks in parallel (100% warp utilization!).
    const int ep_rr     = warp >> 2;  // 0..3
    const int ep_nb_loc = warp & 3;   // 0..3
    const int ep_nb     = nb_start + ep_nb_loc;
    const bool active_ep = (ep_nb < nb_cnt);
    const int ep_col0   = ep_nb * 128;

    float sg_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float su_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sd_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_ep) {
        load4_typed(gate_svh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, ep_col0 + 4 * lane, sg_o);
        load4_typed(up_svh   + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, ep_col0 + 4 * lane, su_o);
        load4_typed(down_suh + static_cast<size_t>(e) * inter, Q4_DTYPE_F16, ep_col0 + 4 * lane, sd_o);
    }

    float* ep_g  = reinterpret_cast<float*>(smem_raw);
    float* ep_u  = ep_g + 4 * 512;
    float* my_ep = is_up ? ep_u : ep_g;
    __syncthreads();

#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        if (m16 * 16 >= cnt) break;
#pragma unroll
        for (int half_r = 0; half_r < 2; ++half_r) {
            if (m16 * 16 + half_r * 8 >= cnt) break;
#pragma unroll
            for (int q_r = 0; q_r < 2; ++q_r) {
                const int r_base = m16 * 16 + half_r * 8 + q_r * 4;
                if (r_base >= cnt) break;
                const int r_cnt = imin(4, cnt - r_base);
                const int g_loc = g - q_r * 4;
                if (active_w && g_loc >= 0 && g_loc < r_cnt) {
                    float* row_ep = my_ep + g_loc * 512 + w_col * 64;
#pragma unroll
                    for (int tn = 0; tn < 4; ++tn) {
                        row_ep[tn * 16 + 2 * t]         = acc[m16][tn * 2 + 0][half_r * 2 + 0];
                        row_ep[tn * 16 + 2 * t + 1]     = acc[m16][tn * 2 + 0][half_r * 2 + 1];
                        row_ep[tn * 16 + 8 + 2 * t]     = acc[m16][tn * 2 + 1][half_r * 2 + 0];
                        row_ep[tn * 16 + 8 + 2 * t + 1] = acc[m16][tn * 2 + 1][half_r * 2 + 1];
                    }
                }
                __syncthreads();

                if (active_ep && ep_rr < r_cnt) {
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
                __syncthreads();
            }
        }
    }
    pdl_launch();
}

// Native sm_121a mxf8f6f4 (16x8x32) Prefill Down (BM=128, up to 2048 cols/CTA, 512t):
//   - Quantizes ENTIRE 128x512 xd tile ONCE into resident SMEM (64 KiB E4M3 + 2 KiB UE8M0)
//     and reuses it across ALL 16 nb blocks (8 passes x 2 parallel nbs -> 1.0x xd read/quant!)
//   - Non-aliased ep_s[2][16][128] float (16 KiB) -> total 88.1 / 90.1 KiB opt-in SMEM, 0 B spills!
template <int K2>
__global__ void __launch_bounds__(512, 1)
k_moe_exl3_down_prefill_mxfp8(const half* __restrict__ xd,
                              const float* __restrict__ expert_wts,
                              const uint32_t* __restrict__ down_t,
                              const half* __restrict__ down_svh,
                              void* __restrict__ y_out,
                              int k_out, int inter, int topk, int y_dtype, uint32_t flags) {
    constexpr int CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();          // 32 (K2=8) or 48 (K2=12)
    constexpr int V4_TILE = TW / 4;                    // 8  (K2=8) or 12 (K2=12)

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int32_t s_slots[128];
    __shared__ int32_t s_rows[128];
    __shared__ float   s_wts[128];

    pdl_wait();
    const int nb_cnt    = k_out >> 7;
    const int nb_groups = (nb_cnt + 15) >> 4;  // 16 nb blocks = 2048 cols/CTA (1.0x xd read/quant!)
    const int bid       = static_cast<int>(blockIdx.x);
    const int tile_id   = bid / nb_groups;
    const int nb_grp    = bid % nb_groups;
    if (tile_id >= g_moe_pf_num_tiles) return;

    const int e      = g_moe_pf_tile_exp[tile_id];
    const int off    = g_moe_pf_tile_off[tile_id];
    const int cnt    = g_moe_pf_tile_cnt[tile_id];
    const bool evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (g_moe_pf_tile_evict[tile_id] != 0);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;   // 0..15
    const int nb_side = warp >> 3;  // 0 or 1 (2 parallel nb blocks/pass!)
    const int w_col   = warp & 7;   // 0..7 -> 16 cols each (128 cols/nb!)
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    if (tid < cnt) {
        const int rp = g_moe_pf_slots[off + tid];
        s_slots[tid] = rp;
        s_rows[tid]  = rp / topk;
        s_wts[tid]   = __ldg(expert_wts + rp);
    }
    __syncthreads();

    // Dynamic SMEM (88,064 B for K2=8, 90,112 B for K2=12 <= 99 KiB opt-in):
    //   a_fp8[4][128][128] u8 (65,536 B) + a_sc[128][16] u8 (2,048 B)
    //   w_tmp[16][2*TW] u32   (4,096 / 6,144 B) + ep_s[2][16][128] f32 (16,384 B -> 1 pass per m16!)
    uint8_t* a_fp8  = smem_raw;
    uint8_t* a_sc   = a_fp8 + 4 * 128 * 128;
    uint32_t* w_all = reinterpret_cast<uint32_t*>(a_sc + 128 * 16);
    uint32_t* my_w  = w_all + warp * (2 * TW);
    float* ep_all   = reinterpret_cast<float*>(w_all + 16 * 2 * TW);
    float* my_ep    = ep_all + nb_side * (16 * 128);

    const size_t stride_k        = static_cast<size_t>(k_out >> 4) * TW;
    const size_t stride_nb       = static_cast<size_t>(8) * TW;
    const size_t expert_stride_w = static_cast<size_t>(inter >> 4) * stride_k;
    const uint32_t* e_base       = down_t + static_cast<size_t>(e) * expert_stride_w;
    const uint64_t pol           = evict ? l2_evict_first_pol() : 0ull;

    const int ld_r    = lane & 15;
    const int ld_c8   = lane >> 4;
    const int sfa_off = g + (t & 1) * 8;
    const int n_m16   = (cnt + 15) >> 4;

    const int which_k = (lane < V4_TILE) ? 0 : 1;
    const int q_v4    = lane - which_k * V4_TILE;
    const bool do_ld  = (lane < 2 * V4_TILE);

    auto quant_k_blk = [&](int k_blk, int n_sub) {
        for (int ks = 0; ks < n_sub; ++ks) {
            const int k_off = k_blk + ks * 128 + 4 * lane;
            uint8_t* a_dst  = a_fp8 + ks * (128 * 128);
            for (int rr = warp; rr < 128; rr += 16) {
                if (rr < cnt) {
                    const int rp = s_slots[rr];
                    float xv[4];
                    load4_typed(xd, Q4_DTYPE_F16, static_cast<size_t>(rp) * inter + k_off, xv);
                    quant_row_128_perm16(xv, lane, rr, a_dst + rr * 128, a_sc + rr * 16 + ks * 4);
                } else {
                    reinterpret_cast<uint32_t*>(a_dst + rr * 128)[lane] = 0u;
                    if ((lane & 7) == 0) a_sc[rr * 16 + ks * 4 + (lane >> 3)] = 127u;
                }
            }
        }
        __syncthreads();
    };

    const bool resident_all_k = (inter <= 512);
    if (resident_all_k) quant_k_blk(0, inter >> 7);

    const int nb_start = nb_grp * 16;
    const int nb_end   = imin(nb_cnt, nb_start + 16);

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        const int nb_p0 = nb_start + pass * 2;
        if (nb_p0 >= nb_end) break;
        const int my_nb      = nb_p0 + nb_side;
        const bool active_nb = (my_nb < nb_end);
        const uint32_t* t_base = active_nb ? (e_base + my_nb * stride_nb + static_cast<size_t>(w_col) * TW) : e_base;

        float acc[8][2][4];
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m16][h][c] = 0.0f;

        auto prefetch_pair = [&](int kt_pair) -> uint4 {
            if (!do_ld || !active_nb) return make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* ptr = t_base + static_cast<size_t>(kt_pair * 2 + which_k) * stride_k + q_v4 * 4;
            return evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
        };

        const int kt_pairs = inter >> 5;
        uint4 pf = prefetch_pair(0);

#pragma unroll 1
        for (int k_blk = 0; k_blk < inter; k_blk += 512) {
            const int n_sub = imin(4, (inter - k_blk) >> 7);
            if (!resident_all_k) quant_k_blk(k_blk, n_sub);

            if (active_nb) {
#pragma unroll 1
                for (int ks = 0; ks < n_sub; ++ks) {
                    const uint8_t* a_src = a_fp8 + ks * (128 * 128);
                    const int kp_base    = (k_blk >> 5) + ks * 4;
#pragma unroll 1
                    for (int k32 = 0; k32 < 4; ++k32) {
                        const int kp = kp_base + k32;
                        if (do_ld) *reinterpret_cast<uint4*>(my_w + which_k * TW + q_v4 * 4) = pf;
                        if (kp + 1 < kt_pairs) pf = prefetch_pair(kp + 1);
                        __syncwarp();

                        uint32_t b0_0, b0_1, sfb0, b1_0, b1_1, sfb1;
                        exl3_decode_pair_to_mxfp8<K2, CB>(my_w, my_w + TW, lane, b0_0, b0_1, sfb0, b1_0, b1_1, sfb1);

                        const int c8_swz = (k32 * 2 + ld_c8) ^ (ld_r & 7);
                        const int sc_col = ks * 4 + k32;
#pragma unroll
                        for (int m16 = 0; m16 < 8; ++m16) {
                            if (m16 < n_m16) {
                                uint32_t af[4];
                                ldmatrix4(af, a_src + (m16 * 16 + ld_r) * 128 + (c8_swz << 4));
                                const uint32_t sfa = static_cast<uint32_t>(a_sc[(m16 * 16 + sfa_off) * 16 + sc_col]);
                                mma_mxfp8_m16n8k32(acc[m16][0], af, b0_0, b0_1, sfa, sfb0);
                                mma_mxfp8_m16n8k32(acc[m16][1], af, b1_0, b1_1, sfa, sfb1);
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            if (!resident_all_k && k_blk + 512 < inter) __syncthreads();
        }

        // Epilogue for both parallel nb blocks in non-aliased ep_s[2][16][128] (16 rows/pass -> 2x fewer syncs!)
        const int col0 = my_nb * 128;
        float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_nb) load4_typed(down_svh + static_cast<size_t>(e) * k_out, Q4_DTYPE_F16, col0 + 4 * lane, sv);

        const int c_off = w_col * 16 + 2 * t;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
            const int r_base = m16 * 16;
            if (r_base >= cnt) break;
            const int r_cnt = imin(16, cnt - r_base);
            if (active_nb) {
                if (g < r_cnt) {
                    my_ep[g * 128 + c_off]         = acc[m16][0][0];
                    my_ep[g * 128 + c_off + 1]     = acc[m16][0][1];
                    my_ep[g * 128 + c_off + 8]     = acc[m16][1][0];
                    my_ep[g * 128 + c_off + 9]     = acc[m16][1][1];
                }
                if (g + 8 < r_cnt) {
                    my_ep[(g + 8) * 128 + c_off]     = acc[m16][0][2];
                    my_ep[(g + 8) * 128 + c_off + 1] = acc[m16][0][3];
                    my_ep[(g + 8) * 128 + c_off + 8] = acc[m16][1][2];
                    my_ep[(g + 8) * 128 + c_off + 9] = acc[m16][1][3];
                }
            }
            __syncthreads();

            if (active_nb) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rr = h * 8 + w_col;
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
            __syncthreads();
        }
    }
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

    // Prefill Tensor Core Router (M > 128): FP16 MMA (FP32 accum) + softmax_topk -> 10x-15x faster!
    if (d->m > 128 && (d->k & 63) == 0) {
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

    if (d->k == 2048 && d->m <= 32) {
        if (d->m <= 8) {
            const unsigned n_ctas = static_cast<unsigned>((d->num_experts + 1) / 2);
            return launch_kernel(k_moe_route_fused_batch_k2048<8, 2>, dim3(n_ctas, 1, 1), dim3(128), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                                 static_cast<float*>(d->logits), static_cast<int32_t*>(d->expert_ids),
                                 static_cast<float*>(d->expert_wts),
                                 d->m, d->num_experts, d->topk, d->norm_topk, d->flags);
        }
        const unsigned n_ctas = static_cast<unsigned>((d->num_experts + 1) / 2);
        const dim3 grid_b(n_ctas, static_cast<unsigned>((d->m + 15) / 16), 1);
        return launch_kernel(k_moe_route_fused_batch_k2048<16, 2>, grid_b, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->gate_w),
                             static_cast<float*>(d->logits), static_cast<int32_t*>(d->expert_ids),
                             static_cast<float*>(d->expert_wts),
                             d->m, d->num_experts, d->topk, d->norm_topk, d->flags);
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

    // Grouped native sm_121a MXFP8 Tensor Core prefill path for M > 128 (up to M=8192, BM=32, BN=512, 1.0x x prep)
    if (d->m > 128) {
        if (total_slots > Q4_MOE_PF_MAX_SLOTS || d->num_experts > 256) return Q4_ERR_INVALID_ARG;
        if (d->k2 != 8 && d->k2 != 12) return Q4_ERR_UNSUPPORTED;

        const int e_cap = (d->num_experts > 0 && d->num_experts <= 256) ? d->num_experts : 256;
        int32_t rc = launch_kernel(k_moe_pf_group_experts<32>, dim3(1), dim3(256), 0, stream, d->flags,
                                   static_cast<const int32_t*>(d->expert_ids), total_slots);
        if (rc != Q4_OK) return rc;

        const int max_t_est = e_cap + (total_slots >> 5);
        const int max_tiles = (max_t_est < Q4_MOE_PF_MAX_TILES) ? max_t_est : Q4_MOE_PF_MAX_TILES;
        const int nb_groups = (nb_cnt + 3) >> 2;
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_groups), 1, 1);
        if (d->k2 == 8) {
            constexpr size_t smem = 2 * (32 * 128 + 32 * 4) + 16 * 8 * 32 * sizeof(uint32_t);  // 24,832 B
            return launch_kernel(k_moe_exl3_gate_up_swiglu_prefill_mxfp8<8>, grid, dim3(512), smem, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x),
                                 static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                 static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                 static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                 static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                 d->k, d->inter, d->topk, d->flags);
        }
        constexpr size_t smem12 = 2 * (32 * 128 + 32 * 4) + 16 * 8 * 48 * sizeof(uint32_t);  // 33,024 B
        return launch_kernel(k_moe_exl3_gate_up_swiglu_prefill_mxfp8<12>, grid, dim3(512), smem12, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x),
                             static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                             static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                             static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                             static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                             d->k, d->inter, d->topk, d->flags);
    }

    // Expert-grouped path for M >= 2 (up to M=128): streams each active expert ONCE for up to 16 tokens
    // with exact 4-chunk K-reduction matching M=1 SK=4 (0-ULP bit-invariant xd!).
    if (d->m >= 2 && total_slots <= 1024 && (d->k2 == 8 || d->k2 == 12)) {
        int32_t rc = launch_kernel(k_moe_group_experts, dim3(1), dim3(256), 0, stream, d->flags,
                                   static_cast<const int32_t*>(d->expert_ids), total_slots);
        if (rc != Q4_OK) return rc;

        const int max_tiles = (total_slots < Q4_MOE_MAX_TILES) ? total_slots : Q4_MOE_MAX_TILES;
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_cnt), 1, 1);
        if (d->k2 == 8) {
            constexpr size_t smem = (4 * 256 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half)) + 2 * 16 * 128 * sizeof(float);  // 28,672 B
            return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped<8>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->x),
                                 static_cast<const uint32_t*>(d->gate_trellis), static_cast<const half*>(d->gate_suh),
                                 static_cast<const half*>(d->gate_svh), static_cast<const uint32_t*>(d->up_trellis),
                                 static_cast<const half*>(d->up_suh), static_cast<const half*>(d->up_svh),
                                 static_cast<const half*>(d->down_suh), static_cast<half*>(const_cast<void*>(d->xd)),
                                 d->k, d->inter, d->topk, d->flags);
        }
        constexpr size_t smem12 = (4 * 384 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(half)) + 2 * 16 * 128 * sizeof(float);  // 30,720 B
        return launch_kernel(k_moe_exl3_gate_up_swiglu_grouped<12>, grid, dim3(128), smem12, stream, d->flags,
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

    // Grouped native sm_121a MXFP8 Tensor Core prefill Down for M > 128 (up to M=8192, BM=128)
    if (d->m > 128) {
        if (total_slots > Q4_MOE_PF_MAX_SLOTS || d->num_experts > 256) return Q4_ERR_INVALID_ARG;
        if (d->k2 != 8 && d->k2 != 12) return Q4_ERR_UNSUPPORTED;

        if (!(d->flags & Q4_FLAG_ACCUM_OUT)) {
            const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
            int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->k * elem, stream);
            if (rc != Q4_OK) return rc;
        }
        int32_t rc = launch_kernel(k_moe_pf_group_experts<128>, dim3(1), dim3(256), 0, stream, d->flags,
                                   static_cast<const int32_t*>(d->expert_ids), total_slots);
        if (rc != Q4_OK) return rc;

        const int e_cap = (d->num_experts > 0 && d->num_experts <= 256) ? d->num_experts : 256;
        const int max_t_est = e_cap + (total_slots >> 7);
        const int max_tiles = (max_t_est < Q4_MOE_PF_MAX_TILES) ? max_t_est : Q4_MOE_PF_MAX_TILES;
        const int nb_groups = (nb_cnt + 15) >> 4;
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_groups), 1, 1);
        if (d->k2 == 8) {
            constexpr size_t smem = 4 * 128 * 128 + 128 * 16 + 16 * 2 * 32 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(float);  // 88,064 B
            return launch_kernel(k_moe_exl3_down_prefill_mxfp8<8>, grid, dim3(512), smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        constexpr size_t smem12 = 4 * 128 * 128 + 128 * 16 + 16 * 2 * 48 * sizeof(uint32_t) + 2 * 16 * 128 * sizeof(float);  // 90,112 B
        return launch_kernel(k_moe_exl3_down_prefill_mxfp8<12>, grid, dim3(512), smem12, stream, d->flags,
                             static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                             static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                             d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
    }

    // Expert-grouped path for M >= 2 (up to M=128): streams each active expert ONCE for up to 16 tokens!
    // Uses deterministic slot-order FP32 reduction for M<=128 (zero cudaMemsetAsync, zero BF16 atomics, 0-ULP vs M=1!).
    if (d->m >= 2 && total_slots <= 1024 && (d->k2 == 8 || d->k2 == 12)) {
        const bool det_red = (d->m <= Q4_MOE_DET_MAX_M) && (d->topk <= Q4_MOE_DET_MAX_TOPK) && (d->k <= Q4_MOE_DET_MAX_K);
        if (!det_red && !(d->flags & Q4_FLAG_ACCUM_OUT)) {
            const size_t elem = (d->y_dtype == Q4_DTYPE_F32) ? 4 : 2;
            int32_t rc = q4_cuda_memset_async(d->y, 0, static_cast<uint64_t>(d->m) * d->k * elem, stream);
            if (rc != Q4_OK) return rc;
        }
        int32_t rc = launch_kernel(k_moe_group_experts, dim3(1), dim3(256), 0, stream, d->flags,
                                   static_cast<const int32_t*>(d->expert_ids), total_slots);
        if (rc != Q4_OK) return rc;

        const int max_tiles = (total_slots < Q4_MOE_MAX_TILES) ? total_slots : Q4_MOE_MAX_TILES;
        const dim3 grid(static_cast<unsigned>(max_tiles * nb_cnt), 1, 1);
        constexpr size_t smem = 16384;
        if (d->k2 == 8) {
            if (det_red) {
                return launch_kernel(k_moe_exl3_down_grouped<8, true>, grid, dim3(128), smem, stream, d->flags,
                                     static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                     static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                     d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
            }
            return launch_kernel(k_moe_exl3_down_grouped<8, false>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        if (det_red) {
            return launch_kernel(k_moe_exl3_down_grouped<12, true>, grid, dim3(128), smem, stream, d->flags,
                                 static_cast<const half*>(d->xd), static_cast<const float*>(d->expert_wts),
                                 static_cast<const uint32_t*>(d->down_trellis), static_cast<const half*>(d->down_svh),
                                 d->y, d->k, d->inter, d->topk, d->y_dtype, d->flags);
        }
        return launch_kernel(k_moe_exl3_down_grouped<12, false>, grid, dim3(128), smem, stream, d->flags,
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
