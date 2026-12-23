#include "q4_common.cuh"

namespace q4 {

// ============================================================================
// 6A. Paged GQA Decode / Multi-Row Verify Attention (NQ=16, NKV=2, HD=256)
//
// Each CTA handles 1 (query row, query head) pair -> M * 16 CTAs.
// 128 threads (4 warps): each lane holds 2 HD-elements (64 per warp -> 4 warps = 256!)
// Wait: even better! 1 warp (32 lanes) holding 8 HD-elements/lane -> 4 warps process
// 4 KV positions in parallel (4x KV throughput, streaming L2::evict_first!), then
// exact online-softmax merge across the 4 warps in SMEM!
// Includes fused sigmoid output gate (`q_gate`).
// ============================================================================

// Static .bss scratch for M=1..32 batch-invariant GQA-shared Split-KV decode (24 MiB .bss, 0 B in .so,
// zero hidden cudaMalloc, 100% CUDA Graph safe; row_splits depends strictly on kv_limit(qr) -> 0-ULP!).
__device__ __align__(16) float g_attn_o[16][32 * 48][256];
__device__ float g_attn_m[16][32 * 48];
__device__ float g_attn_l[16][32 * 48];
__device__ int   g_attn_done[64];

__device__ __forceinline__ float4 ld_f4_cg(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float ld_f32_cg(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}

// GQA-Shared Split-KV Paged Decode (M=1..32, NQ=16, NKV=2, HD=256):
//   - 1 CTA processes 1 (qr, hkv, split) and ALL 8 Q-heads sharing hkv (8 warps = 1 warp/Q-head)!
//   - Streams each K/V token ONCE from DRAM into double-buffered SMEM via cp.async (8x less KV traffic!).
//   - Grid (2, num_splits, m) = 96 or 192 CTAs -> exact 2..4 waves on GB10 48 SMs!
//   - When num_splits == 1, writes directly with zero scratch/atomics; otherwise merges in last CTA.
template <bool M1_EVICT>
__global__ void __launch_bounds__(256, 3)
k_attn_decode_gqa_splitkv(const __nv_bfloat16* __restrict__ q,
                          const __nv_bfloat16* __restrict__ q_gate,
                          const __nv_bfloat16* __restrict__ k_cache,
                          const __nv_bfloat16* __restrict__ v_cache,
                          const int32_t* __restrict__ page_table,
                          __nv_bfloat16* __restrict__ y_out,
                          int m, int seq_len, int page_size, int num_splits,
                          float scale, uint32_t flags) {
    constexpr int NQ = 16, NKV = 2, HD = 256, TILE_T = 16;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __align__(16) __nv_bfloat16 K_s[2][TILE_T][HD];  // 16,384 B (2-stage cp.async!)
    __shared__ __align__(16) __nv_bfloat16 V_s[2][TILE_T][HD];  // 16,384 B (32 KiB total -> 3 CTAs/SM!)
    __shared__ int is_last;

    const int hkv   = static_cast<int>(blockIdx.x);   // 0..1
    const int split = static_cast<int>(blockIdx.y);   // 0..num_splits-1
    const int qr    = M1_EVICT ? 0 : static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);  // 0..255
    const int warp  = tid >> 5;                       // 0..7 -> Q-head within KV group
    const int lane  = tid & 31;                       // 0..31 -> 8 HD elems/lane
    const int hq    = hkv * 8 + warp;
    const int d0    = lane * 8;

    pdl_wait();

    // Load Q[qr, hq, d0..d0+7] scaled by scale * LOG2E
    const size_t q_row_off = M1_EVICT ? (static_cast<size_t>(hq) * HD + d0)
                                      : ((static_cast<size_t>(qr) * NQ + hq) * HD + d0);
    float qv[8];
    {
        const uint4 qu = *reinterpret_cast<const uint4*>(q + q_row_off);
        const uint32_t raw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
            qv[2 * j]     = f2.x * scale * LOG2E;
            qv[2 * j + 1] = f2.y * scale * LOG2E;
        }
    }

    const int kv_limit   = M1_EVICT ? seq_len : imax(0, (flags & Q4_FLAG_CAUSAL) ? (seq_len - (m - 1 - qr)) : seq_len);
    const int num_tiles  = (kv_limit + TILE_T - 1) / TILE_T;
    const int row_splits = M1_EVICT ? num_splits
                                    : ((num_tiles >= 256) ? 48 : ((num_tiles >= 24) ? 24 : imax(1, num_tiles)));
    if (!M1_EVICT && split >= row_splits) return;

    const int t_start    = (num_tiles * split) / row_splits;
    const int t_end      = (num_tiles * (split + 1)) / row_splits;
    const size_t kv_stride = static_cast<size_t>(NKV) * HD;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float row_m = -1e30f;
    float row_l = 0.0f;

    const int ld_tk0 = tid >> 5;               // 0..7
    const int ld_tk1 = ld_tk0 + 8;             // 8..15
    const int ld_d8  = (tid & 31) * 8;         // 0..248

    auto issue_tile = [&](int st, int tile_idx) {
        const int tok0   = tile_idx * TILE_T;
        const int cnt    = imin(TILE_T, kv_limit - tok0);
        const int pg_idx = tok0 / page_size;
        const int pg_off = tok0 - pg_idx * page_size;
        const int pg_id  = __ldg(page_table + pg_idx);
        const size_t pg_base = (static_cast<size_t>(pg_id) * page_size * NKV + hkv) * HD + ld_d8;
        if (ld_tk0 < cnt) {
            const size_t off0 = pg_base + static_cast<size_t>(pg_off + ld_tk0) * kv_stride;
            cp16(&K_s[st][ld_tk0][ld_d8], k_cache + off0);
            cp16(&V_s[st][ld_tk0][ld_d8], v_cache + off0);
        }
        if (ld_tk1 < cnt) {
            const size_t off1 = pg_base + static_cast<size_t>(pg_off + ld_tk1) * kv_stride;
            cp16(&K_s[st][ld_tk1][ld_d8], k_cache + off1);
            cp16(&V_s[st][ld_tk1][ld_d8], v_cache + off1);
        }
        cp_commit();
    };

    if (t_start < t_end) issue_tile(0, t_start);

    for (int tile = t_start; tile < t_end; ++tile) {
        const int cur  = (tile - t_start) & 1;
        const int tok0 = tile * TILE_T;
        const int cnt  = imin(TILE_T, kv_limit - tok0);
        cp_wait<0>();
        __syncthreads();
        if (tile + 1 < t_end) issue_tile(cur ^ 1, tile + 1);

        if (cnt == TILE_T) {
#pragma unroll
            for (int b = 0; b < TILE_T; b += 4) {
                float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                {
                    const uint4 ku0 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 0][d0]);
                    const uint4 ku1 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 1][d0]);
                    const uint4 ku2 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 2][d0]);
                    const uint4 ku3 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 3][d0]);
                    const uint32_t kr0[4] = {ku0.x, ku0.y, ku0.z, ku0.w};
                    const uint32_t kr1[4] = {ku1.x, ku1.y, ku1.z, ku1.w};
                    const uint32_t kr2[4] = {ku2.x, ku2.y, ku2.z, ku2.w};
                    const uint32_t kr3[4] = {ku3.x, ku3.y, ku3.z, ku3.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr0[j]));
                        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr1[j]));
                        const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr2[j]));
                        const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr3[j]));
                        dot0 = __fmaf_rn(qv[2 * j], kf0.x, __fmaf_rn(qv[2 * j + 1], kf0.y, dot0));
                        dot1 = __fmaf_rn(qv[2 * j], kf1.x, __fmaf_rn(qv[2 * j + 1], kf1.y, dot1));
                        dot2 = __fmaf_rn(qv[2 * j], kf2.x, __fmaf_rn(qv[2 * j + 1], kf2.y, dot2));
                        dot3 = __fmaf_rn(qv[2 * j], kf3.x, __fmaf_rn(qv[2 * j + 1], kf3.y, dot3));
                    }
                }
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    dot0 += __shfl_xor_sync(0xffffffffu, dot0, sh);
                    dot1 += __shfl_xor_sync(0xffffffffu, dot1, sh);
                    dot2 += __shfl_xor_sync(0xffffffffu, dot2, sh);
                    dot3 += __shfl_xor_sync(0xffffffffu, dot3, sh);
                }
                const float new_m = fmaxf(row_m, fmaxf(fmaxf(dot0, dot1), fmaxf(dot2, dot3)));
                const float alpha = ex2_approx_f32(row_m - new_m);
                const float p0 = ex2_approx_f32(dot0 - new_m);
                const float p1 = ex2_approx_f32(dot1 - new_m);
                const float p2 = ex2_approx_f32(dot2 - new_m);
                const float p3 = ex2_approx_f32(dot3 - new_m);
                row_l = row_l * alpha + p0 + p1 + p2 + p3;
                row_m = new_m;

                {
                    const uint4 vu0 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 0][d0]);
                    const uint4 vu1 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 1][d0]);
                    const uint32_t vr0[4] = {vu0.x, vu0.y, vu0.z, vu0.w};
                    const uint32_t vr1[4] = {vu1.x, vu1.y, vu1.z, vu1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr0[j]));
                        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr1[j]));
                        acc[2 * j]     = __fmaf_rn(p1, vf1.x, __fmaf_rn(p0, vf0.x, acc[2 * j] * alpha));
                        acc[2 * j + 1] = __fmaf_rn(p1, vf1.y, __fmaf_rn(p0, vf0.y, acc[2 * j + 1] * alpha));
                    }
                }
                {
                    const uint4 vu2 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 2][d0]);
                    const uint4 vu3 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 3][d0]);
                    const uint32_t vr2[4] = {vu2.x, vu2.y, vu2.z, vu2.w};
                    const uint32_t vr3[4] = {vu3.x, vu3.y, vu3.z, vu3.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr2[j]));
                        const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr3[j]));
                        acc[2 * j]     = __fmaf_rn(p3, vf3.x, __fmaf_rn(p2, vf2.x, acc[2 * j]));
                        acc[2 * j + 1] = __fmaf_rn(p3, vf3.y, __fmaf_rn(p2, vf2.y, acc[2 * j + 1]));
                    }
                }
            }
        } else {
            for (int tk = 0; tk < cnt; ++tk) {
                const uint4 ku = *reinterpret_cast<const uint4*>(&K_s[cur][tk][d0]);
                const uint32_t kr[4] = {ku.x, ku.y, ku.z, ku.w};
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr[j]));
                    dot = __fmaf_rn(qv[2 * j], kf.x, __fmaf_rn(qv[2 * j + 1], kf.y, dot));
                }
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
                const float new_m = fmaxf(row_m, dot);
                const float alpha = ex2_approx_f32(row_m - new_m);
                const float p = ex2_approx_f32(dot - new_m);
                row_l = row_l * alpha + p;
                row_m = new_m;

                const uint4 vu = *reinterpret_cast<const uint4*>(&V_s[cur][tk][d0]);
                const uint32_t vr[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr[j]));
                    acc[2 * j]     = __fmaf_rn(p, vf.x, acc[2 * j] * alpha);
                    acc[2 * j + 1] = __fmaf_rn(p, vf.y, acc[2 * j + 1] * alpha);
                }
            }
        }
    }

    auto write_output = [&](float (&out8)[8]) {
        if (q_gate) {
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(q_gate + q_row_off));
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
        *reinterpret_cast<uint4*>(y_out + q_row_off) = ou;
    };

    if (row_splits == 1) {
        const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
        float out8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = acc[j] * inv_l;
        write_output(out8);
        __syncthreads();
        pdl_launch();
        return;
    }

    // Store per-split (o, m, l) to L2-resident static scratch and merge in last arriving CTA
    const int base_slot = M1_EVICT ? 0 : (qr * 48);
    const int my_slot   = base_slot + split;
    *reinterpret_cast<float4*>(&g_attn_o[hq][my_slot][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&g_attn_o[hq][my_slot][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        g_attn_m[hq][my_slot] = row_m;
        g_attn_l[hq][my_slot] = row_l;
    }
    __threadfence();
    __syncthreads();
    const int done_idx = qr * 2 + hkv;
    if (tid == 0) {
        const int arr = atomicAdd(&g_attn_done[done_idx], 1) + 1;
        is_last = (arr == row_splits) ? 1 : 0;
        if (is_last) g_attn_done[done_idx] = 0;
    }
    __syncthreads();

    if (is_last) {
        float gm = -1e30f;
        for (int sp = 0; sp < row_splits; ++sp) gm = fmaxf(gm, ld_f32_cg(&g_attn_m[hq][base_slot + sp]));
        float gl = 0.0f;
        float out8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int sp = 0; sp < row_splits; ++sp) {
            const float sl = ld_f32_cg(&g_attn_l[hq][base_slot + sp]);
            if (sl > 0.0f) {
                const float w = ex2_approx_f32(ld_f32_cg(&g_attn_m[hq][base_slot + sp]) - gm);
                gl += sl * w;
                const float4 o0 = ld_f4_cg(&g_attn_o[hq][base_slot + sp][d0 + 0]);
                const float4 o1 = ld_f4_cg(&g_attn_o[hq][base_slot + sp][d0 + 4]);
                out8[0] = __fmaf_rn(o0.x, w, out8[0]);
                out8[1] = __fmaf_rn(o0.y, w, out8[1]);
                out8[2] = __fmaf_rn(o0.z, w, out8[2]);
                out8[3] = __fmaf_rn(o0.w, w, out8[3]);
                out8[4] = __fmaf_rn(o1.x, w, out8[4]);
                out8[5] = __fmaf_rn(o1.y, w, out8[5]);
                out8[6] = __fmaf_rn(o1.z, w, out8[6]);
                out8[7] = __fmaf_rn(o1.w, w, out8[7]);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] *= inv_l;
        write_output(out8);
        __syncthreads();
        pdl_launch();
    }
}

// Shared-KV Multi-Row GQA Split-KV Paged Decode (M=2..32, NQ=16, NKV=2, HD=256):
//   - Streams each K_s/V_s 16-token tile ONCE into SMEM across M_BLK (4 or 8) query rows (4x-8x less KV DRAM/L2 traffic!).
// Multi-row shared-KV Paged GQA Split-KV kernel for M=2..32 (M_BLK=4):
//   - Zero Q_s SMEM (qv[4][8] stays in registers -> 16.5 KiB SMEM total, 2-3 CTAs/SM!)
//   - Streams K_s[16][256] and V_s[16][256] ONCE from DRAM and ONCE from SMEM into registers
//     for all 4 query rows simultaneously (4x fewer DRAM & SMEM K/V reads!)
//   - Single __threadfence() + parallel atomicAdd epilogue across all 4 rows
//   - Exact per-row 4-token/1-token online-softmax & split-merge order as M=1 -> 0-ULP [ROW0-INV]!
template <int M_BLK>
__global__ void __launch_bounds__(256, M_BLK <= 2 ? 3 : 2)
k_attn_decode_gqa_splitkv_mrow(const __nv_bfloat16* __restrict__ q,
                               const __nv_bfloat16* __restrict__ q_gate,
                               const __nv_bfloat16* __restrict__ k_cache,
                               const __nv_bfloat16* __restrict__ v_cache,
                               const int32_t* __restrict__ page_table,
                               __nv_bfloat16* __restrict__ y_out,
                               int m, int seq_len, int page_size, int max_splits,
                               float scale, uint32_t flags) {
    (void)max_splits;
    constexpr int NQ = 16, NKV = 2, HD = 256, TILE_T = 16;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __align__(128) __nv_bfloat16 K_s[2][TILE_T][HD];  // 16,384 B (2-stage cp.async!)
    __shared__ __align__(128) __nv_bfloat16 V_s[2][TILE_T][HD];  // 16,384 B (32 KiB total -> 3 CTAs/SM for M_BLK=2!)
    __shared__ int kv_lim[M_BLK];
    __shared__ int rs_r[M_BLK];
    __shared__ int ts_r[M_BLK];
    __shared__ int te_r[M_BLK];
    __shared__ uint8_t active[M_BLK];
    __shared__ uint8_t s_is_last[M_BLK];
    __shared__ int s_t_lo, s_t_hi, s_max_kv_lim, s_any_active;
    __shared__ int s_fast_lo, s_fast_hi;

    const int hkv     = static_cast<int>(blockIdx.x);   // 0..1
    const int split   = static_cast<int>(blockIdx.y);   // 0..max_splits-1
    const int qr_base = static_cast<int>(blockIdx.z) * M_BLK;
    const int rm      = imin(M_BLK, m - qr_base);
    if (rm <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                          // 0..7 -> Q-head within KV group
    const int lane = tid & 31;                          // 0..31 -> 8 HD elems/lane
    const int hq   = hkv * 8 + warp;
    const int d0   = lane * 8;

    if (tid == 0) {
        int lo = 0x7fffffff, hi = 0, mlim = 0, any = 0;
        int flo = 0, fhi = 0x7fffffff;
        for (int rr = 0; rr < M_BLK; ++rr) {
            s_is_last[rr] = 0;
            if (rr < rm) {
                const int qr  = qr_base + rr;
                const int lim = imax(0, (flags & Q4_FLAG_CAUSAL) ? (seq_len - (m - 1 - qr)) : seq_len);
                const int nt  = (lim + TILE_T - 1) / TILE_T;
                const int rs  = (nt >= 256) ? 48 : ((nt >= 24) ? 24 : imax(1, nt));
                kv_lim[rr] = lim;
                rs_r[rr]   = rs;
                if (split < rs) {
                    const int ts = (nt * split) / rs;
                    const int te = (nt * (split + 1)) / rs;
                    ts_r[rr] = ts;
                    te_r[rr] = te;
                    active[rr] = 1;
                    if (ts < lo) lo = ts;
                    if (te > hi) hi = te;
                    if (lim > mlim) mlim = lim;
                    if (ts > flo) flo = ts;
                    const int full_end = imin(te, lim / TILE_T);
                    if (full_end < fhi) fhi = full_end;
                    any = 1;
                } else {
                    ts_r[rr] = 0; te_r[rr] = 0; active[rr] = 0;
                    fhi = -1;
                }
            } else {
                kv_lim[rr] = 0; rs_r[rr] = 1; ts_r[rr] = 0; te_r[rr] = 0; active[rr] = 0;
                fhi = -1;
            }
        }
        s_t_lo = lo; s_t_hi = hi; s_max_kv_lim = mlim; s_any_active = any;
        s_fast_lo = flo; s_fast_hi = fhi;
    }
    __syncthreads();
    if (!s_any_active) return;
    const int t_lo       = s_t_lo;
    const int t_hi       = s_t_hi;
    const int max_kv_lim = s_max_kv_lim;
    const int fast_lo    = s_fast_lo;
    const int fast_hi    = s_fast_hi;

    pdl_wait();

    // Load Q[qr_base..qr_base+M_BLK-1][hq][d0..d0+7] ONCE into registers (zero SMEM reload!)
    float qv[M_BLK][8];
    float acc[M_BLK][8];
    float row_m[M_BLK];
    float row_l[M_BLK];
#pragma unroll
    for (int rr = 0; rr < M_BLK; ++rr) {
        if (active[rr]) {
            const size_t q_off = (static_cast<size_t>(qr_base + rr) * NQ + hq) * HD + d0;
            const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q + q_off));
            const uint32_t qraw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw[j]));
                qv[rr][2 * j]     = f2.x * scale * LOG2E;
                qv[rr][2 * j + 1] = f2.y * scale * LOG2E;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) qv[rr][j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[rr][j] = 0.0f;
        row_m[rr] = -1e30f;
        row_l[rr] = 0.0f;
    }

    const size_t kv_stride = static_cast<size_t>(NKV) * HD;
    const int ld_tk0 = tid >> 5;
    const int ld_tk1 = ld_tk0 + 8;
    const int ld_d8  = (tid & 31) * 8;

    auto issue_tile = [&](int st, int tile_idx) {
        const int tok0    = tile_idx * TILE_T;
        const int cnt_max = imin(TILE_T, max_kv_lim - tok0);
        const int pg_idx  = tok0 / page_size;
        const int pg_off  = tok0 - pg_idx * page_size;
        const int pg_id   = __ldg(page_table + pg_idx);
        const size_t pg_base = (static_cast<size_t>(pg_id) * page_size * NKV + hkv) * HD + ld_d8;
        if (ld_tk0 < cnt_max) {
            const size_t off0 = pg_base + static_cast<size_t>(pg_off + ld_tk0) * kv_stride;
            cp16(&K_s[st][ld_tk0][ld_d8], k_cache + off0);
            cp16(&V_s[st][ld_tk0][ld_d8], v_cache + off0);
        }
        if (ld_tk1 < cnt_max) {
            const size_t off1 = pg_base + static_cast<size_t>(pg_off + ld_tk1) * kv_stride;
            cp16(&K_s[st][ld_tk1][ld_d8], k_cache + off1);
            cp16(&V_s[st][ld_tk1][ld_d8], v_cache + off1);
        }
        cp_commit();
    };

    if (t_lo < t_hi) issue_tile(0, t_lo);

    for (int tile = t_lo; tile < t_hi; ++tile) {
        const int cur  = (tile - t_lo) & 1;
        const int tok0 = tile * TILE_T;
        cp_wait<0>();
        __syncthreads();
        if (tile + 1 < t_hi) issue_tile(cur ^ 1, tile + 1);

        if (tile >= fast_lo && tile < fast_hi) {
            // Fast path (~99% of tiles): ALL M_BLK rows active and full TILE_T=16 ->
            // load K_s and V_s ONCE into registers and reuse across all M_BLK rows!
#pragma unroll
            for (int b = 0; b < TILE_T; b += 4) {
                float d0v[M_BLK], d1v[M_BLK], d2v[M_BLK], d3v[M_BLK];
#pragma unroll
                for (int rr = 0; rr < M_BLK; ++rr) { d0v[rr] = 0.0f; d1v[rr] = 0.0f; d2v[rr] = 0.0f; d3v[rr] = 0.0f; }
                {
                    const uint4 ku0 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 0][d0]);
                    const uint4 ku1 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 1][d0]);
                    const uint4 ku2 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 2][d0]);
                    const uint4 ku3 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 3][d0]);
                    const uint32_t kr0[4] = {ku0.x, ku0.y, ku0.z, ku0.w};
                    const uint32_t kr1[4] = {ku1.x, ku1.y, ku1.z, ku1.w};
                    const uint32_t kr2[4] = {ku2.x, ku2.y, ku2.z, ku2.w};
                    const uint32_t kr3[4] = {ku3.x, ku3.y, ku3.z, ku3.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr0[j]));
                        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr1[j]));
                        const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr2[j]));
                        const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr3[j]));
#pragma unroll
                        for (int rr = 0; rr < M_BLK; ++rr) {
                            d0v[rr] = __fmaf_rn(qv[rr][2 * j], kf0.x, __fmaf_rn(qv[rr][2 * j + 1], kf0.y, d0v[rr]));
                            d1v[rr] = __fmaf_rn(qv[rr][2 * j], kf1.x, __fmaf_rn(qv[rr][2 * j + 1], kf1.y, d1v[rr]));
                            d2v[rr] = __fmaf_rn(qv[rr][2 * j], kf2.x, __fmaf_rn(qv[rr][2 * j + 1], kf2.y, d2v[rr]));
                            d3v[rr] = __fmaf_rn(qv[rr][2 * j], kf3.x, __fmaf_rn(qv[rr][2 * j + 1], kf3.y, d3v[rr]));
                        }
                    }
                }
                float al[M_BLK], p0v[M_BLK], p1v[M_BLK], p2v[M_BLK], p3v[M_BLK];
#pragma unroll
                for (int rr = 0; rr < M_BLK; ++rr) {
#pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) {
                        d0v[rr] += __shfl_xor_sync(0xffffffffu, d0v[rr], sh);
                        d1v[rr] += __shfl_xor_sync(0xffffffffu, d1v[rr], sh);
                        d2v[rr] += __shfl_xor_sync(0xffffffffu, d2v[rr], sh);
                        d3v[rr] += __shfl_xor_sync(0xffffffffu, d3v[rr], sh);
                    }
                    const float new_m = fmaxf(row_m[rr], fmaxf(fmaxf(d0v[rr], d1v[rr]), fmaxf(d2v[rr], d3v[rr])));
                    al[rr]  = ex2_approx_f32(row_m[rr] - new_m);
                    p0v[rr] = ex2_approx_f32(d0v[rr] - new_m);
                    p1v[rr] = ex2_approx_f32(d1v[rr] - new_m);
                    p2v[rr] = ex2_approx_f32(d2v[rr] - new_m);
                    p3v[rr] = ex2_approx_f32(d3v[rr] - new_m);
                    row_l[rr] = row_l[rr] * al[rr] + p0v[rr] + p1v[rr] + p2v[rr] + p3v[rr];
                    row_m[rr] = new_m;
                }
                {
                    const uint4 vu0 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 0][d0]);
                    const uint4 vu1 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 1][d0]);
                    const uint32_t vr0[4] = {vu0.x, vu0.y, vu0.z, vu0.w};
                    const uint32_t vr1[4] = {vu1.x, vu1.y, vu1.z, vu1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr0[j]));
                        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr1[j]));
#pragma unroll
                        for (int rr = 0; rr < M_BLK; ++rr) {
                            acc[rr][2 * j]     = __fmaf_rn(p1v[rr], vf1.x, __fmaf_rn(p0v[rr], vf0.x, acc[rr][2 * j] * al[rr]));
                            acc[rr][2 * j + 1] = __fmaf_rn(p1v[rr], vf1.y, __fmaf_rn(p0v[rr], vf0.y, acc[rr][2 * j + 1] * al[rr]));
                        }
                    }
                }
                {
                    const uint4 vu2 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 2][d0]);
                    const uint4 vu3 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 3][d0]);
                    const uint32_t vr2[4] = {vu2.x, vu2.y, vu2.z, vu2.w};
                    const uint32_t vr3[4] = {vu3.x, vu3.y, vu3.z, vu3.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr2[j]));
                        const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr3[j]));
#pragma unroll
                        for (int rr = 0; rr < M_BLK; ++rr) {
                            acc[rr][2 * j]     = __fmaf_rn(p3v[rr], vf3.x, __fmaf_rn(p2v[rr], vf2.x, acc[rr][2 * j]));
                            acc[rr][2 * j + 1] = __fmaf_rn(p3v[rr], vf3.y, __fmaf_rn(p2v[rr], vf2.y, acc[rr][2 * j + 1]));
                        }
                    }
                }
            }
        } else {
            // Exact boundary/partial tile handling (bit-identical to M=1 for every row!)
#pragma unroll
            for (int rr = 0; rr < M_BLK; ++rr) {
                if (active[rr] && tile >= ts_r[rr] && tile < te_r[rr]) {
                    const int cnt = imin(TILE_T, kv_lim[rr] - tok0);
                    if (cnt == TILE_T) {
#pragma unroll
                        for (int b = 0; b < TILE_T; b += 4) {
                            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                            {
                                const uint4 ku0 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 0][d0]);
                                const uint4 ku1 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 1][d0]);
                                const uint4 ku2 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 2][d0]);
                                const uint4 ku3 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 3][d0]);
                                const uint32_t kr0[4] = {ku0.x, ku0.y, ku0.z, ku0.w};
                                const uint32_t kr1[4] = {ku1.x, ku1.y, ku1.z, ku1.w};
                                const uint32_t kr2[4] = {ku2.x, ku2.y, ku2.z, ku2.w};
                                const uint32_t kr3[4] = {ku3.x, ku3.y, ku3.z, ku3.w};
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr0[j]));
                                    const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr1[j]));
                                    const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr2[j]));
                                    const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr3[j]));
                                    dot0 = __fmaf_rn(qv[rr][2 * j], kf0.x, __fmaf_rn(qv[rr][2 * j + 1], kf0.y, dot0));
                                    dot1 = __fmaf_rn(qv[rr][2 * j], kf1.x, __fmaf_rn(qv[rr][2 * j + 1], kf1.y, dot1));
                                    dot2 = __fmaf_rn(qv[rr][2 * j], kf2.x, __fmaf_rn(qv[rr][2 * j + 1], kf2.y, dot2));
                                    dot3 = __fmaf_rn(qv[rr][2 * j], kf3.x, __fmaf_rn(qv[rr][2 * j + 1], kf3.y, dot3));
                                }
                            }
#pragma unroll
                            for (int sh = 16; sh > 0; sh >>= 1) {
                                dot0 += __shfl_xor_sync(0xffffffffu, dot0, sh);
                                dot1 += __shfl_xor_sync(0xffffffffu, dot1, sh);
                                dot2 += __shfl_xor_sync(0xffffffffu, dot2, sh);
                                dot3 += __shfl_xor_sync(0xffffffffu, dot3, sh);
                            }
                            const float new_m = fmaxf(row_m[rr], fmaxf(fmaxf(dot0, dot1), fmaxf(dot2, dot3)));
                            const float alpha = ex2_approx_f32(row_m[rr] - new_m);
                            const float p0 = ex2_approx_f32(dot0 - new_m);
                            const float p1 = ex2_approx_f32(dot1 - new_m);
                            const float p2 = ex2_approx_f32(dot2 - new_m);
                            const float p3 = ex2_approx_f32(dot3 - new_m);
                            row_l[rr] = row_l[rr] * alpha + p0 + p1 + p2 + p3;
                            row_m[rr] = new_m;

                            {
                                const uint4 vu0 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 0][d0]);
                                const uint4 vu1 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 1][d0]);
                                const uint32_t vr0[4] = {vu0.x, vu0.y, vu0.z, vu0.w};
                                const uint32_t vr1[4] = {vu1.x, vu1.y, vu1.z, vu1.w};
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr0[j]));
                                    const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr1[j]));
                                    acc[rr][2 * j]     = __fmaf_rn(p1, vf1.x, __fmaf_rn(p0, vf0.x, acc[rr][2 * j] * alpha));
                                    acc[rr][2 * j + 1] = __fmaf_rn(p1, vf1.y, __fmaf_rn(p0, vf0.y, acc[rr][2 * j + 1] * alpha));
                                }
                            }
                            {
                                const uint4 vu2 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 2][d0]);
                                const uint4 vu3 = *reinterpret_cast<const uint4*>(&V_s[cur][b + 3][d0]);
                                const uint32_t vr2[4] = {vu2.x, vu2.y, vu2.z, vu2.w};
                                const uint32_t vr3[4] = {vu3.x, vu3.y, vu3.z, vu3.w};
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr2[j]));
                                    const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr3[j]));
                                    acc[rr][2 * j]     = __fmaf_rn(p3, vf3.x, __fmaf_rn(p2, vf2.x, acc[rr][2 * j]));
                                    acc[rr][2 * j + 1] = __fmaf_rn(p3, vf3.y, __fmaf_rn(p2, vf2.y, acc[rr][2 * j + 1]));
                                }
                            }
                        }
                    } else {
                        for (int tk = 0; tk < cnt; ++tk) {
                            const uint4 ku = *reinterpret_cast<const uint4*>(&K_s[cur][tk][d0]);
                            const uint32_t kr[4] = {ku.x, ku.y, ku.z, ku.w};
                            float dot = 0.0f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr[j]));
                                dot = __fmaf_rn(qv[rr][2 * j], kf.x, __fmaf_rn(qv[rr][2 * j + 1], kf.y, dot));
                            }
#pragma unroll
                            for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
                            const float new_m = fmaxf(row_m[rr], dot);
                            const float alpha = ex2_approx_f32(row_m[rr] - new_m);
                            const float p = ex2_approx_f32(dot - new_m);
                            row_l[rr] = row_l[rr] * alpha + p;
                            row_m[rr] = new_m;

                            const uint4 vu = *reinterpret_cast<const uint4*>(&V_s[cur][tk][d0]);
                            const uint32_t vr[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr[j]));
                                acc[rr][2 * j]     = __fmaf_rn(p, vf.x, acc[rr][2 * j] * alpha);
                                acc[rr][2 * j + 1] = __fmaf_rn(p, vf.y, acc[rr][2 * j + 1] * alpha);
                            }
                        }
                    }
                }
            }
        }
    }

    auto write_output_row = [&](int qr, float (&out8)[8]) {
        const size_t q_row_off = (static_cast<size_t>(qr) * NQ + hq) * HD + d0;
        if (q_gate) {
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(q_gate + q_row_off));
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
        *reinterpret_cast<uint4*>(y_out + q_row_off) = ou;
    };

    // Single-fence epilogue: write all active multi-split rows FIRST, then ONE __threadfence() + parallel atomics!
    bool any_multi = false;
#pragma unroll
    for (int rr = 0; rr < M_BLK; ++rr) {
        if (!active[rr]) continue;
        const int qr = qr_base + rr;
        const int row_splits = rs_r[rr];
        if (row_splits == 1) {
            const float inv_l = (row_l[rr] > 0.0f) ? (1.0f / row_l[rr]) : 0.0f;
            float out8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = acc[rr][j] * inv_l;
            write_output_row(qr, out8);
        } else {
            any_multi = true;
            const int my_slot = qr * 48 + split;
            *reinterpret_cast<float4*>(&g_attn_o[hq][my_slot][d0 + 0]) = make_float4(acc[rr][0], acc[rr][1], acc[rr][2], acc[rr][3]);
            *reinterpret_cast<float4*>(&g_attn_o[hq][my_slot][d0 + 4]) = make_float4(acc[rr][4], acc[rr][5], acc[rr][6], acc[rr][7]);
            if (lane == 0) {
                g_attn_m[hq][my_slot] = row_m[rr];
                g_attn_l[hq][my_slot] = row_l[rr];
            }
        }
    }

    if (any_multi) {
        __threadfence();
        __syncthreads();
        if (tid < M_BLK && active[tid] && rs_r[tid] > 1) {
            const int qr = qr_base + tid;
            const int done_idx = qr * 2 + hkv;
            const int arr = atomicAdd(&g_attn_done[done_idx], 1) + 1;
            if (arr == rs_r[tid]) {
                s_is_last[tid] = 1;
                g_attn_done[done_idx] = 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int rr = 0; rr < M_BLK; ++rr) {
            if (!s_is_last[rr]) continue;
            const int qr = qr_base + rr;
            const int row_splits = rs_r[rr];
            const int base_slot = qr * 48;
            float gm = -1e30f;
            for (int sp = 0; sp < row_splits; ++sp) gm = fmaxf(gm, ld_f32_cg(&g_attn_m[hq][base_slot + sp]));
            float gl = 0.0f;
            float out8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int sp = 0; sp < row_splits; ++sp) {
                const float sl = ld_f32_cg(&g_attn_l[hq][base_slot + sp]);
                if (sl > 0.0f) {
                    const float w = ex2_approx_f32(ld_f32_cg(&g_attn_m[hq][base_slot + sp]) - gm);
                    gl += sl * w;
                    const float4 o0 = ld_f4_cg(&g_attn_o[hq][base_slot + sp][d0 + 0]);
                    const float4 o1 = ld_f4_cg(&g_attn_o[hq][base_slot + sp][d0 + 4]);
                    out8[0] = __fmaf_rn(o0.x, w, out8[0]);
                    out8[1] = __fmaf_rn(o0.y, w, out8[1]);
                    out8[2] = __fmaf_rn(o0.z, w, out8[2]);
                    out8[3] = __fmaf_rn(o0.w, w, out8[3]);
                    out8[4] = __fmaf_rn(o1.x, w, out8[4]);
                    out8[5] = __fmaf_rn(o1.y, w, out8[5]);
                    out8[6] = __fmaf_rn(o1.z, w, out8[6]);
                    out8[7] = __fmaf_rn(o1.w, w, out8[7]);
                }
            }
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] *= inv_l;
            write_output_row(qr, out8);
        }
    }
    pdl_launch();
}

__global__ void __launch_bounds__(512, 1)
k_attn_decode_gqa(const __nv_bfloat16* __restrict__ q,
                  const __nv_bfloat16* __restrict__ q_gate,
                  const __nv_bfloat16* __restrict__ k_cache,
                  const __nv_bfloat16* __restrict__ v_cache,
                  const int32_t* __restrict__ page_table,
                  __nv_bfloat16* __restrict__ y_out,
                  int m, int seq_len, int page_size, int nq, int nkv, int hd,
                  float scale, uint32_t flags) {
    pdl_wait();
    const int hq = static_cast<int>(blockIdx.x);
    const int qr = static_cast<int>(blockIdx.y);
    if (hq >= nq || qr >= m) return;

    const int group = nq / nkv;
    const int hkv = hq / group;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15 -> 16 warps striped across KV tokens within each page!
    const int lane = tid & 31;   // 0..31 -> 8 HD-elements per lane (HD=256)
    const int d0 = lane * 8;

    const int kv_limit = (flags & Q4_FLAG_CAUSAL) ? (seq_len - (m - 1 - qr)) : seq_len;

    // Load Q[qr, hq, d0..d0+7] into registers (scaled by scale * LOG2E for direct ex2.approx!)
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

    // Outer loop by page: ZERO integer div/mod in the inner loop!
    // 16 warps x 2-token unrolled prefetch = 32 concurrent 512B K+V streams per CTA!
    const int num_pages = (kv_limit + page_size - 1) / page_size;
    const size_t kv_stride = static_cast<size_t>(nkv) * hd;

    for (int pg_idx = 0; pg_idx < num_pages; ++pg_idx) {
        const int pg_id = __ldg(page_table + pg_idx);
        const int pg_lim = imin(page_size, kv_limit - pg_idx * page_size);
        const size_t pg_base = (static_cast<size_t>(pg_id) * page_size * nkv + hkv) * hd + d0;

        // Fast 4-token unrolled path for full 64-token pages (16 warps x 4 tokens = 64 exact, 1 rescale/4!)
        if (pg_lim == 64) {
            const size_t kv0 = pg_base + static_cast<size_t>(warp) * kv_stride;
            const size_t kv1 = pg_base + static_cast<size_t>(warp + 16) * kv_stride;
            const size_t kv2 = pg_base + static_cast<size_t>(warp + 32) * kv_stride;
            const size_t kv3 = pg_base + static_cast<size_t>(warp + 48) * kv_stride;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            {
                const uint4 ku0 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv0));
                const uint4 ku1 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv1));
                const uint4 ku2 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv2));
                const uint4 ku3 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv3));
                const uint32_t kr0[4] = {ku0.x, ku0.y, ku0.z, ku0.w};
                const uint32_t kr1[4] = {ku1.x, ku1.y, ku1.z, ku1.w};
                const uint32_t kr2[4] = {ku2.x, ku2.y, ku2.z, ku2.w};
                const uint32_t kr3[4] = {ku3.x, ku3.y, ku3.z, ku3.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr0[j]));
                    const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr1[j]));
                    const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr2[j]));
                    const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr3[j]));
                    dot0 = __fmaf_rn(qv[2 * j], kf0.x, __fmaf_rn(qv[2 * j + 1], kf0.y, dot0));
                    dot1 = __fmaf_rn(qv[2 * j], kf1.x, __fmaf_rn(qv[2 * j + 1], kf1.y, dot1));
                    dot2 = __fmaf_rn(qv[2 * j], kf2.x, __fmaf_rn(qv[2 * j + 1], kf2.y, dot2));
                    dot3 = __fmaf_rn(qv[2 * j], kf3.x, __fmaf_rn(qv[2 * j + 1], kf3.y, dot3));
                }
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                dot0 += __shfl_xor_sync(0xffffffffu, dot0, sh);
                dot1 += __shfl_xor_sync(0xffffffffu, dot1, sh);
                dot2 += __shfl_xor_sync(0xffffffffu, dot2, sh);
                dot3 += __shfl_xor_sync(0xffffffffu, dot3, sh);
            }

            const float new_m = fmaxf(row_m, fmaxf(fmaxf(dot0, dot1), fmaxf(dot2, dot3)));
            const float alpha = ex2_approx_f32(row_m - new_m);
            const float p0 = ex2_approx_f32(dot0 - new_m);
            const float p1 = ex2_approx_f32(dot1 - new_m);
            const float p2 = ex2_approx_f32(dot2 - new_m);
            const float p3 = ex2_approx_f32(dot3 - new_m);
            row_l = row_l * alpha + p0 + p1 + p2 + p3;
            row_m = new_m;

            {
                const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv0));
                const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv1));
                const uint32_t vr0[4] = {vu0.x, vu0.y, vu0.z, vu0.w};
                const uint32_t vr1[4] = {vu1.x, vu1.y, vu1.z, vu1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr0[j]));
                    const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr1[j]));
                    acc[2 * j]     = __fmaf_rn(p1, vf1.x, __fmaf_rn(p0, vf0.x, acc[2 * j] * alpha));
                    acc[2 * j + 1] = __fmaf_rn(p1, vf1.y, __fmaf_rn(p0, vf0.y, acc[2 * j + 1] * alpha));
                }
            }
            {
                const uint4 vu2 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv2));
                const uint4 vu3 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv3));
                const uint32_t vr2[4] = {vu2.x, vu2.y, vu2.z, vu2.w};
                const uint32_t vr3[4] = {vu3.x, vu3.y, vu3.z, vu3.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr2[j]));
                    const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr3[j]));
                    acc[2 * j]     = __fmaf_rn(p3, vf3.x, __fmaf_rn(p2, vf2.x, acc[2 * j]));
                    acc[2 * j + 1] = __fmaf_rn(p3, vf3.y, __fmaf_rn(p2, vf2.y, acc[2 * j + 1]));
                }
            }
            continue;
        }

        int off = warp;
        for (; off + 16 < pg_lim; off += 32) {
            const size_t kv0 = pg_base + static_cast<size_t>(off) * kv_stride;
            const size_t kv1 = pg_base + static_cast<size_t>(off + 16) * kv_stride;
            const uint4 ku0 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv0));
            const uint4 ku1 = __ldg(reinterpret_cast<const uint4*>(k_cache + kv1));
            const uint4 vu0 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv0));
            const uint4 vu1 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv1));

            const uint32_t kr0[4] = {ku0.x, ku0.y, ku0.z, ku0.w};
            const uint32_t kr1[4] = {ku1.x, ku1.y, ku1.z, ku1.w};
            float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr0[j]));
                const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr1[j]));
                dot0 = __fmaf_rn(qv[2 * j], kf0.x, __fmaf_rn(qv[2 * j + 1], kf0.y, dot0));
                dot1 = __fmaf_rn(qv[2 * j], kf1.x, __fmaf_rn(qv[2 * j + 1], kf1.y, dot1));
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                dot0 += __shfl_xor_sync(0xffffffffu, dot0, sh);
                dot1 += __shfl_xor_sync(0xffffffffu, dot1, sh);
            }

            const float new_m = fmaxf(row_m, fmaxf(dot0, dot1));
            const float alpha = ex2_approx_f32(row_m - new_m);
            const float p0 = ex2_approx_f32(dot0 - new_m);
            const float p1 = ex2_approx_f32(dot1 - new_m);
            row_l = row_l * alpha + p0 + p1;
            row_m = new_m;

            const uint32_t vr0[4] = {vu0.x, vu0.y, vu0.z, vu0.w};
            const uint32_t vr1[4] = {vu1.x, vu1.y, vu1.z, vu1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr0[j]));
                const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr1[j]));
                acc[2 * j]     = __fmaf_rn(p1, vf1.x, __fmaf_rn(p0, vf0.x, acc[2 * j] * alpha));
                acc[2 * j + 1] = __fmaf_rn(p1, vf1.y, __fmaf_rn(p0, vf0.y, acc[2 * j + 1] * alpha));
            }
        }
        for (; off < pg_lim; off += 16) {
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
            const float alpha = ex2_approx_f32(row_m - new_m);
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

    // Merge online softmax across the 16 warps in SMEM
    __shared__ float sm_m[16], sm_l[16];
    __shared__ float sm_o[16][256];
    if (lane == 0) { sm_m[warp] = row_m; sm_l[warp] = row_l; }
#pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][d0 + j] = acc[j];
    __syncthreads();

    pdl_launch();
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
// 6B-dense. High-TFLOPS FlashAttention-2 BF16 Tensor Core GQA-8 Prefill (HD=256)
//
// Template <UQ, TK> supports:
//   - <16, 32>: BM=128 Q-vecs (16 rows x 8 Q-heads), BN=32 KV, 8 warps (256t), 96 KiB SMEM
//   - <8,  64>: BM=64  Q-vecs (8  rows x 8 Q-heads), BN=64 KV, 4 warps (128t), 96 KiB SMEM
// Structural upgrades over legacy k_attn_prefill_gqa8:
//   1. XOR-swizzled Q_s/K_s/V_s (c8 ^ (row & 7)): ZERO SMEM bank conflicts, 0 padding waste!
//   2. Warp-owned full-TK + full-HD=256: ZERO cross-warp sm_m/sm_l sync, ZERO P_s SMEM roundtrip!
//      Register-direct p_bf16[TK/16][4] feeds straight into P@V mma_bf16_m16n8k16!
//   3. Full cp.async K/V software pipelining: V_kb overlaps Q@K^T+softmax, K_{kb+1} overlaps P@V!
//   4. Reversed causal tile scheduling (longest causal rows first) + branchless interior fast path!
// ============================================================================

__device__ __forceinline__ int fa2_swiz_d8(int row, int c8) {
    return (c8 ^ (row & 7)) * 8;
}

template <int UQ, int TK>
__global__ void __launch_bounds__((UQ * 8 / 16) * 32, 1)
k_attn_prefill_fa2(const __nv_bfloat16* __restrict__ q,
                   const __nv_bfloat16* __restrict__ q_gate,
                   const __nv_bfloat16* __restrict__ k,
                   const __nv_bfloat16* __restrict__ v,
                   __nv_bfloat16* __restrict__ y_out,
                   int T, int S, int q_offset, int nq, int nkv, int hd,
                   float scale, uint32_t flags) {
    constexpr int HD = 256;
    constexpr int BM = UQ * 8;            // 128 or 64 query vectors
    constexpr int WARPS = BM / 16;        // 8 or 4 warps
    constexpr int THREADS = WARPS * 32;   // 256 or 128 threads
    constexpr int K16_N = TK / 16;        // 2 or 4
    constexpr int NT_K = TK / 8;          // 4 or 8
    constexpr float LOG2E = 1.4426950408889634f;
    (void)hd;

    const bool causal = (flags & Q4_FLAG_CAUSAL) != 0;
    const int q_grp = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                             : static_cast<int>(blockIdx.x);
    const int hkv   = static_cast<int>(blockIdx.y);
    const int q0    = q_grp * UQ;
    if (q0 >= T) return;

    const int group = nq / nkv;  // 8
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;  // 0..WARPS-1 -> owns 16 Q-vectors x ALL 256 HD!
    const int lane  = tid & 31;
    const int g     = lane >> 2; // 0..7
    const int t     = lane & 3;  // 0..3

    // SMEM: Q_s[BM][256] + K_s[TK][256] + V_s[TK][256] = 98,304 B (exact 96 KiB!)
    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16 (*Q_s)[HD] = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem);
    __nv_bfloat16 (*K_s)[HD] = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + BM * HD * sizeof(__nv_bfloat16));
    __nv_bfloat16 (*V_s)[HD] = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + (BM + TK) * HD * sizeof(__nv_bfloat16));

    pdl_wait();

    // Async-load Q_s[BM][256] with XOR swizzle (zero bank conflicts!)
    const float scale_log2 = scale * LOG2E;
#pragma unroll
    for (int i = tid; i < BM * 32; i += THREADS) {
        const int vec = i >> 5;
        const int c8  = i & 31;
        const int qr  = q0 + (vec >> 3);
        const int hq  = hkv * group + (vec & 7);
        cp16z(&Q_s[vec][fa2_swiz_d8(vec, c8)],
              q + (static_cast<size_t>(imin(qr, T - 1)) * nq + hq) * HD + c8 * 8,
              qr < T);
    }

    const int n_kv_blks = (S + TK - 1) / TK;
    int kb_end = n_kv_blks;
    if (causal) {
        const int max_k = q_offset + imin(q0 + UQ - 1, T - 1);
        kb_end = (max_k >= 0) ? imin(n_kv_blks, (max_k / TK) + 1) : 0;
    }

    auto issue_kv = [&](__nv_bfloat16 (*dst)[HD], const __nv_bfloat16* src, int k0) {
#pragma unroll
        for (int i = tid; i < TK * 32; i += THREADS) {
            const int kr = i >> 5;
            const int c8 = i & 31;
            const int kk = k0 + kr;
            cp16z(&dst[kr][fa2_swiz_d8(kr, c8)],
                  src + (static_cast<size_t>(imin(kk, S - 1)) * nkv + hkv) * HD + c8 * 8,
                  kk < S);
        }
        cp_commit();
    };

    if (kb_end > 0) {
        issue_kv(K_s, k, 0);
    } else {
        cp_commit();
    }

    float o_acc[32][4];  // 16 rows x 256 HD = 128 regs
#pragma unroll
    for (int j = 0; j < 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[j][e] = 0.0f;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const int v_base = warp * 16;
    const int r0_v   = v_base + g;
    const int r1_v   = r0_v + 8;
    const int qr0    = q0 + (r0_v >> 3);
    const int qr1    = q0 + (r1_v >> 3);
    const int qpos0  = q_offset + qr0;
    const int qpos1  = q_offset + qr1;
    const int qpos_min = q_offset + q0;
    const int r_q    = v_base + (lane & 15);
    const int c8_l   = lane >> 4;

    if (kb_end > 0) cp_wait<0>();
    __syncthreads();

    for (int kb = 0; kb < kb_end; ++kb) {
        const int k0 = kb * TK;

        // Overlap V_kb DRAM fetch with Q@K^T Tensor Core math + online softmax!
        issue_kv(V_s, v, k0);

        float s_acc[NT_K][4];
#pragma unroll
        for (int j = 0; j < NT_K; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s_acc[j][e] = 0.0f;

        // 1. Q @ K^T (XOR-swizzled ldmatrix4, register-lean!)
#pragma unroll
        for (int dd8 = 0; dd8 < 32; dd8 += 2) {
            uint32_t af[4];
            ldmatrix4(af, &Q_s[r_q][fa2_swiz_d8(r_q, dd8 + c8_l)]);
#pragma unroll
            for (int j16 = 0; j16 < K16_N; ++j16) {
                const int r_k = j16 * 16 + (lane & 15);
                uint32_t bk[4];
                ldmatrix4(bk, &K_s[r_k][fa2_swiz_d8(r_k, dd8 + c8_l)]);
                const uint32_t b0[2] = {bk[0], bk[2]};
                const uint32_t b1[2] = {bk[1], bk[3]};
                mma_bf16_m16n8k16(s_acc[j16 * 2 + 0], af, b0);
                mma_bf16_m16n8k16(s_acc[j16 * 2 + 1], af, b1);
            }
        }

        // 2. Online Softmax 100% in registers (branchless interior fast path!)
        float tile_m0 = m_row[0], tile_m1 = m_row[1];
        const bool full_valid = (k0 + TK <= S) && (!causal || (k0 + TK - 1 <= qpos_min));
        if (full_valid) {
#pragma unroll
            for (int j = 0; j < NT_K; ++j) {
                s_acc[j][0] *= scale_log2;
                s_acc[j][1] *= scale_log2;
                s_acc[j][2] *= scale_log2;
                s_acc[j][3] *= scale_log2;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[j][0], s_acc[j][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[j][2], s_acc[j][3]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < NT_K; ++j) {
                const int kc0 = k0 + j * 8 + 2 * t;
                const int kc1 = kc0 + 1;
                const bool ok00 = (kc0 < S) && (!causal || kc0 <= qpos0);
                const bool ok01 = (kc1 < S) && (!causal || kc1 <= qpos0);
                const bool ok10 = (kc0 < S) && (!causal || kc0 <= qpos1);
                const bool ok11 = (kc1 < S) && (!causal || kc1 <= qpos1);
                s_acc[j][0] = ok00 ? (s_acc[j][0] * scale_log2) : -INFINITY;
                s_acc[j][1] = ok01 ? (s_acc[j][1] * scale_log2) : -INFINITY;
                s_acc[j][2] = ok10 ? (s_acc[j][2] * scale_log2) : -INFINITY;
                s_acc[j][3] = ok11 ? (s_acc[j][3] * scale_log2) : -INFINITY;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[j][0], s_acc[j][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[j][2], s_acc[j][3]));
            }
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));

        const float alpha0 = (l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - tile_m0) : 0.0f;
        const float alpha1 = (l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - tile_m1) : 0.0f;
        if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }
        }

        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t p_bf16[K16_N][4];
#pragma unroll
        for (int k16 = 0; k16 < K16_N; ++k16) {
            const float p00 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][0] - tile_m0) : 0.0f;
            const float p01 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][1] - tile_m0) : 0.0f;
            const float p02 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][0] - tile_m0) : 0.0f;
            const float p03 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][1] - tile_m0) : 0.0f;
            const float p10 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][2] - tile_m1) : 0.0f;
            const float p11 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][3] - tile_m1) : 0.0f;
            const float p12 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][2] - tile_m1) : 0.0f;
            const float p13 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][3] - tile_m1) : 0.0f;
            sum0 += p00 + p01 + p02 + p03;
            sum1 += p10 + p11 + p12 + p13;
            const __nv_bfloat162 a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 a2 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 a3 = __floats2bfloat162_rn(p12, p13);
            p_bf16[k16][0] = *reinterpret_cast<const uint32_t*>(&a0);
            p_bf16[k16][1] = *reinterpret_cast<const uint32_t*>(&a1);
            p_bf16[k16][2] = *reinterpret_cast<const uint32_t*>(&a2);
            p_bf16[k16][3] = *reinterpret_cast<const uint32_t*>(&a3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        l_row[0] = l_row[0] * alpha0 + sum0;
        l_row[1] = l_row[1] * alpha1 + sum1;
        m_row[0] = tile_m0;
        m_row[1] = tile_m1;

        // Wait for V_kb (also guarantees all warps finished reading K_s!)
        cp_wait<0>();
        __syncthreads();

        // Overlap K_{kb+1} DRAM fetch with P @ V Tensor Core math!
        if (kb + 1 < kb_end) issue_kv(K_s, k, k0 + TK);

        // 3. O += P @ V (register-direct p_bf16 + XOR-swizzled ldmatrix4_trans double-buffered!)
#pragma unroll
        for (int k16 = 0; k16 < K16_N; ++k16) {
            const int rb = k16 * 16 + (lane & 15);
            uint32_t bv_cur[4], bv_nxt[4];
            ldmatrix4_trans(bv_cur, &V_s[rb][fa2_swiz_d8(rb, c8_l)]);
#pragma unroll
            for (int j16 = 0; j16 < 16; ++j16) {
                if (j16 + 1 < 16) {
                    ldmatrix4_trans(bv_nxt, &V_s[rb][fa2_swiz_d8(rb, (j16 + 1) * 2 + c8_l)]);
                }
                const uint32_t b0[2] = {bv_cur[0], bv_cur[1]};
                const uint32_t b1[2] = {bv_cur[2], bv_cur[3]};
                mma_bf16_m16n8k16(o_acc[j16 * 2 + 0], p_bf16[k16], b0);
                mma_bf16_m16n8k16(o_acc[j16 * 2 + 1], p_bf16[k16], b1);
                if (j16 + 1 < 16) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) bv_cur[q] = bv_nxt[q];
                }
            }
        }
        if (kb + 1 < kb_end) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const int hq0 = hkv * group + (r0_v & 7);
    const int hq1 = hkv * group + (r1_v & 7);

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int dc = j * 8 + 2 * t;
        if (qr0 < T) {
            float v0 = o_acc[j][0] * inv0, v1 = o_acc[j][1] * inv0;
            const size_t off0 = (static_cast<size_t>(qr0) * nq + hq0) * HD + dc;
            if (q_gate) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + off0));
                v0 *= sigmoid_f32(gf.x); v1 *= sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(y_out + off0) = *reinterpret_cast<const uint32_t*>(&p);
        }
        if (qr1 < T) {
            float v0 = o_acc[j][2] * inv1, v1 = o_acc[j][3] * inv1;
            const size_t off1 = (static_cast<size_t>(qr1) * nq + hq1) * HD + dc;
            if (q_gate) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + off1));
                v0 *= sigmoid_f32(gf.x); v1 *= sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(y_out + off1) = *reinterpret_cast<const uint32_t*>(&p);
        }
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 6B. Prefill union4 4-Row Sparse QSA Attention (UQ=4, TK=64, HD=256)
//
// Each CTA handles 4 query rows x 1 KV head (all 8 Q-heads sharing that KV head -> 32 Q-vectors!)
// Uses BF16 m16n8k16 MMA (`mma_bf16_m16n8k16`), `exp2f` (`ex2.approx`), vectorized
// uint32 sparse bitmask skip, and VS_STRIDE=264 (zero SMEM bank conflicts!).
// ============================================================================

__global__ void __launch_bounds__(128, 2)
k_attn_prefill_union4(const __nv_bfloat16* __restrict__ q,
                      const __nv_bfloat16* __restrict__ q_gate,
                      const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v,
                      const uint32_t* __restrict__ block_mask,
                      __nv_bfloat16* __restrict__ y_out,
                      int T, int S, int q_offset, int nq, int nkv, int hd,
                      float scale, uint32_t flags) {
    constexpr int UQ = 4, TK = 64, HD = 256, VS_STRIDE = 264;
    constexpr float LOG2E = 1.4426950408889634f;

    const int q_grp = static_cast<int>(blockIdx.x);   // 4 query rows per CTA
    const int hkv   = static_cast<int>(blockIdx.y);   // 0..1
    const int q0 = q_grp * UQ;
    if (q0 >= T) return;

    const int group = nq / nkv;  // 8 Q-heads per KV-head -> 4 rows * 8 heads = 32 query vectors!
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> each warp owns 1 query row (q0 + warp) across all 8 Q-heads!
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7 -> Q-head within group (or MMA row)
    const int t = lane & 3;

    // SMEM:
    //   Q_s[32][256] bf16 = 16,384 B (4 rows x 8 Q-heads x 256)
    //   KV_s[64][264] bf16 = 33,792 B (aliased: K loaded for Q@K^T, then V loaded for P@V!)
    // Total = 50,176 B (exact 2 CTAs/SM fit on GB10!)
    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16 (*Q_s)[HD]        = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem);
    __nv_bfloat16 (*KV_s)[VS_STRIDE] = reinterpret_cast<__nv_bfloat16 (*)[VS_STRIDE]>(smem + 16384);

    pdl_wait();

    // Load 32 Q vectors (4 rows x 8 Q-heads x 256 bf16 = 1,024 uint4s -> 8 uint4s/thread)
    for (int i = tid; i < 32 * 32; i += 128) {
        const int vec = i >> 5;       // 0..31 -> (qr, h_in_g)
        const int d8 = (i & 31) * 8;
        const int qr = q0 + (vec >> 3);
        const int hq = hkv * group + (vec & 7);
        if (qr < T) {
            *reinterpret_cast<uint4*>(&Q_s[vec][d8]) =
                *reinterpret_cast<const uint4*>(q + (static_cast<size_t>(qr) * nq + hq) * HD + d8);
        } else {
            *reinterpret_cast<uint4*>(&Q_s[vec][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // Warp `warp` handles 8 Q-heads of query row `qr = q0 + warp` (8x256 output in registers!)
    // Each lane holds 8 elements of 1 Q-head? Wait: 32 lanes -> 8 heads x 256 = 2048 -> 64 floats/lane (too many regs!).
    // Instead: 4 warps split the 32 query vectors into 2 groups of 16, and split HD=256 into 2 halves of 128!
    //   warp 0: vecs 0..15,  hd 0..127
    //   warp 1: vecs 0..15,  hd 128..255
    //   warp 2: vecs 16..31, hd 0..127
    //   warp 3: vecs 16..31, hd 128..255
    //   Wait: each warp computes 16 x 128 = 2048 outputs -> 64 floats/lane (64 regs -> fits easily in 128 regs, 0 spills!)
    //   Better yet: 16 x 64 for Q@K^T -> 32 floats/lane, and 16 x 128 for P@V -> 64 floats/lane!
    const int v_base = (warp >> 1) * 16;  // 0 or 16 (2 query rows x 8 Q-heads)
    const int d_half = (warp & 1) * 128;  // 0 or 128

    float o_acc[16][4];  // 16 rows x 128 cols (16 tiles of n=8 -> 64 regs!)
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[j][e] = 0.0f;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    const int qr0 = q0 + ((v_base + g) >> 3);
    const int qr1 = q0 + ((v_base + g + 8) >> 3);
    const int qpos0 = q_offset + qr0;
    const int qpos1 = q_offset + qr1;
    const bool causal = (flags & Q4_FLAG_CAUSAL) != 0;

    const int n_kv_blks = (S + TK - 1) / TK;
    const int mask_words = (n_kv_blks + 31) / 32;
    const float scale_log2 = scale * LOG2E;

    for (int kb = 0; kb < n_kv_blks; ++kb) {
        const int k0 = kb * TK;
        if (causal && k0 > q_offset + q0 + UQ - 1) break;
        if (block_mask) {
            const uint32_t mw = block_mask[static_cast<size_t>(q_grp) * mask_words + (kb >> 5)];
            if (!((mw >> (kb & 31)) & 1u)) continue;
        }

        // Load K[k0..k0+63, hkv, 0..255] into KV_s
        for (int i = tid; i < TK * 32; i += 128) {
            const int kr = i >> 5;
            const int d8 = (i & 31) * 8;
            if (k0 + kr < S) {
                *reinterpret_cast<uint4*>(&KV_s[kr][d8]) =
                    *reinterpret_cast<const uint4*>(k + (static_cast<size_t>(k0 + kr) * nkv + hkv) * HD + d8);
            } else {
                *reinterpret_cast<uint4*>(&KV_s[kr][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Compute S_tile[16 x 64] = Q_s[v_base..+15] @ K^T via BF16 MMA
        // (Both d_half=0 and d_half=1 compute the same S_tile for their 16 rows -> zero cross-warp sync!)
        float s_acc[8][4];  // 16 rows x 64 cols (8 tiles of n=8)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s_acc[j][e] = 0.0f;

        const int r_ld = v_base + (lane & 15);
        const int c_ld = (lane >> 4) * 8;
        for (int dd = 0; dd < HD; dd += 16) {
            uint32_t af[4];
            ldmatrix4(af, &Q_s[r_ld][dd + c_ld]);
#pragma unroll
            for (int j16 = 0; j16 < 4; ++j16) {
                uint32_t bk[4];
                ldmatrix4(bk, &KV_s[j16 * 16 + (lane & 15)][dd + c_ld]);
                const uint32_t b0[2] = {bk[0], bk[2]};
                const uint32_t b1[2] = {bk[1], bk[3]};
                mma_bf16_m16n8k16(s_acc[j16 * 2 + 0], af, b0);
                mma_bf16_m16n8k16(s_acc[j16 * 2 + 1], af, b1);
            }
        }

        // Apply causal mask + online softmax in registers (single-cycle ex2.approx.ftz.f32!)
        float tile_m0 = m_row[0], tile_m1 = m_row[1];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kc0 = k0 + j * 8 + 2 * t;
            const int kc1 = kc0 + 1;
            const bool ok00 = (kc0 < S) && (!causal || kc0 <= qpos0);
            const bool ok01 = (kc1 < S) && (!causal || kc1 <= qpos0);
            const bool ok10 = (kc0 < S) && (!causal || kc0 <= qpos1);
            const bool ok11 = (kc1 < S) && (!causal || kc1 <= qpos1);
            s_acc[j][0] = ok00 ? (s_acc[j][0] * scale_log2) : -INFINITY;
            s_acc[j][1] = ok01 ? (s_acc[j][1] * scale_log2) : -INFINITY;
            s_acc[j][2] = ok10 ? (s_acc[j][2] * scale_log2) : -INFINITY;
            s_acc[j][3] = ok11 ? (s_acc[j][3] * scale_log2) : -INFINITY;
            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[j][0], s_acc[j][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[j][2], s_acc[j][3]));
        }
        // Reduce max across t=0..3 (4 lanes own one row)
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));

        const float alpha0 = (l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - tile_m0) : 0.0f;
        const float alpha1 = (l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - tile_m1) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
            o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
        }
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t p_bf16[4][4];  // 4 k16 chunks of P[16 x 64] packed as BF16 MMA A-fragments!
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            const float p00 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][0] - tile_m0) : 0.0f;
            const float p01 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][1] - tile_m0) : 0.0f;
            const float p02 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][0] - tile_m0) : 0.0f;
            const float p03 = (tile_m0 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][1] - tile_m0) : 0.0f;
            const float p10 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][2] - tile_m1) : 0.0f;
            const float p11 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 0][3] - tile_m1) : 0.0f;
            const float p12 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][2] - tile_m1) : 0.0f;
            const float p13 = (tile_m1 > -1e30f) ? ex2_approx_f32(s_acc[k16 * 2 + 1][3] - tile_m1) : 0.0f;
            sum0 += p00 + p01 + p02 + p03;
            sum1 += p10 + p11 + p12 + p13;
            const __nv_bfloat162 a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 a2 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 a3 = __floats2bfloat162_rn(p12, p13);
            p_bf16[k16][0] = *reinterpret_cast<const uint32_t*>(&a0);
            p_bf16[k16][1] = *reinterpret_cast<const uint32_t*>(&a1);
            p_bf16[k16][2] = *reinterpret_cast<const uint32_t*>(&a2);
            p_bf16[k16][3] = *reinterpret_cast<const uint32_t*>(&a3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        l_row[0] = l_row[0] * alpha0 + sum0;
        l_row[1] = l_row[1] * alpha1 + sum1;
        m_row[0] = tile_m0;
        m_row[1] = tile_m1;

        __syncthreads();
        // Load V[k0..k0+63, hkv, 0..255] into KV_s (reuse SMEM, VS_STRIDE=264 -> 0 bank conflicts!)
        for (int i = tid; i < TK * 32; i += 128) {
            const int kr = i >> 5;
            const int d8 = (i & 31) * 8;
            if (k0 + kr < S) {
                *reinterpret_cast<uint4*>(&KV_s[kr][d8]) =
                    *reinterpret_cast<const uint4*>(v + (static_cast<size_t>(k0 + kr) * nkv + hkv) * HD + d8);
            } else {
                *reinterpret_cast<uint4*>(&KV_s[kr][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Accumulate O += P @ V via BF16 MMA + ldmatrix.m8n8.x4.trans (2 n8 tiles per ldmatrix!)
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            const int rb = k16 * 16 + (lane & 15);
#pragma unroll
            for (int j16 = 0; j16 < 8; ++j16) {
                uint32_t bv[4];
                ldmatrix4_trans(bv, &KV_s[rb][d_half + j16 * 16 + c_ld]);
                const uint32_t b0[2] = {bv[0], bv[1]};
                const uint32_t b1[2] = {bv[2], bv[3]};
                mma_bf16_m16n8k16(o_acc[j16 * 2 + 0], p_bf16[k16], b0);
                mma_bf16_m16n8k16(o_acc[j16 * 2 + 1], p_bf16[k16], b1);
            }
        }
        __syncthreads();
    }

    // Write final normalized + optional sigmoid-gated outputs
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const int hq0 = hkv * group + ((v_base + g) & 7);
    const int hq1 = hkv * group + ((v_base + g + 8) & 7);

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int dc = d_half + j * 8 + 2 * t;
        if (qr0 < T) {
            float v0 = o_acc[j][0] * inv0, v1 = o_acc[j][1] * inv0;
            const size_t off0 = (static_cast<size_t>(qr0) * nq + hq0) * HD + dc;
            if (q_gate) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + off0));
                v0 *= sigmoid_f32(gf.x); v1 *= sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(y_out + off0) = *reinterpret_cast<const uint32_t*>(&p);
        }
        if (qr1 < T) {
            float v0 = o_acc[j][2] * inv1, v1 = o_acc[j][3] * inv1;
            const size_t off1 = (static_cast<size_t>(qr1) * nq + hq1) * HD + dc;
            if (q_gate) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_gate + off1));
                v0 *= sigmoid_f32(gf.x); v1 *= sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(y_out + off1) = *reinterpret_cast<const uint32_t*>(&p);
        }
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 6C. Essential Glue Kernels (RMSNorm, QK-Norm+RoPE, Embed Gather, Argmax)
// ============================================================================

__global__ void __launch_bounds__(256)
k_rmsnorm(const __nv_bfloat16* __restrict__ x, const void* __restrict__ w, __nv_bfloat16* __restrict__ y,
          int m, int d, int w_dtype, float eps) {
    pdl_wait();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    float ss = 0.0f;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * d;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        float v[4];
        load4_typed(xr, Q4_DTYPE_BF16, i, v);
        ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = ws[0];
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * d;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        float v[4], wv[4];
        load4_typed(xr, Q4_DTYPE_BF16, i, v);
        load4_typed(w, w_dtype, i, wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * inv * wv[j];
        store4_typed(yr, Q4_DTYPE_BF16, i, v);
    }
    pdl_launch();
}

__global__ void __launch_bounds__(128)
k_qk_norm_rope(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
               const __nv_bfloat16* __restrict__ q_nw, const __nv_bfloat16* __restrict__ k_nw,
               const int32_t* __restrict__ positions, int m, int nq, int nkv, int hd,
               int rope_dim, float rope_theta, float eps) {
    pdl_wait();
    const int head_idx = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= m || head_idx >= (nq + nkv)) return;

    const bool is_k = (head_idx >= nq);
    const int h = is_k ? (head_idx - nq) : head_idx;
    __nv_bfloat16* ptr = (is_k ? k : q) + (static_cast<size_t>(row) * (is_k ? nkv : nq) + h) * hd;
    const __nv_bfloat16* nw = is_k ? k_nw : q_nw;
    const int tid = static_cast<int>(threadIdx.x);  // 128 threads -> 2 elements/thread for hd=256!
    const int warp = tid >> 5, lane = tid & 31;

    const float v0 = __bfloat162float(ptr[2 * tid]);
    const float v1 = __bfloat162float(ptr[2 * tid + 1]);
    float ss = v0 * v0 + v1 * v1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float ws[4];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / static_cast<float>(hd) + eps);

    float x0 = v0 * inv * __bfloat162float(nw[2 * tid]);
    float x1 = v1 * inv * __bfloat162float(nw[2 * tid + 1]);

    // Apply partial interleaved RoPE on dims [0, rope_dim)
    if (2 * tid < rope_dim) {
        const float pos = static_cast<float>(positions[row]);
        const float freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(rope_dim));
        const float ang = pos * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        x0 = r0; x1 = r1;
    }
    ptr[2 * tid]     = __float2bfloat16_rn(x0);
    ptr[2 * tid + 1] = __float2bfloat16_rn(x1);
    pdl_launch();
}

__global__ void __launch_bounds__(256)
k_embed_gather(const __nv_bfloat16* __restrict__ table, const int32_t* __restrict__ ids,
               __nv_bfloat16* __restrict__ y, int m, int d, int vocab) {
    pdl_wait();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = ids[row];
    if (tok < 0 || tok >= vocab) return;
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<size_t>(tok) * d);
    uint4* dst = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * d);
    for (int i = tid; i < (d >> 3); i += 256) dst[i] = src[i];
    pdl_launch();
}

__global__ void __launch_bounds__(256)
k_argmax_bf16(const __nv_bfloat16* __restrict__ logits, int32_t* __restrict__ out_tok,
              float* __restrict__ out_sc, int m, int v) {
    pdl_wait();
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    const __nv_bfloat16* lr = logits + static_cast<size_t>(row) * v;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid * 4; i < v; i += 256 * 4) {
        if (i + 3 < v) {
            float vals[4];
            load4_typed(lr, Q4_DTYPE_BF16, i, vals);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (vals[j] > bv || (vals[j] == bv && (i + j) < bi)) { bv = vals[j]; bi = i + j; }
            }
        } else {
            for (int j = i; j < v; ++j) {
                const float val = __bfloat162float(lr[j]);
                if (val > bv || (val == bv && j < bi)) { bv = val; bi = j; }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float wv[8];
    __shared__ int wi[8];
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? wv[lane] : -INFINITY;
        bi = (lane < 8) ? wi[lane] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            out_tok[row] = bi;
            if (out_sc) out_sc[row] = bv;
        }
    }
    pdl_launch();
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_attn_decode_gqa(const Q4AttnDecodeDesc* d, Q4Stream stream) {
    if (!d || !d->q || !d->k_cache || !d->v_cache || !d->page_table || !d->y) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->seq_len <= 0 || d->hd != 256 || d->nq <= 0 || d->nkv <= 0) return Q4_ERR_INVALID_ARG;

    if (d->m <= 32 && d->nq == 16 && d->nkv == 2 && (d->page_size & 15) == 0 && d->seq_len >= 1) {
        const int num_tiles = (d->seq_len + 15) / 16;
        const int max_splits = (num_tiles >= 256) ? 48 : ((num_tiles >= 24) ? 24 : (num_tiles > 0 ? num_tiles : 1));
        if (d->m == 1) {
            // Exact 1 wave (48 CTAs) up to S=4096; 2 waves (96 CTAs) at S>=4096 with L2::evict_first!
            const dim3 grid(2, static_cast<unsigned>(max_splits), 1);
            return launch_kernel(k_attn_decode_gqa_splitkv<true>, grid, dim3(256), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                                 static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                 static_cast<const int32_t*>(d->page_table), static_cast<__nv_bfloat16*>(d->y),
                                 1, d->seq_len, d->page_size, max_splits, d->scale, d->flags);
        }
        if (d->m <= 16) {
            const dim3 grid(2, static_cast<unsigned>(max_splits), static_cast<unsigned>((d->m + 1) / 2));
            return launch_kernel(k_attn_decode_gqa_splitkv_mrow<2>, grid, dim3(256), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                                 static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                 static_cast<const int32_t*>(d->page_table), static_cast<__nv_bfloat16*>(d->y),
                                 d->m, d->seq_len, d->page_size, max_splits, d->scale, d->flags);
        }
        const dim3 grid(2, static_cast<unsigned>(max_splits), static_cast<unsigned>((d->m + 3) / 4));
        return launch_kernel(k_attn_decode_gqa_splitkv_mrow<4>, grid, dim3(256), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                             static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                             static_cast<const int32_t*>(d->page_table), static_cast<__nv_bfloat16*>(d->y),
                             d->m, d->seq_len, d->page_size, max_splits, d->scale, d->flags);
    }

    const dim3 grid(static_cast<unsigned>(d->nq), static_cast<unsigned>(d->m), 1);
    return launch_kernel(k_attn_decode_gqa, grid, dim3(512), 0, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                         static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                         static_cast<const int32_t*>(d->page_table), static_cast<__nv_bfloat16*>(d->y),
                         d->m, d->seq_len, d->page_size, d->nq, d->nkv, d->hd, d->scale, d->flags);
}

int32_t q4_attn_prefill_union4(const Q4AttnUnion4Desc* d, Q4Stream stream) {
    if (!d || !d->q || !d->k || !d->v || !d->y) return Q4_ERR_INVALID_ARG;
    if (d->t <= 0 || d->s <= 0 || d->hd != 256 || d->nq <= 0 || d->nkv <= 0) return Q4_ERR_INVALID_ARG;

    if (d->nq == 16 && d->nkv == 2 && d->block_mask == nullptr) {
        constexpr size_t smem = 98304;  // 96 KiB exact (XOR-swizzled Q_s + K_s + V_s)
        if (d->t >= 1024) {
            // BM=128 (UQ=16), BN=32, 8 warps (256t): 2 warps/sub-core, 2x K/V reuse, 0 P_s roundtrip!
            const dim3 grid(static_cast<unsigned>((d->t + 15) / 16), static_cast<unsigned>(d->nkv), 1);
            return launch_kernel(k_attn_prefill_fa2<16, 32>, grid, dim3(256), smem, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                                 static_cast<const __nv_bfloat16*>(d->k), static_cast<const __nv_bfloat16*>(d->v),
                                 static_cast<__nv_bfloat16*>(d->y),
                                 d->t, d->s, d->q_offset, d->nq, d->nkv, d->hd, d->scale, d->flags);
        }
        // Small T (< 1024): BM=64 (UQ=8), BN=64, 4 warps (128t) for higher grid count!
        const dim3 grid(static_cast<unsigned>((d->t + 7) / 8), static_cast<unsigned>(d->nkv), 1);
        return launch_kernel(k_attn_prefill_fa2<8, 64>, grid, dim3(128), smem, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                             static_cast<const __nv_bfloat16*>(d->k), static_cast<const __nv_bfloat16*>(d->v),
                             static_cast<__nv_bfloat16*>(d->y),
                             d->t, d->s, d->q_offset, d->nq, d->nkv, d->hd, d->scale, d->flags);
    }

    const dim3 grid(static_cast<unsigned>((d->t + 3) / 4), static_cast<unsigned>(d->nkv), 1);
    constexpr size_t smem = 16384 + 64 * 264 * sizeof(__nv_bfloat16);  // 50,176 B
    return launch_kernel(k_attn_prefill_union4, grid, dim3(128), smem, stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                         static_cast<const __nv_bfloat16*>(d->k), static_cast<const __nv_bfloat16*>(d->v),
                         static_cast<const uint32_t*>(d->block_mask), static_cast<__nv_bfloat16*>(d->y),
                         d->t, d->s, d->q_offset, d->nq, d->nkv, d->hd, d->scale, d->flags);
}

int32_t q4_rmsnorm(const void* x, const void* w, void* y,
                   int32_t m, int32_t d, int32_t w_dtype, float eps,
                   uint32_t flags, Q4Stream stream) {
    if (!x || !w || !y || m <= 0 || d <= 0 || (d & 3)) return Q4_ERR_INVALID_ARG;
    return launch_kernel(k_rmsnorm, dim3(static_cast<unsigned>(m)), dim3(256), 0, stream, flags,
                         static_cast<const __nv_bfloat16*>(x), w, static_cast<__nv_bfloat16*>(y),
                         m, d, w_dtype, eps);
}

int32_t q4_qk_norm_rope(void* q, void* k, const void* q_norm_w, const void* k_norm_w,
                        const void* positions, int32_t m, int32_t nq, int32_t nkv,
                        int32_t hd, int32_t rope_dim, float rope_theta, float eps,
                        uint32_t flags, Q4Stream stream) {
    if (!q || !k || !q_norm_w || !k_norm_w || !positions || m <= 0 || hd != 256) return Q4_ERR_INVALID_ARG;
    const dim3 grid(static_cast<unsigned>(nq + nkv), static_cast<unsigned>(m), 1);
    return launch_kernel(k_qk_norm_rope, grid, dim3(128), 0, stream, flags,
                         static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
                         static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
                         static_cast<const int32_t*>(positions), m, nq, nkv, hd, rope_dim, rope_theta, eps);
}

int32_t q4_embed_gather(const void* table_bf16, const void* token_ids_i32, void* y_bf16,
                        int32_t m, int32_t d, int32_t vocab_size,
                        uint32_t flags, Q4Stream stream) {
    if (!table_bf16 || !token_ids_i32 || !y_bf16 || m <= 0 || d <= 0 || (d & 7)) return Q4_ERR_INVALID_ARG;
    return launch_kernel(k_embed_gather, dim3(static_cast<unsigned>(m)), dim3(256), 0, stream, flags,
                         static_cast<const __nv_bfloat16*>(table_bf16), static_cast<const int32_t*>(token_ids_i32),
                         static_cast<__nv_bfloat16*>(y_bf16), m, d, vocab_size);
}

int32_t q4_argmax_bf16(const void* logits_bf16, void* out_tokens_i32, void* out_scores_f32,
                       int32_t m, int32_t v, uint32_t flags, Q4Stream stream) {
    if (!logits_bf16 || !out_tokens_i32 || m <= 0 || v <= 0) return Q4_ERR_INVALID_ARG;
    return launch_kernel(k_argmax_bf16, dim3(static_cast<unsigned>(m)), dim3(256), 0, stream, flags,
                         static_cast<const __nv_bfloat16*>(logits_bf16),
                         static_cast<int32_t*>(out_tokens_i32), static_cast<float*>(out_scores_f32), m, v);
}

}  // extern "C"
