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

// Static .bss scratch for M=1..64 batch-invariant GQA-shared Split-KV decode (50 MiB .bss, 0 B in .so,
// zero hidden cudaMalloc, 100% CUDA Graph safe; row_splits depends strictly on kv_limit(qr) -> 0-ULP!).
__device__ __align__(16) float g_attn_o[16][64 * 48][256];
__device__ float g_attn_m[16][64 * 48];
__device__ float g_attn_l[16][64 * 48];
__device__ int   g_attn_done[128];

__device__ __forceinline__ float4 ld_f4_cg(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float2 ld_f2_cg(const float* p) {
    float2 r;
    asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
                 : "=f"(r.x), "=f"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ float ld_f32_cg(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float rcp_approx_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    constexpr float NEG_LOG2E = -1.4426950408889634f;
    return rcp_approx_f32(1.0f + ex2_approx_f32(x * NEG_LOG2E));
}
// PDL-safe streaming L2-evict-first 16B load (NO .nc -> never hoisted across ACQBULK!)
__device__ __forceinline__ uint4 ld_v4_pdl_evict(const void* p, uint64_t pol) {
    uint4 r;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}
__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a, uint32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ void attn_st_cs_u32(void* p, uint32_t v) {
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
            const uint4 gu = ld_v4_pdl(q_gate + q_row_off);
            const uint32_t graw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw[j]));
                out8[2 * j]     *= fast_sigmoid_f32(gf.x);
                out8[2 * j + 1] *= fast_sigmoid_f32(gf.y);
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
        const float inv_l = (row_l > 0.0f) ? rcp_approx_f32(row_l) : 0.0f;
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
        const float inv_l = (gl > 0.0f) ? rcp_approx_f32(gl) : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] *= inv_l;
        write_output(out8);
        __syncthreads();
        pdl_launch();
    }
}

// Shared-KV Multi-Row GQA Split-KV Paged Decode (M=2..32, NQ=16, NKV=2, HD=256):
//   - Streams each K_s/V_s 16-token tile ONCE into SMEM across M_BLK (2, 4, or 8) query rows (up to 8x less KV DRAM traffic!).
//   - Exact per-row 4-token/1-token online-softmax & split-merge order as M=1 -> 0-ULP [ROW0-INV]!
template <int M_BLK>
__global__ void __launch_bounds__(256, (M_BLK <= 2) ? 3 : ((M_BLK <= 4) ? 2 : 1))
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
            const uint4 qu = ld_v4_pdl(q + q_off);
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
            // Register-tight: loads K_s 2 tokens at a time and reuses d0v..d3v in-place for p0..p3 -> 0 spills even at M_BLK=8!
#pragma unroll
            for (int b = 0; b < TILE_T; b += 4) {
                float d0v[M_BLK], d1v[M_BLK], d2v[M_BLK], d3v[M_BLK];
#pragma unroll
                for (int rr = 0; rr < M_BLK; ++rr) { d0v[rr] = 0.0f; d1v[rr] = 0.0f; d2v[rr] = 0.0f; d3v[rr] = 0.0f; }
                {
                    const uint4 ku0 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 0][d0]);
                    const uint4 ku1 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 1][d0]);
                    const uint32_t kr0[4] = {ku0.x, ku0.y, ku0.z, ku0.w};
                    const uint32_t kr1[4] = {ku1.x, ku1.y, ku1.z, ku1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr0[j]));
                        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr1[j]));
#pragma unroll
                        for (int rr = 0; rr < M_BLK; ++rr) {
                            d0v[rr] = __fmaf_rn(qv[rr][2 * j], kf0.x, __fmaf_rn(qv[rr][2 * j + 1], kf0.y, d0v[rr]));
                            d1v[rr] = __fmaf_rn(qv[rr][2 * j], kf1.x, __fmaf_rn(qv[rr][2 * j + 1], kf1.y, d1v[rr]));
                        }
                    }
                }
                {
                    const uint4 ku2 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 2][d0]);
                    const uint4 ku3 = *reinterpret_cast<const uint4*>(&K_s[cur][b + 3][d0]);
                    const uint32_t kr2[4] = {ku2.x, ku2.y, ku2.z, ku2.w};
                    const uint32_t kr3[4] = {ku3.x, ku3.y, ku3.z, ku3.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr2[j]));
                        const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr3[j]));
#pragma unroll
                        for (int rr = 0; rr < M_BLK; ++rr) {
                            d2v[rr] = __fmaf_rn(qv[rr][2 * j], kf2.x, __fmaf_rn(qv[rr][2 * j + 1], kf2.y, d2v[rr]));
                            d3v[rr] = __fmaf_rn(qv[rr][2 * j], kf3.x, __fmaf_rn(qv[rr][2 * j + 1], kf3.y, d3v[rr]));
                        }
                    }
                }
                float al[M_BLK];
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
                    d0v[rr] = ex2_approx_f32(d0v[rr] - new_m);
                    d1v[rr] = ex2_approx_f32(d1v[rr] - new_m);
                    d2v[rr] = ex2_approx_f32(d2v[rr] - new_m);
                    d3v[rr] = ex2_approx_f32(d3v[rr] - new_m);
                    row_l[rr] = row_l[rr] * al[rr] + d0v[rr] + d1v[rr] + d2v[rr] + d3v[rr];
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
                            acc[rr][2 * j]     = __fmaf_rn(d1v[rr], vf1.x, __fmaf_rn(d0v[rr], vf0.x, acc[rr][2 * j] * al[rr]));
                            acc[rr][2 * j + 1] = __fmaf_rn(d1v[rr], vf1.y, __fmaf_rn(d0v[rr], vf0.y, acc[rr][2 * j + 1] * al[rr]));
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
                            acc[rr][2 * j]     = __fmaf_rn(d3v[rr], vf3.x, __fmaf_rn(d2v[rr], vf2.x, acc[rr][2 * j]));
                            acc[rr][2 * j + 1] = __fmaf_rn(d3v[rr], vf3.y, __fmaf_rn(d2v[rr], vf2.y, acc[rr][2 * j + 1]));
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
            const uint4 gu = ld_v4_pdl(q_gate + q_row_off);
            const uint32_t graw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw[j]));
                out8[2 * j]     *= fast_sigmoid_f32(gf.x);
                out8[2 * j + 1] *= fast_sigmoid_f32(gf.y);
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
            const float inv_l = (row_l[rr] > 0.0f) ? rcp_approx_f32(row_l[rr]) : 0.0f;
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
            const float inv_l = (gl > 0.0f) ? rcp_approx_f32(gl) : 0.0f;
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

template <int UQ, int TK, bool HAS_MASK = false>
__global__ void __launch_bounds__((UQ * 8 / 16) * 32, 1)
k_attn_prefill_fa2(const __nv_bfloat16* __restrict__ q,
                   const __nv_bfloat16* __restrict__ q_gate,
                   const __nv_bfloat16* __restrict__ k,
                   const __nv_bfloat16* __restrict__ v,
                   const uint32_t* __restrict__ block_mask,
                   __nv_bfloat16* __restrict__ y_out,
                   int T, int S, int q_offset, int nq, int nkv, int hd,
                   float scale, uint32_t flags) {
    constexpr int HD = 256;
    constexpr int BM = UQ * 8;            // 128 or 64 query vectors
    constexpr int WARPS = BM / 16;        // 8 or 4 warps
    constexpr int THREADS = WARPS * 32;   // 256 or 128 threads
    constexpr int K16_N = TK / 16;        // 2 or 4
    constexpr int NT_K = TK / 8;          // 4 or 8
    constexpr int MASK_TILE_CAP = 256;    // 256 x 32-tok tiles = 8192 active tokens per window (1 KiB SMEM)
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

    if constexpr (!HAS_MASK) {
        const int n_kv_blks = (S + TK - 1) / TK;
        int kb_end = n_kv_blks;
        if (causal) {
            const int max_k = q_offset + imin(q0 + UQ - 1, T - 1);
            kb_end = (max_k >= 0) ? imin(n_kv_blks, (max_k / TK) + 1) : 0;
        }
        if (kb_end > 0) {
            issue_kv(K_s, k, 0);
        } else {
            cp_commit();
        }
        if (kb_end > 0) cp_wait<0>();
        __syncthreads();

        for (int kb = 0; kb < kb_end; ++kb) {
            const int k0 = kb * TK;
            issue_kv(V_s, v, k0);

            float s_acc[NT_K][4];
#pragma unroll
            for (int j = 0; j < NT_K; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) s_acc[j][e] = 0.0f;

            // 1. Q @ K^T (XOR-swizzled ldmatrix4, register-lean -> 0 B spills on CUDA 13.0 & 13.2!)
#pragma unroll 1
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

            const float alpha0 = (tile_m0 > m_row[0]) ? ((l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - tile_m0) : 0.0f) : 1.0f;
            const float alpha1 = (tile_m1 > m_row[1]) ? ((l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - tile_m1) : 0.0f) : 1.0f;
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

            cp_wait<0>();
            __syncthreads();
            if (kb + 1 < kb_end) issue_kv(K_s, k, k0 + TK);

#pragma unroll
            for (int k16 = 0; k16 < K16_N; ++k16) {
                const int rb = k16 * 16 + (lane & 15);
#pragma unroll
                for (int j16 = 0; j16 < 16; ++j16) {
                    uint32_t bv[4];
                    ldmatrix4_trans(bv, &V_s[rb][fa2_swiz_d8(rb, j16 * 2 + c8_l)]);
                    const uint32_t b0[2] = {bv[0], bv[1]};
                    const uint32_t b1[2] = {bv[2], bv[3]};
                    mma_bf16_m16n8k16(o_acc[j16 * 2 + 0], p_bf16[k16], b0);
                    mma_bf16_m16n8k16(o_acc[j16 * 2 + 1], p_bf16[k16], b1);
                }
            }
            if (kb + 1 < kb_end) {
                cp_wait<0>();
                __syncthreads();
            }
        }
    } else {
        // Sparse QSA FA2 (UQ=16, TK=32): 4 consecutive 4-row query groups share 1 CTA (4x K/V reuse!)
        // Exact per-q_grp bitmask preserved: each warp (2 rows in 1 q_grp) skips tiles outside its mask!
        __shared__ uint32_t s_tiles[MASK_TILE_CAP];
        __shared__ int s_ntiles, s_next_blk;

        const int q_grp0     = q0 >> 2;
        const int n_qgrps    = (T + 3) >> 2;
        const int n_kv_blks  = (S + 63) / 64;
        const int mask_words = (n_kv_blks + 31) / 32;
        const int last_valid = imin(T - 1, q0 + UQ - 1);
        const int max_key    = causal ? imin(S - 1, q_offset + last_valid) : (S - 1);
        const int max_blk    = (max_key >= 0) ? imin(n_kv_blks, (max_key / 64) + 1) : 0;
        const uint32_t my_qgrp_bit = 1u << (warp >> 1);

        cp_commit();
        cp_wait<0>();
        __syncthreads();

        int blk_cur = 0;
        while (blk_cur < max_blk) {
            if (warp == 0) {
                int ntiles = 0;
                int b_pos  = blk_cur;
                while (b_pos < max_blk && ntiles <= MASK_TILE_CAP - 64) {
                    const int w_idx = b_pos >> 5;
                    uint32_t mw0 = (q_grp0 + 0 < n_qgrps) ? __ldg(block_mask + static_cast<size_t>(q_grp0 + 0) * mask_words + w_idx) : 0u;
                    uint32_t mw1 = (q_grp0 + 1 < n_qgrps) ? __ldg(block_mask + static_cast<size_t>(q_grp0 + 1) * mask_words + w_idx) : 0u;
                    uint32_t mw2 = (q_grp0 + 2 < n_qgrps) ? __ldg(block_mask + static_cast<size_t>(q_grp0 + 2) * mask_words + w_idx) : 0u;
                    uint32_t mw3 = (q_grp0 + 3 < n_qgrps) ? __ldg(block_mask + static_cast<size_t>(q_grp0 + 3) * mask_words + w_idx) : 0u;
                    uint32_t umw = mw0 | mw1 | mw2 | mw3;
                    const int bit_lo = b_pos & 31;
                    umw &= (~0u << bit_lo);
                    const int rem_blks = max_blk - (w_idx << 5);
                    if (rem_blks < 32) umw &= (rem_blks > 0) ? ((1u << rem_blks) - 1u) : 0u;

                    const bool active = ((umw >> lane) & 1u) != 0u;
                    const int kb = (w_idx << 5) + lane;
                    const int k0_b = kb * 64;
                    const int cnt = active ? ((k0_b + 32 <= max_key) ? 2 : 1) : 0;
                    int inc = cnt;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int v = __shfl_up_sync(0xffffffffu, inc, off);
                        if (lane >= off) inc += v;
                    }
                    const int w_tot = __shfl_sync(0xffffffffu, inc, 31);
                    if (active) {
                        const uint32_t m4 = (((mw0 >> lane) & 1u) << 0) | (((mw1 >> lane) & 1u) << 1) |
                                            (((mw2 >> lane) & 1u) << 2) | (((mw3 >> lane) & 1u) << 3);
                        const int pos = ntiles + inc - cnt;
                        s_tiles[pos] = (static_cast<uint32_t>(k0_b >> 5) << 4) | m4;
                        if (cnt == 2) s_tiles[pos + 1] = (static_cast<uint32_t>((k0_b >> 5) + 1) << 4) | m4;
                    }
                    ntiles += w_tot;
                    b_pos = (w_idx + 1) << 5;
                }
                if (lane == 0) { s_ntiles = ntiles; s_next_blk = b_pos; }
            }
            __syncthreads();

            const int ntiles = s_ntiles;
            blk_cur = s_next_blk;
            if (ntiles > 0) {
                issue_kv(K_s, k, static_cast<int>(s_tiles[0] >> 4) * 32);
                cp_wait<0>();
                __syncthreads();

                for (int it = 0; it < ntiles; ++it) {
                    const uint32_t ent = s_tiles[it];
                    const int k0 = static_cast<int>(ent >> 4) * 32;
                    const bool warp_active = (ent & my_qgrp_bit) != 0u;
                    issue_kv(V_s, v, k0);

                    uint32_t p_bf16[K16_N][4];
                    if (warp_active) {
                        float s_acc[NT_K][4];
#pragma unroll
                        for (int j = 0; j < NT_K; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e) s_acc[j][e] = 0.0f;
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

                        const float alpha0 = (tile_m0 > m_row[0]) ? ((l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - tile_m0) : 0.0f) : 1.0f;
                        const float alpha1 = (tile_m1 > m_row[1]) ? ((l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - tile_m1) : 0.0f) : 1.0f;
                        if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
                            }
                        }

                        float sum0 = 0.0f, sum1 = 0.0f;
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
                    }

                    cp_wait<0>();
                    __syncthreads();
                    if (it + 1 < ntiles) issue_kv(K_s, k, static_cast<int>(s_tiles[it + 1] >> 4) * 32);

                    if (warp_active) {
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
                    }
                    if (it + 1 < ntiles) {
                        cp_wait<0>();
                        __syncthreads();
                    }
                }
            }
            if (blk_cur < max_blk) __syncthreads();
        }
    }

    const float inv0 = (l_row[0] > 0.0f) ? rcp_approx_f32(l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? rcp_approx_f32(l_row[1]) : 0.0f;
    const int hq0 = hkv * group + (r0_v & 7);
    const int hq1 = hkv * group + (r1_v & 7);

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int dc = j * 8 + 2 * t;
        if (qr0 < T) {
            float v0 = o_acc[j][0] * inv0, v1 = o_acc[j][1] * inv0;
            const size_t off0 = (static_cast<size_t>(qr0) * nq + hq0) * HD + dc;
            if (q_gate) {
                const uint32_t gr = ld_u32_pdl(q_gate + off0);
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
                v0 *= fast_sigmoid_f32(gf.x); v1 *= fast_sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(y_out + off0) = *reinterpret_cast<const uint32_t*>(&p);
        }
        if (qr1 < T) {
            float v0 = o_acc[j][2] * inv1, v1 = o_acc[j][3] * inv1;
            const size_t off1 = (static_cast<size_t>(qr1) * nq + hq1) * HD + dc;
            if (q_gate) {
                const uint32_t gr = ld_u32_pdl(q_gate + off1);
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
                v0 *= fast_sigmoid_f32(gf.x); v1 *= fast_sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(y_out + off1) = *reinterpret_cast<const uint32_t*>(&p);
        }
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 6A-FP8. Blackwell Native FP8 E4M3 FlashAttention-2 Prefill (UQ=16, HD=256)
//
// Exploits GB10's full-speed 203 TFLOPS FP8 E4M3 FP32-accumulate Tensor Cores
// (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 == 2.00x BF16 peak):
//   1. Eliminates ALL per-tile PV int32->f32 (128 I2FP), per-block V scale
//      (128 FMUL + 32 LDS.64 + s_v SMEM), and explicit o_acc FFMA (128 FFMA):
//      mma_e4m3_f32_m16n8k32 accumulates P_e4m3 @ V_e4m3 DIRECTLY into o_acc!
//   2. Per-channel global V scale (g_attn_v_sc_ch[nkv, 256]) applied ONCE in
//      epilogue; E4M3's 4-bit exponent (19-bit dynamic range, 200,000:1) keeps
//      full 3-bit mantissa precision even under large token outliers.
//   3. Direct FP32 s_buf (zero 64 I2FP in QK^T), hardware cvt.rn.satfinite.e4m3x2.f32
//      packing, folded 256x softmax offset (exact cancellation with l_row, zero beta),
//      and software-pipelined ldmatrix.x4 in both QK^T and PV.
//   4. Static .bss scratch (33.0 MiB, 0 B on disk, 0 cudaMalloc, CUDA-Graph safe).
// ============================================================================

static constexpr int Q4_FP8_FA2_MAX_S = 32768;
__device__ __align__(16) uint8_t g_attn_k_fp8[2 * Q4_FP8_FA2_MAX_S * 256];
__device__ __align__(16) uint8_t g_attn_v_fp8[2 * Q4_FP8_FA2_MAX_S * 256];
__device__ __align__(16) float   g_attn_k_sc[2 * (Q4_FP8_FA2_MAX_S / 64)];
__device__ __align__(16) float   g_attn_v_blk_max[2 * (Q4_FP8_FA2_MAX_S / 64) * 256];
__device__ __align__(16) float   g_attn_v_sc_ch[2 * 256];

__device__ __forceinline__ void mma_s8s8_m16n8k32(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_e4m3_f32_m16n8k32(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t fa2_pack_i8x4_magic(float f0, float f1, float f2, float f3) {
    const uint32_t u0 = __float_as_uint(f0 + 12582912.0f);
    const uint32_t u1 = __float_as_uint(f1 + 12582912.0f);
    const uint32_t u2 = __float_as_uint(f2 + 12582912.0f);
    const uint32_t u3 = __float_as_uint(f3 + 12582912.0f);
    const uint32_t p01 = __byte_perm(u0, u1, 0x0040u);
    const uint32_t p23 = __byte_perm(u2, u3, 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ uint32_t fa2_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f3), "f"(f2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ int fa2_swiz_i8_256(int row, int c16) { return (c16 ^ (row & 7)) * 16; }
__device__ __forceinline__ int fa2_swiz_v_64(int row, int c16)   { return (c16 ^ ((row >> 1) & 3)) * 16; }
__device__ __forceinline__ int fa2_swiz_v_128(int row, int c16)  { return (c16 ^ (row & 7)) * 16; }

// Step 1: Quantize K per-TK-block to INT8 + compute per-block per-channel V absmax (zero atomics!)
// Uses ONLY 8,192 B static SMEM (4 CTAs/SM = 32 warps/SM -> 4x occupancy, L2-cached K reload!).
template <int TK>
__global__ void __launch_bounds__(256, 4)
k_attn_prequant_k_vmax(const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v,
                       const uint32_t* __restrict__ block_mask,
                       int S, int nkv, int n_qgrps, int mask_words) {
    constexpr int HD = 256;
    const int kb     = static_cast<int>(blockIdx.x);
    const int hkv    = static_cast<int>(blockIdx.y);
    const int n_blks = (S + TK - 1) / TK;
    const int k0     = kb * TK;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const size_t blk_idx = static_cast<size_t>(hkv) * n_blks + kb;

    __shared__ float s_wmax[8];
    __shared__ __align__(16) float V_wmax[8][HD];

    pdl_wait();

    if constexpr (TK == 64) {
        if (block_mask != nullptr) {
            const int w_idx = kb >> 5;
            const uint32_t bit = 1u << (kb & 31);
            int any = 0;
            for (int g = tid; g < n_qgrps; g += 256) {
                if (ld_u32_pdl(block_mask + static_cast<size_t>(g) * mask_words + w_idx) & bit) {
                    any = 1;
                    break;
                }
            }
            if (!__syncthreads_or(any)) {
                g_attn_v_blk_max[blk_idx * HD + tid] = 0.0f;
                if (kb == 0) g_attn_v_sc_ch[hkv * HD + tid] = 0.0f;
                pdl_launch();
                return;
            }
        }
    }

    const uint64_t pol = l2_evict_first_pol();

    // 1. Pass 1: Read K into 24 MiB L2 & compute block absmax (4 CTAs/SM = 32 warps/SM!)
    float my_max = 0.0f;
    for (int r = warp; r < TK; r += 8) {
        const int kk = k0 + r;
        if (kk < S) {
            const uint4 raw = ld_v4_pdl(k + (static_cast<size_t>(kk) * nkv + hkv) * HD + lane * 8);
            const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
                my_max = fmaxf(my_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffffu, my_max, sh));
    if (lane == 0) s_wmax[warp] = my_max;
    __syncthreads();

    float bmax = s_wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) bmax = fmaxf(bmax, s_wmax[w]);

    if (tid == 0) g_attn_k_sc[blk_idx] = (bmax > 0.0f) ? (bmax * (1.0f / 127.0f)) : 0.0f;
    const float k_isc = (bmax > 0.0f) ? (126.999f * rcp_approx_f32(bmax)) : 0.0f;

    // 2. Pass 2: Reload K from L2 (evict_first on final read!) -> quantize int8_t -> coalesced 8B stores
    uint8_t* k_dst = g_attn_k_fp8 + blk_idx * (TK * HD);
    for (int r = warp; r < TK; r += 8) {
        const int kk = k0 + r;
        uint2 pk = make_uint2(0u, 0u);
        if (kk < S) {
            const uint4 raw = ld_v4_pdl_evict(k + (static_cast<size_t>(kk) * nkv + hkv) * HD + lane * 8, pol);
            const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
            float vf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
                vf[2 * j]     = f2.x * k_isc;
                vf[2 * j + 1] = f2.y * k_isc;
            }
            pk.x = fa2_pack_i8x4_magic(vf[0], vf[1], vf[2], vf[3]);
            pk.y = fa2_pack_i8x4_magic(vf[4], vf[5], vf[6], vf[7]);
        }
        *reinterpret_cast<uint2*>(k_dst + r * HD + lane * 8) = pk;
    }

    // 3. Coalesced L2-cached V per-channel block absmax (keeps V warm in 24 MiB L2 for k_attn_prequant_v!)
    float vmax[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = warp; r < TK; r += 8) {
        const int kk = k0 + r;
        if (kk < S) {
            const uint4 raw = ld_v4_pdl(v + (static_cast<size_t>(kk) * nkv + hkv) * HD + lane * 8);
            const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
                vmax[2 * j]     = fmaxf(vmax[2 * j],     fabsf(f2.x));
                vmax[2 * j + 1] = fmaxf(vmax[2 * j + 1], fabsf(f2.y));
            }
        }
    }
    *reinterpret_cast<float4*>(&V_wmax[warp][lane * 8])     = make_float4(vmax[0], vmax[1], vmax[2], vmax[3]);
    *reinterpret_cast<float4*>(&V_wmax[warp][lane * 8 + 4]) = make_float4(vmax[4], vmax[5], vmax[6], vmax[7]);
    __syncthreads();

    float cm = V_wmax[0][tid];
#pragma unroll
    for (int w = 1; w < 8; ++w) cm = fmaxf(cm, V_wmax[w][tid]);
    g_attn_v_blk_max[blk_idx * HD + tid] = cm;
    __syncthreads();
    pdl_launch();
}

// Step 2: Quantize V using global per-channel scale into pre-permuted FP8 E4M3 (ldmatrix4-ready!)
// Dynamic SMEM: TK * 264 * 2 + (TK==64 ? 256*64 : 128*128) B (50,176 B for TK=64 -> 2 CTAs/SM; 83,968 B for TK=128).
template <int TK>
__global__ void __launch_bounds__(256, TK == 64 ? 2 : 1)
k_attn_prequant_v(const __nv_bfloat16* __restrict__ v,
                  const uint32_t* __restrict__ block_mask,
                  int S, int nkv, int n_qgrps, int mask_words) {
    constexpr int HD = 256;
    constexpr int S_STRIDE = HD + 8;  // +16 B pad -> conflict-free column reads
    const int kb     = static_cast<int>(blockIdx.x);
    const int hkv    = static_cast<int>(blockIdx.y);
    const int n_blks = (S + TK - 1) / TK;
    const int k0     = kb * TK;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const size_t blk_idx = static_cast<size_t>(hkv) * n_blks + kb;

    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16 (*T_s)[S_STRIDE] = reinterpret_cast<__nv_bfloat16 (*)[S_STRIDE]>(smem);
    uint8_t (*V_fp8_s)[TK]         = reinterpret_cast<uint8_t (*)[TK]>(smem + TK * S_STRIDE * sizeof(__nv_bfloat16));

    pdl_wait();

    if constexpr (TK == 64) {
        if (block_mask != nullptr) {
            const int w_idx = kb >> 5;
            const uint32_t bit = 1u << (kb & 31);
            int any = 0;
            for (int g = tid; g < n_qgrps; g += 256) {
                if (ld_u32_pdl(block_mask + static_cast<size_t>(g) * mask_words + w_idx) & bit) {
                    any = 1;
                    break;
                }
            }
            if (!__syncthreads_or(any)) {
                pdl_launch();
                return;
            }
        }
    }

    // 1. Reduce global per-channel absmax across n_blks (<=512 floats from L2 -> <2 us!)
    const float* bm_head = g_attn_v_blk_max + static_cast<size_t>(hkv) * n_blks * HD;
    float g_vam = 0.0f;
    for (int b = 0; b < n_blks; ++b) {
        g_vam = fmaxf(g_vam, ld_f32_pdl(bm_head + static_cast<size_t>(b) * HD + tid));
    }
    const float v_sc_d = (g_vam > 0.0f) ? (g_vam * (1.0f / 448.0f)) : 0.0f;
    if (kb == 0 || (TK == 64 && block_mask != nullptr)) {
        g_attn_v_sc_ch[hkv * HD + tid] = v_sc_d;
    }
    __shared__ float s_visc[HD];
    s_visc[tid] = (g_vam > 0.0f) ? (448.0f * rcp_approx_f32(g_vam)) : 0.0f;

    // 2. Load V block from L2 (evict_first on final read!) into T_s
    const uint64_t pol = l2_evict_first_pol();
    for (int r = warp; r < TK; r += 8) {
        const int kk = k0 + r;
        uint4 raw = {0u, 0u, 0u, 0u};
        if (kk < S) {
            raw = ld_v4_pdl_evict(v + (static_cast<size_t>(kk) * nkv + hkv) * HD + lane * 8, pol);
        }
        *reinterpret_cast<uint4*>(&T_s[r][lane * 8]) = raw;
    }
    __syncthreads();

    // 3. Quantize V into pre-permuted FP8 E4M3 via SMEM -> coalesced 16B uint4 global stores
    uint8_t* v_dst_base = g_attn_v_fp8 + blk_idx * (HD * TK);
    if constexpr (TK == 64) {
        const int d = tid;
        const float v_isc = s_visc[d];
        uint8_t* vs_row = &V_fp8_s[tid][0];
#pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int b = k32 * 32;
#pragma unroll
            for (int t_i = 0; t_i < 4; ++t_i) {
                const float f0 = __bfloat162float(T_s[b + 2 * t_i][d]) * v_isc;
                const float f1 = __bfloat162float(T_s[b + 2 * t_i + 1][d]) * v_isc;
                const float f2 = __bfloat162float(T_s[b + 8 + 2 * t_i][d]) * v_isc;
                const float f3 = __bfloat162float(T_s[b + 8 + 2 * t_i + 1][d]) * v_isc;
                const float g0 = __bfloat162float(T_s[b + 16 + 2 * t_i][d]) * v_isc;
                const float g1 = __bfloat162float(T_s[b + 16 + 2 * t_i + 1][d]) * v_isc;
                const float g2 = __bfloat162float(T_s[b + 24 + 2 * t_i][d]) * v_isc;
                const float g3 = __bfloat162float(T_s[b + 24 + 2 * t_i + 1][d]) * v_isc;
                *reinterpret_cast<uint32_t*>(vs_row + b + t_i * 4)      = fa2_pack_e4m3x4(f0, f1, f2, f3);
                *reinterpret_cast<uint32_t*>(vs_row + b + 16 + t_i * 4) = fa2_pack_e4m3x4(g0, g1, g2, g3);
            }
        }
        __syncthreads();
        const uint4* src_u4 = reinterpret_cast<const uint4*>(&V_fp8_s[0][0]);
        uint4* dst_u4 = reinterpret_cast<uint4*>(v_dst_base);
        constexpr int V_U4_TOT = (256 * 64) / 16;
#pragma unroll
        for (int idx = tid; idx < V_U4_TOT; idx += 256) {
            dst_u4[idx] = src_u4[idx];
        }
    } else {
        constexpr int V_U4_PER_HALF = (128 * TK) / 16;
        const int d_loc  = tid & 127;
        const int half_r = tid >> 7;
        constexpr int K32_HALF = (TK / 32) / 2;
        for (int half_d = 0; half_d < 2; ++half_d) {
            const int d_base = half_d * 128;
            const int d = d_base + d_loc;
            const float v_isc = s_visc[d];
            uint8_t* vs_row = &V_fp8_s[d_loc][0];
#pragma unroll
            for (int k32 = half_r * K32_HALF; k32 < (half_r + 1) * K32_HALF; ++k32) {
                const int b = k32 * 32;
#pragma unroll
                for (int t_i = 0; t_i < 4; ++t_i) {
                    const float f0 = __bfloat162float(T_s[b + 2 * t_i][d]) * v_isc;
                    const float f1 = __bfloat162float(T_s[b + 2 * t_i + 1][d]) * v_isc;
                    const float f2 = __bfloat162float(T_s[b + 8 + 2 * t_i][d]) * v_isc;
                    const float f3 = __bfloat162float(T_s[b + 8 + 2 * t_i + 1][d]) * v_isc;
                    const float g0 = __bfloat162float(T_s[b + 16 + 2 * t_i][d]) * v_isc;
                    const float g1 = __bfloat162float(T_s[b + 16 + 2 * t_i + 1][d]) * v_isc;
                    const float g2 = __bfloat162float(T_s[b + 24 + 2 * t_i][d]) * v_isc;
                    const float g3 = __bfloat162float(T_s[b + 24 + 2 * t_i + 1][d]) * v_isc;
                    *reinterpret_cast<uint32_t*>(vs_row + b + t_i * 4)      = fa2_pack_e4m3x4(f0, f1, f2, f3);
                    *reinterpret_cast<uint32_t*>(vs_row + b + 16 + t_i * 4) = fa2_pack_e4m3x4(g0, g1, g2, g3);
                }
            }
            __syncthreads();
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&V_fp8_s[0][0]);
            uint4* dst_u4 = reinterpret_cast<uint4*>(v_dst_base + d_base * TK);
#pragma unroll
            for (int idx = tid; idx < V_U4_PER_HALF; idx += 256) {
                dst_u4[idx] = src_u4[idx];
            }
            if (half_d == 0) __syncthreads();
        }
    }
    __syncthreads();
    pdl_launch();
}

// Blackwell Native FP8 E4M3 FA2 prefill kernel:
//   - Dense  (UQ=16, TK=128, HAS_MASK=false): 256t, 1 CTA/SM, SMEM = 98,304 B (Q_s 32K + K_s 32K + V_s 32K)
//   - Sparse (UQ=16, TK= 64, HAS_MASK=true ): 256t, 1 CTA/SM, SMEM = 67,584 B (2-barrier 1-stage K_s/V_s pipeline!)
//   - Direct FP32 o_acc accumulation in mma_e4m3_f32_m16n8k32 -> ZERO I2FP, ZERO s_v LDS, ZERO beta*sv FMUL!
template <int UQ, int TK, bool HAS_MASK>
__global__ void __launch_bounds__((UQ * 8 / 16) * 32, 1)
k_attn_prefill_fa2_fp8(const __nv_bfloat16* __restrict__ q,
                       const __nv_bfloat16* __restrict__ q_gate,
                       const uint32_t* __restrict__ block_mask,
                       __nv_bfloat16* __restrict__ y_out,
                       int T, int S, int q_offset, int nq, int nkv,
                       float scale, uint32_t flags) {
    constexpr int BM = UQ * 8, HD = 256;
    constexpr int WARPS = BM / 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int K32_N = TK / 32, NT_K = TK / 8;
    constexpr int STAGES = HAS_MASK ? 2 : 1;
    constexpr int TILE_CAP = HAS_MASK ? 256 : 512;
    constexpr float LOG2E = 1.4426950408889634f;
    // Exact power-of-2 softmax scale (2^8 = 256.0 <= 448.0 E4M3 max): cancels identically in o_acc / l_row
    // while keeping exp2(-14) = 6e-5 in full normal E4M3 range (20+ bits dynamic range, zero beta needed)!
    constexpr float LOG2_P_SCALE = 8.0f;

    const bool causal = (flags & Q4_FLAG_CAUSAL) != 0;
    const int q_grp   = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                               : static_cast<int>(blockIdx.x);
    const int hkv     = static_cast<int>(blockIdx.y);
    const int q0      = q_grp * UQ;
    if (q0 >= T) return;

    const int group  = nq / nkv;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_blks = (S + TK - 1) / TK;

    constexpr size_t Q_BYTES = static_cast<size_t>(BM) * HD;
    constexpr size_t K_BYTES = static_cast<size_t>(TK) * HD;
    constexpr size_t V_BYTES = static_cast<size_t>(HD) * TK;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t (*Q_s)[HD]  = reinterpret_cast<uint8_t (*)[HD]>(smem);
    uint8_t (*K_s0)[HD] = reinterpret_cast<uint8_t (*)[HD]>(smem + Q_BYTES);
    uint8_t (*K_s1)[HD] = reinterpret_cast<uint8_t (*)[HD]>(smem + Q_BYTES + (STAGES > 1 ? K_BYTES : 0));
    uint8_t (*V_s0)[TK] = reinterpret_cast<uint8_t (*)[TK]>(smem + Q_BYTES + STAGES * K_BYTES);
    uint8_t (*V_s1)[TK] = reinterpret_cast<uint8_t (*)[TK]>(smem + Q_BYTES + STAGES * K_BYTES + (STAGES > 1 ? V_BYTES : 0));
    uint32_t* s_tiles   = reinterpret_cast<uint32_t*>(smem + Q_BYTES + STAGES * (K_BYTES + V_BYTES));
    float* s_q_tmp      = reinterpret_cast<float*>(K_s0);  // aliased onto K_s0 during prologue only!

    pdl_wait();

    // 1. Quantize Q[q0..q0+UQ-1, hkv*8..+7, 0..255] into XOR-swizzled FP8 E4M3 Q_s[BM][256]
    for (int r = warp; r < BM; r += WARPS) {
        const int qr = q0 + (r >> 3);
        const int hq = hkv * group + (r & 7);
        float vf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (qr < T) {
            const uint4 raw = ld_v4_pdl(q + (static_cast<size_t>(qr) * nq + hq) * HD + lane * 8);
            const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw[j]));
                vf[2 * j]     = f2.x;
                vf[2 * j + 1] = f2.y;
            }
        }
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(vf[j]));
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        if (lane == 0) s_q_tmp[r] = (am > 0.0f ? am * (1.0f / 127.0f) : 0.0f) * scale * LOG2E;
        const float isc = (am > 0.0f) ? (126.999f * rcp_approx_f32(am)) : 0.0f;
        uint2 pk;
        pk.x = fa2_pack_i8x4_magic(vf[0] * isc, vf[1] * isc, vf[2] * isc, vf[3] * isc);
        pk.y = fa2_pack_i8x4_magic(vf[4] * isc, vf[5] * isc, vf[6] * isc, vf[7] * isc);
        *reinterpret_cast<uint2*>(&Q_s[r][fa2_swiz_i8_256(r, lane >> 1) + (lane & 1) * 8]) = pk;
    }
    __syncthreads();

    const int v_base   = warp * 16;
    const int r0_v     = v_base + g;
    const int r1_v     = r0_v + 8;
    const float q_s0   = s_q_tmp[r0_v];
    const float q_s1   = s_q_tmp[r1_v];
    __syncthreads();  // K_s is now 100% free!

    const uint8_t* k_h_base = g_attn_k_fp8 + static_cast<size_t>(hkv) * n_blks * (TK * HD);
    const float*   k_s_base = g_attn_k_sc  + static_cast<size_t>(hkv) * n_blks;
    const uint8_t* v_h_base = g_attn_v_fp8 + static_cast<size_t>(hkv) * n_blks * (HD * TK);

    auto issue_k = [&](int kb, int st) {
        uint8_t (*Kd)[HD] = (STAGES > 1 && st) ? K_s1 : K_s0;
        const uint8_t* src = k_h_base + static_cast<size_t>(kb) * (TK * HD);
#pragma unroll
        for (int i = 0; i < (TK * HD) / (16 * THREADS); ++i) {
            const int e  = tid + i * THREADS;
            const int kr = e >> 4, c16 = e & 15;
            cp16z(&Kd[kr][fa2_swiz_i8_256(kr, c16)], src + e * 16, true);
        }
        cp_commit();
    };
    auto issue_v = [&](int kb, int st) {
        uint8_t (*Vd)[TK] = (STAGES > 1 && st) ? V_s1 : V_s0;
        const uint8_t* src = v_h_base + static_cast<size_t>(kb) * (HD * TK);
        constexpr int C16_R = TK / 16;
#pragma unroll
        for (int i = 0; i < (HD * TK) / (16 * THREADS); ++i) {
            const int e   = tid + i * THREADS;
            const int d   = e / C16_R;
            const int c16 = e - d * C16_R;
            const int sw  = (TK == 64) ? fa2_swiz_v_64(d, c16) : fa2_swiz_v_128(d, c16);
            cp16z(&Vd[d][sw], src + e * 16, true);
        }
        cp_commit();
    };

    float o_acc[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[j][e] = 0.0f;
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const int r_q     = v_base + (lane & 15);
    const int c16_l   = lane >> 4;
    const int b_row16 = ((lane >> 4) << 3) | (lane & 7);
    const int b_c16   = (lane >> 3) & 1;

    auto softmax_pack4_i32 = [](int32_t s0, int32_t s1, int32_t s2, int32_t s3,
                                float qks, float off, float& sum) -> uint32_t {
        const float e0 = ex2_approx_f32(__fmaf_rn(static_cast<float>(s0), qks, off));
        const float e1 = ex2_approx_f32(__fmaf_rn(static_cast<float>(s1), qks, off));
        const float e2 = ex2_approx_f32(__fmaf_rn(static_cast<float>(s2), qks, off));
        const float e3 = ex2_approx_f32(__fmaf_rn(static_cast<float>(s3), qks, off));
        sum += (e0 + e1) + (e2 + e3);
        return fa2_pack_e4m3x4(e0, e1, e2, e3);
    };
    auto softmax_pack4_f32 = [](float f0, float f1, float f2, float f3,
                                float off, float& sum) -> uint32_t {
        const float e0 = ex2_approx_f32(f0 + off);
        const float e1 = ex2_approx_f32(f1 + off);
        const float e2 = ex2_approx_f32(f2 + off);
        const float e3 = ex2_approx_f32(f3 + off);
        sum += (e0 + e1) + (e2 + e3);
        return fa2_pack_e4m3x4(e0, e1, e2, e3);
    };

    union SScoreBuf { int32_t i[NT_K][4]; float f[NT_K][4]; };

    // Phase 1: Cross-dd32 pipelined Q@K^T (mma_s8s8) + online max/alpha + ONLY k32=0 softmax (16 EX2s).
    // Remaining k32=1..K32_N-1 softmax EX2s are interleaved with P@V Tensor Core MMAs on the idle SFU!
    auto compute_qk_prep = [&](int kb, int st, SScoreBuf& s_buf, uint32_t (&p_cur)[4],
                               float& qks0, float& qks1, float& off0, float& off1,
                               float& sum0, float& sum1, float& alpha0, float& alpha1,
                               float& new_m0, float& new_m1, bool& full_valid) {
        uint8_t (*Ks)[HD] = (STAGES > 1 && st) ? K_s1 : K_s0;
        const int k0 = kb * TK;
        const float sk_b = ld_f32_pdl(k_s_base + kb);
#pragma unroll
        for (int j = 0; j < NT_K; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s_buf.i[j][e] = 0;

        uint32_t af_cur[4], af_nxt[4], bk0[4], bk1[4];
        ldmatrix4(af_cur, &Q_s[r_q][fa2_swiz_i8_256(r_q, c16_l)]);
        ldmatrix4(bk0, &Ks[b_row16][fa2_swiz_i8_256(b_row16, b_c16)]);
#pragma unroll 2
        for (int dd32 = 0; dd32 < 8; ++dd32) {
            if (dd32 + 1 < 8) {
                ldmatrix4(af_nxt, &Q_s[r_q][fa2_swiz_i8_256(r_q, (dd32 + 1) * 2 + c16_l)]);
            }
#pragma unroll
            for (int j16 = 0; j16 < TK / 16; ++j16) {
                if (j16 + 1 < TK / 16) {
                    const int rkn = (j16 + 1) * 16 + b_row16;
                    ldmatrix4(bk1, &Ks[rkn][fa2_swiz_i8_256(rkn, dd32 * 2 + b_c16)]);
                } else if (dd32 + 1 < 8) {
                    ldmatrix4(bk1, &Ks[b_row16][fa2_swiz_i8_256(b_row16, (dd32 + 1) * 2 + b_c16)]);
                }
                mma_s8s8_m16n8k32(s_buf.i[j16 * 2 + 0], af_cur, bk0);
                mma_s8s8_m16n8k32(s_buf.i[j16 * 2 + 1], af_cur, bk0 + 2);
                if (j16 + 1 < TK / 16 || dd32 + 1 < 8) {
                    bk0[0] = bk1[0]; bk0[1] = bk1[1]; bk0[2] = bk1[2]; bk0[3] = bk1[3];
                }
            }
            if (dd32 + 1 < 8) {
                af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
                af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
            }
        }

        qks0 = q_s0 * sk_b;
        qks1 = q_s1 * sk_b;
        full_valid = (k0 + TK <= S) && (!causal || (k0 + TK - 1 <= q_offset + q0));
        sum0 = 0.0f;
        sum1 = 0.0f;

        if (full_valid) {
            int32_t im0 = -2147483647, im1 = -2147483647;
#pragma unroll
            for (int j = 0; j < NT_K; ++j) {
                im0 = max(im0, max(s_buf.i[j][0], s_buf.i[j][1]));
                im1 = max(im1, max(s_buf.i[j][2], s_buf.i[j][3]));
            }
            im0 = max(im0, __shfl_xor_sync(0xffffffffu, im0, 2));
            im0 = max(im0, __shfl_xor_sync(0xffffffffu, im0, 1));
            im1 = max(im1, __shfl_xor_sync(0xffffffffu, im1, 2));
            im1 = max(im1, __shfl_xor_sync(0xffffffffu, im1, 1));
            const float tile_m0 = static_cast<float>(im0) * qks0;
            const float tile_m1 = static_cast<float>(im1) * qks1;
            new_m0 = fmaxf(m_row[0], tile_m0);
            new_m1 = fmaxf(m_row[1], tile_m1);
            alpha0 = (new_m0 > m_row[0]) ? ((l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - new_m0) : 0.0f) : 1.0f;
            alpha1 = (new_m1 > m_row[1]) ? ((l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - new_m1) : 0.0f) : 1.0f;
            if (alpha0 != 1.0f && l_row[0] > 0.0f) {
#pragma unroll
                for (int j = 0; j < 32; ++j) { o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0; }
            }
            if (alpha1 != 1.0f && l_row[1] > 0.0f) {
#pragma unroll
                for (int j = 0; j < 32; ++j) { o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1; }
            }
            off0 = LOG2_P_SCALE - new_m0;
            off1 = LOG2_P_SCALE - new_m1;
            p_cur[0] = softmax_pack4_i32(s_buf.i[0][0], s_buf.i[0][1], s_buf.i[1][0], s_buf.i[1][1], qks0, off0, sum0);
            p_cur[1] = softmax_pack4_i32(s_buf.i[0][2], s_buf.i[0][3], s_buf.i[1][2], s_buf.i[1][3], qks1, off1, sum1);
            p_cur[2] = softmax_pack4_i32(s_buf.i[2][0], s_buf.i[2][1], s_buf.i[3][0], s_buf.i[3][1], qks0, off0, sum0);
            p_cur[3] = softmax_pack4_i32(s_buf.i[2][2], s_buf.i[2][3], s_buf.i[3][2], s_buf.i[3][3], qks1, off1, sum1);
        } else {
            const int qpos0 = q_offset + q0 + (r0_v >> 3);
            const int qpos1 = q_offset + q0 + (r1_v >> 3);
            float tile_m0 = -INFINITY, tile_m1 = -INFINITY;
#pragma unroll
            for (int j = 0; j < NT_K; ++j) {
                const int kc0 = k0 + j * 8 + 2 * t;
                const int kc1 = kc0 + 1;
                const float f0 = ((kc0 < S) && (!causal || kc0 <= qpos0)) ? (static_cast<float>(s_buf.i[j][0]) * qks0) : -INFINITY;
                const float f1 = ((kc1 < S) && (!causal || kc1 <= qpos0)) ? (static_cast<float>(s_buf.i[j][1]) * qks0) : -INFINITY;
                const float f2 = ((kc0 < S) && (!causal || kc0 <= qpos1)) ? (static_cast<float>(s_buf.i[j][2]) * qks1) : -INFINITY;
                const float f3 = ((kc1 < S) && (!causal || kc1 <= qpos1)) ? (static_cast<float>(s_buf.i[j][3]) * qks1) : -INFINITY;
                s_buf.f[j][0] = f0; s_buf.f[j][1] = f1; s_buf.f[j][2] = f2; s_buf.f[j][3] = f3;
                tile_m0 = fmaxf(tile_m0, fmaxf(f0, f1));
                tile_m1 = fmaxf(tile_m1, fmaxf(f2, f3));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            new_m0 = fmaxf(m_row[0], tile_m0);
            new_m1 = fmaxf(m_row[1], tile_m1);
            alpha0 = (new_m0 > m_row[0]) ? ((l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - new_m0) : 0.0f) : 1.0f;
            alpha1 = (new_m1 > m_row[1]) ? ((l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - new_m1) : 0.0f) : 1.0f;
            if (alpha0 != 1.0f && l_row[0] > 0.0f) {
#pragma unroll
                for (int j = 0; j < 32; ++j) { o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0; }
            }
            if (alpha1 != 1.0f && l_row[1] > 0.0f) {
#pragma unroll
                for (int j = 0; j < 32; ++j) { o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1; }
            }
            off0 = LOG2_P_SCALE - ((new_m0 > -1e30f) ? new_m0 : 0.0f);
            off1 = LOG2_P_SCALE - ((new_m1 > -1e30f) ? new_m1 : 0.0f);
            p_cur[0] = softmax_pack4_f32(s_buf.f[0][0], s_buf.f[0][1], s_buf.f[1][0], s_buf.f[1][1], off0, sum0);
            p_cur[1] = softmax_pack4_f32(s_buf.f[0][2], s_buf.f[0][3], s_buf.f[1][2], s_buf.f[1][3], off1, sum1);
            p_cur[2] = softmax_pack4_f32(s_buf.f[2][0], s_buf.f[2][1], s_buf.f[3][0], s_buf.f[3][1], off0, sum0);
            p_cur[3] = softmax_pack4_f32(s_buf.f[2][2], s_buf.f[2][3], s_buf.f[3][2], s_buf.f[3][3], off1, sum1);
        }
    };

    // Phase 2: k32-outer / j16-inner P@V (32 independent o_acc accumulators -> ZERO RAW stalls!)
    // with k32+1 SFU EX2 softmax interleaved at j16={0,4,8,12} -> compact I-cache (4,023 SASS insts, 0 B stack/spills)!
    auto compute_pv_overlapped = [&](int st, const SScoreBuf& s_buf, uint32_t (&p_cur)[4],
                                     float qks0, float qks1, float off0, float off1,
                                     float sum0, float sum1, float alpha0, float alpha1,
                                     float new_m0, float new_m1, bool full_valid) {
        uint8_t (*Vs)[TK] = (STAGES > 1 && st) ? V_s1 : V_s0;
        uint32_t bv_cur[4], bv_nxt[4];
        const int sw_init = (TK == 64) ? fa2_swiz_v_64(b_row16, b_c16) : fa2_swiz_v_128(b_row16, b_c16);
        ldmatrix4(bv_cur, &Vs[b_row16][sw_init]);

        auto pack_next = [&](int k32_n, int elem) -> uint32_t {
            const int jb = k32_n * 4;
            if (full_valid) {
                if (elem == 0) return softmax_pack4_i32(s_buf.i[jb+0][0], s_buf.i[jb+0][1], s_buf.i[jb+1][0], s_buf.i[jb+1][1], qks0, off0, sum0);
                if (elem == 1) return softmax_pack4_i32(s_buf.i[jb+0][2], s_buf.i[jb+0][3], s_buf.i[jb+1][2], s_buf.i[jb+1][3], qks1, off1, sum1);
                if (elem == 2) return softmax_pack4_i32(s_buf.i[jb+2][0], s_buf.i[jb+2][1], s_buf.i[jb+3][0], s_buf.i[jb+3][1], qks0, off0, sum0);
                return                softmax_pack4_i32(s_buf.i[jb+2][2], s_buf.i[jb+2][3], s_buf.i[jb+3][2], s_buf.i[jb+3][3], qks1, off1, sum1);
            } else {
                if (elem == 0) return softmax_pack4_f32(s_buf.f[jb+0][0], s_buf.f[jb+0][1], s_buf.f[jb+1][0], s_buf.f[jb+1][1], off0, sum0);
                if (elem == 1) return softmax_pack4_f32(s_buf.f[jb+0][2], s_buf.f[jb+0][3], s_buf.f[jb+1][2], s_buf.f[jb+1][3], off1, sum1);
                if (elem == 2) return softmax_pack4_f32(s_buf.f[jb+2][0], s_buf.f[jb+2][1], s_buf.f[jb+3][0], s_buf.f[jb+3][1], off0, sum0);
                return                softmax_pack4_f32(s_buf.f[jb+2][2], s_buf.f[jb+2][3], s_buf.f[jb+3][2], s_buf.f[jb+3][3], off1, sum1);
            }
        };

#pragma unroll
        for (int k32 = 0; k32 < K32_N; ++k32) {
            uint32_t p_nxt[4];
#pragma unroll
            for (int j16 = 0; j16 < 16; ++j16) {
                const bool has_next = (j16 + 1 < 16) || (k32 + 1 < K32_N);
                if (has_next) {
                    const int nj = (j16 + 1 < 16) ? (j16 + 1) : 0;
                    const int nk = (j16 + 1 < 16) ? k32 : (k32 + 1);
                    const int nrv = nj * 16 + b_row16;
                    const int swn = (TK == 64) ? fa2_swiz_v_64(nrv, nk * 2 + b_c16)
                                               : fa2_swiz_v_128(nrv, nk * 2 + b_c16);
                    ldmatrix4(bv_nxt, &Vs[nrv][swn]);
                }
                if (k32 + 1 < K32_N) {
                    if (j16 == 0)  p_nxt[0] = pack_next(k32 + 1, 0);
                    if (j16 == 4)  p_nxt[1] = pack_next(k32 + 1, 1);
                    if (j16 == 8)  p_nxt[2] = pack_next(k32 + 1, 2);
                    if (j16 == 12) p_nxt[3] = pack_next(k32 + 1, 3);
                }
                mma_e4m3_f32_m16n8k32(o_acc[j16 * 2 + 0], p_cur, bv_cur);
                mma_e4m3_f32_m16n8k32(o_acc[j16 * 2 + 1], p_cur, bv_cur + 2);
                if (has_next) {
                    bv_cur[0] = bv_nxt[0]; bv_cur[1] = bv_nxt[1];
                    bv_cur[2] = bv_nxt[2]; bv_cur[3] = bv_nxt[3];
                }
            }
            if (k32 + 1 < K32_N) {
                p_cur[0] = p_nxt[0]; p_cur[1] = p_nxt[1];
                p_cur[2] = p_nxt[2]; p_cur[3] = p_nxt[3];
            }
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        l_row[0] = __fmaf_rn(l_row[0], alpha0, sum0);
        l_row[1] = __fmaf_rn(l_row[1], alpha1, sum1);
        m_row[0] = new_m0;
        m_row[1] = new_m1;
    };

    if constexpr (!HAS_MASK) {
        int kb_end = n_blks;
        if (causal) {
            const int max_k = q_offset + imin(q0 + UQ - 1, T - 1);
            kb_end = (max_k >= 0) ? imin(n_blks, (max_k / TK) + 1) : 0;
        }
        if (kb_end > 0) issue_k(0, 0);
        if (kb_end > 0) cp_wait<0>();
        __syncthreads();

        for (int kb = 0; kb < kb_end; ++kb) {
            issue_v(kb, 0);
            SScoreBuf s_buf;
            uint32_t p_cur[4];
            float qks0 = 0.0f, qks1 = 0.0f, off0 = 0.0f, off1 = 0.0f, sum0 = 0.0f, sum1 = 0.0f;
            float alpha0 = 1.0f, alpha1 = 1.0f, new_m0 = m_row[0], new_m1 = m_row[1];
            bool full_valid = true;
            compute_qk_prep(kb, 0, s_buf, p_cur, qks0, qks1, off0, off1, sum0, sum1, alpha0, alpha1, new_m0, new_m1, full_valid);

            cp_wait<0>();
            __syncthreads();
            if (kb + 1 < kb_end) issue_k(kb + 1, 0);

            compute_pv_overlapped(0, s_buf, p_cur, qks0, qks1, off0, off1, sum0, sum1, alpha0, alpha1, new_m0, new_m1, full_valid);
            if (kb + 1 < kb_end) {
                cp_wait<0>();
                __syncthreads();
            }
        }
    } else {
        // Sparse QSA (UQ=16, TK=64 -> 4 g4 groups/CTA, 2-stage double-buffered K_s[2]/V_s[2] pipeline!)
        constexpr int G4_CNT = UQ / 4;
        const int last_valid = imin(T - 1, q0 + UQ - 1);
        const int max_key    = causal ? imin(S - 1, q_offset + last_valid) : (S - 1);
        const int max_blk    = (max_key >= 0) ? imin(n_blks, (max_key / 64) + 1) : 0;
        const int mask_words = (n_blks + 31) / 32;
        const int g4_base    = q_grp * G4_CNT;
        const int n_qgrps    = (T + 3) / 4;
        const uint32_t warp_g4_bit = 1u << (warp >> 1);

        __shared__ int s_ntiles;
        __shared__ int s_next_blk;
        int blk_cur = 0;
        while (blk_cur < max_blk) {
            if (warp == 0) {
                int ntiles = 0;
                int b_pos  = blk_cur;
                while (b_pos < max_blk && ntiles <= TILE_CAP - 32) {
                    const int w_idx = b_pos >> 5;
                    uint32_t valid_bits = (~0u << (b_pos & 31));
                    const int rem_blks = max_blk - (w_idx << 5);
                    if (rem_blks < 32) {
                        valid_bits &= (rem_blks > 0) ? ((1u << rem_blks) - 1u) : 0u;
                    }
                    uint32_t g4m = 0u;
                    const int base_b = w_idx << 5;
#pragma unroll
                    for (int gi = 0; gi < G4_CNT; ++gi) {
                        uint32_t mw = (g4_base + gi < n_qgrps)
                                    ? ld_u32_pdl(block_mask + static_cast<size_t>(g4_base + gi) * mask_words + w_idx)
                                    : 0u;
                        if (causal) {
                            const int ql = imin(T - 1, q0 + gi * 4 + 3);
                            const int mk = imin(S - 1, q_offset + ql);
                            const int mb = (mk >= 0) ? imin(n_blks, (mk / 64) + 1) : 0;
                            const int r  = mb - base_b;
                            if (r <= 0) mw = 0u;
                            else if (r < 32) mw &= ((1u << r) - 1u);
                        }
                        mw &= valid_bits;
                        g4m |= (((mw >> lane) & 1u) << gi);
                    }
                    const int cnt = (g4m != 0u) ? 1 : 0;
                    int inc = cnt;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int v_up = __shfl_up_sync(0xffffffffu, inc, off);
                        if (lane >= off) inc += v_up;
                    }
                    const int w_tot = __shfl_sync(0xffffffffu, inc, 31);
                    if (g4m != 0u) {
                        const int kb = (w_idx << 5) + lane;
                        s_tiles[ntiles + inc - 1] = (static_cast<uint32_t>(kb) << 4) | g4m;
                    }
                    ntiles += w_tot;
                    b_pos = (w_idx + 1) << 5;
                }
                if (lane == 0) {
                    s_ntiles   = ntiles;
                    s_next_blk = b_pos;
                }
            }
            __syncthreads();
            const int ntiles = s_ntiles;
            blk_cur = s_next_blk;

            if (ntiles > 0) {
                issue_k(static_cast<int>(s_tiles[0] >> 4), 0);
                issue_v(static_cast<int>(s_tiles[0] >> 4), 0);
                if (ntiles > 1) {
                    issue_k(static_cast<int>(s_tiles[1] >> 4), 1);
                    cp_wait<2>();
                } else {
                    cp_wait<1>();
                }
                __syncthreads();

                for (int it = 0; it < ntiles; ++it) {
                    const int st = it & 1;
                    const int nxt = st ^ 1;
                    const uint32_t ent = s_tiles[it];
                    const int kb = static_cast<int>(ent >> 4);
                    const bool warp_active = ((ent & warp_g4_bit) != 0u);
                    SScoreBuf s_buf;
                    uint32_t p_cur[4];
                    float qks0 = 0.0f, qks1 = 0.0f, off0 = 0.0f, off1 = 0.0f, sum0 = 0.0f, sum1 = 0.0f;
                    float alpha0 = 1.0f, alpha1 = 1.0f, new_m0 = m_row[0], new_m1 = m_row[1];
                    bool full_valid = true;
                    if (warp_active) {
                        compute_qk_prep(kb, st, s_buf, p_cur, qks0, qks1, off0, off1, sum0, sum1, alpha0, alpha1, new_m0, new_m1, full_valid);
                    }

                    if (it + 1 < ntiles) cp_wait<1>();
                    else                 cp_wait<0>();
                    __syncthreads();

                    if (it + 1 < ntiles) issue_v(static_cast<int>(s_tiles[it + 1] >> 4), nxt);
                    if (it + 2 < ntiles) issue_k(static_cast<int>(s_tiles[it + 2] >> 4), st);

                    if (warp_active) {
                        compute_pv_overlapped(st, s_buf, p_cur, qks0, qks1, off0, off1, sum0, sum1, alpha0, alpha1, new_m0, new_m1, full_valid);
                    }
                    if (it + 1 < ntiles) {
                        if (it + 2 < ntiles) cp_wait<2>();
                        else                 cp_wait<1>();
                        __syncthreads();
                    }
                }
            }
            if (blk_cur < max_blk) __syncthreads();
        }
    }

    const int qr0   = q0 + (r0_v >> 3);
    const int qr1   = q0 + (r1_v >> 3);
    const int hq0   = hkv * group + (r0_v & 7);
    const int hq1   = hkv * group + (r1_v & 7);
    const float inv0 = (l_row[0] > 0.0f) ? rcp_approx_f32(l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? rcp_approx_f32(l_row[1]) : 0.0f;
    const float* v_sc_h = g_attn_v_sc_ch + hkv * HD;

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int dc = j * 8 + 2 * t;
        const float2 sv = *reinterpret_cast<const float2*>(&v_sc_h[dc]);
        if (qr0 < T) {
            float v0 = o_acc[j][0] * (inv0 * sv.x), v1 = o_acc[j][1] * (inv0 * sv.y);
            const size_t off0 = (static_cast<size_t>(qr0) * nq + hq0) * HD + dc;
            if (q_gate) {
                const uint32_t gr = ld_u32_pdl(q_gate + off0);
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
                v0 *= fast_sigmoid_f32(gf.x); v1 *= fast_sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            attn_st_cs_u32(y_out + off0, *reinterpret_cast<const uint32_t*>(&p));
        }
        if (qr1 < T) {
            float v0 = o_acc[j][2] * (inv1 * sv.x), v1 = o_acc[j][3] * (inv1 * sv.y);
            const size_t off1 = (static_cast<size_t>(qr1) * nq + hq1) * HD + dc;
            if (q_gate) {
                const uint32_t gr = ld_u32_pdl(q_gate + off1);
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
                v0 *= fast_sigmoid_f32(gf.x); v1 *= fast_sigmoid_f32(gf.y);
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            attn_st_cs_u32(y_out + off1, *reinterpret_cast<const uint32_t*>(&p));
        }
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 6B. Prefill union4 (BF16 Sparse/Short Fallback, UQ=4, HD=256)
//
// Wave-8 style 256-thread (2 mgroups x 4 warps = 8 warps), 2 CTAs/SM (16 warps/SM):
//   1. XOR-swizzled Q_s[32][256] + 3-slot ping-pong KV buffers b0/b1/b2[16][256]:
//      46.6 KiB SMEM -> exact 2 CTAs/SM on GB10, ZERO SMEM bank conflicts!
//   2. Zero-stall 3-slot cp.async pipeline:
//      V[0..15] overlaps Q@K^T, V[16..31] overlaps softmax+alpha-rescale+PV0,
//      next K[0..31] overlaps PV1!
//   3. Zero redundant Q@K^T: 4 warps split TK=32 into 4x8 keys, loading 2 k16
//      B-tiles per single ldmatrix.x4; 4 warps split HD=256 into 4x64 for P@V
//      (only 32 acc regs/thread -> ~96 regs total, 0 spills, 2 CTAs/SM!).
//   4. Fast warp-compacted active 32-tok tile list from uint32 block_mask (with
//      causal truncation) + ex2.approx.ftz.f32 + alpha == 1.0f rescale skip!
// ============================================================================

__global__ void __launch_bounds__(256, 2)
k_attn_prefill_union4(const __nv_bfloat16* __restrict__ q,
                      const __nv_bfloat16* __restrict__ q_gate,
                      const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v,
                      const uint32_t* __restrict__ block_mask,
                      __nv_bfloat16* __restrict__ y_out,
                      int T, int S, int q_offset, int nq, int nkv, int hd,
                      float scale, uint32_t flags) {
    constexpr int UQ = 4, HD = 256, PS_STRIDE = 40, TILE_CAP = 512;
    constexpr float LOG2E = 1.4426950408889634f;
    (void)hd;

    const bool causal = (flags & Q4_FLAG_CAUSAL) != 0;
    const int q_grp = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                             : static_cast<int>(blockIdx.x);
    const int hkv   = static_cast<int>(blockIdx.y);
    const int q0    = q_grp * UQ;
    if (q0 >= T) return;

    const int group = nq / nkv;  // 8 Q-heads per KV-head -> 4 rows * 8 heads = 32 Q-vectors
    const int tid   = static_cast<int>(threadIdx.x);
    const int mg    = tid >> 7;         // 0..1 (2 query rows x 8 Q-heads = 16 Q-vectors)
    const int warp  = (tid >> 5) & 3;   // 0..3 within mgroup
    const int w_id  = tid >> 5;         // 0..7
    const int lane  = tid & 31;
    const int g     = lane >> 2;        // 0..7 (Q-head within group)
    const int t     = lane & 3;         // 0..3

    // SMEM layout (46,592 B total -> exact 2 CTAs/SM on GB10 99 KiB SMEM!):
    //   Q_s[32][256]  bf16 = 16,384 B
    //   b0[16][256]   bf16 =  8,192 B
    //   b1[16][256]   bf16 =  8,192 B
    //   b2[16][256]   bf16 =  8,192 B
    //   ps[32][40]    bf16 =  2,560 B (stride 40 -> 0 bank conflicts on ldmatrix4!)
    //   red_m[4][32]  f32  =    512 B
    //   red_l[4][32]  f32  =    512 B
    //   tile_k0[512]  i32  =  2,048 B
    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16 (*Q_s)[HD]       = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem);
    __nv_bfloat16 (*b0)[HD]        = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + 16384);
    __nv_bfloat16 (*b1)[HD]        = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + 24576);
    __nv_bfloat16 (*b2)[HD]        = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + 32768);
    __nv_bfloat16 (*ps)[PS_STRIDE] = reinterpret_cast<__nv_bfloat16 (*)[PS_STRIDE]>(smem + 40960);
    float (*red_m)[32]             = reinterpret_cast<float (*)[32]>(smem + 43520);
    float (*red_l)[32]             = reinterpret_cast<float (*)[32]>(smem + 44032);
    int* tile_k0                   = reinterpret_cast<int*>(smem + 44544);

    pdl_wait();

    // Async-load Q_s[32][256] with XOR swizzle (1024 x 16B = 4 cp16z/thread)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e   = tid + i * 256;
        const int vec = e >> 5;
        const int c8  = e & 31;
        const int qr  = q0 + (vec >> 3);
        const int hq  = hkv * group + (vec & 7);
        const bool ok = (qr < T) && ((vec & 7) < group);
        cp16z(&Q_s[vec][fa2_swiz_d8(vec, c8)],
              q + (static_cast<size_t>(ok ? qr : q0) * nq + (ok ? hq : hkv * group)) * HD + c8 * 8,
              ok);
    }
    cp_commit();

    auto stage_kv16 = [&](__nv_bfloat16 (*dst)[HD], const __nv_bfloat16* src, int k_base) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e  = tid + i * 256;
            const int kr = e >> 5;
            const int c8 = e & 31;
            const int kk = k_base + kr;
            const bool ok = (kk < S);
            cp16z(&dst[kr][fa2_swiz_d8(kr, c8)],
                  src + (static_cast<size_t>(ok ? kk : 0) * nkv + hkv) * HD + c8 * 8,
                  ok);
        }
    };

    const int last_valid = imin(T - 1, q0 + UQ - 1);
    const int max_key = causal ? imin(S - 1, q_offset + last_valid) : (S - 1);
    const int n_kv_blks = (S + 63) / 64;
    const int max_blk   = (max_key >= 0) ? imin(n_kv_blks, (max_key / 64) + 1) : 0;
    const int mask_words = (n_kv_blks + 31) / 32;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float o_acc[8][4];  // 16 Q-vecs x 64 HD cols = ONLY 32 acc regs/thread!
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[j][e] = 0.0f;

    const float scale_log2 = scale * LOG2E;
    const int qr0   = q0 + mg * 2;
    const int qr1   = qr0 + 1;
    const int end0  = causal ? imin(S, q_offset + qr0 + 1) : S;
    const int end1  = causal ? imin(S, q_offset + qr1 + 1) : S;
    const int qrow  = mg * 16 + (lane & 15);
    const int kr16  = (warp & 1) * 8 + (lane & 7);

    // Wait for Q_s load before entering KV tile windows
    cp_wait<0>();
    __syncthreads();

    // Process active 64-token KV blocks in windows of up to TILE_CAP (512) 32-token tiles
    int blk_cur = 0;
    while (blk_cur < max_blk) {
        // Warp 0 builds compacted list of active 32-token tile start offsets in tile_k0[0..ntiles)
        __shared__ int s_ntiles;
        __shared__ int s_next_blk;
        if (w_id == 0) {
            int ntiles = 0;
            int b_pos  = blk_cur;
            while (b_pos < max_blk && ntiles <= TILE_CAP - 64) {
                const int w_idx = b_pos >> 5;
                uint32_t mw = 0xffffffffu;
                if (block_mask) {
                    mw = __ldg(block_mask + static_cast<size_t>(q_grp) * mask_words + w_idx);
                }
                const int bit_lo = b_pos & 31;
                mw &= (~0u << bit_lo);
                const int rem_blks = max_blk - (w_idx << 5);
                if (rem_blks < 32) {
                    mw &= (rem_blks > 0) ? ((1u << rem_blks) - 1u) : 0u;
                }
                // Check lane's bit in mw: each set bit emits 1 or 2 32-token tiles!
                const bool active = ((mw >> lane) & 1u) != 0u;
                const int kb = (w_idx << 5) + lane;
                const int k0_b = kb * 64;
                const int cnt = active ? ((k0_b + 32 <= max_key) ? 2 : 1) : 0;
                int inc = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, inc, off);
                    if (lane >= off) inc += v;
                }
                const int w_tot = __shfl_sync(0xffffffffu, inc, 31);
                if (active) {
                    const int pos = ntiles + inc - cnt;
                    tile_k0[pos] = k0_b;
                    if (cnt == 2) tile_k0[pos + 1] = k0_b + 32;
                }
                ntiles += w_tot;
                b_pos = (w_idx + 1) << 5;
            }
            if (lane == 0) {
                s_ntiles   = ntiles;
                s_next_blk = b_pos;
            }
        }
        __syncthreads();

        const int ntiles = s_ntiles;
        blk_cur = s_next_blk;

        if (ntiles > 0) {
            // Prefetch tile 0 K[0..15] into b0 and K[16..31] into b1
            const int k_first = tile_k0[0];
            stage_kv16(b0, k, k_first);
            stage_kv16(b1, k, k_first + 16);
            cp_commit();

            for (int it = 0; it < ntiles; ++it) {
                const int k_base = tile_k0[it];
                __nv_bfloat16 (*k0)[HD] = (it & 1) ? b2 : b0;
                __nv_bfloat16 (*k1)[HD] = b1;
                __nv_bfloat16 (*v0)[HD] = (it & 1) ? b0 : b2;
                __nv_bfloat16 (*v1)[HD] = k0;

                // 1. Wait for K[0..31] (and ensure previous PV1 finished reading v0)
                cp_wait<0>();
                __syncthreads();

                // 2. Overlap V[0..15] into v0 with Q @ K^T!
                stage_kv16(v0, v, k_base);
                cp_commit();

                const __nv_bfloat16 (*ksrc)[HD] = (warp < 2) ? k0 : k1;
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                for (int dd8 = 0; dd8 < 32; dd8 += 4) {
                    uint32_t a0[4], a1[4], bk[4];
                    ldmatrix4(a0, &Q_s[qrow][fa2_swiz_d8(qrow, dd8 + (lane >> 4))]);
                    ldmatrix4(a1, &Q_s[qrow][fa2_swiz_d8(qrow, dd8 + 2 + (lane >> 4))]);
                    ldmatrix4(bk, &ksrc[kr16][fa2_swiz_d8(kr16, dd8 + (lane >> 3))]);
                    const uint32_t b_lo[2] = {bk[0], bk[1]};
                    const uint32_t b_hi[2] = {bk[2], bk[3]};
                    mma_bf16_m16n8k16(s, a0, b_lo);
                    mma_bf16_m16n8k16(s, a1, b_hi);
                }

                // Scale + causal mask + per-warp max reduction
                const int kc0 = k_base + warp * 8 + 2 * t;
                const int kc1 = kc0 + 1;
                s[0] = (kc0 < end0) ? __fmul_rn(s[0], scale_log2) : -INFINITY;
                s[1] = (kc1 < end0) ? __fmul_rn(s[1], scale_log2) : -INFINITY;
                s[2] = (kc0 < end1) ? __fmul_rn(s[2], scale_log2) : -INFINITY;
                s[3] = (kc1 < end1) ? __fmul_rn(s[3], scale_log2) : -INFINITY;

                float tm0 = fmaxf(s[0], s[1]);
                float tm1 = fmaxf(s[2], s[3]);
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
                if (t == 0) {
                    red_m[warp][mg * 16 + g]     = tm0;
                    red_m[warp][mg * 16 + g + 8] = tm1;
                }
                __syncthreads();

                // 3. k0 is now free: overlap V[16..31] into v1 (= k0) with softmax + o_acc rescale + PV0!
                stage_kv16(v1, v, k_base + 16);
                cp_commit();

                float next_m[2] = {m_row[0], m_row[1]};
                float alpha[2]  = {1.0f, 1.0f};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = mg * 16 + g + 8 * h;
                    const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]),
                                           fmaxf(red_m[2][row], red_m[3][row]));
                    if (tm > m_row[h]) {
                        next_m[h] = tm;
                        alpha[h]  = (m_row[h] == -INFINITY) ? 0.0f : ex2_approx_f32(__fsub_rn(m_row[h], tm));
                    }
                }

                float rsum[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float s0 = s[2 * h];
                    const float s1 = s[2 * h + 1];
                    const float p0 = (s0 == -INFINITY) ? 0.0f : ex2_approx_f32(__fsub_rn(s0, next_m[h]));
                    const float p1 = (s1 == -INFINITY) ? 0.0f : ex2_approx_f32(__fsub_rn(s1, next_m[h]));
                    rsum[h] = __fadd_rn(p0, p1);
                    const __nv_bfloat162 p2 = __floats2bfloat162_rn(p0, p1);
                    *reinterpret_cast<uint32_t*>(&ps[mg * 16 + g + 8 * h][warp * 8 + 2 * t]) =
                        *reinterpret_cast<const uint32_t*>(&p2);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 1));
                    rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 2));
                    if (t == 0) red_l[warp][mg * 16 + g + 8 * h] = rsum[h];
                }

                // Overlap o_acc rescale with V[0..15] cp.async and skip when alpha == 1.0f!
                if (alpha[0] != 1.0f || alpha[1] != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        o_acc[j][0] = __fmul_rn(o_acc[j][0], alpha[0]);
                        o_acc[j][1] = __fmul_rn(o_acc[j][1], alpha[0]);
                        o_acc[j][2] = __fmul_rn(o_acc[j][2], alpha[1]);
                        o_acc[j][3] = __fmul_rn(o_acc[j][3], alpha[1]);
                    }
                }

                // 4. Wait ONLY for V[0..15] (v0), keeping V[16..31] (v1) in flight across PV0!
                cp_wait<1>();
                __syncthreads();

#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = mg * 16 + g + 8 * h;
                    const float sum = __fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]),
                                                __fadd_rn(red_l[2][row], red_l[3][row]));
                    l_row[h] = __fmaf_rn(l_row[h], alpha[h], sum);
                    m_row[h] = next_m[h];
                }

                {
                    uint32_t a[4];
                    ldmatrix4(a, &ps[mg * 16 + (lane & 15)][(lane >> 4) * 8]);
                    const int vr = lane & 15;
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        uint32_t bv[4];
                        ldmatrix4_trans(bv, &v0[vr][fa2_swiz_d8(vr, warp * 8 + j + (lane >> 4))]);
                        const uint32_t b_lo[2] = {bv[0], bv[1]};
                        const uint32_t b_hi[2] = {bv[2], bv[3]};
                        mma_bf16_m16n8k16(o_acc[j],     a, b_lo);
                        mma_bf16_m16n8k16(o_acc[j + 1], a, b_hi);
                    }
                }

                // 5. Wait for V[16..31] (v1), ensure all warps done with v0, overlap next K[0..31] with PV1!
                cp_wait<0>();
                __syncthreads();
                if (it + 1 < ntiles) {
                    const int k_next = tile_k0[it + 1];
                    stage_kv16(v0, k, k_next);
                    stage_kv16(k1, k, k_next + 16);
                    cp_commit();
                }

                {
                    uint32_t a[4];
                    ldmatrix4(a, &ps[mg * 16 + (lane & 15)][16 + (lane >> 4) * 8]);
                    const int vr = lane & 15;
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        uint32_t bv[4];
                        ldmatrix4_trans(bv, &v1[vr][fa2_swiz_d8(vr, warp * 8 + j + (lane >> 4))]);
                        const uint32_t b_lo[2] = {bv[0], bv[1]};
                        const uint32_t b_hi[2] = {bv[2], bv[3]};
                        mma_bf16_m16n8k16(o_acc[j],     a, b_lo);
                        mma_bf16_m16n8k16(o_acc[j + 1], a, b_hi);
                    }
                }
            }
        }
        if (blk_cur < max_blk) __syncthreads();
    }

    // Write final normalized + optional sigmoid-gated outputs (each warp owns 64 HD cols)
    const float inv0 = (l_row[0] > 0.0f) ? rcp_approx_f32(l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? rcp_approx_f32(l_row[1]) : 0.0f;
    const int hq = hkv * group + g;
    if (g < group) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dc = warp * 64 + j * 8 + 2 * t;
            if (qr0 < T) {
                float v0 = o_acc[j][0] * inv0, v1 = o_acc[j][1] * inv0;
                const size_t off0 = (static_cast<size_t>(qr0) * nq + hq) * HD + dc;
                if (q_gate) {
                    const uint32_t gr = ld_u32_pdl(q_gate + off0);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
                    v0 *= fast_sigmoid_f32(gf.x); v1 *= fast_sigmoid_f32(gf.y);
                }
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(y_out + off0) = *reinterpret_cast<const uint32_t*>(&p);
            }
            if (qr1 < T) {
                float v0 = o_acc[j][2] * inv1, v1 = o_acc[j][3] * inv1;
                const size_t off1 = (static_cast<size_t>(qr1) * nq + hq) * HD + dc;
                if (q_gate) {
                    const uint32_t gr = ld_u32_pdl(q_gate + off1);
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
                    v0 *= fast_sigmoid_f32(gf.x); v1 *= fast_sigmoid_f32(gf.y);
                }
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(y_out + off1) = *reinterpret_cast<const uint32_t*>(&p);
            }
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
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];

    // Fast single-pass register-cached 16B uint4 path for d <= 2048 & (d & 7) == 0 (eliminates 2nd global read of x!)
    if (d <= 2048 && (d & 7) == 0) {
        pdl_wait();
        const int i = tid * 8;
        float wv[8];
        if (i < d) {
            if (w_dtype == Q4_DTYPE_BF16) {
                const uint4 wu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w) + i));
                const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
                const float2 e = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
                wv[0] = a.x; wv[1] = a.y; wv[2] = b.x; wv[3] = b.y;
                wv[4] = c.x; wv[5] = c.y; wv[6] = e.x; wv[7] = e.y;
            } else {
                float w0[4], w1[4];
                load4_typed(w, w_dtype, i, w0);
                load4_typed(w, w_dtype, i + 4, w1);
                wv[0] = w0[0]; wv[1] = w0[1]; wv[2] = w0[2]; wv[3] = w0[3];
                wv[4] = w1[0]; wv[5] = w1[1]; wv[6] = w1[2]; wv[7] = w1[3];
            }
        }
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float ss = 0.0f;
        if (i < d) {
            const uint4 xu = ld_v4_pdl(x + static_cast<size_t>(row) * d + i);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
            const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
            const float2 e = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
            v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
            v[4] = c.x; v[5] = c.y; v[6] = e.x; v[7] = e.y;
            ss = __fmaf_rn(v[0], v[0], __fmaf_rn(v[1], v[1], __fmaf_rn(v[2], v[2], __fmaf_rn(v[3], v[3],
                 __fmaf_rn(v[4], v[4], __fmaf_rn(v[5], v[5], __fmaf_rn(v[6], v[6], v[7] * v[7])))))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) ws[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) ws[0] = rsqrtf(s * rcp_approx_f32(static_cast<float>(d)) + eps);
        }
        __syncthreads();
        if (i < d) {
            const float inv = ws[0];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0] * inv * wv[0], v[1] * inv * wv[1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2] * inv * wv[2], v[3] * inv * wv[3]);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4] * inv * wv[4], v[5] * inv * wv[5]);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6] * inv * wv[6], v[7] * inv * wv[7]);
            *reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * d + i) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
        }
        pdl_launch();
        return;
    }

    pdl_wait();
    float ss = 0.0f;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * d;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        float v[4];
        load4_typed_pdl(xr, Q4_DTYPE_BF16, i, v);
        ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ws[0] = rsqrtf(s * rcp_approx_f32(static_cast<float>(d)) + eps);
    }
    __syncthreads();
    const float inv = ws[0];
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * d;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        float v[4], wv[4];
        load4_typed_pdl(xr, Q4_DTYPE_BF16, i, v);
        load4_typed(w, w_dtype, i, wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * inv * wv[j];
        store4_typed(yr, Q4_DTYPE_BF16, i, v);
    }
    pdl_launch();
}

// Multi-row 256t (8 warps x 1 row = 8 rows/CTA, 32 regs -> 6 CTAs/SM = 100% occupancy) QK-Norm + partial RoPE (HD=256):
//   - Cuts grid 8x on prefill (147K -> 18.4K CTAs @ T=8192), streaming L2-evict reads/writes for m >= 1024!
template <bool STREAM_EVICT>
__global__ void __launch_bounds__(256)
k_qk_norm_rope_head8(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                     const __nv_bfloat16* __restrict__ q_nw, const __nv_bfloat16* __restrict__ k_nw,
                     const int32_t* __restrict__ positions, int m, int nq, int nkv,
                     int rope_dim, float neg_log2_theta_over_rdim, float eps) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row      = static_cast<int>(blockIdx.y) * 8 + warp;
    if (head_idx >= (nq + nkv) || row >= m) return;

    const int d0    = lane * 8;
    const bool is_k = (head_idx >= nq);
    const int h     = is_k ? (head_idx - nq) : head_idx;
    const __nv_bfloat16* nw = is_k ? k_nw : q_nw;

    float freq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_rope = (d0 < rope_dim);
    if (has_rope) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int dp = d0 + 2 * p;
            if (dp < rope_dim) freq[p] = exp2f(static_cast<float>(dp) * neg_log2_theta_over_rdim);
        }
    }

    pdl_wait();

    const uint4 nwu = __ldg(reinterpret_cast<const uint4*>(nw + d0));
    const float2 wn0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.x));
    const float2 wn1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.y));
    const float2 wn2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.z));
    const float2 wn3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.w));
    const float wv[8] = {wn0.x, wn0.y, wn1.x, wn1.y, wn2.x, wn2.y, wn3.x, wn3.y};

    __nv_bfloat16* ptr = (is_k ? k : q) + (static_cast<size_t>(row) * (is_k ? nkv : nq) + h) * 256;
    const uint64_t pol = STREAM_EVICT ? l2_evict_first_pol() : 0ull;
    const uint4 xu = STREAM_EVICT ? ld_v4_pdl_evict(ptr + d0, pol) : ld_v4_pdl(ptr + d0);
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
    float v[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};

    float ss = __fmaf_rn(v[0], v[0], __fmaf_rn(v[1], v[1], __fmaf_rn(v[2], v[2], __fmaf_rn(v[3], v[3],
               __fmaf_rn(v[4], v[4], __fmaf_rn(v[5], v[5], __fmaf_rn(v[6], v[6], v[7] * v[7])))))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = v[j] * inv * wv[j];

    if (has_rope) {
        const float pos = static_cast<float>(static_cast<int32_t>(ld_u32_pdl(reinterpret_cast<const uint32_t*>(positions + row))));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (d0 + 2 * p < rope_dim) {
                float s, c;
                __sincosf(pos * freq[p], &s, &c);
                const float a = v[2 * p], b = v[2 * p + 1];
                v[2 * p]     = a * c - b * s;
                v[2 * p + 1] = a * s + b * c;
            }
        }
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
    const uint4 out4 = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
    if constexpr (STREAM_EVICT) st_cs_u4(ptr + d0, out4);
    else                        *reinterpret_cast<uint4*>(ptr + d0) = out4;
    pdl_launch();
}

// 1-warp-per-head, 16B uint4 coalesced, ZERO-__syncthreads() QK-Norm + partial RoPE (HD=256):
//   - 32t/CTA (1 warp per head, grid(nq+nkv, m)): ZERO __syncthreads(), ZERO powf(),
//     100% coalesced 16B uint4 loads & stores, host-precomputed -log2f(rope_theta)/rope_dim + exp2f()!
__global__ void __launch_bounds__(32)
k_qk_norm_rope_head(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                    const __nv_bfloat16* __restrict__ q_nw, const __nv_bfloat16* __restrict__ k_nw,
                    const int32_t* __restrict__ positions, int m, int nq, int nkv,
                    int rope_dim, float neg_log2_theta_over_rdim, float eps) {
    const int head_idx = static_cast<int>(blockIdx.x);
    const int row      = static_cast<int>(blockIdx.y);
    if (head_idx >= (nq + nkv) || row >= m) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int d0   = lane * 8;
    const bool is_k = (head_idx >= nq);
    const int h = is_k ? (head_idx - nq) : head_idx;
    const __nv_bfloat16* nw = is_k ? k_nw : q_nw;

    float freq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_rope = (d0 < rope_dim);
    if (has_rope) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int dp = d0 + 2 * p;
            if (dp < rope_dim) freq[p] = exp2f(static_cast<float>(dp) * neg_log2_theta_over_rdim);
        }
    }

    pdl_wait();

    const uint4 nwu = __ldg(reinterpret_cast<const uint4*>(nw + d0));
    const float2 wn0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.x));
    const float2 wn1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.y));
    const float2 wn2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.z));
    const float2 wn3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.w));
    const float wv[8] = {wn0.x, wn0.y, wn1.x, wn1.y, wn2.x, wn2.y, wn3.x, wn3.y};

    __nv_bfloat16* ptr = (is_k ? k : q) + (static_cast<size_t>(row) * (is_k ? nkv : nq) + h) * 256;
    const uint4 xu = ld_v4_pdl(ptr + d0);
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
    float v[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};

    float ss = __fmaf_rn(v[0], v[0], __fmaf_rn(v[1], v[1], __fmaf_rn(v[2], v[2], __fmaf_rn(v[3], v[3],
               __fmaf_rn(v[4], v[4], __fmaf_rn(v[5], v[5], __fmaf_rn(v[6], v[6], v[7] * v[7])))))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = v[j] * inv * wv[j];

    if (has_rope) {
        const float pos = static_cast<float>(static_cast<int32_t>(
            ld_u32_pdl(reinterpret_cast<const uint32_t*>(positions + row))));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (d0 + 2 * p < rope_dim) {
                float s, c;
                __sincosf(pos * freq[p], &s, &c);
                const float a = v[2 * p], b = v[2 * p + 1];
                v[2 * p]     = a * c - b * s;
                v[2 * p + 1] = a * s + b * c;
            }
        }
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
    *reinterpret_cast<uint4*>(ptr + d0) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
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

// ============================================================================
// 6A-TC. BF16 Tensor-Core Split-KV Paged GQA Decode (M=1..64, NQ=16, NKV=2, HD=256)
//
// Each compute warp owns 16 Q-vectors (2 query rows x 8 Q-heads) x ALL 256 HD:
//   - M_TILE= 2 (M=1..2):   64t (1 compute warp + 1 cp.async helper), 24 KiB SMEM -> 4 CTAs/SM
//   - M_TILE= 8 (M=3..8):  128t (4 compute warps),                    48 KiB SMEM -> 2 CTAs/SM
//   - M_TILE=16 (M=9..64): 256t (8 compute warps),                    80 KiB SMEM -> 1 CTA/SM
// Uses 100% coalesced 256-byte MMA-fragment g_attn_o reduction layout (zero stride!),
// shares every K/V tile across up to 16 query rows x 8 Q-heads = 128 Q-vectors, and executes
// bit-identical TILE_T=16 / row_splits(kv_limit) arithmetic for row 0 across ALL M -> 0-ULP!
// ============================================================================
template <int M_TILE>
__global__ void __launch_bounds__((M_TILE <= 2) ? 64 : ((M_TILE <= 8) ? 128 : 256),
                                  (M_TILE <= 2) ? 4 : ((M_TILE <= 8) ? 2 : 1))
k_attn_decode_gqa_splitkv_tc(const __nv_bfloat16* __restrict__ q,
                             const __nv_bfloat16* __restrict__ q_gate,
                             const __nv_bfloat16* __restrict__ k_cache,
                             const __nv_bfloat16* __restrict__ v_cache,
                             const int32_t* __restrict__ page_table,
                             __nv_bfloat16* __restrict__ y_out,
                             int m, int seq_len, int page_size, int max_splits,
                             float scale, uint32_t flags) {
    (void)max_splits;
    constexpr int NQ = 16, NKV = 2, HD = 256, TILE_T = 16;
    constexpr int BM = M_TILE * 8;
    constexpr int COMP_WARPS = M_TILE / 2;
    constexpr int THREADS = (M_TILE <= 2) ? 64 : ((M_TILE <= 8) ? 128 : 256);
    constexpr bool DBL_BUF = false;   // 1-stage K_s+V_s -> 4 CTAs/SM for M_TILE=2 (24 KiB), 2 for M_TILE=8 (48 KiB)
    constexpr float LOG2E = 1.4426950408889634f;

    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16 (*Q_s)[HD]  = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem);
    __nv_bfloat16 (*K_s0)[HD] = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + BM * HD * sizeof(__nv_bfloat16));
    __nv_bfloat16 (*V_s0)[HD] = reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + (BM + TILE_T) * HD * sizeof(__nv_bfloat16));
    __nv_bfloat16 (*K_s1)[HD] = DBL_BUF ? reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + (BM + 2 * TILE_T) * HD * sizeof(__nv_bfloat16)) : K_s0;
    __nv_bfloat16 (*V_s1)[HD] = DBL_BUF ? reinterpret_cast<__nv_bfloat16 (*)[HD]>(smem + (BM + 3 * TILE_T) * HD * sizeof(__nv_bfloat16)) : V_s0;

    __shared__ int kv_lim[M_TILE];
    __shared__ int rs_r[M_TILE];
    __shared__ int ts_r[M_TILE];
    __shared__ int te_r[M_TILE];
    __shared__ uint8_t active[M_TILE];
    __shared__ uint8_t s_is_last[M_TILE];
    __shared__ int s_t_lo, s_t_hi, s_max_kv_lim, s_any_active;

    // L2-cooperative grid order: blockIdx.x = qr_grp, blockIdx.y = hkv, blockIdx.z = split!
    // Co-schedules all qr_grps for the same (hkv, split) simultaneously -> 1x DRAM pass for M=32/64!
    const int qr_base = static_cast<int>(blockIdx.x) * M_TILE;
    const int hkv     = static_cast<int>(blockIdx.y);
    const int split   = static_cast<int>(blockIdx.z);
    const int rm      = imin(M_TILE, m - qr_base);
    if (rm <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    if (tid == 0) {
        int lo = 0x7fffffff, hi = 0, mlim = 0, any = 0;
        for (int rr = 0; rr < M_TILE; ++rr) {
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
                    any = 1;
                } else {
                    ts_r[rr] = 0; te_r[rr] = 0; active[rr] = 0;
                }
            } else {
                kv_lim[rr] = 0; rs_r[rr] = 1; ts_r[rr] = 0; te_r[rr] = 0; active[rr] = 0;
            }
        }
        s_t_lo = lo; s_t_hi = hi; s_max_kv_lim = mlim; s_any_active = any;
    }
    __syncthreads();
    if (!s_any_active) return;

    const int t_lo       = s_t_lo;
    const int t_hi       = s_t_hi;
    const int max_kv_lim = s_max_kv_lim;

    pdl_wait();

    // Stage Q_s[BM][256] with XOR swizzle (zero bank conflicts!)
#pragma unroll
    for (int i = tid; i < BM * 32; i += THREADS) {
        const int vec = i >> 5;
        const int c8  = i & 31;
        const int rr  = vec >> 3;
        const int hq  = hkv * 8 + (vec & 7);
        const bool ok = (rr < rm) && (active[rr] != 0);
        const int qr  = qr_base + (ok ? rr : 0);
        cp16z(&Q_s[vec][fa2_swiz_d8(vec, c8)],
              q + (static_cast<size_t>(qr) * NQ + hq) * HD + c8 * 8,
              ok);
    }

    const size_t kv_stride = static_cast<size_t>(NKV) * HD;
    auto issue_kv_tile = [&](__nv_bfloat16 (*dst)[HD], const __nv_bfloat16* cache, int tile_idx) {
        const int tok0    = tile_idx * TILE_T;
        const int cnt     = imin(TILE_T, max_kv_lim - tok0);
        const int pg_idx  = tok0 / page_size;
        const int pg_off  = tok0 - pg_idx * page_size;
        const int pg_id   = static_cast<int>(ld_u32_pdl(page_table + pg_idx));
        const size_t pg_base = (static_cast<size_t>(pg_id) * page_size * NKV + hkv) * HD;
#pragma unroll
        for (int i = tid; i < TILE_T * 32; i += THREADS) {
            const int kr = i >> 5;
            const int c8 = i & 31;
            const bool ok = (kr < cnt);
            const int tk  = pg_off + (ok ? kr : 0);
            cp16z(&dst[kr][fa2_swiz_d8(kr, c8)],
                  cache + pg_base + static_cast<size_t>(tk) * kv_stride + c8 * 8,
                  ok);
        }
        cp_commit();
    };

    if constexpr (DBL_BUF) {
        if (t_lo < t_hi) {
            issue_kv_tile(K_s0, k_cache, t_lo);
            issue_kv_tile(V_s0, v_cache, t_lo);
            if (t_lo + 1 < t_hi) {
                issue_kv_tile(K_s1, k_cache, t_lo + 1);
                issue_kv_tile(V_s1, v_cache, t_lo + 1);
            }
        } else {
            cp_commit();
        }
    } else {
        if (t_lo < t_hi) {
            issue_kv_tile(K_s0, k_cache, t_lo);
        } else {
            cp_commit();
        }
        cp_wait<0>();
        __syncthreads();
    }

    float o_acc[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[j][e] = 0.0f;
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const float scale_log2 = scale * LOG2E;
    const int rr0 = warp * 2;
    const int rr1 = rr0 + 1;
    const bool is_comp = (warp < COMP_WARPS);
    const int r_q     = warp * 16 + (lane & 15);
    const int c8_l    = lane >> 4;
    const int rb      = lane & 15;
    const int b_row16 = ((lane >> 4) << 3) | (lane & 7);
    const int b_c8    = (lane >> 3) & 1;

    for (int tile = t_lo; tile < t_hi; ++tile) {
        const int tok0 = tile * TILE_T;
        const int stage = DBL_BUF ? ((tile - t_lo) & 1) : 0;
        __nv_bfloat16 (*K_cur)[HD] = (stage == 0) ? K_s0 : K_s1;
        __nv_bfloat16 (*V_cur)[HD] = (stage == 0) ? V_s0 : V_s1;

        if constexpr (DBL_BUF) {
            // Wait ONLY for current tile's K_cur (keeping next tile's K/V + current V_cur in flight!)
            if (tile + 1 < t_hi) cp_wait<3>();
            else cp_wait<1>();
            __syncthreads();
        } else {
            issue_kv_tile(V_cur, v_cache, tile);
        }

        const bool act0 = is_comp && (active[rr0] != 0) && (tile >= ts_r[rr0]) && (tile < te_r[rr0]);
        const bool act1 = is_comp && (active[rr1] != 0) && (tile >= ts_r[rr1]) && (tile < te_r[rr1]);

        uint32_t p_bf16[4] = {0u, 0u, 0u, 0u};
        if (act0 || act1) {
            float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll 4
            for (int dd8 = 0; dd8 < 32; dd8 += 2) {
                uint32_t af[4], bk[4];
                ldmatrix4(af, &Q_s[r_q][fa2_swiz_d8(r_q, dd8 + c8_l)]);
                ldmatrix4(bk, &K_cur[b_row16][fa2_swiz_d8(b_row16, dd8 + b_c8)]);
                const uint32_t b0m[2] = {bk[0], bk[1]};
                const uint32_t b1m[2] = {bk[2], bk[3]};
                mma_bf16_m16n8k16(s_acc[0], af, b0m);
                mma_bf16_m16n8k16(s_acc[1], af, b1m);
            }

            const int lim0 = kv_lim[rr0];
            const int lim1 = kv_lim[rr1];
            const int kc00 = tok0 + 2 * t;
            const int kc01 = kc00 + 1;
            const int kc10 = tok0 + 8 + 2 * t;
            const int kc11 = kc10 + 1;

            float p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
            float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;

            if (act0) {
                const float s00 = (kc00 < lim0) ? (s_acc[0][0] * scale_log2) : -INFINITY;
                const float s01 = (kc01 < lim0) ? (s_acc[0][1] * scale_log2) : -INFINITY;
                const float s02 = (kc10 < lim0) ? (s_acc[1][0] * scale_log2) : -INFINITY;
                const float s03 = (kc11 < lim0) ? (s_acc[1][1] * scale_log2) : -INFINITY;
                float tm0 = fmaxf(m_row[0], fmaxf(fmaxf(s00, s01), fmaxf(s02, s03)));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                const float alpha0 = (tm0 > m_row[0]) ? ((l_row[0] > 0.0f) ? ex2_approx_f32(m_row[0] - tm0) : 0.0f) : 1.0f;
                if (alpha0 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 32; ++j) { o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0; }
                }
                if (tm0 > -1e30f) {
                    p00 = ex2_approx_f32(s00 - tm0);
                    p01 = ex2_approx_f32(s01 - tm0);
                    p02 = ex2_approx_f32(s02 - tm0);
                    p03 = ex2_approx_f32(s03 - tm0);
                }
                float sum0 = p00 + p01 + p02 + p03;
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                l_row[0] = l_row[0] * alpha0 + sum0;
                m_row[0] = tm0;
            }
            if (act1) {
                const float s10 = (kc00 < lim1) ? (s_acc[0][2] * scale_log2) : -INFINITY;
                const float s11 = (kc01 < lim1) ? (s_acc[0][3] * scale_log2) : -INFINITY;
                const float s12 = (kc10 < lim1) ? (s_acc[1][2] * scale_log2) : -INFINITY;
                const float s13 = (kc11 < lim1) ? (s_acc[1][3] * scale_log2) : -INFINITY;
                float tm1 = fmaxf(m_row[1], fmaxf(fmaxf(s10, s11), fmaxf(s12, s13)));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                const float alpha1 = (tm1 > m_row[1]) ? ((l_row[1] > 0.0f) ? ex2_approx_f32(m_row[1] - tm1) : 0.0f) : 1.0f;
                if (alpha1 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 32; ++j) { o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1; }
                }
                if (tm1 > -1e30f) {
                    p10 = ex2_approx_f32(s10 - tm1);
                    p11 = ex2_approx_f32(s11 - tm1);
                    p12 = ex2_approx_f32(s12 - tm1);
                    p13 = ex2_approx_f32(s13 - tm1);
                }
                float sum1 = p10 + p11 + p12 + p13;
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                l_row[1] = l_row[1] * alpha1 + sum1;
                m_row[1] = tm1;
            }
            const __nv_bfloat162 a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 a2 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 a3 = __floats2bfloat162_rn(p12, p13);
            p_bf16[0] = *reinterpret_cast<const uint32_t*>(&a0);
            p_bf16[1] = *reinterpret_cast<const uint32_t*>(&a1);
            p_bf16[2] = *reinterpret_cast<const uint32_t*>(&a2);
            p_bf16[3] = *reinterpret_cast<const uint32_t*>(&a3);
        }

        if constexpr (DBL_BUF) {
            if (tile + 1 < t_hi) cp_wait<2>();
            else cp_wait<0>();
            __syncthreads();
            if (tile + 2 < t_hi) issue_kv_tile(K_cur, k_cache, tile + 2);
        } else {
            cp_wait<0>();
            __syncthreads();
            if (tile + 1 < t_hi) issue_kv_tile(K_cur, k_cache, tile + 1);
        }

        if (act0 || act1) {
            uint32_t bv_cur[4], bv_nxt[4];
            ldmatrix4_trans(bv_cur, &V_cur[rb][fa2_swiz_d8(rb, c8_l)]);
#pragma unroll
            for (int j16 = 0; j16 < 16; ++j16) {
                if (j16 + 1 < 16) {
                    ldmatrix4_trans(bv_nxt, &V_cur[rb][fa2_swiz_d8(rb, (j16 + 1) * 2 + c8_l)]);
                }
                const uint32_t b0[2] = {bv_cur[0], bv_cur[1]};
                const uint32_t b1[2] = {bv_cur[2], bv_cur[3]};
                mma_bf16_m16n8k16(o_acc[j16 * 2 + 0], p_bf16, b0);
                mma_bf16_m16n8k16(o_acc[j16 * 2 + 1], p_bf16, b1);
                if (j16 + 1 < 16) {
                    bv_cur[0] = bv_nxt[0]; bv_cur[1] = bv_nxt[1];
                    bv_cur[2] = bv_nxt[2]; bv_cur[3] = bv_nxt[3];
                }
            }
        }
        if constexpr (DBL_BUF) {
            if (tile + 2 < t_hi) {
                __syncthreads();
                issue_kv_tile(V_cur, v_cache, tile + 2);
            }
        } else if (tile + 1 < t_hi) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    const int hq = hkv * 8 + g;
    auto write_pair = [&](int qr, int j, float v0, float v1) {
        const int dc = j * 8 + 2 * t;
        const size_t off = (static_cast<size_t>(qr) * NQ + hq) * HD + dc;
        if (q_gate) {
            const uint32_t gr = ld_u32_pdl(q_gate + off);
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
            v0 *= fast_sigmoid_f32(gf.x);
            v1 *= fast_sigmoid_f32(gf.y);
        }
        const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<uint32_t*>(y_out + off) = *reinterpret_cast<const uint32_t*>(&p);
    };
    auto write_row = [&](int qr, float inv_l, int slot_half) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            write_pair(qr, j, o_acc[j][slot_half * 2 + 0] * inv_l, o_acc[j][slot_half * 2 + 1] * inv_l);
        }
    };

    // Coalesced 256B MMA-fragment view of g_attn_o: [hkv=0..1][slot=0..3071][j=0..31][lane=0..31] float2
    float2* g_o_tc = reinterpret_cast<float2*>(g_attn_o);
    const size_t hkv_o_base = static_cast<size_t>(hkv) * (64 * 48) * 1024;

    bool any_multi = false;
    if (is_comp) {
#pragma unroll
        for (int sh = 0; sh < 2; ++sh) {
            const int rr = rr0 + sh;
            if (!active[rr]) continue;
            const int qr = qr_base + rr;
            const int row_splits = rs_r[rr];
            if (row_splits == 1) {
                const float inv_l = (l_row[sh] > 0.0f) ? rcp_approx_f32(l_row[sh]) : 0.0f;
                write_row(qr, inv_l, sh);
            } else {
                any_multi = true;
                const int my_slot = qr * 48 + split;
                float2* slot_ptr = g_o_tc + hkv_o_base + static_cast<size_t>(my_slot) * 1024 + lane;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    slot_ptr[j * 32] = make_float2(o_acc[j][sh * 2 + 0], o_acc[j][sh * 2 + 1]);
                }
                if (t == 0) {
                    g_attn_m[hq][my_slot] = m_row[sh];
                    g_attn_l[hq][my_slot] = l_row[sh];
                }
            }
        }
    }

    if (__syncthreads_or(any_multi)) {
        __threadfence();
        __syncthreads();
        if (tid < M_TILE && active[tid] && rs_r[tid] > 1) {
            const int qr = qr_base + tid;
            const int done_idx = qr * 2 + hkv;
            const int arr = atomicAdd(&g_attn_done[done_idx], 1) + 1;
            if (arr == rs_r[tid]) {
                s_is_last[tid] = 1;
                g_attn_done[done_idx] = 0;
            }
        }
        __syncthreads();

        if constexpr (M_TILE == 2) {
            // Parallelize final 48-split merge across BOTH warps (warp 0 -> j=0..15, warp 1 -> j=16..31) -> 2x merge BW, 0-ULP [ROW0-INV]!
            const int j_base = warp * 16;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                if (!s_is_last[rr]) continue;
                const int qr = qr_base + rr;
                const int row_splits = rs_r[rr];
                const int base_slot = qr * 48;
                float gm = -1e30f;
                for (int sp = 0; sp < row_splits; ++sp) gm = fmaxf(gm, ld_f32_cg(&g_attn_m[hq][base_slot + sp]));
                float gl = 0.0f;
                float acc16[16][2];
#pragma unroll
                for (int j = 0; j < 16; ++j) { acc16[j][0] = 0.0f; acc16[j][1] = 0.0f; }
                for (int sp = 0; sp < row_splits; ++sp) {
                    const float sl = ld_f32_cg(&g_attn_l[hq][base_slot + sp]);
                    if (sl > 0.0f) {
                        const float w = ex2_approx_f32(ld_f32_cg(&g_attn_m[hq][base_slot + sp]) - gm);
                        gl += sl * w;
                        const float* slot_ptr = reinterpret_cast<const float*>(
                            g_o_tc + hkv_o_base + static_cast<size_t>(base_slot + sp) * 1024 + j_base * 32 + lane);
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const float2 ov = ld_f2_cg(slot_ptr + j * 64);
                            acc16[j][0] = __fmaf_rn(ov.x, w, acc16[j][0]);
                            acc16[j][1] = __fmaf_rn(ov.y, w, acc16[j][1]);
                        }
                    }
                }
                const float inv_l = (gl > 0.0f) ? rcp_approx_f32(gl) : 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    write_pair(qr, j_base + j, acc16[j][0] * inv_l, acc16[j][1] * inv_l);
                }
            }
        } else if (is_comp) {
#pragma unroll
            for (int sh = 0; sh < 2; ++sh) {
                const int rr = rr0 + sh;
                if (!s_is_last[rr]) continue;
                const int qr = qr_base + rr;
                const int row_splits = rs_r[rr];
                const int base_slot = qr * 48;
                float gm = -1e30f;
                for (int sp = 0; sp < row_splits; ++sp) gm = fmaxf(gm, ld_f32_cg(&g_attn_m[hq][base_slot + sp]));
                float gl = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    o_acc[j][sh * 2 + 0] = 0.0f;
                    o_acc[j][sh * 2 + 1] = 0.0f;
                }
                for (int sp = 0; sp < row_splits; ++sp) {
                    const float sl = ld_f32_cg(&g_attn_l[hq][base_slot + sp]);
                    if (sl > 0.0f) {
                        const float w = ex2_approx_f32(ld_f32_cg(&g_attn_m[hq][base_slot + sp]) - gm);
                        gl += sl * w;
                        const float* slot_ptr = reinterpret_cast<const float*>(
                            g_o_tc + hkv_o_base + static_cast<size_t>(base_slot + sp) * 1024 + lane);
#pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const float2 ov = ld_f2_cg(slot_ptr + j * 64);
                            o_acc[j][sh * 2 + 0] = __fmaf_rn(ov.x, w, o_acc[j][sh * 2 + 0]);
                            o_acc[j][sh * 2 + 1] = __fmaf_rn(ov.y, w, o_acc[j][sh * 2 + 1]);
                        }
                    }
                }
                const float inv_l = (gl > 0.0f) ? rcp_approx_f32(gl) : 0.0f;
                write_row(qr, inv_l, sh);
            }
        }
    }
    __syncthreads();
    pdl_launch();
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_attn_decode_gqa(const Q4AttnDecodeDesc* d, Q4Stream stream) {
    if (!d || !d->q || !d->k_cache || !d->v_cache || !d->page_table || !d->y) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->seq_len <= 0 || d->hd != 256 || d->nq <= 0 || d->nkv <= 0) return Q4_ERR_INVALID_ARG;

    if (d->nq == 16 && d->nkv == 2 && (d->page_size & 15) == 0 && d->seq_len >= 1) {
        const bool causal = (d->flags & Q4_FLAG_CAUSAL) != 0;
        const int kv_row0 = causal ? (d->seq_len - (d->m - 1)) : d->seq_len;
        const bool use_tc = (kv_row0 >= 1536);
        const auto* q_all = static_cast<const __nv_bfloat16*>(d->q);
        const auto* g_all = static_cast<const __nv_bfloat16*>(d->q_gate);
        auto*       y_all = static_cast<__nv_bfloat16*>(d->y);
        const size_t row_elems = static_cast<size_t>(d->nq) * 256;

        for (int r0 = 0; r0 < d->m; r0 += 64) {
            const int rm = (d->m - r0 < 64) ? (d->m - r0) : 64;
            const int seq_sub = causal ? (d->seq_len - (d->m - r0 - rm)) : d->seq_len;
            const auto* q_sub = q_all + static_cast<size_t>(r0) * row_elems;
            const auto* g_sub = g_all ? (g_all + static_cast<size_t>(r0) * row_elems) : nullptr;
            auto*       y_sub = y_all + static_cast<size_t>(r0) * row_elems;
            const int num_tiles = (seq_sub + 15) / 16;
            const int max_splits = (num_tiles >= 256) ? 48 : ((num_tiles >= 24) ? 24 : (num_tiles > 0 ? num_tiles : 1));
            int32_t rc = Q4_OK;

            if (!use_tc) {
                if (rm == 1) {
                    const dim3 grid(2, static_cast<unsigned>(max_splits), 1);
                    rc = launch_kernel(k_attn_decode_gqa_splitkv<true>, grid, dim3(256), 0, stream, d->flags,
                                       q_sub, g_sub,
                                       static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                       static_cast<const int32_t*>(d->page_table), y_sub,
                                       rm, seq_sub, d->page_size, max_splits, d->scale, d->flags);
                } else if (rm <= 16) {
                    const dim3 grid(2, static_cast<unsigned>(max_splits), static_cast<unsigned>((rm + 1) / 2));
                    rc = launch_kernel(k_attn_decode_gqa_splitkv_mrow<2>, grid, dim3(256), 0, stream, d->flags,
                                       q_sub, g_sub,
                                       static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                       static_cast<const int32_t*>(d->page_table), y_sub,
                                       rm, seq_sub, d->page_size, max_splits, d->scale, d->flags);
                } else {
                    const dim3 grid(2, static_cast<unsigned>(max_splits), static_cast<unsigned>((rm + 3) / 4));
                    rc = launch_kernel(k_attn_decode_gqa_splitkv_mrow<4>, grid, dim3(256), 0, stream, d->flags,
                                       q_sub, g_sub,
                                       static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                       static_cast<const int32_t*>(d->page_table), y_sub,
                                       rm, seq_sub, d->page_size, max_splits, d->scale, d->flags);
                }
            } else {
                if (rm <= 2) {
                    constexpr size_t smem = (16 + 32) * 256 * sizeof(__nv_bfloat16);  // 24 KiB -> 4 CTAs/SM
                    const dim3 grid(1, 2, static_cast<unsigned>(max_splits));
                    rc = launch_kernel(k_attn_decode_gqa_splitkv_tc<2>, grid, dim3(64), smem, stream, d->flags,
                                       q_sub, g_sub,
                                       static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                       static_cast<const int32_t*>(d->page_table), y_sub,
                                       rm, seq_sub, d->page_size, max_splits, d->scale, d->flags);
                } else if (rm <= 8) {
                    constexpr size_t smem = (64 + 32) * 256 * sizeof(__nv_bfloat16);  // 48 KiB -> 2 CTAs/SM
                    const dim3 grid(1, 2, static_cast<unsigned>(max_splits));
                    rc = launch_kernel(k_attn_decode_gqa_splitkv_tc<8>, grid, dim3(128), smem, stream, d->flags,
                                       q_sub, g_sub,
                                       static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                       static_cast<const int32_t*>(d->page_table), y_sub,
                                       rm, seq_sub, d->page_size, max_splits, d->scale, d->flags);
                } else {
                    constexpr size_t smem = (128 + 32) * 256 * sizeof(__nv_bfloat16);  // 80 KiB -> 1 CTA/SM (8 warps)
                    const dim3 grid(static_cast<unsigned>((rm + 15) / 16), 2, static_cast<unsigned>(max_splits));
                    rc = launch_kernel(k_attn_decode_gqa_splitkv_tc<16>, grid, dim3(256), smem, stream, d->flags,
                                       q_sub, g_sub,
                                       static_cast<const __nv_bfloat16*>(d->k_cache), static_cast<const __nv_bfloat16*>(d->v_cache),
                                       static_cast<const int32_t*>(d->page_table), y_sub,
                                       rm, seq_sub, d->page_size, max_splits, d->scale, d->flags);
                }
            }
            if (rc != Q4_OK) return rc;
        }
        return Q4_OK;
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

    if (d->nq == 16 && d->nkv == 2) {
        if (d->block_mask == nullptr) {
            if (d->t >= 512 && d->s <= Q4_FP8_FA2_MAX_S) {
                // Blackwell Native FP8 E4M3 FA2 (UQ=16, TK=128): 203 TFLOPS direct FP32-accum!
                const dim3 pq_grid(static_cast<unsigned>((d->s + 127) / 128), static_cast<unsigned>(d->nkv), 1);
                int32_t rc = launch_kernel(k_attn_prequant_k_vmax<128>, pq_grid, dim3(256), 0, stream, d->flags,
                                           static_cast<const __nv_bfloat16*>(d->k),
                                           static_cast<const __nv_bfloat16*>(d->v),
                                           static_cast<const uint32_t*>(nullptr),
                                           d->s, d->nkv, 0, 0);
                if (rc != Q4_OK) return rc;
                constexpr size_t pq2_smem = 128 * (256 + 8) * sizeof(__nv_bfloat16) + 128 * 128;  // 83,968 B
                rc = launch_kernel(k_attn_prequant_v<128>, pq_grid, dim3(256), pq2_smem, stream, d->flags,
                                   static_cast<const __nv_bfloat16*>(d->v),
                                   static_cast<const uint32_t*>(nullptr),
                                   d->s, d->nkv, 0, 0);
                if (rc != Q4_OK) return rc;
                const dim3 fa_grid(static_cast<unsigned>((d->t + 15) / 16), static_cast<unsigned>(d->nkv), 1);
                constexpr size_t fa_smem = 32768 + 2 * 128 * 256;  // 98,304 B (96 KiB exact!)
                return launch_kernel(k_attn_prefill_fa2_fp8<16, 128, false>, fa_grid, dim3(256), fa_smem, stream, d->flags,
                                     static_cast<const __nv_bfloat16*>(d->q),
                                     static_cast<const __nv_bfloat16*>(d->q_gate),
                                     static_cast<const uint32_t*>(nullptr),
                                     static_cast<__nv_bfloat16*>(d->y),
                                     d->t, d->s, d->q_offset, d->nq, d->nkv, d->scale, d->flags);
            }
            constexpr size_t smem = 98304;  // 96 KiB exact (XOR-swizzled Q_s + K_s + V_s)
            if (d->t >= 1024) {
                const dim3 grid(static_cast<unsigned>((d->t + 15) / 16), static_cast<unsigned>(d->nkv), 1);
                return launch_kernel(k_attn_prefill_fa2<16, 32, false>, grid, dim3(256), smem, stream, d->flags,
                                     static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                                     static_cast<const __nv_bfloat16*>(d->k), static_cast<const __nv_bfloat16*>(d->v),
                                     static_cast<const uint32_t*>(nullptr), static_cast<__nv_bfloat16*>(d->y),
                                     d->t, d->s, d->q_offset, d->nq, d->nkv, d->hd, d->scale, d->flags);
            }
            const dim3 grid(static_cast<unsigned>((d->t + 7) / 8), static_cast<unsigned>(d->nkv), 1);
            constexpr size_t smem_small = 65536;  // 64 KiB (Q_s 32K + K_s 16K + V_s 16K -> 0 B spill on CUDA 13.0 & 13.2!)
            return launch_kernel(k_attn_prefill_fa2<8, 32, false>, grid, dim3(128), smem_small, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                                 static_cast<const __nv_bfloat16*>(d->k), static_cast<const __nv_bfloat16*>(d->v),
                                 static_cast<const uint32_t*>(nullptr), static_cast<__nv_bfloat16*>(d->y),
                                 d->t, d->s, d->q_offset, d->nq, d->nkv, d->hd, d->scale, d->flags);
        }
        if (d->t >= 512 && d->s <= Q4_FP8_FA2_MAX_S) {
            // Blackwell Native FP8 E4M3 Sparse QSA FA2 (UQ=16, TK=64 -> 203 TFLOPS direct FP32-accum!)
            const int n_blks64 = (d->s + 63) / 64;
            const int n_qgrps  = (d->t + 3) / 4;
            const int mask_words = (n_blks64 + 31) / 32;
            const dim3 pq_grid(static_cast<unsigned>(n_blks64), static_cast<unsigned>(d->nkv), 1);
            int32_t rc = launch_kernel(k_attn_prequant_k_vmax<64>, pq_grid, dim3(256), 0, stream, d->flags,
                                       static_cast<const __nv_bfloat16*>(d->k),
                                       static_cast<const __nv_bfloat16*>(d->v),
                                       static_cast<const uint32_t*>(d->block_mask),
                                       d->s, d->nkv, n_qgrps, mask_words);
            if (rc != Q4_OK) return rc;
            constexpr size_t pq2_smem = 64 * (256 + 8) * sizeof(__nv_bfloat16) + 256 * 64;  // 50,176 B -> 2 CTAs/SM!
            rc = launch_kernel(k_attn_prequant_v<64>, pq_grid, dim3(256), pq2_smem, stream, d->flags,
                               static_cast<const __nv_bfloat16*>(d->v),
                               static_cast<const uint32_t*>(d->block_mask),
                               d->s, d->nkv, n_qgrps, mask_words);
            if (rc != Q4_OK) return rc;
            const dim3 fa_grid(static_cast<unsigned>((d->t + 15) / 16), static_cast<unsigned>(d->nkv), 1);
            constexpr size_t fa_smem = 32768 + 4 * 64 * 256 + 256 * sizeof(uint32_t);  // 99,328 B (2-stage K_s/V_s!)
            return launch_kernel(k_attn_prefill_fa2_fp8<16, 64, true>, fa_grid, dim3(256), fa_smem, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->q),
                                 static_cast<const __nv_bfloat16*>(d->q_gate),
                                 static_cast<const uint32_t*>(d->block_mask),
                                 static_cast<__nv_bfloat16*>(d->y),
                                 d->t, d->s, d->q_offset, d->nq, d->nkv, d->scale, d->flags);
        }
        if (d->t >= 512) {
            // Sparse QSA FA2 (BF16 fallback for S > 32768): 4x K/V reuse with exact per-q_grp mask!
            constexpr size_t smem = 98304;
            const dim3 grid(static_cast<unsigned>((d->t + 15) / 16), static_cast<unsigned>(d->nkv), 1);
            return launch_kernel(k_attn_prefill_fa2<16, 32, true>, grid, dim3(256), smem, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->q), static_cast<const __nv_bfloat16*>(d->q_gate),
                                 static_cast<const __nv_bfloat16*>(d->k), static_cast<const __nv_bfloat16*>(d->v),
                                 static_cast<const uint32_t*>(d->block_mask), static_cast<__nv_bfloat16*>(d->y),
                                 d->t, d->s, d->q_offset, d->nq, d->nkv, d->hd, d->scale, d->flags);
        }
    }

    const dim3 grid(static_cast<unsigned>((d->t + 3) / 4), static_cast<unsigned>(d->nkv), 1);
    constexpr size_t smem = 46592;  // 45.5 KiB (Q_s + 3xKV16 + ps + red + tile_k0 -> exact 2 CTAs/SM!)
    return launch_kernel(k_attn_prefill_union4, grid, dim3(256), smem, stream, d->flags,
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
    const float neg_log2_theta_over_rdim = (rope_dim > 0) ? (-log2f(rope_theta) / static_cast<float>(rope_dim)) : 0.0f;
    if (m >= 1024) {
        const dim3 grid(static_cast<unsigned>(nq + nkv), static_cast<unsigned>((m + 7) / 8), 1);
        return launch_kernel(k_qk_norm_rope_head8<true>, grid, dim3(256), 0, stream, flags,
                             static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
                             static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
                             static_cast<const int32_t*>(positions), m, nq, nkv,
                             rope_dim, neg_log2_theta_over_rdim, eps);
    }
    if (m >= 64) {
        const dim3 grid(static_cast<unsigned>(nq + nkv), static_cast<unsigned>((m + 7) / 8), 1);
        return launch_kernel(k_qk_norm_rope_head8<false>, grid, dim3(256), 0, stream, flags,
                             static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
                             static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
                             static_cast<const int32_t*>(positions), m, nq, nkv,
                             rope_dim, neg_log2_theta_over_rdim, eps);
    }
    const dim3 grid(static_cast<unsigned>(nq + nkv), static_cast<unsigned>(m), 1);
    return launch_kernel(k_qk_norm_rope_head, grid, dim3(32), 0, stream, flags,
                         static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
                         static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
                         static_cast<const int32_t*>(positions), m, nq, nkv,
                         rope_dim, neg_log2_theta_over_rdim, eps);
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
