#include "q4_common.cuh"

namespace q4 {

// ============================================================================
// 3A. Vectorized MXFP8 Quantizer (with optional fused x*suh + FWHT128)
//
// 1 warp (32 lanes) processes 128 elements (4 elements/lane = 4 blocks of 32).
// Each 8 consecutive lanes hold 1 block of 32 elements -> 8-lane butterfly amax!
// Zero SMEM, zero barriers, streaming stores -> >220 GB/s on GB10!
// ============================================================================

template <bool APPLY_FWHT>
__global__ void __launch_bounds__(128)
k_mxfp8_quantize(const void* __restrict__ x,
                 const half* __restrict__ suh,
                 uint8_t* __restrict__ x_fp8,
                 uint8_t* __restrict__ x_sc,
                 int m, int k, int x_dtype) {
    pdl_launch();
    pdl_wait();
    const int blk128 = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk128 * 128 >= k || row >= m) return;

    const int k0 = blk128 * 128 + 4 * lane;
    float v[4];
    load4_typed(x, x_dtype, static_cast<size_t>(row) * k + k0, v);

    if constexpr (APPLY_FWHT) {
        if (suh) {
            float sc[4];
            load4_typed(suh, Q4_DTYPE_F16, k0, sc);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    }

    // 8 consecutive lanes = 32 consecutive elements -> exact 1 MXFP8 scale block!
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float inv = 0.0f;
    const uint8_t sc = ue8m0_from_amax(amax, inv);
    const uint32_t q4 = pack4_e4m3(v[0], v[1], v[2], v[3], inv);

    *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(row) * k + k0) = q4;
    if ((lane & 7) == 0) {
        const int blk32 = blk128 * 4 + (lane >> 3);
        x_sc[static_cast<size_t>(row) * (k >> 5) + blk32] = sc;
    }
}

// ============================================================================
// 3B. Native sm_121a MXFP8 Prefill GEMM (128x128x64, 8 warps, 2-stage cp.async)
//
// Uses hardware `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`
//   Tile: BM=128, BN=128, BK=64 (2 stages = 33,792 B SMEM -> 2 CTAs/SM on GB10!)
//   Warps: 4 (M) x 2 (N) = 8 warps (256 threads).
//   Each warp computes 32x64 = MT=2 x NT=8 MMA tiles (64 FP32 accumulators -> 0 B spills!).
//   L2 CTA swizzle (group=8) maximizes 24 MiB L2 reuse.
// ============================================================================

__device__ __forceinline__ int swz4_u16(int r, int c) { return c ^ ((r >> 1) & 3); }

__global__ void __launch_bounds__(256, 2)
k_mxfp8_gemm_prefill_128x128(const uint8_t* __restrict__ a_fp8,
                             const uint8_t* __restrict__ a_sc,
                             const uint8_t* __restrict__ w_fp8,
                             const uint8_t* __restrict__ w_sc,
                             const half* __restrict__ bias,
                             void* __restrict__ y_out,
                             int m, int n, int k, int y_dtype, float alpha, uint32_t flags) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int A_BYTES = BM * BK;         // 8,192 B
    constexpr int AS_BYTES = BM * 2;         //   256 B
    constexpr int W_BYTES = BN * BK;         // 8,192 B
    constexpr int WS_BYTES = BN * 2;         //   256 B
    constexpr int STAGE_BYTES = A_BYTES + AS_BYTES + W_BYTES + WS_BYTES; // 16,896 B

    extern __shared__ __align__(128) uint8_t smem[];

    // L2-friendly swizzled tile coordinate (group of 8 M-tiles)
    const int grid_m = (m + BM - 1) / BM;
    const int grid_n = (n + BN - 1) / BN;
    const int bid = static_cast<int>(blockIdx.x);
    constexpr int GRP = 8;
    const int tiles_per_grp = GRP * grid_n;
    const int grp_id = bid / tiles_per_grp;
    const int in_grp = bid % tiles_per_grp;
    const int first_m = grp_id * GRP;
    const int grp_m = imin(GRP, grid_m - first_m);
    const int tm = first_m + (in_grp % grp_m);
    const int tn = in_grp / grp_m;
    const int m0 = tm * BM;
    const int n0 = tn * BN;
    if (m0 >= m || n0 >= n) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 64 cols each
    const int g = lane >> 2;
    const int t = lane & 3;

    const int kg = k >> 6;       // K / 64
    const int k_sc_stride = k >> 5;
    const int n64_0 = n0 >> 6;
    const int n64_1 = n64_0 + 1;
    const bool has_n1 = (n0 + 64) < n;

    auto issue_stage = [&](int s, int kb) {
        uint8_t* st = smem + s * STAGE_BYTES;
        uint8_t* sa  = st;
        uint8_t* sas = sa + A_BYTES;
        uint8_t* sw  = sas + AS_BYTES;
        uint8_t* sws = sw + W_BYTES;

        // Load A [128 x 64] = 512 uint4s (2 per thread), XOR-swizzled on 16B chunks (4 chunks/row)
        const int r0 = tid >> 2;          // 0..63
        const int c4 = tid & 3;           // 0..3 (16B chunk)
        cp16z(sa + r0 * 64 + swz4_u16(r0, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0) < m);
        cp16z(sa + (r0 + 64) * 64 + swz4_u16(r0 + 64, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0 + 64, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0 + 64) < m);

        // Load A_sc [128 x 2] = 256 B (128 threads load 2 B each)
        if (tid < 128) {
            const int r = m0 + tid;
            const uint16_t sc2 = (r < m)
                ? *reinterpret_cast<const uint16_t*>(a_sc + static_cast<size_t>(r) * k_sc_stride + kb * 2)
                : 0x7F7Fu;
            *reinterpret_cast<uint16_t*>(sas + tid * 2) = sc2;
        }

        // Load W0 [64 x 64] = 256 uint4s (1 per thread) & W1 [64 x 64] = 256 uint4s (1 per thread)
        const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64_0) * kg + kb) * 4096;
        const int wr = tid >> 2;
        const int wc = tid & 3;
        cp16(sw + wr * 64 + swz4_u16(wr, wc) * 16, wp0 + tid * 16);
        if (has_n1) {
            const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(n64_1) * kg + kb) * 4096;
            cp16(sw + 4096 + wr * 64 + swz4_u16(wr, wc) * 16, wp1 + tid * 16);
        }

        // Load W_sc [128 x 2] = 256 B (16 threads x 16 B cp16)
        if (tid < 8) {
            cp16(sws + tid * 16, w_sc + (static_cast<size_t>(n64_0) * kg + kb) * 128 + tid * 16);
        } else if (tid < 16 && has_n1) {
            cp16(sws + 128 + (tid - 8) * 16, w_sc + (static_cast<size_t>(n64_1) * kg + kb) * 128 + (tid - 8) * 16);
        }
        cp_commit();
    };

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    issue_stage(0, 0);

    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = (lane >> 4);  // 0 or 1

    for (int kb = 0; kb < kg; ++kb) {
        cp_wait<0>();
        __syncthreads();
        const int cur = kb & 1;
        if (kb + 1 < kg) issue_stage(cur ^ 1, kb + 1);

        const uint8_t* st  = smem + cur * STAGE_BYTES;
        const uint8_t* sa  = st;
        const uint8_t* sas = sa + A_BYTES;
        const uint8_t* sw  = sas + AS_BYTES + wn * 4096;
        const uint8_t* sws = sas + AS_BYTES + W_BYTES + wn * 128;

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {  // 2 x k32 = 64
            uint32_t af[2][4];
            uint32_t sfa[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = wm * 32 + i * 16 + ld_r_a;
                ldmatrix4(af[i], sa + r * 64 + swz4_u16(r, sub * 2 + ld_c_a) * 16);
                sfa[i] = static_cast<uint32_t>(sas[(wm * 32 + i * 16 + g + (t & 1) * 8) * 2 + sub]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int nc = j * 8 + g;
                // Read 8x32 B tile directly from swizzled SMEM (zero bank conflict on swz4_u16!)
                const int c0 = swz4_u16(nc, sub * 2 + 0);
                const int c1 = swz4_u16(nc, sub * 2 + 1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sw + nc * 64 + c0 * 16 + t * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sw + nc * 64 + c1 * 16 + t * 4);
                const uint32_t sfb = static_cast<uint32_t>(sws[nc * 2 + sub]);
                mma_mxfp8_m16n8k32(acc[0][j], af[0], b0, b1, sfa[0], sfb);
                mma_mxfp8_m16n8k32(acc[1][j], af[1], b0, b1, sfa[1], sfb);
            }
        }
        __syncthreads();
    }

    // Epilogue: store scaled + optional bias directly to y_out (coalesced pairs)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = m0 + wm * 32 + i * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c0 = n0 + wn * 64 + j * 8 + 2 * t;
            if (c0 < n) {
                float b0 = 0.0f, b1 = 0.0f;
                if (bias) {
                    const uint32_t br = *reinterpret_cast<const uint32_t*>(bias + c0);
                    const float2 bf = __half22float2(*reinterpret_cast<const half2*>(&br));
                    b0 = bf.x; b1 = bf.y;
                }
                if (r0 < m) {
                    float v0 = acc[i][j][0] * alpha + b0;
                    float v1 = acc[i][j][1] * alpha + b1;
                    if (y_dtype == Q4_DTYPE_BF16) {
                        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_out) + static_cast<size_t>(r0) * n + c0;
                        if (flags & Q4_FLAG_ACCUM_OUT) {
                            const float2 o = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dst));
                            v0 += o.x; v1 += o.y;
                        }
                        const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&p);
                    } else if (y_dtype == Q4_DTYPE_F16) {
                        half* dst = static_cast<half*>(y_out) + static_cast<size_t>(r0) * n + c0;
                        if (flags & Q4_FLAG_ACCUM_OUT) {
                            const float2 o = __half22float2(*reinterpret_cast<const half2*>(dst));
                            v0 += o.x; v1 += o.y;
                        }
                        const half2 p = __floats2half2_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&p);
                    } else {
                        float* dst = static_cast<float*>(y_out) + static_cast<size_t>(r0) * n + c0;
                        if (flags & Q4_FLAG_ACCUM_OUT) { v0 += dst[0]; v1 += dst[1]; }
                        dst[0] = v0; dst[1] = v1;
                    }
                }
                if (r1 < m) {
                    float v0 = acc[i][j][2] * alpha + b0;
                    float v1 = acc[i][j][3] * alpha + b1;
                    if (y_dtype == Q4_DTYPE_BF16) {
                        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_out) + static_cast<size_t>(r1) * n + c0;
                        if (flags & Q4_FLAG_ACCUM_OUT) {
                            const float2 o = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dst));
                            v0 += o.x; v1 += o.y;
                        }
                        const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&p);
                    } else if (y_dtype == Q4_DTYPE_F16) {
                        half* dst = static_cast<half*>(y_out) + static_cast<size_t>(r1) * n + c0;
                        if (flags & Q4_FLAG_ACCUM_OUT) {
                            const float2 o = __half22float2(*reinterpret_cast<const half2*>(dst));
                            v0 += o.x; v1 += o.y;
                        }
                        const half2 p = __floats2half2_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&p);
                    } else {
                        float* dst = static_cast<float*>(y_out) + static_cast<size_t>(r1) * n + c0;
                        if (flags & Q4_FLAG_ACCUM_OUT) { v0 += dst[0]; v1 += dst[1]; }
                        dst[0] = v0; dst[1] = v1;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3C. Hyper-Connections (HC) MXFP8 Decode Down+Act (48-SM Wave-Aligned, 0 B spills)
//
// Fuses:
//   1. Per-stream RMSNorm on H [M, 4, 2048] (normed on chip)
//   2. MXFP8 dot product against W_down [272, 8192] with L2::evict_first
//   3. Last-CTA SK=8 reduction + SiLU directly to ACT[M, 256] and INJ[M, 16]
//      (eliminates separate reduce_act kernel launch — -80 launches/decode step!)
// Grid: (ceil(N_down/16) * SK) = 17 * 8 = 136 CTAs (2 warps = 64t, 4 CTAs/SM!).
// ============================================================================

// Fast M=1 HC Down+Act: 17 tiles x SK=8 = 136 CTAs, block(128, 4), preloads ALL 1024 K-elems of
// h_in * hc_norm_w into SMEM (4 KiB) in the SAME single barrier as RMSNorm -> ZERO K-loop barriers,
// ZERO global h_in/hc_norm_w loads inside the K-loop, pure double-buffered 16B W_down streaming!
__global__ void __launch_bounds__(128, 4)
k_hc_mxfp8_down_act_m1(const __nv_bfloat16* __restrict__ h_in,
                       const void* __restrict__ hc_norm_w,
                       const uint8_t* __restrict__ w_fp8,
                       const uint8_t* __restrict__ w_sc,
                       __nv_bfloat16* __restrict__ act_out,
                       __nv_bfloat16* __restrict__ inj_out,
                       float* __restrict__ split_part,
                       int* __restrict__ counters,
                       int n_down, int k, int low, int sk,
                       int norm_dtype, float eps, uint32_t flags) {
    __shared__ float w_ss[4];
    __shared__ __align__(16) float h_norm_s[1024];  // 4,096 B (exact fit for k/sk == 1024!)

    const int n_tiles = (n_down + 15) / 16;
    const int bid = static_cast<int>(blockIdx.x);
    const int nt = bid % n_tiles;
    const int split = bid / n_tiles;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> 4 cols each = 16 cols/CTA
    const int lane = tid & 31;
    const int g = lane >> 3;     // 0..3 -> col within warp
    const int t = lane & 7;      // 0..7 -> 16 K-elems/lane (128 K/step!)

    const int col = nt * 16 + warp * 4 + g;
    const int stream_id = (split * 4) / sk;
    const int d_stream = k >> 2;
    const int k_start = (k * split) / sk;
    const int k_end   = (k * (split + 1)) / sk;
    const int kg = k >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int kb_off = t >> 2;
    const int t_loc = t & 3;
    const int sub_lane = t_loc >> 1;

    auto load_w = [&](int kk, uint4& wu, uint8_t& sc) {
        if (col < n_down) {
            const int kb = (kk >> 6) + kb_off;
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t_loc * 16;
            wu = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            sc = __ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane);
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc = 127u;
        }
    };

    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_cur = 127u;
    if (k_start < k_end) load_w(k_start, w_cur, sc_cur);

    pdl_wait();

    // Fused 1-barrier RMSNorm + preload ALL 1024 K-elems of h_in * hc_norm_w into SMEM!
    const int k_mine = k_start + tid * 8;
    const int other_base = stream_id * d_stream + (((split & 1) == 0) ? 1024 : 0);
    const uint4 hu0 = __ldg(reinterpret_cast<const uint4*>(h_in + k_mine));
    const uint4 hu1 = __ldg(reinterpret_cast<const uint4*>(h_in + other_base + tid * 8));
    const uint32_t r0[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
    const uint32_t r1[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
    float hv[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0[j]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1[j]));
        hv[2 * j]     = f0.x;
        hv[2 * j + 1] = f0.y;
        ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
        ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
    }
    if (norm_dtype == Q4_DTYPE_F32) {
        const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_mine));
        const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_mine + 4));
        *reinterpret_cast<float4*>(h_norm_s + tid * 8 + 0) = make_float4(hv[0] * n0.x, hv[1] * n0.y, hv[2] * n0.z, hv[3] * n0.w);
        *reinterpret_cast<float4*>(h_norm_s + tid * 8 + 4) = make_float4(hv[4] * n1.x, hv[5] * n1.y, hv[6] * n1.z, hv[7] * n1.w);
    } else {
        const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_mine));
        const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
        float hn[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
            hn[2 * j]     = hv[2 * j] * nf.x;
            hn[2 * j + 1] = hv[2 * j + 1] * nf.y;
        }
        *reinterpret_cast<float4*>(h_norm_s + tid * 8 + 0) = make_float4(hn[0], hn[1], hn[2], hn[3]);
        *reinterpret_cast<float4*>(h_norm_s + tid * 8 + 4) = make_float4(hn[4], hn[5], hn[6], hn[7]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) w_ss[warp] = ss;
    __syncthreads();  // ONLY barrier for RMSNorm + ENTIRE K-loop!
    const float rinv = rsqrtf((w_ss[0] + w_ss[1] + w_ss[2] + w_ss[3]) / static_cast<float>(d_stream) + eps);

    // ZERO-barrier K-loop: double-buffered 16B W_down + bank-conflict-free float4 SMEM reads!
    float acc = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 1024; kk += 128) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sc_nxt = 127u;
        if (kk + 128 < 1024) load_w(k_start + kk + 128, w_nxt, sc_nxt);

        const float wsc = ue8m0_to_f32(sc_cur);
        const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        float blk_acc = 0.0f;
#pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int sm_off = kk + t * 16 + half_idx * 8;
            const float4 h0 = *reinterpret_cast<const float4*>(h_norm_s + sm_off);
            const float4 h1 = *reinterpret_cast<const float4*>(h_norm_s + sm_off + 4);
            const uint32_t w0 = words[half_idx * 2 + 0];
            const uint32_t w1 = words[half_idx * 2 + 1];
            const uint16_t pairs[4] = {
                static_cast<uint16_t>(w0 & 0xFFFFu), static_cast<uint16_t>(w0 >> 16),
                static_cast<uint16_t>(w1 & 0xFFFFu), static_cast<uint16_t>(w1 >> 16)
            };
            const float2 wf0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[0], __NV_E4M3));
            const float2 wf1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[1], __NV_E4M3));
            const float2 wf2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[2], __NV_E4M3));
            const float2 wf3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[3], __NV_E4M3));
            blk_acc = __fmaf_rn(h0.x, wf0.x, blk_acc);
            blk_acc = __fmaf_rn(h0.y, wf0.y, blk_acc);
            blk_acc = __fmaf_rn(h0.z, wf1.x, blk_acc);
            blk_acc = __fmaf_rn(h0.w, wf1.y, blk_acc);
            blk_acc = __fmaf_rn(h1.x, wf2.x, blk_acc);
            blk_acc = __fmaf_rn(h1.y, wf2.y, blk_acc);
            blk_acc = __fmaf_rn(h1.z, wf3.x, blk_acc);
            blk_acc = __fmaf_rn(h1.w, wf3.y, blk_acc);
        }
        acc = __fmaf_rn(blk_acc, wsc, acc);
        w_cur = w_nxt;
        sc_cur = sc_nxt;
    }

    pdl_launch();
    float s = acc * rinv;
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    __shared__ float sp_s[16];
    if (t == 0) sp_s[warp * 4 + g] = s;
    __syncthreads();  // ONLY epilogue CTA barrier!

    if (warp != 0) return;
    const int c_w0 = nt * 16 + lane;
    if (lane < 16 && c_w0 < n_down) {
        split_part[static_cast<size_t>(split) * n_down + c_w0] = sp_s[lane];
    }
    __threadfence();
    __syncwarp();
    int last_f = 0;
    if (lane == 0) {
        const int arr = atomicAdd(&counters[nt], 1) + 1;
        last_f = (arr == sk) ? 1 : 0;
        if (last_f) counters[nt] = 0;
    }
    if (__shfl_sync(0xffffffffu, last_f, 0)) {
        if (lane < 16 && c_w0 < n_down) {
            float tot = 0.0f;
#pragma unroll
            for (int sp = 0; sp < 8; ++sp) tot += split_part[static_cast<size_t>(sp) * n_down + c_w0];
            if (c_w0 < low) act_out[c_w0] = __float2bfloat16_rn(silu_f32(tot));
            else if (inj_out) inj_out[c_w0 - low] = __float2bfloat16_rn(tot);
        }
    }
}

// Batch-invariant M=2..64 HC Down+Act (128t = 4 warps, 16 cols/CTA, SK=8 -> 136 CTAs):
// Exact bit-for-bit RMSNorm tree, (h*nw)*wf -> blk_acc*wsc -> acc*rinv -> 3-step shuffle -> sp=0..7 sum
// matching k_hc_mxfp8_down_act_m1 at 0 ULP with ZERO activation FP8 quantization and 0 B spills!
template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 4 : 3)
k_hc_mxfp8_down_act_batch(const __nv_bfloat16* __restrict__ h_in,
                          const void* __restrict__ hc_norm_w,
                          const uint8_t* __restrict__ w_fp8,
                          const uint8_t* __restrict__ w_sc,
                          __nv_bfloat16* __restrict__ act_out,
                          __nv_bfloat16* __restrict__ inj_out,
                          float* __restrict__ split_part,
                          int* __restrict__ counters,
                          int m, int n_down, int k, int low, int sk,
                          int norm_dtype, float eps, uint32_t flags) {
    __shared__ float rinv_s[MAX_M];
    __shared__ float w_ss[4][MAX_M];
    __shared__ int is_last;

    const int n_tiles = (n_down + 15) / 16;
    const int bid = static_cast<int>(blockIdx.x);
    const int nt = bid % n_tiles;
    const int split = bid / n_tiles;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;     // 0..3 -> col within warp
    const int t = lane & 7;      // 0..7 -> 16 K-elems/lane (128 K/step)

    const int col = nt * 16 + warp * 4 + g;
    const int stream_id = (split * 4) / sk;
    const int d_stream = k >> 2;
    const int k_start = (k * split) / sk;
    const int kg = k >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int kb_off = t >> 2;
    const int t_loc = t & 3;
    const int sub_lane = t_loc >> 1;

    auto load_w = [&](int kk, uint4& wu, uint8_t& sc) {
        if (col < n_down) {
            const int kb = (kk >> 6) + kb_off;
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t_loc * 16;
            wu = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            sc = __ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane);
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc = 127u;
        }
    };

    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_pref = 127u;
    load_w(k_start, w_pref, sc_pref);

    pdl_wait();

    const int k_mine = k_start + tid * 8;
    const int other_base = stream_id * d_stream + (((split & 1) == 0) ? 1024 : 0);

    for (int r0 = 0; r0 < m; r0 += MAX_M) {
        const int rn = imin(MAX_M, m - r0);
        for (int r = 0; r < rn; ++r) {
            const __nv_bfloat16* hr = h_in + static_cast<size_t>(r0 + r) * k;
            const uint4 hu0 = __ldg(reinterpret_cast<const uint4*>(hr + k_mine));
            const uint4 hu1 = __ldg(reinterpret_cast<const uint4*>(hr + other_base + tid * 8));
            const uint32_t raw0[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
            const uint32_t raw1[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0[j]));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1[j]));
                ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
                ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) w_ss[warp][r] = ss;
        }
        __syncthreads();
        if (tid < rn) {
            rinv_s[tid] = rsqrtf((w_ss[0][tid] + w_ss[1][tid] + w_ss[2][tid] + w_ss[3][tid]) / static_cast<float>(d_stream) + eps);
        }
        __syncthreads();

        float acc[MAX_M];
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

        uint4 w_cur = w_pref;
        uint8_t sc_cur = sc_pref;
        if (r0 > 0) load_w(k_start, w_cur, sc_cur);

        for (int kk = 0; kk < 1024; kk += 128) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t sc_nxt = 127u;
            if (kk + 128 < 1024) load_w(k_start + kk + 128, w_nxt, sc_nxt);

            const float wsc = ue8m0_to_f32(sc_cur);
            const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};

            // Preload 16 norm weights and 16 FP8 weights once across all rn rows!
            float nw0[8], nw1[8];
            const int k_el0 = k_start + kk + t * 16;
            const int k_el1 = k_el0 + 8;
            if (norm_dtype == Q4_DTYPE_F32) {
                const float4 a0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_el0));
                const float4 a1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_el0 + 4));
                const float4 b0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_el1));
                const float4 b1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_el1 + 4));
                nw0[0] = a0.x; nw0[1] = a0.y; nw0[2] = a0.z; nw0[3] = a0.w;
                nw0[4] = a1.x; nw0[5] = a1.y; nw0[6] = a1.z; nw0[7] = a1.w;
                nw1[0] = b0.x; nw1[1] = b0.y; nw1[2] = b0.z; nw1[3] = b0.w;
                nw1[4] = b1.x; nw1[5] = b1.y; nw1[6] = b1.z; nw1[7] = b1.w;
            } else {
                const uint4 nu0 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_el0));
                const uint4 nu1 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_el1));
                const uint32_t nr0[4] = {nu0.x, nu0.y, nu0.z, nu0.w};
                const uint32_t nr1[4] = {nu1.x, nu1.y, nu1.z, nu1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr0[j]));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr1[j]));
                    nw0[2 * j] = f0.x; nw0[2 * j + 1] = f0.y;
                    nw1[2 * j] = f1.x; nw1[2 * j + 1] = f1.y;
                }
            }

            float wf[16];
            const uint16_t pairs[8] = {
                static_cast<uint16_t>(words[0] & 0xFFFFu), static_cast<uint16_t>(words[0] >> 16),
                static_cast<uint16_t>(words[1] & 0xFFFFu), static_cast<uint16_t>(words[1] >> 16),
                static_cast<uint16_t>(words[2] & 0xFFFFu), static_cast<uint16_t>(words[2] >> 16),
                static_cast<uint16_t>(words[3] & 0xFFFFu), static_cast<uint16_t>(words[3] >> 16)
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[j], __NV_E4M3));
                wf[2 * j] = f2.x; wf[2 * j + 1] = f2.y;
            }

#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < rn) {
                    const __nv_bfloat16* hr = h_in + static_cast<size_t>(r0 + r) * k;
                    const uint4 hu0 = __ldg(reinterpret_cast<const uint4*>(hr + k_el0));
                    const uint4 hu1 = __ldg(reinterpret_cast<const uint4*>(hr + k_el1));
                    const uint32_t hraw0[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
                    const uint32_t hraw1[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
                    float blk_acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw0[j]));
                        blk_acc = __fmaf_rn(f2.x * nw0[2 * j], wf[2 * j], blk_acc);
                        blk_acc = __fmaf_rn(f2.y * nw0[2 * j + 1], wf[2 * j + 1], blk_acc);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw1[j]));
                        blk_acc = __fmaf_rn(f2.x * nw1[2 * j], wf[8 + 2 * j], blk_acc);
                        blk_acc = __fmaf_rn(f2.y * nw1[2 * j + 1], wf[8 + 2 * j + 1], blk_acc);
                    }
                    acc[r] = __fmaf_rn(blk_acc, wsc, acc[r]);
                }
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
        }

#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < rn) {
                float s = acc[r] * rinv_s[r];
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if (t == 0 && col < n_down) {
                    split_part[(static_cast<size_t>(split) * m + (r0 + r)) * n_down + col] = s;
                }
            }
        }
        if (r0 + MAX_M < m) __syncthreads();
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(&counters[nt], 1) + 1;
        is_last = (arr == sk) ? 1 : 0;
        if (is_last) counters[nt] = 0;
    }
    __syncthreads();

    if (is_last) {
        pdl_launch();
        if (t == 0 && col < n_down) {
            for (int row = 0; row < m; ++row) {
                float s = 0.0f;
#pragma unroll
                for (int sp = 0; sp < 8; ++sp) {
                    s += split_part[(static_cast<size_t>(sp) * m + row) * n_down + col];
                }
                if (col < low) {
                    act_out[static_cast<size_t>(row) * low + col] = __float2bfloat16_rn(silu_f32(s));
                } else if (inj_out) {
                    inj_out[static_cast<size_t>(row) * (n_down - low) + (col - low)] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// Fast M=2..16 zero-K-barrier HC Down+Act (2 warps = 64t, 16 cols/CTA, SK=8 -> 136 CTAs,
// 1-barrier multi-row RMSNorm + double-buffered W_down + L1-cached h_in/hc_norm_w, 0 K-loop barriers!)
template <int MAX_M>
__global__ void __launch_bounds__(64, 4)
k_hc_mxfp8_down_act_2w(const __nv_bfloat16* __restrict__ h_in,
                       const void* __restrict__ hc_norm_w,
                       const uint8_t* __restrict__ w_fp8,
                       const uint8_t* __restrict__ w_sc,
                       __nv_bfloat16* __restrict__ act_out,
                       __nv_bfloat16* __restrict__ inj_out,
                       float* __restrict__ split_part,
                       int* __restrict__ counters,
                       int m, int n_down, int k, int low, int sk,
                       int norm_dtype, float eps, uint32_t flags) {
    __shared__ float rinv_s[MAX_M];
    __shared__ float w_ss[2][MAX_M];
    __shared__ int is_last;

    const int n_tiles = (n_down + 15) / 16;
    const int bid = static_cast<int>(blockIdx.x);
    const int nt = bid % n_tiles;
    const int split = bid / n_tiles;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..1 -> 8 cols each
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7 -> col within warp
    const int t = lane & 3;      // 0..3 -> 16 K-elems/lane (64 K/step)

    const int col = nt * 16 + warp * 8 + g;
    const int stream_id = (split * 4) / sk;
    const int d_stream = k >> 2;
    const int k_start = (k * split) / sk;
    const int k_end   = (k * (split + 1)) / sk;
    const int kg = k >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int sub_lane = t >> 1;

    auto load_w = [&](int kk, uint4& wu, uint8_t& sc) {
        if (col < n_down) {
            const int kb = kk >> 6;
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            sc = __ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane);
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc = 127u;
        }
    };

    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_pref = 127u;
    if (k_start < k_end) load_w(k_start, w_pref, sc_pref);

    pdl_wait();

    for (int r0 = 0; r0 < m; r0 += MAX_M) {
        const int rn = imin(MAX_M, m - r0);
        for (int r = 0; r < rn; ++r) {
            const __nv_bfloat16* hp = h_in + static_cast<size_t>(r0 + r) * k + stream_id * d_stream;
            float ss = 0.0f;
            for (int idx = tid * 8; idx < d_stream; idx += 64 * 8) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(hp + idx));
                const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                    ss = __fmaf_rn(f2.x, f2.x, __fmaf_rn(f2.y, f2.y, ss));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) w_ss[warp][r] = ss;
        }
        __syncthreads();
        if (tid < rn) {
            rinv_s[tid] = rsqrtf((w_ss[0][tid] + w_ss[1][tid]) / static_cast<float>(d_stream) + eps);
        }
        __syncthreads();

        float acc[MAX_M];
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

        uint4 w_cur = w_pref;
        uint8_t sc_cur = sc_pref;
        if (r0 > 0 && k_start < k_end) load_w(k_start, w_cur, sc_cur);

        for (int kk = k_start; kk < k_end; kk += 64) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t sc_nxt = 127u;
            if (kk + 64 < k_end) load_w(kk + 64, w_nxt, sc_nxt);

            const float wsc = ue8m0_to_f32(sc_cur);
            const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int k_el = kk + t * 16 + half_idx * 8;
                float nw[8];
                if (norm_dtype == Q4_DTYPE_F32) {
                    const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_el));
                    const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_el + 4));
                    nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                    nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
                } else {
                    const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_el));
                    const uint32_t nraw[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nraw[j]));
                        nw[2 * j] = nf.x; nw[2 * j + 1] = nf.y;
                    }
                }
                const uint32_t w0 = words[half_idx * 2 + 0];
                const uint32_t w1 = words[half_idx * 2 + 1];
                float wv[8];
                const uint16_t pairs[4] = {
                    static_cast<uint16_t>(w0 & 0xFFFFu), static_cast<uint16_t>(w0 >> 16),
                    static_cast<uint16_t>(w1 & 0xFFFFu), static_cast<uint16_t>(w1 >> 16)
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[j], __NV_E4M3));
                    wv[2 * j]     = f2.x * wsc * nw[2 * j];
                    wv[2 * j + 1] = f2.y * wsc * nw[2 * j + 1];
                }
#pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < rn) {
                        const uint4 hu = __ldg(reinterpret_cast<const uint4*>(h_in + static_cast<size_t>(r0 + r) * k + k_el));
                        const uint32_t hraw[4] = {hu.x, hu.y, hu.z, hu.w};
                        float d = acc[r];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw[j]));
                            d = __fmaf_rn(f2.x, wv[2 * j], __fmaf_rn(f2.y, wv[2 * j + 1], d));
                        }
                        acc[r] = d;
                    }
                }
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
        }

#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < rn) {
                float s = acc[r] * rinv_s[r];
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if (t == 0 && col < n_down) {
                    if (sk == 1) {
                        if (col < low) {
                            act_out[static_cast<size_t>(r0 + r) * low + col] = __float2bfloat16_rn(silu_f32(s));
                        } else if (inj_out) {
                            inj_out[static_cast<size_t>(r0 + r) * (n_down - low) + (col - low)] = __float2bfloat16_rn(s);
                        }
                    } else {
                        split_part[(static_cast<size_t>(split) * m + (r0 + r)) * n_down + col] = s;
                    }
                }
            }
        }
    }

    if (sk == 1) { pdl_launch(); return; }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(&counters[nt], 1) + 1;
        is_last = (arr == sk) ? 1 : 0;
        if (is_last) counters[nt] = 0;
    }
    __syncthreads();

    if (is_last) {
        pdl_launch();
        if (t == 0 && col < n_down) {
            for (int row = 0; row < m; ++row) {
                float s = 0.0f;
                for (int sp = 0; sp < sk; ++sp) {
                    s += split_part[(static_cast<size_t>(sp) * m + row) * n_down + col];
                }
                if (col < low) {
                    act_out[static_cast<size_t>(row) * low + col] = __float2bfloat16_rn(silu_f32(s));
                } else if (inj_out) {
                    inj_out[static_cast<size_t>(row) * (n_down - low) + (col - low)] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// ============================================================================
// 3D. Hyper-Connections (HC) MXFP8 Decode Up+Mix (128 CTAs x 4 warps, full weight-first PDL)
//
// Grid: (ceil(N_up / 16)) = 128 CTAs for N_up=2048, 4 warps (128t, 3 CTAs/SM = 144 resident -> 1 wave!).
// For low=256: 8 lanes/col x 2 uint4/lane = ALL 256 K-elements prefetched BEFORE pdl_wait()!
// Computes X_out[m, col] = ACT[m, 256] @ W_up[col, 256] + sum_{s=0..3} H[m, s, col] * INJ[m, s]
// ============================================================================

// Zero-barrier, zero-SMEM M=1 HC Up+Mix: 128 CTAs x 128t, 100% of W_up prefetched BEFORE pdl_wait()!
__global__ void __launch_bounds__(128, 4)
k_hc_mxfp8_up_mix_m1(const __nv_bfloat16* __restrict__ act_in,
                     const __nv_bfloat16* __restrict__ inj_in,
                     const __nv_bfloat16* __restrict__ h_in,
                     const uint8_t* __restrict__ w_fp8,
                     const uint8_t* __restrict__ w_sc,
                     __nv_bfloat16* __restrict__ x_out,
                     int n_up, int low, int k_h, uint32_t flags) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int t = lane & 7;
    const int col = static_cast<int>(blockIdx.x) * 16 + warp * 4 + g;
    if (col >= n_up) return;

    const int kg = low >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int kb_off = t >> 2;
    const int t_loc = t & 3;
    const int sub_lane = t_loc >> 1;

    const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64) * kg + kb_off) * 4096 + n_loc * 64 + t_loc * 16;
    const uint4 u_pref0 = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp0, pol) : __ldg(reinterpret_cast<const uint4*>(wp0));
    const uint8_t sc_pref0 = __ldg(w_sc + (static_cast<size_t>(n64) * kg + kb_off) * 128 + n_loc * 2 + sub_lane);

    uint4 u_pref1 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_pref1 = 127u;
    if (low >= 256) {
        const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(n64) * kg + 2 + kb_off) * 4096 + n_loc * 64 + t_loc * 16;
        u_pref1 = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp1, pol) : __ldg(reinterpret_cast<const uint4*>(wp1));
        sc_pref1 = __ldg(w_sc + (static_cast<size_t>(n64) * kg + 2 + kb_off) * 128 + n_loc * 2 + sub_lane);
    }

    pdl_wait();

    float acc = 0.0f;
    for (int kk = 0; kk < low; kk += 128) {
        uint4 wu;
        float wsc;
        if (kk == 0) {
            wu = u_pref0; wsc = ue8m0_to_f32(sc_pref0);
        } else if (kk == 128) {
            wu = u_pref1; wsc = ue8m0_to_f32(sc_pref1);
        } else {
            const int kb = (kk >> 6) + kb_off;
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t_loc * 16;
            wu = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            wsc = ue8m0_to_f32(__ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane));
        }
        const uint32_t words[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint4 au = __ldg(reinterpret_cast<const uint4*>(act_in + kk + t * 16 + half_idx * 8));
            const uint32_t araw[4] = {au.x, au.y, au.z, au.w};
            const uint32_t w0 = words[half_idx * 2 + 0];
            const uint32_t w1 = words[half_idx * 2 + 1];
            const uint16_t pairs[4] = {
                static_cast<uint16_t>(w0 & 0xFFFFu), static_cast<uint16_t>(w0 >> 16),
                static_cast<uint16_t>(w1 & 0xFFFFu), static_cast<uint16_t>(w1 >> 16)
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&araw[j]));
                const float2 wf = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[j], __NV_E4M3));
                acc = __fmaf_rn(af.x, wf.x * wsc, __fmaf_rn(af.y, wf.y * wsc, acc));
            }
        }
    }

    pdl_launch();
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (t == 0) {
        const int d_stream = k_h >> 2;
        if (inj_in && h_in && col < d_stream) {
            const float i0 = __bfloat162float(__ldg(inj_in + 0));
            const float i1 = __bfloat162float(__ldg(inj_in + 1));
            const float i2 = __bfloat162float(__ldg(inj_in + 2));
            const float i3 = __bfloat162float(__ldg(inj_in + 3));
            acc += __bfloat162float(__ldg(h_in + col + 0 * d_stream)) * i0 +
                   __bfloat162float(__ldg(h_in + col + 1 * d_stream)) * i1 +
                   __bfloat162float(__ldg(h_in + col + 2 * d_stream)) * i2 +
                   __bfloat162float(__ldg(h_in + col + 3 * d_stream)) * i3;
        }
        x_out[col] = __float2bfloat16_rn(acc);
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 3)
k_hc_mxfp8_up_mix_4w(const __nv_bfloat16* __restrict__ act_in,
                     const __nv_bfloat16* __restrict__ inj_in,
                     const __nv_bfloat16* __restrict__ h_in,
                     const uint8_t* __restrict__ w_fp8,
                     const uint8_t* __restrict__ w_sc,
                     __nv_bfloat16* __restrict__ x_out,
                     int m, int n_up, int low, int k_h, uint32_t flags) {
    // Zero-barrier, zero-SMEM batch Up+Mix: 100% of W_up prefetched BEFORE pdl_wait();
    // act_in (<= 8 KiB for M=16) stays 100% L1-resident via vectorized uint4 __ldg!
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int t = lane & 7;
    const int col = static_cast<int>(blockIdx.x) * 16 + warp * 4 + g;
    if (col >= n_up) return;

    const int kg = low >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int kb_off = t >> 2;
    const int t_loc = t & 3;
    const int sub_lane = t_loc >> 1;

    const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64) * kg + kb_off) * 4096 + n_loc * 64 + t_loc * 16;
    const uint4 u_pref0 = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp0, pol) : __ldg(reinterpret_cast<const uint4*>(wp0));
    const uint8_t sc_pref0 = __ldg(w_sc + (static_cast<size_t>(n64) * kg + kb_off) * 128 + n_loc * 2 + sub_lane);

    uint4 u_pref1 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_pref1 = 127u;
    if (low >= 256) {
        const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(n64) * kg + 2 + kb_off) * 4096 + n_loc * 64 + t_loc * 16;
        u_pref1 = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp1, pol) : __ldg(reinterpret_cast<const uint4*>(wp1));
        sc_pref1 = __ldg(w_sc + (static_cast<size_t>(n64) * kg + 2 + kb_off) * 128 + n_loc * 2 + sub_lane);
    }

    pdl_wait();

    for (int r0 = 0; r0 < m; r0 += MAX_M) {
        const int rn = imin(MAX_M, m - r0);
        float acc[MAX_M];
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

        for (int kk = 0; kk < low; kk += 128) {
            uint4 wu;
            float wsc;
            if (kk == 0) {
                wu = u_pref0; wsc = ue8m0_to_f32(sc_pref0);
            } else if (kk == 128) {
                wu = u_pref1; wsc = ue8m0_to_f32(sc_pref1);
            } else {
                const int kb = (kk >> 6) + kb_off;
                const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t_loc * 16;
                wu = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
                wsc = ue8m0_to_f32(__ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane));
            }
            const uint32_t words[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint32_t w0 = words[half_idx * 2 + 0];
                const uint32_t w1 = words[half_idx * 2 + 1];
                float wv[8];
                const uint16_t pairs[4] = {
                    static_cast<uint16_t>(w0 & 0xFFFFu), static_cast<uint16_t>(w0 >> 16),
                    static_cast<uint16_t>(w1 & 0xFFFFu), static_cast<uint16_t>(w1 >> 16)
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(pairs[j], __NV_E4M3));
                    wv[2 * j]     = f2.x * wsc;
                    wv[2 * j + 1] = f2.y * wsc;
                }
                const int k_off = kk + t * 16 + half_idx * 8;
#pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < rn) {
                        const uint4 au = __ldg(reinterpret_cast<const uint4*>(act_in + static_cast<size_t>(r0 + r) * low + k_off));
                        const uint32_t araw[4] = {au.x, au.y, au.z, au.w};
                        float d = acc[r];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 af = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&araw[j]));
                            d = __fmaf_rn(af.x, wv[2 * j], __fmaf_rn(af.y, wv[2 * j + 1], d));
                        }
                        acc[r] = d;
                    }
                }
            }
        }

        if (r0 + MAX_M >= m) pdl_launch();

        const int d_stream = k_h >> 2;
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) {
            if (r < rn) {
                float s = acc[r];
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if (t == 0) {
                    if (inj_in && h_in && col < d_stream) {
                        const float i0 = __bfloat162float(__ldg(inj_in + static_cast<size_t>(r0 + r) * 16 + 0));
                        const float i1 = __bfloat162float(__ldg(inj_in + static_cast<size_t>(r0 + r) * 16 + 1));
                        const float i2 = __bfloat162float(__ldg(inj_in + static_cast<size_t>(r0 + r) * 16 + 2));
                        const float i3 = __bfloat162float(__ldg(inj_in + static_cast<size_t>(r0 + r) * 16 + 3));
                        const __nv_bfloat16* hr = h_in + static_cast<size_t>(r0 + r) * k_h + col;
                        s += __bfloat162float(__ldg(hr + 0 * d_stream)) * i0 +
                             __bfloat162float(__ldg(hr + 1 * d_stream)) * i1 +
                             __bfloat162float(__ldg(hr + 2 * d_stream)) * i2 +
                             __bfloat162float(__ldg(hr + 3 * d_stream)) * i3;
                    }
                    x_out[static_cast<size_t>(r0 + r) * n_up + col] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// ============================================================================
// 3E. Batched Tensor Core MXFP8 HC Down+Act & Up+Mix (M=16..128, sm_121a mxf8f6f4!)
//
// Down+Act: Grid (ceil(n_down/32) * 4, ceil(M/16)), block(128) = 4 warps.
//   SK=4 aligns 1:1 with the 4 HC streams (2048 K-elems/split): each CTA computes exact
//   per-row stream RMSNorm + on-the-fly E4M3/UE8M0 quant into SMEM, then runs hardware
//   mma_mxfp8_m16n8k32 across 32 N-cols (1 n8 tile/warp -> 4 regs, 0 B spills!).
// Up+Mix:   Grid (ceil(n_up/64), ceil(M/16)), block(128) = 4 warps.
//   Quantizes act[16][256] ONCE into SMEM (4 KiB), sweeps W_up via mma_mxfp8_m16n8k32,
//   fuses 4-stream inject residual mix -> 4x-8x faster batched HC for M=16, 32, 64!
// ============================================================================

__global__ void __launch_bounds__(128, 4)
k_hc_mxfp8_down_act_mma(const __nv_bfloat16* __restrict__ h_in,
                        const void* __restrict__ hc_norm_w,
                        const uint8_t* __restrict__ w_fp8,
                        const uint8_t* __restrict__ w_sc,
                        __nv_bfloat16* __restrict__ act_out,
                        __nv_bfloat16* __restrict__ inj_out,
                        float* __restrict__ split_part,
                        int* __restrict__ counters,
                        int m, int n_down, int k, int low,
                        int norm_dtype, float eps, uint32_t flags) {
    constexpr int SK = 4;  // 4 splits = exact 4 HC streams of 2048 elements each!
    __shared__ __align__(16) uint8_t a_s[16][64];     // 1,024 B
    __shared__ __align__(16) uint8_t as_s[16][2];     //    32 B
    __shared__ __align__(16) uint8_t w_s[32][64];     // 2,048 B
    __shared__ __align__(16) uint8_t ws_s[32][2];     //    64 B
    __shared__ float rinv_s[16];
    __shared__ int is_last;

    const int n32_cnt = (n_down + 31) >> 5;  // 9 for n_down=272
    const int bid     = static_cast<int>(blockIdx.x);
    const int n32     = bid % n32_cnt;
    const int split   = bid / n32_cnt;       // 0..3 -> exact HC stream s!
    const int m_blk   = static_cast<int>(blockIdx.y);
    const int m0      = m_blk * 16;
    const int m_loc   = imin(16, m - m0);
    if (m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;               // 0..3 -> 8 N-cols each (32 cols/CTA)
    const int lane = tid & 31;
    const int g    = lane >> 2;              // 0..7
    const int t    = lane & 3;               // 0..3

    const int d_stream = k >> 2;             // 2048
    const int k_start  = split * d_stream;
    const int kg_total = k >> 6;
    const int kb_start = k_start >> 6;
    const int kb_cnt   = d_stream >> 6;      // 32 K-blocks of 64 per stream

    pdl_wait();

    // 1. Compute exact per-row RMSNorm inverse scale for this stream (4 warps handle 16 rows = 4 rows/warp!)
    for (int rr = warp; rr < m_loc; rr += 4) {
        const __nv_bfloat16* hp = h_in + static_cast<size_t>(m0 + rr) * k + k_start;
        float ss = 0.0f;
        for (int off = lane * 8; off < d_stream; off += 256) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(hp + off));
            const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                ss = __fmaf_rn(f2.x, f2.x, __fmaf_rn(f2.y, f2.y, ss));
            }
        }
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
        if (lane == 0) rinv_s[rr] = rsqrtf(ss / static_cast<float>(d_stream) + eps);
    }
    __syncthreads();

    // 2. Sweep 32 K-blocks of 64: quantize normed h_in[16][64] -> E4M3+UE8M0 & run mma_mxfp8_m16n8k32!
    const int n64    = n32 >> 1;
    const int n_half = (n32 & 1) * 32;
    const int col_base = n32 * 32;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // 16 rows x 8 cols per warp!

    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = (lane >> 4);           // 0 or 1

    for (int kbi = 0; kbi < kb_cnt; ++kbi) {
        const int kb = kb_start + kbi;
        const int k_off = kb * 64;

        // Load W_down[n_half..n_half+31][0..63] via 128-thread cp16 (1 cp16/thread = 2 KiB!)
        const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg_total + kb) * 4096 + n_half * 64;
        const uint8_t* sp = w_sc  + (static_cast<size_t>(n64) * kg_total + kb) * 128  + n_half * 2;
        cp16(&w_s[tid >> 2][(tid & 3) * 16], wp + tid * 16);
        if (tid < 4) cp16(&ws_s[tid * 8][0], sp + tid * 16);
        cp_commit();

        // Simultaneously quantize normed h_in[0..m_loc-1][k_off..k_off+63] -> a_s[16][64] + as_s[16][2]
        // 4 warps process 4 rows/iter; each 16 lanes cover 64 elems (4 elems/lane -> 8 lanes = 32-elem MXFP8 block!)
        const int sub_r = lane >> 4;          // 0 or 1 -> 2 rows per warp per step!
        const int l16   = lane & 15;          // 0..15 -> 4 elems/lane = 64 elems!
        float nw4[4];
        load4_typed(hc_norm_w, norm_dtype, k_off + l16 * 4, nw4);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int rr = warp * 4 + step * 2 + sub_r;
            if (rr < m_loc) {
                float hv[4];
                load4_typed(h_in, Q4_DTYPE_BF16, static_cast<size_t>(m0 + rr) * k + k_off + l16 * 4, hv);
                const float ri = rinv_s[rr];
#pragma unroll
                for (int j = 0; j < 4; ++j) hv[j] = hv[j] * ri * nw4[j];
                float amax = fmaxf(fmaxf(fabsf(hv[0]), fabsf(hv[1])), fmaxf(fabsf(hv[2]), fabsf(hv[3])));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                float inv_q = 0.0f;
                const uint8_t sc = ue8m0_from_amax(amax, inv_q);
                *reinterpret_cast<uint32_t*>(&a_s[rr][l16 * 4]) = pack4_e4m3(hv[0], hv[1], hv[2], hv[3], inv_q);
                if ((l16 & 7) == 0) as_s[rr][l16 >> 3] = sc;
            } else {
                *reinterpret_cast<uint32_t*>(&a_s[rr][l16 * 4]) = 0u;
                if ((l16 & 7) == 0) as_s[rr][l16 >> 3] = 127u;
            }
        }

        cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t af[4];
            ldmatrix4(af, &a_s[ld_r_a][sub * 32 + ld_c_a * 16]);
            const uint32_t sfa = static_cast<uint32_t>(as_s[g + (t & 1) * 8][sub]);
            const int nc = warp * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w_s[nc][sub * 32 + t * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w_s[nc][sub * 32 + 16 + t * 4]);
            const uint32_t sfb = static_cast<uint32_t>(ws_s[nc][sub]);
            mma_mxfp8_m16n8k32(acc, af, b0, b1, sfa, sfb);
        }
        __syncthreads();
    }

    // 3. Store split partials to split_part[split, m0+rr, col] & last CTA merges SK=4 + SiLU!
    const int c0 = col_base + warp * 8 + 2 * t;
    const int r0 = g;
    const int r1 = g + 8;
    if (c0 < n_down) {
        if (r0 < m_loc) {
            const size_t off0 = (static_cast<size_t>(split) * m + (m0 + r0)) * n_down + c0;
            split_part[off0] = acc[0];
            if (c0 + 1 < n_down) split_part[off0 + 1] = acc[1];
        }
        if (r1 < m_loc) {
            const size_t off1 = (static_cast<size_t>(split) * m + (m0 + r1)) * n_down + c0;
            split_part[off1] = acc[2];
            if (c0 + 1 < n_down) split_part[off1 + 1] = acc[3];
        }
    }
    __threadfence();
    __syncthreads();
    const int cnt_idx = m_blk * n32_cnt + n32;
    if (tid == 0) {
        const int arr = atomicAdd(&counters[cnt_idx], 1) + 1;
        is_last = (arr == SK) ? 1 : 0;
        if (is_last) counters[cnt_idx] = 0;
    }
    __syncthreads();

    if (is_last) {
        pdl_launch();
        for (int rr = warp; rr < m_loc; rr += 4) {
            const int col = col_base + lane;
            if (col < n_down) {
                float s = 0.0f;
#pragma unroll
                for (int sp_i = 0; sp_i < SK; ++sp_i) {
                    s += split_part[(static_cast<size_t>(sp_i) * m + (m0 + rr)) * n_down + col];
                }
                if (col < low) {
                    act_out[static_cast<size_t>(m0 + rr) * low + col] = __float2bfloat16_rn(silu_f32(s));
                } else if (inj_out) {
                    inj_out[static_cast<size_t>(m0 + rr) * (n_down - low) + (col - low)] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
k_hc_mxfp8_up_mix_mma(const __nv_bfloat16* __restrict__ act_in,
                      const __nv_bfloat16* __restrict__ inj_in,
                      const __nv_bfloat16* __restrict__ h_in,
                      const uint8_t* __restrict__ w_fp8,
                      const uint8_t* __restrict__ w_sc,
                      __nv_bfloat16* __restrict__ x_out,
                      int m, int n_up, int low, int k_h, uint32_t flags) {
    // SMEM: act_fp8[16][256] (4,096 B) + act_sc[16][8] (128 B) + W_up[64][64] (4,096 B) + W_sc[64][2] (128 B) = 8,448 B!
    __shared__ __align__(16) uint8_t a_s[16][256];
    __shared__ __align__(16) uint8_t as_s[16][8];
    __shared__ __align__(16) uint8_t w_s[64][64];
    __shared__ __align__(16) uint8_t ws_s[64][2];

    const int n64   = static_cast<int>(blockIdx.x);
    const int m_blk = static_cast<int>(blockIdx.y);
    const int m0    = m_blk * 16;
    const int m_loc = imin(16, m - m0);
    const int n0    = n64 * 64;
    if (m_loc <= 0 || n0 >= n_up) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;               // 0..3 -> 16 N-cols each (2 n8 tiles -> 8 regs!)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = low >> 6;               // 4 for low=256

    pdl_wait();

    // 1. Quantize entire act[m0..m0+m_loc-1][0..low-1] ONCE into SMEM (4 warps x 4 rows, 8 lanes = 32-elem block!)
    for (int rr = warp; rr < m_loc; rr += 4) {
        for (int k_off = 0; k_off < low; k_off += 128) {
            float av[4];
            load4_typed(act_in, Q4_DTYPE_BF16, static_cast<size_t>(m0 + rr) * low + k_off + lane * 4, av);
            float amax = fmaxf(fmaxf(fabsf(av[0]), fabsf(av[1])), fmaxf(fabsf(av[2]), fabsf(av[3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            float inv_q = 0.0f;
            const uint8_t sc = ue8m0_from_amax(amax, inv_q);
            *reinterpret_cast<uint32_t*>(&a_s[rr][k_off + lane * 4]) = pack4_e4m3(av[0], av[1], av[2], av[3], inv_q);
            if ((lane & 7) == 0) as_s[rr][(k_off >> 5) + (lane >> 3)] = sc;
        }
    }
    for (int rr = m_loc + warp; rr < 16; rr += 4) {
        for (int k_off = 0; k_off < low; k_off += 128) {
            *reinterpret_cast<uint32_t*>(&a_s[rr][k_off + lane * 4]) = 0u;
            if ((lane & 7) == 0) as_s[rr][(k_off >> 5) + (lane >> 3)] = 127u;
        }
    }

    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = (lane >> 4);

    for (int kb = 0; kb < kg; ++kb) {
        const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096;
        const uint8_t* sp = w_sc  + (static_cast<size_t>(n64) * kg + kb) * 128;
        cp16(&w_s[tid >> 2][(tid & 3) * 16], wp + tid * 16);
        cp16(&w_s[32 + (tid >> 2)][(tid & 3) * 16], wp + (128 + tid) * 16);
        if (tid < 8) cp16(&ws_s[tid * 8][0], sp + tid * 16);
        cp_commit();
        cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t af[4];
            ldmatrix4(af, &a_s[ld_r_a][kb * 64 + sub * 32 + ld_c_a * 16]);
            const uint32_t sfa = static_cast<uint32_t>(as_s[g + (t & 1) * 8][kb * 2 + sub]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int nc = warp * 16 + j * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w_s[nc][sub * 32 + t * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w_s[nc][sub * 32 + 16 + t * 4]);
                const uint32_t sfb = static_cast<uint32_t>(ws_s[nc][sub]);
                mma_mxfp8_m16n8k32(acc[j], af, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    pdl_launch();
    const int d_stream = k_h >> 2;
    const int r0 = m0 + g;
    const int r1 = m0 + g + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c0 = n0 + warp * 16 + j * 8 + 2 * t;
        if (c0 < n_up) {
            if (r0 < m) {
                float v0 = acc[j][0], v1 = acc[j][1];
                if (inj_in && h_in && c0 + 1 < d_stream) {
                    const __nv_bfloat16* ir = inj_in + static_cast<size_t>(r0) * 16;
                    const float i0 = __bfloat162float(__ldg(ir + 0)), i1 = __bfloat162float(__ldg(ir + 1));
                    const float i2 = __bfloat162float(__ldg(ir + 2)), i3 = __bfloat162float(__ldg(ir + 3));
                    const __nv_bfloat16* hr = h_in + static_cast<size_t>(r0) * k_h + c0;
                    const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 0 * d_stream));
                    const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 1 * d_stream));
                    const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 2 * d_stream));
                    const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 3 * d_stream));
                    v0 += h0.x * i0 + h1.x * i1 + h2.x * i2 + h3.x * i3;
                    v1 += h0.y * i0 + h1.y * i1 + h2.y * i2 + h3.y * i3;
                }
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(r0) * n_up + c0) =
                    *reinterpret_cast<const uint32_t*>(&p);
            }
            if (r1 < m) {
                float v0 = acc[j][2], v1 = acc[j][3];
                if (inj_in && h_in && c0 + 1 < d_stream) {
                    const __nv_bfloat16* ir = inj_in + static_cast<size_t>(r1) * 16;
                    const float i0 = __bfloat162float(__ldg(ir + 0)), i1 = __bfloat162float(__ldg(ir + 1));
                    const float i2 = __bfloat162float(__ldg(ir + 2)), i3 = __bfloat162float(__ldg(ir + 3));
                    const __nv_bfloat16* hr = h_in + static_cast<size_t>(r1) * k_h + c0;
                    const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 0 * d_stream));
                    const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 1 * d_stream));
                    const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 2 * d_stream));
                    const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + 3 * d_stream));
                    v0 += h0.x * i0 + h1.x * i1 + h2.x * i2 + h3.x * i3;
                    v1 += h0.y * i0 + h1.y * i1 + h2.y * i2 + h3.y * i3;
                }
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(r1) * n_up + c0) =
                    *reinterpret_cast<const uint32_t*>(&p);
            }
        }
    }
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_mxfp8_quantize(const Q4Mxfp8QuantDesc* d, Q4Stream stream) {
    if (!d || !d->x || !d->x_fp8 || !d->x_sc || d->m <= 0 || d->k <= 0 || (d->k & 127)) return Q4_ERR_INVALID_ARG;
    const dim3 grid(static_cast<unsigned>((d->k + 511) / 512), static_cast<unsigned>(d->m), 1);
    const dim3 block(128, 1, 1);
    if (d->apply_fwht) {
        return launch_kernel(k_mxfp8_quantize<true>, grid, block, 0, stream, d->flags,
                             d->x, static_cast<const half*>(d->suh),
                             static_cast<uint8_t*>(d->x_fp8), static_cast<uint8_t*>(d->x_sc),
                             d->m, d->k, d->x_dtype);
    } else {
        return launch_kernel(k_mxfp8_quantize<false>, grid, block, 0, stream, d->flags,
                             d->x, static_cast<const half*>(d->suh),
                             static_cast<uint8_t*>(d->x_fp8), static_cast<uint8_t*>(d->x_sc),
                             d->m, d->k, d->x_dtype);
    }
}

int32_t q4_mxfp8_gemm_prefill(const Q4Mxfp8GemmDesc* d, Q4Stream stream) {
    if (!d || !d->a_fp8 || !d->a_sc || !d->w_fp8 || !d->w_sc || !d->y) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->n <= 0 || d->k <= 0 || (d->n & 63) || (d->k & 63)) return Q4_ERR_INVALID_ARG;

    const int grid_m = (d->m + 127) / 128;
    const int grid_n = (d->n + 127) / 128;
    const dim3 grid(static_cast<unsigned>(grid_m * grid_n), 1, 1);
    const dim3 block(256, 1, 1);
    constexpr size_t smem = 2 * (128 * 64 + 128 * 2 + 128 * 64 + 128 * 2);  // 33,792 B
    const float alpha = (d->alpha == 0.0f) ? 1.0f : d->alpha;

    return launch_kernel(k_mxfp8_gemm_prefill_128x128, grid, block, smem, stream, d->flags,
                         static_cast<const uint8_t*>(d->a_fp8), static_cast<const uint8_t*>(d->a_sc),
                         static_cast<const uint8_t*>(d->w_fp8), static_cast<const uint8_t*>(d->w_sc),
                         static_cast<const half*>(d->bias), d->y,
                         d->m, d->n, d->k, d->y_dtype, alpha, d->flags);
}

int32_t q4_hc_mxfp8_down_act(const Q4HcMxfp8Desc* d, Q4Stream stream) {
    if (!d || !d->h_in || !d->hc_norm_w || !d->w_down_fp8 || !d->w_down_sc || !d->act) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->k <= 0 || (d->k & 255) || d->n_down <= 0 || d->low <= 0) return Q4_ERR_INVALID_ARG;

    if (d->m == 1 && d->k == 8192 && d->split_part && d->counters) {
        const int sk = 8;
        const int n_tiles = (d->n_down + 15) / 16;
        return launch_kernel(k_hc_mxfp8_down_act_m1, dim3(static_cast<unsigned>(n_tiles * sk)), dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                             static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                             static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                             static_cast<float*>(d->split_part), static_cast<int*>(d->counters),
                             d->n_down, d->k, d->low, sk, d->norm_dtype, d->eps, d->flags);
    }

    // Batch-invariant exact BF16/FP32 path for M=2..64 (0-ULP vs M=1, zero E4M3 activation quantization!)
    if (d->m >= 2 && d->m <= 64 && d->k == 8192 && d->split_part && d->counters) {
        const int sk = 8;
        const int n_tiles = (d->n_down + 15) / 16;
        const dim3 grid_b(static_cast<unsigned>(n_tiles * sk), 1, 1);
        auto launch_b = [&](auto fn) {
            return launch_kernel(fn, grid_b, dim3(128), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                                 static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                                 static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                                 static_cast<float*>(d->split_part), static_cast<int*>(d->counters),
                                 d->m, d->n_down, d->k, d->low, sk, d->norm_dtype, d->eps, d->flags);
        };
        if (d->m <= 8) return launch_b(k_hc_mxfp8_down_act_batch<8>);
        return launch_b(k_hc_mxfp8_down_act_batch<16>);
    }

    // Batched Tensor Core MXFP8 path ONLY for large prefill batches M > 64
    if (d->m > 64 && d->m <= 128 && d->k == 8192 && d->split_part && d->counters) {
        const int n32_cnt = (d->n_down + 31) >> 5;
        const int m_blks  = (d->m + 15) >> 4;
        const dim3 grid_mma(static_cast<unsigned>(n32_cnt * 4), static_cast<unsigned>(m_blks), 1);
        return launch_kernel(k_hc_mxfp8_down_act_mma, grid_mma, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                             static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                             static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                             static_cast<float*>(d->split_part), static_cast<int*>(d->counters),
                             d->m, d->n_down, d->k, d->low, d->norm_dtype, d->eps, d->flags);
    }

    const int sk = (d->split_part && d->counters && d->m <= 16 && (d->k & 1023) == 0) ? 8 : 1;
    const int n_tiles = (d->n_down + 15) / 16;
    const dim3 grid(static_cast<unsigned>(n_tiles * sk), 1, 1);
    const dim3 block(64, 1, 1);

    auto launch = [&](auto fn) {
        return launch_kernel(fn, grid, block, 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                             static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                             static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                             static_cast<float*>(d->split_part), static_cast<int*>(d->counters),
                             d->m, d->n_down, d->k, d->low, sk, d->norm_dtype, d->eps, d->flags);
    };
    if (d->m <= 8) return launch(k_hc_mxfp8_down_act_2w<8>);
    if (d->m <= 16) return launch(k_hc_mxfp8_down_act_2w<16>);
    return launch(k_hc_mxfp8_down_act_2w<8>);
}

int32_t q4_hc_mxfp8_up_mix(const Q4HcMxfp8Desc* d, Q4Stream stream) {
    if (!d || !d->act || !d->w_up_fp8 || !d->w_up_sc || !d->x_out) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->n_up <= 0 || d->low <= 0 || (d->low & 127)) return Q4_ERR_INVALID_ARG;

    if (d->m > 64 && d->m <= 128 && d->low <= 256 && (d->low & 63) == 0) {
        const dim3 grid_mma(static_cast<unsigned>((d->n_up + 63) >> 6), static_cast<unsigned>((d->m + 15) >> 4), 1);
        return launch_kernel(k_hc_mxfp8_up_mix_mma, grid_mma, dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                             static_cast<const __nv_bfloat16*>(d->h_in),
                             static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                             static_cast<__nv_bfloat16*>(d->x_out),
                             d->m, d->n_up, d->low, d->k, d->flags);
    }

    const dim3 grid(static_cast<unsigned>((d->n_up + 15) / 16), 1, 1);
    const dim3 block(128, 1, 1);

    if (d->m == 1) {
        return launch_kernel(k_hc_mxfp8_up_mix_m1, grid, block, 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                             static_cast<const __nv_bfloat16*>(d->h_in),
                             static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                             static_cast<__nv_bfloat16*>(d->x_out),
                             d->n_up, d->low, d->k, d->flags);
    }

    auto launch = [&](auto fn) {
        return launch_kernel(fn, grid, block, 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                             static_cast<const __nv_bfloat16*>(d->h_in),
                             static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                             static_cast<__nv_bfloat16*>(d->x_out),
                             d->m, d->n_up, d->low, d->k, d->flags);
    };
    if (d->m <= 8) return launch(k_hc_mxfp8_up_mix_4w<8>);
    if (d->m <= 16) return launch(k_hc_mxfp8_up_mix_4w<16>);
    return launch(k_hc_mxfp8_up_mix_4w<8>);
}

}  // extern "C"
