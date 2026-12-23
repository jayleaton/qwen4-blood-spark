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
    // 2 warps (64 threads): each warp owns 8 output columns (total 16 cols/CTA!)
    // K = 8192 = 4 streams x 2048; SK = 8 -> each split processes 1024 K-elements (half a stream)!
    // Streams W_down strictly ONCE per tile of up to MAX_M rows (single pass for M<=16).
    __shared__ float rinv_s[MAX_M];
    __shared__ float w_ss[2];
    __shared__ int is_last;

    const int n_tiles = (n_down + 15) / 16;
    const int bid = static_cast<int>(blockIdx.x);
    const int nt = bid % n_tiles;
    const int split = bid / n_tiles;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..1 -> 8 cols each
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7 -> column within warp's 8 cols
    const int t = lane & 3;      // 0..3 -> 8 K-elements per step (32 total across 4 lanes)

    const int col = nt * 16 + warp * 8 + g;
    const int stream_id = (split * 4) / sk;  // which of the 4 streams (0..3) this split lives in
    const int d_stream = k >> 2;             // 2048
    const int k_start = (k * split) / sk;
    const int k_end   = (k * (split + 1)) / sk;
    const int kg = k >> 6;
    const int n64 = col >> 6;
    const int n_loc = col & 63;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int sub_lane = t >> 1;  // t=0,1 -> sub 0 (k+0..31), t=2,3 -> sub 1 (k+32..63)

    // Weight-first PDL: prefetch first 16B weight tile before waiting!
    uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_pref = 127u;
    if (col < n_down && k_start < k_end) {
        const int kb = k_start >> 6;
        const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
        w_pref = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
        sc_pref = __ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane);
    }

    pdl_wait();

    // Stream MXFP8 weights over [k_start, k_end) in steps of 64 K-elements (16B/lane coalesced!)
    for (int r0 = 0; r0 < m; r0 += MAX_M) {
        const int rn = imin(MAX_M, m - r0);

        // Compute per-row RMSNorm rinv for stream_id (2048 elements = 32 elements/thread across 64 threads)
        for (int r = 0; r < rn; ++r) {
            const __nv_bfloat16* hp = h_in + static_cast<size_t>(r0 + r) * k + stream_id * d_stream;
            float ss = 0.0f;
            for (int idx = tid * 8; idx < d_stream; idx += 64 * 8) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(hp + idx));
                const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                    ss = __fmaf_rn(f2.x, f2.x, ss);
                    ss = __fmaf_rn(f2.y, f2.y, ss);
                }
            }
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) w_ss[warp] = ss;
            __syncthreads();
            if (tid == 0) rinv_s[r] = rsqrtf((w_ss[0] + w_ss[1]) / static_cast<float>(d_stream) + eps);
            __syncthreads();
        }

        float acc[MAX_M];
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

        for (int kk = k_start; kk < k_end; kk += 64) {
            const int kb = kk >> 6;
            uint4 wu = make_uint4(0u, 0u, 0u, 0u);
            float wsc = 0.0f;
            if (col < n_down) {
                if (r0 == 0 && kk == k_start) {
                    wu = w_pref;
                    wsc = ue8m0_to_f32(sc_pref);
                } else {
                    const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
                    wu = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
                    wsc = ue8m0_to_f32(__ldg(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2 + sub_lane));
                }
            }

            const uint32_t words[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int k_off = kk + t * 16 + half_idx * 8;
                float nw[8];
                if (norm_dtype == Q4_DTYPE_F32) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off));
                    const float4 b = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off + 4));
                    nw[0] = a.x; nw[1] = a.y; nw[2] = a.z; nw[3] = a.w;
                    nw[4] = b.x; nw[5] = b.y; nw[6] = b.z; nw[7] = b.w;
                } else {
                    const uint4 u = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_off));
                    const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                        nw[2 * j] = f2.x; nw[2 * j + 1] = f2.y;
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
                    const __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(pairs[j], __NV_E4M3);
                    const float2 f2 = __half22float2(h2);
                    wv[2 * j]     = f2.x * wsc * nw[2 * j];
                    wv[2 * j + 1] = f2.y * wsc * nw[2 * j + 1];
                }

#pragma unroll
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < rn) {
                        const uint4 hu = __ldg(reinterpret_cast<const uint4*>(h_in + static_cast<size_t>(r0 + r) * k + k_off));
                        const uint32_t raw[4] = {hu.x, hu.y, hu.z, hu.w};
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                            dot = __fmaf_rn(f2.x, wv[2 * j], dot);
                            dot = __fmaf_rn(f2.y, wv[2 * j + 1], dot);
                        }
                        acc[r] += dot;
                    }
                }
            }
        }

        // Reduce across t=0..3 (4 lanes share each output column!) and scale by rinv_s[r] once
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

    if (sk == 1) {
        pdl_launch();
        return;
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
// 3D. Hyper-Connections (HC) MXFP8 Decode Up+Mix (128 CTAs, XSM elision, PDL)
//
// Grid: (ceil(N_up / 16)) = 128 CTAs for N_up=2048, 2 warps (64t, 4 CTAs/SM!).
// Computes X_out[m, col] = ACT[m, 256] @ W_up[col, 256] + sum_{s=0..3} H[m, s, col] * INJ[m, s]
// ============================================================================

template <int MAX_M>
__global__ void __launch_bounds__(64, 4)
k_hc_mxfp8_up_mix_2w(const __nv_bfloat16* __restrict__ act_in,
                     const __nv_bfloat16* __restrict__ inj_in,
                     const __nv_bfloat16* __restrict__ h_in,
                     const uint8_t* __restrict__ w_fp8,
                     const uint8_t* __restrict__ w_sc,
                     __nv_bfloat16* __restrict__ x_out,
                     int m, int n_up, int low, int k_h, uint32_t flags) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col = static_cast<int>(blockIdx.x) * 16 + warp * 8 + g;
    if (col >= n_up) return;

    const int kg = low >> 6;  // 4 for low=256
    const int n64 = col >> 6;
    const int n_loc = col & 63;

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const int sub_lane = t >> 1;

    // Weight-first PDL: preload first 64-K tile (16B/lane) before waiting on down+act
    const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64) * kg) * 4096 + n_loc * 64 + t * 16;
    const uint4 u_pref = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp0, pol) : __ldg(reinterpret_cast<const uint4*>(wp0));
    const uint8_t sc_pref = __ldg(w_sc + (static_cast<size_t>(n64) * kg) * 128 + n_loc * 2 + sub_lane);

    pdl_wait();

    for (int r0 = 0; r0 < m; r0 += MAX_M) {
        const int rn = imin(MAX_M, m - r0);
        float acc[MAX_M];
#pragma unroll
        for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

        for (int kk = 0; kk < low; kk += 64) {
            const int kb = kk >> 6;
            uint4 wu;
            float wsc;
            if (r0 == 0 && kk == 0) {
                wu = u_pref;
                wsc = ue8m0_to_f32(sc_pref);
            } else {
                const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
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
                        const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                            dot = __fmaf_rn(f2.x, wv[2 * j], dot);
                            dot = __fmaf_rn(f2.y, wv[2 * j + 1], dot);
                        }
                        acc[r] += dot;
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
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if (t == 0) {
                    if (inj_in && h_in && col < d_stream) {
                        // Mix 4 residual streams using INJ[row, 0..3]
                        const float i0 = __bfloat162float(inj_in[static_cast<size_t>(r0 + r) * 16 + 0]);
                        const float i1 = __bfloat162float(inj_in[static_cast<size_t>(r0 + r) * 16 + 1]);
                        const float i2 = __bfloat162float(inj_in[static_cast<size_t>(r0 + r) * 16 + 2]);
                        const float i3 = __bfloat162float(inj_in[static_cast<size_t>(r0 + r) * 16 + 3]);
                        const __nv_bfloat16* hr = h_in + static_cast<size_t>(r0 + r) * k_h + col;
                        s += __bfloat162float(hr[0 * d_stream]) * i0 +
                             __bfloat162float(hr[1 * d_stream]) * i1 +
                             __bfloat162float(hr[2 * d_stream]) * i2 +
                             __bfloat162float(hr[3 * d_stream]) * i3;
                    }
                    x_out[static_cast<size_t>(r0 + r) * n_up + col] = __float2bfloat16_rn(s);
                }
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

    const int sk = (d->split_part && d->counters && d->m <= 16) ? 8 : 1;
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
    if (d->m == 1) return launch(k_hc_mxfp8_down_act_2w<1>);
    if (d->m <= 8) return launch(k_hc_mxfp8_down_act_2w<8>);
    if (d->m <= 16) return launch(k_hc_mxfp8_down_act_2w<16>);
    return launch(k_hc_mxfp8_down_act_2w<8>);
}

int32_t q4_hc_mxfp8_up_mix(const Q4HcMxfp8Desc* d, Q4Stream stream) {
    if (!d || !d->act || !d->w_up_fp8 || !d->w_up_sc || !d->x_out) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->n_up <= 0 || d->low <= 0 || (d->low & 63)) return Q4_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned>((d->n_up + 15) / 16), 1, 1);
    const dim3 block(64, 1, 1);

    auto launch = [&](auto fn) {
        return launch_kernel(fn, grid, block, 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                             static_cast<const __nv_bfloat16*>(d->h_in),
                             static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                             static_cast<__nv_bfloat16*>(d->x_out),
                             d->m, d->n_up, d->low, d->k, d->flags);
    };
    if (d->m == 1) return launch(k_hc_mxfp8_up_mix_2w<1>);
    if (d->m <= 8) return launch(k_hc_mxfp8_up_mix_2w<8>);
    if (d->m <= 16) return launch(k_hc_mxfp8_up_mix_2w<16>);
    return launch(k_hc_mxfp8_up_mix_2w<8>);
}

}  // extern "C"
