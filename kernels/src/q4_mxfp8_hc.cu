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
__global__ void __launch_bounds__(128, 4)
k_mxfp8_quantize(const void* __restrict__ x,
                 const half* __restrict__ suh,
                 uint8_t* __restrict__ x_fp8,
                 uint8_t* __restrict__ x_sc,
                 int m, int k, int x_dtype) {
    pdl_launch();
    const int blk128 = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row0   = static_cast<int>(blockIdx.y) * 4;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    if (blk128 * 128 >= k || row0 >= m) return;

    const int k0 = blk128 * 128 + 4 * lane;
    float sc_in[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if constexpr (APPLY_FWHT) {
        if (suh) {
            load4_typed(suh, Q4_DTYPE_F16, k0, sc_in);
#pragma unroll
            for (int j = 0; j < 4; ++j) sc_in[j] *= HAD_SCALE;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) sc_in[j] = HAD_SCALE;
        }
    }

    pdl_wait();
    const size_t total_elems = static_cast<size_t>(m) * static_cast<size_t>(k);
    const bool evict_x = (total_elems >= 2097152ull);
    const uint64_t pol = evict_x ? l2_evict_first_pol() : 0ull;
    const int k_sc = k >> 5;

#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
        const int row = row0 + dr;
        if (row >= m) break;
        float v[4];
        if (evict_x) load4_typed_evict_pdl(x, x_dtype, static_cast<size_t>(row) * k + k0, v, pol);
        else         load4_typed_pdl(x, x_dtype, static_cast<size_t>(row) * k + k0, v);

        if constexpr (APPLY_FWHT) {
            v[0] *= sc_in[0]; v[1] *= sc_in[1]; v[2] *= sc_in[2]; v[3] *= sc_in[3];
            fwht128(v, lane);
        }

        // 8 consecutive lanes = 32 consecutive elements -> exact 1 MXFP8 scale block!
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        float inv = 0.0f;
        const uint8_t sc = ue8m0_from_amax(amax, inv);
        const uint32_t q4 = pack4_e4m3(v[0], v[1], v[2], v[3], inv);

        uint8_t* dst_fp8 = x_fp8 + static_cast<size_t>(row) * k + k0;
        *reinterpret_cast<uint32_t*>(dst_fp8) = q4;

        const uint32_t e0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 0);
        const uint32_t e1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 8);
        const uint32_t e2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 16);
        const uint32_t e3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc), 24);
        if (lane == 0) {
            const uint32_t packed_sc = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            uint8_t* dst_sc = x_sc + static_cast<size_t>(row) * k_sc + blk128 * 4;
            *reinterpret_cast<uint32_t*>(dst_sc) = packed_sc;
        }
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
    constexpr int STAGE_BYTES = A_BYTES + AS_BYTES + W_BYTES + WS_BYTES; // 16,896 B (2 stages = 33,792 B -> 2 CTAs/SM!)

    extern __shared__ __align__(128) uint8_t smem[];
    pdl_launch();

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

    auto issue_cp_w = [&](int s, int kb) {
        uint8_t* st  = smem + s * STAGE_BYTES;
        uint8_t* sw  = st + A_BYTES + AS_BYTES;
        uint8_t* sws = sw + W_BYTES;
        const int r0 = tid >> 2;
        const int c4 = tid & 3;
        const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64_0) * kg + kb) * 4096;
        cp16(sw + r0 * 64 + swz4_u16(r0, c4) * 16, wp0 + tid * 16);
        if (has_n1) {
            const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(n64_1) * kg + kb) * 4096;
            cp16(sw + 4096 + r0 * 64 + swz4_u16(r0, c4) * 16, wp1 + tid * 16);
        }
        if (tid < 8) {
            cp16(sws + tid * 16, w_sc + (static_cast<size_t>(n64_0) * kg + kb) * 128 + tid * 16);
        } else if (tid < 16 && has_n1) {
            cp16(sws + 128 + (tid - 8) * 16, w_sc + (static_cast<size_t>(n64_1) * kg + kb) * 128 + (tid - 8) * 16);
        }
    };

    auto issue_cp_a = [&](int s, int kb) {
        uint8_t* sa = smem + s * STAGE_BYTES;
        const int r0 = tid >> 2;
        const int c4 = tid & 3;
        cp16z(sa + r0 * 64 + swz4_u16(r0, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0) < m);
        cp16z(sa + (r0 + 64) * 64 + swz4_u16(r0 + 64, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0 + 64, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0 + 64) < m);
    };

    auto issue_cp = [&](int s, int kb) {
        issue_cp_a(s, kb);
        issue_cp_w(s, kb);
        cp_commit();
    };

    auto ld_asc_async = [&](int kb) -> uint16_t {
        if (tid < 128 && (m0 + tid) < m) {
            return ld_u16_pdl(a_sc + static_cast<size_t>(m0 + tid) * k_sc_stride + kb * 2);
        }
        return 0x7F7Fu;
    };

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    // Weight-first PDL: prefetch static kb=0 weights BEFORE pdl_wait()!
    issue_cp_w(0, 0);
    pdl_wait();
    issue_cp_a(0, 0);
    cp_commit();
    uint16_t asc_cur = ld_asc_async(0);
    if (tid < 128) *reinterpret_cast<uint16_t*>(smem + A_BYTES + tid * 2) = asc_cur;

    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = (lane >> 4);  // 0 or 1

    for (int kb = 0; kb < kg; ++kb) {
        cp_wait<0>();
        __syncthreads();
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        uint16_t asc_nxt = 0x7F7Fu;
        if (kb + 1 < kg) {
            issue_cp(nxt, kb + 1);
            asc_nxt = ld_asc_async(kb + 1);
        }

        const uint8_t* st  = smem + cur * STAGE_BYTES;
        const uint8_t* sa  = st;
        const uint8_t* sas = sa + A_BYTES;
        const uint8_t* sw  = sas + AS_BYTES + wn * 4096;
        const uint8_t* sws = sas + AS_BYTES + W_BYTES + wn * 128;

        // Preload all 8 uint16_t W-scale pairs once for both sub=0 and sub=1 (native PTX byte_id)
        uint32_t sfb16[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sfb16[j] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sws + (j * 8 + g) * 2));
        }
        const uint32_t sfa16_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sas + (wm * 32 + 0  + g + (t & 1) * 8) * 2));
        const uint32_t sfa16_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sas + (wm * 32 + 16 + g + (t & 1) * 8) * 2));

        auto run_sub = [&](auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            uint32_t af0[4], af1[4];
            const int r_a0 = wm * 32 + 0  + ld_r_a;
            const int r_a1 = wm * 32 + 16 + ld_r_a;
            ldmatrix4(af0, sa + r_a0 * 64 + swz4_u16(r_a0, SUB * 2 + ld_c_a) * 16);
            ldmatrix4(af1, sa + r_a1 * 64 + swz4_u16(r_a1, SUB * 2 + ld_c_a) * 16);

            uint32_t bf_cur[4], bf_nxt[4];
            ldmatrix4(bf_cur, sw + ld_r_a * 64 + swz4_u16(ld_r_a, SUB * 2 + ld_c_a) * 16);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p + 1 < 4) {
                    const int rb_n = (p + 1) * 16 + ld_r_a;
                    ldmatrix4(bf_nxt, sw + rb_n * 64 + swz4_u16(rb_n, SUB * 2 + ld_c_a) * 16);
                }
                mma_mxfp8_m16n8k32_sub<SUB>(acc[0][p * 2 + 0], af0, bf_cur[0], bf_cur[2], sfa16_0, sfb16[p * 2 + 0]);
                mma_mxfp8_m16n8k32_sub<SUB>(acc[1][p * 2 + 0], af1, bf_cur[0], bf_cur[2], sfa16_1, sfb16[p * 2 + 0]);
                mma_mxfp8_m16n8k32_sub<SUB>(acc[0][p * 2 + 1], af0, bf_cur[1], bf_cur[3], sfa16_0, sfb16[p * 2 + 1]);
                mma_mxfp8_m16n8k32_sub<SUB>(acc[1][p * 2 + 1], af1, bf_cur[1], bf_cur[3], sfa16_1, sfb16[p * 2 + 1]);
                if (p + 1 < 4) {
                    bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                    bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                }
            }
        };
        run_sub(std::integral_constant<int, 0>{});
        run_sub(std::integral_constant<int, 1>{});
        if (kb + 1 < kg && tid < 128) {
            *reinterpret_cast<uint16_t*>(smem + nxt * STAGE_BYTES + A_BYTES + tid * 2) = asc_nxt;
        }
    }

    // Fast coalesced 128-bit streaming epilogue through dead 32 KiB SMEM for BF16/F16 non-accum
    if ((y_dtype == Q4_DTYPE_BF16 || y_dtype == Q4_DTYPE_F16) && !(flags & Q4_FLAG_ACCUM_OUT) && !bias) {
        __syncthreads();
        uint16_t* ep16 = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0_l = wm * 32 + i * 16 + g;
            const int r1_l = r0_l + 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_l = wn * 64 + j * 8 + 2 * t;
                if (y_dtype == Q4_DTYPE_BF16) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
                    *reinterpret_cast<uint32_t*>(ep16 + r0_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(ep16 + r1_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
                } else {
                    const half2 p0 = __floats2half2_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                    const half2 p1 = __floats2half2_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
                    *reinterpret_cast<uint32_t*>(ep16 + r0_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(ep16 + r1_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
                }
            }
        }
        __syncthreads();
        const int c8_ep = tid & 15;   // 16 lanes/row = 128 cols = 256B contiguous!
        const int r_ep  = tid >> 4;   // 0..15
        const int c_glb = n0 + c8_ep * 8;
        if (c_glb < n) {
            uint16_t* y16 = static_cast<uint16_t*>(y_out);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int rr = r_ep + p * 16;
                if (m0 + rr < m) {
                    const uint4 v = *reinterpret_cast<const uint4*>(ep16 + rr * 128 + c8_ep * 8);
                    st_cs_u4(y16 + static_cast<size_t>(m0 + rr) * n + c_glb, v);
                }
            }
        }
        return;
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

// High-occupancy 64x128x64 MXFP8 Prefill GEMM (128t = 4 warps, 25,344 B SMEM -> 3 CTAs/SM = 144 CTAs/wave!):
// Eliminates the 33% wave tail on narrow-N shapes like 4096x512 (2048->512 x 100 calls/prefill chunk!).
__global__ void __launch_bounds__(128, 3)
k_mxfp8_gemm_prefill_64x128(const uint8_t* __restrict__ a_fp8,
                            const uint8_t* __restrict__ a_sc,
                            const uint8_t* __restrict__ w_fp8,
                            const uint8_t* __restrict__ w_sc,
                            const half* __restrict__ bias,
                            void* __restrict__ y_out,
                            int m, int n, int k, int y_dtype, float alpha, uint32_t flags) {
    constexpr int BM = 64, BN = 128, BK = 64;
    constexpr int A_BYTES = BM * BK;         // 4,096 B
    constexpr int AS_BYTES = BM * 2;         //   128 B
    constexpr int W_BYTES = BN * BK;         // 8,192 B
    constexpr int WS_BYTES = BN * 2;         //   256 B
    constexpr int STAGE_BYTES = A_BYTES + AS_BYTES + W_BYTES + WS_BYTES; // 12,672 B (2 stages = 25,344 B)

    extern __shared__ __align__(128) uint8_t smem[];
    pdl_launch();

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
    const int warp = tid >> 5;   // 0..3 -> 2 (M:32) x 2 (N:64)
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 64 cols each
    const int g = lane >> 2;
    const int t = lane & 3;

    const int kg = k >> 6;
    const int k_sc_stride = k >> 5;
    const int n64_0 = n0 >> 6;
    const int n64_1 = n64_0 + 1;
    const bool has_n1 = (n0 + 64) < n;

    auto issue_cp_w = [&](int s, int kb) {
        uint8_t* st  = smem + s * STAGE_BYTES;
        uint8_t* sw  = st + A_BYTES + AS_BYTES;
        uint8_t* sws = sw + W_BYTES;
        const int r0 = tid >> 2;  // 0..31
        const int c4 = tid & 3;   // 0..3
        const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64_0) * kg + kb) * 4096;
        cp16(sw + r0 * 64 + swz4_u16(r0, c4) * 16, wp0 + tid * 16);
        cp16(sw + (r0 + 32) * 64 + swz4_u16(r0 + 32, c4) * 16, wp0 + (tid + 128) * 16);
        if (has_n1) {
            const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(n64_1) * kg + kb) * 4096;
            cp16(sw + 4096 + r0 * 64 + swz4_u16(r0, c4) * 16, wp1 + tid * 16);
            cp16(sw + 4096 + (r0 + 32) * 64 + swz4_u16(r0 + 32, c4) * 16, wp1 + (tid + 128) * 16);
        }
        if (tid < 8) {
            cp16(sws + tid * 16, w_sc + (static_cast<size_t>(n64_0) * kg + kb) * 128 + tid * 16);
        } else if (tid < 16 && has_n1) {
            cp16(sws + 128 + (tid - 8) * 16, w_sc + (static_cast<size_t>(n64_1) * kg + kb) * 128 + (tid - 8) * 16);
        }
    };

    auto issue_cp_a = [&](int s, int kb) {
        uint8_t* sa = smem + s * STAGE_BYTES;
        const int r0 = tid >> 2;
        const int c4 = tid & 3;
        cp16z(sa + r0 * 64 + swz4_u16(r0, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0) < m);
        cp16z(sa + (r0 + 32) * 64 + swz4_u16(r0 + 32, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0 + 32, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0 + 32) < m);
    };

    auto issue_cp = [&](int s, int kb) {
        issue_cp_a(s, kb);
        issue_cp_w(s, kb);
        cp_commit();
    };

    auto ld_asc_async = [&](int kb) -> uint16_t {
        if (tid < 64 && (m0 + tid) < m) {
            return ld_u16_pdl(a_sc + static_cast<size_t>(m0 + tid) * k_sc_stride + kb * 2);
        }
        return 0x7F7Fu;
    };

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    // Weight-first PDL: prefetch static kb=0 weights BEFORE pdl_wait()!
    issue_cp_w(0, 0);
    pdl_wait();
    issue_cp_a(0, 0);
    cp_commit();
    uint16_t asc_cur = ld_asc_async(0);
    if (tid < 64) *reinterpret_cast<uint16_t*>(smem + A_BYTES + tid * 2) = asc_cur;

    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = (lane >> 4);

    for (int kb = 0; kb < kg; ++kb) {
        cp_wait<0>();
        __syncthreads();
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        uint16_t asc_nxt = 0x7F7Fu;
        if (kb + 1 < kg) {
            issue_cp(nxt, kb + 1);
            asc_nxt = ld_asc_async(kb + 1);
        }

        const uint8_t* st  = smem + cur * STAGE_BYTES;
        const uint8_t* sa  = st;
        const uint8_t* sas = sa + A_BYTES;
        const uint8_t* sw  = sas + AS_BYTES + wn * 4096;
        const uint8_t* sws = sas + AS_BYTES + W_BYTES + wn * 128;

        uint32_t sfb16[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sfb16[j] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sws + (j * 8 + g) * 2));
        }
        const uint32_t sfa16_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sas + (wm * 32 + 0  + g + (t & 1) * 8) * 2));
        const uint32_t sfa16_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sas + (wm * 32 + 16 + g + (t & 1) * 8) * 2));

        auto run_sub = [&](auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            uint32_t af0[4], af1[4];
            const int r_a0 = wm * 32 + 0  + ld_r_a;
            const int r_a1 = wm * 32 + 16 + ld_r_a;
            ldmatrix4(af0, sa + r_a0 * 64 + swz4_u16(r_a0, SUB * 2 + ld_c_a) * 16);
            ldmatrix4(af1, sa + r_a1 * 64 + swz4_u16(r_a1, SUB * 2 + ld_c_a) * 16);

            uint32_t bf_cur[4], bf_nxt[4];
            ldmatrix4(bf_cur, sw + ld_r_a * 64 + swz4_u16(ld_r_a, SUB * 2 + ld_c_a) * 16);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p + 1 < 4) {
                    const int rb_n = (p + 1) * 16 + ld_r_a;
                    ldmatrix4(bf_nxt, sw + rb_n * 64 + swz4_u16(rb_n, SUB * 2 + ld_c_a) * 16);
                }
                mma_mxfp8_m16n8k32_sub<SUB>(acc[0][p * 2 + 0], af0, bf_cur[0], bf_cur[2], sfa16_0, sfb16[p * 2 + 0]);
                mma_mxfp8_m16n8k32_sub<SUB>(acc[1][p * 2 + 0], af1, bf_cur[0], bf_cur[2], sfa16_1, sfb16[p * 2 + 0]);
                mma_mxfp8_m16n8k32_sub<SUB>(acc[0][p * 2 + 1], af0, bf_cur[1], bf_cur[3], sfa16_0, sfb16[p * 2 + 1]);
                mma_mxfp8_m16n8k32_sub<SUB>(acc[1][p * 2 + 1], af1, bf_cur[1], bf_cur[3], sfa16_1, sfb16[p * 2 + 1]);
                if (p + 1 < 4) {
                    bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                    bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                }
            }
        };
        run_sub(std::integral_constant<int, 0>{});
        run_sub(std::integral_constant<int, 1>{});
        if (kb + 1 < kg && tid < 64) {
            *reinterpret_cast<uint16_t*>(smem + nxt * STAGE_BYTES + A_BYTES + tid * 2) = asc_nxt;
        }
    }

    if ((y_dtype == Q4_DTYPE_BF16 || y_dtype == Q4_DTYPE_F16) && !(flags & Q4_FLAG_ACCUM_OUT) && !bias) {
        __syncthreads();
        uint16_t* ep16 = reinterpret_cast<uint16_t*>(smem);  // 64 * 128 * 2 = 16,384 B <= 25,344 B!
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0_l = wm * 32 + i * 16 + g;
            const int r1_l = r0_l + 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_l = wn * 64 + j * 8 + 2 * t;
                if (y_dtype == Q4_DTYPE_BF16) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
                    *reinterpret_cast<uint32_t*>(ep16 + r0_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(ep16 + r1_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
                } else {
                    const half2 p0 = __floats2half2_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                    const half2 p1 = __floats2half2_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
                    *reinterpret_cast<uint32_t*>(ep16 + r0_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(ep16 + r1_l * 128 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
                }
            }
        }
        __syncthreads();
        const int c8_ep = tid & 15;   // 16 lanes/row = 128 cols = 256B contiguous!
        const int r_ep  = tid >> 4;   // 0..7
        const int c_glb = n0 + c8_ep * 8;
        if (c_glb < n) {
            uint16_t* y16 = static_cast<uint16_t*>(y_out);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int rr = r_ep + p * 8;
                if (m0 + rr < m) {
                    const uint4 v = *reinterpret_cast<const uint4*>(ep16 + rr * 128 + c8_ep * 8);
                    st_cs_u4(y16 + static_cast<size_t>(m0 + rr) * n + c_glb, v);
                }
            }
        }
        return;
    }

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

// High-occupancy 64x64x64 MXFP8 GEMM (128t = 4 warps = 2x2, 16,896 B SMEM -> 4 CTAs/SM = 192 CTAs/wave!):
// Fixes low SM utilization for batched DFlash2 & small/medium-M MXFP8 shapes (M=28..256, N=1024..6144)
// where 128x128 launches only 16-32 CTAs on 48 SMs (33-67% SM util)!
__global__ void __launch_bounds__(128, 4)
k_mxfp8_gemm_prefill_64x64(const uint8_t* __restrict__ a_fp8,
                           const uint8_t* __restrict__ a_sc,
                           const uint8_t* __restrict__ w_fp8,
                           const uint8_t* __restrict__ w_sc,
                           const half* __restrict__ bias,
                           void* __restrict__ y_out,
                           int m, int n, int k, int y_dtype, float alpha, uint32_t flags) {
    constexpr int BM = 64, BN = 64, BK = 64;
    constexpr int A_BYTES = BM * BK;         // 4,096 B
    constexpr int AS_BYTES = BM * 2;         //   128 B
    constexpr int W_BYTES = BN * BK;         // 4,096 B
    constexpr int WS_BYTES = BN * 2;         //   128 B
    constexpr int STAGE_BYTES = A_BYTES + AS_BYTES + W_BYTES + WS_BYTES; // 8,448 B (2 stages = 16,896 B -> 4 CTAs/SM!)

    extern __shared__ __align__(128) uint8_t smem[];
    pdl_launch();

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
    const int warp = tid >> 5;   // 0..3 -> 2 (M:32) x 2 (N:32)
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 32 cols each (4 n8 tiles)
    const int g = lane >> 2;
    const int t = lane & 3;

    const int kg = k >> 6;
    const int k_sc_stride = k >> 5;
    const int n64 = n0 >> 6;

    auto issue_cp_w = [&](int s, int kb) {
        uint8_t* st  = smem + s * STAGE_BYTES;
        uint8_t* sw  = st + A_BYTES + AS_BYTES;
        uint8_t* sws = sw + W_BYTES;
        const int r0 = tid >> 2;  // 0..31
        const int c4 = tid & 3;   // 0..3
        const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096;
        cp16(sw + r0 * 64 + swz4_u16(r0, c4) * 16, wp + tid * 16);
        cp16(sw + (r0 + 32) * 64 + swz4_u16(r0 + 32, c4) * 16, wp + (tid + 128) * 16);
        if (tid < 8) {
            cp16(sws + tid * 16, w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + tid * 16);
        }
    };

    auto issue_cp_a = [&](int s, int kb) {
        uint8_t* sa = smem + s * STAGE_BYTES;
        const int r0 = tid >> 2;
        const int c4 = tid & 3;
        cp16z(sa + r0 * 64 + swz4_u16(r0, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0) < m);
        cp16z(sa + (r0 + 32) * 64 + swz4_u16(r0 + 32, c4) * 16,
              a_fp8 + static_cast<size_t>(imin(m0 + r0 + 32, m - 1)) * k + kb * 64 + c4 * 16,
              (m0 + r0 + 32) < m);
    };

    auto issue_cp = [&](int s, int kb) {
        issue_cp_a(s, kb);
        issue_cp_w(s, kb);
        cp_commit();
    };

    auto ld_asc_async = [&](int kb) -> uint16_t {
        if (tid < 64 && (m0 + tid) < m) {
            return ld_u16_pdl(a_sc + static_cast<size_t>(m0 + tid) * k_sc_stride + kb * 2);
        }
        return 0x7F7Fu;
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    // Weight-first PDL: prefetch static kb=0 weights BEFORE pdl_wait()!
    issue_cp_w(0, 0);
    pdl_wait();
    issue_cp_a(0, 0);
    cp_commit();
    uint16_t asc_cur = ld_asc_async(0);
    if (tid < 64) *reinterpret_cast<uint16_t*>(smem + A_BYTES + tid * 2) = asc_cur;

    const int ld_r_a = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c_a = (lane >> 4);

    for (int kb = 0; kb < kg; ++kb) {
        cp_wait<0>();
        __syncthreads();
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        uint16_t asc_nxt = 0x7F7Fu;
        if (kb + 1 < kg) {
            issue_cp(nxt, kb + 1);
            asc_nxt = ld_asc_async(kb + 1);
        }

        const uint8_t* st  = smem + cur * STAGE_BYTES;
        const uint8_t* sa  = st;
        const uint8_t* sas = sa + A_BYTES;
        const uint8_t* sw  = sas + AS_BYTES + wn * 2048;
        const uint8_t* sws = sas + AS_BYTES + W_BYTES + wn * 64;

        uint32_t sfb16[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sfb16[j] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sws + (j * 8 + g) * 2));
        }
        const uint32_t sfa16_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sas + (wm * 32 + 0  + g + (t & 1) * 8) * 2));
        const uint32_t sfa16_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sas + (wm * 32 + 16 + g + (t & 1) * 8) * 2));

        auto run_sub = [&](auto sub_tag) {
            constexpr int SUB = decltype(sub_tag)::value;
            uint32_t af0[4], af1[4];
            const int r_a0 = wm * 32 + 0  + ld_r_a;
            const int r_a1 = wm * 32 + 16 + ld_r_a;
            ldmatrix4(af0, sa + r_a0 * 64 + swz4_u16(r_a0, SUB * 2 + ld_c_a) * 16);
            ldmatrix4(af1, sa + r_a1 * 64 + swz4_u16(r_a1, SUB * 2 + ld_c_a) * 16);

            uint32_t bf0[4], bf1[4];
            const int rb0 = wn * 32 + ld_r_a;
            const int rb1 = rb0 + 16;
            ldmatrix4(bf0, sw + ld_r_a * 64 + swz4_u16(rb0, SUB * 2 + ld_c_a) * 16);
            ldmatrix4(bf1, sw + (16 + ld_r_a) * 64 + swz4_u16(rb1, SUB * 2 + ld_c_a) * 16);

            mma_mxfp8_m16n8k32_sub<SUB>(acc[0][0], af0, bf0[0], bf0[2], sfa16_0, sfb16[0]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[1][0], af1, bf0[0], bf0[2], sfa16_1, sfb16[0]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[0][1], af0, bf0[1], bf0[3], sfa16_0, sfb16[1]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[1][1], af1, bf0[1], bf0[3], sfa16_1, sfb16[1]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[0][2], af0, bf1[0], bf1[2], sfa16_0, sfb16[2]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[1][2], af1, bf1[0], bf1[2], sfa16_1, sfb16[2]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[0][3], af0, bf1[1], bf1[3], sfa16_0, sfb16[3]);
            mma_mxfp8_m16n8k32_sub<SUB>(acc[1][3], af1, bf1[1], bf1[3], sfa16_1, sfb16[3]);
        };
        run_sub(std::integral_constant<int, 0>{});
        run_sub(std::integral_constant<int, 1>{});
        if (kb + 1 < kg && tid < 64) {
            *reinterpret_cast<uint16_t*>(smem + nxt * STAGE_BYTES + A_BYTES + tid * 2) = asc_nxt;
        }
    }

    if ((y_dtype == Q4_DTYPE_BF16 || y_dtype == Q4_DTYPE_F16) && !(flags & Q4_FLAG_ACCUM_OUT) && !bias) {
        __syncthreads();
        uint16_t* ep16 = reinterpret_cast<uint16_t*>(smem);  // 64 * 64 * 2 = 8,192 B <= 16,896 B!
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0_l = wm * 32 + i * 16 + g;
            const int r1_l = r0_l + 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c_l = wn * 32 + j * 8 + 2 * t;
                if (y_dtype == Q4_DTYPE_BF16) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
                    *reinterpret_cast<uint32_t*>(ep16 + r0_l * 64 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(ep16 + r1_l * 64 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
                } else {
                    const half2 p0 = __floats2half2_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                    const half2 p1 = __floats2half2_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
                    *reinterpret_cast<uint32_t*>(ep16 + r0_l * 64 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
                    *reinterpret_cast<uint32_t*>(ep16 + r1_l * 64 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
                }
            }
        }
        __syncthreads();
        const int c8_ep = tid & 7;    // 8 lanes/row = 64 cols = 128B contiguous!
        const int r_ep  = tid >> 3;   // 0..15
        const int c_glb = n0 + c8_ep * 8;
        if (c_glb < n) {
            uint16_t* y16 = static_cast<uint16_t*>(y_out);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int rr = r_ep + p * 16;
                if (m0 + rr < m) {
                    const uint4 v = *reinterpret_cast<const uint4*>(ep16 + rr * 64 + c8_ep * 8);
                    st_cs_u4(y16 + static_cast<size_t>(m0 + rr) * n + c_glb, v);
                }
            }
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = m0 + wm * 32 + i * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = n0 + wn * 32 + j * 8 + 2 * t;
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
        pdl_launch();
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
        pdl_launch();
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
// 3C-tc. Unified Bit-Exact FP16 Tensor Core HC Down+Act & Up+Mix (M=1..64)
//
// Pass 3b structural upgrades:
//   - Down+Act: 16 N-cols/CTA x SK=8 = 136 CTAs (ALL 136 resident in 1 single wave!),
//     4 warps = 2 N-groups (8 cols each) x 2 K-halves (512 K = 8 steps/warp!),
//     4-warp cooperative RMSNorm (ALL 128t keep their 1024 K-slice in regs at M=1!),
//     early pdl_launch() before epilogue (overlaps Up+Mix launch & W_up prefetch!),
//     1-barrier warp-0 epilogue at M=1, static L2-resident .bss g_hc_tc_sp (SK=8).
//   - Up+Mix: 64t (2 warps = 16 N-cols/CTA -> 128 CTAs, 1 wave!), 100% of W_up
//     prefetched before pdl_wait(), in-register __shfl_sync unpack, direct
//     coalesced x_out store -> ONLY 1 barrier in the entire kernel!
//   - Exact same RMSNorm tree + MMA + (wk0+wk1) + SK=8 order across M=1..64 ->
//     0-ULP [ROW0-INV] bit-exactness between M=1 and M=2/4/8/16/32!
// ============================================================================

constexpr uint32_t Q4_FLAG_HC_GATED_RESIDUAL = (1u << 16);

constexpr int Q4_HC_TC_SK      = 8;
constexpr int Q4_HC_TC_MAX_M   = 256;
constexpr int Q4_HC_TC_MAX_N   = 320;
constexpr int Q4_HC_RINV_MAX_M = 16384;
constexpr int Q4_HC_SM_MAX_M   = 256;
__device__ __align__(16) float g_hc_tc_sp[Q4_HC_TC_SK * Q4_HC_TC_MAX_M * Q4_HC_TC_MAX_N];
__device__ int g_hc_tc_cnt[32 * 16];
__device__ __align__(16) float g_hc_rinv[Q4_HC_RINV_MAX_M * 4];
__device__ __align__(16) half  g_hc_hnorm[Q4_HC_SM_MAX_M * 8192];

// Single-pass RMSNorm for small-M HC Down (M=2..64): computes bit-exact half(h * nw) into L2-resident
// g_hc_hnorm[M, 8192] and rinv into g_hc_rinv[M, 4] ONCE instead of 64-288x redundantly across CTAs!
__global__ void __launch_bounds__(128, 4)
k_hc_rmsnorm_small_m(const __nv_bfloat16* __restrict__ h_in,
                     const void* __restrict__ hc_norm_w,
                     float* __restrict__ rinv_out,
                     int m, int k, int norm_dtype, float eps) {
    pdl_launch();
    __shared__ float w_ss[4];
    const int stream_id = static_cast<int>(blockIdx.x);  // 0..3
    const int row       = static_cast<int>(blockIdx.y);  // 0..m-1
    if (row >= m) return;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int d_stream  = k >> 2;  // 2048
    const int s_base    = stream_id * d_stream;

    float nw0[8], nw1[8];
    if (norm_dtype == Q4_DTYPE_F32) {
        const float* np = static_cast<const float*>(hc_norm_w) + s_base;
        const float4 a0 = __ldg(reinterpret_cast<const float4*>(np + tid * 8));
        const float4 a1 = __ldg(reinterpret_cast<const float4*>(np + tid * 8 + 4));
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(np + 1024 + tid * 8));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(np + 1024 + tid * 8 + 4));
        nw0[0] = a0.x; nw0[1] = a0.y; nw0[2] = a0.z; nw0[3] = a0.w;
        nw0[4] = a1.x; nw0[5] = a1.y; nw0[6] = a1.z; nw0[7] = a1.w;
        nw1[0] = b0.x; nw1[1] = b0.y; nw1[2] = b0.z; nw1[3] = b0.w;
        nw1[4] = b1.x; nw1[5] = b1.y; nw1[6] = b1.z; nw1[7] = b1.w;
    } else {
        const __nv_bfloat16* np = static_cast<const __nv_bfloat16*>(hc_norm_w) + s_base;
        const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(np + tid * 8));
        const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(np + 1024 + tid * 8));
        const uint32_t r0w[4] = {u0.x, u0.y, u0.z, u0.w};
        const uint32_t r1w[4] = {u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0w[j]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1w[j]));
            nw0[2 * j] = f0.x; nw0[2 * j + 1] = f0.y;
            nw1[2 * j] = f1.x; nw1[2 * j + 1] = f1.y;
        }
    }

    pdl_wait();

    const __nv_bfloat16* hp = h_in + static_cast<size_t>(row) * k + s_base;
    const uint4 hu0 = ld_v4_pdl(hp + tid * 8);
    const uint4 hu1 = ld_v4_pdl(hp + 1024 + tid * 8);
    const uint32_t h0w[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
    const uint32_t h1w[4] = {hu1.x, hu1.y, hu1.z, hu1.w};

    float ss = 0.0f;
    uint32_t out0[4], out1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0w[j]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1w[j]));
        ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
        ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
        const half2 p0 = __floats2half2_rn(fminf(fmaxf(f0.x * nw0[2 * j], -65504.0f), 65504.0f),
                                           fminf(fmaxf(f0.y * nw0[2 * j + 1], -65504.0f), 65504.0f));
        const half2 p1 = __floats2half2_rn(fminf(fmaxf(f1.x * nw1[2 * j], -65504.0f), 65504.0f),
                                           fminf(fmaxf(f1.y * nw1[2 * j + 1], -65504.0f), 65504.0f));
        out0[j] = *reinterpret_cast<const uint32_t*>(&p0);
        out1[j] = *reinterpret_cast<const uint32_t*>(&p1);
    }
    half* dst = g_hc_hnorm + static_cast<size_t>(row) * k + s_base;
    *reinterpret_cast<uint4*>(dst + tid * 8)        = make_uint4(out0[0], out0[1], out0[2], out0[3]);
    *reinterpret_cast<uint4*>(dst + 1024 + tid * 8) = make_uint4(out1[0], out1[1], out1[2], out1[3]);

#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
    if (lane == 0) w_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        const float ri = rsqrtf((w_ss[0] + w_ss[1] + w_ss[2] + w_ss[3]) / static_cast<float>(d_stream) + eps);
        const size_t ridx = static_cast<size_t>(row) * 4 + stream_id;
        g_hc_rinv[ridx] = ri;
        if (rinv_out) rinv_out[ridx] = ri;
    }
}

// Zero-SMEM register-shuffle FP8 weight repack for small-M HC kernels:
// Converts per-lane 16B weight chunk (row=g, chunk=t) directly into 4 x_slot words
// matching mma_f16_m16n8k16 B operand pairs (low16=e0, high16=e1). Eliminates 2 KiB w_s + __syncwarp()!
__device__ __forceinline__ void hc_repack_fp8_to_slots(uint4 w, int t, uint32_t (&slot)[4]) {
    const uint32_t p0 = __byte_perm(w.x, w.z, 0x5410u);
    const uint32_t p1 = __byte_perm(w.x, w.z, 0x7632u);
    const uint32_t p2 = __byte_perm(w.y, w.w, 0x5410u);
    const uint32_t p3 = __byte_perm(w.y, w.w, 0x7632u);
    mxfp8_repack_b_u4(make_uint4(p0, p1, p2, p3), t, slot[0], slot[1], slot[2], slot[3]);
}

__device__ __forceinline__ float hc_ld_f32_cg(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}

// Single-pass weight-reuse HC Down+Act for M=17..256 (grid.y = ceil(M/M_CAP) -> 4x fewer W_down reads at M=114!):
// Exact N_TILE=16, 128-136 CTAs/m_blk, 2 N-groups x 2 K-halves (ki=0..7 + ki=8..15), SK=8 order -> 0-ULP [ROW0-INV]!
// Only 3 KiB SMEM -> 3-4 CTAs/SM occupancy, 1-ahead weight-first PDL prefetch, 0 B spills even under -lineinfo!
template <int M_CAP>
__global__ void __launch_bounds__(128, (M_CAP <= 32) ? 4 : 3)
k_hc_mxfp8_down_act_small_m(const uint8_t* __restrict__ w_fp8,
                            const uint8_t* __restrict__ w_sc,
                            __nv_bfloat16* __restrict__ act_out,
                            __nv_bfloat16* __restrict__ inj_out,
                            int m, int n_down, int k, int low, uint32_t flags) {
    pdl_launch();
    constexpr int N_M16 = (M_CAP <= 16) ? 1 : (M_CAP / 16);
    __shared__ float kred[2][8][16];                 // 1,024 B (ZERO w_s SMEM!)
    __shared__ int is_last;

    const int n_tiles   = (n_down + 15) >> 4;
    const int bid       = static_cast<int>(blockIdx.x);
    const int nt        = bid % n_tiles;
    const int split     = bid / n_tiles;             // 0..7
    const int m_blk     = static_cast<int>(blockIdx.y);
    const int m0        = m_blk * M_CAP;
    const int m_loc     = imin(M_CAP, m - m0);
    if (m_loc <= 0) return;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;                  // 0..3
    const int lane      = tid & 31;
    const int wn        = warp >> 1;                 // 0..1 -> 8 cols each
    const int wk        = warp & 1;                  // 0..1 -> 512 K-half each
    const int g         = lane >> 2;                 // 0..7
    const int t         = lane & 3;                  // 0..3

    const int col       = nt * 16 + wn * 8 + g;
    const int stream_id = split >> 1;
    const int k_start   = split * 1024 + wk * 512;
    const int kg        = k >> 6;                    // 128
    const int kb0       = split * 16 + wk * 8;
    const int n64       = col >> 6;
    const int n_loc     = col & 63;

    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64 = [&](int kb, uint4& wu, uint16_t& sc2) {
        if (col < n_down) {
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u), w_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_cur = 0x7F7Fu, sc_nxt = 0x7F7Fu;
    load_w64(kb0, w_cur, sc_cur);
    if constexpr (M_CAP <= 16) load_w64(kb0 + 1, w_nxt, sc_nxt);

    pdl_wait();

    if constexpr (M_CAP == 8) {
        float acc[2] = {0.0f, 0.0f};
        const int rr0 = (g < m_loc) ? (m0 + g) : m0;
#pragma unroll 4
        for (int ki = 0; ki < 8; ++ki) {
            uint4 w_nxt2 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc_nxt2 = 0x7F7Fu;
            if (ki + 2 < 8) load_w64(kb0 + ki + 2, w_nxt2, sc_nxt2);

            uint32_t w_slot[4];
            hc_repack_fp8_to_slots(w_cur, t, w_slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int ks_off = k_start + ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                    const half* hp = g_hc_hnorm + static_cast<size_t>(rr0) * k + ks_off;
                    const uint32_t a0 = ld_u32_pdl(hp);
                    const uint32_t a2 = ld_u32_pdl(hp + 8);

                    const uint32_t sw = w_slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                    mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                acc[0] = __fmaf_rn(blk2[0], wsc0, acc[0]);
                acc[1] = __fmaf_rn(blk2[1], wsc1, acc[1]);
            }
            if constexpr (M_CAP <= 16) {
                w_cur = w_nxt; sc_cur = sc_nxt;
                w_nxt = w_nxt2; sc_nxt = sc_nxt2;
            } else {
                w_cur = w_nxt2; sc_cur = sc_nxt2;
            }
        }
        if (g < m_loc) {
            kred[wk][g][wn * 8 + 2 * t + 0] = acc[0];
            kred[wk][g][wn * 8 + 2 * t + 1] = acc[1];
        }
        __syncthreads();
        if (wk == 0 && g < m_loc) {
            const int row   = m0 + g;
            const int c_out = nt * 16 + wn * 8 + 2 * t;
            const int l_off = wn * 8 + 2 * t;
            const float ri = ld_f32_pdl(g_hc_rinv + static_cast<size_t>(row) * 4 + stream_id);
            const float v0 = (kred[0][g][l_off]     + kred[1][g][l_off])     * ri;
            const float v1 = (kred[0][g][l_off + 1] + kred[1][g][l_off + 1]) * ri;
            if (c_out + 1 < n_down) {
                *reinterpret_cast<float2*>(&g_hc_tc_sp[(static_cast<size_t>(split) * m + row) * n_down + c_out]) = make_float2(v0, v1);
            } else if (c_out < n_down) {
                g_hc_tc_sp[(static_cast<size_t>(split) * m + row) * n_down + c_out] = v0;
            }
        }
    } else {
        float acc[N_M16][4];
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mi][c] = 0.0f;

#pragma unroll 1
        for (int ki = 0; ki < 8; ++ki) {
            uint4 w_nxt2 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc_nxt2 = 0x7F7Fu;
            if constexpr (M_CAP <= 16) {
                if (ki + 2 < 8) load_w64(kb0 + ki + 2, w_nxt2, sc_nxt2);
            } else {
                if (ki + 1 < 8) load_w64(kb0 + ki + 1, w_nxt2, sc_nxt2);
            }

            uint32_t w_slot[4];
            hc_repack_fp8_to_slots(w_cur, t, w_slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk[N_M16][4];
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
                    for (int c = 0; c < 4; ++c) blk[mi][c] = 0.0f;

#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const uint32_t sw = w_slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };

                    const int ks_off = k_start + ki * 64 + sub * 32 + k16 * 16 + 2 * t;
#pragma unroll
                    for (int mi = 0; mi < N_M16; ++mi) {
                        const int r0 = mi * 16 + g;
                        const int r1 = r0 + 8;
                        const half* p0 = g_hc_hnorm + static_cast<size_t>(m0 + (r0 < m_loc ? r0 : 0)) * k + ks_off;
                        const half* p1 = g_hc_hnorm + static_cast<size_t>(m0 + (r1 < m_loc ? r1 : 0)) * k + ks_off;
                        uint32_t af[4];
                        af[0] = ld_u32_pdl(p0);
                        af[1] = ld_u32_pdl(p1);
                        af[2] = ld_u32_pdl(p0 + 8);
                        af[3] = ld_u32_pdl(p1 + 8);
                        mma_f16_m16n8k16(blk[mi], af, b);
                    }
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi) {
                    acc[mi][0] = __fmaf_rn(blk[mi][0], wsc0, acc[mi][0]);
                    acc[mi][1] = __fmaf_rn(blk[mi][1], wsc1, acc[mi][1]);
                    acc[mi][2] = __fmaf_rn(blk[mi][2], wsc0, acc[mi][2]);
                    acc[mi][3] = __fmaf_rn(blk[mi][3], wsc1, acc[mi][3]);
                }
            }
            if constexpr (M_CAP <= 16) {
                w_cur = w_nxt; sc_cur = sc_nxt;
                w_nxt = w_nxt2; sc_nxt = sc_nxt2;
            } else {
                w_cur = w_nxt2; sc_cur = sc_nxt2;
            }
        }

        const int c_out = nt * 16 + wn * 8 + 2 * t;
        const int l_off = wn * 8 + 2 * t;
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi) {
            for (int hf = 0; hf < 2; ++hf) {
                const int r_base = mi * 16 + hf * 8;
                if (r_base >= m_loc) break;
                const int rr = r_base + g;
                if (rr < m_loc) {
                    kred[wk][g][l_off + 0] = hf ? acc[mi][2] : acc[mi][0];
                    kred[wk][g][l_off + 1] = hf ? acc[mi][3] : acc[mi][1];
                }
                __syncthreads();
                if (wk == 0 && rr < m_loc) {
                    const int row = m0 + rr;
                    const float ri = ld_f32_pdl(g_hc_rinv + static_cast<size_t>(row) * 4 + stream_id);
                    const float v0 = (kred[0][g][l_off + 0] + kred[1][g][l_off + 0]) * ri;
                    const float v1 = (kred[0][g][l_off + 1] + kred[1][g][l_off + 1]) * ri;
                    if (c_out + 1 < n_down) {
                        *reinterpret_cast<float2*>(&g_hc_tc_sp[(static_cast<size_t>(split) * m + row) * n_down + c_out]) = make_float2(v0, v1);
                    } else if (c_out < n_down) {
                        g_hc_tc_sp[(static_cast<size_t>(split) * m + row) * n_down + c_out] = v0;
                    }
                }
                if (r_base + 8 < m_loc) __syncthreads();
            }
        }
    }

    __threadfence();
    __syncthreads();
    const int cnt_idx = m_blk * 32 + nt;
    if (tid == 0) {
        const int arr = atomicAdd(&g_hc_tc_cnt[cnt_idx], 1) + 1;
        is_last = (arr == Q4_HC_TC_SK) ? 1 : 0;
        if (is_last) g_hc_tc_cnt[cnt_idx] = 0;
    }
    __syncthreads();

    if (is_last) {
        const int c_loc = lane & 15;
        const int r_sub = lane >> 4;  // 0..1 -> 8 rows/iter across 4 warps!
        const int c_w   = nt * 16 + c_loc;
        if (c_w < n_down) {
            for (int rr = warp * 2 + r_sub; rr < m_loc; rr += 8) {
                const int row = m0 + rr;
                float sv[Q4_HC_TC_SK];
#pragma unroll
                for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) {
                    sv[sp] = hc_ld_f32_cg(&g_hc_tc_sp[(static_cast<size_t>(sp) * m + row) * n_down + c_w]);
                }
                float s = 0.0f;
#pragma unroll
                for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) s += sv[sp];
                if (c_w < low) {
                    act_out[static_cast<size_t>(row) * low + c_w] = __float2bfloat16_rn(silu_f32(s));
                } else if (inj_out) {
                    inj_out[static_cast<size_t>(row) * (n_down - low) + (c_w - low)] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M <= 8 ? 4 : 2)
k_hc_mxfp8_down_act_tc(const __nv_bfloat16* __restrict__ h_in,
                       const void* __restrict__ hc_norm_w,
                       const uint8_t* __restrict__ w_fp8,
                       const uint8_t* __restrict__ w_sc,
                       __nv_bfloat16* __restrict__ act_out,
                       __nv_bfloat16* __restrict__ inj_out,
                       float* __restrict__ rinv_out,
                       int m, int n_down, int k, int low,
                       int norm_dtype, float eps, uint32_t flags) {
    pdl_launch();
    constexpr int N_TILE = (MAX_M <= 8) ? 16 : 32;
    __shared__ __align__(16) half h_norm[MAX_M][1024];
    __shared__ float kred_sm[2][MAX_M <= 8 ? MAX_M : 1][16];  // ZERO w_s SMEM!
    __shared__ float w_ss[4][MAX_M];
    __shared__ int is_last;

    const int n_tiles   = (n_down + N_TILE - 1) / N_TILE;
    const int bid       = static_cast<int>(blockIdx.x);
    const int nt        = bid % n_tiles;
    const int split     = bid / n_tiles;        // 0..7
    const int m_blk     = (MAX_M == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0_blk    = m_blk * MAX_M;
    const int rn_blk    = (MAX_M == 1) ? 1 : imin(MAX_M, m - r0_blk);
    if (rn_blk <= 0) return;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;             // 0..3
    const int lane      = tid & 31;
    const int wn        = (MAX_M <= 8) ? (warp >> 1) : warp;
    const int wk        = (MAX_M <= 8) ? (warp & 1)  : 0;
    const int g         = lane >> 2;            // 0..7 -> col within N-group
    const int t         = lane & 3;             // 0..3 -> 16 bytes of W per lane

    const int col         = nt * N_TILE + wn * 8 + g;
    const int stream_id   = split >> 1;         // 0..3
    const int half_id     = split & 1;          // 0..1 (1024-elem half of 2048-elem stream)
    const int d_stream    = k >> 2;             // 2048
    const int stream_base = stream_id * d_stream;
    const int k_start     = split * 1024;
    const int kg          = k >> 6;             // 128
    const int kb0         = split * 16 + wk * 8;
    const int n64         = col >> 6;
    const int n_loc       = col & 63;

    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64 = [&](int kb, uint4& wu, uint16_t& sc2) {
        if (col < n_down) {
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    // Weight-first PDL: prefetch first 2 64-K weight blocks (25% of W_down at M=1!) BEFORE pdl_wait()!
    uint4 w_pref0 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_pref0 = 0x7F7Fu;
    uint4 w_pref1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_pref1 = 0x7F7Fu;
    load_w64(kb0, w_pref0, sc_pref0);
    if constexpr (MAX_M <= 8) {
        load_w64(kb0 + 1, w_pref1, sc_pref1);
    }

    pdl_wait();

    {
        const int r0 = r0_blk;
        const int rn = rn_blk;

        // 1. Single-barrier 4-warp cooperative RMSNorm + FP16 h_norm[0..rn-1][0..1023]
        //    Stores half(h * nw) BEFORE the barrier and multiplies acc * rinv AFTER the K-loop ->
        //    eliminates 1 full CTA barrier at M=1 AND 1 full global h_in re-read + barrier at M=2..64!
        float rinv_r0 = 1.0f;
        if constexpr (MAX_M == 1) {
            const uint4 hu0 = ld_v4_pdl(h_in + stream_base + tid * 8);
            const uint4 hu1 = ld_v4_pdl(h_in + stream_base + 1024 + tid * 8);
            const uint32_t r0w[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
            const uint32_t r1w[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
            float ss = 0.0f;
            float hv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0w[j]));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1w[j]));
                ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
                ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
                hv[2 * j]     = half_id ? f1.x : f0.x;
                hv[2 * j + 1] = half_id ? f1.y : f0.y;
            }
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
            if (lane == 0) w_ss[warp][0] = ss;

            if (norm_dtype == Q4_DTYPE_F32) {
                const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_start + tid * 8));
                const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_start + tid * 8 + 4));
                hv[0] *= n0.x; hv[1] *= n0.y; hv[2] *= n0.z; hv[3] *= n0.w;
                hv[4] *= n1.x; hv[5] *= n1.y; hv[6] *= n1.z; hv[7] *= n1.w;
            } else {
                const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_start + tid * 8));
                const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
                    hv[2 * j]     *= nf.x;
                    hv[2 * j + 1] *= nf.y;
                }
            }
            uint32_t out_w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half2 hp2 = __floats2half2_rn(fminf(fmaxf(hv[2 * j], -65504.0f), 65504.0f),
                                                    fminf(fmaxf(hv[2 * j + 1], -65504.0f), 65504.0f));
                out_w[j] = *reinterpret_cast<const uint32_t*>(&hp2);
            }
            *reinterpret_cast<uint4*>(&h_norm[0][tid * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
            __syncthreads();  // ONLY barrier for RMSNorm + ENTIRE K-loop!
            rinv_r0 = rsqrtf((w_ss[0][0] + w_ss[1][0] + w_ss[2][0] + w_ss[3][0]) / static_cast<float>(d_stream) + eps);
            if (nt == 0 && half_id == 0 && tid == 0) {
                g_hc_rinv[stream_id] = rinv_r0;
                if (rinv_out) rinv_out[stream_id] = rinv_r0;
            }
        } else {
            float nw[8];
            if (norm_dtype == Q4_DTYPE_F32) {
                const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_start + tid * 8));
                const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_start + tid * 8 + 4));
                nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
            } else {
                const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_start + tid * 8));
                const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
                    nw[2 * j] = nf.x; nw[2 * j + 1] = nf.y;
                }
            }
            for (int r = 0; r < rn; ++r) {
                const __nv_bfloat16* hp = h_in + static_cast<size_t>(r0 + r) * k + stream_base;
                const uint4 hu0 = ld_v4_pdl(hp + tid * 8);
                const uint4 hu1 = ld_v4_pdl(hp + 1024 + tid * 8);
                const uint32_t r0w[4] = {hu0.x, hu0.y, hu0.z, hu0.w};
                const uint32_t r1w[4] = {hu1.x, hu1.y, hu1.z, hu1.w};
                float ss = 0.0f;
                uint32_t out_w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0w[j]));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1w[j]));
                    ss = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, ss));
                    ss = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, ss));
                    const float x0 = (half_id ? f1.x : f0.x) * nw[2 * j];
                    const float x1 = (half_id ? f1.y : f0.y) * nw[2 * j + 1];
                    const half2 hp2 = __floats2half2_rn(fminf(fmaxf(x0, -65504.0f), 65504.0f),
                                                        fminf(fmaxf(x1, -65504.0f), 65504.0f));
                    out_w[j] = *reinterpret_cast<const uint32_t*>(&hp2);
                }
                *reinterpret_cast<uint4*>(&h_norm[r][tid * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
                if (lane == 0) w_ss[warp][r] = ss;
            }
            __syncthreads();  // ONLY barrier for RMSNorm + ENTIRE K-loop!
            if (nt == 0 && half_id == 0 && tid < rn) {
                const float ri = rsqrtf((w_ss[0][tid] + w_ss[1][tid] + w_ss[2][tid] + w_ss[3][tid]) / static_cast<float>(d_stream) + eps);
                const size_t ridx = static_cast<size_t>(r0 + tid) * 4 + stream_id;
                g_hc_rinv[ridx] = ri;
                if (rinv_out) rinv_out[ridx] = ri;
            }
        }

        // 2. ZERO-CTA-BARRIER K-loop with 0-bank-conflict XOR w_s staging!
        uint4 w_cur = w_pref0;
        uint16_t sc_cur = sc_pref0;

        if constexpr (MAX_M == 1) {
            uint4 w_nxt = w_pref1;
            uint16_t sc_nxt = sc_pref1;
            float acc[2] = {0.0f, 0.0f};
            const int k_half_off = wk * 512;
#pragma unroll 4
            for (int ki = 0; ki < 8; ++ki) {
                uint4 w_nxt2 = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sc_nxt2 = 0x7F7Fu;
                if (ki + 2 < 8) load_w64(kb0 + ki + 2, w_nxt2, sc_nxt2);

                uint32_t w_slot[4];
                hc_repack_fp8_to_slots(w_cur, t, w_slot);
                const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
                const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const int ks_off = k_half_off + ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h_norm[0][ks_off]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h_norm[0][ks_off + 8]);

                        const uint32_t sw = w_slot[sub * 2 + k16];
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                        const uint32_t b[2] = {
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1)
                        };
                        mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                    }
                    const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                    const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                    acc[0] = __fmaf_rn(blk2[0], wsc0, acc[0]);
                    acc[1] = __fmaf_rn(blk2[1], wsc1, acc[1]);
                }
                w_cur  = w_nxt;
                sc_cur = sc_nxt;
                w_nxt  = w_nxt2;
                sc_nxt = sc_nxt2;
            }

            if (g == 0) {
                kred_sm[wk][0][wn * 8 + 2 * t + 0] = acc[0];
                kred_sm[wk][0][wn * 8 + 2 * t + 1] = acc[1];
            }
            __syncthreads();  // ONLY epilogue CTA barrier at M=1!
            if (warp != 0) return;
            const int c_w0 = nt * 16 + lane;
            if (lane < 16 && c_w0 < n_down) {
                g_hc_tc_sp[static_cast<size_t>(split) * n_down + c_w0] =
                    (kred_sm[0][0][lane] + kred_sm[1][0][lane]) * rinv_r0;
            }
            __threadfence();
            __syncwarp();
            int last_f = 0;
            if (lane == 0) {
                const int arr = atomicAdd(&g_hc_tc_cnt[nt], 1) + 1;
                last_f = (arr == Q4_HC_TC_SK) ? 1 : 0;
                if (last_f) g_hc_tc_cnt[nt] = 0;
            }
            if (__shfl_sync(0xffffffffu, last_f, 0)) {
                if (lane < 16 && c_w0 < n_down) {
                    float sv[Q4_HC_TC_SK];
#pragma unroll
                    for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) {
                        sv[sp] = hc_ld_f32_cg(&g_hc_tc_sp[static_cast<size_t>(sp) * n_down + c_w0]);
                    }
                    float s = 0.0f;
#pragma unroll
                    for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) s += sv[sp];
                    if (c_w0 < low) act_out[c_w0] = __float2bfloat16_rn(silu_f32(s));
                    else if (inj_out) inj_out[c_w0 - low] = __float2bfloat16_rn(s);
                }
            }
            return;
        } else if constexpr (MAX_M <= 8) {
            // N_TILE=16 (136/128 CTAs = 1 resident wave at 4 CTAs/SM!), 2 K-halves x 8 ki -> 2x faster K-loop, 0-ULP!
            uint4 w_nxt = w_pref1;
            uint16_t sc_nxt = sc_pref1;
            float acc[2] = {0.0f, 0.0f};
            const int k_half_off = wk * 512;
            const int rr0 = (g < rn) ? g : 0;
#pragma unroll 4
            for (int ki = 0; ki < 8; ++ki) {
                uint4 w_nxt2 = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sc_nxt2 = 0x7F7Fu;
                if (ki + 2 < 8) load_w64(kb0 + ki + 2, w_nxt2, sc_nxt2);

                uint32_t w_slot[4];
                hc_repack_fp8_to_slots(w_cur, t, w_slot);
                const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
                const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const int ks_off = k_half_off + ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h_norm[rr0][ks_off]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h_norm[rr0][ks_off + 8]);

                        const uint32_t sw = w_slot[sub * 2 + k16];
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                        const uint32_t b[2] = {
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1)
                        };
                        mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                    }
                    const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                    const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                    acc[0] = __fmaf_rn(blk2[0], wsc0, acc[0]);
                    acc[1] = __fmaf_rn(blk2[1], wsc1, acc[1]);
                }
                w_cur  = w_nxt;
                sc_cur = sc_nxt;
                w_nxt  = w_nxt2;
                sc_nxt = sc_nxt2;
            }

            if (g < rn) {
                kred_sm[wk][g][wn * 8 + 2 * t + 0] = acc[0];
                kred_sm[wk][g][wn * 8 + 2 * t + 1] = acc[1];
            }
            __syncthreads();
            if (wk == 0 && g < rn) {
                const float ri = rsqrtf((w_ss[0][g] + w_ss[1][g] + w_ss[2][g] + w_ss[3][g]) / static_cast<float>(d_stream) + eps);
                const int c_out = nt * 16 + wn * 8 + 2 * t;
                const int l_off = wn * 8 + 2 * t;
                const float v0 = (kred_sm[0][g][l_off]     + kred_sm[1][g][l_off])     * ri;
                const float v1 = (kred_sm[0][g][l_off + 1] + kred_sm[1][g][l_off + 1]) * ri;
                if (c_out + 1 < n_down) {
                    *reinterpret_cast<float2*>(&g_hc_tc_sp[(static_cast<size_t>(split) * m + (r0 + g)) * n_down + c_out]) =
                        make_float2(v0, v1);
                } else if (c_out < n_down) {
                    g_hc_tc_sp[(static_cast<size_t>(split) * m + (r0 + g)) * n_down + c_out] = v0;
                }
            }
        } else {
            // N_TILE=32 (72 CTAs = 1 wave!): each warp runs ki=0..7 into acc0 and ki=8..15 into acc1,
            // then acc0 + acc1 in registers -> ZERO kred SMEM, ZERO kred barrier, 0-ULP bit-exact with M=1!
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rr0 = (g < rn) ? g : 0;
            const int rr1 = (g + 8 < rn) ? (g + 8) : 0;

#pragma unroll 4
            for (int ki = 0; ki < 16; ++ki) {
                uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sc_nxt = 0x7F7Fu;
                if (ki + 1 < 16) load_w64(kb0 + ki + 1, w_nxt, sc_nxt);

                uint32_t w_slot[4];
                hc_repack_fp8_to_slots(w_cur, t, w_slot);
                const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t) * 4);
                const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_cur), (2 * t + 1) * 4);

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                        uint32_t af[4];
                        af[0] = *reinterpret_cast<const uint32_t*>(&h_norm[rr0][ks_off]);
                        af[1] = *reinterpret_cast<const uint32_t*>(&h_norm[rr1][ks_off]);
                        af[2] = *reinterpret_cast<const uint32_t*>(&h_norm[rr0][ks_off + 8]);
                        af[3] = *reinterpret_cast<const uint32_t*>(&h_norm[rr1][ks_off + 8]);

                        const uint32_t sw = w_slot[sub * 2 + k16];
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                        const uint32_t b[2] = {
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1)
                        };
                        mma_f16_m16n8k16(blk, af, b);
                    }
                    const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                    const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                    if (ki < 8) {
                        acc0[0] = __fmaf_rn(blk[0], wsc0, acc0[0]);
                        acc0[1] = __fmaf_rn(blk[1], wsc1, acc0[1]);
                        acc0[2] = __fmaf_rn(blk[2], wsc0, acc0[2]);
                        acc0[3] = __fmaf_rn(blk[3], wsc1, acc0[3]);
                    } else {
                        acc1[0] = __fmaf_rn(blk[0], wsc0, acc1[0]);
                        acc1[1] = __fmaf_rn(blk[1], wsc1, acc1[1]);
                        acc1[2] = __fmaf_rn(blk[2], wsc0, acc1[2]);
                        acc1[3] = __fmaf_rn(blk[3], wsc1, acc1[3]);
                    }
                }
                w_cur  = w_nxt;
                sc_cur = sc_nxt;
            }

            // Direct coalesced float2 stores to g_hc_tc_sp with post-K rinv scaling (0-ULP bit-exact with M=1!)
            const float ri0 = (g < rn) ? rsqrtf((w_ss[0][g] + w_ss[1][g] + w_ss[2][g] + w_ss[3][g]) / static_cast<float>(d_stream) + eps) : 0.0f;
            const float ri1 = (g + 8 < rn) ? rsqrtf((w_ss[0][g + 8] + w_ss[1][g + 8] + w_ss[2][g + 8] + w_ss[3][g + 8]) / static_cast<float>(d_stream) + eps) : 0.0f;
            const int c_out = nt * 32 + warp * 8 + 2 * t;
            if (c_out + 1 < n_down) {
                if (g < rn) {
                    *reinterpret_cast<float2*>(&g_hc_tc_sp[(static_cast<size_t>(split) * m + (r0 + g)) * n_down + c_out]) =
                        make_float2((acc0[0] + acc1[0]) * ri0, (acc0[1] + acc1[1]) * ri0);
                }
                if (g + 8 < rn) {
                    *reinterpret_cast<float2*>(&g_hc_tc_sp[(static_cast<size_t>(split) * m + (r0 + g + 8)) * n_down + c_out]) =
                        make_float2((acc0[2] + acc1[2]) * ri1, (acc0[3] + acc1[3]) * ri1);
                }
            } else if (c_out < n_down) {
                if (g < rn) g_hc_tc_sp[(static_cast<size_t>(split) * m + (r0 + g)) * n_down + c_out] = (acc0[0] + acc1[0]) * ri0;
                if (g + 8 < rn) g_hc_tc_sp[(static_cast<size_t>(split) * m + (r0 + g + 8)) * n_down + c_out] = (acc0[2] + acc1[2]) * ri1;
            }
        }
    }

    __threadfence();
    __syncthreads();
    const int cnt_idx = m_blk * 32 + nt;
    if (tid == 0) {
        const int arr = atomicAdd(&g_hc_tc_cnt[cnt_idx], 1) + 1;
        is_last = (arr == Q4_HC_TC_SK) ? 1 : 0;
        if (is_last) g_hc_tc_cnt[cnt_idx] = 0;
    }
    __syncthreads();

    if (is_last) {
        if constexpr (MAX_M <= 8) {
            // 16 cols x 8 rows/iter across 4 warps (all 128 threads busy for M=8!)
            const int c_loc = lane & 15;
            const int r_sub = lane >> 4;
            const int c_w   = nt * 16 + c_loc;
            if (c_w < n_down) {
                for (int rr = warp * 2 + r_sub; rr < rn_blk; rr += 8) {
                    const int row = r0_blk + rr;
                    float sv[Q4_HC_TC_SK];
#pragma unroll
                    for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) {
                        sv[sp] = hc_ld_f32_cg(&g_hc_tc_sp[(static_cast<size_t>(sp) * m + row) * n_down + c_w]);
                    }
                    float s = 0.0f;
#pragma unroll
                    for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) s += sv[sp];
                    if (c_w < low) {
                        act_out[static_cast<size_t>(row) * low + c_w] = __float2bfloat16_rn(silu_f32(s));
                    } else if (inj_out) {
                        inj_out[static_cast<size_t>(row) * (n_down - low) + (c_w - low)] = __float2bfloat16_rn(s);
                    }
                }
            }
        } else {
            // All 4 warps (128t = 32 cols x 4 rows/iter) coalesce SK=8 reduction for this m_blk!
            const int c_w = nt * 32 + lane;
            if (c_w < n_down) {
                for (int rr = warp; rr < rn_blk; rr += 4) {
                    const int row = r0_blk + rr;
                    float sv[Q4_HC_TC_SK];
#pragma unroll
                    for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) {
                        sv[sp] = hc_ld_f32_cg(&g_hc_tc_sp[(static_cast<size_t>(sp) * m + row) * n_down + c_w]);
                    }
                    float s = 0.0f;
#pragma unroll
                    for (int sp = 0; sp < Q4_HC_TC_SK; ++sp) s += sv[sp];
                    if (c_w < low) {
                        act_out[static_cast<size_t>(row) * low + c_w] = __float2bfloat16_rn(silu_f32(s));
                    } else if (inj_out) {
                        inj_out[static_cast<size_t>(row) * (n_down - low) + (c_w - low)] = __float2bfloat16_rn(s);
                    }
                }
            }
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(MAX_M == 1 ? 128 : 64, 4)
k_hc_mxfp8_up_mix_tc(const __nv_bfloat16* __restrict__ act_in,
                     const __nv_bfloat16* __restrict__ inj_in,
                     const __nv_bfloat16* __restrict__ h_in,
                     const uint8_t* __restrict__ w_fp8,
                     const uint8_t* __restrict__ w_sc,
                     __nv_bfloat16* __restrict__ x_out,
                     int m, int n_up, int low, int k_h, uint32_t flags) {
    pdl_launch();
    __shared__ __align__(16) half act_s[(MAX_M == 1) ? 4 : MAX_M][256];
    __shared__ float kred_up[2][16];

    const int n_blk = static_cast<int>(blockIdx.x);
    const int m_blk = (MAX_M == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0_blk = m_blk * MAX_M;
    const int rn_blk = (MAX_M == 1) ? 1 : imin(MAX_M, m - r0_blk);
    if (rn_blk <= 0) return;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int wn    = (MAX_M == 1) ? (warp >> 1) : warp;
    const int wk    = (MAX_M == 1) ? (warp & 1)  : 0;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    const int col   = n_blk * 16 + wn * 8 + g;
    const int kg    = low >> 6;             // 4 for low=256
    const int n64   = col >> 6;
    const int n_loc = col & 63;

    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64 = [&](int kb, uint4& wu, uint16_t& sc2) {
        if (col < n_up) {
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    const int d_stream = k_h >> 2;
    const int c0 = n_blk * 16 + wn * 8 + 2 * t;

    auto write_pair = [&](int row, float v0, float v1) {
        if (inj_in && h_in && c0 + 1 < d_stream) {
            const uint2 iu = __ldg(reinterpret_cast<const uint2*>(inj_in + static_cast<size_t>(row) * 16));
            const float2 i01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iu.x));
            const float2 i23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iu.y));
            const __nv_bfloat16* hr = h_in + static_cast<size_t>(row) * k_h + c0;
            const uint32_t hu0 = __ldg(reinterpret_cast<const uint32_t*>(hr + 0 * d_stream));
            const uint32_t hu1 = __ldg(reinterpret_cast<const uint32_t*>(hr + 1 * d_stream));
            const uint32_t hu2 = __ldg(reinterpret_cast<const uint32_t*>(hr + 2 * d_stream));
            const uint32_t hu3 = __ldg(reinterpret_cast<const uint32_t*>(hr + 3 * d_stream));
            const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu0));
            const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu1));
            const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu2));
            const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu3));
            v0 += h0.x * i01.x + h1.x * i01.y + h2.x * i23.x + h3.x * i23.y;
            v1 += h0.y * i01.x + h1.y * i01.y + h2.y * i23.x + h3.y * i23.y;
        }
        const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(row) * n_up + c0) =
            *reinterpret_cast<const uint32_t*>(&p);
    };

    if constexpr (MAX_M == 1) {
        // 4 warps = 10.67 warps/SM, ONLY 2 uint4s/lane prefetched BEFORE pdl_wait()!
        uint4 w_p[2];
        uint16_t sc_p[2];
        load_w64(wk * 2 + 0, w_p[0], sc_p[0]);
        load_w64(wk * 2 + 1, w_p[1], sc_p[1]);

        pdl_wait();

        // Each warp loads ONLY its own 128-elem half of act_in (lane < 16 loads 128 BF16s = 1 uint4/lane!)
        if (lane < 16) {
            const uint4 au = ld_v4_pdl(act_in + wk * 128 + lane * 8);
            const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
            uint32_t out_w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                out_w[j] = *reinterpret_cast<const uint32_t*>(&hp);
            }
            *reinterpret_cast<uint4*>(&act_s[warp][lane * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
        __syncwarp();

        float acc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t w_slot[4];
            hc_repack_fp8_to_slots(w_p[ki], t, w_slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&act_s[warp][ks_off]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&act_s[warp][ks_off + 8]);

                    const uint32_t sw = w_slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                    const uint32_t b[2] = {
                        *reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1)
                    };
                    mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                acc[0] = __fmaf_rn(blk2[0], wsc0, acc[0]);
                acc[1] = __fmaf_rn(blk2[1], wsc1, acc[1]);
            }
        }
        if (g == 0) {
            kred_up[wk][wn * 8 + 2 * t + 0] = acc[0];
            kred_up[wk][wn * 8 + 2 * t + 1] = acc[1];
        }
        __syncthreads();
        if (wk == 0 && g == 0 && c0 + 1 < n_up) {
            const int l_off = wn * 8 + 2 * t;
            write_pair(0, kred_up[0][l_off] + kred_up[1][l_off],
                          kred_up[0][l_off + 1] + kred_up[1][l_off + 1]);
        }
    } else {
        uint4 w_p[4];
        uint16_t sc_p[4];
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) load_w64(ki, w_p[ki], sc_p[ki]);

        pdl_wait();

        {
            const int r0 = r0_blk;
            const int rn = rn_blk;

            for (int r = warp; r < rn; r += 2) {
                const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(r0 + r) * low + lane * 8);
                const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
                uint32_t out_w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                    const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                        fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                    out_w[j] = *reinterpret_cast<const uint32_t*>(&hp);
                }
                *reinterpret_cast<uint4*>(&act_s[r][lane * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
            }
            __syncthreads();

            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rr0 = (g < rn) ? g : 0;
            const int rr1 = (g + 8 < rn) ? (g + 8) : 0;

#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                uint32_t w_slot[4];
                hc_repack_fp8_to_slots(w_p[ki], t, w_slot);
                const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t) * 4);
                const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t + 1) * 4);

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                        uint32_t af[4];
                        af[0] = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off]);
                        af[1] = *reinterpret_cast<const uint32_t*>(&act_s[rr1][ks_off]);
                        af[2] = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off + 8]);
                        af[3] = *reinterpret_cast<const uint32_t*>(&act_s[rr1][ks_off + 8]);

                        const uint32_t sw = w_slot[sub * 2 + k16];
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                        const uint32_t b[2] = {
                            *reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1)
                        };
                        mma_f16_m16n8k16(blk, af, b);
                    }
                    const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                    const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                    if (ki < 2) {
                        acc0[0] = __fmaf_rn(blk[0], wsc0, acc0[0]);
                        acc0[1] = __fmaf_rn(blk[1], wsc1, acc0[1]);
                        acc0[2] = __fmaf_rn(blk[2], wsc0, acc0[2]);
                        acc0[3] = __fmaf_rn(blk[3], wsc1, acc0[3]);
                    } else {
                        acc1[0] = __fmaf_rn(blk[0], wsc0, acc1[0]);
                        acc1[1] = __fmaf_rn(blk[1], wsc1, acc1[1]);
                        acc1[2] = __fmaf_rn(blk[2], wsc0, acc1[2]);
                        acc1[3] = __fmaf_rn(blk[3], wsc1, acc1[3]);
                    }
                }
            }

            if (c0 + 1 < n_up) {
                if (g < rn) write_pair(r0 + g, acc0[0] + acc1[0], acc0[1] + acc1[1]);
                if (g + 8 < rn) write_pair(r0 + g + 8, acc0[2] + acc1[2], acc0[3] + acc1[3]);
            }
        }
    }
}

// Single-pass weight-reuse HC Up+Mix (Std) for M=2..64 (grid.y = 1 -> 1.0x W_up read across ALL M rows!)
// Exact ki=0..1 + ki=2..3 split in regs -> 0-ULP [ROW0-INV]!
template <int M_CAP>
__global__ void __launch_bounds__(64, (M_CAP <= 16) ? 8 : 4)
k_hc_mxfp8_up_mix_small_m(const __nv_bfloat16* __restrict__ act_in,
                          const __nv_bfloat16* __restrict__ inj_in,
                          const __nv_bfloat16* __restrict__ h_in,
                          const uint8_t* __restrict__ w_fp8,
                          const uint8_t* __restrict__ w_sc,
                          __nv_bfloat16* __restrict__ x_out,
                          int m, int n_up, int low, int k_h, uint32_t flags) {
    pdl_launch();
    constexpr int N_M16 = (M_CAP <= 16) ? 1 : (M_CAP / 16);
    constexpr int ACT_K = (M_CAP <= 32) ? 256 : 64;
    __shared__ __align__(16) half act_s[M_CAP][ACT_K];

    const int n_blk = static_cast<int>(blockIdx.x);
    const int m_blk = static_cast<int>(blockIdx.y);
    const int m0    = m_blk * M_CAP;
    const int m_loc = imin(M_CAP, m - m0);
    if (m_loc <= 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int col   = n_blk * 16 + warp * 8 + g;
    const int kg    = low >> 6;
    const int n64   = col >> 6;
    const int n_loc = col & 63;

    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64 = [&](int kb, uint4& wu, uint16_t& sc2) {
        if (col < n_up) {
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    uint4 w_p[4];
    uint16_t sc_p[4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) load_w64(ki, w_p[ki], sc_p[ki]);

    pdl_wait();

    if constexpr (M_CAP <= 32) {
        for (int r = warp; r < m_loc; r += 2) {
            const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(m0 + r) * low + lane * 8);
            const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
            uint32_t out_w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                out_w[j] = *reinterpret_cast<const uint32_t*>(&hp);
            }
            *reinterpret_cast<uint4*>(&act_s[r][lane * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
        __syncthreads();
    }

    const int d_stream = k_h >> 2;
    const int c0 = n_blk * 16 + warp * 8 + 2 * t;
    auto write_pair = [&](int row, float v0, float v1) {
        if (inj_in && h_in && c0 + 1 < d_stream) {
            const uint2 iu = __ldg(reinterpret_cast<const uint2*>(inj_in + static_cast<size_t>(row) * 16));
            const float2 i01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iu.x));
            const float2 i23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iu.y));
            const __nv_bfloat16* hr = h_in + static_cast<size_t>(row) * k_h + c0;
            const uint32_t hu0 = __ldg(reinterpret_cast<const uint32_t*>(hr + 0 * d_stream));
            const uint32_t hu1 = __ldg(reinterpret_cast<const uint32_t*>(hr + 1 * d_stream));
            const uint32_t hu2 = __ldg(reinterpret_cast<const uint32_t*>(hr + 2 * d_stream));
            const uint32_t hu3 = __ldg(reinterpret_cast<const uint32_t*>(hr + 3 * d_stream));
            const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu0));
            const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu1));
            const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu2));
            const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu3));
            v0 += h0.x * i01.x + h1.x * i01.y + h2.x * i23.x + h3.x * i23.y;
            v1 += h0.y * i01.x + h1.y * i01.y + h2.y * i23.x + h3.y * i23.y;
        }
        const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(row) * n_up + c0) = *reinterpret_cast<const uint32_t*>(&p);
    };

    if constexpr (M_CAP == 8) {
        float acc0[2] = {0.0f, 0.0f};
        float acc1[2] = {0.0f, 0.0f};
        const int rr0 = (g < m_loc) ? g : 0;
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            uint32_t w_slot[4];
            hc_repack_fp8_to_slots(w_p[ki], t, w_slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t + 1) * 4);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off + 8]);
                    const uint32_t sw = w_slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                    mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                if (ki < 2) {
                    acc0[0] = __fmaf_rn(blk2[0], wsc0, acc0[0]);
                    acc0[1] = __fmaf_rn(blk2[1], wsc1, acc0[1]);
                } else {
                    acc1[0] = __fmaf_rn(blk2[0], wsc0, acc1[0]);
                    acc1[1] = __fmaf_rn(blk2[1], wsc1, acc1[1]);
                }
            }
        }
        if (c0 + 1 < n_up && g < m_loc) write_pair(m0 + g, acc0[0] + acc1[0], acc0[1] + acc1[1]);
    } else {
        float acc0[N_M16][4], acc1[N_M16][4];
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc0[mi][c] = 0.0f; acc1[mi][c] = 0.0f; }

#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            if constexpr (M_CAP > 32) {
                if (ki > 0) __syncthreads();
                for (int r = tid >> 3; r < m_loc; r += 8) {
                    const int c8 = (tid & 7) * 8;
                    const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(m0 + r) * low + ki * 64 + c8);
                    const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
                    uint32_t out_w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                        const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                            fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                        out_w[j] = *reinterpret_cast<const uint32_t*>(&hp);
                    }
                    *reinterpret_cast<uint4*>(&act_s[r][c8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                }
                __syncthreads();
            }
            uint32_t w_slot[4];
            hc_repack_fp8_to_slots(w_p[ki], t, w_slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk[N_M16][4];
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
                    for (int c = 0; c < 4; ++c) blk[mi][c] = 0.0f;

#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const uint32_t sw = w_slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(sw >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };

                    const int ks_off = ((M_CAP <= 32) ? (ki * 64) : 0) + sub * 32 + k16 * 16 + 2 * t;
#pragma unroll
                    for (int mi = 0; mi < N_M16; ++mi) {
                        const int r0 = (mi * 16 + g < m_loc) ? (mi * 16 + g) : 0;
                        const int r1 = (mi * 16 + g + 8 < m_loc) ? (mi * 16 + g + 8) : 0;
                        uint32_t af[4];
                        af[0] = *reinterpret_cast<const uint32_t*>(&act_s[r0][ks_off]);
                        af[1] = *reinterpret_cast<const uint32_t*>(&act_s[r1][ks_off]);
                        af[2] = *reinterpret_cast<const uint32_t*>(&act_s[r0][ks_off + 8]);
                        af[3] = *reinterpret_cast<const uint32_t*>(&act_s[r1][ks_off + 8]);
                        mma_f16_m16n8k16(blk[mi], af, b);
                    }
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi) {
                    if (ki < 2) {
                        acc0[mi][0] = __fmaf_rn(blk[mi][0], wsc0, acc0[mi][0]);
                        acc0[mi][1] = __fmaf_rn(blk[mi][1], wsc1, acc0[mi][1]);
                        acc0[mi][2] = __fmaf_rn(blk[mi][2], wsc0, acc0[mi][2]);
                        acc0[mi][3] = __fmaf_rn(blk[mi][3], wsc1, acc0[mi][3]);
                    } else {
                        acc1[mi][0] = __fmaf_rn(blk[mi][0], wsc0, acc1[mi][0]);
                        acc1[mi][1] = __fmaf_rn(blk[mi][1], wsc1, acc1[mi][1]);
                        acc1[mi][2] = __fmaf_rn(blk[mi][2], wsc0, acc1[mi][2]);
                        acc1[mi][3] = __fmaf_rn(blk[mi][3], wsc1, acc1[mi][3]);
                    }
                }
            }
        }
        if (c0 + 1 < n_up) {
#pragma unroll
            for (int mi = 0; mi < N_M16; ++mi) {
                const int r0 = mi * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < m_loc) write_pair(m0 + r0, acc0[mi][0] + acc1[mi][0], acc0[mi][1] + acc1[mi][1]);
                if (r1 < m_loc) write_pair(m0 + r1, acc0[mi][2] + acc1[mi][2], acc0[mi][3] + acc1[mi][3]);
            }
        }
    }
}

// ============================================================================
// 3D-gated. Native Qwen4 GatedResidual HC Up+Mix (flags & (1u << 16))
//
// Fuses per-stream sigmoid gating with RMSNorm'd residual mix in ONE kernel:
//   x_out[r, c] = 0.25f * sum_{s=0..3}(
//       sigmoid(dot(act[r, 0..low-1], W_up[s*D + c, 0..low-1])) *
//       H[r, s, c] * rinv[r, s] * hc_norm_w[s*D + c])
//
// Reads cached rinv from d->h_out (if non-NULL) or static .bss g_hc_rinv written
// by the preceding q4_hc_mxfp8_down_act -> eliminates 81 redundant H RMSNorm passes!
//   - M=1..256: FP16 Tensor Core mma_f16_m16n8k16 (4 warps = 4 streams, 0-ULP [ROW0-INV]!)
//   - M>256   : Wide 64x64 FP16 Tensor Core prefill (zero E4M3 activation quant!)
// ============================================================================

template <int MAX_M>
__global__ void __launch_bounds__(128, MAX_M == 1 ? 6 : (MAX_M <= 8 ? 4 : 2))
k_hc_mxfp8_up_gated_tc(const __nv_bfloat16* __restrict__ act_in,
                       const __nv_bfloat16* __restrict__ h_in,
                       const void* __restrict__ hc_norm_w,
                       const float* __restrict__ rinv_in,
                       const uint8_t* __restrict__ w_fp8,
                       const uint8_t* __restrict__ w_sc,
                       __nv_bfloat16* __restrict__ x_out,
                       int m, int d_stream, int low, int norm_dtype, uint32_t flags) {
    // Grid: (D/8, ceil(M/MAX_M)), Block: 128t (4 warps: warp s = HC stream 0..3, 8 cols/CTA!)
    // Exact same ki=0..3 MMA order across MAX_M=1,8,16 -> 0-ULP [ROW0-INV]!
    pdl_launch();
    __shared__ __align__(16) half act_s[MAX_M][256];
    __shared__ float s_mix[4][MAX_M][8];

    const int n_blk  = static_cast<int>(blockIdx.x);
    const int m_blk  = (MAX_M == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0_blk = m_blk * MAX_M;
    const int rn_blk = (MAX_M == 1) ? 1 : imin(MAX_M, m - r0_blk);
    const int c_base = n_blk * 8;
    if (rn_blk <= 0 || c_base >= d_stream) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int s    = tid >> 5;   // 0..3 -> stream id
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7 -> col within 8-col tile
    const int t    = lane & 3;   // 0..3 -> 16B chunk in 64B K-block

    const int w_row = s * d_stream + c_base + g;
    const int kg    = low >> 6;  // 4 for low=256
    const int n64   = w_row >> 6;
    const int n_loc = w_row & 63;

    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64 = [&](int kb, uint4& wu, uint16_t& sc2) {
        if (c_base + g < d_stream) {
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    // Weight-first PDL: prefetch ALL 4 64-K blocks of W_up for all 4 streams BEFORE pdl_wait()!
    uint4 w_p[4];
    uint16_t sc_p[4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) load_w64(ki, w_p[ki], sc_p[ki]);

    pdl_wait();

    // Load act[r0_blk..r0_blk+rn_blk-1][0..255] into FP16 SMEM (non-hoistable coherent loads after pdl_wait!)
    if constexpr (MAX_M == 1) {
        // 128 threads x 2 BF16 = 256 elements (coalesced 4B load per thread, 128B/warp!)
        const uint32_t raw0 = ld_u32_pdl(act_in + tid * 2);
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0));
        const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
        *reinterpret_cast<uint32_t*>(&act_s[0][tid * 2]) = *reinterpret_cast<const uint32_t*>(&hp);
    } else {
        for (int r = s; r < rn_blk; r += 4) {
            const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(r0_blk + r) * low + lane * 8);
            const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
            uint32_t out_w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                out_w[j] = *reinterpret_cast<const uint32_t*>(&hp);
            }
            *reinterpret_cast<uint4*>(&act_s[r][lane * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    }
    __syncthreads();

    auto ld_nw2 = [&](int col0) -> float2 {
        const size_t idx = static_cast<size_t>(s) * d_stream + col0;
        if (norm_dtype == Q4_DTYPE_F32) {
            return __ldg(reinterpret_cast<const float2*>(static_cast<const float*>(hc_norm_w) + idx));
        }
        const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + idx));
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    };

    const float* rinv_src = rinv_in ? rinv_in : g_hc_rinv;
    const int c0 = c_base + 2 * t;

    if constexpr (MAX_M == 1) {
        float acc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            uint32_t slot[4];
            hc_repack_fp8_to_slots(w_p[ki], t, slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t + 1) * 4);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&act_s[0][ks_off]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&act_s[0][ks_off + 8]);
                    const uint32_t packed = slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                    mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                acc[0] = __fmaf_rn(blk2[0], wsc0, acc[0]);
                acc[1] = __fmaf_rn(blk2[1], wsc1, acc[1]);
            }
        }
        if (g == 0 && c0 + 1 < d_stream) {
            const float ri = ld_f32_pdl(rinv_src + s);
            const float2 nw = ld_nw2(c0);
            const uint32_t hu = ld_u32_pdl(h_in + static_cast<size_t>(s) * d_stream + c0);
            const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
            s_mix[s][0][2 * t + 0] = sigmoid_f32(acc[0]) * (hf.x * ri * nw.x);
            s_mix[s][0][2 * t + 1] = sigmoid_f32(acc[1]) * (hf.y * ri * nw.y);
        }
        __syncthreads();
        if (s == 0 && g == 0 && c0 + 1 < d_stream) {
            const float v0 = 0.25f * ((s_mix[0][0][2 * t + 0] + s_mix[1][0][2 * t + 0]) +
                                      (s_mix[2][0][2 * t + 0] + s_mix[3][0][2 * t + 0]));
            const float v1 = 0.25f * ((s_mix[0][0][2 * t + 1] + s_mix[1][0][2 * t + 1]) +
                                      (s_mix[2][0][2 * t + 1] + s_mix[3][0][2 * t + 1]));
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(x_out + c0) = *reinterpret_cast<const uint32_t*>(&p);
        }
    } else {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int rr0 = (g < rn_blk) ? g : 0;
        const int rr1 = (g + 8 < rn_blk) ? (g + 8) : 0;
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            uint32_t slot[4];
            hc_repack_fp8_to_slots(w_p[ki], t, slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_p[ki]), (2 * t + 1) * 4);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                    uint32_t af[4];
                    af[0] = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off]);
                    af[1] = *reinterpret_cast<const uint32_t*>(&act_s[rr1][ks_off]);
                    af[2] = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off + 8]);
                    af[3] = *reinterpret_cast<const uint32_t*>(&act_s[rr1][ks_off + 8]);
                    const uint32_t packed = slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                    mma_f16_m16n8k16(blk, af, b);
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                acc[0] = __fmaf_rn(blk[0], wsc0, acc[0]);
                acc[1] = __fmaf_rn(blk[1], wsc1, acc[1]);
                acc[2] = __fmaf_rn(blk[2], wsc0, acc[2]);
                acc[3] = __fmaf_rn(blk[3], wsc1, acc[3]);
            }
        }
        if (c0 + 1 < d_stream) {
            const float2 nw = ld_nw2(c0);
            if (g < rn_blk) {
                const int row = r0_blk + g;
                const float ri = ld_f32_pdl(rinv_src + static_cast<size_t>(row) * 4 + s);
                const uint32_t hu = ld_u32_pdl(h_in + (static_cast<size_t>(row) * 4 + s) * d_stream + c0);
                const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                s_mix[s][g][2 * t + 0] = sigmoid_f32(acc[0]) * (hf.x * ri * nw.x);
                s_mix[s][g][2 * t + 1] = sigmoid_f32(acc[1]) * (hf.y * ri * nw.y);
            }
            if (g + 8 < rn_blk) {
                const int row = r0_blk + g + 8;
                const float ri = ld_f32_pdl(rinv_src + static_cast<size_t>(row) * 4 + s);
                const uint32_t hu = ld_u32_pdl(h_in + (static_cast<size_t>(row) * 4 + s) * d_stream + c0);
                const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                s_mix[s][g + 8][2 * t + 0] = sigmoid_f32(acc[2]) * (hf.x * ri * nw.x);
                s_mix[s][g + 8][2 * t + 1] = sigmoid_f32(acc[3]) * (hf.y * ri * nw.y);
            }
        }
        __syncthreads();
        if (c0 + 1 < d_stream) {
            for (int r = s; r < rn_blk; r += 4) {
                if (g == 0) {
                    const float v0 = 0.25f * ((s_mix[0][r][2 * t + 0] + s_mix[1][r][2 * t + 0]) +
                                              (s_mix[2][r][2 * t + 0] + s_mix[3][r][2 * t + 0]));
                    const float v1 = 0.25f * ((s_mix[0][r][2 * t + 1] + s_mix[1][r][2 * t + 1]) +
                                              (s_mix[2][r][2 * t + 1] + s_mix[3][r][2 * t + 1]));
                    const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(r0_blk + r) * d_stream + c0) =
                        *reinterpret_cast<const uint32_t*>(&p);
                }
            }
        }
    }
}

// Single-pass weight-reuse GatedResidual HC Up+Mix for M=2..64:
//   - 16 cols/CTA (128 CTAs vs 256-1024 CTAs!), 2 N8-tiles per stream warp, 1.0x W_up read across ALL M rows!
//   - Zero-SMEM FP8 register repack + aliased s_mix -> 32 KiB SMEM at M=64 (3 CTAs/SM!) & 0-ULP [ROW0-INV]!
template <int M_CAP>
__global__ void __launch_bounds__(128, (M_CAP <= 32) ? 4 : 3)
k_hc_mxfp8_up_gated_small_m(const __nv_bfloat16* __restrict__ act_in,
                            const __nv_bfloat16* __restrict__ h_in,
                            const void* __restrict__ hc_norm_w,
                            const float* __restrict__ rinv_in,
                            const uint8_t* __restrict__ w_fp8,
                            const uint8_t* __restrict__ w_sc,
                            __nv_bfloat16* __restrict__ x_out,
                            int m, int d_stream, int low, int norm_dtype, uint32_t flags) {
    pdl_launch();
    constexpr int N_M16 = (M_CAP <= 16) ? 1 : (M_CAP / 16);
    constexpr bool ALIAS_SMEM = (M_CAP > 32);
    __shared__ __align__(16) half act_s_buf[ALIAS_SMEM ? 1 : M_CAP][256];
    __shared__ float s_mix_buf[ALIAS_SMEM ? 1 : 4][8][16];
    __shared__ union {
        __align__(16) half act_s[ALIAS_SMEM ? M_CAP : 1][256];
        float s_mix[ALIAS_SMEM ? 4 : 1][8][16];
    } sm_alias;
    auto* act_s = ALIAS_SMEM ? sm_alias.act_s : act_s_buf;
    auto* s_mix = ALIAS_SMEM ? sm_alias.s_mix : s_mix_buf;

    const int n_blk  = static_cast<int>(blockIdx.x);  // 0..D/16-1
    const int m_blk  = static_cast<int>(blockIdx.y);
    const int m0     = m_blk * M_CAP;
    const int m_loc  = imin(M_CAP, m - m0);
    const int c_base = n_blk * 16;
    if (m_loc <= 0 || c_base >= d_stream) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int s    = tid >> 5;   // 0..3 -> stream id
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int kg = low >> 6;     // 4
    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    auto load_w64_n = [&](int n8, int kb, uint4& wu, uint16_t& sc2) {
        const int col = c_base + n8 * 8 + g;
        if (col < d_stream) {
            const int w_row = s * d_stream + col;
            const int n64   = w_row >> 6;
            const int n_loc = w_row & 63;
            const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + t * 16;
            wu = use_evict ? ld_v4_evict(wp, pol) : __ldg(reinterpret_cast<const uint4*>(wp));
            if (t == 0) {
                sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_sc + (static_cast<size_t>(n64) * kg + kb) * 128 + n_loc * 2));
            }
        } else {
            wu = make_uint4(0u, 0u, 0u, 0u);
            sc2 = 0x7F7Fu;
        }
    };

    // Weight-first PDL: for M_CAP<=16 prefetch ALL 4 ki blocks BEFORE pdl_wait();
    // for M_CAP==32 prefetch ki=0 (both n8); for M_CAP>32 prefetch only (n8=0, ki=0) for 0 B spills @ 3 CTAs/SM!
    uint4 w_all[M_CAP <= 16 ? 4 : 1][M_CAP > 32 ? 1 : 2];
    uint16_t sc_all[M_CAP <= 16 ? 4 : 1][M_CAP > 32 ? 1 : 2];
    if constexpr (M_CAP <= 16) {
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            sc_all[ki][0] = 0x7F7Fu; sc_all[ki][1] = 0x7F7Fu;
            load_w64_n(0, ki, w_all[ki][0], sc_all[ki][0]);
            load_w64_n(1, ki, w_all[ki][1], sc_all[ki][1]);
        }
    } else if constexpr (M_CAP <= 32) {
        sc_all[0][0] = 0x7F7Fu; sc_all[0][1] = 0x7F7Fu;
        load_w64_n(0, 0, w_all[0][0], sc_all[0][0]);
        load_w64_n(1, 0, w_all[0][1], sc_all[0][1]);
    } else {
        sc_all[0][0] = 0x7F7Fu;
        load_w64_n(0, 0, w_all[0][0], sc_all[0][0]);
    }

    pdl_wait();

    for (int r = s; r < m_loc; r += 4) {
        const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(m0 + r) * low + lane * 8);
        const uint32_t raw[4] = {au.x, au.y, au.z, au.w};
        uint32_t out_w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
            const half2 hp  = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
            out_w[j] = *reinterpret_cast<const uint32_t*>(&hp);
        }
        *reinterpret_cast<uint4*>(&act_s[r][lane * 8]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
    __syncthreads();

    auto ld_nw2 = [&](int col0) -> float2 {
        const size_t idx = static_cast<size_t>(s) * d_stream + col0;
        if (norm_dtype == Q4_DTYPE_F32) {
            return __ldg(reinterpret_cast<const float2*>(static_cast<const float*>(hc_norm_w) + idx));
        }
        const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + idx));
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    };

    const float* rinv_src = rinv_in ? rinv_in : g_hc_rinv;

    if constexpr (M_CAP == 8) {
        float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        const int rr0 = (g < m_loc) ? g : 0;
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
#pragma unroll
            for (int n8 = 0; n8 < 2; ++n8) {
                uint32_t slot[4];
                hc_repack_fp8_to_slots(w_all[ki][n8], t, slot);
                const uint16_t sc_use = sc_all[ki][n8];
                const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_use), (2 * t) * 4);
                const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_use), (2 * t + 1) * 4);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    float blk2[2] = {0.0f, 0.0f};
#pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&act_s[rr0][ks_off + 8]);
                        const uint32_t packed = slot[sub * 2 + k16];
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed & 0xFFFFu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed >> 16), __NV_E4M3);
                        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                        mma_f16_m16n8k16_m8(blk2, a0, a2, b);
                    }
                    const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                    const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
                    acc[n8][0] = __fmaf_rn(blk2[0], wsc0, acc[n8][0]);
                    acc[n8][1] = __fmaf_rn(blk2[1], wsc1, acc[n8][1]);
                }
            }
        }
        if (g < m_loc) {
            const int row = m0 + g;
            const float ri = ld_f32_pdl(rinv_src + static_cast<size_t>(row) * 4 + s);
#pragma unroll
            for (int n8 = 0; n8 < 2; ++n8) {
                const int c0 = c_base + n8 * 8 + 2 * t;
                if (c0 + 1 < d_stream) {
                    const float2 nw = ld_nw2(c0);
                    const uint32_t hu = ld_u32_pdl(h_in + (static_cast<size_t>(row) * 4 + s) * d_stream + c0);
                    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                    s_mix[s][g][n8 * 8 + 2 * t + 0] = sigmoid_f32(acc[n8][0]) * (hf.x * ri * nw.x);
                    s_mix[s][g][n8 * 8 + 2 * t + 1] = sigmoid_f32(acc[n8][1]) * (hf.y * ri * nw.y);
                }
            }
        }
        __syncthreads();
        const int c_pair = lane & 7;  // 0..7 -> 16 cols
        const int r_loc  = s * 2 + (lane >> 3);
        if (lane < 16 && r_loc < m_loc) {
            const int c0 = c_base + c_pair * 2;
            if (c0 + 1 < d_stream) {
                const float v0 = 0.25f * ((s_mix[0][r_loc][c_pair * 2 + 0] + s_mix[1][r_loc][c_pair * 2 + 0]) +
                                          (s_mix[2][r_loc][c_pair * 2 + 0] + s_mix[3][r_loc][c_pair * 2 + 0]));
                const float v1 = 0.25f * ((s_mix[0][r_loc][c_pair * 2 + 1] + s_mix[1][r_loc][c_pair * 2 + 1]) +
                                          (s_mix[2][r_loc][c_pair * 2 + 1] + s_mix[3][r_loc][c_pair * 2 + 1]));
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(m0 + r_loc) * d_stream + c0) =
                    *reinterpret_cast<const uint32_t*>(&p);
            }
        }
    } else {
        float acc[N_M16][2][4];
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
            for (int n8 = 0; n8 < 2; ++n8)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mi][n8][c] = 0.0f;

        auto run_ki_n8 = [&](int ki, int n8, uint4 w_use, uint16_t sc_use) {
            uint32_t slot[4];
            hc_repack_fp8_to_slots(w_use, t, slot);
            const uint32_t sc_c0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_use), (2 * t) * 4);
            const uint32_t sc_c1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_use), (2 * t + 1) * 4);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float blk[N_M16][4];
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
                    for (int c = 0; c < 4; ++c) blk[mi][c] = 0.0f;

#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const uint32_t packed = slot[sub * 2 + k16];
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed >> 16), __NV_E4M3);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };

                    const int ks_off = ki * 64 + sub * 32 + k16 * 16 + 2 * t;
#pragma unroll
                    for (int mi = 0; mi < N_M16; ++mi) {
                        const int r0 = (mi * 16 + g < m_loc) ? (mi * 16 + g) : 0;
                        const int r1 = (mi * 16 + g + 8 < m_loc) ? (mi * 16 + g + 8) : 0;
                        uint32_t af[4];
                        af[0] = *reinterpret_cast<const uint32_t*>(&act_s[r0][ks_off]);
                        af[1] = *reinterpret_cast<const uint32_t*>(&act_s[r1][ks_off]);
                        af[2] = *reinterpret_cast<const uint32_t*>(&act_s[r0][ks_off + 8]);
                        af[3] = *reinterpret_cast<const uint32_t*>(&act_s[r1][ks_off + 8]);
                        mma_f16_m16n8k16(blk[mi], af, b);
                    }
                }
                const float wsc0 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c0 & 0xFFu) : (sc_c0 >> 8)));
                const float wsc1 = ue8m0_to_f32(static_cast<uint8_t>((sub == 0) ? (sc_c1 & 0xFFu) : (sc_c1 >> 8)));
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi) {
                    acc[mi][n8][0] = __fmaf_rn(blk[mi][0], wsc0, acc[mi][n8][0]);
                    acc[mi][n8][1] = __fmaf_rn(blk[mi][1], wsc1, acc[mi][n8][1]);
                    acc[mi][n8][2] = __fmaf_rn(blk[mi][2], wsc0, acc[mi][n8][2]);
                    acc[mi][n8][3] = __fmaf_rn(blk[mi][3], wsc1, acc[mi][n8][3]);
                }
            }
        };

        if constexpr (M_CAP <= 16) {
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                run_ki_n8(ki, 0, w_all[ki][0], sc_all[ki][0]);
                run_ki_n8(ki, 1, w_all[ki][1], sc_all[ki][1]);
            }
        } else {
            uint4 w_cur0 = w_all[0][0];
            uint16_t sc_cur0 = sc_all[0][0];
            uint4 w_cur1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc_cur1 = 0x7F7Fu;
            if constexpr (M_CAP <= 32) {
                w_cur1 = w_all[0][1];
                sc_cur1 = sc_all[0][1];
            }
#pragma unroll 1
            for (int ki = 0; ki < 4; ++ki) {
                uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u), w_nxt1 = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sc_nxt0 = 0x7F7Fu, sc_nxt1 = 0x7F7Fu;
                if constexpr (M_CAP <= 32) {
                    if (ki + 1 < 4) {
                        load_w64_n(0, ki + 1, w_nxt0, sc_nxt0);
                        load_w64_n(1, ki + 1, w_nxt1, sc_nxt1);
                    }
                    run_ki_n8(ki, 0, w_cur0, sc_cur0);
                    run_ki_n8(ki, 1, w_cur1, sc_cur1);
                    w_cur0 = w_nxt0; sc_cur0 = sc_nxt0;
                    w_cur1 = w_nxt1; sc_cur1 = sc_nxt1;
                } else {
                    const uint4 w0 = w_cur0; const uint16_t s0 = sc_cur0;
                    load_w64_n(1, ki, w_cur0, sc_cur0);
                    run_ki_n8(ki, 0, w0, s0);
                    const uint4 w1 = w_cur0; const uint16_t s1 = sc_cur0;
                    if (ki + 1 < 4) load_w64_n(0, ki + 1, w_cur0, sc_cur0);
                    run_ki_n8(ki, 1, w1, s1);
                }
            }
        }
        if constexpr (ALIAS_SMEM) __syncthreads();

        const float2 nw0 = (c_base + 2 * t + 1 < d_stream)     ? ld_nw2(c_base + 2 * t)     : make_float2(0.0f, 0.0f);
        const float2 nw1 = (c_base + 8 + 2 * t + 1 < d_stream) ? ld_nw2(c_base + 8 + 2 * t) : make_float2(0.0f, 0.0f);
        const int c_pair = lane & 7;

#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi) {
            for (int hf = 0; hf < 2; ++hf) {
                const int r_base = mi * 16 + hf * 8;
                if (r_base >= m_loc) break;
                const int rr = r_base + g;
                if (rr < m_loc) {
                    const int row = m0 + rr;
                    const float ri = ld_f32_pdl(rinv_src + static_cast<size_t>(row) * 4 + s);
                    if (c_base + 2 * t + 1 < d_stream) {
                        const uint32_t hu = ld_u32_pdl(h_in + (static_cast<size_t>(row) * 4 + s) * d_stream + c_base + 2 * t);
                        const float2 hf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                        const float a0 = hf ? acc[mi][0][2] : acc[mi][0][0];
                        const float a1 = hf ? acc[mi][0][3] : acc[mi][0][1];
                        s_mix[s][g][2 * t + 0] = sigmoid_f32(a0) * (hf2.x * ri * nw0.x);
                        s_mix[s][g][2 * t + 1] = sigmoid_f32(a1) * (hf2.y * ri * nw0.y);
                    }
                    if (c_base + 8 + 2 * t + 1 < d_stream) {
                        const uint32_t hu = ld_u32_pdl(h_in + (static_cast<size_t>(row) * 4 + s) * d_stream + c_base + 8 + 2 * t);
                        const float2 hf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu));
                        const float a0 = hf ? acc[mi][1][2] : acc[mi][1][0];
                        const float a1 = hf ? acc[mi][1][3] : acc[mi][1][1];
                        s_mix[s][g][8 + 2 * t + 0] = sigmoid_f32(a0) * (hf2.x * ri * nw1.x);
                        s_mix[s][g][8 + 2 * t + 1] = sigmoid_f32(a1) * (hf2.y * ri * nw1.y);
                    }
                }
                __syncthreads();
                const int r_loc = s * 2 + (lane >> 3);
                if (lane < 16 && r_base + r_loc < m_loc) {
                    const int c0 = c_base + c_pair * 2;
                    if (c0 + 1 < d_stream) {
                        const float v0 = 0.25f * ((s_mix[0][r_loc][c_pair * 2 + 0] + s_mix[1][r_loc][c_pair * 2 + 0]) +
                                                  (s_mix[2][r_loc][c_pair * 2 + 0] + s_mix[3][r_loc][c_pair * 2 + 0]));
                        const float v1 = 0.25f * ((s_mix[0][r_loc][c_pair * 2 + 1] + s_mix[1][r_loc][c_pair * 2 + 1]) +
                                                  (s_mix[2][r_loc][c_pair * 2 + 1] + s_mix[3][r_loc][c_pair * 2 + 1]));
                        const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(x_out + static_cast<size_t>(m0 + r_base + r_loc) * d_stream + c0) =
                            *reinterpret_cast<const uint32_t*>(&p);
                    }
                }
                if (r_base + 8 < m_loc) __syncthreads();
            }
        }
    }
}

// ============================================================================
// 3E. High-Throughput Exact FP16 Tensor Core HC Prefill (M > 256, up to 16K+)
//
// Phase 11 roof-first upgrades (cos >= 0.999999, 0 B spills, SASS-clean PDL):
//   - Down+Act (<BM=32/64, HAS_EXTRA>):
//       * 1-PASS h_in streaming (factors rinv[r,s] outside stream sum -> 1.0x
//         134 MB h_in DRAM read instead of 2.0x, L2::evict_first keeps 2.16 MB
//         W_down 100% L2-resident!).
//       * 2-stage cp.async pipelined W_down across all 128 K-blocks.
//       * Pre-scaled FP8->FP16 weight unpack (__hmul2 with half2(ue8m0)) ->
//         eliminates blk[4] regs and per-k32 FMA, enabling BM=32/64 x BN=256/320!
//   - Up+Mix & GatedResidual (BM=64, BN=128, 256t, 48.5 KiB -> 2 CTAs/SM):
//       * Unified 2-stage cp.async across all (s, kb) weight tiles.
//       * Pre-scaled FP8->FP16 unpack feeding 2 m16 x 4 n8 MMAs per k16.
//       * L2-swizzled grid (GROUP_M=4) + L2::evict_first on streaming h_in.
// ============================================================================

__device__ __forceinline__ uint4 hc_ld_v4_evict_pdl(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return ld_v4_pdl(p);
#endif
}

__device__ __forceinline__ uint32_t hc_ld_u32_evict_pdl(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return ld_u32_pdl(p);
#endif
}

template <bool HAS_EXTRA>
__global__ void __launch_bounds__(512, 1)
k_hc_mxfp8_down_act_prefill_fp16(const __nv_bfloat16* __restrict__ h_in,
                                 const void* __restrict__ hc_norm_w,
                                 const uint8_t* __restrict__ w_fp8,
                                 const uint8_t* __restrict__ w_sc,
                                 __nv_bfloat16* __restrict__ act_out,
                                 __nv_bfloat16* __restrict__ inj_out,
                                 float* __restrict__ rinv_out,
                                 int m, int n_down, int k, int low,
                                 int norm_dtype, float eps, uint32_t flags) {
    pdl_launch();
    constexpr int BM       = 64;
    constexpr int NTHREADS = 512;
    constexpr int W_ROWS   = HAS_EXTRA ? 272 : 256;

    // Dynamic SMEM (42,496 B / 52,800 B <= 99 KiB -> native sm_121a MXFP8 TC, 0 B spills!):
    //   a_s[2][64][64] u8          ( 8,192 B, swz4_u16, inline 2-shuffle E4M3 quantized!)
    //   as_s[2][64][2] u8          (   256 B, UE8M0 scales)
    //   w_s[2][W_ROWS][64] u8      (32,768 / 34,816 B, swz4_u16, 2-stage cp.async!)
    //   ws_s[2][W_ROWS][2] u8      ( 1,024 /  1,088 B)
    //   rinv_s[64] f32             (   256 B)
    //   if HAS_EXTRA: s_ex_s[64][16] + tot_ex_s[64][16] f32 (8,192 B -> 0 extra regs, 0 B spills!)
    // Dynamic SMEM:
    //   HAS_EXTRA=true  (Std HC, native MXFP8-TC): a_s[2][64][64] u8 (8,192 B) + as_s (256 B) +
    //                                              w_s[2][272][64] (34,816 B) + ws_s (1,088 B) +
    //                                              rinv_s (256 B) + s_ex/tot_ex (8,192 B) = 52,800 B
    //   HAS_EXTRA=false (GatedRes, exact FP16-TC): a_s[2][64][64] half (16,384 B) +
    //                                              w_s[2][256][64] (32,768 B) + ws_s (1,024 B) +
    //                                              rinv_s (256 B) = 50,432 B
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* a_s_u8   = smem_raw;
    half*    a_s_f16  = reinterpret_cast<half*>(smem_raw);
    uint8_t* as_s     = a_s_u8 + 2 * BM * 64;
    uint8_t* w_s      = HAS_EXTRA ? (as_s + 2 * BM * 2) : (smem_raw + 2 * BM * 64 * sizeof(half));
    uint8_t* ws_s     = w_s + 2 * W_ROWS * 64;
    float*   rinv_s   = reinterpret_cast<float*>(ws_s + 2 * W_ROWS * 2);
    float*   s_ex_s   = rinv_s + BM;
    float*   tot_ex_s = s_ex_s + BM * 16;

    const int m_blk  = static_cast<int>(blockIdx.x);
    const int n_grp  = static_cast<int>(blockIdx.y);
    const int m0     = m_blk * BM;
    const int m_loc  = imin(BM, m - m0);
    const int n_base = n_grp * W_ROWS;
    const int n_rem  = imin(W_ROWS, n_down - n_base);
    if (m_loc <= 0 || n_rem <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;           // 0..15 -> 2 (M:32) x 8 (N:32)
    const int lane = tid & 31;
    const int wm   = warp >> 3;          // 0..1 -> 32 rows (2 m16)
    const int wn   = warp & 7;           // 0..7 -> 32 cols (4 n8) -> 256 cols
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int d_stream = k >> 2;         // 2048
    const int kg_total = k >> 6;         // 128
    const int kb_cnt   = d_stream >> 6;  // 32
    const int n64_base = n_base >> 6;
    const int ex_n8    = HAS_EXTRA ? ((n_rem > 256) ? ((n_rem - 256 + 7) >> 3) : 0) : 0;
    const bool has_ex  = HAS_EXTRA && (wn < ex_n8);

    const uint64_t pol = l2_evict_first_pol();
    // Unconditional L2 evict-first on single-use h_in (n_down <= W_ROWS) keeps 2.2 MiB w_fp8 pinned in L2!
    const bool evict_h = (n_down <= W_ROWS) || ((flags & Q4_FLAG_EVICT_FIRST) != 0);

    // Each thread permanently owns ONE row (rr_ld = tid >> 3, 0..63) and ONE 8-elem chunk (c8_ld = tid & 7)
    // across all 32 kbi steps of a stream -> 1-reg exact sum-of-squares + 2-shuffle E4M3 quant per 32 elems!
    const int rr_ld     = tid >> 3;          // 0..63
    const int c8_ld     = tid & 7;           // 0..7
    const int a_swz_u8  = swz4_u16(rr_ld, c8_ld >> 1) * 16 + (c8_ld & 1) * 8;
    const int a_swz_f16 = (c8_ld ^ (rr_ld & 7)) * 8;

    auto prefetch_w = [&](int kb, int st) {
        uint8_t* w_dst  = w_s  + st * (W_ROWS * 64);
        uint8_t* ws_dst = ws_s + st * (W_ROWS * 2);
        const int w_chunks = n_rem * 4;
#pragma unroll
        for (int i = tid; i < W_ROWS * 4; i += NTHREADS) {
            if (i < w_chunks) {
                const int r     = i >> 2;
                const int c4    = i & 3;
                const int blk   = r >> 6;
                const int r_loc = r & 63;
                const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64_base + blk) * kg_total + kb) * 4096;
                cp16(w_dst + r * 64 + swz4_u16(r_loc, c4) * 16, wp + (r_loc * 4 + c4) * 16);
            }
        }
        const int s_chunks = (n_rem + 7) >> 3;
        if (tid < s_chunks) {
            const int s_blk = tid >> 3;
            const int s_loc = tid & 7;
            const uint8_t* sp = w_sc + (static_cast<size_t>(n64_base + s_blk) * kg_total + kb) * 128;
            cp16(ws_dst + (s_blk * 64 + s_loc * 8) * 2, sp + s_loc * 16);
        }
    };

    auto ld_h_async = [&](int kb) -> uint4 {
        if (rr_ld < m_loc) {
            const __nv_bfloat16* hp = h_in + static_cast<size_t>(m0 + rr_ld) * k + kb * 64 + c8_ld * 8;
            return evict_h ? hc_ld_v4_evict_pdl(hp, pol) : ld_v4_pdl(hp);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_a_from_hu = [&](int kb, int st, const uint4& hu, float& my_ss) {
        if constexpr (HAS_EXTRA) {
            uint8_t* a_dst  = a_s_u8 + st * (BM * 64) + rr_ld * 64 + a_swz_u8;
            uint8_t* as_dst = as_s   + st * (BM * 2);
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float amax = 0.0f;
            if (rr_ld < m_loc) {
                const int k_off = kb * 64 + c8_ld * 8;
                const uint32_t hr[4] = {hu.x, hu.y, hu.z, hu.w};
                float nw[8];
                if (norm_dtype == Q4_DTYPE_F32) {
                    const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off));
                    const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off + 4));
                    nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                    nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
                } else {
                    const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_off));
                    const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
                        nw[2 * j] = nf.x; nw[2 * j + 1] = nf.y;
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[j]));
                    my_ss = __fmaf_rn(hf.x, hf.x, __fmaf_rn(hf.y, hf.y, my_ss));
                    const float a0 = hf.x * nw[2 * j];
                    const float a1 = hf.y * nw[2 * j + 1];
                    v[2 * j]     = a0;
                    v[2 * j + 1] = a1;
                    amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
                }
            }
            // All 32 lanes participate (4 consecutive lanes = 32 elements -> 2 XOR shuffles, deadlock-free!)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (rr_ld < m_loc) {
                float inv = 0.0f;
                const uint8_t sc = ue8m0_from_amax(amax, inv);
                *reinterpret_cast<uint2*>(a_dst) = pack8_e4m3(v, inv);
                if ((c8_ld & 3) == 0) as_dst[rr_ld * 2 + (c8_ld >> 2)] = sc;
            } else {
                *reinterpret_cast<uint2*>(a_dst) = make_uint2(0u, 0u);
                if ((c8_ld & 3) == 0) as_dst[rr_ld * 2 + (c8_ld >> 2)] = 127u;
            }
        } else {
            half* a_dst = a_s_f16 + st * (BM * 64) + rr_ld * 64 + a_swz_f16;
            if (rr_ld < m_loc) {
                const int k_off = kb * 64 + c8_ld * 8;
                const uint32_t hr[4] = {hu.x, hu.y, hu.z, hu.w};
                float nw[8];
                if (norm_dtype == Q4_DTYPE_F32) {
                    const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off));
                    const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off + 4));
                    nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                    nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
                } else {
                    const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_off));
                    const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
                        nw[2 * j] = nf.x; nw[2 * j + 1] = nf.y;
                    }
                }
                uint32_t ow[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[j]));
                    my_ss = __fmaf_rn(hf.x, hf.x, __fmaf_rn(hf.y, hf.y, my_ss));
                    const half2 hp2 = __floats2half2_rn(
                        fminf(fmaxf(hf.x * nw[2 * j], -65504.0f), 65504.0f),
                        fminf(fmaxf(hf.y * nw[2 * j + 1], -65504.0f), 65504.0f));
                    ow[j] = *reinterpret_cast<const uint32_t*>(&hp2);
                }
                *reinterpret_cast<uint4*>(a_dst) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            } else {
                *reinterpret_cast<uint4*>(a_dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Weight-first PDL: prefetch kb=0 static weights BEFORE pdl_wait() (h_in loads strictly AFTER!)
    prefetch_w(0, 0);
    cp_commit();

    float tot_acc[2][4][4];
    float s_acc[2][4][4];
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tot_acc[m16][j][c] = 0.0f;
                s_acc[m16][j][c]   = 0.0f;
            }
    if constexpr (HAS_EXTRA) {
        for (int i = tid; i < BM * 16; i += NTHREADS) {
            s_ex_s[i]   = 0.0f;
            tot_ex_s[i] = 0.0f;
        }
    }

    const int ld_r  = lane & 15;
    const int ld_c8 = lane >> 4;

    pdl_wait();

    float my_ss = 0.0f;
    uint4 hu_cur = ld_h_async(0);
    store_a_from_hu(0, 0, hu_cur, my_ss);
    cp_wait<0>();
    __syncthreads();

    for (int s = 0; s < 4; ++s) {
        const int kb_start = s * kb_cnt;

        for (int kbi = 0; kbi < kb_cnt; ++kbi) {
            const int kb  = kb_start + kbi;
            const int cur = kb & 1;
            const int nxt = cur ^ 1;

            // Overlap BOTH w_s[nxt] cp.async AND h_in[kb+1] DRAM load with 32 FP16 MMAs!
            uint4 hu_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kb + 1 < kg_total) {
                prefetch_w(kb + 1, nxt);
                cp_commit();
                hu_nxt = ld_h_async(kb + 1);
            }

            const uint8_t* w_cur  = w_s  + cur * (W_ROWS * 64);
            const uint8_t* ws_cur = ws_s + cur * (W_ROWS * 2);

            if constexpr (HAS_EXTRA) {
                const uint8_t* a_cur  = a_s_u8 + cur * (BM * 64);
                const uint8_t* as_cur = as_s   + cur * (BM * 2);
                const uint16_t sfa16_0 = *reinterpret_cast<const uint16_t*>(as_cur + (wm * 32 + 0  + g + (t & 1) * 8) * 2);
                const uint16_t sfa16_1 = *reinterpret_cast<const uint16_t*>(as_cur + (wm * 32 + 16 + g + (t & 1) * 8) * 2);
                uint16_t sfb16[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sfb16[j] = *reinterpret_cast<const uint16_t*>(ws_cur + (wn * 32 + j * 8 + g) * 2);
                }

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ra0 = wm * 32 + 0  + ld_r;
                    const int ra1 = wm * 32 + 16 + ld_r;
                    uint32_t af0[4], af1[4];
                    ldmatrix4(af0, a_cur + ra0 * 64 + swz4_u16(ra0, sub * 2 + ld_c8) * 16);
                    ldmatrix4(af1, a_cur + ra1 * 64 + swz4_u16(ra1, sub * 2 + ld_c8) * 16);
                    const uint32_t sfa0 = (sub == 0) ? (sfa16_0 & 0xFFu) : (sfa16_0 >> 8);
                    const uint32_t sfa1 = (sub == 0) ? (sfa16_1 & 0xFFu) : (sfa16_1 >> 8);

#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int rb     = wn * 32 + p * 16 + ld_r;
                        const int rb_loc = rb & 63;
                        uint32_t bf[4];
                        ldmatrix4(bf, w_cur + rb * 64 + swz4_u16(rb_loc, sub * 2 + ld_c8) * 16);
                        const uint32_t sfb0 = (sub == 0) ? (sfb16[p * 2 + 0] & 0xFFu) : (sfb16[p * 2 + 0] >> 8);
                        const uint32_t sfb1 = (sub == 0) ? (sfb16[p * 2 + 1] & 0xFFu) : (sfb16[p * 2 + 1] >> 8);
                        mma_mxfp8_m16n8k32(s_acc[0][p * 2 + 0], af0, bf[0], bf[2], sfa0, sfb0);
                        mma_mxfp8_m16n8k32(s_acc[1][p * 2 + 0], af1, bf[0], bf[2], sfa1, sfb0);
                        mma_mxfp8_m16n8k32(s_acc[0][p * 2 + 1], af0, bf[1], bf[3], sfa0, sfb1);
                        mma_mxfp8_m16n8k32(s_acc[1][p * 2 + 1], af1, bf[1], bf[3], sfa1, sfb1);
                    }
                    if (has_ex) {
                        const int ex_c = wn * 8 + 2 * t;
                        const int r0_e = wm * 32 + g;
                        const int r1_e = r0_e + 16;
                        float ex0[4] = {
                            s_ex_s[(r0_e + 0) * 16 + ex_c + 0], s_ex_s[(r0_e + 0) * 16 + ex_c + 1],
                            s_ex_s[(r0_e + 8) * 16 + ex_c + 0], s_ex_s[(r0_e + 8) * 16 + ex_c + 1]
                        };
                        float ex1[4] = {
                            s_ex_s[(r1_e + 0) * 16 + ex_c + 0], s_ex_s[(r1_e + 0) * 16 + ex_c + 1],
                            s_ex_s[(r1_e + 8) * 16 + ex_c + 0], s_ex_s[(r1_e + 8) * 16 + ex_c + 1]
                        };
                        const int rb_ex = 256 + ld_r;
                        uint32_t bf_ex[4];
                        ldmatrix4(bf_ex, w_cur + rb_ex * 64 + swz4_u16(ld_r, sub * 2 + ld_c8) * 16);
                        const uint32_t sfb_ex = static_cast<uint32_t>(ws_cur[(256 + wn * 8 + g) * 2 + sub]);
                        const uint32_t b_lo = (wn == 0) ? bf_ex[0] : bf_ex[1];
                        const uint32_t b_hi = (wn == 0) ? bf_ex[2] : bf_ex[3];
                        mma_mxfp8_m16n8k32(ex0, af0, b_lo, b_hi, sfa0, sfb_ex);
                        mma_mxfp8_m16n8k32(ex1, af1, b_lo, b_hi, sfa1, sfb_ex);
                        s_ex_s[(r0_e + 0) * 16 + ex_c + 0] = ex0[0]; s_ex_s[(r0_e + 0) * 16 + ex_c + 1] = ex0[1];
                        s_ex_s[(r0_e + 8) * 16 + ex_c + 0] = ex0[2]; s_ex_s[(r0_e + 8) * 16 + ex_c + 1] = ex0[3];
                        s_ex_s[(r1_e + 0) * 16 + ex_c + 0] = ex1[0]; s_ex_s[(r1_e + 0) * 16 + ex_c + 1] = ex1[1];
                        s_ex_s[(r1_e + 8) * 16 + ex_c + 0] = ex1[2]; s_ex_s[(r1_e + 8) * 16 + ex_c + 1] = ex1[3];
                    }
                }
            } else {
                const half* a_cur = a_s_f16 + cur * (BM * 64);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c8_0 = ((sub * 4 + 0 + ld_c8) ^ (ld_r & 7)) * 8;
                    const int c8_1 = ((sub * 4 + 2 + ld_c8) ^ (ld_r & 7)) * 8;
                    uint32_t af0_0[4], af0_1[4], af1_0[4], af1_1[4];
                    ldmatrix4(af0_0, a_cur + (wm * 32 + 0  + ld_r) * 64 + c8_0);
                    ldmatrix4(af0_1, a_cur + (wm * 32 + 16 + ld_r) * 64 + c8_0);
                    ldmatrix4(af1_0, a_cur + (wm * 32 + 0  + ld_r) * 64 + c8_1);
                    ldmatrix4(af1_1, a_cur + (wm * 32 + 16 + ld_r) * 64 + c8_1);

#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int nc     = wn * 32 + j * 8 + g;
                        const int nc_loc = nc & 63;
                        const half2 h_sc = __float2half2_rn(ue8m0_to_f32(ws_cur[nc * 2 + sub]));
                        {
                            const int swz0 = swz4_u16(nc_loc, sub * 2 + 0) * 16;
                            const uint16_t e0 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz0 + 2 * t);
                            const uint16_t e1 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz0 + 8 + 2 * t);
                            const half2 h0 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3)), h_sc);
                            const half2 h1 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3)), h_sc);
                            const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                            mma_f16_m16n8k16(s_acc[0][j], af0_0, b);
                            mma_f16_m16n8k16(s_acc[1][j], af0_1, b);
                        }
                        {
                            const int swz1 = swz4_u16(nc_loc, sub * 2 + 1) * 16;
                            const uint16_t e0 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz1 + 2 * t);
                            const uint16_t e1 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz1 + 8 + 2 * t);
                            const half2 h0 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3)), h_sc);
                            const half2 h1 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3)), h_sc);
                            const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                            mma_f16_m16n8k16(s_acc[0][j], af1_0, b);
                            mma_f16_m16n8k16(s_acc[1][j], af1_1, b);
                        }
                    }
                }
            }

            if (kbi + 1 < kb_cnt) {
                store_a_from_hu(kb + 1, nxt, hu_nxt, my_ss);
                cp_wait<0>();
                __syncthreads();
            } else {
                // End of stream s: 3-shuffle row RMS reduction across 8 threads per row!
                float ss = my_ss;
                ss += __shfl_xor_sync(0xffffffffu, ss, 4);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                if (c8_ld == 0 && rr_ld < m_loc) {
                    const float ri = rsqrtf(ss / static_cast<float>(d_stream) + eps);
                    rinv_s[rr_ld] = ri;
                    if (n_grp == 0) {
                        const size_t ridx = static_cast<size_t>(m0 + rr_ld) * 4 + s;
                        if (m0 + rr_ld < Q4_HC_RINV_MAX_M) g_hc_rinv[ridx] = ri;
                        if (rinv_out) rinv_out[ridx] = ri;
                    }
                }
                my_ss = 0.0f;
                if (kb + 1 < kg_total) {
                    store_a_from_hu(kb + 1, nxt, hu_nxt, my_ss);
                    cp_wait<0>();
                }
                __syncthreads();

#pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    const int r0_l = wm * 32 + m16 * 16 + g;
                    const int r1_l = r0_l + 8;
                    const float ri0 = (r0_l < m_loc) ? rinv_s[r0_l] : 0.0f;
                    const float ri1 = (r1_l < m_loc) ? rinv_s[r1_l] : 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tot_acc[m16][j][0] = __fmaf_rn(s_acc[m16][j][0], ri0, tot_acc[m16][j][0]);
                        tot_acc[m16][j][1] = __fmaf_rn(s_acc[m16][j][1], ri0, tot_acc[m16][j][1]);
                        tot_acc[m16][j][2] = __fmaf_rn(s_acc[m16][j][2], ri1, tot_acc[m16][j][2]);
                        tot_acc[m16][j][3] = __fmaf_rn(s_acc[m16][j][3], ri1, tot_acc[m16][j][3]);
                        s_acc[m16][j][0] = 0.0f; s_acc[m16][j][1] = 0.0f;
                        s_acc[m16][j][2] = 0.0f; s_acc[m16][j][3] = 0.0f;
                    }
                    if constexpr (HAS_EXTRA) {
                        if (has_ex) {
                            const int ex_c = wn * 8 + 2 * t;
                            tot_ex_s[r0_l * 16 + ex_c + 0] = __fmaf_rn(s_ex_s[r0_l * 16 + ex_c + 0], ri0, tot_ex_s[r0_l * 16 + ex_c + 0]);
                            tot_ex_s[r0_l * 16 + ex_c + 1] = __fmaf_rn(s_ex_s[r0_l * 16 + ex_c + 1], ri0, tot_ex_s[r0_l * 16 + ex_c + 1]);
                            tot_ex_s[r1_l * 16 + ex_c + 0] = __fmaf_rn(s_ex_s[r1_l * 16 + ex_c + 0], ri1, tot_ex_s[r1_l * 16 + ex_c + 0]);
                            tot_ex_s[r1_l * 16 + ex_c + 1] = __fmaf_rn(s_ex_s[r1_l * 16 + ex_c + 1], ri1, tot_ex_s[r1_l * 16 + ex_c + 1]);
                            s_ex_s[r0_l * 16 + ex_c + 0] = 0.0f; s_ex_s[r0_l * 16 + ex_c + 1] = 0.0f;
                            s_ex_s[r1_l * 16 + ex_c + 0] = 0.0f; s_ex_s[r1_l * 16 + ex_c + 1] = 0.0f;
                        }
                    }
                }
            }
        }
    }

    auto write_pair = [&](int r_idx, int c0, float v0, float v1) {
        if (c0 + 1 < low) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(fast_silu_f32(v0), fast_silu_f32(v1));
            *reinterpret_cast<uint32_t*>(act_out + static_cast<size_t>(m0 + r_idx) * low + c0) =
                *reinterpret_cast<const uint32_t*>(&p);
        } else {
            if (c0 < low) {
                act_out[static_cast<size_t>(m0 + r_idx) * low + c0] = __float2bfloat16_rn(fast_silu_f32(v0));
            } else if (inj_out && c0 < n_down) {
                inj_out[static_cast<size_t>(m0 + r_idx) * (n_down - low) + (c0 - low)] = __float2bfloat16_rn(v0);
            }
            if (c0 + 1 < low) {
                act_out[static_cast<size_t>(m0 + r_idx) * low + c0 + 1] = __float2bfloat16_rn(fast_silu_f32(v1));
            } else if (inj_out && c0 + 1 < n_down) {
                inj_out[static_cast<size_t>(m0 + r_idx) * (n_down - low) + (c0 + 1 - low)] = __float2bfloat16_rn(v1);
            }
        }
    };

#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r0 = wm * 32 + m16 * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = n_base + wn * 32 + j * 8 + 2 * t;
            if (c0 < n_down) {
                if (r0 < m_loc) write_pair(r0, c0, tot_acc[m16][j][0], tot_acc[m16][j][1]);
                if (r1 < m_loc) write_pair(r1, c0, tot_acc[m16][j][2], tot_acc[m16][j][3]);
            }
        }
        if constexpr (HAS_EXTRA) {
            if (has_ex) {
                const int ex_c = wn * 8 + 2 * t;
                const int c0 = n_base + 256 + ex_c;
                if (c0 < n_down) {
                    if (r0 < m_loc) write_pair(r0, c0, tot_ex_s[r0 * 16 + ex_c + 0], tot_ex_s[r0 * 16 + ex_c + 1]);
                    if (r1 < m_loc) write_pair(r1, c0, tot_ex_s[r1 * 16 + ex_c + 0], tot_ex_s[r1 * 16 + ex_c + 1]);
                }
            }
        }
    }
}

// High-occupancy 2 CTAs/SM native MXFP8-TC HC Down+Act Prefill for n_down=257..272 (80/81 real Qwen4 layers!):
//   - BM=32, BN=272, 256t, 40,256 B SMEM <= 49.5 KiB -> 2 CTAs/SM (2x DRAM latency hiding on h_in, 0 wave tail!)
//   - Extra 16 inject cols (256..271) kept 100% in registers by warps 0..1 (ZERO s_ex_s SMEM RMW!)
//   - Native PTX {0,0}/{1,0} byte_id UE8M0 scales (zero shift/mask), exact same E4M3 act quant -> 0.000000 KL delta!
__global__ void __launch_bounds__(256, 2)
k_hc_mxfp8_down_act_prefill_mxfp8_2cta(const __nv_bfloat16* __restrict__ h_in,
                                       const void* __restrict__ hc_norm_w,
                                       const uint8_t* __restrict__ w_fp8,
                                       const uint8_t* __restrict__ w_sc,
                                       __nv_bfloat16* __restrict__ act_out,
                                       __nv_bfloat16* __restrict__ inj_out,
                                       float* __restrict__ rinv_out,
                                       int m, int n_down, int k, int low,
                                       int norm_dtype, float eps, uint32_t flags) {
    pdl_launch();
    constexpr int BM       = 32;
    constexpr int NTHREADS = 256;
    constexpr int W_ROWS   = 272;

    // Dynamic SMEM = 40,256 B <= 50,688 B -> 2 CTAs/SM in 99 KiB opt-in!
    //   a_s[2][32][64] u8   ( 4,096 B)
    //   as_s[2][32][2] u8   (   128 B)
    //   w_s[2][272][64] u8  (34,816 B)
    //   ws_s[2][272][2] u8  ( 1,088 B)
    //   rinv_s[32] f32      (   128 B)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* a_s    = smem_raw;
    uint8_t* as_s   = a_s + 2 * BM * 64;
    uint8_t* w_s    = as_s + 2 * BM * 2;
    uint8_t* ws_s   = w_s + 2 * W_ROWS * 64;
    float*   rinv_s = reinterpret_cast<float*>(ws_s + 2 * W_ROWS * 2);

    const int m_blk = static_cast<int>(blockIdx.x);
    const int m0    = m_blk * BM;
    const int m_loc = imin(BM, m - m0);
    if (m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;           // 0..7 -> all 32 rows (2 m16) x 32 cols (4 n8) each
    const int lane = tid & 31;
    const int wn   = warp;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int d_stream = k >> 2;         // 2048
    const int kg_total = k >> 6;         // 128
    const int kb_cnt   = d_stream >> 6;  // 32
    const int ex_n8    = (n_down > 256) ? ((n_down - 256 + 7) >> 3) : 0;
    const bool has_ex  = (wn < ex_n8);

    const uint64_t pol = l2_evict_first_pol();
    const bool evict_h = true;

    const int rr_ld    = tid >> 3;       // 0..31
    const int c8_ld    = tid & 7;        // 0..7
    const int a_swz_u8 = swz4_u16(rr_ld, c8_ld >> 1) * 16 + (c8_ld & 1) * 8;

    auto prefetch_w = [&](int kb, int st) {
        uint8_t* w_dst  = w_s  + st * (W_ROWS * 64);
        uint8_t* ws_dst = ws_s + st * (W_ROWS * 2);
        const int w_chunks = n_down * 4;
#pragma unroll
        for (int i = tid; i < W_ROWS * 4; i += NTHREADS) {
            if (i < w_chunks) {
                const int r     = i >> 2;
                const int c4    = i & 3;
                const int blk   = r >> 6;
                const int r_loc = r & 63;
                const uint8_t* wp = w_fp8 + (static_cast<size_t>(blk) * kg_total + kb) * 4096;
                cp16(w_dst + r * 64 + swz4_u16(r_loc, c4) * 16, wp + (r_loc * 4 + c4) * 16);
            }
        }
        const int s_chunks = (n_down + 7) >> 3;
        if (tid < s_chunks) {
            const int s_blk = tid >> 3;
            const int s_loc = tid & 7;
            const uint8_t* sp = w_sc + (static_cast<size_t>(s_blk) * kg_total + kb) * 128;
            cp16(ws_dst + (s_blk * 64 + s_loc * 8) * 2, sp + s_loc * 16);
        }
    };

    auto ld_h_async = [&](int kb) -> uint4 {
        if (rr_ld < m_loc) {
            const __nv_bfloat16* hp = h_in + static_cast<size_t>(m0 + rr_ld) * k + kb * 64 + c8_ld * 8;
            return evict_h ? hc_ld_v4_evict_pdl(hp, pol) : ld_v4_pdl(hp);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_a_from_hu = [&](int kb, int st, const uint4& hu, float& my_ss) {
        uint8_t* a_dst  = a_s  + st * (BM * 64) + rr_ld * 64 + a_swz_u8;
        uint8_t* as_dst = as_s + st * (BM * 2);
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float amax = 0.0f;
        if (rr_ld < m_loc) {
            const int k_off = kb * 64 + c8_ld * 8;
            const uint32_t hr[4] = {hu.x, hu.y, hu.z, hu.w};
            float nw[8];
            if (norm_dtype == Q4_DTYPE_F32) {
                const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off));
                const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off + 4));
                nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
            } else {
                const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_off));
                const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
                    nw[2 * j] = nf.x; nw[2 * j + 1] = nf.y;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[j]));
                my_ss = __fmaf_rn(hf.x, hf.x, __fmaf_rn(hf.y, hf.y, my_ss));
                const float a0 = hf.x * nw[2 * j];
                const float a1 = hf.y * nw[2 * j + 1];
                v[2 * j]     = a0;
                v[2 * j + 1] = a1;
                amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (rr_ld < m_loc) {
            float inv = 0.0f;
            const uint8_t sc = ue8m0_from_amax(amax, inv);
            *reinterpret_cast<uint2*>(a_dst) = pack8_e4m3(v, inv);
            if ((c8_ld & 3) == 0) as_dst[rr_ld * 2 + (c8_ld >> 2)] = sc;
        } else {
            *reinterpret_cast<uint2*>(a_dst) = make_uint2(0u, 0u);
            if ((c8_ld & 3) == 0) as_dst[rr_ld * 2 + (c8_ld >> 2)] = 127u;
        }
    };

    prefetch_w(0, 0);
    cp_commit();

    float tot_acc[2][4][4];
    float s_acc[2][4][4];
    float tot_ex[2][4];
    float s_ex[2][4];
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tot_acc[m16][j][c] = 0.0f;
                s_acc[m16][j][c]   = 0.0f;
            }
            tot_ex[m16][j] = 0.0f;
            s_ex[m16][j]   = 0.0f;
        }
    }

    const int ld_r  = lane & 15;
    const int ld_c8 = lane >> 4;

    pdl_wait();

    float my_ss = 0.0f;
    uint4 hu_cur = ld_h_async(0);
    store_a_from_hu(0, 0, hu_cur, my_ss);
    cp_wait<0>();
    __syncthreads();

    for (int s = 0; s < 4; ++s) {
        const int kb_start = s * kb_cnt;
        for (int kbi = 0; kbi < kb_cnt; ++kbi) {
            const int kb  = kb_start + kbi;
            const int cur = kb & 1;
            const int nxt = cur ^ 1;

            uint4 hu_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kb + 1 < kg_total) {
                prefetch_w(kb + 1, nxt);
                cp_commit();
                hu_nxt = ld_h_async(kb + 1);
            }

            const uint8_t* a_cur  = a_s  + cur * (BM * 64);
            const uint8_t* as_cur = as_s + cur * (BM * 2);
            const uint8_t* w_cur  = w_s  + cur * (W_ROWS * 64);
            const uint8_t* ws_cur = ws_s + cur * (W_ROWS * 2);

            const uint32_t sfa16_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(as_cur + (0  + g + (t & 1) * 8) * 2));
            const uint32_t sfa16_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(as_cur + (16 + g + (t & 1) * 8) * 2));
            uint32_t sfb16[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sfb16[j] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(ws_cur + (wn * 32 + j * 8 + g) * 2));
            }
            const uint32_t sfb_ex16 = has_ex
                ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(ws_cur + (256 + wn * 8 + g) * 2))
                : 0x7F7Fu;

            auto run_sub = [&](auto sub_tag) {
                constexpr int SUB = decltype(sub_tag)::value;
                uint32_t af0[4], af1[4];
                ldmatrix4(af0, a_cur + (0  + ld_r) * 64 + swz4_u16(0  + ld_r, SUB * 2 + ld_c8) * 16);
                ldmatrix4(af1, a_cur + (16 + ld_r) * 64 + swz4_u16(16 + ld_r, SUB * 2 + ld_c8) * 16);
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int rb     = wn * 32 + p * 16 + ld_r;
                    const int rb_loc = rb & 63;
                    uint32_t bf[4];
                    ldmatrix4(bf, w_cur + rb * 64 + swz4_u16(rb_loc, SUB * 2 + ld_c8) * 16);
                    mma_mxfp8_m16n8k32_sub<SUB>(s_acc[0][p * 2 + 0], af0, bf[0], bf[2], sfa16_0, sfb16[p * 2 + 0]);
                    mma_mxfp8_m16n8k32_sub<SUB>(s_acc[1][p * 2 + 0], af1, bf[0], bf[2], sfa16_1, sfb16[p * 2 + 0]);
                    mma_mxfp8_m16n8k32_sub<SUB>(s_acc[0][p * 2 + 1], af0, bf[1], bf[3], sfa16_0, sfb16[p * 2 + 1]);
                    mma_mxfp8_m16n8k32_sub<SUB>(s_acc[1][p * 2 + 1], af1, bf[1], bf[3], sfa16_1, sfb16[p * 2 + 1]);
                }
                if (has_ex) {
                    uint32_t bf_ex[4];
                    ldmatrix4(bf_ex, w_cur + (256 + ld_r) * 64 + swz4_u16(ld_r, SUB * 2 + ld_c8) * 16);
                    const uint32_t b_lo = (wn == 0) ? bf_ex[0] : bf_ex[1];
                    const uint32_t b_hi = (wn == 0) ? bf_ex[2] : bf_ex[3];
                    mma_mxfp8_m16n8k32_sub<SUB>(s_ex[0], af0, b_lo, b_hi, sfa16_0, sfb_ex16);
                    mma_mxfp8_m16n8k32_sub<SUB>(s_ex[1], af1, b_lo, b_hi, sfa16_1, sfb_ex16);
                }
            };
            run_sub(std::integral_constant<int, 0>{});
            run_sub(std::integral_constant<int, 1>{});

            if (kbi + 1 < kb_cnt) {
                store_a_from_hu(kb + 1, nxt, hu_nxt, my_ss);
                cp_wait<0>();
                __syncthreads();
            } else {
                float ss = my_ss;
                ss += __shfl_xor_sync(0xffffffffu, ss, 4);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                if (c8_ld == 0 && rr_ld < m_loc) {
                    const float ri = rsqrtf(ss / static_cast<float>(d_stream) + eps);
                    rinv_s[rr_ld] = ri;
                    const size_t ridx = static_cast<size_t>(m0 + rr_ld) * 4 + s;
                    if (m0 + rr_ld < Q4_HC_RINV_MAX_M) g_hc_rinv[ridx] = ri;
                    if (rinv_out) rinv_out[ridx] = ri;
                }
                my_ss = 0.0f;
                if (kb + 1 < kg_total) {
                    store_a_from_hu(kb + 1, nxt, hu_nxt, my_ss);
                    cp_wait<0>();
                }
                __syncthreads();

#pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    const int r0_l = m16 * 16 + g;
                    const int r1_l = r0_l + 8;
                    const float ri0 = (r0_l < m_loc) ? rinv_s[r0_l] : 0.0f;
                    const float ri1 = (r1_l < m_loc) ? rinv_s[r1_l] : 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tot_acc[m16][j][0] = __fmaf_rn(s_acc[m16][j][0], ri0, tot_acc[m16][j][0]);
                        tot_acc[m16][j][1] = __fmaf_rn(s_acc[m16][j][1], ri0, tot_acc[m16][j][1]);
                        tot_acc[m16][j][2] = __fmaf_rn(s_acc[m16][j][2], ri1, tot_acc[m16][j][2]);
                        tot_acc[m16][j][3] = __fmaf_rn(s_acc[m16][j][3], ri1, tot_acc[m16][j][3]);
                        s_acc[m16][j][0] = 0.0f; s_acc[m16][j][1] = 0.0f;
                        s_acc[m16][j][2] = 0.0f; s_acc[m16][j][3] = 0.0f;
                    }
                    if (has_ex) {
                        tot_ex[m16][0] = __fmaf_rn(s_ex[m16][0], ri0, tot_ex[m16][0]);
                        tot_ex[m16][1] = __fmaf_rn(s_ex[m16][1], ri0, tot_ex[m16][1]);
                        tot_ex[m16][2] = __fmaf_rn(s_ex[m16][2], ri1, tot_ex[m16][2]);
                        tot_ex[m16][3] = __fmaf_rn(s_ex[m16][3], ri1, tot_ex[m16][3]);
                        s_ex[m16][0] = 0.0f; s_ex[m16][1] = 0.0f;
                        s_ex[m16][2] = 0.0f; s_ex[m16][3] = 0.0f;
                    }
                }
            }
        }
    }

    auto write_pair = [&](int r_idx, int c0, float v0, float v1) {
        if (c0 + 1 < low) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(fast_silu_f32(v0), fast_silu_f32(v1));
            *reinterpret_cast<uint32_t*>(act_out + static_cast<size_t>(m0 + r_idx) * low + c0) =
                *reinterpret_cast<const uint32_t*>(&p);
        } else {
            if (c0 < low) {
                act_out[static_cast<size_t>(m0 + r_idx) * low + c0] = __float2bfloat16_rn(fast_silu_f32(v0));
            } else if (inj_out && c0 < n_down) {
                inj_out[static_cast<size_t>(m0 + r_idx) * (n_down - low) + (c0 - low)] = __float2bfloat16_rn(v0);
            }
            if (c0 + 1 < low) {
                act_out[static_cast<size_t>(m0 + r_idx) * low + c0 + 1] = __float2bfloat16_rn(fast_silu_f32(v1));
            } else if (inj_out && c0 + 1 < n_down) {
                inj_out[static_cast<size_t>(m0 + r_idx) * (n_down - low) + (c0 + 1 - low)] = __float2bfloat16_rn(v1);
            }
        }
    };

#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r0 = m16 * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = wn * 32 + j * 8 + 2 * t;
            if (c0 < n_down) {
                if (r0 < m_loc) write_pair(r0, c0, tot_acc[m16][j][0], tot_acc[m16][j][1]);
                if (r1 < m_loc) write_pair(r1, c0, tot_acc[m16][j][2], tot_acc[m16][j][3]);
            }
        }
        if (has_ex) {
            const int c0 = 256 + wn * 8 + 2 * t;
            if (c0 < n_down) {
                if (r0 < m_loc) write_pair(r0, c0, tot_ex[m16][0], tot_ex[m16][1]);
                if (r1 < m_loc) write_pair(r1, c0, tot_ex[m16][2], tot_ex[m16][3]);
            }
        }
    }
}

// High-occupancy 2 CTAs/SM exact FP16-TC GatedRes HC Down+Act Prefill (BM=32, BN=256, BK=64, 256t, 42,112 B SMEM):
// Eliminates the 1 CTA/SM wave tail (128 CTAs @ M=4096 vs 64 CTAs) and overlaps DRAM h_in stalls across 2 CTAs/SM!
__global__ void __launch_bounds__(256, 2)
k_hc_mxfp8_down_act_prefill_gated_fp16(const __nv_bfloat16* __restrict__ h_in,
                                       const void* __restrict__ hc_norm_w,
                                       const uint8_t* __restrict__ w_fp8,
                                       const uint8_t* __restrict__ w_sc,
                                       __nv_bfloat16* __restrict__ act_out,
                                       float* __restrict__ rinv_out,
                                       int m, int n_down, int k, int low,
                                       int norm_dtype, float eps, uint32_t flags) {
    pdl_launch();
    constexpr int BM       = 32;
    constexpr int NTHREADS = 256;
    constexpr int W_ROWS   = 256;

    // Dynamic SMEM = 42,112 B <= 49.5 KiB -> 2 CTAs/SM in 99 KiB opt-in!
    //   a_s[2][32][64] half  ( 8,192 B)
    //   w_s[2][256][64] u8   (32,768 B)
    //   ws_s[2][256][2] u8   ( 1,024 B)
    //   rinv_s[32] f32       (   128 B)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    half*    a_s    = reinterpret_cast<half*>(smem_raw);
    uint8_t* w_s    = smem_raw + 2 * BM * 64 * sizeof(half);
    uint8_t* ws_s   = w_s + 2 * W_ROWS * 64;
    float*   rinv_s = reinterpret_cast<float*>(ws_s + 2 * W_ROWS * 2);

    const int m_blk  = static_cast<int>(blockIdx.x);
    const int n_grp  = static_cast<int>(blockIdx.y);
    const int m0     = m_blk * BM;
    const int m_loc  = imin(BM, m - m0);
    const int n_base = n_grp * W_ROWS;
    const int n_rem  = imin(W_ROWS, n_down - n_base);
    if (m_loc <= 0 || n_rem <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;           // 0..7 -> all 32 rows (2 m16) x 32 cols (4 n8) each
    const int lane = tid & 31;
    const int wn   = warp;               // 0..7 -> 256 cols total
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int d_stream = k >> 2;         // 2048
    const int kg_total = k >> 6;         // 128
    const int kb_cnt   = d_stream >> 6;  // 32
    const int n64_base = n_base >> 6;

    const uint64_t pol = l2_evict_first_pol();
    const bool evict_h = (n_down <= W_ROWS) || ((flags & Q4_FLAG_EVICT_FIRST) != 0);

    const int rr_ld     = tid >> 3;      // 0..31 (exact 1 row x 8-elem chunk per thread!)
    const int c8_ld     = tid & 7;       // 0..7
    const int a_swz_f16 = (c8_ld ^ (rr_ld & 7)) * 8;

    auto prefetch_w = [&](int kb, int st) {
        uint8_t* w_dst  = w_s  + st * (W_ROWS * 64);
        uint8_t* ws_dst = ws_s + st * (W_ROWS * 2);
        const int w_chunks = n_rem * 4;
#pragma unroll
        for (int i = tid; i < W_ROWS * 4; i += NTHREADS) {
            if (i < w_chunks) {
                const int r     = i >> 2;
                const int c4    = i & 3;
                const int blk   = r >> 6;
                const int r_loc = r & 63;
                const uint8_t* wp = w_fp8 + (static_cast<size_t>(n64_base + blk) * kg_total + kb) * 4096;
                cp16(w_dst + r * 64 + swz4_u16(r_loc, c4) * 16, wp + (r_loc * 4 + c4) * 16);
            }
        }
        const int s_chunks = (n_rem + 7) >> 3;
        if (tid < s_chunks) {
            const int s_blk = tid >> 3;
            const int s_loc = tid & 7;
            const uint8_t* sp = w_sc + (static_cast<size_t>(n64_base + s_blk) * kg_total + kb) * 128;
            cp16(ws_dst + (s_blk * 64 + s_loc * 8) * 2, sp + s_loc * 16);
        }
    };

    auto ld_h_async = [&](int kb) -> uint4 {
        if (rr_ld < m_loc) {
            const __nv_bfloat16* hp = h_in + static_cast<size_t>(m0 + rr_ld) * k + kb * 64 + c8_ld * 8;
            return evict_h ? hc_ld_v4_evict_pdl(hp, pol) : ld_v4_pdl(hp);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_a_from_hu = [&](int kb, int st, const uint4& hu, float& my_ss) {
        half* a_dst = a_s + st * (BM * 64) + rr_ld * 64 + a_swz_f16;
        if (rr_ld < m_loc) {
            const int k_off = kb * 64 + c8_ld * 8;
            const uint32_t hr[4] = {hu.x, hu.y, hu.z, hu.w};
            float nw[8];
            if (norm_dtype == Q4_DTYPE_F32) {
                const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off));
                const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + k_off + 4));
                nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
            } else {
                const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + k_off));
                const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[j]));
                    nw[2 * j] = nf.x; nw[2 * j + 1] = nf.y;
                }
            }
            uint32_t ow[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[j]));
                my_ss = __fmaf_rn(hf.x, hf.x, __fmaf_rn(hf.y, hf.y, my_ss));
                const half2 hp2 = __floats2half2_rn(
                    fminf(fmaxf(hf.x * nw[2 * j], -65504.0f), 65504.0f),
                    fminf(fmaxf(hf.y * nw[2 * j + 1], -65504.0f), 65504.0f));
                ow[j] = *reinterpret_cast<const uint32_t*>(&hp2);
            }
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    // Weight-first PDL: prefetch kb=0 static weights BEFORE pdl_wait()!
    prefetch_w(0, 0);
    cp_commit();

    float tot_acc[2][4][4];
    float s_acc[2][4][4];
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tot_acc[m16][j][c] = 0.0f;
                s_acc[m16][j][c]   = 0.0f;
            }

    const int ld_r  = lane & 15;
    const int ld_c8 = lane >> 4;

    pdl_wait();

    float my_ss = 0.0f;
    uint4 hu_cur = ld_h_async(0);
    store_a_from_hu(0, 0, hu_cur, my_ss);
    cp_wait<0>();
    __syncthreads();

    for (int s = 0; s < 4; ++s) {
        const int kb_start = s * kb_cnt;
        for (int kbi = 0; kbi < kb_cnt; ++kbi) {
            const int kb  = kb_start + kbi;
            const int cur = kb & 1;
            const int nxt = cur ^ 1;

            uint4 hu_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kb + 1 < kg_total) {
                prefetch_w(kb + 1, nxt);
                cp_commit();
                hu_nxt = ld_h_async(kb + 1);
            }

            const half*    a_cur  = a_s  + cur * (BM * 64);
            const uint8_t* w_cur  = w_s  + cur * (W_ROWS * 64);
            const uint8_t* ws_cur = ws_s + cur * (W_ROWS * 2);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                half2 h_sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nc = wn * 32 + j * 8 + g;
                    h_sc[j] = __float2half2_rn(ue8m0_to_f32(ws_cur[nc * 2 + sub]));
                }
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int c8 = ((sub * 4 + k16 * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                    uint32_t af0[4], af1[4];
                    ldmatrix4(af0, a_cur + (0  + ld_r) * 64 + c8);
                    ldmatrix4(af1, a_cur + (16 + ld_r) * 64 + c8);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int nc     = wn * 32 + j * 8 + g;
                        const int nc_loc = nc & 63;
                        const int swz    = swz4_u16(nc_loc, sub * 2 + k16) * 16;
                        const uint16_t e0 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz + 2 * t);
                        const uint16_t e1 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz + 8 + 2 * t);
                        const half2 h0 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3)), h_sc[j]);
                        const half2 h1 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3)), h_sc[j]);
                        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                        mma_f16_m16n8k16(s_acc[0][j], af0, b);
                        mma_f16_m16n8k16(s_acc[1][j], af1, b);
                    }
                }
            }

            if (kbi + 1 < kb_cnt) {
                store_a_from_hu(kb + 1, nxt, hu_nxt, my_ss);
                cp_wait<0>();
                __syncthreads();
            } else {
                float ss = my_ss;
                ss += __shfl_xor_sync(0xffffffffu, ss, 4);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                if (c8_ld == 0 && rr_ld < m_loc) {
                    const float ri = rsqrtf(ss / static_cast<float>(d_stream) + eps);
                    rinv_s[rr_ld] = ri;
                    if (n_grp == 0) {
                        const size_t ridx = static_cast<size_t>(m0 + rr_ld) * 4 + s;
                        if (m0 + rr_ld < Q4_HC_RINV_MAX_M) g_hc_rinv[ridx] = ri;
                        if (rinv_out) rinv_out[ridx] = ri;
                    }
                }
                my_ss = 0.0f;
                if (kb + 1 < kg_total) {
                    store_a_from_hu(kb + 1, nxt, hu_nxt, my_ss);
                    cp_wait<0>();
                }
                __syncthreads();

#pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    const int r0_l = m16 * 16 + g;
                    const int r1_l = r0_l + 8;
                    const float ri0 = (r0_l < m_loc) ? rinv_s[r0_l] : 0.0f;
                    const float ri1 = (r1_l < m_loc) ? rinv_s[r1_l] : 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tot_acc[m16][j][0] = __fmaf_rn(s_acc[m16][j][0], ri0, tot_acc[m16][j][0]);
                        tot_acc[m16][j][1] = __fmaf_rn(s_acc[m16][j][1], ri0, tot_acc[m16][j][1]);
                        tot_acc[m16][j][2] = __fmaf_rn(s_acc[m16][j][2], ri1, tot_acc[m16][j][2]);
                        tot_acc[m16][j][3] = __fmaf_rn(s_acc[m16][j][3], ri1, tot_acc[m16][j][3]);
                        s_acc[m16][j][0] = 0.0f; s_acc[m16][j][1] = 0.0f;
                        s_acc[m16][j][2] = 0.0f; s_acc[m16][j][3] = 0.0f;
                    }
                }
            }
        }
    }

    // Coalesced 128-bit streaming epilogue through dead SMEM (32 * 256 * 2 = 16,384 B <= 42,112 B!)
    __syncthreads();
    __nv_bfloat16* ep_s = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r0 = m16 * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_l = wn * 32 + j * 8 + 2 * t;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(fast_silu_f32(tot_acc[m16][j][0]),
                                                            fast_silu_f32(tot_acc[m16][j][1]));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(fast_silu_f32(tot_acc[m16][j][2]),
                                                            fast_silu_f32(tot_acc[m16][j][3]));
            *reinterpret_cast<uint32_t*>(ep_s + r0 * 256 + c_l) = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(ep_s + r1 * 256 + c_l) = *reinterpret_cast<const uint32_t*>(&p1);
        }
    }
    __syncthreads();

    const int c8_ep = tid & 31;          // 32 lanes/row = 256 cols = 512B contiguous!
    const int r_ep  = tid >> 5;          // 0..7
    const int c_glb = n_base + c8_ep * 8;
    if (c_glb + 7 < low) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = r_ep + p * 8;
            if (rr < m_loc) {
                const uint4 v = *reinterpret_cast<const uint4*>(ep_s + rr * 256 + c8_ep * 8);
                st_cs_u4(act_out + static_cast<size_t>(m0 + rr) * low + c_glb, v);
            }
        }
    } else if (c_glb < low) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = r_ep + p * 8;
            if (rr < m_loc) {
                for (int q = 0; q < 8 && c_glb + q < low; ++q) {
                    act_out[static_cast<size_t>(m0 + rr) * low + c_glb + q] = ep_s[rr * 256 + c8_ep * 8 + q];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
k_hc_mxfp8_up_mix_prefill_fp16(const __nv_bfloat16* __restrict__ act_in,
                               const __nv_bfloat16* __restrict__ inj_in,
                               const __nv_bfloat16* __restrict__ h_in,
                               const uint8_t* __restrict__ w_fp8,
                               const uint8_t* __restrict__ w_sc,
                               __nv_bfloat16* __restrict__ x_out,
                               int m, int n_up, int low, int k_h, uint32_t flags) {
    // Dynamic SMEM (49,664 B = 48.5 KiB -> 2 CTAs/SM in 99 KiB opt-in!):
    //   a_s[64][256] bf16 (32,768 B, XOR-swizzled, cp.async!) + w_s[2][128][64] (16,384 B) + ws_s[2][128][2] (512 B)
    //   Epilogue aliases ep_s[64][128] f32 (32,768 B) onto dead a_s -> 100% coalesced 128-bit h_in + st_cs_u4 x_out!
    pdl_launch();
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* a_s  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    uint8_t*       w_s  = reinterpret_cast<uint8_t*>(a_s + 64 * 256);
    uint8_t*       ws_s = w_s + 2 * 128 * 64;

    constexpr int GROUP_M = 4;
    const int grid_m = (m + 63) >> 6;
    const int grid_n = (n_up + 127) >> 7;
    const int bid    = static_cast<int>(blockIdx.x);
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = bid / grp_sz;
    const int in_grp = bid - grp_id * grp_sz;
    const int m_grp0 = grp_id * GROUP_M;
    const int gm     = imin(GROUP_M, grid_m - m_grp0);
    const int m_blk  = m_grp0 + (in_grp % gm);
    const int n_blk  = in_grp / gm;

    const int m0    = m_blk * 64;
    const int m_loc = imin(64, m - m0);
    const int n0    = n_blk * 128;
    if (m_loc <= 0 || n0 >= n_up) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;           // 0..7 -> 2 (M:32) x 4 (N:32)
    const int lane = tid & 31;
    const int wm   = warp >> 2;          // 0..1 -> 32 rows (2 m16)
    const int wn   = warp & 3;           // 0..3 -> 32 cols (4 n8)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = low >> 6;           // 4 for low=256
    const int n64_0 = n_blk * 2;
    const bool has_n1 = (n0 + 64) < n_up;

    const int wr    = tid >> 2;
    const int wc    = tid & 3;
    const int w_swz = swz4_u16(wr, wc) * 16;

    auto prefetch_w = [&](int kb, int st) {
        uint8_t* w_dst  = w_s  + st * (128 * 64);
        uint8_t* ws_dst = ws_s + st * (128 * 2);
        const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(n64_0) * kg + kb) * 4096;
        cp16(w_dst + wr * 64 + w_swz, wp0 + tid * 16);
        if (has_n1) {
            const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(n64_0 + 1) * kg + kb) * 4096;
            cp16(w_dst + (64 + wr) * 64 + w_swz, wp1 + tid * 16);
        }
        if (tid < 8) {
            const uint8_t* sp0 = w_sc + (static_cast<size_t>(n64_0) * kg + kb) * 128;
            cp16(ws_dst + tid * 16, sp0 + tid * 16);
        } else if (has_n1 && tid < 16) {
            const int sl = tid - 8;
            const uint8_t* sp1 = w_sc + (static_cast<size_t>(n64_0 + 1) * kg + kb) * 128;
            cp16(ws_dst + 128 + sl * 16, sp1 + sl * 16);
        }
    };

    // Weight-first PDL: prefetch kb=0 static weights BEFORE pdl_wait()!
    prefetch_w(0, 0);
    cp_commit();

    float acc[2][4][4];
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m16][j][c] = 0.0f;

    pdl_wait();

    // Stream act_in[64][low] directly into XOR-swizzled BF16 a_s via cp.async (strictly AFTER pdl_wait()!)
    const int n_c8 = low >> 3;
    const int tot_c8 = 64 * n_c8;
    for (int idx = tid; idx < tot_c8; idx += 256) {
        const int rr = idx / n_c8;
        const int c8 = idx - rr * n_c8;
        const int c8_swz = (c8 ^ (rr & 7)) * 8;
        const int r_safe = m0 + ((rr < m_loc) ? rr : (m_loc - 1));
        cp16z(a_s + rr * 256 + c8_swz, act_in + static_cast<size_t>(r_safe) * low + c8 * 8, rr < m_loc);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int ld_r  = lane & 15;
    const int ld_c8 = lane >> 4;

    for (int kb = 0; kb < kg; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < kg) {
            prefetch_w(kb + 1, nxt);
            cp_commit();
        }

        const uint8_t* w_cur  = w_s  + cur * (128 * 64);
        const uint8_t* ws_cur = ws_s + cur * (128 * 2);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c8_0 = ((kb * 8 + sub * 4 + 0 + ld_c8) ^ (ld_r & 7)) * 8;
            const int c8_1 = ((kb * 8 + sub * 4 + 2 + ld_c8) ^ (ld_r & 7)) * 8;
            uint32_t af0_0[4], af0_1[4], af1_0[4], af1_1[4];
            ldmatrix4(af0_0, a_s + (wm * 32 + 0  + ld_r) * 256 + c8_0);
            ldmatrix4(af0_1, a_s + (wm * 32 + 16 + ld_r) * 256 + c8_0);
            ldmatrix4(af1_0, a_s + (wm * 32 + 0  + ld_r) * 256 + c8_1);
            ldmatrix4(af1_1, a_s + (wm * 32 + 16 + ld_r) * 256 + c8_1);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nc     = wn * 32 + j * 8 + g;
                const int nc_loc = nc & 63;
                const float sc   = ue8m0_to_f32(ws_cur[nc * 2 + sub]);
                {
                    const int swz0 = swz4_u16(nc_loc, sub * 2 + 0) * 16;
                    const uint16_t e0 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz0 + 2 * t);
                    const uint16_t e1 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz0 + 8 + 2 * t);
                    const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3));
                    const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3));
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1) };
                    mma_bf16_m16n8k16(acc[0][j], af0_0, b);
                    mma_bf16_m16n8k16(acc[1][j], af0_1, b);
                }
                {
                    const int swz1 = swz4_u16(nc_loc, sub * 2 + 1) * 16;
                    const uint16_t e0 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz1 + 2 * t);
                    const uint16_t e1 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz1 + 8 + 2 * t);
                    const float2 f0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3));
                    const float2 f1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3));
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                    const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1) };
                    mma_bf16_m16n8k16(acc[0][j], af1_0, b);
                    mma_bf16_m16n8k16(acc[1][j], af1_1, b);
                }
            }
        }
        if (kb + 1 < kg) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    // Coalesced 128-bit epilogue: scatter acc[64][128] into dead a_s -> 256B coalesced h_in + st_cs_u4 x_out!
    __syncthreads();
    float* ep_s = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r0_l = wm * 32 + m16 * 16 + g;
        const int r1_l = r0_l + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_l = wn * 32 + j * 8 + 2 * t;
            ep_s[r0_l * 128 + c_l + 0] = acc[m16][j][0];
            ep_s[r0_l * 128 + c_l + 1] = acc[m16][j][1];
            ep_s[r1_l * 128 + c_l + 0] = acc[m16][j][2];
            ep_s[r1_l * 128 + c_l + 1] = acc[m16][j][3];
        }
    }
    __syncthreads();

    const int d_stream = k_h >> 2;
    const uint64_t pol = l2_evict_first_pol();
    // Unconditional L2 evict-first on single-use h_in keeps w_fp8 & act_in hot in L2!
    const bool evict_h = true;
    const int r_ep  = tid >> 4;          // 0..15 (16 lanes/row = 128 cols = 256B contiguous!)
    const int c8_ep = tid & 15;          // 0..15 -> 8 BF16s/lane
    const int c_glb = n0 + c8_ep * 8;

    if (c_glb < n_up) {
        const bool do_mix = (inj_in != nullptr) && (h_in != nullptr) && (c_glb + 7 < d_stream);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = r_ep + p * 16;
            if (rr >= m_loc) break;
            const int r = m0 + rr;
            const float4 a0 = *reinterpret_cast<const float4*>(ep_s + rr * 128 + c8_ep * 8 + 0);
            const float4 a1 = *reinterpret_cast<const float4*>(ep_s + rr * 128 + c8_ep * 8 + 4);
            float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            if (do_mix) {
                const uint2 iu = ld_v2_pdl(inj_in + static_cast<size_t>(r) * 16);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iu.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iu.y));
                const float inj[4] = {f0.x, f0.y, f1.x, f1.y};
                const __nv_bfloat16* hr = h_in + static_cast<size_t>(r) * k_h + c_glb;
                uint4 hus[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    hus[s] = evict_h ? hc_ld_v4_evict_pdl(hr + s * d_stream, pol) : ld_v4_pdl(hr + s * d_stream);
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t raw[4] = {hus[s].x, hus[s].y, hus[s].z, hus[s].w};
                    const float ij = inj[s];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[q]));
                        v[2 * q + 0] = __fmaf_rn(hf.x, ij, v[2 * q + 0]);
                        v[2 * q + 1] = __fmaf_rn(hf.y, ij, v[2 * q + 1]);
                    }
                }
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
            uint4 out_u4;
            out_u4.x = *reinterpret_cast<const uint32_t*>(&o0);
            out_u4.y = *reinterpret_cast<const uint32_t*>(&o1);
            out_u4.z = *reinterpret_cast<const uint32_t*>(&o2);
            out_u4.w = *reinterpret_cast<const uint32_t*>(&o3);
            st_cs_u4(x_out + static_cast<size_t>(r) * n_up + c_glb, out_u4);
        }
    }
}

__global__ void __launch_bounds__(256, 2)
k_hc_mxfp8_up_gated_prefill_fp16(const __nv_bfloat16* __restrict__ act_in,
                                 const __nv_bfloat16* __restrict__ h_in,
                                 const void* __restrict__ hc_norm_w,
                                 const float* __restrict__ rinv_in,
                                 const uint8_t* __restrict__ w_fp8,
                                 const uint8_t* __restrict__ w_sc,
                                 __nv_bfloat16* __restrict__ x_out,
                                 int m, int d_stream, int low, int norm_dtype, uint32_t flags) {
    // High-reuse BM=64, BN=128, BK=64 exact FP16-TC GatedRes Up+Mix (256t, 49,664 B SMEM -> 2 CTAs/SM!):
    //   Aliases dot_s[16][128] f32 (8,192 B) onto dead w_s[cur] (8,192 B) -> unlocks BK=64 double-buffered
    //   (2x fewer k-barriers & cp.async commits) + overlaps sl=0 h_in DRAM load with last kb's MMAs!
    pdl_launch();
    extern __shared__ __align__(128) uint8_t smem_raw[];
    half*    a_s  = reinterpret_cast<half*>(smem_raw);
    uint8_t* w_s  = reinterpret_cast<uint8_t*>(a_s + 64 * 256);
    uint8_t* ws_s = w_s + 2 * 128 * 64;

    constexpr int GROUP_M = 4;
    const int grid_m = (m + 63) >> 6;
    const int grid_n = (d_stream + 127) >> 7;
    const int bid    = static_cast<int>(blockIdx.x);
    const int grp_sz = GROUP_M * grid_n;
    const int grp_id = bid / grp_sz;
    const int in_grp = bid - grp_id * grp_sz;
    const int m_grp0 = grp_id * GROUP_M;
    const int gm     = imin(GROUP_M, grid_m - m_grp0);
    const int m_blk  = m_grp0 + (in_grp % gm);
    const int n_blk  = in_grp / gm;

    const int m0    = m_blk * 64;
    const int m_loc = imin(64, m - m0);
    const int n0    = n_blk * 128;
    if (m_loc <= 0 || n0 >= d_stream) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;           // 0..7 -> 2 (M:32) x 4 (N:32)
    const int lane = tid & 31;
    const int wm   = warp >> 2;          // 0..1 -> 32 rows (2 m16)
    const int wn   = warp & 3;           // 0..3 -> 32 cols (4 n8)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int kg   = low >> 6;           // 4 for low=256
    const int d64  = d_stream >> 6;
    const int n64_0 = n_blk * 2;
    const bool has_n1 = (n0 + 64) < d_stream;

    const int wr = tid >> 2;             // 0..63 (2 x cp16 per thread for 128x64!)
    const int wc = tid & 3;              // 0..3 (16B chunk within 64B)

    auto prefetch_w64 = [&](int s_id, int kb, int st) {
        uint8_t* w_dst  = w_s  + st * (128 * 64);
        uint8_t* ws_dst = ws_s + st * (128 * 2);
        const int sn64_0 = s_id * d64 + n64_0;
        const uint8_t* wp0 = w_fp8 + (static_cast<size_t>(sn64_0) * kg + kb) * 4096;
        cp16(w_dst + wr * 64 + swz4_u16(wr, wc) * 16, wp0 + tid * 16);
        if (has_n1) {
            const uint8_t* wp1 = w_fp8 + (static_cast<size_t>(sn64_0 + 1) * kg + kb) * 4096;
            cp16(w_dst + 4096 + wr * 64 + swz4_u16(wr, wc) * 16, wp1 + tid * 16);
        }
        if (tid < 8) {
            cp16(ws_dst + tid * 16, w_sc + (static_cast<size_t>(sn64_0) * kg + kb) * 128 + tid * 16);
        } else if (tid < 16 && has_n1) {
            cp16(ws_dst + 128 + (tid - 8) * 16, w_sc + (static_cast<size_t>(sn64_0 + 1) * kg + kb) * 128 + (tid - 8) * 16);
        }
    };

    // Weight-first PDL: prefetch (s=0, kb=0) static weights BEFORE pdl_wait()!
    prefetch_w64(0, 0, 0);
    cp_commit();

    float out_v[4][8];
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int q = 0; q < 8; ++q) out_v[p][q] = 0.0f;

    pdl_wait();

    // Convert act_in[64][low] ONCE into XOR-swizzled FP16 a_s (strictly AFTER pdl_wait()!)
    const int n_c8 = low >> 3;
    const int tot_c8 = 64 * n_c8;
    for (int idx = tid; idx < tot_c8; idx += 256) {
        const int rr = idx / n_c8;
        const int c8 = idx - rr * n_c8;
        const int c8_swz = (c8 ^ (rr & 7)) * 8;
        if (rr < m_loc) {
            const uint4 au = ld_v4_pdl(act_in + static_cast<size_t>(m0 + rr) * low + c8 * 8);
            const uint32_t ar[4] = {au.x, au.y, au.z, au.w};
            uint32_t ow[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ar[q]));
                const half2 hp2 = __floats2half2_rn(fminf(fmaxf(f2.x, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(f2.y, -65504.0f), 65504.0f));
                ow[q] = *reinterpret_cast<const uint32_t*>(&hp2);
            }
            *reinterpret_cast<uint4*>(a_s + rr * 256 + c8_swz) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            *reinterpret_cast<uint4*>(a_s + rr * 256 + c8_swz) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_wait<0>();
    __syncthreads();

    const int ld_r  = lane & 15;
    const int ld_c8 = lane >> 4;
    const float* rinv_src = rinv_in ? rinv_in : g_hc_rinv;
    const uint64_t pol = l2_evict_first_pol();
    const bool evict_h = true;
    const int r_ep  = tid >> 4;          // 0..15 (16 lanes/row = 128 cols = 256B contiguous!)
    const int c8_ep = tid & 15;          // 0..15 -> 8 BF16s/lane
    const int c_glb = n0 + c8_ep * 8;

    for (int s = 0; s < 4; ++s) {
        auto ld_h_slice = [&](int sl, uint4& hu, float& ri) {
            const int rr = sl * 16 + r_ep;
            if (c_glb + 7 < d_stream && rr < m_loc) {
                const int r = m0 + rr;
                ri = ld_f32_pdl(rinv_src + static_cast<size_t>(r) * 4 + s);
                const __nv_bfloat16* hp = h_in + (static_cast<size_t>(r) * 4 + s) * d_stream + c_glb;
                hu = evict_h ? hc_ld_v4_evict_pdl(hp, pol) : ld_v4_pdl(hp);
            } else {
                hu = make_uint4(0u, 0u, 0u, 0u);
                ri = 0.0f;
            }
        };

        float dot_acc[2][4][4];
#pragma unroll
        for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) dot_acc[m16][j][c] = 0.0f;

        uint4 hu_cur = make_uint4(0u, 0u, 0u, 0u);
        float ri_cur = 0.0f;
        int last_cur = 0;

        for (int kb = 0; kb < kg; ++kb) {
            const int step = s * kg + kb;
            const int cur  = step & 1;
            const int nxt  = cur ^ 1;
            last_cur = cur;
            if (step + 1 < 4 * kg) {
                const int ns  = (kb + 1 < kg) ? s : (s + 1);
                const int nkb = (kb + 1 < kg) ? (kb + 1) : 0;
                prefetch_w64(ns, nkb, nxt);
                cp_commit();
            }
            // Overlap sl=0 h_in DRAM load with the final kb's 32 FP16 MMAs!
            if (kb + 1 == kg) {
                ld_h_slice(0, hu_cur, ri_cur);
            }

            const uint8_t* w_cur  = w_s  + cur * (128 * 64);
            const uint8_t* ws_cur = ws_s + cur * (128 * 2);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                half2 h_sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nc = wn * 32 + j * 8 + g;
                    h_sc[j] = __float2half2_rn(ue8m0_to_f32(ws_cur[nc * 2 + sub]));
                }
#pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    const int c8 = ((kb * 8 + sub * 4 + k16 * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                    uint32_t af0[4], af1[4];
                    ldmatrix4(af0, a_s + (wm * 32 + 0  + ld_r) * 256 + c8);
                    ldmatrix4(af1, a_s + (wm * 32 + 16 + ld_r) * 256 + c8);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int nc     = wn * 32 + j * 8 + g;
                        const int nc_loc = nc & 63;
                        const int swz    = swz4_u16(nc_loc, sub * 2 + k16) * 16;
                        const uint16_t e0 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz + 2 * t);
                        const uint16_t e1 = *reinterpret_cast<const uint16_t*>(w_cur + nc * 64 + swz + 8 + 2 * t);
                        const half2 h0 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e0, __NV_E4M3)), h_sc[j]);
                        const half2 h1 = __hmul2(half2(__nv_cvt_fp8x2_to_halfraw2(e1, __NV_E4M3)), h_sc[j]);
                        const uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1) };
                        mma_f16_m16n8k16(dot_acc[0][j], af0, b);
                        mma_f16_m16n8k16(dot_acc[1][j], af1, b);
                    }
                }
            }

            if (kb + 1 < kg) {
                cp_wait<0>();
                __syncthreads();
            }
        }

        // Wait for all warps to finish reading w_s[last_cur] before aliasing dot_s[16][128] onto it!
        __syncthreads();
        float* dot_s = reinterpret_cast<float*>(w_s + last_cur * (128 * 64));

        // Load hc_norm_w once for all 64 rows of stream s
        float nw[8];
        if (c_glb + 7 < d_stream) {
            const size_t nidx = static_cast<size_t>(s) * d_stream + c_glb;
            if (norm_dtype == Q4_DTYPE_F32) {
                const float4 n0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + nidx));
                const float4 n1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(hc_norm_w) + nidx + 4));
                nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
            } else {
                const uint4 nu = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(hc_norm_w) + nidx));
                const uint32_t nr[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nr[q]));
                    nw[2 * q + 0] = nf.x; nw[2 * q + 1] = nf.y;
                }
            }
        }

#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            if (sl * 16 >= m_loc) break;
            if (wm == (sl >> 1)) {
                const int m16 = sl & 1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c_l = wn * 32 + j * 8 + 2 * t;
                    dot_s[g * 128 + c_l + 0]       = dot_acc[m16][j][0];
                    dot_s[g * 128 + c_l + 1]       = dot_acc[m16][j][1];
                    dot_s[(g + 8) * 128 + c_l + 0] = dot_acc[m16][j][2];
                    dot_s[(g + 8) * 128 + c_l + 1] = dot_acc[m16][j][3];
                }
            }
            __syncthreads();

            uint4 hu_nxt = make_uint4(0u, 0u, 0u, 0u);
            float ri_nxt = 0.0f;
            if (sl + 1 < 4 && (sl + 1) * 16 < m_loc) {
                ld_h_slice(sl + 1, hu_nxt, ri_nxt);
            }

            const int rr = sl * 16 + r_ep;
            if (c_glb + 7 < d_stream && rr < m_loc) {
                const uint32_t hr[4] = {hu_cur.x, hu_cur.y, hu_cur.z, hu_cur.w};
                const float4 d0 = *reinterpret_cast<const float4*>(dot_s + r_ep * 128 + c8_ep * 8 + 0);
                const float4 d1 = *reinterpret_cast<const float4*>(dot_s + r_ep * 128 + c8_ep * 8 + 4);
                const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr[q]));
                    out_v[sl][2 * q + 0] = __fmaf_rn(fast_sigmoid_f32(dv[2 * q + 0]), hf.x * ri_cur * nw[2 * q + 0], out_v[sl][2 * q + 0]);
                    out_v[sl][2 * q + 1] = __fmaf_rn(fast_sigmoid_f32(dv[2 * q + 1]), hf.y * ri_cur * nw[2 * q + 1], out_v[sl][2 * q + 1]);
                }
            }
            hu_cur = hu_nxt;
            ri_cur = ri_nxt;
            if (sl + 1 < 4 && (sl + 1) * 16 < m_loc) __syncthreads();
        }
        if (s + 1 < 4) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    if (c_glb + 7 < d_stream) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 16 + r_ep;
            if (rr < m_loc) {
                const int r = m0 + rr;
                const __nv_bfloat162 o0 = __floats2bfloat162_rn(0.25f * out_v[p][0], 0.25f * out_v[p][1]);
                const __nv_bfloat162 o1 = __floats2bfloat162_rn(0.25f * out_v[p][2], 0.25f * out_v[p][3]);
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(0.25f * out_v[p][4], 0.25f * out_v[p][5]);
                const __nv_bfloat162 o3 = __floats2bfloat162_rn(0.25f * out_v[p][6], 0.25f * out_v[p][7]);
                uint4 out_u4;
                out_u4.x = *reinterpret_cast<const uint32_t*>(&o0);
                out_u4.y = *reinterpret_cast<const uint32_t*>(&o1);
                out_u4.z = *reinterpret_cast<const uint32_t*>(&o2);
                out_u4.w = *reinterpret_cast<const uint32_t*>(&o3);
                st_cs_u4(x_out + static_cast<size_t>(r) * d_stream + c_glb, out_u4);
            }
        }
    }
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_mxfp8_quantize(const Q4Mxfp8QuantDesc* d, Q4Stream stream) {
    if (!d || !d->x || !d->x_fp8 || !d->x_sc || d->m <= 0 || d->k <= 0 || (d->k & 127)) return Q4_ERR_INVALID_ARG;
    const dim3 grid(static_cast<unsigned>((d->k + 511) / 512), static_cast<unsigned>((d->m + 3) / 4), 1);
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

    const int grid_m128 = (d->m + 127) / 128;
    const int grid_n128 = (d->n + 127) / 128;
    const float alpha = (d->alpha == 0.0f) ? 1.0f : d->alpha;

    // For batched DFlash2 & small/medium-M shapes where 128x128 underfills 48 SMs (grid <= 48 CTAs),
    // 64x64 (128t, 16,896 B SMEM, 4 CTAs/SM) quadruples CTA parallelism and eliminates M-padding waste!
    if (d->m <= 256 && grid_m128 * grid_n128 <= 48) {
        const int grid_m64 = (d->m + 63) / 64;
        const int grid_n64 = (d->n + 63) / 64;
        const dim3 grid64(static_cast<unsigned>(grid_m64 * grid_n64), 1, 1);
        constexpr size_t smem64 = 2 * (64 * 64 + 64 * 2 + 64 * 64 + 64 * 2);  // 16,896 B (4 CTAs/SM!)
        return launch_kernel(k_mxfp8_gemm_prefill_64x64, grid64, dim3(128), smem64, stream, d->flags,
                             static_cast<const uint8_t*>(d->a_fp8), static_cast<const uint8_t*>(d->a_sc),
                             static_cast<const uint8_t*>(d->w_fp8), static_cast<const uint8_t*>(d->w_sc),
                             static_cast<const half*>(d->bias), d->y,
                             d->m, d->n, d->k, d->y_dtype, alpha, d->flags);
    }

    // For narrow-N medium-M shapes (M <= 4096, N <= 512: shared_expert gate/up @ 4K), 64x128 (128t, 3 CTAs/SM)
    // eliminates the 128x128 wave tail; for M > 4096, 128x128 already fills >2 waves and halves W L2 traffic!
    if (d->m >= 256 && d->m <= 4096 && d->n <= 512) {
        const int grid_m64 = (d->m + 63) / 64;
        const dim3 grid64(static_cast<unsigned>(grid_m64 * grid_n128), 1, 1);
        constexpr size_t smem64 = 2 * (64 * 64 + 64 * 2 + 128 * 64 + 128 * 2);  // 25,344 B
        return launch_kernel(k_mxfp8_gemm_prefill_64x128, grid64, dim3(128), smem64, stream, d->flags,
                             static_cast<const uint8_t*>(d->a_fp8), static_cast<const uint8_t*>(d->a_sc),
                             static_cast<const uint8_t*>(d->w_fp8), static_cast<const uint8_t*>(d->w_sc),
                             static_cast<const half*>(d->bias), d->y,
                             d->m, d->n, d->k, d->y_dtype, alpha, d->flags);
    }

    const dim3 grid(static_cast<unsigned>(grid_m128 * grid_n128), 1, 1);
    const dim3 block(256, 1, 1);
    constexpr size_t smem = 2 * (128 * 64 + 128 * 2 + 128 * 64 + 128 * 2);  // 33,792 B (2 CTAs/SM!)

    return launch_kernel(k_mxfp8_gemm_prefill_128x128, grid, block, smem, stream, d->flags,
                         static_cast<const uint8_t*>(d->a_fp8), static_cast<const uint8_t*>(d->a_sc),
                         static_cast<const uint8_t*>(d->w_fp8), static_cast<const uint8_t*>(d->w_sc),
                         static_cast<const half*>(d->bias), d->y,
                         d->m, d->n, d->k, d->y_dtype, alpha, d->flags);
}

int32_t q4_hc_mxfp8_down_act(const Q4HcMxfp8Desc* d, Q4Stream stream) {
    if (!d || !d->h_in || !d->hc_norm_w || !d->w_down_fp8 || !d->w_down_sc || !d->act) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->k <= 0 || (d->k & 255) || d->n_down <= 0 || d->low <= 0) return Q4_ERR_INVALID_ARG;

    float* rinv_out = ((d->flags & Q4_FLAG_HC_GATED_RESIDUAL) && d->h_out)
                    ? static_cast<float*>(d->h_out) : nullptr;

    // Unified bit-exact FP16 Tensor Core path for M=1..256 (0-ULP [ROW0-INV]!):
    //   M=1..8  : single-launch N_TILE=16 -> 136/128 CTAs (1 resident wave, avoids 2-launch overhead!)
    //   M=9..256: Single-pass RMSNorm into L2 g_hc_hnorm + 3 KiB SMEM 4-CTA/SM small_m (0 redundant RMSNorm!)
    if (d->m <= Q4_HC_TC_MAX_M && d->k == 8192 && d->n_down <= Q4_HC_TC_MAX_N) {
        if (d->m >= 2 && d->m <= Q4_HC_SM_MAX_M) {
            int32_t rc = launch_kernel(k_hc_rmsnorm_small_m, dim3(4u, static_cast<unsigned>(d->m), 1u), dim3(128), 0,
                                       stream, d->flags,
                                       static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w, rinv_out,
                                       d->m, d->k, d->norm_dtype, d->eps);
            if (rc != Q4_OK) return rc;
            const int n_tiles = (d->n_down + 15) >> 4;
            const unsigned m_blks = (d->m <= 32) ? 1u : static_cast<unsigned>((d->m + 63) >> 6);
            const dim3 grid_sm(static_cast<unsigned>(n_tiles * Q4_HC_TC_SK), m_blks, 1u);
            auto launch_sm = [&](auto fn) {
                return launch_kernel(fn, grid_sm, dim3(128), 0, stream, d->flags,
                                     static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                                     static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                                     d->m, d->n_down, d->k, d->low, d->flags);
            };
            if (d->m <= 8)  return launch_sm(k_hc_mxfp8_down_act_small_m<8>);
            if (d->m <= 16) return launch_sm(k_hc_mxfp8_down_act_small_m<16>);
            if (d->m <= 32) return launch_sm(k_hc_mxfp8_down_act_small_m<32>);
            return launch_sm(k_hc_mxfp8_down_act_small_m<64>);
        }
        const int n_tiles = (d->m <= 8) ? ((d->n_down + 15) >> 4) : ((d->n_down + 31) >> 5);
        const int m_blks  = (d->m <= 8) ? 1 : ((d->m + 15) >> 4);
        const dim3 grid_tc(static_cast<unsigned>(n_tiles * Q4_HC_TC_SK), static_cast<unsigned>(m_blks), 1);
        auto launch_tc = [&](auto fn) {
            return launch_kernel(fn, grid_tc, dim3(128), 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                                 static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                                 static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                                 rinv_out, d->m, d->n_down, d->k, d->low, d->norm_dtype, d->eps, d->flags);
        };
        if (d->m == 1) return launch_tc(k_hc_mxfp8_down_act_tc<1>);
        if (d->m <= 8) return launch_tc(k_hc_mxfp8_down_act_tc<8>);
        return launch_tc(k_hc_mxfp8_down_act_tc<16>);
    }

    // 1-pass software-pipelined prefill path for M > 256 (0 B spills):
    //   n_down=257..272 (80/81 real layers): BM=32, 256t, 2 CTAs/SM native MXFP8 TC (extra 16 cols in regs!)
    //   n_down<=256     (final_hc GatedRes): BM=32, 256t, 2 CTAs/SM exact FP16 TC (cos=0.999990!)
    //   n_down>272      (generic fallback) : BM=64, 512t native MXFP8 TC
    if (d->m > Q4_HC_TC_MAX_M && d->k == 8192) {
        const bool has_extra = (d->n_down > 256);
        if (!has_extra) {
            constexpr size_t smem_g = 2 * 32 * 64 * sizeof(half) + 2 * 256 * 64 + 2 * 256 * 2 + 32 * sizeof(float);  // 42,112 B
            const dim3 grid_g(static_cast<unsigned>((d->m + 31) >> 5), 1u, 1u);
            return launch_kernel(k_hc_mxfp8_down_act_prefill_gated_fp16, grid_g, dim3(256), smem_g, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                                 static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                                 static_cast<__nv_bfloat16*>(d->act),
                                 rinv_out, d->m, d->n_down, d->k, d->low, d->norm_dtype, d->eps, d->flags);
        }
        if (d->n_down <= 272) {
            constexpr size_t smem_2c = 2 * 32 * 64 + 2 * 32 * 2 + 2 * 272 * 64 + 2 * 272 * 2 + 32 * sizeof(float);  // 40,256 B
            const dim3 grid_2c(static_cast<unsigned>((d->m + 31) >> 5), 1u, 1u);
            return launch_kernel(k_hc_mxfp8_down_act_prefill_mxfp8_2cta, grid_2c, dim3(256), smem_2c, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                                 static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                                 static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                                 rinv_out, d->m, d->n_down, d->k, d->low, d->norm_dtype, d->eps, d->flags);
        }
        const int w_rows = 272;
        const size_t smem = static_cast<size_t>(2 * 64 * 64) + static_cast<size_t>(2 * 64 * 2) +
                            static_cast<size_t>(2 * w_rows * 64) + static_cast<size_t>(2 * w_rows * 2) +
                            static_cast<size_t>(64) * sizeof(float) +
                            static_cast<size_t>(2 * 64 * 16) * sizeof(float);
        const dim3 grid_fn(static_cast<unsigned>((d->m + 63) >> 6),
                           static_cast<unsigned>((d->n_down + w_rows - 1) / w_rows), 1);
        return launch_kernel(k_hc_mxfp8_down_act_prefill_fp16<true>, grid_fn, dim3(512), smem, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w,
                             static_cast<const uint8_t*>(d->w_down_fp8), static_cast<const uint8_t*>(d->w_down_sc),
                             static_cast<__nv_bfloat16*>(d->act), static_cast<__nv_bfloat16*>(d->inj),
                             rinv_out, d->m, d->n_down, d->k, d->low, d->norm_dtype, d->eps, d->flags);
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

    // Native Qwen4 GatedResidual path (flags & (1u << 16)):
    //   x_out[r, c] = 0.25f * sum_{s=0..3}(sigmoid(act[r] @ W_up[s*D + c]^T) * H[r, s, c] * rinv[r, s] * hc_norm_w[s*D + c])
    //   Uses d->h_out as optional float* rinv[m, 4] or static .bss g_hc_rinv written by q4_hc_mxfp8_down_act!
    if (d->flags & Q4_FLAG_HC_GATED_RESIDUAL) {
        if (!d->h_in || !d->hc_norm_w || d->k <= 0 || (d->k & 255)) return Q4_ERR_INVALID_ARG;
        const int d_stream = d->k >> 2;
        if (d->low > 256 || (d->low & 63)) return Q4_ERR_UNSUPPORTED;
        if (d->m > Q4_HC_RINV_MAX_M && !d->h_out) return Q4_ERR_INVALID_ARG;
        const float* rinv_in = static_cast<const float*>(d->h_out);
        if (d->m <= Q4_HC_TC_MAX_M && d->low == 256) {
            if (d->m >= 2 && d->m <= Q4_HC_SM_MAX_M) {
                const unsigned m_blks = (d->m <= 32) ? 1u : static_cast<unsigned>((d->m + 63) >> 6);
                const dim3 grid_gs(static_cast<unsigned>((d_stream + 15) >> 4), m_blks, 1u);
                auto launch_gs = [&](auto fn) {
                    return launch_kernel(fn, grid_gs, dim3(128), 0, stream, d->flags,
                                         static_cast<const __nv_bfloat16*>(d->act),
                                         static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w, rinv_in,
                                         static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                                         static_cast<__nv_bfloat16*>(d->x_out),
                                         d->m, d_stream, d->low, d->norm_dtype, d->flags);
                };
                if (d->m <= 8)  return launch_gs(k_hc_mxfp8_up_gated_small_m<8>);
                if (d->m <= 16) return launch_gs(k_hc_mxfp8_up_gated_small_m<16>);
                if (d->m <= 32) return launch_gs(k_hc_mxfp8_up_gated_small_m<32>);
                return launch_gs(k_hc_mxfp8_up_gated_small_m<64>);
            }
            const int m_blks = (d->m <= 8) ? 1 : ((d->m + 15) >> 4);
            const dim3 grid_g(static_cast<unsigned>((d_stream + 7) >> 3), static_cast<unsigned>(m_blks), 1);
            auto launch_g = [&](auto fn) {
                return launch_kernel(fn, grid_g, dim3(128), 0, stream, d->flags,
                                     static_cast<const __nv_bfloat16*>(d->act),
                                     static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w, rinv_in,
                                     static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                                     static_cast<__nv_bfloat16*>(d->x_out),
                                     d->m, d_stream, d->low, d->norm_dtype, d->flags);
            };
            if (d->m == 1) return launch_g(k_hc_mxfp8_up_gated_tc<1>);
            if (d->m <= 8) return launch_g(k_hc_mxfp8_up_gated_tc<8>);
            return launch_g(k_hc_mxfp8_up_gated_tc<16>);
        }
        constexpr size_t smem_up = 64 * 256 * sizeof(half) + 2 * 128 * 64 + 2 * 128 * 2;  // 49,664 B (2 CTAs/SM!)
        const int grid_m = (d->m + 63) >> 6;
        const int grid_n = (d_stream + 127) >> 7;
        const dim3 grid_gp(static_cast<unsigned>(grid_m * grid_n), 1, 1);
        return launch_kernel(k_hc_mxfp8_up_gated_prefill_fp16, grid_gp, dim3(256), smem_up, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->act),
                             static_cast<const __nv_bfloat16*>(d->h_in), d->hc_norm_w, rinv_in,
                             static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                             static_cast<__nv_bfloat16*>(d->x_out),
                             d->m, d_stream, d->low, d->norm_dtype, d->flags);
    }

    // Wide 64x128 2-stage cp.async exact FP16 Tensor Core path for prefill M > 256 (up to M=16K+, 0 E4M3 act quant!)
    if (d->m > Q4_HC_TC_MAX_M && d->low <= 256 && (d->low & 63) == 0) {
        constexpr size_t smem_up = 64 * 256 * sizeof(half) + 2 * 128 * 64 + 2 * 128 * 2;  // 49,664 B
        const int grid_m = (d->m + 63) >> 6;
        const int grid_n = (d->n_up + 127) >> 7;
        const dim3 grid_mma(static_cast<unsigned>(grid_m * grid_n), 1, 1);
        return launch_kernel(k_hc_mxfp8_up_mix_prefill_fp16, grid_mma, dim3(256), smem_up, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                             static_cast<const __nv_bfloat16*>(d->h_in),
                             static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                             static_cast<__nv_bfloat16*>(d->x_out),
                             d->m, d->n_up, d->low, d->k, d->flags);
    }

    // Unified bit-exact FP16 Tensor Core path for M=1..256 (0-ULP [ROW0-INV]!):
    //   M=1     : 128t (4 warps = 2 N-groups x 2 K-halves = 10.67 warps/SM, 2 uint4/lane!)
    //   M=2..256:  64t (2 warps = 2 N-groups x 1 K-chunk, parallel M-blocks via grid.y, 1 barrier!)
    if (d->m <= Q4_HC_TC_MAX_M && d->low == 256) {
        if ((d->m >= 2 && d->m <= 8) || (d->m >= 17 && d->m <= Q4_HC_SM_MAX_M)) {
            const unsigned m_blks = (d->m <= 32) ? 1u : static_cast<unsigned>((d->m + 63) >> 6);
            const dim3 grid_us(static_cast<unsigned>((d->n_up + 15) >> 4), m_blks, 1u);
            auto launch_us = [&](auto fn) {
                return launch_kernel(fn, grid_us, dim3(64), 0, stream, d->flags,
                                     static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                                     static_cast<const __nv_bfloat16*>(d->h_in),
                                     static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                                     static_cast<__nv_bfloat16*>(d->x_out),
                                     d->m, d->n_up, d->low, d->k, d->flags);
            };
            if (d->m <= 8)  return launch_us(k_hc_mxfp8_up_mix_small_m<8>);
            if (d->m <= 32) return launch_us(k_hc_mxfp8_up_mix_small_m<32>);
            return launch_us(k_hc_mxfp8_up_mix_small_m<64>);
        }
        const int m_blks = (d->m <= 8) ? 1 : ((d->m + 15) >> 4);
        const dim3 grid_tc(static_cast<unsigned>((d->n_up + 15) >> 4), static_cast<unsigned>(m_blks), 1);
        const dim3 blk_tc((d->m == 1) ? 128u : 64u, 1, 1);
        auto launch_tc = [&](auto fn) {
            return launch_kernel(fn, grid_tc, blk_tc, 0, stream, d->flags,
                                 static_cast<const __nv_bfloat16*>(d->act), static_cast<const __nv_bfloat16*>(d->inj),
                                 static_cast<const __nv_bfloat16*>(d->h_in),
                                 static_cast<const uint8_t*>(d->w_up_fp8), static_cast<const uint8_t*>(d->w_up_sc),
                                 static_cast<__nv_bfloat16*>(d->x_out),
                                 d->m, d->n_up, d->low, d->k, d->flags);
        };
        if (d->m == 1) return launch_tc(k_hc_mxfp8_up_mix_tc<1>);
        if (d->m <= 8) return launch_tc(k_hc_mxfp8_up_mix_tc<8>);
        return launch_tc(k_hc_mxfp8_up_mix_tc<16>);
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
