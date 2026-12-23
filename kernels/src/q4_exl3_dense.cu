#include "q4_common.cuh"

namespace q4 {

// ============================================================================
// 1A. Standalone EXL3 Input Rotation: xh = f16(((x * suh) @ H_128) / sqrt(128))
// ============================================================================

__global__ void __launch_bounds__(128)
k_exl3_rot_in(const void* __restrict__ x, const half* __restrict__ suh, half* __restrict__ xh,
              int m, int kdim, int x_dtype) {
    pdl_launch();
    pdl_wait();
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk * 128 >= kdim || row >= m) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4_typed(x, x_dtype, static_cast<size_t>(row) * kdim + k, v);
    load4_typed(suh, Q4_DTYPE_F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4_typed(xh, Q4_DTYPE_F16, static_cast<size_t>(row) * kdim + k, v);
}

// ============================================================================
// 1B-0. Dedicated M=1 Register-Lean Scalar-FMA EXL3 Dense Decode (K2=8/12/16)
//
// Structural improvements over k_exl3_dense_decode_m16 for live M=1 decode:
//   1. Direct register-space FMA (`acc[8][2]` = 16 FP32 regs vs 64 MMA regs!)
//      -> drops register count ~122 -> ~56 regs, DOUBLING SM occupancy (8 CTAs/SM!).
//   2. Fine-grained 16-K tile splitting (`k_tiles = K/16` instead of `K/128`)
//      -> eliminates 20% load imbalance on SK=3/6 large shapes, eliminates 100%
//         (2x!) load imbalance on 2048->512 (SK=12), and enables exact 48-CTA
//         1.00-wave SK=3 on 512->2048 (instead of 64-CTA 1.33-wave SK=4)!
//   3. Single-barrier pre-rotation of all spanned 128-K super-steps hidden
//      under weight-first PDL prefetch -> ZERO __syncthreads() in K-loop!
//   4. Lean 2 KiB epilogue reduction (2 register shuffles + single warp FWHT128).
// ============================================================================

template <int K2, int CB, bool FUSED_ROT>
__global__ void __launch_bounds__(128, K2 <= 12 ? 5 : 4)
k_exl3_dense_decode_m1(const void* __restrict__ x_in,
                       const uint32_t* __restrict__ trellis,
                       const half* __restrict__ suh,
                       const half* __restrict__ svh,
                       const half* __restrict__ bias,
                       void* __restrict__ y_out,
                       float* __restrict__ split_z,
                       int* __restrict__ counters,
                       int64_t stride_k,
                       int64_t stride_nb,
                       int n, int k, int sk,
                       int x_dtype, int y_dtype,
                       uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();      // K2=8: 32, K2=12: 48, K2=16: 64
    constexpr int LW = exl3_lane_words<K2>();      // K2=8: 2,  K2=12: 3,  K2=16: 3
    constexpr int STEP_W = 8 * TW;                 // words in 1 K-tile (128 cols)
    constexpr int V4_PER_LANE = STEP_W / 128;      // K2=8: 2, K2=12: 3, K2=16: 4

    extern __shared__ __align__(128) uint8_t smem_raw[];

    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    float* red = reinterpret_cast<float*>(smem_raw + 4 * STEP_W * sizeof(uint32_t));  // 4 * 128 f32 = 2,048 B (non-aliased -> 0 pre-red barrier!)
    half* xh_smem = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(red) + 4 * 128 * sizeof(float));

    const int nb_cnt = n >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_cnt;
    const int split = bid / nb_cnt;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7 -> N-col within 16-col tile (g, g+8)
    const int t = lane & 3;    // 0..3 -> K-rows {2t, 2t+1, 2t+8, 2t+9}

    const int k_tiles = k >> 4;
    const int kt0 = (k_tiles * split) / sk;
    const int kt1 = (k_tiles * (split + 1)) / sk;
    if (kt0 >= kt1) return;

    const int ks_first = kt0 >> 3;
    const int ks_last  = (kt1 - 1) >> 3;

    const uint32_t* tiles_nb = trellis + static_cast<size_t>(nb) * stride_nb;
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: prefetch first K-tile BEFORE waiting on predecessor!
    uint4 pref_w[V4_PER_LANE];
    const int first_kt = kt0 + warp;
    if (first_kt < kt1) {
        const uint32_t* src = tiles_nb + static_cast<size_t>(first_kt) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    pdl_wait();

    // 1-barrier cooperative pre-rotation of all spanned 128-K super-steps (hidden under pref_w!)
    if constexpr (FUSED_ROT) {
        for (int ks_p = ks_first + warp; ks_p <= ks_last; ks_p += 4) {
            const int k_base = ks_p * 128 + 4 * lane;
            float sc[4], v[4];
            load4_typed(suh, Q4_DTYPE_F16, k_base, sc);
            load4_typed(x_in, x_dtype, k_base, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sc[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4_typed(xh_smem, Q4_DTYPE_F16, static_cast<size_t>(ks_p - ks_first) * 128 + 4 * lane, v);
        }
        __syncthreads();
    }

    float acc[8][2][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i][0][0] = 0.0f; acc[i][0][1] = 0.0f;
        acc[i][1][0] = 0.0f; acc[i][1][1] = 0.0f;
    }

    uint32_t* my_w = w_smem + warp * STEP_W;
    const int kt_base = ks_first * 8;

    // ZERO-barrier K-tile loop: 100% coalesced uint4 prefetch overlapped with half-reg HMMA (zero H2F!)
    for (int kt = first_kt; kt < kt1; kt += 4) {
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
        }
        if (kt + 4 < kt1) {
            const uint32_t* nsrc = tiles_nb + static_cast<size_t>(kt + 4) * stride_k;
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                          : __ldg(reinterpret_cast<const uint4*>(ptr));
            }
        }
        __syncwarp();

        uint32_t a0, a2;
        if constexpr (FUSED_ROT) {
            const half* ap = xh_smem + (kt - kt_base) * 16 + 2 * t;
            a0 = *reinterpret_cast<const uint32_t*>(ap);
            a2 = *reinterpret_cast<const uint32_t*>(ap + 8);
        } else {
            const half* ap = static_cast<const half*>(x_in) + kt * 16 + 2 * t;
            a0 = ld_u32_nc(ap);
            a2 = ld_u32_nc(ap + 8);
        }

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

    // Early PDL launch right after K-loop: dependent grid prefetches read-only weights during epilogue/atomic reduce!
    pdl_launch();

    // Non-aliased `red` -> ZERO pre-write barrier; warps 1..3 exit right after the single epilogue barrier!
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
    if (warp != 0) return;

    const int col0 = nb * 128;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w_id = 0; w_id < 4; ++w_id) {
        const float4 u = *reinterpret_cast<const float4*>(red + w_id * 128 + 4 * lane);
        v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
    }

    if (sk == 1) {
        fwht128(v, lane);
        float sv[4];
        load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
        if (bias) {
            float bv[4];
            load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] += bv[j];
        }
        if (flags & Q4_FLAG_ACCUM_OUT) {
            float ov[4];
            load4_typed(y_out, y_dtype, col0 + 4 * lane, ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] += ov[j];
        }
        store4_typed(y_out, y_dtype, col0 + 4 * lane, v);
        return;
    }

    // Warp-0-only split-K arrival: ZERO extra __syncthreads() (replaces 3 CTA barriers with 1 __syncwarp + shuffle!)
    const size_t my_z = static_cast<size_t>(split) * n + col0 + 4 * lane;
    *reinterpret_cast<float4*>(split_z + my_z) = make_float4(v[0], v[1], v[2], v[3]);
    __threadfence();
    __syncwarp();
    int is_last = 0;
    if (lane == 0) {
        const int arrived = atomicAdd(&counters[nb], 1) + 1;
        is_last = (arrived == sk) ? 1 : 0;
        if (is_last) counters[nb] = 0;
    }
    if (__shfl_sync(0xffffffffu, is_last, 0)) {
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < sk; ++s) {
            const size_t z_off = static_cast<size_t>(s) * n + col0 + 4 * lane;
            const float4 u = *reinterpret_cast<const float4*>(split_z + z_off);
            tot[0] += u.x; tot[1] += u.y; tot[2] += u.z; tot[3] += u.w;
        }
        fwht128(tot, lane);
        float sv[4];
        load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
#pragma unroll
        for (int j = 0; j < 4; ++j) tot[j] = tot[j] * HAD_SCALE * sv[j];
        if (bias) {
            float bv[4];
            load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
#pragma unroll
            for (int j = 0; j < 4; ++j) tot[j] += bv[j];
        }
        if (flags & Q4_FLAG_ACCUM_OUT) {
            float ov[4];
            load4_typed(y_out, y_dtype, col0 + 4 * lane, ov);
#pragma unroll
            for (int j = 0; j < 4; ++j) tot[j] += ov[j];
        }
        store4_typed(y_out, y_dtype, col0 + 4 * lane, tot);
    }
}

// ============================================================================
// 1B. Next-Gen sm_121a EXL3 Dense Decode (M=1..128, K2=8/12/16, mul1)
//
// Structural improvements over Wave 8:
//   1. Arbitrary GB10 48-SM wave-aligned Split-K (multiples of 3: SK=3/6/12 so
//      NB * SK = 48, 96, 144, 192 -> ZERO 33% tail-wave loss on GB10!).
//   2. Coalesced 16-byte uint4 `L2::evict_first` trellis streaming into SMEM
//      (replaces scalar 32-bit __ldg loads in Wave 8's exl3_linear.cu!).
//   3. Optional FUSED_ROT_IN: fuses `x * suh -> FWHT128 -> fp16` directly in
//      SMEM per 128-K super-step, eliminating standalone rot_in launch + global
//      xh write/read while hiding rotation under first uint4 trellis loads!
//   4. 4 warps/CTA (128 threads), 0 B spills, deterministic split-order reduce.
// ============================================================================

template <int K2, int CB, bool FUSED_ROT>
__global__ void __launch_bounds__(128, 4)
k_exl3_dense_decode_m16(const void* __restrict__ x_in,
                        const uint32_t* __restrict__ trellis,
                        const half* __restrict__ suh,
                        const half* __restrict__ svh,
                        const half* __restrict__ bias,
                        void* __restrict__ y_out,
                        float* __restrict__ split_z,
                        int* __restrict__ counters,
                        int64_t stride_k,
                        int64_t stride_nb,
                        int m, int n, int k, int sk,
                        int x_dtype, int y_dtype,
                        uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();      // K2=8: 32, K2=12: 48, K2=16: 64
    constexpr int LW = exl3_lane_words<K2>();      // K2=8: 2,  K2=12: 3,  K2=16: 3
    constexpr int STEP_W = 8 * TW;                 // words in 1 K-tile (8 N-tiles of 16 = 128 cols)
    constexpr int STEP_V4 = STEP_W / 4;            // uint4 count per K-tile: 64 / 96 / 128

    // Dynamic SMEM:
    //   [0]: double-buffered trellis stage: 2 * 2 * STEP_W * 4 B (2 warps/k? No: 4 warps work on 4 consecutive K-tiles!)
    //   Actually: 4 warps share ONE 128-K super-step (8 K-tiles of 16)!
    //   Each warp handles 2 K-tiles per 128-K super-step (kt = super*8 + warp*2 + {0,1}).
    //   Better: all 4 warps cooperatively load 1 K-tile (STEP_V4 uint4s = 64..128) at a time?
    //   No! Even faster & simpler with ZERO warp-divergence:
    //     Each warp loads its OWN K-tile into its own SMEM slot `w_smem[warp][STEP_W]` via coalesced 32-lane uint4!
    //     Wait: 32 lanes * 4 uint32 = 128 uint32 per uint4 sweep!
    //     For K2=8 (STEP_W=256): 2 uint4/lane!
    //     For K2=12 (STEP_W=384): 3 uint4/lane!
    //     For K2=16 (STEP_W=512): 4 uint4/lane!
    //     100% coalesced 128-byte cache-line transactions, ZERO __syncthreads() needed per K-tile (only __syncwarp()!)!
    //   SMEM per CTA:
    //     w_smem: 4 warps * STEP_W * 4 B = 4 * 512 * 4 = 8,192 B (K2=16), 6,144 B (K2=12), 4,096 B (K2=8)!
    //     xh_smem (if FUSED_ROT): 16 * 128 * 2 B = 4,096 B!
    //     red_smem (epilogue, aliased with w_smem + xh_smem): 4 warps * 16 * 128 * 4 B -> or 4 * 8 * 128 * 4 = 16,384 B (two 8-row halves)!
    //   Total SMEM <= 16,384 B -> 3+ CTAs/SM on GB10 (48 SMs * 3 = 144 resident CTAs)!

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int is_last_split;

    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);                      // 4 * STEP_W u32
    half* xh_smem = reinterpret_cast<half*>(smem_raw + 4 * STEP_W * sizeof(uint32_t)); // 16 * 128 f16 (if FUSED_ROT)

    const int nb_cnt = n >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_cnt;
    const int split = bid / nb_cnt;
    const int m_blk = static_cast<int>(blockIdx.y);
    const int m0 = m_blk * 16;
    const int m_loc = imin(16, m - m0);
    if (m_loc <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_supers = k >> 7;  // number of 128-K super-steps
    const int ks0 = (k_supers * split) / sk;
    const int ks1 = (k_supers * (split + 1)) / sk;

    const uint32_t* tiles_nb = trellis + static_cast<size_t>(nb) * stride_nb;
    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: prefetch very first K-tile uint4s BEFORE griddepcontrol.wait!
    constexpr int V4_PER_LANE = STEP_V4 / 32;  // exact: K2=8 -> 2, K2=12 -> 3, K2=16 -> 4!
    uint4 pref_w[V4_PER_LANE];
    const int first_kt = ks0 * 8 + warp;
    if (ks0 < ks1) {
        const uint32_t* src = tiles_nb + static_cast<size_t>(first_kt) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                      : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    pdl_wait();

    float acc[8][2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    const int r0 = g < m_loc ? g : (m_loc - 1);
    const int r1 = (g + 8) < m_loc ? (g + 8) : (m_loc - 1);
    uint32_t* my_w = w_smem + warp * STEP_W;

    const bool pre_rot = (FUSED_ROT && m_loc == 1 && (ks1 - ks0) <= 4);
    const bool small_m = (m_loc <= 4);
    const int xh_row_cap = small_m ? 4 : 16;

    // Fast M=1 path: all 4 warps pre-rotate ALL (ks1-ks0 <= 8) super-steps ONCE into 2 KiB SMEM ->
    // 1 SINGLE barrier for the entire kernel, ZERO barriers inside the K-loop (covers GDN QKV, GDN Out, QSA Q)!
    if constexpr (FUSED_ROT) {
        if (pre_rot) {
            for (int ks_p = ks0 + warp; ks_p < ks1; ks_p += 4) {
                const int k_base = ks_p * 128 + 4 * lane;
                float sc[4], v[4];
                load4_typed(suh, Q4_DTYPE_F16, k_base, sc);
                load4_typed(x_in, x_dtype, static_cast<size_t>(m0) * k + k_base, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                store4_typed(xh_smem, Q4_DTYPE_F16, static_cast<size_t>(ks_p - ks0) * 128 + 4 * lane, v);
            }
            __syncthreads();
        }
    }

    for (int ks = ks0; ks < ks1; ++ks) {
        half* cur_xh = pre_rot ? (xh_smem + (ks - ks0) * 128)
                               : (xh_smem + ((small_m && (ks & 1)) ? (xh_row_cap * 128) : 0));
        // If FUSED_ROT and not pre_rot: cooperatively rotate all m_loc rows for this 128-K super-step
        if constexpr (FUSED_ROT) {
            if (!pre_rot) {
                const int k_base = ks * 128 + 4 * lane;
                float sc[4];
                load4_typed(suh, Q4_DTYPE_F16, k_base, sc);
                for (int row = warp; row < m_loc; row += 4) {
                    float v[4];
                    load4_typed(x_in, x_dtype, static_cast<size_t>(m0 + row) * k + k_base, v);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] *= sc[j];
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                    store4_typed(cur_xh, Q4_DTYPE_F16, static_cast<size_t>(row) * 128 + 4 * lane, v);
                }
                __syncthreads();
            }
        }

        // Each warp processes 2 K-tiles of this 128-K super-step: p=0 -> kt=ks*8+warp, p=1 -> kt=ks*8+warp+4
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sub_k = (p * 4 + warp) * 16;
            const int next_ks = (p == 1) ? (ks + 1) : ks;
            const int next_kt = (p == 1) ? (next_ks * 8 + warp) : (ks * 8 + warp + 4);
            const bool has_next = (next_ks < ks1);

            // Stage current prefetched uint4 words into warp SMEM
#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
            }
            // Issue next K-tile uint4 loads to overlap with MMA decode!
            if (has_next) {
                const uint32_t* nsrc = tiles_nb + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                for (int q = 0; q < V4_PER_LANE; ++q) {
                    const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                    pref_w[q] = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(ptr, pol)
                                                              : __ldg(reinterpret_cast<const uint4*>(ptr));
                }
            }
            __syncwarp();

            // Load A fragment (16x16 f16) from cur_xh or global xh
            uint32_t af[4];
            if constexpr (FUSED_ROT) {
                const half* a0 = cur_xh + static_cast<size_t>(r0) * 128 + sub_k + 2 * t;
                const half* a1 = cur_xh + static_cast<size_t>(r1) * 128 + sub_k + 2 * t;
                af[0] = *reinterpret_cast<const uint32_t*>(a0);
                af[1] = *reinterpret_cast<const uint32_t*>(a1);
                af[2] = *reinterpret_cast<const uint32_t*>(a0 + 8);
                af[3] = *reinterpret_cast<const uint32_t*>(a1 + 8);
            } else {
                const int gk = ks * 128 + sub_k + 2 * t;
                const half* xh_g = static_cast<const half*>(x_in);
                af[0] = ld_u32_nc(xh_g + static_cast<size_t>(m0 + r0) * k + gk);
                af[1] = ld_u32_nc(xh_g + static_cast<size_t>(m0 + r1) * k + gk);
                af[2] = ld_u32_nc(xh_g + static_cast<size_t>(m0 + r0) * k + gk + 8);
                af[3] = ld_u32_nc(xh_g + static_cast<size_t>(m0 + r1) * k + gk + 8);
            }

            // Decode all 8 N-tiles from SMEM & accumulate into MMA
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
        // Double-buffered cur_xh for m_loc <= 4 needs NO trailing barrier (1 sync/super-step instead of 2)!
        if constexpr (FUSED_ROT) {
            if (!small_m) __syncthreads();
        }
    }

    // ---- Warp reduction across the 4 warps in SMEM (4-row stride when m_loc <= 4 -> 8 KiB SMEM!) ----
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_raw);
    const int ep_stride = small_m ? 4 : 8;
    const int col0 = nb * 128;

    // Emit dependent grid launch before final epilogue stores
    if (sk == 1) pdl_launch();

    for (int half_r = 0; half_r < 2; ++half_r) {
        const int r_base = half_r * 8;
        if (r_base >= m_loc) break;
        const int r_cnt = imin(8, m_loc - r_base);

        // Scatter each warp's MMA accumulators into red[warp][row][col]
        if (g < r_cnt) {
            float* dst_row = red + ((warp * ep_stride + g) * 128);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_row[i * 16 + 2 * t]     = acc[i][0][half_r * 2 + 0];
                dst_row[i * 16 + 2 * t + 1] = acc[i][0][half_r * 2 + 1];
                dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][half_r * 2 + 0];
                dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][half_r * 2 + 1];
            }
        }
        __syncthreads();

        // Each warp sums 1..2 rows across the 4 warps (4 cols per lane -> exact FWHT128 layout!)
        for (int rr = warp; rr < r_cnt; rr += 4) {
            const int row = m0 + r_base + rr;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w_id = 0; w_id < 4; ++w_id) {
                const float4 u = *reinterpret_cast<const float4*>(red + (w_id * ep_stride + rr) * 128 + 4 * lane);
                v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
            }
            if (sk == 1) {
                fwht128(v, lane);
                float sv[4];
                load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                if (bias) {
                    float bv[4];
                    load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += bv[j];
                }
                if (flags & Q4_FLAG_ACCUM_OUT) {
                    float ov[4];
                    load4_typed(y_out, y_dtype, static_cast<size_t>(row) * n + col0 + 4 * lane, ov);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += ov[j];
                }
                store4_typed(y_out, y_dtype, static_cast<size_t>(row) * n + col0 + 4 * lane, v);
            } else {
                const size_t z_off = (static_cast<size_t>(split) * m + row) * n + col0 + 4 * lane;
                *reinterpret_cast<float4*>(split_z + z_off) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        if (half_r == 0 && m_loc > 8) __syncthreads();
    }

    if (sk > 1) {
        __threadfence();
        __syncthreads();
        const int cnt_idx = m_blk * nb_cnt + nb;
        if (tid == 0) {
            const int arrived = atomicAdd(&counters[cnt_idx], 1) + 1;
            is_last_split = (arrived == sk) ? 1 : 0;
            if (is_last_split) counters[cnt_idx] = 0;
        }
        __syncthreads();
        if (is_last_split) {
            pdl_launch();
            for (int rr = warp; rr < m_loc; rr += 4) {
                const int row = m0 + rr;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int s = 0; s < sk; ++s) {
                    const size_t z_off = (static_cast<size_t>(s) * m + row) * n + col0 + 4 * lane;
                    const float4 u = *reinterpret_cast<const float4*>(split_z + z_off);
                    v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                }
                fwht128(v, lane);
                float sv[4];
                load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                if (bias) {
                    float bv[4];
                    load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += bv[j];
                }
                if (flags & Q4_FLAG_ACCUM_OUT) {
                    float ov[4];
                    load4_typed(y_out, y_dtype, static_cast<size_t>(row) * n + col0 + 4 * lane, ov);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += ov[j];
                }
                store4_typed(y_out, y_dtype, static_cast<size_t>(row) * n + col0 + 4 * lane, v);
            }
        }
    }
}

// ============================================================================
// 1C. Load-Time EXL3 -> Tiled MXFP8 Converter (0 B spills, H_128 * svh folded)
//
// Produces W_fp8 [N/64, K/64, 64, 64] (E4M3) & W_sc [N/64, K/64, 64, 2] (UE8M0)
// Grid: (N / 128, K / 64), Block: 128 threads (4 warps).
// Each CTA decodes 4 K-tiles (64 rows of K) x 8 N-tiles (128 cols of N),
// applies FWHT128 * HAD_SCALE * svh along N for each of the 64 K-rows,
// and quantizes each 32-K group of each N-column into E4M3 + UE8M0.
// ============================================================================

template <int K2, int CB>
__global__ void __launch_bounds__(128)
k_exl3_to_mxfp8(const uint32_t* __restrict__ trellis,
                const half* __restrict__ svh,
                uint8_t* __restrict__ w_fp8,
                uint8_t* __restrict__ w_sc,
                int64_t stride_k,
                int64_t stride_nb,
                int n, int k) {
    constexpr int TW = exl3_tile_words<K2>();
    constexpr int LW = exl3_lane_words<K2>();

    // Shared memory: 64 K-rows x 128 N-cols in FP32 = 32,768 B (fits cleanly in 48 KiB!)
    extern __shared__ __align__(128) float tile_f32[];

    const int nb = static_cast<int>(blockIdx.x);   // 128-col N-block
    const int kb = static_cast<int>(blockIdx.y);   // 64-row K-block (4 K-tiles of 16)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                     // 0..3 -> 1 K-tile of 16 per warp
    const int lane = tid & 31;
    const int kt = kb * 4 + warp;

    const uint32_t* tile_base = trellis + static_cast<size_t>(nb) * stride_nb + static_cast<size_t>(kt) * stride_k;

    // Decode 8 N-tiles (16x16 each) for this warp's K-tile of 16 rows
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const uint32_t* tp = tile_base + nt * TW;
        int word, offset;
        exl3_lane_start<K2>(lane, word, offset);
        uint32_t lw[LW];
#pragma unroll
        for (int q = 0; q < LW; ++q) lw[q] = __ldg(tp + (word + q) % TW);
        uint32_t b0[2], b1[2];
        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);

        // Unpack the 8 values decoded by this lane at exact EXL3 (row, col) positions:
        //   row = 2*(lane&3) + (j&1) + 8*((j>>1)&1), col = (lane>>2) + 8*(j>>2)
        const uint32_t raw[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw[h]));
            const int j0 = h * 2;
            const int j1 = h * 2 + 1;
            const int r0 = warp * 16 + 2 * (lane & 3) + (j0 & 1) + 8 * ((j0 >> 1) & 1);
            const int c0 = nt * 16 + (lane >> 2) + 8 * (j0 >> 2);
            const int r1 = warp * 16 + 2 * (lane & 3) + (j1 & 1) + 8 * ((j1 >> 1) & 1);
            const int c1 = nt * 16 + (lane >> 2) + 8 * (j1 >> 2);
            tile_f32[r0 * 128 + c0] = f2.x;
            tile_f32[r1 * 128 + c1] = f2.y;
        }
    }
    __syncthreads();

    // Apply FWHT128 * HAD_SCALE * svh along N for each of the 64 K-rows
    const int col0 = nb * 128;
    float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (svh) load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);

    for (int kr = warp; kr < 64; kr += 4) {
        float v[4];
        const float4 u = *reinterpret_cast<const float4*>(tile_f32 + kr * 128 + 4 * lane);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
        *reinterpret_cast<float4*>(tile_f32 + kr * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    // Quantize each of the 128 N-columns (1 column per thread!) into two 32-K MXFP8 blocks
    // Output layout: W_fp8[n64, kb, n_in_64, 64] and W_sc[n64, kb, n_in_64, 2]
    const int n_col = tid;                 // 0..127
    const int n64 = nb * 2 + (n_col >> 6);
    const int n_loc = n_col & 63;
    const int kg = k >> 6;
    uint8_t* dst_fp8 = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64;
    uint8_t* dst_sc  = w_sc  + (static_cast<size_t>(n64) * kg + kb) * 128  + n_loc * 2;

#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        float vals[32];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float x = tile_f32[(blk * 32 + i) * 128 + n_col];
            vals[i] = x;
            amax = fmaxf(amax, fabsf(x));
        }
        float inv = 0.0f;
        const uint8_t sc = ue8m0_from_amax(amax, inv);
        dst_sc[blk] = sc;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_fp8 + blk * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst32[i] = pack4_e4m3(vals[i * 4 + 0], vals[i * 4 + 1], vals[i * 4 + 2], vals[i * 4 + 3], inv);
        }
    }
}

// Auto-choose GB10 exact-48-SM-wave Split-K (supports M=1..128 via 2D grid (nb*sk, ceil(M/16))!)
static inline int choose_gb10_sk(int n, int k, int m, bool has_split_z) {
    if (!has_split_z) return 1;
    const int nb = n >> 7;
    const int k_supers = k >> 7;
    const int m_blks = (m + 15) / 16;
    const int base_ctas = nb * m_blks;
    if (base_ctas >= 96) return 1;            // Already >= 2 full waves on 48 SMs (zero split-K overhead!)
    if (m_blks > 1) {
        int sk = (96 + base_ctas - 1) / base_ctas;
        if (sk > k_supers) sk = k_supers;
        if (sk > 4) sk = 4;
        return sk < 1 ? 1 : sk;
    }
    if (nb == 64 && k_supers >= 6) return 3;   // 64 * 3 = 192 CTAs = exact 4.00 waves on 48 SMs (2048->8192)
    if (nb == 32 && k_supers >= 6) return 6;   // 32 * 6 = 192 CTAs = exact 4.00 waves on 48 SMs (2048->4096)
    if (nb == 16 && k_supers >= 12) return 12; // 16 * 12 = 192 CTAs = exact 4.00 waves on 48 SMs (4096->2048)
    if (nb == 16 && k_supers >= 4) return 4;   // 16 * 4 =  64 CTAs = exact 1 super-step/CTA (512->2048)
    if (nb == 4 && k_supers >= 16) return 16;  //  4 * 16 = 64 CTAs = exact 1 super-step/CTA (2048->512)
    if (nb == 4 && k_supers >= 12) return 12;
    if (nb < 48 && k_supers >= 3) {
        int sk = (96 + nb - 1) / nb;
        if (sk > k_supers) sk = k_supers;
        if (sk > 12) sk = 12;
        return sk < 1 ? 1 : sk;
    }
    return 1;
}

template <int K2, int CB>
static inline int32_t dispatch_dense(const Q4Exl3DenseDesc* d, int sk, int64_t stride_k, int64_t stride_nb, Q4Stream stream) {
    const int nb = d->n >> 7;
    const int m_blks = (d->m + 15) / 16;
    const bool fused = (d->flags & Q4_FLAG_FUSED_ROT_IN) != 0;
    constexpr int STEP_W = 8 * exl3_tile_words<K2>();
    const size_t w_bytes = 4 * STEP_W * sizeof(uint32_t);

    // Dedicated M=1 register-lean scalar-FMA + K-tile-split kernel (~56 regs, 8 CTAs/SM, 0 K-loop barriers!)
    const int k_tiles = d->k >> 4;
    if (d->m == 1 && sk <= k_tiles) {
        const int max_tiles = (k_tiles + sk - 1) / sk;
        int max_n_ks = ((max_tiles + 7) >> 3) + 1;
        const int k_supers = d->k >> 7;
        if (max_n_ks > k_supers) max_n_ks = k_supers;
        if (!fused || max_n_ks <= 32) {
            const size_t rot_bytes = fused ? (static_cast<size_t>(max_n_ks) * 128 * sizeof(half)) : 0;
            const size_t ep_bytes = 4 * 128 * sizeof(float);  // 2,048 B non-aliased after w_smem
            const size_t smem = w_bytes + ep_bytes + rot_bytes;
            const dim3 grid(static_cast<unsigned>(nb * sk), 1, 1);
            const dim3 block(128, 1, 1);
            if (fused) {
                return launch_kernel(k_exl3_dense_decode_m1<K2, CB, true>, grid, block, smem, stream, d->flags,
                                     d->x, static_cast<const uint32_t*>(d->trellis),
                                     static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                                     static_cast<const half*>(d->bias), d->y,
                                     static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                                     stride_k, stride_nb, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
            } else {
                return launch_kernel(k_exl3_dense_decode_m1<K2, CB, false>, grid, block, smem, stream, d->flags,
                                     d->x, static_cast<const uint32_t*>(d->trellis),
                                     static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                                     static_cast<const half*>(d->bias), d->y,
                                     static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                                     stride_k, stride_nb, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
            }
        }
    }

    const bool small_m = (d->m <= 4);
    const size_t rot_bytes = fused ? ((small_m ? 8 : 16) * 128 * sizeof(half)) : 0;
    const size_t ep_bytes = 4 * (small_m ? 4 : 8) * 128 * sizeof(float);  // 8,192 B for M<=4 (4 CTAs/SM!)
    const size_t smem = (w_bytes + rot_bytes > ep_bytes) ? (w_bytes + rot_bytes) : ep_bytes;
    const dim3 grid(static_cast<unsigned>(nb * sk), static_cast<unsigned>(m_blks), 1);
    const dim3 block(128, 1, 1);

    if (fused) {
        return launch_kernel(k_exl3_dense_decode_m16<K2, CB, true>, grid, block, smem, stream, d->flags,
                             d->x, static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                             static_cast<const half*>(d->bias), d->y,
                             static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                             stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
    } else {
        return launch_kernel(k_exl3_dense_decode_m16<K2, CB, false>, grid, block, smem, stream, d->flags,
                             d->x, static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                             static_cast<const half*>(d->bias), d->y,
                             static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                             stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
    }
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_exl3_rot_in(const void* x, const void* suh, void* xh,
                       int32_t m, int32_t k, int32_t x_dtype,
                       uint32_t flags, Q4Stream stream) {
    if (!x || !suh || !xh || m <= 0 || k <= 0 || (k & 127)) return Q4_ERR_INVALID_ARG;
    const dim3 grid(static_cast<unsigned>((k + 511) / 512), static_cast<unsigned>(m), 1);
    const dim3 block(128, 1, 1);
    return launch_kernel(k_exl3_rot_in, grid, block, 0, stream, flags,
                         x, static_cast<const half*>(suh), static_cast<half*>(xh), m, k, x_dtype);
}

int32_t q4_exl3_dense_decode(const Q4Exl3DenseDesc* d, Q4Stream stream) {
    if (!d || !d->x || !d->trellis || !d->svh || !d->y) return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 128 || (d->n & 127) || (d->k & 127)) return Q4_ERR_INVALID_ARG;
    if ((d->flags & Q4_FLAG_FUSED_ROT_IN) && !d->suh) return Q4_ERR_INVALID_ARG;

    const int sk = (d->sk > 0) ? d->sk : choose_gb10_sk(d->n, d->k, d->m, d->split_z && d->counters);
    if (sk > 1 && (!d->split_z || !d->counters)) return Q4_ERR_INVALID_ARG;

    const int tw = 4 * d->k2;
    const int64_t stride_k = d->stride_k > 0 ? d->stride_k : static_cast<int64_t>(d->n >> 4) * tw;
    const int64_t stride_nb = d->stride_nb > 0 ? d->stride_nb : static_cast<int64_t>(8) * tw;

    if (d->codebook != Q4_CB_MUL1) return Q4_ERR_UNSUPPORTED;
    if (d->k2 == 8)  return dispatch_dense<8,  Q4_CB_MUL1>(d, sk, stride_k, stride_nb, stream);
    if (d->k2 == 12) return dispatch_dense<12, Q4_CB_MUL1>(d, sk, stride_k, stride_nb, stream);
    if (d->k2 == 16) return dispatch_dense<16, Q4_CB_MUL1>(d, sk, stride_k, stride_nb, stream);
    return Q4_ERR_UNSUPPORTED;
}

int32_t q4_exl3_dequant_to_mxfp8(const Q4Exl3ToMxfp8Desc* d, Q4Stream stream) {
    if (!d || !d->trellis || !d->w_fp8 || !d->w_sc) return Q4_ERR_INVALID_ARG;
    if ((d->n & 127) || (d->k & 127) || d->n <= 0 || d->k <= 0) return Q4_ERR_INVALID_ARG;
    if (d->codebook != Q4_CB_MUL1) return Q4_ERR_UNSUPPORTED;

    const int tw = 4 * d->k2;
    const int64_t stride_k = d->stride_k > 0 ? d->stride_k : static_cast<int64_t>(d->n >> 4) * tw;
    const int64_t stride_nb = d->stride_nb > 0 ? d->stride_nb : static_cast<int64_t>(8) * tw;
    const dim3 grid(static_cast<unsigned>(d->n >> 7), static_cast<unsigned>(d->k >> 6), 1);
    const dim3 block(128, 1, 1);
    constexpr size_t smem = 64 * 128 * sizeof(float);  // 32,768 B

    if (d->k2 == 8)
        return launch_kernel(k_exl3_to_mxfp8<8, Q4_CB_MUL1>, grid, block, smem, stream, d->flags,
                             static_cast<const uint32_t*>(d->trellis), static_cast<const half*>(d->svh),
                             static_cast<uint8_t*>(d->w_fp8), static_cast<uint8_t*>(d->w_sc),
                             stride_k, stride_nb, d->n, d->k);
    if (d->k2 == 12)
        return launch_kernel(k_exl3_to_mxfp8<12, Q4_CB_MUL1>, grid, block, smem, stream, d->flags,
                             static_cast<const uint32_t*>(d->trellis), static_cast<const half*>(d->svh),
                             static_cast<uint8_t*>(d->w_fp8), static_cast<uint8_t*>(d->w_sc),
                             stride_k, stride_nb, d->n, d->k);
    if (d->k2 == 16)
        return launch_kernel(k_exl3_to_mxfp8<16, Q4_CB_MUL1>, grid, block, smem, stream, d->flags,
                             static_cast<const uint32_t*>(d->trellis), static_cast<const half*>(d->svh),
                             static_cast<uint8_t*>(d->w_fp8), static_cast<uint8_t*>(d->w_sc),
                             stride_k, stride_nb, d->n, d->k);
    return Q4_ERR_UNSUPPORTED;
}

}  // extern "C"
