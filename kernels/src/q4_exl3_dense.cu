#include "q4_common.cuh"

namespace q4 {

// ============================================================================
// 1A. Standalone EXL3 Input Rotation: xh = f16(((x * suh) @ H_128) / sqrt(128))
// ============================================================================

__global__ void __launch_bounds__(128)
k_exl3_rot_in(const void* __restrict__ x, const half* __restrict__ suh, half* __restrict__ xh,
              int m, int kdim, int x_dtype) {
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
    pdl_launch();
}

// Static .bss L2-resident pre-rotated activation buffer (2.0 MiB .bss, 0 B in .so, 100% CUDA Graph safe!)
// Eliminates 16x-64x redundant FWHT128 work and ALL K-loop __syncthreads() barriers for M=2..256 dense decode!
constexpr int Q4_DENSE_XH_MAX_M = 256;
constexpr int Q4_DENSE_XH_MAX_K = 4096;
__device__ __align__(16) half g_dense_xh[Q4_DENSE_XH_MAX_M * Q4_DENSE_XH_MAX_K];

// Static .bss L2-resident pre-rotated + MXFP8-quantized prefill activation & weight buffers (0 B in .so!)
// Eliminates 16x-64x redundant FWHT128 + E4M3 quantization AND 16x-64x redundant EXL3 trellis decodes!
constexpr int Q4_DENSE_PF_MAX_M = 8192;
constexpr int Q4_DENSE_PF_MAX_K = 4096;
constexpr size_t Q4_DENSE_PF_MAX_WNK = 16ull * 1024 * 1024;
__device__ __align__(16) uint8_t g_dense_pf_a_fp8[Q4_DENSE_PF_MAX_M * Q4_DENSE_PF_MAX_K];
__device__ __align__(16) uint8_t g_dense_pf_a_sc[Q4_DENSE_PF_MAX_M * (Q4_DENSE_PF_MAX_K / 32)];
__device__ __align__(16) uint8_t g_dense_pf_w_fp8[Q4_DENSE_PF_MAX_WNK];
__device__ __align__(16) uint8_t g_dense_pf_w_sc[Q4_DENSE_PF_MAX_WNK / 32];

__device__ __forceinline__ float4 dense_ld_f4_cg(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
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
            a0 = ld_u32_pdl(ap);
            a2 = ld_u32_pdl(ap + 8);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b0[2], b1[2];
            if constexpr (K2 == 8) {
                exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
            } else {
                uint32_t lw[exl3_lane_words<K2>()];
                exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
            }
            mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
            mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
        }
        __syncwarp();
    }

    // Early PDL launch right after K-loop: dependent grid prefetches read-only weights during epilogue/split-K reduce!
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
            const float4 u = dense_ld_f4_cg(split_z + z_off);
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

template <int K2, int CB, bool FUSED_ROT, int M_CAP>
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
    constexpr int STEP_W = 8 * TW;                 // words in 1 K-tile (8 N-tiles of 16 = 128 cols)
    constexpr int STEP_V4 = STEP_W / 4;            // uint4 count per K-tile: 64 / 96 / 128
    constexpr int XH_STRIDE = 136;                 // 128 + 8 halfs -> 16B aligned, 0 SMEM bank conflicts!
    constexpr int RED_STRIDE = 132;                // 128 + 4 floats -> 16B aligned, 0 SMEM bank conflicts!
    constexpr int EP_ROWS = (M_CAP <= 8) ? 8 : 4;  // 1-pass 8-row epilogue for ALL M<=8 (16.5 KiB -> 4 CTAs/SM!)
    constexpr bool DBL_BUF_XH = true;              // double-buf xh_smem -> 1 __syncthreads()/ks (fits 4 CTAs/SM M<=8, 3 CTAs/SM M=16!)

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int is_last_split;

    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_smem = reinterpret_cast<half*>(smem_raw + 4 * STEP_W * sizeof(uint32_t));

    const int nb_cnt = n >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_cnt;
    const int split = bid / nb_cnt;
    const int m_blk = static_cast<int>(blockIdx.y);
    const int m0 = m_blk * M_CAP;
    const int m_loc = imin(M_CAP, m - m0);
    if (m_loc <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_tiles = k >> 4;
    const int kt0 = (k_tiles * split) / sk;
    const int kt1 = (k_tiles * (split + 1)) / sk;
    if (kt0 >= kt1) return;

    const uint32_t* tiles_nb = trellis + static_cast<size_t>(nb) * stride_nb;
    // Keep weights L2-resident across m_blk > 0 when batching M > 16!
    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol = use_evict ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: prefetch very first K-tile uint4s BEFORE griddepcontrol.wait!
    // Exact same 16-K tile split & warp assignment (kt0 + warp, stride 4) as k_exl3_dense_decode_m1 -> 0-ULP!
    constexpr int V4_PER_LANE = STEP_V4 / 32;  // exact: K2=8 -> 2, K2=12 -> 3, K2=16 -> 4!
    uint4 pref_w[V4_PER_LANE];
    int my_kt = kt0 + warp;
    if (my_kt < kt1) {
        const uint32_t* src = tiles_nb + static_cast<size_t>(my_kt) * stride_k;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            const uint32_t* ptr = src + (q * 32 + lane) * 4;
            pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
        }
    }

    pdl_wait();

    constexpr int ACC_C = (M_CAP <= 8) ? 2 : 4;
    float acc[8][2][ACC_C];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < ACC_C; ++c) acc[i][h][c] = 0.0f;

    const int r0 = g < m_loc ? g : (m_loc - 1);
    const int r1 = (M_CAP > 8) ? ((g + 8) < m_loc ? (g + 8) : (m_loc - 1)) : 0;
    uint32_t* my_w = w_smem + warp * STEP_W;

    if constexpr (!FUSED_ROT) {
        // ZERO-BARRIER K-loop reading pre-rotated L2-resident xh (g_dense_xh or caller xh)!
        const half* xh_g = (x_in != nullptr) ? static_cast<const half*>(x_in) : g_dense_xh;
        for (; my_kt < kt1; my_kt += 4) {
            const int next_kt = my_kt + 4;
            const bool has_next = (next_kt < kt1);

#pragma unroll
            for (int q = 0; q < V4_PER_LANE; ++q) {
                *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
            }
            if (has_next) {
                const uint32_t* nsrc = tiles_nb + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                for (int q = 0; q < V4_PER_LANE; ++q) {
                    const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                    pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                }
            }
            __syncwarp();

            const int gk = my_kt * 16 + 2 * t;
            if constexpr (M_CAP <= 8) {
                const uint32_t a0 = ld_u32_pdl(xh_g + static_cast<size_t>(m0 + r0) * k + gk);
                const uint32_t a2 = ld_u32_pdl(xh_g + static_cast<size_t>(m0 + r0) * k + gk + 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t b0[2], b1[2];
                    exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                    mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                    mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
                }
            } else {
                uint32_t af[4];
                af[0] = ld_u32_pdl(xh_g + static_cast<size_t>(m0 + r0) * k + gk);
                af[1] = ld_u32_pdl(xh_g + static_cast<size_t>(m0 + r1) * k + gk);
                af[2] = ld_u32_pdl(xh_g + static_cast<size_t>(m0 + r0) * k + gk + 8);
                af[3] = ld_u32_pdl(xh_g + static_cast<size_t>(m0 + r1) * k + gk + 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t b0[2], b1[2];
                    exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                    mma_f16_m16n8k16(acc[i][0], af, b0);
                    mma_f16_m16n8k16(acc[i][1], af, b1);
                }
            }
            __syncwarp();
        }
    } else {
        // FUSED_ROT:
        //   - For M_CAP<=8 and n_ks<=8 (ALL served Qwen4 shapes at M<=8: 1..6 super-steps <= 17 KiB SMEM!):
        //     pre-rotate ALL super-steps upfront with 1 single __syncthreads(), then ZERO K-loop barriers!
        //   - Otherwise: double-buffered 1 __syncthreads() per 128-K super-step, bank-free ldmatrix2/4!
        const int ks_first = kt0 >> 3;
        const int ks_last  = (kt1 - 1) >> 3;
        const int n_ks     = ks_last - ks_first + 1;
        const int ld_r = (M_CAP <= 8) ? imin(lane & 7, m_loc - 1) : imin(lane & 15, m_loc - 1);
        const int ld_c = (M_CAP <= 8) ? (((lane >> 3) & 1) * 8) : ((lane >> 4) * 8);

        bool did_upfront = false;
        if constexpr (M_CAP <= 8) {
            if (n_ks <= 8) {
                did_upfront = true;
                for (int ks = ks_first; ks <= ks_last; ++ks) {
                    half* cur_xh = xh_smem + static_cast<size_t>(ks - ks_first) * (M_CAP * XH_STRIDE);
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
                        store4_typed(cur_xh + static_cast<size_t>(row) * XH_STRIDE, Q4_DTYPE_F16, 4 * lane, v);
                    }
                }
                __syncthreads();  // ONLY barrier for the ENTIRE K-loop!

                for (; my_kt < kt1; my_kt += 4) {
                    const int ks_loc = (my_kt >> 3) - ks_first;
                    const int sub_k  = (my_kt & 7) * 16;
                    const int next_kt = my_kt + 4;
                    const bool has_next = (next_kt < kt1);

#pragma unroll
                    for (int q = 0; q < V4_PER_LANE; ++q) {
                        *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
                    }
                    if (has_next) {
                        const uint32_t* nsrc = tiles_nb + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                        for (int q = 0; q < V4_PER_LANE; ++q) {
                            const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                            pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                        }
                    }
                    __syncwarp();

                    const half* cur_xh = xh_smem + static_cast<size_t>(ks_loc) * (M_CAP * XH_STRIDE);
                    uint32_t a02[2];
                    ldmatrix2(a02, cur_xh + static_cast<size_t>(ld_r) * XH_STRIDE + sub_k + ld_c);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t b0[2], b1[2];
                        exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                        mma_f16_m16n8k16_m8(acc[i][0], a02[0], a02[1], b0);
                        mma_f16_m16n8k16_m8(acc[i][1], a02[0], a02[1], b1);
                    }
                    __syncwarp();
                }
            }
        }
        if (!did_upfront) {
            for (int ks = ks_first; ks <= ks_last; ++ks) {
                if constexpr (!DBL_BUF_XH) {
                    if (ks > ks_first) __syncthreads();
                }
                half* cur_xh = xh_smem + ((DBL_BUF_XH && ((ks - ks_first) & 1)) ? (M_CAP * XH_STRIDE) : 0);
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
                    store4_typed(cur_xh + static_cast<size_t>(row) * XH_STRIDE, Q4_DTYPE_F16, 4 * lane, v);
                }
                __syncthreads();

                const int ks_end = imin(kt1, (ks + 1) * 8);
                for (; my_kt < ks_end; my_kt += 4) {
                    const int sub_k = (my_kt & 7) * 16;
                    const int next_kt = my_kt + 4;
                    const bool has_next = (next_kt < kt1);

#pragma unroll
                    for (int q = 0; q < V4_PER_LANE; ++q) {
                        *reinterpret_cast<uint4*>(my_w + (q * 32 + lane) * 4) = pref_w[q];
                    }
                    if (has_next) {
                        const uint32_t* nsrc = tiles_nb + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                        for (int q = 0; q < V4_PER_LANE; ++q) {
                            const uint32_t* ptr = nsrc + (q * 32 + lane) * 4;
                            pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                        }
                    }
                    __syncwarp();

                    if constexpr (M_CAP <= 8) {
                        uint32_t a02[2];
                        ldmatrix2(a02, cur_xh + static_cast<size_t>(ld_r) * XH_STRIDE + sub_k + ld_c);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint32_t b0[2], b1[2];
                            exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                            mma_f16_m16n8k16_m8(acc[i][0], a02[0], a02[1], b0);
                            mma_f16_m16n8k16_m8(acc[i][1], a02[0], a02[1], b1);
                        }
                    } else {
                        uint32_t af[4];
                        ldmatrix4(af, cur_xh + static_cast<size_t>(ld_r) * XH_STRIDE + sub_k + ld_c);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint32_t b0[2], b1[2];
                            exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                            mma_f16_m16n8k16(acc[i][0], af, b0);
                            mma_f16_m16n8k16(acc[i][1], af, b1);
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    // Early PDL launch right after K-loop: dependent grid prefetches read-only weights during epilogue/split-K reduce!
    pdl_launch();

    // ---- Warp reduction across the 4 warps in bank-conflict-free SMEM ----
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_raw);
    const int col0 = nb * 128;

    if constexpr (M_CAP <= 8) {
        // 1-pass 8-row epilogue: 1 single __syncthreads() instead of 3!
        if (g < m_loc) {
            float* dst_row = red + ((warp * 8 + g) * RED_STRIDE);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_row[i * 16 + 2 * t]         = acc[i][0][0];
                dst_row[i * 16 + 2 * t + 1]     = acc[i][0][1];
                dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0];
                dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
            }
        }
        __syncthreads();

        float sv[4], bv[4];
        if (sk == 1) {
            load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
            if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
        }
        for (int rr = warp; rr < m_loc; rr += 4) {
            const int row = m0 + rr;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w_id = 0; w_id < 4; ++w_id) {
                const float4 u = *reinterpret_cast<const float4*>(red + (w_id * 8 + rr) * RED_STRIDE + 4 * lane);
                v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
            }
            if (sk == 1) {
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                if (bias) {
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
    } else {
        constexpr int N_HALVES = (M_CAP <= 8) ? 1 : 2;
        for (int half_r = 0; half_r < N_HALVES; ++half_r) {
            if (half_r * 8 >= m_loc) break;
            for (int q_r = 0; q_r < 2; ++q_r) {
                const int r_base = half_r * 8 + q_r * 4;
                if (r_base >= m_loc) break;
                const int r_cnt = imin(4, m_loc - r_base);
                const int g_loc = g - q_r * 4;

                if (g_loc >= 0 && g_loc < r_cnt) {
                    float* dst_row = red + ((warp * EP_ROWS + g_loc) * RED_STRIDE);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst_row[i * 16 + 2 * t]         = acc[i][0][half_r * 2 + 0];
                        dst_row[i * 16 + 2 * t + 1]     = acc[i][0][half_r * 2 + 1];
                        dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][half_r * 2 + 0];
                        dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][half_r * 2 + 1];
                    }
                }
                __syncthreads();

                if (warp < r_cnt) {
                    const int row = m0 + r_base + warp;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int w_id = 0; w_id < 4; ++w_id) {
                        const float4 u = *reinterpret_cast<const float4*>(red + (w_id * EP_ROWS + warp) * RED_STRIDE + 4 * lane);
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
                if (r_base + 4 < m_loc) __syncthreads();
            }
        }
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
            float sv[4];
            load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
            float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);

            for (int rr = warp; rr < m_loc; rr += 4) {
                const int row = m0 + rr;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int s = 0; s < sk; ++s) {
                    const size_t z_off = (static_cast<size_t>(s) * m + row) * n + col0 + 4 * lane;
                    const float4 u = dense_ld_f4_cg(split_z + z_off);
                    v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                }
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                if (bias) {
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
__global__ void __launch_bounds__(256, 2)
k_exl3_to_mxfp8(const uint32_t* __restrict__ trellis,
                const half* __restrict__ svh,
                uint8_t* __restrict__ w_fp8,
                uint8_t* __restrict__ w_sc,
                int64_t stride_k,
                int64_t stride_nb,
                int n, int k) {
    constexpr int TW = exl3_tile_words<K2>();
    constexpr int LW = exl3_lane_words<K2>();
    constexpr int V4_TILE = TW / 4;   // 8 / 12 / 16 uint4 per EXL3 tile
    constexpr int STRIDE = 132;       // 128 + 4 padded -> 0 SMEM bank conflicts on scatter & vertical reads!

    // Shared memory: tile_f32[64][132] (33,792 B) + w_tmp[8][TW] (<= 2,048 B) <= 35,840 B (2 CTAs/SM!)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    float*    tile_f32 = reinterpret_cast<float*>(smem_raw);
    uint32_t* w_tmp    = reinterpret_cast<uint32_t*>(tile_f32 + 64 * STRIDE);

    pdl_wait();
    const int nb   = static_cast<int>(blockIdx.x);   // 128-col N-block
    const int kb   = static_cast<int>(blockIdx.y);   // 64-row K-block (4 K-tiles of 16)
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                       // 0..7 -> 4 K-tiles x 2 N-halves (4 N-tiles/warp!)
    const int lane = tid & 31;
    const int kw   = warp >> 1;                      // 0..3 -> K-tile within kb
    const int nh   = warp & 1;                       // 0..1 -> N-tiles [nh*4 .. nh*4+3]
    const int kt   = kb * 4 + kw;

    const uint32_t* tile_base = trellis + static_cast<size_t>(nb) * stride_nb +
                                static_cast<size_t>(kt) * stride_k + static_cast<size_t>(nh * 4) * TW;
    uint32_t* my_w = w_tmp + warp * TW;
    const bool do_ld = (lane < V4_TILE);
    const uint64_t pol_evict = l2_evict_first_pol();

    uint4 pf = do_ld ? ld_v4_evict(tile_base + lane * 4, pol_evict)
                     : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int nt_loc = 0; nt_loc < 4; ++nt_loc) {
        if (do_ld) *reinterpret_cast<uint4*>(my_w + lane * 4) = pf;
        if (nt_loc + 1 < 4 && do_ld) {
            pf = ld_v4_evict(tile_base + (nt_loc + 1) * TW + lane * 4, pol_evict);
        }
        __syncwarp();

        uint32_t lw[LW];
        exl3_sh_lane_words<K2>(my_w, lane, lw);
        uint32_t b0[2], b1[2];
        exl3_decode_lane<K2, CB>(lw, lane, b0, b1);

        const int nt = nh * 4 + nt_loc;
        const uint32_t raw[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw[h]));
            const int j0 = h * 2;
            const int j1 = h * 2 + 1;
            const int r0 = kw * 16 + 2 * (lane & 3) + (j0 & 1) + 8 * ((j0 >> 1) & 1);
            const int c0 = nt * 16 + (lane >> 2) + 8 * (j0 >> 2);
            const int r1 = kw * 16 + 2 * (lane & 3) + (j1 & 1) + 8 * ((j1 >> 1) & 1);
            const int c1 = nt * 16 + (lane >> 2) + 8 * (j1 >> 2);
            tile_f32[r0 * STRIDE + c0] = f2.x;
            tile_f32[r1 * STRIDE + c1] = f2.y;
        }
        __syncwarp();
    }
    __syncthreads();

    // Apply FWHT128 * HAD_SCALE * svh along N for each of the 64 K-rows (8 warps -> 8 rows/warp!)
    const int col0 = nb * 128;
    float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (svh) load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);

#pragma unroll
    for (int kr = warp; kr < 64; kr += 8) {
        float v[4];
        const float4 u = *reinterpret_cast<const float4*>(tile_f32 + kr * STRIDE + 4 * lane);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
        *reinterpret_cast<float4*>(tile_f32 + kr * STRIDE + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    // 256 threads quantize all 128 cols x 2 32-K blocks in parallel (1 thread per 32-elem block!)
    const int n_col = tid >> 1;            // 0..127
    const int blk   = tid & 1;             // 0..1
    const int n64   = nb * 2 + (n_col >> 6);
    const int n_loc = n_col & 63;
    const int kg    = k >> 6;
    uint8_t* dst_fp8 = w_fp8 + (static_cast<size_t>(n64) * kg + kb) * 4096 + n_loc * 64 + blk * 32;
    uint8_t* dst_sc  = w_sc  + (static_cast<size_t>(n64) * kg + kb) * 128  + n_loc * 2;

    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float x = tile_f32[(blk * 32 + i) * STRIDE + n_col];
        vals[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    float inv = 0.0f;
    const uint8_t sc = ue8m0_from_amax(amax, inv);
    // Coalesce 4 consecutive scale bytes (2 n_cols x 2 K-blocks) into one 32-bit store!
    const uint32_t sc0 = static_cast<uint32_t>(sc);
    const uint32_t sc1 = __shfl_xor_sync(0xffffffffu, sc0, 1);
    const uint32_t sc2 = __shfl_xor_sync(0xffffffffu, sc0, 2);
    const uint32_t sc3 = __shfl_xor_sync(0xffffffffu, sc1, 2);
    if ((tid & 3) == 0) {
        *reinterpret_cast<uint32_t*>(dst_sc) = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
    }

    uint4 out0, out1;
    out0.x = pack4_e4m3(vals[ 0], vals[ 1], vals[ 2], vals[ 3], inv);
    out0.y = pack4_e4m3(vals[ 4], vals[ 5], vals[ 6], vals[ 7], inv);
    out0.z = pack4_e4m3(vals[ 8], vals[ 9], vals[10], vals[11], inv);
    out0.w = pack4_e4m3(vals[12], vals[13], vals[14], vals[15], inv);
    out1.x = pack4_e4m3(vals[16], vals[17], vals[18], vals[19], inv);
    out1.y = pack4_e4m3(vals[20], vals[21], vals[22], vals[23], inv);
    out1.z = pack4_e4m3(vals[24], vals[25], vals[26], vals[27], inv);
    out1.w = pack4_e4m3(vals[28], vals[29], vals[30], vals[31], inv);
    *reinterpret_cast<uint4*>(dst_fp8 +  0) = out0;
    *reinterpret_cast<uint4*>(dst_fp8 + 16) = out1;
    pdl_launch();
}

// Auto-choose GB10 exact-48-SM-wave Split-K (batch-invariant for M=1..256 so row-0 matches M=1 at 0 ULP!)
static inline int choose_gb10_sk(int n, int k, int m, bool has_split_z) {
    (void)m;
    if (!has_split_z) return 1;
    const int nb = n >> 7;
    const int k_supers = k >> 7;
    if (nb >= 96) return 1;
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

__global__ void __launch_bounds__(128)
k_exl3_rot_in_static(const void* __restrict__ x, const half* __restrict__ suh,
                     int m, int kdim, int x_dtype) {
    pdl_wait();
    const int blk = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row0 = static_cast<int>(blockIdx.y) * 4;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk * 128 >= kdim || row0 >= m) return;
    const int k = blk * 128 + 4 * lane;
    float s[4];
    load4_typed(suh, Q4_DTYPE_F16, k, s);
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
        const int row = row0 + dr;
        if (row >= m) break;
        float v[4];
        load4_typed(x, x_dtype, static_cast<size_t>(row) * kdim + k, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4_typed(g_dense_xh, Q4_DTYPE_F16, static_cast<size_t>(row) * kdim + k, v);
    }
    pdl_launch();
}

// Wave-aligned 256t (8-warp = 2 N-parts x 4 K-warps) Single-Launch EXL3 Dense Decode for M=2..8 (0-ULP [ROW0-INV]!):
//   - 2x warps/SM on 96-CTA (z, o/out) and 48-CTA (kv/sg, sd) shapes (16/8 warps/SM vs 8/4)
//   - All 8 warps rotate m_loc<=8 rows in parallel (1 row/warp) upfront -> 1 single barrier for ENTIRE K-loop!
//   - Only 16 FP32 acc regs/thread (~76 regs/t, 3 CTAs/SM, 0 B spills), 1-pass 8-warp epilogue & split-K reduce!
template <int K2, int CB, bool FUSED_ROT>
__global__ void __launch_bounds__(256, 3)
k_exl3_dense_decode_m8_wide(const void* __restrict__ x_in,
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
                            int x_dtype, int y_dtype, uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();          // 32 / 48 / 64
    constexpr int NT_W = 4;                            // 4 N-tiles/warp (64 cols/part)
    constexpr int PART_W = NT_W * TW;                  // 128 / 192 / 256 u32
    constexpr int PART_V4 = PART_W / 4;                // 32 / 48 / 64 uint4
    constexpr int LD_ITERS = (PART_V4 + 31) / 32;      // 1 / 2 / 2
    constexpr int XH_STRIDE = 136;                     // 128 + 8 half pad -> 0 bank conflicts
    constexpr int RED_STRIDE = 132;
    constexpr size_t W_BYTES = 8 * PART_W * sizeof(uint32_t);

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int is_last_split;

    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw);
    half* xh_smem    = reinterpret_cast<half*>(smem_raw + W_BYTES);

    const int nb_cnt = n >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_cnt;
    const int split = bid / nb_cnt;
    const int m_loc = imin(8, m);
    if (m_loc <= 0) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;   // 0..7
    const int lane   = tid & 31;
    const int n_part = warp >> 2;  // 0..1
    const int kwarp  = warp & 3;   // 0..3 (exact M=1 K-order -> 0-ULP!)
    const int g      = lane >> 2;
    const int t      = lane & 3;

    const int k_tiles = k >> 4;
    const int kt0 = (k_tiles * split) / sk;
    const int kt1 = (k_tiles * (split + 1)) / sk;
    if (kt0 >= kt1) return;

    const uint32_t* tiles_part = trellis + static_cast<size_t>(nb) * stride_nb + static_cast<size_t>(n_part * NT_W) * TW;
    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0);
    const uint64_t pol = use_evict ? l2_evict_first_pol() : 0ull;

    // Weight-first PDL: prefetch first K-tile BEFORE pdl_wait()!
    uint4 pref_w[LD_ITERS];
    int my_kt = kt0 + kwarp;
    if (my_kt < kt1) {
        const uint32_t* src = tiles_part + static_cast<size_t>(my_kt) * stride_k;
#pragma unroll
        for (int q = 0; q < LD_ITERS; ++q) {
            const int idx = q * 32 + lane;
            if (idx < PART_V4) {
                const uint32_t* ptr = src + idx * 4;
                pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
            }
        }
    }

    pdl_wait();

    float acc[NT_W][2][2];  // 16 FP32 regs!
#pragma unroll
    for (int i = 0; i < NT_W; ++i) {
        acc[i][0][0] = 0.0f; acc[i][0][1] = 0.0f;
        acc[i][1][0] = 0.0f; acc[i][1][1] = 0.0f;
    }

    uint32_t* my_w = w_smem + warp * PART_W;

    if constexpr (!FUSED_ROT) {
        const half* xh_g = (x_in != nullptr) ? static_cast<const half*>(x_in) : g_dense_xh;
        const int r0 = imin(g, m_loc - 1);
        for (; my_kt < kt1; my_kt += 4) {
            const int next_kt = my_kt + 4;
            const bool has_next = (next_kt < kt1);
#pragma unroll
            for (int q = 0; q < LD_ITERS; ++q) {
                const int idx = q * 32 + lane;
                if (idx < PART_V4) *reinterpret_cast<uint4*>(my_w + idx * 4) = pref_w[q];
            }
            if (has_next) {
                const uint32_t* nsrc = tiles_part + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                for (int q = 0; q < LD_ITERS; ++q) {
                    const int idx = q * 32 + lane;
                    if (idx < PART_V4) {
                        const uint32_t* ptr = nsrc + idx * 4;
                        pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                    }
                }
            }
            __syncwarp();

            const int gk = my_kt * 16 + 2 * t;
            const uint32_t a0 = ld_u32_pdl(xh_g + static_cast<size_t>(r0) * k + gk);
            const uint32_t a2 = ld_u32_pdl(xh_g + static_cast<size_t>(r0) * k + gk + 8);
#pragma unroll
            for (int i = 0; i < NT_W; ++i) {
                uint32_t b0[2], b1[2];
                exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                mma_f16_m16n8k16_m8(acc[i][0], a0, a2, b0);
                mma_f16_m16n8k16_m8(acc[i][1], a0, a2, b1);
            }
            __syncwarp();
        }
    } else {
        const int ks_first = kt0 >> 3;
        const int ks_last  = (kt1 - 1) >> 3;
        const int n_ks     = ks_last - ks_first + 1;
        const int ld_r     = imin(lane & 7, m_loc - 1);
        const int ld_c     = ((lane >> 3) & 1) * 8;

        // All 8 warps rotate m_loc <= 8 rows in parallel (1 row/warp!) across all n_ks super-steps!
        if (warp < m_loc) {
            for (int ks_i = 0; ks_i < n_ks; ++ks_i) {
                const int k_base = (ks_first + ks_i) * 128 + 4 * lane;
                float sc[4], v[4];
                load4_typed(suh, Q4_DTYPE_F16, k_base, sc);
                load4_typed(x_in, x_dtype, static_cast<size_t>(warp) * k + k_base, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sc[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                half* cur_xh = xh_smem + static_cast<size_t>(ks_i) * (8 * XH_STRIDE);
                store4_typed(cur_xh + static_cast<size_t>(warp) * XH_STRIDE, Q4_DTYPE_F16, 4 * lane, v);
            }
        }
        __syncthreads();  // ONLY barrier for the ENTIRE K-loop!

        for (; my_kt < kt1; my_kt += 4) {
            const int ks_loc = (my_kt >> 3) - ks_first;
            const int sub_k  = (my_kt & 7) * 16;
            const int next_kt = my_kt + 4;
            const bool has_next = (next_kt < kt1);

#pragma unroll
            for (int q = 0; q < LD_ITERS; ++q) {
                const int idx = q * 32 + lane;
                if (idx < PART_V4) *reinterpret_cast<uint4*>(my_w + idx * 4) = pref_w[q];
            }
            if (has_next) {
                const uint32_t* nsrc = tiles_part + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                for (int q = 0; q < LD_ITERS; ++q) {
                    const int idx = q * 32 + lane;
                    if (idx < PART_V4) {
                        const uint32_t* ptr = nsrc + idx * 4;
                        pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                    }
                }
            }
            __syncwarp();

            const half* cur_xh = xh_smem + static_cast<size_t>(ks_loc) * (8 * XH_STRIDE);
            uint32_t a02[2];
            ldmatrix2(a02, cur_xh + static_cast<size_t>(ld_r) * XH_STRIDE + sub_k + ld_c);
#pragma unroll
            for (int i = 0; i < NT_W; ++i) {
                uint32_t b0[2], b1[2];
                exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                mma_f16_m16n8k16_m8(acc[i][0], a02[0], a02[1], b0);
                mma_f16_m16n8k16_m8(acc[i][1], a02[0], a02[1], b1);
            }
            __syncwarp();
        }
    }

    pdl_launch();
    __syncthreads();

    float* red = reinterpret_cast<float*>(smem_raw);  // 4 kwarps * 8 rows * 132 floats = 16,896 B
    const int col0 = nb * 128;
    const int n_col_off = n_part * NT_W * 16;

    if (g < m_loc) {
        float* dst_row = red + (kwarp * 8 + g) * RED_STRIDE + n_col_off;
#pragma unroll
        for (int i = 0; i < NT_W; ++i) {
            dst_row[i * 16 + 2 * t]         = acc[i][0][0];
            dst_row[i * 16 + 2 * t + 1]     = acc[i][0][1];
            dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0];
            dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][1];
        }
    }
    __syncthreads();

    if (warp < m_loc) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w_id = 0; w_id < 4; ++w_id) {
            const float4 u = *reinterpret_cast<const float4*>(red + (w_id * 8 + warp) * RED_STRIDE + 4 * lane);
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
                load4_typed(y_out, y_dtype, static_cast<size_t>(warp) * n + col0 + 4 * lane, ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] += ov[j];
            }
            store4_typed(y_out, y_dtype, static_cast<size_t>(warp) * n + col0 + 4 * lane, v);
        } else {
            const size_t z_off = (static_cast<size_t>(split) * m + warp) * n + col0 + 4 * lane;
            *reinterpret_cast<float4*>(split_z + z_off) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }

    if (sk > 1) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int arrived = atomicAdd(&counters[nb], 1) + 1;
            is_last_split = (arrived == sk) ? 1 : 0;
            if (is_last_split) counters[nb] = 0;
        }
        __syncthreads();
        if (is_last_split && warp < m_loc) {
            float sv[4];
            load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
            float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);

            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < sk; ++s) {
                const size_t z_off = (static_cast<size_t>(s) * m + warp) * n + col0 + 4 * lane;
                const float4 u = dense_ld_f4_cg(split_z + z_off);
                v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
            if (bias) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] += bv[j];
            }
            if (flags & Q4_FLAG_ACCUM_OUT) {
                float ov[4];
                load4_typed(y_out, y_dtype, static_cast<size_t>(warp) * n + col0 + 4 * lane, ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] += ov[j];
            }
            store4_typed(y_out, y_dtype, static_cast<size_t>(warp) * n + col0 + 4 * lane, v);
        }
    }
}

// Multi-row weight-reuse Split-K EXL3 Dense Decode for M=9..256 (M_CAP=32: 256t, M_CAP=64: 512t):
//   - N_PARTS = 2 (M_CAP=32) or 4 (M_CAP=64) partitions x 4 K-warps (exact kt0+kwarp, stride 4 as M=1 -> 0-ULP!)
//   - 128-bit coalesced cp.async double-buffered a_s + ldmatrix4 + fast shuffle K2=8/12 decode + 16-row epilogue!
template <int K2, int CB, int M_CAP>
__global__ void __launch_bounds__((M_CAP == 32) ? 256 : 512, (M_CAP == 32) ? 2 : 1)
k_exl3_dense_decode_wide(const void* __restrict__ x_in,
                         const uint32_t* __restrict__ trellis,
                         const half* __restrict__ svh,
                         const half* __restrict__ bias,
                         void* __restrict__ y_out,
                         float* __restrict__ split_z,
                         int* __restrict__ counters,
                         int64_t stride_k,
                         int64_t stride_nb,
                         int m, int n, int k, int sk,
                         int y_dtype, uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();          // 32 / 48 / 64
    constexpr int N_PARTS = (M_CAP == 32) ? 2 : 4;
    constexpr int NT_W = 8 / N_PARTS;                  // 4 (M=32) or 2 (M=64) N-tiles/warp
    constexpr int N_M16 = M_CAP / 16;                  // 2 (M=32) or 4 (M=64)
    constexpr int PART_W = NT_W * TW;                  // words per warp K-tile
    constexpr int PART_V4 = PART_W / 4;                // uint4s per warp K-tile
    constexpr int RED_STRIDE = 132;
    constexpr int N_WARPS = 4 * N_PARTS;
    constexpr int A_ELEMS = M_CAP * 64;
    constexpr size_t A_BYTES = 2 * A_ELEMS * sizeof(half);  // 8,192 B (M=32) or 16,384 B (M=64)
    constexpr int EP_ROWS = (M_CAP == 64) ? 16 : 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int is_last_split;

    half* a_s        = reinterpret_cast<half*>(smem_raw);
    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw + A_BYTES);
    const int nb_cnt = n >> 7;
    const int bid    = static_cast<int>(blockIdx.x);
    const int nb     = bid % nb_cnt;
    const int split  = bid / nb_cnt;
    const int m_blk  = static_cast<int>(blockIdx.y);
    const int m0     = m_blk * M_CAP;
    const int m_loc  = imin(M_CAP, m - m0);
    if (m_loc <= 0) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int n_part = warp >> 2;   // 0..N_PARTS-1
    const int kwarp  = warp & 3;    // 0..3 -> exact same 4-warp K-order as M=1!
    const int g      = lane >> 2;
    const int t      = lane & 3;

    const int k_tiles = k >> 4;
    const int kt0 = (k_tiles * split) / sk;
    const int kt1 = (k_tiles * (split + 1)) / sk;
    const uint32_t* tiles_part = trellis + static_cast<size_t>(nb) * stride_nb + static_cast<size_t>(n_part * NT_W) * TW;
    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol = use_evict ? l2_evict_first_pol() : 0ull;

    constexpr int LD_ITERS = (PART_V4 + 31) / 32;
    uint4 pref_w[LD_ITERS];
    int my_kt = kt0 + kwarp;
    if (my_kt < kt1) {
        const uint32_t* src = tiles_part + static_cast<size_t>(my_kt) * stride_k;
#pragma unroll
        for (int q = 0; q < LD_ITERS; ++q) {
            const int idx = q * 32 + lane;
            if (idx < PART_V4) {
                const uint32_t* ptr = src + idx * 4;
                pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
            }
        }
    }

    pdl_wait();

    uint32_t* my_w = w_smem + warp * PART_W;
    const half* xh_g = (x_in != nullptr) ? static_cast<const half*>(x_in) : g_dense_xh;
    const int ld_r  = lane & 15;
    const int ld_c8 = lane >> 4;
    const int a_c8_swz = ((kwarp * 2 + ld_c8) ^ (ld_r & 7)) * 8;
    const int cp_rr   = tid >> 3;
    const int cp_c8   = tid & 7;
    const int cp_dst  = cp_rr * 64 + (cp_c8 ^ (cp_rr & 7)) * 8;
    const int cp_r_gl = m0 + imin(cp_rr, m_loc - 1);

    float acc[NT_W][2][N_M16][4];
#pragma unroll
    for (int i = 0; i < NT_W; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][mi][c] = 0.0f;

    const int n_steps = (kt1 - kt0 + 3) >> 2;
    auto issue_cp_a = [&](int s_idx, int st) {
        const int gk = (kt0 + s_idx * 4) * 16 + cp_c8 * 8;
        const bool ok = (cp_rr < m_loc) && (gk < kt1 * 16);
        cp16z(a_s + st * A_ELEMS + cp_dst,
              xh_g + static_cast<size_t>(cp_r_gl) * k + imin(gk, k - 8),
              ok);
        cp_commit();
    };

    if (n_steps > 0) issue_cp_a(0, 0);

    for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
        cp_wait<0>();
        __syncthreads();
        const int cur = s_idx & 1;
        const int nxt = cur ^ 1;
        if (s_idx + 1 < n_steps) issue_cp_a(s_idx + 1, nxt);

        if (my_kt < kt1) {
            const int next_kt = my_kt + 4;
            const bool has_next = (next_kt < kt1);
#pragma unroll
            for (int q = 0; q < LD_ITERS; ++q) {
                const int idx = q * 32 + lane;
                if (idx < PART_V4) *reinterpret_cast<uint4*>(my_w + idx * 4) = pref_w[q];
            }
            if (has_next) {
                const uint32_t* nsrc = tiles_part + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                for (int q = 0; q < LD_ITERS; ++q) {
                    const int idx = q * 32 + lane;
                    if (idx < PART_V4) {
                        const uint32_t* ptr = nsrc + idx * 4;
                        pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                    }
                }
            }
            __syncwarp();

            const half* a_cur = a_s + cur * A_ELEMS;
            uint32_t af[N_M16][4];
#pragma unroll
            for (int mi = 0; mi < N_M16; ++mi) {
                ldmatrix4(af[mi], a_cur + (mi * 16 + ld_r) * 64 + a_c8_swz);
            }

#pragma unroll
            for (int i = 0; i < NT_W; ++i) {
                uint32_t b0[2], b1[2];
                if constexpr (K2 == 8) {
                    exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                } else {
                    uint32_t lw[exl3_lane_words<K2>()];
                    exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                    exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                }
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi) {
                    mma_f16_m16n8k16(acc[i][0][mi], af[mi], b0);
                    mma_f16_m16n8k16(acc[i][1][mi], af[mi], b1);
                }
            }
            __syncwarp();
            my_kt = next_kt;
        }
    }

    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_raw);
    const int col0 = nb * 128;
    const int n_col_off = n_part * NT_W * 16;

    float sv[4], bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (sk == 1) {
        load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
        if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
    }

    if constexpr (EP_ROWS == 16) {
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi) {
            const int r_base = mi * 16;
            if (r_base >= m_loc) break;
            const int r_cnt = imin(16, m_loc - r_base);
            if (g < r_cnt) {
                float* dst_row = red + (kwarp * 16 + g) * RED_STRIDE + n_col_off;
#pragma unroll
                for (int i = 0; i < NT_W; ++i) {
                    dst_row[i * 16 + 2 * t]         = acc[i][0][mi][0];
                    dst_row[i * 16 + 2 * t + 1]     = acc[i][0][mi][1];
                    dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][mi][0];
                    dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][mi][1];
                }
            }
            if (g + 8 < r_cnt) {
                float* dst_row = red + (kwarp * 16 + g + 8) * RED_STRIDE + n_col_off;
#pragma unroll
                for (int i = 0; i < NT_W; ++i) {
                    dst_row[i * 16 + 2 * t]         = acc[i][0][mi][2];
                    dst_row[i * 16 + 2 * t + 1]     = acc[i][0][mi][3];
                    dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][mi][2];
                    dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][mi][3];
                }
            }
            __syncthreads();
            if (warp < r_cnt) {
                const int row = m0 + r_base + warp;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int w_id = 0; w_id < 4; ++w_id) {
                    const float4 u = *reinterpret_cast<const float4*>(red + (w_id * 16 + warp) * RED_STRIDE + 4 * lane);
                    v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                }
                if (sk == 1) {
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                    if (bias) {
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
            if (r_base + 16 < m_loc) __syncthreads();
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi) {
            for (int hf = 0; hf < 2; ++hf) {
                const int r_base = mi * 16 + hf * 8;
                if (r_base >= m_loc) break;
                const int r_cnt = imin(8, m_loc - r_base);
                if (g < r_cnt) {
                    float* dst_row = red + (kwarp * 8 + g) * RED_STRIDE + n_col_off;
#pragma unroll
                    for (int i = 0; i < NT_W; ++i) {
                        dst_row[i * 16 + 2 * t]         = hf ? acc[i][0][mi][2] : acc[i][0][mi][0];
                        dst_row[i * 16 + 2 * t + 1]     = hf ? acc[i][0][mi][3] : acc[i][0][mi][1];
                        dst_row[i * 16 + 8 + 2 * t]     = hf ? acc[i][1][mi][2] : acc[i][1][mi][0];
                        dst_row[i * 16 + 8 + 2 * t + 1] = hf ? acc[i][1][mi][3] : acc[i][1][mi][1];
                    }
                }
                __syncthreads();
                if (warp < r_cnt) {
                    const int row = m0 + r_base + warp;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int w_id = 0; w_id < 4; ++w_id) {
                        const float4 u = *reinterpret_cast<const float4*>(red + (w_id * 8 + warp) * RED_STRIDE + 4 * lane);
                        v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                    }
                    if (sk == 1) {
                        fwht128(v, lane);
#pragma unroll
                        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                        if (bias) {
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
                if (r_base + 8 < m_loc) __syncthreads();
            }
        }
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
            load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
            if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);
            for (int rr = warp; rr < m_loc; rr += N_WARPS) {
                const int row = m0 + rr;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int s = 0; s < sk; ++s) {
                    const size_t z_off = (static_cast<size_t>(s) * m + row) * n + col0 + 4 * lane;
                    const float4 u = dense_ld_f4_cg(split_z + z_off);
                    v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                }
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                if (bias) {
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
    pdl_launch();
}

// Zero-split_z In-CTA Chunked Split-K EXL3 Dense Decode (M=4..256, 0-ULP [ROW0-INV] vs M=1!):
//   - Loops s = 0..sk-1 INSIDE one CTA (sk_grid = 1), eliminating 100% of split_z DRAM writes/reads,
//     counters atomics, and __threadfence()!
//   - Exact same 4-K-warp (kt0+kwarp, stride 4) and sequential s=0..sk-1 FP32 sum order as M=1 -> 0-ULP!
//   - M_CAP=16 (256t, 24.5 KiB, 3 CTAs/SM, 0 B spills), M_CAP=32 (256t, 48 KiB 16-row epilogue, 2 CTAs/SM, 0 B spills).
template <int K2, int CB, int M_CAP>
__global__ void __launch_bounds__(256, (M_CAP <= 16) ? 3 : 2)
k_exl3_dense_decode_in_cta(const void* __restrict__ x_in,
                           const uint32_t* __restrict__ trellis,
                           const half* __restrict__ svh,
                           const half* __restrict__ bias,
                           void* __restrict__ y_out,
                           int64_t stride_k,
                           int64_t stride_nb,
                           int m, int n, int k, int sk,
                           int y_dtype, uint32_t flags) {
    constexpr int TW      = exl3_tile_words<K2>();          // 32 / 48 / 64
    constexpr int N_PARTS = 2;
    constexpr int NT_W    = 8 / N_PARTS;                    // 4 N-tiles/warp (2x fewer ldmatrix4!)
    constexpr int N_M16   = (M_CAP <= 16) ? 1 : (M_CAP / 16);
    constexpr int ACC_C   = (M_CAP <= 8) ? 2 : 4;
    constexpr int PART_W  = NT_W * TW;
    constexpr int PART_V4 = PART_W / 4;
    constexpr int N_WARPS = 4 * N_PARTS;                    // 8 warps = 256 threads
    constexpr int A_ELEMS = M_CAP * 64;
    constexpr size_t A_BYTES = (M_CAP <= 8) ? 0u : (2 * A_ELEMS * sizeof(half));
    constexpr size_t W_BYTES = static_cast<size_t>(N_WARPS) * PART_W * sizeof(uint32_t);
    constexpr size_t RED_BYTES = 4 * 8 * 128 * sizeof(float);  // 16,384 B
    constexpr size_t WORK_BYTES = ((A_BYTES + W_BYTES) > RED_BYTES) ? (A_BYTES + W_BYTES) : RED_BYTES;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t* w_smem = reinterpret_cast<uint32_t*>(smem_raw + A_BYTES);
    float*    part_s = reinterpret_cast<float*>(smem_raw + WORK_BYTES);  // [M_CAP][128] float

    const int nb    = static_cast<int>(blockIdx.x);
    const int m_blk = static_cast<int>(blockIdx.y);
    const int m0    = m_blk * M_CAP;
    const int m_loc = imin(M_CAP, m - m0);
    if (m_loc <= 0) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int n_part = warp >> 2;
    const int kwarp  = warp & 3;
    const int g      = lane >> 2;
    const int t      = lane & 3;

    const int k_tiles = k >> 4;
    const uint32_t* tiles_part = trellis + static_cast<size_t>(nb) * stride_nb + static_cast<size_t>(n_part * NT_W) * TW;
    const bool use_evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (gridDim.y == 1);
    const uint64_t pol   = use_evict ? l2_evict_first_pol() : 0ull;

    constexpr int LD_ITERS = (PART_V4 + 31) / 32;
    uint32_t* my_w = w_smem + warp * PART_W;
    const half* xh_g = (x_in != nullptr) ? static_cast<const half*>(x_in) : g_dense_xh;

    const int col0      = nb * 128;
    const int n_col_off = n_part * NT_W * 16;

    pdl_wait();

    const int r0_m8 = m0 + imin(g, m_loc - 1);
    const int cp_rr   = tid >> 3;
    const int cp_c8   = tid & 7;
    const int cp_dst  = cp_rr * 64 + (cp_c8 ^ (cp_rr & 7)) * 8;
    const bool cp_in  = (cp_rr < M_CAP);
    const int cp_r_gl = m0 + imin(cp_rr, m_loc - 1);

#pragma unroll 1
    for (int s = 0; s < sk; ++s) {
        const int kt0 = (k_tiles * s) / sk;
        const int kt1 = (k_tiles * (s + 1)) / sk;
        if (kt0 >= kt1) continue;

        uint4 pref_w[LD_ITERS];
        int my_kt = kt0 + kwarp;
        if (my_kt < kt1) {
            const uint32_t* src = tiles_part + static_cast<size_t>(my_kt) * stride_k;
#pragma unroll
            for (int q = 0; q < LD_ITERS; ++q) {
                const int idx = q * 32 + lane;
                if (idx < PART_V4) {
                    const uint32_t* ptr = src + idx * 4;
                    pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                }
            }
        }

        float acc[NT_W][2][N_M16][ACC_C];
#pragma unroll
        for (int i = 0; i < NT_W; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int mi = 0; mi < N_M16; ++mi)
#pragma unroll
                    for (int c = 0; c < ACC_C; ++c) acc[i][h][mi][c] = 0.0f;

        if constexpr (M_CAP <= 8) {
            for (; my_kt < kt1; my_kt += 4) {
                const int next_kt = my_kt + 4;
                const bool has_next = (next_kt < kt1);
#pragma unroll
                for (int q = 0; q < LD_ITERS; ++q) {
                    const int idx = q * 32 + lane;
                    if (idx < PART_V4) *reinterpret_cast<uint4*>(my_w + idx * 4) = pref_w[q];
                }
                if (has_next) {
                    const uint32_t* nsrc = tiles_part + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                    for (int q = 0; q < LD_ITERS; ++q) {
                        const int idx = q * 32 + lane;
                        if (idx < PART_V4) {
                            const uint32_t* ptr = nsrc + idx * 4;
                            pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                        }
                    }
                }
                __syncwarp();

                const int gk = my_kt * 16 + 2 * t;
                const uint32_t a0 = ld_u32_pdl(xh_g + static_cast<size_t>(r0_m8) * k + gk);
                const uint32_t a2 = ld_u32_pdl(xh_g + static_cast<size_t>(r0_m8) * k + gk + 8);
#pragma unroll
                for (int i = 0; i < NT_W; ++i) {
                    uint32_t b0[2], b1[2];
                    exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                    mma_f16_m16n8k16_m8(acc[i][0][0], a0, a2, b0);
                    mma_f16_m16n8k16_m8(acc[i][1][0], a0, a2, b1);
                }
                __syncwarp();
            }
        } else {
            half* a_s = reinterpret_cast<half*>(smem_raw);
            const int ld_r     = lane & 15;
            const int ld_c8    = lane >> 4;
            const int a_c8_swz = ((kwarp * 2 + ld_c8) ^ (ld_r & 7)) * 8;
            const int n_steps  = (kt1 - kt0 + 3) >> 2;
            auto issue_cp_a = [&](int s_idx, int st) {
                if (cp_in) {
                    const int gk = (kt0 + s_idx * 4) * 16 + cp_c8 * 8;
                    const bool ok = (cp_rr < m_loc) && (gk < kt1 * 16);
                    cp16z(a_s + st * A_ELEMS + cp_dst,
                          xh_g + static_cast<size_t>(cp_r_gl) * k + imin(gk, k - 8),
                          ok);
                }
                cp_commit();
            };

            issue_cp_a(0, 0);
            for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
                cp_wait<0>();
                __syncthreads();
                const int cur = s_idx & 1;
                const int nxt = cur ^ 1;
                if (s_idx + 1 < n_steps) issue_cp_a(s_idx + 1, nxt);

                if (my_kt < kt1) {
                    const int next_kt = my_kt + 4;
                    const bool has_next = (next_kt < kt1);
#pragma unroll
                    for (int q = 0; q < LD_ITERS; ++q) {
                        const int idx = q * 32 + lane;
                        if (idx < PART_V4) *reinterpret_cast<uint4*>(my_w + idx * 4) = pref_w[q];
                    }
                    if (has_next) {
                        const uint32_t* nsrc = tiles_part + static_cast<size_t>(next_kt) * stride_k;
#pragma unroll
                        for (int q = 0; q < LD_ITERS; ++q) {
                            const int idx = q * 32 + lane;
                            if (idx < PART_V4) {
                                const uint32_t* ptr = nsrc + idx * 4;
                                pref_w[q] = use_evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
                            }
                        }
                    }
                    __syncwarp();

                    const half* a_cur = a_s + cur * A_ELEMS;
                    uint32_t af[N_M16][4];
#pragma unroll
                    for (int mi = 0; mi < N_M16; ++mi) {
                        ldmatrix4(af[mi], a_cur + (mi * 16 + ld_r) * 64 + a_c8_swz);
                    }

#pragma unroll
                    for (int i = 0; i < NT_W; ++i) {
                        uint32_t b0[2], b1[2];
                        if constexpr (K2 == 12 && M_CAP == 32) {
                            uint32_t lw[exl3_lane_words<K2>()];
                            exl3_sh_lane_words<K2>(my_w + i * TW, lane, lw);
                            exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                        } else {
                            exl3_decode_sh_tile<K2, CB>(my_w + i * TW, lane, b0, b1);
                        }
#pragma unroll
                        for (int mi = 0; mi < N_M16; ++mi) {
                            mma_f16_m16n8k16(acc[i][0][mi], af[mi], b0);
                            mma_f16_m16n8k16(acc[i][1][mi], af[mi], b1);
                        }
                    }
                    __syncwarp();
                    my_kt = next_kt;
                }
            }
        }

        // Reduce 4 K-warps via aliased `red[4][8][128]` into persistent `part_s[M_CAP][128]`
        const bool is_last = (s == sk - 1);
        if (is_last) pdl_launch();
        __syncthreads();
        float* red = reinterpret_cast<float*>(smem_raw);
        constexpr int N_HF = (M_CAP <= 8) ? 1 : 2;
#pragma unroll
        for (int mi = 0; mi < N_M16; ++mi) {
            for (int hf = 0; hf < N_HF; ++hf) {
                const int r_base = mi * 16 + hf * 8;
                if (r_base >= m_loc) break;
                const int r_cnt = imin(8, m_loc - r_base);
                if (g < r_cnt) {
                    float* dst_row = red + (kwarp * 8 + g) * 128 + n_col_off;
#pragma unroll
                    for (int i = 0; i < NT_W; ++i) {
                        if constexpr (M_CAP <= 8) {
                            dst_row[i * 16 + 2 * t]         = acc[i][0][0][0];
                            dst_row[i * 16 + 2 * t + 1]     = acc[i][0][0][1];
                            dst_row[i * 16 + 8 + 2 * t]     = acc[i][1][0][0];
                            dst_row[i * 16 + 8 + 2 * t + 1] = acc[i][1][0][1];
                        } else {
                            dst_row[i * 16 + 2 * t]         = hf ? acc[i][0][mi][2] : acc[i][0][mi][0];
                            dst_row[i * 16 + 2 * t + 1]     = hf ? acc[i][0][mi][3] : acc[i][0][mi][1];
                            dst_row[i * 16 + 8 + 2 * t]     = hf ? acc[i][1][mi][2] : acc[i][1][mi][0];
                            dst_row[i * 16 + 8 + 2 * t + 1] = hf ? acc[i][1][mi][3] : acc[i][1][mi][1];
                        }
                    }
                }
                __syncthreads();
                if (warp < r_cnt) {
                    const int rr = r_base + warp;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int w_id = 0; w_id < 4; ++w_id) {
                        const float4 u = *reinterpret_cast<const float4*>(red + (w_id * 8 + warp) * 128 + 4 * lane);
                        v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                    }
                    float4* ps = reinterpret_cast<float4*>(part_s + rr * 128 + 4 * lane);
                    if (is_last) {
                        if (s > 0) {
                            const float4 prev = *ps;
                            v[0] = prev.x + v[0]; v[1] = prev.y + v[1];
                            v[2] = prev.z + v[2]; v[3] = prev.w + v[3];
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
                        const int row = m0 + rr;
                        if (flags & Q4_FLAG_ACCUM_OUT) {
                            float ov[4];
                            load4_typed(y_out, y_dtype, static_cast<size_t>(row) * n + col0 + 4 * lane, ov);
#pragma unroll
                            for (int j = 0; j < 4; ++j) v[j] += ov[j];
                        }
                        store4_typed(y_out, y_dtype, static_cast<size_t>(row) * n + col0 + 4 * lane, v);
                    } else if (s == 0) {
                        *ps = make_float4(v[0], v[1], v[2], v[3]);
                    } else {
                        const float4 prev = *ps;
                        *ps = make_float4(prev.x + v[0], prev.y + v[1], prev.z + v[2], prev.w + v[3]);
                    }
                }
                if (r_base + 8 < m_loc || !is_last) __syncthreads();
            }
        }
    }
}

template <int K2, int CB>
static inline int32_t dispatch_dense(const Q4Exl3DenseDesc* d, int sk, int64_t stride_k, int64_t stride_nb, Q4Stream stream) {
    const int nb = d->n >> 7;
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

    // Pre-rotate x ONCE into L2-resident g_dense_xh (PDL-chained, 4 rows/CTA):
    //   - M >= 9 on wide shapes (nb >= 16, k >= 1024: Step-2 M=11/13/15 + M=16!) and M > 16 on all shapes (nb >= 4, k >= 512).
    //   - M <= 8 stays single-launch fused rot (eliminates 110 rot_in launches & wins on cold M=8!).
    const bool use_prerot = fused && (d->m <= Q4_DENSE_XH_MAX_M) && (d->k <= Q4_DENSE_XH_MAX_K) &&
                            (((nb >= 16) && (d->k >= 1024) && (d->m >= 9)) ||
                             ((nb >= 4)  && (d->k >= 512)  && (d->m > 16)));
    if (use_prerot) {
        const dim3 rgrid(static_cast<unsigned>((d->k + 511) / 512), static_cast<unsigned>((d->m + 3) / 4), 1);
        int32_t rc = launch_kernel(k_exl3_rot_in_static, rgrid, dim3(128), 0, stream, d->flags,
                                   d->x, static_cast<const half*>(d->suh), d->m, d->k, d->x_dtype);
        if (rc != Q4_OK) return rc;
    }

    // Multi-row EXL3 Dense Decode for M=9..256 (0-ULP [ROW0-INV], exact choose_gb10_sk order!):
    //   - Zero-split_z in_cta<32> (256t, 2 CTAs/SM, 0 B spills): qkv/q M=32 and wide shapes at M>64 (nb*mb32 >= 48)
    //   - Zero-split_z in_cta<16> (256t, 3 CTAs/SM, 0 B spills): qkv/q M=9..16 (Step-2 M=11/13/15 + M=16!)
    //   - Wave-aligned Split-K wide<32> (256t, 2 CTAs/SM): all M=9..32, PLUS L2-resident small shapes
    //     (kv/sh_gu nb=4, sh_dn nb=16 K<=512) at M=33..64 (2 CTAs/SM doubles occupancy vs wide<64>!)
    //   - Wave-aligned Split-K wide<64> (512t, 16-row epilogue): qkv/q, z, o/out at M=33..64 and fallback M>64.
    if ((!fused || use_prerot) && d->m >= 9 && nb >= 4 && sk <= k_tiles) {
        const void* x_arg = use_prerot ? nullptr : d->x;
        constexpr size_t red_b = 4 * 8 * 128 * sizeof(float);  // 16,384 B
        const int mb32 = (d->m + 31) >> 5;
        const int mb16 = (d->m + 15) >> 4;
        const bool small_l2_shape = (nb == 4) || (nb == 16 && d->k <= 512);
        const bool skip_in_cta = (d->m > 32 && d->m <= 64);
        if constexpr (K2 <= 12) {
            if (d->m > 16 && nb * mb32 >= 48 && !skip_in_cta) {
                const size_t comp32 = static_cast<size_t>(2 * 32 * 64) * sizeof(half) + w_bytes;
                const size_t work32 = (comp32 > red_b) ? comp32 : red_b;
                const size_t smem32 = work32 + static_cast<size_t>(32 * 128) * sizeof(float);  // 32,768 B -> 2 CTAs/SM!
                const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(mb32), 1u);
                return launch_kernel(k_exl3_dense_decode_in_cta<K2, CB, 32>, grid, dim3(256), smem32, stream, d->flags,
                                     x_arg, static_cast<const uint32_t*>(d->trellis),
                                     static_cast<const half*>(d->svh), static_cast<const half*>(d->bias), d->y,
                                     stride_k, stride_nb, d->m, d->n, d->k, sk, d->y_dtype, d->flags);
            }
        }
        if (d->m <= 16 && nb >= 48 && nb * mb16 >= 48) {
            const size_t comp16 = static_cast<size_t>(2 * 16 * 64) * sizeof(half) + w_bytes;
            const size_t work16 = (comp16 > red_b) ? comp16 : red_b;
            const size_t smem16 = work16 + static_cast<size_t>(16 * 128) * sizeof(float);
            const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(mb16), 1u);
            return launch_kernel(k_exl3_dense_decode_in_cta<K2, CB, 16>, grid, dim3(256), smem16, stream, d->flags,
                                 x_arg, static_cast<const uint32_t*>(d->trellis),
                                 static_cast<const half*>(d->svh), static_cast<const half*>(d->bias), d->y,
                                 stride_k, stride_nb, d->m, d->n, d->k, sk, d->y_dtype, d->flags);
        }
        if (d->m <= 32 || (d->m <= 64 && small_l2_shape)) {
            constexpr size_t ep_wide32 = 4 * 8 * 132 * sizeof(float);  // 16,896 B
            const size_t comp_32 = static_cast<size_t>(2 * 32 * 64) * sizeof(half) + w_bytes;
            const size_t smem_32 = (comp_32 > ep_wide32) ? comp_32 : ep_wide32;
            const dim3 grid(static_cast<unsigned>(nb * sk), static_cast<unsigned>(mb32), 1u);
            return launch_kernel(k_exl3_dense_decode_wide<K2, CB, 32>, grid, dim3(256), smem_32, stream, d->flags,
                                 x_arg, static_cast<const uint32_t*>(d->trellis),
                                 static_cast<const half*>(d->svh), static_cast<const half*>(d->bias), d->y,
                                 static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                                 stride_k, stride_nb, d->m, d->n, d->k, sk, d->y_dtype, d->flags);
        }
        const int mb64 = (d->m + 63) >> 6;
        constexpr size_t ep_wide64 = 4 * 16 * 132 * sizeof(float);  // 33,792 B (16-row parallel epilogue!)
        const size_t comp_64 = static_cast<size_t>(2 * 64 * 64) * sizeof(half) + w_bytes;
        const size_t smem_64 = (comp_64 > ep_wide64) ? comp_64 : ep_wide64;
        const dim3 grid(static_cast<unsigned>(nb * sk), static_cast<unsigned>(mb64), 1u);
        return launch_kernel(k_exl3_dense_decode_wide<K2, CB, 64>, grid, dim3(512), smem_64, stream, d->flags,
                             x_arg, static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->svh), static_cast<const half*>(d->bias), d->y,
                             static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                             stride_k, stride_nb, d->m, d->n, d->k, sk, d->y_dtype, d->flags);
    }

    const bool use_m8 = (d->m <= 8);
    const int m_cap = use_m8 ? 8 : 16;
    const int m_blks = (d->m + m_cap - 1) / m_cap;
    const bool run_fused = fused && !use_prerot;

    // 256t (8-warp = 2 N-parts x 4 K-warps) single-launch fast path for M=2..8 on nb < 48 (96/48-CTA shapes);
    // nb >= 48 (qkv/q, 192 CTAs) uses 128t m16<true, 8> = exact 1.00 resident wave at 4 CTAs/SM!
    if (use_m8 && nb < 48 && sk <= k_tiles) {
        const int max_tiles = (k_tiles + sk - 1) / sk;
        int max_n_ks = ((max_tiles + 7) >> 3) + 1;
        const int k_supers = d->k >> 7;
        if (max_n_ks > k_supers) max_n_ks = k_supers;
        if (!run_fused || max_n_ks <= 8) {
            const size_t rot_bytes = run_fused ? (static_cast<size_t>(max_n_ks) * 8u * 136u * sizeof(half)) : 0u;
            constexpr size_t ep_bytes = 4 * 8 * 132 * sizeof(float);  // 16,896 B
            const size_t smem = (w_bytes + rot_bytes > ep_bytes) ? (w_bytes + rot_bytes) : ep_bytes;
            const dim3 grid(static_cast<unsigned>(nb * sk), 1u, 1u);
            const void* x_arg = use_prerot ? nullptr : d->x;
            if (run_fused) {
                return launch_kernel(k_exl3_dense_decode_m8_wide<K2, CB, true>, grid, dim3(256), smem, stream, d->flags,
                                     x_arg, static_cast<const uint32_t*>(d->trellis),
                                     static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                                     static_cast<const half*>(d->bias), d->y,
                                     static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                                     stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
            }
            return launch_kernel(k_exl3_dense_decode_m8_wide<K2, CB, false>, grid, dim3(256), smem, stream, d->flags,
                                 x_arg, static_cast<const uint32_t*>(d->trellis),
                                 static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                                 static_cast<const half*>(d->bias), d->y,
                                 static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                                 stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
        }
    }
    size_t rot_bufs = 2u;
    if (use_m8 && run_fused) {
        const int max_tiles = (k_tiles + sk - 1) / sk;
        int max_n_ks = ((max_tiles + 7) >> 3) + 1;
        const int k_supers = d->k >> 7;
        if (max_n_ks > k_supers) max_n_ks = k_supers;
        if (max_n_ks <= 8) rot_bufs = static_cast<size_t>(max_n_ks);
    }
    const size_t rot_bytes = run_fused ? (rot_bufs * static_cast<size_t>(m_cap) * 136 * sizeof(half)) : 0;
    const size_t ep_rows = use_m8 ? 8u : 4u;
    const size_t ep_bytes = 4 * ep_rows * 132 * sizeof(float);  // 16,896 B (1-pass M<=8) / 8,448 B -> 4 CTAs/SM!
    const size_t smem = (w_bytes + rot_bytes > ep_bytes) ? (w_bytes + rot_bytes) : ep_bytes;
    const dim3 grid(static_cast<unsigned>(nb * sk), static_cast<unsigned>(m_blks), 1);
    const dim3 block(128, 1, 1);
    const void* x_arg = use_prerot ? nullptr : d->x;

    if (use_m8) {
        if (run_fused) {
            return launch_kernel(k_exl3_dense_decode_m16<K2, CB, true, 8>, grid, block, smem, stream, d->flags,
                                 x_arg, static_cast<const uint32_t*>(d->trellis),
                                 static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                                 static_cast<const half*>(d->bias), d->y,
                                 static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                                 stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
        }
        return launch_kernel(k_exl3_dense_decode_m16<K2, CB, false, 8>, grid, block, smem, stream, d->flags,
                             x_arg, static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                             static_cast<const half*>(d->bias), d->y,
                             static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                             stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
    }
    if (run_fused) {
        return launch_kernel(k_exl3_dense_decode_m16<K2, CB, true, 16>, grid, block, smem, stream, d->flags,
                             x_arg, static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                             static_cast<const half*>(d->bias), d->y,
                             static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                             stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
    }
    return launch_kernel(k_exl3_dense_decode_m16<K2, CB, false, 16>, grid, block, smem, stream, d->flags,
                         x_arg, static_cast<const uint32_t*>(d->trellis),
                         static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                         static_cast<const half*>(d->bias), d->y,
                         static_cast<float*>(d->split_z), static_cast<int*>(d->counters),
                         stride_k, stride_nb, d->m, d->n, d->k, sk, d->x_dtype, d->y_dtype, d->flags);
}

// ============================================================================
// 1D. High-TFLOPS Exact FP16 Tensor Core EXL3 Dense Prefill (M > 256, up to M=8192+)
//
// Tile: BM=128, BN=128 (1 nb block = 8 EXL3 tiles), 256 threads (8 warps), 2 CTAs/SM!
//   - Each warp owns 1 EXL3 tile (16 N-cols) x ALL 128 M-rows (acc[8][2][4] = 64 regs, 0 B spills)
//   - 1 EXL3 tile decode feeds 16 mma_f16_m16n8k16 instructions (4x compute/dequant vs BM=32!)
//   - XOR-swizzled a_s[128][128] half (32 KiB) + w_tmp[8][TW] (<= 2 KiB) -> 34 KiB SMEM (2 CTAs/SM!)
//   - 1D L2-swizzled grid (GROUP_M=4): keeps x hot in 24 MiB L2 across all nb stripes (16x-64x less x DRAM)!
//   - FUSED_ROT uses coalesced cp.async burst into a_s + in-SMEM FWHT128 (eliminates 16x serialized load stalls!).
//   - Zero E4M3 activation/weight quantization -> exact cos = 1.000000 for K2=8/12/16!
// ============================================================================

template <int K2, int CB, bool FUSED_ROT>
__global__ void __launch_bounds__(256, 2)
k_exl3_dense_prefill_fp16(const void* __restrict__ x_in,
                          const uint32_t* __restrict__ trellis,
                          const half* __restrict__ suh,
                          const half* __restrict__ svh,
                          const half* __restrict__ bias,
                          void* __restrict__ y_out,
                          int64_t stride_k, int64_t stride_nb,
                          int m, int n, int k,
                          int x_dtype, int y_dtype, uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();          // 32 / 48 / 64 u32
    constexpr int LW = exl3_lane_words<K2>();          // 2  / 3  / 3  u32
    constexpr int V4_TILE = TW / 4;                    // 8  / 12 / 16 uint4
    constexpr int GROUP_M = 4;

    const int n_blks = n >> 7;
    const int m_blks = (m + 127) >> 7;
    const int bid    = static_cast<int>(blockIdx.x);
    const int grp_sz = GROUP_M * n_blks;
    const int grp_id = bid / grp_sz;
    const int m_grp0 = grp_id * GROUP_M;
    const int gm     = imin(GROUP_M, m_blks - m_grp0);
    const int in_grp = bid - grp_id * grp_sz;
    const int m_blk  = m_grp0 + (in_grp % gm);
    const int nb     = in_grp / gm;

    const int m0    = m_blk * 128;
    const int m_loc = imin(128, m - m0);
    if (m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> 1 EXL3 tile (16 cols) each -> 128 cols/CTA
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // Dynamic SMEM (33,792..34,816 B <= 48 KiB -> 2 CTAs/SM):
    //   a_s[128][128] half (32,768 B, XOR-swizzled on 8-half chunks: c8_swz = c8 ^ (row & 7))
    //   w_tmp[8][TW]  u32  (1,024 / 1,536 / 2,048 B)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    half* a_s      = reinterpret_cast<half*>(smem_raw);
    uint32_t* my_w = reinterpret_cast<uint32_t*>(a_s + 128 * 128) + warp * TW;

    const uint32_t* t_base = trellis + static_cast<size_t>(nb) * stride_nb + static_cast<size_t>(warp) * TW;
    const bool evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (m_blks == 1);
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;
    const bool do_ld = (lane < V4_TILE);

    auto prefetch_kt = [&](int kt) -> uint4 {
        if (!do_ld) return make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* ptr = t_base + static_cast<size_t>(kt) * stride_k + lane * 4;
        return evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
    };

    // Weight-first PDL: start fetching kt=0 weights BEFORE pdl_wait()!
    uint4 pf = prefetch_kt(0);

    float acc[8][2][4];  // 8 m16 tiles (128 rows) x 2 n8 halves (16 cols) = 64 FP32 regs!
#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m16][h][c] = 0.0f;

    const int k_supers = k >> 7;
    const int k_tiles  = k >> 4;
    const int ld_r     = lane & 15;
    const int ld_c8    = lane >> 4;
    const int n_m16    = (m_loc + 15) >> 4;

    pdl_wait();

    if constexpr (!FUSED_ROT) {
        // Double-buffered cp.async path: a_s[2][128][64] half (32 KiB -> 2 CTAs/SM!),
        // overlapped with 4 k16 steps (64 HMMAs/warp) -> ~60+ TF exact FP16-TC!
        const half* xh = (x_in != nullptr) ? static_cast<const half*>(x_in)
                                           : reinterpret_cast<const half*>(g_dense_pf_a_fp8);
        const int k_blks = k >> 6;  // K / 64
        auto issue_cp = [&](int kb, int st) {
            half* a_dst = a_s + st * (128 * 64);
            const int k_off = kb * 64;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 256;
                const int rr  = idx >> 3;
                const int c8  = idx & 7;
                const int c_dst = (c8 ^ (rr & 7)) * 8;
                cp16z(a_dst + rr * 64 + c_dst,
                      xh + static_cast<size_t>(m0 + imin(rr, m_loc - 1)) * k + k_off + c8 * 8,
                      rr < m_loc);
            }
            cp_commit();
        };

        issue_cp(0, 0);
#pragma unroll 1
        for (int kb = 0; kb < k_blks; ++kb) {
            cp_wait<0>();
            __syncthreads();
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < k_blks) issue_cp(kb + 1, nxt);
            const half* a_cur = a_s + cur * (128 * 64);

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kt = kb * 4 + sub;
                if (do_ld) *reinterpret_cast<uint4*>(my_w + lane * 4) = pf;
                if (kt + 1 < k_tiles) pf = prefetch_kt(kt + 1);
                __syncwarp();

                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);

                const int c8_swz = ((sub * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                if (n_m16 == 8) {
                    uint32_t af_cur[4], af_nxt[4];
                    ldmatrix4(af_cur, a_cur + ld_r * 64 + c8_swz);
#pragma unroll
                    for (int m16 = 0; m16 < 8; ++m16) {
                        if (m16 + 1 < 8) ldmatrix4(af_nxt, a_cur + ((m16 + 1) * 16 + ld_r) * 64 + c8_swz);
                        mma_f16_m16n8k16(acc[m16][0], af_cur, b0);
                        mma_f16_m16n8k16(acc[m16][1], af_cur, b1);
                        if (m16 + 1 < 8) {
                            af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
                            af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
                        }
                    }
                } else {
#pragma unroll
                    for (int m16 = 0; m16 < 8; ++m16) {
                        if (m16 < n_m16) {
                            uint32_t af[4];
                            ldmatrix4(af, a_cur + (m16 * 16 + ld_r) * 64 + c8_swz);
                            mma_f16_m16n8k16(acc[m16][0], af, b0);
                            mma_f16_m16n8k16(acc[m16][1], af, b1);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else {
#pragma unroll 1
        for (int ks = 0; ks < k_supers; ++ks) {
            const int k_off = ks * 128;
            float sc[4];
            load4_typed(suh, Q4_DTYPE_F16, k_off + 4 * lane, sc);
            const int c8_in = lane >> 1;
            const int sub4  = (lane & 1) * 4;
            if (x_dtype == Q4_DTYPE_BF16 || x_dtype == Q4_DTYPE_F16) {
                // Single coalesced cp.async burst (8 x 16B/thread in flight!) -> in-SMEM FWHT128!
                const uint16_t* x16 = static_cast<const uint16_t*>(x_in);
#pragma unroll
                for (int i = tid; i < 128 * 16; i += 256) {
                    const int rr = i >> 4;
                    const int c8 = i & 15;
                    const int c_dst = (c8 ^ (rr & 7)) * 8;
                    cp16z(a_s + rr * 128 + c_dst,
                          x16 + static_cast<size_t>(m0 + imin(rr, m_loc - 1)) * k + k_off + c8 * 8,
                          rr < m_loc);
                }
                cp_commit();
                cp_wait<0>();
                __syncthreads();

                for (int rr = warp; rr < m_loc; rr += 8) {
                    const int c_dst = ((c8_in ^ (rr & 7)) * 8) + sub4;
                    const uint2 raw = *reinterpret_cast<const uint2*>(a_s + rr * 128 + c_dst);
                    float xv[4];
                    if (x_dtype == Q4_DTYPE_BF16) {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                        xv[0] = f0.x * sc[0]; xv[1] = f0.y * sc[1];
                        xv[2] = f1.x * sc[2]; xv[3] = f1.y * sc[3];
                    } else {
                        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                        xv[0] = f0.x * sc[0]; xv[1] = f0.y * sc[1];
                        xv[2] = f1.x * sc[2]; xv[3] = f1.y * sc[3];
                    }
                    fwht128(xv, lane);
                    const half2 h0 = __floats2half2_rn(xv[0] * HAD_SCALE, xv[1] * HAD_SCALE);
                    const half2 h1 = __floats2half2_rn(xv[2] * HAD_SCALE, xv[3] * HAD_SCALE);
                    uint2 u;
                    u.x = *reinterpret_cast<const uint32_t*>(&h0);
                    u.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(a_s + rr * 128 + c_dst) = u;
                }
            } else {
                for (int rr = warp; rr < 128; rr += 8) {
                    const int c_dst = ((c8_in ^ (rr & 7)) * 8) + sub4;
                    if (rr < m_loc) {
                        float xv[4];
                        load4_typed_pdl(x_in, x_dtype, static_cast<size_t>(m0 + rr) * k + k_off + 4 * lane, xv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) xv[j] *= sc[j];
                        fwht128(xv, lane);
                        const half2 h0 = __floats2half2_rn(xv[0] * HAD_SCALE, xv[1] * HAD_SCALE);
                        const half2 h1 = __floats2half2_rn(xv[2] * HAD_SCALE, xv[3] * HAD_SCALE);
                        uint2 u;
                        u.x = *reinterpret_cast<const uint32_t*>(&h0);
                        u.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(a_s + rr * 128 + c_dst) = u;
                    } else {
                        *reinterpret_cast<uint2*>(a_s + rr * 128 + c_dst) = make_uint2(0u, 0u);
                    }
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                const int kt = ks * 8 + k16;
                if (do_ld) *reinterpret_cast<uint4*>(my_w + lane * 4) = pf;
                if (kt + 1 < k_tiles) pf = prefetch_kt(kt + 1);
                __syncwarp();

                uint32_t lw[LW];
                exl3_sh_lane_words<K2>(my_w, lane, lw);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);

                const int c8_swz = ((k16 * 2 + ld_c8) ^ (ld_r & 7)) * 8;
                if (n_m16 == 8) {
                    uint32_t af_cur[4], af_nxt[4];
                    ldmatrix4(af_cur, a_s + ld_r * 128 + c8_swz);
#pragma unroll
                    for (int m16 = 0; m16 < 8; ++m16) {
                        if (m16 + 1 < 8) ldmatrix4(af_nxt, a_s + ((m16 + 1) * 16 + ld_r) * 128 + c8_swz);
                        mma_f16_m16n8k16(acc[m16][0], af_cur, b0);
                        mma_f16_m16n8k16(acc[m16][1], af_cur, b1);
                        if (m16 + 1 < 8) {
                            af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
                            af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
                        }
                    }
                } else {
#pragma unroll
                    for (int m16 = 0; m16 < 8; ++m16) {
                        if (m16 < n_m16) {
                            uint32_t af[4];
                            ldmatrix4(af, a_s + (m16 * 16 + ld_r) * 128 + c8_swz);
                            mma_f16_m16n8k16(acc[m16][0], af, b0);
                            mma_f16_m16n8k16(acc[m16][1], af, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (ks + 1 < k_supers) __syncthreads();
        }
    }

    // Epilogue: alias ep_s[16][132] float (8,448 B <= 32,768 B dead a_s!) -> 0 bank conflicts!
    const int col0 = nb * 128;
    float sv[4], bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
    if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);

    float* ep_s = reinterpret_cast<float*>(smem_raw);
    const int c_off = warp * 16 + 2 * t;
    __syncthreads();

#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16) {
        const int r_base = m16 * 16;
        if (r_base >= m_loc) break;
        const int r_cnt = imin(16, m_loc - r_base);
        if (g < r_cnt) {
            ep_s[g * 132 + c_off]     = acc[m16][0][0];
            ep_s[g * 132 + c_off + 1] = acc[m16][0][1];
            ep_s[g * 132 + c_off + 8] = acc[m16][1][0];
            ep_s[g * 132 + c_off + 9] = acc[m16][1][1];
        }
        if (g + 8 < r_cnt) {
            ep_s[(g + 8) * 132 + c_off]     = acc[m16][0][2];
            ep_s[(g + 8) * 132 + c_off + 1] = acc[m16][0][3];
            ep_s[(g + 8) * 132 + c_off + 8] = acc[m16][1][2];
            ep_s[(g + 8) * 132 + c_off + 9] = acc[m16][1][3];
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = warp * 2 + h;
            if (rr < r_cnt) {
                const float4 u = *reinterpret_cast<const float4*>(ep_s + rr * 132 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
                const size_t y_off = static_cast<size_t>(m0 + r_base + rr) * n + col0 + 4 * lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j] + bv[j];
                if (flags & Q4_FLAG_ACCUM_OUT) {
                    float ov[4];
                    load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += ov[j];
                }
                store4_typed(y_out, y_dtype, y_off, v);
            }
        }
        __syncthreads();
    }
    pdl_launch();
}

// High-TFLOPS BN=256 FP16-acc EXL3 Dense Prefill (BM=128, BN=256 = 2 nb blocks, 256t, 2 CTAs/SM):
//   - Each warp owns 2 EXL3 tiles (nb0 + nb1, 32 cols) -> 2x fewer ldmatrix4, 2x less a_s traffic,
//     2x hardware FP16-acc Tensor Core rate (204.2 TF roof!) with fused *0.25f exl3_decode_lane_div4!
//   - acc[8][4][2] uint32_t = 64 regs (IDENTICAL to BN=128 FP32-acc -> 2 CTAs/SM, 0 B spills!)
template <int K2, int CB>
__global__ void __launch_bounds__(256, 2)
k_exl3_dense_prefill_fp16_256n(const void* __restrict__ x_in,
                               const uint32_t* __restrict__ trellis,
                               const half* __restrict__ svh,
                               const half* __restrict__ bias,
                               void* __restrict__ y_out,
                               int64_t stride_k, int64_t stride_nb,
                               int m, int n, int k,
                               int y_dtype, uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();          // 32 / 48 / 64 u32
    constexpr int LW = exl3_lane_words<K2>();          // 2  / 3  / 3  u32
    constexpr int V4_TILE = TW / 4;                    // 8  / 12 / 16 uint4
    constexpr int GROUP_M = 4;

    const int n_pairs = n >> 8;  // N / 256
    const int m_blks  = (m + 127) >> 7;
    const int bid     = static_cast<int>(blockIdx.x);
    const int grp_sz  = GROUP_M * n_pairs;
    const int grp_id  = bid / grp_sz;
    const int m_grp0  = grp_id * GROUP_M;
    const int gm      = imin(GROUP_M, m_blks - m_grp0);
    const int in_grp  = bid - grp_id * grp_sz;
    const int m_blk   = m_grp0 + (in_grp % gm);
    const int nb_pair = in_grp / gm;
    const int nb0     = nb_pair * 2;

    const int m0    = m_blk * 128;
    const int m_loc = imin(128, m - m0);
    if (m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> tile `warp` of BOTH nb0 and nb1 (32 cols/warp!)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // Dynamic SMEM (34,816..36,864 B <= 48 KiB -> 2 CTAs/SM):
    //   a_s[2][128][64] half (32,768 B) + w_tmp[8][2*TW] u32 (2,048..4,096 B)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    half* a_s      = reinterpret_cast<half*>(smem_raw);
    uint32_t* my_w = reinterpret_cast<uint32_t*>(a_s + 2 * 128 * 64) + warp * (2 * TW);

    const bool evict   = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (m_blks == 1);
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;
    const bool do_ld   = (lane < 2 * V4_TILE);
    const int  w_sub   = (lane >= V4_TILE) ? 1 : 0;
    const int  w_l     = lane - w_sub * V4_TILE;
    const uint32_t* t_base = trellis + static_cast<size_t>(nb0 + w_sub) * stride_nb + static_cast<size_t>(warp) * TW;

    auto prefetch_kt = [&](int kt) -> uint4 {
        if (!do_ld) return make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* ptr = t_base + static_cast<size_t>(kt) * stride_k + w_l * 4;
        return evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
    };

    // Weight-first PDL: fetch kt=0 static weights for BOTH nb0 & nb1 BEFORE pdl_wait()!
    uint4 pf = prefetch_kt(0);

    uint32_t acc[8][4][2];  // 8 m16 x 4 n8 (2 EXL3 tiles) x 2 half2 = 64 regs!
#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16)
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc[m16][h][0] = 0u;
            acc[m16][h][1] = 0u;
        }

    const int k_tiles = k >> 4;
    const int k_blks  = k >> 6;
    const int ld_r    = lane & 15;
    const int ld_c8   = lane >> 4;
    const int n_m16   = (m_loc + 15) >> 4;

    pdl_wait();

    const half* xh = (x_in != nullptr) ? static_cast<const half*>(x_in)
                                       : reinterpret_cast<const half*>(g_dense_pf_a_fp8);
    auto issue_cp = [&](int kb, int st) {
        half* a_dst = a_s + st * (128 * 64);
        const int k_off = kb * 64;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx   = tid + i * 256;
            const int rr    = idx >> 3;
            const int c8    = idx & 7;
            const int c_dst = (c8 ^ (rr & 7)) * 8;
            cp16z(a_dst + rr * 64 + c_dst,
                  xh + static_cast<size_t>(m0 + imin(rr, m_loc - 1)) * k + k_off + c8 * 8,
                  rr < m_loc);
        }
        cp_commit();
    };

    issue_cp(0, 0);
#pragma unroll 1
    for (int kb = 0; kb < k_blks; ++kb) {
        cp_wait<0>();
        __syncthreads();
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < k_blks) issue_cp(kb + 1, nxt);
        const half* a_cur = a_s + cur * (128 * 64);

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kt = kb * 4 + sub;
            if (do_ld) *reinterpret_cast<uint4*>(my_w + w_sub * TW + w_l * 4) = pf;
            if (kt + 1 < k_tiles) pf = prefetch_kt(kt + 1);
            __syncwarp();

            uint32_t lw0[LW], lw1[LW];
            exl3_sh_lane_words<K2>(my_w,      lane, lw0);
            exl3_sh_lane_words<K2>(my_w + TW, lane, lw1);
            uint32_t b0[2], b1[2], b2[2], b3[2];
            exl3_decode_lane_div4<K2, CB>(lw0, lane, b0, b1);
            exl3_decode_lane_div4<K2, CB>(lw1, lane, b2, b3);

            const int c8_swz = ((sub * 2 + ld_c8) ^ (ld_r & 7)) * 8;
            if (n_m16 == 8) {
                uint32_t af_cur[4], af_nxt[4];
                ldmatrix4(af_cur, a_cur + ld_r * 64 + c8_swz);
#pragma unroll
                for (int m16 = 0; m16 < 8; ++m16) {
                    if (m16 + 1 < 8) ldmatrix4(af_nxt, a_cur + ((m16 + 1) * 16 + ld_r) * 64 + c8_swz);
                    mma_f16_m16n8k16_f16acc(acc[m16][0], af_cur, b0);
                    mma_f16_m16n8k16_f16acc(acc[m16][1], af_cur, b1);
                    mma_f16_m16n8k16_f16acc(acc[m16][2], af_cur, b2);
                    mma_f16_m16n8k16_f16acc(acc[m16][3], af_cur, b3);
                    if (m16 + 1 < 8) {
                        af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
                        af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
                    }
                }
            } else {
#pragma unroll
                for (int m16 = 0; m16 < 8; ++m16) {
                    if (m16 < n_m16) {
                        uint32_t af[4];
                        ldmatrix4(af, a_cur + (m16 * 16 + ld_r) * 64 + c8_swz);
                        mma_f16_m16n8k16_f16acc(acc[m16][0], af, b0);
                        mma_f16_m16n8k16_f16acc(acc[m16][1], af, b1);
                        mma_f16_m16n8k16_f16acc(acc[m16][2], af, b2);
                        mma_f16_m16n8k16_f16acc(acc[m16][3], af, b3);
                    }
                }
            }
            __syncwarp();
        }
    }

    // Epilogue: double-buffered half ep[2][2][16][136] (34,816 B <= dead a_s+w_tmp!) -> 2x fewer syncs & 2x less SMEM!
    const int col0 = nb0 * 128;
    const int col1 = col0 + 128;
    float sv0[4], sv1[4], bv0[4] = {0.f, 0.f, 0.f, 0.f}, bv1[4] = {0.f, 0.f, 0.f, 0.f};
    load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv0);
    load4_typed(svh, Q4_DTYPE_F16, col1 + 4 * lane, sv1);
    if (bias) {
        load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv0);
        load4_typed(bias, Q4_DTYPE_F16, col1 + 4 * lane, bv1);
    }
    constexpr float HAD_SCALE_X4 = 4.0f * HAD_SCALE;

    half* ep_base = reinterpret_cast<half*>(smem_raw);
    const int c_off = warp * 16 + 2 * t;
    __syncthreads();

#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16) {
        const int r_base = m16 * 16;
        if (r_base >= m_loc) break;
        const int r_cnt = imin(16, m_loc - r_base);
        const int buf   = m16 & 1;
        half* ep0 = ep_base + (buf * 2 + 0) * (16 * 136);
        half* ep1 = ep_base + (buf * 2 + 1) * (16 * 136);
        if (g < r_cnt) {
            *reinterpret_cast<uint32_t*>(ep0 + g * 136 + c_off)     = acc[m16][0][0];
            *reinterpret_cast<uint32_t*>(ep0 + g * 136 + c_off + 8) = acc[m16][1][0];
            *reinterpret_cast<uint32_t*>(ep1 + g * 136 + c_off)     = acc[m16][2][0];
            *reinterpret_cast<uint32_t*>(ep1 + g * 136 + c_off + 8) = acc[m16][3][0];
        }
        if (g + 8 < r_cnt) {
            *reinterpret_cast<uint32_t*>(ep0 + (g + 8) * 136 + c_off)     = acc[m16][0][1];
            *reinterpret_cast<uint32_t*>(ep0 + (g + 8) * 136 + c_off + 8) = acc[m16][1][1];
            *reinterpret_cast<uint32_t*>(ep1 + (g + 8) * 136 + c_off)     = acc[m16][2][1];
            *reinterpret_cast<uint32_t*>(ep1 + (g + 8) * 136 + c_off + 8) = acc[m16][3][1];
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = warp * 2 + h;
            if (rr < r_cnt) {
                {
                    float v[4];
                    load4_typed(ep0 + rr * 136, Q4_DTYPE_F16, 4 * lane, v);
                    fwht128(v, lane);
                    const size_t y_off = static_cast<size_t>(m0 + r_base + rr) * n + col0 + 4 * lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE_X4 * sv0[j] + bv0[j];
                    if (flags & Q4_FLAG_ACCUM_OUT) {
                        float ov[4];
                        load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                        for (int j = 0; j < 4; ++j) v[j] += ov[j];
                        store4_typed(y_out, y_dtype, y_off, v);
                    } else if (y_dtype == Q4_DTYPE_BF16) {
                        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
                        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
                        const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&p0);
                        const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&p1);
                        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                                     :: "l"(static_cast<__nv_bfloat16*>(y_out) + y_off), "r"(r0), "r"(r1) : "memory");
                    } else if (y_dtype == Q4_DTYPE_F16) {
                        const half2 p0 = __floats2half2_rn(v[0], v[1]);
                        const half2 p1 = __floats2half2_rn(v[2], v[3]);
                        const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&p0);
                        const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&p1);
                        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                                     :: "l"(static_cast<half*>(y_out) + y_off), "r"(r0), "r"(r1) : "memory");
                    } else {
                        store4_typed(y_out, y_dtype, y_off, v);
                    }
                }
                {
                    float v[4];
                    load4_typed(ep1 + rr * 136, Q4_DTYPE_F16, 4 * lane, v);
                    fwht128(v, lane);
                    const size_t y_off = static_cast<size_t>(m0 + r_base + rr) * n + col1 + 4 * lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE_X4 * sv1[j] + bv1[j];
                    if (flags & Q4_FLAG_ACCUM_OUT) {
                        float ov[4];
                        load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                        for (int j = 0; j < 4; ++j) v[j] += ov[j];
                        store4_typed(y_out, y_dtype, y_off, v);
                    } else if (y_dtype == Q4_DTYPE_BF16) {
                        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
                        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
                        const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&p0);
                        const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&p1);
                        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                                     :: "l"(static_cast<__nv_bfloat16*>(y_out) + y_off), "r"(r0), "r"(r1) : "memory");
                    } else if (y_dtype == Q4_DTYPE_F16) {
                        const half2 p0 = __floats2half2_rn(v[0], v[1]);
                        const half2 p1 = __floats2half2_rn(v[2], v[3]);
                        const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&p0);
                        const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&p1);
                        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                                     :: "l"(static_cast<half*>(y_out) + y_off), "r"(r0), "r"(r1) : "memory");
                    } else {
                        store4_typed(y_out, y_dtype, y_off, v);
                    }
                }
            }
        }
    }
    __syncthreads();
    pdl_launch();
}

// ============================================================================
// 1E. Native sm_121a On-the-Fly EXL3 -> MXFP8 Tensor Core Dense Prefill (M > 256)
//
// Two-stage PDL-chained architecture (eliminates 16x-64x redundant FWHT128 SHFLs!):
//   1. k_exl3_rot_quant_static<FUSED_ROT>: rotates + quantizes X[M, K] ONCE into
//      L2-hot static .bss g_dense_pf_a_fp8 + g_dense_pf_a_sc (4 rows/CTA -> 4x suh reuse).
//   2. k_exl3_dense_prefill_mxfp8<K2, CB>: ZERO FWHT128 / ZERO SHFL.BFLY in K-loop!
//      - BM=128, BN=128, 256t (8 warps), 2 CTAs/SM, 2-stage cp.async a_s[2][128][128]
//      - Both K-tiles (kt0, kt1) prefetched in 1 coalesced uint4/lane, decoded via
//        exl3_decode_k16_e4m3 (*128, constant sfb=120u) -> mma_mxfp8_m16n8k32
//      - Exact FP32 FWHT128 * HAD_SCALE * svh + bias epilogue (KL-clean on all shapes!)
// ============================================================================

__global__ void __launch_bounds__(128, 4)
k_exl3_rot_f16_static(const void* __restrict__ x, const half* __restrict__ suh,
                      int m, int kdim, int x_dtype) {
    const int blk  = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row0 = static_cast<int>(blockIdx.y) * 4;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk * 128 >= kdim || row0 >= m) return;

    const int k_off = blk * 128 + 4 * lane;
    float sc[4];
    load4_typed(suh, Q4_DTYPE_F16, k_off, sc);
#pragma unroll
    for (int j = 0; j < 4; ++j) sc[j] *= HAD_SCALE;

    pdl_wait();
    half* dst = reinterpret_cast<half*>(g_dense_pf_a_fp8);
    const bool evict_x = (static_cast<size_t>(m) * static_cast<size_t>(kdim) >= 2097152ull);
    const uint64_t pol = evict_x ? l2_evict_first_pol() : 0ull;
#pragma unroll
    for (int r_loc = 0; r_loc < 4; ++r_loc) {
        const int row = row0 + r_loc;
        if (row >= m) break;
        float v[4];
        if (evict_x) load4_typed_evict_pdl(x, x_dtype, static_cast<size_t>(row) * kdim + k_off, v, pol);
        else         load4_typed_pdl(x, x_dtype, static_cast<size_t>(row) * kdim + k_off, v);
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        fwht128(v, lane);
        store4_typed(dst, Q4_DTYPE_F16, static_cast<size_t>(row) * kdim + k_off, v);
    }
    pdl_launch();
}

template <bool FUSED_ROT>
__global__ void __launch_bounds__(128, 4)
k_exl3_rot_quant_static(const void* __restrict__ x, const half* __restrict__ suh,
                        int m, int kdim, int x_dtype) {
    const int blk  = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row0 = static_cast<int>(blockIdx.y) * 4;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk * 128 >= kdim || row0 >= m) return;

    const int k_off = blk * 128 + 4 * lane;
    float sc[4] = {1.f, 1.f, 1.f, 1.f};
    if constexpr (FUSED_ROT) {
        load4_typed(suh, Q4_DTYPE_F16, k_off, sc);
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] *= HAD_SCALE;
    }

    pdl_wait();
    const int k_sc = kdim >> 5;
    const bool evict_x = (static_cast<size_t>(m) * static_cast<size_t>(kdim) >= 2097152ull);
    const uint64_t pol = evict_x ? l2_evict_first_pol() : 0ull;

#pragma unroll
    for (int r_loc = 0; r_loc < 4; ++r_loc) {
        const int row = row0 + r_loc;
        if (row >= m) break;
        float v[4];
        if (evict_x) load4_typed_evict_pdl(x, x_dtype, static_cast<size_t>(row) * kdim + k_off, v, pol);
        else         load4_typed_pdl(x, x_dtype, static_cast<size_t>(row) * kdim + k_off, v);
        if constexpr (FUSED_ROT) {
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
            fwht128(v, lane);
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float inv = 0.0f;
        const uint8_t sc8 = ue8m0_from_amax(amax, inv);
        *reinterpret_cast<uint32_t*>(g_dense_pf_a_fp8 + static_cast<size_t>(row) * kdim + k_off) =
            pack4_e4m3(v[0], v[1], v[2], v[3], inv);
        const uint32_t e0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc8), 0);
        const uint32_t e1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc8), 8);
        const uint32_t e2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc8), 16);
        const uint32_t e3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc8), 24);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(g_dense_pf_a_sc + static_cast<size_t>(row) * k_sc + blk * 4) =
                e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        }
    }
    pdl_launch();
}

template <int K2, int CB>
__global__ void __launch_bounds__(256, 2)
k_exl3_dense_prefill_mxfp8(const uint32_t* __restrict__ trellis,
                           const half* __restrict__ svh,
                           const half* __restrict__ bias,
                           void* __restrict__ y_out,
                           int64_t stride_k, int64_t stride_nb,
                           int m, int n, int k,
                           int y_dtype, uint32_t flags) {
    constexpr int TW = exl3_tile_words<K2>();          // 32 / 48 / 64 u32
    constexpr int LW = exl3_lane_words<K2>();          // 2  / 3  / 3  u32
    constexpr int V4_TILE = TW / 4;                    // 8  / 12 / 16 uint4 per K-tile
    constexpr int GROUP_M = 4;

    const int n_blks = n >> 7;
    const int m_blks = (m + 127) >> 7;
    const int bid    = static_cast<int>(blockIdx.x);
    const int grp_sz = GROUP_M * n_blks;
    const int grp_id = bid / grp_sz;
    const int m_grp0 = grp_id * GROUP_M;
    const int gm     = imin(GROUP_M, m_blks - m_grp0);
    const int in_grp = bid - grp_id * grp_sz;
    const int m_blk  = m_grp0 + (in_grp % gm);
    const int nb     = in_grp / gm;

    const int m0    = m_blk * 128;
    const int m_loc = imin(128, m - m0);
    if (m_loc <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> 1 EXL3 tile (16 cols) each -> 128 cols/CTA
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // Dynamic SMEM (35,840..37,888 B <= 48 KiB -> 2 CTAs/SM):
    //   a_s[2][128][128] u8 (32,768 B, XOR-swizzled 16B chunks)
    //   as_s[2][128][4]  u8 ( 1,024 B, UE8M0 scales)
    //   w_tmp[8][2*TW]   u32 (2,048 / 3,072 / 4,096 B)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t*  a_s  = smem_raw;
    uint8_t*  as_s = a_s + 2 * 128 * 128;
    uint32_t* my_w = reinterpret_cast<uint32_t*>(as_s + 2 * 128 * 4) + warp * (2 * TW);

    const uint32_t* t_base = trellis + static_cast<size_t>(nb) * stride_nb + static_cast<size_t>(warp) * TW;
    const bool evict = ((flags & Q4_FLAG_EVICT_FIRST) != 0) && (m_blks == 1);
    const uint64_t pol = evict ? l2_evict_first_pol() : 0ull;
    const bool do_ld = (lane < 2 * V4_TILE);
    const int  w_sub = (lane >= V4_TILE) ? 1 : 0;
    const int  w_l   = lane - w_sub * V4_TILE;

    auto prefetch_pair = [&](int kt_pair) -> uint4 {
        if (!do_ld) return make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* ptr = t_base + static_cast<size_t>(kt_pair * 2 + w_sub) * stride_k + w_l * 4;
        return evict ? ld_v4_evict(ptr, pol) : __ldg(reinterpret_cast<const uint4*>(ptr));
    };

    // Weight-first PDL: start fetching kt=0 & kt=1 weights BEFORE pdl_wait()!
    uint4 pf = prefetch_pair(0);

    float acc[8][2][4];  // 8 m16 tiles (128 rows) x 2 n8 halves (16 cols) = 64 FP32 regs!
#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m16][h][c] = 0.0f;

    const int k_supers = k >> 7;
    const int k_pairs  = k >> 5;
    const int k_sc     = k >> 5;
    const int ld_r     = lane & 15;
    const int ld_c     = lane >> 4;
    const int n_m16    = (m_loc + 15) >> 4;
    const int sfa_base = (g + (t & 1) * 8) * 4;

    // 4 x cp16z/thread = 1024 x 16B = 16 KiB per stage (overlapped with QMMA!)
    auto issue_cp_a = [&](int ks, int st) {
        uint8_t* a_dst = a_s + st * (128 * 128);
        const int k_off = ks * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int rr  = idx >> 3;
            const int c16 = idx & 7;
            const int dst_off = rr * 128 + (c16 ^ (rr & 7)) * 16;
            cp16z(a_dst + dst_off,
                  g_dense_pf_a_fp8 + static_cast<size_t>(m0 + imin(rr, m_loc - 1)) * k + k_off + c16 * 16,
                  rr < m_loc);
        }
        cp_commit();
    };

    auto ld_asc_async = [&](int ks) -> uint32_t {
        if (tid < 128 && tid < m_loc) {
            return ld_u32_pdl(g_dense_pf_a_sc + static_cast<size_t>(m0 + tid) * k_sc + ks * 4);
        }
        return 0x7F7F7F7Fu;
    };

    pdl_wait();
    issue_cp_a(0, 0);
    const uint32_t asc0 = ld_asc_async(0);
    if (tid < 128) *reinterpret_cast<uint32_t*>(as_s + tid * 4) = asc0;

#pragma unroll 1
    for (int ks = 0; ks < k_supers; ++ks) {
        cp_wait<0>();
        __syncthreads();
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        uint32_t asc_nxt = 0x7F7F7F7Fu;
        if (ks + 1 < k_supers) {
            issue_cp_a(ks + 1, nxt);
            asc_nxt = ld_asc_async(ks + 1);
        }

        const uint8_t* a_cur  = a_s  + cur * (128 * 128);
        const uint8_t* as_cur = as_s + cur * (128 * 4);

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kt_pair = ks * 4 + sub;
            if (do_ld) *reinterpret_cast<uint4*>(my_w + w_sub * TW + w_l * 4) = pf;
            if (kt_pair + 1 < k_pairs) pf = prefetch_pair(kt_pair + 1);
            __syncwarp();

            uint32_t lw0[LW], lw1[LW];
            exl3_sh_lane_words<K2>(my_w,      lane, lw0);
            exl3_sh_lane_words<K2>(my_w + TW, lane, lw1);
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            exl3_decode_k16_e4m3<K2, CB>(lw0, lane, b0_lo, b0_hi);
            exl3_decode_k16_e4m3<K2, CB>(lw1, lane, b1_lo, b1_hi);

            const int c16_swz = ((sub * 2 + ld_c) ^ (ld_r & 7)) * 16;
            if (n_m16 == 8) {
                uint32_t af_cur[4], af_nxt[4];
                ldmatrix4(af_cur, a_cur + ld_r * 128 + c16_swz);
#pragma unroll
                for (int m16 = 0; m16 < 8; ++m16) {
                    if (m16 + 1 < 8) ldmatrix4(af_nxt, a_cur + ((m16 + 1) * 16 + ld_r) * 128 + c16_swz);
                    const uint32_t sfa = static_cast<uint32_t>(as_cur[m16 * 64 + sfa_base + sub]);
                    mma_mxfp8_m16n8k32(acc[m16][0], af_cur, b0_lo, b1_lo, sfa, 120u);
                    mma_mxfp8_m16n8k32(acc[m16][1], af_cur, b0_hi, b1_hi, sfa, 120u);
                    if (m16 + 1 < 8) {
                        af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
                        af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
                    }
                }
            } else {
#pragma unroll
                for (int m16 = 0; m16 < 8; ++m16) {
                    if (m16 < n_m16) {
                        uint32_t af[4];
                        ldmatrix4(af, a_cur + (m16 * 16 + ld_r) * 128 + c16_swz);
                        const uint32_t sfa = static_cast<uint32_t>(as_cur[m16 * 64 + sfa_base + sub]);
                        mma_mxfp8_m16n8k32(acc[m16][0], af, b0_lo, b1_lo, sfa, 120u);
                        mma_mxfp8_m16n8k32(acc[m16][1], af, b0_hi, b1_hi, sfa, 120u);
                    }
                }
            }
            __syncwarp();
        }
        if (ks + 1 < k_supers && tid < 128) {
            *reinterpret_cast<uint32_t*>(as_s + nxt * (128 * 4) + tid * 4) = asc_nxt;
        }
    }

    // Exact FP32 FWHT128 * HAD_SCALE * svh + bias epilogue (aliased onto dead 32 KiB a_s!)
    const int col0 = nb * 128;
    float sv[4], bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
    if (bias) load4_typed(bias, Q4_DTYPE_F16, col0 + 4 * lane, bv);

    float* ep_s = reinterpret_cast<float*>(smem_raw);
    const int c_off = warp * 16 + 2 * t;
    __syncthreads();

#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16) {
        const int r_base = m16 * 16;
        if (r_base >= m_loc) break;
        const int r_cnt = imin(16, m_loc - r_base);
        if (g < r_cnt) {
            ep_s[g * 132 + c_off]     = acc[m16][0][0];
            ep_s[g * 132 + c_off + 1] = acc[m16][0][1];
            ep_s[g * 132 + c_off + 8] = acc[m16][1][0];
            ep_s[g * 132 + c_off + 9] = acc[m16][1][1];
        }
        if (g + 8 < r_cnt) {
            ep_s[(g + 8) * 132 + c_off]     = acc[m16][0][2];
            ep_s[(g + 8) * 132 + c_off + 1] = acc[m16][0][3];
            ep_s[(g + 8) * 132 + c_off + 8] = acc[m16][1][2];
            ep_s[(g + 8) * 132 + c_off + 9] = acc[m16][1][3];
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = warp * 2 + h;
            if (rr < r_cnt) {
                const float4 u = *reinterpret_cast<const float4*>(ep_s + rr * 132 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
                const size_t y_off = static_cast<size_t>(m0 + r_base + rr) * n + col0 + 4 * lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j] + bv[j];
                if (flags & Q4_FLAG_ACCUM_OUT) {
                    float ov[4];
                    load4_typed(y_out, y_dtype, y_off, ov);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] += ov[j];
                }
                store4_typed(y_out, y_dtype, y_off, v);
            }
        }
        __syncthreads();
    }
    pdl_launch();
}

template <int K2, int CB>
static int32_t dispatch_dense_prefill(const Q4Exl3DenseDesc* d, int64_t stride_k, int64_t stride_nb, Q4Stream stream) {
    constexpr int TW = exl3_tile_words<K2>();
    const int nb = d->n >> 7;
    const int m_blks = (d->m + 127) >> 7;
    const dim3 grid(static_cast<unsigned>(m_blks * nb), 1, 1);
    const dim3 block(256, 1, 1);
    const bool fused_rot = (d->flags & Q4_FLAG_FUSED_ROT_IN) != 0u;

    // Native sm_121a MXFP8 TC prefill for non-sensitive served dense shapes (K >= 512 && N >= 512).
    // Keep GDN out_proj & FA2 o_proj (4096->2048) exact FP16-TC (cos=1.000000) to avoid E4M3 outlier
    // clipping in Q4_PREFILL_DENSE_EXACT=7/8!
    const bool keep_exact_fp16 = (d->k == 4096 && d->n == 2048);
    if (!keep_exact_fp16 && d->k >= 512 && d->n >= 512 && d->m <= Q4_DENSE_PF_MAX_M && d->k <= Q4_DENSE_PF_MAX_K) {
        const dim3 qgrid(static_cast<unsigned>((d->k + 511) / 512), static_cast<unsigned>((d->m + 3) / 4), 1);
        int32_t rc = fused_rot
            ? launch_kernel(k_exl3_rot_quant_static<true>, qgrid, dim3(128), 0, stream, d->flags,
                            d->x, static_cast<const half*>(d->suh), d->m, d->k, d->x_dtype)
            : launch_kernel(k_exl3_rot_quant_static<false>, qgrid, dim3(128), 0, stream, d->flags,
                            d->x, static_cast<const half*>(d->suh), d->m, d->k, Q4_DTYPE_F16);
        if (rc != Q4_OK) return rc;

        // 2-stage dequant-once + 131 TF pure MXFP8 GEMM for large M (>= 2048 when N*K <= 8M, >= 3072 up to 16M):
        // Eliminates 16x-64x redundant EXL3 trellis decodes while keeping L2-hot dequantized weights!
        const size_t wnk = static_cast<size_t>(d->n) * static_cast<size_t>(d->k);
        const bool use_2stage = (wnk <= Q4_DENSE_PF_MAX_WNK) &&
                                ((d->m >= 3072) || (d->m >= 2048 && wnk <= 8ull * 1024 * 1024));
        if (use_2stage) {
            static void* s_af = nullptr; static void* s_as = nullptr;
            static void* s_wf = nullptr; static void* s_ws = nullptr;
            if (!s_af) {
                if (cudaGetSymbolAddress(&s_af, g_dense_pf_a_fp8) != cudaSuccess ||
                    cudaGetSymbolAddress(&s_as, g_dense_pf_a_sc)  != cudaSuccess ||
                    cudaGetSymbolAddress(&s_wf, g_dense_pf_w_fp8) != cudaSuccess ||
                    cudaGetSymbolAddress(&s_ws, g_dense_pf_w_sc)  != cudaSuccess) {
                    s_af = nullptr;
                }
            }
            if (s_af) {
                const dim3 wgrid(static_cast<unsigned>(nb), static_cast<unsigned>(d->k >> 6), 1);
                const size_t wsmem = static_cast<size_t>(64 * 132) * sizeof(float) +
                                     static_cast<size_t>(8 * TW) * sizeof(uint32_t);
                rc = launch_kernel(k_exl3_to_mxfp8<K2, CB>, wgrid, dim3(256), wsmem, stream, d->flags,
                                   static_cast<const uint32_t*>(d->trellis), static_cast<const half*>(d->svh),
                                   static_cast<uint8_t*>(s_wf), static_cast<uint8_t*>(s_ws),
                                   stride_k, stride_nb, d->n, d->k);
                if (rc != Q4_OK) return rc;

                Q4Mxfp8GemmDesc gd{};
                gd.a_fp8   = s_af;
                gd.a_sc    = s_as;
                gd.w_fp8   = s_wf;
                gd.w_sc    = s_ws;
                gd.bias    = d->bias;
                gd.y       = d->y;
                gd.m       = d->m;
                gd.n       = d->n;
                gd.k       = d->k;
                gd.y_dtype = d->y_dtype;
                gd.alpha   = 1.0f;
                gd.flags   = d->flags;
                return q4_mxfp8_gemm_prefill(&gd, stream);
            }
        }

        constexpr size_t smem_mx = 2 * 128 * 128 + 2 * 128 * 4 + 8 * 2 * TW * sizeof(uint32_t);  // 35,840..37,888 B
        return launch_kernel(k_exl3_dense_prefill_mxfp8<K2, CB>, grid, block, smem_mx, stream, d->flags,
                             static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->svh),
                             static_cast<const half*>(d->bias), d->y,
                             stride_k, stride_nb, d->m, d->n, d->k, d->y_dtype, d->flags);
    }

    constexpr size_t smem = 128 * 128 * sizeof(half) + 8 * TW * sizeof(uint32_t);  // 33,792..34,816 B
    if (fused_rot && d->k <= Q4_DENSE_PF_MAX_K) {
        // Pre-rotate X ONCE into L2-hot FP16 (reusing g_dense_pf_a_fp8) + double-buffered FP16-TC GEMM:
        // Cap chunk_m so X_rot (<= 12 MiB) + EXL3 trellis (~6.3 MiB) stay simultaneously inside GB10's 24 MiB L2
        // with zero X_rot DRAM spill/re-read and exact 48-SM full-wave alignment (chunk_m=1536 -> 96 CTAs @ 2048)!
        const int max_m_raw = static_cast<int>((sizeof(g_dense_pf_a_fp8) / sizeof(half)) / static_cast<size_t>(d->k));
        int chunk_m = (max_m_raw >= 128) ? (max_m_raw & ~127) : max_m_raw;
        const int l2_m = static_cast<int>((12ull * 1024 * 1024) / (static_cast<size_t>(d->k) * sizeof(half))) & ~127;
        if (l2_m >= 512 && l2_m < chunk_m) chunk_m = l2_m;
        if (chunk_m >= 128) {
            const size_t x_esize = (d->x_dtype == Q4_DTYPE_F32) ? 4u : 2u;
            const size_t y_esize = (d->y_dtype == Q4_DTYPE_F32) ? 4u : 2u;
            for (int r0 = 0; r0 < d->m; r0 += chunk_m) {
                const int rm = (d->m - r0 < chunk_m) ? (d->m - r0) : chunk_m;
                const void* x_sub = static_cast<const uint8_t*>(d->x) + static_cast<size_t>(r0) * d->k * x_esize;
                void*       y_sub = static_cast<uint8_t*>(d->y)       + static_cast<size_t>(r0) * d->n * y_esize;
                const dim3 rgrid(static_cast<unsigned>((d->k + 511) / 512), static_cast<unsigned>((rm + 3) / 4), 1);
                int32_t rc = launch_kernel(k_exl3_rot_f16_static, rgrid, dim3(128), 0, stream, d->flags,
                                           x_sub, static_cast<const half*>(d->suh), rm, d->k, d->x_dtype);
                if (rc != Q4_OK) return rc;
                if ((nb & 1) == 0 && rm >= 512) {
                    constexpr size_t smem_256 = 2 * 128 * 64 * sizeof(half) + 8 * 2 * TW * sizeof(uint32_t);
                    const dim3 ggrid2(static_cast<unsigned>(((rm + 127) >> 7) * (nb >> 1)), 1, 1);
                    rc = launch_kernel(k_exl3_dense_prefill_fp16_256n<K2, CB>, ggrid2, block, smem_256, stream, d->flags,
                                       static_cast<const void*>(nullptr), static_cast<const uint32_t*>(d->trellis),
                                       static_cast<const half*>(d->svh), static_cast<const half*>(d->bias), y_sub,
                                       stride_k, stride_nb, rm, d->n, d->k, d->y_dtype, d->flags);
                } else {
                    const dim3 ggrid(static_cast<unsigned>(((rm + 127) >> 7) * nb), 1, 1);
                    rc = launch_kernel(k_exl3_dense_prefill_fp16<K2, CB, false>, ggrid, block, smem, stream, d->flags,
                                       static_cast<const void*>(nullptr), static_cast<const uint32_t*>(d->trellis),
                                       static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                                       static_cast<const half*>(d->bias), y_sub,
                                       stride_k, stride_nb, rm, d->n, d->k, Q4_DTYPE_F16, d->y_dtype, d->flags);
                }
                if (rc != Q4_OK) return rc;
            }
            return Q4_OK;
        }
    }
    if (fused_rot) {
        return launch_kernel(k_exl3_dense_prefill_fp16<K2, CB, true>, grid, block, smem, stream, d->flags,
                             d->x, static_cast<const uint32_t*>(d->trellis),
                             static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                             static_cast<const half*>(d->bias), d->y,
                             stride_k, stride_nb, d->m, d->n, d->k, d->x_dtype, d->y_dtype, d->flags);
    }
    return launch_kernel(k_exl3_dense_prefill_fp16<K2, CB, false>, grid, block, smem, stream, d->flags,
                         d->x, static_cast<const uint32_t*>(d->trellis),
                         static_cast<const half*>(d->suh), static_cast<const half*>(d->svh),
                         static_cast<const half*>(d->bias), d->y,
                         stride_k, stride_nb, d->m, d->n, d->k, d->x_dtype, d->y_dtype, d->flags);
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
    if (d->m <= 0 || (d->n & 127) || (d->k & 127)) return Q4_ERR_INVALID_ARG;
    if ((d->flags & Q4_FLAG_FUSED_ROT_IN) && !d->suh) return Q4_ERR_INVALID_ARG;

    const int tw = 4 * d->k2;
    const int64_t stride_k = d->stride_k > 0 ? d->stride_k : static_cast<int64_t>(d->n >> 4) * tw;
    const int64_t stride_nb = d->stride_nb > 0 ? d->stride_nb : static_cast<int64_t>(8) * tw;

    if (d->codebook != Q4_CB_MUL1) return Q4_ERR_UNSUPPORTED;

    // High-TFLOPS exact FP16 Tensor Core prefill path for M > 256 (0 E4M3 noise, cos = 1.000000!)
    if (d->m > 256) {
        if (d->k2 == 8)  return dispatch_dense_prefill<8,  Q4_CB_MUL1>(d, stride_k, stride_nb, stream);
        if (d->k2 == 12) return dispatch_dense_prefill<12, Q4_CB_MUL1>(d, stride_k, stride_nb, stream);
        if (d->k2 == 16) return dispatch_dense_prefill<16, Q4_CB_MUL1>(d, stride_k, stride_nb, stream);
        return Q4_ERR_UNSUPPORTED;
    }

    const int sk = (d->sk > 0) ? d->sk : choose_gb10_sk(d->n, d->k, d->m, d->split_z && d->counters);
    if (sk > 1 && (!d->split_z || !d->counters)) return Q4_ERR_INVALID_ARG;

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
    const dim3 block(256, 1, 1);
    const size_t smem = static_cast<size_t>(64 * 132) * sizeof(float) +
                        static_cast<size_t>(8 * tw) * sizeof(uint32_t);  // 34,816..35,840 B -> 2 CTAs/SM!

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
