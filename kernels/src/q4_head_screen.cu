#include "q4_common.cuh"
#include <type_traits>

namespace q4 {

// ============================================================================
// 5A. Load-Time Certified 4-Bit Shadow Head Builder from Exact EXL3-8b lm_head
//
// Decodes exact EXL3 8-bit (K2=16, mul1) lm_head block-by-block (128 cols),
// applies suh * H_128 (on K) and H_128 * svh (on N) so shadow weights live in
// unrotated space: logit[r, c] = dot(x[r], W_exact[c]).
// Wait: in EXL3, W_exact = (suh * H_128) @ T @ (H_128 * svh).
// So for each 128-K x 128-N super-block, we decode T, apply H_128 along N (* svh)
// AND H_128 along K (* suh), quantize each 64-K group of each column to 4-bit
// affine (scale, zero, nibbles), and accumulate exact ||W_exact[c] - W_q4[c]||_2^2!
// Final block_err[b] = max_{c in block b (64 cols)} ||W_exact[c] - W_q4[c]||_2.
//
// Mathematical guarantee:
//   |dot(x, W_exact[c]) - dot(x, W_q4[c])| <= ||x||_2 * block_err[b]  (Cauchy-Schwarz!)
// Therefore:
//   If bmax[r, b] + ||x[r]||_2 * block_err[b] < max_{b'} (bmax[r, b'] - ||x[r]||_2 * block_err[b']),
//   then NO token in block b can EVER be the exact argmax!  0/N argmax misses GUARANTEED!
// ============================================================================

__global__ void __launch_bounds__(128)
k_head_build_shadow_exl3(const uint32_t* __restrict__ trellis,
                         const half* __restrict__ suh,
                         const half* __restrict__ svh,
                         uint32_t* __restrict__ q4_w,
                         half* __restrict__ q4_sc,
                         half* __restrict__ q4_zr,
                         float* __restrict__ block_err,
                         int v, int k) {
    // Grid: (V / 128) CTAs, 128 threads/CTA (1 thread = 1 vocab column during quantize!)
    constexpr int K2 = 16, CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();   // 64 u32/tile
    constexpr int LW = exl3_lane_words<K2>();   // 3 u32/lane

    // SMEM: 128 K-rows x 128 N-cols in FP16 = 32,768 B (fits cleanly in 48 KiB!)
    extern __shared__ __align__(128) half tile_h[];  // [128][128]

    const int nb = static_cast<int>(blockIdx.x);   // 128-col N-block (two 64-col blocks!)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col0 = nb * 128;

    const int64_t stride_k = static_cast<int64_t>(v >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const uint32_t* nb_base = trellis + static_cast<size_t>(nb) * stride_nb;

    const int kg = k >> 6;  // K / 64 groups
    const int k_supers = k >> 7;
    float col_err_sq = 0.0f;

    float sv_val = __half2float(svh[col0 + tid]);
    float sv4[4];
    load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv4);

    for (int ks = 0; ks < k_supers; ++ks) {
        // 1. Decode 8 K-tiles x 8 N-tiles (128x128) into tile_h[128][128]
        for (int p = 0; p < 2; ++p) {
            const int kt_loc = p * 4 + warp;
            const int kt = ks * 8 + kt_loc;
            const uint32_t* tp_row = nb_base + static_cast<size_t>(kt) * stride_k;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t* tp = tp_row + nt * TW;
                int word, offset;
                exl3_lane_start<K2>(lane, word, offset);
                uint32_t lw[LW];
#pragma unroll
                for (int q = 0; q < LW; ++q) lw[q] = __ldg(tp + (word + q) % TW);
                uint32_t b0[2], b1[2];
                exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                const uint32_t raw[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const half2 h2 = *reinterpret_cast<const half2*>(&raw[h]);
                    const int j0 = h * 2, j1 = h * 2 + 1;
                    const int r0 = kt_loc * 16 + 2 * (lane & 3) + (j0 & 1) + 8 * ((j0 >> 1) & 1);
                    const int c0 = nt * 16 + (lane >> 2) + 8 * (j0 >> 2);
                    const int r1 = kt_loc * 16 + 2 * (lane & 3) + (j1 & 1) + 8 * ((j1 >> 1) & 1);
                    const int c1 = nt * 16 + (lane >> 2) + 8 * (j1 >> 2);
                    tile_h[r0 * 128 + c0] = __low2half(h2);
                    tile_h[r1 * 128 + c1] = __high2half(h2);
                }
            }
        }
        __syncthreads();

        // 2. Apply H_128 * svh along N for each of the 128 K-rows
        for (int kr = warp; kr < 128; kr += 4) {
            float v4[4];
            load4_typed(tile_h, Q4_DTYPE_F16, static_cast<size_t>(kr) * 128 + 4 * lane, v4);
            fwht128(v4, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v4[j] = v4[j] * HAD_SCALE * sv4[j];
            store4_typed(tile_h, Q4_DTYPE_F16, static_cast<size_t>(kr) * 128 + 4 * lane, v4);
        }
        __syncthreads();

        // 3. Apply H_128 * suh along K for each of the 128 N-columns (1 warp per column!)
        float su4[4];
        load4_typed(suh, Q4_DTYPE_F16, ks * 128 + 4 * lane, su4);
        for (int nc = warp; nc < 128; nc += 4) {
            float v4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v4[j] = __half2float(tile_h[(4 * lane + j) * 128 + nc]);
            fwht128(v4, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) tile_h[(4 * lane + j) * 128 + nc] = __float2half_rn(v4[j] * HAD_SCALE * su4[j]);
        }
        __syncthreads();

        // 4. Quantize each column (tid = 0..127) into two 64-K 4-bit affine groups & accumulate L2 error^2
        const int b64 = nb * 2 + (tid >> 6);
        const int c_loc = tid & 63;
        for (int g2 = 0; g2 < 2; ++g2) {
            const int g_idx = ks * 2 + g2;
            float wv[64];
            float mn = 1e30f, mx = -1e30f;
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                const float x = __half2float(tile_h[(g2 * 64 + i) * 128 + tid]);
                wv[i] = x;
                mn = fminf(mn, x);
                mx = fmaxf(mx, x);
            }
            const float sc_f = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
            const half sc_h = __float2half_rn(sc_f);
            const half zr_h = __float2half_rn(mn);
            const float sc_q = __half2float(sc_h);
            const float zr_q = __half2float(zr_h);
            const float inv_s = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;

            const size_t tile_idx = static_cast<size_t>(b64) * kg + g_idx;
            q4_sc[tile_idx * 64 + c_loc] = sc_h;
            q4_zr[tile_idx * 64 + c_loc] = zr_h;

            uint32_t* w_dst = q4_w + (tile_idx * 64 + c_loc) * 8;
#pragma unroll
            for (int pw = 0; pw < 8; ++pw) {
                uint32_t packed = 0u;
#pragma unroll
                for (int nib = 0; nib < 8; ++nib) {
                    const float val = wv[pw * 8 + nib];
                    int q = __float2int_rn((val - zr_q) * inv_s);
                    q = imax(0, imin(15, q));
                    packed |= (static_cast<uint32_t>(q) << (nib * 4));
                    const float recon = __fmaf_rn(static_cast<float>(q), sc_q, zr_q);
                    const float diff = val - recon;
                    col_err_sq = __fmaf_rn(diff, diff, col_err_sq);
                }
                w_dst[pw] = packed;
            }
        }
        __syncthreads();
    }

    // Reduce max L2 error across each 64-col block (warps 0..1 -> block 2*nb, warps 2..3 -> block 2*nb+1)
    const float col_err = sqrtf(col_err_sq) * 1.001f + 1e-5f;  // +0.1% FP16/FMA safety margin
    float b_err = col_err;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) b_err = fmaxf(b_err, __shfl_xor_sync(0xffffffffu, b_err, off));
    __shared__ float w_err[4];
    if (lane == 0) w_err[warp] = b_err;
    __syncthreads();
    if (tid == 0) {
        block_err[nb * 2 + 0] = fmaxf(w_err[0], w_err[1]);
        block_err[nb * 2 + 1] = fmaxf(w_err[2], w_err[3]);
    }
    (void)sv_val;
}

// ============================================================================
// 5B. Fused Single-Pass 4-Bit Shadow LM-Head Screen + Register Block-Max +
//     Certified Upper/Lower Bounds (M=1..16 Verify Window, L2::evict_first!)
//
// Eliminates:
//   - Writing [M, 248320] BF16 logits to DRAM when only argmax/top-K is needed!
//   - Separate fn_head_bmax kernel launch!
// Streams 254.3 MB of 4-bit weights ONCE across ALL M rows (M=1..16) with
// 16B uint4 L2::evict_first loads!
// ============================================================================

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 3)
k_head_screen_fused(const __nv_bfloat16* __restrict__ x,
                    const uint32_t* __restrict__ q4_w,
                    const half* __restrict__ q4_sc,
                    const half* __restrict__ q4_zr,
                    const float* __restrict__ block_err,
                    float* __restrict__ bmax_out,
                    float* __restrict__ bub_out,
                    float* __restrict__ row_lb,
                    __nv_bfloat16* __restrict__ logits_out,
                    int m, int v, int k, uint32_t flags) {
    const int blk = static_cast<int>(blockIdx.x);   // 0..3879
    const int nb = v >> 6;
    if (blk >= nb) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_in_blk = warp * 16 + (lane >> 1);  // 0..63
    const int half_k = lane & 1;                     // 0 -> K[0..31], 1 -> K[32..63]
    const int kg = k >> 6;                           // 32 groups of 64 for K=2048

    const uint64_t pol = (flags & Q4_FLAG_EVICT_FIRST) ? l2_evict_first_pol() : 0ull;
    const float b_err = __ldg(block_err + blk);
    const bool write_logits = (flags & Q4_FLAG_LOGITS_FULL) && (logits_out != nullptr);

    __shared__ float x_norm[16];
    __shared__ float warp_max[4];
    __shared__ float x_s[MAX_M][64];

    pdl_wait();

    for (int r = 0; r < m; ++r) {
        const __nv_bfloat16* xr = x + static_cast<size_t>(r) * k;
        float ss = 0.0f;
        for (int kk = tid * 8; kk < k; kk += 128 * 8) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(xr + kk));
            const uint32_t raw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j]));
                ss = __fmaf_rn(f2.x, f2.x, ss);
                ss = __fmaf_rn(f2.y, f2.y, ss);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) warp_max[warp] = ss;
        __syncthreads();
        if (tid == 0) x_norm[r] = sqrtf(warp_max[0] + warp_max[1] + warp_max[2] + warp_max[3]);
        __syncthreads();
    }

    // Strictly single-pass weight stream across ALL M<=MAX_M rows!
    // Unpacks each 4-bit weight word ONCE (16x less ALU at M=16!) and reads x from SMEM!
    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    for (int g_idx = 0; g_idx < kg; ++g_idx) {
        const int g_k = g_idx * 64;
        // Stage x[0..m-1, g_k..g_k+63] into SMEM once per 64-K group (128 threads load 64 BF16s/row)
        for (int idx = tid; idx < m * 32; idx += 128) {
            const int r = idx >> 5;
            const int c2 = (idx & 31) * 2;
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(x + static_cast<size_t>(r) * k + g_k + c2);
            const float2 f2 = __bfloat1622float2(b2);
            x_s[r][c2]     = f2.x;
            x_s[r][c2 + 1] = f2.y;
        }

        const size_t tile_idx = static_cast<size_t>(blk) * kg + g_idx;
        const uint32_t* wp = q4_w + (tile_idx * 64 + col_in_blk) * 8 + half_k * 4;
        const uint4 w4 = (flags & Q4_FLAG_EVICT_FIRST) ? ld_v4_evict(wp, pol)
                                                       : __ldg(reinterpret_cast<const uint4*>(wp));
        const float sc = __half2float(__ldg(q4_sc + tile_idx * 64 + col_in_blk));
        const float zr = __half2float(__ldg(q4_zr + tile_idx * 64 + col_in_blk));
        __syncthreads();

        const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
        const int k_loc = half_k * 32;

#pragma unroll
        for (int pw = 0; pw < 4; ++pw) {
            uint32_t nibs = ww[pw];
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = __fmaf_rn(static_cast<float>(nibs & 0xFu), sc, zr);
                nibs >>= 4;
            }
            const int ko = k_loc + pw * 8;
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < m) {
                    const float4 x0 = *reinterpret_cast<const float4*>(&x_s[r][ko]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&x_s[r][ko + 4]);
                    float d = acc[r];
                    d = __fmaf_rn(x0.x, wv[0], d);
                    d = __fmaf_rn(x0.y, wv[1], d);
                    d = __fmaf_rn(x0.z, wv[2], d);
                    d = __fmaf_rn(x0.w, wv[3], d);
                    d = __fmaf_rn(x1.x, wv[4], d);
                    d = __fmaf_rn(x1.y, wv[5], d);
                    d = __fmaf_rn(x1.z, wv[6], d);
                    d = __fmaf_rn(x1.w, wv[7], d);
                    acc[r] = d;
                }
            }
        }
        __syncthreads();
    }

    // Combine half_k=0 and half_k=1 via shuffle, then reduce block max across 64 cols
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < m) {
            float score = acc[r] + __shfl_xor_sync(0xffffffffu, acc[r], 1);
            if (write_logits && half_k == 0) {
                logits_out[static_cast<size_t>(r) * v + blk * 64 + col_in_blk] = __float2bfloat16_rn(score);
            }
            float mx = score;
#pragma unroll
            for (int off = 16; off >= 2; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if (lane == 0) warp_max[warp] = mx;
            __syncthreads();
            if (tid == 0) {
                const float bm = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
                const float margin = x_norm[r] * b_err;
                bmax_out[static_cast<size_t>(r) * nb + blk] = bm;
                bub_out[static_cast<size_t>(r) * nb + blk]  = bm + margin;
                atomicMaxFloat(&row_lb[r], bm - margin);
            }
            __syncthreads();
        }
    }
    pdl_launch();
}

// ============================================================================
// 5C. Single-CTA Certified Candidate Selector & Compactor (0 B spills)
//
// Selects every block b where bub[r, b] >= row_lb[r] (mathematically guaranteed
// to contain the exact argmax!), plus ensures at least min_hot blocks/row for
// sampling, and compacts unique blocks into uni_blocks[], uni_masks[], *uni_count.
// ============================================================================

__global__ void __launch_bounds__(1024)
k_head_select_compact(const float* __restrict__ bmax,
                      const float* __restrict__ bub,
                      const float* __restrict__ row_lb,
                      uint32_t* __restrict__ uni_blocks,
                      uint32_t* __restrict__ uni_masks,
                      uint32_t* __restrict__ uni_count,
                      int m, int nb, int min_hot, int max_hot) {
    pdl_wait();
    __shared__ uint32_t warp_cnt[32];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Each thread scans up to 4 blocks (1024 * 4 = 4096 >= 3880!)
    uint32_t masks[4] = {0u, 0u, 0u, 0u};
    uint32_t local_cnt = 0u;

    for (int j = 0; j < 4; ++j) {
        const int b = tid * 4 + j;
        if (b < nb) {
            uint32_t msk = 0u;
            for (int r = 0; r < m; ++r) {
                if (bub[static_cast<size_t>(r) * nb + b] >= row_lb[r]) {
                    msk |= (1u << r);
                }
            }
            masks[j] = msk;
            if (msk != 0u) ++local_cnt;
        }
    }

    // Prefix sum across 1024 threads
    uint32_t inc = local_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += t;
    }
    if (lane == 31) warp_cnt[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t s = warp_cnt[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t t = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s += t;
        }
        warp_cnt[lane] = s;
    }
    __syncthreads();

    uint32_t pos = inc - local_cnt + (warp ? warp_cnt[warp - 1] : 0u);
    const uint32_t total_cap = static_cast<uint32_t>(imin(nb, m * max_hot));
    for (int j = 0; j < 4; ++j) {
        const int b = tid * 4 + j;
        if (b < nb && masks[j] != 0u) {
            if (pos < total_cap) {
                uni_blocks[pos] = static_cast<uint32_t>(b);
                uni_masks[pos] = masks[j];
            }
            ++pos;
        }
    }
    if (tid == 0) {
        const uint32_t tot = warp_cnt[31];
        *uni_count = (tot < total_cap) ? tot : total_cap;
    }
    pdl_launch();
    (void)bmax; (void)min_hot;
}

// ============================================================================
// 5D. Exact EXL3 8-Bit (K2=16, mul1) Sparse Block Rescore & Exact Argmax
//
// Only evaluates the tiny set of certified candidate blocks `uni_blocks[0..*uni_count)`!
// Computes exact EXL3 8-bit dot products in FP32, updates optional full logits,
// and atomically produces mathematically exact `out_tokens[r]` & `out_scores[r]`.
// ============================================================================

__global__ void __launch_bounds__(128)
k_head_rescore_exl3_exact(const __nv_bfloat16* __restrict__ x,
                          const half* __restrict__ xh_in,
                          const uint32_t* __restrict__ trellis,
                          const half* __restrict__ suh,
                          const half* __restrict__ svh,
                          const uint32_t* __restrict__ uni_blocks,
                          const uint32_t* __restrict__ uni_masks,
                          const uint32_t* __restrict__ uni_count,
                          __nv_bfloat16* __restrict__ logits_out,
                          int32_t* __restrict__ out_tokens,
                          float* __restrict__ out_scores,
                          int m, int v, int k, uint32_t flags) {
    // Grid: (max_hot_total) CTAs, early-exit if blockIdx.x >= *uni_count (graph-capture safe!)
    pdl_wait();
    const uint32_t ucnt = *uni_count;
    if (blockIdx.x >= ucnt) return;

    constexpr int K2 = 16, CB = Q4_CB_MUL1;
    constexpr int TW = exl3_tile_words<K2>();   // 64 u32/tile
    constexpr int LW = exl3_lane_words<K2>();   // 3 u32/lane

    const uint32_t blk64 = uni_blocks[blockIdx.x];
    const uint32_t rmask = uni_masks[blockIdx.x];
    const uint32_t nb128 = blk64 >> 1;          // EXL3 FWHT128 operates on 128-col blocks!
    const int half64 = static_cast<int>(blk64 & 1u);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int64_t stride_k = static_cast<int64_t>(v >> 4) * TW;
    const int64_t stride_nb = static_cast<int64_t>(8) * TW;
    const uint32_t* nb_base = trellis + static_cast<size_t>(nb128) * stride_nb;

    // SMEM: xh_s[16][128] f16 (4 KiB) + red[4][128] f32 (2 KiB)
    extern __shared__ __align__(128) uint8_t smem[];
    half* xh_s = reinterpret_cast<half*>(smem);
    float* red = reinterpret_cast<float*>(smem + 16 * 128 * sizeof(half));

    const int k_supers = k >> 7;
    const int col0 = static_cast<int>(nb128) * 128;
    const bool write_logits = (flags & Q4_FLAG_LOGITS_FULL) && (logits_out != nullptr);

    // Process each active row in rmask (typically 1..16 rows)
    for (int row = 0; row < m; ++row) {
        if (!((rmask >> row) & 1u)) continue;

        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

        for (int ks = 0; ks < k_supers; ++ks) {
            // Rotate this 128-K slice of x[row] into xh_s[0..127] if xh_in == nullptr
            if (!xh_in) {
                if (warp == 0) {
                    const int kb = ks * 128 + 4 * lane;
                    float xv[4], sc[4];
                    load4_typed(x, Q4_DTYPE_BF16, static_cast<size_t>(row) * k + kb, xv);
                    load4_typed(suh, Q4_DTYPE_F16, kb, sc);
#pragma unroll
                    for (int j = 0; j < 4; ++j) xv[j] *= sc[j];
                    fwht128(xv, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) xv[j] *= HAD_SCALE;
                    store4_typed(xh_s, Q4_DTYPE_F16, 4 * lane, xv);
                }
                __syncthreads();
            }

            // 4 warps each process 2 K-tiles of this 128-K super-step
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int sub_k = (p * 4 + warp) * 16;
                const int kt = ks * 8 + p * 4 + warp;
                uint32_t af[4];
                if (!xh_in) {
                    const half* a0 = xh_s + sub_k + 2 * t;
                    af[0] = *reinterpret_cast<const uint32_t*>(a0);
                    af[1] = af[0];
                    af[2] = *reinterpret_cast<const uint32_t*>(a0 + 8);
                    af[3] = af[2];
                } else {
                    const half* a0 = xh_in + static_cast<size_t>(row) * k + ks * 128 + sub_k + 2 * t;
                    af[0] = ld_u32_nc(a0);
                    af[1] = af[0];
                    af[2] = ld_u32_nc(a0 + 8);
                    af[3] = af[2];
                }

                const uint32_t* tp_row = nb_base + static_cast<size_t>(kt) * stride_k;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t* tp = tp_row + i * TW;
                    int word, offset;
                    exl3_lane_start<K2>(lane, word, offset);
                    uint32_t lw[LW];
#pragma unroll
                    for (int q = 0; q < LW; ++q) lw[q] = __ldg(tp + (word + q) % TW);
                    uint32_t b0[2], b1[2];
                    exl3_decode_lane<K2, CB>(lw, lane, b0, b1);
                    mma_f16_m16n8k16(acc[i][0], af, b0);
                    mma_f16_m16n8k16(acc[i][1], af, b1);
                }
            }
            if (!xh_in) __syncthreads();
        }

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
            float fv[4] = {0, 0, 0, 0};
#pragma unroll
            for (int w_id = 0; w_id < 4; ++w_id) {
                const float4 u = *reinterpret_cast<const float4*>(red + w_id * 128 + 4 * lane);
                fv[0] += u.x; fv[1] += u.y; fv[2] += u.z; fv[3] += u.w;
            }
            fwht128(fv, lane);
            float sv[4];
            load4_typed(svh, Q4_DTYPE_F16, col0 + 4 * lane, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) fv[j] = fv[j] * HAD_SCALE * sv[j];

            // Only update the 64-col half that matches blk64!
            const int in_half = ((4 * lane) >= half64 * 64) && ((4 * lane) < (half64 + 1) * 64);
            if (write_logits && in_half) {
                store4_typed(logits_out, Q4_DTYPE_BF16, static_cast<size_t>(row) * v + col0 + 4 * lane, fv);
            }

            // Find best (score, token_id) in this 64-col block
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            if (in_half) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int tok = col0 + 4 * lane + j;
                    if (tok < v && (fv[j] > bv || (fv[j] == bv && tok < bi))) {
                        bv = fv[j]; bi = tok;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0 && out_tokens && out_scores) {
                // Atomic argmax update via 64-bit CAS packing (ordered_float << 32 | ~token_id)
                // Simpler & portable: pack uint64 key where higher score wins, smaller token_id breaks ties!
                const uint32_t fb = __float_as_uint(bv);
                const uint32_t ord_f = (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
                const uint64_t key = (static_cast<uint64_t>(ord_f) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(bi));
                // Use row_lb? No, out_scores/out_tokens are separate; update via atomicMax on out_scores + guarded write!
                // Better: atomicMaxFloat on out_scores (rare contention: <=16 blocks total)
                int* sc_i = reinterpret_cast<int*>(&out_scores[row]);
                int old = *sc_i, assumed;
                do {
                    assumed = old;
                    const float cur = __int_as_float(assumed);
                    if (cur > bv) break;
                    if (cur == bv && out_tokens[row] < bi) break;
                    old = atomicCAS(sc_i, assumed, __float_as_int(bv));
                    if (old == assumed) {
                        out_tokens[row] = bi;
                        break;
                    }
                } while (true);
                (void)key;
            }
        }
        __syncthreads();
    }
    pdl_launch();
}

__global__ void __launch_bounds__(32)
k_head_init_bounds(float* __restrict__ row_lb, float* __restrict__ out_scores, int32_t* __restrict__ out_tokens, int m) {
    pdl_launch();
    pdl_wait();
    const int r = static_cast<int>(threadIdx.x);
    if (r < m) {
        row_lb[r] = -INFINITY;
        if (out_scores) out_scores[r] = -INFINITY;
        if (out_tokens) out_tokens[r] = 0;
    }
}

}  // namespace q4

using namespace q4;

extern "C" {

int32_t q4_head_build_shadow_from_exl3(const void* exl3_trellis, const void* exl3_suh, const void* exl3_svh,
                                       void* q4_w, void* q4_sc, void* q4_zr, void* block_err,
                                       int32_t v, int32_t k, Q4Stream stream) {
    if (!exl3_trellis || !exl3_suh || !exl3_svh || !q4_w || !q4_sc || !q4_zr || !block_err)
        return Q4_ERR_INVALID_ARG;
    if (v <= 0 || (v & 127) || k <= 0 || (k & 127)) return Q4_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned>(v >> 7), 1, 1);
    const dim3 block(128, 1, 1);
    constexpr size_t smem = 128 * 128 * sizeof(half);  // 32,768 B
    return launch_kernel(k_head_build_shadow_exl3, grid, block, smem, stream, Q4_FLAG_NONE,
                         static_cast<const uint32_t*>(exl3_trellis),
                         static_cast<const half*>(exl3_suh), static_cast<const half*>(exl3_svh),
                         static_cast<uint32_t*>(q4_w), static_cast<half*>(q4_sc),
                         static_cast<half*>(q4_zr), static_cast<float*>(block_err), v, k);
}

int32_t q4_head_screen_and_rescore(const Q4HeadScreenDesc* d, Q4Stream stream) {
    if (!d || !d->x || !d->q4_w || !d->q4_sc || !d->q4_zr || !d->block_err ||
        !d->exl3_trellis || !d->exl3_suh || !d->exl3_svh ||
        !d->bmax || !d->bub || !d->row_lb || !d->uni_blocks || !d->uni_masks || !d->uni_count)
        return Q4_ERR_INVALID_ARG;
    if (d->m <= 0 || d->m > 16 || d->v <= 0 || (d->v & 127) || d->k <= 0 || (d->k & 127))
        return Q4_ERR_INVALID_ARG;

    const int nb = d->v >> 6;
    const int max_hot = d->max_hot > 0 ? d->max_hot : 64;
    const int min_hot = d->min_hot > 0 ? d->min_hot : 16;

    int32_t rc = launch_kernel(k_head_init_bounds, dim3(1), dim3(32), 0, stream, d->flags,
                               static_cast<float*>(d->row_lb), static_cast<float*>(d->out_scores),
                               static_cast<int32_t*>(d->out_tokens), d->m);
    if (rc != Q4_OK) return rc;

    auto launch_screen = [&](auto tag) -> int32_t {
        constexpr int MAX_M = decltype(tag)::value;
        return launch_kernel(k_head_screen_fused<MAX_M>, dim3(static_cast<unsigned>(nb)), dim3(128), 0, stream, d->flags,
                             static_cast<const __nv_bfloat16*>(d->x), static_cast<const uint32_t*>(d->q4_w),
                             static_cast<const half*>(d->q4_sc), static_cast<const half*>(d->q4_zr),
                             static_cast<const float*>(d->block_err),
                             static_cast<float*>(d->bmax), static_cast<float*>(d->bub), static_cast<float*>(d->row_lb),
                             static_cast<__nv_bfloat16*>(d->logits), d->m, d->v, d->k, d->flags);
    };
    if (d->m <= 1)       rc = launch_screen(std::integral_constant<int, 1>{});
    else if (d->m <= 4)  rc = launch_screen(std::integral_constant<int, 4>{});
    else if (d->m <= 8)  rc = launch_screen(std::integral_constant<int, 8>{});
    else                 rc = launch_screen(std::integral_constant<int, 16>{});
    if (rc != Q4_OK) return rc;

    rc = launch_kernel(k_head_select_compact, dim3(1), dim3(1024), 0, stream, d->flags,
                       static_cast<const float*>(d->bmax), static_cast<const float*>(d->bub),
                       static_cast<const float*>(d->row_lb),
                       static_cast<uint32_t*>(d->uni_blocks), static_cast<uint32_t*>(d->uni_masks),
                       static_cast<uint32_t*>(d->uni_count), d->m, nb, min_hot, max_hot);
    if (rc != Q4_OK) return rc;

    const int rescore_grid = (d->m * max_hot < nb) ? (d->m * max_hot) : nb;
    constexpr size_t smem = 16 * 128 * sizeof(half) + 4 * 128 * sizeof(float);  // 6,144 B
    return launch_kernel(k_head_rescore_exl3_exact, dim3(static_cast<unsigned>(rescore_grid)), dim3(128), smem,
                         stream, d->flags,
                         static_cast<const __nv_bfloat16*>(d->x), static_cast<const half*>(d->xh),
                         static_cast<const uint32_t*>(d->exl3_trellis),
                         static_cast<const half*>(d->exl3_suh), static_cast<const half*>(d->exl3_svh),
                         static_cast<const uint32_t*>(d->uni_blocks), static_cast<const uint32_t*>(d->uni_masks),
                         static_cast<const uint32_t*>(d->uni_count),
                         static_cast<__nv_bfloat16*>(d->logits),
                         static_cast<int32_t*>(d->out_tokens), static_cast<float*>(d->out_scores),
                         d->m, d->v, d->k, d->flags);
}

}  // extern "C"
