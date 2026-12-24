// q4_bench.cu — Standalone numerical parity & cold in-graph microbench suite
//               for the qwen4-blood-spark sm_121a CUDA kernel suite.
//
// Usage:
//   ./q4_bench             (runs both --parity and --bench)
//   ./q4_bench --parity    (independent CPU/FP32 reference parity across all 7 families)
//   ./q4_bench --bench     (cold L2-flushed, in-graph-shaped microbenches vs GB10 roof)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "q4_kernels.h"

namespace {

constexpr double GB10_DRAM_ROOF_GBS    = 235.8;   // Measured GB10 sustained DRAM ceiling
constexpr double GB10_MXFP8_ROOF_TFLOP = 148.0;   // Measured GB10 sustained MXFP8 floor (peak ~176)

// Phase 9 & 10 ABI-preserving flag bits (reserved upper bits of desc->flags; q4_kernels.h unchanged):
constexpr uint32_t Q4_FLAG_HC_GATED_RESIDUAL = (1u << 16);
constexpr uint32_t Q4_FLAG_GDN_SIGMOID_GATE  = (1u << 17);
constexpr uint32_t Q4_FLAG_GDN_SSM_FP16      = (1u << 18);
constexpr uint32_t Q4_FLAG_GDN_SSM_BF16      = (1u << 19);

#define Q4_CHECK(expr) do { \
    int32_t _st = (expr); \
    if (_st != Q4_OK) { \
        std::fprintf(stderr, "Q4 ERROR %d (%s) at %s:%d: %s\n", \
                     _st, q4_status_str(_st), __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA ERROR %d (%s) at %s:%d: %s\n", \
                     static_cast<int>(_e), cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

inline int32_t q4_cuda_memcpy_h2d(void* dst, const void* src, uint64_t bytes) {
    int32_t st = q4_cuda_memcpy_h2d_async(dst, src, bytes, nullptr);
    if (st != Q4_OK) return st;
    return q4_cuda_stream_sync(nullptr);
}

inline int32_t q4_cuda_memcpy_d2h(void* dst, const void* src, uint64_t bytes) {
    int32_t st = q4_cuda_memcpy_d2h_async(dst, src, bytes, nullptr);
    if (st != Q4_OK) return st;
    return q4_cuda_stream_sync(nullptr);
}

// Deterministic PRNG
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed) {}
    uint32_t u32() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<uint32_t>((z ^ (z >> 31)) & 0xFFFFFFFFULL);
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f);
    }
};

// 64 MiB L2 flush kernel (GB10 L2 = 24 MiB -> 2.67x full eviction)
__global__ void k_flush_l2(uint4* buf, size_t n_vec, uint32_t salt) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = buf[i];
        v.x ^= salt;
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_vec = 0;
    uint32_t salt = 1;
    void init(size_t bytes = 64ULL * 1024ULL * 1024ULL) {
        n_vec = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf, bytes));
        CUDA_CHECK(cudaMemset(d_buf, 0x5a, bytes));
    }
    void flush(Q4Stream stream) {
        k_flush_l2<<<512, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_buf, n_vec, salt++);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
    }
};

template <typename Fn>
double bench_cold_graph_us(L2Flusher& flusher, Q4Stream stream, Fn&& record_fn, int warmup = 3, int iters = 21) {
    Q4Graph graph = nullptr;
    Q4GraphExec exec = nullptr;
    Q4Event ev0 = nullptr, ev1 = nullptr;
    Q4_CHECK(q4_cuda_event_create(&ev0));
    Q4_CHECK(q4_cuda_event_create(&ev1));

    Q4_CHECK(q4_cuda_graph_begin_capture(stream));
    record_fn();
    Q4_CHECK(q4_cuda_graph_end_capture(stream, &graph));
    Q4_CHECK(q4_cuda_graph_instantiate(graph, &exec));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(stream);
        Q4_CHECK(q4_cuda_graph_launch(exec, stream));
    }
    Q4_CHECK(q4_cuda_stream_sync(stream));

    std::vector<double> times_us;
    times_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush(stream);
        Q4_CHECK(q4_cuda_event_record(ev0, stream));
        Q4_CHECK(q4_cuda_graph_launch(exec, stream));
        Q4_CHECK(q4_cuda_event_record(ev1, stream));
        Q4_CHECK(q4_cuda_event_sync(ev1));
        float ms = 0.0f;
        Q4_CHECK(q4_cuda_event_elapsed_ms(&ms, ev0, ev1));
        times_us.push_back(static_cast<double>(ms) * 1000.0);
    }

    Q4_CHECK(q4_cuda_graph_exec_destroy(exec));
    Q4_CHECK(q4_cuda_graph_destroy(graph));
    Q4_CHECK(q4_cuda_event_destroy(ev0));
    Q4_CHECK(q4_cuda_event_destroy(ev1));

    std::sort(times_us.begin(), times_us.end());
    return times_us[iters / 2];  // median cold in-graph latency (us)
}

// ---- Independent CPU math references ----

void cpu_fwht128(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float sc = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) v[i] *= sc;
}

inline float cpu_mul1_f32(uint32_t s) {
    const uint32_t x = s * 0x83DCD12Du;
    const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    const uint16_t h_bits = static_cast<uint16_t>(0x6400u + bsum);
    __half hh, ha, hb;
    uint16_t a_bits = 0x1eee, b_bits = 0xc931;
    std::memcpy(&hh, &h_bits, 2);
    std::memcpy(&ha, &a_bits, 2);
    std::memcpy(&hb, &b_bits, 2);
    return __half2float(__float2half(__half2float(hh) * __half2float(ha) + __half2float(hb)));
}

inline float cpu_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float cpu_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float cpu_softplus(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

void cpu_decode_exl3_tile(const uint32_t* tile, int k2, float out[16][16]) {
    const int tw = 4 * k2;
    const int nb = k2 >> 1;
    auto funnel_l = [](uint32_t lo, uint32_t hi, int sh) -> uint32_t {
        uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        return static_cast<uint32_t>((comb << sh) >> 32);
    };
    auto win16 = [&](uint32_t hi, uint32_t mid, uint32_t lo, int d) -> uint32_t {
        if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
        if (d < 32)  return funnel_l(mid, hi, d) >> 16;
        if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
        return funnel_l(lo, mid, d - 32) >> 16;
    };
    for (int lane = 0; lane < 32; ++lane) {
        const int first = 4 * lane * k2 + k2 / 2 - 16 + 128 * k2;
        const int word = (first >> 5) % tw;
        const int offset = first & 31;
        const uint32_t w0 = tile[word];
        const uint32_t w1 = tile[(word + 1) % tw];
        const uint32_t w2 = (k2 > 8) ? tile[(word + 2) % tw] : 0u;
        const uint32_t hi = funnel_l(w1, w0, offset);
        const uint32_t mid = funnel_l(w2, w1, offset);
        const uint32_t lo = w2 << offset;
        for (int j = 0; j < 8; ++j) {
            const uint32_t st = win16(hi, mid, lo, j * nb);
            const int r = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            const int c = (lane >> 2) + 8 * (j >> 2);
            out[r][c] = cpu_mul1_f32(st);
        }
    }
}

void cpu_exl3_matvec_ref(const std::vector<float>& x, const std::vector<uint32_t>& trellis,
                         const std::vector<half>& suh, const std::vector<half>& svh,
                         int m, int n, int k, int k2, std::vector<float>& y_out) {
    // 1. xh = FWHT128(x * suh)
    std::vector<float> xh(static_cast<size_t>(m) * k);
    for (int r = 0; r < m; ++r) {
        for (int g = 0; g < k; g += 128) {
            float buf[128];
            for (int i = 0; i < 128; ++i) buf[i] = x[r * k + g + i] * __half2float(suh[g + i]);
            cpu_fwht128(buf);
            for (int i = 0; i < 128; ++i) xh[r * k + g + i] = buf[i];
        }
    }

    // 2. Decode W [K, N] from trellis
    std::vector<float> W(static_cast<size_t>(k) * n, 0.0f);
    const int n_tiles = n / 16;
    const int tile_words = 4 * k2;
    for (int kt = 0; kt < k / 16; ++kt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            float tbuf[16][16];
            cpu_decode_exl3_tile(trellis.data() + (static_cast<size_t>(kt) * n_tiles + nt) * tile_words, k2, tbuf);
            for (int kr = 0; kr < 16; ++kr)
                for (int nc = 0; nc < 16; ++nc)
                    W[(kt * 16 + kr) * n + (nt * 16 + nc)] = tbuf[kr][nc];
        }
    }

    // 3. z = xh @ W, y = FWHT128(z) * svh
    y_out.assign(static_cast<size_t>(m) * n, 0.0f);
    for (int r = 0; r < m; ++r) {
        std::vector<float> z(n, 0.0f);
        for (int c = 0; c < n; ++c) {
            double acc = 0.0;
            for (int kk = 0; kk < k; ++kk) acc += static_cast<double>(xh[r * k + kk]) * W[kk * n + c];
            z[c] = static_cast<float>(acc);
        }
        for (int g = 0; g < n; g += 128) {
            float buf[128];
            for (int i = 0; i < 128; ++i) buf[i] = z[g + i];
            cpu_fwht128(buf);
            for (int i = 0; i < 128; ++i) y_out[r * n + g + i] = buf[i] * __half2float(svh[g + i]);
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cosine = 1.0;
};

ErrStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    ErrStats s{};
    double se = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = a[i], db = b[i];
        if (!std::isfinite(da) || !std::isfinite(db)) {
            s.max_abs = INFINITY;
            s.rmse = INFINITY;
            s.cosine = 0.0;
            return s;
        }
        double diff = std::abs(da - db);
        if (diff > s.max_abs) s.max_abs = diff;
        se += diff * diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    s.rmse = std::sqrt(se / static_cast<double>(a.size()));
    s.cosine = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return s;
}

// ============================================================================
// PARITY TEST SUITE (ALL 7 KERNEL FAMILIES)
// ============================================================================

bool test_parity_exl3_dense(Q4Stream stream) {
    bool ok = true;
    Rng rng(101);
    const int k = 256, n = 256;
    const int k2_list[3] = {8, 12, 16};
    const int m_list[4] = {1, 4, 16, 32};

    for (int k2 : k2_list) {
        const size_t t_words = static_cast<size_t>(k / 16) * (n / 16) * (4 * k2);
        std::vector<uint32_t> h_trellis(t_words);
        for (auto& w : h_trellis) w = rng.u32();
        std::vector<half> h_suh(k), h_svh(n);
        for (int i = 0; i < k; ++i) h_suh[i] = __float2half(rng.uniform(-1.0f, 1.0f));
        for (int i = 0; i < n; ++i) h_svh[i] = __float2half(rng.uniform(-1.0f, 1.0f));

        void *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr;
        Q4_CHECK(q4_cuda_malloc(&d_tr, t_words * 4));
        Q4_CHECK(q4_cuda_malloc(&d_suh, k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_svh, n * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_tr, h_trellis.data(), t_words * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), k * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), n * 2));

        for (int m : m_list) {
            std::vector<__nv_bfloat16> h_x_bf16(m * k);
            std::vector<float> h_x_f32(m * k);
            for (int i = 0; i < m * k; ++i) {
                h_x_bf16[i] = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
                h_x_f32[i] = __bfloat162float(h_x_bf16[i]);
            }
            std::vector<float> ref;
            cpu_exl3_matvec_ref(h_x_f32, h_trellis, h_suh, h_svh, m, n, k, k2, ref);

            void *d_x = nullptr, *d_y = nullptr, *d_z = nullptr, *d_cnt = nullptr;
            Q4_CHECK(q4_cuda_malloc(&d_x, m * k * 2));
            Q4_CHECK(q4_cuda_malloc(&d_y, m * n * 4));
            Q4_CHECK(q4_cuda_malloc(&d_z, 6 * m * n * 4));
            Q4_CHECK(q4_cuda_malloc(&d_cnt, 64 * 4));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x_bf16.data(), m * k * 2));
            Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 64 * 4, stream));

            for (int sk : {1, 2}) {
                Q4Exl3DenseDesc desc{};
                desc.x = d_x;
                desc.trellis = d_tr;
                desc.suh = d_suh;
                desc.svh = d_svh;
                desc.y = d_y;
                desc.split_z = (sk > 1) ? d_z : nullptr;
                desc.counters = (sk > 1) ? d_cnt : nullptr;
                desc.m = m; desc.n = n; desc.k = k; desc.k2 = k2;
                desc.codebook = Q4_CB_MUL1;
                desc.x_dtype = Q4_DTYPE_BF16;
                desc.y_dtype = Q4_DTYPE_F32;
                desc.sk = sk;
                desc.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_EVICT_FIRST;

                Q4_CHECK(q4_exl3_dense_decode(&desc, stream));
                Q4_CHECK(q4_cuda_stream_sync(stream));

                std::vector<float> gpu(m * n);
                Q4_CHECK(q4_cuda_memcpy_d2h(gpu.data(), d_y, m * n * 4));
                ErrStats st = compare_vecs(gpu, ref);
                bool pass = (st.cosine > 0.9999 && st.rmse < 0.02);
                if (!pass) ok = false;
                std::printf("  [PARITY] EXL3 Dense K2=%2d M=%2d SK=%d: cos=%.6f rmse=%.5f max=%.5f %s\n",
                            k2, m, sk, st.cosine, st.rmse, st.max_abs, pass ? "PASS" : "FAIL");
            }

            Q4_CHECK(q4_cuda_free(d_x));
            Q4_CHECK(q4_cuda_free(d_y));
            Q4_CHECK(q4_cuda_free(d_z));
            Q4_CHECK(q4_cuda_free(d_cnt));
        }

        Q4_CHECK(q4_cuda_free(d_tr));
        Q4_CHECK(q4_cuda_free(d_suh));
        Q4_CHECK(q4_cuda_free(d_svh));
    }

    // Also verify Qwen4 live M=1 small-N / small-K shapes with auto fine-grained k_tile split-K
    struct ShapeCase { int k, n, k2; };
    const ShapeCase live_cases[2] = {{2048, 512, 12}, {512, 2048, 12}};
    for (const auto& sc : live_cases) {
        const size_t t_words = static_cast<size_t>(sc.k / 16) * (sc.n / 16) * (4 * sc.k2);
        std::vector<uint32_t> h_trellis(t_words);
        for (auto& w : h_trellis) w = rng.u32();
        std::vector<half> h_suh(sc.k), h_svh(sc.n);
        for (int i = 0; i < sc.k; ++i) h_suh[i] = __float2half(rng.uniform(-1.0f, 1.0f));
        for (int i = 0; i < sc.n; ++i) h_svh[i] = __float2half(rng.uniform(-1.0f, 1.0f));
        std::vector<__nv_bfloat16> h_x_bf16(sc.k);
        std::vector<float> h_x_f32(sc.k);
        for (int i = 0; i < sc.k; ++i) {
            h_x_bf16[i] = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
            h_x_f32[i] = __bfloat162float(h_x_bf16[i]);
        }
        std::vector<float> ref;
        cpu_exl3_matvec_ref(h_x_f32, h_trellis, h_suh, h_svh, 1, sc.n, sc.k, sc.k2, ref);

        void *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr;
        void *d_x = nullptr, *d_y = nullptr, *d_z = nullptr, *d_cnt = nullptr;
        Q4_CHECK(q4_cuda_malloc(&d_tr, t_words * 4));
        Q4_CHECK(q4_cuda_malloc(&d_suh, sc.k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_svh, sc.n * 2));
        Q4_CHECK(q4_cuda_malloc(&d_x, sc.k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, sc.n * 4));
        Q4_CHECK(q4_cuda_malloc(&d_z, 16 * sc.n * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 64 * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_tr, h_trellis.data(), t_words * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), sc.k * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), sc.n * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x_bf16.data(), sc.k * 2));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 64 * 4, stream));

        Q4Exl3DenseDesc desc{};
        desc.x = d_x; desc.trellis = d_tr; desc.suh = d_suh; desc.svh = d_svh;
        desc.y = d_y; desc.split_z = d_z; desc.counters = d_cnt;
        desc.m = 1; desc.n = sc.n; desc.k = sc.k; desc.k2 = sc.k2;
        desc.codebook = Q4_CB_MUL1; desc.x_dtype = Q4_DTYPE_BF16; desc.y_dtype = Q4_DTYPE_F32;
        desc.sk = 0;  // auto fine-grained k_tile split-K
        desc.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_EVICT_FIRST;

        Q4_CHECK(q4_exl3_dense_decode(&desc, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<float> gpu(sc.n);
        Q4_CHECK(q4_cuda_memcpy_d2h(gpu.data(), d_y, sc.n * 4));
        ErrStats st = compare_vecs(gpu, ref);
        bool pass = (st.cosine > 0.9999 && st.rmse < 0.05);
        if (!pass) ok = false;
        std::printf("  [PARITY] EXL3 Dense M=1 (%dx%d K2=%d auto-SK): cos=%.6f rmse=%.5f max=%.5f %s\n",
                    sc.k, sc.n, sc.k2, st.cosine, st.rmse, st.max_abs, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_tr)); Q4_CHECK(q4_cuda_free(d_suh)); Q4_CHECK(q4_cuda_free(d_svh));
        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_y));
        Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // Phase 10: FP16-TC Exact EXL3 Dense Prefill for M > 256 (odd M=300 & M=512, K2=8/12/16, FUSED_ROT_IN + pre-rot xh + ACCUM_OUT)
    for (int k2 : k2_list) {
        const int pk = 256, pn = 256;
        const size_t t_words = static_cast<size_t>(pk / 16) * (pn / 16) * (4 * k2);
        std::vector<uint32_t> h_trellis(t_words);
        for (auto& w : h_trellis) w = rng.u32();
        std::vector<half> h_suh(pk), h_svh(pn);
        for (int i = 0; i < pk; ++i) h_suh[i] = __float2half(rng.uniform(-1.0f, 1.0f));
        for (int i = 0; i < pn; ++i) h_svh[i] = __float2half(rng.uniform(-1.0f, 1.0f));

        void *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr;
        Q4_CHECK(q4_cuda_malloc(&d_tr, t_words * 4));
        Q4_CHECK(q4_cuda_malloc(&d_suh, pk * 2));
        Q4_CHECK(q4_cuda_malloc(&d_svh, pn * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_tr, h_trellis.data(), t_words * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), pk * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), pn * 2));

        for (int pm : {300, 512}) {
            std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(pm) * pk);
            std::vector<float> h_x_f32(static_cast<size_t>(pm) * pk);
            for (size_t i = 0; i < h_x_bf16.size(); ++i) {
                h_x_bf16[i] = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
                h_x_f32[i] = __bfloat162float(h_x_bf16[i]);
            }
            std::vector<float> ref;
            cpu_exl3_matvec_ref(h_x_f32, h_trellis, h_suh, h_svh, pm, pn, pk, k2, ref);

            void *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
            Q4_CHECK(q4_cuda_malloc(&d_x, h_x_bf16.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_xh, h_x_bf16.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(pm) * pn * 4));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x_bf16.data(), h_x_bf16.size() * 2));

            // Mode A: FUSED_ROT_IN + PDL
            Q4Exl3DenseDesc desc{};
            desc.x = d_x; desc.trellis = d_tr; desc.suh = d_suh; desc.svh = d_svh; desc.y = d_y;
            desc.m = pm; desc.n = pn; desc.k = pk; desc.k2 = k2; desc.codebook = Q4_CB_MUL1;
            desc.x_dtype = Q4_DTYPE_BF16; desc.y_dtype = Q4_DTYPE_F32;
            desc.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_EVICT_FIRST | Q4_FLAG_PDL;
            Q4_CHECK(q4_exl3_dense_decode(&desc, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            std::vector<float> gpu(static_cast<size_t>(pm) * pn);
            Q4_CHECK(q4_cuda_memcpy_d2h(gpu.data(), d_y, gpu.size() * 4));
            ErrStats st = compare_vecs(gpu, ref);

            // Mode B: Pre-rotated xh + ACCUM_OUT (doubles ref!)
            Q4_CHECK(q4_exl3_rot_in(d_x, d_suh, d_xh, pm, pk, Q4_DTYPE_BF16, Q4_FLAG_PDL, stream));
            desc.x = d_xh; desc.x_dtype = Q4_DTYPE_F16;
            desc.flags = Q4_FLAG_ACCUM_OUT | Q4_FLAG_PDL;
            Q4_CHECK(q4_exl3_dense_decode(&desc, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            std::vector<float> gpu2(static_cast<size_t>(pm) * pn), ref2(ref.size());
            for (size_t i = 0; i < ref.size(); ++i) ref2[i] = 2.0f * ref[i];
            Q4_CHECK(q4_cuda_memcpy_d2h(gpu2.data(), d_y, gpu2.size() * 4));
            ErrStats st2 = compare_vecs(gpu2, ref2);

            bool pass = (st.cosine > 0.9999 && st.rmse < 0.02 && st2.cosine > 0.9999 && st2.rmse < 0.04);
            if (!pass) ok = false;
            std::printf("  [PARITY] EXL3 Dense Prefill FP16-TC K2=%2d M=%3d: fused_cos=%.6f accum_cos=%.6f rmse=%.5f %s\n",
                        k2, pm, st.cosine, st2.cosine, st.rmse, pass ? "PASS" : "FAIL");

            Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_xh)); Q4_CHECK(q4_cuda_free(d_y));
        }

        Q4_CHECK(q4_cuda_free(d_tr)); Q4_CHECK(q4_cuda_free(d_suh)); Q4_CHECK(q4_cuda_free(d_svh));
    }
    return ok;
}

bool test_parity_mxfp8_gemm(Q4Stream stream) {
    Rng rng(202);
    const int m = 256, k = 256, n = 256, k2 = 12;
    const size_t t_words = static_cast<size_t>(k / 16) * (n / 16) * (4 * k2);
    std::vector<uint32_t> h_trellis(t_words);
    for (auto& w : h_trellis) w = rng.u32();
    std::vector<half> h_suh(k), h_svh(n);
    for (int i = 0; i < k; ++i) h_suh[i] = __float2half(rng.uniform(-1.0f, 1.0f));
    for (int i = 0; i < n; ++i) h_svh[i] = __float2half(rng.uniform(-1.0f, 1.0f));

    std::vector<__nv_bfloat16> h_x_bf16(m * k);
    std::vector<float> h_x_f32(m * k);
    for (int i = 0; i < m * k; ++i) {
        h_x_bf16[i] = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        h_x_f32[i] = __bfloat162float(h_x_bf16[i]);
    }
    std::vector<float> ref;
    cpu_exl3_matvec_ref(h_x_f32, h_trellis, h_suh, h_svh, m, n, k, k2, ref);

    void *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr;
    void *d_wfp8 = nullptr, *d_wsc = nullptr, *d_afp8 = nullptr, *d_asc = nullptr, *d_y = nullptr;
    Q4_CHECK(q4_cuda_malloc(&d_tr, t_words * 4));
    Q4_CHECK(q4_cuda_malloc(&d_suh, k * 2));
    Q4_CHECK(q4_cuda_malloc(&d_svh, n * 2));
    Q4_CHECK(q4_cuda_malloc(&d_x, m * k * 2));
    Q4_CHECK(q4_cuda_malloc(&d_wfp8, static_cast<size_t>(n / 64) * (k / 64) * 4096));
    Q4_CHECK(q4_cuda_malloc(&d_wsc, static_cast<size_t>(n / 64) * (k / 64) * 128));
    Q4_CHECK(q4_cuda_malloc(&d_afp8, static_cast<size_t>(m) * k));
    Q4_CHECK(q4_cuda_malloc(&d_asc, static_cast<size_t>(m) * (k / 32)));
    Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(m) * n * 4));

    Q4_CHECK(q4_cuda_memcpy_h2d(d_tr, h_trellis.data(), t_words * 4));
    Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), k * 2));
    Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), n * 2));
    Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x_bf16.data(), m * k * 2));

    bool pass = true;
    for (uint32_t fl : {uint32_t(Q4_FLAG_NONE), uint32_t(Q4_FLAG_PDL)}) {
        const int reps = (fl & Q4_FLAG_PDL) ? 16 : 1;
        for (int rep = 0; rep < reps; ++rep) {
            Q4Exl3ToMxfp8Desc d_conv{};
            d_conv.trellis = d_tr; d_conv.svh = d_svh;
            d_conv.w_fp8 = d_wfp8; d_conv.w_sc = d_wsc;
            d_conv.n = n; d_conv.k = k; d_conv.k2 = k2; d_conv.codebook = Q4_CB_MUL1;
            d_conv.flags = fl;
            Q4_CHECK(q4_exl3_dequant_to_mxfp8(&d_conv, stream));

            Q4Mxfp8QuantDesc d_q{};
            d_q.x = d_x; d_q.suh = d_suh; d_q.x_fp8 = d_afp8; d_q.x_sc = d_asc;
            d_q.m = m; d_q.k = k; d_q.x_dtype = Q4_DTYPE_BF16; d_q.apply_fwht = 1;
            d_q.flags = fl;
            Q4_CHECK(q4_mxfp8_quantize(&d_q, stream));

            Q4Mxfp8GemmDesc d_g{};
            d_g.a_fp8 = d_afp8; d_g.a_sc = d_asc; d_g.w_fp8 = d_wfp8; d_g.w_sc = d_wsc;
            d_g.y = d_y; d_g.m = m; d_g.n = n; d_g.k = k; d_g.y_dtype = Q4_DTYPE_F32; d_g.alpha = 1.0f;
            d_g.flags = fl;
            Q4_CHECK(q4_mxfp8_gemm_prefill(&d_g, stream));
        }
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<float> gpu(m * n);
        Q4_CHECK(q4_cuda_memcpy_d2h(gpu.data(), d_y, m * n * 4));
        ErrStats st = compare_vecs(gpu, ref);
        bool ok_fl = (st.cosine > 0.995);  // E4M3 quantization noise is ~1-2%
        if (!ok_fl) pass = false;
        std::printf("  [PARITY] EXL3->MXFP8 + native mxf8f6f4 GEMM (256x256x256, PDL=%d): cos=%.6f rmse=%.5f max=%.5f %s\n",
                    (fl & Q4_FLAG_PDL) ? 1 : 0, st.cosine, st.rmse, st.max_abs, ok_fl ? "PASS" : "FAIL");
    }

    Q4_CHECK(q4_cuda_free(d_tr)); Q4_CHECK(q4_cuda_free(d_suh)); Q4_CHECK(q4_cuda_free(d_svh));
    Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_wfp8)); Q4_CHECK(q4_cuda_free(d_wsc));
    Q4_CHECK(q4_cuda_free(d_afp8)); Q4_CHECK(q4_cuda_free(d_asc)); Q4_CHECK(q4_cuda_free(d_y));
    return pass;
}

bool test_parity_moe(Q4Stream stream) {
    bool ok = true;
    Rng rng(303);
    // 1. Router top-8 parity (M=1 fused 48-CTA, M=4, M=32, & M=512 prefill, E=256, K=2048)
    for (int m : {1, 4, 32, 512}) {
        const int e = 256, k = 2048, topk = 8;
        std::vector<__nv_bfloat16> h_x(m * k);
        std::vector<half> h_w(e * k);
        for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_w) v = __float2half(rng.uniform(-0.5f, 0.5f));

        void *d_x = nullptr, *d_w = nullptr, *d_lg = nullptr, *d_ids = nullptr, *d_wts = nullptr;
        Q4_CHECK(q4_cuda_malloc(&d_x, m * k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_w, e * k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_lg, m * e * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ids, m * topk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wts, m * topk * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), m * k * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_w, h_w.data(), e * k * 2));

        Q4MoeRouteDesc d{};
        d.x = d_x; d.gate_w = d_w; d.logits = d_lg; d.expert_ids = d_ids; d.expert_wts = d_wts;
        d.m = m; d.k = k; d.num_experts = e; d.topk = topk; d.norm_topk = 1;
        Q4_CHECK(q4_moe_route_topk(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<int32_t> g_ids(m * topk);
        std::vector<float> g_wts(m * topk);
        Q4_CHECK(q4_cuda_memcpy_d2h(g_ids.data(), d_ids, m * topk * 4));
        Q4_CHECK(q4_cuda_memcpy_d2h(g_wts.data(), d_wts, m * topk * 4));

        int id_mismatches = 0;
        double max_wt_err = 0.0;
        for (int r = 0; r < m; ++r) {
            std::vector<std::pair<float, int>> sc(e);
            float mx = -1e30f;
            for (int ex = 0; ex < e; ++ex) {
                double dot = 0.0;
                for (int j = 0; j < k; ++j) dot += __bfloat162float(h_x[r * k + j]) * __half2float(h_w[ex * k + j]);
                sc[ex] = {static_cast<float>(dot), ex};
                if (sc[ex].first > mx) mx = sc[ex].first;
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            double sum_e = 0.0;
            for (int j = 0; j < topk; ++j) sum_e += std::exp(sc[j].first - mx);
            for (int j = 0; j < topk; ++j) {
                if (g_ids[r * topk + j] != sc[j].second) ++id_mismatches;
                double ref_w = std::exp(sc[j].first - mx) / sum_e;
                max_wt_err = std::max(max_wt_err, std::abs(g_wts[r * topk + j] - ref_w));
            }
        }
        bool pass = (id_mismatches == 0 && max_wt_err < 1e-3);
        if (!pass) ok = false;
        std::printf("  [PARITY] MoE Router top-8 (M=%d, E=256, K=2048): id_miss=%d max_wt_err=%.5f %s\n",
                    m, id_mismatches, max_wt_err, pass ? "PASS" : "FAIL");
        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_w)); Q4_CHECK(q4_cuda_free(d_lg));
        Q4_CHECK(q4_cuda_free(d_ids)); Q4_CHECK(q4_cuda_free(d_wts));
    }

    // 2. EXL3 Routed MoE Gate||Up+SwiGLU + Down (E=16, topk=4, K=256, inter=128, M=1 & M=4)
    {
        const int E = 16, topk = 4, K = 256, inter = 128, k2 = 8;
        const size_t gu_words_per_e = static_cast<size_t>(K / 16) * (inter / 16) * (4 * k2);
        const size_t dn_words_per_e = static_cast<size_t>(inter / 16) * (K / 16) * (4 * k2);

        std::vector<uint32_t> h_g_tr(E * gu_words_per_e), h_u_tr(E * gu_words_per_e), h_d_tr(E * dn_words_per_e);
        for (auto& w : h_g_tr) w = rng.u32();
        for (auto& w : h_u_tr) w = rng.u32();
        for (auto& w : h_d_tr) w = rng.u32();

        std::vector<half> h_g_suh(E * K), h_g_svh(E * inter), h_u_suh(E * K), h_u_svh(E * inter), h_d_suh(E * inter), h_d_svh(E * K);
        for (auto& v : h_g_suh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_g_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_u_suh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_u_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_d_suh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_d_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));

        void *d_gtr, *d_utr, *d_dtr, *d_gsuh, *d_gsvh, *d_usuh, *d_usvh, *d_dsuh, *d_dsvh;
        Q4_CHECK(q4_cuda_malloc(&d_gtr, h_g_tr.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gtr, h_g_tr.data(), h_g_tr.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_utr, h_u_tr.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_utr, h_u_tr.data(), h_u_tr.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dtr, h_d_tr.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dtr, h_d_tr.data(), h_d_tr.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_gsuh, h_g_suh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gsuh, h_g_suh.data(), h_g_suh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gsvh, h_g_svh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gsvh, h_g_svh.data(), h_g_svh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usuh, h_u_suh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_usuh, h_u_suh.data(), h_u_suh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usvh, h_u_svh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_usvh, h_u_svh.data(), h_u_svh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsuh, h_d_suh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsuh, h_d_suh.data(), h_d_suh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsvh, h_d_svh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsvh, h_d_svh.data(), h_d_svh.size() * 2));

        for (int m : {1, 4, 16}) {
            std::vector<__nv_bfloat16> h_x(m * K);
            std::vector<float> h_xf(m * K);
            for (int i = 0; i < m * K; ++i) {
                h_x[i] = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
                h_xf[i] = __bfloat162float(h_x[i]);
            }
            std::vector<int32_t> h_eids(m * topk);
            std::vector<float> h_ewts(m * topk);
            for (int r = 0; r < m; ++r) {
                float s = 0.0f;
                for (int tk = 0; tk < topk; ++tk) {
                    h_eids[r * topk + tk] = (r * 3 + tk * 2) % E;
                    h_ewts[r * topk + tk] = rng.uniform(0.1f, 1.0f);
                    s += h_ewts[r * topk + tk];
                }
                for (int tk = 0; tk < topk; ++tk) h_ewts[r * topk + tk] /= s;
            }

            // CPU reference
            std::vector<float> ref_y(m * K, 0.0f);
            for (int r = 0; r < m; ++r) {
                std::vector<float> xr(h_xf.begin() + r * K, h_xf.begin() + (r + 1) * K);
                for (int tk = 0; tk < topk; ++tk) {
                    int e = h_eids[r * topk + tk];
                    std::vector<uint32_t> gtr(h_g_tr.begin() + e * gu_words_per_e, h_g_tr.begin() + (e + 1) * gu_words_per_e);
                    std::vector<uint32_t> utr(h_u_tr.begin() + e * gu_words_per_e, h_u_tr.begin() + (e + 1) * gu_words_per_e);
                    std::vector<uint32_t> dtr(h_d_tr.begin() + e * dn_words_per_e, h_d_tr.begin() + (e + 1) * dn_words_per_e);
                    std::vector<half> gsuh(h_g_suh.begin() + e * K, h_g_suh.begin() + (e + 1) * K);
                    std::vector<half> gsvh(h_g_svh.begin() + e * inter, h_g_svh.begin() + (e + 1) * inter);
                    std::vector<half> usuh(h_u_suh.begin() + e * K, h_u_suh.begin() + (e + 1) * K);
                    std::vector<half> usvh(h_u_svh.begin() + e * inter, h_u_svh.begin() + (e + 1) * inter);
                    std::vector<half> dsuh(h_d_suh.begin() + e * inter, h_d_suh.begin() + (e + 1) * inter);
                    std::vector<half> dsvh(h_d_svh.begin() + e * K, h_d_svh.begin() + (e + 1) * K);

                    std::vector<float> yg, yu, yd;
                    cpu_exl3_matvec_ref(xr, gtr, gsuh, gsvh, 1, inter, K, k2, yg);
                    cpu_exl3_matvec_ref(xr, utr, usuh, usvh, 1, inter, K, k2, yu);
                    std::vector<float> act(inter);
                    for (int i = 0; i < inter; ++i) act[i] = cpu_silu(yg[i]) * yu[i];
                    cpu_exl3_matvec_ref(act, dtr, dsuh, dsvh, 1, K, inter, k2, yd);
                    for (int c = 0; c < K; ++c) ref_y[r * K + c] += yd[c] * h_ewts[r * topk + tk];
                }
            }

            void *d_x, *d_xd, *d_eids, *d_ewts, *d_y, *d_scr, *d_cnt;
            Q4_CHECK(q4_cuda_malloc(&d_x, m * K * 2));
            Q4_CHECK(q4_cuda_malloc(&d_xd, m * topk * inter * 2));
            Q4_CHECK(q4_cuda_malloc(&d_eids, m * topk * 4));
            Q4_CHECK(q4_cuda_malloc(&d_ewts, m * topk * 4));
            Q4_CHECK(q4_cuda_malloc(&d_y, m * K * 4));
            Q4_CHECK(q4_cuda_malloc(&d_scr, 4 * m * topk * 2 * inter * 4));
            Q4_CHECK(q4_cuda_malloc(&d_cnt, m * topk * (inter / 128) * 4));

            Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), m * K * 2));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_eids, h_eids.data(), m * topk * 4));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ewts, h_ewts.data(), m * topk * 4));
            Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, m * topk * (inter / 128) * 4, stream));

            Q4MoeExl3DecodeDesc desc{};
            desc.x = d_x; desc.xd = d_xd; desc.expert_ids = d_eids; desc.expert_wts = d_ewts;
            desc.gate_trellis = d_gtr; desc.gate_suh = d_gsuh; desc.gate_svh = d_gsvh;
            desc.up_trellis = d_utr; desc.up_suh = d_usuh; desc.up_svh = d_usvh;
            desc.down_trellis = d_dtr; desc.down_suh = d_dsuh; desc.down_svh = d_dsvh;
            desc.y = d_y; desc.scratch = d_scr; desc.counters = d_cnt;
            desc.m = m; desc.k = K; desc.inter = inter; desc.num_experts = E; desc.topk = topk;
            desc.k2 = k2; desc.sk = 1; desc.y_dtype = Q4_DTYPE_F32;

            Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&desc, stream));
            Q4_CHECK(q4_moe_exl3_down(&desc, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<float> gpu_y(m * K);
            Q4_CHECK(q4_cuda_memcpy_d2h(gpu_y.data(), d_y, m * K * 4));
            ErrStats st = compare_vecs(gpu_y, ref_y);
            bool pass = (st.cosine > 0.9995);
            if (!pass) ok = false;
            std::printf("  [PARITY] MoE EXL3 Gate||Up+SwiGLU+Down (M=%d, K2=8): cos=%.6f rmse=%.5f %s\n",
                        m, st.cosine, st.rmse, pass ? "PASS" : "FAIL");

            Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_xd)); Q4_CHECK(q4_cuda_free(d_eids));
            Q4_CHECK(q4_cuda_free(d_ewts)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_scr));
            Q4_CHECK(q4_cuda_free(d_cnt));
        }

        Q4_CHECK(q4_cuda_free(d_gtr)); Q4_CHECK(q4_cuda_free(d_utr)); Q4_CHECK(q4_cuda_free(d_dtr));
        Q4_CHECK(q4_cuda_free(d_gsuh)); Q4_CHECK(q4_cuda_free(d_gsvh)); Q4_CHECK(q4_cuda_free(d_usuh));
        Q4_CHECK(q4_cuda_free(d_usvh)); Q4_CHECK(q4_cuda_free(d_dsuh)); Q4_CHECK(q4_cuda_free(d_dsvh));
    }

    // 3. Prefill EXL3->MXFP8 Routed MoE Gate||Up+SwiGLU + Down (M=512, 2048, 4096)
    {
        const int E = 16, topk = 8, K = 512, inter = 512, k2 = 8;
        const size_t gu_words_per_e = static_cast<size_t>(K / 16) * (inter / 16) * (4 * k2);
        const size_t dn_words_per_e = static_cast<size_t>(inter / 16) * (K / 16) * (4 * k2);

        std::vector<uint32_t> h_g_tr(E * gu_words_per_e), h_u_tr(E * gu_words_per_e), h_d_tr(E * dn_words_per_e);
        for (auto& w : h_g_tr) w = rng.u32();
        for (auto& w : h_u_tr) w = rng.u32();
        for (auto& w : h_d_tr) w = rng.u32();

        std::vector<half> h_g_suh(E * K), h_g_svh(E * inter), h_u_suh(E * K), h_u_svh(E * inter), h_d_suh(E * inter), h_d_svh(E * K);
        for (auto& v : h_g_suh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_g_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_u_suh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_u_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_d_suh) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_d_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));

        void *d_gtr, *d_utr, *d_dtr, *d_gsuh, *d_gsvh, *d_usuh, *d_usvh, *d_dsuh, *d_dsvh;
        Q4_CHECK(q4_cuda_malloc(&d_gtr, h_g_tr.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gtr, h_g_tr.data(), h_g_tr.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_utr, h_u_tr.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_utr, h_u_tr.data(), h_u_tr.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dtr, h_d_tr.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dtr, h_d_tr.data(), h_d_tr.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_gsuh, h_g_suh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gsuh, h_g_suh.data(), h_g_suh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gsvh, h_g_svh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gsvh, h_g_svh.data(), h_g_svh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usuh, h_u_suh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_usuh, h_u_suh.data(), h_u_suh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usvh, h_u_svh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_usvh, h_u_svh.data(), h_u_svh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsuh, h_d_suh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsuh, h_d_suh.data(), h_d_suh.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsvh, h_d_svh.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsvh, h_d_svh.data(), h_d_svh.size() * 2));

        for (int m : {512, 2048, 4096}) {
            std::vector<__nv_bfloat16> h_x(static_cast<size_t>(m) * K);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
            std::vector<int32_t> h_eids(static_cast<size_t>(m) * topk);
            std::vector<float> h_ewts(static_cast<size_t>(m) * topk);
            for (int r = 0; r < m; ++r) {
                float s = 0.0f;
                for (int tk = 0; tk < topk; ++tk) {
                    h_eids[r * topk + tk] = (r * 3 + tk * 2) % E;
                    h_ewts[r * topk + tk] = rng.uniform(0.1f, 1.0f);
                    s += h_ewts[r * topk + tk];
                }
                for (int tk = 0; tk < topk; ++tk) h_ewts[r * topk + tk] /= s;
            }

            void *d_x, *d_xd, *d_eids, *d_ewts, *d_y;
            Q4_CHECK(q4_cuda_malloc(&d_x, static_cast<size_t>(m) * K * 2));
            Q4_CHECK(q4_cuda_malloc(&d_xd, static_cast<size_t>(m) * topk * inter * 2));
            Q4_CHECK(q4_cuda_malloc(&d_eids, static_cast<size_t>(m) * topk * 4));
            Q4_CHECK(q4_cuda_malloc(&d_ewts, static_cast<size_t>(m) * topk * 4));
            Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(m) * K * 4));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), static_cast<size_t>(m) * K * 2));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_eids, h_eids.data(), static_cast<size_t>(m) * topk * 4));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ewts, h_ewts.data(), static_cast<size_t>(m) * topk * 4));

            Q4MoeExl3DecodeDesc desc{};
            desc.x = d_x; desc.xd = d_xd; desc.expert_ids = d_eids; desc.expert_wts = d_ewts;
            desc.gate_trellis = d_gtr; desc.gate_suh = d_gsuh; desc.gate_svh = d_gsvh;
            desc.up_trellis = d_utr; desc.up_suh = d_usuh; desc.up_svh = d_usvh;
            desc.down_trellis = d_dtr; desc.down_suh = d_dsuh; desc.down_svh = d_dsvh;
            desc.y = d_y; desc.scratch = nullptr; desc.counters = nullptr;
            desc.m = m; desc.k = K; desc.inter = inter; desc.num_experts = E; desc.topk = topk;
            desc.k2 = k2; desc.sk = 1; desc.y_dtype = Q4_DTYPE_F32;
            desc.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

            Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&desc, stream));
            Q4_CHECK(q4_moe_exl3_down(&desc, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<float> gpu_y(static_cast<size_t>(m) * K);
            Q4_CHECK(q4_cuda_memcpy_d2h(gpu_y.data(), d_y, static_cast<size_t>(m) * K * 4));

            // Spot-check 12 distributed rows including BM=64 tile boundaries and last row
            const int check_rows[12] = {0, 1, 63, 64, 65, m / 4, m / 2 - 1, m / 2, (3 * m) / 4, m - 65, m - 2, m - 1};
            std::vector<float> ref_sub(12 * K, 0.0f), gpu_sub(12 * K, 0.0f);
            for (int ci = 0; ci < 12; ++ci) {
                int r = check_rows[ci];
                std::vector<float> xr(K);
                for (int j = 0; j < K; ++j) xr[j] = __bfloat162float(h_x[static_cast<size_t>(r) * K + j]);
                for (int tk = 0; tk < topk; ++tk) {
                    int e = h_eids[static_cast<size_t>(r) * topk + tk];
                    std::vector<uint32_t> gtr(h_g_tr.begin() + e * gu_words_per_e, h_g_tr.begin() + (e + 1) * gu_words_per_e);
                    std::vector<uint32_t> utr(h_u_tr.begin() + e * gu_words_per_e, h_u_tr.begin() + (e + 1) * gu_words_per_e);
                    std::vector<uint32_t> dtr(h_d_tr.begin() + e * dn_words_per_e, h_d_tr.begin() + (e + 1) * dn_words_per_e);
                    std::vector<half> gsuh(h_g_suh.begin() + e * K, h_g_suh.begin() + (e + 1) * K);
                    std::vector<half> gsvh(h_g_svh.begin() + e * inter, h_g_svh.begin() + (e + 1) * inter);
                    std::vector<half> usuh(h_u_suh.begin() + e * K, h_u_suh.begin() + (e + 1) * K);
                    std::vector<half> usvh(h_u_svh.begin() + e * inter, h_u_svh.begin() + (e + 1) * inter);
                    std::vector<half> dsuh(h_d_suh.begin() + e * inter, h_d_suh.begin() + (e + 1) * inter);
                    std::vector<half> dsvh(h_d_svh.begin() + e * K, h_d_svh.begin() + (e + 1) * K);
                    std::vector<float> yg, yu, yd;
                    cpu_exl3_matvec_ref(xr, gtr, gsuh, gsvh, 1, inter, K, k2, yg);
                    cpu_exl3_matvec_ref(xr, utr, usuh, usvh, 1, inter, K, k2, yu);
                    std::vector<float> act(inter);
                    for (int i = 0; i < inter; ++i) act[i] = cpu_silu(yg[i]) * yu[i];
                    cpu_exl3_matvec_ref(act, dtr, dsuh, dsvh, 1, K, inter, k2, yd);
                    for (int c = 0; c < K; ++c) ref_sub[ci * K + c] += yd[c] * h_ewts[static_cast<size_t>(r) * topk + tk];
                }
                for (int c = 0; c < K; ++c) gpu_sub[ci * K + c] = gpu_y[static_cast<size_t>(r) * K + c];
            }

            ErrStats st = compare_vecs(gpu_sub, ref_sub);
            bool pass = (st.cosine > 0.9999);
            if (!pass) ok = false;
            std::printf("  [PARITY] Prefill MoE EXL3 FP16-TC (M=%4d, E=16, topk=8, K2=8): cos=%.6f rmse=%.5f %s\n",
                        m, st.cosine, st.rmse, pass ? "PASS" : "FAIL");

            Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_xd)); Q4_CHECK(q4_cuda_free(d_eids));
            Q4_CHECK(q4_cuda_free(d_ewts)); Q4_CHECK(q4_cuda_free(d_y));
        }

        Q4_CHECK(q4_cuda_free(d_gtr)); Q4_CHECK(q4_cuda_free(d_utr)); Q4_CHECK(q4_cuda_free(d_dtr));
        Q4_CHECK(q4_cuda_free(d_gsuh)); Q4_CHECK(q4_cuda_free(d_gsvh)); Q4_CHECK(q4_cuda_free(d_usuh));
        Q4_CHECK(q4_cuda_free(d_usvh)); Q4_CHECK(q4_cuda_free(d_dsuh)); Q4_CHECK(q4_cuda_free(d_dsvh));
    }
    return ok;
}

bool test_parity_hc_mxfp8(Q4Stream stream) {
    bool ok = true;
    Rng rng(404);
    const int k = 8192, low = 256, n_down = 272, n_up = 2048;
    const int n_down_pad = ((n_down + 63) / 64) * 64;
    const int n_up_pad = ((n_up + 63) / 64) * 64;

    std::vector<float> h_nw(k);
    for (auto& v : h_nw) v = rng.uniform(0.5f, 1.5f);

    // Build exact tiled E4M3 weights + UE8M0 scales
    auto build_mxfp8_w = [&](int N_pad, int K_dim, std::vector<uint8_t>& w_fp8, std::vector<uint8_t>& w_sc,
                             std::vector<float>& w_ref) {
        const int nb = N_pad / 64, kb = K_dim / 64;
        w_fp8.resize(static_cast<size_t>(nb) * kb * 4096);
        w_sc.resize(static_cast<size_t>(nb) * kb * 128);
        w_ref.assign(static_cast<size_t>(N_pad) * K_dim, 0.0f);
        for (int n64 = 0; n64 < nb; ++n64) {
            for (int k64 = 0; k64 < kb; ++k64) {
                for (int r = 0; r < 64; ++r) {
                    for (int sub = 0; sub < 2; ++sub) {
                        uint8_t sc = static_cast<uint8_t>(122 + (rng.u32() % 5));  // 2^-5 .. 2^-1
                        w_sc[(static_cast<size_t>(n64) * kb + k64) * 128 + r * 2 + sub] = sc;
                        float scf = std::ldexp(1.0f, static_cast<int>(sc) - 127);
                        for (int j = 0; j < 32; ++j) {
                            float val = rng.uniform(-1.5f, 1.5f);
                            __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);
                            w_fp8[(static_cast<size_t>(n64) * kb + k64) * 4096 + r * 64 + sub * 32 + j] = static_cast<uint8_t>(q);
                            float dq = __half2float(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)) * scf;
                            w_ref[(n64 * 64 + r) * K_dim + k64 * 64 + sub * 32 + j] = dq;
                        }
                    }
                }
            }
        }
    };

    std::vector<uint8_t> wd_fp8, wd_sc, wu_fp8, wu_sc;
    std::vector<float> wd_ref, wu_ref;
    build_mxfp8_w(n_down_pad, k, wd_fp8, wd_sc, wd_ref);
    build_mxfp8_w(n_up_pad, low, wu_fp8, wu_sc, wu_ref);

    void *d_nw, *d_wdf, *d_wds, *d_wuf, *d_wus;
    Q4_CHECK(q4_cuda_malloc(&d_nw, k * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), k * 4));
    Q4_CHECK(q4_cuda_malloc(&d_wdf, wd_fp8.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wdf, wd_fp8.data(), wd_fp8.size()));
    Q4_CHECK(q4_cuda_malloc(&d_wds, wd_sc.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wds, wd_sc.data(), wd_sc.size()));
    Q4_CHECK(q4_cuda_malloc(&d_wuf, wu_fp8.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wuf, wu_fp8.data(), wu_fp8.size()));
    Q4_CHECK(q4_cuda_malloc(&d_wus, wu_sc.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wus, wu_sc.data(), wu_sc.size()));

    const float eps = 1e-6f;
    for (int m : {1, 4, 16, 32, 64, 128, 256, 512, 3072}) {
        std::vector<__nv_bfloat16> h_h(m * k);
        for (auto& v : h_h) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));

        std::vector<int> check_rows;
        if (m <= 32) {
            for (int r = 0; r < m; ++r) check_rows.push_back(r);
        } else {
            check_rows = {0, 1, 31, 32, 63, m - 2, m - 1};
            if (m > 128) check_rows.push_back(128);
            if (m > 256) check_rows.push_back(257);
        }
        std::vector<float> ref_x(check_rows.size() * n_up, 0.0f);
        for (size_t ci = 0; ci < check_rows.size(); ++ci) {
            int r = check_rows[ci];
            std::vector<float> hn(k);
            for (int s = 0; s < 4; ++s) {
                double ss = 0.0;
                for (int j = 0; j < 2048; ++j) {
                    float v = __bfloat162float(h_h[r * k + s * 2048 + j]);
                    ss += v * v;
                }
                float rinv = 1.0f / std::sqrt(static_cast<float>(ss / 2048.0) + eps);
                for (int j = 0; j < 2048; ++j) {
                    int idx = s * 2048 + j;
                    hn[idx] = __bfloat162float(h_h[r * k + idx]) * rinv * h_nw[idx];
                }
            }
            std::vector<float> act(low), inj(16);
            for (int c = 0; c < n_down; ++c) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j) acc += hn[j] * wd_ref[c * k + j];
                if (c < low) act[c] = cpu_silu(static_cast<float>(acc));
                else inj[c - low] = static_cast<float>(acc);
            }
            for (int c = 0; c < n_up; ++c) {
                double acc = 0.0;
                for (int j = 0; j < low; ++j) acc += act[j] * wu_ref[c * low + j];
                for (int s = 0; s < 4; ++s) acc += __bfloat162float(h_h[r * k + s * 2048 + c]) * inj[s];
                ref_x[ci * n_up + c] = static_cast<float>(acc);
            }
        }

        void *d_h, *d_act, *d_inj, *d_xout, *d_sp = nullptr, *d_cnt = nullptr;
        Q4_CHECK(q4_cuda_malloc(&d_h, m * k * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_h, h_h.data(), m * k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_act, m * low * 2));
        Q4_CHECK(q4_cuda_malloc(&d_inj, m * 16 * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xout, m * n_up * 2));
        if (m <= 256) {
            Q4_CHECK(q4_cuda_malloc(&d_sp, 8 * m * n_down * 4));
            Q4_CHECK(q4_cuda_malloc(&d_cnt, 256 * 4));
            Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 256 * 4, stream));
        }

        Q4HcMxfp8Desc desc{};
        desc.h_in = d_h; desc.hc_norm_w = d_nw;
        desc.w_down_fp8 = d_wdf; desc.w_down_sc = d_wds;
        desc.w_up_fp8 = d_wuf; desc.w_up_sc = d_wus;
        desc.act = d_act; desc.inj = d_inj; desc.x_out = d_xout;
        desc.split_part = d_sp; desc.counters = d_cnt;
        desc.m = m; desc.k = k; desc.low = low; desc.n_down = n_down; desc.n_up = n_up;
        desc.norm_dtype = Q4_DTYPE_F32; desc.eps = eps;
        desc.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

        Q4_CHECK(q4_hc_mxfp8_down_act(&desc, stream));
        Q4_CHECK(q4_hc_mxfp8_up_mix(&desc, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> g_bf16(m * n_up);
        Q4_CHECK(q4_cuda_memcpy_d2h(g_bf16.data(), d_xout, m * n_up * 2));
        std::vector<float> gpu(check_rows.size() * n_up);
        for (size_t ci = 0; ci < check_rows.size(); ++ci) {
            int r = check_rows[ci];
            for (int c = 0; c < n_up; ++c) gpu[ci * n_up + c] = __bfloat162float(g_bf16[r * n_up + c]);
        }

        ErrStats st = compare_vecs(gpu, ref_x);
        const double cos_thr = 0.999;  // Both M<=256 decode and M>256 prefill use exact FP16 TC!
        bool pass = (st.cosine > cos_thr);
        if (!pass) ok = false;
        std::printf("  [PARITY] HC MXFP8 Down+Act + Up+Mix (M=%3d, 8192->272->2048): cos=%.6f rmse=%.5f %s\n",
                    m, st.cosine, st.rmse, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_h)); Q4_CHECK(q4_cuda_free(d_act)); Q4_CHECK(q4_cuda_free(d_inj));
        Q4_CHECK(q4_cuda_free(d_xout));
        if (d_sp) Q4_CHECK(q4_cuda_free(d_sp));
        if (d_cnt) Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // Native Qwen4 GatedResidual (flags |= Q4_FLAG_HC_GATED_RESIDUAL = 1u << 16):
    //   x_out[r, c] = 0.25 * sum_{s=0..3} sigmoid(act[r] @ W_up[s*D+c]^T) * H[r, s, c] * rinv[r, s] * hc_norm_w[s*D+c]
    {
        std::vector<uint8_t> wg_fp8, wg_sc;
        std::vector<float> wg_ref;
        build_mxfp8_w(k, low, wg_fp8, wg_sc, wg_ref);  // W_up: [8192, 256]
        void *d_wgf, *d_wgs;
        Q4_CHECK(q4_cuda_malloc(&d_wgf, wg_fp8.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wgf, wg_fp8.data(), wg_fp8.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wgs, wg_sc.size()));  Q4_CHECK(q4_cuda_memcpy_h2d(d_wgs, wg_sc.data(), wg_sc.size()));

        const int d_stream = k / 4;
        for (int m : {1, 8, 16, 128, 256, 512, 3072}) {
            std::vector<__nv_bfloat16> h_h(static_cast<size_t>(m) * k);
            for (auto& v : h_h) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
            std::vector<int> check_rows = (m <= 16) ? std::vector<int>{0, m - 1}
                                                    : std::vector<int>{0, 1, 15, 16, 63, m - 2, m - 1};
            if (m == 1) check_rows = {0};

            std::vector<float> ref_x(check_rows.size() * d_stream, 0.0f);
            for (size_t ci = 0; ci < check_rows.size(); ++ci) {
                int r = check_rows[ci];
                std::vector<float> hn(k);
                for (int s = 0; s < 4; ++s) {
                    double ss = 0.0;
                    for (int j = 0; j < d_stream; ++j) {
                        float v = __bfloat162float(h_h[static_cast<size_t>(r) * k + s * d_stream + j]);
                        ss += v * v;
                    }
                    float rinv = 1.0f / std::sqrt(static_cast<float>(ss / d_stream) + eps);
                    for (int j = 0; j < d_stream; ++j) {
                        int idx = s * d_stream + j;
                        hn[idx] = __bfloat162float(h_h[static_cast<size_t>(r) * k + idx]) * rinv * h_nw[idx];
                    }
                }
                std::vector<float> act(low);
                for (int c = 0; c < low; ++c) {
                    double acc = 0.0;
                    for (int j = 0; j < k; ++j) acc += hn[j] * wd_ref[c * k + j];
                    act[c] = cpu_silu(static_cast<float>(acc));
                }
                for (int c = 0; c < d_stream; ++c) {
                    double sum = 0.0;
                    for (int s = 0; s < 4; ++s) {
                        double dot = 0.0;
                        const int row_w = s * d_stream + c;
                        for (int j = 0; j < low; ++j) dot += act[j] * wg_ref[row_w * low + j];
                        sum += cpu_sigmoid(static_cast<float>(dot)) * hn[row_w];
                    }
                    ref_x[ci * d_stream + c] = static_cast<float>(0.25 * sum);
                }
            }

            void *d_h, *d_act, *d_xout;
            Q4_CHECK(q4_cuda_malloc(&d_h, static_cast<size_t>(m) * k * 2));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_h, h_h.data(), static_cast<size_t>(m) * k * 2));
            Q4_CHECK(q4_cuda_malloc(&d_act, static_cast<size_t>(m) * low * 2));
            Q4_CHECK(q4_cuda_malloc(&d_xout, static_cast<size_t>(m) * d_stream * 2));

            Q4HcMxfp8Desc desc{};
            desc.h_in = d_h; desc.hc_norm_w = d_nw;
            desc.w_down_fp8 = d_wdf; desc.w_down_sc = d_wds;
            desc.w_up_fp8 = d_wgf; desc.w_up_sc = d_wgs;
            desc.act = d_act; desc.x_out = d_xout;
            desc.m = m; desc.k = k; desc.low = low; desc.n_down = low; desc.n_up = k;
            desc.norm_dtype = Q4_DTYPE_F32; desc.eps = eps;
            desc.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_HC_GATED_RESIDUAL;

            Q4_CHECK(q4_hc_mxfp8_down_act(&desc, stream));
            Q4_CHECK(q4_hc_mxfp8_up_mix(&desc, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<__nv_bfloat16> g_bf16(static_cast<size_t>(m) * d_stream);
            Q4_CHECK(q4_cuda_memcpy_d2h(g_bf16.data(), d_xout, static_cast<size_t>(m) * d_stream * 2));
            std::vector<float> gpu(check_rows.size() * d_stream);
            for (size_t ci = 0; ci < check_rows.size(); ++ci) {
                int r = check_rows[ci];
                for (int c = 0; c < d_stream; ++c) gpu[ci * d_stream + c] = __bfloat162float(g_bf16[static_cast<size_t>(r) * d_stream + c]);
            }
            ErrStats st = compare_vecs(gpu, ref_x);
            bool pass = (st.cosine > 0.999);
            if (!pass) ok = false;
            std::printf("  [PARITY] HC GatedResidual (bit16, M=%3d, 8192->256->8192->2048): cos=%.6f rmse=%.5f %s\n",
                        m, st.cosine, st.rmse, pass ? "PASS" : "FAIL");

            Q4_CHECK(q4_cuda_free(d_h)); Q4_CHECK(q4_cuda_free(d_act)); Q4_CHECK(q4_cuda_free(d_xout));
        }

        Q4_CHECK(q4_cuda_free(d_wgf)); Q4_CHECK(q4_cuda_free(d_wgs));
    }

    Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_wdf)); Q4_CHECK(q4_cuda_free(d_wds));
    Q4_CHECK(q4_cuda_free(d_wuf)); Q4_CHECK(q4_cuda_free(d_wus));
    return ok;
}

bool test_parity_gdn(Q4Stream stream) {
    bool ok = true;
    Rng rng(505);
    const int NK = 16, NV = 32, DK = 128, DV = 128, CH = 8192;
    const float eps = 1e-6f;

    auto run_cpu_gdn = [&](const std::vector<__nv_bfloat16>& qkv,
                           const std::vector<__nv_bfloat16>& z,
                           const std::vector<half>& a_proj,
                           const std::vector<half>& b_proj,
                           const std::vector<__nv_bfloat16>& conv_w,
                           const std::vector<float>& a_log,
                           const std::vector<float>& dt_bias,
                           const std::vector<__nv_bfloat16>& norm_w,
                           std::vector<__nv_bfloat16> conv_st,
                           std::vector<float> ssm_st,
                           int T,
                           std::vector<float>& y_out,
                           std::vector<float>& ssm_final,
                           bool use_sigmoid_gate = false,
                           std::vector<float>* conv_final = nullptr) {
        y_out.assign(static_cast<size_t>(T) * NV * DV, 0.0f);
        std::vector<float> conv_hist(3 * CH);
        for (int i = 0; i < 3 * CH; ++i) conv_hist[i] = __bfloat162float(conv_st[i]);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(DK));

        for (int t = 0; t < T; ++t) {
            std::vector<float> qkv_c(CH);
            for (int c = 0; c < CH; ++c) {
                float x = __bfloat162float(qkv[t * CH + c]);
                float acc = conv_hist[0 * CH + c] * __bfloat162float(conv_w[c * 4 + 0]) +
                            conv_hist[1 * CH + c] * __bfloat162float(conv_w[c * 4 + 1]) +
                            conv_hist[2 * CH + c] * __bfloat162float(conv_w[c * 4 + 2]) +
                            x * __bfloat162float(conv_w[c * 4 + 3]);
                conv_hist[0 * CH + c] = conv_hist[1 * CH + c];
                conv_hist[1 * CH + c] = conv_hist[2 * CH + c];
                conv_hist[2 * CH + c] = x;
                qkv_c[c] = cpu_silu(acc);
            }
            // L2 norm Q/K per head
            std::vector<float> qn(NK * DK), kn(NK * DK);
            for (int hk = 0; hk < NK; ++hk) {
                double sq = 0.0, sk = 0.0;
                for (int d = 0; d < DK; ++d) {
                    float qv = qkv_c[hk * DK + d];
                    float kv = qkv_c[NK * DK + hk * DK + d];
                    sq += qv * qv; sk += kv * kv;
                }
                float rq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f);
                float rk = 1.0f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                for (int d = 0; d < DK; ++d) {
                    qn[hk * DK + d] = qkv_c[hk * DK + d] * rq * q_scale;
                    kn[hk * DK + d] = qkv_c[NK * DK + hk * DK + d] * rk;
                }
            }
            for (int hv = 0; hv < NV; ++hv) {
                int hk = hv >> 1;
                float g = -std::exp(a_log[hv]) * cpu_softplus(__half2float(a_proj[t * NV + hv]) + dt_bias[hv]);
                float decay = std::exp(g);
                float beta = 1.0f / (1.0f + std::exp(-__half2float(b_proj[t * NV + hv])));
                float* S = ssm_st.data() + static_cast<size_t>(hv) * DV * DK;
                std::vector<float> yr(DV);
                double ss = 0.0;
                for (int dv = 0; dv < DV; ++dv) {
                    float pred = 0.0f;
                    for (int dk = 0; dk < DK; ++dk) {
                        S[dv * DK + dk] *= decay;
                        pred += S[dv * DK + dk] * kn[hk * DK + dk];
                    }
                    float delta = beta * (qkv_c[2 * NK * DK + hv * DV + dv] - pred);
                    float out = 0.0f;
                    for (int dk = 0; dk < DK; ++dk) {
                        S[dv * DK + dk] += delta * kn[hk * DK + dk];
                        out += S[dv * DK + dk] * qn[hk * DK + dk];
                    }
                    yr[dv] = out;
                    ss += out * out;
                }
                float inv = 1.0f / std::sqrt(static_cast<float>(ss / DV) + eps);
                for (int dv = 0; dv < DV; ++dv) {
                    float zv = __bfloat162float(z[t * NV * DV + hv * DV + dv]);
                    float gv = use_sigmoid_gate ? cpu_sigmoid(zv) : cpu_silu(zv);
                    y_out[t * NV * DV + hv * DV + dv] = yr[dv] * inv * __bfloat162float(norm_w[dv]) * gv;
                }
            }
        }
        ssm_final = ssm_st;
        if (conv_final) *conv_final = conv_hist;
    };

    // Shared weights
    std::vector<__nv_bfloat16> h_cw(CH * 4), h_nw(DV), h_cst(3 * CH);
    std::vector<float> h_alog(NV), h_dtb(NV), h_ssm(NV * DV * DK);
    for (auto& v : h_cw) v = __float2bfloat16(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_nw) v = __float2bfloat16(rng.uniform(0.5f, 1.5f));
    for (auto& v : h_cst) v = __float2bfloat16(rng.uniform(-0.5f, 0.5f));
    for (auto& v : h_alog) v = rng.uniform(-2.0f, -0.5f);
    for (auto& v : h_dtb) v = rng.uniform(-1.0f, 0.5f);
    for (auto& v : h_ssm) v = rng.uniform(-0.1f, 0.1f);

    // 0. Decode M=1 interleaved non-ReplaySSM path
    {
        const int M = 1;
        std::vector<__nv_bfloat16> h_qkv(M * CH), h_z(M * NV * DV);
        std::vector<half> h_a(M * NV), h_b(M * NV);
        for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));

        std::vector<float> ref_y, ref_ssm;
        run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm, M, ref_y, ref_ssm);

        void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm.data(), h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, M * NV * DV * 2));

        Q4GdnDecodeDesc d{};
        d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
        d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
        d.conv_state = d_cst; d.ssm_state = d_ssm; d.y = d_y;
        d.m = M; d.commit_len = M; d.ab_dtype = Q4_DTYPE_F16; d.eps = eps;
        d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

        Q4_CHECK(q4_gdn_decode_step(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> gy_bf16(M * NV * DV);
        std::vector<float> gy(M * NV * DV), g_ssm(h_ssm.size());
        Q4_CHECK(q4_cuda_memcpy_d2h(gy_bf16.data(), d_y, gy_bf16.size() * 2));
        Q4_CHECK(q4_cuda_memcpy_d2h(g_ssm.data(), d_ssm, g_ssm.size() * 4));
        for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_bf16[i]);

        ErrStats st_y = compare_vecs(gy, ref_y);
        ErrStats st_s = compare_vecs(g_ssm, ref_ssm);
        bool pass = (st_y.cosine > 0.9998 && st_s.cosine > 0.99999);
        if (!pass) ok = false;
        std::printf("  [PARITY] GDN Decode M=1 interleaved: y_cos=%.6f ssm_cos=%.6f %s\n",
                    st_y.cosine, st_s.cosine, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
        Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
        Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
        Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // 1. Decode / Verify ReplaySSM (M=6, commit_len=3)
    {
        const int M = 6, commit_len = 3;
        std::vector<__nv_bfloat16> h_qkv(M * CH), h_z(M * NV * DV);
        std::vector<half> h_a(M * NV), h_b(M * NV);
        for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));

        std::vector<float> ref_y, ref_ssm_all, ref_y3, ref_ssm_c3;
        run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm, M, ref_y, ref_ssm_all);
        run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm, commit_len, ref_y3, ref_ssm_c3);

        void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_cmit, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm.data(), h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cmit, h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, M * NV * DV * 2));

        Q4GdnDecodeDesc d{};
        d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
        d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
        d.conv_state = d_cst; d.ssm_state = d_ssm; d.ssm_commit = d_cmit; d.y = d_y;
        d.m = M; d.commit_len = commit_len; d.ab_dtype = Q4_DTYPE_F16; d.eps = eps;
        d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_REPLAY_SSM;

        Q4_CHECK(q4_gdn_decode_step(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> gy_bf16(M * NV * DV), gcst_after(3 * CH);
        std::vector<float> gy(M * NV * DV), g_cmit(h_ssm.size());
        Q4_CHECK(q4_cuda_memcpy_d2h(gy_bf16.data(), d_y, gy_bf16.size() * 2));
        Q4_CHECK(q4_cuda_memcpy_d2h(g_cmit.data(), d_cmit, g_cmit.size() * 4));
        Q4_CHECK(q4_cuda_memcpy_d2h(gcst_after.data(), d_cst, gcst_after.size() * 2));
        for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_bf16[i]);

        int conv_mutated = 0;
        for (size_t i = 0; i < h_cst.size(); ++i) {
            uint16_t a = 0, b = 0;
            std::memcpy(&a, &h_cst[i], 2);
            std::memcpy(&b, &gcst_after[i], 2);
            if (a != b) ++conv_mutated;
        }

        ErrStats st_y = compare_vecs(gy, ref_y);
        ErrStats st_s = compare_vecs(g_cmit, ref_ssm_c3);
        bool pass = (st_y.cosine > 0.9998 && st_s.cosine > 0.99999 && conv_mutated == 0);
        if (!pass) ok = false;
        std::printf("  [PARITY] GDN Decode ReplaySSM (M=%d, commit=%d): y_cos=%.6f ssm_cos=%.6f conv_mut=%d %s\n",
                    M, commit_len, st_y.cosine, st_s.cosine, conv_mutated, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
        Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
        Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
        Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_cmit)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // 2. GDN Chunked WY Prefill (SiLU T=128 + Qwen4 Sigmoid bit17 at T=2 and T=130, verifying y + ssm + conv_state!)
    for (int mode = 0; mode < 3; ++mode) {
        const int T = (mode == 0) ? 128 : ((mode == 1) ? 2 : 130);
        const bool sig_gate = (mode != 0);
        std::vector<__nv_bfloat16> h_qkv(T * CH), h_z(T * NV * DV);
        std::vector<half> h_a(T * NV), h_b(T * NV);
        for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));

        std::vector<float> ref_y, ref_ssm, ref_conv;
        run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm, T, ref_y, ref_ssm, sig_gate, &ref_conv);

        Q4WorkspaceReq wreq{};
        Q4_CHECK(q4_workspace_query(16, T, &wreq));

        void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_y, *d_ws;
        Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm.data(), h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, T * NV * DV * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ws, wreq.gdn_wy_bytes));

        Q4GdnWyPrefillDesc d{};
        d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
        d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
        d.conv_state = d_cst; d.ssm_state = d_ssm; d.y = d_y; d.workspace = d_ws;
        d.t = T; d.ab_dtype = Q4_DTYPE_F16; d.eps = eps;
        d.flags = Q4_FLAG_PDL | (sig_gate ? Q4_FLAG_GDN_SIGMOID_GATE : 0u);

        Q4_CHECK(q4_gdn_wy_prefill(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> gy_bf16(T * NV * DV), gcst_bf16(3 * CH);
        std::vector<float> gy(T * NV * DV), g_ssm(h_ssm.size()), g_conv(3 * CH);
        Q4_CHECK(q4_cuda_memcpy_d2h(gy_bf16.data(), d_y, gy_bf16.size() * 2));
        Q4_CHECK(q4_cuda_memcpy_d2h(g_ssm.data(), d_ssm, g_ssm.size() * 4));
        Q4_CHECK(q4_cuda_memcpy_d2h(gcst_bf16.data(), d_cst, gcst_bf16.size() * 2));
        for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_bf16[i]);
        for (size_t i = 0; i < g_conv.size(); ++i) g_conv[i] = __bfloat162float(gcst_bf16[i]);

        ErrStats st_y = compare_vecs(gy, ref_y);
        ErrStats st_s = compare_vecs(g_ssm, ref_ssm);
        ErrStats st_c = compare_vecs(g_conv, ref_conv);
        bool pass = (st_y.cosine > 0.998 && st_s.cosine > 0.998 && st_c.max_abs == 0.0);
        if (!pass) ok = false;
        std::printf("  [PARITY] GDN WY Prefill (T=%3d, %s): y_cos=%.6f ssm_cos=%.6f conv_max=%.6g %s\n",
                    T, sig_gate ? "sigmoid bit17" : "SiLU", st_y.cosine, st_s.cosine, st_c.max_abs, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
        Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
        Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
        Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_ws));
    }

    // 3. GDN Decode M=1 with Qwen4 Sigmoid gate (bit 17)
    {
        const int M = 1;
        std::vector<__nv_bfloat16> h_qkv(M * CH), h_z(M * NV * DV);
        std::vector<half> h_a(M * NV), h_b(M * NV);
        for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));
        std::vector<float> ref_y, ref_ssm;
        run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm, M, ref_y, ref_ssm, true);

        void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm.data(), h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, M * NV * DV * 2));

        Q4GdnDecodeDesc d{};
        d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
        d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
        d.conv_state = d_cst; d.ssm_state = d_ssm; d.y = d_y;
        d.m = M; d.commit_len = M; d.ab_dtype = Q4_DTYPE_F16; d.eps = eps;
        d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_GDN_SIGMOID_GATE;
        Q4_CHECK(q4_gdn_decode_step(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> gy_bf16(M * NV * DV);
        std::vector<float> gy(M * NV * DV);
        Q4_CHECK(q4_cuda_memcpy_d2h(gy_bf16.data(), d_y, gy_bf16.size() * 2));
        for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_bf16[i]);
        ErrStats st_y = compare_vecs(gy, ref_y);
        bool pass = (st_y.cosine > 0.9998);
        if (!pass) ok = false;
        std::printf("  [PARITY] GDN Decode M=1 (sigmoid bit17): y_cos=%.6f rmse=%.5f %s\n",
                    st_y.cosine, st_y.rmse, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
        Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
        Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
        Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // 4. Phase 10: Compact 16-bit SSM state (Q4_FLAG_GDN_SSM_FP16 bit18 & Q4_FLAG_GDN_SSM_BF16 bit19)
    //    across Decode M=1, Decode ReplaySSM M=6 commit=3, and WY Prefill T=130!
    for (int fmt = 0; fmt < 2; ++fmt) {
        const uint32_t ssm_flag = (fmt == 0) ? Q4_FLAG_GDN_SSM_FP16 : Q4_FLAG_GDN_SSM_BF16;
        const char* fmt_name    = (fmt == 0) ? "SSM_FP16(bit18)" : "SSM_BF16(bit19)";
        std::vector<uint16_t> h_ssm16(h_ssm.size());
        std::vector<float> h_ssm_q(h_ssm.size());
        for (size_t i = 0; i < h_ssm.size(); ++i) {
            if (fmt == 0) {
                half hv = __float2half_rn(h_ssm[i]);
                std::memcpy(&h_ssm16[i], &hv, 2);
                h_ssm_q[i] = __half2float(hv);
            } else {
                __nv_bfloat16 bv = __float2bfloat16_rn(h_ssm[i]);
                std::memcpy(&h_ssm16[i], &bv, 2);
                h_ssm_q[i] = __bfloat162float(bv);
            }
        }

        // 4a. Decode M=1 + ReplaySSM M=6 commit=3
        {
            const int M = 6, commit_len = 3;
            std::vector<__nv_bfloat16> h_qkv(M * CH), h_z(M * NV * DV);
            std::vector<half> h_a(M * NV), h_b(M * NV);
            for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
            for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
            for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
            for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));

            std::vector<float> ref_y1, ref_s1, ref_y6, ref_s6, ref_y3, ref_s3;
            run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm_q, 1, ref_y1, ref_s1);
            run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm_q, M, ref_y6, ref_s6);
            run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm_q, commit_len, ref_y3, ref_s3);

            void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_cmit, *d_y;
            Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
            Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
            Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm16.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_cmit, h_ssm16.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_y, M * NV * DV * 2));

            // M=1 interleaved
            Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm16.data(), h_ssm16.size() * 2));
            Q4GdnDecodeDesc d1{};
            d1.qkv = d_qkv; d1.z = d_z; d1.a_proj = d_a; d1.b_proj = d_b;
            d1.conv_w = d_cw; d1.a_log = d_al; d1.dt_bias = d_dt; d1.norm_w = d_nw;
            d1.conv_state = d_cst; d1.ssm_state = d_ssm; d1.y = d_y;
            d1.m = 1; d1.commit_len = 1; d1.ab_dtype = Q4_DTYPE_F16; d1.eps = eps;
            d1.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | ssm_flag;
            Q4_CHECK(q4_gdn_decode_step(&d1, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<__nv_bfloat16> gy1_b(NV * DV);
            std::vector<uint16_t> gs1_16(h_ssm16.size());
            std::vector<float> gy1(NV * DV), gs1(h_ssm.size());
            Q4_CHECK(q4_cuda_memcpy_d2h(gy1_b.data(), d_y, gy1_b.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_d2h(gs1_16.data(), d_ssm, gs1_16.size() * 2));
            for (size_t i = 0; i < gy1.size(); ++i) gy1[i] = __bfloat162float(gy1_b[i]);
            for (size_t i = 0; i < gs1.size(); ++i) {
                if (fmt == 0) { half h; std::memcpy(&h, &gs1_16[i], 2); gs1[i] = __half2float(h); }
                else { __nv_bfloat16 b; std::memcpy(&b, &gs1_16[i], 2); gs1[i] = __bfloat162float(b); }
            }
            ErrStats sy1 = compare_vecs(gy1, ref_y1), ss1 = compare_vecs(gs1, ref_s1);

            // ReplaySSM M=6 commit=3
            Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm16.data(), h_ssm16.size() * 2));
            Q4GdnDecodeDesc d6 = d1;
            d6.m = M; d6.commit_len = commit_len; d6.ssm_commit = d_cmit;
            d6.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | Q4_FLAG_REPLAY_SSM | ssm_flag;
            Q4_CHECK(q4_gdn_decode_step(&d6, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<__nv_bfloat16> gy6_b(M * NV * DV);
            std::vector<uint16_t> gs3_16(h_ssm16.size());
            std::vector<float> gy6(M * NV * DV), gs3(h_ssm.size());
            Q4_CHECK(q4_cuda_memcpy_d2h(gy6_b.data(), d_y, gy6_b.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_d2h(gs3_16.data(), d_cmit, gs3_16.size() * 2));
            for (size_t i = 0; i < gy6.size(); ++i) gy6[i] = __bfloat162float(gy6_b[i]);
            for (size_t i = 0; i < gs3.size(); ++i) {
                if (fmt == 0) { half h; std::memcpy(&h, &gs3_16[i], 2); gs3[i] = __half2float(h); }
                else { __nv_bfloat16 b; std::memcpy(&b, &gs3_16[i], 2); gs3[i] = __bfloat162float(b); }
            }
            ErrStats sy6 = compare_vecs(gy6, ref_y6), ss3 = compare_vecs(gs3, ref_s3);

            bool pass = (sy1.cosine > 0.9998 && ss1.cosine > 0.999 && sy6.cosine > 0.9998 && ss3.cosine > 0.999);
            if (!pass) ok = false;
            std::printf("  [PARITY] GDN Decode %s (M=1 & Replay M=6): m1_y=%.6f m1_s=%.6f r6_y=%.6f r6_s=%.6f %s\n",
                        fmt_name, sy1.cosine, ss1.cosine, sy6.cosine, ss3.cosine, pass ? "PASS" : "FAIL");

            Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
            Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
            Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
            Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_cmit)); Q4_CHECK(q4_cuda_free(d_y));
        }

        // 4b. GDN WY Prefill T=130 with compact 16-bit SSM
        {
            const int T = 130;
            std::vector<__nv_bfloat16> h_qkv(T * CH), h_z(T * NV * DV);
            std::vector<half> h_a(T * NV), h_b(T * NV);
            for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
            for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
            for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
            for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));

            std::vector<float> ref_y, ref_ssm;
            run_cpu_gdn(h_qkv, h_z, h_a, h_b, h_cw, h_alog, h_dtb, h_nw, h_cst, h_ssm_q, T, ref_y, ref_ssm);

            Q4WorkspaceReq wreq{};
            Q4_CHECK(q4_workspace_query(16, T, &wreq));
            void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_y, *d_ws;
            Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
            Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
            Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm16.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm16.data(), h_ssm16.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_y, T * NV * DV * 2));
            Q4_CHECK(q4_cuda_malloc(&d_ws, wreq.gdn_wy_bytes));

            Q4GdnWyPrefillDesc dw{};
            dw.qkv = d_qkv; dw.z = d_z; dw.a_proj = d_a; dw.b_proj = d_b;
            dw.conv_w = d_cw; dw.a_log = d_al; dw.dt_bias = d_dt; dw.norm_w = d_nw;
            dw.conv_state = d_cst; dw.ssm_state = d_ssm; dw.y = d_y; dw.workspace = d_ws;
            dw.t = T; dw.ab_dtype = Q4_DTYPE_F16; dw.eps = eps;
            dw.flags = Q4_FLAG_PDL | ssm_flag;
            Q4_CHECK(q4_gdn_wy_prefill(&dw, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<__nv_bfloat16> gy_b(T * NV * DV);
            std::vector<uint16_t> gs_16(h_ssm16.size());
            std::vector<float> gy(T * NV * DV), gs(h_ssm.size());
            Q4_CHECK(q4_cuda_memcpy_d2h(gy_b.data(), d_y, gy_b.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_d2h(gs_16.data(), d_ssm, gs_16.size() * 2));
            for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_b[i]);
            for (size_t i = 0; i < gs.size(); ++i) {
                if (fmt == 0) { half h; std::memcpy(&h, &gs_16[i], 2); gs[i] = __half2float(h); }
                else { __nv_bfloat16 b; std::memcpy(&b, &gs_16[i], 2); gs[i] = __bfloat162float(b); }
            }
            ErrStats sy = compare_vecs(gy, ref_y), ss = compare_vecs(gs, ref_ssm);
            bool pass = (sy.cosine > 0.998 && ss.cosine > 0.998);
            if (!pass) ok = false;
            std::printf("  [PARITY] GDN WY Prefill %s (T=%d): y_cos=%.6f ssm_cos=%.6f %s\n",
                        fmt_name, T, sy.cosine, ss.cosine, pass ? "PASS" : "FAIL");

            Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
            Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
            Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
            Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_ws));
        }
    }
    return ok;
}

bool test_parity_head_screen(Q4Stream stream) {
    Rng rng(606);
    const int V = 8192, K = 512, M = 32, K2 = 16;  // exact EXL3-8b (tests M=1, 8, 16, 32!)
    const size_t t_words = static_cast<size_t>(K / 16) * (V / 16) * (4 * K2);
    std::vector<uint32_t> h_tr(t_words);
    for (auto& w : h_tr) w = rng.u32();
    std::vector<half> h_suh(K), h_svh(V);
    for (auto& v : h_suh) v = __float2half(rng.uniform(-1.0f, 1.0f));
    for (auto& v : h_svh) v = __float2half(rng.uniform(-1.0f, 1.0f));

    std::vector<__nv_bfloat16> h_x(M * K);
    for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));

    const int n_blk = V / 64;
    void *d_tr, *d_suh, *d_svh, *d_x, *d_xh, *d_q4w, *d_q4sc, *d_q4zr, *d_berr;
    void *d_bmax, *d_bub, *d_rlb, *d_ublk, *d_umsk, *d_ucnt, *d_tok, *d_sc, *d_exact_y;
    Q4_CHECK(q4_cuda_malloc(&d_tr, t_words * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_tr, h_tr.data(), t_words * 4));
    Q4_CHECK(q4_cuda_malloc(&d_suh, K * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), K * 2));
    Q4_CHECK(q4_cuda_malloc(&d_svh, V * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), V * 2));
    Q4_CHECK(q4_cuda_malloc(&d_x, M * K * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), M * K * 2));
    Q4_CHECK(q4_cuda_malloc(&d_xh, M * K * 2));
    Q4_CHECK(q4_cuda_malloc(&d_q4w, static_cast<size_t>(n_blk) * (K / 64) * 64 * 8 * 4));
    Q4_CHECK(q4_cuda_malloc(&d_q4sc, static_cast<size_t>(n_blk) * (K / 64) * 64 * 2));
    Q4_CHECK(q4_cuda_malloc(&d_q4zr, static_cast<size_t>(n_blk) * (K / 64) * 64 * 2));
    Q4_CHECK(q4_cuda_malloc(&d_berr, n_blk * 4));
    Q4_CHECK(q4_cuda_malloc(&d_bmax, M * n_blk * 4));
    Q4_CHECK(q4_cuda_malloc(&d_bub, M * n_blk * 4));
    Q4_CHECK(q4_cuda_malloc(&d_rlb, M * 4));
    Q4_CHECK(q4_cuda_malloc(&d_ublk, n_blk * 4));
    Q4_CHECK(q4_cuda_malloc(&d_umsk, n_blk * 4));
    Q4_CHECK(q4_cuda_malloc(&d_ucnt, 4));
    Q4_CHECK(q4_cuda_malloc(&d_tok, M * 4));
    Q4_CHECK(q4_cuda_malloc(&d_sc, M * 4));
    Q4_CHECK(q4_cuda_malloc(&d_exact_y, M * V * 4));

    // 1. Build 4-bit certified shadow head from exact EXL3-8b
    Q4_CHECK(q4_head_build_shadow_from_exl3(d_tr, d_suh, d_svh, d_q4w, d_q4sc, d_q4zr, d_berr, V, K, stream));

    // 2. Run exact brute-force EXL3-8b dense GEMV for ground-truth argmax
    Q4Exl3DenseDesc exact_d{};
    exact_d.x = d_x; exact_d.trellis = d_tr; exact_d.suh = d_suh; exact_d.svh = d_svh;
    exact_d.y = d_exact_y; exact_d.m = M; exact_d.n = V; exact_d.k = K; exact_d.k2 = K2;
    exact_d.codebook = Q4_CB_MUL1; exact_d.x_dtype = Q4_DTYPE_BF16; exact_d.y_dtype = Q4_DTYPE_F32;
    exact_d.sk = 1; exact_d.flags = Q4_FLAG_FUSED_ROT_IN;
    Q4_CHECK(q4_exl3_dense_decode(&exact_d, stream));

    // 3. Run certified 4-bit screen + exact EXL3-8b sparse rescore for M=1, 8, 16, 32
    Q4_CHECK(q4_exl3_rot_in(d_x, d_suh, d_xh, M, K, Q4_DTYPE_BF16, 0, stream));
    std::vector<float> exact_logits(M * V);
    Q4_CHECK(q4_cuda_stream_sync(stream));
    Q4_CHECK(q4_cuda_memcpy_d2h(exact_logits.data(), d_exact_y, M * V * 4));

    bool pass = true;
    std::vector<float> bmax_m1(n_blk), bmax_m32(n_blk);
    for (int test_m : {1, 8, 16, 32}) {
        Q4HeadScreenDesc hd{};
        hd.x = d_x; hd.xh = d_xh;
        hd.q4_w = d_q4w; hd.q4_sc = d_q4sc; hd.q4_zr = d_q4zr; hd.block_err = d_berr;
        hd.exl3_trellis = d_tr; hd.exl3_suh = d_suh; hd.exl3_svh = d_svh;
        hd.bmax = d_bmax; hd.bub = d_bub; hd.row_lb = d_rlb;
        hd.uni_blocks = d_ublk; hd.uni_masks = d_umsk; hd.uni_count = d_ucnt;
        hd.out_tokens = d_tok; hd.out_scores = d_sc;
        hd.m = test_m; hd.v = V; hd.k = K; hd.min_hot = 4; hd.max_hot = n_blk;
        hd.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
        Q4_CHECK(q4_head_screen_and_rescore(&hd, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<int32_t> screen_tok(test_m);
        std::vector<float> screen_sc(test_m);
        uint32_t h_ucnt = 0;
        Q4_CHECK(q4_cuda_memcpy_d2h(screen_tok.data(), d_tok, test_m * 4));
        Q4_CHECK(q4_cuda_memcpy_d2h(screen_sc.data(), d_sc, test_m * 4));
        Q4_CHECK(q4_cuda_memcpy_d2h(&h_ucnt, d_ucnt, 4));
        if (test_m == 1)  Q4_CHECK(q4_cuda_memcpy_d2h(bmax_m1.data(), d_bmax, n_blk * 4));
        if (test_m == 32) Q4_CHECK(q4_cuda_memcpy_d2h(bmax_m32.data(), d_bmax, n_blk * 4));

        int misses = 0;
        double max_sc_err = 0.0;
        for (int r = 0; r < test_m; ++r) {
            int best_c = 0;
            float best_v = -1e30f;
            for (int c = 0; c < V; ++c) {
                if (exact_logits[r * V + c] > best_v) {
                    best_v = exact_logits[r * V + c];
                    best_c = c;
                }
            }
            if (screen_tok[r] != best_c) ++misses;
            max_sc_err = std::max(max_sc_err, static_cast<double>(std::abs(screen_sc[r] - best_v)));
        }
        bool ok_m = (misses == 0 && max_sc_err < 0.05);
        if (!ok_m) pass = false;
        std::printf("  [PARITY] Certified 4-bit LM-Head Screen + EXL3-8b Rescore (M=%2d, V=%d): misses=%d/%d uni_blk=%u/%d max_sc_err=%.5f %s\n",
                    test_m, V, misses, test_m, h_ucnt, n_blk, max_sc_err, ok_m ? "PASS" : "FAIL");
    }
    ErrStats st_bm = compare_vecs(bmax_m1, bmax_m32);
    bool bm_ok = (st_bm.cosine > 0.9999);
    if (!bm_ok) pass = false;
    std::printf("  [PARITY] LM-Head Screen M=1 (F32) vs M=32 (FP16 TC) row-0 bmax: cos=%.6f max_diff=%.6f %s\n",
                st_bm.cosine, st_bm.max_abs, bm_ok ? "PASS" : "FAIL");

    Q4_CHECK(q4_cuda_free(d_tr)); Q4_CHECK(q4_cuda_free(d_suh)); Q4_CHECK(q4_cuda_free(d_svh));
    Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_xh));
    Q4_CHECK(q4_cuda_free(d_q4w)); Q4_CHECK(q4_cuda_free(d_q4sc)); Q4_CHECK(q4_cuda_free(d_q4zr));
    Q4_CHECK(q4_cuda_free(d_berr)); Q4_CHECK(q4_cuda_free(d_bmax)); Q4_CHECK(q4_cuda_free(d_bub));
    Q4_CHECK(q4_cuda_free(d_rlb)); Q4_CHECK(q4_cuda_free(d_ublk)); Q4_CHECK(q4_cuda_free(d_umsk));
    Q4_CHECK(q4_cuda_free(d_ucnt)); Q4_CHECK(q4_cuda_free(d_tok)); Q4_CHECK(q4_cuda_free(d_sc));
    Q4_CHECK(q4_cuda_free(d_exact_y));

    // 4. Regression test for real-Qwen4 large ||x|| (~105) + high-ID argmax (tok > 200,000) with strict max_hot=64, M=1..256
    {
        const int V_hi = 248320, K_hi = 512, M_hi = 256, NB_hi = V_hi / 64, MAX_HOT_hi = 64;
        const size_t tw_hi = static_cast<size_t>(K_hi / 16) * (V_hi / 16) * (4 * K2);
        std::vector<uint32_t> h_tr2(tw_hi);
        for (auto& w : h_tr2) w = rng.u32();
        std::vector<half> h_suh2(K_hi), h_svh2(V_hi);
        for (auto& v : h_suh2) v = __float2half(rng.uniform(-0.8f, 0.8f));
        for (int c = 0; c < V_hi; ++c) {
            // Amplify high-ID vocab [240000..248319] so every row's exact argmax is guaranteed > 200,000!
            const float amp = (c >= 240000) ? 2.5f : 0.5f;
            h_svh2[c] = __float2half(rng.uniform(-amp, amp));
        }
        std::vector<__nv_bfloat16> h_x2(static_cast<size_t>(M_hi) * K_hi);
        // ||x||_2 ~ sqrt(512 * 64 / 3) ~ 104.5 (realistic Qwen4 large hidden-state norm -> wide bub margin!)
        for (auto& v : h_x2) v = __float2bfloat16(rng.uniform(-8.0f, 8.0f));

        void *dt, *dsu, *dsv, *dx, *dxh, *dqw, *dqsc, *dqzr, *dbe;
        void *dbm, *dbu, *drlb, *dub, *dum, *duc, *dtok, *dsc, *dey;
        Q4_CHECK(q4_cuda_malloc(&dt, tw_hi * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(dt, h_tr2.data(), tw_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dsu, K_hi * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(dsu, h_suh2.data(), K_hi * 2));
        Q4_CHECK(q4_cuda_malloc(&dsv, V_hi * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(dsv, h_svh2.data(), V_hi * 2));
        Q4_CHECK(q4_cuda_malloc(&dx, h_x2.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(dx, h_x2.data(), h_x2.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&dxh, h_x2.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&dqw, static_cast<size_t>(NB_hi) * (K_hi / 64) * 64 * 8 * 4));
        Q4_CHECK(q4_cuda_malloc(&dqsc, static_cast<size_t>(NB_hi) * (K_hi / 64) * 64 * 2));
        Q4_CHECK(q4_cuda_malloc(&dqzr, static_cast<size_t>(NB_hi) * (K_hi / 64) * 64 * 2));
        Q4_CHECK(q4_cuda_malloc(&dbe, NB_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dbm, static_cast<size_t>(M_hi) * NB_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dbu, static_cast<size_t>(M_hi) * NB_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&drlb, M_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dub, NB_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dum, NB_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&duc, 4));
        Q4_CHECK(q4_cuda_malloc(&dtok, M_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dsc, M_hi * 4));
        Q4_CHECK(q4_cuda_malloc(&dey, static_cast<size_t>(M_hi) * V_hi * 4));

        Q4_CHECK(q4_head_build_shadow_from_exl3(dt, dsu, dsv, dqw, dqsc, dqzr, dbe, V_hi, K_hi, stream));
        Q4Exl3DenseDesc ed{};
        ed.x = dx; ed.trellis = dt; ed.suh = dsu; ed.svh = dsv; ed.y = dey;
        ed.m = M_hi; ed.n = V_hi; ed.k = K_hi; ed.k2 = K2; ed.codebook = Q4_CB_MUL1;
        ed.x_dtype = Q4_DTYPE_BF16; ed.y_dtype = Q4_DTYPE_F32; ed.sk = 1; ed.flags = Q4_FLAG_FUSED_ROT_IN;
        Q4_CHECK(q4_exl3_dense_decode(&ed, stream));
        Q4_CHECK(q4_exl3_rot_in(dx, dsu, dxh, M_hi, K_hi, Q4_DTYPE_BF16, 0, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<float> ex_log(static_cast<size_t>(M_hi) * V_hi);
        Q4_CHECK(q4_cuda_memcpy_d2h(ex_log.data(), dey, ex_log.size() * 4));
        std::vector<int32_t> ref_tok(M_hi);
        std::vector<float> ref_sc(M_hi);
        int32_t min_tok = V_hi;
        for (int r = 0; r < M_hi; ++r) {
            int best_c = 0; float best_v = -1e30f;
            const float* row_p = ex_log.data() + static_cast<size_t>(r) * V_hi;
            for (int c = 0; c < V_hi; ++c) {
                if (row_p[c] > best_v) { best_v = row_p[c]; best_c = c; }
            }
            ref_tok[r] = best_c; ref_sc[r] = best_v;
            if (best_c < min_tok) min_tok = best_c;
        }

        int32_t m1_tok0 = -1;
        uint32_t m1_sc0_bits = 0u;
        for (int test_m : {1, 2, 4, 8, 16, 32, 64, 128, 163, 256}) {
            Q4HeadScreenDesc hd{};
            hd.x = dx; hd.xh = dxh;
            hd.q4_w = dqw; hd.q4_sc = dqsc; hd.q4_zr = dqzr; hd.block_err = dbe;
            hd.exl3_trellis = dt; hd.exl3_suh = dsu; hd.exl3_svh = dsv;
            hd.bmax = dbm; hd.bub = dbu; hd.row_lb = drlb;
            hd.uni_blocks = dub; hd.uni_masks = dum; hd.uni_count = duc;
            hd.out_tokens = dtok; hd.out_scores = dsc;
            hd.m = test_m; hd.v = V_hi; hd.k = K_hi; hd.min_hot = 16; hd.max_hot = MAX_HOT_hi;
            hd.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            Q4_CHECK(q4_head_screen_and_rescore(&hd, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));

            std::vector<int32_t> s_tok(test_m);
            std::vector<float> s_sc(test_m);
            uint32_t h_ucnt = 0;
            Q4_CHECK(q4_cuda_memcpy_d2h(s_tok.data(), dtok, test_m * 4));
            Q4_CHECK(q4_cuda_memcpy_d2h(s_sc.data(), dsc, test_m * 4));
            Q4_CHECK(q4_cuda_memcpy_d2h(&h_ucnt, duc, 4));

            int misses = 0;
            double max_sc_err = 0.0;
            for (int r = 0; r < test_m; ++r) {
                if (s_tok[r] != ref_tok[r]) ++misses;
                max_sc_err = std::max(max_sc_err, static_cast<double>(std::abs(s_sc[r] - ref_sc[r])));
            }
            uint32_t sc0_bits = 0u;
            std::memcpy(&sc0_bits, &s_sc[0], 4);
            if (test_m == 1) { m1_tok0 = s_tok[0]; m1_sc0_bits = sc0_bits; }
            bool r0_exact = (s_tok[0] == m1_tok0 && sc0_bits == m1_sc0_bits);
            bool ok_m = (min_tok >= 200000 && misses == 0 && max_sc_err < 0.25 && r0_exact);
            if (!ok_m) pass = false;
            std::printf("  [PARITY] LM-Head Large-Norm (||x||~105, V=%d, max_hot=%d, min_tok=%d) M=%3d: misses=%d/%d uni=%u row0_0ulp=%s %s\n",
                        V_hi, MAX_HOT_hi, min_tok, test_m, misses, test_m, h_ucnt, r0_exact ? "YES" : "NO", ok_m ? "PASS" : "FAIL");
        }

        Q4_CHECK(q4_cuda_free(dt)); Q4_CHECK(q4_cuda_free(dsu)); Q4_CHECK(q4_cuda_free(dsv));
        Q4_CHECK(q4_cuda_free(dx)); Q4_CHECK(q4_cuda_free(dxh));
        Q4_CHECK(q4_cuda_free(dqw)); Q4_CHECK(q4_cuda_free(dqsc)); Q4_CHECK(q4_cuda_free(dqzr));
        Q4_CHECK(q4_cuda_free(dbe)); Q4_CHECK(q4_cuda_free(dbm)); Q4_CHECK(q4_cuda_free(dbu));
        Q4_CHECK(q4_cuda_free(drlb)); Q4_CHECK(q4_cuda_free(dub)); Q4_CHECK(q4_cuda_free(dum));
        Q4_CHECK(q4_cuda_free(duc)); Q4_CHECK(q4_cuda_free(dtok)); Q4_CHECK(q4_cuda_free(dsc));
        Q4_CHECK(q4_cuda_free(dey));
    }

    return pass;
}

bool test_parity_attn_and_glue(Q4Stream stream) {
    bool ok = true;
    Rng rng(707);
    const int NQ = 16, NKV = 2, HD = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 1. Paged GQA Decode (M=4, seq_len=128, page_size=16)
    {
        const int M = 4, S = 128, PS = 16, NP = S / PS;
        std::vector<__nv_bfloat16> h_q(M * NQ * HD), h_qg(M * NQ * HD);
        std::vector<__nv_bfloat16> h_kc(NP * PS * NKV * HD), h_vc(NP * PS * NKV * HD);
        std::vector<int32_t> h_pt(NP);
        for (auto& v : h_q) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_qg) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_kc) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_vc) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (int i = 0; i < NP; ++i) h_pt[i] = NP - 1 - i;  // non-trivial reversed pages

        std::vector<float> ref(M * NQ * HD, 0.0f);
        for (int r = 0; r < M; ++r) {
            int max_pos = S - M + r;
            for (int h = 0; h < NQ; ++h) {
                int hk = h / (NQ / NKV);
                std::vector<float> scores(max_pos + 1);
                float mx = -1e30f;
                for (int t = 0; t <= max_pos; ++t) {
                    int pg = h_pt[t / PS], of = t % PS;
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        dot += __bfloat162float(h_q[(r * NQ + h) * HD + d]) *
                               __bfloat162float(h_kc[((pg * PS + of) * NKV + hk) * HD + d]);
                    }
                    scores[t] = static_cast<float>(dot) * scale;
                    mx = std::max(mx, scores[t]);
                }
                double denom = 0.0;
                for (int t = 0; t <= max_pos; ++t) { scores[t] = std::exp(scores[t] - mx); denom += scores[t]; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= max_pos; ++t) {
                        int pg = h_pt[t / PS], of = t % PS;
                        acc += (scores[t] / denom) * __bfloat162float(h_vc[((pg * PS + of) * NKV + hk) * HD + d]);
                    }
                    float g = 1.0f / (1.0f + std::exp(-__bfloat162float(h_qg[(r * NQ + h) * HD + d])));
                    ref[(r * NQ + h) * HD + d] = static_cast<float>(acc) * g;
                }
            }
        }

        void *d_q, *d_qg, *d_kc, *d_vc, *d_pt, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_q, h_q.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_q, h_q.data(), h_q.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_qg, h_qg.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qg, h_qg.data(), h_qg.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_kc, h_kc.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_kc, h_kc.data(), h_kc.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_vc, h_vc.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_vc, h_vc.data(), h_vc.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_pt, h_pt.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_pt, h_pt.data(), h_pt.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, h_q.size() * 2));

        Q4AttnDecodeDesc d{};
        d.q = d_q; d.q_gate = d_qg; d.k_cache = d_kc; d.v_cache = d_vc; d.page_table = d_pt; d.y = d_y;
        d.m = M; d.seq_len = S; d.page_size = PS; d.nq = NQ; d.nkv = NKV; d.hd = HD;
        d.scale = scale; d.flags = Q4_FLAG_CAUSAL | Q4_FLAG_PDL;
        Q4_CHECK(q4_attn_decode_gqa(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> gy_bf16(h_q.size());
        Q4_CHECK(q4_cuda_memcpy_d2h(gy_bf16.data(), d_y, gy_bf16.size() * 2));
        std::vector<float> gy(gy_bf16.size());
        for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_bf16[i]);
        ErrStats st = compare_vecs(gy, ref);

        // Also verify M=1 GQA-shared Split-KV path on final row (r=3, seq_len=128)
        Q4AttnDecodeDesc d1 = d;
        d1.m = 1;
        d1.q = static_cast<const __nv_bfloat16*>(d_q) + 3 * NQ * HD;
        d1.q_gate = static_cast<const __nv_bfloat16*>(d_qg) + 3 * NQ * HD;
        Q4_CHECK(q4_attn_decode_gqa(&d1, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));
        std::vector<__nv_bfloat16> gy1_bf16(NQ * HD);
        Q4_CHECK(q4_cuda_memcpy_d2h(gy1_bf16.data(), d_y, gy1_bf16.size() * 2));
        std::vector<float> gy1(NQ * HD), ref1(ref.begin() + 3 * NQ * HD, ref.end());
        for (size_t i = 0; i < gy1.size(); ++i) gy1[i] = __bfloat162float(gy1_bf16[i]);
        ErrStats st1 = compare_vecs(gy1, ref1);

        bool pass = (st.cosine > 0.9998 && st1.cosine > 0.9998);
        if (!pass) ok = false;
        std::printf("  [PARITY] Paged GQA Decode (M=%d+M=1 splitKV, S=%d, gated): cos=%.6f/%.6f rmse=%.5f %s\n",
                    M, S, st.cosine, st1.cosine, std::max(st.rmse, st1.rmse), pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_q)); Q4_CHECK(q4_cuda_free(d_qg)); Q4_CHECK(q4_cuda_free(d_kc));
        Q4_CHECK(q4_cuda_free(d_vc)); Q4_CHECK(q4_cuda_free(d_pt)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // 2. Prefill union4 Sparse QSA Attention (T=128, S=128)
    {
        const int T = 128, S = 128;
        std::vector<__nv_bfloat16> h_q(T * NQ * HD), h_k(S * NKV * HD), h_v(S * NKV * HD);
        for (auto& v : h_q) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_k) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_v) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));

        std::vector<float> ref(T * NQ * HD, 0.0f);
        for (int r = 0; r < T; ++r) {
            for (int h = 0; h < NQ; ++h) {
                int hk = h / (NQ / NKV);
                std::vector<float> sc(r + 1);
                float mx = -1e30f;
                for (int t = 0; t <= r; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d)
                        dot += __bfloat162float(h_q[(r * NQ + h) * HD + d]) * __bfloat162float(h_k[(t * NKV + hk) * HD + d]);
                    sc[t] = static_cast<float>(dot) * scale;
                    mx = std::max(mx, sc[t]);
                }
                double denom = 0.0;
                for (int t = 0; t <= r; ++t) { sc[t] = std::exp(sc[t] - mx); denom += sc[t]; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t <= r; ++t) acc += (sc[t] / denom) * __bfloat162float(h_v[(t * NKV + hk) * HD + d]);
                    ref[(r * NQ + h) * HD + d] = static_cast<float>(acc);
                }
            }
        }

        void *d_q, *d_k, *d_v, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_q, h_q.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_q, h_q.data(), h_q.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_k, h_k.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_k, h_k.data(), h_k.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_v, h_v.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_v, h_v.data(), h_v.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, h_q.size() * 2));

        Q4AttnUnion4Desc d{};
        d.q = d_q; d.k = d_k; d.v = d_v; d.y = d_y;
        d.t = T; d.s = S; d.q_offset = 0; d.nq = NQ; d.nkv = NKV; d.hd = HD;
        d.scale = scale; d.flags = Q4_FLAG_CAUSAL;
        Q4_CHECK(q4_attn_prefill_union4(&d, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        std::vector<__nv_bfloat16> gy_bf16(h_q.size());
        Q4_CHECK(q4_cuda_memcpy_d2h(gy_bf16.data(), d_y, gy_bf16.size() * 2));
        std::vector<float> gy(gy_bf16.size());
        for (size_t i = 0; i < gy.size(); ++i) gy[i] = __bfloat162float(gy_bf16[i]);
        ErrStats st = compare_vecs(gy, ref);
        bool pass = (st.cosine > 0.9995);
        if (!pass) ok = false;
        std::printf("  [PARITY] Prefill union4 QSA Attention (T=%d, S=%d): cos=%.6f rmse=%.5f %s\n",
                    T, S, st.cosine, st.rmse, pass ? "PASS" : "FAIL");

        Q4_CHECK(q4_cuda_free(d_q)); Q4_CHECK(q4_cuda_free(d_k));
        Q4_CHECK(q4_cuda_free(d_v)); Q4_CHECK(q4_cuda_free(d_y));
    }
    return ok;
}

struct BitDiffStats {
    double max_abs = 0.0;
    uint32_t max_ulp = 0;
    size_t diff_cnt = 0;
    bool bit_exact() const { return max_abs == 0.0 && max_ulp == 0; }
};

static inline uint16_t bf16_to_ordered(uint16_t b) {
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b | 0x8000u);
}

static inline uint32_t f32_to_ordered(uint32_t b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static BitDiffStats diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, size_t n) {
    BitDiffStats s{};
    for (size_t i = 0; i < n; ++i) {
        uint16_t ba = 0, bb = 0;
        std::memcpy(&ba, &a[i], 2);
        std::memcpy(&bb, &b[i], 2);
        double d = std::fabs(static_cast<double>(__bfloat162float(a[i])) - static_cast<double>(__bfloat162float(b[i])));
        if (d > s.max_abs) s.max_abs = d;
        if (ba != bb && d > 0.0) {
            uint16_t oa = bf16_to_ordered(ba), ob = bf16_to_ordered(bb);
            uint32_t ulp = (oa > ob) ? (oa - ob) : (ob - oa);
            if (ulp > s.max_ulp) s.max_ulp = ulp;
            ++s.diff_cnt;
        }
    }
    return s;
}

static BitDiffStats diff_f16(const std::vector<half>& a, const std::vector<half>& b, size_t n) {
    BitDiffStats s{};
    for (size_t i = 0; i < n; ++i) {
        uint16_t ba = 0, bb = 0;
        std::memcpy(&ba, &a[i], 2);
        std::memcpy(&bb, &b[i], 2);
        double d = std::fabs(static_cast<double>(__half2float(a[i])) - static_cast<double>(__half2float(b[i])));
        if (d > s.max_abs) s.max_abs = d;
        if (ba != bb && d > 0.0) {
            uint16_t oa = bf16_to_ordered(ba), ob = bf16_to_ordered(bb);
            uint32_t ulp = (oa > ob) ? (oa - ob) : (ob - oa);
            if (ulp > s.max_ulp) s.max_ulp = ulp;
            ++s.diff_cnt;
        }
    }
    return s;
}

static BitDiffStats diff_f32(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    BitDiffStats s{};
    for (size_t i = 0; i < n; ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &a[i], 4);
        std::memcpy(&bb, &b[i], 4);
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > s.max_abs) s.max_abs = d;
        if (ba != bb && d > 0.0) {
            uint32_t oa = f32_to_ordered(ba), ob = f32_to_ordered(bb);
            uint32_t ulp = (oa > ob) ? (oa - ob) : (ob - oa);
            if (ulp > s.max_ulp) s.max_ulp = ulp;
            ++s.diff_cnt;
        }
    }
    return s;
}

bool test_parity_row0_invariance(Q4Stream stream) {
    bool ok = true;
    Rng rng(909);
    std::printf("\n================================================================================\n");
    std::printf("ROW-0 BATCH INVARIANCE SUITE (M=1 vs M=2/4/8/16/32/64/128/256, NON-ZERO ROWS)\n");
    std::printf("================================================================================\n");

    // 1. q4_exl3_dense (all 5 Qwen4 decode shapes, K2=12, FUSED_ROT_IN, M=2..256)
    {
        struct Shape { const char* name; int k; int n; };
        const Shape shapes[] = {
            {"2048->8192", 2048, 8192},
            {"2048->4096", 2048, 4096},
            {"4096->2048", 4096, 2048},
            {"2048-> 512", 2048,  512},
            {" 512->2048",  512, 2048},
        };
        const int K2 = 12, TW = 48, MAX_M = 256;
        for (const auto& sh : shapes) {
            const int K = sh.k, N = sh.n;
            const size_t t_words = static_cast<size_t>(K / 16) * (N / 16) * TW;
            std::vector<uint32_t> h_t(t_words);
            for (auto& w : h_t) w = rng.u32();
            std::vector<half> h_suh(K), h_svh(N);
            for (auto& v : h_suh) v = __float2half(rng.uniform(-1.0f, 1.0f));
            for (auto& v : h_svh) v = __float2half(rng.uniform(-0.5f, 0.5f));
            std::vector<__nv_bfloat16> h_x(static_cast<size_t>(MAX_M) * K);
            for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));

            void *d_x, *d_t, *d_suh, *d_svh, *d_y, *d_sz, *d_cnt;
            Q4_CHECK(q4_cuda_malloc(&d_x, h_x.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), h_x.size() * 2));
            Q4_CHECK(q4_cuda_malloc(&d_t, t_words * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_t, h_t.data(), t_words * 4));
            Q4_CHECK(q4_cuda_malloc(&d_suh, K * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), K * 2));
            Q4_CHECK(q4_cuda_malloc(&d_svh, N * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), N * 2));
            Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(MAX_M) * N * 2));
            Q4_CHECK(q4_cuda_malloc(&d_sz, static_cast<size_t>(16) * MAX_M * N * 4));
            Q4_CHECK(q4_cuda_malloc(&d_cnt, 1024 * 4));
            Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 1024 * 4, stream));

            auto run_m = [&](int m, std::vector<__nv_bfloat16>& row0) {
                Q4Exl3DenseDesc d{};
                d.x = d_x; d.trellis = d_t; d.suh = d_suh; d.svh = d_svh; d.y = d_y;
                d.split_z = d_sz; d.counters = d_cnt;
                d.m = m; d.n = N; d.k = K; d.k2 = K2; d.codebook = Q4_CB_MUL1; d.sk = 0;
                d.x_dtype = Q4_DTYPE_BF16; d.y_dtype = Q4_DTYPE_BF16;
                d.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_EVICT_FIRST | Q4_FLAG_PDL;
                Q4_CHECK(q4_exl3_dense_decode(&d, stream));
                Q4_CHECK(q4_cuda_stream_sync(stream));
                row0.resize(N);
                Q4_CHECK(q4_cuda_memcpy_d2h(row0.data(), d_y, N * 2));
            };

            std::vector<__nv_bfloat16> ref0, cur0;
            run_m(1, ref0);
            for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
                run_m(m, cur0);
                BitDiffStats st = diff_bf16(ref0, cur0, N);
                if (!st.bit_exact()) ok = false;
                std::printf("  [ROW0-INV] q4_exl3_dense %-10s M=1 vs M=%3d: max_abs=%.6g max_ulp=%u bit_exact=%s %s\n",
                            sh.name, m, st.max_abs, st.max_ulp, st.bit_exact() ? "YES" : "NO",
                            st.bit_exact() ? "PASS" : "FAIL");
            }

            Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_t)); Q4_CHECK(q4_cuda_free(d_suh));
            Q4_CHECK(q4_cuda_free(d_svh)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_sz));
            Q4_CHECK(q4_cuda_free(d_cnt));
        }
    }

    // 2. q4_moe_router (E=256, K=2048, topk=8, M=2..256)
    {
        const int E = 256, K = 2048, TOPK = 8, MAX_M = 256;
        std::vector<__nv_bfloat16> h_x(MAX_M * K);
        std::vector<half> h_w(E * K);
        for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_w) v = __float2half(rng.uniform(-0.5f, 0.5f));

        void *d_x, *d_w, *d_l, *d_ids, *d_wts;
        Q4_CHECK(q4_cuda_malloc(&d_x, h_x.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), h_x.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_w, h_w.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_w, h_w.data(), h_w.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_l, MAX_M * E * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ids, MAX_M * TOPK * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wts, MAX_M * TOPK * 4));

        auto run_m = [&](int m, std::vector<float>& lg, std::vector<int32_t>& ids, std::vector<float>& wts) {
            Q4MoeRouteDesc d{};
            d.x = d_x; d.gate_w = d_w; d.logits = d_l; d.expert_ids = d_ids; d.expert_wts = d_wts;
            d.m = m; d.k = K; d.num_experts = E; d.topk = TOPK; d.norm_topk = 1;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            Q4_CHECK(q4_moe_route_topk(&d, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            lg.resize(E); ids.resize(TOPK); wts.resize(TOPK);
            Q4_CHECK(q4_cuda_memcpy_d2h(lg.data(), d_l, E * 4));
            Q4_CHECK(q4_cuda_memcpy_d2h(ids.data(), d_ids, TOPK * 4));
            Q4_CHECK(q4_cuda_memcpy_d2h(wts.data(), d_wts, TOPK * 4));
        };

        std::vector<float> ref_lg, ref_wts, cur_lg, cur_wts;
        std::vector<int32_t> ref_ids, cur_ids;
        run_m(1, ref_lg, ref_ids, ref_wts);
        for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
            run_m(m, cur_lg, cur_ids, cur_wts);
            BitDiffStats st_l = diff_f32(ref_lg, cur_lg, E);
            BitDiffStats st_w = diff_f32(ref_wts, cur_wts, TOPK);
            int id_miss = 0;
            for (int j = 0; j < TOPK; ++j) if (ref_ids[j] != cur_ids[j]) ++id_miss;
            bool exact = st_l.bit_exact() && st_w.bit_exact() && (id_miss == 0);
            if (!exact) ok = false;
            std::printf("  [ROW0-INV] q4_moe_router            M=1 vs M=%3d: max_abs=%.6g max_ulp=%u id_miss=%d bit_exact=%s %s\n",
                        m, std::max(st_l.max_abs, st_w.max_abs), std::max(st_l.max_ulp, st_w.max_ulp),
                        id_miss, exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_w)); Q4_CHECK(q4_cuda_free(d_l));
        Q4_CHECK(q4_cuda_free(d_ids)); Q4_CHECK(q4_cuda_free(d_wts));
    }

    // 3. q4_exl3_moe (Gate||Up+SwiGLU + Down, K2=8, E=32 mixed shared + distinct routing, M=2..256!)
    {
        const int E = 32, K = 2048, INTER = 512, TOPK = 8, K2 = 8, TW = 32, MAX_M = 256;
        const size_t gu_w = static_cast<size_t>(K / 16) * (INTER / 16) * TW;
        const size_t dn_w = static_cast<size_t>(INTER / 16) * (K / 16) * TW;
        std::vector<uint32_t> h_gt(E * gu_w), h_ut(E * gu_w), h_dt(E * dn_w);
        for (auto& w : h_gt) w = rng.u32();
        for (auto& w : h_ut) w = rng.u32();
        for (auto& w : h_dt) w = rng.u32();
        std::vector<half> h_gsu(E * K), h_gsv(E * INTER), h_usu(E * K), h_usv(E * INTER), h_dsu(E * INTER), h_dsv(E * K);
        for (auto& v : h_gsu) v = __float2half(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_gsv) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_usu) v = __float2half(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_usv) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_dsu) v = __float2half(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_dsv) v = __float2half(rng.uniform(-0.5f, 0.5f));

        std::vector<__nv_bfloat16> h_x(MAX_M * K);
        for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        // Mixed realistic routing: row 0 gets 8 distinct experts; rows 1..31 overlap partially AND use other experts!
        std::vector<int32_t> h_ids(MAX_M * TOPK);
        std::vector<float> h_wts(MAX_M * TOPK);
        for (int r = 0; r < MAX_M; ++r) {
            float ws = 0.0f;
            for (int j = 0; j < TOPK; ++j) {
                h_ids[r * TOPK + j] = (r == 0) ? (j * 3 + 1) : ((r * 5 + j * 3) % E);
                h_wts[r * TOPK + j] = rng.uniform(0.05f, 0.35f);
                ws += h_wts[r * TOPK + j];
            }
            for (int j = 0; j < TOPK; ++j) h_wts[r * TOPK + j] /= ws;
        }

        void *d_x, *d_ids, *d_wts, *d_gt, *d_gsu, *d_gsv, *d_ut, *d_usu, *d_usv, *d_dt, *d_dsu, *d_dsv;
        void *d_xd, *d_y, *d_sc, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_x, h_x.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), h_x.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ids, h_ids.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ids, h_ids.data(), h_ids.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wts, h_wts.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_wts, h_wts.data(), h_wts.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_gt, h_gt.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gt, h_gt.data(), h_gt.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ut, h_ut.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_ut, h_ut.data(), h_ut.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, h_dt.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dt.data(), h_dt.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_gsu, h_gsu.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gsu, h_gsu.data(), h_gsu.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gsv, h_gsv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gsv, h_gsv.data(), h_gsv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usu, h_usu.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_usu, h_usu.data(), h_usu.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usv, h_usv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_usv, h_usv.data(), h_usv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsu, h_dsu.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsu, h_dsu.data(), h_dsu.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsv, h_dsv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsv, h_dsv.data(), h_dsv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xd, MAX_M * TOPK * INTER * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, MAX_M * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sc, 4 * MAX_M * TOPK * 2 * INTER * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 4096 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 4096 * 4, stream));

        auto run_m = [&](int m, std::vector<half>& xd0, std::vector<__nv_bfloat16>& y0) {
            Q4MoeExl3DecodeDesc d{};
            d.x = d_x; d.expert_ids = d_ids; d.expert_wts = d_wts;
            d.gate_trellis = d_gt; d.gate_suh = d_gsu; d.gate_svh = d_gsv;
            d.up_trellis = d_ut; d.up_suh = d_usu; d.up_svh = d_usv;
            d.down_trellis = d_dt; d.down_suh = d_dsu; d.down_svh = d_dsv;
            d.xd = d_xd; d.y = d_y; d.scratch = d_sc; d.counters = d_cnt;
            d.m = m; d.k = K; d.inter = INTER; d.num_experts = E; d.topk = TOPK;
            d.k2 = K2; d.sk = 0; d.y_dtype = Q4_DTYPE_BF16;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&d, stream));
            Q4_CHECK(q4_moe_exl3_down(&d, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            xd0.resize(TOPK * INTER);
            y0.resize(K);
            Q4_CHECK(q4_cuda_memcpy_d2h(xd0.data(), d_xd, xd0.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_d2h(y0.data(), d_y, y0.size() * 2));
        };

        std::vector<half> ref_xd, cur_xd;
        std::vector<__nv_bfloat16> ref_y, cur_y;
        run_m(1, ref_xd, ref_y);
        for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
            run_m(m, cur_xd, cur_y);
            BitDiffStats st_xd = diff_f16(ref_xd, cur_xd, TOPK * INTER);
            BitDiffStats st_y  = diff_bf16(ref_y, cur_y, K);
            bool exact = st_xd.bit_exact() && st_y.bit_exact();
            if (!exact) ok = false;
            std::printf("  [ROW0-INV] q4_exl3_moe              M=1 vs M=%3d: xd(abs=%.6g ulp=%u) y(abs=%.6g ulp=%u) bit_exact=%s %s\n",
                        m, st_xd.max_abs, st_xd.max_ulp, st_y.max_abs, st_y.max_ulp,
                        exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_ids)); Q4_CHECK(q4_cuda_free(d_wts));
        Q4_CHECK(q4_cuda_free(d_gt)); Q4_CHECK(q4_cuda_free(d_ut)); Q4_CHECK(q4_cuda_free(d_dt));
        Q4_CHECK(q4_cuda_free(d_gsu)); Q4_CHECK(q4_cuda_free(d_gsv)); Q4_CHECK(q4_cuda_free(d_usu));
        Q4_CHECK(q4_cuda_free(d_usv)); Q4_CHECK(q4_cuda_free(d_dsu)); Q4_CHECK(q4_cuda_free(d_dsv));
        Q4_CHECK(q4_cuda_free(d_xd)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_sc));
        Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // 4 & 5. q4_mxfp8_hc_down_act and q4_mxfp8_hc_up_mix (Standard + Qwen4 GatedResidual bit 16, M=2..256)
    {
        const int K = 8192, N_DN = 272, LOW = 256, N_UP = 2048, MAX_M = 256;
        const float eps = 1e-6f;
        const int n64_d = (N_DN + 63) / 64, kg_d = K / 64;
        const int n64_u = (N_UP + 63) / 64, kg_u = LOW / 64;
        std::vector<uint8_t> h_wdf(n64_d * kg_d * 4096), h_wds(n64_d * kg_d * 128);
        std::vector<uint8_t> h_wuf(n64_u * kg_u * 4096), h_wus(n64_u * kg_u * 128);
        for (auto& b : h_wdf) b = static_cast<uint8_t>(rng.u32() & 0x77u);
        for (auto& b : h_wds) b = static_cast<uint8_t>(122 + (rng.u32() & 7u));
        for (auto& b : h_wuf) b = static_cast<uint8_t>(rng.u32() & 0x77u);
        for (auto& b : h_wus) b = static_cast<uint8_t>(122 + (rng.u32() & 7u));
        std::vector<float> h_nw(K);
        for (auto& v : h_nw) v = rng.uniform(0.5f, 1.5f);
        std::vector<__nv_bfloat16> h_h(MAX_M * K), h_act_in(MAX_M * LOW), h_inj_in(MAX_M * 16);
        for (auto& v : h_h) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_act_in) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_inj_in) v = __float2bfloat16(rng.uniform(-0.5f, 0.5f));

        void *d_h, *d_nw, *d_wdf, *d_wds, *d_wuf, *d_wus, *d_act, *d_inj, *d_xout, *d_sp, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_h, h_h.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_h, h_h.data(), h_h.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_nw, K * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), K * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wdf, h_wdf.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wdf, h_wdf.data(), h_wdf.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wds, h_wds.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wds, h_wds.data(), h_wds.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wuf, h_wuf.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wuf, h_wuf.data(), h_wuf.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wus, h_wus.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wus, h_wus.data(), h_wus.size()));
        Q4_CHECK(q4_cuda_malloc(&d_act, MAX_M * LOW * 2));
        Q4_CHECK(q4_cuda_malloc(&d_inj, MAX_M * 16 * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xout, MAX_M * N_UP * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sp, 8 * MAX_M * N_DN * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 256 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 256 * 4, stream));

        auto run_dn = [&](int m, std::vector<__nv_bfloat16>& act0, std::vector<__nv_bfloat16>& inj0) {
            Q4HcMxfp8Desc d{};
            d.h_in = d_h; d.hc_norm_w = d_nw;
            d.w_down_fp8 = d_wdf; d.w_down_sc = d_wds;
            d.act = d_act; d.inj = d_inj; d.split_part = d_sp; d.counters = d_cnt;
            d.m = m; d.k = K; d.low = LOW; d.n_down = N_DN; d.n_up = N_UP;
            d.norm_dtype = Q4_DTYPE_F32; d.eps = eps; d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            act0.resize(LOW); inj0.resize(16);
            Q4_CHECK(q4_cuda_memcpy_d2h(act0.data(), d_act, LOW * 2));
            Q4_CHECK(q4_cuda_memcpy_d2h(inj0.data(), d_inj, 16 * 2));
        };

        std::vector<__nv_bfloat16> ref_act, ref_inj, cur_act, cur_inj;
        run_dn(1, ref_act, ref_inj);
        for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
            run_dn(m, cur_act, cur_inj);
            BitDiffStats sa = diff_bf16(ref_act, cur_act, LOW);
            BitDiffStats si = diff_bf16(ref_inj, cur_inj, 16);
            bool exact = sa.bit_exact() && si.bit_exact();
            if (!exact) ok = false;
            std::printf("  [ROW0-INV] q4_mxfp8_hc_down_act     M=1 vs M=%3d: max_abs=%.6g max_ulp=%u bit_exact=%s %s\n",
                        m, std::max(sa.max_abs, si.max_abs), std::max(sa.max_ulp, si.max_ulp),
                        exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
        }

        // Up+Mix with identical clean inputs
        Q4_CHECK(q4_cuda_memcpy_h2d(d_act, h_act_in.data(), h_act_in.size() * 2));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_inj, h_inj_in.data(), h_inj_in.size() * 2));
        auto run_up = [&](int m, std::vector<__nv_bfloat16>& x0) {
            Q4HcMxfp8Desc d{};
            d.h_in = d_h; d.act = d_act; d.inj = d_inj;
            d.w_up_fp8 = d_wuf; d.w_up_sc = d_wus; d.x_out = d_xout;
            d.m = m; d.k = K; d.low = LOW; d.n_down = N_DN; d.n_up = N_UP;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            x0.resize(N_UP);
            Q4_CHECK(q4_cuda_memcpy_d2h(x0.data(), d_xout, N_UP * 2));
        };
        std::vector<__nv_bfloat16> ref_x, cur_x;
        run_up(1, ref_x);
        for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
            run_up(m, cur_x);
            BitDiffStats st = diff_bf16(ref_x, cur_x, N_UP);
            if (!st.bit_exact()) ok = false;
            std::printf("  [ROW0-INV] q4_mxfp8_hc_up_mix       M=1 vs M=%3d: max_abs=%.6g max_ulp=%u bit_exact=%s %s\n",
                        m, st.max_abs, st.max_ulp, st.bit_exact() ? "YES" : "NO", st.bit_exact() ? "PASS" : "FAIL");
        }

        // Qwen4 GatedResidual (bit 16): Down (8192->256) + Up (256->8192 -> x_out[M, 2048])
        {
            const int n64_gu = K / 64;
            std::vector<uint8_t> h_wgf(n64_gu * kg_u * 4096), h_wgs(n64_gu * kg_u * 128);
            for (auto& b : h_wgf) b = static_cast<uint8_t>(rng.u32() & 0x77u);
            for (auto& b : h_wgs) b = static_cast<uint8_t>(122 + (rng.u32() & 7u));
            void *d_wgf, *d_wgs;
            Q4_CHECK(q4_cuda_malloc(&d_wgf, h_wgf.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wgf, h_wgf.data(), h_wgf.size()));
            Q4_CHECK(q4_cuda_malloc(&d_wgs, h_wgs.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wgs, h_wgs.data(), h_wgs.size()));
            auto run_gated = [&](int m, std::vector<__nv_bfloat16>& x0) {
                Q4HcMxfp8Desc d{};
                d.h_in = d_h; d.hc_norm_w = d_nw;
                d.w_down_fp8 = d_wdf; d.w_down_sc = d_wds;
                d.w_up_fp8 = d_wgf; d.w_up_sc = d_wgs;
                d.act = d_act; d.inj = nullptr; d.x_out = d_xout; d.h_out = nullptr;
                d.split_part = d_sp; d.counters = d_cnt;
                d.m = m; d.k = K; d.low = LOW; d.n_down = LOW; d.n_up = K;
                d.norm_dtype = Q4_DTYPE_F32; d.eps = eps;
                d.flags = Q4_FLAG_HC_GATED_RESIDUAL | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
                Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
                Q4_CHECK(q4_cuda_stream_sync(stream));
                x0.resize(N_UP);
                Q4_CHECK(q4_cuda_memcpy_d2h(x0.data(), d_xout, N_UP * 2));
            };
            std::vector<__nv_bfloat16> ref_gx, cur_gx;
            run_gated(1, ref_gx);
            for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
                run_gated(m, cur_gx);
                BitDiffStats st = diff_bf16(ref_gx, cur_gx, N_UP);
                if (!st.bit_exact()) ok = false;
                std::printf("  [ROW0-INV] q4_mxfp8_hc_gated_res    M=1 vs M=%3d: max_abs=%.6g max_ulp=%u bit_exact=%s %s\n",
                            m, st.max_abs, st.max_ulp, st.bit_exact() ? "YES" : "NO", st.bit_exact() ? "PASS" : "FAIL");
            }
            Q4_CHECK(q4_cuda_free(d_wgf)); Q4_CHECK(q4_cuda_free(d_wgs));
        }

        Q4_CHECK(q4_cuda_free(d_h)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_wdf));
        Q4_CHECK(q4_cuda_free(d_wds)); Q4_CHECK(q4_cuda_free(d_wuf)); Q4_CHECK(q4_cuda_free(d_wus));
        Q4_CHECK(q4_cuda_free(d_act)); Q4_CHECK(q4_cuda_free(d_inj)); Q4_CHECK(q4_cuda_free(d_xout));
        Q4_CHECK(q4_cuda_free(d_sp)); Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // 6. q4_gdn_decode (M=1 interleaved vs M=2/4/8/16 ReplaySSM commit_len=1)
    {
        const int NV = 32, DK = 128, DV = 128, CH = 8192, MAX_M = 16;
        const float eps = 1e-6f;
        std::vector<__nv_bfloat16> h_qkv(MAX_M * CH), h_z(MAX_M * NV * DV), h_cw(CH * 4), h_nw(DV), h_cst(3 * CH);
        std::vector<half> h_a(MAX_M * NV), h_b(MAX_M * NV);
        std::vector<float> h_alog(NV), h_dtb(NV), h_ssm(NV * DV * DK);
        for (auto& v : h_qkv) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_z) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_a) v = __float2half(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_b) v = __float2half(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_cw) v = __float2bfloat16(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_nw) v = __float2bfloat16(rng.uniform(0.5f, 1.5f));
        for (auto& v : h_cst) v = __float2bfloat16(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_alog) v = rng.uniform(-2.0f, -0.5f);
        for (auto& v : h_dtb) v = rng.uniform(-1.0f, 0.5f);
        for (auto& v : h_ssm) v = rng.uniform(-0.1f, 0.1f);

        void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_ssmc, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_qkv, h_qkv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, h_z.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_z, h_z.data(), h_z.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_a, h_a.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_a, h_a.data(), h_a.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_b, h_b.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_b, h_b.data(), h_b.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cw, h_cw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_cw, h_cw.data(), h_cw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_al, h_alog.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_al, h_alog.data(), h_alog.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, h_dtb.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dt, h_dtb.data(), h_dtb.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_nw, h_nw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), h_nw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cst, h_cst.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ssm, h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ssmc, h_ssm.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, MAX_M * NV * DV * 2));

        auto run_m = [&](int m, std::vector<__nv_bfloat16>& y0, std::vector<float>& ssm1) {
            Q4_CHECK(q4_cuda_memcpy_h2d(d_cst, h_cst.data(), h_cst.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ssm, h_ssm.data(), h_ssm.size() * 4));
            Q4GdnDecodeDesc d{};
            d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b; d.conv_w = d_cw;
            d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
            d.conv_state = d_cst; d.ssm_state = d_ssm;
            d.ssm_commit = (m > 1) ? d_ssmc : nullptr;
            d.y = d_y; d.m = m; d.commit_len = 1; d.ab_dtype = Q4_DTYPE_F16; d.eps = eps;
            d.flags = (m > 1) ? (Q4_FLAG_REPLAY_SSM | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST)
                              : (Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST);
            Q4_CHECK(q4_gdn_decode_step(&d, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            y0.resize(NV * DV); ssm1.resize(h_ssm.size());
            Q4_CHECK(q4_cuda_memcpy_d2h(y0.data(), d_y, y0.size() * 2));
            Q4_CHECK(q4_cuda_memcpy_d2h(ssm1.data(), (m > 1) ? d_ssmc : d_ssm, ssm1.size() * 4));
        };

        std::vector<__nv_bfloat16> ref_y, cur_y;
        std::vector<float> ref_s, cur_s;
        run_m(1, ref_y, ref_s);
        for (int m : {2, 4, 8, 16}) {
            run_m(m, cur_y, cur_s);
            BitDiffStats sy = diff_bf16(ref_y, cur_y, NV * DV);
            BitDiffStats ss = diff_f32(ref_s, cur_s, ref_s.size());
            bool exact = sy.bit_exact() && ss.bit_exact();
            if (!exact) ok = false;
            std::printf("  [ROW0-INV] q4_gdn_decode            M=1 vs M=%2d: y(abs=%.6g ulp=%u) ssm(abs=%.6g ulp=%u) bit_exact=%s %s\n",
                        m, sy.max_abs, sy.max_ulp, ss.max_abs, ss.max_ulp,
                        exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
        }

        Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
        Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
        Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
        Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_ssmc)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // 7. q4_paged_gqa (S_row0=2048 causal verify where seq_len = S_row0 + m - 1, plus S_row0=48!)
    {
        const int NQ = 16, NKV = 2, HD = 256, PS = 16, MAX_M = 32;
        const int S_MAX = 2048 + MAX_M;
        const int NP = (S_MAX + PS - 1) / PS;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<__nv_bfloat16> h_q(MAX_M * NQ * HD), h_qg(MAX_M * NQ * HD);
        std::vector<__nv_bfloat16> h_kc(static_cast<size_t>(NP) * PS * NKV * HD);
        std::vector<__nv_bfloat16> h_vc(static_cast<size_t>(NP) * PS * NKV * HD);
        std::vector<int32_t> h_pt(NP);
        for (auto& v : h_q) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_qg) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_kc) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_vc) v = __float2bfloat16(rng.uniform(-0.8f, 0.8f));
        for (int i = 0; i < NP; ++i) h_pt[i] = NP - 1 - i;

        void *d_q, *d_qg, *d_kc, *d_vc, *d_pt, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_q, h_q.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_q, h_q.data(), h_q.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_qg, h_qg.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_qg, h_qg.data(), h_qg.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_kc, h_kc.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_kc, h_kc.data(), h_kc.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_vc, h_vc.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_vc, h_vc.data(), h_vc.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_pt, h_pt.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_pt, h_pt.data(), h_pt.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, h_q.size() * 2));

        for (int s0 : {48, 2048}) {
            auto run_m = [&](int m, std::vector<__nv_bfloat16>& y0) {
                Q4AttnDecodeDesc d{};
                d.q = d_q; d.q_gate = d_qg; d.k_cache = d_kc; d.v_cache = d_vc; d.page_table = d_pt; d.y = d_y;
                d.m = m; d.seq_len = s0 + m - 1; d.page_size = PS; d.nq = NQ; d.nkv = NKV; d.hd = HD;
                d.scale = scale; d.flags = Q4_FLAG_CAUSAL | Q4_FLAG_PDL;
                Q4_CHECK(q4_attn_decode_gqa(&d, stream));
                Q4_CHECK(q4_cuda_stream_sync(stream));
                y0.resize(NQ * HD);
                Q4_CHECK(q4_cuda_memcpy_d2h(y0.data(), d_y, y0.size() * 2));
            };
            std::vector<__nv_bfloat16> ref0, cur0;
            run_m(1, ref0);
            for (int m : {2, 4, 8, 16, 32}) {
                run_m(m, cur0);
                BitDiffStats st = diff_bf16(ref0, cur0, NQ * HD);
                if (!st.bit_exact()) ok = false;
                std::printf("  [ROW0-INV] q4_paged_gqa S0=%4d     M=1 vs M=%2d: max_abs=%.6g max_ulp=%u bit_exact=%s %s\n",
                            s0, m, st.max_abs, st.max_ulp, st.bit_exact() ? "YES" : "NO", st.bit_exact() ? "PASS" : "FAIL");
            }
        }

        Q4_CHECK(q4_cuda_free(d_q)); Q4_CHECK(q4_cuda_free(d_qg)); Q4_CHECK(q4_cuda_free(d_kc));
        Q4_CHECK(q4_cuda_free(d_vc)); Q4_CHECK(q4_cuda_free(d_pt)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // 8. q4_head_screen_and_rescore (V=8192, K=2048, M=1 vs M=2/4/8/16/32/64/128/256)
    {
        const int V = 8192, K = 2048, TW = 64, NB = V / 64, MAX_M = 256;
        const size_t t_words = static_cast<size_t>(K / 16) * (V / 16) * TW;
        std::vector<uint32_t> h_t(t_words);
        for (auto& w : h_t) w = rng.u32();
        std::vector<half> h_suh(K), h_svh(V);
        for (auto& v : h_suh) v = __float2half(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_svh) v = __float2half(rng.uniform(-0.4f, 0.4f));
        std::vector<__nv_bfloat16> h_x(MAX_M * K);
        for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));

        void *d_x, *d_t, *d_suh, *d_svh, *d_qw, *d_qsc, *d_qzr, *d_berr;
        void *d_bmax, *d_bub, *d_rlb, *d_ublk, *d_umsk, *d_ucnt, *d_tok, *d_sc;
        Q4_CHECK(q4_cuda_malloc(&d_x, h_x.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), h_x.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_t, t_words * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_t, h_t.data(), t_words * 4));
        Q4_CHECK(q4_cuda_malloc(&d_suh, K * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_suh, h_suh.data(), K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_svh, V * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_svh, h_svh.data(), V * 2));
        Q4_CHECK(q4_cuda_malloc(&d_qw, static_cast<size_t>(V) * K / 2));
        Q4_CHECK(q4_cuda_malloc(&d_qsc, static_cast<size_t>(V) * (K / 64) * 2));
        Q4_CHECK(q4_cuda_malloc(&d_qzr, static_cast<size_t>(V) * (K / 64) * 2));
        Q4_CHECK(q4_cuda_malloc(&d_berr, NB * 4));
        Q4_CHECK(q4_cuda_malloc(&d_bmax, MAX_M * NB * 4));
        Q4_CHECK(q4_cuda_malloc(&d_bub, MAX_M * NB * 4));
        Q4_CHECK(q4_cuda_malloc(&d_rlb, MAX_M * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ublk, NB * 4));
        Q4_CHECK(q4_cuda_malloc(&d_umsk, NB * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ucnt, 4));
        Q4_CHECK(q4_cuda_malloc(&d_tok, MAX_M * 4));
        Q4_CHECK(q4_cuda_malloc(&d_sc, MAX_M * 4));

        Q4_CHECK(q4_head_build_shadow_from_exl3(d_t, d_suh, d_svh, d_qw, d_qsc, d_qzr, d_berr, V, K, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));

        auto run_m = [&](int m, int32_t& tok0, float& sc0) {
            Q4HeadScreenDesc d{};
            d.x = d_x; d.q4_w = d_qw; d.q4_sc = d_qsc; d.q4_zr = d_qzr; d.block_err = d_berr;
            d.exl3_trellis = d_t; d.exl3_suh = d_suh; d.exl3_svh = d_svh;
            d.bmax = d_bmax; d.bub = d_bub; d.row_lb = d_rlb;
            d.uni_blocks = d_ublk; d.uni_masks = d_umsk; d.uni_count = d_ucnt;
            d.out_tokens = d_tok; d.out_scores = d_sc;
            d.m = m; d.v = V; d.k = K; d.min_hot = 16; d.max_hot = NB;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            Q4_CHECK(q4_head_screen_and_rescore(&d, stream));
            Q4_CHECK(q4_cuda_stream_sync(stream));
            Q4_CHECK(q4_cuda_memcpy_d2h(&tok0, d_tok, 4));
            Q4_CHECK(q4_cuda_memcpy_d2h(&sc0, d_sc, 4));
        };

        int32_t ref_tok = -1, cur_tok = -1;
        float ref_sc = 0.0f, cur_sc = 0.0f;
        run_m(1, ref_tok, ref_sc);
        for (int m : {2, 4, 8, 16, 32, 64, 128, 256}) {
            run_m(m, cur_tok, cur_sc);
            std::vector<float> a = {ref_sc}, b = {cur_sc};
            BitDiffStats st = diff_f32(a, b, 1);
            bool exact = (ref_tok == cur_tok) && st.bit_exact();
            if (!exact) ok = false;
            std::printf("  [ROW0-INV] q4_head_screen_rescore   M=1 vs M=%3d: tok=%d/%d max_abs=%.6g max_ulp=%u bit_exact=%s %s\n",
                        m, ref_tok, cur_tok, st.max_abs, st.max_ulp, exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_t)); Q4_CHECK(q4_cuda_free(d_suh));
        Q4_CHECK(q4_cuda_free(d_svh)); Q4_CHECK(q4_cuda_free(d_qw)); Q4_CHECK(q4_cuda_free(d_qsc));
        Q4_CHECK(q4_cuda_free(d_qzr)); Q4_CHECK(q4_cuda_free(d_berr)); Q4_CHECK(q4_cuda_free(d_bmax));
        Q4_CHECK(q4_cuda_free(d_bub)); Q4_CHECK(q4_cuda_free(d_rlb)); Q4_CHECK(q4_cuda_free(d_ublk));
        Q4_CHECK(q4_cuda_free(d_umsk)); Q4_CHECK(q4_cuda_free(d_ucnt)); Q4_CHECK(q4_cuda_free(d_tok));
        Q4_CHECK(q4_cuda_free(d_sc));
    }

    return ok;
}

bool test_parity_odd_m_stress(Q4Stream stream) {
    bool ok = true;
    Rng rng(1009);
    std::printf("\n================================================================================\n");
    std::printf("NON-64-MULTIPLE ODD-M DEADLOCK & PDL STRESS SUITE (M=139..300, PDL={0,1})\n");
    std::printf("================================================================================\n");

    const std::vector<int> odd_ms = {139, 161, 162, 163, 255, 257, 259, 300};
    const int MAX_M = 300;
    auto all_finite_bf16 = [](const std::vector<__nv_bfloat16>& v) {
        for (const auto& x : v) if (!std::isfinite(__bfloat162float(x))) return false;
        return true;
    };

    // 1. HC MXFP8 Standard + Qwen4 GatedResidual (M=139..300, PDL=0/1)
    {
        const int K = 8192, LOW = 256, N_DN = 272, N_UP = 2048;
        const int n64_d = (N_DN + 63) / 64, kg_d = K / 64;
        const int n64_u = K / 64, kg_u = LOW / 64;
        std::vector<uint8_t> h_wdf(n64_d * kg_d * 4096), h_wds(n64_d * kg_d * 128);
        std::vector<uint8_t> h_wuf(n64_u * kg_u * 4096), h_wus(n64_u * kg_u * 128);
        for (auto& b : h_wdf) b = static_cast<uint8_t>(rng.u32() & 0x77u);
        for (auto& b : h_wds) b = static_cast<uint8_t>(122 + (rng.u32() & 7u));
        for (auto& b : h_wuf) b = static_cast<uint8_t>(rng.u32() & 0x77u);
        for (auto& b : h_wus) b = static_cast<uint8_t>(122 + (rng.u32() & 7u));
        std::vector<float> h_nw(K);
        for (auto& v : h_nw) v = rng.uniform(0.5f, 1.5f);
        std::vector<__nv_bfloat16> h_h(static_cast<size_t>(MAX_M) * K);
        for (auto& v : h_h) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));

        void *d_h, *d_nw, *d_wdf, *d_wds, *d_wuf, *d_wus, *d_act, *d_inj, *d_xo, *d_sp, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_h, h_h.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_h, h_h.data(), h_h.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_nw, K * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_nw, h_nw.data(), K * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wdf, h_wdf.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wdf, h_wdf.data(), h_wdf.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wds, h_wds.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wds, h_wds.data(), h_wds.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wuf, h_wuf.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wuf, h_wuf.data(), h_wuf.size()));
        Q4_CHECK(q4_cuda_malloc(&d_wus, h_wus.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wus, h_wus.data(), h_wus.size()));
        Q4_CHECK(q4_cuda_malloc(&d_act, static_cast<size_t>(MAX_M) * LOW * 2));
        Q4_CHECK(q4_cuda_malloc(&d_inj, static_cast<size_t>(MAX_M) * 16 * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xo, static_cast<size_t>(MAX_M) * N_UP * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sp, 8 * 256 * N_DN * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 256 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 256 * 4, stream));

        bool sub_ok = true;
        for (int m : odd_ms) {
            for (int pdl : {0, 1}) {
                // Standard HC
                Q4HcMxfp8Desc d{};
                d.h_in = d_h; d.hc_norm_w = d_nw;
                d.w_down_fp8 = d_wdf; d.w_down_sc = d_wds;
                d.w_up_fp8 = d_wuf; d.w_up_sc = d_wus;
                d.act = d_act; d.inj = d_inj; d.x_out = d_xo;
                d.split_part = (m <= 256) ? d_sp : nullptr;
                d.counters = (m <= 256) ? d_cnt : nullptr;
                d.m = m; d.k = K; d.low = LOW; d.n_down = N_DN; d.n_up = N_UP;
                d.norm_dtype = Q4_DTYPE_F32; d.eps = 1e-6f;
                d.flags = Q4_FLAG_EVICT_FIRST | (pdl ? Q4_FLAG_PDL : 0u);
                Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
                // Qwen4 GatedResidual HC
                Q4HcMxfp8Desc dg = d;
                dg.n_down = LOW; dg.n_up = K; dg.inj = nullptr;
                dg.flags |= Q4_FLAG_HC_GATED_RESIDUAL;
                Q4_CHECK(q4_hc_mxfp8_down_act(&dg, stream));
                Q4_CHECK(q4_hc_mxfp8_up_mix(&dg, stream));
                Q4_CHECK(q4_cuda_stream_sync(stream));
                std::vector<__nv_bfloat16> h_xo(static_cast<size_t>(m) * N_UP);
                Q4_CHECK(q4_cuda_memcpy_d2h(h_xo.data(), d_xo, h_xo.size() * 2));
                if (!all_finite_bf16(h_xo)) sub_ok = false;
            }
        }
        if (!sub_ok) ok = false;
        std::printf("  [ODD-M] HC MXFP8 Std+GatedResidual  M={139..300} PDL={0,1}: %s\n", sub_ok ? "PASS" : "FAIL");
        Q4_CHECK(q4_cuda_free(d_h)); Q4_CHECK(q4_cuda_free(d_nw));
        Q4_CHECK(q4_cuda_free(d_wdf)); Q4_CHECK(q4_cuda_free(d_wds));
        Q4_CHECK(q4_cuda_free(d_wuf)); Q4_CHECK(q4_cuda_free(d_wus));
        Q4_CHECK(q4_cuda_free(d_act)); Q4_CHECK(q4_cuda_free(d_inj));
        Q4_CHECK(q4_cuda_free(d_xo)); Q4_CHECK(q4_cuda_free(d_sp)); Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // 2. Router + MoE EXL3 (M=139..300, PDL=0/1)
    {
        const int E = 32, K = 2048, INTER = 512, TOPK = 8, K2 = 8, TW = 32;
        const size_t gu_w = static_cast<size_t>(K / 16) * (INTER / 16) * TW;
        std::vector<uint32_t> h_t(E * gu_w);
        for (auto& w : h_t) w = rng.u32();
        std::vector<half> h_su(E * K), h_sv(E * INTER), h_dsu(E * INTER), h_dsv(E * K), h_gw(E * K);
        for (auto& v : h_su) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_sv) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_dsu) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_dsv) v = __float2half(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_gw) v = __float2half(rng.uniform(-0.5f, 0.5f));
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(MAX_M) * K);
        for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));

        void *d_x, *d_gw, *d_lg, *d_ids, *d_wts, *d_t, *d_su, *d_sv, *d_dsu, *d_dsv, *d_xd, *d_y, *d_sc, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_x, h_x.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), h_x.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gw, h_gw.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_gw, h_gw.data(), h_gw.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_lg, static_cast<size_t>(MAX_M) * E * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ids, static_cast<size_t>(MAX_M) * TOPK * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wts, static_cast<size_t>(MAX_M) * TOPK * 4));
        Q4_CHECK(q4_cuda_malloc(&d_t, h_t.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_t, h_t.data(), h_t.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_su, h_su.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_su, h_su.data(), h_su.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sv, h_sv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_sv, h_sv.data(), h_sv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsu, h_dsu.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsu, h_dsu.data(), h_dsu.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsv, h_dsv.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_dsv, h_dsv.data(), h_dsv.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xd, static_cast<size_t>(MAX_M) * TOPK * INTER * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(MAX_M) * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sc, 4 * 256 * TOPK * 2 * INTER * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 4096 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 4096 * 4, stream));

        bool sub_ok = true;
        for (int m : odd_ms) {
            for (int pdl : {0, 1}) {
                const uint32_t fl = Q4_FLAG_EVICT_FIRST | (pdl ? Q4_FLAG_PDL : 0u);
                Q4MoeRouteDesc rd{};
                rd.x = d_x; rd.gate_w = d_gw; rd.logits = d_lg; rd.expert_ids = d_ids; rd.expert_wts = d_wts;
                rd.m = m; rd.k = K; rd.num_experts = E; rd.topk = TOPK; rd.norm_topk = 1; rd.flags = fl;
                Q4_CHECK(q4_moe_route_topk(&rd, stream));

                Q4MoeExl3DecodeDesc md{};
                md.x = d_x; md.xd = d_xd; md.expert_ids = d_ids; md.expert_wts = d_wts;
                md.gate_trellis = d_t; md.gate_suh = d_su; md.gate_svh = d_sv;
                md.up_trellis = d_t; md.up_suh = d_su; md.up_svh = d_sv;
                md.down_trellis = d_t; md.down_suh = d_dsu; md.down_svh = d_dsv;
                md.y = d_y; md.scratch = d_sc; md.counters = d_cnt;
                md.m = m; md.k = K; md.inter = INTER; md.num_experts = E; md.topk = TOPK;
                md.k2 = K2; md.sk = 0; md.y_dtype = Q4_DTYPE_BF16; md.flags = fl;
                Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&md, stream));
                Q4_CHECK(q4_moe_exl3_down(&md, stream));
                Q4_CHECK(q4_cuda_stream_sync(stream));
                std::vector<__nv_bfloat16> h_y(static_cast<size_t>(m) * K);
                Q4_CHECK(q4_cuda_memcpy_d2h(h_y.data(), d_y, h_y.size() * 2));
                if (!all_finite_bf16(h_y)) sub_ok = false;
            }
        }
        if (!sub_ok) ok = false;
        std::printf("  [ODD-M] Router + MoE EXL3           M={139..300} PDL={0,1}: %s\n", sub_ok ? "PASS" : "FAIL");
        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_gw)); Q4_CHECK(q4_cuda_free(d_lg));
        Q4_CHECK(q4_cuda_free(d_ids)); Q4_CHECK(q4_cuda_free(d_wts)); Q4_CHECK(q4_cuda_free(d_t));
        Q4_CHECK(q4_cuda_free(d_su)); Q4_CHECK(q4_cuda_free(d_sv)); Q4_CHECK(q4_cuda_free(d_dsu));
        Q4_CHECK(q4_cuda_free(d_dsv)); Q4_CHECK(q4_cuda_free(d_xd)); Q4_CHECK(q4_cuda_free(d_y));
        Q4_CHECK(q4_cuda_free(d_sc)); Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // 3. MXFP8 Quantize + Prefill GEMM (M=139..300, PDL=0/1) + Dense EXL3 & Head (M<=255, PDL=0/1)
    {
        const int K = 2048, N = 512, K2 = 12, TW = 48;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(MAX_M) * K);
        for (auto& v : h_x) v = __float2bfloat16(rng.uniform(-1.0f, 1.0f));
        std::vector<uint8_t> h_wf((N / 64) * (K / 64) * 4096), h_ws((N / 64) * (K / 64) * 128);
        for (auto& b : h_wf) b = static_cast<uint8_t>(rng.u32() & 0x77u);
        for (auto& b : h_ws) b = static_cast<uint8_t>(122 + (rng.u32() & 7u));
        std::vector<uint32_t> h_t(static_cast<size_t>(K / 16) * (N / 16) * TW);
        for (auto& w : h_t) w = rng.u32();
        std::vector<half> h_su(K), h_sv(N);
        for (auto& v : h_su) v = __float2half(rng.uniform(-0.8f, 0.8f));
        for (auto& v : h_sv) v = __float2half(rng.uniform(-0.5f, 0.5f));

        void *d_x, *d_af, *d_as, *d_wf, *d_ws, *d_y, *d_t, *d_su, *d_sv, *d_sz, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_x, h_x.size() * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x.data(), h_x.size() * 2));
        Q4_CHECK(q4_cuda_malloc(&d_af, static_cast<size_t>(MAX_M) * K));
        Q4_CHECK(q4_cuda_malloc(&d_as, static_cast<size_t>(MAX_M) * (K / 32)));
        Q4_CHECK(q4_cuda_malloc(&d_wf, h_wf.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_wf, h_wf.data(), h_wf.size()));
        Q4_CHECK(q4_cuda_malloc(&d_ws, h_ws.size())); Q4_CHECK(q4_cuda_memcpy_h2d(d_ws, h_ws.data(), h_ws.size()));
        Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(MAX_M) * N * 2));
        Q4_CHECK(q4_cuda_malloc(&d_t, h_t.size() * 4)); Q4_CHECK(q4_cuda_memcpy_h2d(d_t, h_t.data(), h_t.size() * 4));
        Q4_CHECK(q4_cuda_malloc(&d_su, K * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_su, h_su.data(), K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sv, N * 2)); Q4_CHECK(q4_cuda_memcpy_h2d(d_sv, h_sv.data(), N * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sz, 16 * 256 * N * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 1024 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 1024 * 4, stream));

        bool sub_ok = true;
        for (int m : odd_ms) {
            for (int pdl : {0, 1}) {
                const uint32_t fl = pdl ? Q4_FLAG_PDL : 0u;
                Q4Mxfp8QuantDesc qd{};
                qd.x = d_x; qd.x_fp8 = d_af; qd.x_sc = d_as;
                qd.m = m; qd.k = K; qd.x_dtype = Q4_DTYPE_BF16; qd.apply_fwht = 0; qd.flags = fl;
                Q4_CHECK(q4_mxfp8_quantize(&qd, stream));
                Q4Mxfp8GemmDesc gd{};
                gd.a_fp8 = d_af; gd.a_sc = d_as; gd.w_fp8 = d_wf; gd.w_sc = d_ws; gd.y = d_y;
                gd.m = m; gd.n = N; gd.k = K; gd.y_dtype = Q4_DTYPE_BF16; gd.alpha = 1.0f; gd.flags = fl;
                Q4_CHECK(q4_mxfp8_gemm_prefill(&gd, stream));
                if (m <= 256) {
                    Q4Exl3DenseDesc dd{};
                    dd.x = d_x; dd.trellis = d_t; dd.suh = d_su; dd.svh = d_sv; dd.y = d_y;
                    dd.split_z = d_sz; dd.counters = d_cnt;
                    dd.m = m; dd.n = N; dd.k = K; dd.k2 = K2; dd.codebook = Q4_CB_MUL1; dd.sk = 0;
                    dd.x_dtype = Q4_DTYPE_BF16; dd.y_dtype = Q4_DTYPE_BF16;
                    dd.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_EVICT_FIRST | fl;
                    Q4_CHECK(q4_exl3_dense_decode(&dd, stream));
                }
                Q4_CHECK(q4_cuda_stream_sync(stream));
                std::vector<__nv_bfloat16> h_y(static_cast<size_t>(m) * N);
                Q4_CHECK(q4_cuda_memcpy_d2h(h_y.data(), d_y, h_y.size() * 2));
                if (!all_finite_bf16(h_y)) sub_ok = false;
            }
        }
        if (!sub_ok) ok = false;
        std::printf("  [ODD-M] MXFP8 GEMM + Dense EXL3     M={139..300} PDL={0,1}: %s\n", sub_ok ? "PASS" : "FAIL");
        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_af)); Q4_CHECK(q4_cuda_free(d_as));
        Q4_CHECK(q4_cuda_free(d_wf)); Q4_CHECK(q4_cuda_free(d_ws)); Q4_CHECK(q4_cuda_free(d_y));
        Q4_CHECK(q4_cuda_free(d_t)); Q4_CHECK(q4_cuda_free(d_su)); Q4_CHECK(q4_cuda_free(d_sv));
        Q4_CHECK(q4_cuda_free(d_sz)); Q4_CHECK(q4_cuda_free(d_cnt));
    }

    return ok;
}

// ============================================================================
// COLD (L2-FLUSHED), IN-GRAPH-SHAPED MICROBENCH SUITE (EXACT QWEN4-35B SHAPES)
// ============================================================================

void run_cold_microbenches(Q4Stream stream) {
    L2Flusher flusher;
    flusher.init(64ULL * 1024ULL * 1024ULL);  // 64 MiB > 24 MiB GB10 L2

    double sum_dense_m8_ms = 0.0, sum_dense_m16_ms = 0.0;
    double sum_router_m8_us = 0.0, sum_router_m16_us = 0.0;
    double sum_moe_m8_us = 0.0, sum_moe_m16_us = 0.0;
    double sum_hc_m8_us = 0.0, sum_hc_m16_us = 0.0;
    double sum_gdn_m8_us = 0.0, sum_gdn_m16_us = 0.0;
    double sum_head_m8_us = 0.0, sum_head_m16_us = 0.0;
    double sum_gqa_m8_us = 0.0, sum_gqa_m16_us = 0.0;

    std::printf("\n================================================================================\n");
    std::printf("COLD (64 MiB L2-flushed) IN-GRAPH MICROBENCHES vs GB10 ROOF (%.1f GB/s, %.1f TF)\n",
                GB10_DRAM_ROOF_GBS, GB10_MXFP8_ROOF_TFLOP);
    std::printf("================================================================================\n");

    // ---- 1. EXL3 Dense Decode (ALL 5 Qwen4 M=1 shapes + 250-call cold in-graph replay) ----
    {
        std::printf("\n[1] EXL3 Dense Decode (K2=12, 6-bit, FUSED_ROT_IN + L2::evict_first + 48-SM SK)\n");
        struct Shape { const char* name; int k; int n; int calls_per_step; bool bench_batch; };
        const Shape shapes[] = {
            {"GDN QKV (2048->8192)", 2048, 8192,  30, true},
            {"GDN/QSA (2048->4096)", 2048, 4096,  40, true},
            {"GDN/QSA (4096->2048)", 4096, 2048,  40, true},
            {"Shd/QKV (2048-> 512)", 2048,  512, 100, false},
            {"Shd Dn  ( 512->2048)",  512, 2048,  40, false},
        };
        const int max_m = 256, max_k = 4096, max_n = 8192, k2 = 12;
        const size_t max_tr_bytes = static_cast<size_t>(max_k / 16) * (max_n / 16) * (4 * k2) * 4;
        // Allocate 16 distinct 12.6 MB slabs (~201 MB total > 8x 24 MiB L2) for true cold back-to-back in-graph chains!
        constexpr int N_SLABS = 16;
        void *d_x, *d_tr_pool, *d_suh, *d_svh, *d_y, *d_z, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_x, max_m * max_k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_tr_pool, static_cast<size_t>(N_SLABS) * max_tr_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_suh, max_k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_svh, max_n * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, max_m * max_n * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, 16 * max_m * max_n * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 1024 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_x, 0x3c, max_m * max_k * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_tr_pool, 0x55, static_cast<size_t>(N_SLABS) * max_tr_bytes, stream));
        Q4_CHECK(q4_cuda_memset_async(d_suh, 0x3c, max_k * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_svh, 0x3c, max_n * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 1024 * 4, stream));
        void* d_tr = d_tr_pool;

        for (const auto& sh : shapes) {
            const double w_bytes = static_cast<double>(sh.k / 16) * (sh.n / 16) * (4 * k2) * 4.0;
            // Measure true cold back-to-back in-graph M=1 latency (N_CHAIN calls cycling over >64 MiB unique weights!)
            const int n_chain = (sh.n == 512 || sh.k == 512) ? 64 : 16;
            const size_t step_stride = (static_cast<size_t>(sh.k / 16) * (sh.n / 16) * (4 * k2) * 4 + 4095) & ~size_t(4095);
            const size_t pool_slots = (static_cast<size_t>(N_SLABS) * max_tr_bytes) / step_stride;
            double chain_us = bench_cold_graph_us(flusher, stream, [&]() {
                for (int ci = 0; ci < n_chain; ++ci) {
                    Q4Exl3DenseDesc d{};
                    d.x = d_x;
                    d.trellis = static_cast<const uint8_t*>(d_tr_pool) + (static_cast<size_t>(ci) % pool_slots) * step_stride;
                    d.suh = d_suh; d.svh = d_svh; d.y = d_y;
                    d.split_z = d_z; d.counters = d_cnt;
                    d.m = 1; d.n = sh.n; d.k = sh.k; d.k2 = k2;
                    d.codebook = Q4_CB_MUL1; d.x_dtype = Q4_DTYPE_BF16; d.y_dtype = Q4_DTYPE_BF16;
                    d.sk = 0;
                    d.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
                    Q4_CHECK(q4_exl3_dense_decode(&d, stream));
                }
            }) / static_cast<double>(n_chain);
            double chain_gbs = (w_bytes / 1e9) / (chain_us / 1e6);
            std::printf("  %-20s M= 1 in-graph  : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof (x%3d = %.3f ms)\n",
                        sh.name, chain_us, chain_gbs, 100.0 * chain_gbs / GB10_DRAM_ROOF_GBS,
                        sh.calls_per_step, chain_us * sh.calls_per_step / 1000.0);

            const std::vector<int> ms = sh.bench_batch ? std::vector<int>{1, 8, 16, 32, 64, 128, 256} : std::vector<int>{1, 8, 16};
            for (int m : ms) {
                int sk_list[2] = {0, 1};
                const char* sk_lbl[2] = {"auto(48SM)", "SK=1(pow2)"};
                for (int si = 0; si < (m == 1 ? 2 : 1); ++si) {
                    Q4Exl3DenseDesc d{};
                    d.x = d_x; d.trellis = d_tr; d.suh = d_suh; d.svh = d_svh; d.y = d_y;
                    d.split_z = d_z; d.counters = d_cnt;
                    d.m = m; d.n = sh.n; d.k = sh.k; d.k2 = k2;
                    d.codebook = Q4_CB_MUL1; d.x_dtype = Q4_DTYPE_BF16; d.y_dtype = Q4_DTYPE_BF16;
                    d.sk = sk_list[si];
                    d.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

                    double us = bench_cold_graph_us(flusher, stream, [&]() {
                        Q4_CHECK(q4_exl3_dense_decode(&d, stream));
                    });
                    if (si == 0 && m == 8)  sum_dense_m8_ms  += us * sh.calls_per_step / 1000.0;
                    if (si == 0 && m == 16) sum_dense_m16_ms += us * sh.calls_per_step / 1000.0;
                    double gbs = (w_bytes / 1e9) / (us / 1e6);
                    std::printf("  %-20s M=%2d %-10s: %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                                sh.name, m, sk_lbl[si], us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);
                }
            }
        }

        // Exact 250-call Cold In-Graph Qwen4 EXL3 Dense Workload Replay (M=1, M=8, M=16 — 990.9 MB weights -> 4.202 ms floor!)
        {
            const size_t pool_bytes = static_cast<size_t>(N_SLABS) * max_tr_bytes;
            double total_bytes = 0.0;
            for (const auto& sh : shapes)
                total_bytes += static_cast<double>(sh.calls_per_step) * (sh.k / 16) * (sh.n / 16) * (4 * k2) * 4.0;
            for (int rm : {1, 8, 16}) {
                double us_250 = bench_cold_graph_us(flusher, stream, [&]() {
                    size_t byte_off = 0;
                    for (const auto& sh : shapes) {
                        const size_t wb = static_cast<size_t>(sh.k / 16) * (sh.n / 16) * (4 * k2) * 4;
                        for (int c = 0; c < sh.calls_per_step; ++c) {
                            if (byte_off + wb > pool_bytes) byte_off = 0;
                            Q4Exl3DenseDesc d{};
                            d.x = d_x;
                            d.trellis = static_cast<const uint8_t*>(d_tr_pool) + byte_off;
                            d.suh = d_suh; d.svh = d_svh; d.y = d_y;
                            d.split_z = d_z; d.counters = d_cnt;
                            d.m = rm; d.n = sh.n; d.k = sh.k; d.k2 = k2;
                            d.codebook = Q4_CB_MUL1; d.x_dtype = Q4_DTYPE_BF16; d.y_dtype = Q4_DTYPE_BF16;
                            d.sk = 0;
                            d.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
                            Q4_CHECK(q4_exl3_dense_decode(&d, stream));
                            byte_off += (wb + 4095) & ~size_t(4095);
                        }
                    }
                }, 3, 11);
                double gbs_250 = (total_bytes / 1e9) / (us_250 / 1e6);
                std::printf("  >> QWEN4 250-CALL M=%2d DENSE REPLAY : %7.3f ms | %6.1f GB/s | %5.1f%% DRAM roof (floor 4.202 ms)\n",
                            rm, us_250 / 1000.0, gbs_250, 100.0 * gbs_250 / GB10_DRAM_ROOF_GBS);
            }
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_tr_pool)); Q4_CHECK(q4_cuda_free(d_suh));
        Q4_CHECK(q4_cuda_free(d_svh)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_z));
        Q4_CHECK(q4_cuda_free(d_cnt));

        // Phase 10: FP16-TC Exact EXL3 Dense Prefill (M > 256: 4096->2048 & 2048->8192 at M=512, 2048, 4096)
        {
            const int pf_max_m = 4096, pf_max_k = 4096, pf_max_n = 8192;
            void *p_x, *p_tr, *p_suh, *p_svh, *p_y;
            const size_t pf_tr_bytes = static_cast<size_t>(pf_max_k / 16) * (pf_max_n / 16) * (4 * k2) * 4;
            Q4_CHECK(q4_cuda_malloc(&p_x, static_cast<size_t>(pf_max_m) * pf_max_k * 2));
            Q4_CHECK(q4_cuda_malloc(&p_tr, pf_tr_bytes));
            Q4_CHECK(q4_cuda_malloc(&p_suh, pf_max_k * 2));
            Q4_CHECK(q4_cuda_malloc(&p_svh, pf_max_n * 2));
            Q4_CHECK(q4_cuda_malloc(&p_y, static_cast<size_t>(pf_max_m) * pf_max_n * 2));
            Q4_CHECK(q4_cuda_memset_async(p_x, 0x3c, static_cast<size_t>(pf_max_m) * pf_max_k * 2, stream));
            Q4_CHECK(q4_cuda_memset_async(p_tr, 0x55, pf_tr_bytes, stream));
            Q4_CHECK(q4_cuda_memset_async(p_suh, 0x3c, pf_max_k * 2, stream));
            Q4_CHECK(q4_cuda_memset_async(p_svh, 0x3c, pf_max_n * 2, stream));

            struct PfShape { const char* name; int k; int n; };
            const PfShape pf_sh[] = {
                {"DensePF 4096->2048", 4096, 2048},
                {"DensePF 2048->8192", 2048, 8192},
            };
            for (const auto& ps : pf_sh) {
                for (int pm : {512, 2048, 4096}) {
                    Q4Exl3DenseDesc d{};
                    d.x = p_x; d.trellis = p_tr; d.suh = p_suh; d.svh = p_svh; d.y = p_y;
                    d.m = pm; d.n = ps.n; d.k = ps.k; d.k2 = k2; d.codebook = Q4_CB_MUL1;
                    d.x_dtype = Q4_DTYPE_BF16; d.y_dtype = Q4_DTYPE_BF16;
                    d.flags = Q4_FLAG_FUSED_ROT_IN | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
                    double us = bench_cold_graph_us(flusher, stream, [&]() {
                        Q4_CHECK(q4_exl3_dense_decode(&d, stream));
                    }, 2, 9);
                    double tf = (2.0 * static_cast<double>(pm) * ps.n * ps.k / 1e12) / (us / 1e6);
                    std::printf("  %-20s M=%4d FP16-TC : %7.2f us | %6.1f TFLOPS\n", ps.name, pm, us, tf);
                }
            }
            Q4_CHECK(q4_cuda_free(p_x)); Q4_CHECK(q4_cuda_free(p_tr));
            Q4_CHECK(q4_cuda_free(p_suh)); Q4_CHECK(q4_cuda_free(p_svh)); Q4_CHECK(q4_cuda_free(p_y));
        }
    }

    // ---- 2. MoE Router + EXL3 Routed MoE Decode (E=256, topk=8, K=2048, inter=512, K2=8) ----
    {
        std::printf("\n[2] MoE Router (256x2048) + EXL3 Routed MoE Decode (8/256 experts, K2=8, 2048<->512)\n");
        const int E = 256, topk = 8, K = 2048, inter = 512, k2 = 8, max_m = 256;
        // Allocate 64 distinct experts (~100 MB total) to measure realistic grouped batching M=1..256
        const int E_alloc = 64;
        const size_t gu_e_bytes = static_cast<size_t>(K / 16) * (inter / 16) * (4 * k2) * 4;  // 524,288 B
        const size_t dn_e_bytes = gu_e_bytes;

        void *d_x, *d_gw, *d_lg, *d_ids, *d_wts, *d_xd, *d_y, *d_scr, *d_cnt;
        void *d_gtr, *d_utr, *d_dtr, *d_gsuh, *d_gsvh, *d_usuh, *d_usvh, *d_dsuh, *d_dsvh;
        Q4_CHECK(q4_cuda_malloc(&d_x, max_m * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gw, E * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_lg, max_m * E * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ids, max_m * topk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wts, max_m * topk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_xd, max_m * topk * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, max_m * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_scr, 4 * max_m * topk * 2 * inter * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, max_m * topk * 4 * 4));
        Q4_CHECK(q4_cuda_malloc(&d_gtr, E_alloc * gu_e_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_utr, E_alloc * gu_e_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_dtr, E_alloc * dn_e_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_gsuh, E_alloc * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gsvh, E_alloc * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usuh, E_alloc * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usvh, E_alloc * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsuh, E_alloc * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsvh, E_alloc * K * 2));

        std::vector<int32_t> h_ids(max_m * topk);
        std::vector<float> h_wts(max_m * topk, 0.125f);
        for (int r = 0; r < max_m; ++r)
            for (int tk = 0; tk < topk; ++tk)
                h_ids[r * topk + tk] = (r * 3 + tk) % E_alloc;
        Q4_CHECK(q4_cuda_memcpy_h2d(d_ids, h_ids.data(), max_m * topk * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_wts, h_wts.data(), max_m * topk * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, max_m * topk * 4 * 4, stream));

        // Router bench
        for (int m : {1, 8, 16, 32, 64, 128, 256}) {
            Q4MoeRouteDesc rd{};
            rd.x = d_x; rd.gate_w = d_gw; rd.logits = d_lg; rd.expert_ids = d_ids; rd.expert_wts = d_wts;
            rd.m = m; rd.k = K; rd.num_experts = E; rd.topk = topk; rd.norm_topk = 1;
            rd.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_route_topk(&rd, stream));
            });
            if (m == 8)  sum_router_m8_us  = us;
            if (m == 16) sum_router_m16_us = us;
            double gbs = (static_cast<double>(E) * K * 2.0 / 1e9) / (us / 1e6);
            std::printf("  Router (256x2048)    M=%3d          : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        m, us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);
        }

        // Restore valid expert_ids in [0..E_alloc)
        Q4_CHECK(q4_cuda_memcpy_h2d(d_ids, h_ids.data(), max_m * topk * 4));

        for (int m : {1, 4, 8, 16, 32, 64, 122, 128, 256}) {
            Q4MoeExl3DecodeDesc md{};
            md.x = d_x; md.xd = d_xd; md.expert_ids = d_ids; md.expert_wts = d_wts;
            md.gate_trellis = d_gtr; md.gate_suh = d_gsuh; md.gate_svh = d_gsvh;
            md.up_trellis = d_utr; md.up_suh = d_usuh; md.up_svh = d_usvh;
            md.down_trellis = d_dtr; md.down_suh = d_dsuh; md.down_svh = d_dsvh;
            md.y = d_y; md.scratch = d_scr; md.counters = d_cnt;
            md.m = m; md.k = K; md.inter = inter; md.num_experts = E_alloc; md.topk = topk;
            md.k2 = k2; md.sk = 0; md.y_dtype = Q4_DTYPE_BF16;
            md.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

            double us_gu = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&md, stream));
            });
            double us_dn = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_exl3_down(&md, stream));
            });
            double us_tot = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&md, stream));
                Q4_CHECK(q4_moe_exl3_down(&md, stream));
            });
            if (m == 8)  sum_moe_m8_us  = us_tot;
            if (m == 16) sum_moe_m16_us = us_tot;
            // Exact unique active experts touched across M rows
            std::vector<uint8_t> seen(E_alloc, 0);
            int uniq_e = 0;
            for (int i = 0; i < m * topk; ++i) {
                if (!seen[h_ids[i]]) { seen[h_ids[i]] = 1; ++uniq_e; }
            }
            double bytes_gu = static_cast<double>(uniq_e) * 2.0 * gu_e_bytes;
            double bytes_dn = static_cast<double>(uniq_e) * dn_e_bytes;
            double gbs_gu = (bytes_gu / 1e9) / (us_gu / 1e6);
            double gbs_dn = (bytes_dn / 1e9) / (us_dn / 1e6);
            double gbs_tot = ((bytes_gu + bytes_dn) / 1e9) / (us_tot / 1e6);
            std::printf("  MoE Gate||Up (E=%2d)  M=%3d          : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        uniq_e, m, us_gu, gbs_gu, 100.0 * gbs_gu / GB10_DRAM_ROOF_GBS);
            std::printf("  MoE Down     (E=%2d)  M=%3d          : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        uniq_e, m, us_dn, gbs_dn, 100.0 * gbs_dn / GB10_DRAM_ROOF_GBS);
            std::printf("  MoE PDL Pair (E=%2d)  M=%3d          : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof (%.2f us/tok)\n",
                        uniq_e, m, us_tot, gbs_tot, 100.0 * gbs_tot / GB10_DRAM_ROOF_GBS, us_tot / m);
        }

        // Cold 40-layer in-graph MoE PDL Pair M=1 chain (cycles 8 disjoint 8-expert sets = 100.7 MB > 64 MiB L2)
        {
            const int MOE_LAYERS = 40;
            std::vector<int32_t> h_ids_pool(8 * topk);
            for (int s = 0; s < 8; ++s)
                for (int k_i = 0; k_i < topk; ++k_i)
                    h_ids_pool[s * topk + k_i] = (s * topk + k_i) % E_alloc;
            void* d_ids_pool = nullptr;
            Q4_CHECK(q4_cuda_malloc(&d_ids_pool, h_ids_pool.size() * 4));
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ids_pool, h_ids_pool.data(), h_ids_pool.size() * 4));

            Q4MoeExl3DecodeDesc md{};
            md.x = d_x; md.xd = d_xd; md.expert_wts = d_wts;
            md.gate_trellis = d_gtr; md.gate_suh = d_gsuh; md.gate_svh = d_gsvh;
            md.up_trellis = d_utr; md.up_suh = d_usuh; md.up_svh = d_usvh;
            md.down_trellis = d_dtr; md.down_suh = d_dsuh; md.down_svh = d_dsvh;
            md.y = d_y; md.scratch = d_scr; md.counters = d_cnt;
            md.m = 1; md.k = K; md.inter = inter; md.num_experts = E_alloc; md.topk = topk;
            md.k2 = k2; md.sk = 0; md.y_dtype = Q4_DTYPE_BF16;
            md.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double tot_us = bench_cold_graph_us(flusher, stream, [&]() {
                for (int l = 0; l < MOE_LAYERS; ++l) {
                    md.expert_ids = static_cast<int32_t*>(d_ids_pool) + (l % 8) * topk;
                    Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&md, stream));
                    Q4_CHECK(q4_moe_exl3_down(&md, stream));
                }
            }, 2, 9);
            const double us_per = tot_us / MOE_LAYERS;
            const double bytes_m1 = static_cast<double>(topk) * (2.0 * gu_e_bytes + dn_e_bytes);
            const double gbs = (bytes_m1 / 1e9) / (us_per / 1e6);
            std::printf("  MoE 40-layer M=1     (in-graph)     : %7.2f us/call (%6.3f ms/step) | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        us_per, tot_us / 1000.0, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);
            Q4_CHECK(q4_cuda_free(d_ids_pool));
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_gw)); Q4_CHECK(q4_cuda_free(d_lg)); Q4_CHECK(q4_cuda_free(d_ids));
        Q4_CHECK(q4_cuda_free(d_wts)); Q4_CHECK(q4_cuda_free(d_xd)); Q4_CHECK(q4_cuda_free(d_y));
        Q4_CHECK(q4_cuda_free(d_scr)); Q4_CHECK(q4_cuda_free(d_cnt));
        Q4_CHECK(q4_cuda_free(d_gtr)); Q4_CHECK(q4_cuda_free(d_utr)); Q4_CHECK(q4_cuda_free(d_dtr));
        Q4_CHECK(q4_cuda_free(d_gsuh)); Q4_CHECK(q4_cuda_free(d_gsvh)); Q4_CHECK(q4_cuda_free(d_usuh));
        Q4_CHECK(q4_cuda_free(d_usvh)); Q4_CHECK(q4_cuda_free(d_dsuh)); Q4_CHECK(q4_cuda_free(d_dsvh));
    }

    // ---- 2B. Prefill MoE EXL3->FP16-TC (Full Qwen4-35B E=256, topk=8, K=2048, I=512, K2=8, 402.7 MB/layer) ----
    {
        std::printf("\n[2B] Prefill MoE EXL3->FP16-TC (E=256, topk=8, K=2048, I=512, K2=8, 402.7 MB/layer)\n");
        const int E = 256, topk = 8, K = 2048, inter = 512, k2 = 8, max_m = 4096;
        const size_t gu_e_bytes = static_cast<size_t>(K / 16) * (inter / 16) * (4 * k2) * 4;  // 524,288 B
        const size_t dn_e_bytes = gu_e_bytes;

        void *d_x, *d_gw, *d_lg, *d_ids, *d_wts, *d_xd, *d_y;
        void *d_gtr, *d_utr, *d_dtr, *d_gsuh, *d_gsvh, *d_usuh, *d_usvh, *d_dsuh, *d_dsvh;
        Q4_CHECK(q4_cuda_malloc(&d_x, static_cast<size_t>(max_m) * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gw, static_cast<size_t>(E) * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_lg, static_cast<size_t>(max_m) * E * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ids, static_cast<size_t>(max_m) * topk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wts, static_cast<size_t>(max_m) * topk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_xd, static_cast<size_t>(max_m) * topk * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(max_m) * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gtr, static_cast<size_t>(E) * gu_e_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_utr, static_cast<size_t>(E) * gu_e_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_dtr, static_cast<size_t>(E) * dn_e_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_gsuh, static_cast<size_t>(E) * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_gsvh, static_cast<size_t>(E) * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usuh, static_cast<size_t>(E) * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_usvh, static_cast<size_t>(E) * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsuh, static_cast<size_t>(E) * inter * 2));
        Q4_CHECK(q4_cuda_malloc(&d_dsvh, static_cast<size_t>(E) * K * 2));

        Q4_CHECK(q4_cuda_memset_async(d_x, 0x3c, static_cast<size_t>(max_m) * K * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_gw, 0x38, static_cast<size_t>(E) * K * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_gtr, 0x55, static_cast<size_t>(E) * gu_e_bytes, stream));
        Q4_CHECK(q4_cuda_memset_async(d_utr, 0x55, static_cast<size_t>(E) * gu_e_bytes, stream));
        Q4_CHECK(q4_cuda_memset_async(d_dtr, 0x55, static_cast<size_t>(E) * dn_e_bytes, stream));
        Q4_CHECK(q4_cuda_memset_async(d_gsuh, 0x3c, static_cast<size_t>(E) * K * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_gsvh, 0x3c, static_cast<size_t>(E) * inter * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_usuh, 0x3c, static_cast<size_t>(E) * K * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_usvh, 0x3c, static_cast<size_t>(E) * inter * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_dsuh, 0x3c, static_cast<size_t>(E) * inter * 2, stream));
        Q4_CHECK(q4_cuda_memset_async(d_dsvh, 0x3c, static_cast<size_t>(E) * K * 2, stream));

        // Realistic uniform top-8 routing across all 256 experts
        std::vector<int32_t> h_ids(static_cast<size_t>(max_m) * topk);
        std::vector<float> h_wts(static_cast<size_t>(max_m) * topk, 0.125f);
        for (int r = 0; r < max_m; ++r)
            for (int tk = 0; tk < topk; ++tk)
                h_ids[static_cast<size_t>(r) * topk + tk] = (r * 7 + tk * 31) % E;
        Q4_CHECK(q4_cuda_memcpy_h2d(d_ids, h_ids.data(), static_cast<size_t>(max_m) * topk * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_wts, h_wts.data(), static_cast<size_t>(max_m) * topk * 4));

        for (int m : {512, 2048, 4096}) {
            Q4MoeRouteDesc rd{};
            rd.x = d_x; rd.gate_w = d_gw; rd.logits = d_lg; rd.expert_ids = d_ids; rd.expert_wts = d_wts;
            rd.m = m; rd.k = K; rd.num_experts = E; rd.topk = topk; rd.norm_topk = 1;
            rd.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double us_rt = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_route_topk(&rd, stream));
            }, 2, 7);
            double tf_rt = (2.0 * m * E * K / 1e12) / (us_rt / 1e6);
            std::printf("  Prefill Router       M=%4d         : %7.2f us | %5.1f TFLOPS (40L = %6.2f ms)\n",
                        m, us_rt, tf_rt, us_rt * 40.0 / 1000.0);

            // Restore uniform routing before MoE bench
            Q4_CHECK(q4_cuda_memcpy_h2d(d_ids, h_ids.data(), static_cast<size_t>(m) * topk * 4));

            Q4MoeExl3DecodeDesc md{};
            md.x = d_x; md.xd = d_xd; md.expert_ids = d_ids; md.expert_wts = d_wts;
            md.gate_trellis = d_gtr; md.gate_suh = d_gsuh; md.gate_svh = d_gsvh;
            md.up_trellis = d_utr; md.up_suh = d_usuh; md.up_svh = d_usvh;
            md.down_trellis = d_dtr; md.down_suh = d_dsuh; md.down_svh = d_dsvh;
            md.y = d_y; md.scratch = nullptr; md.counters = nullptr;
            md.m = m; md.k = K; md.inter = inter; md.num_experts = E; md.topk = topk;
            md.k2 = k2; md.sk = 0; md.y_dtype = Q4_DTYPE_BF16;
            md.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

            double us_gu = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&md, stream));
            }, 2, 7);
            double us_dn = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_exl3_down(&md, stream));
            }, 2, 7);
            double us_tot = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_moe_exl3_gate_up_swiglu(&md, stream));
                Q4_CHECK(q4_moe_exl3_down(&md, stream));
            }, 2, 7);

            const double bytes_tot = static_cast<double>(E) * 3.0 * gu_e_bytes;  // 402.65 MB
            const double flops_tot = 2.0 * static_cast<double>(m) * topk * 3.0 * K * inter;
            const double tf_tot = (flops_tot / 1e12) / (us_tot / 1e6);
            const double gbs_tot = (bytes_tot / 1e9) / (us_tot / 1e6);
            std::printf("  Prefill MoE GU+Dn    M=%4d         : %7.2f ms (GU=%.2f Dn=%.2f) | %5.1f TF (%4.1f%%) | %5.1f GB/s | 40L = %6.1f ms\n",
                        m, us_tot / 1000.0, us_gu / 1000.0, us_dn / 1000.0,
                        tf_tot, 100.0 * tf_tot / GB10_MXFP8_ROOF_TFLOP, gbs_tot, us_tot * 40.0 / 1000.0);
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_gw)); Q4_CHECK(q4_cuda_free(d_lg));
        Q4_CHECK(q4_cuda_free(d_ids)); Q4_CHECK(q4_cuda_free(d_wts)); Q4_CHECK(q4_cuda_free(d_xd));
        Q4_CHECK(q4_cuda_free(d_y));
        Q4_CHECK(q4_cuda_free(d_gtr)); Q4_CHECK(q4_cuda_free(d_utr)); Q4_CHECK(q4_cuda_free(d_dtr));
        Q4_CHECK(q4_cuda_free(d_gsuh)); Q4_CHECK(q4_cuda_free(d_gsvh)); Q4_CHECK(q4_cuda_free(d_usuh));
        Q4_CHECK(q4_cuda_free(d_usvh)); Q4_CHECK(q4_cuda_free(d_dsuh)); Q4_CHECK(q4_cuda_free(d_dsvh));
    }

    // ---- 3. Native sm_121a MXFP8 Prefill GEMM + HC Decode ----
    {
        std::printf("\n[3] Native sm_121a MXFP8 Prefill GEMM (mxf8f6f4) + HC MXFP8 Decode\n");
        const int max_m = 4096, max_k = 4096, max_n = 8192;
        void *d_a, *d_asc, *d_w, *d_wsc, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_a, static_cast<size_t>(max_m) * max_k));
        Q4_CHECK(q4_cuda_malloc(&d_asc, static_cast<size_t>(max_m) * (max_k / 32)));
        Q4_CHECK(q4_cuda_malloc(&d_w, static_cast<size_t>(max_n / 64) * (max_k / 64) * 4096));
        Q4_CHECK(q4_cuda_malloc(&d_wsc, static_cast<size_t>(max_n / 64) * (max_k / 64) * 128));
        Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(max_m) * max_n * 2));

        struct GemmSh { const char* name; int m; int n; int k; };
        const GemmSh gsh[] = {
            {"MXFP8 2048x8192x2048", 2048, 8192, 2048},
            {"MXFP8 4096x8192x2048", 4096, 8192, 2048},
            {"MXFP8 4096x2048x4096", 4096, 2048, 4096},
        };
        for (const auto& s : gsh) {
            Q4Mxfp8GemmDesc d{};
            d.a_fp8 = d_a; d.a_sc = d_asc; d.w_fp8 = d_w; d.w_sc = d_wsc; d.y = d_y;
            d.m = s.m; d.n = s.n; d.k = s.k; d.y_dtype = Q4_DTYPE_BF16; d.alpha = 1.0f;
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_mxfp8_gemm_prefill(&d, stream));
            }, 3, 11);
            double tflops = (2.0 * s.m * s.n * s.k / 1e12) / (us / 1e6);
            std::printf("  %-24s            : %7.2f us | %6.1f TFLOPS | %5.1f%% MXFP8 roof\n",
                        s.name, us, tflops, 100.0 * tflops / GB10_MXFP8_ROOF_TFLOP);
        }
        Q4_CHECK(q4_cuda_free(d_a)); Q4_CHECK(q4_cuda_free(d_asc));
        Q4_CHECK(q4_cuda_free(d_w)); Q4_CHECK(q4_cuda_free(d_wsc)); Q4_CHECK(q4_cuda_free(d_y));

        // HC MXFP8 Decode (8192->272->2048, M=1..256 + Prefill M=2048, 8192) + Qwen4 GatedResidual (bit 16)
        const int max_hm = 8192, k = 8192, low = 256, n_down = 272, n_up = 2048;
        void *d_h, *d_nw, *d_wdf, *d_wds, *d_wuf, *d_wus, *d_wgf, *d_wgs, *d_act, *d_inj, *d_xo, *d_sp, *d_cnt;
        Q4_CHECK(q4_cuda_malloc(&d_h, static_cast<size_t>(max_hm) * k * 2));
        Q4_CHECK(q4_cuda_malloc(&d_nw, k * 4));
        Q4_CHECK(q4_cuda_malloc(&d_wdf, 5 * (k / 64) * 4096));
        Q4_CHECK(q4_cuda_malloc(&d_wds, 5 * (k / 64) * 128));
        Q4_CHECK(q4_cuda_malloc(&d_wuf, (n_up / 64) * (low / 64) * 4096));
        Q4_CHECK(q4_cuda_malloc(&d_wus, (n_up / 64) * (low / 64) * 128));
        Q4_CHECK(q4_cuda_malloc(&d_wgf, (k / 64) * (low / 64) * 4096));
        Q4_CHECK(q4_cuda_malloc(&d_wgs, (k / 64) * (low / 64) * 128));
        Q4_CHECK(q4_cuda_malloc(&d_act, static_cast<size_t>(max_hm) * low * 2));
        Q4_CHECK(q4_cuda_malloc(&d_inj, static_cast<size_t>(max_hm) * 16 * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xo, static_cast<size_t>(max_hm) * n_up * 2));
        Q4_CHECK(q4_cuda_malloc(&d_sp, 8 * 256 * n_down * 4));
        Q4_CHECK(q4_cuda_malloc(&d_cnt, 256 * 4));
        Q4_CHECK(q4_cuda_memset_async(d_cnt, 0, 256 * 4, stream));

        const double hc_bytes = (static_cast<double>(n_down) * k + static_cast<double>(n_up) * low) * (1.0 + 1.0 / 32.0);
        for (int m : {1, 8, 16, 32, 64, 128, 256, 2048, 8192}) {
            Q4HcMxfp8Desc d{};
            d.h_in = d_h; d.hc_norm_w = d_nw;
            d.w_down_fp8 = d_wdf; d.w_down_sc = d_wds;
            d.w_up_fp8 = d_wuf; d.w_up_sc = d_wus;
            d.act = d_act; d.inj = d_inj; d.x_out = d_xo;
            d.split_part = (m <= 256) ? d_sp : nullptr;
            d.counters = (m <= 256) ? d_cnt : nullptr;
            d.m = m; d.k = k; d.low = low; d.n_down = n_down; d.n_up = n_up;
            d.norm_dtype = Q4_DTYPE_F32; d.eps = 1e-6f;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

            if (m == 1) {
                const double dn_bytes = static_cast<double>(n_down) * k * (1.0 + 1.0 / 32.0);
                double us_dn = bench_cold_graph_us(flusher, stream, [&]() {
                    Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                });
                double gbs_dn = (dn_bytes / 1e9) / (us_dn / 1e6);
                std::printf("  HC MXFP8 Down-only   M=%4d         : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                            m, us_dn, gbs_dn, 100.0 * gbs_dn / GB10_DRAM_ROOF_GBS);
            }
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
            }, (m >= 8192) ? 2 : 3, (m >= 8192) ? 7 : 11);
            if (m == 8)  sum_hc_m8_us  = us;
            if (m == 16) sum_hc_m16_us = us;
            if (m <= 256) {
                double gbs = (hc_bytes / 1e9) / (us / 1e6);
                std::printf("  HC MXFP8 Down+Up PDL M=%4d         : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                            m, us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);
            } else {
                double us_d = bench_cold_graph_us(flusher, stream, [&]() {
                    Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                }, 2, 7);
                double us_u = bench_cold_graph_us(flusher, stream, [&]() {
                    Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
                }, 2, 7);
                double flops = 2.0 * m * (static_cast<double>(n_down) * k + static_cast<double>(n_up) * low);
                double tf = (flops / 1e12) / (us / 1e6);
                std::printf("  HC MXFP8 Prefill     M=%4d         : %7.2f us (Dn=%.1f Up=%.1f) | %6.1f TF | 80L = %.2f ms\n",
                            m, us, us_d, us_u, tf, us * 80.0 / 1000.0);
            }
        }
        // Qwen4 GatedResidual (bit 16): Down (8192->256) + Up (256->8192, sigmoid gate + weighted sum -> 2048)
        const double hcg_bytes = (static_cast<double>(low) * k + static_cast<double>(k) * low) * (1.0 + 1.0 / 32.0);
        for (int m : {1, 8, 16, 128, 256, 2048, 8192}) {
            Q4HcMxfp8Desc dg{};
            dg.h_in = d_h; dg.hc_norm_w = d_nw;
            dg.w_down_fp8 = d_wdf; dg.w_down_sc = d_wds;
            dg.w_up_fp8 = d_wgf; dg.w_up_sc = d_wgs;
            dg.act = d_act; dg.inj = nullptr; dg.x_out = d_xo; dg.h_out = nullptr;
            dg.split_part = (m <= 256) ? d_sp : nullptr;
            dg.counters = (m <= 256) ? d_cnt : nullptr;
            dg.m = m; dg.k = k; dg.low = low; dg.n_down = low; dg.n_up = k;
            dg.norm_dtype = Q4_DTYPE_F32; dg.eps = 1e-6f;
            dg.flags = Q4_FLAG_HC_GATED_RESIDUAL | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_hc_mxfp8_down_act(&dg, stream));
                Q4_CHECK(q4_hc_mxfp8_up_mix(&dg, stream));
            }, (m >= 8192) ? 2 : 3, (m >= 8192) ? 7 : 11);
            if (m <= 256) {
                double gbs = (hcg_bytes / 1e9) / (us / 1e6);
                std::printf("  HC GatedRes (bit16)  M=%4d         : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof\n",
                            m, us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);
            } else {
                double us_d = bench_cold_graph_us(flusher, stream, [&]() {
                    Q4_CHECK(q4_hc_mxfp8_down_act(&dg, stream));
                }, 2, 7);
                double us_u = bench_cold_graph_us(flusher, stream, [&]() {
                    Q4_CHECK(q4_hc_mxfp8_up_mix(&dg, stream));
                }, 2, 7);
                double flops = 2.0 * m * (static_cast<double>(low) * k + static_cast<double>(k) * low);
                double tf = (flops / 1e12) / (us / 1e6);
                std::printf("  HC GatedRes Prefill  M=%4d         : %7.2f us (Dn=%.1f Up=%.1f) | %6.1f TF | 80L = %.2f ms\n",
                            m, us, us_d, us_u, tf, us * 80.0 / 1000.0);
            }
        }
        // Cold 80-call in-graph HC Down+Up PDL chain (Standard + Qwen4 GatedResidual)
        {
            const int HC_SLOTS = 32, HC_CALLS = 80;
            const size_t wdf_sz = 5ull * (k / 64) * 4096;
            const size_t wds_sz = 5ull * (k / 64) * 128;
            const size_t wuf_sz = static_cast<size_t>(k / 64) * (low / 64) * 4096;
            const size_t wus_sz = static_cast<size_t>(k / 64) * (low / 64) * 128;
            void *p_wdf, *p_wds, *p_wuf, *p_wus;
            Q4_CHECK(q4_cuda_malloc(&p_wdf, HC_SLOTS * wdf_sz));
            Q4_CHECK(q4_cuda_malloc(&p_wds, HC_SLOTS * wds_sz));
            Q4_CHECK(q4_cuda_malloc(&p_wuf, HC_SLOTS * wuf_sz));
            Q4_CHECK(q4_cuda_malloc(&p_wus, HC_SLOTS * wus_sz));
            Q4HcMxfp8Desc d{};
            d.h_in = d_h; d.hc_norm_w = d_nw;
            d.act = d_act; d.inj = d_inj; d.x_out = d_xo;
            d.split_part = d_sp; d.counters = d_cnt;
            d.m = 1; d.k = k; d.low = low; d.n_down = n_down; d.n_up = n_up;
            d.norm_dtype = Q4_DTYPE_F32; d.eps = 1e-6f;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double tot_us = bench_cold_graph_us(flusher, stream, [&]() {
                for (int c = 0; c < HC_CALLS; ++c) {
                    const int s = c % HC_SLOTS;
                    d.w_down_fp8 = static_cast<uint8_t*>(p_wdf) + s * wdf_sz;
                    d.w_down_sc  = static_cast<uint8_t*>(p_wds) + s * wds_sz;
                    d.w_up_fp8   = static_cast<uint8_t*>(p_wuf) + s * wuf_sz;
                    d.w_up_sc    = static_cast<uint8_t*>(p_wus) + s * wus_sz;
                    Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                    Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
                }
            }, 2, 9);
            const double us_per = tot_us / HC_CALLS;
            const double gbs = (hc_bytes / 1e9) / (us_per / 1e6);
            std::printf("  HC MXFP8 80-call M=1 (in-graph)     : %7.2f us/call (%6.3f ms/step) | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        us_per, tot_us / 1000.0, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);

            d.n_down = low; d.n_up = k; d.inj = nullptr;
            d.flags = Q4_FLAG_HC_GATED_RESIDUAL | Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double tot_g_us = bench_cold_graph_us(flusher, stream, [&]() {
                for (int c = 0; c < HC_CALLS; ++c) {
                    const int s = c % HC_SLOTS;
                    d.w_down_fp8 = static_cast<uint8_t*>(p_wdf) + s * wdf_sz;
                    d.w_down_sc  = static_cast<uint8_t*>(p_wds) + s * wds_sz;
                    d.w_up_fp8   = static_cast<uint8_t*>(p_wuf) + s * wuf_sz;
                    d.w_up_sc    = static_cast<uint8_t*>(p_wus) + s * wus_sz;
                    Q4_CHECK(q4_hc_mxfp8_down_act(&d, stream));
                    Q4_CHECK(q4_hc_mxfp8_up_mix(&d, stream));
                }
            }, 2, 9);
            const double us_g_per = tot_g_us / HC_CALLS;
            const double gbs_g = (hcg_bytes / 1e9) / (us_g_per / 1e6);
            std::printf("  HC GatedRes 80c M=1  (in-graph)     : %7.2f us/call (%6.3f ms/step) | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        us_g_per, tot_g_us / 1000.0, gbs_g, 100.0 * gbs_g / GB10_DRAM_ROOF_GBS);

            Q4_CHECK(q4_cuda_free(p_wdf)); Q4_CHECK(q4_cuda_free(p_wds));
            Q4_CHECK(q4_cuda_free(p_wuf)); Q4_CHECK(q4_cuda_free(p_wus));
        }
        Q4_CHECK(q4_cuda_free(d_h)); Q4_CHECK(q4_cuda_free(d_nw));
        Q4_CHECK(q4_cuda_free(d_wdf)); Q4_CHECK(q4_cuda_free(d_wds));
        Q4_CHECK(q4_cuda_free(d_wuf)); Q4_CHECK(q4_cuda_free(d_wus));
        Q4_CHECK(q4_cuda_free(d_wgf)); Q4_CHECK(q4_cuda_free(d_wgs));
        Q4_CHECK(q4_cuda_free(d_act)); Q4_CHECK(q4_cuda_free(d_inj));
        Q4_CHECK(q4_cuda_free(d_xo)); Q4_CHECK(q4_cuda_free(d_sp)); Q4_CHECK(q4_cuda_free(d_cnt));
    }

    // ---- 4. GDN Decode ReplaySSM & GDN WY Prefill ----
    {
        std::printf("\n[4] GDN Decode/Verify ReplaySSM (32x128x128 F32 state) + GDN WY Prefill\n");
        const int Tmax = 8192, NV = 32, DV = 128, DK = 128, CH = 8192;
        Q4WorkspaceReq wreq{};
        Q4_CHECK(q4_workspace_query(16, Tmax, &wreq));
        void *d_qkv, *d_z, *d_a, *d_b, *d_cw, *d_al, *d_dt, *d_nw, *d_cst, *d_ssm, *d_y, *d_ws;
        Q4_CHECK(q4_cuda_malloc(&d_qkv, static_cast<size_t>(Tmax) * CH * 2));
        Q4_CHECK(q4_cuda_malloc(&d_z, static_cast<size_t>(Tmax) * NV * DV * 2));
        Q4_CHECK(q4_cuda_malloc(&d_a, static_cast<size_t>(Tmax) * NV * 2));
        Q4_CHECK(q4_cuda_malloc(&d_b, static_cast<size_t>(Tmax) * NV * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cw, CH * 4 * 2));
        Q4_CHECK(q4_cuda_malloc(&d_al, NV * 4));
        Q4_CHECK(q4_cuda_malloc(&d_dt, NV * 4));
        Q4_CHECK(q4_cuda_malloc(&d_nw, DV * 2));
        Q4_CHECK(q4_cuda_malloc(&d_cst, 3 * CH * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ssm, NV * DV * DK * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(Tmax) * NV * DV * 2));
        Q4_CHECK(q4_cuda_malloc(&d_ws, wreq.gdn_wy_bytes));

        const double ssm_rw_bytes = 2.0 * NV * DV * DK * 4.0;  // 4.194 MB (read + write once!)
        for (int m : {1, 4, 8, 16}) {
            Q4GdnDecodeDesc d{};
            d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
            d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
            d.conv_state = d_cst; d.ssm_state = d_ssm; d.y = d_y;
            d.m = m; d.commit_len = m; d.ab_dtype = Q4_DTYPE_F16; d.eps = 1e-6f;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_gdn_decode_step(&d, stream));
            });
            if (m == 8)  sum_gdn_m8_us  = us;
            if (m == 16) sum_gdn_m16_us = us;
            double gbs = (ssm_rw_bytes / 1e9) / (us / 1e6);
            std::printf("  GDN Decode/Verify    M=%2d           : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof (%.2f us/tok)\n",
                        m, us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS, us / m);
        }
        // Cold 30-layer in-graph GDN M=1 chain (30 distinct SSM states = 62.9 MiB read + 62.9 MiB write!)
        {
            const int GDN_LAYERS = 30;
            const size_t ssm_sz = static_cast<size_t>(NV) * DV * DK * 4;
            void* p_ssm;
            Q4_CHECK(q4_cuda_malloc(&p_ssm, GDN_LAYERS * ssm_sz));
            Q4GdnDecodeDesc d{};
            d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
            d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
            d.conv_state = d_cst; d.y = d_y;
            d.m = 1; d.commit_len = 1; d.ab_dtype = Q4_DTYPE_F16; d.eps = 1e-6f;
            d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;
            double tot_us = bench_cold_graph_us(flusher, stream, [&]() {
                for (int l = 0; l < GDN_LAYERS; ++l) {
                    d.ssm_state = static_cast<uint8_t*>(p_ssm) + static_cast<size_t>(l) * ssm_sz;
                    Q4_CHECK(q4_gdn_decode_step(&d, stream));
                }
            }, 2, 9);
            const double us_per = tot_us / GDN_LAYERS;
            const double gbs = (ssm_rw_bytes / 1e9) / (us_per / 1e6);
            std::printf("  GDN 30-layer M=1 F32 (in-graph)     : %7.2f us/call (%6.3f ms/step, x32=%.2f ms) | %6.1f GB/s | %5.1f%% DRAM roof\n",
                        us_per, tot_us / 1000.0, 32.0 * tot_us / 1000.0, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS);

            // Phase 10: Compact 16-bit SSM (FP16 bit18 & BF16 bit19) 30-layer M=1 in-graph chain (half DRAM traffic!)
            const double ssm16_rw_bytes = 2.0 * NV * DV * DK * 2.0;  // 2.097 MB/layer
            for (int fmt = 0; fmt < 2; ++fmt) {
                const uint32_t sf = (fmt == 0) ? Q4_FLAG_GDN_SSM_FP16 : Q4_FLAG_GDN_SSM_BF16;
                const char* fl    = (fmt == 0) ? "FP16" : "BF16";
                const size_t ssm16_sz = static_cast<size_t>(NV) * DV * DK * 2;
                d.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST | sf;
                double tot16_us = bench_cold_graph_us(flusher, stream, [&]() {
                    for (int l = 0; l < GDN_LAYERS; ++l) {
                        d.ssm_state = static_cast<uint8_t*>(p_ssm) + static_cast<size_t>(l) * ssm16_sz;
                        Q4_CHECK(q4_gdn_decode_step(&d, stream));
                    }
                }, 2, 9);
                const double us16_per = tot16_us / GDN_LAYERS;
                const double gbs16 = (ssm16_rw_bytes / 1e9) / (us16_per / 1e6);
                std::printf("  GDN 30-layer M=1 %s (in-graph)    : %7.2f us/call (%6.3f ms/step, x32=%.2f ms) | %6.1f GB/s | %5.1f%% DRAM roof\n",
                            fl, us16_per, tot16_us / 1000.0, 32.0 * tot16_us / 1000.0, gbs16, 100.0 * gbs16 / GB10_DRAM_ROOF_GBS);
            }
            Q4_CHECK(q4_cuda_free(p_ssm));
        }

        // GDN WY Prefill T=2048 and T=8192 (F32 & FP16 SSM)
        for (int T : {2048, 8192}) {
            for (int fmt = 0; fmt < 2; ++fmt) {
                Q4GdnWyPrefillDesc d{};
                d.qkv = d_qkv; d.z = d_z; d.a_proj = d_a; d.b_proj = d_b;
                d.conv_w = d_cw; d.a_log = d_al; d.dt_bias = d_dt; d.norm_w = d_nw;
                d.conv_state = d_cst; d.ssm_state = d_ssm; d.y = d_y; d.workspace = d_ws;
                d.t = T; d.ab_dtype = Q4_DTYPE_F16; d.eps = 1e-6f;
                d.flags = Q4_FLAG_PDL | ((fmt == 1) ? Q4_FLAG_GDN_SSM_FP16 : 0u);
                double us = bench_cold_graph_us(flusher, stream, [&]() {
                    Q4_CHECK(q4_gdn_wy_prefill(&d, stream));
                }, 2, 9);
                std::printf("  GDN WY Prefill %-4s  T=%4d         : %7.2f us | %.2f us/tok (30L = %6.1f ms)\n",
                            fmt == 0 ? "F32" : "FP16", T, us, us / static_cast<double>(T), us * 30.0 / 1000.0);
            }
        }

        Q4_CHECK(q4_cuda_free(d_qkv)); Q4_CHECK(q4_cuda_free(d_z)); Q4_CHECK(q4_cuda_free(d_a));
        Q4_CHECK(q4_cuda_free(d_b)); Q4_CHECK(q4_cuda_free(d_cw)); Q4_CHECK(q4_cuda_free(d_al));
        Q4_CHECK(q4_cuda_free(d_dt)); Q4_CHECK(q4_cuda_free(d_nw)); Q4_CHECK(q4_cuda_free(d_cst));
        Q4_CHECK(q4_cuda_free(d_ssm)); Q4_CHECK(q4_cuda_free(d_y)); Q4_CHECK(q4_cuda_free(d_ws));
    }

    // ---- 5. Certified 4-bit LM-Head Screen + Exact EXL3-8b Rescore (V=248320, K=2048) ----
    {
        std::printf("\n[5] Certified 4-bit LM-Head Screen + Exact EXL3-8b Rescore (V=248320, K=2048)\n");
        const int V = Q4_VOCAB, K = Q4_HIDDEN, n_blk = V / 64, max_hm = 256;
        const size_t q4w_bytes = static_cast<size_t>(n_blk) * (K / 64) * 64 * 8 * 4;   // 254.28 MB
        const size_t q4s_bytes = static_cast<size_t>(n_blk) * (K / 64) * 64 * 2;       // 15.89 MB
        const size_t exl3_bytes = static_cast<size_t>(K / 16) * (V / 16) * 64 * 4;     // 508.56 MB

        void *d_x, *d_xh, *d_q4w, *d_q4sc, *d_q4zr, *d_berr, *d_tr, *d_suh, *d_svh;
        void *d_bmax, *d_bub, *d_rlb, *d_ublk, *d_umsk, *d_ucnt, *d_tok, *d_sc;
        Q4_CHECK(q4_cuda_malloc(&d_x, max_hm * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_xh, max_hm * K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_q4w, q4w_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_q4sc, q4s_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_q4zr, q4s_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_berr, n_blk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_tr, exl3_bytes));
        Q4_CHECK(q4_cuda_malloc(&d_suh, K * 2));
        Q4_CHECK(q4_cuda_malloc(&d_svh, V * 2));
        Q4_CHECK(q4_cuda_malloc(&d_bmax, static_cast<size_t>(max_hm) * n_blk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_bub, static_cast<size_t>(max_hm) * n_blk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_rlb, max_hm * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ublk, n_blk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_umsk, n_blk * 4));
        Q4_CHECK(q4_cuda_malloc(&d_ucnt, 4));
        Q4_CHECK(q4_cuda_malloc(&d_tok, max_hm * 4));
        Q4_CHECK(q4_cuda_malloc(&d_sc, max_hm * 4));

        // Realistic peaked logit distribution (small nonzero block_err + 16 distinct hot blocks
        // across the vocab so exactly 16 unique blocks survive the certified bound, matching Qwen4)
        std::vector<float> h_berr(n_blk, 0.05f);
        std::vector<__nv_bfloat16> h_x_ones(max_hm * K, __float2bfloat16(0.5f));
        Q4_CHECK(q4_cuda_memset_async(d_q4w, 0x55, q4w_bytes, stream));
        Q4_CHECK(q4_cuda_memset_async(d_q4sc, 0x30, q4s_bytes, stream));
        Q4_CHECK(q4_cuda_memset_async(d_q4zr, 0x00, q4s_bytes, stream));
        Q4_CHECK(q4_cuda_stream_sync(stream));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_berr, h_berr.data(), n_blk * 4));
        Q4_CHECK(q4_cuda_memcpy_h2d(d_x, h_x_ones.data(), h_x_ones.size() * 2));
        // Boost 16 blocks' scales so top-1 clearly separates from background (no 3880-way tie!)
        std::vector<half> h_hot_sc((K / 64) * 64, __float2half(0.25f));
        for (int hb = 0; hb < 16; ++hb) {
            const size_t blk_idx = static_cast<size_t>(hb) * 211;
            const size_t byte_off = blk_idx * (K / 64) * 64 * 2;
            Q4_CHECK(q4_cuda_memcpy_h2d(static_cast<uint8_t*>(d_q4sc) + byte_off,
                                        h_hot_sc.data(), h_hot_sc.size() * 2));
        }

        const double shadow_bytes = static_cast<double>(q4w_bytes + 2 * q4s_bytes);  // 286.06 MB
        for (int m : {1, 8, 16, 32, 64, 122, 128, 256}) {
            Q4HeadScreenDesc hd{};
            hd.x = d_x; hd.xh = d_xh;
            hd.q4_w = d_q4w; hd.q4_sc = d_q4sc; hd.q4_zr = d_q4zr; hd.block_err = d_berr;
            hd.exl3_trellis = d_tr; hd.exl3_suh = d_suh; hd.exl3_svh = d_svh;
            hd.bmax = d_bmax; hd.bub = d_bub; hd.row_lb = d_rlb;
            hd.uni_blocks = d_ublk; hd.uni_masks = d_umsk; hd.uni_count = d_ucnt;
            hd.out_tokens = d_tok; hd.out_scores = d_sc;
            hd.m = m; hd.v = V; hd.k = K; hd.min_hot = 16; hd.max_hot = 64;
            hd.flags = Q4_FLAG_PDL | Q4_FLAG_EVICT_FIRST;

            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_head_screen_and_rescore(&hd, stream));
            }, 2, 11);
            if (m == 8)  sum_head_m8_us  = us;
            if (m == 16) sum_head_m16_us = us;
            uint32_t ucnt_h = 0;
            Q4_CHECK(q4_cuda_memcpy_d2h(&ucnt_h, d_ucnt, 4));
            double gbs = (shadow_bytes / 1e9) / (us / 1e6);
            std::printf("  LM-Head 4b Screen+EXL3 M=%3d        : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof (uni=%u, %.2f ms vs 2.16ms EXL3-8b floor)\n",
                        m, us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS, ucnt_h, us / 1000.0);
        }

        Q4_CHECK(q4_cuda_free(d_x)); Q4_CHECK(q4_cuda_free(d_xh));
        Q4_CHECK(q4_cuda_free(d_q4w)); Q4_CHECK(q4_cuda_free(d_q4sc)); Q4_CHECK(q4_cuda_free(d_q4zr));
        Q4_CHECK(q4_cuda_free(d_berr)); Q4_CHECK(q4_cuda_free(d_tr)); Q4_CHECK(q4_cuda_free(d_suh));
        Q4_CHECK(q4_cuda_free(d_svh)); Q4_CHECK(q4_cuda_free(d_bmax)); Q4_CHECK(q4_cuda_free(d_bub));
        Q4_CHECK(q4_cuda_free(d_rlb)); Q4_CHECK(q4_cuda_free(d_ublk)); Q4_CHECK(q4_cuda_free(d_umsk));
        Q4_CHECK(q4_cuda_free(d_ucnt)); Q4_CHECK(q4_cuda_free(d_tok)); Q4_CHECK(q4_cuda_free(d_sc));
    }

    // ---- 6. Sparse QSA Attention (Decode Paged GQA + Prefill union4) ----
    {
        std::printf("\n[6] Sparse QSA Attention (Paged GQA Decode + Prefill union4)\n");
        const int NQ = 16, NKV = 2, HD = 256, S = 8192, PS = 64, NP = S / PS;
        void *d_q, *d_kc, *d_vc, *d_pt, *d_y;
        Q4_CHECK(q4_cuda_malloc(&d_q, static_cast<size_t>(S) * NQ * HD * 2));
        Q4_CHECK(q4_cuda_malloc(&d_kc, static_cast<size_t>(S) * NKV * HD * 2));
        Q4_CHECK(q4_cuda_malloc(&d_vc, static_cast<size_t>(S) * NKV * HD * 2));
        Q4_CHECK(q4_cuda_malloc(&d_pt, NP * 4));
        Q4_CHECK(q4_cuda_malloc(&d_y, static_cast<size_t>(S) * NQ * HD * 2));
        std::vector<int32_t> h_pt(NP);
        for (int i = 0; i < NP; ++i) h_pt[i] = i;
        Q4_CHECK(q4_cuda_memcpy_h2d(d_pt, h_pt.data(), NP * 4));

        struct AttnCase { int sl; int m; };
        const AttnCase acases[] = {{2048, 1}, {8192, 1}, {2048, 8}, {2048, 16}, {2048, 32}};
        for (const auto& ac : acases) {
            Q4AttnDecodeDesc d{};
            d.q = d_q; d.k_cache = d_kc; d.v_cache = d_vc; d.page_table = d_pt; d.y = d_y;
            d.m = ac.m; d.seq_len = ac.sl; d.page_size = PS; d.nq = NQ; d.nkv = NKV; d.hd = HD;
            d.scale = 0.0625f; d.flags = Q4_FLAG_CAUSAL | Q4_FLAG_PDL;
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_attn_decode_gqa(&d, stream));
            });
            if (ac.sl == 2048 && ac.m == 8)  sum_gqa_m8_us  = us;
            if (ac.sl == 2048 && ac.m == 16) sum_gqa_m16_us = us;
            double kv_bytes = 2.0 * ac.sl * NKV * HD * 2.0;
            double gbs = (kv_bytes / 1e9) / (us / 1e6);
            std::printf("  Paged GQA Decode S=%4d M=%2d        : %7.2f us | %6.1f GB/s | %5.1f%% DRAM roof (%.2f us/tok)\n",
                        ac.sl, ac.m, us, gbs, 100.0 * gbs / GB10_DRAM_ROOF_GBS, us / ac.m);
        }

        // Prefill union4 T=2048 and T=8192 dense causal
        for (int T : {2048, 8192}) {
            Q4AttnUnion4Desc d{};
            d.q = d_q; d.k = d_kc; d.v = d_vc; d.y = d_y;
            d.t = T; d.s = T; d.q_offset = 0; d.nq = NQ; d.nkv = NKV; d.hd = HD;
            d.scale = 0.0625f; d.flags = Q4_FLAG_CAUSAL;
            double us = bench_cold_graph_us(flusher, stream, [&]() {
                Q4_CHECK(q4_attn_prefill_union4(&d, stream));
            }, 2, 7);
            // Causal attention FLOPs: 2 * (0.5 * T * S) * NQ * (2 * HD) = 2 * T * S * NQ * HD
            double tflops = (2.0 * static_cast<double>(T) * static_cast<double>(T) * NQ * HD / 1e12) / (us / 1e6);
            std::printf("  Prefill union4 T=%4d S=%4d causal : %7.2f us | %6.1f TFLOPS (BF16 MMA)\n",
                        T, T, us, tflops);
        }

        Q4_CHECK(q4_cuda_free(d_q)); Q4_CHECK(q4_cuda_free(d_kc));
        Q4_CHECK(q4_cuda_free(d_vc)); Q4_CHECK(q4_cuda_free(d_pt)); Q4_CHECK(q4_cuda_free(d_y));
    }

    // ---- 7. Full Spec-Verify Round Cold Component Summary (M=8 & M=16 vs Wave-8 13.72 ms) ----
    {
        auto print_verify_sum = [&](int m, double dense_ms, double router_us, double moe_us,
                                    double hc_us, double gdn_us, double gqa_us, double head_us) {
            const double rt_ms  = router_us * 40.0 / 1000.0;
            const double moe_ms = moe_us * 40.0 / 1000.0;
            const double hc_ms  = hc_us * 80.0 / 1000.0;
            const double gdn_ms = gdn_us * 30.0 / 1000.0;
            const double gqa_ms = gqa_us * 10.0 / 1000.0;
            const double hd_ms  = head_us / 1000.0;
            const double tot_ms = dense_ms + rt_ms + moe_ms + hc_ms + gdn_ms + gqa_ms + hd_ms;
            std::printf("  M=%2d Verify Round Cold Sum          : %6.2f ms (vs 13.72 ms Wave-8 1r: %.2fx)\n",
                        m, tot_ms, tot_ms / 13.72);
            std::printf("       Dense(250)=%.2f  MoE(40)=%.2f  Router(40)=%.2f  HC(80)=%.2f  GDN(30)=%.2f  GQA(10,S=2K)=%.2f  Head(1)=%.2f ms\n",
                        dense_ms, moe_ms, rt_ms, hc_ms, gdn_ms, gqa_ms, hd_ms);
        };
        std::printf("\n[7] Full Spec-Verify Round Cold Component Summary (S=2048, 250 Dense + 40 MoE + 80 HC + 30 GDN + 10 GQA + 1 Head)\n");
        print_verify_sum(8,  sum_dense_m8_ms,  sum_router_m8_us,  sum_moe_m8_us,  sum_hc_m8_us,  sum_gdn_m8_us,  sum_gqa_m8_us,  sum_head_m8_us);
        print_verify_sum(16, sum_dense_m16_ms, sum_router_m16_us, sum_moe_m16_us, sum_hc_m16_us, sum_gdn_m16_us, sum_gqa_m16_us, sum_head_m16_us);
    }

    flusher.destroy();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_parity = true;
    bool do_bench = true;
    if (argc > 1) {
        do_parity = false;
        do_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--parity") == 0) do_parity = true;
            if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        }
    }

    Q4DeviceInfo info{};
    Q4_CHECK(q4_cuda_set_device(0));
    Q4_CHECK(q4_cuda_device_info(0, &info));
    std::printf("q4_bench (ABI v%u) | Device #%d (sm_%d%d, %d SMs, L2 %.1f MiB, VRAM %.1f GiB, PDL=%d, MXFP8=%d)\n",
                q4_abi_version(), info.device_id, info.sm_major, info.sm_minor, info.sm_count,
                info.l2_cache_bytes / (1024.0 * 1024.0), info.total_mem_bytes / (1024.0 * 1024.0 * 1024.0),
                info.supports_pdl, info.supports_mxfp8);

    Q4Stream stream = nullptr;
    Q4_CHECK(q4_cuda_stream_create(&stream));

    bool all_ok = true;
    if (do_parity) {
        std::printf("\n================================================================================\n");
        std::printf("NUMERICAL PARITY SUITE (INDEPENDENT CPU/FP32 REFERENCES)\n");
        std::printf("================================================================================\n");
        all_ok &= test_parity_exl3_dense(stream);
        all_ok &= test_parity_mxfp8_gemm(stream);
        all_ok &= test_parity_moe(stream);
        all_ok &= test_parity_hc_mxfp8(stream);
        all_ok &= test_parity_gdn(stream);
        all_ok &= test_parity_head_screen(stream);
        all_ok &= test_parity_attn_and_glue(stream);
        all_ok &= test_parity_row0_invariance(stream);
        all_ok &= test_parity_odd_m_stress(stream);
        std::printf("\nPARITY OVERALL: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    }

    if (do_bench) {
        run_cold_microbenches(stream);
    }

    Q4_CHECK(q4_cuda_stream_destroy(stream));
    return all_ok ? 0 : 1;
}
