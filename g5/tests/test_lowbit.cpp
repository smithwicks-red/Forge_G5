// Low-bit formats against golden vectors made by llama.cpp's own ggml on x86
// (g5/tests/gen_golden.cpp): byteswap-on-load, row dequantization, and the
// GEMV/GEMM kernels (old and new) for M = 1..6 and an odd K tail for IQ4_NL.
//   ./test_lowbit golden.bin
#include "operators/cpu/arch/ppc64/kernels.h"
#include "forge/operators.h"
#include "forge/quant_traits.h"
#include "forge/tensor_byteswap.h"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace forge;
using namespace forge::cpu;

static DataType dt_of(int t) {
    switch (t) {
        case 10: return DataType::Q2_K;    case 11: return DataType::Q3_K;
        case 16: return DataType::IQ2_XXS; case 17: return DataType::IQ2_XS;
        case 18: return DataType::IQ3_XXS; case 19: return DataType::IQ1_S;
        case 20: return DataType::IQ4_NL;  case 21: return DataType::IQ3_S;
        case 22: return DataType::IQ2_S;   case 23: return DataType::IQ4_XS;
        case 29: return DataType::IQ1_M;
    }
    std::abort();
}
static int g_fail = 0;
// |x - y| relative to the row's sum of |w * a| (the scale float rounding acts on).
struct Err {
    double worst = 0;
    void add(double x, double y, double mag) {
        const double e = std::fabs(x - y) / (mag > 0 ? mag : 1);
        if (!(e <= worst)) worst = std::isfinite(e) ? e : 1e30;
    }
};
static void check(const char* n, int mode, const char* what, double e, double tol) {
    const bool ok = e <= tol;
    if (!ok) ++g_fail;
    printf("%-8s %-9s %-18s max err %.2e  %s\n", n, mode ? "random" : "quantized", what, e, ok ? "ok" : "FAIL");
}
using Gemv = void (*)(const float*, const uint8_t*, float*, int, int, int);
static Gemv old_kernel(DataType t) {
    switch (t) {
        case DataType::IQ2_S: return gemv_iq2_s_q8k_transB_vsx;
        case DataType::IQ2_XS: return gemv_iq2_xs_q8k_transB_vsx;
        case DataType::IQ3_S: return gemv_iq3_s_q8k_transB_vsx;
        case DataType::IQ4_NL: return gemv_iq4_nl_q8k_transB_vsx;
        case DataType::Q2_K: return [](const float* a, const uint8_t* w, float* o, int M, int K, int N) {
            gemm_kquant_ppc<dot_q2_K_block_ppc>(a, w, o, M, K, N, 84); };
        case DataType::Q3_K: return [](const float* a, const uint8_t* w, float* o, int M, int K, int N) {
            gemm_kquant_ppc<dot_q3_K_block_ppc>(a, w, o, M, K, N, 110); };
        default: return nullptr;
    }
}

int main(int argc, char** argv) {
    FILE* f = fopen(argc > 1 ? argv[1] : "golden.bin", "rb");
    if (!f) { printf("no golden file\n"); return 2; }
    char name[16];
    auto le = [&](void* p, size_t n) {
        if (fread(p, 4, n, f) != n) std::abort();
        uint32_t* u = (uint32_t*)p;
        for (size_t i = 0; i < n; ++i) u[i] = __builtin_bswap32(u[i]);
    };
    while (fread(name, 1, 16, f) == 16) {
        int32_t h[6];
        le(h, 6);
        const int mode = h[1], M = h[2], K = h[3], N = h[4], rb = h[5];
        const DataType dt = dt_of(h[0]);
        std::vector<uint8_t> q((size_t)rb * N + 64);
        uint8_t* w = q.data() + (16 - ((uintptr_t)q.data() & 15)) % 16 + 2;  // 2-byte aligned only
        if (fread(w, 1, (size_t)rb * N, f) != (size_t)rb * N) std::abort();
        std::vector<float> dq((size_t)N * K), a((size_t)M * K), dots((size_t)M * N);
        le(dq.data(), dq.size());
        le(a.data(), a.size());
        le(dots.data(), dots.size());
        if (!byteswap_tensor_data(dt, w, (size_t)rb * N)) { printf("%s: no byteswap\n", name); ++g_fail; }

        Err ed;
        std::vector<float> row(K);
        for (int n = 0; n < N; ++n) {
            get_dequant_row_fn(dt)(w, row.data(), K, n);
            for (int k = 0; k < K; ++k) {
                const double y = dq[(size_t)n * K + k];
                ed.add(row[k], y, std::fabs(y));
            }
        }
        check(name, mode, "dequant", ed.worst, 1e-6);

        // Reference: golden weights x Q8_K activations in double.
        std::vector<double> ref((size_t)M * N), mag((size_t)M * N);
        std::vector<block_q8_K> qa((K + 255) / 256);
        for (int m = 0; m < M; ++m) {
            quantize_row_q8_K(&a[(size_t)m * K], qa.data(), K);
            for (int i = 0; i < K / 256; ++i) {
                alignas(16) int8_t qs[256];
                const float d = lowbit::quantize_q8k_block(&a[(size_t)m * K + i * 256], 256, qs);
                if (d != qa[i].d || std::memcmp(qs, qa[i].qs, 256)) { printf("q8k differs m=%d i=%d\n", m, i); ++g_fail; }
            }
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k) {
                    const double v = (double)dq[(size_t)n * K + k] * qa[k / 256].d * qa[k / 256].qs[k % 256];
                    ref[(size_t)m * N + n] += v;
                    mag[(size_t)m * N + n] += std::fabs(v);
                }
        }
        std::vector<float> o((size_t)M * N);
        auto cmp = [&](const char* what, int mm, const float* r, double tol) {
            Err e;
            for (int i = 0; i < mm * N; ++i) e.add(o[i], r ? r[i] : ref[i], mag[i]);
            check(name, mode, what, e.worst, tol);
        };
        if (Gemv g = old_kernel(dt)) {
            g(a.data(), w, o.data(), 1, K, N); cmp("old M=1", 1, nullptr, 1e-6);
            g(a.data(), w, o.data(), M, K, N); cmp("old M=6", M, nullptr, 1e-6);
        }
        for (int m = 0; m < M; ++m)
            gemm_lowbit(dt, &a[(size_t)m * K], w, &o[(size_t)m * N], 1, K, N);
        cmp("new M=1", M, nullptr, 1e-6);
        if (dt != DataType::IQ4_NL) cmp("new vs ggml dot", M, dots.data(), 1e-6);  // ggml uses Q8_0 for NL
        for (int mm : {2, 4, 5, M}) {
            std::fill(o.begin(), o.end(), -1e9f);
            gemm_lowbit(dt, a.data(), w, o.data(), mm, K, N);
            char t[32]; snprintf(t, 32, "new M=%d", mm);
            cmp(t, mm, nullptr, 1e-6);
        }
        if (dt == DataType::IQ4_NL) {  // K not a multiple of 256: rows of 28 blocks
            const int K2 = 896, N2 = N * K / K2;
            std::vector<float> o1(N2 * 2), o2(N2 * 2);
            for (int m = 0; m < 2; ++m) gemm_lowbit(dt, &a[m * K2], w, &o1[m * N2], 1, K2, N2);
            gemm_lowbit(dt, a.data(), w, o2.data(), 2, K2, N2);
            Err e1, e2;
            for (int m = 0; m < 2; ++m) {
                quantize_row_q8_K(&a[(size_t)m * K2], qa.data(), K2);
                for (int n = 0; n < N2; ++n) {
                    double r = 0, mg = 0;
                    for (int k = 0; k < K2; ++k) {
                        const double v = (double)dq[(size_t)n * K2 + k] * qa[k / 256].d * qa[k / 256].qs[k % 256];
                        r += v; mg += std::fabs(v);
                    }
                    e1.add(o1[m * N2 + n], r, mg);
                    e2.add(o2[m * N2 + n], r, mg);
                }
            }
            check(name, mode, "new K=896 M=1", e1.worst, 1e-6);
            check(name, mode, "new K=896 M=2", e2.worst, 1e-6);
        }
    }
    printf(g_fail ? "%d FAILED\n" : "ALL OK\n", g_fail);
    return g_fail != 0;
}
