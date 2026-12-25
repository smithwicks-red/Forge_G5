// Prompt-sized matmuls against row-by-row references, over row counts that hit
// every tile edge: K-quant rows must match the one-row (decode) kernels bit for
// bit, Q8_0 must not depend on the number of rows, dense formats are compared
// within rounding. Run also with FORGE_PPC_MT=32 and FORGE_PPC_MT=8.
#include "operators/cpu/arch/ppc64/kernels.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace forge::cpu;
static std::mt19937 rng(7);

using Fn = void (*)(const float*, const uint8_t*, float*, int, int, int);
static int bad = 0;

static void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

// ref_rows: rows per reference call (1, or 4 for the panel kernel).
static void check(const char* name, Fn f, int K, int N, int bb, int per_block, int ref_rows, double tol,
                  std::vector<std::pair<int, uint16_t>> scales) {
    const size_t row = (size_t)K / per_block * bb;
    std::vector<uint8_t> raw(row * N + 32);
    uint8_t* w = raw.data() + ((16 - ((uintptr_t)raw.data() & 15)) & 15);
    for (size_t i = 0; i < row * N; ++i) w[i] = rng();
    for (size_t b = 0; b < row * N / bb; ++b)
        for (auto& s : scales) put16(w + b * bb + s.first, s.second);
    const int MM = 604;
    std::vector<float> a((size_t)MM * K), ref((size_t)MM * N);
    for (auto& x : a) x = std::normal_distribution<float>(0, 1)(rng);
    for (int m = 0; m < MM; m += ref_rows) f(a.data() + (size_t)m * K, w, ref.data() + (size_t)m * N, ref_rows, K, N);
    for (int M : {2, 3, 4, 5, 6, 7, 31, 33, 35, 63, 130, 259, 300, 513, 514, 515, 603}) {
        if (M < ref_rows) continue;
        std::vector<float> o((size_t)M * N + 8, 777.0f);
        f(a.data(), w, o.data(), M, K, N);
        size_t diff = 0;
        double err = 0, rms = 0;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            diff += std::memcmp(&o[i], &ref[i], 4) != 0;
            err = std::max(err, (double)std::fabs(o[i] - ref[i]));
            rms += (double)ref[i] * ref[i];
        }
        rms = std::sqrt(rms / ((size_t)M * N));
        bool ok = tol == 0 ? diff == 0 : err <= tol * rms;
        for (int i = 0; i < 8; ++i) ok &= o[(size_t)M * N + i] == 777.0f;
        if (!ok || M == 603)
            printf("%-5s M=%-3d differ %zu, max err / rms %.1e  %s\n", name, M, diff, err / rms, ok ? "OK" : "FAIL");
        bad += !ok;
    }
}

int main() {
    set_num_threads(2);
    check("q4_K", gemm_q4_K_vsx, 512, 37, 144, 256, 1, 0, {{0, 0x1c00}, {2, 0x1800}});
    check("q5_K", gemm_q5_K_vsx, 512, 37, 176, 256, 1, 0, {{0, 0x1c00}, {2, 0x1800}});
    check("q6_K", gemm_q6_K_vsx, 512, 37, 210, 256, 1, 0, {{208, 0x1c00}});
    check("q8_0", gemv_q8_0_transB_vsx, 480, 37, 34, 32, 4, 0, {{0, 0x1c00}});
    // Dense: BF16 weights with bounded exponents.
    std::vector<std::pair<int, uint16_t>> none;
    check("bf16", [](const float* x, const uint8_t* b, float* o, int M, int K, int N) {
        static std::vector<uint16_t> t;
        if (t.empty()) { t.resize((size_t)K * N); for (auto& v : t) v = (rng() & 0x807f) | 0x3f00; }
        (void)b;
        gemm_dense_transB_ppc<PpcSrcBF16>(x, t.data(), o, M, K, N); }, 520, 37, 16, 8, 1, 2e-6, none);
    puts(bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
