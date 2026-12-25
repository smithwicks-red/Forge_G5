// TERNARY layout (common/ternary.h) and its table-lookup kernel on big-endian
// AltiVec: packing round trip, extreme values, refusal of non-ternary rows, and
// gemm_ternary against a double reference with the same input quantization.
// `test_ternary bench` times the kernel instead (only the G5's numbers count).
#include "cpu/arch/ppc64/ternary_kernels.h"
#include "cpu/common/dequant.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
using namespace forge::cpu;
namespace tn = forge::ternary;
static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { printf("FAIL %s\n", what); ++bad; }
}
// Host-order Q2_0 rows. mode 0 random, 1 all +1, 2 all -1.
static std::vector<uint8_t> make_q2(int N, int K, int mode, std::mt19937& rng) {
    std::vector<uint8_t> q((size_t)N * (K / 64) * 18);
    uint16_t h = 0;
    for (size_t b = 0; b < q.size() / 18; ++b) {
        uint8_t* p = &q[b * 18];
        if (b % 2 == 0) h = rng() % 200 == 0 ? 0 : (uint16_t)(1 + rng() % (rng() % 9 ? 0x3c00 : 0x0400));
        std::memcpy(p, &h, 2);
        for (int j = 0; j < 64; ++j)
            p[2 + j / 4] |= (mode == 0 ? rng() % 3 : mode == 1 ? 2 : 0) << (2 * (j % 4));
    }
    return q;
}
static scratch_vec<uint8_t> pack(const std::vector<uint8_t>& q, int N, int K, bool& ok) {
    scratch_vec<uint8_t> w((size_t)N * K / 128 * 29);
    // In pieces, as the loader does.
    const size_t row = (size_t)(K / 64) * 18;
    ok = true;
    for (int s = 0; s < N / 16; s += 5) {
        const int n = s + 5 < N / 16 ? 5 : N / 16 - s;
        ok = ok && tn::pack_q2_0(q.data() + (size_t)s * 16 * row, K, s, n, w.data());
    }
    return w;
}
static void run(int M, int N, int K, int mode, int off) {
    std::mt19937 rng(M * 7 + N + K + mode);
    std::normal_distribution<float> g(0.f, 3.f);
    const auto q = make_q2(N, K, mode, rng);
    bool ok;
    const auto w = pack(q, N, K, ok);
    check(ok, "pack");
    std::vector<float> rows((size_t)N * K), r1(K);
    for (int n = 0; n < N; ++n) {
        forge::ops::dequantize_q2_0_row(q.data(), rows.data() + (size_t)n * K, K, n);
        forge::ops::dequantize_ternary_row(w.data(), r1.data(), K, n);
        for (int k = 0; k < K; ++k)
            if (r1[k] != rows[(size_t)n * K + k]) { check(false, "round trip"); n = N; break; }
    }
    scratch_vec<float> a((size_t)M * K + 4), out((size_t)M * N + 8);
    float* x = a.data() + off;
    for (int i = 0; i < M * K; ++i) x[i] = mode ? (mode == 1 ? 2.5f : -2.5f) : g(rng);
    if (M > 1) for (int i = 0; i < 512; ++i) x[K + i] = 0;  // an all-zero tile
    for (auto& v : out) v = 777.f;
    float* o = out.data() + off;
    gemm_ternary(x, w.data(), o, M, K, N);
    double worst = 0;
    std::vector<double> qx(K);
    for (int m = 0; m < M; ++m) {
        for (int t = 0; t < K; t += 512) {
            double mx = 0;
            for (int i = 0; i < 512; ++i) mx = std::fmax(mx, std::fabs(x[(size_t)m * K + t + i]));
            for (int i = 0; i < 512; ++i)
                qx[t + i] = mx ? std::nearbyint(x[(size_t)m * K + t + i] * 127. / mx) * mx / 127. : 0;
        }
        for (int n = 0; n < N; ++n) {
            double s = 0, mag = 1e-30;
            for (int k = 0; k < K; ++k) {
                const double v = qx[k] * rows[(size_t)n * K + k];
                s += v; mag += std::fabs(v);
            }
            worst = std::fmax(worst, std::fabs(s - o[(size_t)m * N + n]) / mag);
        }
    }
    const bool good = worst < 2e-4 && o[(size_t)M * N] == 777.f && (off == 0 || out[off - 1] == 777.f);
    printf("M%-3d N%-5d K%-5d mode%d off%d  err/|sum| %.1e %s\n", M, N, K, mode, off, worst, good ? "OK" : "FAIL");
    bad += !good;
}
static void bench() {
    // 4B feed-forward shape: 23.6 M weights, 5.3 MB packed (far beyond L2).
    const int N = 9216, K = 2560;
    std::mt19937 rng(1);
    bool ok;
    const auto w = pack(make_q2(N, K, 0, rng), N, K, ok);
    scratch_vec<float> a((size_t)32 * K), out((size_t)32 * N);
    for (auto& v : a) v = (float)(rng() % 2001) - 1000.f;
    for (int M : {1, 4, 16, 32}) {
        double best = 1e9;
        for (int r = 0; r < 7; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            const int reps = M < 16 ? 8 : 2;
            for (int i = 0; i < reps; ++i) gemm_ternary(a.data(), w.data(), out.data(), M, K, N);
            best = std::fmin(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps);
        }
        printf("M=%-2d threads=%d: %.2f ms, %.2f G weights/s, %.2f MAC/cycle/core at 2.3 GHz, %.2f GB/s of weights\n", M,
               get_num_threads(), best * 1e3, (double)M * N * K / best / 1e9,
               (double)M * N * K / best / 2.3e9 / get_num_threads(), (double)w.size() / best / 1e9);
    }
}
int main(int c, char** v) {
    if (c > 1 && !std::strcmp(v[1], "bench")) { bench(); return 0; }
    for (int h = 1; h < 0x7c00; ++h) {  // every scale
        static std::vector<uint8_t> q(512 * 8 * 18, 0x22), row(512 * 4 * 29);
        static float a[512], b[512];
        const uint16_t u = (uint16_t)h;
        std::memcpy(&q[0], &u, 2);
        std::memcpy(&q[18], &u, 2);
        if (!tn::pack_q2_0(q.data(), 512, 0, 1, row.data())) { check(false, "pack scale"); break; }
        forge::ops::dequantize_q2_0_row(q.data(), a, 512, 0);
        forge::ops::dequantize_ternary_row(row.data(), b, 512, 0);
        if (a[0] != b[0]) { check(false, "scale"); break; }
    }
    run(1, 512, 512, 0, 0);
    run(1, 1024, 2560, 0, 0);
    run(1, 4608, 1024, 0, 0);
    run(3, 2560, 1536, 0, 0);
    run(18, 1536, 1024, 0, 1);
    run(2, 512, 1024, 1, 0);
    run(2, 512, 1024, 2, 2);
    std::mt19937 rng(5);
    for (int kind = 0; kind < 4; ++kind) {
        auto q = make_q2(512, 512, 0, rng);
        uint16_t h = kind == 1 ? 0x7c00 : 0x9000;
        if (kind == 0) q[18 * 777 + 9] |= 0xC0;            // a weight of +2
        else if (kind < 3) { std::memcpy(&q[18 * 40], &h, 2); std::memcpy(&q[18 * 41], &h, 2); }
        else { h = 0x2222; std::memcpy(&q[18 * 41], &h, 2); }  // scales differ in a pair
        bool ok;
        pack(q, 512, 512, ok);
        check(!ok, "refuse non-ternary");
    }
    printf(bad ? "FAILED %d\n" : "all ternary checks passed\n", bad);
    return bad != 0;
}
