// Host-side check (big-endian ppc64 under qemu-ppc64 -cpu power7): FP32, FP16
// and BF16 weight kernels (dense_kernels.h) against a double reference, and the
// binary16 widening for every finite value.
#include "cpu/arch/ppc64/dense_kernels.h"
#include <cmath>
#include <cstdio>
#include <random>
using namespace forge::cpu;
static int bad = 0;
template <typename Src>
static void run(const char* name, int M, int K, int N, int off) {
    std::mt19937 rng(M * 1000 + K + N);
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> a((size_t)M * K + 4), out((size_t)M * N + 8, 777.f);
    std::vector<typename Src::T> w((size_t)N * K + 4);
    for (auto& x : a) x = d(rng);
    for (auto& x : w) {
        if constexpr (std::is_same_v<typename Src::T, float>) x = d(rng) * .1f;
        else if constexpr (std::is_same_v<Src, PpcSrcF16>)
            x = (uint16_t)((rng() % 0x3c00) | (rng() & 1) << 15);
        else x = (uint16_t)((0x3a00 + rng() % 0x380) | (rng() & 1) << 15);
    }
    const float* ap = a.data() + off;
    const auto* wp = w.data() + off;
    gemm_dense_transB_ppc<Src>(ap, wp, out.data(), M, K, N);
    double worst = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0, mag = 1e-30;
            for (int k = 0; k < K; ++k) {
                const double t = (double)ap[(size_t)m * K + k] * Src::one(wp[(size_t)n * K + k]);
                s += t;
                mag += std::fabs(t);
            }
            worst = std::fmax(worst, std::fabs(s - out[(size_t)m * N + n]) / mag);
        }
    const bool ok = worst < 5e-7 && out[(size_t)M * N] == 777.f;
    printf("%-5s M%-3d K%-5d N%-4d off%d  err/|sum| %.1e %s\n", name, M, K, N, off, worst, ok ? "OK" : "FAIL");
    bad += !ok;
}
int main() {
    long wrong = 0;
    for (int v = 0; v < 65536; v += 8) {
        if (((v >> 10) & 31) == 31) continue;
        uint16_t h[8];
        alignas(16) float f[8];
        for (int i = 0; i < 8; ++i) h[i] = (uint16_t)(v + i);
        __vector float x, y;
        PpcSrcF16::load8(h, x, y);
        ppc_store(x, f);
        ppc_store(y, f + 4);
        for (int i = 0; i < 8; ++i) wrong += f[i] != wgt_f16_scalar(h[i]) || std::signbit(f[i]) != (h[i] >> 15);
    }
    printf("binary16 widening: %ld wrong %s\n", wrong, wrong ? "FAIL" : "OK");
    bad += wrong != 0;
    for (int M : {1, 2, 4, 5, 9, 33})
        for (int K : {7, 64, 515, 1100})
            for (int N : {1, 9, 34})
                for (int off : {0, 1}) {
                    run<PpcSrcF32>("f32", M, K, N, off);
                    run<PpcSrcF16>("f16", M, K, N, off);
                    run<PpcSrcBF16>("bf16", M, K, N, off);
                }
    puts(bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
