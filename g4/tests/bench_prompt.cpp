// Prompt reading on matrices of real size: weights far larger than the L2, as in
// a model. One line per call, settings from the environment.
//   bench_prompt CLOCK_MHZ FORMAT(q4_K|q5_K|q6_K|q5_0|q4_0|q8_0) PROMPT_TOKENS K N
#include "operators/cpu/arch/ppc64/kernels.h"
#include <sys/time.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <algorithm>
using namespace forge::cpu;
static double now() { timeval t; gettimeofday(&t, nullptr); return t.tv_sec + t.tv_usec * 1e-6; }
int main(int argc, char** argv) {
    if (argc < 6) return 2;
    const double hz = std::atof(argv[1]) * 1e6;
    const std::string f = argv[2];
    const int M = std::atoi(argv[3]), K = std::atoi(argv[4]), N = std::atoi(argv[5]);
    struct F { const char* n; void (*fn)(const float*, const uint8_t*, float*, int, int, int); int per, bb, h0, h1; };
    const F fs[] = {{"q4_K", gemm_q4_K_vsx, 256, 144, 0, 2}, {"q5_K", gemm_q5_K_vsx, 256, 176, 0, 2},
                    {"q6_K", gemm_q6_K_vsx, 256, 210, 208, 208}, {"q5_0", gemv_q5_0_transB_vsx, 32, 22, 0, 0},
                    {"q4_0", gemv_q4_0_transB_vsx, 32, 18, 0, 0}, {"q8_0", gemv_q8_0_transB_vsx, 32, 34, 0, 0}};
    for (const F& x : fs) {
        if (f != x.n) continue;
        const size_t nb = (size_t)K / x.per * N;
        uint8_t* w = (uint8_t*)valloc(nb * x.bb);
        unsigned r = 1;
        for (size_t i = 0; i < nb * x.bb; ++i) w[i] = (r = r * 1103515245u + 12345u) >> 16;
        for (size_t b = 0; b < nb; ++b) for (int h : {x.h0, x.h1}) { const uint16_t v = 0x1a00 + (b & 1023); std::memcpy(w + b * x.bb + h, &v, 2); }
        float* a = (float*)valloc(sizeof(float) * M * K); float* o = (float*)valloc(sizeof(float) * M * N);
        for (size_t i = 0; i < (size_t)M * K; ++i) a[i] = ((r = r * 1103515245u + 12345u) >> 16) % 2001 * 1e-3f - 1.0f;
        double best = 1e9;
        x.fn(a, w, o, M, K, N);
        for (int k = 0; k < 3; ++k) { const double t0 = now(); x.fn(a, w, o, M, K, N); best = std::min(best, now() - t0); }
        printf("%s M=%d K=%d N=%d  %.2f MAC/cycle  (%.0f cycles per 1024)\n", x.n, M, K, N, (double)M * K * N / best / hz, best * hz * 1024 / ((double)M * K * N));
        return 0;
    }
    return 2;
}
