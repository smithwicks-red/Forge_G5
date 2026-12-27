// G4 paths: prompt-sized K-quant matmuls must equal the one-row (decode) kernels
// bit for bit, over odd shapes, and nothing may read past the weights: each
// matrix ends exactly at an unreadable page. Run it with each setting of the
// FORGE_PPC_* switches (g4/tests/run-switches.sh).
#include "operators/cpu/arch/ppc64/kernels.h"
#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace forge::cpu;
static std::mt19937 rng(11);
using Fn = void (*)(const float*, const uint8_t*, float*, int, int, int);

int main() {
    const size_t pg = 4096;
    struct Case { const char* name; Fn f; int per, bb; std::vector<int> half; };
    const Case cases[] = {{"q4_K", gemm_q4_K_vsx, 256, 144, {0, 2}}, {"q5_K", gemm_q5_K_vsx, 256, 176, {0, 2}},
                          {"q6_K", gemm_q6_K_vsx, 256, 210, {208}},  {"q8_0", gemv_q8_0_transB_vsx, 32, 34, {0}},
                          {"q4_0", gemv_q4_0_transB_vsx, 32, 18, {0}}, {"q5_0", gemv_q5_0_transB_vsx, 32, 22, {0}}};
    int bad = 0;
    for (const Case& c : cases) {
        const bool kq = c.per == 256;
        long diff = 0, total = 0;
        for (int K : {256, 768, 1024, 2048, 2304}) for (int N : {1, 5, 12, 13, 31, 50}) for (int end : {0, 2, 16}) {
            const size_t n = (size_t)K / c.per * c.bb * N, map = (n + 2 * pg) / pg * pg;
            uint8_t* m0 = (uint8_t*)mmap(nullptr, map + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            mprotect(m0 + map, pg, PROT_NONE);
            uint8_t* w = m0 + map - n - end;
            for (size_t i = 0; i < n; ++i) w[i] = rng();
            for (size_t b = 0; b < n / c.bb; ++b)
                for (int h : c.half) { const uint16_t v = 0x1800 + rng() % 0x800; std::memcpy(w + b * c.bb + h, &v, 2); }
            const int MM = 41;
            std::vector<float> a((size_t)MM * K), ref((size_t)MM * N);
            for (auto& x : a) x = std::normal_distribution<float>(0, 1)(rng);
            for (int i = 0; i < MM; ++i) c.f(a.data() + (size_t)i * K, w, ref.data() + (size_t)i * N, 1, K, N);
            for (int M : {2, 4, 7, 8, 9, 11, 32, 41}) {
                std::vector<float> o((size_t)M * N + 4, 777.0f);
                c.f(a.data(), w, o.data(), M, K, N);
                double rms = 0, err = 0;
                for (size_t i = 0; i < (size_t)M * N; ++i) {
                    if (kq) diff += std::memcmp(&o[i], &ref[i], 4) != 0;
                    rms += (double)ref[i] * ref[i];
                    err = std::max(err, (double)std::fabs(o[i] - ref[i]));
                    ++total;
                }
                // Q8_0 / Q4_0 round differently between one row and many.
                if (!kq && err > 1e-5 * std::sqrt(rms / ((size_t)M * N) + 1e-30) * 10) ++diff;
                for (int i = 0; i < 4; ++i) diff += o[(size_t)M * N + i] != 777.0f;
            }
            munmap(m0, map + pg);
        }
        printf("%s: %ld of %ld differ\n", c.name, diff, total);
        bad += diff != 0;
    }
    puts(bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
