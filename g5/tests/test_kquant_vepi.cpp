// Host-side check (big-endian ppc64 under qemu): vector-epilogue K-quant GEMMs
// (Q4_K, Q5_K, Q6_K; decode and tiled prefill) against the original
// scalar-epilogue block dots.
#include "operators/cpu/arch/ppc64/gemm.h"
#include <cstdio>
#include <random>
#include <cmath>
using namespace forge::cpu;

static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000; int e = ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e >= 31) return sign | 0x7bff;
    if (e <= 0) { if (e < -10) return sign; m |= 0x800000; int sh = 14 - e; uint32_t r = m >> sh; if ((m >> (sh - 1)) & 1) r++; return sign | r; }
    uint32_t r = (e << 10) | (m >> 13); if (m & 0x1000) r++; return sign | r;
}
static void put_half(uint8_t* p, float f) { uint16_t h = f2h(f); std::memcpy(p, &h, 2); }
std::mt19937 rng(777);
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

struct Fmt { const char* name; int BB; int d_off; int dmin_off; KQuantBlockDot ref; KQuantBlockVec vec; };

template <KQuantBlockDot R> static void ref_gemm(const float* a, const uint8_t* w, float* o, int M, int K, int N, int bb) {
    gemm_kquant_ppc<R>(a, w, o, M, K, N, bb);
}

// The public entry points: they take the lvx-only path when w is 16-byte aligned.
static int aligned_calls = 0;
static void disp_q4_K(const float* a, const uint8_t* w, float* o, int M, int K, int N, int) {
    aligned_calls += ((reinterpret_cast<uintptr_t>(w) & 15) == 0);
    gemm_q4_K_vsx(a, w, o, M, K, N);
}
static void disp_q5_K(const float* a, const uint8_t* w, float* o, int M, int K, int N, int) {
    aligned_calls += ((reinterpret_cast<uintptr_t>(w) & 15) == 0);
    gemm_q5_K_vsx(a, w, o, M, K, N);
}

int main() {
    int fails = 0;
    printf("FORGE_PPC_PF=%d FORGE_PPC_ROWS=%d FORGE_PPC_X4=%d KQORD=%d KB=%d MT=%d NT=%d\n", ppc_pf_bytes(),
           ppc_gemv_rows(), g_ppc_prefill_x4, g_ppc_kq_order, g_ppc_kb, g_ppc_mt, g_ppc_nt);
    struct Case { const char* name; int BB; int d_off; int dmin_off;
                  void (*ref)(const float*, const uint8_t*, float*, int, int, int, int);
                  void (*vec)(const float*, const uint8_t*, float*, int, int, int, int); };
    Case cases[] = {
        {"q4_K", 144, 0, 2, ref_gemm<dot_q4_K_block_ppc>, gemm_kquant_vepi<q4_K_block_vepi<false>>},
        {"q4_K aligned-path", 144, 0, 2, ref_gemm<dot_q4_K_block_ppc>, disp_q4_K},
        {"q5_K", 176, 0, 2, ref_gemm<dot_q5_K_block_ppc>, gemm_kquant_vepi<q5_K_block_vepi<false>>},
        {"q5_K aligned-path", 176, 0, 2, ref_gemm<dot_q5_K_block_ppc>, disp_q5_K},
        {"q6_K", 210, 208, -1, ref_gemm<dot_q6_K_block_ppc>, gemm_kquant_vepi<q6_K_block_vepi>},
    };
    for (const Case& c : cases) {
        double worst = 0;
        for (int K : {256, 512, 2560, 4864 / 256 * 256}) {
            for (int M : {1, 2, 33, 40}) {
                int N = 37, nb = K / 256;
                std::vector<uint8_t> w((size_t)N * nb * c.BB + 64);
                uint8_t* wp = w.data() + ((K / 256) & 1) * 2;   // 2-byte misalignment on some
                for (size_t i = 0; i < (size_t)N * nb * c.BB; ++i) wp[i] = rng() & 0xff;
                for (int b = 0; b < N * nb; ++b) {
                    uint8_t* x = wp + (size_t)b * c.BB;
                    put_half(x + c.d_off, (b % 9 == 0) ? urand(-1e-6f, 1e-6f) : urand(-0.02f, 0.02f));
                    if (c.dmin_off >= 0) put_half(x + c.dmin_off, urand(-0.02f, 0.02f));
                }
                std::vector<float> a((size_t)M * K), r((size_t)M * N), v((size_t)M * N);
                for (auto& x : a) x = urand(-3.f, 3.f);
                c.ref(a.data(), wp, r.data(), M, K, N, c.BB);
                c.vec(a.data(), wp, v.data(), M, K, N, c.BB);
                // scale for the relative error: sum of |terms| is unknown; use row RMS
                double rms = 1e-6;
                for (float x : r) rms += (double)x * x;
                rms = std::sqrt(rms / r.size());
                for (size_t i = 0; i < r.size(); ++i) {
                    double e = std::fabs((double)r[i] - v[i]) / rms;
                    if (e > worst) worst = e;
                }
            }
        }
        bool ok = worst < 2e-5;
        printf("%s: max err / rms %.2e  %s\n", c.name, worst, ok ? "OK" : "FAIL");
        if (!ok) fails++;
    }
    // 4-row prefill microkernels must be bit-identical to the per-row path.
    {
        struct X { const char* name; int BB; int d_off; int dmin_off;
                   void (*one)(const float*, const uint8_t*, float*, int, int, int, int);
                   void (*x4)(const float*, const uint8_t*, float*, int, int, int, int); };
        X xs[] = {
            {"q4_K", 144, 0, 2, gemm_kquant_vepi<q4_K_block_vepi<false>>, gemm_kquant_vepi<q4_K_block_vepi<false>, q4_K_block_x4<false>>},
            {"q4_K/A", 144, 0, 2, gemm_kquant_vepi<q4_K_block_vepi<true>>, gemm_kquant_vepi<q4_K_block_vepi<true>, q4_K_block_x4<true>>},
            {"q5_K", 176, 0, 2, gemm_kquant_vepi<q5_K_block_vepi<false>>, gemm_kquant_vepi<q5_K_block_vepi<false>, q5_K_block_x4<false>>},
            {"q5_K/A", 176, 0, 2, gemm_kquant_vepi<q5_K_block_vepi<true>>, gemm_kquant_vepi<q5_K_block_vepi<true>, q5_K_block_x4<true>>},
            {"q6_K", 210, 208, -1, gemm_kquant_vepi<q6_K_block_vepi>, gemm_kquant_vepi<q6_K_block_vepi, q6_K_block_x4>},
        };
        for (const X& c : xs) {
            const bool aligned = c.name[4] == '/';
            int bad = 0, total = 0;
            for (int K : {256, 2560, 9216}) for (int M : {4, 7, 33, 70}) {
                int N = K == 9216 ? 70 : 21, nb = K / 256;
                std::vector<uint8_t> w((size_t)N * nb * c.BB + 64);
                uint8_t* wp = w.data() + (16 - (reinterpret_cast<uintptr_t>(w.data()) & 15)) % 16 + (aligned ? 0 : 6);
                for (size_t i = 0; i < (size_t)N * nb * c.BB; ++i) wp[i] = rng() & 0xff;
                for (int b = 0; b < N * nb; ++b) {
                    uint8_t* x = wp + (size_t)b * c.BB;
                    put_half(x + c.d_off, urand(-0.02f, 0.02f));
                    if (c.dmin_off >= 0) put_half(x + c.dmin_off, urand(-0.02f, 0.02f));
                }
                std::vector<float> a((size_t)M * K), r1((size_t)M * N), r4((size_t)M * N);
                for (auto& x : a) x = urand(-3.f, 3.f);
                c.one(a.data(), wp, r1.data(), M, K, N, c.BB);
                c.x4(a.data(), wp, r4.data(), M, K, N, c.BB);
                for (size_t i = 0; i < r1.size(); ++i, ++total) bad += std::memcmp(&r1[i], &r4[i], 4) != 0;
            }
            printf("%s x4 vs per-row: %d / %d bit mismatches  %s\n", c.name, bad, total, bad ? "FAIL" : "OK");
            if (bad) fails++;
        }
    }
    // Integer-epilogue prefill kernels (FORGE_PPC_KQX4=1): against the scalar
    // reference (same tolerance as the vector paths) and against the per-row path.
    {
        struct Y { const char* name; int BB; int d_off; int dmin_off; bool al;
                   void (*ref)(const float*, const uint8_t*, float*, int, int, int, int);
                   void (*one)(const float*, const uint8_t*, float*, int, int, int, int);
                   void (*x4i)(const float*, const uint8_t*, float*, int, int, int, int); };
        Y ys[] = {
            {"q4_K", 144, 0, 2, false, ref_gemm<dot_q4_K_block_ppc>, gemm_kquant_vepi<q4_K_block_vepi<false>>,
             gemm_kquant_vepi<q4_K_block_vepi<false>, q4_K_block_x4<false>, q4_K_block_x4i<false>>},
            {"q4_K/A", 144, 0, 2, true, ref_gemm<dot_q4_K_block_ppc>, gemm_kquant_vepi<q4_K_block_vepi<true>>,
             gemm_kquant_vepi<q4_K_block_vepi<true>, q4_K_block_x4<true>, q4_K_block_x4i<true>>},
            {"q5_K", 176, 0, 2, false, ref_gemm<dot_q5_K_block_ppc>, gemm_kquant_vepi<q5_K_block_vepi<false>>,
             gemm_kquant_vepi<q5_K_block_vepi<false>, q5_K_block_x4<false>, q5_K_block_x4i<false>>},
            {"q5_K/A", 176, 0, 2, true, ref_gemm<dot_q5_K_block_ppc>, gemm_kquant_vepi<q5_K_block_vepi<true>>,
             gemm_kquant_vepi<q5_K_block_vepi<true>, q5_K_block_x4<true>, q5_K_block_x4i<true>>},
            {"q6_K", 210, 208, -1, false, ref_gemm<dot_q6_K_block_ppc>, gemm_kquant_vepi<q6_K_block_vepi>,
             gemm_kquant_vepi<q6_K_block_vepi, q6_K_block_x4, q6_K_block_x4i>},
        };
        for (const Y& c : ys) {
            double wi = 0, wo = 0;
            for (int K : {256, 2560, 9216}) for (int M : {4, 7, 33}) {
                int N = 23, nb = K / 256;
                std::vector<uint8_t> w((size_t)N * nb * c.BB + 64);
                uint8_t* wp = w.data() + (16 - (reinterpret_cast<uintptr_t>(w.data()) & 15)) % 16 + (c.al ? 0 : 6);
                for (size_t i = 0; i < (size_t)N * nb * c.BB; ++i) wp[i] = rng() & 0xff;
                for (int b = 0; b < N * nb; ++b) {
                    uint8_t* x = wp + (size_t)b * c.BB;
                    put_half(x + c.d_off, (b % 9 == 0) ? urand(-1e-6f, 1e-6f) : urand(-0.02f, 0.02f));
                    if (c.dmin_off >= 0) put_half(x + c.dmin_off, urand(-0.02f, 0.02f));
                }
                std::vector<float> a((size_t)M * K), r((size_t)M * N), o((size_t)M * N), v((size_t)M * N);
                for (auto& x : a) x = urand(-3.f, 3.f);
                c.ref(a.data(), wp, r.data(), M, K, N, c.BB);
                c.one(a.data(), wp, o.data(), M, K, N, c.BB);
                c.x4i(a.data(), wp, v.data(), M, K, N, c.BB);
                double rms = 1e-6;
                for (float x : r) rms += (double)x * x;
                rms = std::sqrt(rms / r.size());
                for (size_t i = 0; i < r.size(); ++i) {
                    wi = std::max(wi, std::fabs((double)r[i] - v[i]) / rms);
                    wo = std::max(wo, std::fabs((double)r[i] - o[i]) / rms);
                }
            }
            const bool ok = wi < 2e-5 && wi <= 2 * wo + 1e-7;
            printf("%s x4i: max err / rms %.2e (per-row path %.2e)  %s\n", c.name, wi, wo, ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
    }
    printf("aligned-path calls: %d\n", aligned_calls);
    if (aligned_calls == 0) { printf("aligned path never exercised\n"); fails++; }
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}
