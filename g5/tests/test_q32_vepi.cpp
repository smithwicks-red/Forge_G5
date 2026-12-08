// Host-side check (big-endian ppc64 under qemu -cpu 970): the vector-epilogue
// row dots and the tiled prefill GEMV against the original scalar-epilogue
// row dots, for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 with random blocks and scales.
#include "operators/cpu/arch/ppc64/gemv.h"
#include <cstdio>
#include <random>
#include <cmath>
using namespace forge::cpu;

static uint16_t f2h(float f) {  // round-to-nearest fp32 -> fp16 (finite inputs)
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000; int e = ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e >= 31) return sign | 0x7bff;
    if (e <= 0) { if (e < -10) return sign; m |= 0x800000; int sh = 14 - e; uint32_t r = m >> sh; if ((m >> (sh - 1)) & 1) r++; return sign | r; }
    uint32_t r = (e << 10) | (m >> 13); if (m & 0x1000) r++; return sign | r;
}
static void put_half(uint8_t* p, float f) { uint16_t h = f2h(f); std::memcpy(p, &h, 2); }

std::mt19937 rng(12345);
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

static void fill_blocks(uint8_t* w, int nb, int BB, bool has_min, bool tiny) {
    for (int i = 0; i < nb; ++i) {
        uint8_t* b = w + (size_t)i * BB;
        for (int j = 0; j < BB; ++j) b[j] = rng() & 0xff;
        float d = urand(-0.05f, 0.05f);
        if (tiny && (i % 5) == 0) d = urand(-1e-6f, 1e-6f);   // fp16 subnormals
        if (tiny && (i % 7) == 0) d = 0.0f;
        put_half(b, d);
        if (has_min) put_half(b + 2, urand(-0.5f, 0.5f));
    }
}

typedef float (*rowfn)(const uint8_t*, const activations_q8_32&);
typedef void (*row2fn)(const uint8_t*, const uint8_t*, const activations_q8_32&, float*, float*);
struct Fmt { const char* name; int BB; bool has_min; rowfn ref, vec; row2fn vec2;
             void (*gemv)(const float*, const uint8_t*, float*, int, int, int); };

int main() {
    Fmt fmts[] = {
        {"q4_0", 18, false, dot_q4_0_row_ppc, dot_q4_0_row_vepi, dot_q4_0_rows2_vepi, gemv_q4_0_transB_vsx},
        {"q4_1", 20, true,  dot_q4_1_row_ppc, dot_q4_1_row_vepi, dot_q4_1_rows2_vepi, gemv_q4_1_transB_vsx},
        {"q5_0", 22, false, dot_q5_0_row_ppc, dot_q5_0_row_vepi, dot_q5_0_rows2_vepi, gemv_q5_0_transB_vsx},
        {"q5_1", 24, true,  dot_q5_1_row_ppc, dot_q5_1_row_vepi, dot_q5_1_rows2_vepi, gemv_q5_1_transB_vsx},
        {"q8_0", 34, false, dot_q8_0_row_ppc, dot_q8_0_row_vepi, dot_q8_0_rows2_vepi, gemv_q8_0_transB_vsx},
    };
    // half-conversion check over all finite fp16 (table built first, then read)
    int bad = 0;
    std::vector<uint16_t> tab(0x10000 + 8);
    for (uint32_t h = 0; h < 0x10000; ++h) tab[h + 1] = (uint16_t)h;   // odd halfword offset
    for (uint32_t h = 0; h < 0x10000; h += 4) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&tab[h + 1]);
        __vector float v = ppc_half4_to_f32(p, p + 2, p + 4, p + 6);
        alignas(16) float got[4]; vec_st(v, 0, got);
        for (int j = 0; j < 4; ++j) {
            uint32_t hh = h + j;
            if ((hh & 0x7c00) == 0x7c00) continue;
            float want = ppc_half_to_float((uint16_t)hh);
            if (std::memcmp(&got[j], &want, 4) != 0) { if (bad++ < 5) printf("half %04x: %g vs %g\n", hh, got[j], want); }
        }
    }
    printf("half4 conversion: %d mismatches over all finite fp16\n", bad);
    int fails = bad ? 1 : 0;
    printf("FORGE_PPC_PF=%d FORGE_PPC_ROWS=%d FORGE_PPC_X4=%d KQORD=%d KB=%d MT=%d NT=%d\n", ppc_pf_bytes(), ppc_gemv_rows(), g_ppc_prefill_x4, g_ppc_q32_order, g_ppc_kb, g_ppc_mt, g_ppc_nt);
    const int Ks[] = {32, 64, 96, 128, 160, 896, 4864, 1000 * 32 / 32 * 0 + 32 * 31};
    for (const Fmt& f : fmts) {
        double worst = 0;
        int r2bad = 0, g1bad = 0;
        for (int K : Ks) {
            int nb = K / 32;
            for (int rep = 0; rep < 4; ++rep) {
                std::vector<uint8_t> w((size_t)2 * nb * f.BB + 64);
                uint8_t* wp = w.data() + (rep & 1) * 2;   // vary alignment (stays 2-byte aligned)
                fill_blocks(wp, 2 * nb, f.BB, f.has_min, rep >= 2);
                std::vector<float> a(K);
                for (auto& x : a) x = urand(-2.f, 2.f);
                activations_q8_32 q8(a.data(), K);
                float r = f.ref(wp, q8), v = f.vec(wp, q8);
                // two-row pass must be bit-identical to two single-row passes
                float p0, p1, v1 = f.vec(wp + (size_t)nb * f.BB, q8);
                f.vec2(wp, wp + (size_t)nb * f.BB, q8, &p0, &p1);
                if (std::memcmp(&p0, &v, 4) || std::memcmp(&p1, &v1, 4)) {
                    if (r2bad++ < 5) printf("%s K=%d rows2 mismatch %g/%g vs %g/%g\n", f.name, K, p0, p1, v, v1);
                }
                double scale = 1e-3;
                for (int i = 0; i < nb; ++i) scale += std::fabs(ppc_half_at(wp + i * f.BB)) * 32 * 127 * 2;
                double rel = std::fabs((double)r - v) / scale;
                if (rel > worst) worst = rel;
            }
        }
        // GEMV: M=1 and M>1 (tiled) vs reference row dots
        double gworst = 0;
        for (int K : {896, 928, 4864}) for (int M : {1, 3, 37, 70}) {
            int N = 75, nb = K / 32;
            std::vector<uint8_t> w((size_t)N * nb * f.BB + 16);
            fill_blocks(w.data(), N * nb, f.BB, f.has_min, false);
            std::vector<float> a((size_t)M * K), out((size_t)M * N);
            for (auto& x : a) x = urand(-2.f, 2.f);
            f.gemv(a.data(), w.data(), out.data(), M, K, N);
            for (int m = 0; m < M; ++m) {
                activations_q8_32 q8(a.data() + (size_t)m * K, K);
                for (int n = 0; n < N; ++n) {
                    float r = f.ref(w.data() + (size_t)n * nb * f.BB, q8);
                    {   // decode (M=1) and the 4-row prefill microkernel (M>1) must equal
                        // the single-row vepi dot bitwise
                        float v = f.vec(w.data() + (size_t)n * nb * f.BB, q8);
                        if (std::memcmp(&v, &out[(size_t)m * N + n], 4)) g1bad++;
                    }
                    double rel = std::fabs((double)r - out[(size_t)m * N + n]) / (std::fabs(r) + 1.0);
                    if (rel > gworst) gworst = rel;
                }
            }
        }
        bool ok = worst < 1e-5 && gworst < 1e-4 && r2bad == 0 && g1bad == 0;
        printf("%s: row dot max rel err %.2e, gemv max rel err %.2e, rows2/gemv-vs-rowdot bit mismatches %d/%d  %s\n",
               f.name, worst, gworst, r2bad, g1bad, ok ? "OK" : "FAIL");
        if (!ok) fails++;
    }
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}
