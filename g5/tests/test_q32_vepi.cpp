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
    // 2 weight rows x 2 activation rows on interleaved quants vs the 4-row range kernel
    {
        int bad2 = 0;
        for (int K : {128, 896, 4864}) {
            const int nb = K / 32, nb4 = nb & ~3, BB = 34;
            std::vector<uint8_t> w((size_t)2 * nb * BB + 16);
            uint8_t* wp = w.data() + 2;
            fill_blocks(wp, 2 * nb, BB, false, true);
            std::vector<float> a((size_t)4 * K);
            for (auto& x : a) x = urand(-2.f, 2.f);
            activations_q8_32 r0(a.data(), K), r1(a.data() + K, K), r2(a.data() + 2 * K, K), r3(a.data() + 3 * K, K);
            r0.interleave(); r1.interleave(); r2.interleave(); r3.interleave();
            const activations_q8_32* qq[4] = {&r0, &r1, &r2, &r3};
            for (int rr = 0; rr < 2; ++rr) {
                const uint8_t* row = wp + (size_t)rr * nb * BB;
                __vector float x0[4], x1[4], y0[4], y1[4];
                for (int k = 0; k < 4; ++k) x0[k] = x1[k] = y0[k] = y1[k] = vec_splats(0.0f);
                dot_q8_0_x4_range(row, qq, 0, nb4, x0, x1);
                dot_q8_0_x4i_range(row, qq, 0, nb4, y0, y1);
                if (std::memcmp(x0, y0, sizeof x0)) bad2++;
            }
            __vector float x0[4], x1[4], z0[4], z1[4];
            for (int k = 0; k < 4; ++k) z0[k] = z1[k] = vec_splats(0.0f);
            dot_q32_w2a2i_range<34, 7, q8_0_body>(wp, wp + (size_t)nb * BB, qq, 0, nb4, z0, z1);
            for (int rr = 0; rr < 2; ++rr) {
                for (int k = 0; k < 4; ++k) x0[k] = x1[k] = vec_splats(0.0f);
                dot_q8_0_x4_range(wp + (size_t)rr * nb * BB, qq, 0, nb4, x0, x1);
                if (std::memcmp(&x0[0], &z0[2 * rr], 16) || std::memcmp(&x0[1], &z0[2 * rr + 1], 16)) bad2++;
            }
        }
        printf("q8_0 interleaved kernels (x4i, w2a2i) vs x4 range: %d mismatches  %s\n", bad2, bad2 ? "FAIL" : "OK");
        if (bad2) fails++;
    }
    // repacked weights (dot_q32_x4r_range) vs the interleaved kernel, every format
    {
        int bad3 = 0;
        auto chk = [&](const char* name, int BB, bool has_min, auto get, auto x4i, auto x4r, auto w2x4r) {
            for (int K : {128, 896, 928, 4864}) {
                const int nb = K / 32, nb4 = nb & ~3, N = 5;
                std::vector<uint8_t> w((size_t)N * nb * BB + 16);
                uint8_t* wp = w.data() + 2;
                fill_blocks(wp, N * nb, BB, has_min, true);
                std::vector<float> a((size_t)4 * K);
                for (auto& x : a) x = urand(-2.f, 2.f);
                activations_q8_32 r0(a.data(), K), r1(a.data() + K, K), r2(a.data() + 2 * K, K), r3(a.data() + 3 * K, K);
                r0.interleave(); r1.interleave(); r2.interleave(); r3.interleave();
                const activations_q8_32* qq[4] = {&r0, &r1, &r2, &r3};
                size_t rr = 0;
                const uint8_t* wr = get(wp, K, N, &rr);
                if (!wr || ((uintptr_t)wr & 15)) { printf("%s K=%d: no repack\n", name, K); bad3++; continue; }
                for (int n = 0; n < N; ++n) {
                    __vector float x0[4], x1[4], y0[4], y1[4];
                    for (int k = 0; k < 4; ++k) x0[k] = x1[k] = y0[k] = y1[k] = vec_splats(0.0f);
                    // two ranges, as the L1-blocked loop runs them
                    const int mid = (nb4 / 2) & ~3;
                    x4i(wp + (size_t)n * nb * BB, qq, 0, mid, x0, x1);
                    x4i(wp + (size_t)n * nb * BB, qq, mid, nb4, x0, x1);
                    x4r(wr + (size_t)n * rr, qq, 0, mid, y0, y1);
                    x4r(wr + (size_t)n * rr, qq, mid, nb4, y0, y1);
                    if (std::memcmp(x0, y0, sizeof x0) || std::memcmp(x1, y1, sizeof x1)) bad3++;
                }
                {   // 2-weight-row variant
                    __vector float z0[8], z1[8];
                    for (int k = 0; k < 8; ++k) z0[k] = z1[k] = vec_splats(0.0f);
                    w2x4r(wr, wr + rr, qq, 0, nb4, z0, z1);
                    for (int r = 0; r < 2; ++r) {
                        __vector float y0[4], y1[4];
                        for (int k = 0; k < 4; ++k) y0[k] = y1[k] = vec_splats(0.0f);
                        x4r(wr + (size_t)r * rr, qq, 0, nb4, y0, y1);
                        if (std::memcmp(y0, z0 + 4 * r, sizeof y0) || std::memcmp(y1, z1 + 4 * r, sizeof y1)) bad3++;
                    }
                }
                // second lookup hits the cache
                size_t rr2 = 0;
                if (get(wp, K, N, &rr2) != wr || rr2 != rr) bad3++;
            }
        };
        if (g_ppc_q32r == 2) {
            chk("q4_0", 18, false, q4_0_q32r_get, dot_q4_0_x4i_range, dot_q4_0_x4r_range, dot_q4_0_w2x4r_range);
            chk("q4_1", 20, true, q4_1_q32r_get, dot_q4_1_x4i_range, dot_q4_1_x4r_range, dot_q4_1_w2x4r_range);
            chk("q5_0", 22, false, q5_0_q32r_get, dot_q5_0_x4i_range, dot_q5_0_x4r_range, dot_q5_0_w2x4r_range);
            chk("q5_1", 24, true, q5_1_q32r_get, dot_q5_1_x4i_range, dot_q5_1_x4r_range, dot_q5_1_w2x4r_range);
        }
        if (g_ppc_q32r >= 1) chk("q8_0", 34, false, q8_0_q32r_get, dot_q8_0_x4i_range, dot_q8_0_x4r_range, dot_q8_0_w2x4r_range);
        printf("repacked kernels (x4r) vs x4i: %d mismatches  %s\n", bad3, bad3 ? "FAIL" : "OK");
        if (bad3) fails++;
    }
    // vector activation quantization + interleave vs the scalar code
    {
        int bad4 = 0;
        long checked = 0;
        for (int rep = 0; rep < 400; ++rep) {
            const int K = 32 * (1 + rep % 40);
            std::vector<float> a(K + 1);
            float* ap = a.data() + (rep & 1);   // unaligned rows too
            for (int j = 0; j < K; ++j) {
                switch (rep % 8) {
                case 0: ap[j] = urand(-2.f, 2.f); break;
                case 1: ap[j] = urand(-1e-30f, 1e-30f); break;                // tiny
                case 2: ap[j] = (j % 3) ? 0.0f : -0.0f; break;                   // all zero blocks
                case 3: ap[j] = urand(-3e4f, 3e4f); break;                       // large
                case 4: ap[j] = (float)((int)(rng() % 255) - 127) * 0.5f; break; // ties at +-0.5
                case 5: ap[j] = (j % 32 == 0) ? 127.0f : (float)((int)(rng() % 255) - 127); break;
                case 6: ap[j] = (j % 32 == 5) ? -1e-38f : urand(-1e-37f, 1e-37f); break; // denormals
                default: ap[j] = urand(-1.f, 1.f) * (float)(1 << (rng() % 20)); break;
                }
            }
            activations_q8_32 x(ap, K), y(ap, K);
            x.quantize_scalar(ap);
            y.quantize_vec(ap);
            if (std::memcmp(x.qs.data(), y.qs.data(), K) || std::memcmp(x.d.data(), y.d.data(), 4 * (K / 32)) ||
                std::memcmp(x.sum.data(), y.sum.data(), 4 * (K / 32))) {
                if (bad4++ < 5) printf("quantize mismatch rep %d K %d\n", rep, K);
            }
            // interleave: vector (g_ppc_qact) vs scalar reference
            y.interleave();
            const int nb4 = (K / 32) & ~3;
            for (int g = 0; g < nb4; g += 4)
                for (int j = 0; j < 8; ++j)
                    for (int b = 0; b < 4; ++b)
                        if (std::memcmp(y.qsi.data() + (size_t)g * 32 + j * 16 + b * 4,
                                        y.qs.data() + (size_t)(g + b) * 32 + j * 4, 4)) bad4++;
            checked += K;
        }
        printf("vector activation quantize/interleave vs scalar: %ld values, %d mismatches  %s\n", checked, bad4, bad4 ? "FAIL" : "OK");
        if (bad4) fails++;
    }
    printf("QACT=%d\n", g_ppc_qact);
    printf("Q32R=%d\n", g_ppc_q32r);
    printf("Q32I=%d\n", g_ppc_q32i);
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}
