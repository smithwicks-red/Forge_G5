// Host-side check (big-endian ppc64 under qemu-ppc64 -cpu power7) of the
// latency-scheduled K-quant kernels: the AltiVec Q8_K quantizer against
// quantize_row_q8_K, and *_row1 / *_block_x4s bit for bit against the
// *_block_x4i kernels (which test_kquant_vepi checks against the scalar
// reference), plus row1 against the scalar reference within tolerance.
#include "operators/cpu/arch/ppc64/gemm.h"
#include <cmath>
#include <cstdio>
#include <random>
using namespace forge::cpu;
static std::mt19937 rng(4242);
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

static int test_quantizer() {
    int bad = 0, n = 0;
    for (int K : {256, 512, 2560, 2560 + 32}) for (int t = 0; t < 60; ++t) {
        std::vector<float> a(K + 1);
        float* p = a.data() + (t & 1);
        const float s = std::pow(10.0f, urand(-8, 6));
        for (int i = 0; i < K; ++i) p[i] = s * urand(-1, 1) * (rng() % 50 == 0 ? 8.0f : 1.0f);
        if (t % 6 == 1) for (int i = 0; i < 256; ++i) p[i] = 0.0f;           // zero block
        if (t % 6 == 2) for (int i = 0; i < 256; ++i) p[i] = (rng() & 1) ? s : -s;  // +-amax ties
        if (t % 6 == 3) for (int i = 0; i < 256; ++i) p[i] *= 1e-38f;        // denormals
        if (t % 6 == 4) for (int i = 0; i < 256; ++i) p[i] = (float)((int)(rng() % 255) - 127) * 0.5f;  // halves
        activations_q8_K v(p, 1, K);
        const int nb = (K + 255) / 256;
        std::vector<block_q8_K> r(nb);
        quantize_row_q8_K(p, r.data(), K);
        for (int i = 0; i < nb; ++i, ++n) {
            bool ok = !std::memcmp(v.q(0, i), r[i].qs, 256) && !std::memcmp(v.bs(0, i), r[i].bsums, 32) &&
                      !std::memcmp(&v.d[i], &r[i].d, 4);
            for (int l = 0; l < 4; ++l) ok = ok && !std::memcmp(v.scale4(0, i) + l, &r[i].d, 4);
            for (int k = 0; k < 8; ++k)
                ok = ok && v.bs8(0, i)[(k & 3) * 2 + (k >> 2)] == r[i].bsums[2 * k] + r[i].bsums[2 * k + 1];
            if (!ok && bad++ < 5) printf("quantizer mismatch K=%d t=%d block %d\n", K, t, i);
        }
    }
    printf("q8_K quantizer: %d / %d blocks differ  %s\n", bad, n, bad ? "FAIL" : "OK");
    return bad != 0;
}

struct Fmt { const char* name; int BB, d_off, dmin_off, mis; KQuantRow1 row1; KQuantBlockX4 x4i, x4s; bool s8; KQuantBlockDot ref; };

int main() {
    int fails = test_quantizer();
    const Fmt F[] = {
        {"q4_K/A", 144, 0, 2, 0, q4_K_row1<true>, q4_K_block_x4i<true>, q4_K_block_x4s<true>, true, dot_q4_K_block_ppc},
        {"q4_K/U", 144, 0, 2, 6, q4_K_row1<false>, q4_K_block_x4i<false>, q4_K_block_x4s<false>, true, dot_q4_K_block_ppc},
        {"q5_K/A", 176, 0, 2, 0, q5_K_row1<true>, q5_K_block_x4i<true>, q5_K_block_x4s<true>, true, dot_q5_K_block_ppc},
        {"q5_K/U", 176, 0, 2, 10, q5_K_row1<false>, q5_K_block_x4i<false>, q5_K_block_x4s<false>, true, dot_q5_K_block_ppc},
        {"q6_K/0", 210, 208, -1, 0, q6_K_row1, q6_K_block_x4i, q6_K_block_x4s, false, dot_q6_K_block_ppc},
        {"q6_K/2", 210, 208, -1, 2, q6_K_row1, q6_K_block_x4i, q6_K_block_x4s, false, dot_q6_K_block_ppc},
    };
    for (const Fmt& f : F) {
        int bad1 = 0, bad4 = 0, n = 0;
        double worst = 0, rms = 0;
        for (int t = 0; t < 400; ++t) {
            const int nb = 1 + t % 11, K = nb * 256;
            std::vector<float> a((size_t)4 * K);
            const bool sat = t % 10 == 9;  // extreme: all |q| = 127, all weight bits set
            for (auto& x : a) x = sat ? 1.0f : urand(-3, 3);
            if (sat) a[0] = 1.0f;
            activations_q8_K q8(a.data(), 4, K);
            std::vector<uint8_t> w((size_t)nb * f.BB + 48);
            uint8_t* x = w.data() + ((16 - ((uintptr_t)w.data() & 15)) & 15) + f.mis;
            for (int i = 0; i < nb * f.BB; ++i) x[i] = sat ? 0xff : rng();
            for (int b = 0; b < nb; ++b) {
                uint16_t h = (uint16_t)(rng() % 0x3000), h2 = (uint16_t)((rng() % 0x3000) | 0x8000);
                std::memcpy(x + (size_t)b * f.BB + f.d_off, &h, 2);
                if (f.dmin_off >= 0) std::memcpy(x + (size_t)b * f.BB + f.dmin_off, &h2, 2);
            }
            __vector float ai[4], as[4];
            for (int r = 0; r < 4; ++r) ai[r] = as[r] = vec_splats(0.0f);
            double ref = 0;
            for (int i = 0; i < nb; ++i) {
                const int8_t* qq[4]; const int16_t *b16[4], *b8[4]; const float* d4[4];
                for (int r = 0; r < 4; ++r) { qq[r] = q8.q(r, i); b16[r] = q8.bs(r, i); b8[r] = q8.bs8(r, i); d4[r] = q8.scale4(r, i); }
                f.x4i(x + (size_t)i * f.BB, qq, b16, d4, ai);
                f.x4s(x + (size_t)i * f.BB, qq, f.s8 ? b8 : b16, d4, as);
                ref += q8.scale(0, i) * f.ref(x + (size_t)i * f.BB, q8.q(0, i), q8.bs(0, i));
            }
            for (int r = 0; r < 4; ++r, ++n) {
                bad4 += std::memcmp(&ai[r], &as[r], 16) != 0;
                float r1;
                f.row1(x, q8.q(r, 0), q8.bs(r, 0), q8.bs8(r, 0), q8.scale4(r, 0), nb, t & 1 ? 768 : 0, &r1);
                const float e = ppc_hsum_f32(ai[r]);
                bad1 += std::memcmp(&r1, &e, 4) != 0;
                if (r == 0) { worst = std::max(worst, std::fabs(r1 - ref)); rms += ref * ref; }
            }
        }
        const double rel = worst / std::sqrt(rms / 400);
        const bool ok = !bad1 && !bad4 && rel < 2e-5;
        printf("%s: row1 vs x4i %d, x4s vs x4i %d of %d differ; row1 vs scalar %.1e  %s\n", f.name, bad1, bad4, n, rel, ok ? "OK" : "FAIL");
        fails += !ok;
    }
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}
