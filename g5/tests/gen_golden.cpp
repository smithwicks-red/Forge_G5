// x86 host tool: golden vectors for the low-bit GGUF formats, made with llama.cpp's
// own ggml (quantizer, dequantizer, vec_dot). Output is little-endian like a GGUF.
// Build against ggml, run: gen_golden out.bin ; checked by test_lowbit.cpp (ppc64/qemu).
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
static uint16_t f2h(float f) { return ggml_fp32_to_fp16(f); }
int main(int argc, char** argv) {
    ggml_cpu_init();
    FILE* f = fopen(argv[1], "wb");
    std::mt19937 rng(1234);
    std::normal_distribution<float> G(0, 1);
    struct T { ggml_type t; const char* name; int d_off, d2_off; };
    T types[] = {{GGML_TYPE_Q2_K, "Q2_K", 80, 82}, {GGML_TYPE_Q3_K, "Q3_K", 108, -1},
        {GGML_TYPE_IQ1_S, "IQ1_S", 0, -1}, {GGML_TYPE_IQ1_M, "IQ1_M", -1, -1},
        {GGML_TYPE_IQ2_XXS, "IQ2_XXS", 0, -1}, {GGML_TYPE_IQ2_XS, "IQ2_XS", 0, -1},
        {GGML_TYPE_IQ2_S, "IQ2_S", 0, -1}, {GGML_TYPE_IQ3_XXS, "IQ3_XXS", 0, -1},
        {GGML_TYPE_IQ3_S, "IQ3_S", 0, -1}, {GGML_TYPE_IQ4_NL, "IQ4_NL", 0, -1},
        {GGML_TYPE_IQ4_XS, "IQ4_XS", 0, -1}};
    const int K = 1024, N = 40, M = 6;
    for (auto& t : types) {
        ggml_quantize_init(t.t);
        const size_t rb = ggml_row_size(t.t, K);
        const auto* tr = ggml_get_type_traits(t.t);
        const auto* tc = ggml_get_type_traits_cpu(t.t);
        const auto* tv = ggml_get_type_traits_cpu(tc->vec_dot_type);
        for (int mode = 0; mode < 2; ++mode) {  // 0 = ggml-quantized weights, 1 = random bits
            std::vector<uint8_t> q(rb * N);
            if (mode == 0) {
                std::vector<float> w((size_t)N * K), im(K);
                for (int n = 0; n < N; ++n) {
                    for (int k = 0; k < K; ++k) w[(size_t)n * K + k] = n == 3 ? 0.f : 0.02f * G(rng) * (1 + (k / 64) % 5);
                }
                for (auto& x : im) x = 0.1f + std::fabs(G(rng));
                ggml_quantize_chunk(t.t, w.data(), q.data(), 0, N, K, im.data());
            } else {
                for (auto& b : q) b = rng();
                const int bb = ggml_type_size(t.t), nb = q.size() / bb;
                for (int b = 0; b < nb; ++b) {
                    uint16_t h = f2h(1e-3f * (1 + (b % 7)) * (b % 5 == 4 ? -1 : 1));
                    if (t.d_off >= 0) memcpy(&q[(size_t)b * bb + t.d_off], &h, 2);
                    if (t.t == GGML_TYPE_IQ1_M)  // d is spread over the top nibbles of sc[0..3]
                        for (int i = 0; i < 4; ++i) {
                            uint8_t* p = &q[(size_t)b * bb + 48 + 2 * i + 1];
                            *p = (*p & 0x0f) | (((h >> (4 * i)) & 15) << 4);
                        }
                    if (t.d2_off >= 0) memcpy(&q[(size_t)b * bb + t.d2_off], &h, 2);
                }
            }
            std::vector<float> dq((size_t)N * K), a((size_t)M * K), dots((size_t)M * N);
            for (int n = 0; n < N; ++n) tr->to_float(&q[n * rb], &dq[(size_t)n * K], K);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k)
                    a[(size_t)m * K + k] = m == 1 ? ((rng() & 1) ? 3.f : -3.f)      // all |q8| = 127
                                         : m == 2 && k < 256 ? 0.f : G(rng) * (1 + k % 3);
            for (int m = 0; m < M; ++m) {
                std::vector<uint8_t> qa(ggml_row_size(tc->vec_dot_type, K));
                tv->from_float(&a[(size_t)m * K], qa.data(), K);
                for (int n = 0; n < N; ++n)
                    tc->vec_dot(K, &dots[(size_t)m * N + n], 0, &q[n * rb], 0, qa.data(), 0, 1);
            }
            char name[16] = {}; snprintf(name, 16, "%s", t.name);
            int32_t h[6] = {(int32_t)t.t, mode, M, K, N, (int32_t)rb};
            fwrite(name, 1, 16, f); fwrite(h, 4, 6, f);
            fwrite(q.data(), 1, q.size(), f); fwrite(dq.data(), 4, dq.size(), f);
            fwrite(a.data(), 4, a.size(), f); fwrite(dots.data(), 4, dots.size(), f);
            double nan = 0; for (float x : dots) nan += !std::isfinite(x);
            printf("%s mode %d rb %zu nonfinite %g\n", t.name, mode, rb, nan);
        }
    }
    fclose(f);
}
