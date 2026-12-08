// G5 microbenchmark: cycles per weight block for the prefill kernels with all
// data L1-resident (single thread), to see whether they are compute-bound and
// against what. Build on the G5 (see job 025):
//   g++-mp-16 -m64 -std=c++20 -O3 -maltivec -DUSE_ALTIVEC -DFORGE_ARCH_PPC \
//     -Isrc -Isrc/operators -Iinclude -I/opt/local/include/LegacySupport \
//     g5/tests/bench_kernels.cpp src/core/host_mem_pool.cpp -L/opt/local/lib -lMacportsLegacySupport
// Reports ns and 2.3 GHz cycles per (block x 4 rows) = 1024 MACs, and the
// vmsummbm-bound floor (64 vmsummbm per 1024 MACs).
#include "operators/cpu/arch/ppc64/kernels.h"
#include <sys/time.h>
#include <cstdio>
#include <random>
#include <vector>
#include <type_traits>
using namespace forge::cpu;

static double now() { timeval t; gettimeofday(&t, nullptr); return t.tv_sec + t.tv_usec * 1e-6; }
static std::mt19937 rng(1);
static volatile float sink;
template <typename V> static float lane0(V v) {  // vec_extract differs on Darwin GCC
    union { V v; typename std::remove_reference<decltype(v[0])>::type e[16 / sizeof(v[0])]; } u;
    u.v = v;
    return (float)u.e[0];
}

template <typename F>
static void report(const char* name, F f, double units_per_call) {
    f();  // warm
    int reps = 1;
    double t0 = now(), t;
    for (;;) { for (int r = 0; r < reps; ++r) f(); t = now() - t0; if (t > 0.5) break; reps *= 2; t0 = now(); }
    const double ns = t * 1e9 / (reps * units_per_call);
    printf("%-34s %8.1f ns  %7.1f cyc / 1024 MAC  (%.2f MAC/cyc)\n", name, ns, ns * 2.3, 1024.0 / (ns * 2.3));
}

int main() {
    // ---- vmsummbm throughput floor: 8 independent chains, operands in registers
    {
        __vector signed char a = vec_splats((signed char)1);
        __vector unsigned char b = vec_splats((unsigned char)2);
        auto f = [&]() {
            __vector signed int s0 = vec_splats(0), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
            for (int i = 0; i < 1024; ++i) {
                s0 = vec_msum(a, b, s0); s1 = vec_msum(a, b, s1); s2 = vec_msum(a, b, s2); s3 = vec_msum(a, b, s3);
                s4 = vec_msum(a, b, s4); s5 = vec_msum(a, b, s5); s6 = vec_msum(a, b, s6); s7 = vec_msum(a, b, s7);
                __asm__ volatile("" : "+v"(s0), "+v"(s1), "+v"(s2), "+v"(s3), "+v"(s4), "+v"(s5), "+v"(s6), "+v"(s7));
            }
            __vector signed int t = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
            sink = lane0(t);
        };
        report("vmsummbm x8 chains (reg only)", f, 1024 * 8 / 64.0);
    }
    // ---- msum with aligned loads of both operands from L1 (16 KB)
    {
        std::vector<int8_t> A(16384 + 16), B(16384 + 16);
        for (auto& x : A) x = rng(); for (auto& x : B) x = rng();
        const int8_t* pa = A.data() + ((16 - ((uintptr_t)A.data() & 15)) & 15);
        const uint8_t* pb = (const uint8_t*)B.data() + ((16 - ((uintptr_t)B.data() & 15)) & 15);
        auto f = [&]() {
            __vector signed int s0 = vec_splats(0), s1 = s0, s2 = s0, s3 = s0;
            for (int i = 0; i < 16384; i += 64) {
                s0 = vec_msum(vec_ld(i, pa), vec_ld(i, pb), s0);
                s1 = vec_msum(vec_ld(i + 16, pa), vec_ld(i + 16, pb), s1);
                s2 = vec_msum(vec_ld(i + 32, pa), vec_ld(i + 32, pb), s2);
                s3 = vec_msum(vec_ld(i + 48, pa), vec_ld(i + 48, pb), s3);
            }
            sink = lane0(s0 + s1 + s2 + s3);
        };
        report("vmsummbm + 2 lvx each (L1)", f, 16384 / 1024.0);
    }
    // ---- K-quant blocks: 32 weight rows x 4 blocks, 4 activation rows (L1-resident)
    const int NR = 32, NB = 4, K = 256 * NB;
    std::vector<float> act(4 * K);
    for (auto& x : act) x = std::uniform_real_distribution<float>(-2, 2)(rng);
    const activations_q8_K q8(act.data(), 4, K);
    auto bench_kq = [&](const char* name, int BB, int d_off, auto block_x4, auto block_one, auto block_x4i) {
        std::vector<uint8_t> wbuf((size_t)NR * NB * BB + 32);
        uint8_t* w = wbuf.data() + ((16 - ((uintptr_t)wbuf.data() & 15)) & 15);
        for (size_t i = 0; i < (size_t)NR * NB * BB; ++i) w[i] = rng();
        for (int b = 0; b < NR * NB; ++b) { w[(size_t)b * BB + d_off] = 0x1c; w[(size_t)b * BB + d_off + 1] = 0x00; }
        auto fx4 = [&]() {
            __vector float acc[4] = {vec_splats(0.f), vec_splats(0.f), vec_splats(0.f), vec_splats(0.f)};
            for (int n = 0; n < NR; ++n)
                for (int i = 0; i < NB; ++i) {
                    const int8_t* qq[4] = {q8.q(0, i), q8.q(1, i), q8.q(2, i), q8.q(3, i)};
                    const int16_t* bb[4] = {q8.bs(0, i), q8.bs(1, i), q8.bs(2, i), q8.bs(3, i)};
                    const float* dd[4] = {&q8.d[i], &q8.d[NB + i], &q8.d[2 * NB + i], &q8.d[3 * NB + i]};
                    block_x4(w + ((size_t)n * NB + i) * BB, qq, bb, dd, acc);
                }
            sink = lane0(acc[0] + acc[1] + acc[2] + acc[3]);
        };
        auto f1 = [&]() {
            __vector float acc = vec_splats(0.f);
            for (int n = 0; n < NR; ++n)
                for (int m = 0; m < 4; ++m)
                    for (int i = 0; i < NB; ++i)
                        acc = vec_madd(block_one(w + ((size_t)n * NB + i) * BB, q8.q(m, i), q8.bs(m, i)),
                                       ppc_splat_f32_at(&q8.d[m * NB + i]), acc);
            sink = lane0(acc);
        };
        auto fx4i = [&]() {
            __vector float acc[4] = {vec_splats(0.f), vec_splats(0.f), vec_splats(0.f), vec_splats(0.f)};
            for (int n = 0; n < NR; ++n)
                for (int i = 0; i < NB; ++i) {
                    const int8_t* qq[4] = {q8.q(0, i), q8.q(1, i), q8.q(2, i), q8.q(3, i)};
                    const int16_t* bb[4] = {q8.bs(0, i), q8.bs(1, i), q8.bs(2, i), q8.bs(3, i)};
                    const float* dd[4] = {q8.scale4(0, i), q8.scale4(1, i), q8.scale4(2, i), q8.scale4(3, i)};
                    block_x4i(w + ((size_t)n * NB + i) * BB, qq, bb, dd, acc);
                }
            sink = lane0(acc[0] + acc[1] + acc[2] + acc[3]);
        };
        char lbl[64];
        snprintf(lbl, sizeof lbl, "%s x4i (int epilogue)", name); report(lbl, fx4i, NR * NB);
        snprintf(lbl, sizeof lbl, "%s x4 kernel", name); report(lbl, fx4, NR * NB);
        snprintf(lbl, sizeof lbl, "%s per-row kernel x4", name); report(lbl, f1, NR * NB);
    };
    bench_kq("q4_K/A", 144, 0, q4_K_block_x4<true>, q4_K_block_vepi<true>, q4_K_block_x4i<true>);
    bench_kq("q4_K/U", 144, 0, q4_K_block_x4<false>, q4_K_block_vepi<false>, q4_K_block_x4i<false>);
    bench_kq("q5_K/A", 176, 0, q5_K_block_x4<true>, q5_K_block_vepi<true>, q5_K_block_x4i<true>);
    bench_kq("q6_K", 210, 208, q6_K_block_x4, q6_K_block_vepi, q6_K_block_x4i);
    // ---- Q8_0: 32 rows x 32 blocks (1024 elements), 4 activation rows
    {
        const int KQ = 1024, nb = KQ / 32, BB = 34;
        std::vector<float> a2(4 * KQ);
        for (auto& x : a2) x = std::uniform_real_distribution<float>(-2, 2)(rng);
        activations_q8_32 r0(a2.data(), KQ), r1(a2.data() + KQ, KQ), r2(a2.data() + 2 * KQ, KQ), r3(a2.data() + 3 * KQ, KQ);
        const activations_q8_32* qq[4] = {&r0, &r1, &r2, &r3};
        std::vector<uint8_t> w((size_t)NR * nb * BB);
        for (auto& x : w) x = rng();
        for (int b = 0; b < NR * nb; ++b) { w[(size_t)b * BB] = 0x1c; w[(size_t)b * BB + 1] = 0; }
        auto f = [&]() {
            float r[4], s = 0;
            for (int n = 0; n < NR; ++n) {
                __vector float a0[4] = {vec_splats(0.f), vec_splats(0.f), vec_splats(0.f), vec_splats(0.f)};
                __vector float a1[4] = {a0[0], a0[1], a0[2], a0[3]};
                dot_q8_0_x4_range(w.data() + (size_t)n * nb * BB, qq, 0, nb, a0, a1);
                dot_q8_0_x4_finish(w.data() + (size_t)n * nb * BB, qq, a0, a1, r);
                s += r[0];
            }
            sink = s;
        };
        // units: 1024 MACs = 8 Q8_0 blocks x 4 rows
        report("q8_0 x4 range kernel", f, NR * nb / 8.0);
        r0.interleave(); r1.interleave(); r2.interleave(); r3.interleave();
        auto fi = [&]() {
            float r[4], s = 0;
            for (int n = 0; n < NR; ++n) {
                __vector float a0[4] = {vec_splats(0.f), vec_splats(0.f), vec_splats(0.f), vec_splats(0.f)};
                __vector float a1[4] = {a0[0], a0[1], a0[2], a0[3]};
                dot_q8_0_x4i_range(w.data() + (size_t)n * nb * BB, qq, 0, nb, a0, a1);
                dot_q8_0_x4_finish(w.data() + (size_t)n * nb * BB, qq, a0, a1, r);
                s += r[0];
            }
            sink = s;
        };
        report("q8_0 x4i range (interleaved)", fi, NR * nb / 8.0);
        auto f22 = [&]() {
            float s = 0;
            for (int n = 0; n + 1 < NR; n += 2)
                for (int p = 0; p < 4; p += 2) {
                    __vector float a0[4] = {vec_splats(0.f), vec_splats(0.f), vec_splats(0.f), vec_splats(0.f)};
                    __vector float a1[4] = {a0[0], a0[1], a0[2], a0[3]};
                    dot_q32_w2a2i_range<34, 7, q8_0_body>(w.data() + (size_t)n * nb * BB,
                                                          w.data() + (size_t)(n + 1) * nb * BB,
                                                          qq + p, 0, nb, a0, a1);
                    s += lane0(a0[0] + a0[3]);
                }
            sink = s;
        };
        report("q8_0 w2a2i range (interleaved)", f22, NR * nb / 8.0);
        size_t rr = 0;
        const uint8_t* wr = q8_0_q32r_get(w.data(), KQ, NR, &rr);
        if (wr) {
            auto fr = [&]() {
                float r[4], s = 0;
                for (int n = 0; n < NR; ++n) {
                    __vector float a0[4] = {vec_splats(0.f), vec_splats(0.f), vec_splats(0.f), vec_splats(0.f)};
                    __vector float a1[4] = {a0[0], a0[1], a0[2], a0[3]};
                    dot_q8_0_x4r_range(wr + (size_t)n * rr, qq, 0, nb, a0, a1);
                    dot_q8_0_x4_finish(w.data() + (size_t)n * nb * BB, qq, a0, a1, r);
                    s += r[0];
                }
                sink = s;
            };
            report("q8_0 x4r range (repacked)", fr, NR * nb / 8.0);
            auto f24 = [&]() {
                float s = 0;
                for (int n = 0; n + 1 < NR; n += 2) {
                    __vector float a0[8], a1[8];
                    for (int k = 0; k < 8; ++k) a0[k] = a1[k] = vec_splats(0.f);
                    dot_q32_w2x4r_range<34, 7>(wr + (size_t)n * rr, wr + (size_t)(n + 1) * rr, qq, 0, nb, a0, a1);
                    // sink every accumulator, or the compiler drops the unused rows' work
                    s += lane0((a0[0] + a0[1]) + (a0[2] + a0[3]) + (a0[4] + a0[5]) + (a0[6] + a0[7]));
                }
                sink = s;
            };
            report("q8_0 w2x4r range (repacked, 2 rows)", f24, NR * nb / 8.0);
        }
    }
    // ---- prefill attention GEMM: 64 x 64 x 64 fp32 (QK and PV tiles); MAC = fused multiply-add
    {
        std::vector<float> A(64 * 64 + 4), B(64 * 64 + 4), C(64 * 64 + 4);
        float* a = A.data() + ((4 - ((uintptr_t)A.data() >> 2)) & 3);
        float* b = B.data() + ((4 - ((uintptr_t)B.data() >> 2)) & 3);
        float* c = C.data() + ((4 - ((uintptr_t)C.data() >> 2)) & 3);
        for (int i = 0; i < 64 * 64; ++i) { a[i] = (float)(rng() % 7) * 0.1f; b[i] = (float)(rng() % 5) * 0.1f; c[i] = 0; }
        auto fg = [&]() { simd_gemm(c, a, b, 64, 64, 64); sink = c[5]; };
        report("attn simd_gemm 64x64x64 fp32", fg, 64.0 * 64 * 64 / 1024);
    }
    return 0;
}
