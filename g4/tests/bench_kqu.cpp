// Where does K-quant prompt reading spend its time on a real G4? Times each part
// of the Q4_K path with everything in the L1, then in the L2, in cycles per
// block of 256 weights x 4 rows (1024 multiply-adds).
//   bench_kqu [clock in MHz]
#include "operators/cpu/arch/ppc64/kernels.h"
#include <sys/time.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace forge::cpu;
static double now() { timeval t; gettimeofday(&t, nullptr); return t.tv_sec + t.tv_usec * 1e-6; }
template <typename F> static double secs(F f) {
    f();
    for (int reps = 1;; reps *= 2) {
        const double t0 = now();
        for (int r = 0; r < reps; ++r) f();
        const double t = now() - t0;
        if (t > 0.25) return t / reps;
    }
}
static volatile float sink;
int main(int argc, char** argv) {
    const double hz = (argc > 1 ? std::atof(argv[1]) : 1667) * 1e6;
    std::mt19937 rng(1);
    const int K = 2048, N = 224, MM = 128, nb = 8;
    scratch_vec<uint8_t> w((size_t)N * nb * 210 + 64);
    for (auto& x : w) x = rng();
    auto scales = [&](int bb, std::vector<int> at) {
        for (int b = 0; b < N * nb; ++b) for (int o : at) { uint16_t v = 0x1a00 + rng() % 0x400; std::memcpy(&w[(size_t)b * bb + o], &v, 2); }
    };
    std::vector<float> a((size_t)MM * K), out((size_t)MM * N);
    for (auto& x : a) x = std::normal_distribution<float>(0, 1)(rng);
    auto rep = [&](const char* s, double t, double blocks) { printf("%-46s %7.1f cycles\n", s, t * hz / blocks); fflush(stdout); };
    typedef kqu45<false> F;
    scales(144, {0, 2});
    scratch_vec<F::block> tile(256);
    scratch_vec<uint8_t> pan((size_t)64 * KQU_PANEL);
    for (auto& x : pan) x = 1;
    kq_vf acc[4 * 32];
    for (auto& x : acc) x = vec_splats(0.0f);
    for (int i = 0; i < 256; ++i) F::unpack(&w[(size_t)i * 144], &tile[i]);
    for (int cb : {1, 2, 4, 8, 16})
        for (int nw : {1, 4, 8, 12, 16, 32}) {
            if (cb * nw > 256) continue;
            char s[80]; snprintf(s, sizeof s, "run  %2d blocks x %2d rows (%5.1f KB)", cb, nw, (cb * nw * sizeof(F::block) + cb * KQU_PANEL) / 1024.0);
            rep(s, secs([&] { for (int k = 0; k < 16; ++k) for (int n = 0; n < nw; ++n) F::run(&tile[(size_t)n * cb], pan.data(), cb, acc + 4 * (n & 31)); }), 16.0 * cb * nw);
        }
    for (int cb : {2, 4, 8})
        for (int nw : {2, 4, 8, 12, 16}) {
            char s[80]; snprintf(s, sizeof s, "run2 %2d blocks x %2d rows (%5.1f KB)", cb, nw, (cb * nw * sizeof(F::block) + cb * KQU_PANEL) / 1024.0);
            rep(s, secs([&] { for (int k = 0; k < 16; ++k) for (int n = 0; n < nw; n += 2) F::run2(&tile[(size_t)n * cb], cb, pan.data(), cb, acc + 4 * n, pan.data(), 0); }), 16.0 * cb * nw);
        }
    rep("unpack, from L1", secs([&] { for (int i = 0; i < 32; ++i) F::unpack(&w[(size_t)i * 144], &tile[i]); }), 32);
    rep("unpack, 256 blocks", secs([&] { for (int i = 0; i < 256; ++i) F::unpack(&w[(size_t)i * 144], &tile[i]); }), 256);
    for (int M : {4, 32, 128}) {
        char s[80];
        const double tq = secs([&] { activations_q8_K q(a.data(), M, K); sink = q.d[0]; });
        snprintf(s, sizeof s, "quantize activations, %d rows (per block x 4)", M);
        rep(s, tq, (double)M / 4 * nb);
        const activations_q8_K q(a.data(), M, K);
        if (M >= 8) { snprintf(s, sizeof s, "kqu_tiled, %d rows", M);
            rep(s, secs([&] { kqu_tiled<F>(q, w.data(), out.data(), M, N); }), (double)M / 4 * nb * N); }
        snprintf(s, sizeof s, "x4s kernel path, %d rows", M);
        rep(s, secs([&] { kq_tiled<q4_K_block_vepi<true>, q4_K_block_x4s<true>, true, true, q4_K_row1<true>>(q, w.data(), out.data(), M, N, 144); }), (double)M / 4 * nb * N);
        snprintf(s, sizeof s, "whole matmul, %d rows x %d", M, N);
        rep(s, secs([&] { gemm_q4_K_vsx(a.data(), w.data(), out.data(), M, K, N); }), (double)M / 4 * nb * N);
    }
    // One instruction mix at a time, all in registers or the L1.
    {
        const kq_vuc u = vec_splats((unsigned char)3);
        const signed char* p = reinterpret_cast<const signed char*>(pan.data());
        rep("8 vmsummbm chains, registers only (per 64)", secs([&] {
            kq_vsi s[8]; for (auto& x : s) x = vec_splats(0);
            kq_vsi s0 = s[0], s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0; const kq_vsc v = vec_ld(0, p);
            for (int i = 0; i < 512; ++i) {
                s0 = vec_msum(v, u, s0); s1 = vec_msum(v, u, s1); s2 = vec_msum(v, u, s2); s3 = vec_msum(v, u, s3);
                s4 = vec_msum(v, u, s4); s5 = vec_msum(v, u, s5); s6 = vec_msum(v, u, s6); s7 = vec_msum(v, u, s7);
                __asm__ volatile("" : "+v"(s0), "+v"(s1), "+v"(s2), "+v"(s3), "+v"(s4), "+v"(s5), "+v"(s6), "+v"(s7));
            }
            kq_vf r = vec_ctf(vec_add(vec_add(vec_add(s0, s1), vec_add(s2, s3)), vec_add(vec_add(s4, s5), vec_add(s6, s7))), 0); vec_st(r, 0, (float*)acc);
        }), 512.0 * 8 / 64);
        rep("64 lvx from L1", secs([&] {
            kq_vsc x = vec_ld(0, p);
            for (int i = 0; i < 16; ++i) for (int o = 0; o < 1024; o += 64) {
                kq_vsc a0 = vec_ld(o, p), a1 = vec_ld(o + 16, p), a2 = vec_ld(o + 32, p), a3 = vec_ld(o + 48, p);
                __asm__ volatile("" : : "v"(a0), "v"(a1), "v"(a2), "v"(a3)); x = a0;
            }
            vec_st((kq_vf)x, 0, (float*)acc);
        }), 16);
    }
    return 0;
}
