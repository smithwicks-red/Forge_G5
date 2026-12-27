// On-G5 benchmark of whole weight operations (not single kernels): one row
// (decode) and 32 rows (prefill), weights in L2 and weights streamed from RAM,
// one and two threads, plus plain streaming reads for the bus limit. Uses the
// FORGE_PPC_* environment switches, so A/B runs need no rebuild.
//   g++-mp-16 -m64 -std=c++20 -O3 -mcpu=970 -maltivec -DUSE_ALTIVEC -DFORGE_ARCH_PPC \
//     -Isrc -Isrc/operators -Iinclude -I/opt/local/include/LegacySupport \
//     g5/tests/bench_ops.cpp src/core/host_mem_pool.cpp -L/opt/local/lib -lMacportsLegacySupport
//   ./bench_ops [seconds per measurement, default 0.4] [large size in MB, default 48]
//               [clock in MHz, default 2300] [most threads, default 2]
//               [format] [rows M] [ram|l2]: only that measurement, as one line
//               "GB/s <n> MAC/cycle <n>", for sweeps over the environment switches
// On a G4: build 32-bit with -mcpu=7450 and pass its clock and 1 thread.
#include "operators/cpu/arch/ppc64/kernels.h"
#include <sys/time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace forge::cpu;

static double now() { timeval t; gettimeofday(&t, nullptr); return t.tv_sec + t.tv_usec * 1e-6; }
static double secs = 0.4;
static std::mt19937 rng(1);

struct Buf {  // 128-byte aligned bytes
    std::vector<uint8_t> v;
    uint8_t* p;
    explicit Buf(size_t n) : v(n + 128), p(v.data() + ((128 - ((uintptr_t)v.data() & 127)) & 127)) {}
};

template <typename F>
static double time_call(F f) {
    f();
    int reps = 1;
    for (;;) {
        const double t0 = now();
        for (int r = 0; r < reps; ++r) f();
        const double t = now() - t0;
        if (t > secs) return t / reps;
        reps *= t > secs / 16 ? 2 : 8;
    }
}

// mode: 0 plain lvx, otherwise dcbt that many bytes ahead.
static float stream_read(const uint8_t* p, size_t n, int ahead) {
    __vector unsigned int a = vec_splats(0u), b = a, c = a, d = a;
    for (size_t i = 0; i + 128 <= n; i += 128) {
        if (ahead) __asm__ volatile("dcbt %0,%1" : : "b"(p + i), "r"((long)ahead));
        const unsigned int* q = reinterpret_cast<const unsigned int*>(p + i);
        a = vec_add(a, vec_add(vec_ld(0, q), vec_ld(64, q)));
        b = vec_add(b, vec_add(vec_ld(16, q), vec_ld(80, q)));
        c = vec_add(c, vec_add(vec_ld(32, q), vec_ld(96, q)));
        d = vec_add(d, vec_add(vec_ld(48, q), vec_ld(112, q)));
    }
    alignas(16) unsigned int r[4];
    vec_st(vec_add(vec_add(a, b), vec_add(c, d)), 0, r);
    return (float)r[0];
}
static volatile float sink;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 1) secs = std::atof(argv[1]);
    const size_t big_mb = argc > 2 ? std::atoi(argv[2]) : 48;
    const double hz = (argc > 3 ? std::atof(argv[3]) : 2300.0) * 1e6;
    const int max_th = argc > 4 ? std::atoi(argv[4]) : 2;
    const char* only = argc > 5 ? argv[5] : nullptr;
    const int only_m = argc > 6 ? std::atoi(argv[6]) : 1;
    const int only_big = argc > 7 && argv[7][0] == 'r';
    if (!only) printf("bench_ops: %d-bit, %.0f MHz, up to %d thread(s)\n", (int)sizeof(void*) * 8, hz * 1e-6, max_th);
    const int K = 2048, MMAX = 32;
    const size_t bytes = big_mb << 20;
    Buf w(bytes);
    for (size_t i = 0; i < bytes; i += 4) *reinterpret_cast<uint32_t*>(w.p + i) = rng() & 0x3b7f3b7fu;

    std::vector<float> a((size_t)MMAX * K);
    for (auto& x : a) x = std::uniform_real_distribution<float>(-2, 2)(rng);
    std::vector<float> out;

    for (int th = 1; !only && th <= max_th; ++th) {
        set_num_threads(th);
        for (int ahead : {0, 256, 768, 1536}) {
            const double t = time_call([&] {
                parallel_for_chunks(2, 1, [&](int i0, int i1) {
                    for (int i = i0; i < i1; ++i) sink = stream_read(w.p + i * (bytes / 2), bytes / 2, ahead);
                });
            });
            printf("read    %dT dcbt %-5d %6.2f GB/s\n", th, ahead, bytes / t * 1e-9);
        }
    }

    struct Op {
        const char* name;
        size_t row;  // bytes per weight row of K values
        void (*f)(const float*, const uint8_t*, float*, int, int, int);
    };
    const Op ops[] = {
        {"q8_0", (size_t)K / 32 * 34, gemv_q8_0_transB_vsx},
        {"q4_0", (size_t)K / 32 * 18, gemv_q4_0_transB_vsx},
        {"q4_K", (size_t)K / 256 * 144, gemm_q4_K_vsx},
        {"q5_K", (size_t)K / 256 * 176, gemm_q5_K_vsx},
        {"q6_K", (size_t)K / 256 * 210, gemm_q6_K_vsx},
        {"f32", (size_t)K * 4, [](const float* x, const uint8_t* b, float* o, int M, int k, int N) {
             gemm_dense_transB_ppc<PpcSrcF32>(x, reinterpret_cast<const float*>(b), o, M, k, N); }},
        {"f16", (size_t)K * 2, [](const float* x, const uint8_t* b, float* o, int M, int k, int N) {
             gemm_dense_transB_ppc<PpcSrcF16>(x, reinterpret_cast<const uint16_t*>(b), o, M, k, N); }},
        {"bf16", (size_t)K * 2, [](const float* x, const uint8_t* b, float* o, int M, int k, int N) {
             gemm_dense_transB_ppc<PpcSrcBF16>(x, reinterpret_cast<const uint16_t*>(b), o, M, k, N); }},
    };
    for (const Op& op : ops)
        for (int M : {1, 4, 32})
            for (int big = 0; big < 2; ++big) {
                if (only && (std::strcmp(op.name, only) || M != only_m || big != only_big)) continue;
                // 256 KB of weights per call stays in L2; the large case walks all of RAM's buffer.
                const int N = (int)((big ? bytes : (size_t)256 << 10) / op.row) & ~31;
                if (big && M == 32 && !only) continue;
                out.assign((size_t)M * N, 0.0f);
                for (int th = 1; th <= max_th; ++th) {
                    set_num_threads(th);
                    const double t = time_call([&] { op.f(a.data(), w.p, out.data(), M, K, N); });
                    if (only) {
                        printf("GB/s %.4f MAC/cycle %.3f\n", op.row * N / t * 1e-9, (double)M * K * N / (t * hz * th));
                        return 0;
                    }
                    printf("%-5s M%-3d %s %dT  %6.2f MAC/cycle/core  %6.2f GB/s weights\n", op.name, M,
                           big ? "RAM" : "L2 ", th, (double)M * K * N / (t * hz * th), op.row * N / t * 1e-9);
                }
            }

    // Qwen3.5 recurrent state: 16 heads of 128 x 128 floats, 16 tokens each.
    {
        const int n = 128, T = 16;
        Buf st((size_t)16 * n * n * 4);
        float* S = reinterpret_cast<float*>(st.p);
        for (int i = 0; i < 16 * n * n; ++i) S[i] = 0.01f;
        std::vector<float> q((size_t)T * n, 0.01f), k(q), v(q), o(q), g(T, -0.1f), b(T, 0.5f);
        const double t = time_call([&] {
            for (int h = 0; h < 16; ++h)
                gdn_head_run(S + h * n * n, n, T, q.data(), k.data(), n, v.data(), n, g.data(), b.data(),
                             1, o.data(), n, 1.0f, [](int, float*, const float*, const float*, float) {});
        });
        printf("gdn state update  1T  %6.2f cycles per 4 state values\n", t * hz / (16.0 * T * n * n / 4));
    }
    return 0;
}
