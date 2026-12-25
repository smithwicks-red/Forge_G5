// CPU + card split against an exact (double) reference, one share per run:
//   FORGE_GPU=1 FORGE_GPU_SHARE=55 FORGE_GPU_HEAD=55 ./test_gpu_split
// Prints the CPU path's own error next to the split's, for scale.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "forge/g5_gpu.h"
#include "forge/operators.h"
using namespace forge;

static std::mt19937 rng(1);
#ifdef __AVX2__
constexpr int kTop = 63;  // Forge's AVX2 kernel saturates on larger random weights
#else
constexpr int kTop = 127;
#endif
static TensorPtr q8(int N, int K) {
    auto t = std::make_shared<Tensor>(DataType::Q8_0, std::vector<int64_t>{N, K}, DeviceType::CPU);
    auto* p = static_cast<unsigned char*>(t->data());
    for (long i = 0; i < static_cast<long>(N) * (K / 32); i++, p += 34) {
        const uint16_t d = static_cast<uint16_t>(0x1000 + rng() % 0x400);  // ~0.0005..0.001
        std::memcpy(p, &d, 2);
        for (int j = 0; j < 32; j++) p[2 + j] = static_cast<unsigned char>(static_cast<int>(rng() % (2 * kTop + 1)) - kTop);
    }
    return t;
}
static std::vector<double> exact(const TensorPtr& w, const std::vector<double>& x) {
    const int N = w->shape()[0], K = w->shape()[1];
    std::vector<double> y(N);
    const auto* p = static_cast<const unsigned char*>(w->data());
    for (int n = 0; n < N; n++)
        for (int b = 0; b < K / 32; b++, p += 34) {
            uint16_t d;
            std::memcpy(&d, p, 2);
            double a = 0;
            for (int j = 0; j < 32; j++) a += static_cast<signed char>(p[2 + j]) * x[b * 32 + j];
            y[n] += a * std::ldexp(1.0 + (d & 1023) / 1024.0, (d >> 10) - 15);
        }
    return y;
}
static double err(const TensorPtr& a, const std::vector<double>& r) {
    double e = 0, s = 0;
    const float* p = static_cast<const float*>(a->data());
    for (size_t i = 0; i < r.size(); i++) e += (p[i] - r[i]) * (p[i] - r[i]), s += r[i] * r[i];
    return std::sqrt(e / s);
}
int main(int argc, char**) {
    const bool small = argc > 1;  // any argument: tiny layers, for emulated runs
    using Dims = std::vector<std::array<int, 3>>;
    int bad = 0;
    auto check = [&](const char* n, double cpu, double split) {
        const bool ok = split <= cpu * 1.05;
        std::printf("%-8s error vs exact: cpu %.2e  split %.2e  %s\n", n, cpu, split, ok ? "ok" : "BAD");
        bad += !ok;
    };
    for (auto dims : small ? Dims{{128, 256, 512}, {192, 512, 1000}, {64, 8960, 512}} : Dims{{896, 4864, 20000}, {1024, 2560, 20000}}) {
        const int D = dims[0], F = dims[1];
        auto g = q8(F, D), u = q8(F, D), d = q8(D, F), h = q8(dims[2], D);
        auto x = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, D}, DeviceType::CPU);
        std::vector<double> xd(D);
        std::normal_distribution<float> nd;
        for (int i = 0; i < D; i++) xd[i] = static_cast<float*>(x->data())[i] = nd(rng);
        auto eg = exact(g, xd), eu = exact(u, xd);
        for (int i = 0; i < F; i++) eg[i] = eg[i] / (1 + std::exp(-eg[i])) * eu[i];
        auto ey = exact(d, eg), eh = exact(h, xd);
        auto cpu = ops::matmul_transB(ops::silu_multiply(ops::matmul_transB(x, g), ops::matmul_transB(x, u)), d);
        auto sh = g5gpu::head(x, h), sy = g5gpu::ffn(x, g, u, d);
        if (!sh || !sy) { std::puts("not placed on the card"); return 2; }
        check("ffn", err(cpu, ey), err(sy, ey));
        check("head", err(ops::matmul_transB(x, h), eh), err(sh, eh));

        // Another model's weights at the address of an unloaded one must not get
        // the old answer.
        std::vector<char> room(h->nbytes());
        auto at = [&] { return std::make_shared<Tensor>(Tensor::from_buffer(room.data(), DataType::Q8_0, h->shape())); };
        std::memcpy(room.data(), q8(dims[2], D)->data(), room.size());
        auto old = at();
        if (!g5gpu::head(x, old)) { std::puts("not placed on the card"); return 2; }
        old.reset();
        std::memcpy(room.data(), h->data(), room.size());
        auto fresh = at();
        check("reused", err(ops::matmul_transB(x, h), eh), err(g5gpu::head(x, fresh), eh));
    }
    std::puts(bad ? "FAILED" : "all ok");
    return bad;
}
