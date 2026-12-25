// Host-side check (big-endian ppc64 under qemu-ppc64 -cpu power7): the pieces
// behind the mixture-of-experts models.
//  - ops::gemv_multi (gemv_jobs.h) must equal one matmul_transB per job bit for
//    bit, for mixed formats, shapes, thread counts and shared or separate inputs
//  - ops::mla_latent_attention must match a double-precision reference, one
//    token and prompts, across the history block and token chunk edges
#include "cpu/common/thread_pool.h"
#include "cpu/gdn.h"
#include "cpu/simd.h"
#include "forge/operator_matmul.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace forge;
static std::mt19937 rng(11);
static int bad = 0;
static void check(const char* what, bool ok) {
    printf("%-52s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) bad++;
}
static TensorPtr rnd(int64_t r, int64_t c, float s) {
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{r, c}, DeviceType::CPU);
    std::normal_distribution<float> d(0.f, s);
    for (int64_t i = 0; i < r * c; ++i) static_cast<float*>(t->data())[i] = d(rng);
    return t;
}
// Random blocks. Every byte < 0x40 keeps each half-float scale finite.
static TensorPtr rnd_quant(DataType dt, int64_t n, int64_t k) {
    auto t = std::make_shared<Tensor>(dt, std::vector<int64_t>{n, k}, DeviceType::CPU);
    for (size_t i = 0; i < t->nbytes(); ++i) static_cast<uint8_t*>(t->data())[i] = rng() & 0x3f;
    return t;
}
static void jobs(int threads, bool shared) {
    cpu::set_num_threads(threads);
    struct { DataType dt; int n, k; } f[] = {
        {DataType::Q4_K, 512, 1536}, {DataType::Q5_K, 37, 1536}, {DataType::Q6_K, 16, 1536},
        {DataType::Q4_0, 65, 1536},  {DataType::Q5_0, 512, 1536}, {DataType::Q8_0, 1, 1536},
        {DataType::Q4_K, 1, 256},    {DataType::Q5_0, 512, 128}, {DataType::Q6_K, 128, 512}};
    std::vector<ops::GemvJob> j;
    std::vector<TensorPtr> x, w;
    std::vector<std::vector<float>> o;
    for (const auto& c : f) {
        const bool same = shared && !x.empty() && x[0]->shape()[1] == c.k;
        x.push_back(same ? x[0] : rnd(1, c.k, 1.f));
        w.push_back(rnd_quant(c.dt, c.n, c.k));
        o.emplace_back(c.n + 1, 7.f);
    }
    for (size_t i = 0; i < w.size(); ++i) j.push_back({static_cast<float*>(x[i]->data()), w[i], o[i].data()});
    std::vector<cpu::GemvJobPpc> raw;
    for (const auto& g : j)
        raw.push_back({g.w->dtype(), g.x, static_cast<const uint8_t*>(g.w->data()), g.out,
                       (int)g.w->shape()[1], (int)g.w->shape()[0]});
    char n[80];
    snprintf(n, sizeof n, "gemv jobs taken, threads %d shared %d", threads, shared);
    check(n, cpu::gemv_jobs(raw));
    for (auto& v : o) std::fill(v.begin(), v.end(), 7.f);
    ops::gemv_multi(j);
    bool ok = true;
    for (size_t i = 0; i < w.size(); ++i) {
        const auto r = ops::matmul_transB(x[i], w[i]);
        ok = ok && !std::memcmp(r->data(), o[i].data(), o[i].size() * 4 - 4) && o[i].back() == 7.f;
    }
    snprintf(n, sizeof n, "gemv jobs == matmul_transB, threads %d shared %d", threads, shared);
    check(n, ok);
}
static void latent(int threads, int start, int n, int H, int D) {
    cpu::set_num_threads(threads);
    const auto q = rnd((int64_t)n * H, D, 1.f), hist = rnd(start + n, D, 1.f);
    const float scale = 1.f / std::sqrt((float)D);
    const float *qd = static_cast<float*>(q->data()), *h = static_cast<float*>(hist->data());
    const auto out = ops::mla_latent_attention(q, h, start, n, H, D, scale);
    double e = 0, m = 0;
    for (int r = 0; r < n * H; ++r) {
        const int len = start + r / H + 1;
        std::vector<double> s(len), a(D, 0.);
        double mx = -1e300, sum = 0;
        for (int j = 0; j < len; ++j) {
            for (int i = 0; i < D; ++i) s[j] += (double)qd[(size_t)r * D + i] * h[(size_t)j * D + i];
            mx = std::fmax(mx, s[j] *= scale);
        }
        for (auto& v : s) sum += v = std::exp(v - mx);
        for (int j = 0; j < len; ++j)
            for (int i = 0; i < D; ++i) a[i] += s[j] / sum * h[(size_t)j * D + i];
        for (int i = 0; i < D; ++i) {
            e = std::fmax(e, std::fabs(a[i] - static_cast<float*>(out->data())[(size_t)r * D + i]));
            m = std::fmax(m, std::fabs(a[i]));
        }
    }
    char nm[96];
    snprintf(nm, sizeof nm, "mla latent thr %d start %d n %d H %d D %d %.1e", threads, start, n, H, D, e / m);
    check(nm, e / m < 5e-6);
}
int main() {
    for (int t : {1, 2, 3})
        for (bool s : {false, true}) jobs(t, s);
    for (int t : {1, 2})
        for (int start : {0, 1, 63, 64, 130, 201}) latent(t, start, 1, 4, 96);
    for (int t : {1, 2})
        for (int n : {2, 31, 33, 70}) latent(t, n % 2 ? 0 : 5, n, 4, 96);
    latent(2, 300, 1, 16, 576);
    puts(bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
