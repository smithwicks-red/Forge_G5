// Prefill attention for a batch that continues an existing context: the whole
// operator against a double-precision reference. When q_len < kv_len the
// diagonal crosses the 64x64 tiles, so one tile holds both visible rows and
// fully masked rows. Those masked rows used to keep their -1e30 scores.
//   link against the libforge*.a archives of a build tree
#include "forge/operator_attention.h"
#include "forge/tensor.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
using namespace forge;

static TensorPtr mk(int len, int width, std::mt19937& rng) {
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{len, width}, DeviceType::CPU);
    std::normal_distribution<float> d(0.f, 1.f);
    float* p = static_cast<float*>(t->data());
    for (int i = 0; i < len * width; ++i) p[i] = d(rng);
    return t;
}

int main() {
    std::mt19937 rng(7);
    const int cases[][2] = {{4, 4},   {64, 64},  {65, 65},  {54, 64},  {55, 65},   {4, 66},
                            {4, 130}, {10, 74},  {60, 130}, {100, 110}, {130, 200}, {3, 300}};
    const int shapes[][3] = {{4, 4, 16}, {4, 2, 64}, {1, 1, 32}, {14, 2, 64}};
    int fails = 0;
    double worst = 0;
    for (auto& s : shapes)
        for (auto& c : cases)
            for (int masked = 0; masked < 2; ++masked) {
                const int nh = s[0], nkv = s[1], hd = s[2], ql = c[0], kl = c[1];
                auto q = mk(ql, nh * hd, rng), k = mk(kl, nkv * hd, rng), v = mk(kl, nkv * hd, rng);
                TensorPtr mask;
                if (masked) {  // same causal pattern, plus a hidden prefix for odd rows
                    mask = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{ql, kl}, DeviceType::CPU);
                    float* m = static_cast<float*>(mask->data());
                    for (int i = 0; i < ql; ++i)
                        for (int j = 0; j < kl; ++j) {
                            const int last = kl - ql + i;
                            const bool see = j <= last && !((i & 1) && j < last / 2);
                            m[(size_t)i * kl + j] = see ? 0.f : -std::numeric_limits<float>::infinity();
                        }
                }
                auto out = ops::scaled_dot_product_attention_2d_gqa(q, k, v, ql, kl, nh, nkv, hd, mask, true);
                const float *Q = static_cast<const float*>(q->data()), *K = static_cast<const float*>(k->data()),
                            *V = static_cast<const float*>(v->data()), *O = static_cast<const float*>(out->data());
                const float* m = masked ? static_cast<const float*>(mask->data()) : nullptr;
                double e = 0;
                for (int h = 0; h < nh; ++h)
                    for (int i = 0; i < ql; ++i) {
                        const int kh = h / (nh / nkv);
                        std::vector<double> sc(kl, -INFINITY), acc(hd, 0.0);
                        double mx = -INFINITY, sum = 0;
                        for (int j = 0; j < kl; ++j) {
                            if (j > kl - ql + i || (m && m[(size_t)i * kl + j] < -1e20f)) continue;
                            double d = 0;
                            for (int x = 0; x < hd; ++x)
                                d += (double)Q[(size_t)i * nh * hd + h * hd + x] * K[(size_t)j * nkv * hd + kh * hd + x];
                            sc[j] = d / std::sqrt((double)hd);
                            mx = std::max(mx, sc[j]);
                        }
                        for (int j = 0; j < kl; ++j) {
                            const double p = std::exp(sc[j] - mx);
                            sum += p;
                            for (int x = 0; x < hd; ++x) acc[x] += p * V[(size_t)j * nkv * hd + kh * hd + x];
                        }
                        for (int x = 0; x < hd; ++x) {
                            const double d = std::fabs(O[(size_t)i * nh * hd + h * hd + x] - acc[x] / sum);
                            if (!(d <= e)) e = d;  // NaN sticks
                        }
                    }
                if (!(e < 1e-5)) {
                    ++fails;
                    printf("FAIL heads %d/%d dim %d q %d kv %d mask %d: max err %g\n", nh, nkv, hd, ql, kl, masked, e);
                } else if (e > worst) worst = e;
            }
    printf("worst passing error %.3g\n%s\n", worst, fails ? "FAILED" : "ALL OK");
    return fails != 0;
}
