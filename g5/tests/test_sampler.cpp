// Host-side check: Sampler's top-k / top-p selection against a plain
// full-sort reference (same distribution, same random draws), and argmax.
// Links src/inference/sampler.cpp.
#include "forge/sampler.h"
#include "cpu/simd.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
using namespace forge;
int main() {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 2.5f);
    int bad = 0;
    struct C { int k; float p; float t; };
    const C cfgs[] = {{40, .95f, .8f}, {40, 1.f, 1.f}, {1, 1.f, 1.f}, {0, .9f, .7f}, {0, .999f, 1.5f}, {0, 1.f, .8f}, {50000, .95f, 1.f}};
    for (int V : {1000, 40003})
        for (const C& c : cfgs) {
            std::vector<float> l(V);
            SamplerConfig sc;
            sc.do_sample = true; sc.temperature = c.t; sc.top_k = c.k; sc.top_p = c.p;
            sc.repeat_penalty = 1.f; sc.seed = 77; sc.logit_softcapping = 0.f;
            Sampler s(sc);
            uint64_t st = 77;
            int diff = 0;
            const int R = 40;
            for (int r = 0; r < R; ++r) {
                for (auto& x : l) x = nd(rng);
                const int got = s.sample_ptr(l.data(), V);
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                const float u = (float)(st & 0x7FFFFFFF) / (float)0x7FFFFFFF;
                std::vector<float> p(V);
                const float mx = cpu::max_f32(l.data(), V);
                const float sum = cpu::exp_and_sum_f32(l.data(), p.data(), V, mx, 1.f / c.t);
                std::vector<std::pair<double, int>> q(V);
                for (int i = 0; i < V; ++i) q[i] = {p[i] / (double)sum, i};
                std::sort(q.begin(), q.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                if (c.k > 0 && c.k < V) q.resize(c.k);
                double tot = 0, acc = 0;
                for (auto& e : q) tot += e.first;
                if (c.p < 1.f)
                    for (size_t i = 0; i < q.size(); ++i)
                        if ((acc += q[i].first / tot) > c.p) { q.resize(i + 1); break; }
                tot = 0;
                for (auto& e : q) tot += e.first;
                std::sort(q.begin(), q.end(), [](auto& a, auto& b) { return a.second < b.second; });
                int want = q.back().second;
                acc = 0;
                double margin = 1;
                for (auto& e : q) {
                    acc += e.first / tot;
                    margin = std::min(margin, std::fabs(acc - u));
                    if (acc >= u) { want = e.second; break; }
                }
                // Draws that land on a boundary within float rounding may differ.
                if (got != want && margin > 2e-4) diff++;
            }
            printf("V %d top_k %d top_p %.3f T %.1f: %d/%d differ %s\n", V, c.k, c.p, c.t, diff, R, diff ? "FAIL" : "OK");
            bad += diff;
        }
    for (int n = 1; n < 200; ++n) {
        std::vector<float> l(n);
        for (auto& x : l) x = std::floor(nd(rng));  // many ties
        const int want = (int)(std::max_element(l.begin(), l.end()) - l.begin());
        if (cpu::argmax_f32(l.data(), n) != want || cpu::max_f32(l.data(), n) != l[want]) bad++;
    }
    puts(bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
