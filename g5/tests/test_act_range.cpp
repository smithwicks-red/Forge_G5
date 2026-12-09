// Host-side check (big-endian ppc64 under qemu-ppc64 -cpu power7): the vector
// silu/gelu/tanh paths stay correct over the whole input range, including
// |x| large enough that exp() hits its clamp (gelu(x >= 10.5) once came out
// as x/2 because 1/(1 + exp(88.3)) flushed to zero).
#include "cpu/arch/ppc64/elementwise_kernels.h"
#include "cpu/arch/ppc64/sampling_kernels.h"
#include <cstdio>
#include <cmath>
#include <vector>
using namespace forge::cpu;
int main() {
    std::vector<float> x, one;
    for (float v = -120.f; v <= 120.f; v += 0.125f) { x.push_back(v); one.push_back(1.f); }
    while (x.size() % 4) { x.push_back(0.f); one.push_back(1.f); }
    const int n = (int)x.size();
    std::vector<float> s(n), g(n);
    silu_mul_f32_vec(x.data(), one.data(), s.data(), n);
    gelu_mul_f32_vec(x.data(), one.data(), g.data(), n);
    double ws = 0, wg = 0, wt = 0;
    for (int i = 0; i < n; ++i) {
        const double v = x[i];
        const double rs = v / (1 + std::exp(-v));
        const double rg = 0.5 * v * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        const double den = std::fabs(v) > 1 ? std::fabs(v) : 1;
        ws = std::fmax(ws, std::fabs(s[i] - rs) / den);
        wg = std::fmax(wg, std::fabs(g[i] - rg) / den);
    }
    for (int i = 0; i + 4 <= n; i += 4) {
        const __vector float t = vector_tanh_vsx(vec_ld(0, x.data() + i));
        alignas(16) float tt[4];
        vec_st(t, 0, tt);
        for (int j = 0; j < 4; ++j) wt = std::fmax(wt, std::fabs(tt[j] - std::tanh((double)x[i + j])));
    }
    const bool ok = ws < 1e-4 && wg < 1e-3 && wt < 1e-4;
    std::printf("x in [-120,120]: silu worst err %.2e, gelu %.2e, tanh %.2e  %s\n", ws, wg, wt, ok ? "OK" : "FAIL");
    std::printf(ok ? "ALL OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
