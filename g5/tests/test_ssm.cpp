// Host-side check (big-endian ppc64 under qemu-ppc64 -cpu power7): recurrent-
// layer kernels (ssm_kernels.h). conv1d and the GDN recurrence must match a
// scalar fused-multiply-add reference bit for bit; SiLU, sigmoid and the gated
// norm must match libm-based references to a few ulp.
#include "cpu/arch/ppc64/ssm_kernels.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace forge::cpu;
static std::mt19937 rng(5);
static void fill(std::vector<float>& v, float s) {
    std::normal_distribution<float> d(0.f, s);
    for (auto& x : v) x = d(rng);
}
static int bad = 0;
static void check(const char* what, bool ok) {
    printf("%-46s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) bad++;
}
static void conv(int taps, int T, int C, int off) {
    const int sr = taps - 1;
    std::vector<float> xb((size_t)T * C + 4), wb((size_t)C * taps + 4), st((size_t)sr * C), y((size_t)T * C), r(y);
    fill(xb, 1.f); fill(wb, 1.f); fill(st, 1.f);
    const float *x = xb.data() + off, *w = wb.data() + off;
    std::vector<float> st2 = st;
    for (int s = 0; s < T; ++s) {
        const float* rows[4];
        conv1d_taps(x, st.data(), s, C, taps, rows);
        conv1d_row_f32_vec<false>(rows, taps, w, 0, C, y.data() + (size_t)s * C);
    }
    conv1d_advance_state(x, st.data(), T, C, taps);
    for (int s = 0; s < T; ++s)
        for (int c = 0; c < C; ++c) {
            float v = 0.f;
            for (int k = 0; k < taps; ++k)
                v = std::fma(k < sr ? st2[(size_t)k * C + c] : x[(size_t)s * C + c], w[c * taps + k], v);
            r[(size_t)s * C + c] = v;
            for (int k = 0; k + 1 < sr; ++k) st2[(size_t)k * C + c] = st2[(size_t)(k + 1) * C + c];
            st2[(size_t)(sr - 1) * C + c] = x[(size_t)s * C + c];
        }
    char n[80];
    snprintf(n, sizeof n, "conv1d taps %d T %d C %d off %d", taps, T, C, off);
    check(n, y == r && st == st2);
}
static void gdn(int n, int T) {
    std::vector<float> S((size_t)n * n + 4), q((size_t)T * n), k(q), v(q), a(T), b(T), o(q), ro(q);
    fill(S, .3f); fill(q, .1f); fill(k, .1f); fill(v, 1.f); fill(a, .01f); fill(b, .5f);
    for (auto& e : a) e = -std::fabs(e);
    float* s0 = S.data();
    while ((uintptr_t)s0 & 15) ++s0;
    std::vector<float> R(s0, s0 + (size_t)n * n);
    const float scale = 1.f / std::sqrt((float)n);
    int posts = 0;
    gdn_head_run(s0, n, T, q.data(), k.data(), n, v.data(), n, a.data(), b.data(), 1, o.data(), n,
                 scale, [&](int, float*, const float*, const float*, float) { posts++; });
    std::vector<float> sk(n), sq(n), d(n);
    for (int t = 0; t < T; ++t) {
        const float g = std::exp(a[t]);
        const float *qq = &q[(size_t)t * n], *kk = &k[(size_t)t * n], *vv = &v[(size_t)t * n];
        float kq = 0;
        for (int i = 0; i < n; ++i) sk[i] = sq[i] = 0;
        for (int j = 0; j < n; ++j) {
            kq = std::fma(kk[j], qq[j], kq);
            for (int i = 0; i < n; ++i) {
                const float x = R[(size_t)j * n + i] *= g;
                sk[i] = std::fma(x, kk[j], sk[i]);
                sq[i] = std::fma(x, qq[j], sq[i]);
            }
        }
        for (int i = 0; i < n; ++i) {
            d[i] = (vv[i] - sk[i]) * b[t];
            ro[(size_t)t * n + i] = std::fma(d[i], kq, sq[i]) * scale;
        }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) R[(size_t)j * n + i] = std::fma(kk[j], d[i], R[(size_t)j * n + i]);
    }
    char nm[80];
    snprintf(nm, sizeof nm, "gdn n %d T %d", n, T);
    check(nm, o == ro && posts == T && !memcmp(R.data(), s0, R.size() * 4));
}
// Speculative rounds: run T tokens on a scratch copy while recording updates,
// then replay the first `keep` onto the untouched state. Must equal running
// `keep` tokens directly.
static void journal(int n, int T, int keep) {
    std::vector<float> A((size_t)n * n), q((size_t)T * n), k(q), v(q), a(T), b(T), o(q);
    fill(A, .3f); fill(q, .1f); fill(k, .1f); fill(v, 1.f); fill(b, .5f);
    fill(a, .01f);
    std::vector<float> B = A, C = A, d(q), g(T);
    const float scale = 1.f / std::sqrt((float)n);
    gdn_head_run(B.data(), n, T, q.data(), k.data(), n, v.data(), n, a.data(), b.data(), 1, o.data(), n, scale,
                 [&](int s, float*, const float*, const float* delta, float decay) {
                     std::memcpy(&d[(size_t)s * n], delta, n * sizeof(float));
                     g[s] = decay;
                 });
    for (int t = 0; t < keep; ++t) gdn_replay_vec(A.data(), n, g[t], &k[(size_t)t * n], &d[(size_t)t * n]);
    gdn_head_run(C.data(), n, keep, q.data(), k.data(), n, v.data(), n, a.data(), b.data(), 1, o.data(), n, scale,
                 [](int, float*, const float*, const float*, float) {});
    char nm[80];
    snprintf(nm, sizeof nm, "journal n %d T %d keep %d", n, T, keep);
    check(nm, A == C && (keep != T || A == B));
}
// Kimi Delta Attention (kda_head_run): per-channel decay, transposed state.
static void kda(int n, int T) {
    std::vector<float> S((size_t)n * n + 4), q((size_t)T * n), k(q), v(q), a(q), b(T), o(q), ro(q);
    fill(S, .3f); fill(q, .1f); fill(k, .1f); fill(v, 1.f); fill(a, 1.f); fill(b, .5f);
    for (auto& e : a) e = -std::fabs(e);
    float* s0 = S.data();
    while ((uintptr_t)s0 & 15) ++s0;
    std::vector<double> R(s0, s0 + (size_t)n * n), d(n);
    const float scale = 1.f / std::sqrt((float)n);
    check("kda_vec_ok", kda_vec_ok(s0, n));
    kda_head_run(s0, n, T, q.data(), k.data(), v.data(), a.data(), n, b.data(), 1, o.data(), scale);
    double e = 0, es = 0, m = 0, ms = 0;
    for (int t = 0; t < T; ++t) {
        const float *qq = &q[(size_t)t * n], *kk = &k[(size_t)t * n];
        for (int j = 0; j < n; ++j) {
            double sk = 0, sq = 0, kq = 0;
            double* r = &R[(size_t)j * n];
            for (int i = 0; i < n; ++i) {
                r[i] *= std::exp((double)a[(size_t)t * n + i]);
                sk += r[i] * kk[i];
                kq += (double)kk[i] * qq[i];
            }
            d[j] = (v[(size_t)t * n + j] - sk) * b[t];
            for (int i = 0; i < n; ++i) sq += r[i] * qq[i];
            const double ref = (sq + d[j] * kq) * scale;
            e = std::fmax(e, std::fabs(o[(size_t)t * n + j] - ref));
            m = std::fmax(m, std::fabs(ref));
            for (int i = 0; i < n; ++i) r[i] += d[j] * kk[i];
        }
    }
    for (size_t i = 0; i < R.size(); ++i) {
        es = std::fmax(es, std::fabs(R[i] - s0[i]));
        ms = std::fmax(ms, std::fabs(R[i]));
    }
    char nm[80];
    snprintf(nm, sizeof nm, "kda n %d T %d out %.1e state %.1e", n, T, e / m, es / ms);
    check(nm, e / m < 2e-6 && es / ms < 2e-6);
}
int main() {
    for (int n : {4, 32, 128})
        for (int T : {1, 2, 7}) kda(n, T);
    for (int n : {32, 128})
        for (int keep : {0, 1, 3, 4}) journal(n, 4, keep);
    for (int taps : {3, 4})
        for (int T : {1, 2, 3, 9})
            for (int off : {0, 1}) conv(taps, T, 64, off);
    for (int n : {4, 32, 128})
        for (int T : {1, 2, 7}) gdn(n, T);
    std::vector<float> z(4099), o(4099), w(4099), a, g;
    fill(z, 6.f); fill(o, 1.f); fill(w, 1.f);
    a = o; g = o;
    gated_norm_f32_vec(a.data(), z.data(), w.data(), 4099, 1e-6f);
    double ss = 0, e = 0;
    for (float x : o) ss += (double)x * x;
    for (int i = 0; i < 4099; ++i) {
        const double ref = o[i] / std::sqrt(ss / 4099 + 1e-6) * w[i] * z[i] / (1 + std::exp(-(double)z[i]));
        e = std::fmax(e, std::fabs(a[i] - ref) / (std::fabs(ref) + 1e-12));
    }
    printf("gated norm max rel err %.2e\n", e);
    check("gated norm", e < 5e-6);
    sigmoid_gate_f32_vec(z.data(), g.data(), 4099);
    e = 0;
    for (int i = 0; i < 4099; ++i) {
        const double ref = o[i] / (1 + std::exp(-(double)z[i]));
        e = std::fmax(e, std::fabs(g[i] - ref) / (std::fabs(ref) + 1e-12));
    }
    printf("sigmoid gate max rel err %.2e\n", e);
    check("sigmoid gate", e < 1e-6);
    puts(bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
