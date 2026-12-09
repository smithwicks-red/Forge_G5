// Host-side check (big-endian ppc64 under qemu): attn_decode_chunk_ppc against
//  (a) the scalar online-softmax decode loop it replaces (float, std::exp), and
//  (b) a double-precision two-pass reference.
// Also: with a one-key chunk, m_out must equal dot_f32(q,k)*scale bit for bit.
#include "operators/cpu/arch/ppc64/kernels.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cstring>
using namespace forge::cpu;

std::mt19937 rng(777);
static float ur(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

// The original per-chunk scalar loop from attention.cpp (multi-chunk branch).
static void ref_online(const float* q, const float* k, const float* v, int64_t ks, int64_t vs,
                       int j0, int j1, int hd, float scale, const float* mask, float* m_out,
                       float* l_out, float* acc) {
    float m_c = -1e30f, l_c = 0.0f;
    std::memset(acc, 0, hd * sizeof(float));
    for (int j = j0; j < j1; ++j) {
        float score = dot_f32(q, k + (int64_t)j * ks, hd) * scale;
        if (mask) { float m = mask[j]; if (m < -1e20f) continue; score += m; }
        float nm = std::max(m_c, score);
        float rs = std::exp(m_c - nm);
        if (nm > m_c) { l_c *= rs; scale_f32(acc, hd, rs); }
        float e = std::exp(score - nm);
        l_c += e;
        fmadd_f32(acc, v + (int64_t)j * vs, hd, e);
        m_c = nm;
    }
    *m_out = m_c; *l_out = l_c;
}

static void ref_double(const float* q, const float* k, const float* v, int64_t ks, int64_t vs,
                       int j0, int j1, int hd, float scale, const float* mask, double* out) {
    std::vector<double> s(j1 - j0); std::vector<char> live(j1 - j0, 1);
    double m = -1e300;
    for (int j = j0; j < j1; ++j) {
        double d = 0; for (int i = 0; i < hd; ++i) d += (double)q[i] * k[(int64_t)j * ks + i];
        d *= scale;
        if (mask) { if (mask[j] < -1e20f) { live[j - j0] = 0; continue; } d += mask[j]; }
        s[j - j0] = d; if (d > m) m = d;
    }
    double l = 0; for (int i = 0; i < hd; ++i) out[i] = 0;
    for (int j = j0; j < j1; ++j) {
        if (!live[j - j0]) continue;
        double p = std::exp(s[j - j0] - m); l += p;
        for (int i = 0; i < hd; ++i) out[i] += p * v[(int64_t)j * vs + i];
    }
    for (int i = 0; i < hd; ++i) out[i] = l > 0 ? out[i] / l : 0;
}

int main() {
    printf("FORGE_PPC_ATTN=%d\n", g_ppc_attn);
    int fails = 0; double worst_new = 0, worst_old = 0; int cases = 0;
    const int hds[] = {4, 36, 64, 128, 256};
    const int nks[] = {1, 2, 3, 4, 5, 7, 31, 64, 100, 255, 256};
    for (int hd : hds) for (int nk : nks) for (int mode = 0; mode < 4; ++mode) {
        // mode bit0: mask on; bit1: unaligned base pointers
        const int nkvh = 2; const int64_t stride = (int64_t)nkvh * hd;
        const int j0 = (mode & 1) ? 3 : 0, j1 = j0 + nk;
        const int off = (mode & 2) ? 1 : 0;
        std::vector<float> Kb(stride * (j1 + 1) + 8), Vb(stride * (j1 + 1) + 8), Qb(hd + 8), M(j1 + 1);
        for (auto& x : Kb) x = ur(-1, 1); for (auto& x : Vb) x = ur(-2, 2); for (auto& x : Qb) x = ur(-3, 3);
        for (int j = 0; j <= j1; ++j) M[j] = (rng() % 5 == 0) ? -INFINITY : ur(-1, 0);
        const float* q = Qb.data() + off; const float* k = Kb.data() + off + hd; const float* v = Vb.data() + off + hd;
        const float* mask = (mode & 1) ? M.data() : nullptr;
        const float scale = 1.0f / std::sqrt((float)hd);
        float m1, l1, m2, l2; std::vector<float> a1(hd + 1), a2(hd + 1); std::vector<double> rd(hd);
        attn_decode_chunk_ppc(q, k, v, stride, stride, j0, j1, hd, scale, mask, &m1, &l1, a1.data());
        ref_online(q, k, v, stride, stride, j0, j1, hd, scale, mask, &m2, &l2, a2.data());
        ref_double(q, k, v, stride, stride, j0, j1, hd, scale, mask, rd.data());
        ++cases;
        if (m1 != m2) { printf("FAIL m hd=%d nk=%d mode=%d %.9g vs %.9g\n", hd, nk, mode, m1, m2); ++fails; }
        if (l2 == 0) { if (l1 != 0) { printf("FAIL dead l hd=%d nk=%d\n", hd, nk); ++fails; } continue; }
        double en = 0, eo = 0, mx = 0;
        for (int i = 0; i < hd; ++i) {
            mx = std::max(mx, std::fabs(rd[i]));
            en = std::max(en, std::fabs(a1[i] / (l1 + 1e-30f) - rd[i]));
            eo = std::max(eo, std::fabs(a2[i] / (l2 + 1e-30f) - rd[i]));
        }
        en /= std::max(mx, 1e-3); eo /= std::max(mx, 1e-3);
        worst_new = std::max(worst_new, en); worst_old = std::max(worst_old, eo);
        if (en > 2e-6 || en > 4 * eo + 5e-7) { printf("FAIL err hd=%d nk=%d mode=%d new %.3g old %.3g\n", hd, nk, mode, en, eo); ++fails; }
    }
    // Bit-exact score check: one live key -> m_out == dot_f32*scale.
    for (int t = 0; t < 2000; ++t) {
        const int hd = (1 + rng() % 64) * 4;
        std::vector<float> Q(hd), K(hd), V(hd), A(hd);
        for (auto& x : Q) x = ur(-4, 4); for (auto& x : K) x = ur(-4, 4); for (auto& x : V) x = ur(-1, 1);
        const float sc = 1.0f / std::sqrt((float)hd); float m, l;
        attn_decode_chunk_ppc(Q.data(), K.data(), V.data(), hd, hd, 0, 1, hd, sc, nullptr, &m, &l, A.data());
        const float want = dot_f32(Q.data(), K.data(), hd) * sc;
        if (std::memcmp(&m, &want, 4) || l != 1.0f) { if (fails < 20) printf("FAIL bit hd=%d %.9g vs %.9g l=%g\n", hd, m, want, l); ++fails; }
    }
    printf("cases %d, worst rel err vs double: new %.3g, old(scalar online) %.3g\n", cases, worst_new, worst_old);
    printf(fails ? "FAILED %d\n" : "ALL OK\n", fails);
    return fails != 0;
}
