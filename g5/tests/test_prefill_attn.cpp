// Host-side check (big-endian ppc64 under qemu): the AltiVec simd_gemm against
// the scalar loop (bit-exact expected: same fused k-order), over the shapes the
// tiled prefill attention uses (M,N,K up to 64, tails, unaligned), and the
// vector softmax-row helpers against std::exp.
#include "operators/cpu/arch/ppc64/kernels.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cstring>
using namespace forge::cpu;
std::mt19937 rng(4242);
static float ur(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

int main() {
    printf("FORGE_PPC_PATTN=%d\n", g_ppc_pattn);
    int fails = 0, cases = 0, inexact = 0; double worst = 0;
    const int dims[] = {1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 31, 32, 33, 63, 64};
    for (int M : dims) for (int K : dims) for (int N : dims) for (int off = 0; off < 2; ++off) {
        std::vector<float> A(M * K + 8), B(K * N + 8), C1(M * N + 8), C2(M * N + 8);
        for (auto& x : A) x = ur(-2, 2); for (auto& x : B) x = ur(-2, 2);
        for (size_t i = 0; i < C1.size(); ++i) C1[i] = C2[i] = ur(-1, 1);
        float *a = A.data() + off, *b = B.data() + off, *c1 = C1.data() + off, *c2 = C2.data() + off;
        simd_gemm(c1, a, b, M, K, N);
        simd_gemm_scalar(c2, a, b, M, K, N);
        ++cases;
        bool exact = std::memcmp(c1, c2, M * N * 4) == 0;
        if (!exact) {
            ++inexact;
            for (int i = 0; i < M * N; ++i) {
                double e = std::fabs(c1[i] - c2[i]) / (std::fabs(c2[i]) + 1e-3);
                if (e > worst) worst = e;
                if (e > 1e-5) { if (fails < 10) printf("FAIL gemm M=%d K=%d N=%d off=%d i=%d %g vs %g\n", M, K, N, off, i, c1[i], c2[i]); ++fails; break; }
            }
        }
    }
    printf("gemm cases %d, not bit-exact %d, worst rel %.3g\n", cases, inexact, worst);
    // softmax row helpers
    double wexp = 0;
    for (int t = 0; t < 3000; ++t) {
        const int n = 1 + rng() % 64; std::vector<float> r(n + 1), r2;
        float* row = r.data() + (t & 1);
        for (int j = 0; j < n; ++j) row[j] = (rng() % 4 == 0) ? -1e30f : ur(-20, 5);
        float mref = -1e30f; for (int j = 0; j < n; ++j) mref = std::max(mref, row[j]);
        float m = attn_tile_max_ppc(row, n);
        if (m != mref) { printf("FAIL max\n"); ++fails; }
        if (m == -1e30f) continue;
        const float Mnew = m + (t % 3 == 0 ? 0.0f : ur(0, 3));
        r2.assign(row, row + n);
        float s = attn_exp_row_ppc(row, n, Mnew);
        double sref = 0;
        for (int j = 0; j < n; ++j) {
            double e = r2[j] <= -1e30f ? 0.0 : std::exp((double)(r2[j] - Mnew));
            sref += e;
            if (e == 0.0 ? row[j] != 0.0f : std::fabs(row[j] - e) / e > 3e-7) { if (fails < 20) printf("FAIL exp j=%d %g vs %g\n", j, row[j], e); ++fails; }
        }
        wexp = std::max(wexp, std::fabs(s - sref) / sref);
    }
    // K-tile transpose pack and the scale/causal row helper vs the scalar loops
    {
        int bad = 0;
        for (int t = 0; t < 400; ++t) {
            const int tile_kv = 4 * (1 + rng() % 16), head_dim = 4 * (1 + rng() % 32), kvs = head_dim * (1 + rng() % 3);
            std::vector<float> k((size_t)tile_kv * kvs + 8), kt1((size_t)tile_kv * head_dim), kt2(kt1.size());
            for (auto& x : k) x = ur(-3, 3);
            const float* kr = k.data() + (t & 3);
            attn_pack_kT_ppc(kt1.data(), kr, tile_kv, head_dim, kvs);
            for (int tk = 0; tk < tile_kv; ++tk)
                for (int d = 0; d < head_dim; ++d) kt2[(size_t)d * tile_kv + tk] = kr[(size_t)tk * kvs + d];
            if (std::memcmp(kt1.data(), kt2.data(), kt1.size() * 4)) ++bad;
            const int n = 1 + rng() % 64;
            const int limit = (t % 3 == 0) ? n : (int)(rng() % (n + 8)) - 4;
            const float scale = ur(0.05f, 0.2f);
            std::vector<float> r1(n + 1), r2(n + 1);
            for (int j = 0; j <= n; ++j) r1[j] = r2[j] = ur(-50, 50);
            float* a = r1.data() + (t & 1);
            float* b = r2.data() + (t & 1);
            attn_scale_row_ppc(a, n, scale, limit);
            for (int j = 0; j < n; ++j) b[j] = j > limit ? -1e30f : b[j] * scale;
            if (std::memcmp(a, b, n * 4)) ++bad;
        }
        printf("pack/scale helpers vs scalar: %d mismatches  %s\n", bad, bad ? "FAIL" : "OK");
        fails += bad;
    }
    printf("softmax-row worst sum rel err %.3g\n", wexp);
    printf(fails ? "FAILED %d\n" : "ALL OK\n", fails);
    return fails != 0;
}
