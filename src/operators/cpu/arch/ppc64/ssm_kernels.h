#pragma once
// AltiVec kernels for the recurrent layers: causal depthwise conv1d (Qwen3.5
// linear attention, LFM2 short conv), Gated Delta Net state update, gated
// norm, SiLU and sigmoid gates. FORGE_PPC_SSM=0 selects the scalar reference
// code in the callers.
//
// Numerics: conv1d and the GDN recurrence do the same fused multiply-adds in
// the same order as the scalar reference compiled with FMA contraction, so
// they are bit-identical to it. SiLU/sigmoid use ppc_exp_f32 instead of libm's
// expf (about 1-2 ulp apart).

#include "elementwise_kernels.h"

#include <cstring>

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

// silu(x) = x / (1 + exp(-x)) for one vector.
static FORGE_PPC_INLINE __vector float ppc_silu_f32(__vector float x) {
    const __vector float one = vec_splats(1.0f);
    return x * ppc_div(one, one + cephes_exp_f32_vsx(-x));
}

// x[i] *= sigmoid(g[i])
static inline void sigmoid_gate_f32_vec(const float* g, float* x, int n) {
    const __vector float one = vec_splats(1.0f);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        const __vector float s = ppc_div(one, one + cephes_exp_f32_vsx(-ppc_load(g + i)));
        ppc_store(ppc_load(x + i) * s, x + i);
    }
    for (; i < n; ++i) x[i] *= 1.0f / (1.0f + std::exp(-g[i]));
}

// One output row of the causal depthwise conv, channels [c0, c1), both
// multiples of 4. rows[k] is the input row for tap k (oldest first), w is
// [channels][taps]. Taps must be 3 or 4.
template <bool Silu>
static inline void conv1d_row_f32_vec(const float* const* rows, int taps, const float* w, int c0,
                                      int c1, float* out) {
    const __vector float zero = vec_splats(0.0f);
    if (taps == 4) {
        for (int c = c0; c < c1; c += 4) {
            const __vector float a = ppc_load(w + 4 * (size_t)c);
            const __vector float b = ppc_load(w + 4 * (size_t)c + 4);
            const __vector float d = ppc_load(w + 4 * (size_t)c + 8);
            const __vector float e = ppc_load(w + 4 * (size_t)c + 12);
            const __vector float t0 = vec_mergeh(a, d), t1 = vec_mergeh(b, e);
            const __vector float t2 = vec_mergel(a, d), t3 = vec_mergel(b, e);
            __vector float y = vec_madd(ppc_load(rows[0] + c), vec_mergeh(t0, t1), zero);
            y = vec_madd(ppc_load(rows[1] + c), vec_mergel(t0, t1), y);
            y = vec_madd(ppc_load(rows[2] + c), vec_mergeh(t2, t3), y);
            y = vec_madd(ppc_load(rows[3] + c), vec_mergel(t2, t3), y);
            ppc_store(Silu ? ppc_silu_f32(y) : y, out + c);
        }
        return;
    }
    // taps == 3: de-interleave 12 weights into three vectors.
#    define FORGE_W(i) 4 * (i), 4 * (i) + 1, 4 * (i) + 2, 4 * (i) + 3
    const __vector unsigned char p0 = {FORGE_W(0), FORGE_W(3), FORGE_W(6), FORGE_W(6)};
    const __vector unsigned char p1 = {FORGE_W(1), FORGE_W(4), FORGE_W(7), FORGE_W(7)};
    const __vector unsigned char p2 = {FORGE_W(2), FORGE_W(5), FORGE_W(5), FORGE_W(5)};
    const __vector unsigned char q0 = {FORGE_W(0), FORGE_W(1), FORGE_W(2), FORGE_W(5)};
    const __vector unsigned char q1 = {FORGE_W(0), FORGE_W(1), FORGE_W(2), FORGE_W(6)};
    const __vector unsigned char q2 = {FORGE_W(0), FORGE_W(1), FORGE_W(4), FORGE_W(7)};
#    undef FORGE_W
    for (int c = c0; c < c1; c += 4) {
        const __vector float a = ppc_load(w + 3 * (size_t)c);
        const __vector float b = ppc_load(w + 3 * (size_t)c + 4);
        const __vector float d = ppc_load(w + 3 * (size_t)c + 8);
        const __vector float w0 = vec_perm(vec_perm(a, b, p0), d, q0);
        const __vector float w1 = vec_perm(vec_perm(a, b, p1), d, q1);
        const __vector float w2 = vec_perm(vec_perm(a, b, p2), d, q2);
        __vector float y = vec_madd(ppc_load(rows[0] + c), w0, zero);
        y = vec_madd(ppc_load(rows[1] + c), w1, y);
        y = vec_madd(ppc_load(rows[2] + c), w2, y);
        ppc_store(Silu ? ppc_silu_f32(y) : y, out + c);
    }
}

// Slide the conv state (taps - 1 rows, oldest first) past seq_len new rows.
static inline void conv1d_advance_state(const float* x, float* state, int seq_len, int channels,
                                        int taps) {
    const int sr = taps - 1;
    for (int j = 0; j < sr; ++j) {
        const int idx = seq_len - sr + j;  // row of x; < 0 = still in the old state
        const float* src = idx < 0 ? state + (size_t)(sr + idx) * channels
                                   : x + (size_t)idx * channels;
        std::memcpy(state + (size_t)j * channels, src, channels * sizeof(float));
    }
}

static inline bool conv1d_vec_ok(int channels, int taps) {
    return g_ppc_ssm && channels % 4 == 0 && (taps == 3 || taps == 4);
}

// Input rows feeding output row s: rows before 0 come from the state.
static inline void conv1d_taps(const float* x, const float* state, int s, int channels, int taps,
                               const float** rows) {
    const int sr = taps - 1;
    for (int k = 0; k < taps; ++k) {
        const int idx = s - sr + k;
        rows[k] = idx < 0 ? state + (size_t)(sr + idx) * channels : x + (size_t)idx * channels;
    }
}

// ---- Gated Delta Net -------------------------------------------------------
// One pass over an n x n head state S (row-major, 16-byte aligned, n % 4 == 0),
// four rows at a time:
//   if (Pend) S[j][i] += kp[j] * dp[i]        (update left over from token t-1)
//   S[j][i] *= g;  sk[i] += S[j][i] * k[j];  sq[i] += S[j][i] * q[j]
// Folding the previous token's rank-1 update into this token's read pass makes
// one trip over the state per token instead of two during prefill.
template <bool Pend>
static inline void gdn_pass_vec(float* S, int n, float g, const float* k, const float* q,
                                const float* kp, const float* dp, float* sk, float* sq) {
    const __vector float nz = vec_splats(-0.0f);
    const __vector float vg = vec_splats(g);
    std::memset(sk, 0, n * sizeof(float));
    std::memset(sq, 0, n * sizeof(float));
    for (int j = 0; j < n; j += 4) {
        float* r0 = S + (size_t)j * n;
        float* r1 = r0 + n;
        float* r2 = r1 + n;
        float* r3 = r2 + n;
        const __vector float k0 = ppc_splat_f32_at(k + j), k1 = ppc_splat_f32_at(k + j + 1);
        const __vector float k2 = ppc_splat_f32_at(k + j + 2), k3 = ppc_splat_f32_at(k + j + 3);
        const __vector float q0 = ppc_splat_f32_at(q + j), q1 = ppc_splat_f32_at(q + j + 1);
        const __vector float q2 = ppc_splat_f32_at(q + j + 2), q3 = ppc_splat_f32_at(q + j + 3);
        __vector float p0 = nz, p1 = nz, p2 = nz, p3 = nz;
        if (Pend) {
            p0 = ppc_splat_f32_at(kp + j);
            p1 = ppc_splat_f32_at(kp + j + 1);
            p2 = ppc_splat_f32_at(kp + j + 2);
            p3 = ppc_splat_f32_at(kp + j + 3);
        }
        // The next four rows: each row is too short for the hardware
        // prefetcher to lock on to.
        const bool more = j + 4 < n;
        for (int i = 0; i < n; i += 4) {
            if (more && (i & 31) == 0) {
                __builtin_prefetch(r0 + 4 * (size_t)n + i);
                __builtin_prefetch(r1 + 4 * (size_t)n + i);
                __builtin_prefetch(r2 + 4 * (size_t)n + i);
                __builtin_prefetch(r3 + 4 * (size_t)n + i);
            }
            __vector float a0 = ppc_load_aligned(r0 + i), a1 = ppc_load_aligned(r1 + i);
            __vector float a2 = ppc_load_aligned(r2 + i), a3 = ppc_load_aligned(r3 + i);
            if (Pend) {
                const __vector float d = ppc_load_aligned(dp + i);
                a0 = vec_madd(p0, d, a0);
                a1 = vec_madd(p1, d, a1);
                a2 = vec_madd(p2, d, a2);
                a3 = vec_madd(p3, d, a3);
            }
            a0 = vec_madd(a0, vg, nz);
            a1 = vec_madd(a1, vg, nz);
            a2 = vec_madd(a2, vg, nz);
            a3 = vec_madd(a3, vg, nz);
            ppc_store_aligned(a0, r0 + i);
            ppc_store_aligned(a1, r1 + i);
            ppc_store_aligned(a2, r2 + i);
            ppc_store_aligned(a3, r3 + i);
            __vector float s = ppc_load_aligned(sk + i), t = ppc_load_aligned(sq + i);
            s = vec_madd(a0, k0, s);
            t = vec_madd(a0, q0, t);
            s = vec_madd(a1, k1, s);
            t = vec_madd(a1, q1, t);
            s = vec_madd(a2, k2, s);
            t = vec_madd(a2, q2, t);
            s = vec_madd(a3, k3, s);
            t = vec_madd(a3, q3, t);
            ppc_store_aligned(s, sk + i);
            ppc_store_aligned(t, sq + i);
        }
    }
}

// S[j][i] += k[j] * d[i]
static inline void gdn_flush_vec(float* S, int n, const float* k, const float* d) {
    for (int j = 0; j < n; ++j) {
        float* r = S + (size_t)j * n;
        const __vector float kj = ppc_splat_f32_at(k + j);
        for (int i = 0; i < n; i += 4)
            ppc_store_aligned(vec_madd(kj, ppc_load_aligned(d + i), ppc_load_aligned(r + i)),
                              r + i);
    }
}

// One recorded token: S = S * g + k d^T (see Qwen35RecurrentMemory's journal).
static inline void gdn_replay_vec(float* S, int n, float g, const float* k, const float* d) {
    const __vector float nz = vec_splats(-0.0f), vg = vec_splats(g);
    for (int j = 0; j < n; ++j) {
        float* r = S + (size_t)j * n;
        const __vector float kj = ppc_splat_f32_at(k + j);
        for (int i = 0; i < n; i += 4)
            ppc_store_aligned(vec_madd(kj, ppc_load_aligned(d + i),
                                       vec_madd(ppc_load_aligned(r + i), vg, nz)),
                              r + i);
    }
}

static inline bool gdn_vec_ok(const float* state, int head_k_dim, int head_v_dim) {
    return g_ppc_ssm && head_k_dim == head_v_dim && head_v_dim <= 512 && head_v_dim % 4 == 0 &&
           (reinterpret_cast<uintptr_t>(state) & 15) == 0;
}

// All tokens of one head: the state stays in the L2 cache for the whole prompt
// instead of being streamed from memory once per token. q/k/v/o advance by
// their stride per token, gate/beta by ab_stride. After each token's output row
// is written, post(s, o, k, delta, decay) runs with that token's state update.
template <typename Post>
static inline void gdn_head_run(float* S, int n, int seq_len, const float* q, const float* k,
                                size_t qk_stride, const float* v, size_t v_stride,
                                const float* gate, const float* beta, size_t ab_stride, float* o,
                                size_t o_stride, float scale, Post&& post) {
    alignas(16) float sk[512], sq[512], delta[512];
    const float* kp = nullptr;
    for (int s = 0; s < seq_len; ++s) {
        const float g = std::exp(gate[s * ab_stride]);
        const float b = beta[s * ab_stride];
        if (kp)
            gdn_pass_vec<true>(S, n, g, k, q, kp, delta, sk, sq);
        else
            gdn_pass_vec<false>(S, n, g, k, q, nullptr, nullptr, sk, sq);
        float kq = 0.0f;
        for (int j = 0; j < n; ++j) kq += k[j] * q[j];
        for (int i = 0; i < n; ++i) {
            delta[i] = (v[i] - sk[i]) * b;
            o[i] = (sq[i] + delta[i] * kq) * scale;
        }
        post(s, o, k, delta, g);
        kp = k;
        q += qk_stride;
        k += qk_stride;
        v += v_stride;
        o += o_stride;
    }
    if (kp) gdn_flush_vec(S, n, kp, delta);
}

// o = o / rms(o) * w * silu(z), n % 4 == 0 not required.
static inline void gated_norm_f32_vec(float* o, const float* z, const float* w, int n, float eps) {
    float norm_sq = 0.0f;
    for (int d = 0; d < n; ++d) norm_sq += o[d] * o[d];
    const float inv_rms = 1.0f / std::sqrt(norm_sq / n + eps);
    const __vector float vr = vec_splats(inv_rms);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        const __vector float y = ppc_load(o + i) * (vr * ppc_load(w + i));
        ppc_store(y * ppc_silu_f32(ppc_load(z + i)), o + i);
    }
    for (; i < n; ++i) o[i] = o[i] * (inv_rms * w[i]) * (z[i] / (1.0f + std::exp(-z[i])));
}

// ---- Kimi Delta Attention (bailingmoe3) ------------------------------------
// Like the Gated Delta Net above, but the state is stored transposed and the
// decay is per channel: with S[j][i], i the key and j the output channel,
//   if (Pend) S[j][i] += kp[i] * dp[j]
//   S[j][i] *= g[i];  sk[j] = sum_i S[j][i] * k[i];  sq[j] = sum_i S[j][i] * q[i]
// Four rows, eight independent sums per pass. All arrays 16-byte aligned.
template <bool Pend>
static inline void kda_pass_vec(float* S, int n, const float* g, const float* k, const float* q,
                                const float* kp, const float* dp, float* sk, float* sq) {
    const __vector float nz = vec_splats(-0.0f), zero = vec_splats(0.0f);
    for (int j = 0; j < n; j += 4) {
        float* r0 = S + (size_t)j * n;
        float* r1 = r0 + n;
        float* r2 = r1 + n;
        float* r3 = r2 + n;
        __vector float p0 = nz, p1 = nz, p2 = nz, p3 = nz;
        if (Pend) {
            p0 = ppc_splat_f32_at(dp + j);
            p1 = ppc_splat_f32_at(dp + j + 1);
            p2 = ppc_splat_f32_at(dp + j + 2);
            p3 = ppc_splat_f32_at(dp + j + 3);
        }
        __vector float s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        __vector float t0 = zero, t1 = zero, t2 = zero, t3 = zero;
        const bool more = j + 4 < n;
        for (int i = 0; i < n; i += 4) {
            if (more && (i & 31) == 0) {  // the next four rows, as in gdn_pass_vec
                __builtin_prefetch(r0 + 4 * (size_t)n + i);
                __builtin_prefetch(r1 + 4 * (size_t)n + i);
                __builtin_prefetch(r2 + 4 * (size_t)n + i);
                __builtin_prefetch(r3 + 4 * (size_t)n + i);
            }
            __vector float a0 = ppc_load_aligned(r0 + i), a1 = ppc_load_aligned(r1 + i);
            __vector float a2 = ppc_load_aligned(r2 + i), a3 = ppc_load_aligned(r3 + i);
            if (Pend) {
                const __vector float u = ppc_load_aligned(kp + i);
                a0 = vec_madd(p0, u, a0);
                a1 = vec_madd(p1, u, a1);
                a2 = vec_madd(p2, u, a2);
                a3 = vec_madd(p3, u, a3);
            }
            const __vector float gi = ppc_load_aligned(g + i);
            a0 = vec_madd(a0, gi, nz);
            a1 = vec_madd(a1, gi, nz);
            a2 = vec_madd(a2, gi, nz);
            a3 = vec_madd(a3, gi, nz);
            ppc_store_aligned(a0, r0 + i);
            ppc_store_aligned(a1, r1 + i);
            ppc_store_aligned(a2, r2 + i);
            ppc_store_aligned(a3, r3 + i);
            const __vector float ki = ppc_load_aligned(k + i), qi = ppc_load_aligned(q + i);
            s0 = vec_madd(a0, ki, s0);
            t0 = vec_madd(a0, qi, t0);
            s1 = vec_madd(a1, ki, s1);
            t1 = vec_madd(a1, qi, t1);
            s2 = vec_madd(a2, ki, s2);
            t2 = vec_madd(a2, qi, t2);
            s3 = vec_madd(a3, ki, s3);
            t3 = vec_madd(a3, qi, t3);
        }
        ppc_store_aligned(ppc_reduce4_f32(s0, s1, s2, s3), sk + j);
        ppc_store_aligned(ppc_reduce4_f32(t0, t1, t2, t3), sq + j);
    }
}

constexpr int KDA_MAX_DIM = 512;

static inline bool kda_vec_ok(const float* state, int n) {
    return g_ppc_ssm && n <= KDA_MAX_DIM && n % 4 == 0 &&
           (reinterpret_cast<uintptr_t>(state) & 15) == 0;
}

// All tokens of one head. q, k, v, decay (log scale) and o advance by stride
// per token, beta by beta_stride.
static inline void kda_head_run(float* S, int n, int seq_len, const float* q, const float* k,
                                const float* v, const float* decay, size_t stride,
                                const float* beta, size_t beta_stride, float* o, float scale) {
    alignas(16) float g[KDA_MAX_DIM], kb[2][KDA_MAX_DIM], qb[KDA_MAX_DIM];
    alignas(16) float sk[KDA_MAX_DIM], sq[KDA_MAX_DIM], delta[KDA_MAX_DIM];
    const __vector float nz = vec_splats(-0.0f), vscale = vec_splats(scale);
    for (int t = 0; t < seq_len; ++t) {
        float* kc = kb[t & 1];
        __vector float kq = vec_splats(0.0f);
        for (int i = 0; i < n; i += 4) {
            const __vector float ki = ppc_load(k + i), qi = ppc_load(q + i);
            ppc_store_aligned(ki, kc + i);
            ppc_store_aligned(qi, qb + i);
            ppc_store_aligned(ppc_exp_f32(ppc_load(decay + i)), g + i);
            kq = vec_madd(ki, qi, kq);
        }
        alignas(16) float kq1[4];
        ppc_store_aligned(ppc_reduce4_f32(kq, kq, kq, kq), kq1);
        if (t > 0)
            kda_pass_vec<true>(S, n, g, kc, qb, kb[(t - 1) & 1], delta, sk, sq);
        else
            kda_pass_vec<false>(S, n, g, kc, qb, nullptr, nullptr, sk, sq);
        const __vector float vb = ppc_splat_f32_at(beta), vkq = ppc_load_aligned(kq1);
        for (int j = 0; j < n; j += 4) {
            const __vector float d =
                vec_madd(vec_sub(ppc_load(v + j), ppc_load_aligned(sk + j)), vb, nz);
            ppc_store_aligned(d, delta + j);
            ppc_store(vec_madd(vec_madd(d, vkq, ppc_load_aligned(sq + j)), vscale, nz), o + j);
        }
        q += stride;
        k += stride;
        v += stride;
        decay += stride;
        o += stride;
        beta += beta_stride;
    }
    if (seq_len > 0) gdn_flush_vec(S, n, delta, kb[(seq_len - 1) & 1]);
}

// p[i] = bound * sigmoid(a * (p[i] + b[i])), n % 4 == 0
static inline void kda_decay_vec(float* p, const float* b, float a, float bound, int n) {
    const __vector float one = vec_splats(1.0f), na = vec_splats(-a), vb = vec_splats(bound);
    const __vector float nz = vec_splats(-0.0f);
    for (int i = 0; i < n; i += 4) {
        const __vector float x = vec_madd(vec_add(ppc_load(p + i), ppc_load(b + i)), na, nz);
        ppc_store(ppc_div(vb, vec_add(one, cephes_exp_f32_vsx(x))), p + i);
    }
}

#endif  // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
