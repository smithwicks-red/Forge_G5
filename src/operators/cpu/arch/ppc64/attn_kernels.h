#pragma once
// PowerPC64 VSX attention building-block kernels.
// Provides dot product, scale, and fused-multiply-add for online-softmax
// attention (both decode and prefill paths).

#include "ppc_simd.h"

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

// Horizontal sum of a __vector float (delegates to hsum_f32x4 in vec.h).
static inline float hsum_f32(__vector float v) {
    union { __vector float vf; float f[4]; } u;
    u.vf = v;
    return u.f[0] + u.f[1] + u.f[2] + u.f[3];
}

// Dot product of two float32 vectors.
// Quad-accumulator pattern for ILP (instruction-level parallelism).
static inline float dot_f32(const float* a, const float* b, int n) {
    __vector float sum0 = vec_splats(0.0f);
    __vector float sum1 = vec_splats(0.0f);
    __vector float sum2 = vec_splats(0.0f);
    __vector float sum3 = vec_splats(0.0f);

    int i = 0;
    for (; i + 15 < n; i += 16) {
        __vector float a0 = ppc_load((const float*)(a + i));
        __vector float a1 = ppc_load((const float*)(a + i + 4));
        __vector float a2 = ppc_load((const float*)(a + i + 8));
        __vector float a3 = ppc_load((const float*)(a + i + 12));
        __vector float b0 = ppc_load((const float*)(b + i));
        __vector float b1 = ppc_load((const float*)(b + i + 4));
        __vector float b2 = ppc_load((const float*)(b + i + 8));
        __vector float b3 = ppc_load((const float*)(b + i + 12));
        sum0 = vec_madd(a0, b0, sum0);
        sum1 = vec_madd(a1, b1, sum1);
        sum2 = vec_madd(a2, b2, sum2);
        sum3 = vec_madd(a3, b3, sum3);
    }
    for (; i + 3 < n; i += 4) {
        __vector float a0 = ppc_load((const float*)(a + i));
        __vector float b0 = ppc_load((const float*)(b + i));
        sum0 = vec_madd(a0, b0, sum0);
    }

    sum0 = sum0 + sum1;
    sum2 = sum2 + sum3;
    sum0 = sum0 + sum2;
    float total = hsum_f32(sum0);

    // Scalar tail
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

// Scale a float32 vector in-place: data[i] *= scale.
static inline void scale_f32(float* data, int n, float scale) {
    __vector float s = vec_splats(scale);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __vector float d0 = ppc_load((const float*)(data + i));
        __vector float d1 = ppc_load((const float*)(data + i + 4));
        __vector float d2 = ppc_load((const float*)(data + i + 8));
        __vector float d3 = ppc_load((const float*)(data + i + 12));
        ppc_store(d0 * s, (float*)(data + i));
        ppc_store(d1 * s, (float*)(data + i + 4));
        ppc_store(d2 * s, (float*)(data + i + 8));
        ppc_store(d3 * s, (float*)(data + i + 12));
    }
    for (; i + 3 < n; i += 4) {
        __vector float d = ppc_load((const float*)(data + i));
        ppc_store(d * s, (float*)(data + i));
    }
    for (; i < n; ++i) {
        data[i] *= scale;
    }
}

// Fused multiply-add: acc[i] += weight * src[i].
static inline void fmadd_f32(float* acc, const float* src, int n, float weight) {
    __vector float w = vec_splats(weight);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __vector float s0 = ppc_load((const float*)(src + i));
        __vector float s1 = ppc_load((const float*)(src + i + 4));
        __vector float s2 = ppc_load((const float*)(src + i + 8));
        __vector float s3 = ppc_load((const float*)(src + i + 12));
        __vector float a0 = ppc_load((const float*)(acc + i));
        __vector float a1 = ppc_load((const float*)(acc + i + 4));
        __vector float a2 = ppc_load((const float*)(acc + i + 8));
        __vector float a3 = ppc_load((const float*)(acc + i + 12));
        ppc_store(vec_madd(s0, w, a0), (float*)(acc + i));
        ppc_store(vec_madd(s1, w, a1), (float*)(acc + i + 4));
        ppc_store(vec_madd(s2, w, a2), (float*)(acc + i + 8));
        ppc_store(vec_madd(s3, w, a3), (float*)(acc + i + 12));
    }
    for (; i + 3 < n; i += 4) {
        __vector float s = ppc_load((const float*)(src + i));
        __vector float a = ppc_load((const float*)(acc + i));
        ppc_store(vec_madd(s, w, a), (float*)(acc + i));
    }
    for (; i < n; ++i) {
        acc[i] += weight * src[i];
    }
}

// ---- mul_vec_f32: dst[i] *= v[i] for i in [0, n) ----
static inline void mul_vec_f32(float* dst, const float* v, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __vector float a = ppc_load((const float*)(dst + i));
        __vector float b = ppc_load((const float*)(v + i));
        ppc_store(a * b, (float*)(dst + i));
    }
    for (; i < n; ++i)
        dst[i] *= v[i];
}

// ---- simd_gemm: C[M x N] += A[M x K] * B[K x N] (row-major, N contiguous) ----
// Scalar fallback for tiled prefill attention (x86 provides an AVX2 version).
// Accumulating GEMM, no internal memset / no internal OpenMP.
static inline void simd_gemm(float* C, const float* A, const float* B, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        const float* a_row = A + (size_t)m * K;
        float* c_row = C + (size_t)m * N;
        for (int kk = 0; kk < K; ++kk) {
            float av = a_row[kk];
            const float* b_row = B + (size_t)kk * N;
            for (int n = 0; n < N; ++n) c_row[n] += av * b_row[n];
        }
    }
}

// ---- attn_decode_chunk_ppc: one (head, KV-chunk) unit of decode attention ----
// Computes the unnormalized split-KV state for keys j0..j1-1:
//   m = max_j s_j,  l = sum_j exp(s_j - m),  acc[d] = sum_j exp(s_j - m) * v_j[d]
// with s_j = (q . k_j) * scale + mask[j]; positions with mask < -1e20 are skipped
// (p_j = 0), as in the scalar path. Replaces the per-key online softmax, which
// on the 970 paid two libm expf calls, a vector->scalar store/reload for the
// dot, a scalar->vector splat for the weight and an acc[] load/store per key.
// Here: 4 keys per pass with a 4x4 transpose reduce (scores are bit-identical
// to dot_f32 * scale), one vector max, vector Cephes expf (ppc_exp_f32), and acc[] kept in
// registers over 32-float column blocks. Requires head_dim % 4 == 0 and
// j1 - j0 <= ATTN_DECODE_MAX_KEYS. kstride/vstride are in floats.
constexpr int ATTN_DECODE_MAX_KEYS = 256;

template <bool A>
static FORGE_PPC_INLINE __vector float attn_ld(const float* p) {
    if constexpr (A) return ppc_load_aligned(p);
    else return ppc_load(p);
}

template <bool A>
static FORGE_PPC_INLINE __vector float attn_dot_partial(const float* q, const float* k, int n) {
    // Same accumulation order as dot_f32, up to (but not including) the hsum.
    __vector float s0 = vec_splats(0.0f), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = vec_madd(attn_ld<A>(q + i), attn_ld<A>(k + i), s0);
        s1 = vec_madd(attn_ld<A>(q + i + 4), attn_ld<A>(k + i + 4), s1);
        s2 = vec_madd(attn_ld<A>(q + i + 8), attn_ld<A>(k + i + 8), s2);
        s3 = vec_madd(attn_ld<A>(q + i + 12), attn_ld<A>(k + i + 12), s3);
    }
    for (; i + 3 < n; i += 4) s0 = vec_madd(attn_ld<A>(q + i), attn_ld<A>(k + i), s0);
    return (s0 + s1) + (s2 + s3);
}

template <bool A>
static FORGE_PPC_INLINE void attn_pv_row(__vector float* a, const float* vr, int nv,
                                         __vector float w) {
    if (nv == 8) {
        for (int c = 0; c < 8; ++c) a[c] = vec_madd(attn_ld<A>(vr + 4 * c), w, a[c]);
    } else {
        for (int c = 0; c < nv; ++c) a[c] = vec_madd(attn_ld<A>(vr + 4 * c), w, a[c]);
    }
}

template <bool A>
static inline void attn_decode_chunk_impl(const float* q, const float* k, const float* v,
                                          int64_t kstride, int64_t vstride, int j0, int j1,
                                          int head_dim, float scale, const float* mask,
                                          float* m_out, float* l_out, float* acc) {
    const int nk = j1 - j0;
    const int nk4 = (nk + 3) & ~3;
    const int nkf = nk & ~3;
    float s_buf[ATTN_DECODE_MAX_KEYS] __attribute__((aligned(16)));
    const __vector float vscale = vec_splats(scale);
    const __vector float vneg = vec_splats(-1e30f);
    const __vector float vzero = vec_splats(0.0f);
    const __vector float nzero = vec_splats(-0.0f);

    // Pass 1: scores, 4 keys at a time. Masked and tail keys get -1e30, so
    // they are never the max unless the whole chunk is dead (caller: empty).
    __vector float vmax = vneg;
    for (int t = 0; t < nk4; t += 4) {
        __vector float d0, d1, d2, d3;
        const float* kr = k + (int64_t)(j0 + t) * kstride;
        if (t + 4 <= nk) {
            d0 = attn_dot_partial<A>(q, kr, head_dim);
            d1 = attn_dot_partial<A>(q, kr + kstride, head_dim);
            d2 = attn_dot_partial<A>(q, kr + 2 * kstride, head_dim);
            d3 = attn_dot_partial<A>(q, kr + 3 * kstride, head_dim);
        } else {
            const int r = nk - t;
            d0 = attn_dot_partial<A>(q, kr, head_dim);
            d1 = r > 1 ? attn_dot_partial<A>(q, kr + kstride, head_dim) : vzero;
            d2 = r > 2 ? attn_dot_partial<A>(q, kr + 2 * kstride, head_dim) : vzero;
            d3 = vzero;
        }
        // 4x4 transpose, then ((l0+l1)+l2)+l3 per key == hsum_f32's order, so
        // each score is bit-identical to dot_f32(q, k) * scale.
        const __vector float t0 = vec_mergeh(d0, d2), t1 = vec_mergeh(d1, d3);
        const __vector float t2 = vec_mergel(d0, d2), t3 = vec_mergel(d1, d3);
        const __vector float r0 = vec_mergeh(t0, t1), r1 = vec_mergel(t0, t1);
        const __vector float r2 = vec_mergeh(t2, t3), r3 = vec_mergel(t2, t3);
        __vector float sc = vec_madd(((r0 + r1) + r2) + r3, vscale, nzero);
        float mb[4] __attribute__((aligned(16)));
        for (int u = 0; u < 4; ++u)
            mb[u] = (t + u < nk) ? (mask ? mask[j0 + t + u] : 0.0f) : -1e30f;
        const __vector float mv = vec_ld(0, mb);
        const __vector unsigned int dead =
            (__vector unsigned int)vec_cmplt(mv, vec_splats(-1e20f));
        if (mask) sc = sc + mv;
        sc = vec_sel(sc, vneg, dead);
        vec_st(sc, 0, s_buf + t);
        vmax = vec_max(vmax, sc);
    }
    {
        const __vector float a = vec_max(vmax, vec_sld(vmax, vmax, 8));
        vmax = vec_max(a, vec_sld(a, a, 4));  // every lane = max
    }
    float st[4] __attribute__((aligned(16)));
    vec_st(vmax, 0, st);
    const float m = st[0];

    // Pass 2: p_j = exp(s_j - m), dead keys -> 0.
    __vector float vl = vzero;
    if (m > -1e30f) {
        for (int t = 0; t < nk4; t += 4) {
            const __vector float sc = vec_ld(0, s_buf + t);
            const __vector unsigned int dead = (__vector unsigned int)vec_cmple(sc, vneg);
            const __vector float p = vec_sel(ppc_exp_f32(sc - vmax), vzero, dead);
            vec_st(p, 0, s_buf + t);
            vl = vl + p;
        }
    } else {
        for (int t = 0; t < nk4; t += 4) vec_st(vzero, 0, s_buf + t);
    }
    vec_st(vl, 0, st);
    *m_out = m;
    *l_out = ((st[0] + st[1]) + st[2]) + st[3];

    // Pass 3: acc = sum_j p_j * v_j, 32 columns at a time held in registers.
    for (int c0 = 0; c0 < head_dim; c0 += 32) {
        const int nv = (head_dim - c0) >= 32 ? 8 : (head_dim - c0) / 4;
        __vector float a[8];
        for (int c = 0; c < 8; ++c) a[c] = vzero;
        const float* vb = v + c0;
        int t = 0;
        for (; t < nkf; t += 4) {
            const __vector float pv = vec_ld(0, s_buf + t);
            const float* vr = vb + (int64_t)(j0 + t) * vstride;
            attn_pv_row<A>(a, vr, nv, vec_splat(pv, 0));
            attn_pv_row<A>(a, vr + vstride, nv, vec_splat(pv, 1));
            attn_pv_row<A>(a, vr + 2 * vstride, nv, vec_splat(pv, 2));
            attn_pv_row<A>(a, vr + 3 * vstride, nv, vec_splat(pv, 3));
        }
        for (; t < nk; ++t)
            attn_pv_row<A>(a, vb + (int64_t)(j0 + t) * vstride, nv, vec_splats(s_buf[t]));
        for (int c = 0; c < nv; ++c) ppc_store(a[c], acc + c0 + 4 * c);
    }
}

static inline void attn_decode_chunk_ppc(const float* q, const float* k, const float* v,
                                         int64_t kstride, int64_t vstride, int j0, int j1,
                                         int head_dim, float scale, const float* mask,
                                         float* m_out, float* l_out, float* acc) {
    const bool aligned = (((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15) == 0 &&
                         (kstride & 3) == 0 && (vstride & 3) == 0;
    if (aligned)
        attn_decode_chunk_impl<true>(q, k, v, kstride, vstride, j0, j1, head_dim, scale, mask,
                                     m_out, l_out, acc);
    else
        attn_decode_chunk_impl<false>(q, k, v, kstride, vstride, j0, j1, head_dim, scale, mask,
                                      m_out, l_out, acc);
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
