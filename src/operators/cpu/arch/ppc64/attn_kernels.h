#pragma once
// PowerPC64 VSX attention building-block kernels.
// Provides dot product, scale, and fused-multiply-add for online-softmax
// attention (both decode and prefill paths).

#include <algorithm>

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
// Used by the tiled prefill attention (QK^T and PV, tiles of 64). The scalar
// loop is kept as the FORGE_PPC_PATTN=0 path. The AltiVec path is a register-
// blocked R x (4*NV) microkernel (R <= 4 rows, NV <= 4 vectors = 16 columns):
// per k it loads NV B vectors and splats R A values (taken from one A vector
// per 4 k, so no scalar->vector moves), giving R*NV vmaddfp per k from
// registers. Each C element still accumulates a_k * b_k in ascending k with a
// fused multiply-add, the same sequence as the scalar loop under GCC's default
// fp-contract=fast.
static inline void simd_gemm_scalar(float* C, const float* A, const float* B, int M, int K, int N) {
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

template <bool AL>
static FORGE_PPC_INLINE __vector float sg_ld(const float* p) {
    if constexpr (AL) return ppc_load_aligned(p);
    else return ppc_load(p);
}

// vspltw from a register. GCC lowers vec_splat of a freshly loaded vector to
// lwz/stw/lvewx + vspltw (a load-hit-store per splat on the 970; job 039
// measured simd_gemm at 1.44 MAC/cycle), so force the register form.
template <int L>
static FORGE_PPC_INLINE __vector float sg_splat(__vector float v) {
#if defined(__LITTLE_ENDIAN__)
    return vec_splat(v, L);  // vspltw numbers lanes big-endian
#else
    __vector float r;
    __asm__("vspltw %0,%1,%2" : "=v"(r) : "v"(v), "i"(L));
    return r;
#endif
}

template <bool AL, int R, int NV>
static FORGE_PPC_INLINE void sg_kernel(float* C, const float* A, const float* B, int K, int N,
                                       int lda) {
    __vector float acc[R][NV];
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < NV; ++v) acc[r][v] = sg_ld<AL>(C + (size_t)r * N + 4 * v);
    int k = 0;
    for (; k + 3 < K; k += 4) {
        __vector float av[R];
        for (int r = 0; r < R; ++r) {
            av[r] = sg_ld<AL>(A + (size_t)r * lda + k);
        }
#define FORGE_SG_STEP(L)                                                                 \
        {                                                                                \
            const float* br = B + (size_t)(k + L) * N;                                   \
            __vector float bv[NV];                                                       \
            for (int v = 0; v < NV; ++v) bv[v] = sg_ld<AL>(br + 4 * v);                 \
            for (int r = 0; r < R; ++r) {                                                \
                const __vector float a = sg_splat<L>(av[r]);                             \
                for (int v = 0; v < NV; ++v) acc[r][v] = vec_madd(a, bv[v], acc[r][v]); \
            }                                                                            \
        }
        FORGE_SG_STEP(0) FORGE_SG_STEP(1) FORGE_SG_STEP(2) FORGE_SG_STEP(3)
#undef FORGE_SG_STEP
    }
    for (; k < K; ++k) {
        const float* br = B + (size_t)k * N;
        __vector float bv[NV];
        for (int v = 0; v < NV; ++v) bv[v] = sg_ld<AL>(br + 4 * v);
        for (int r = 0; r < R; ++r) {
            const __vector float a = vec_splats(A[(size_t)r * lda + k]);
            for (int v = 0; v < NV; ++v) acc[r][v] = vec_madd(a, bv[v], acc[r][v]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < NV; ++v) {
            if constexpr (AL) vec_st(acc[r][v], 0, C + (size_t)r * N + 4 * v);
            else ppc_store(acc[r][v], C + (size_t)r * N + 4 * v);
        }
}

template <bool AL, int R>
static FORGE_PPC_INLINE void sg_rows(float* C, const float* A, const float* B, int K, int N) {
    int n = 0;
    for (; n + 15 < N; n += 16) sg_kernel<AL, R, 4>(C + n, A, B + n, K, N, K);
    for (; n + 3 < N; n += 4) sg_kernel<AL, R, 1>(C + n, A, B + n, K, N, K);
    for (; n < N; ++n)  // column tail: scalar, same k order
        for (int r = 0; r < R; ++r) {
            float c = C[(size_t)r * N + n];
            for (int k = 0; k < K; ++k) c += A[(size_t)r * K + k] * B[(size_t)k * N + n];
            C[(size_t)r * N + n] = c;
        }
}

template <bool AL>
static void simd_gemm_vec(float* C, const float* A, const float* B, int M, int K, int N) {
    int m = 0;
    for (; m + 3 < M; m += 4) sg_rows<AL, 4>(C + (size_t)m * N, A + (size_t)m * K, B, K, N);
    switch (M - m) {
        case 3: sg_rows<AL, 3>(C + (size_t)m * N, A + (size_t)m * K, B, K, N); break;
        case 2: sg_rows<AL, 2>(C + (size_t)m * N, A + (size_t)m * K, B, K, N); break;
        case 1: sg_rows<AL, 1>(C + (size_t)m * N, A + (size_t)m * K, B, K, N); break;
        default: break;
    }
}

static inline void simd_gemm(float* C, const float* A, const float* B, int M, int K, int N) {
    if (!g_ppc_pattn) return simd_gemm_scalar(C, A, B, M, K, N);
    const bool al = (((uintptr_t)C | (uintptr_t)A | (uintptr_t)B) & 15) == 0 &&
                    (K & 3) == 0 && (N & 3) == 0;
    if (al) simd_gemm_vec<true>(C, A, B, M, K, N);
    else simd_gemm_vec<false>(C, A, B, M, K, N);
}

// ---- prefill online-softmax helpers for one row of a KV tile ----
// row[0..n) holds scaled, masked scores (masked = -1e30).
// attn_tile_max_ppc: the row max (-1e30 if fully masked).
// attn_exp_row_ppc: row[j] = exp(row[j] - Mnew) with vector ppc_exp_f32,
// masked -> exactly 0 (as std::exp(-1e30 - M) gave); returns the row sum.
static inline float attn_tile_max_ppc(const float* row, int n) {
    __vector float vm = vec_splats(-1e30f);
    int j = 0;
    for (; j + 3 < n; j += 4) vm = vec_max(vm, ppc_load(row + j));
    float st[4] __attribute__((aligned(16)));
    vec_st(vm, 0, st);
    float m = std::max(std::max(st[0], st[1]), std::max(st[2], st[3]));
    for (; j < n; ++j) m = std::max(m, row[j]);
    return m;
}

// Prefill tile helpers (FORGE_PPC_PATTN=1), exact rearrangements of the
// scalar loops in flash_attn_prefill_head.
// attn_pack_kT_ppc: K_f32[d * tile_kv + tk] = k_head[(ic + tk) * kv_stride + d],
// by 4x4 word transposes. Requires tile_kv % 4 == 0 and head_dim % 4 == 0.
static inline void attn_pack_kT_ppc(float* kt, const float* k_rows, int tile_kv, int head_dim,
                                    int kv_stride) {
    typedef __vector float vf;
    for (int tk = 0; tk < tile_kv; tk += 4) {
        const float* r0 = k_rows + (size_t)tk * kv_stride;
        const float* r1 = r0 + kv_stride;
        const float* r2 = r1 + kv_stride;
        const float* r3 = r2 + kv_stride;
        for (int d = 0; d < head_dim; d += 4) {
            const vf a = ppc_load(r0 + d), b = ppc_load(r1 + d), c = ppc_load(r2 + d), e = ppc_load(r3 + d);
            const vf m0 = vec_mergeh(a, c), m1 = vec_mergeh(b, e);
            const vf m2 = vec_mergel(a, c), m3 = vec_mergel(b, e);
            ppc_store(vec_mergeh(m0, m1), kt + (size_t)d * tile_kv + tk);
            ppc_store(vec_mergel(m0, m1), kt + (size_t)(d + 1) * tile_kv + tk);
            ppc_store(vec_mergeh(m2, m3), kt + (size_t)(d + 2) * tile_kv + tk);
            ppc_store(vec_mergel(m2, m3), kt + (size_t)(d + 3) * tile_kv + tk);
        }
    }
}

// attn_scale_row_ppc: row[tk] = row[tk] * scale, or -1e30 where tk > limit
// (causal; pass limit >= n for no masking). x * scale is vmaddfp with a -0
// addend: the same single rounding as the scalar product.
static inline void attn_scale_row_ppc(float* row, int n, float scale, int limit) {
    const __vector float vs = vec_splats(scale), nz = vec_splats(-0.0f), neg = vec_splats(-1e30f);
    const __vector signed int lim = vec_splats(limit);
    __vector signed int idx = {0, 1, 2, 3};
    const __vector signed int four = vec_splats(4);
    int j = 0;
    for (; j + 3 < n; j += 4, idx = vec_add(idx, four)) {
        const __vector float x = vec_madd(ppc_load(row + j), vs, nz);
        ppc_store(vec_sel(x, neg, vec_cmpgt(idx, lim)), row + j);
    }
    for (; j < n; ++j) row[j] = j > limit ? -1e30f : row[j] * scale;
}

static inline float attn_exp_row_ppc(float* row, int n, float Mnew) {
    const __vector float vM = vec_splats(Mnew);
    const __vector float vneg = vec_splats(-1e30f);
    const __vector float vzero = vec_splats(0.0f);
    __vector float vs = vzero;
    int j = 0;
    for (; j + 3 < n; j += 4) {
        const __vector float x = ppc_load(row + j);
        const __vector unsigned int dead = (__vector unsigned int)vec_cmple(x, vneg);
        const __vector float e = vec_sel(ppc_exp_f32(x - vM), vzero, dead);
        ppc_store(e, row + j);
        vs = vs + e;
    }
    float st[4] __attribute__((aligned(16)));
    vec_st(vs, 0, st);
    float sum = ((st[0] + st[1]) + st[2]) + st[3];
    for (; j < n; ++j) {
        const float x = row[j];
        float e = 0.0f;
        if (x > -1e30f) {
            float xb[4] __attribute__((aligned(16))) = {x - Mnew, 0, 0, 0};
            vec_st(ppc_exp_f32(vec_ld(0, xb)), 0, xb);
            e = xb[0];
        }
        row[j] = e;
        sum += e;
    }
    return sum;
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
            attn_pv_row<A>(a, vr, nv, sg_splat<0>(pv));
            attn_pv_row<A>(a, vr + vstride, nv, sg_splat<1>(pv));
            attn_pv_row<A>(a, vr + 2 * vstride, nv, sg_splat<2>(pv));
            attn_pv_row<A>(a, vr + 3 * vstride, nv, sg_splat<3>(pv));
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
