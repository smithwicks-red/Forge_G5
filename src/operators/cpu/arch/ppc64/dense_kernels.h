#pragma once
// AltiVec matmul for dense weights: FP32, FP16 and BF16 rows times FP32
// activations (out = a * b^T). FORGE_PPC_DENSE=0 selects the previous code.
//
// Decode (M == 1): weights are widened in registers and split across the pool
// by weight row; eight vmaddfp chains cover the 970's 8-cycle latency.
// Prefill: K is cut into L1-sized slabs, each weight tile is widened once per
// slab and reused by every activation row, 2 weight rows x 4 activation rows
// per pass from an interleaved activation panel.

#include "ppc_simd.h"
#include "../../common/quant_helpers.h"
#include "cpu/common/thread_pool.h"

#include <cstring>
#include <memory>
#include <vector>

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

// Four sign-extended binary16 values -> binary32, exact for every finite
// input. AltiVec may flush denormal operands, so subnormal halves are not
// scaled up from a denormal float: they are built as 2^-14 + m*2^-24 and
// 2^-14 is subtracted. (Inf/NaN weights are not expected and not preserved.)
static FORGE_PPC_INLINE __vector float ppc_f16_widen4(__vector signed int h) {
    const __vector unsigned int s13 = vec_splats(13u);
    const __vector unsigned int mag = vec_splats(0x0fffe000u);
    const __vector unsigned int sgn = vec_splats(0x80000000u);
    const __vector unsigned int t = vec_sl((__vector unsigned int)h, s13);
    const __vector unsigned int a = vec_and(t, mag);
    const __vector unsigned int norm = vec_add(a, vec_splats(0x38000000u));
    const __vector unsigned int bias = vec_splats(0x38800000u);  // 2^-14
    const __vector float sub = vec_sub((__vector float)vec_or(a, bias), (__vector float)bias);
    const __vector unsigned int is_sub =
        (__vector unsigned int)vec_cmpgt(vec_splats(0x00800000u), a);
    return (__vector float)vec_or(vec_sel(norm, (__vector unsigned int)sub, is_sub),
                                  vec_and(t, sgn));
}

struct PpcSrcF32 {
    using T = float;
    static FORGE_PPC_INLINE void load8(const T* p, __vector float& x, __vector float& y) {
        x = ppc_load(p);
        y = ppc_load(p + 4);
    }
    static float one(T v) { return v; }
};
struct PpcSrcF16 {
    using T = uint16_t;
    static FORGE_PPC_INLINE void load8(const T* p, __vector float& x, __vector float& y) {
        const __vector signed short v =
            (__vector signed short)ppc_load(reinterpret_cast<const unsigned char*>(p));
        x = ppc_f16_widen4(vec_unpackh(v));
        y = ppc_f16_widen4(vec_unpackl(v));
    }
    static float one(T v) { return wgt_f16_scalar(v); }
};
struct PpcSrcBF16 {
    using T = uint16_t;
    static FORGE_PPC_INLINE void load8(const T* p, __vector float& x, __vector float& y) {
        const __vector unsigned short v =
            (__vector unsigned short)ppc_load(reinterpret_cast<const unsigned char*>(p));
        const __vector unsigned short z = vec_splats((unsigned short)0);
#    ifdef __LITTLE_ENDIAN__
        x = (__vector float)vec_mergeh(z, v);
        y = (__vector float)vec_mergel(z, v);
#    else
        x = (__vector float)vec_mergeh(v, z);
        y = (__vector float)vec_mergel(v, z);
#    endif
    }
    static float one(T v) { return wgt_bf16_scalar(v); }
};

// dot(a, w) over K, a 16-byte aligned.
template <typename Src>
static inline void dense_dot_row(const float* a, const typename Src::T* w, int K, float* out) {
    __vector float s0 = vec_splats(0.0f), s1 = s0, s2 = s0, s3 = s0;
    __vector float s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    const int pf = ppc_pf_bytes();
    int k = 0;
    for (; k + 31 < K; k += 32) {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(w + k) + pf;
        ppc_dcbt_span<128>(q);  // 32 weights are 64 or 128 bytes
        __vector float w0, w1, w2, w3, w4, w5, w6, w7;
        Src::load8(w + k, w0, w1);
        Src::load8(w + k + 8, w2, w3);
        Src::load8(w + k + 16, w4, w5);
        Src::load8(w + k + 24, w6, w7);
        s0 = vec_madd(ppc_load_aligned(a + k), w0, s0);
        s1 = vec_madd(ppc_load_aligned(a + k + 4), w1, s1);
        s2 = vec_madd(ppc_load_aligned(a + k + 8), w2, s2);
        s3 = vec_madd(ppc_load_aligned(a + k + 12), w3, s3);
        s4 = vec_madd(ppc_load_aligned(a + k + 16), w4, s4);
        s5 = vec_madd(ppc_load_aligned(a + k + 20), w5, s5);
        s6 = vec_madd(ppc_load_aligned(a + k + 24), w6, s6);
        s7 = vec_madd(ppc_load_aligned(a + k + 28), w7, s7);
    }
    for (; k + 7 < K; k += 8) {
        __vector float w0, w1;
        Src::load8(w + k, w0, w1);
        s0 = vec_madd(ppc_load_aligned(a + k), w0, s0);
        s1 = vec_madd(ppc_load_aligned(a + k + 4), w1, s1);
    }
    s0 = vec_add(vec_add(vec_add(s0, s4), vec_add(s1, s5)),
                 vec_add(vec_add(s2, s6), vec_add(s3, s7)));
    if (k == K) {
        ppc_hsum_store(s0, out);
        return;
    }
    float tail = 0.0f;
    for (; k < K; ++k) tail += a[k] * Src::one(w[k]);
    *out = ppc_hsum_f32(s0) + tail;
}

// acc[r][m] += four-lane partial sums, r < R weight rows, m < 4 activation
// rows, over kv vectors. panel: vector k of rows 0..3 back to back.
template <int R>
static FORGE_PPC_INLINE void dense_tile(const float* panel, const float* w0, const float* w1,
                                        int kv, __vector float* acc) {
    __vector float a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
    __vector float b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    if (R == 2) {
        b0 = acc[4];
        b1 = acc[5];
        b2 = acc[6];
        b3 = acc[7];
    }
    for (int k = 0; k < kv; ++k) {
        const __vector float x0 = ppc_load_aligned(panel + 16 * k);
        const __vector float x1 = ppc_load_aligned(panel + 16 * k + 4);
        const __vector float x2 = ppc_load_aligned(panel + 16 * k + 8);
        const __vector float x3 = ppc_load_aligned(panel + 16 * k + 12);
        if ((k & 1) == 0) __builtin_prefetch(panel + 16 * k + 160);
        const __vector float u = ppc_load_aligned(w0 + 4 * k);
        a0 = vec_madd(x0, u, a0);
        a1 = vec_madd(x1, u, a1);
        a2 = vec_madd(x2, u, a2);
        a3 = vec_madd(x3, u, a3);
        if (R == 2) {
            const __vector float v = ppc_load_aligned(w1 + 4 * k);
            b0 = vec_madd(x0, v, b0);
            b1 = vec_madd(x1, v, b1);
            b2 = vec_madd(x2, v, b2);
            b3 = vec_madd(x3, v, b3);
        }
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
    if (R == 2) {
        acc[4] = b0;
        acc[5] = b1;
        acc[6] = b2;
        acc[7] = b3;
    }
}

struct PpcAlignedFloats {
    std::vector<float> raw;
    float* p;
    explicit PpcAlignedFloats(size_t n) : raw(n + 32) {
        const uintptr_t v = reinterpret_cast<uintptr_t>(raw.data());
        p = reinterpret_cast<float*>((v + 127) & ~uintptr_t(127));
    }
};

template <typename Src>
static inline void gemm_dense_transB_ppc(const float* a, const typename Src::T* b, float* out,
                                         int M, int K, int N) {
    if (M <= 0 || N <= 0) return;
    if (M < 4) {
        const size_t stride = ((size_t)K + 3) & ~size_t(3);
        std::unique_ptr<PpcAlignedFloats> copy;
        const float* ap = a;
        size_t as = K;
        if ((reinterpret_cast<uintptr_t>(a) & 15) != 0 || (M > 1 && stride != (size_t)K)) {
            copy = std::make_unique<PpcAlignedFloats>(stride * M);
            for (int m = 0; m < M; ++m)
                std::memcpy(copy->p + stride * m, a + (size_t)m * K, K * sizeof(float));
            ap = copy->p;
            as = stride;
        }
        // ~8K weights: below that, waking the other CPU costs more than it saves.
        const int chunk = std::max(1, 8192 / std::max(1, K));
        parallel_for_chunks(N, chunk, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n)
                for (int m = 0; m < M; ++m)
                    dense_dot_row<Src>(ap + as * m, b + (size_t)n * K, K, out + (size_t)m * N + n);
        });
        return;
    }
    constexpr int KC = 512;  // floats per slab: 8 widened rows = 16 KB
    constexpr int NT = 8;
    const int MG = (M + 3) / 4;
    const int Kp = (K + 3) & ~3;
    // Interleaved activations, slab by slab: slab k0 of group g starts at
    // k0 * 4 * MG + g * 4 * slab_len.
    PpcAlignedFloats panels((size_t)Kp * 4 * MG);
    parallel_for_chunks(MG, 1, [&](int g0, int g1) {
        float t[4];
        for (int g = g0; g < g1; ++g)
            for (int k0 = 0; k0 < Kp; k0 += KC) {
                const int kl = std::min(KC, Kp - k0);
                float* d = panels.p + (size_t)k0 * 4 * MG + (size_t)g * 4 * kl;
                for (int r = 0; r < 4; ++r) {
                    const int m = 4 * g + r;
                    if (m >= M) {
                        for (int k = 0; k < kl; k += 4) std::memset(d + 4 * k + 4 * r, 0, 16);
                        continue;
                    }
                    const float* s = a + (size_t)m * K + k0;
                    int k = 0;
                    for (; k < kl && k0 + k + 4 <= K; k += 4)
                        ppc_store_aligned(ppc_load(s + k), d + 4 * k + 4 * r);
                    if (k < kl) {
                        for (int j = 0; j < 4; ++j) t[j] = k0 + k + j < K ? s[k + j] : 0.0f;
                        std::memcpy(d + 4 * k + 4 * r, t, 16);
                    }
                }
            }
    });
    parallel_for_chunks(N, NT, [&](int n0, int n1) {
        const int rows = n1 - n0;
        PpcAlignedFloats wbuf((size_t)KC * NT);
        // Four-lane partial sums, eight vectors per (weight pair, row group).
        PpcAlignedFloats full((size_t)32 * ((rows + 1) / 2) * MG);  // zeroed
        for (int k0 = 0; k0 < Kp; k0 += KC) {
            const int kl = std::min(KC, Kp - k0);
            const float* pan = panels.p + (size_t)k0 * 4 * MG;
            for (int nt = 0; nt < rows; nt += NT) {
                const int nr = std::min(NT, rows - nt);
                for (int r = 0; r < nr; ++r) {
                    const typename Src::T* w = b + (size_t)(n0 + nt + r) * K + k0;
                    float* d = wbuf.p + (size_t)r * KC;
                    int k = 0;
                    for (; k + 8 <= kl && k0 + k + 8 <= K; k += 8) {
                        __vector float x, y;
                        Src::load8(w + k, x, y);
                        ppc_store_aligned(x, d + k);
                        ppc_store_aligned(y, d + k + 4);
                    }
                    for (; k < kl; ++k) d[k] = k0 + k < K ? Src::one(w[k]) : 0.0f;
                }
                for (int g = 0; g < MG; ++g) {
                    const float* p = pan + (size_t)g * 4 * kl;
                    for (int r = 0; r < nr; r += 2) {
                        __vector float* acc = reinterpret_cast<__vector float*>(
                            full.p + 32 * ((size_t)((nt + r) / 2) * MG + g));
                        if (r + 1 < nr)
                            dense_tile<2>(p, wbuf.p + (size_t)r * KC, wbuf.p + (size_t)(r + 1) * KC,
                                          kl / 4, acc);
                        else
                            dense_tile<1>(p, wbuf.p + (size_t)r * KC, nullptr, kl / 4, acc);
                    }
                }
            }
        }
        for (int r = 0; r < rows; ++r)
            for (int m = 0; m < M; ++m)
                ppc_hsum_store(ppc_load_aligned(full.p + 32 * ((size_t)(r / 2) * MG + m / 4) +
                                                16 * (r & 1) + 4 * (m & 3)),
                               out + (size_t)m * N + n0 + r);
    });
}

#endif  // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
