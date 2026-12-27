#pragma once
// PowerPC (AltiVec/VSX) GEMV kernels: FP32 and the 32-element block formats.
// All functions compute out = a * w^T, where a is [M, K] and w is [N, K].

#include "ppc_simd.h"
#include "scratch.h"
#include "tiled.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <memory>
#include <map>
#include <new>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>

#include "cpu/common/thread_pool.h"
#include "../../common/quant_helpers.h"

#include "vec.h"
#include "vec_dot.h"

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

// ---- FP32 GEMV: out[n] = sum_k(a[k] * w[n][k]) ----
// NR=4 row-level unrolling. Each iteration processes 4 output rows,
// dotting a[K] with 4 rows of w concurrently via VSX vec_madd.
// Supports both M=1 (decode) and M>1 (prefill / batched) by looping over
// the M dimension; each output row group is written independently.
static inline void gemv_fp32_transB_vsx(const float* a, const float* b,
                                         float* out, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        const float* a_row = a + (size_t)m * K;
        float* o_row = out + (size_t)m * N;
        const int NR = 4;
        int n = 0;
        for (; n + NR - 1 < N; n += NR) {
            __vector float acc0 = vec_splats(0.0f);
            __vector float acc1 = vec_splats(0.0f);
            __vector float acc2 = vec_splats(0.0f);
            __vector float acc3 = vec_splats(0.0f);

            int k = 0;
            for (; k + 3 < K; k += 4) {
                __vector float av = ppc_load(a_row + k);
                acc0 = vec_madd(av, ppc_load(b + (size_t)n * K + k), acc0);
                acc1 = vec_madd(av, ppc_load(b + (size_t)(n+1) * K + k), acc1);
                acc2 = vec_madd(av, ppc_load(b + (size_t)(n+2) * K + k), acc2);
                acc3 = vec_madd(av, ppc_load(b + (size_t)(n+3) * K + k), acc3);
            }
            // Scalar tail
            float sum0 = hsum_f32x4(acc0);
            float sum1 = hsum_f32x4(acc1);
            float sum2 = hsum_f32x4(acc2);
            float sum3 = hsum_f32x4(acc3);
            for (; k < K; ++k) {
                float ak = a_row[k];
                sum0 += ak * b[(size_t)n * K + k];
                sum1 += ak * b[(size_t)(n+1) * K + k];
                sum2 += ak * b[(size_t)(n+2) * K + k];
                sum3 += ak * b[(size_t)(n+3) * K + k];
            }
            o_row[n]   = sum0;
            o_row[n+1] = sum1;
            o_row[n+2] = sum2;
            o_row[n+3] = sum3;
        }
        // Remaining rows with dual-accumulator
        for (; n < N; ++n) {
            __vector float acc0 = vec_splats(0.0f);
            __vector float acc1 = vec_splats(0.0f);
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __vector float a0 = ppc_load(a_row + k);
                __vector float a1 = ppc_load(a_row + k + 4);
                acc0 = vec_madd(a0, ppc_load(b + (size_t)n * K + k), acc0);
                acc1 = vec_madd(a1, ppc_load(b + (size_t)n * K + k + 4), acc1);
            }
            for (; k + 3 < K; k += 4) {
                acc0 = vec_madd(ppc_load(a_row + k), ppc_load(b + (size_t)n * K + k), acc0);
            }
            float sum = hsum_f32x4(acc0 + acc1);
            for (; k < K; ++k) sum += a_row[k] * b[(size_t)n * K + k];
            o_row[n] = sum;
        }
    }
}

// ============================================================================
// GEMVs for the 32-element block formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0)
//
// out[m][n] = dot(a[m], w[n]). Each activation row is quantized once to Q8_0
// (activations_q8_32) into an aligned layout together with its per-block sums,
// then the weight rows are split across the thread pool. Weight values are
// widened to unsigned bytes and multiplied with vec_msum (vmsummbm: 16
// u8 x s8 multiply-adds per instruction); the formats' offsets (-8, -16, the
// Q4_1/Q5_1 minimum) are applied once per block through the activation sums.
// ============================================================================

// One activation row quantized to Q8_0: 16-byte aligned quants, scales and
// per-block quant sums.
struct activations_q8_32 {
    int nb;
    raw_scratch<int8_t> qs;  // nb * 32, host pool allocations are 64-byte aligned
    raw_scratch<float> d;
    raw_scratch<int> sum;

    activations_q8_32(const float* a, int K)
        : nb(K / 32), qs((size_t)(K / 32) * 32), d(K / 32), sum(K / 32) {
#if !defined(__LITTLE_ENDIAN__)
        if (g_ppc_qact) {
            quantize_vec(a);
            return;
        }
#endif
        quantize_scalar(a);
    }

    // quantize_row_q8_0_act (scalar), then the per-block sums.
    void quantize_scalar(const float* a) {
        raw_scratch<block_q8_0_act> blocks(nb);
        quantize_row_q8_0_act(a, blocks.data(), nb * 32);
        for (int i = 0; i < nb; ++i) {
            std::memcpy(qs.data() + (size_t)i * 32, blocks[i].qs, 32);
            d[i] = blocks[i].d;
            int s = 0;
            for (int j = 0; j < 32; ++j)
                s += blocks[i].qs[j];
            sum[i] = s;
        }
    }

#if !defined(__LITTLE_ENDIAN__)
    // FORGE_PPC_QACT=1: the same quantization in AltiVec, bit-identical to
    // quantize_scalar for finite inputs (NaN inputs are undefined in both). |x|max by vec_max; d = amax / 127 and
    // its reciprocal stay scalar (one IEEE divide each, as before); x * id is
    // vmaddfp with a -0 addend (one rounding = the scalar product); the
    // +-0.5, the clamp and the truncation (vctsxs) match the scalar steps.
    // Blocks with amax < 2^-60 take the scalar code (denormal inputs); above
    // that, a flushed denormal input or product rounds to 0 either way.
    void quantize_vec(const float* a) {
        typedef __vector float vf;
        const vf nzero = vec_splats(-0.0f), zero = vec_splats(0.0f);
        const vf half = vec_splats(0.5f), nhalf = vec_splats(-0.5f);
        const vf hi = vec_splats(127.0f), lo = vec_splats(-128.0f);
        const __vector signed int izero = vec_splats(0);
        typedef __vector unsigned int vu;
        const vu sm = vec_splats(0x7fffffffu);
        // Pass 1: |x| max per block, as an unsigned max of the sign-cleared bit
        // patterns (order-preserving for non-negative floats, and blind to
        // VSCR[NJ], which would flush denormals in vmaxfp).
        raw_scratch<float> am((size_t)nb * 4), rid(nb);
        for (int i = 0; i < nb; ++i) {
            const float* p = a + (size_t)i * 32;
            if (g_ppc_pf_bytes)
                for (int b = 64; b < 96; b += 8) __builtin_prefetch(p + b);
            vu m0 = vec_and((vu)ppc_load(p), sm), m1 = vec_and((vu)ppc_load(p + 4), sm);
            vu m2 = vec_and((vu)ppc_load(p + 8), sm), m3 = vec_and((vu)ppc_load(p + 12), sm);
            m0 = vec_max(m0, vec_and((vu)ppc_load(p + 16), sm));
            m1 = vec_max(m1, vec_and((vu)ppc_load(p + 20), sm));
            m2 = vec_max(m2, vec_and((vu)ppc_load(p + 24), sm));
            m3 = vec_max(m3, vec_and((vu)ppc_load(p + 28), sm));
            m0 = vec_max(vec_max(m0, m1), vec_max(m2, m3));
            m0 = vec_max(m0, vec_sld(m0, m0, 8));
            m0 = vec_max(m0, vec_sld(m0, m0, 4));
            vec_st((vf)m0, 0, am.data() + (size_t)i * 4);
        }
        // Pass 2: the scalar divides, away from the stores above and the loads
        // below (each would be a load-hit-store on the 970 if done per block).
        // Blocks with a tiny max are marked with rid = 0 and d < 0.
        for (int i = 0; i < nb; ++i) {
            const float amax = am[(size_t)i * 4];
            const float dd = amax / 127.0f;
            if (amax > 0.0f && amax < 0x1p-60f) {
                d[i] = -1.0f;
                rid[i] = 0.0f;
            } else {
                d[i] = dd;
                rid[i] = (amax > 0.0f) ? (1.0f / dd) : 0.0f;
            }
        }
        for (int i = 0; i < nb; ++i) {
            const float* p = a + (size_t)i * 32;
            if (d[i] < 0.0f) {
                // Tiny block: AltiVec may flush denormal inputs (VSCR[NJ]) where the
                // scalar code multiplies them by a huge or infinite 1/d. Keep the
                // scalar result exactly.
                block_q8_0_act blk;
                quantize_row_q8_0_act(p, &blk, 32);
                std::memcpy(qs.data() + (size_t)i * 32, blk.qs, 32);
                d[i] = blk.d;
                int s = 0;
                for (int j = 0; j < 32; ++j) s += blk.qs[j];
                sum[i] = s;
                continue;
            }
            const vf idv = ppc_splat_f32_at(rid.data() + i);
            __vector signed int q[8];
#pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) {
                vf y = vec_madd(ppc_load(p + 4 * j), idv, nzero);
                y = vec_add(y, vec_sel(nhalf, half, (__vector __bool int)vec_cmpge(y, zero)));
                y = vec_max(vec_min(y, hi), lo);
                q[j] = vec_cts(y, 0);
            }
            const __vector signed char b0 = vec_packs(vec_packs(q[0], q[1]), vec_packs(q[2], q[3]));
            const __vector signed char b1 = vec_packs(vec_packs(q[4], q[5]), vec_packs(q[6], q[7]));
            int8_t* o = qs.data() + (size_t)i * 32;
            vec_st(b0, 0, o);
            vec_st(b1, 16, o);
            const __vector signed int s4 = vec_sums(vec_sum4s(b1, vec_sum4s(b0, izero)), izero);
            vec_ste(vec_splat(s4, 3), 0, sum.data() + i);
        }
    }
#endif

    // Prefill only: the quants of each group of 4 blocks re-laid so that
    // 16-byte vector j holds bytes [4j, 4j + 4) of the 4 blocks in turn
    // (block-interleaved words). Paired with the same interleave of the weight
    // quants, vmsummbm lane b then accumulates block b's dot product directly,
    // so the 4x4 lane reduction per block group disappears (dot_q32_x4i_range).
    scratch_vec<int8_t> qsi;
    void interleave() {
        const int nb4 = nb & ~3;
        qsi.resize((size_t)nb4 * 32);
#if !defined(__LITTLE_ENDIAN__)
        if (g_ppc_qact) {
            // Same word transpose as q32_w_interleave, on aligned vectors.
            typedef __vector unsigned int vui;
            for (int g = 0; g < nb4; g += 4) {
                const int8_t* src = qs.data() + (size_t)g * 32;
                int8_t* dst = qsi.data() + (size_t)g * 32;
                for (int half = 0; half < 2; ++half) {
                    const vui w0 = (vui)vec_ld(16 * half, src), w1 = (vui)vec_ld(32 + 16 * half, src);
                    const vui w2 = (vui)vec_ld(64 + 16 * half, src), w3 = (vui)vec_ld(96 + 16 * half, src);
                    const vui m0 = vec_mergeh(w0, w2), m1 = vec_mergeh(w1, w3);
                    const vui m2 = vec_mergel(w0, w2), m3 = vec_mergel(w1, w3);
                    vec_st(vec_mergeh(m0, m1), 64 * half, (unsigned int*)dst);
                    vec_st(vec_mergel(m0, m1), 64 * half + 16, (unsigned int*)dst);
                    vec_st(vec_mergeh(m2, m3), 64 * half + 32, (unsigned int*)dst);
                    vec_st(vec_mergel(m2, m3), 64 * half + 48, (unsigned int*)dst);
                }
            }
            return;
        }
#endif
        for (int g = 0; g < nb4; g += 4)
            for (int j = 0; j < 8; ++j)
                for (int b = 0; b < 4; ++b)
                    std::memcpy(qsi.data() + (size_t)g * 32 + j * 16 + b * 4,
                                qs.data() + (size_t)(g + b) * 32 + j * 4, 4);
    }
};

// 16 bytes of qh bits -> 16 or 0 per element. bits = the qh bytes in
// memory order; elements [0,16) use qh bytes 0-1, [16,32) bytes 2-3.
static FORGE_PPC_INLINE __vector unsigned char q5_high_bits(__vector unsigned char bits, int half) {
    static const __vector unsigned char sel_lo = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const __vector unsigned char sel_hi = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const __vector unsigned char bit = {1, 2, 4, 8, 16, 32, 64, 128,
                                               1, 2, 4, 8, 16, 32, 64, 128};
    const __vector unsigned char spread = vec_perm(bits, bits, half ? sel_hi : sel_lo);
    const __vector unsigned char clear =
        (__vector unsigned char)vec_cmpeq(vec_and(spread, bit), vec_splats((unsigned char)0));
    return vec_andc(vec_splats((unsigned char)16), clear);
}

// Row dot products. blk points at the row's first block; q8 is one activation
// row.
static inline float dot_q4_0_row_ppc(const uint8_t* blk, const activations_q8_32& q8) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector signed int zero = vec_splats(0);
    float acc = 0.0f;
    for (int i = 0; i < q8.nb; ++i, blk += 18) {
        // ggml layout: byte j holds element j (low nibble) and j+16 (high)
        const __vector unsigned char b = ppc_load(blk + 2);
        const int8_t* a = q8.qs.data() + (size_t)i * 32;
        __vector signed int s = ppc_msum_u8s8(b & m4, ppc_load_aligned(a), zero);
        s = ppc_msum_u8s8(vec_sr(b, s4), ppc_load_aligned(a + 16), s);
        acc += ppc_half_at(blk) * q8.d[i] * (float)(ppc_hsum_i32(s) - 8 * q8.sum[i]);
    }
    return acc;
}

static inline float dot_q4_1_row_ppc(const uint8_t* blk, const activations_q8_32& q8) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector signed int zero = vec_splats(0);
    float acc = 0.0f;
    for (int i = 0; i < q8.nb; ++i, blk += 20) {
        const __vector unsigned char b = ppc_load(blk + 4);
        const int8_t* a = q8.qs.data() + (size_t)i * 32;
        __vector signed int s = ppc_msum_u8s8(b & m4, ppc_load_aligned(a), zero);
        s = ppc_msum_u8s8(vec_sr(b, s4), ppc_load_aligned(a + 16), s);
        acc += q8.d[i] * (ppc_half_at(blk) * (float)ppc_hsum_i32(s) +
                          ppc_half_at(blk + 2) * (float)q8.sum[i]);
    }
    return acc;
}

// Q5_0/Q5_1: qh (4 bytes) at qh_off, qs (16 bytes) at qh_off + 4.
static inline int q5_dot_ppc(const uint8_t* blk, int qh_off, const int8_t* a) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char h = ppc_load(blk + qh_off);
    const __vector unsigned char b = ppc_load(blk + qh_off + 4);
    __vector signed int s = ppc_msum_u8s8((b & m4) | q5_high_bits(h, 0), ppc_load_aligned(a),
                                          vec_splats(0));
    s = ppc_msum_u8s8(vec_sr(b, s4) | q5_high_bits(h, 1), ppc_load_aligned(a + 16), s);
    return ppc_hsum_i32(s);
}

static inline float dot_q5_0_row_ppc(const uint8_t* blk, const activations_q8_32& q8) {
    float acc = 0.0f;
    for (int i = 0; i < q8.nb; ++i, blk += 22) {
        const int dot = q5_dot_ppc(blk, 2, q8.qs.data() + (size_t)i * 32);
        acc += ppc_half_at(blk) * q8.d[i] * (float)(dot - 16 * q8.sum[i]);
    }
    return acc;
}

static inline float dot_q5_1_row_ppc(const uint8_t* blk, const activations_q8_32& q8) {
    float acc = 0.0f;
    for (int i = 0; i < q8.nb; ++i, blk += 24) {
        const int dot = q5_dot_ppc(blk, 4, q8.qs.data() + (size_t)i * 32);
        acc += q8.d[i] * (ppc_half_at(blk) * (float)dot + ppc_half_at(blk + 2) * (float)q8.sum[i]);
    }
    return acc;
}

static inline float dot_q8_0_row_ppc(const uint8_t* blk, const activations_q8_32& q8) {
    const __vector signed int zero = vec_splats(0);
    float acc = 0.0f;
    for (int i = 0; i < q8.nb; ++i, blk += 34) {
        const __vector signed char w0 = ppc_load((const int8_t*)(blk + 2));
        const __vector signed char w1 = ppc_load((const int8_t*)(blk + 18));
        const int8_t* a = q8.qs.data() + (size_t)i * 32;
        const __vector signed char a0 = ppc_load_aligned(a);
        const __vector signed char a1 = ppc_load_aligned(a + 16);
        // signed x signed: widen through vmulesb/vmulosb
        __vector signed int s = vec_sum4s(vec_mule(w0, a0), zero);
        s = vec_sum4s(vec_mulo(w0, a0), s);
        s = vec_sum4s(vec_mule(w1, a1), s);
        s = vec_sum4s(vec_mulo(w1, a1), s);
        acc += ppc_half_at(blk) * q8.d[i] * (float)ppc_hsum_i32(s);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Vector-epilogue row dots (big-endian AltiVec: G4/G5).
//
// The row dots above finish every 32-element block in scalar code: vsumsws +
// vec_extract (VR -> GPR), an fp16 bit cast and an int -> float conversion,
// each a store/load round trip that the 970 punishes as a load-hit-store.
// These process four blocks at a time and keep everything in vector
// registers: the four blocks' int32 partials are transposed into one vector
// of block sums, the activation-sum correction is applied as a vector, the
// four fp16 scales are gathered with lvehx and converted in-register, and
// the products accumulate in a float vector reduced once per row.
//
// BB = block bytes; Body(blk, a) returns the block's int32 partials;
// SHIFT >= 0: value offset 2^SHIFT subtracted via the activation sums
// (Q8_0 as u8: 128, Q4_0: 8, Q5_0: 16); SHIFT < 0: fp16 minimum at blk + 2
// (Q4_1, Q5_1).
// ---------------------------------------------------------------------------
#if !defined(__LITTLE_ENDIAN__)
#    define FORGE_PPC_VEC_EPILOGUE 1

// Finish one 4-block group: t = the four blocks' int32 dot sums, dw / mw =
// the blocks' fp16 scale / minimum as floats.
template <int SHIFT>
static FORGE_PPC_INLINE void q32_epi4_dw(__vector signed int t, __vector signed int sums,
                                         __vector float da, __vector float dw, __vector float mw,
                                         __vector float& acc0, __vector float& acc1) {
    const __vector float nzero = vec_splats(-0.0f);
    if (SHIFT >= 0) {
        const __vector signed int dot =
            vec_sub(t, vec_sl(sums, vec_splats((unsigned int)(SHIFT < 0 ? 0 : SHIFT))));
        acc0 = vec_madd(vec_ctf(dot, 0), vec_madd(dw, da, nzero), acc0);
    } else {
        acc0 = vec_madd(vec_ctf(t, 0), vec_madd(dw, da, nzero), acc0);
        acc1 = vec_madd(vec_ctf(sums, 0), vec_madd(mw, da, nzero), acc1);
    }
}

template <int BB, int SHIFT>
static FORGE_PPC_INLINE __vector float q32_mw(const uint8_t* blk) {
    if (SHIFT >= 0) return vec_splats(0.0f);
    return ppc_half4_to_f32(blk + 2, blk + BB + 2, blk + 2 * BB + 2, blk + 3 * BB + 2);
}

template <int BB, int SHIFT>
static FORGE_PPC_INLINE void q32_epi4(const uint8_t* blk, __vector signed int t, __vector signed int sums,
                                      __vector float da, __vector float& acc0, __vector float& acc1) {
    const __vector float dw = ppc_half4_to_f32(blk, blk + BB, blk + 2 * BB, blk + 3 * BB);
    q32_epi4_dw<SHIFT>(t, sums, da, dw, q32_mw<BB, SHIFT>(blk), acc0, acc1);
}

template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE float q32_tail(const uint8_t* blk, const int8_t* qa, const activations_q8_32& q8, int i,
                             Body body) {
    float r = 0.0f;
    for (; i < q8.nb; ++i, blk += BB, qa += 32) {
        const int dot = ppc_hsum_i32(body(blk, qa));
        if (SHIFT >= 0)
            r += ppc_half_at(blk) * q8.d[i] * (float)(dot - (q8.sum[i] << (SHIFT < 0 ? 0 : SHIFT)));
        else
            r += q8.d[i] * (ppc_half_at(blk) * (float)dot + ppc_half_at(blk + 2) * (float)q8.sum[i]);
    }
    return r;
}

template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void dot_q32_row_vepi_st(const uint8_t* blk, const activations_q8_32& q8, Body body,
                                                 float* out) {
    const int nb = q8.nb;
    const int pf = ppc_pf_bytes();
    const int pfs = g_ppc_pfs;
    const int8_t* qa = q8.qs.data();
    __vector float acc0 = vec_splats(0.0f);
    __vector float acc1 = vec_splats(0.0f);
    int i = 0;
    for (; i + 4 <= nb; i += 4, blk += 4 * BB, qa += 128) {
        if (pf) ppc_pf_head<4 * BB>(blk, pf);
        if (pfs) ppc_stream_ahead<4 * BB>(blk, pfs);
        const __vector signed int t = ppc_reduce4_i32(body(blk, qa), body(blk + BB, qa + 32),
                                                      body(blk + 2 * BB, qa + 64),
                                                      body(blk + 3 * BB, qa + 96));
        q32_epi4<BB, SHIFT>(blk, t, vec_ld(0, q8.sum.data() + i), vec_ld(0, q8.d.data() + i), acc0,
                            acc1);
    }
    if (i == nb)  // the usual case: no scalar tail, result stored from the VR
        ppc_hsum_store(vec_add(acc0, acc1), out);
    else
        *out = ppc_hsum_f32(vec_add(acc0, acc1)) + q32_tail<BB, SHIFT>(blk, qa, q8, i, body);
}
template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE float dot_q32_row_vepi(const uint8_t* blk, const activations_q8_32& q8, Body body) {
    float r;
    dot_q32_row_vepi_st<BB, SHIFT>(blk, q8, body, &r);
    return r;
}

// Two weight rows per pass: the activation quants, sums and scales are loaded
// once for both rows, and each row's block loads overlap the other's math.
template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void dot_q32_rows2_vepi(const uint8_t* b0, const uint8_t* b1,
                                      const activations_q8_32& q8, Body body, float* r0,
                                      float* r1) {
    const int nb = q8.nb;
    const int pf = ppc_pf_bytes();
    const int8_t* qa = q8.qs.data();
    __vector float x0 = vec_splats(0.0f), x1 = vec_splats(0.0f);
    __vector float y0 = vec_splats(0.0f), y1 = vec_splats(0.0f);
    int i = 0;
    for (; i + 4 <= nb; i += 4, b0 += 4 * BB, b1 += 4 * BB, qa += 128) {
        if (pf) {
            ppc_dcbt_span<4 * BB>(b0 + pf);
            ppc_dcbt_span<4 * BB>(b1 + pf);
        }
        const __vector signed char a0 = ppc_load_aligned(qa), a1 = ppc_load_aligned(qa + 16);
        const __vector signed char a2 = ppc_load_aligned(qa + 32), a3 = ppc_load_aligned(qa + 48);
        const __vector signed char a4 = ppc_load_aligned(qa + 64), a5 = ppc_load_aligned(qa + 80);
        const __vector signed char a6 = ppc_load_aligned(qa + 96), a7 = ppc_load_aligned(qa + 112);
        const __vector signed int t0 =
            ppc_reduce4_i32(body.v(b0, a0, a1), body.v(b0 + BB, a2, a3),
                            body.v(b0 + 2 * BB, a4, a5), body.v(b0 + 3 * BB, a6, a7));
        const __vector signed int t1 =
            ppc_reduce4_i32(body.v(b1, a0, a1), body.v(b1 + BB, a2, a3),
                            body.v(b1 + 2 * BB, a4, a5), body.v(b1 + 3 * BB, a6, a7));
        const __vector signed int sums = vec_ld(0, q8.sum.data() + i);
        const __vector float da = vec_ld(0, q8.d.data() + i);
        q32_epi4<BB, SHIFT>(b0, t0, sums, da, x0, x1);
        q32_epi4<BB, SHIFT>(b1, t1, sums, da, y0, y1);
    }
    *r0 = ppc_hsum_f32(vec_add(x0, x1)) + q32_tail<BB, SHIFT>(b0, qa, q8, i, body);
    *r1 = ppc_hsum_f32(vec_add(y0, y1)) + q32_tail<BB, SHIFT>(b1, qa, q8, i, body);
}

// Block bodies: v(b, a_lo, a_hi) gives the block's int32 partials from
// already-loaded activation vectors; operator()(b, a) loads them itself.
// msum of a block's two unpacked u8 halves against one activation block.
static FORGE_PPC_INLINE __vector signed int q32_msum2(__vector unsigned char u0, __vector unsigned char u1,
                                                     __vector signed char a0, __vector signed char a1) {
    return ppc_msum_u8s8(u1, a1, ppc_msum_u8s8(u0, a0, vec_splats(0)));
}

template <typename D>
struct q32_body {
    // (a typedef: GCC mis-parses "always_inline __vector signed int" as int
    // in a class template member declaration)
    typedef __vector signed int vsi;
    static FORGE_PPC_INLINE vsi v(const uint8_t* b, __vector signed char a0,
                                                 __vector signed char a1) {
        __vector unsigned char u0, u1;
        D::u(b, u0, u1);
        return q32_msum2(u0, u1, a0, a1);
    }
    FORGE_PPC_INLINE vsi operator()(const uint8_t* b, const int8_t* a) const {
        return v(b, ppc_load_aligned(a), ppc_load_aligned(a + 16));
    }
};

struct q8_0_body : q32_body<q8_0_body> {
    // w + 128 as unsigned bytes: one vmsummbm per 16 values instead of
    // vmulesb/vmulosb + two vsum4sbs; the 128 * sum(a) is removed per block.
    static FORGE_PPC_INLINE void u(const uint8_t* b, __vector unsigned char& u0, __vector unsigned char& u1) {
        const __vector unsigned char bias = vec_splats((unsigned char)0x80);
        u0 = vec_xor(ppc_load(b + 2), bias);
        u1 = vec_xor(ppc_load(b + 18), bias);
    }
};

template <int QS_OFF>
struct q4_body : q32_body<q4_body<QS_OFF>> {
    static FORGE_PPC_INLINE void u(const uint8_t* b, __vector unsigned char& u0, __vector unsigned char& u1) {
        const __vector unsigned char x = ppc_load(b + QS_OFF);
        u0 = vec_and(x, vec_splats((unsigned char)0x0F));
        u1 = vec_sr(x, vec_splats((unsigned char)4));
    }
};

template <int QH_OFF>
struct q5_body : q32_body<q5_body<QH_OFF>> {
    static FORGE_PPC_INLINE void u(const uint8_t* b, __vector unsigned char& u0, __vector unsigned char& u1) {
        const __vector unsigned char h = ppc_load(b + QH_OFF);
        const __vector unsigned char x = ppc_load(b + QH_OFF + 4);
        u0 = vec_or(vec_and(x, vec_splats((unsigned char)0x0F)), q5_high_bits(h, 0));
        u1 = vec_or(vec_sr(x, vec_splats((unsigned char)4)), q5_high_bits(h, 1));
    }
};

// Prefill microkernel: one weight row against four activation rows. Each
// group of four weight blocks is loaded, unpacked and its scales converted
// once, then reused for the four rows (the per-row path redid all of that for
// every prompt token). Per row the arithmetic and its order are exactly those
// of dot_q32_row_vepi, so the results are bit-identical.
template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void dot_q32_row_x4_vepi(const uint8_t* blk,
                                                 const activations_q8_32* const* q, float* r) {
    const int nb = q[0]->nb;
    const int pf = ppc_pf_bytes();
    __vector float acc0[4], acc1[4];
    for (int k = 0; k < 4; ++k) acc0[k] = acc1[k] = vec_splats(0.0f);
    int i = 0;
    for (; i + 4 <= nb; i += 4, blk += 4 * BB) {
        if (pf) ppc_pf_head<4 * BB>(blk, pf);
        __vector unsigned char w[8];
        for (int k = 0; k < 4; ++k) Body::u(blk + k * BB, w[2 * k], w[2 * k + 1]);
        const __vector float dw = ppc_half4_to_f32(blk, blk + BB, blk + 2 * BB, blk + 3 * BB);
        const __vector float mw = q32_mw<BB, SHIFT>(blk);
        for (int k = 0; k < 4; ++k) {
            const int8_t* qa = q[k]->qs.data() + (size_t)i * 32;
            const __vector signed int t = ppc_reduce4_i32(
                q32_msum2(w[0], w[1], ppc_load_aligned(qa), ppc_load_aligned(qa + 16)),
                q32_msum2(w[2], w[3], ppc_load_aligned(qa + 32), ppc_load_aligned(qa + 48)),
                q32_msum2(w[4], w[5], ppc_load_aligned(qa + 64), ppc_load_aligned(qa + 80)),
                q32_msum2(w[6], w[7], ppc_load_aligned(qa + 96), ppc_load_aligned(qa + 112)));
            q32_epi4_dw<SHIFT>(t, vec_ld(0, q[k]->sum.data() + i), vec_ld(0, q[k]->d.data() + i), dw,
                               mw, acc0[k], acc1[k]);
        }
    }
    for (int k = 0; k < 4; ++k)
        r[k] = ppc_hsum_f32(vec_add(acc0[k], acc1[k])) +
               q32_tail<BB, SHIFT>(blk, q[k]->qs.data() + (size_t)i * 32, *q[k], i, Body{});
}

// Blocks [i0, i1) of dot_q32_row_x4_vepi (i0, i1 multiples of 4, i1 <= nb & ~3),
// continuing the caller's accumulators. Running the ranges in ascending order
// and finishing with q32_x4_finish gives exactly dot_q32_row_x4_vepi's result.
template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void dot_q32_x4_range(const uint8_t* row, const activations_q8_32* const* q,
                                              int i0, int i1, __vector float* acc0,
                                              __vector float* acc1) {
    const uint8_t* blk = row + (size_t)(i0 / 4) * 4 * BB;
    for (int i = i0; i < i1; i += 4, blk += 4 * BB) {
        __vector unsigned char w[8];
        for (int k = 0; k < 4; ++k) Body::u(blk + k * BB, w[2 * k], w[2 * k + 1]);
        const __vector float dw = ppc_half4_to_f32(blk, blk + BB, blk + 2 * BB, blk + 3 * BB);
        const __vector float mw = q32_mw<BB, SHIFT>(blk);
        for (int k = 0; k < 4; ++k) {
            const int8_t* qa = q[k]->qs.data() + (size_t)i * 32;
            const __vector signed int t = ppc_reduce4_i32(
                q32_msum2(w[0], w[1], ppc_load_aligned(qa), ppc_load_aligned(qa + 16)),
                q32_msum2(w[2], w[3], ppc_load_aligned(qa + 32), ppc_load_aligned(qa + 48)),
                q32_msum2(w[4], w[5], ppc_load_aligned(qa + 64), ppc_load_aligned(qa + 80)),
                q32_msum2(w[6], w[7], ppc_load_aligned(qa + 96), ppc_load_aligned(qa + 112)));
            q32_epi4_dw<SHIFT>(t, vec_ld(0, q[k]->sum.data() + i), vec_ld(0, q[k]->d.data() + i), dw,
                               mw, acc0[k], acc1[k]);
        }
    }
}

// The 8 quant vectors of 4 weight blocks, block-interleaved by 32-bit words
// like activations_q8_32::qsi: o[j] = word j of blocks 0, 1, 2, 3.
template <int BB, typename Body>
static FORGE_PPC_INLINE void q32_w_interleave(const uint8_t* blk, __vector unsigned char* o) {
    typedef __vector unsigned int vui;
    __vector unsigned char h[8];
    for (int k = 0; k < 4; ++k) Body::u(blk + k * BB, h[2 * k], h[2 * k + 1]);
    for (int half = 0; half < 2; ++half) {
        const vui w0 = (vui)h[half], w1 = (vui)h[2 + half];
        const vui w2 = (vui)h[4 + half], w3 = (vui)h[6 + half];
        const vui m0 = vec_mergeh(w0, w2), m1 = vec_mergeh(w1, w3);
        const vui m2 = vec_mergel(w0, w2), m3 = vec_mergel(w1, w3);
        o[4 * half + 0] = (__vector unsigned char)vec_mergeh(m0, m1);
        o[4 * half + 1] = (__vector unsigned char)vec_mergel(m0, m1);
        o[4 * half + 2] = (__vector unsigned char)vec_mergeh(m2, m3);
        o[4 * half + 3] = (__vector unsigned char)vec_mergel(m2, m3);
    }
}

// dot_q32_x4_range on block-interleaved quants (activations from
// activations_q8_32::interleave()). The per-block integer dot products are
// the same exact sums in another order, and the float epilogue is unchanged,
// so the results are bit-identical to dot_q32_x4_range.
template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void dot_q32_x4i_range(const uint8_t* row, const activations_q8_32* const* q,
                                               int i0, int i1, __vector float* acc0,
                                               __vector float* acc1) {
    const uint8_t* blk = row + (size_t)(i0 / 4) * 4 * BB;
    const __vector signed int zero = vec_splats(0);
    for (int i = i0; i < i1; i += 4, blk += 4 * BB) {
        __vector unsigned char o[8];
        q32_w_interleave<BB, Body>(blk, o);
        const __vector float dw = ppc_half4_to_f32(blk, blk + BB, blk + 2 * BB, blk + 3 * BB);
        const __vector float mw = q32_mw<BB, SHIFT>(blk);
        for (int k = 0; k < 4; ++k) {
            const int8_t* qa = q[k]->qsi.data() + (size_t)i * 32;
            __vector signed int te = ppc_msum_u8s8(o[0], ppc_load_aligned(qa), zero);
            __vector signed int to = ppc_msum_u8s8(o[1], ppc_load_aligned(qa + 16), zero);
            te = ppc_msum_u8s8(o[2], ppc_load_aligned(qa + 32), te);
            to = ppc_msum_u8s8(o[3], ppc_load_aligned(qa + 48), to);
            te = ppc_msum_u8s8(o[4], ppc_load_aligned(qa + 64), te);
            to = ppc_msum_u8s8(o[5], ppc_load_aligned(qa + 80), to);
            te = ppc_msum_u8s8(o[6], ppc_load_aligned(qa + 96), te);
            to = ppc_msum_u8s8(o[7], ppc_load_aligned(qa + 112), to);
            q32_epi4_dw<SHIFT>(vec_add(te, to), vec_ld(0, q[k]->sum.data() + i),
                               vec_ld(0, q[k]->d.data() + i), dw, mw, acc0[k], acc1[k]);
        }
    }
}

// Repacked prefill weights (FORGE_PPC_Q32R). Each group of 4 blocks of a row
// becomes one 16-byte-aligned record: the 8 block-interleaved quant vectors
// exactly as q32_w_interleave builds them, then the 4 scales as fp32 (as
// ppc_half4_to_f32 converts them), then for SHIFT < 0 the 4 minimums. The
// tail blocks (nb % 4) stay in the original row. Same values, same
// arithmetic: dot_q32_x4r_range is bit-identical to dot_q32_x4i_range.
template <int SHIFT>
constexpr int q32r_group_bytes() { return 128 + 16 + (SHIFT < 0 ? 16 : 0); }

template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void q32r_pack_row(const uint8_t* row, int nb4, uint8_t* dst) {
    for (int i = 0; i < nb4; i += 4, row += 4 * BB, dst += q32r_group_bytes<SHIFT>()) {
        __vector unsigned char o[8];
        q32_w_interleave<BB, Body>(row, o);
        for (int j = 0; j < 8; ++j) vec_st(o[j], 16 * j, dst);
        vec_st(ppc_half4_to_f32(row, row + BB, row + 2 * BB, row + 3 * BB), 128, (float*)dst);
        if (SHIFT < 0) vec_st(q32_mw<BB, SHIFT>(row), 144, (float*)dst);
    }
}

template <int BB, int SHIFT>
static FORGE_PPC_INLINE void dot_q32_x4r_range(const uint8_t* rrow, const activations_q8_32* const* q,
                                               int i0, int i1, __vector float* acc0,
                                               __vector float* acc1) {
    const int GB = q32r_group_bytes<SHIFT>();
    const uint8_t* g = rrow + (size_t)(i0 / 4) * GB;
    const __vector signed int zero = vec_splats(0);
    for (int i = i0; i < i1; i += 4, g += GB) {
        __vector unsigned char o[8];
        for (int j = 0; j < 8; ++j) o[j] = vec_ld(16 * j, g);
        const __vector float dw = vec_ld(128, (const float*)g);
        const __vector float mw = SHIFT < 0 ? vec_ld(144, (const float*)g) : vec_splats(0.0f);
        for (int k = 0; k < 4; ++k) {
            const int8_t* qa = q[k]->qsi.data() + (size_t)i * 32;
            __vector signed int te = ppc_msum_u8s8(o[0], ppc_load_aligned(qa), zero);
            __vector signed int to = ppc_msum_u8s8(o[1], ppc_load_aligned(qa + 16), zero);
            te = ppc_msum_u8s8(o[2], ppc_load_aligned(qa + 32), te);
            to = ppc_msum_u8s8(o[3], ppc_load_aligned(qa + 48), to);
            te = ppc_msum_u8s8(o[4], ppc_load_aligned(qa + 64), te);
            to = ppc_msum_u8s8(o[5], ppc_load_aligned(qa + 80), to);
            te = ppc_msum_u8s8(o[6], ppc_load_aligned(qa + 96), te);
            to = ppc_msum_u8s8(o[7], ppc_load_aligned(qa + 112), to);
            q32_epi4_dw<SHIFT>(vec_add(te, to), vec_ld(0, q[k]->sum.data() + i),
                               vec_ld(0, q[k]->d.data() + i), dw, mw, acc0[k], acc1[k]);
        }
    }
}

// Two repacked weight rows against four activation rows (each activation
// load serves two weight rows). acc[4 * r + k]: weight row r, activation row
// k. Same exact sums and epilogue as dot_q32_x4r_range per (r, k).
template <int BB, int SHIFT>
static FORGE_PPC_INLINE void dot_q32_w2x4r_range(const uint8_t* rrow0, const uint8_t* rrow1,
                                                 const activations_q8_32* const* q, int i0, int i1,
                                                 __vector float* acc0, __vector float* acc1) {
    const int GB = q32r_group_bytes<SHIFT>();
    const uint8_t* g0 = rrow0 + (size_t)(i0 / 4) * GB;
    const uint8_t* g1 = rrow1 + (size_t)(i0 / 4) * GB;
    const __vector signed int zero = vec_splats(0);
    for (int i = i0; i < i1; i += 4, g0 += GB, g1 += GB) {
        __vector unsigned char o0[8], o1[8];
        for (int j = 0; j < 8; ++j) { o0[j] = vec_ld(16 * j, g0); o1[j] = vec_ld(16 * j, g1); }
        const __vector float dw0 = vec_ld(128, (const float*)g0), dw1 = vec_ld(128, (const float*)g1);
        const __vector float mw0 = SHIFT < 0 ? vec_ld(144, (const float*)g0) : vec_splats(0.0f);
        const __vector float mw1 = SHIFT < 0 ? vec_ld(144, (const float*)g1) : vec_splats(0.0f);
        for (int k = 0; k < 4; ++k) {
            const int8_t* qa = q[k]->qsi.data() + (size_t)i * 32;
            __vector signed int te0 = zero, to0 = zero, te1 = zero, to1 = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 8; j += 2) {
                const __vector signed char ae = ppc_load_aligned(qa + 16 * j);
                const __vector signed char ao = ppc_load_aligned(qa + 16 * j + 16);
                te0 = ppc_msum_u8s8(o0[j], ae, te0);
                te1 = ppc_msum_u8s8(o1[j], ae, te1);
                to0 = ppc_msum_u8s8(o0[j + 1], ao, to0);
                to1 = ppc_msum_u8s8(o1[j + 1], ao, to1);
            }
            const __vector signed int s = vec_ld(0, q[k]->sum.data() + i);
            const __vector float d = vec_ld(0, q[k]->d.data() + i);
            q32_epi4_dw<SHIFT>(vec_add(te0, to0), s, d, dw0, mw0, acc0[k], acc1[k]);
            q32_epi4_dw<SHIFT>(vec_add(te1, to1), s, d, dw1, mw1, acc0[4 + k], acc1[4 + k]);
        }
    }
}

// Process-wide cache of repacked weights, keyed by the original weight
// pointer and shape (the weights stay mapped for the life of the model).
// Entries are never freed while the process runs: a pointer handed out may be
// in use on another thread, so an entry replaced after a fingerprint mismatch
// moves to a graveyard instead. The cache itself is heap-allocated and never
// destroyed, so no static destructor races threads still running at exit.
struct q32r_cache_t {
    struct entry { int K, N, BB; uint64_t fp; size_t rrow; uint8_t* data; void* base; };
    std::mutex mu;
    std::map<const void*, entry> map;
    std::vector<void*> graveyard;
    double secs = 0; size_t bytes = 0; int count = 0;
    bool full = false;
};
inline void q32r_log_at_exit();
inline q32r_cache_t& q32r_cache() {
    static q32r_cache_t* c = [] {
        q32r_cache_t* p = new q32r_cache_t;
        if (g_ppc_q32r_log) std::atexit(q32r_log_at_exit);
        return p;
    }();
    return *c;
}
inline void q32r_log_at_exit() {
    q32r_cache_t& c = q32r_cache();
    if (c.count)
        std::fprintf(stderr, "[ppc] q32 repack: %d matrices, %.1f MB, %.2f s%s\n", c.count,
                     c.bytes / 1048576.0, c.secs, c.full ? " (stopped: address space)" : "");
}

// Fingerprint of 128-byte spans from 16 rows spread over the matrix plus the
// first and last, so a cache hit on a reused address (another model loaded
// where the old one was) is rejected.
inline uint64_t q32r_fingerprint(const uint8_t* w, size_t row_bytes, int N) {
    uint64_t h = 1469598103934665603ull;
    const size_t span = row_bytes < 128 ? row_bytes : 128;
    auto mix = [&](const uint8_t* p) {
        for (size_t j = 0; j < span; ++j) h = (h ^ p[j]) * 1099511628211ull;
    };
    for (int k = 0; k < 16; ++k) mix(w + (size_t)((int64_t)N * k / 16) * row_bytes);
    mix(w + (size_t)N * row_bytes - span);
    return h;
}

inline bool q32r_headroom_ok() {
    if (sizeof(void*) > 4 || g_ppc_q32r_reserve == 0) return true;
    const size_t len = (size_t)g_ppc_q32r_reserve << 20;
    void* p = mmap(nullptr, len, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return false;
    munmap(p, len);
    return true;
}

// The repacked rows of w (row stride *rrow bytes), built on first use; nullptr
// when FORGE_PPC_Q32R does not cover this format or the allocation fails
// (callers then use the unrepacked kernels).
template <int BB, int SHIFT, typename Body>
static inline const uint8_t* q32r_get(const uint8_t* w, int K, int N, size_t* rrow) {
    if (g_ppc_q32r == 0 || (g_ppc_q32r == 1 && BB != 34)) return nullptr;
    const int nb4 = (K / 32) & ~3;
    if (nb4 == 0) return nullptr;
    q32r_cache_t& c = q32r_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    const size_t row_bytes = (size_t)(K / 32) * BB;
    const uint64_t fp = q32r_fingerprint(w, row_bytes, N);
    auto it = c.map.find(w);
    if (it != c.map.end()) {
        if (it->second.K == K && it->second.N == N && it->second.BB == BB && it->second.fp == fp) {
            *rrow = it->second.rrow;
            return it->second.data;
        }
    }
    if (c.full) return nullptr;
    try {
        c.graveyard.reserve(c.graveyard.size() + 1);  // so the move below cannot throw
        const auto t0 = std::chrono::steady_clock::now();
        const size_t rb = (size_t)(nb4 / 4) * q32r_group_bytes<SHIFT>();
        // malloc + manual 128-byte alignment
        void* base = std::malloc(rb * N + 127);
        if (base == nullptr || !q32r_headroom_ok()) {
            std::free(base);
            c.full = true;
            return nullptr;
        }
        uint8_t* data = reinterpret_cast<uint8_t*>(((uintptr_t)base + 127) & ~(uintptr_t)127);
        cpu::parallel_for_chunks(N, 16, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n)
                q32r_pack_row<BB, SHIFT, Body>(w + (size_t)n * row_bytes, nb4, data + (size_t)n * rb);
        });
        const q32r_cache_t::entry e{K, N, BB, fp, rb, data, base};
        if (it != c.map.end()) {
            c.graveyard.push_back(it->second.base);
            it->second = e;
        } else {
            try {
                c.map.emplace(w, e);
            } catch (...) {
                std::free(base);
                throw;
            }
        }
        c.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        c.bytes += rb * N;
        c.count++;
        *rrow = rb;
        return data;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

template <int BB, int SHIFT, typename Body>
static FORGE_PPC_INLINE void q32_x4_finish(const uint8_t* row, const activations_q8_32* const* q,
                                           const __vector float* acc0, const __vector float* acc1,
                                           float* r) {
    const int i = q[0]->nb & ~3;
    const uint8_t* blk = row + (size_t)(i / 4) * 4 * BB;
    for (int k = 0; k < 4; ++k)
        r[k] = ppc_hsum_f32(vec_add(acc0[k], acc1[k])) +
               q32_tail<BB, SHIFT>(blk, q[k]->qs.data() + (size_t)i * 32, *q[k], i, Body{});
}

// ---------------------------------------------------------------------------
// Panel kernel (FORGE_PPC_Q32P): repacked weights x interleaved activations.
//
// An activation panel holds four rows (missing ones are zero). Per group of
// four blocks: 8 x 4 quant vectors (word-interleaved as in
// activations_q8_32::interleave, row index fastest), four int32 vectors
// -(sum(a) << SHIFT), four vectors of scales: 640 bytes read front to back.
// Two weight rows x four activation rows run as eight independent vmsummbm
// chains, one instruction of each per step, which covers the instruction's
// latency; the older W2 kernel ran four chains and lost about half its cycles
// to dependencies. The offset correction is the chain's start value. Integer
// sums and float operations per (row, row) pair equal dot_q32_w2x4r_range's.
// ---------------------------------------------------------------------------
constexpr int Q32_PANEL_GROUP = 640;

template <int SHIFT>
static inline void q32_panel_pack(const activations_q8_32* const* q, int nb4, uint8_t* dst, int from = 0) {
    typedef __vector unsigned int vui;
    const __vector signed int zero = vec_splats(0);
    const __vector unsigned int sh = vec_splats((unsigned int)SHIFT);
    for (int i = from; i < from + nb4; i += 4, dst += Q32_PANEL_GROUP) {
        for (int r = 0; r < 4; ++r) {
            uint8_t* o = dst + 16 * r;
            if (q[r] == nullptr) {
                for (int j = 0; j < 10; ++j) vec_st(zero, 64 * j, (int*)o);
                continue;
            }
            const int8_t* src = q[r]->qs.data() + (size_t)i * 32;
            for (int half = 0; half < 2; ++half) {
                const vui w0 = (vui)vec_ld(16 * half, src), w1 = (vui)vec_ld(32 + 16 * half, src);
                const vui w2 = (vui)vec_ld(64 + 16 * half, src), w3 = (vui)vec_ld(96 + 16 * half, src);
                const vui m0 = vec_mergeh(w0, w2), m1 = vec_mergeh(w1, w3);
                const vui m2 = vec_mergel(w0, w2), m3 = vec_mergel(w1, w3);
                uint8_t* oh = o + 256 * half;
                vec_st(vec_mergeh(m0, m1), 0, (unsigned int*)oh);
                vec_st(vec_mergel(m0, m1), 64, (unsigned int*)oh);
                vec_st(vec_mergeh(m2, m3), 128, (unsigned int*)oh);
                vec_st(vec_mergel(m2, m3), 192, (unsigned int*)oh);
            }
            vec_st(vec_sub(zero, vec_sl(vec_ld(0, q[r]->sum.data() + i), sh)), 512, (int*)o);
            vec_st(vec_ld(0, q[r]->d.data() + i), 576, (float*)o);
        }
    }
}

// ng block groups of weight rows g0 (and g1 when TWO) against panel p.
// acc[0..3]: row g0 x activation rows 0..3, acc[4..7]: row g1.
template <bool TWO>
static FORGE_PPC_NOSCHED void q32_panel_kernel(const uint8_t* g0, const uint8_t* g1, const uint8_t* p,
                                               int ng, __vector float* acc,
                                               const uint8_t* pf = nullptr, long pfs = 0) {
    typedef __vector signed int vi;
    typedef __vector signed char vc;
    typedef __vector unsigned char vuc;
    typedef __vector float vf;
    const vf nz = vec_splats(-0.0f);
    vf a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
    vf b0 = nz, b1 = nz, b2 = nz, b3 = nz;
    if (TWO) { b0 = acc[4]; b1 = acc[5]; b2 = acc[6]; b3 = acc[7]; }
    for (; ng > 0; --ng, g0 += 144, g1 += 144, p += Q32_PANEL_GROUP) {
        vi s0 = vec_ld(512, (const int*)p), s1 = vec_ld(528, (const int*)p);
        vi s2 = vec_ld(544, (const int*)p), s3 = vec_ld(560, (const int*)p);
        vi t0 = s0, t1 = s1, t2 = s2, t3 = s3;
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            const int8_t* pj = (const int8_t*)p + 64 * j;
            const vuc w0 = vec_ld(16 * j, g0);
            const vuc w1 = TWO ? vec_ld(16 * j, g1) : w0;
            const vc x0 = vec_ld(0, pj), x1 = vec_ld(16, pj), x2 = vec_ld(32, pj), x3 = vec_ld(48, pj);
            if (TWO && pfs) {
                __asm__ volatile("dcbt 0,%0" : : "r"(pf));
                pf += pfs;
            }
            s0 = ppc_msum_u8s8(w0, x0, s0);
            if (TWO) t0 = ppc_msum_u8s8(w1, x0, t0);
            s1 = ppc_msum_u8s8(w0, x1, s1);
            if (TWO) t1 = ppc_msum_u8s8(w1, x1, t1);
            s2 = ppc_msum_u8s8(w0, x2, s2);
            if (TWO) t2 = ppc_msum_u8s8(w1, x2, t2);
            s3 = ppc_msum_u8s8(w0, x3, s3);
            if (TWO) t3 = ppc_msum_u8s8(w1, x3, t3);
        }
        const vf dw0 = vec_ld(128, (const float*)g0);
        const vf dw1 = TWO ? vec_ld(128, (const float*)g1) : dw0;
        const vf d0 = vec_ld(576, (const float*)p), d1 = vec_ld(592, (const float*)p);
        const vf d2 = vec_ld(608, (const float*)p), d3 = vec_ld(624, (const float*)p);
        const vf f0 = vec_ctf(s0, 0), f1 = vec_ctf(s1, 0), f2 = vec_ctf(s2, 0), f3 = vec_ctf(s3, 0);
        const vf k0 = vec_madd(dw0, d0, nz), k1 = vec_madd(dw0, d1, nz);
        const vf k2 = vec_madd(dw0, d2, nz), k3 = vec_madd(dw0, d3, nz);
        if (TWO) {
            const vf h0 = vec_ctf(t0, 0), h1 = vec_ctf(t1, 0), h2 = vec_ctf(t2, 0), h3 = vec_ctf(t3, 0);
            const vf l0 = vec_madd(dw1, d0, nz), l1 = vec_madd(dw1, d1, nz);
            const vf l2 = vec_madd(dw1, d2, nz), l3 = vec_madd(dw1, d3, nz);
            a0 = vec_madd(f0, k0, a0);
            a1 = vec_madd(f1, k1, a1);
            a2 = vec_madd(f2, k2, a2);
            a3 = vec_madd(f3, k3, a3);
            b0 = vec_madd(h0, l0, b0);
            b1 = vec_madd(h1, l1, b1);
            b2 = vec_madd(h2, l2, b2);
            b3 = vec_madd(h3, l3, b3);
        } else {
            a0 = vec_madd(f0, k0, a0);
            a1 = vec_madd(f1, k1, a1);
            a2 = vec_madd(f2, k2, a2);
            a3 = vec_madd(f3, k3, a3);
        }
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
    if (TWO) { acc[4] = b0; acc[5] = b1; acc[6] = b2; acc[7] = b3; }
}

template <int BB, int SHIFT, typename Body>
struct q32_ops {
    static constexpr int PB = Q32_PANEL_GROUP, UB = 144, PF = 256;
    const std::vector<std::unique_ptr<activations_q8_32>>& q8;
    const uint8_t* w;
    size_t row_bytes;
    float* out;
    int M, N, nb, nb4, CU;
    void pack(int p, int g, uint8_t* dst) const {
        const activations_q8_32* qq[4];
        for (int r = 0; r < 4; ++r) qq[r] = 4 * p + r < M ? q8[4 * p + r].get() : nullptr;
        q32_panel_pack<SHIFT>(qq, 4, dst, 4 * g);
    }
    void touch(int n, int g, int cg, int tag) const {
        ppc_touch_row(w + (size_t)n * row_bytes + (size_t)g * 4 * BB, (size_t)cg * 4 * BB, tag);
    }
    void unpack(int n, int g, int cg, uint8_t* t) const {
        q32r_pack_row<BB, SHIFT, Body>(w + (size_t)n * row_bytes + (size_t)g * 4 * BB, 4 * cg, t);
    }
    void run2(const uint8_t* t, size_t ws, const uint8_t* a, int cg, __vector float* acc, const uint8_t* pf,
              long pfs) const {
        q32_panel_kernel<true>(t, t + ws, a, cg, acc, pf, pfs);
    }
    void run1(const uint8_t* t, const uint8_t* a, int cg, __vector float* acc) const {
        q32_panel_kernel<false>(t, t, a, cg, acc);
    }
    void store(int p, int n, const __vector float* v) const {
        const __vector float z = vec_splats(0.0f);
        alignas(16) float r[4];
        vec_st(ppc_reduce4_f32(vec_add(v[0], z), vec_add(v[1], z), vec_add(v[2], z), vec_add(v[3], z)), 0, r);
        for (int k = 0; k < 4 && 4 * p + k < M; ++k) {
            float s = r[k];
            if (nb4 != nb) {
                const activations_q8_32& q = *q8[4 * p + k];
                s += q32_tail<BB, SHIFT>(w + (size_t)n * row_bytes + (size_t)nb4 * BB,
                                         q.qs.data() + (size_t)nb4 * 32, q, nb4, Body{});
            }
            out[(size_t)(4 * p + k) * N + n] = s;
        }
    }
};

// out[M, N] = a[M, K] * w^T from the repacked rows wr (q32r_get): the L1-blocked
// loop order of gemv_q32_transB_ppc over activation panels.
template <int BB, int SHIFT, typename Body>
static inline void gemm_q32_panel(const float* a, const uint8_t* w, const uint8_t* wr, size_t rrow,
                                  float* out, int M, int K, int N) {
    const int nb = K / 32, nb4 = nb & ~3, ng = nb4 / 4, np = (M + 3) / 4;
    const size_t row_bytes = (size_t)nb * BB, pbytes = (size_t)ng * Q32_PANEL_GROUP;
    if (wr == nullptr && ppc_use_tiled3((size_t)np * pbytes)) {
        std::vector<std::unique_ptr<activations_q8_32>> q8(M);
        cpu::parallel_for(M, [&](int m) { q8[m].reset(new activations_q8_32(a + (size_t)m * K, K)); });
        const q32_ops<BB, SHIFT, Body> op{q8, w, row_bytes, out, M, N, nb, nb4, 2 * g_ppc_ucb};
        ppc_tiled3(op, M, N, ng);
        return;
    }
    raw_scratch<uint8_t> pan((size_t)np * pbytes);
    std::vector<std::unique_ptr<activations_q8_32>> q8(M);
    cpu::parallel_for_chunks(np, 1, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const activations_q8_32* qq[4];
            for (int r = 0; r < 4; ++r) {
                const int m = 4 * p + r;
                if (m < M) q8[m].reset(new activations_q8_32(a + (size_t)m * K, K));
                qq[r] = m < M ? q8[m].get() : nullptr;
            }
            q32_panel_pack<SHIFT>(qq, nb4, pan.data() + (size_t)p * pbytes);
            if (nb4 == nb)  // no tail blocks: the panel has everything
                for (int r = 0; r < 4 && 4 * p + r < M; ++r) q8[4 * p + r].reset();
        }
    });
    // Without repacked rows (wr null, FORGE_PPC_Q32T) each tile is unpacked just before use.
    const bool own = wr == nullptr;
    const int NT = own ? g_ppc_unt : g_ppc_nt, CB = own ? 2 * g_ppc_ucb : g_ppc_kb;  // weight rows, block groups
    // Panels per tile. A tile walks K in chunks, so the weight tile is only
    // NT rows x CB groups; the activations of the whole tile must stay in L2.
    const int MT = ppc_auto_mt(pbytes / 4, (size_t)NT * CB * 144) / 4;
    cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) {
        std::unique_ptr<__vector float[]> buf(new __vector float[(size_t)4 * MT * NT]);
        raw_scratch<uint8_t> tile(own ? (size_t)NT * CB * 144 : 0);
        for (int nt = n0; nt < n1; nt += NT) {
            const int nt1 = nt + NT < n1 ? nt + NT : n1, nw = nt1 - nt;
            for (int pt = 0; pt < np; pt += MT) {
                const int pt1 = pt + MT < np ? pt + MT : np;
                for (int k = 0; k < (pt1 - pt) * nw * 4; ++k) buf[k] = vec_splats(0.0f);
                for (int g = 0; g < ng; g += CB) {
                    const int cg = g + CB < ng ? CB : ng - g;
                    if (own)
                        for (int n = nt; n < nt1; ++n) {
                            const uint8_t* r = w + (size_t)n * row_bytes + (size_t)g * 4 * BB;
                            if (n + 1 < nt1 && g_ppc_pf_bytes)
                                for (int b = 0; b < cg * 4 * BB; b += 32) __builtin_prefetch(r + row_bytes + b);
                            q32r_pack_row<BB, SHIFT, Body>(r, 4 * cg, tile.data() + (size_t)(n - nt) * CB * 144);
                        }
                    const uint8_t* const w0 = own ? tile.data() : wr + (size_t)nt * rrow + (size_t)g * 144;
                    const size_t ws = own ? (size_t)CB * 144 : rrow;
                    for (int p = pt; p < pt1; ++p) {
                        const uint8_t* pp = pan.data() + (size_t)p * pbytes + (size_t)g * Q32_PANEL_GROUP;
                        __vector float* A = buf.get() + (size_t)(p - pt) * nw * 4;
                        int n = nt;
                        for (; n + 2 <= nt1; n += 2, A += 8) {
                            const uint8_t* g0 = w0 + (size_t)(n - nt) * ws;
                            q32_panel_kernel<true>(g0, g0 + ws, pp, cg, A);
                        }
                        if (n < nt1) {
                            const uint8_t* g0 = w0 + (size_t)(n - nt) * ws;
                            q32_panel_kernel<false>(g0, g0, pp, cg, A);
                        }
                    }
                }
                const __vector float z = vec_splats(0.0f);
                for (int p = pt; p < pt1; ++p) {
                    const __vector float* A = buf.get() + (size_t)(p - pt) * nw * 4;
                    const int rows = M - 4 * p < 4 ? M - 4 * p : 4;
                    float* o = out + (size_t)4 * p * N;
                    auto red = [&](int n) {
                        const __vector float* v = A + (size_t)(n - nt) * 4;
                        return ppc_reduce4_f32(vec_add(v[0], z), vec_add(v[1], z), vec_add(v[2], z),
                                               vec_add(v[3], z));
                    };
                    int n = nt;
                    if (rows == 4)
                        for (; n + 4 <= nt1; n += 4)
                            ppc_store_4x4t(red(n), red(n + 1), red(n + 2), red(n + 3), o + n, N);
                    for (; n < nt1; ++n) {
                        alignas(16) float r[4];
                        vec_st(red(n), 0, r);
                        for (int k = 0; k < rows; ++k) o[(size_t)k * N + n] = r[k];
                    }
                    if (nb4 != nb)
                        for (int k = 0; k < rows; ++k) {
                            const activations_q8_32& q = *q8[4 * p + k];
                            for (n = nt; n < nt1; ++n)
                                o[(size_t)k * N + n] += q32_tail<BB, SHIFT>(
                                    w + (size_t)n * row_bytes + (size_t)nb4 * BB,
                                    q.qs.data() + (size_t)nb4 * 32, q, nb4, Body{});
                        }
                }
            }
        }
    });
}

#    define FORGE_PPC_Q32_VEPI(fmt, BB, SHIFT, BODY)                                              \
        static FORGE_PPC_INLINE float dot_##fmt##_row_vepi(const uint8_t* blk, const activations_q8_32& q8) { \
            return dot_q32_row_vepi<BB, SHIFT>(blk, q8, BODY{});                                \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_row_st(const uint8_t* blk, const activations_q8_32& q8, \
                                                        float* out) {                           \
            dot_q32_row_vepi_st<BB, SHIFT>(blk, q8, BODY{}, out);                               \
        }                                                                                       \
        static inline void fmt##_panel(const float* a, const uint8_t* w, const uint8_t* wr,     \
                                       size_t rrow, float* out, int M, int K, int N) {          \
            gemm_q32_panel<BB, (SHIFT < 0 ? 0 : SHIFT), BODY>(a, w, wr, rrow, out, M, K, N);    \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_rows2_vepi(const uint8_t* b0, const uint8_t* b1,         \
                                                  const activations_q8_32& q8, float* r0,       \
                                                  float* r1) {                                  \
            dot_q32_rows2_vepi<BB, SHIFT>(b0, b1, q8, BODY{}, r0, r1);                          \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_row_x4_vepi(                                   \
            const uint8_t* blk, const activations_q8_32* const* q, float* r) {                  \
            dot_q32_row_x4_vepi<BB, SHIFT, BODY>(blk, q, r);                                    \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_x4_range(                                      \
            const uint8_t* row, const activations_q8_32* const* q, int i0, int i1,              \
            __vector float* a0, __vector float* a1) {                                           \
            dot_q32_x4_range<BB, SHIFT, BODY>(row, q, i0, i1, a0, a1);                          \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_x4i_range(                                     \
            const uint8_t* row, const activations_q8_32* const* q, int i0, int i1,              \
            __vector float* a0, __vector float* a1) {                                           \
            dot_q32_x4i_range<BB, SHIFT, BODY>(row, q, i0, i1, a0, a1);                         \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_x4r_range(                                     \
            const uint8_t* rrow, const activations_q8_32* const* q, int i0, int i1,             \
            __vector float* a0, __vector float* a1) {                                           \
            dot_q32_x4r_range<BB, SHIFT>(rrow, q, i0, i1, a0, a1);                              \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_w2x4r_range(                                   \
            const uint8_t* r0, const uint8_t* r1, const activations_q8_32* const* q, int i0,    \
            int i1, __vector float* a0, __vector float* a1) {                                   \
            dot_q32_w2x4r_range<BB, SHIFT>(r0, r1, q, i0, i1, a0, a1);                          \
        }                                                                                       \
        static inline const uint8_t* fmt##_q32r_get(const uint8_t* w, int K, int N, size_t* rr) { \
            return q32r_get<BB, SHIFT, BODY>(w, K, N, rr);                                      \
        }                                                                                       \
        static FORGE_PPC_INLINE void dot_##fmt##_x4_finish(                                     \
            const uint8_t* row, const activations_q8_32* const* q, const __vector float* a0,    \
            const __vector float* a1, float* r) {                                               \
            q32_x4_finish<BB, SHIFT, BODY>(row, q, a0, a1, r);                                  \
        }
FORGE_PPC_Q32_VEPI(q8_0, 34, 7, q8_0_body)
FORGE_PPC_Q32_VEPI(q4_0, 18, 3, q4_body<2>)
FORGE_PPC_Q32_VEPI(q4_1, 20, -1, q4_body<4>)
FORGE_PPC_Q32_VEPI(q5_0, 22, 4, q5_body<2>)
FORGE_PPC_Q32_VEPI(q5_1, 24, -1, q5_body<4>)
#    undef FORGE_PPC_Q32_VEPI

#    define FORGE_PPC_ROWDOT(fmt) dot_##fmt##_row_vepi
#    define FORGE_PPC_ROWDOT2(fmt) dot_##fmt##_rows2_vepi
#    define FORGE_PPC_ROWDOTX4(fmt) dot_##fmt##_row_x4_vepi
#    define FORGE_PPC_X4RANGE(fmt) dot_##fmt##_x4_range
#    define FORGE_PPC_X4FINISH(fmt) dot_##fmt##_x4_finish
#    define FORGE_PPC_X4IRANGE(fmt) dot_##fmt##_x4i_range
#    define FORGE_PPC_X4RRANGE(fmt) dot_##fmt##_x4r_range
#    define FORGE_PPC_Q32RGET(fmt) fmt##_q32r_get
#    define FORGE_PPC_W2X4R(fmt) dot_##fmt##_w2x4r_range
#    define FORGE_PPC_PANEL(fmt) fmt##_panel
#    define FORGE_PPC_ROWST(fmt) dot_##fmt##_row_st
#else
#    define FORGE_PPC_ROWDOT(fmt) dot_##fmt##_row_ppc
#    define FORGE_PPC_ROWDOT2(fmt) nullptr
#    define FORGE_PPC_ROWDOTX4(fmt) nullptr
#    define FORGE_PPC_X4RANGE(fmt) nullptr
#    define FORGE_PPC_X4FINISH(fmt) nullptr
#    define FORGE_PPC_X4IRANGE(fmt) nullptr
#    define FORGE_PPC_X4RRANGE(fmt) nullptr
#    define FORGE_PPC_Q32RGET(fmt) nullptr
#    define FORGE_PPC_W2X4R(fmt) nullptr
#    define FORGE_PPC_PANEL(fmt) nullptr
#    define FORGE_PPC_ROWST(fmt) nullptr
#endif  // !__LITTLE_ENDIAN__

// out[M, N] = a[M, K] * w[N, K]^T for the 32-element block formats.
//
// M == 1 (decode): split the N weight rows across the pool.
// M > 1 (prefill): quantize every activation row once, then tile the work so
// a tile of weight rows is reused against a tile of activation rows while
// both are cache-resident. The old order (all of N for each m) streamed the
// whole weight matrix from RAM once per prompt token, i.e. prefill cost the
// same per token as decode.
using Q32RowDot2 = void (*)(const uint8_t*, const uint8_t*, const activations_q8_32&, float*,
                            float*);

using Q32RowDotX4 = void (*)(const uint8_t*, const activations_q8_32* const*, float*);
using Q32X4Range = void (*)(const uint8_t*, const activations_q8_32* const*, int, int,
                            __vector float*, __vector float*);
using Q32X4Finish = void (*)(const uint8_t*, const activations_q8_32* const*,
                             const __vector float*, const __vector float*, float*);
using Q32RowSt = void (*)(const uint8_t*, const activations_q8_32&, float*);
// Q4_0, Q5_0 and Q8_0 only (no per-block minimum term).
using Q32Panel = void (*)(const float*, const uint8_t*, const uint8_t*, size_t, float*, int, int, int);
using Q32RGet = const uint8_t* (*)(const uint8_t*, int, int, size_t*);
using Q32W2X4R = void (*)(const uint8_t*, const uint8_t*, const activations_q8_32* const*, int, int,
                          __vector float*, __vector float*);

template <float (*RowDot)(const uint8_t*, const activations_q8_32&), Q32RowDot2 RowDot2 = nullptr,
          Q32RowDotX4 RowDotX4 = nullptr, Q32X4Range X4Range = nullptr,
          Q32X4Finish X4Finish = nullptr, Q32X4Range X4iRange = nullptr,
          Q32X4Range X4rRange = nullptr, Q32RGet RGet = nullptr, Q32W2X4R W2X4r = nullptr,
          Q32RowSt RowSt = nullptr, Q32Panel Panel = nullptr>
static inline void gemv_q32_transB_ppc(const float* a, const uint8_t* w, float* out, int M,
                                       int K, int N, int block_bytes) {
    const size_t row_bytes = (size_t)(K / 32) * block_bytes;
    if (M == 1) {
        const activations_q8_32 q8(a, K);
        const bool two = RowDot2 != nullptr && ppc_gemv_rows() >= 2;
        cpu::parallel_for_chunks(N, 4, [&](int n0, int n1) {
            int n = n0;
            if (two)
                for (; n + 2 <= n1; n += 2)
                    RowDot2(w + (size_t)n * row_bytes, w + (size_t)(n + 1) * row_bytes, q8, out + n,
                            out + n + 1);
            if (RowSt != nullptr)
                for (; n < n1; ++n) RowSt(w + (size_t)n * row_bytes, q8, out + n);
            for (; n < n1; ++n)
                out[n] = RowDot(w + (size_t)n * row_bytes, q8);
        });
        return;
    }
    // FORGE_PPC_Q32I=1: block-interleaved quants (dot_q32_x4i_range) in the
    // L1-blocked order; bit-identical, fewer permutes and adds per block group.
    const bool inter = X4iRange != nullptr && X4Range != nullptr && g_ppc_prefill_x4 &&
                       g_ppc_q32_order == 1 && g_ppc_q32i;
    // FORGE_PPC_Q32R: repacked weights (built on first use) for the
    // interleaved kernels; bit-identical to them.
    size_t rrow = 0;
    const uint8_t* wr = (inter && X4rRange != nullptr && RGet != nullptr) ? RGet(w, K, N, &rrow) : nullptr;
    if (Panel != nullptr && inter && g_ppc_q32p && g_ppc_q32w2 &&
        (wr != nullptr || (g_ppc_q32t && M >= g_ppc_kqu_min && K >= 128))) {
        Panel(a, w, wr, rrow, out, M, K, N);
        return;
    }
    std::vector<std::unique_ptr<activations_q8_32>> q8(M);
    cpu::parallel_for(M, [&](int m) {
        q8[m].reset(new activations_q8_32(a + (size_t)m * K, K));
        if (inter) q8[m]->interleave();
    });
    const bool w2 = wr != nullptr && W2X4r != nullptr && g_ppc_q32w2;
    if (X4Range != nullptr && g_ppc_prefill_x4 && g_ppc_q32_order == 1) {
        // L1-blocked order (FORGE_PPC_Q32ORD=1), as in gemm_kquant_vepi: K
        // chunks of 4 * FORGE_PPC_KB blocks (1024 elements at KB = 8),
        // each group of 4 activation rows sweeps the tile's weight rows while
        // the chunk is L1-resident. Accumulators persist across chunks and the
        // blocks are still added in ascending order: bit-identical results.
        const int MT = g_ppc_mt >= 4 && g_ppc_mt <= 64 ? g_ppc_mt : 32, NT = g_ppc_nt, CB = 4 * g_ppc_kb;
        const int nb = K / 32, nb4 = nb & ~3;
        cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) {
            std::unique_ptr<__vector float[]> buf(new __vector float[(size_t)2 * MT * NT]);
            __vector float* A0 = buf.get();
            __vector float* A1 = A0 + (size_t)MT * NT;
            for (int nt = n0; nt < n1; nt += NT) {
                const int nt1 = nt + NT < n1 ? nt + NT : n1;
                const int nw = nt1 - nt;
                for (int mt = 0; mt < M; mt += MT) {
                    const int mt1 = mt + MT < M ? mt + MT : M;
                    const int mx4 = mt + ((mt1 - mt) & ~3);
                    for (int k = 0; k < (mx4 - mt) * nw; ++k) A0[k] = A1[k] = vec_splats(0.0f);
                    for (int i0 = 0; i0 < nb4; i0 += CB) {
                        const int i1 = i0 + CB < nb4 ? i0 + CB : nb4;
                        for (int m = mt; m < mx4; m += 4) {
                            const activations_q8_32* qq[4] = {q8[m].get(), q8[m + 1].get(),
                                                              q8[m + 2].get(), q8[m + 3].get()};
                            int n = nt;
                            if (w2)
                                for (; n + 2 <= nt1; n += 2) {
                                    const size_t o = (size_t)(m - mt) * nw + (n - nt);
                                    __vector float a0[8], a1[8];
                                    for (int r = 0; r < 4; ++r) {
                                        a0[r] = A0[o + r * nw];
                                        a1[r] = A1[o + r * nw];
                                        a0[4 + r] = A0[o + 1 + r * nw];
                                        a1[4 + r] = A1[o + 1 + r * nw];
                                    }
                                    W2X4r(wr + (size_t)n * rrow, wr + (size_t)(n + 1) * rrow, qq, i0, i1, a0, a1);
                                    for (int r = 0; r < 4; ++r) {
                                        A0[o + r * nw] = a0[r];
                                        A1[o + r * nw] = a1[r];
                                        A0[o + 1 + r * nw] = a0[4 + r];
                                        A1[o + 1 + r * nw] = a1[4 + r];
                                    }
                                }
                            for (; n < nt1; ++n) {
                                const size_t o = (size_t)(m - mt) * nw + (n - nt);
                                __vector float a0[4] = {A0[o], A0[o + nw], A0[o + 2 * nw], A0[o + 3 * nw]};
                                __vector float a1[4] = {A1[o], A1[o + nw], A1[o + 2 * nw], A1[o + 3 * nw]};
                                if (wr)
                                    X4rRange(wr + (size_t)n * rrow, qq, i0, i1, a0, a1);
                                else if (inter)
                                    X4iRange(w + (size_t)n * row_bytes, qq, i0, i1, a0, a1);
                                else
                                    X4Range(w + (size_t)n * row_bytes, qq, i0, i1, a0, a1);
                                for (int r = 0; r < 4; ++r) {
                                    A0[o + r * nw] = a0[r];
                                    A1[o + r * nw] = a1[r];
                                }
                            }
                        }
                    }
                    for (int m = mt; m < mx4; m += 4) {
                        const activations_q8_32* qq[4] = {q8[m].get(), q8[m + 1].get(),
                                                          q8[m + 2].get(), q8[m + 3].get()};
                        for (int n = nt; n < nt1; ++n) {
                            const size_t o = (size_t)(m - mt) * nw + (n - nt);
                            const __vector float a0[4] = {A0[o], A0[o + nw], A0[o + 2 * nw], A0[o + 3 * nw]};
                            const __vector float a1[4] = {A1[o], A1[o + nw], A1[o + 2 * nw], A1[o + 3 * nw]};
                            float r[4];
                            X4Finish(w + (size_t)n * row_bytes, qq, a0, a1, r);
                            for (int k = 0; k < 4; ++k) out[(size_t)(m + k) * N + n] = r[k];
                        }
                    }
                    for (int m = mx4; m < mt1; ++m)
                        for (int n = nt; n < nt1; ++n)
                            out[(size_t)m * N + n] = RowDot(w + (size_t)n * row_bytes, *q8[m]);
                }
            }
        });
        return;
    }
    // Tile sizes: ~32 rows of each side (K = 4864 -> ~170 KB of Q8_0 weights and
    // ~160 KB of activations), well inside the 970's 512 KB - 1 MB L2.
    const int MT = 32, NT = 32;
    cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) {
        for (int nt = n0; nt < n1; nt += NT) {
            const int nt1 = nt + NT < n1 ? nt + NT : n1;
            for (int mt = 0; mt < M; mt += MT) {
                const int mt1 = mt + MT < M ? mt + MT : M;
                for (int n = nt; n < nt1; ++n) {
                    const uint8_t* wr = w + (size_t)n * row_bytes;
                    int m = mt;
                    if (RowDotX4 != nullptr && g_ppc_prefill_x4)
                        for (; m + 4 <= mt1; m += 4) {
                            const activations_q8_32* qq[4] = {q8[m].get(), q8[m + 1].get(),
                                                              q8[m + 2].get(), q8[m + 3].get()};
                            float r[4];
                            RowDotX4(wr, qq, r);
                            for (int k = 0; k < 4; ++k) out[(size_t)(m + k) * N + n] = r[k];
                        }
                    for (; m < mt1; ++m)
                        out[(size_t)m * N + n] = RowDot(wr, *q8[m]);
                }
            }
        }
    });
}

// Q4_0 block = 18 bytes: d[2](fp16) + qs[16](32 nibbles).
static inline void gemv_q4_0_transB_vsx(const float* a, const uint8_t* w,
                                         float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<FORGE_PPC_ROWDOT(q4_0), FORGE_PPC_ROWDOT2(q4_0),
                        FORGE_PPC_ROWDOTX4(q4_0), FORGE_PPC_X4RANGE(q4_0),
                        FORGE_PPC_X4FINISH(q4_0), FORGE_PPC_X4IRANGE(q4_0),
                        FORGE_PPC_X4RRANGE(q4_0), FORGE_PPC_Q32RGET(q4_0),
                        FORGE_PPC_W2X4R(q4_0),
                        FORGE_PPC_ROWST(q4_0), FORGE_PPC_PANEL(q4_0)>(a, w, out, M, K, N, 18);
}

// Q8_0 block = 34 bytes: d[2](fp16) + qs[32](signed int8)
static inline void gemv_q8_0_transB_vsx(const float* a, const uint8_t* w,
                                         float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<FORGE_PPC_ROWDOT(q8_0), FORGE_PPC_ROWDOT2(q8_0),
                        FORGE_PPC_ROWDOTX4(q8_0), FORGE_PPC_X4RANGE(q8_0),
                        FORGE_PPC_X4FINISH(q8_0), FORGE_PPC_X4IRANGE(q8_0),
                        FORGE_PPC_X4RRANGE(q8_0), FORGE_PPC_Q32RGET(q8_0),
                        FORGE_PPC_W2X4R(q8_0),
                        FORGE_PPC_ROWST(q8_0), FORGE_PPC_PANEL(q8_0)>(a, w, out, M, K, N, 34);
}

// Q4_1 block = 20 bytes: d[2] + m[2] (fp16) + qs[16]; q = d * nibble + m
static inline void gemv_q4_1_transB_vsx(const float* a, const uint8_t* w,
                                         float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<FORGE_PPC_ROWDOT(q4_1), FORGE_PPC_ROWDOT2(q4_1),
                        FORGE_PPC_ROWDOTX4(q4_1), FORGE_PPC_X4RANGE(q4_1),
                        FORGE_PPC_X4FINISH(q4_1), FORGE_PPC_X4IRANGE(q4_1),
                        FORGE_PPC_X4RRANGE(q4_1), FORGE_PPC_Q32RGET(q4_1),
                        FORGE_PPC_W2X4R(q4_1),
                        FORGE_PPC_ROWST(q4_1)>(a, w, out, M, K, N, 20);
}

// Q5_0 block = 22 bytes: d[2](fp16) + qh[4](bit5) + qs[16](nibbles); value = 5bit - 16
static inline void gemv_q5_0_transB_vsx(const float* a, const uint8_t* w,
                                        float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<FORGE_PPC_ROWDOT(q5_0), FORGE_PPC_ROWDOT2(q5_0),
                        FORGE_PPC_ROWDOTX4(q5_0), FORGE_PPC_X4RANGE(q5_0),
                        FORGE_PPC_X4FINISH(q5_0), FORGE_PPC_X4IRANGE(q5_0),
                        FORGE_PPC_X4RRANGE(q5_0), FORGE_PPC_Q32RGET(q5_0),
                        FORGE_PPC_W2X4R(q5_0),
                        FORGE_PPC_ROWST(q5_0), FORGE_PPC_PANEL(q5_0)>(a, w, out, M, K, N, 22);
}

// Q5_1 block = 24 bytes: d[2](fp16) + m[2](fp16) + qh[4](bit5) + qs[16](nibbles)
static inline void gemv_q5_1_transB_vsx(const float* a, const uint8_t* w,
                                        float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<FORGE_PPC_ROWDOT(q5_1), FORGE_PPC_ROWDOT2(q5_1),
                        FORGE_PPC_ROWDOTX4(q5_1), FORGE_PPC_X4RANGE(q5_1),
                        FORGE_PPC_X4FINISH(q5_1), FORGE_PPC_X4IRANGE(q5_1),
                        FORGE_PPC_X4RRANGE(q5_1), FORGE_PPC_Q32RGET(q5_1),
                        FORGE_PPC_W2X4R(q5_1),
                        FORGE_PPC_ROWST(q5_1)>(a, w, out, M, K, N, 24);
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
