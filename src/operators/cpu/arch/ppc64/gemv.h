#pragma once
// PowerPC (AltiVec/VSX) GEMV kernels: FP32 and the 32-element block formats.
// All functions compute out = a * w^T, where a is [M, K] and w is [N, K].

#include "ppc_simd.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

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
    scratch_vec<int8_t> qs;  // nb * 32, host pool allocations are 64-byte aligned
    scratch_vec<float> d;
    scratch_vec<int> sum;

    activations_q8_32(const float* a, int K)
        : nb(K / 32), qs((size_t)(K / 32) * 32), d(K / 32), sum(K / 32) {
        scratch_vec<block_q8_0_act> blocks(nb);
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
};

// 16 bytes of qh bits -> 16 or 0 per element. bits = the qh bytes in
// memory order; elements [0,16) use qh bytes 0-1, [16,32) bytes 2-3.
static inline __vector unsigned char q5_high_bits(__vector unsigned char bits, int half) {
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

template <float (*RowDot)(const uint8_t*, const activations_q8_32&)>
static inline void gemv_q32_transB_ppc(const float* a, const uint8_t* w, float* out, int M,
                                       int K, int N, int block_bytes) {
    const size_t row_bytes = (size_t)(K / 32) * block_bytes;
    for (int m = 0; m < M; ++m) {
        const activations_q8_32 q8(a + (size_t)m * K, K);
        float* o_row = out + (size_t)m * N;
        cpu::parallel_for_chunks(N, 4, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n)
                o_row[n] = RowDot(w + (size_t)n * row_bytes, q8);
        });
    }
}

// Q4_0 block = 18 bytes: d[2](fp16) + qs[16](32 nibbles).
static inline void gemv_q4_0_transB_vsx(const float* a, const uint8_t* w,
                                         float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<dot_q4_0_row_ppc>(a, w, out, M, K, N, 18);
}

// Q8_0 block = 34 bytes: d[2](fp16) + qs[32](signed int8)
static inline void gemv_q8_0_transB_vsx(const float* a, const uint8_t* w,
                                         float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<dot_q8_0_row_ppc>(a, w, out, M, K, N, 34);
}

// Q4_1 block = 20 bytes: d[2] + m[2] (fp16) + qs[16]; q = d * nibble + m
static inline void gemv_q4_1_transB_vsx(const float* a, const uint8_t* w,
                                         float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<dot_q4_1_row_ppc>(a, w, out, M, K, N, 20);
}

// Q5_0 block = 22 bytes: d[2](fp16) + qh[4](bit5) + qs[16](nibbles); value = 5bit - 16
static inline void gemv_q5_0_transB_vsx(const float* a, const uint8_t* w,
                                        float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<dot_q5_0_row_ppc>(a, w, out, M, K, N, 22);
}

// Q5_1 block = 24 bytes: d[2](fp16) + m[2](fp16) + qh[4](bit5) + qs[16](nibbles)
static inline void gemv_q5_1_transB_vsx(const float* a, const uint8_t* w,
                                        float* out, int M, int K, int N) {
    gemv_q32_transB_ppc<dot_q5_1_row_ppc>(a, w, out, M, K, N, 24);
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
