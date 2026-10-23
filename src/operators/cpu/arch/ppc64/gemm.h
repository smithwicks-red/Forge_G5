#pragma once
#include "cpu/common/thread_pool.h"
// PowerPC64 VSX GEMM micro-kernels for batch decode (M >= 1, both decode & prefill).
// Provides gemm_q4_K_vsx, gemm_q6_K_vsx, gemm_q2_K_vsx, gemm_q3_K_vsx, gemm_q5_K_vsx.
// All functions compute: out = a @ w^T, where a is [M, K] and w is [N, K] in quantized format.
//
// Decode (M=1): act quantized once, then RM=4 row-grouped dot product against weight rows.
// Prefill (M>1): work-stealing over N, shared weight block decoding per N-column.
//
// VSX has NO dotprod instruction — always uses vec_mule/vec_mulo + vec_sum4s fallback.

#ifdef USE_VSX
#include <altivec.h>
#endif
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <atomic>

#include "forge/byteorder.h"
#include "forge/types.h"
#include "../../common/quant_helpers.h"
#include "../../common/scalar.h"

namespace forge {
namespace cpu {

#ifdef USE_VSX

// ============================================================================
// Q4_K scale decoding helper — extracts 8 scale + 8 min uint6 values from
// the packed 12-byte scales field. Uses the same bit-twiddling as the x86/arm64 paths.
// ============================================================================

static inline void decode_q4_k_scales_vsx(const uint8_t scales[12],
                                          uint8_t sc[8], uint8_t mn[8]) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;

    // The kmask trick treats the 12 scale bytes as little-endian words; the
    // extraction below works on values, so only the loads need care.
    uint32_t utmp[4] = {load_le32(scales), load_le32(scales + 4), load_le32(scales + 8), 0};

    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    // Extract each uint6 value byte-wise
    for (int i = 0; i < 4; ++i) {
        sc[i]     = (utmp[0] >> (8 * i)) & 0x3F;
        sc[i + 4] = (utmp[1] >> (8 * i)) & 0x3F;
        mn[i]     = (utmp[2] >> (8 * i)) & 0x3F;
        mn[i + 4] = (utmp[3] >> (8 * i)) & 0x3F;
    }
}

// ============================================================================
// Shared helpers for the K-quant GEMMs
// ============================================================================

// acc += 16-lane signed-byte dot product of a and b, as 4 int32 partial sums.
static inline __vector signed int dot16_s8_acc_vsx(__vector signed char a,
                                                   __vector signed char b,
                                                   __vector signed int acc) {
    acc = vec_sum4s(vec_mule(a, b), acc);
    return vec_sum4s(vec_mulo(a, b), acc);
}

static inline int hsum_i32x4_vsx(__vector signed int v) {
    union { __vector signed int vi; int i[4]; } u;
    u.vi = v;
    return u.i[0] + u.i[1] + u.i[2] + u.i[3];
}

// ============================================================================
// Q4_K GEMM: decode (M=1) and prefill (M>1)
// Q4_K block: 144 bytes per 256 elements
// Layout: d[2](fp16) + dmin[2](fp16) + scales[12] + qs[128]
// 8 sub-blocks of 32 elements; qs is consumed 32 bytes (64 elements) at a time:
// the low nibbles are sub-block 2j, the high nibbles sub-block 2j+1.
// Value = d * sc[sb] * nibble - dmin * mn[sb]  (see dequantize_q4_k_row).
// ============================================================================

// Dot product of one Q4_K block with one Q8_K block, before the d / dmin
// scaling: returns sum_sb sc[sb] * dot(q4, q8) and, via *min_acc,
// sum_sb mn[sb] * sum(q8) for the sub-block.
static inline int dot_q4_K_q8_K_block_vsx(const uint8_t* q4_qs, const uint8_t sc[8],
                                          const uint8_t mn[8], const block_q8_K* y,
                                          int* min_acc) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector signed int zero = vec_splats((int)0);
    const int8_t* q8 = y->qs;
    int acc = 0, macc = 0;
    for (int j = 0; j < 4; ++j) {
        __vector unsigned char b0 = vec_xl(0, q4_qs + 32 * j);
        __vector unsigned char b1 = vec_xl(0, q4_qs + 32 * j + 16);
        __vector signed char q8_0 = vec_xl(0, q8 + 64 * j);
        __vector signed char q8_1 = vec_xl(0, q8 + 64 * j + 16);
        __vector signed char q8_2 = vec_xl(0, q8 + 64 * j + 32);
        __vector signed char q8_3 = vec_xl(0, q8 + 64 * j + 48);

        __vector signed int lo = dot16_s8_acc_vsx((__vector signed char)(b0 & m4), q8_0, zero);
        lo = dot16_s8_acc_vsx((__vector signed char)(b1 & m4), q8_1, lo);
        __vector signed int hi = dot16_s8_acc_vsx((__vector signed char)vec_sr(b0, s4), q8_2, zero);
        hi = dot16_s8_acc_vsx((__vector signed char)vec_sr(b1, s4), q8_3, hi);

        acc += hsum_i32x4_vsx(lo) * sc[2 * j] + hsum_i32x4_vsx(hi) * sc[2 * j + 1];
        // bsums[k] = sum of q8[16k .. 16k+15]
        macc += (y->bsums[4 * j] + y->bsums[4 * j + 1]) * mn[2 * j] +
                (y->bsums[4 * j + 2] + y->bsums[4 * j + 3]) * mn[2 * j + 1];
    }
    *min_acc = macc;
    return acc;
}

static void gemm_q4_K_vsx(
    const float* a_data,
    const uint8_t* w_data,
    float* o_data,
    int M, int K, int N)
{
    constexpr int QK_K = 256;
    constexpr int Q4_K_BLOCK_BYTES = 144;
    const int nb = (K + QK_K - 1) / QK_K;

    // Quantize all M activation rows to Q8_K (one-time cost)
    scratch_vec<block_q8_K> q8_all((size_t)M * nb);
    for (int m = 0; m < M; ++m)
        quantize_row_q8_K(a_data + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);

    if (M == 1) {
        // Decode: RM=4 row grouping, Q8_K shared across 4 weight rows
        const size_t row_bytes = (size_t)nb * Q4_K_BLOCK_BYTES;
        cpu::parallel_for_chunks(N, 4, [&](int n_base0, int n_base1) {
            for (int n_base = n_base0; n_base < n_base1; n_base += 4) {
            int rows = (n_base + 4 <= N) ? 4 : (N - n_base);
            for (int r = 0; r < rows; ++r) {
                const uint8_t* q4_row = w_data + (size_t)(n_base + r) * row_bytes;
                float sum = 0.0f;

                for (int bi = 0; bi < nb; ++bi) {
                    const block_q4_K* x =
                        reinterpret_cast<const block_q4_K*>(q4_row) + bi;
                    const block_q8_K* y = q8_all.data() + bi;

                    uint8_t sc[8], mn[8];
                    decode_q4_k_scales_vsx(x->scales, sc, mn);
                    int min_acc;
                    const int acc = dot_q4_K_q8_K_block_vsx(x->qs, sc, mn, y, &min_acc);
                    sum += y->d * (fp16_to_float_scalar(x->d) * (float)acc -
                                   fp16_to_float_scalar(x->dmin) * (float)min_acc);
                }
                o_data[n_base + r] = sum;
            }
        }
            });
    } else {
        // Prefill: work-stealing over N, shared Q4_K decoding per N-column
        std::atomic<int> next_n{0};
        cpu::parallel_for_chunks(N, 1, [&](int g0, int g1) {
            // Stack accumulators (up to M=64)
            float acc_vec[64];
            while (true) {
                int n = next_n.fetch_add(1, std::memory_order_relaxed);
                if (n >= N)
                    break;

                const uint8_t* q4_row = w_data +
                    (size_t)n * (size_t)nb * Q4_K_BLOCK_BYTES;

                for (int m = 0; m < M; ++m)
                    acc_vec[m] = 0.0f;

                for (int bi = 0; bi < nb; ++bi) {
                    const block_q4_K* x =
                        reinterpret_cast<const block_q4_K*>(q4_row) + bi;

                    // Shared Q4_K decode
                    const float d_half = fp16_to_float_scalar(x->d);
                    const float dmin_half = fp16_to_float_scalar(x->dmin);
                    uint8_t sc[8], mn[8];
                    decode_q4_k_scales_vsx(x->scales, sc, mn);

                    // Per activation row: load Q8_K and dot
                    for (int m = 0; m < M; ++m) {
                        const block_q8_K* y =
                            q8_all.data() + (size_t)m * nb + bi;
                        int min_acc;
                        const int acc = dot_q4_K_q8_K_block_vsx(x->qs, sc, mn, y, &min_acc);
                        acc_vec[m] += y->d * (d_half * (float)acc - dmin_half * (float)min_acc);
                    }
                }

                for (int m = 0; m < M; ++m)
                    o_data[(size_t)m * N + n] = acc_vec[m];
            }
        });
    }
}

// ============================================================================
// Q6_K GEMM: decode (M=1) and prefill (M>1)
// Q6_K block: 210 bytes per 256 elements
// Layout: ql[128] + qh[64] + scales[16] int8 + d[2] fp16
// Two 128-element halves, each using 64 ql bytes, 32 qh bytes and 8 scales.
// Within a half, for l in [0, 32):
//   e[l]      = (ql[l]    & 0xF) | ((qh[l] >> 0) & 3) << 4   (scale sc[l/16 + 0])
//   e[l + 32] = (ql[l+32] & 0xF) | ((qh[l] >> 2) & 3) << 4   (scale sc[l/16 + 2])
//   e[l + 64] = (ql[l]    >> 4)  | ((qh[l] >> 4) & 3) << 4   (scale sc[l/16 + 4])
//   e[l + 96] = (ql[l+32] >> 4)  | ((qh[l] >> 6) & 3) << 4   (scale sc[l/16 + 6])
// minus 32, times d (see dequantize_q6_k_row).
// ============================================================================

// sum_sub-block sc * dot(q6, q8) for one Q6_K block, before the d scaling.
static inline int dot_q6_K_q8_K_block_vsx(const block_q6_K* x, const block_q8_K* y) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    const __vector unsigned char s2 = vec_splats((unsigned char)2);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char s6 = vec_splats((unsigned char)6);
    const __vector signed char off = vec_splats((signed char)32);
    const __vector signed int zero = vec_splats((int)0);
    int acc = 0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = x->ql + 64 * half;
        const uint8_t* qh = x->qh + 32 * half;
        const int8_t* sc = x->scales + 8 * half;
        const int8_t* q8 = y->qs + 128 * half;
        for (int g = 0; g < 2; ++g) {  // l in [16g, 16g + 16)
            const int l0 = 16 * g;
            __vector unsigned char a = vec_xl(0, ql + l0);
            __vector unsigned char b = vec_xl(0, ql + 32 + l0);
            __vector unsigned char h = vec_xl(0, qh + l0);
            __vector signed char q1 = (__vector signed char)((a & m4) | vec_sl(h & m3, s4)) - off;
            __vector signed char q2 = (__vector signed char)((b & m4) | vec_sl(vec_sr(h, s2) & m3, s4)) - off;
            __vector signed char q3 = (__vector signed char)(vec_sr(a, s4) | vec_sl(vec_sr(h, s4) & m3, s4)) - off;
            __vector signed char q4 = (__vector signed char)(vec_sr(b, s4) | vec_sl(vec_sr(h, s6), s4)) - off;
            acc += hsum_i32x4_vsx(dot16_s8_acc_vsx(q1, vec_xl(0, q8 + l0), zero)) * sc[g + 0];
            acc += hsum_i32x4_vsx(dot16_s8_acc_vsx(q2, vec_xl(0, q8 + 32 + l0), zero)) * sc[g + 2];
            acc += hsum_i32x4_vsx(dot16_s8_acc_vsx(q3, vec_xl(0, q8 + 64 + l0), zero)) * sc[g + 4];
            acc += hsum_i32x4_vsx(dot16_s8_acc_vsx(q4, vec_xl(0, q8 + 96 + l0), zero)) * sc[g + 6];
        }
    }
    return acc;
}

static void gemm_q6_K_vsx(
    const float* a_data,
    const uint8_t* w_data,
    float* o_data,
    int M, int K, int N)
{
    constexpr int QK_K = 256;
    constexpr int Q6_K_BLOCK_BYTES = 210;
    const int nb = (K + QK_K - 1) / QK_K;

    scratch_vec<block_q8_K> q8_all((size_t)M * nb);
    for (int m = 0; m < M; ++m)
        quantize_row_q8_K(a_data + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);

    if (M == 1) {
        const size_t row_bytes = (size_t)nb * Q6_K_BLOCK_BYTES;
        cpu::parallel_for_chunks(N, 4, [&](int n_base0, int n_base1) {
            for (int n_base = n_base0; n_base < n_base1; n_base += 4) {
            int rows = (n_base + 4 <= N) ? 4 : (N - n_base);
            for (int r = 0; r < rows; ++r) {
                const uint8_t* q6_row = w_data + (size_t)(n_base + r) * row_bytes;
                float sum = 0.0f;

                for (int bi = 0; bi < nb; ++bi) {
                    const block_q6_K* x =
                        reinterpret_cast<const block_q6_K*>(q6_row) + bi;
                    const block_q8_K* y = q8_all.data() + bi;
                    sum += y->d * fp16_to_float_scalar(x->d) *
                           (float)dot_q6_K_q8_K_block_vsx(x, y);
                }
                o_data[n_base + r] = sum;
            }
        }
            });
    } else {
        // Prefill: work-stealing over N
        std::atomic<int> next_n{0};
        cpu::parallel_for_chunks(N, 1, [&](int g0, int g1) {
            float acc_vec[64];
            while (true) {
                int n = next_n.fetch_add(1, std::memory_order_relaxed);
                if (n >= N)
                    break;

                const uint8_t* q6_row = w_data +
                    (size_t)n * (size_t)nb * Q6_K_BLOCK_BYTES;

                for (int m = 0; m < M; ++m)
                    acc_vec[m] = 0.0f;

                for (int bi = 0; bi < nb; ++bi) {
                    const block_q6_K* x =
                        reinterpret_cast<const block_q6_K*>(q6_row) + bi;
                    const float d_half = fp16_to_float_scalar(x->d);

                    for (int m = 0; m < M; ++m) {
                        const block_q8_K* y =
                            q8_all.data() + (size_t)m * nb + bi;
                        acc_vec[m] += y->d * d_half * (float)dot_q6_K_q8_K_block_vsx(x, y);
                    }
                }

                for (int m = 0; m < M; ++m)
                    o_data[(size_t)m * N + n] = acc_vec[m];
            }
        });
    }
}

// ============================================================================
// Q2_K GEMM fallback: dequantize + fp32 gemv
// ============================================================================

static void gemm_q2_K_vsx(
    const float* a_data,
    const uint8_t* w_data,
    float* o_data,
    int M, int K, int N)
{
    // Dequantize weight rows to fp32, then use fp32 gemv
    scratch_vec<float> w_fp32((size_t)N * K);
    auto dequant_fn = get_dequant_row_fn(DataType::Q2_K);
    if (!dequant_fn) {
        // Cannot dequantize — zero output
        std::memset(o_data, 0, (size_t)M * N * sizeof(float));
        return;
    }
    cpu::parallel_for_dynamic(N, 1, [&](int n) {
        dequant_fn(w_data, w_fp32.data() + (size_t)n * K, K, n);
        });

    // Reuse fp32 gemv (defined in gemv.h, included via kernels.h)
    gemv_fp32_transB_vsx(a_data, w_fp32.data(), o_data, M, K, N);
}

// ============================================================================
// Q3_K GEMM fallback: dequantize + fp32 gemv
// ============================================================================

static void gemm_q3_K_vsx(
    const float* a_data,
    const uint8_t* w_data,
    float* o_data,
    int M, int K, int N)
{
    scratch_vec<float> w_fp32((size_t)N * K);
    auto dequant_fn = get_dequant_row_fn(DataType::Q3_K);
    if (!dequant_fn) {
        std::memset(o_data, 0, (size_t)M * N * sizeof(float));
        return;
    }
    cpu::parallel_for_dynamic(N, 1, [&](int n) {
        dequant_fn(w_data, w_fp32.data() + (size_t)n * K, K, n);
        });

    gemv_fp32_transB_vsx(a_data, w_fp32.data(), o_data, M, K, N);
}

// ============================================================================
// Q5_K GEMM fallback: dequantize + fp32 gemv
// ============================================================================

static void gemm_q5_K_vsx(
    const float* a_data,
    const uint8_t* w_data,
    float* o_data,
    int M, int K, int N)
{
    scratch_vec<float> w_fp32((size_t)N * K);
    auto dequant_fn = get_dequant_row_fn(DataType::Q5_K);
    if (!dequant_fn) {
        std::memset(o_data, 0, (size_t)M * N * sizeof(float));
        return;
    }
    cpu::parallel_for_dynamic(N, 1, [&](int n) {
        dequant_fn(w_data, w_fp32.data() + (size_t)n * K, K, n);
        });

    gemv_fp32_transB_vsx(a_data, w_fp32.data(), o_data, M, K, N);
}

#endif // USE_VSX

}  // namespace cpu
}  // namespace forge
