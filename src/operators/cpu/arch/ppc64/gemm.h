#pragma once
#include "cpu/common/thread_pool.h"
// PowerPC (AltiVec/VSX) K-quant GEMMs for decode and prefill (M >= 1).
// Provides gemm_q2_K_vsx .. gemm_q6_K_vsx (the suffix is historical; they build
// for AltiVec too). All compute out = a @ w^T, a is [M, K], w is [N, K]
// quantized.

#include "ppc_simd.h"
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

#ifdef USE_ALTIVEC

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
// K-quant GEMMs (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K): out = a @ w^T
//
// Activations are quantized once per call to Q8_K and copied into an aligned
// layout (activations_q8_K); weight rows are split across the thread pool.
// Each 256-element block is decoded to unsigned bytes and multiplied with
// vec_msum (vmsummbm); per-sub-block offsets and minimums are applied through
// the Q8_K bsums. Block layouts follow dequantize_q*_k_row in dequant.cpp.
// ============================================================================

// M rows of Q8_K activations: 16-byte aligned quants plus bsums and scales.
struct activations_q8_K {
    int nb;
    scratch_vec<int8_t> qs;      // [M * nb][256]
    scratch_vec<int16_t> bsums;  // [M * nb][16]: sums of 16-element groups
    scratch_vec<float> d;        // [M * nb]

    activations_q8_K(const float* a, int M, int K)
        : nb((K + 255) / 256),
          qs((size_t)M * ((K + 255) / 256) * 256),
          bsums((size_t)M * ((K + 255) / 256) * 16),
          d((size_t)M * ((K + 255) / 256)) {
        scratch_vec<block_q8_K> blocks(nb);
        for (int m = 0; m < M; ++m) {
            quantize_row_q8_K(a + (size_t)m * K, blocks.data(), K);
            for (int i = 0; i < nb; ++i) {
                const size_t b = (size_t)m * nb + i;
                std::memcpy(qs.data() + b * 256, blocks[i].qs, 256);
                std::memcpy(bsums.data() + b * 16, blocks[i].bsums, 32);
                d[b] = blocks[i].d;
            }
        }
    }
    const int8_t* q(int m, int i) const { return qs.data() + ((size_t)m * nb + i) * 256; }
    const int16_t* bs(int m, int i) const { return bsums.data() + ((size_t)m * nb + i) * 16; }
    float scale(int m, int i) const { return d[(size_t)m * nb + i]; }
};

// sum(u[0..16) * q8[0..16)) for unsigned weight bytes u and aligned q8.
static inline int dot16_u8_q8(__vector unsigned char u, const int8_t* q8) {
    return ppc_hsum_i32(ppc_msum_u8s8(u, ppc_load_aligned(q8), vec_splats(0)));
}

// Same over 32 elements: u0 with q8[0..16), u1 with q8[16..32).
static inline int dot32_u8_q8(__vector unsigned char u0, __vector unsigned char u1,
                              const int8_t* q8) {
    __vector signed int s = ppc_msum_u8s8(u0, ppc_load_aligned(q8), vec_splats(0));
    return ppc_hsum_i32(ppc_msum_u8s8(u1, ppc_load_aligned(q8 + 16), s));
}

// Q2_K block (84 bytes): scales[16] (low nibble scale, high nibble min),
// qs[64] (2-bit), d, dmin. Value = d * sc * q - dmin * mn.
static inline float dot_q2_K_block_ppc(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    const uint8_t* scales = x;
    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    int acc = 0, macc = 0;
    for (int half = 0; half < 2; ++half) {
        const __vector unsigned char qa = ppc_load(x + 16 + 32 * half);
        const __vector unsigned char qb = ppc_load(x + 16 + 32 * half + 16);
        for (int j = 0; j < 4; ++j) {
            const __vector unsigned char sh = vec_splats((unsigned char)(2 * j));
            const int is = 8 * half + 2 * j;  // sub-block (16 elements) index
            const int8_t* q = q8 + 128 * half + 32 * j;
            acc += dot16_u8_q8(vec_sr(qa, sh) & m3, q) * (scales[is] & 0xF);
            acc += dot16_u8_q8(vec_sr(qb, sh) & m3, q + 16) * (scales[is + 1] & 0xF);
            macc += bsums[is] * (scales[is] >> 4) + bsums[is + 1] * (scales[is + 1] >> 4);
        }
    }
    return ppc_half_at(x + 80) * (float)acc - ppc_half_at(x + 82) * (float)macc;
}

// Q3_K block (110 bytes): hmask[32], qs[64] (2-bit), scales[12] (16 x 6-bit,
// offset 32), d. Value = d * (sc - 32) * (q + 4 * hbit - 4).
static inline float dot_q3_K_block_ppc(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    // Unpack the scales exactly as dequantize_q3_k_row does (the kmask trick
    // only moves bits within bytes, so it is byte-order independent).
    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    std::memcpy(aux, x + 96, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int8_t sc[16];
    std::memcpy(sc, aux, 16);

    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    const __vector unsigned char one = vec_splats((unsigned char)1);
    const __vector unsigned char two = vec_splats((unsigned char)2);
    const __vector unsigned char hm_a = ppc_load(x);
    const __vector unsigned char hm_b = ppc_load(x + 16);
    int acc = 0;
    for (int half = 0; half < 2; ++half) {
        const __vector unsigned char qa = ppc_load(x + 32 + 32 * half);
        const __vector unsigned char qb = ppc_load(x + 32 + 32 * half + 16);
        for (int j = 0; j < 4; ++j) {
            const __vector unsigned char sh = vec_splats((unsigned char)(2 * j));
            const __vector unsigned char hb = vec_splats((unsigned char)(4 * half + j));
            const int is = 8 * half + 2 * j;
            const int8_t* q = q8 + 128 * half + 32 * j;
            // q + 4 * hbit in [0, 8); the -4 comes off via the bsums
            const __vector unsigned char ua = (vec_sr(qa, sh) & m3) | vec_sl(vec_sr(hm_a, hb) & one, two);
            const __vector unsigned char ub = (vec_sr(qb, sh) & m3) | vec_sl(vec_sr(hm_b, hb) & one, two);
            acc += (dot16_u8_q8(ua, q) - 4 * bsums[is]) * (sc[is] - 32);
            acc += (dot16_u8_q8(ub, q + 16) - 4 * bsums[is + 1]) * (sc[is + 1] - 32);
        }
    }
    return ppc_half_at(x + 108) * (float)acc;
}

// Q4_K block (144 bytes): d, dmin, scales[12] (8 x 6-bit scale/min), qs[128].
// Each 32-byte qs run holds two 32-element sub-blocks: low nibbles, then high.
static inline float dot_q4_K_block_ppc(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    uint8_t sc[8], mn[8];
    decode_q4_k_scales_vsx(x + 4, sc, mn);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    int acc = 0, macc = 0;
    for (int j = 0; j < 4; ++j) {
        const __vector unsigned char b0 = ppc_load(x + 16 + 32 * j);
        const __vector unsigned char b1 = ppc_load(x + 16 + 32 * j + 16);
        acc += dot32_u8_q8(b0 & m4, b1 & m4, q8 + 64 * j) * sc[2 * j];
        acc += dot32_u8_q8(vec_sr(b0, s4), vec_sr(b1, s4), q8 + 64 * j + 32) * sc[2 * j + 1];
        macc += (bsums[4 * j] + bsums[4 * j + 1]) * mn[2 * j] +
                (bsums[4 * j + 2] + bsums[4 * j + 3]) * mn[2 * j + 1];
    }
    return ppc_half_at(x) * (float)acc - ppc_half_at(x + 2) * (float)macc;
}

// Q5_K block (176 bytes): d, dmin, scales[12], qh[32], qs[128]. As Q4_K, with
// the fifth bit of sub-block s in bit s of qh.
static inline float dot_q5_K_block_ppc(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    uint8_t sc[8], mn[8];
    decode_q4_k_scales_vsx(x + 4, sc, mn);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char one = vec_splats((unsigned char)1);
    const __vector unsigned char h0 = ppc_load(x + 16);
    const __vector unsigned char h1 = ppc_load(x + 32);
    int acc = 0, macc = 0;
    for (int j = 0; j < 4; ++j) {
        const __vector unsigned char sl = vec_splats((unsigned char)(2 * j));
        const __vector unsigned char sh = vec_splats((unsigned char)(2 * j + 1));
        const __vector unsigned char b0 = ppc_load(x + 48 + 32 * j);
        const __vector unsigned char b1 = ppc_load(x + 48 + 32 * j + 16);
        const __vector unsigned char lo0 = (b0 & m4) | vec_sl(vec_sr(h0, sl) & one, s4);
        const __vector unsigned char lo1 = (b1 & m4) | vec_sl(vec_sr(h1, sl) & one, s4);
        const __vector unsigned char hi0 = vec_sr(b0, s4) | vec_sl(vec_sr(h0, sh) & one, s4);
        const __vector unsigned char hi1 = vec_sr(b1, s4) | vec_sl(vec_sr(h1, sh) & one, s4);
        acc += dot32_u8_q8(lo0, lo1, q8 + 64 * j) * sc[2 * j];
        acc += dot32_u8_q8(hi0, hi1, q8 + 64 * j + 32) * sc[2 * j + 1];
        macc += (bsums[4 * j] + bsums[4 * j + 1]) * mn[2 * j] +
                (bsums[4 * j + 2] + bsums[4 * j + 3]) * mn[2 * j + 1];
    }
    return ppc_half_at(x) * (float)acc - ppc_half_at(x + 2) * (float)macc;
}

// Q6_K block (210 bytes): ql[128], qh[64], scales[16] (int8), d. Two 128-
// element halves, each using 64 ql bytes, 32 qh bytes and 8 scales; for l in
// [0, 32):
//   e[l]      = (ql[l]    & 0xF) | ((qh[l] >> 0) & 3) << 4   (scale sc[l/16 + 0])
//   e[l + 32] = (ql[l+32] & 0xF) | ((qh[l] >> 2) & 3) << 4   (scale sc[l/16 + 2])
//   e[l + 64] = (ql[l]    >> 4)  | ((qh[l] >> 4) & 3) << 4   (scale sc[l/16 + 4])
//   e[l + 96] = (ql[l+32] >> 4)  | ((qh[l] >> 6) & 3) << 4   (scale sc[l/16 + 6])
// minus 32, times d.
static inline float dot_q6_K_block_ppc(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    const __vector unsigned char s2 = vec_splats((unsigned char)2);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char s6 = vec_splats((unsigned char)6);
    const int8_t* scales = reinterpret_cast<const int8_t*>(x + 192);
    int acc = 0;
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = x + 64 * half;
        const uint8_t* qh = x + 128 + 32 * half;
        const int8_t* sc = scales + 8 * half;
        const int8_t* q = q8 + 128 * half;
        const int16_t* bs = bsums + 8 * half;
        for (int g = 0; g < 2; ++g) {  // l in [16g, 16g + 16)
            const int l0 = 16 * g;
            const __vector unsigned char a = ppc_load(ql + l0);
            const __vector unsigned char b = ppc_load(ql + 32 + l0);
            const __vector unsigned char h = ppc_load(qh + l0);
            // unsigned 6-bit values; the -32 comes off via the bsums
            const __vector unsigned char u1 = (a & m4) | vec_sl(h & m3, s4);
            const __vector unsigned char u2 = (b & m4) | vec_sl(vec_sr(h, s2) & m3, s4);
            const __vector unsigned char u3 = vec_sr(a, s4) | vec_sl(vec_sr(h, s4) & m3, s4);
            const __vector unsigned char u4 = vec_sr(b, s4) | vec_sl(vec_sr(h, s6), s4);
            acc += (dot16_u8_q8(u1, q + l0) - 32 * bs[g + 0]) * sc[g + 0];
            acc += (dot16_u8_q8(u2, q + 32 + l0) - 32 * bs[g + 2]) * sc[g + 2];
            acc += (dot16_u8_q8(u3, q + 64 + l0) - 32 * bs[g + 4]) * sc[g + 4];
            acc += (dot16_u8_q8(u4, q + 96 + l0) - 32 * bs[g + 6]) * sc[g + 6];
        }
    }
    return ppc_half_at(x + 208) * (float)acc;
}

using KQuantBlockDot = float (*)(const uint8_t*, const int8_t*, const int16_t*);

template <KQuantBlockDot BlockDot>
static void gemm_kquant_ppc(const float* a, const uint8_t* w, float* out, int M, int K, int N,
                            int block_bytes) {
    const activations_q8_K q8(a, M, K);
    const int nb = q8.nb;
    const size_t row_bytes = (size_t)nb * block_bytes;
    cpu::parallel_for_chunks(N, 4, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* row = w + (size_t)n * row_bytes;
            for (int m = 0; m < M; ++m) {
                float sum = 0.0f;
                for (int i = 0; i < nb; ++i)
                    sum += q8.scale(m, i) * BlockDot(row + (size_t)i * block_bytes, q8.q(m, i),
                                                     q8.bs(m, i));
                out[(size_t)m * N + n] = sum;
            }
        }
    });
}

static void gemm_q2_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
    gemm_kquant_ppc<dot_q2_K_block_ppc>(a, w, o, M, K, N, 84);
}
static void gemm_q3_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
    gemm_kquant_ppc<dot_q3_K_block_ppc>(a, w, o, M, K, N, 110);
}
static void gemm_q4_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
    gemm_kquant_ppc<dot_q4_K_block_ppc>(a, w, o, M, K, N, 144);
}
static void gemm_q5_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
    gemm_kquant_ppc<dot_q5_K_block_ppc>(a, w, o, M, K, N, 176);
}
static void gemm_q6_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
    gemm_kquant_ppc<dot_q6_K_block_ppc>(a, w, o, M, K, N, 210);
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
