#pragma once
#include "cpu/common/thread_pool.h"
// PowerPC (AltiVec/VSX) K-quant GEMMs for decode and prefill (M >= 1).
// Provides gemm_q2_K_vsx .. gemm_q6_K_vsx (the suffix is historical; they build
// for AltiVec too). All compute out = a @ w^T, a is [M, K], w is [N, K]
// quantized.

#include "lowbit.h"
#include "ppc_simd.h"
#include "scratch.h"
#include "tiled.h"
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
    raw_scratch<int8_t> qs;      // [M * nb][256]
    raw_scratch<int16_t> bsums;  // [M * nb][16]: sums of 16-element groups
    raw_scratch<float> d;        // [M * nb]
    raw_scratch<float> d4;       // [M * nb][4]: d replicated (16-byte aligned vector loads)
    // [M * nb][8]: sums of the 32-element sub-blocks k in the order
    // 0, 4, 1, 5, 2, 6, 3, 7 (Q4_K/Q5_K minimums, see kq_mn_order)
    raw_scratch<int16_t> bsums8;

    activations_q8_K(const float* a, int M, int K)
        : nb((K + 255) / 256),
          qs((size_t)M * ((K + 255) / 256) * 256),
          bsums((size_t)M * ((K + 255) / 256) * 16),
          d((size_t)M * ((K + 255) / 256)),
          d4((size_t)M * ((K + 255) / 256) * 4),
          bsums8((size_t)M * ((K + 255) / 256) * 8) {
        if (M == 1) {
            quantize(a, K, 0, 1);
        } else {
            // Prefill: rows are independent; quantize them across the pool
            // (this ran on one core before, ahead of every K-quant GEMM).
            cpu::parallel_for_chunks(M, 1, [&](int m0, int m1) { quantize(a, K, m0, m1); });
        }
    }
    void quantize(const float* a, int K, int m0, int m1) {
#if !defined(__LITTLE_ENDIAN__)
        if (g_ppc_qact) {
            for (int m = m0; m < m1; ++m) quantize_vec(a + (size_t)m * K, K, m);
            return;
        }
#endif
        raw_scratch<block_q8_K> blocks(nb);
        for (int m = m0; m < m1; ++m) {
            quantize_row_q8_K(a + (size_t)m * K, blocks.data(), K);
            for (int i = 0; i < nb; ++i) put_block(blocks[i], (size_t)m * nb + i);
        }
    }
    void put_block(const block_q8_K& s, size_t b) {
        std::memcpy(qs.data() + b * 256, s.qs, 256);
        std::memcpy(bsums.data() + b * 16, s.bsums, 32);
        d[b] = s.d;
        for (int l = 0; l < 4; ++l) d4[b * 4 + l] = s.d;
        int16_t* o = bsums8.data() + b * 8;
        for (int k = 0; k < 8; ++k)
            o[(k & 3) * 2 + (k >> 2)] = (int16_t)(s.bsums[2 * k] + s.bsums[2 * k + 1]);
    }
#if !defined(__LITTLE_ENDIAN__)
    // quantize_row_q8_K in AltiVec, bit-identical for finite inputs. The scale
    // needs a scalar divide; it is done for the whole row between two vector
    // passes, so no load hits a store still in flight.
    void quantize_vec(const float* a, int K, int m) {
        typedef __vector float vf;
        typedef __vector unsigned int vu;
        typedef __vector signed int vi;
        const size_t b0 = (size_t)m * nb;
        const int nf = K / 256;  // full blocks; a partial one goes scalar
        const vu sm = vec_splats(0x7fffffffu);
        const vi izero = vec_splats(0);
        // Pass 1: max |x| and the signed values that attain it. d4 holds, per
        // block, {amax, max(x), max(-x), -} until pass 2 replaces it.
        for (int i = 0; i < nf; ++i) {
            const float* p = a + (size_t)i * 256;
            vf mx = ppc_load(p), mn = mx, mx2 = ppc_load(p + 4), mn2 = mx2;
            for (int j = 8; j < 256; j += 8) {
                if (g_ppc_pf_bytes) __builtin_prefetch(p + j + 64);
                const vf x = ppc_load(p + j), y = ppc_load(p + j + 4);
                mx = vec_max(mx, x);
                mn = vec_min(mn, x);
                mx2 = vec_max(mx2, y);
                mn2 = vec_min(mn2, y);
            }
            mx = vec_max(mx, mx2);
            mn = vec_min(mn, mn2);
            mx = vec_max(mx, vec_sld(mx, mx, 8));
            mn = vec_min(mn, vec_sld(mn, mn, 8));
            mx = vec_max(mx, vec_sld(mx, mx, 4));
            mn = vec_min(mn, vec_sld(mn, mn, 4));
            vec_st(vec_mergeh(mx, mn), 0, d4.data() + (b0 + i) * 4);
        }
        // Pass 2: iscale = -127 / (the signed value of largest magnitude).
        raw_scratch<float> is4((size_t)nb * 4);
        scratch_vec<unsigned char> slow(nb, 0);
        for (int i = 0; i < nf; ++i) {
            const float* t = d4.data() + (b0 + i) * 4;
            const float hi = t[0], lo = t[1];
            const float up = hi, dn = -lo;
            const float amax = up > dn ? up : dn;
            // A tie of +amax and -amax is decided by position, and tiny blocks
            // may involve denormals: both take the scalar code.
            if (up == dn || !(amax >= 0x1p-60f)) {
                slow[i] = 1;
                continue;
            }
            const float iscale = -127.0f / (up > dn ? hi : lo);
            const float dd = 1.0f / iscale;
            for (int l = 0; l < 4; ++l) is4[(size_t)i * 4 + l] = iscale;
            d[b0 + i] = dd;
        }
        // Pass 3: round(iscale * x) by the 1.5 * 2^23 trick (as nearest_int_f,
        // whose scalar form is also fused), pack, block sums.
        const vf magic = vec_splats(12582912.0f);
        const vi mbits = (vi)magic;
        for (int i = 0; i < nb; ++i) {
            const float* p = a + (size_t)i * 256;
            if (i >= nf || slow[i]) {
                block_q8_K blk;
                quantize_row_q8_K(p, &blk, i >= nf ? K - i * 256 : 256);
                put_block(blk, b0 + i);
                continue;
            }
            const vf isv = vec_ld(0, is4.data() + (size_t)i * 4);
            int8_t* o = qs.data() + (b0 + i) * 256;
            int16_t* bo = bsums.data() + (b0 + i) * 16;
            vi sums[4];
            vi g[4];
            for (int j = 0; j < 16; ++j) {
                const float* s = p + 16 * j;
                if (g_ppc_pf_bytes) {
                    __builtin_prefetch(s + 48);
                    __builtin_prefetch(s + 56);
                }
                const vi i0 = vec_sub((vi)vec_madd(ppc_load(s), isv, magic), mbits);
                const vi i1 = vec_sub((vi)vec_madd(ppc_load(s + 4), isv, magic), mbits);
                const vi i2 = vec_sub((vi)vec_madd(ppc_load(s + 8), isv, magic), mbits);
                const vi i3 = vec_sub((vi)vec_madd(ppc_load(s + 12), isv, magic), mbits);
                const __vector signed char b = vec_packs(vec_packs(i0, i1), vec_packs(i2, i3));
                vec_st(b, 16 * j, o);
                g[j & 3] = vec_sum4s(b, izero);
                if ((j & 3) == 3) sums[j >> 2] = ppc_reduce4_i32(g[0], g[1], g[2], g[3]);
            }
            const __vector signed short lo = vec_packs(sums[0], sums[1]);
            const __vector signed short hi = vec_packs(sums[2], sums[3]);
            vec_st(lo, 0, bo);
            vec_st(hi, 16, bo);
            // 32-element sums: s8[k] = bsums[2k] + bsums[2k + 1]
            const vi e0 = vec_sum4s(lo, izero), e1 = vec_sum4s(hi, izero);
            vec_st(vec_packs(vec_mergeh(e0, e1), vec_mergel(e0, e1)), 0,
                   bsums8.data() + (b0 + i) * 8);
            const vf dv = ppc_splat_f32_at(d.data() + b0 + i);
            vec_st(dv, 0, d4.data() + (b0 + i) * 4);
        }
    }
#endif
    const int8_t* q(int m, int i) const { return qs.data() + ((size_t)m * nb + i) * 256; }
    const int16_t* bs(int m, int i) const { return bsums.data() + ((size_t)m * nb + i) * 16; }
    const int16_t* bs8(int m, int i) const { return bsums8.data() + ((size_t)m * nb + i) * 8; }
    float scale(int m, int i) const { return d[(size_t)m * nb + i]; }
    const float* scale4(int m, int i) const { return d4.data() + ((size_t)m * nb + i) * 4; }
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

// ============================================================================
// Vector-epilogue K-quant blocks (big-endian AltiVec: G4/G5).
//
// The block dots above reduce every 16- or 32-element sub-block to a GPR
// (vsumsws + vec_extract), decode the scales in GPRs and convert to float
// through memory: 8-16 store/load round trips per block, each a load-hit-
// store on the PowerPC 970. These keep the sub-block partials in vector
// registers (transpose-reduced four at a time), decode scales/minimums with
// vperm/shift/mask, apply the bsums corrections as vectors and return the
// block's contribution as a float vector (summed across lanes once per row).
// ============================================================================
#if !defined(__LITTLE_ENDIAN__)
#    define FORGE_PPC_KQ_VEPI 1

static inline __vector float ppc_u32_to_f32(__vector unsigned int v) {
    return vec_ctf((__vector signed int)v, 0);
}

// 16 bytes at p: lvx when the caller knows p is 16-byte aligned (Q4_K/Q5_K
// blocks are 144/176 bytes, multiples of 16, so every block of a 16-byte
// aligned tensor is aligned), else the lvx/lvx/lvsl/vperm unaligned load.
// The aligned form saves a load and, more importantly on the 970, the vperm:
// all permutes share the single VPERM pipe with the scale decode.
template <bool A>
static FORGE_PPC_INLINE __vector unsigned char kq_ld(const uint8_t* p) {
    if (A) return vec_ld(0, p);
    return ppc_load(p);
}

// d, dmin (fp16 at x, x + 2) and the 8 + 8 six-bit scales/mins of Q4_K/Q5_K
// (12 bytes at x + 4), all from the block's first 16 bytes.
struct kq4_scales {
    __vector float d, dmin, sc_a, sc_b, mn_a, mn_b;
};
template <bool A>
static FORGE_PPC_INLINE kq4_scales decode_kq4_head(const uint8_t* x) {
    const __vector unsigned char v = kq_ld<A>(x);
    const __vector unsigned char z8 = vec_splats((unsigned char)0);
    // sc0..3 = b0..3 & 63, sc4..7 = (b8..11 & 15) | (b0..3 >> 6) << 4,
    // mn0..3 = b4..7 & 63, mn4..7 = (b8..11 >> 4) | (b4..7 >> 6) << 4,
    // with b_i = scales[i] = v[4 + i]. Lanes 0-7: sc, lanes 8-15: mn.
    const __vector unsigned char pl = {4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15};
    const __vector unsigned char ph = {16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16, 8, 9, 10, 11};
    const __vector unsigned char sh = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4};
    const __vector unsigned char mk = {63, 63, 63, 63, 15, 15, 15, 15, 63, 63, 63, 63, 15, 15, 15, 15};
    const __vector unsigned char lo = vec_and(vec_sr(vec_perm(v, z8, pl), sh), mk);
    const __vector unsigned char hi =
        vec_sl(vec_sr(vec_perm(v, z8, ph), vec_splats((unsigned char)6)), vec_splats((unsigned char)4));
    const __vector unsigned char scm = vec_or(lo, hi);
    const __vector unsigned short z16 = vec_splats((unsigned short)0);
    const __vector unsigned short sc16 = (__vector unsigned short)vec_mergeh(z8, scm);
    const __vector unsigned short mn16 = (__vector unsigned short)vec_mergel(z8, scm);
    kq4_scales r;
    r.sc_a = ppc_u32_to_f32((__vector unsigned int)vec_mergeh(z16, sc16));
    r.sc_b = ppc_u32_to_f32((__vector unsigned int)vec_mergel(z16, sc16));
    r.mn_a = ppc_u32_to_f32((__vector unsigned int)vec_mergeh(z16, mn16));
    r.mn_b = ppc_u32_to_f32((__vector unsigned int)vec_mergel(z16, mn16));
    const __vector unsigned int w = (__vector unsigned int)v;
    const __vector float f = ppc_half_bits_to_f32(
        vec_mergeh(vec_sr(w, vec_splats(16u)), vec_and(w, vec_splats(0xFFFFu))));
    r.d = ppc_vspltw<0>(f);
    r.dmin = ppc_vspltw<1>(f);
    return r;
}

// d * sum_j sc_j * S_j - dmin * sum_j mn_j * (bsums[2j] + bsums[2j + 1]).
static FORGE_PPC_INLINE __vector float kq4_finish(const kq4_scales& h, __vector signed int s_lo,
                                        __vector signed int s_hi, const int16_t* bsums) {
    const __vector float nzero = vec_splats(-0.0f);
    const __vector signed int zero = vec_splats(0);
    const __vector signed int p_lo = vec_sum4s(vec_ld(0, bsums), zero);
    const __vector signed int p_hi = vec_sum4s(vec_ld(16, bsums), zero);
    const __vector float sc = vec_madd(vec_ctf(s_hi, 0), h.sc_b, vec_madd(vec_ctf(s_lo, 0), h.sc_a, nzero));
    const __vector float mn = vec_madd(vec_ctf(p_hi, 0), h.mn_b, vec_madd(vec_ctf(p_lo, 0), h.mn_a, nzero));
    return vec_nmsub(h.dmin, mn, vec_madd(h.d, sc, nzero));
}

static FORGE_PPC_INLINE __vector signed int msum32_u8(__vector unsigned char u0, __vector unsigned char u1,
                                            const int8_t* q8) {
    return ppc_msum_u8s8(u1, ppc_load_aligned(q8 + 16),
                         ppc_msum_u8s8(u0, ppc_load_aligned(q8), vec_splats(0)));
}

template <bool A = false>
static FORGE_PPC_INLINE __vector float q4_K_block_vepi(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    const kq4_scales h = decode_kq4_head<A>(x);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    __vector signed int s[8];
    for (int j = 0; j < 4; ++j) {
        const __vector unsigned char b0 = kq_ld<A>(x + 16 + 32 * j);
        const __vector unsigned char b1 = kq_ld<A>(x + 16 + 32 * j + 16);
        s[2 * j] = msum32_u8(vec_and(b0, m4), vec_and(b1, m4), q8 + 64 * j);
        s[2 * j + 1] = msum32_u8(vec_sr(b0, s4), vec_sr(b1, s4), q8 + 64 * j + 32);
    }
    return kq4_finish(h, ppc_reduce4_i32(s[0], s[1], s[2], s[3]),
                      ppc_reduce4_i32(s[4], s[5], s[6], s[7]), bsums);
}

template <bool A = false>
static FORGE_PPC_INLINE __vector float q5_K_block_vepi(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    const kq4_scales h = decode_kq4_head<A>(x);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char one = vec_splats((unsigned char)1);
    const __vector unsigned char h0 = kq_ld<A>(x + 16);
    const __vector unsigned char h1 = kq_ld<A>(x + 32);
    __vector signed int s[8];
    for (int j = 0; j < 4; ++j) {
        const __vector unsigned char sl = vec_splats((unsigned char)(2 * j));
        const __vector unsigned char sh = vec_splats((unsigned char)(2 * j + 1));
        const __vector unsigned char b0 = kq_ld<A>(x + 48 + 32 * j);
        const __vector unsigned char b1 = kq_ld<A>(x + 48 + 32 * j + 16);
        const __vector unsigned char lo0 = vec_or(vec_and(b0, m4), vec_sl(vec_and(vec_sr(h0, sl), one), s4));
        const __vector unsigned char lo1 = vec_or(vec_and(b1, m4), vec_sl(vec_and(vec_sr(h1, sl), one), s4));
        const __vector unsigned char hi0 = vec_or(vec_sr(b0, s4), vec_sl(vec_and(vec_sr(h0, sh), one), s4));
        const __vector unsigned char hi1 = vec_or(vec_sr(b1, s4), vec_sl(vec_and(vec_sr(h1, sh), one), s4));
        s[2 * j] = msum32_u8(lo0, lo1, q8 + 64 * j);
        s[2 * j + 1] = msum32_u8(hi0, hi1, q8 + 64 * j + 32);
    }
    return kq4_finish(h, ppc_reduce4_i32(s[0], s[1], s[2], s[3]),
                      ppc_reduce4_i32(s[4], s[5], s[6], s[7]), bsums);
}

// Q6_K: 16 sub-blocks of 16; t[k] = partials of sub-block k (scale sc[k]).
static FORGE_PPC_INLINE __vector float q6_K_block_vepi(const uint8_t* x, const int8_t* q8, const int16_t* bsums) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    const __vector unsigned char s2 = vec_splats((unsigned char)2);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char s6 = vec_splats((unsigned char)6);
    const __vector signed int zero = vec_splats(0);
    const __vector float nzero = vec_splats(-0.0f);
    // The 210-byte block is never 16-byte aligned in general, so stream it as
    // 14 aligned quadwords and realign with one lvsl permute: chunk j (bytes
    // 16j..16j+15) = vperm(L[j], L[j+1]). For an aligned x the permute picks
    // L[j] alone. L[13] starts at x + 208 at most, inside the block (d), so
    // nothing past the block is touched. 14 lvx + 1 lvsl instead of 26 + 13.
    const __vector unsigned char pm = vec_lvsl(0, x);
    __vector unsigned char L[14];
    for (int i = 0; i < 14; ++i) L[i] = vec_ld(16 * i, x);
    __vector signed int t[16];
    for (int half = 0; half < 2; ++half) {
        const int8_t* q = q8 + 128 * half;
        for (int g = 0; g < 2; ++g) {
            const int l0 = 16 * g;
            const int ca = 4 * half + g, cb = 4 * half + 2 + g, ch = 8 + 2 * half + g;
            const __vector unsigned char a = vec_perm(L[ca], L[ca + 1], pm);
            const __vector unsigned char b = vec_perm(L[cb], L[cb + 1], pm);
            const __vector unsigned char hb = vec_perm(L[ch], L[ch + 1], pm);
            const __vector unsigned char u1 = vec_or(vec_and(a, m4), vec_sl(vec_and(hb, m3), s4));
            const __vector unsigned char u2 = vec_or(vec_and(b, m4), vec_sl(vec_and(vec_sr(hb, s2), m3), s4));
            const __vector unsigned char u3 = vec_or(vec_sr(a, s4), vec_sl(vec_and(vec_sr(hb, s4), m3), s4));
            const __vector unsigned char u4 = vec_or(vec_sr(b, s4), vec_sl(vec_sr(hb, s6), s4));
            const int k = 8 * half + g;
            t[k + 0] = ppc_msum_u8s8(u1, ppc_load_aligned(q + l0), zero);
            t[k + 2] = ppc_msum_u8s8(u2, ppc_load_aligned(q + 32 + l0), zero);
            t[k + 4] = ppc_msum_u8s8(u3, ppc_load_aligned(q + 64 + l0), zero);
            t[k + 6] = ppc_msum_u8s8(u4, ppc_load_aligned(q + 96 + l0), zero);
        }
    }
    const __vector signed short bs_a = vec_ld(0, bsums);
    const __vector signed short bs_b = vec_ld(16, bsums);
    const __vector signed char sc8 = (__vector signed char)vec_perm(L[12], L[13], pm);
    const __vector signed short sc_a = vec_unpackh(sc8);
    const __vector signed short sc_b = vec_unpackl(sc8);
    const __vector unsigned int five = vec_splats(5u);
    const __vector signed int bsq[4] = {vec_unpackh(bs_a), vec_unpackl(bs_a), vec_unpackh(bs_b),
                                        vec_unpackl(bs_b)};
    const __vector signed int scq[4] = {vec_unpackh(sc_a), vec_unpackl(sc_a), vec_unpackh(sc_b),
                                        vec_unpackl(sc_b)};
    __vector float acc = nzero;
    for (int qd = 0; qd < 4; ++qd) {
        const __vector signed int sq =
            ppc_reduce4_i32(t[4 * qd], t[4 * qd + 1], t[4 * qd + 2], t[4 * qd + 3]);
        // unsigned 6-bit values: the -32 comes off through the bsums
        const __vector signed int dq = vec_sub(sq, vec_sl(bsq[qd], five));
        acc = vec_madd(vec_ctf(dq, 0), vec_ctf(scq[qd], 0), acc);
    }
    const __vector unsigned short hd = ppc_lde_half_lane0(x + 208);
    const __vector float d = ppc_vspltw<0>(ppc_half_bits_to_f32((__vector unsigned int)vec_mergeh(
        vec_splats((unsigned short)0), hd)));
    return vec_madd(d, acc, nzero);
}

// ---------------------------------------------------------------------------
// Prefill microkernels: one weight block against four activation rows. The
// block's scales are decoded and its quants unpacked once, then reused for
// the four rows (the per-row path redid that for every prompt token). Per row
// the integer partials, reductions and float operations are exactly those of
// the *_block_vepi functions above, in the same order, so the results are
// bit-identical. q[r], bs[r] point at row r's activation block; d[r] is row
// r's block scale; acc[r] accumulates as in gemm_kquant_vepi.
// ---------------------------------------------------------------------------
using KQuantBlockX4 = void (*)(const uint8_t*, const int8_t* const*, const int16_t* const*,
                               const float* const*, __vector float*);

template <bool A>
static FORGE_PPC_INLINE void q4_K_block_x4(const uint8_t* x, const int8_t* const* q,
                                           const int16_t* const* bs, const float* const* d,
                                           __vector float* acc) {
    const kq4_scales h = decode_kq4_head<A>(x);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    __vector signed int R[2][4];
    for (int jp = 0; jp < 2; ++jp) {
        __vector unsigned char u[8];   // lo0, lo1, hi0, hi1 for j = 2jp, 2jp + 1
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * jp + jj;
            const __vector unsigned char b0 = kq_ld<A>(x + 16 + 32 * j);
            const __vector unsigned char b1 = kq_ld<A>(x + 16 + 32 * j + 16);
            u[4 * jj + 0] = vec_and(b0, m4);
            u[4 * jj + 1] = vec_and(b1, m4);
            u[4 * jj + 2] = vec_sr(b0, s4);
            u[4 * jj + 3] = vec_sr(b1, s4);
        }
        for (int r = 0; r < 4; ++r) {
            const int8_t* qa = q[r] + 128 * jp;
            R[jp][r] = ppc_reduce4_i32(msum32_u8(u[0], u[1], qa), msum32_u8(u[2], u[3], qa + 32),
                                       msum32_u8(u[4], u[5], qa + 64), msum32_u8(u[6], u[7], qa + 96));
        }
    }
    for (int r = 0; r < 4; ++r)
        acc[r] = vec_madd(kq4_finish(h, R[0][r], R[1][r], bs[r]), ppc_splat_f32_at(d[r]), acc[r]);
}

template <bool A>
static FORGE_PPC_INLINE void q5_K_block_x4(const uint8_t* x, const int8_t* const* q,
                                           const int16_t* const* bs, const float* const* d,
                                           __vector float* acc) {
    const kq4_scales h = decode_kq4_head<A>(x);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char one = vec_splats((unsigned char)1);
    const __vector unsigned char h0 = kq_ld<A>(x + 16);
    const __vector unsigned char h1 = kq_ld<A>(x + 32);
    __vector signed int R[2][4];
    for (int jp = 0; jp < 2; ++jp) {
        __vector unsigned char u[8];
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * jp + jj;
            const __vector unsigned char sl = vec_splats((unsigned char)(2 * j));
            const __vector unsigned char sh = vec_splats((unsigned char)(2 * j + 1));
            const __vector unsigned char b0 = kq_ld<A>(x + 48 + 32 * j);
            const __vector unsigned char b1 = kq_ld<A>(x + 48 + 32 * j + 16);
            u[4 * jj + 0] = vec_or(vec_and(b0, m4), vec_sl(vec_and(vec_sr(h0, sl), one), s4));
            u[4 * jj + 1] = vec_or(vec_and(b1, m4), vec_sl(vec_and(vec_sr(h1, sl), one), s4));
            u[4 * jj + 2] = vec_or(vec_sr(b0, s4), vec_sl(vec_and(vec_sr(h0, sh), one), s4));
            u[4 * jj + 3] = vec_or(vec_sr(b1, s4), vec_sl(vec_and(vec_sr(h1, sh), one), s4));
        }
        for (int r = 0; r < 4; ++r) {
            const int8_t* qa = q[r] + 128 * jp;
            R[jp][r] = ppc_reduce4_i32(msum32_u8(u[0], u[1], qa), msum32_u8(u[2], u[3], qa + 32),
                                       msum32_u8(u[4], u[5], qa + 64), msum32_u8(u[6], u[7], qa + 96));
        }
    }
    for (int r = 0; r < 4; ++r)
        acc[r] = vec_madd(kq4_finish(h, R[0][r], R[1][r], bs[r]), ppc_splat_f32_at(d[r]), acc[r]);
}

static FORGE_PPC_INLINE void q6_K_block_x4(const uint8_t* x, const int8_t* const* q,
                                           const int16_t* const* bs, const float* const* d,
                                           __vector float* acc) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    const __vector unsigned char s2 = vec_splats((unsigned char)2);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char s6 = vec_splats((unsigned char)6);
    const __vector signed int zero = vec_splats(0);
    const __vector float nzero = vec_splats(-0.0f);
    const __vector unsigned int five = vec_splats(5u);
    const __vector unsigned char pm = vec_lvsl(0, x);
    __vector unsigned char L[14];
    for (int i = 0; i < 14; ++i) L[i] = vec_ld(16 * i, x);
    const __vector signed char sc8 = (__vector signed char)vec_perm(L[12], L[13], pm);
    const __vector signed short sc_a = vec_unpackh(sc8);
    const __vector signed short sc_b = vec_unpackl(sc8);
    const __vector signed int scq[4] = {vec_unpackh(sc_a), vec_unpackl(sc_a), vec_unpackh(sc_b),
                                        vec_unpackl(sc_b)};
    __vector float aq[4] = {nzero, nzero, nzero, nzero};
    for (int half = 0; half < 2; ++half) {
        // u[4g + 0..3] = u1..u4 of group g (the per-row path's t[k], t[k+2], t[k+4], t[k+6])
        __vector unsigned char u[8];
        for (int g = 0; g < 2; ++g) {
            const int ca = 4 * half + g, cb = 4 * half + 2 + g, ch = 8 + 2 * half + g;
            const __vector unsigned char a = vec_perm(L[ca], L[ca + 1], pm);
            const __vector unsigned char b = vec_perm(L[cb], L[cb + 1], pm);
            const __vector unsigned char hb = vec_perm(L[ch], L[ch + 1], pm);
            u[4 * g + 0] = vec_or(vec_and(a, m4), vec_sl(vec_and(hb, m3), s4));
            u[4 * g + 1] = vec_or(vec_and(b, m4), vec_sl(vec_and(vec_sr(hb, s2), m3), s4));
            u[4 * g + 2] = vec_or(vec_sr(a, s4), vec_sl(vec_and(vec_sr(hb, s4), m3), s4));
            u[4 * g + 3] = vec_or(vec_sr(b, s4), vec_sl(vec_sr(hb, s6), s4));
        }
        for (int r = 0; r < 4; ++r) {
            const int8_t* qa = q[r] + 128 * half;
            // quad 2*half:   t[8h+0..3] = u1(g0), u1(g1), u2(g0), u2(g1)
            // quad 2*half+1: t[8h+4..7] = u3(g0), u3(g1), u4(g0), u4(g1)
            const __vector signed int sq0 = ppc_reduce4_i32(
                ppc_msum_u8s8(u[0], ppc_load_aligned(qa), zero),
                ppc_msum_u8s8(u[4], ppc_load_aligned(qa + 16), zero),
                ppc_msum_u8s8(u[1], ppc_load_aligned(qa + 32), zero),
                ppc_msum_u8s8(u[5], ppc_load_aligned(qa + 48), zero));
            const __vector signed int sq1 = ppc_reduce4_i32(
                ppc_msum_u8s8(u[2], ppc_load_aligned(qa + 64), zero),
                ppc_msum_u8s8(u[6], ppc_load_aligned(qa + 80), zero),
                ppc_msum_u8s8(u[3], ppc_load_aligned(qa + 96), zero),
                ppc_msum_u8s8(u[7], ppc_load_aligned(qa + 112), zero));
            const __vector signed short bsv = vec_ld(16 * half, bs[r]);
            const __vector signed int dq0 = vec_sub(sq0, vec_sl(vec_unpackh(bsv), five));
            const __vector signed int dq1 = vec_sub(sq1, vec_sl(vec_unpackl(bsv), five));
            aq[r] = vec_madd(vec_ctf(dq0, 0), vec_ctf(scq[2 * half], 0), aq[r]);
            aq[r] = vec_madd(vec_ctf(dq1, 0), vec_ctf(scq[2 * half + 1], 0), aq[r]);
        }
    }
    const __vector unsigned short hd = ppc_lde_half_lane0(x + 208);
    const __vector float dd = ppc_vspltw<0>(ppc_half_bits_to_f32((__vector unsigned int)vec_mergeh(
        vec_splats((unsigned short)0), hd)));
    for (int r = 0; r < 4; ++r)
        acc[r] = vec_madd(vec_madd(dd, aq[r], nzero), ppc_splat_f32_at(d[r]), acc[r]);
}

// ---------------------------------------------------------------------------
// Integer-epilogue prefill microkernels (FORGE_PPC_KQX4=1, default).
//
// Measured on the G5 (job 026, g5/tests/bench_kernels.cpp, L1-resident): the
// *_block_x4 kernels above ran at 2.1 (q4_K), 1.8 (q5_K) and 1.4 (q6_K) MACs
// per cycle against a vmsummbm floor of ~8.4 with operand loads. The per-row
// float epilogue (two 4x4 transpose-reduces, vsum4shs, four vcfsx and the
// scale madds for every row and block) plus the scale vectors held live made
// GCC spill: ~850 instructions per block, 88 stvx and 177 lvx among them.
//
// Here the sub-block scales are applied in the integer domain. Each msum
// partial (lanes of 8 products, |.| <= 8*31*128 = 31744 for q5_K, 4*63*128 =
// 32256 for q6_K's 16-element sub-blocks) fits a signed halfword, so pairs of
// sub-blocks are packed with vpkswss (never saturating) and multiplied by
// their 6/8-bit scales with vmsumshm into one int32 accumulator per row; the
// mins / -32 offsets go through vmsumshm on the int16 bsums directly. Per row
// and block that leaves one or two vcfsx and two madds against d*d_act and
// dmin*d_act, with the lanes summed once per output. The integer sums are exact
// (q4_K/q5_K below 2^24 per lane, so their float conversion is exact too); only
// the float rounding order differs from the per-row path, which is why these
// are checked against the scalar reference rather than bitwise.
// d[r] points at row r's block scale replicated four times (activations_q8_K::d4).
// ---------------------------------------------------------------------------
static FORGE_PPC_INLINE __vector signed int kq_pk_msum(__vector signed int a, __vector signed int b,
                                                      __vector signed short c, __vector signed int acc) {
    // vpkuwum (modulo pack) equals the saturating pack here since every
    // partial fits a halfword, and vmsumshm needs no VSCR[SAT] update.
    return vec_msum((__vector signed short)vec_pack(a, b), c, acc);
}

// Halfword pattern [h(2p) x4, h(2p+1) x4] of an 8 x int16 vector.
static FORGE_PPC_INLINE __vector signed short kq_pair_splat(__vector signed short v, int p) {
    const unsigned char a = (unsigned char)(4 * p), b = (unsigned char)(4 * p + 2);
    const __vector unsigned char pat = {a, (unsigned char)(a + 1), a, (unsigned char)(a + 1),
                                        a, (unsigned char)(a + 1), a, (unsigned char)(a + 1),
                                        b, (unsigned char)(b + 1), b, (unsigned char)(b + 1),
                                        b, (unsigned char)(b + 1), b, (unsigned char)(b + 1)};
    return vec_perm(v, v, pat);
}

// Q4_K/Q5_K head: d, dmin as splatted floats; sc[k], mn[k] (k = 0..7) as int16.
struct kq4_iscales {
    __vector float d, dmin;
    __vector signed short sc, mn;
};
template <bool A>
static FORGE_PPC_INLINE kq4_iscales decode_kq4_ihead(const uint8_t* x) {
    const __vector unsigned char v = kq_ld<A>(x);
    const __vector unsigned char z8 = vec_splats((unsigned char)0);
    const __vector unsigned char pl = {4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15};
    const __vector unsigned char ph = {16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16, 8, 9, 10, 11};
    const __vector unsigned char sh = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4};
    const __vector unsigned char mk = {63, 63, 63, 63, 15, 15, 15, 15, 63, 63, 63, 63, 15, 15, 15, 15};
    const __vector unsigned char lo = vec_and(vec_sr(vec_perm(v, z8, pl), sh), mk);
    const __vector unsigned char hi =
        vec_sl(vec_sr(vec_perm(v, z8, ph), vec_splats((unsigned char)6)), vec_splats((unsigned char)4));
    const __vector unsigned char scm = vec_or(lo, hi);
    kq4_iscales r;
    r.sc = (__vector signed short)vec_mergeh(z8, scm);
    r.mn = (__vector signed short)vec_mergel(z8, scm);
    const __vector unsigned int w = (__vector unsigned int)v;
    const __vector float f = ppc_half_bits_to_f32(
        vec_mergeh(vec_sr(w, vec_splats(16u)), vec_and(w, vec_splats(0xFFFFu))));
    r.d = ppc_vspltw<0>(f);
    r.dmin = ppc_vspltw<1>(f);
    return r;
}

// sum_k mn[k] * (bsums[2k] + bsums[2k+1]) per lane (bsums 0..7 cover k = 0..3).
static FORGE_PPC_INLINE __vector signed int kq4_imin(__vector signed short mn, const int16_t* bs) {
    const __vector unsigned char p0 = {0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7};
    const __vector unsigned char p1 = {8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15, 14, 15};
    const __vector signed int z = vec_splats(0);
    return vec_msum(vec_ld(16, bs), vec_perm(mn, mn, p1),
                    vec_msum(vec_ld(0, bs), vec_perm(mn, mn, p0), z));
}

static FORGE_PPC_INLINE void kq4_iapply(const kq4_iscales& h, __vector signed int isum,
                                        __vector signed int imin, const float* d4, __vector float& acc) {
    const __vector float nz = vec_splats(-0.0f);
    const __vector float dr = vec_ld(0, d4);
    acc = vec_madd(vec_ctf(isum, 0), vec_madd(h.d, dr, nz), acc);
    acc = vec_nmsub(vec_ctf(imin, 0), vec_madd(h.dmin, dr, nz), acc);
}

template <bool A>
static FORGE_PPC_INLINE void q4_K_block_x4i(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    const kq4_iscales h = decode_kq4_ihead<A>(x);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    __vector signed int is[4];
    for (int r = 0; r < 4; ++r) is[r] = vec_splats(0);
    for (int j = 0; j < 4; ++j) {
        // 64 elements: sub-block 2j (low nibbles), 2j + 1 (high nibbles)
        const __vector unsigned char b0 = kq_ld<A>(x + 16 + 32 * j);
        const __vector unsigned char b1 = kq_ld<A>(x + 16 + 32 * j + 16);
        const __vector unsigned char l0 = vec_and(b0, m4), l1 = vec_and(b1, m4);
        const __vector unsigned char h0 = vec_sr(b0, s4), h1 = vec_sr(b1, s4);
        const __vector signed short c = kq_pair_splat(h.sc, j);
        for (int r = 0; r < 4; ++r) {
            const int8_t* qa = q[r] + 64 * j;
            is[r] = kq_pk_msum(msum32_u8(l0, l1, qa), msum32_u8(h0, h1, qa + 32), c, is[r]);
        }
    }
    for (int r = 0; r < 4; ++r) kq4_iapply(h, is[r], kq4_imin(h.mn, bs[r]), d[r], acc[r]);
}

template <bool A>
static FORGE_PPC_INLINE void q5_K_block_x4i(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    const kq4_iscales h = decode_kq4_ihead<A>(x);
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char one = vec_splats((unsigned char)1);
    const __vector unsigned char qh0 = kq_ld<A>(x + 16);
    const __vector unsigned char qh1 = kq_ld<A>(x + 32);
    __vector signed int is[4];
    for (int r = 0; r < 4; ++r) is[r] = vec_splats(0);
    for (int j = 0; j < 4; ++j) {
        const __vector unsigned char sl = vec_splats((unsigned char)(2 * j));
        const __vector unsigned char sh = vec_splats((unsigned char)(2 * j + 1));
        const __vector unsigned char b0 = kq_ld<A>(x + 48 + 32 * j);
        const __vector unsigned char b1 = kq_ld<A>(x + 48 + 32 * j + 16);
        const __vector unsigned char l0 = vec_or(vec_and(b0, m4), vec_sl(vec_and(vec_sr(qh0, sl), one), s4));
        const __vector unsigned char l1 = vec_or(vec_and(b1, m4), vec_sl(vec_and(vec_sr(qh1, sl), one), s4));
        const __vector unsigned char h0 = vec_or(vec_sr(b0, s4), vec_sl(vec_and(vec_sr(qh0, sh), one), s4));
        const __vector unsigned char h1 = vec_or(vec_sr(b1, s4), vec_sl(vec_and(vec_sr(qh1, sh), one), s4));
        const __vector signed short c = kq_pair_splat(h.sc, j);
        for (int r = 0; r < 4; ++r) {
            const int8_t* qa = q[r] + 64 * j;
            is[r] = kq_pk_msum(msum32_u8(l0, l1, qa), msum32_u8(h0, h1, qa + 32), c, is[r]);
        }
    }
    for (int r = 0; r < 4; ++r) kq4_iapply(h, is[r], kq4_imin(h.mn, bs[r]), d[r], acc[r]);
}

static FORGE_PPC_INLINE void q6_K_block_x4i(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    const __vector unsigned char m4 = vec_splats((unsigned char)0x0F);
    const __vector unsigned char m3 = vec_splats((unsigned char)3);
    const __vector unsigned char s2 = vec_splats((unsigned char)2);
    const __vector unsigned char s4 = vec_splats((unsigned char)4);
    const __vector unsigned char s6 = vec_splats((unsigned char)6);
    const __vector signed int zero = vec_splats(0);
    const __vector float nz = vec_splats(-0.0f);
    const __vector unsigned char pm = vec_lvsl(0, x);
    // scales: 16 x int8 at x + 192 (chunk 12), d (fp16) at x + 208
    const __vector signed char sc8 = (__vector signed char)vec_perm(vec_ld(192, x), vec_ld(207, x), pm);
    const __vector signed short scv[2] = {vec_unpackh(sc8), vec_unpackl(sc8)};
    __vector signed int is[4];
    for (int r = 0; r < 4; ++r) is[r] = zero;
    for (int half = 0; half < 2; ++half) {
        // u[4g + 0..3] = u1..u4 of group g: sub-blocks 8*half + g, +2, +4, +6.
        // Packs (u1, u2) and (u3, u4) of each group, each half-vector with its
        // own sub-block scale c[2g], c[2g + 1].
        __vector unsigned char u[8];
        __vector signed short c[4];
        for (int g = 0; g < 2; ++g) {
            const int ca = 4 * half + g, cb = 4 * half + 2 + g, ch = 8 + 2 * half + g;
            const __vector unsigned char a = vec_perm(vec_ld(16 * ca, x), vec_ld(16 * ca + 15, x), pm);
            const __vector unsigned char b = vec_perm(vec_ld(16 * cb, x), vec_ld(16 * cb + 15, x), pm);
            const __vector unsigned char hb = vec_perm(vec_ld(16 * ch, x), vec_ld(16 * ch + 15, x), pm);
            u[4 * g + 0] = vec_or(vec_and(a, m4), vec_sl(vec_and(hb, m3), s4));
            u[4 * g + 1] = vec_or(vec_and(b, m4), vec_sl(vec_and(vec_sr(hb, s2), m3), s4));
            u[4 * g + 2] = vec_or(vec_sr(a, s4), vec_sl(vec_and(vec_sr(hb, s4), m3), s4));
            u[4 * g + 3] = vec_or(vec_sr(b, s4), vec_sl(vec_sr(hb, s6), s4));
            // halfword indices in scv[half]: (g, 2 + g) and (4 + g, 6 + g)
            static const __vector unsigned char P[4] = {
                {0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5},
                {8, 9, 8, 9, 8, 9, 8, 9, 12, 13, 12, 13, 12, 13, 12, 13},
                {2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7},
                {10, 11, 10, 11, 10, 11, 10, 11, 14, 15, 14, 15, 14, 15, 14, 15}};
            c[2 * g] = vec_perm(scv[half], scv[half], P[2 * g]);
            c[2 * g + 1] = vec_perm(scv[half], scv[half], P[2 * g + 1]);
        }
        for (int r = 0; r < 4; ++r) {
            const int8_t* qa = q[r] + 128 * half;
            for (int g = 0; g < 2; ++g) {
                const int8_t* qg = qa + 16 * g;
                const __vector signed int t1 = ppc_msum_u8s8(u[4 * g + 0], ppc_load_aligned(qg), zero);
                const __vector signed int t2 = ppc_msum_u8s8(u[4 * g + 1], ppc_load_aligned(qg + 32), zero);
                const __vector signed int t3 = ppc_msum_u8s8(u[4 * g + 2], ppc_load_aligned(qg + 64), zero);
                const __vector signed int t4 = ppc_msum_u8s8(u[4 * g + 3], ppc_load_aligned(qg + 96), zero);
                is[r] = kq_pk_msum(t3, t4, c[2 * g + 1], kq_pk_msum(t1, t2, c[2 * g], is[r]));
            }
        }
    }
    const __vector unsigned short hd = ppc_lde_half_lane0(x + 208);
    const __vector float dd = ppc_vspltw<0>(ppc_half_bits_to_f32((__vector unsigned int)vec_mergeh(
        vec_splats((unsigned short)0), hd)));
    const __vector unsigned int five = vec_splats(5u);
    for (int r = 0; r < 4; ++r) {
        // the 6-bit values are stored unsigned: -32 * sum_k sc[k] * bsums[k]
        const __vector signed int off =
            vec_msum(vec_ld(16, bs[r]), scv[1], vec_msum(vec_ld(0, bs[r]), scv[0], zero));
        const __vector signed int tot = vec_sub(is[r], vec_sl(off, five));
        acc[r] = vec_madd(vec_ctf(tot, 0), vec_madd(dd, vec_ld(0, d[r]), nz), acc[r]);
    }
}

// ---------------------------------------------------------------------------
// Latency-scheduled K-quant kernels for the 970 (FORGE_PPC_KQ1I one-row decode,
// FORGE_PPC_KQS four-row prefill). vmsummbm has a multi-cycle latency and the
// vector issue queues are short, so the statement order below keeps 4-8
// independent chains in flight; compile them without the pre-RA scheduler
// (FORGE_PPC_NOSCHED) or GCC undoes the order. The integer sums and the float
// epilogue (kq4_iapply / q6 tail) equal those of the *_block_x4i kernels, so
// results are bit-identical to them. High quant bits are merged with one
// rotate or shift + vsel per vector.
// ---------------------------------------------------------------------------
typedef __vector signed int kq_vsi;
typedef __vector signed short kq_vss;
typedef __vector signed char kq_vsc;
typedef __vector unsigned char kq_vuc;
typedef __vector float kq_vf;

// One weight row x one activation row. bs8: [nb][8] int16, the activation sums
// of the eight 32-element sub-blocks (Q4_K/Q5_K; activations_q8_K::bs8); bs16: [nb][16], the
// 16-element sums (Q6_K). d4: [nb][4] replicated activation scales.
using KQuantRow1 = void (*)(const uint8_t* x, const int8_t* q, const int16_t* bs16,
                             const int16_t* bs8, const float* d4, int nb, int pf, float* out);

// The sub-block minimums in activations_q8_K::bs8 order (0, 4, 1, 5, ...), so
// each vmsumshm lane holds the same two products as kq4_imin's.
static FORGE_PPC_INLINE kq_vss kq_mn_order(kq_vss mn) {
    const kq_vuc p = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    return vec_perm(mn, mn, p);
}

template <bool A, bool Q5>
static FORGE_PPC_INLINE void kq45_row1(const uint8_t* x, const int8_t* q, const int16_t* bs8,
                                       const float* d4, int nb, int pf, float* out) {
    const int BB = Q5 ? 176 : 144, QS = Q5 ? 48 : 16;
    const int pfs = g_ppc_pfs;
    const kq_vuc m4 = vec_splats((unsigned char)15), s4 = vec_splats((unsigned char)4);
    const kq_vuc m16 = vec_splats((unsigned char)16);
    const kq_vsi z = vec_splats(0);
    kq_vf acc = vec_splats(0.0f);
    for (int i = 0; i < nb; ++i, x += BB, q += 256, bs8 += 8, d4 += 4) {
        if (pf) ppc_pf_head<BB, 256, 3>(x, pf);
        if (pfs) ppc_stream_ahead<BB>(x, pfs);
        const kq4_iscales h = decode_kq4_ihead<A>(x);
        kq_vuc H0 = vec_splats((unsigned char)0), H1 = vec_splats((unsigned char)0);
        if (Q5) {
            H0 = kq_ld<A>(x + 16);
            H1 = kq_ld<A>(x + 32);
        }
        kq_vsi is = z;
#pragma GCC unroll 2
        for (int j = 0; j < 4; j += 2) {
            if (pf) {
                if (j == 0) ppc_pf_part<BB, 1, 3>(x, pf);
                else ppc_pf_part<BB, 2, 3>(x, pf);
            }
            const int8_t* qa = q + 64 * j;
            const kq_vuc b0 = kq_ld<A>(x + QS + 32 * j), c0 = kq_ld<A>(x + QS + 32 * j + 32);
            const kq_vuc b1 = kq_ld<A>(x + QS + 32 * j + 16), c1 = kq_ld<A>(x + QS + 32 * j + 48);
            kq_vuc u0 = vec_and(b0, m4), u1 = vec_sr(b0, s4), u2 = vec_and(c0, m4), u3 = vec_sr(c0, s4);
            kq_vuc v0 = vec_and(b1, m4), v1 = vec_sr(b1, s4), v2 = vec_and(c1, m4), v3 = vec_sr(c1, s4);
            if (Q5) {
                // bit 2j + t of qh -> bit 4
                const kq_vuc r0 = vec_splats((unsigned char)((4 - 2 * j) & 7));
                const kq_vuc r1 = vec_splats((unsigned char)((3 - 2 * j) & 7));
                const kq_vuc r2 = vec_splats((unsigned char)((2 - 2 * j) & 7));
                const kq_vuc r3 = vec_splats((unsigned char)((1 - 2 * j) & 7));
                u0 = vec_sel(u0, vec_rl(H0, r0), m16);
                u1 = vec_sel(u1, vec_rl(H0, r1), m16);
                u2 = vec_sel(u2, vec_rl(H0, r2), m16);
                u3 = vec_sel(u3, vec_rl(H0, r3), m16);
                v0 = vec_sel(v0, vec_rl(H1, r0), m16);
                v1 = vec_sel(v1, vec_rl(H1, r1), m16);
                v2 = vec_sel(v2, vec_rl(H1, r2), m16);
                v3 = vec_sel(v3, vec_rl(H1, r3), m16);
            }
            kq_vsi t0 = ppc_msum_u8s8(u0, ppc_load_aligned(qa), z);
            kq_vsi t1 = ppc_msum_u8s8(u1, ppc_load_aligned(qa + 32), z);
            kq_vsi t2 = ppc_msum_u8s8(u2, ppc_load_aligned(qa + 64), z);
            kq_vsi t3 = ppc_msum_u8s8(u3, ppc_load_aligned(qa + 96), z);
            t0 = ppc_msum_u8s8(v0, ppc_load_aligned(qa + 16), t0);
            t1 = ppc_msum_u8s8(v1, ppc_load_aligned(qa + 48), t1);
            t2 = ppc_msum_u8s8(v2, ppc_load_aligned(qa + 80), t2);
            t3 = ppc_msum_u8s8(v3, ppc_load_aligned(qa + 112), t3);
            is = kq_pk_msum(t0, t1, kq_pair_splat(h.sc, j), is);
            is = kq_pk_msum(t2, t3, kq_pair_splat(h.sc, j + 1), is);
        }
        kq4_iapply(h, is, vec_msum(vec_ld(0, bs8), kq_mn_order(h.mn), z), d4, acc);
    }
    ppc_hsum_store(acc, out);
}
template <bool A>
static FORGE_PPC_NOSCHED void q4_K_row1(const uint8_t* x, const int8_t* q, const int16_t*,
                                        const int16_t* bs8, const float* d4, int nb, int pf,
                                        float* out) {
    kq45_row1<A, false>(x, q, bs8, d4, nb, pf, out);
}
template <bool A>
static FORGE_PPC_NOSCHED void q5_K_row1(const uint8_t* x, const int8_t* q, const int16_t*,
                                        const int16_t* bs8, const float* d4, int nb, int pf,
                                        float* out) {
    kq45_row1<A, true>(x, q, bs8, d4, nb, pf, out);
}

// Group g of half h of a Q6_K block: the four 16-element sub-blocks' unsigned
// 6-bit values from chunks a (ql), b (ql + 32), hb (qh).
static FORGE_PPC_INLINE void q6_unpack(kq_vuc a, kq_vuc b, kq_vuc hb, kq_vuc* u) {
    const kq_vuc m4 = vec_splats((unsigned char)15), s4 = vec_splats((unsigned char)4);
    const kq_vuc s2 = vec_splats((unsigned char)2), m48 = vec_splats((unsigned char)0x30);
    const kq_vuc a0 = vec_and(a, m4), b0 = vec_and(b, m4), a1 = vec_sr(a, s4), b1 = vec_sr(b, s4);
    u[0] = vec_sel(a0, vec_sl(hb, s4), m48);
    u[1] = vec_sel(b0, vec_sl(hb, s2), m48);
    u[2] = vec_sel(a1, hb, m48);
    u[3] = vec_sel(b1, vec_sr(hb, s2), m48);
}
// Scale patterns for the packed partials: halfwords (g, 2 + g), (4 + g, 6 + g).
static FORGE_PPC_INLINE kq_vss q6_scale_pat(kq_vss sc, int p) {
    static const kq_vuc P[4] = {{0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5},
                                {8, 9, 8, 9, 8, 9, 8, 9, 12, 13, 12, 13, 12, 13, 12, 13},
                                {2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7},
                                {10, 11, 10, 11, 10, 11, 10, 11, 14, 15, 14, 15, 14, 15, 14, 15}};
    return vec_perm(sc, sc, P[p]);
}
static FORGE_PPC_INLINE kq_vf q6_d(const uint8_t* x) {
    const __vector unsigned short hd = ppc_lde_half_lane0(x + 208);
    return ppc_vspltw<0>(ppc_half_bits_to_f32(
        (__vector unsigned int)vec_mergeh(vec_splats((unsigned short)0), hd)));
}

static FORGE_PPC_NOSCHED void q6_K_row1(const uint8_t* x, const int8_t* q, const int16_t* bs,
                                        const int16_t*, const float* d4, int nb, int pf, float* out) {
    const int pfs = g_ppc_pfs;
    const kq_vsi z = vec_splats(0);
    const kq_vf nz = vec_splats(-0.0f);
    const __vector unsigned int five = vec_splats(5u);
    kq_vf acc = vec_splats(0.0f);
    for (int i = 0; i < nb; ++i, x += 210, q += 256, bs += 16, d4 += 4) {
        if (pf) ppc_pf_head<210, 256, 3>(x, pf);
        if (pfs) ppc_stream_ahead<210>(x, pfs);
        // 14 aligned quadwords realigned with one permute (see q6_K_block_vepi)
        const kq_vuc pm = vec_lvsl(0, x);
        const kq_vsc sc8 = (kq_vsc)vec_perm(vec_ld(192, x), vec_ld(207, x), pm);
        const kq_vss sc0 = vec_unpackh(sc8), sc1 = vec_unpackl(sc8);
        kq_vsi is = z;
        kq_vuc L0 = vec_ld(0, x);
        kq_vuc Q0 = vec_ld(128, x);
#pragma GCC unroll 2
        for (int half = 0; half < 2; ++half) {
            if (pf) {
                if (half == 0) ppc_pf_part<210, 1, 3>(x, pf);
                else ppc_pf_part<210, 2, 3>(x, pf);
            }
            const kq_vss sc = half ? sc1 : sc0;
            const int8_t* qa = q + 128 * half;
            const uint8_t* w = x + 64 * half;
            const uint8_t* wh = x + 128 + 32 * half;
            const kq_vuc L1 = vec_ld(16, w), L2 = vec_ld(32, w), L3 = vec_ld(48, w);
            const kq_vuc L4 = vec_ld(63, w);
            const kq_vuc Q1 = vec_ld(16, wh), Q2 = vec_ld(31, wh);
            kq_vuc u[4], v[4];
            q6_unpack(vec_perm(L0, L1, pm), vec_perm(L2, L3, pm), vec_perm(Q0, Q1, pm), u);
            kq_vsi t0 = ppc_msum_u8s8(u[0], ppc_load_aligned(qa), z);
            kq_vsi t1 = ppc_msum_u8s8(u[1], ppc_load_aligned(qa + 32), z);
            kq_vsi t2 = ppc_msum_u8s8(u[2], ppc_load_aligned(qa + 64), z);
            kq_vsi t3 = ppc_msum_u8s8(u[3], ppc_load_aligned(qa + 96), z);
            q6_unpack(vec_perm(L1, L2, pm), vec_perm(L3, L4, pm), vec_perm(Q1, Q2, pm), v);
            kq_vsi t4 = ppc_msum_u8s8(v[0], ppc_load_aligned(qa + 16), z);
            kq_vsi t5 = ppc_msum_u8s8(v[1], ppc_load_aligned(qa + 48), z);
            kq_vsi t6 = ppc_msum_u8s8(v[2], ppc_load_aligned(qa + 80), z);
            kq_vsi t7 = ppc_msum_u8s8(v[3], ppc_load_aligned(qa + 112), z);
            is = kq_pk_msum(t0, t1, q6_scale_pat(sc, 0), is);
            is = kq_pk_msum(t2, t3, q6_scale_pat(sc, 1), is);
            is = kq_pk_msum(t4, t5, q6_scale_pat(sc, 2), is);
            is = kq_pk_msum(t6, t7, q6_scale_pat(sc, 3), is);
            L0 = vec_ld(64, x);
            Q0 = vec_ld(160, x);
        }
        const kq_vsi off = vec_msum(vec_ld(16, bs), sc1, vec_msum(vec_ld(0, bs), sc0, z));
        const kq_vsi tot = vec_sub(is, vec_sl(off, five));
        acc = vec_madd(vec_ctf(tot, 0), vec_madd(q6_d(x), vec_ld(0, d4), nz), acc);
    }
    ppc_hsum_store(acc, out);
}

// Four activation rows, chains interleaved across the rows.
template <bool A, bool Q5>
static FORGE_PPC_INLINE void kq45_block_x4s(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    const int QS = Q5 ? 48 : 16;
    const kq4_iscales h = decode_kq4_ihead<A>(x);
    const kq_vuc m4 = vec_splats((unsigned char)15), s4 = vec_splats((unsigned char)4);
    const kq_vuc m16 = vec_splats((unsigned char)16);
    const kq_vsi z = vec_splats(0);
    kq_vuc H0 = vec_splats((unsigned char)0), H1 = vec_splats((unsigned char)0);
    if (Q5) {
        H0 = kq_ld<A>(x + 16);
        H1 = kq_ld<A>(x + 32);
    }
    const int8_t *q0 = q[0], *q1 = q[1], *q2 = q[2], *q3 = q[3];
    kq_vsi i0 = z, i1 = z, i2 = z, i3 = z;
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const kq_vuc b0 = kq_ld<A>(x + QS + 32 * j), b1 = kq_ld<A>(x + QS + 32 * j + 16);
        kq_vuc l0 = vec_and(b0, m4), h0 = vec_sr(b0, s4), l1 = vec_and(b1, m4), h1 = vec_sr(b1, s4);
        if (Q5) {
            const kq_vuc r0 = vec_splats((unsigned char)((4 - 2 * j) & 7));
            const kq_vuc r1 = vec_splats((unsigned char)((3 - 2 * j) & 7));
            l0 = vec_sel(l0, vec_rl(H0, r0), m16);
            h0 = vec_sel(h0, vec_rl(H0, r1), m16);
            l1 = vec_sel(l1, vec_rl(H1, r0), m16);
            h1 = vec_sel(h1, vec_rl(H1, r1), m16);
        }
        const kq_vss c = kq_pair_splat(h.sc, j);
        const int o = 64 * j;
        kq_vsi a0 = ppc_msum_u8s8(l0, ppc_load_aligned(q0 + o), z);
        kq_vsi a1 = ppc_msum_u8s8(l0, ppc_load_aligned(q1 + o), z);
        kq_vsi a2 = ppc_msum_u8s8(l0, ppc_load_aligned(q2 + o), z);
        kq_vsi a3 = ppc_msum_u8s8(l0, ppc_load_aligned(q3 + o), z);
        kq_vsi b_0 = ppc_msum_u8s8(h0, ppc_load_aligned(q0 + o + 32), z);
        kq_vsi b_1 = ppc_msum_u8s8(h0, ppc_load_aligned(q1 + o + 32), z);
        kq_vsi b_2 = ppc_msum_u8s8(h0, ppc_load_aligned(q2 + o + 32), z);
        kq_vsi b_3 = ppc_msum_u8s8(h0, ppc_load_aligned(q3 + o + 32), z);
        a0 = ppc_msum_u8s8(l1, ppc_load_aligned(q0 + o + 16), a0);
        a1 = ppc_msum_u8s8(l1, ppc_load_aligned(q1 + o + 16), a1);
        a2 = ppc_msum_u8s8(l1, ppc_load_aligned(q2 + o + 16), a2);
        a3 = ppc_msum_u8s8(l1, ppc_load_aligned(q3 + o + 16), a3);
        b_0 = ppc_msum_u8s8(h1, ppc_load_aligned(q0 + o + 48), b_0);
        b_1 = ppc_msum_u8s8(h1, ppc_load_aligned(q1 + o + 48), b_1);
        b_2 = ppc_msum_u8s8(h1, ppc_load_aligned(q2 + o + 48), b_2);
        b_3 = ppc_msum_u8s8(h1, ppc_load_aligned(q3 + o + 48), b_3);
        i0 = kq_pk_msum(a0, b_0, c, i0);
        i1 = kq_pk_msum(a1, b_1, c, i1);
        i2 = kq_pk_msum(a2, b_2, c, i2);
        i3 = kq_pk_msum(a3, b_3, c, i3);
    }
    const kq_vss mn = kq_mn_order(h.mn);
    // bs[r] here: the eight 32-element sums (activations_q8_K::bs8)
    const kq_vsi n0 = vec_msum(vec_ld(0, bs[0]), mn, z), n1 = vec_msum(vec_ld(0, bs[1]), mn, z);
    const kq_vsi n2 = vec_msum(vec_ld(0, bs[2]), mn, z), n3 = vec_msum(vec_ld(0, bs[3]), mn, z);
    const kq_vf nz = vec_splats(-0.0f);
    const kq_vf d0 = vec_ld(0, d[0]), d1 = vec_ld(0, d[1]), d2 = vec_ld(0, d[2]), d3 = vec_ld(0, d[3]);
    const kq_vf f0 = vec_ctf(i0, 0), f1 = vec_ctf(i1, 0), f2 = vec_ctf(i2, 0), f3 = vec_ctf(i3, 0);
    const kq_vf e0 = vec_madd(h.d, d0, nz), e1 = vec_madd(h.d, d1, nz);
    const kq_vf e2 = vec_madd(h.d, d2, nz), e3 = vec_madd(h.d, d3, nz);
    const kq_vf g0 = vec_ctf(n0, 0), g1 = vec_ctf(n1, 0), g2 = vec_ctf(n2, 0), g3 = vec_ctf(n3, 0);
    const kq_vf k0 = vec_madd(h.dmin, d0, nz), k1 = vec_madd(h.dmin, d1, nz);
    const kq_vf k2 = vec_madd(h.dmin, d2, nz), k3 = vec_madd(h.dmin, d3, nz);
    const kq_vf p0 = vec_madd(f0, e0, acc[0]), p1 = vec_madd(f1, e1, acc[1]);
    const kq_vf p2 = vec_madd(f2, e2, acc[2]), p3 = vec_madd(f3, e3, acc[3]);
    acc[0] = vec_nmsub(g0, k0, p0);
    acc[1] = vec_nmsub(g1, k1, p1);
    acc[2] = vec_nmsub(g2, k2, p2);
    acc[3] = vec_nmsub(g3, k3, p3);
}
template <bool A>
static FORGE_PPC_INLINE void q4_K_block_x4s(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    kq45_block_x4s<A, false>(x, q, bs, d, acc);
}
template <bool A>
static FORGE_PPC_INLINE void q5_K_block_x4s(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    kq45_block_x4s<A, true>(x, q, bs, d, acc);
}

static FORGE_PPC_INLINE void q6_K_block_x4s(const uint8_t* x, const int8_t* const* q,
                                            const int16_t* const* bs, const float* const* d,
                                            __vector float* acc) {
    const kq_vsi z = vec_splats(0);
    const kq_vf nz = vec_splats(-0.0f);
    const kq_vuc pm = vec_lvsl(0, x);
    const kq_vsc sc8 = (kq_vsc)vec_perm(vec_ld(192, x), vec_ld(207, x), pm);
    const kq_vss scv[2] = {vec_unpackh(sc8), vec_unpackl(sc8)};
    const int8_t *q0 = q[0], *q1 = q[1], *q2 = q[2], *q3 = q[3];
    kq_vsi i0 = z, i1 = z, i2 = z, i3 = z;
#pragma GCC unroll 4
    for (int hg = 0; hg < 4; ++hg) {
        const int half = hg >> 1, g = hg & 1;
        const uint8_t* w = x + 64 * half + 16 * g;
        const uint8_t* wh = x + 128 + 32 * half + 16 * g;
        kq_vuc u[4];
        q6_unpack(vec_perm(vec_ld(0, w), vec_ld(15, w), pm), vec_perm(vec_ld(32, w), vec_ld(47, w), pm),
                  vec_perm(vec_ld(0, wh), vec_ld(15, wh), pm), u);
        const int o = 128 * half + 16 * g;
#pragma GCC unroll 2
        for (int p = 0; p < 2; ++p) {
            const int oo = o + 64 * p;
            const kq_vuc ua = u[2 * p], ub = u[2 * p + 1];
            const kq_vsi a0 = ppc_msum_u8s8(ua, ppc_load_aligned(q0 + oo), z);
            const kq_vsi a1 = ppc_msum_u8s8(ua, ppc_load_aligned(q1 + oo), z);
            const kq_vsi a2 = ppc_msum_u8s8(ua, ppc_load_aligned(q2 + oo), z);
            const kq_vsi a3 = ppc_msum_u8s8(ua, ppc_load_aligned(q3 + oo), z);
            const kq_vsi b0 = ppc_msum_u8s8(ub, ppc_load_aligned(q0 + oo + 32), z);
            const kq_vsi b1 = ppc_msum_u8s8(ub, ppc_load_aligned(q1 + oo + 32), z);
            const kq_vsi b2 = ppc_msum_u8s8(ub, ppc_load_aligned(q2 + oo + 32), z);
            const kq_vsi b3 = ppc_msum_u8s8(ub, ppc_load_aligned(q3 + oo + 32), z);
            const kq_vss c = q6_scale_pat(scv[half], 2 * g + p);
            i0 = kq_pk_msum(a0, b0, c, i0);
            i1 = kq_pk_msum(a1, b1, c, i1);
            i2 = kq_pk_msum(a2, b2, c, i2);
            i3 = kq_pk_msum(a3, b3, c, i3);
        }
    }
    const kq_vf dd = q6_d(x);
    const __vector unsigned int five = vec_splats(5u);
    const kq_vsi o0 = vec_msum(vec_ld(16, bs[0]), scv[1], vec_msum(vec_ld(0, bs[0]), scv[0], z));
    const kq_vsi o1 = vec_msum(vec_ld(16, bs[1]), scv[1], vec_msum(vec_ld(0, bs[1]), scv[0], z));
    const kq_vsi o2 = vec_msum(vec_ld(16, bs[2]), scv[1], vec_msum(vec_ld(0, bs[2]), scv[0], z));
    const kq_vsi o3 = vec_msum(vec_ld(16, bs[3]), scv[1], vec_msum(vec_ld(0, bs[3]), scv[0], z));
    const kq_vf e0 = vec_madd(dd, vec_ld(0, d[0]), nz), e1 = vec_madd(dd, vec_ld(0, d[1]), nz);
    const kq_vf e2 = vec_madd(dd, vec_ld(0, d[2]), nz), e3 = vec_madd(dd, vec_ld(0, d[3]), nz);
    const kq_vf f0 = vec_ctf(vec_sub(i0, vec_sl(o0, five)), 0), f1 = vec_ctf(vec_sub(i1, vec_sl(o1, five)), 0);
    const kq_vf f2 = vec_ctf(vec_sub(i2, vec_sl(o2, five)), 0), f3 = vec_ctf(vec_sub(i3, vec_sl(o3, five)), 0);
    acc[0] = vec_madd(f0, e0, acc[0]);
    acc[1] = vec_madd(f1, e1, acc[1]);
    acc[2] = vec_madd(f2, e2, acc[2]);
    acc[3] = vec_madd(f3, e3, acc[3]);
}

using KQuantBlockVec = __vector float (*)(const uint8_t*, const int8_t*, const int16_t*);

// The M > 1 (prefill) part of gemm_kquant_vepi. D4: BlockX4 takes the
// replicated activation scales (activations_q8_K::scale4) instead of d; B8: the
// 32-element activation sums (bs8) instead of the 16-element ones.
// Row1, if given, takes the one or two rows left over after the groups of four
// (three are padded to four); it and BlockX4 must agree bit for bit.
// BB: bytes per weight block, known at compile time for the prefetch pattern.
template <KQuantBlockVec BlockVec, KQuantBlockX4 BlockX4, bool D4, bool B8 = false,
          KQuantRow1 Row1 = nullptr>
static void kq_tiled(const activations_q8_K& q8, const uint8_t* w, float* out, int M, int N,
                     int block_bytes) {
    const int nb = q8.nb;
    const size_t row_bytes = (size_t)nb * block_bytes;
    if (BlockX4 != nullptr && g_ppc_prefill_x4 && g_ppc_kq_order == 1) {
        // L1-blocked order (FORGE_PPC_KQORD=1). Per (N tile, M tile), walk K in
        // chunks of KB blocks; within a chunk, for each group of 4 activation
        // rows sweep every weight row of the tile. A chunk's weights (NT rows x
        // KB blocks, 18 KB at 32 x 4 x 144 B) and one row group's activations
        // (4 x KB x 288 B) both stay in the 32 KB L1, so weights are reused
        // from L1 across the M tile instead of the activations being
        // re-streamed from L2 for every weight row (old order: ~8x the L2
        // traffic per MAC). Each output keeps its float accumulator in a tile
        // buffer between chunks and still adds the blocks in ascending i, so
        // results are bit-identical to the old order.
        const int MT = g_ppc_mt >= 4 && g_ppc_mt <= 64 ? g_ppc_mt : 32, NT = g_ppc_nt, KB = g_ppc_kb;
        cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) FORGE_PPC_NOSCHED {
            __vector float accbuf[64 * 64];
            for (int nt = n0; nt < n1; nt += NT) {
                const int nt1 = nt + NT < n1 ? nt + NT : n1;
                const int nw = nt1 - nt;
                for (int mt = 0; mt < M; mt += MT) {
                    const int mt1 = mt + MT < M ? mt + MT : M;
                    for (int k = 0; k < (mt1 - mt) * nw; ++k) accbuf[k] = vec_splats(0.0f);
                    for (int i0 = 0; i0 < nb; i0 += KB) {
                        const int i1 = i0 + KB < nb ? i0 + KB : nb;
                        int m = mt;
                        for (; m + 4 <= mt1; m += 4) {
                            for (int n = nt; n < nt1; ++n) {
                                const uint8_t* row = w + (size_t)n * row_bytes;
                                __vector float* ab = accbuf + (size_t)(m - mt) * nw + (n - nt);
                                __vector float acc[4] = {ab[0], ab[nw], ab[2 * nw], ab[3 * nw]};
                                for (int i = i0; i < i1; ++i) {
                                    const int8_t* qq[4] = {q8.q(m, i), q8.q(m + 1, i),
                                                           q8.q(m + 2, i), q8.q(m + 3, i)};
                                    const auto bsum = [&](int r) { return B8 ? q8.bs8(r, i) : q8.bs(r, i); };
                                    const int16_t* bb[4] = {bsum(m), bsum(m + 1), bsum(m + 2), bsum(m + 3)};
                                    const float* dd[4] = {D4 ? q8.scale4(m, i) : q8.d.data() + (size_t)m * nb + i,
                                                          D4 ? q8.scale4(m + 1, i) : q8.d.data() + (size_t)(m + 1) * nb + i,
                                                          D4 ? q8.scale4(m + 2, i) : q8.d.data() + (size_t)(m + 2) * nb + i,
                                                          D4 ? q8.scale4(m + 3, i) : q8.d.data() + (size_t)(m + 3) * nb + i};
                                    BlockX4(row + (size_t)i * block_bytes, qq, bb, dd, acc);
                                }
                                ab[0] = acc[0];
                                ab[nw] = acc[1];
                                ab[2 * nw] = acc[2];
                                ab[3 * nw] = acc[3];
                            }
                        }
                        for (; m < mt1; ++m) {
                            const float* dm = q8.d.data() + (size_t)m * nb;
                            for (int n = nt; n < nt1; ++n) {
                                const uint8_t* row = w + (size_t)n * row_bytes;
                                __vector float* ab = accbuf + (size_t)(m - mt) * nw + (n - nt);
                                __vector float acc = *ab;
                                for (int i = i0; i < i1; ++i)
                                    acc = vec_madd(BlockVec(row + (size_t)i * block_bytes,
                                                            q8.q(m, i), q8.bs(m, i)),
                                                   ppc_splat_f32_at(dm + i), acc);
                                *ab = acc;
                            }
                        }
                    }
                    for (int m = mt; m < mt1; ++m)
                        for (int n = nt; n < nt1; ++n)
                            out[(size_t)m * N + n] =
                                ppc_hsum_f32(accbuf[(size_t)(m - mt) * nw + (n - nt)]);
                }
            }
        });
        return;
    }
    // Activations per row: K int8 quants, 16-bit sums and scales. Wide rows leave
    // no room for 32 weight rows beside the least 32 activation rows on a G4.
    const int NT = FORGE_PPC_G4 && 32 * (row_bytes + (size_t)nb * 320) > ((size_t)g_ppc_l2kb << 10) ? 16 : 32;
    const int MT = ppc_auto_mt((size_t)nb * 320, NT * row_bytes);
    const int pf = ppc_pf_bytes();
    cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) FORGE_PPC_NOSCHED {
        for (int nt = n0; nt < n1; nt += NT) {
            const int nt1 = nt + NT < n1 ? nt + NT : n1;
            for (int mt = 0; mt < M; mt += MT) {
                const int mt1 = mt + MT < M ? mt + MT : M;
                for (int n = nt; n < nt1; ++n) {
                    const uint8_t* row = w + (size_t)n * row_bytes;
                    int m = mt;
                    if (BlockX4 != nullptr && g_ppc_prefill_x4)
                        for (; m + 4 <= mt1 || (Row1 != nullptr && m + 3 == mt1); m += 4) {
                            const int m3 = m + 3 < mt1 ? m + 3 : m + 2;  // pad 3 rows to 4
                            // The tile's first pass over a weight row reads it from RAM.
                            const int ahead = m == mt ? pf : 0;
                            __vector float acc[4];
                            for (int r = 0; r < 4; ++r) acc[r] = vec_splats(0.0f);
                            for (int i = 0; i < nb; ++i) {
                                if (ahead) {
                                    const uint8_t* xp = row + (size_t)i * block_bytes;
                                    if (block_bytes == 144) ppc_pf_head<144, 256>(xp, ahead);
                                    else if (block_bytes == 176) ppc_pf_head<176, 256>(xp, ahead);
                                    else ppc_pf_head<210, 256>(xp, ahead);
                                }
                                const int8_t* qq[4] = {q8.q(m, i), q8.q(m + 1, i), q8.q(m + 2, i),
                                                       q8.q(m3, i)};
                                const auto bsum = [&](int r) { return B8 ? q8.bs8(r, i) : q8.bs(r, i); };
                                const int16_t* bb[4] = {bsum(m), bsum(m + 1), bsum(m + 2), bsum(m3)};
                                const float* dd[4] = {D4 ? q8.scale4(m, i) : q8.d.data() + (size_t)m * nb + i,
                                                      D4 ? q8.scale4(m + 1, i) : q8.d.data() + (size_t)(m + 1) * nb + i,
                                                      D4 ? q8.scale4(m + 2, i) : q8.d.data() + (size_t)(m + 2) * nb + i,
                                                      D4 ? q8.scale4(m3, i) : q8.d.data() + (size_t)m3 * nb + i};
                                BlockX4(row + (size_t)i * block_bytes, qq, bb, dd, acc);
                            }
                            for (int r = 0; r < 4 && m + r < mt1; ++r)
                                ppc_hsum_store(acc[r], out + (size_t)(m + r) * N + n);
                        }
                    if (Row1 != nullptr)
                        for (; m < mt1; ++m)
                            Row1(row, q8.q(m, 0), q8.bs(m, 0), q8.bs8(m, 0), q8.scale4(m, 0), nb,
                                 m == mt ? pf : 0, out + (size_t)m * N + n);
                    for (; m < mt1; ++m) {
                        const float* dm = q8.d.data() + (size_t)m * nb;
                        __vector float acc = vec_splats(0.0f);
                        for (int i = 0; i < nb; ++i)
                            acc = vec_madd(BlockVec(row + (size_t)i * block_bytes, q8.q(m, i),
                                                    q8.bs(m, i)),
                                           ppc_splat_f32_at(dm + i), acc);
                        out[(size_t)m * N + n] = ppc_hsum_f32(acc);
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// K-quant prefill on unpacked weight tiles (FORGE_PPC_KQU). The *_block_x4s
// kernels unpack the nibbles and decode the scales again for every four prompt
// rows. Here a tile of weights is unpacked once into a small buffer (bytes ready
// for vmsummbm, scales as int16 patterns, d / dmin as float vectors) and every
// group of four rows runs against it from the L1. The buffer is reused per
// tile, so it is a few KB, not a second copy of the model. Lanes, integer sums
// and float operations are those of the x4s kernels: bit-identical.
//
// Activation panel, per block: 16 chunks of 16 quants x 4 rows (1024 bytes), then
// 4 scales (d4), then 4 x 2 vectors of sums (bs8 in the first of each pair for
// Q4_K / Q5_K, both halves of bs16 for Q6_K).
// ---------------------------------------------------------------------------
enum { KQU_PANEL = 1024 + 64 + 128 };

// The two-row kernels below are written one instruction at a time: 31 of the 32
// vector registers are live, and GCC's scheduler otherwise hoists the loads and
// spills most of them. Volatile asm keeps this order; GCC still picks the registers.
#define KQ2_LD(v, p, o) __asm__ volatile("lvx %0,%1,%2" : "=v"(v) : "b"(p), "r"(o))
#define KQ2_LD0(v, p) __asm__ volatile("lvx %0,0,%1" : "=v"(v) : "r"(p))
#define KQ2_MS(d, x, u, c) __asm__ volatile("vmsummbm %0,%1,%2,%3" : "=v"(d) : "v"(x), "v"(u), "v"(c))
#define KQ2_PK(d, a, b) __asm__ volatile("vpkuwum %0,%1,%2" : "=v"(d) : "v"(a), "v"(b))
#define KQ2_MH(i, a, c) __asm__ volatile("vmsumshm %0,%1,%2,%0" : "+v"(i) : "v"(a), "v"(c))
// Four activation vectors at p against weight vectors U and V; A0-A3 and C0-C3
// become x * weight + the matching P or R.
#define KQ2_QUAD(p, U, V, A0, A1, A2, A3, C0, C1, C2, C3, P0, P1, P2, P3, R0, R1, R2, R3) \
    KQ2_MS(A0, x, U, P0); KQ2_MS(C0, x, V, R0); KQ2_LD(x, p, o32);                       \
    KQ2_MS(A1, y, U, P1); KQ2_MS(C1, y, V, R1); KQ2_LD(y, p, o48);                       \
    KQ2_MS(A2, x, U, P2); KQ2_MS(C2, x, V, R2)
#define KQ2_LAST(U, V, A3, C3, P3, R3) \
    KQ2_MS(A3, y, U, P3); __asm__ volatile("dcbt 0,%0" : : "r"(pf)); pf += pfs; KQ2_MS(C3, y, V, R3)
#define KQ2_FOLD(c, d)                                                             \
    KQ2_PK(a0, a0, b0); KQ2_PK(c0, c0, d0); KQ2_PK(a1, a1, b1); KQ2_PK(c1, c1, d1); \
    KQ2_MH(i0, a0, c); KQ2_PK(a2, a2, b2); KQ2_MH(k0, c0, d); KQ2_PK(c2, c2, d2);   \
    KQ2_MH(i1, a1, c); KQ2_PK(a3, a3, b3); KQ2_MH(k1, c1, d); KQ2_PK(c3, c3, d3);   \
    KQ2_MH(i2, a2, c); KQ2_MH(k2, c2, d); KQ2_MH(i3, a3, c); KQ2_MH(k3, c3, d)

template <bool Q5>
struct kqu45 {
    static constexpr int BB = Q5 ? 176 : 144;
    static constexpr bool B8 = true;
    struct alignas(16) block {
        unsigned char u[256];  // per 64 elements: l0, l1, h0, h1
        short sc[4][8];
        short mn[8];
        float d[4], dmin[4];
    };
    static FORGE_PPC_INLINE void unpack(const uint8_t* x, block* b) {
        unsigned char* const o = b->u;
        const kq4_iscales h = decode_kq4_ihead<false>(x);
        const kq_vuc m4 = vec_splats((unsigned char)15), s4 = vec_splats((unsigned char)4);
        const kq_vuc m16 = vec_splats((unsigned char)16);
        kq_vuc H0 = m16, H1 = m16;
        if (Q5) {
            H0 = kq_ld<false>(x + 16);
            H1 = kq_ld<false>(x + 32);
        }
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const kq_vuc b0 = kq_ld<false>(x + BB - 128 + 32 * j), b1 = kq_ld<false>(x + BB - 112 + 32 * j);
            kq_vuc l0 = vec_and(b0, m4), h0 = vec_sr(b0, s4), l1 = vec_and(b1, m4), h1 = vec_sr(b1, s4);
            if (Q5) {
                const kq_vuc r0 = vec_splats((unsigned char)((4 - 2 * j) & 7));
                const kq_vuc r1 = vec_splats((unsigned char)((3 - 2 * j) & 7));
                l0 = vec_sel(l0, vec_rl(H0, r0), m16);
                h0 = vec_sel(h0, vec_rl(H0, r1), m16);
                l1 = vec_sel(l1, vec_rl(H1, r0), m16);
                h1 = vec_sel(h1, vec_rl(H1, r1), m16);
            }
            vec_st(l0, 64 * j, o);
            vec_st(l1, 64 * j + 16, o);
            vec_st(h0, 64 * j + 32, o);
            vec_st(h1, 64 * j + 48, o);
            vec_st(kq_pair_splat(h.sc, j), 16 * j, lowbit::lb_ptr(b->sc[0]));
        }
        vec_st(kq_mn_order(h.mn), 0, lowbit::lb_ptr(b->mn));
        vec_st(h.d, 0, lowbit::lb_ptr(b->d));
        vec_st(h.dmin, 0, lowbit::lb_ptr(b->dmin));
    }
    // Two weight rows (b, b + step) x four activation rows: each activation
    // vector is loaded once for both, which matters because the G4 has one
    // load unit. Same operations per row as run(), so bit-identical.
    static __attribute__((noinline)) void run2(const block* b, int step, const uint8_t* p, int nb, kq_vf* acc,
                                               const uint8_t* pf, long pfs) {
        const kq_vsi z = vec_splats(0);
        long o16 = 16, o32 = 32, o48 = 48;  // kept in registers
        __asm__("" : "+r"(o16), "+r"(o32), "+r"(o48));
        do {
            const signed char* q = reinterpret_cast<const signed char*>(p);
            const unsigned char *u = b->u, *v = b[step].u;
            const short *sc = b->sc[0], *sd = b[step].sc[0];
            kq_vsi i0 = z, i1 = z, i2 = z, i3 = z, k0 = z, k1 = z, k2 = z, k3 = z;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                kq_vuc U, V;
                kq_vsc x, y;
                kq_vsi a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
                kq_vss c, d;
                KQ2_LD0(U, u); KQ2_LD0(x, q); KQ2_LD0(V, v); KQ2_LD(y, q, o16);
                KQ2_QUAD(q, U, V, a0, a1, a2, a3, c0, c1, c2, c3, z, z, z, z, z, z, z, z);
                q += 64;
                KQ2_LD0(x, q);
                KQ2_LAST(U, V, a3, c3, z, z);
                KQ2_LD(U, u, o16); KQ2_LD(V, v, o16); KQ2_LD(y, q, o16);
                KQ2_QUAD(q, U, V, a0, a1, a2, a3, c0, c1, c2, c3, a0, a1, a2, a3, c0, c1, c2, c3);
                q += 64;
                KQ2_LD0(x, q);
                KQ2_LAST(U, V, a3, c3, a3, c3);
                KQ2_LD(U, u, o32); KQ2_LD(V, v, o32); KQ2_LD(y, q, o16);
                KQ2_QUAD(q, U, V, b0, b1, b2, b3, d0, d1, d2, d3, z, z, z, z, z, z, z, z);
                q += 64;
                KQ2_LD0(x, q);
                KQ2_LAST(U, V, b3, d3, z, z);
                KQ2_LD(U, u, o48); KQ2_LD(V, v, o48); KQ2_LD(y, q, o16);
                KQ2_QUAD(q, U, V, b0, b1, b2, b3, d0, d1, d2, d3, b0, b1, b2, b3, d0, d1, d2, d3);
                q += 64;
                KQ2_LAST(U, V, b3, d3, b3, d3);
                u += 64;
                KQ2_LD0(c, sc);
                v += 64;
                KQ2_LD0(d, sd);
                sc += 8;
                sd += 8;
                KQ2_FOLD(c, d);
            }
            const float* e = reinterpret_cast<const float*>(q);
            const short* s = reinterpret_cast<const short*>(q + 64);
            const kq_vss s0 = vec_ld(0, s), s1 = vec_ld(32, s), s2 = vec_ld(64, s), s3 = vec_ld(96, s);
            const kq_vf d0 = vec_ld(0, e), d1 = vec_ld(16, e), d2 = vec_ld(32, e), d3 = vec_ld(48, e);
            kqu_finish(i0, i1, i2, i3, sc, s0, s1, s2, s3, d0, d1, d2, d3, acc);
            kqu_finish(k0, k1, k2, k3, sd, s0, s1, s2, s3, d0, d1, d2, d3, acc + 4);
            ++b;
            p += KQU_PANEL;
        } while (--nb > 0);
    }
    static FORGE_PPC_INLINE void kqu_finish(kq_vsi i0, kq_vsi i1, kq_vsi i2, kq_vsi i3, const short* sc, kq_vss s0,
                                            kq_vss s1, kq_vss s2, kq_vss s3, kq_vf d0, kq_vf d1, kq_vf d2, kq_vf d3,
                                            kq_vf* acc) {
        const kq_vsi z = vec_splats(0);
        const kq_vf nz = vec_splats(-0.0f);
        const kq_vss mn = vec_ld(0, sc);
        const kq_vf d = vec_ld(16, reinterpret_cast<const float*>(sc));
        const kq_vf dm = vec_ld(32, reinterpret_cast<const float*>(sc));
        kq_vf A0 = vec_madd(vec_ctf(i0, 0), vec_madd(d, d0, nz), acc[0]);
        kq_vf A1 = vec_madd(vec_ctf(i1, 0), vec_madd(d, d1, nz), acc[1]);
        kq_vf A2 = vec_madd(vec_ctf(i2, 0), vec_madd(d, d2, nz), acc[2]);
        kq_vf A3 = vec_madd(vec_ctf(i3, 0), vec_madd(d, d3, nz), acc[3]);
        acc[0] = vec_nmsub(vec_ctf(vec_msum(s0, mn, z), 0), vec_madd(dm, d0, nz), A0);
        acc[1] = vec_nmsub(vec_ctf(vec_msum(s1, mn, z), 0), vec_madd(dm, d1, nz), A1);
        acc[2] = vec_nmsub(vec_ctf(vec_msum(s2, mn, z), 0), vec_madd(dm, d2, nz), A2);
        acc[3] = vec_nmsub(vec_ctf(vec_msum(s3, mn, z), 0), vec_madd(dm, d3, nz), A3);
    }
    // One weight row x four activation rows over nb blocks.
    static __attribute__((noinline)) void run(const block* b, const uint8_t* p, int nb, kq_vf* acc) {
        const kq_vsi z = vec_splats(0);
        const kq_vf nz = vec_splats(-0.0f);
        kq_vf A0 = acc[0], A1 = acc[1], A2 = acc[2], A3 = acc[3];
        do {
            const signed char* q = reinterpret_cast<const signed char*>(p);
            const unsigned char* u = b->u;
            const short* sc = b->sc[0];
            kq_vsi i0 = z, i1 = z, i2 = z, i3 = z;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j, q += 256, u += 64, sc += 8) {
                const kq_vuc l0 = vec_ld(0, u), l1 = vec_ld(16, u), h0 = vec_ld(32, u), h1 = vec_ld(48, u);
                const kq_vss c = vec_ld(0, sc);
                kq_vsi a0 = ppc_msum_u8s8(l0, vec_ld(0, q), z), a1 = ppc_msum_u8s8(l0, vec_ld(16, q), z);
                kq_vsi a2 = ppc_msum_u8s8(l0, vec_ld(32, q), z), a3 = ppc_msum_u8s8(l0, vec_ld(48, q), z);
                a0 = ppc_msum_u8s8(l1, vec_ld(64, q), a0);
                a1 = ppc_msum_u8s8(l1, vec_ld(80, q), a1);
                a2 = ppc_msum_u8s8(l1, vec_ld(96, q), a2);
                a3 = ppc_msum_u8s8(l1, vec_ld(112, q), a3);
                kq_vsi b0 = ppc_msum_u8s8(h0, vec_ld(128, q), z), b1 = ppc_msum_u8s8(h0, vec_ld(144, q), z);
                kq_vsi b2 = ppc_msum_u8s8(h0, vec_ld(160, q), z), b3 = ppc_msum_u8s8(h0, vec_ld(176, q), z);
                b0 = ppc_msum_u8s8(h1, vec_ld(192, q), b0);
                b1 = ppc_msum_u8s8(h1, vec_ld(208, q), b1);
                b2 = ppc_msum_u8s8(h1, vec_ld(224, q), b2);
                b3 = ppc_msum_u8s8(h1, vec_ld(240, q), b3);
                i0 = kq_pk_msum(a0, b0, c, i0);
                i1 = kq_pk_msum(a1, b1, c, i1);
                i2 = kq_pk_msum(a2, b2, c, i2);
                i3 = kq_pk_msum(a3, b3, c, i3);
            }
            const float* e = reinterpret_cast<const float*>(q);
            const short* s = reinterpret_cast<const short*>(q + 64);
            const kq_vss mn = vec_ld(0, sc);
            const kq_vf d = vec_ld(16, reinterpret_cast<const float*>(sc));
            const kq_vf dm = vec_ld(32, reinterpret_cast<const float*>(sc));
            const kq_vf d0 = vec_ld(0, e), d1 = vec_ld(16, e), d2 = vec_ld(32, e), d3 = vec_ld(48, e);
            A0 = vec_madd(vec_ctf(i0, 0), vec_madd(d, d0, nz), A0);
            A1 = vec_madd(vec_ctf(i1, 0), vec_madd(d, d1, nz), A1);
            A2 = vec_madd(vec_ctf(i2, 0), vec_madd(d, d2, nz), A2);
            A3 = vec_madd(vec_ctf(i3, 0), vec_madd(d, d3, nz), A3);
            A0 = vec_nmsub(vec_ctf(vec_msum(vec_ld(0, s), mn, z), 0), vec_madd(dm, d0, nz), A0);
            A1 = vec_nmsub(vec_ctf(vec_msum(vec_ld(32, s), mn, z), 0), vec_madd(dm, d1, nz), A1);
            A2 = vec_nmsub(vec_ctf(vec_msum(vec_ld(64, s), mn, z), 0), vec_madd(dm, d2, nz), A2);
            A3 = vec_nmsub(vec_ctf(vec_msum(vec_ld(96, s), mn, z), 0), vec_madd(dm, d3, nz), A3);
            ++b;
            p += KQU_PANEL;
        } while (--nb > 0);
        acc[0] = A0;
        acc[1] = A1;
        acc[2] = A2;
        acc[3] = A3;
    }
};

struct kqu6 {
    static constexpr int BB = 210;
    static constexpr bool B8 = false;
    struct alignas(16) block {
        unsigned char u[256];  // chunk k = elements 16k .. 16k + 15
        short sc[8][8];        // for chunk pairs (k, k + 2): k = 0, 4, 1, 5, 8, 12, 9, 13
        short s16[2][8];
        float d[4];
    };
    static FORGE_PPC_INLINE void unpack(const uint8_t* x, block* b) {
        unsigned char* const o = b->u;
        const kq_vuc pm = vec_lvsl(0, x);
        const kq_vsc sc8 = (kq_vsc)vec_perm(vec_ld(192, x), vec_ld(207, x), pm);
        const kq_vss s0 = vec_unpackh(sc8), s1 = vec_unpackl(sc8);
#pragma GCC unroll 4
        for (int hg = 0; hg < 4; ++hg) {
            const int half = hg >> 1, g = hg & 1;
            const uint8_t* w = x + 64 * half + 16 * g;
            const uint8_t* wh = x + 128 + 32 * half + 16 * g;
            kq_vuc u[4];
            q6_unpack(vec_perm(vec_ld(0, w), vec_ld(15, w), pm), vec_perm(vec_ld(32, w), vec_ld(47, w), pm),
                      vec_perm(vec_ld(0, wh), vec_ld(15, wh), pm), u);
            const int at = 128 * half + 16 * g;
            vec_st(u[0], at, o);
            vec_st(u[1], at + 32, o);
            vec_st(u[2], at + 64, o);
            vec_st(u[3], at + 96, o);
            const kq_vss s = half ? s1 : s0;
            vec_st(q6_scale_pat(s, 2 * g), 32 * hg, lowbit::lb_ptr(b->sc[0]));
            vec_st(q6_scale_pat(s, 2 * g + 1), 32 * hg + 16, lowbit::lb_ptr(b->sc[0]));
        }
        vec_st(s0, 0, lowbit::lb_ptr(b->s16[0]));
        vec_st(s1, 16, lowbit::lb_ptr(b->s16[0]));
        vec_st(q6_d(x), 0, lowbit::lb_ptr(b->d));
    }
    static FORGE_PPC_INLINE void finish(kq_vsi i0, kq_vsi i1, kq_vsi i2, kq_vsi i3, const short* sc, const short* s,
                                        const float* e, kq_vf* acc) {
        const kq_vsi z = vec_splats(0);
        const kq_vf nz = vec_splats(-0.0f);
        const __vector unsigned int five = vec_splats(5u);
        const kq_vss s0 = vec_ld(0, sc), s1 = vec_ld(16, sc);
        const kq_vf d = vec_ld(32, reinterpret_cast<const float*>(sc));
        const kq_vsi o0 = vec_msum(vec_ld(16, s), s1, vec_msum(vec_ld(0, s), s0, z));
        const kq_vsi o1 = vec_msum(vec_ld(48, s), s1, vec_msum(vec_ld(32, s), s0, z));
        const kq_vsi o2 = vec_msum(vec_ld(80, s), s1, vec_msum(vec_ld(64, s), s0, z));
        const kq_vsi o3 = vec_msum(vec_ld(112, s), s1, vec_msum(vec_ld(96, s), s0, z));
        acc[0] = vec_madd(vec_ctf(vec_sub(i0, vec_sl(o0, five)), 0), vec_madd(d, vec_ld(0, e), nz), acc[0]);
        acc[1] = vec_madd(vec_ctf(vec_sub(i1, vec_sl(o1, five)), 0), vec_madd(d, vec_ld(16, e), nz), acc[1]);
        acc[2] = vec_madd(vec_ctf(vec_sub(i2, vec_sl(o2, five)), 0), vec_madd(d, vec_ld(32, e), nz), acc[2]);
        acc[3] = vec_madd(vec_ctf(vec_sub(i3, vec_sl(o3, five)), 0), vec_madd(d, vec_ld(48, e), nz), acc[3]);
    }
    // Two weight rows per pass, as kqu45::run2.
    static __attribute__((noinline)) void run2(const block* b, int step, const uint8_t* p, int nb, kq_vf* acc,
                                               const uint8_t* pf, long pfs) {
        const kq_vsi z = vec_splats(0);
        long o16 = 16, o32 = 32, o48 = 48;  // kept in registers
        __asm__("" : "+r"(o16), "+r"(o32), "+r"(o48));
        do {
            const signed char* q = reinterpret_cast<const signed char*>(p);
            const block* bb = b + step;
            const short *sc = b->sc[0], *sd = bb->sc[0];
            kq_vsi i0 = z, i1 = z, i2 = z, i3 = z, k0 = z, k1 = z, k2 = z, k3 = z;
            const signed char* qa = q;
            const unsigned char *u = b->u, *v = bb->u;
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                // From chunk k to the next in the order 0, 4, 1, 5, 8, 12, 9, 13.
                const int up = k == 3 ? 48 : k & 1 ? -48 : 64;
                kq_vuc U, V;
                kq_vsc x, y;
                kq_vsi a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
                kq_vss c, d;
                KQ2_LD0(U, u); KQ2_LD0(x, qa); KQ2_LD0(V, v); KQ2_LD(y, qa, o16);
                KQ2_QUAD(qa, U, V, a0, a1, a2, a3, c0, c1, c2, c3, z, z, z, z, z, z, z, z);
                qa += 128;
                KQ2_LD0(x, qa);
                KQ2_LAST(U, V, a3, c3, z, z);
                KQ2_LD(U, u, o32); KQ2_LD(V, v, o32); KQ2_LD(y, qa, o16);
                KQ2_QUAD(qa, U, V, b0, b1, b2, b3, d0, d1, d2, d3, z, z, z, z, z, z, z, z);
                qa += 4 * up - 128;
                KQ2_LAST(U, V, b3, d3, z, z);
                u += up;
                KQ2_LD0(c, sc);
                v += up;
                KQ2_LD0(d, sd);
                sc += 8;
                sd += 8;
                KQ2_FOLD(c, d);
            }
            const float* e = reinterpret_cast<const float*>(q + 1024);
            const short* s = reinterpret_cast<const short*>(q + 1088);
            finish(i0, i1, i2, i3, sc, s, e, acc);
            finish(k0, k1, k2, k3, sd, s, e, acc + 4);
            ++b;
            p += KQU_PANEL;
        } while (--nb > 0);
    }
    static __attribute__((noinline)) void run(const block* b, const uint8_t* p, int nb, kq_vf* acc) {
        const kq_vsi z = vec_splats(0);
        const kq_vf nz = vec_splats(-0.0f);
        const __vector unsigned int five = vec_splats(5u);
        kq_vf A0 = acc[0], A1 = acc[1], A2 = acc[2], A3 = acc[3];
        do {
            const signed char* q = reinterpret_cast<const signed char*>(p);
            const short* sc = b->sc[0];
            kq_vsi i0 = z, i1 = z, i2 = z, i3 = z;
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k, sc += 8) {
                // k -> half, g, p of q6_K_block_x4s
                const int at = 128 * (k >> 2) + 16 * ((k >> 1) & 1) + 64 * (k & 1);
                const kq_vuc ua = vec_ld(at, b->u + 0), ub = vec_ld(at + 32, b->u + 0);
                const signed char* qa = q + 4 * at;
                const kq_vsi a0 = ppc_msum_u8s8(ua, vec_ld(0, qa), z), a1 = ppc_msum_u8s8(ua, vec_ld(16, qa), z);
                const kq_vsi a2 = ppc_msum_u8s8(ua, vec_ld(32, qa), z), a3 = ppc_msum_u8s8(ua, vec_ld(48, qa), z);
                const kq_vsi b0 = ppc_msum_u8s8(ub, vec_ld(128, qa), z), b1 = ppc_msum_u8s8(ub, vec_ld(144, qa), z);
                const kq_vsi b2 = ppc_msum_u8s8(ub, vec_ld(160, qa), z), b3 = ppc_msum_u8s8(ub, vec_ld(176, qa), z);
                const kq_vss c = vec_ld(0, sc);
                i0 = kq_pk_msum(a0, b0, c, i0);
                i1 = kq_pk_msum(a1, b1, c, i1);
                i2 = kq_pk_msum(a2, b2, c, i2);
                i3 = kq_pk_msum(a3, b3, c, i3);
            }
            const float* e = reinterpret_cast<const float*>(q + 1024);
            const short* s = reinterpret_cast<const short*>(q + 1088);
            const kq_vss s0 = vec_ld(0, sc), s1 = vec_ld(16, sc);
            const kq_vf d = vec_ld(32, reinterpret_cast<const float*>(sc));
            const kq_vsi o0 = vec_msum(vec_ld(16, s), s1, vec_msum(vec_ld(0, s), s0, z));
            const kq_vsi o1 = vec_msum(vec_ld(48, s), s1, vec_msum(vec_ld(32, s), s0, z));
            const kq_vsi o2 = vec_msum(vec_ld(80, s), s1, vec_msum(vec_ld(64, s), s0, z));
            const kq_vsi o3 = vec_msum(vec_ld(112, s), s1, vec_msum(vec_ld(96, s), s0, z));
            A0 = vec_madd(vec_ctf(vec_sub(i0, vec_sl(o0, five)), 0), vec_madd(d, vec_ld(0, e), nz), A0);
            A1 = vec_madd(vec_ctf(vec_sub(i1, vec_sl(o1, five)), 0), vec_madd(d, vec_ld(16, e), nz), A1);
            A2 = vec_madd(vec_ctf(vec_sub(i2, vec_sl(o2, five)), 0), vec_madd(d, vec_ld(32, e), nz), A2);
            A3 = vec_madd(vec_ctf(vec_sub(i3, vec_sl(o3, five)), 0), vec_madd(d, vec_ld(48, e), nz), A3);
            ++b;
            p += KQU_PANEL;
        } while (--nb > 0);
        acc[0] = A0;
        acc[1] = A1;
        acc[2] = A2;
        acc[3] = A3;
    }
};

template <typename F>
struct kqu_ops {
    static constexpr int PB = KQU_PANEL, UB = sizeof(typename F::block), PF = 512;
    typedef typename F::block block;
    const activations_q8_K& q8;
    const uint8_t* w;
    size_t row_bytes;
    float* out;
    int M, N, CU;
    void pack(int p, int i, uint8_t* dst) const {
        signed char* o = reinterpret_cast<signed char*>(dst);
        for (int r = 0; r < 4; ++r) {
            const int m = 4 * p + r < M ? 4 * p + r : M - 1;  // pad with the last row
            const signed char* q = q8.q(m, i);
            for (int c = 0; c < 16; ++c) vec_st(vec_ld(16 * c, q), 64 * c + 16 * r, o);
            vec_st((kq_vsc)vec_ld(0, q8.scale4(m, i)), 1024 + 16 * r, o);
            const int16_t* s = F::B8 ? q8.bs8(m, i) : q8.bs(m, i);
            vec_st((kq_vsc)vec_ld(0, s), 1088 + 32 * r, o);
            if (!F::B8) vec_st((kq_vsc)vec_ld(16, s), 1104 + 32 * r, o);
        }
    }
    void touch(int n, int i, int cb, int tag) const {
        ppc_touch_row(w + (size_t)n * row_bytes + (size_t)i * F::BB, (size_t)cb * F::BB, tag);
    }
    void unpack(int n, int i, int cb, uint8_t* t) const {
        const uint8_t* x = w + (size_t)n * row_bytes + (size_t)i * F::BB;
        for (int k = 0; k < cb; ++k) F::unpack(x + (size_t)k * F::BB, reinterpret_cast<block*>(t) + k);
    }
    void run2(const uint8_t* t, size_t, const uint8_t* a, int cb, kq_vf* acc, const uint8_t* pf, long pfs) const {
        F::run2(reinterpret_cast<const block*>(t), CU, a, cb, acc, pf, pfs);
    }
    void run1(const uint8_t* t, const uint8_t* a, int cb, kq_vf* acc) const {
        F::run(reinterpret_cast<const block*>(t), a, cb, acc);
    }
    void store(int p, int n, const kq_vf* acc) const {
        for (int r = 0; r < 4 && 4 * p + r < M; ++r) ppc_hsum_store(acc[r], out + (size_t)(4 * p + r) * N + n);
    }
};

template <typename F>
static void kqu_tiled(const activations_q8_K& q8, const uint8_t* w, float* out, int M, int N) {
    typedef typename F::block block;
    const int nb = q8.nb, np = (M + 3) / 4;
    const size_t row_bytes = (size_t)nb * F::BB, pbytes = (size_t)nb * KQU_PANEL;
    if (g_ppc_kqu2 && ppc_use_tiled3((size_t)np * pbytes)) {
        const kqu_ops<F> op{q8, w, row_bytes, out, M, N, g_ppc_ucb};
        ppc_tiled3(op, M, N, nb);
        return;
    }
    raw_scratch<uint8_t> pan((size_t)np * pbytes);
    cpu::parallel_for_chunks(np, 1, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p)
            for (int i = 0; i < nb; ++i) {
                signed char* o = reinterpret_cast<signed char*>(pan.data() + (size_t)p * pbytes +
                                                                (size_t)i * KQU_PANEL);
                for (int r = 0; r < 4; ++r) {
                    const int m = 4 * p + r < M ? 4 * p + r : M - 1;  // pad with the last row
                    const signed char* q = q8.q(m, i);
                    for (int c = 0; c < 16; ++c) vec_st(vec_ld(16 * c, q), 64 * c + 16 * r, o);
                    vec_st((kq_vsc)vec_ld(0, q8.scale4(m, i)), 1024 + 16 * r, o);
                    const int16_t* s = F::B8 ? q8.bs8(m, i) : q8.bs(m, i);
                    vec_st((kq_vsc)vec_ld(0, s), 1088 + 32 * r, o);
                    if (!F::B8) vec_st((kq_vsc)vec_ld(16, s), 1104 + 32 * r, o);
                }
            }
    });
    const int NT = g_ppc_unt, CB = g_ppc_ucb;
    // Four-row panels per tile: a tile's activations stay in the L2.
    const int PT = ppc_auto_mt(pbytes / 4, (size_t)NT * CB * sizeof(block)) / 4;
    cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) {
        raw_scratch<block> tile((size_t)NT * CB);
        raw_scratch<kq_vf> buf((size_t)4 * PT * NT);
        for (int nt = n0; nt < n1; nt += NT) {
            const int nw = nt + NT < n1 ? NT : n1 - nt;
            for (int pt = 0; pt < np; pt += PT) {
                const int pw = pt + PT < np ? PT : np - pt;
                for (int k = 0; k < 4 * pw * nw; ++k) buf[k] = vec_splats(0.0f);
                for (int i0 = 0; i0 < nb; i0 += CB) {
                    const int cb = i0 + CB < nb ? CB : nb - i0;
                    for (int n = 0; n < nw; ++n) {
                        const uint8_t* x = w + (size_t)(nt + n) * row_bytes + (size_t)i0 * F::BB;
                        block* b = tile.data() + (size_t)n * CB;
                        // The next read is the same blocks of the next row.
                        const int ahead = n + 1 < nw && g_ppc_pf_bytes ? (int)row_bytes : 0;
                        for (int i = 0; i < cb; ++i, x += F::BB, ++b) {
                            if (ahead) ppc_pf_next_row<F::BB>(x + ahead);
                            F::unpack(x, b);
                        }
                    }
                    for (int p = 0; p < pw; ++p) {
                        const uint8_t* a = pan.data() + (size_t)(pt + p) * pbytes + (size_t)i0 * KQU_PANEL;
                        kq_vf* acc = buf.data() + (size_t)4 * p * nw;
                        int n = 0;
                        // What the next panel iteration reads, spread over this one's calls
                        // (16 lines per block and call).
                        const uint8_t* nx = p + 1 < pw ? a + pbytes
                                          : pan.data() + (size_t)pt * pbytes + (size_t)(i0 + cb) * KQU_PANEL;
                        const uint8_t* nxe = nx + (size_t)cb * KQU_PANEL;
                        if (!g_ppc_panpf || (p + 1 == pw && i0 + 2 * cb > nb)) nxe = nx = a;
                        if (g_ppc_kqu2)
                            for (; n + 2 <= nw; n += 2, acc += 8, nx += 512 * cb) {
                                const bool on = nx < nxe;
                                F::run2(tile.data() + (size_t)n * CB, CB, a, cb, acc, on ? nx : a, on ? 32 : 0);
                            }
                        for (; n < nw; ++n, acc += 4) F::run(tile.data() + (size_t)n * CB, a, cb, acc);
                    }
                }
                for (int p = 0; p < pw; ++p)
                    for (int n = 0; n < nw; ++n)
                        for (int r = 0; r < 4 && 4 * (pt + p) + r < M; ++r)
                            ppc_hsum_store(buf[(size_t)4 * (p * nw + n) + r],
                                           out + (size_t)(4 * (pt + p) + r) * N + nt + n);
            }
        }
    });
}

// Same contract as gemm_kquant_ppc. Rows of weights and activations are
// tiled (32 x 32) so a weight tile is reused across a tile of prompt rows
// while both stay in L2.
template <KQuantBlockVec BlockVec, KQuantBlockX4 BlockX4 = nullptr, KQuantBlockX4 BlockX4i = nullptr,
          KQuantRow1 Row1 = nullptr, KQuantBlockX4 BlockX4s = nullptr, bool S8 = false>
static void gemm_kquant_vepi(const float* a, const uint8_t* w, float* out, int M, int K, int N,
                             int block_bytes) {
    const activations_q8_K q8(a, M, K);
    const int nb = q8.nb;
    const size_t row_bytes = (size_t)nb * block_bytes;
    const ppc_weights_scope weights(w, row_bytes * N);
    (void)weights;
    if (M == 1) {
        // Decode: dcbt ahead of each row cursor (the hardware prefetcher stalls at
        // every 4 KB page) and, with FORGE_PPC_ROWS=2, two rows per pass (FORGE_PPC_ROWS=2) so the activation
        // block loads and scale splats are shared between the rows.
        const int pf = ppc_pf_bytes();
        if (Row1 != nullptr && g_ppc_kq1i && ppc_gemv_rows() < 2) {
            const int8_t* const q0 = q8.q(0, 0);
            const int16_t *const b16 = q8.bs(0, 0), *const b8 = q8.bs8(0, 0);
            const float* const s4 = q8.scale4(0, 0);
            cpu::parallel_for_chunks(N, 4, [&, q0, b16, b8, s4, nb, pf, row_bytes](int n0, int n1) {
                const uint8_t* r = w + (size_t)n0 * row_bytes;
                float* o = out + n0;
                for (int n = n0; n < n1; ++n, r += row_bytes) Row1(r, q0, b16, b8, s4, nb, pf, o++);
            });
            return;
        }
        const bool two = ppc_gemv_rows() >= 2;
        const int8_t* qa = q8.q(0, 0);
        const int16_t* bs = q8.bs(0, 0);
        const float* dm = q8.d.data();
        cpu::parallel_for_chunks(N, 4, [&](int n0, int n1) {
            int n = n0;
            if (two)
                for (; n + 2 <= n1; n += 2) {
                    const uint8_t* r0 = w + (size_t)n * row_bytes;
                    const uint8_t* r1 = r0 + row_bytes;
                    __vector float acc0 = vec_splats(0.0f), acc1 = vec_splats(0.0f);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t* x0 = r0 + (size_t)i * block_bytes;
                        const uint8_t* x1 = r1 + (size_t)i * block_bytes;
                        if (pf) {
                            ppc_dcbt_span<256>(x0 + pf);
                            ppc_dcbt_span<256>(x1 + pf);
                        }
                        const __vector float di = ppc_splat_f32_at(dm + i);
                        acc0 = vec_madd(BlockVec(x0, qa + (size_t)i * 256, bs + (size_t)i * 16), di, acc0);
                        acc1 = vec_madd(BlockVec(x1, qa + (size_t)i * 256, bs + (size_t)i * 16), di, acc1);
                    }
                    out[n] = ppc_hsum_f32(acc0);
                    out[n + 1] = ppc_hsum_f32(acc1);
                }
            for (; n < n1; ++n) {
                const uint8_t* r0 = w + (size_t)n * row_bytes;
                __vector float acc = vec_splats(0.0f);
                for (int i = 0; i < nb; ++i) {
                    const uint8_t* x0 = r0 + (size_t)i * block_bytes;
                    if (pf) ppc_dcbt_span<256>(x0 + pf);
                    acc = vec_madd(BlockVec(x0, qa + (size_t)i * 256, bs + (size_t)i * 16),
                                   ppc_splat_f32_at(dm + i), acc);
                }
                out[n] = ppc_hsum_f32(acc);
            }
        });
        return;
    }
    if (BlockX4s != nullptr && g_ppc_prefill_x4 && g_ppc_kqx4i && g_ppc_kqs)
        if (g_ppc_kqu && M >= g_ppc_kqu_min && block_bytes == 210)
            kqu_tiled<kqu6>(q8, w, out, M, N);
        else if (g_ppc_kqu && M >= g_ppc_kqu_min && block_bytes == 176)
            kqu_tiled<kqu45<true>>(q8, w, out, M, N);
        else if (g_ppc_kqu && M >= g_ppc_kqu_min && block_bytes == 144)
            kqu_tiled<kqu45<false>>(q8, w, out, M, N);
        else if (g_ppc_kq1i)
            kq_tiled<BlockVec, BlockX4s, true, S8, Row1>(q8, w, out, M, N, block_bytes);
        else
            kq_tiled<BlockVec, BlockX4s, true, S8>(q8, w, out, M, N, block_bytes);
    else if (BlockX4i != nullptr && g_ppc_prefill_x4 && g_ppc_kqx4i)
        kq_tiled<BlockVec, BlockX4i, true>(q8, w, out, M, N, block_bytes);
    else
        kq_tiled<BlockVec, BlockX4, false>(q8, w, out, M, N, block_bytes);
}
#endif  // !__LITTLE_ENDIAN__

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
#ifdef FORGE_PPC_LOWBIT_KERNELS
    if (gemm_lowbit(DataType::Q2_K, a, w, o, M, K, N)) return;
#endif
    gemm_kquant_ppc<dot_q2_K_block_ppc>(a, w, o, M, K, N, 84);
}
static void gemm_q3_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
#ifdef FORGE_PPC_LOWBIT_KERNELS
    if (gemm_lowbit(DataType::Q3_K, a, w, o, M, K, N)) return;
#endif
    gemm_kquant_ppc<dot_q3_K_block_ppc>(a, w, o, M, K, N, 110);
}
static void gemm_q4_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
#ifdef FORGE_PPC_KQ_VEPI
    if ((reinterpret_cast<uintptr_t>(w) & 15) == 0)
        gemm_kquant_vepi<q4_K_block_vepi<true>, q4_K_block_x4<true>, q4_K_block_x4i<true>,
                         q4_K_row1<true>, q4_K_block_x4s<true>, true>(a, w, o, M, K, N, 144);
    else
        gemm_kquant_vepi<q4_K_block_vepi<false>, q4_K_block_x4<false>, q4_K_block_x4i<false>,
                         q4_K_row1<false>, q4_K_block_x4s<false>, true>(a, w, o, M, K, N, 144);
#else
    gemm_kquant_ppc<dot_q4_K_block_ppc>(a, w, o, M, K, N, 144);
#endif
}
static void gemm_q5_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
#ifdef FORGE_PPC_KQ_VEPI
    if ((reinterpret_cast<uintptr_t>(w) & 15) == 0)
        gemm_kquant_vepi<q5_K_block_vepi<true>, q5_K_block_x4<true>, q5_K_block_x4i<true>,
                         q5_K_row1<true>, q5_K_block_x4s<true>, true>(a, w, o, M, K, N, 176);
    else
        gemm_kquant_vepi<q5_K_block_vepi<false>, q5_K_block_x4<false>, q5_K_block_x4i<false>,
                         q5_K_row1<false>, q5_K_block_x4s<false>, true>(a, w, o, M, K, N, 176);
#else
    gemm_kquant_ppc<dot_q5_K_block_ppc>(a, w, o, M, K, N, 176);
#endif
}
static void gemm_q6_K_vsx(const float* a, const uint8_t* w, float* o, int M, int K, int N) {
#ifdef FORGE_PPC_KQ_VEPI
    gemm_kquant_vepi<q6_K_block_vepi, q6_K_block_x4, q6_K_block_x4i,
                     q6_K_row1, q6_K_block_x4s, false>(a, w, o, M, K, N, 210);
#else
    gemm_kquant_ppc<dot_q6_K_block_ppc>(a, w, o, M, K, N, 210);
#endif
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
