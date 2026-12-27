#pragma once
// AltiVec kernels for the low-bit GGUF formats on big-endian PowerPC (G5):
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K (one integer
// accumulator per block) and IQ4_NL, IQ4_XS (one scale per 32 elements).
//
// What matters on the 970 is keeping data out of the GPR/FPR <-> VR round
// trip (each one is a store plus a rejected load). So nothing here is built in
// memory and reloaded: grid entries, sign masks and scales are looked up by
// GPR index straight into vector registers (lvx from tables with 16-byte
// entries), and all sums, scales and float work stay in vector registers.
//
//   decode  (M == 1): lb_row_int / lb_row_nl walk one weight row.
//   prefill (M > 1):  each weight block is expanded once into 16-byte-aligned
//                     biased bytes + ready-made scale vectors, then used by
//                     every activation row of the tile, four rows per pass.
//
// Integer sums are exact and equal ggml's; only the float accumulation order
// differs. FORGE_PPC_LOWBIT=0 selects the older code (A/B only).

#include "ppc_simd.h"

#if defined(USE_ALTIVEC) && !defined(__LITTLE_ENDIAN__)
#    define FORGE_PPC_LOWBIT_KERNELS 1

#    include <cmath>
#    include <cstring>
#    include <vector>

#    include "../../common/quant_helpers.h"
#    include "../../common/quant_tables.h"
#    include "../../common/quant_tables_iq13.h"
#    include "cpu/common/thread_pool.h"
#    include "forge/byteorder.h"
#    include "forge/types.h"

namespace forge {
namespace cpu {

inline const int g_ppc_lowbit = ppc_env_int("FORGE_PPC_LOWBIT", 1, 0, 1);
// Prefill tile sizes: activation rows x weight rows held in L1 together.
inline const int g_ppc_lb_mt = ppc_env_int("FORGE_PPC_LBMT", 32, 4, 256);
inline const int g_ppc_lb_nt = ppc_env_int("FORGE_PPC_LBNT", 16, 1, 64);

namespace lowbit {

using vu8 = __vector unsigned char;
using vi8 = __vector signed char;
using vu16 = __vector unsigned short;
using vi16 = __vector signed short;
using vu32 = __vector unsigned int;
using vi32 = __vector signed int;
using vf32 = __vector float;

// ---------------------------------------------------------------------------
// Lookup tables. Entries are 16 bytes so lvx needs no realignment; an 8-byte
// (4-byte) payload is repeated twice (four times), which lets vsldoi / vmrghw
// combine entries without a permute control.
// ---------------------------------------------------------------------------
struct tables {
    alignas(128) uint8_t iq2xxs[256][16];
    alignas(128) uint8_t iq2xs[512][16];
    alignas(128) uint8_t iq2s[1024][16];
    alignas(128) uint8_t iq3xxs[256][16];
    alignas(128) uint8_t iq3s[512][16];
    alignas(128) uint8_t iq1[2048][8];     // 8 * g + 8 (g in -1, 0, 1)
    alignas(128) uint8_t sign[256][16];    // bit j set -> byte j = 0xFF
    alignas(128) uint8_t sign7[128][16];   // 7-bit index, bit 7 = parity
    alignas(128) int16_t odd[16][8];       // splat 2 * i + 1
    alignas(128) uint8_t delta[4][16];     // IQ1: 2 where the block's delta is +
    alignas(128) uint8_t pair[8][16];      // vperm: bytes 2i, 2i+1 -> 4 + 4 halfwords
    alignas(16) uint8_t nl[16];            // kvalues_iq4nl + 128

    tables() {
        for (int i = 0; i < 1024; ++i) {
            if (i < 256) dup8(iq2xxs[i], ops::iq2xxs_grid[i]);
            if (i < 512) dup8(iq2xs[i], ops::iq2xs_grid[i]);
            dup8(iq2s[i], ops::iq2s_grid[i]);
        }
        for (int i = 0; i < 512; ++i)
            for (int r = 0; r < 4; ++r) {
                if (i < 256) store_le32(iq3xxs[i] + 4 * r, ops::iq3xxs_grid[i]);
                store_le32(iq3s[i] + 4 * r, ops::iq3s_grid[i]);
            }
        for (int i = 0; i < 2048; ++i) {
            store_le64(iq1[i], ops::iq1s_grid[i]);
            for (int j = 0; j < 8; ++j)
                iq1[i][j] = (uint8_t)(8 * (int)(int8_t)iq1[i][j] + 8);
        }
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 16; ++j) sign[i][j] = (i >> (j & 7)) & 1 ? 0xFF : 0;
        for (int i = 0; i < 128; ++i)
            std::memcpy(sign7[i], sign[ops::ksigns_iq2xs[i] & 0xFF], 16);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 8; ++j) odd[i][j] = (int16_t)(2 * i + 1);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 16; ++j) delta[i][j] = (i >> (j >> 3)) & 1 ? 0 : 2;
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) {
                pair[i][2 * j] = 0;  // selects a zero byte (first vperm operand)
                pair[i][2 * j + 1] = (uint8_t)(16 + 2 * i + (j >> 2));
            }
        for (int i = 0; i < 16; ++i) nl[i] = (uint8_t)(ops::kvalues_iq4nl[i] + 128);
    }
    static void dup8(uint8_t* p, uint64_t v) {
        store_le64(p, v);
        store_le64(p + 8, v);
    }
};
inline const tables g_tab;

static FORGE_PPC_INLINE vu8 lut(const uint8_t (*t)[16], unsigned i) { return vec_ld(0, t[i]); }
static FORGE_PPC_INLINE vi16 odd(unsigned i) { return vec_ld(0, g_tab.odd[i]); }
// [a's 8 bytes | b's 8 bytes] of two entries with a repeated 8-byte payload.
static FORGE_PPC_INLINE vu8 cat8(vu8 a, vu8 b) { return vec_sld(a, b, 8); }
static FORGE_PPC_INLINE vu8 cat4(vu8 a, vu8 b, vu8 c, vu8 d) {
    return vec_sld((vu8)vec_mergeh((vu32)a, (vu32)b), (vu8)vec_mergeh((vu32)c, (vu32)d), 8);
}
static FORGE_PPC_INLINE unsigned u16_at(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}
// Host-order fp16 at p (2-byte aligned) splatted as float.
static FORGE_PPC_INLINE vf32 half_splat(const uint8_t* p) {
    const vu16 h = vec_splat(ppc_lde_half_lane0(p), 0);
    return ppc_half_bits_to_f32(vec_and((vu32)h, vec_splats(0xFFFFu)));
}

// ---------------------------------------------------------------------------
// Formats with an integer accumulator per block.
//
// Each has get<IB>(): the 32 weights of group IB as unsigned bytes u0/u1,
// plus (kMasked) sign masks m0/m1 or (otherwise) a constant bias: weight = u - kBias.
// sc = scale of elements 0-15 (four halfwords) | scale of 16-31. Block value =
// d * 2^-kShift * sum(sc * weight * q8).
// ---------------------------------------------------------------------------
struct group32 {
    vu8 u0, u1, m0, m1;
    vi16 sc;
};

struct fmt_iq2_xxs {
    static constexpr int kBytes = 66, kShift = 3, kBias = 0;
    static constexpr bool kMasked = true, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq2_xxs(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        // Two host-order u16 hold the four grid indices, two more the four
        // 7-bit sign indices and the 4-bit scale.
        const uint8_t* p = x + 2 + 8 * IB;
        const unsigned lo = u16_at(p + 4), hi = u16_at(p + 6);
        g.u0 = cat8(lut(g_tab.iq2xxs, p[1]), lut(g_tab.iq2xxs, p[0]));
        g.u1 = cat8(lut(g_tab.iq2xxs, p[3]), lut(g_tab.iq2xxs, p[2]));
        g.m0 = cat8(lut(g_tab.sign7, lo & 127), lut(g_tab.sign7, (lo >> 7) & 127));
        g.m1 = cat8(lut(g_tab.sign7, (lo >> 14) | ((hi & 31) << 2)),
                    lut(g_tab.sign7, (hi >> 5) & 127));
        g.sc = odd(hi >> 12);
    }
};

struct fmt_iq2_xs {
    static constexpr int kBytes = 74, kShift = 3, kBias = 0;
    static constexpr bool kMasked = true, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq2_xs(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const uint8_t* p = x + 2 + 8 * IB;
        const unsigned a = u16_at(p), b = u16_at(p + 2), c = u16_at(p + 4), e = u16_at(p + 6);
        const unsigned s = x[66 + IB];
        g.u0 = cat8(lut(g_tab.iq2xs, a & 511), lut(g_tab.iq2xs, b & 511));
        g.u1 = cat8(lut(g_tab.iq2xs, c & 511), lut(g_tab.iq2xs, e & 511));
        g.m0 = cat8(lut(g_tab.sign7, a >> 9), lut(g_tab.sign7, b >> 9));
        g.m1 = cat8(lut(g_tab.sign7, c >> 9), lut(g_tab.sign7, e >> 9));
        g.sc = vec_sld(odd(s & 15), odd(s >> 4), 8);
    }
};

struct fmt_iq2_s {
    static constexpr int kBytes = 82, kShift = 3, kBias = 0;
    static constexpr bool kMasked = true, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq2_s(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const uint8_t* q = x + 2 + 4 * IB;
        const uint8_t* s = x + 34 + 4 * IB;
        const unsigned h = x[66 + IB], sc = x[74 + IB];
        g.u0 = cat8(lut(g_tab.iq2s, q[0] | ((h << 8) & 0x300)),
                    lut(g_tab.iq2s, q[1] | ((h << 6) & 0x300)));
        g.u1 = cat8(lut(g_tab.iq2s, q[2] | ((h << 4) & 0x300)),
                    lut(g_tab.iq2s, q[3] | ((h << 2) & 0x300)));
        g.m0 = cat8(lut(g_tab.sign, s[0]), lut(g_tab.sign, s[1]));
        g.m1 = cat8(lut(g_tab.sign, s[2]), lut(g_tab.sign, s[3]));
        g.sc = vec_sld(odd(sc & 15), odd(sc >> 4), 8);
    }
};

struct fmt_iq3_xxs {
    static constexpr int kBytes = 98, kShift = 2, kBias = 0;
    static constexpr bool kMasked = true, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq3_xxs(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const uint8_t* q = x + 2 + 8 * IB;
        const uint8_t* s = x + 66 + 4 * IB;  // little-endian u32: 4 x 7 sign bits, scale
        const auto* t = g_tab.iq3xxs;
        g.u0 = cat4(lut(t, q[0]), lut(t, q[1]), lut(t, q[2]), lut(t, q[3]));
        g.u1 = cat4(lut(t, q[4]), lut(t, q[5]), lut(t, q[6]), lut(t, q[7]));
        const unsigned lo = bswap16((uint16_t)u16_at(s)), hi = bswap16((uint16_t)u16_at(s + 2));
        g.m0 = cat8(lut(g_tab.sign7, lo & 127), lut(g_tab.sign7, (lo >> 7) & 127));
        g.m1 = cat8(lut(g_tab.sign7, (lo >> 14) | ((hi & 31) << 2)),
                    lut(g_tab.sign7, (hi >> 5) & 127));
        g.sc = odd(hi >> 12);
    }
};

struct fmt_iq3_s {
    static constexpr int kBytes = 110, kShift = 0, kBias = 0;
    static constexpr bool kMasked = true, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq3_s(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const uint8_t* q = x + 2 + 8 * IB;
        const uint8_t* s = x + 74 + 4 * IB;
        const unsigned h = x[66 + IB];
        const auto* t = g_tab.iq3s;
        g.u0 = cat4(lut(t, q[0] | ((h << 8) & 256)), lut(t, q[1] | ((h << 7) & 256)),
                    lut(t, q[2] | ((h << 6) & 256)), lut(t, q[3] | ((h << 5) & 256)));
        g.u1 = cat4(lut(t, q[4] | ((h << 4) & 256)), lut(t, q[5] | ((h << 3) & 256)),
                    lut(t, q[6] | ((h << 2) & 256)), lut(t, q[7] | ((h << 1) & 256)));
        g.m0 = cat8(lut(g_tab.sign, s[0]), lut(g_tab.sign, s[1]));
        g.m1 = cat8(lut(g_tab.sign, s[2]), lut(g_tab.sign, s[3]));
        g.sc = odd((x[106 + IB / 2] >> (4 * (IB & 1))) & 15);
    }
};

// 8 * (grid + delta) + 9 for two 8-element groups; the 8-byte table entries are
// moved to the high (a) and low (b) half with lvsl / lvsr rotates.
static FORGE_PPC_INLINE vu8 iq1_pair(unsigned a, unsigned b, unsigned neg) {
    static const vu32 lowhalf = {0, 0, 0xFFFFFFFFu, 0xFFFFFFFFu};
    const uint8_t* pa = g_tab.iq1[a];
    const uint8_t* pb = g_tab.iq1[b];
    const vu8 va = vec_ld(0, pa), vb = vec_ld(0, pb);
    const vu8 ra = vec_perm(va, va, vec_lvsl(0, pa));
    const vu8 rb = vec_perm(vb, vb, vec_lvsl(8, pb));
    return vec_add(vec_sel(ra, rb, (vu8)lowhalf), lut(g_tab.delta, neg));
}

struct fmt_iq1_s {
    static constexpr int kBytes = 50, kShift = 3, kBias = 9;
    static constexpr bool kMasked = false, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq1_s(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const uint8_t* q = x + 2 + 4 * IB;
        const unsigned h = u16_at(x + 34 + 2 * IB);
        const unsigned neg = (h >> 15) * 3;
        g.u0 = iq1_pair(q[0] | ((h << 8) & 0x700), q[1] | ((h << 5) & 0x700), neg);
        g.u1 = iq1_pair(q[2] | ((h << 2) & 0x700), q[3] | ((h >> 1) & 0x700), neg);
        g.sc = odd((h >> 12) & 7);
    }
};

struct fmt_iq1_m {
    static constexpr int kBytes = 56, kShift = 3, kBias = 9;
    static constexpr bool kMasked = false, kMins = false;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq1_m(const uint8_t* p) : x(p) {}
    // The fp16 scale is spread over the top nibbles of four little-endian u16.
    FORGE_PPC_INLINE vf32 d() const {
        static const vu8 pa = {16, 16, 7, 3, 16, 16, 7, 3, 16, 16, 7, 3, 16, 16, 7, 3};
        static const vu8 pb = {16, 16, 5, 1, 16, 16, 5, 1, 16, 16, 5, 1, 16, 16, 5, 1};
        const vu8 z = vec_splats((unsigned char)0);
        const vu8 s = ppc_load(x + 40);  // sc is the last 8 bytes; stay inside the block
        const vu8 v = vec_sld(s, s, 8);
        const vu8 a = vec_and(vec_perm(v, z, pa), vec_splats((unsigned char)0xF0));
        const vu8 b = vec_sr(vec_perm(v, z, pb), vec_splats((unsigned char)4));
        return ppc_half_bits_to_f32((vu32)vec_or(a, b));
    }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const uint8_t* q = x + 4 * IB;
        const unsigned h0 = x[32 + 2 * IB], h1 = x[33 + 2 * IB];
        const unsigned s = bswap16((uint16_t)u16_at(x + 48 + 2 * (IB / 2))) >> (6 * (IB & 1));
        g.u0 = iq1_pair(q[0] | ((h0 << 8) & 0x700), q[1] | ((h0 << 4) & 0x700),
                        ((h0 >> 3) & 1) | ((h0 >> 6) & 2));
        g.u1 = iq1_pair(q[2] | ((h1 << 8) & 0x700), q[3] | ((h1 << 4) & 0x700),
                        ((h1 >> 3) & 1) | ((h1 >> 6) & 2));
        g.sc = vec_sld(odd(s & 7), odd((s >> 3) & 7), 8);
    }
};

struct fmt_q2_K {
    static constexpr int kBytes = 84, kShift = 0, kBias = 0;
    static constexpr bool kMasked = false, kMins = true;
    const uint8_t* x;
    vu8 q[4], s;
    explicit FORGE_PPC_INLINE fmt_q2_K(const uint8_t* p) : x(p) {
        for (int i = 0; i < 4; ++i) q[i] = ppc_load(p + 16 + 16 * i);
        s = ppc_load(p);
    }
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x + 80); }
    FORGE_PPC_INLINE vf32 dmin() const { return half_splat(x + 82); }
    FORGE_PPC_INLINE void mins(vi16& a, vi16& b) const {
        const vu8 z = vec_splats((unsigned char)0);
        const vu8 m = vec_sr(s, vec_splats((unsigned char)4));
        a = (vi16)vec_mergeh(z, m);
        b = (vi16)vec_mergel(z, m);
    }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const vu8 sh = vec_splats((unsigned char)(2 * (IB & 3)));
        const vu8 m3 = vec_splats((unsigned char)3);
        g.u0 = vec_and(vec_sr(q[2 * (IB >> 2)], sh), m3);
        g.u1 = vec_and(vec_sr(q[2 * (IB >> 2) + 1], sh), m3);
        g.sc = (vi16)vec_perm(vec_splats((unsigned char)0),
                              vec_and(s, vec_splats((unsigned char)15)), lut(g_tab.pair, IB));
    }
};

struct fmt_q3_K {
    static constexpr int kBytes = 110, kShift = 0, kBias = 4;
    static constexpr bool kMasked = false, kMins = false;
    const uint8_t* x;
    vu8 q[4], h[2], s;
    explicit FORGE_PPC_INLINE fmt_q3_K(const uint8_t* p) : x(p) {
        // 6-bit scales: low nibbles of bytes 0-7, then their high nibbles; the
        // top two bits of all 16 are packed in bytes 8-11 (two per j % 4, j / 4).
        static const vu8 plo = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
        static const vu8 phi = {8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11};
        static const vu8 shi = {0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6};
        for (int i = 0; i < 4; ++i) q[i] = ppc_load(p + 32 + 16 * i);
        h[0] = ppc_load(p);
        h[1] = ppc_load(p + 16);
        const vu8 four = vec_splats((unsigned char)4);
        const vu8 v0 = ppc_load(p + 94);  // bytes 94..109 end with the block; scales at 96
        const vu8 v = vec_sld(v0, v0, 2);
        const vu8 lo =
            vec_perm(vec_and(v, vec_splats((unsigned char)15)), vec_sr(v, four), plo);
        const vu8 hi = vec_and(vec_sr(vec_perm(v, v, phi), shi), vec_splats((unsigned char)3));
        s = vec_or(lo, vec_sl(hi, four));
    }
    FORGE_PPC_INLINE vf32 d() const { return half_splat(x + 108); }
    template <int IB>
    FORGE_PPC_INLINE void get(group32& g) const {
        const vu8 sh = vec_splats((unsigned char)(2 * (IB & 3)));
        const vu8 sb = vec_splats((unsigned char)IB);
        const vu8 m3 = vec_splats((unsigned char)3), one = vec_splats((unsigned char)1);
        const vu8 two = vec_splats((unsigned char)2);
        g.u0 = vec_or(vec_and(vec_sr(q[2 * (IB >> 2)], sh), m3),
                      vec_sl(vec_and(vec_sr(h[0], sb), one), two));
        g.u1 = vec_or(vec_and(vec_sr(q[2 * (IB >> 2) + 1], sh), m3),
                      vec_sl(vec_and(vec_sr(h[1], sb), one), two));
        g.sc = vec_sub((vi16)vec_perm(vec_splats((unsigned char)0), s, lut(g_tab.pair, IB)),
                       vec_splats((short)32));
    }
};

// ---------------------------------------------------------------------------
// Formats with the non-linear 4-bit codebook: one float scale per 32 elements.
// ---------------------------------------------------------------------------
static FORGE_PPC_INLINE void nl_get(const uint8_t* p, vu8& u0, vu8& u1) {
    const vu8 t = vec_ld(0, g_tab.nl);
    const vu8 b = ppc_load(p);
    // vperm uses the low 5 index bits; both table operands are the same, so
    // the stray bit 4 of the unmasked low nibble does not matter.
    u0 = vec_perm(t, t, b);
    u1 = vec_perm(t, t, vec_sr(b, vec_splats((unsigned char)4)));
}

struct fmt_iq4_xs {
    static constexpr int kBytes = 136;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq4_xs(const uint8_t* p) : x(p) {}
    // Scales of groups 0-3 and 4-7, times d.
    FORGE_PPC_INLINE void scales(vf32& s0, vf32& s1) const {
        static const vu8 dupb = {4, 4, 5, 5, 6, 6, 7, 7, 4, 4, 5, 5, 6, 6, 7, 7};
        static const vu8 nibsh = {0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4};
        static const vu16 hsh = {0, 2, 4, 6, 8, 10, 12, 14};
        // Head: d, scales_h (host-order u16), then four bytes of low nibbles.
        const vu8 v = ppc_load(x);
        const vu8 lo = vec_and(vec_sr(vec_perm(v, v, dupb), nibsh), vec_splats((unsigned char)15));
        const vu16 hi = vec_and(vec_sr(vec_splat((vu16)v, 1), hsh), vec_splats((unsigned short)3));
        const vi16 ls = vec_sub(
            (vi16)vec_or((vu16)vec_mergeh(vec_splats((unsigned char)0), lo),
                         vec_sl(hi, vec_splats((unsigned short)4))),
            vec_splats((short)32));
        const vf32 d = ppc_half_bits_to_f32(
            vec_and((vu32)vec_splat((vu16)v, 0), vec_splats(0xFFFFu)));
        const vf32 nz = vec_splats(-0.0f);
        s0 = vec_madd(vec_ctf(vec_unpackh(ls), 0), d, nz);
        s1 = vec_madd(vec_ctf(vec_unpackl(ls), 0), d, nz);
    }
    FORGE_PPC_INLINE const uint8_t* quants(int g) const { return x + 8 + 16 * g; }
};

struct fmt_iq4_nl {  // eight 18-byte blocks
    static constexpr int kBytes = 144;
    const uint8_t* x;
    explicit FORGE_PPC_INLINE fmt_iq4_nl(const uint8_t* p) : x(p) {}
    FORGE_PPC_INLINE void scales(vf32& s0, vf32& s1) const {
        s0 = ppc_half4_to_f32(x, x + 18, x + 36, x + 54);
        s1 = ppc_half4_to_f32(x + 72, x + 90, x + 108, x + 126);
    }
    FORGE_PPC_INLINE const uint8_t* quants(int g) const { return x + 2 + 18 * g; }
};

// ---------------------------------------------------------------------------
// Activations, quantized to Q8_K (same integers as quantize_row_q8_K).
// ---------------------------------------------------------------------------

// 256 elements (n valid, rest zero) -> qs (16-byte aligned); returns d.
static inline float quantize_q8k_block(const float* src, int n, int8_t* qs) {
    alignas(16) float tail[256];
    if (n < 256) {
        std::memcpy(tail, src, (size_t)n * sizeof(float));
        std::memset(tail + n, 0, (size_t)(256 - n) * sizeof(float));
        src = tail;
    }
    vf32 mx[4];
    for (auto& v : mx) v = vec_splats(0.0f);
    for (int j = 0; j < 256; j += 16)
        for (int l = 0; l < 4; ++l) mx[l] = vec_max(mx[l], vec_abs(ppc_load(src + j + 4 * l)));
    vf32 m = vec_max(vec_max(mx[0], mx[1]), vec_max(mx[2], mx[3]));
    m = vec_max(m, vec_sld(m, m, 8));
    m = vec_max(m, vec_sld(m, m, 4));
    // The scale takes the sign of the first element of largest magnitude.
    int at = 0;
    while (at < 256 && !vec_any_eq(vec_abs(ppc_load(src + at)), m)) at += 4;
    float max = 0.0f;
    if (at < 256) {
        float amax = std::fabs(src[at]);
        max = src[at];
        for (int l = 1; l < 4; ++l)
            if (std::fabs(src[at + l]) > amax) {
                amax = std::fabs(src[at + l]);
                max = src[at + l];
            }
    }
    if (max == 0.0f || max != max) {
        std::memset(qs, 0, 256);
        return 0.0f;
    }
    const float iscale = -127.0f / max;
    alignas(16) const float is4[4] = {iscale, iscale, iscale, iscale};
    const vf32 is = vec_ld(0, is4);
    const vf32 nz = vec_splats(-0.0f);
    for (int j = 0; j < 256; j += 16) {
        vi32 v[4];
        for (int l = 0; l < 4; ++l)
            v[l] = vec_cts(vec_round(vec_madd(ppc_load(src + j + 4 * l), is, nz)), 0);
        vec_st(vec_packs(vec_packs(v[0], v[1]), vec_packs(v[2], v[3])), 0, qs + j);
    }
    return 1.0f / iscale;
}


// -bias * (sum of each four consecutive q8), four int32 per 16 elements; used
// as the initial vmsummbm accumulator so that sum(u * q8) + this = sum(w * q8).
static FORGE_PPC_INLINE vi32 bias_of(const int8_t* q, int bias) {
    const vu8 b = vec_splats((unsigned char)bias);
    return vec_sub(vec_splats(0), vec_msum(vec_ld(0, (const signed char*)q), b, vec_splats(0)));
}

// One activation row, for the M == 1 kernels.
struct act_row {
    int nb;
    scratch_vec<int8_t> qs;     // [nb][256]
    scratch_vec<int32_t> bias;  // [nb][16][4] (or [nb][8][4] summed over 32 for NL)
    scratch_vec<int16_t> bsum;  // [nb][16], Q2_K minimums only
    scratch_vec<float> d4;      // [nb][4]: d, replicated

    act_row(const float* a, int K, int kbias, bool nl, bool mins)
        : nb((K + 255) / 256),
          qs((size_t)nb * 256),
          bias(kbias ? (size_t)nb * (nl ? 32 : 64) : 0),
          bsum(mins ? (size_t)nb * 16 : 0),
          d4((size_t)nb * 4) {
        for (int i = 0; i < nb; ++i) {
            int8_t* q = qs.data() + (size_t)i * 256;
            const int n = K - i * 256 < 256 ? K - i * 256 : 256;
            const float d = quantize_q8k_block(a + (size_t)i * 256, n, q);
            for (int l = 0; l < 4; ++l) d4[(size_t)i * 4 + l] = d;
            if (kbias) {
                int32_t* b = bias.data() + (size_t)i * (nl ? 32 : 64);
                for (int j = 0; j < 16; ++j) {
                    const vi32 v = bias_of(q + 16 * j, kbias);
                    if (!nl)
                        vec_st(v, 16 * j, b);
                    else if (j & 1)
                        vec_st(vec_add(v, vec_ld(16 * (j >> 1), b)), 16 * (j >> 1), b);
                    else
                        vec_st(v, 16 * (j >> 1), b);
                }
            }
            if (mins) store_bsums(q, bsum.data() + (size_t)i * 16);
        }
    }

    // Sums of 16 consecutive q8 as int16 (|sum| <= 2032).
    static void store_bsums(const int8_t* q, int16_t* out) {
        vi32 r[16];
        for (int j = 0; j < 16; ++j)
            r[j] = vec_msum(vec_ld(0, (const signed char*)q + 16 * j),
                            vec_splats((unsigned char)1), vec_splats(0));
        const vi16 lo = vec_packs(ppc_reduce4_i32(r[0], r[1], r[2], r[3]),
                                  ppc_reduce4_i32(r[4], r[5], r[6], r[7]));
        const vi16 hi = vec_packs(ppc_reduce4_i32(r[8], r[9], r[10], r[11]),
                                  ppc_reduce4_i32(r[12], r[13], r[14], r[15]));
        vec_st(lo, 0, out);
        vec_st(hi, 16, out);
    }
};

// Two groups of 16 partial sums -> int16. Every true lane value fits (four
// products, |w| <= 62, |q8| <= 127), so the modulo pack is exact.
static FORGE_PPC_INLINE vi16 pack16(vi32 a, vi32 b) { return (vi16)vec_pack((vu32)a, (vu32)b); }

template <typename F, int IB>
static FORGE_PPC_INLINE vi32 row_group(const F& f, const int8_t* q, const int32_t* bias, vi32 acc) {
    group32 g;
    f.template get<IB>(g);
    vi8 q0 = vec_ld(32 * IB, (const signed char*)q);
    vi8 q1 = vec_ld(32 * IB + 16, (const signed char*)q);
    vi32 p0 = vec_splats(0), p1 = p0;
    if (F::kMasked) {
        q0 = vec_sub(vec_xor(q0, (vi8)g.m0), (vi8)g.m0);
        q1 = vec_sub(vec_xor(q1, (vi8)g.m1), (vi8)g.m1);
    } else if (F::kBias) {
        p0 = vec_ld(32 * IB, bias);
        p1 = vec_ld(32 * IB + 16, bias);
    }
    p0 = vec_msum(q0, g.u0, p0);
    p1 = vec_msum(q1, g.u1, p1);
    return vec_msum(pack16(p0, p1), g.sc, acc);
}

// One weight row x one activation row.
template <typename F>
static float lb_row_int(const uint8_t* row, const act_row& a, int /*groups*/) {
    const int pf = ppc_pf_bytes();
    vf32 acc = vec_splats(0.0f);
    const vf32 nz = vec_splats(-0.0f);
    for (int i = 0; i < a.nb; ++i) {
        const uint8_t* x = row + (size_t)i * F::kBytes;
        if (pf) ppc_dcbt_span<F::kBytes>(x + pf);
        const F f(x);
        const int8_t* q = a.qs.data() + (size_t)i * 256;
        const int32_t* b = F::kBias ? a.bias.data() + (size_t)i * 64 : nullptr;
        vi32 s = vec_splats(0);
        s = row_group<F, 0>(f, q, b, s);
        s = row_group<F, 1>(f, q, b, s);
        s = row_group<F, 2>(f, q, b, s);
        s = row_group<F, 3>(f, q, b, s);
        s = row_group<F, 4>(f, q, b, s);
        s = row_group<F, 5>(f, q, b, s);
        s = row_group<F, 6>(f, q, b, s);
        s = row_group<F, 7>(f, q, b, s);
        const vf32 da = vec_ld(0, a.d4.data() + (size_t)i * 4);
        vf32 v = vec_madd(vec_ctf(s, F::kShift), f.d(), nz);
        if constexpr (F::kMins) {
            vi16 m0, m1;
            f.mins(m0, m1);
            const int16_t* bs = a.bsum.data() + (size_t)i * 16;
            const vi32 ms = vec_msum(m1, vec_ld(16, bs), vec_msum(m0, vec_ld(0, bs), vec_splats(0)));
            v = vec_nmsub(vec_ctf(ms, 0), f.dmin(), v);
        }
        acc = vec_madd(v, da, acc);
    }
    return ppc_hsum_f32(acc);
}

template <typename F>
static FORGE_PPC_INLINE vi32 nl_group(const F& f, int g, const int8_t* q, const int32_t* bias) {
    vu8 u0, u1;
    nl_get(f.quants(g), u0, u1);
    const vi32 p = vec_msum(vec_ld(32 * g, (const signed char*)q), u0, vec_ld(16 * g, bias));
    return vec_msum(vec_ld(32 * g + 16, (const signed char*)q), u1, p);
}

// groups = 32-element groups in the row. IQ4_NL rows may end inside a 256-block
// (18-byte blocks); the part past the end is replaced by zeros.
template <typename F>
static float lb_row_nl(const uint8_t* row, const act_row& a, int groups) {
    const int pf = ppc_pf_bytes();
    vf32 acc = vec_splats(0.0f);
    const vf32 nz = vec_splats(-0.0f);
    alignas(16) uint8_t tail[F::kBytes];
    for (int i = 0; i < a.nb; ++i) {
        const uint8_t* x = row + (size_t)i * F::kBytes;
        if (pf) ppc_dcbt_span<F::kBytes>(x + pf);
        const int left = groups - 8 * i;
        if (left < 8) {
            std::memset(tail, 0, sizeof(tail));
            std::memcpy(tail, x, (size_t)left * F::kBytes / 8);
            x = tail;
        }
        const F f(x);
        const int8_t* q = a.qs.data() + (size_t)i * 256;
        const int32_t* b = a.bias.data() + (size_t)i * 32;
        const vi32 s0 = ppc_reduce4_i32(nl_group(f, 0, q, b), nl_group(f, 1, q, b),
                                        nl_group(f, 2, q, b), nl_group(f, 3, q, b));
        const vi32 s1 = ppc_reduce4_i32(nl_group(f, 4, q, b), nl_group(f, 5, q, b),
                                        nl_group(f, 6, q, b), nl_group(f, 7, q, b));
        vf32 d0, d1;
        f.scales(d0, d1);
        const vf32 v = vec_madd(vec_ctf(s1, 0), d1, vec_madd(vec_ctf(s0, 0), d0, nz));
        acc = vec_madd(v, vec_ld(0, a.d4.data() + (size_t)i * 4), acc);
    }
    return ppc_hsum_f32(acc);
}

// ---------------------------------------------------------------------------
// Prefill (M > 1): expanded weight blocks x four activation rows.
// ---------------------------------------------------------------------------

// Activation rows in groups of four, one group's share of a 256-block
// contiguous: per 32 elements, q8 of the four rows (4 x 32 bytes) followed by
// their bias vectors (4 x 32 bytes).
struct act_rows4 {
    static constexpr int kStride = 8 * 256;
    int nb, ng;                 // blocks per row, groups of four rows
    scratch_vec<int8_t> qb;     // [ng][nb][kStride]
    scratch_vec<float> d;       // [ng][nb][4]
    scratch_vec<int16_t> bsum;  // [ng][nb][4][16], Q2_K only

    act_rows4(const float* a, int M, int K, int bias, bool mins)
        : nb((K + 255) / 256),
          ng((M + 3) / 4),
          qb((size_t)ng * nb * kStride),
          d((size_t)ng * nb * 4),
          bsum(mins ? (size_t)ng * nb * 64 : 0) {
        cpu::parallel_for_chunks(ng, 1, [&](int g0, int g1) {
            alignas(16) int8_t q[256];
            for (int g = g0; g < g1; ++g)
                for (int r = 0; r < 4; ++r)
                    for (int i = 0; i < nb; ++i) {
                        const size_t at = (size_t)g * nb + i;
                        const int m = 4 * g + r;
                        const int n = K - i * 256 < 256 ? K - i * 256 : 256;
                        if (m < M) {
                            d[at * 4 + r] =
                                quantize_q8k_block(a + (size_t)m * K + (size_t)i * 256, n, q);
                        } else {  // padding row
                            d[at * 4 + r] = 0.0f;
                            std::memset(q, 0, sizeof(q));
                        }
                        int8_t* dst = qb.data() + at * kStride;
                        for (int j = 0; j < 16; ++j) {
                            const int off = 256 * (j >> 1) + 32 * r + 16 * (j & 1);
                            vec_st(vec_ld(16 * j, (const signed char*)q), off, (signed char*)dst);
                            vec_st((vi8)bias_of(q + 16 * j, bias), off + 128, (signed char*)dst);
                        }
                        if (mins) act_row::store_bsums(q, bsum.data() + at * 64 + 16 * r);
                    }
        });
    }
};

// GCC 14 crashes (internal compiler error) on vec_ld / vec_st of an array member
// inside a template on 32-bit PowerPC. Passing the array through a function
// first avoids it and compiles to the same code.
template <typename T>
static FORGE_PPC_INLINE T* lb_ptr(T* p) {
    return p;
}

struct wblock_int {
    alignas(16) uint8_t u[256];
    alignas(16) int16_t sc[8][8];
    alignas(16) float d[4];
    alignas(16) float dmin[4];
    alignas(16) int16_t mn[16];
};

struct wblock_nl {
    alignas(16) uint8_t u[256];
    alignas(16) float sc[8][4];
};

// The bias the expanded bytes carry (sign-masked weights are stored as w + 64).
template <typename F>
struct stored_bias {
    static constexpr int value = F::kMasked ? 64 : F::kBias;
};

template <typename F, int IB>
static FORGE_PPC_INLINE void expand_group(const F& f, wblock_int& w) {
    group32 g;
    f.template get<IB>(g);
    if (F::kMasked) {
        const vu8 b = vec_splats((unsigned char)64);
        g.u0 = vec_add(vec_sub(vec_xor(g.u0, g.m0), g.m0), b);
        g.u1 = vec_add(vec_sub(vec_xor(g.u1, g.m1), g.m1), b);
    }
    vec_st(g.u0, 32 * IB, lb_ptr(w.u));
    vec_st(g.u1, 32 * IB + 16, lb_ptr(w.u));
    vec_st(g.sc, 0, lb_ptr(w.sc[IB]));
}

template <typename F>
static void expand_int(const uint8_t* x, wblock_int& w) {
    const F f(x);
    expand_group<F, 0>(f, w);
    expand_group<F, 1>(f, w);
    expand_group<F, 2>(f, w);
    expand_group<F, 3>(f, w);
    expand_group<F, 4>(f, w);
    expand_group<F, 5>(f, w);
    expand_group<F, 6>(f, w);
    expand_group<F, 7>(f, w);
    // 2^-kShift is folded in by vec_ctf.
    vec_st(f.d(), 0, lb_ptr(w.d));
    if constexpr (F::kMins) {
        vi16 a, b;
        f.mins(a, b);
        vec_st(a, 0, lb_ptr(w.mn));
        vec_st(b, 16, lb_ptr(w.mn));
        vec_st(f.dmin(), 0, lb_ptr(w.dmin));
    }
}

template <typename F>
static void expand_nl(const uint8_t* x, wblock_nl& w) {
    const F f(x);
    for (int g = 0; g < 8; ++g) {
        vu8 u0, u1;
        nl_get(f.quants(g), u0, u1);
        vec_st(u0, 32 * g, lb_ptr(w.u));
        vec_st(u1, 32 * g + 16, lb_ptr(w.u));
    }
    vf32 s[2];
    f.scales(s[0], s[1]);
    for (int h = 0; h < 2; ++h) {
        vec_st(vec_splat(s[h], 0), 0, lb_ptr(w.sc[4 * h]));
        vec_st(vec_splat(s[h], 1), 0, lb_ptr(w.sc[4 * h + 1]));
        vec_st(vec_splat(s[h], 2), 0, lb_ptr(w.sc[4 * h + 2]));
        vec_st(vec_splat(s[h], 3), 0, lb_ptr(w.sc[4 * h + 3]));
    }
}

// Block value of one expanded weight block with four activation rows, one row
// per lane, before the activation scale.
template <int SHIFT, bool MINS>
static FORGE_PPC_INLINE vf32 block_x4_int(const wblock_int& w, const int8_t* a, const int16_t* bs) {
    vi32 s0 = vec_splats(0), s1 = s0, s2 = s0, s3 = s0;
    const signed char* p = (const signed char*)a;
    const uint8_t* u = w.u;
    const int16_t* sc = w.sc[0];
    for (int ib = 0; ib < 8; ++ib, p += 256, u += 32, sc += 8) {
        const vu8 u0 = vec_ld(0, u), u1 = vec_ld(16, u);
        const vi16 k = vec_ld(0, sc);
#    define FORGE_LB_ROW(S, R)                                                                     \
        S = vec_msum(pack16(vec_msum(vec_ld(32 * R, p), u0, (vi32)vec_ld(128 + 32 * R, p)),        \
                            vec_msum(vec_ld(32 * R + 16, p), u1, (vi32)vec_ld(144 + 32 * R, p))),  \
                     k, S);
        FORGE_LB_ROW(s0, 0)
        FORGE_LB_ROW(s1, 1)
        FORGE_LB_ROW(s2, 2)
        FORGE_LB_ROW(s3, 3)
#    undef FORGE_LB_ROW
    }
    vf32 v = vec_madd(vec_ctf(ppc_reduce4_i32(s0, s1, s2, s3), SHIFT), vec_ld(0, lb_ptr(w.d)),
                      vec_splats(-0.0f));
    if (MINS) {
        const vi16 m0 = vec_ld(0, lb_ptr(w.mn)), m1 = vec_ld(16, lb_ptr(w.mn));
        vi32 r[4];
        for (int i = 0; i < 4; ++i)
            r[i] = vec_msum(m1, vec_ld(32 * i + 16, bs),
                            vec_msum(m0, vec_ld(32 * i, bs), vec_splats(0)));
        v = vec_nmsub(vec_ctf(ppc_reduce4_i32(r[0], r[1], r[2], r[3]), 0), vec_ld(0, lb_ptr(w.dmin)), v);
    }
    return v;
}

static FORGE_PPC_INLINE vf32 block_x4_nl(const wblock_nl& w, const int8_t* a) {
    vf32 v = vec_splats(0.0f);
    const signed char* p = (const signed char*)a;
    const uint8_t* u = w.u;
    const float* sc = w.sc[0];
    for (int g = 0; g < 8; ++g, p += 256, u += 32, sc += 4) {
        const vu8 u0 = vec_ld(0, u), u1 = vec_ld(16, u);
        vi32 s[4];
#    define FORGE_LB_ROW(R)                                                              \
        s[R] = vec_msum(vec_ld(32 * R + 16, p), u1,                                      \
                        vec_msum(vec_ld(32 * R, p), u0,                                  \
                                 vec_add((vi32)vec_ld(128 + 32 * R, p),                  \
                                         (vi32)vec_ld(144 + 32 * R, p))));
        FORGE_LB_ROW(0)
        FORGE_LB_ROW(1)
        FORGE_LB_ROW(2)
        FORGE_LB_ROW(3)
#    undef FORGE_LB_ROW
        v = vec_madd(vec_ctf(ppc_reduce4_i32(s[0], s[1], s[2], s[3]), 0), vec_ld(0, sc), v);
    }
    return v;
}

// Shared tile loop. Expand(row pointer, block index, WB&), Kernel(WB, act
// block, bsums) -> value for four rows.
template <typename WB, typename Expand, typename Kernel>
static void lb_tiled(const act_rows4& a, float* out, int M, int N, Expand&& expand,
                     Kernel&& kernel) {
    const int nb = a.nb, NT = g_ppc_lb_nt, GT = g_ppc_lb_mt / 4;
    cpu::parallel_for_chunks(N, NT, [&](int n0, int n1) {
        scratch_vec<uint8_t> wmem((size_t)NT * sizeof(WB));
        WB* wb = reinterpret_cast<WB*>(wmem.data());
        scratch_vec<float> accmem((size_t)GT * NT * 4);
        for (int g0 = 0; g0 < a.ng; g0 += GT) {
            const int gn = a.ng - g0 < GT ? a.ng - g0 : GT;
            for (int nt = n0; nt < n1; nt += NT) {
                const int nn = n1 - nt < NT ? n1 - nt : NT;
                float* acc = accmem.data();
                std::memset(acc, 0, (size_t)gn * nn * 4 * sizeof(float));
                for (int i = 0; i < nb; ++i) {
                    for (int n = 0; n < nn; ++n) expand(nt + n, i, wb[n]);
                    for (int g = 0; g < gn; ++g) {
                        const size_t at = (size_t)(g0 + g) * nb + i;
                        const int8_t* q = a.qb.data() + at * act_rows4::kStride;
                        const int16_t* bs = a.bsum.empty() ? nullptr : a.bsum.data() + at * 64;
                        const vf32 da = vec_ld(0, a.d.data() + at * 4);
                        float* ac = acc + (size_t)g * nn * 4;
                        for (int n = 0; n < nn; ++n, ac += 4)
                            vec_st(vec_madd(kernel(wb[n], q, bs), da, vec_ld(0, ac)), 0, ac);
                    }
                }
                for (int g = 0; g < gn; ++g)
                    for (int r = 0; r < 4 && 4 * (g0 + g) + r < M; ++r)
                        for (int n = 0; n < nn; ++n)
                            out[(size_t)(4 * (g0 + g) + r) * N + nt + n] =
                                acc[((size_t)g * nn + n) * 4 + r];
            }
        }
    });
}

using row_fn = float (*)(const uint8_t*, const act_row&, int);

struct format {
    int bias;    // for act_row
    bool nl, mins;
    row_fn row;
    void (*tiled)(const float*, const uint8_t*, float*, int, int, int);
};

template <typename F>
static void lb_gemm_int(const float* a, const uint8_t* w, float* out, int M, int K, int N) {
    const act_rows4 act(a, M, K, stored_bias<F>::value, F::kMins);
    const size_t row_bytes = (size_t)act.nb * F::kBytes;
    lb_tiled<wblock_int>(
        act, out, M, N,
        [&](int n, int i, wblock_int& b) {
            const uint8_t* x = w + (size_t)n * row_bytes + (size_t)i * F::kBytes;
            ppc_dcbt_span<F::kBytes>(x + 2 * F::kBytes);
            expand_int<F>(x, b);
        },
        [](const wblock_int& b, const int8_t* q, const int16_t* bs) FORGE_PPC_NOSCHED {
            return block_x4_int<F::kShift, F::kMins>(b, q, bs);
        });
}

template <typename F>
static void lb_gemm_nl(const float* a, const uint8_t* w, float* out, int M, int K, int N) {
    const act_rows4 act(a, M, K, 128, false);
    const size_t row_bytes = (size_t)((K + 31) / 32) * (F::kBytes / 8);
    lb_tiled<wblock_nl>(
        act, out, M, N,
        [&](int n, int i, wblock_nl& b) {
            const uint8_t* x = w + (size_t)n * row_bytes + (size_t)i * F::kBytes;
            ppc_dcbt_span<F::kBytes>(x + 2 * F::kBytes);
            const size_t left = row_bytes - (size_t)i * F::kBytes;
            alignas(16) uint8_t tail[F::kBytes];
            if (left < (size_t)F::kBytes) {
                std::memset(tail, 0, sizeof(tail));
                std::memcpy(tail, x, left);
                x = tail;
            }
            expand_nl<F>(x, b);
        },
        [](const wblock_nl& b, const int8_t* q, const int16_t*) FORGE_PPC_NOSCHED {
            return block_x4_nl(b, q);
        });
}

template <typename F>
inline constexpr format int_format = {F::kBias, false, F::kMins, lb_row_int<F>, lb_gemm_int<F>};
template <typename F>
inline constexpr format nl_format = {128, true, false, lb_row_nl<F>, lb_gemm_nl<F>};

// nullptr when there is no kernel here for dt (or FORGE_PPC_LOWBIT=0).
static inline const format* find(DataType dt) {
    if (!g_ppc_lowbit) return nullptr;
    switch (dt) {
        case DataType::IQ1_S: return &int_format<fmt_iq1_s>;
        case DataType::IQ1_M: return &int_format<fmt_iq1_m>;
        case DataType::IQ2_XXS: return &int_format<fmt_iq2_xxs>;
        case DataType::IQ2_XS: return &int_format<fmt_iq2_xs>;
        case DataType::IQ2_S: return &int_format<fmt_iq2_s>;
        case DataType::IQ3_XXS: return &int_format<fmt_iq3_xxs>;
        case DataType::IQ3_S: return &int_format<fmt_iq3_s>;
        case DataType::Q2_K: return &int_format<fmt_q2_K>;
        case DataType::Q3_K: return &int_format<fmt_q3_K>;
        case DataType::IQ4_NL: return &nl_format<fmt_iq4_nl>;
        case DataType::IQ4_XS: return &nl_format<fmt_iq4_xs>;
        default: return nullptr;
    }
}

}  // namespace lowbit

// out[M, N] = a[M, K] * w[N, K]^T. Returns false if dt has no kernel here.
static inline bool gemm_lowbit(DataType dt, const float* a, const uint8_t* w, float* out, int M,
                               int K, int N) {
    const lowbit::format* f = lowbit::find(dt);
    if (!f) return false;
    if (M > 1) {
        f->tiled(a, w, out, M, K, N);
        return true;
    }
    const lowbit::act_row act(a, K, f->bias, f->nl, f->mins);
    const size_t row_bytes =
        (size_t)((K + dtype_block_elements(dt) - 1) / dtype_block_elements(dt)) *
        dtype_block_size(dt);
    cpu::parallel_for_chunks(N, 4, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n)
            out[n] = f->row(w + (size_t)n * row_bytes, act, (K + 31) / 32);
    });
    return true;
}

// MoE decode: input row p (or the single shared row when shared) times each of
// the n_w equally shaped weights, out[n_w, N], in one parallel region.
static inline bool gemv_lowbit_multi(DataType dt, const float* in, bool shared,
                                     const uint8_t* const* w, int n_w, float* out, int K, int N) {
    const lowbit::format* f = lowbit::find(dt);
    if (!f) return false;
    std::vector<lowbit::act_row> act;
    act.reserve(shared ? 1 : n_w);
    for (int p = 0; p < (shared ? 1 : n_w); ++p)
        act.emplace_back(in + (size_t)p * K, K, f->bias, f->nl, f->mins);
    const size_t row_bytes =
        (size_t)((K + dtype_block_elements(dt) - 1) / dtype_block_elements(dt)) *
        dtype_block_size(dt);
    cpu::parallel_for_chunks(n_w * N, 4, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            const int p = i / N;
            out[i] = f->row(w[p] + (size_t)(i % N) * row_bytes, act[shared ? 0 : p],
                            (K + 31) / 32);
        }
    });
    return true;
}

}  // namespace cpu
}  // namespace forge
#endif
