#pragma once
// Table-lookup matmul for the TERNARY layout (common/ternary.h) on big-endian
// AltiVec (G4/G5).
//
// The input is quantized to -127..127, one scale per 512 columns (the
// Hadamard block of the models this serves, so its values are alike in size).
// For each three columns a 27-entry table holds x0*a + x1*b + x2*c + 384 for
// a, b, c in -1..1, split into a low 7-bit and a high 3-bit byte. One vperm
// pair then does 48 multiply-adds. Sums per group of 128 columns are exact.
//
// The byte sums are widened without vmrg: adding P and P rotated by one byte
// as halfwords gives S1 = 256*E + O and S2 = E + 256*O(previous lane), from
// which both sums of byte lanes, E (even) and O (odd), follow modulo 2^16.
// That splits the work evenly between the 970's VPERM and VALU units.

#include "ppc_simd.h"

#if defined(USE_ALTIVEC) && !defined(__LITTLE_ENDIAN__)
#    define FORGE_PPC_TERNARY_KERNELS 1

#    include <cstring>

#    include "../../common/quant_helpers.h"
#    include "../../common/ternary.h"
#    include "cpu/common/thread_pool.h"

namespace forge {
namespace cpu {
namespace tern {

using namespace forge::ternary;
using vu8 = __vector unsigned char;
using vi16 = __vector signed short;
using vu16 = __vector unsigned short;
using vi32 = __vector signed int;
using vu32 = __vector unsigned int;
using vf32 = __vector float;

constexpr int kBias = 384;                      // makes every table entry >= 3
constexpr int kTabBytes = 64;                   // low bytes [32], high bytes [32]
constexpr int kTileTab = kTileGroups * kCodes * kTabBytes;  // 11008 bytes, stays in L1
constexpr int kActStride = 144;                 // 128 columns padded to six 24-column rounds

// Digit (-1..1) of each table index, per weight position; unused indexes get 0.
struct alignas(16) Digits {
    int16_t d[3][32];
};
constexpr Digits make_digits() {
    Digits t{};
    for (int c = 0; c < 27; ++c) {
        t.d[0][c] = static_cast<int16_t>(c % 3 - 1);
        t.d[1][c] = static_cast<int16_t>(c / 3 % 3 - 1);
        t.d[2][c] = static_cast<int16_t>(c / 9 - 1);
    }
    return t;
}
inline constexpr Digits kDigits = make_digits();

// 512 floats -> four padded groups of int16 in -127..127; returns the scale.
static FORGE_PPC_INLINE vf32 quantize_tile(const float* x, int16_t* q) {
    vf32 mx = vec_splats(0.0f);
    for (int i = 0; i < kTileCols; i += 8)
        mx = vec_max(mx, vec_max(vec_abs(ppc_load(x + i)), vec_abs(ppc_load(x + i + 4))));
    mx = vec_max(mx, vec_sld(mx, mx, 8));
    mx = vec_max(mx, vec_sld(mx, mx, 4));
    mx = vec_max(mx, vec_splats(1e-30f));  // all-zero tile
    const vf32 nz = vec_splats(-0.0f);
    const vf32 inv = ppc_div(vec_splats(127.0f), mx);
    for (int g = 0; g < kTileGroups; ++g, x += kGroupCols, q += kActStride) {
        for (int i = 0; i < kGroupCols; i += 8) {
            const vi32 a = vec_cts(vec_round(vec_madd(ppc_load(x + i), inv, nz)), 0);
            const vi32 b = vec_cts(vec_round(vec_madd(ppc_load(x + i + 4), inv, nz)), 0);
            vec_st(vec_packs(a, b), 2 * i, q);
        }
        vec_st(vec_splats((signed short)0), 2 * kGroupCols, q);
        vec_st(vec_splats((signed short)0), 2 * kGroupCols + 16, q);
    }
    return vec_madd(mx, vec_splats(1.0f / 127.0f), nz);
}

static FORGE_PPC_INLINE void build_one(vi16 x0, vi16 x1, vi16 x2, uint8_t* t) {
    const vi16 bias = vec_splats((signed short)kBias);
    vu16 u[4];
    for (int i = 0; i < 4; ++i) {
        const vi16 d0 = vec_ld(16 * i, kDigits.d[0]), d1 = vec_ld(16 * i, kDigits.d[1]),
                   d2 = vec_ld(16 * i, kDigits.d[2]);
        u[i] = (vu16)vec_mladd(d0, x0, vec_mladd(d1, x1, vec_mladd(d2, x2, bias)));
    }
    const vu8 m = vec_splats((unsigned char)127);
    const vu16 s7 = vec_splats((unsigned short)7);
    vec_st(vec_and(vec_pack(u[0], u[1]), m), 0, t);
    vec_st(vec_and(vec_pack(u[2], u[3]), m), 16, t);
    vec_st(vec_pack(vec_sr(u[0], s7), vec_sr(u[1], s7)), 32, t);
    vec_st(vec_pack(vec_sr(u[2], s7), vec_sr(u[3], s7)), 48, t);
}

static inline void build_tables(const int16_t* q, uint8_t* t) {
    for (int g = 0; g < kTileGroups; ++g, q += kActStride) {
        for (int r = 0; r < 6; ++r) {
            const vi16 a = vec_ld(48 * r, q), b = vec_ld(48 * r + 16, q), c = vec_ld(48 * r + 32, q);
            build_one(vec_splat(a, 0), vec_splat(a, 1), vec_splat(a, 2), t);
            build_one(vec_splat(a, 3), vec_splat(a, 4), vec_splat(a, 5), t + 64);
            build_one(vec_splat(a, 6), vec_splat(a, 7), vec_splat(b, 0), t + 128);
            if (r == 5) {  // codes 40..42; the last one is two weights and padding
                t += 192;
                break;
            }
            build_one(vec_splat(b, 1), vec_splat(b, 2), vec_splat(b, 3), t + 192);
            build_one(vec_splat(b, 4), vec_splat(b, 5), vec_splat(b, 6), t + 256);
            build_one(vec_splat(b, 7), vec_splat(c, 0), vec_splat(c, 1), t + 320);
            build_one(vec_splat(c, 2), vec_splat(c, 3), vec_splat(c, 4), t + 384);
            build_one(vec_splat(c, 5), vec_splat(c, 6), vec_splat(c, 7), t + 448);
            t += 512;
        }
    }
}

struct Sums {
    vu16 s1, s2;  // low bytes: 256*E + O, E + 256*O(previous lane)
    vu8 h;        // high bytes; 43 * 5 < 256
};

// The four quarters of a table (low 0-15, 16-31, high 0-15, 16-31) through
// four base pointers and shared index registers, so that no address is
// computed in the loop: opaque to GCC, which would otherwise rebuild offsets
// with an li before most loads.
struct TabPtr {
    const uint8_t *l0, *l1, *h0, *h1;
};
static FORGE_PPC_INLINE long opaque(long v) {
    __asm__("" : "+r"(v));
    return v;
}
static FORGE_PPC_INLINE const uint8_t* opaque(const uint8_t* v) {
    __asm__("" : "+b"(v));
    return v;
}

static FORGE_PPC_INLINE void add_low(Sums& s, vu8 p) {
    s.s1 = vec_add(s.s1, (vu16)p);
    s.s2 = vec_add(s.s2, (vu16)vec_sld(p, p, 15));
}

static FORGE_PPC_INLINE void look1(Sums& s, vu8 i, const TabPtr& t, long oi) {
    add_low(s, vec_perm(vec_ld(oi, t.l0), vec_ld(oi, t.l1), i));
    s.h = vec_add(s.h, vec_perm(vec_ld(oi, t.h0), vec_ld(oi, t.h1), i));
}

// Codes i and j with their tables. Two 7-bit entries fit a byte.
static FORGE_PPC_INLINE void look2(Sums& s, vu8 i, vu8 j, const TabPtr& t, long oi, long oj) {
    add_low(s, vec_add(vec_perm(vec_ld(oi, t.l0), vec_ld(oi, t.l1), i),
                       vec_perm(vec_ld(oj, t.l0), vec_ld(oj, t.l1), j)));
    s.h = vec_add(s.h, vec_perm(vec_ld(oi, t.h0), vec_ld(oi, t.h1), i));
    s.h = vec_add(s.h, vec_perm(vec_ld(oj, t.h0), vec_ld(oj, t.h1), j));
}

// y[16] += dx * (one strip of one tile) * x
static FORGE_PPC_INLINE void strip(const uint8_t* w, const uint8_t* t, float* y, vf32 dx, int pf) {
    // vsr (whole register, VPERM unit) instead of vsrb: the bits that enter a
    // byte from its neighbour are masked by vsel or ignored by vperm.
    const vu8 n2 = vec_splats((unsigned char)2), n3 = vec_splats((unsigned char)3),
              n4 = vec_splats((unsigned char)4), n5 = vec_splats((unsigned char)5);
    const vu8 m18 = vec_splats((unsigned char)0x18), m08 = vec_splats((unsigned char)0x08),
              m10 = vec_splats((unsigned char)0x10);
    vf32 y0 = vec_splats(0.0f), y1 = y0, y2 = y0, y3 = y0;
    const long o1 = opaque(64l), o2 = opaque(128l), o3 = opaque(192l), o4 = opaque(256l),
               o5 = opaque(320l), o6 = opaque(384l), o7 = opaque(448l);
    TabPtr tp = {opaque(t), opaque(t + 16), opaque(t + 32), opaque(t + 48)};
    auto advance = [&](int codes) __attribute__((always_inline)) {
        tp.l0 += codes * kTabBytes;
        tp.l1 += codes * kTabBytes;
        tp.h0 += codes * kTabBytes;
        tp.h1 += codes * kTabBytes;
    };
    for (int g = 0; g < kTileGroups; ++g, w += kGroupBytes) {
        if (pf) {
            __builtin_prefetch(w + pf);
            __builtin_prefetch(w + pf + 128);
            __builtin_prefetch(w + pf + 256);
            __builtin_prefetch(w + pf + 384);
        }
        Sums s = {vec_splats((unsigned short)0), vec_splats((unsigned short)0),
                  vec_splats((unsigned char)0)};
        const uint8_t* v = w;
        for (int b = 0; b < 5; ++b, v += 80, advance(8)) {
            const vu8 v0 = vec_ld(0, v), v1 = vec_ld(16, v), v2 = vec_ld(32, v),
                      v3 = vec_ld(48, v), v4 = vec_ld(64, v);
            look2(s, v0, v1, tp, 0, o1);
            look2(s, v2, v3, tp, o2, o3);
            const vu8 c5 = vec_sel(vec_srl(v0, n5), vec_srl(v1, n2), m18);
            const vu8 c6 = vec_sel(vec_srl(v2, n5), vec_srl(v3, n2), m18);
            const vu8 c7 = vec_sel(vec_sel(vec_srl(v4, n5), vec_srl(v1, n4), m08),
                                   vec_srl(v3, n3), m10);
            look2(s, v4, c5, tp, o4, o5);
            look2(s, c6, c7, tp, o6, o7);
        }
        {
            const vu8 v0 = vec_ld(0, v), v1 = vec_ld(16, v);
            look2(s, v0, v1, tp, 0, o1);
            look1(s, vec_sel(vec_srl(v0, n5), vec_srl(v1, n2), m18), tp, o2);
            advance(3);
        }
        const vu16 prev = vec_and((vu16)vec_sld(s.s1, s.s1, 15), vec_splats((unsigned short)0xFF00));
        const vu16 e = vec_sub(s.s2, prev);
        const vu16 o = vec_sub(s.s1, vec_sl(e, vec_splats((unsigned short)8)));
        const vu8 c128 = vec_splats((unsigned char)128);
        const vu16 bias = vec_splats((unsigned short)(kCodes * kBias));
        const vi16 re = (vi16)vec_sub(vec_add(e, vec_mule(s.h, c128)), bias);
        const vi16 ro = (vi16)vec_sub(vec_add(o, vec_mulo(s.h, c128)), bias);
        // fp16 -> fp32 for normal scales, eight at a time.
        const vu16 h0 = vec_ld(kCodeBytes, (const unsigned short*)w),
                   h1 = vec_ld(kCodeBytes + 16, (const unsigned short*)w);
        const vu16 k3 = vec_splats((unsigned short)3), k13 = vec_splats((unsigned short)13),
                   ex = vec_splats((unsigned short)(112 << 7));
        const vu16 a0 = vec_add(vec_sr(h0, k3), ex), b0 = vec_sl(h0, k13);
        const vu16 a1 = vec_add(vec_sr(h1, k3), ex), b1 = vec_sl(h1, k13);
        y0 = vec_madd(vec_ctf(vec_unpackh(re), 0), (vf32)vec_mergeh(a0, b0), y0);
        y1 = vec_madd(vec_ctf(vec_unpackl(re), 0), (vf32)vec_mergel(a0, b0), y1);
        y2 = vec_madd(vec_ctf(vec_unpackh(ro), 0), (vf32)vec_mergeh(a1, b1), y2);
        y3 = vec_madd(vec_ctf(vec_unpackl(ro), 0), (vf32)vec_mergel(a1, b1), y3);
    }
    vec_st(vec_madd(y0, dx, vec_ld(0, y)), 0, y);
    vec_st(vec_madd(y1, dx, vec_ld(16, y)), 16, y);
    vec_st(vec_madd(y2, dx, vec_ld(32, y)), 32, y);
    vec_st(vec_madd(y3, dx, vec_ld(48, y)), 48, y);
}

// y[16 * strips] += tile * x for consecutive strips of one tile.
static __attribute__((noinline)) FORGE_PPC_NOSCHED void run_strips(const uint8_t* w0, int64_t K, int64_t s0,
                                                 int64_t s1, int64_t tile, const uint8_t* tab,
                                                 float* y, vf32 dx, int pf) {
    for (int64_t s = s0; s < s1;) {
        const uint8_t* w = w0 + offset(s, tile, K);
        const int64_t e = s - s % kPanelStrips + kPanelStrips;
        for (const int64_t stop = e < s1 ? e : s1; s < stop; ++s, w += kTileBytes, y += kStripRows)
            strip(w, tab, y, dx, pf);
    }
}

}  // namespace tern

// out[M, N] = a[M, K] * w[N, K]^T for a TERNARY weight.
static inline void gemm_ternary(const float* a, const uint8_t* w, float* out, int M, int K, int N) {
    using namespace tern;
    const int64_t tiles = K / kTileCols;
    // Prefill reads each block of weights (237 KB per tile) from memory once
    // for up to kRows rows; it stays in L2 with their outputs.
    constexpr int kRows = 16;
    const int64_t block = M > 1 ? 128 : 256;
    float* y = out;
    scratch_vec<float> tmp;
    if (reinterpret_cast<uintptr_t>(out) & 15) {
        tmp.resize(static_cast<size_t>(M) * N);
        y = tmp.data();
    }
    const int pf = ppc_pf_bytes();
    cpu::parallel_for_chunks(N / kStripRows, 1, [&](int c0, int c1) {
        alignas(128) uint8_t tab[kTileTab];
        alignas(16) int16_t q[kTileGroups * kActStride];
        for (int m0 = 0; m0 < M; m0 += kRows) {
            const int m1 = m0 + kRows < M ? m0 + kRows : M;
            for (int64_t s0 = c0; s0 < c1; s0 += block) {
                const int64_t s1 = s0 + block < c1 ? s0 + block : c1;
                for (int m = m0; m < m1; ++m)
                    std::memset(y + static_cast<size_t>(m) * N + s0 * kStripRows, 0,
                                static_cast<size_t>(s1 - s0) * kStripRows * sizeof(float));
                for (int64_t t = 0; t < tiles; ++t) {
                    for (int m = m0; m < m1; ++m) {
                        const vf32 dx =
                            quantize_tile(a + static_cast<size_t>(m) * K + t * kTileCols, q);
                        build_tables(q, tab);
                        run_strips(w, K, s0, s1, t, tab,
                                   y + static_cast<size_t>(m) * N + s0 * kStripRows, dx,
                                   m == m0 ? pf : 0);
                    }
                }
            }
        }
    });
    if (y != out) std::memcpy(out, y, static_cast<size_t>(M) * N * sizeof(float));
}

}  // namespace cpu
}  // namespace forge
#endif
