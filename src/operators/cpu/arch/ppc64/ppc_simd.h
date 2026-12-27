#pragma once
// PowerPC SIMD portability layer for the arch/ppc64 kernels.
//
// The kernels are written against the AltiVec (VMX) intrinsics, which every
// SIMD PowerPC has: G4/G5 and POWER6 (AltiVec only), POWER7+ (VSX, a superset).
// The few operations that differ are wrapped here:
//
//   ppc_load(p)      unaligned 16-byte load  (VSX: lxvw4x; AltiVec: lvsl/vperm)
//   ppc_store(v, p)  unaligned 16-byte store (VSX: stxvw4x; AltiVec: stvx when
//                    aligned, else a plain 16-byte copy)
//   ppc_div(a, b)    float division (VSX: xvdivsp; AltiVec: reciprocal estimate
//                    refined by Newton-Raphson; b must be a normal float)
//
// USE_VSX builds also define USE_ALTIVEC (set here if a caller passed only
// USE_VSX), so code guarded by USE_ALTIVEC covers both.
//
// AltiVec's lvx/stvx ignore the low four address bits instead of faulting, so
// never use vec_ld/vec_st on data that is not known to be 16-byte aligned.

#if defined(USE_VSX) && !defined(USE_ALTIVEC)
#    define USE_ALTIVEC 1
#endif

#ifdef USE_ALTIVEC

#    include <altivec.h>
// In GNU C++ modes altivec.h may define these as macros; the kernels spell
// the keywords __vector/__bool, and the plain names must stay usable.
#    undef vector
#    undef pixel
#    undef bool

#    include <cstdint>
#    include <cstdlib>
#    include <cstring>
#    define FORGE_PPC_INLINE inline __attribute__((always_inline))
// GCC's pre-register-allocation scheduler hoists the many independent vector
// loads of the 4-row K-quant prefill kernels and runs out of the 32 VRs
// (q4_K: 847 instructions per block with 88 spill stores, vs 537 and 18
// without it). Measured on the G5 (jobs 027-033) it helps those kernels by 20-27%
// but build-wide it slows 4B decode ~13%, so it is turned
// off per function (the prefill tile loops), not for the whole build.
#    if defined(__GNUC__) && !defined(__clang__)
#        define FORGE_PPC_NOSCHED __attribute__((optimize("no-schedule-insns")))
#    else
#        define FORGE_PPC_NOSCHED
#    endif

namespace forge {
namespace cpu {

namespace ppc_detail {
template <typename T> struct vec_of;
template <> struct vec_of<float> { using type = __vector float; };
template <> struct vec_of<signed char> { using type = __vector signed char; };
template <> struct vec_of<unsigned char> { using type = __vector unsigned char; };
template <> struct vec_of<short> { using type = __vector signed short; };
template <> struct vec_of<unsigned short> { using type = __vector unsigned short; };
template <> struct vec_of<int> { using type = __vector signed int; };
template <> struct vec_of<unsigned int> { using type = __vector unsigned int; };
}  // namespace ppc_detail

// 16 bytes from p (any alignment) as the vector type matching *p.
template <typename T>
static FORGE_PPC_INLINE typename ppc_detail::vec_of<T>::type ppc_load(const T* p) {
#    ifdef USE_VSX
    return vec_xl(0, p);
#    else
    // Classic big-endian AltiVec unaligned load: the two aligned quadwords
    // covering [p, p+16) merged by the lvsl permute. The second load uses
    // offset 15, not 16, so it never touches the quadword after p+15 (which
    // could be past the end of a mapping).
    const unsigned char* b = reinterpret_cast<const unsigned char*>(p);
    __vector unsigned char lo = vec_ld(0, b);
    __vector unsigned char hi = vec_ld(15, b);
    return (typename ppc_detail::vec_of<T>::type)vec_perm(lo, hi, vec_lvsl(0, b));
#    endif
}

// Store the 16 bytes of v at p (any alignment).
template <typename V, typename T>
static inline void ppc_store(V v, T* p) {
#    ifdef USE_VSX
    vec_xst(v, 0, p);
#    else
    if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
        vec_st(v, 0, p);
    } else {
        // Element stores rather than a read-modify-write of the two covering
        // quadwords: neighbouring bytes may belong to another thread's output.
        std::memcpy(p, &v, 16);
    }
#    endif
}

static inline __vector float ppc_div(__vector float a, __vector float b) {
#    ifdef USE_VSX
    return a / b;
#    else
    // vrefp is accurate to ~12 bits; one Newton-Raphson step on the reciprocal
    // and one correction of the quotient bring it to float precision.
    const __vector float one = vec_splats(1.0f);
    const __vector float nzero = vec_splats(-0.0f);
    __vector float r = vec_re(b);
    r = vec_madd(vec_nmsub(r, b, one), r, r);
    __vector float q = vec_madd(a, r, nzero);
    return vec_madd(vec_nmsub(q, b, a), r, q);
#    endif
}

// 16-byte load from a pointer known to be 16-byte aligned.
template <typename T>
static FORGE_PPC_INLINE typename ppc_detail::vec_of<T>::type ppc_load_aligned(const T* p) {
#    ifdef USE_VSX
    return vec_xl(0, p);  // lvx's element order differs on little-endian
#    else
    return vec_ld(0, p);
#    endif
}

// 16-byte store to a pointer known to be 16-byte aligned.
template <typename V, typename T>
static FORGE_PPC_INLINE void ppc_store_aligned(V v, T* p) {
#    ifdef USE_VSX
    vec_xst(v, 0, p);
#    else
    vec_st(v, 0, p);
#    endif
}

// acc + 16 products u[i] * s[i] (unsigned x signed bytes), as 4 int32 partial
// sums (vmsummbm: one instruction on every AltiVec/VSX CPU).
static FORGE_PPC_INLINE __vector signed int ppc_msum_u8s8(__vector unsigned char u, __vector signed char s,
                                                __vector signed int acc) {
    return vec_msum(s, u, acc);
}

// vspltw from a register, lane L in memory order. GCC lowers vec_splat of a
// float vector it can see being computed to an extract + rebuild: on AltiVec
// that is stvx / lwz / stw / lvewx + vspltw, two store-forwarded loads (load-
// hit-store flushes on the 970) per splat. Never use vec_splat on __vector
// float in a hot loop here.
template <int L>
static FORGE_PPC_INLINE __vector float ppc_vspltw(__vector float v) {
#    if defined(__LITTLE_ENDIAN__)
    return vec_splat(v, L);  // vspltw numbers lanes big-endian
#    else
    __vector float r;
    __asm__("vspltw %0,%1,%2" : "=v"(r) : "v"(v), "i"(L));
    return r;
#    endif
}

// Sum of the four int32 lanes.
static inline int ppc_hsum_i32(__vector signed int v) {
    return vec_extract(vec_sums(v, vec_splats(0)), 3);
}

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

// IEEE binary16 -> binary32, exact for every input (including subnormals,
// infinities and NaNs) and branch-free; replaces ldexp() in the per-block
// scale decode of the quantized kernels. From Maratyszcza/FP16 (MIT).
static inline float ppc_half_to_float(uint16_t h) {
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    uint32_t bits = (two_w >> 4) + (0xE0u << 23);
    float normalized;
    std::memcpy(&normalized, &bits, 4);
    normalized *= 0x1.0p-112f;
    bits = (two_w >> 17) | (126u << 23);
    float denormalized;
    std::memcpy(&denormalized, &bits, 4);
    denormalized -= 0.5f;
    const float magnitude = two_w < (1u << 27) ? denormalized : normalized;
    std::memcpy(&bits, &magnitude, 4);
    bits |= sign;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// fp16 field stored in host order (tensors are converted at load time).
static inline float ppc_half_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return ppc_half_to_float(h);
}

// ---------------------------------------------------------------------------
// Register-file-friendly helpers for the PowerPC 970 (G5).
//
// The 970 has no direct moves between the GPR, FPR and vector register files:
// vec_extract, int->float casts and memcpy-based bit casts all go through a
// store and a dependent load, and a load that hits a store still in the store
// queue is rejected and its dispatch group flushed (Apple TN2087, "load-hit-
// store"). The helpers below keep per-block epilogues entirely in vector
// registers so the inner loops never cross register files.
// ---------------------------------------------------------------------------

// Lane j = sum of the four lanes of s_j.
static FORGE_PPC_INLINE __vector signed int ppc_reduce4_i32(__vector signed int s0, __vector signed int s1,
                                                  __vector signed int s2, __vector signed int s3) {
    const __vector signed int a = vec_add(vec_mergeh(s0, s2), vec_mergel(s0, s2));
    const __vector signed int b = vec_add(vec_mergeh(s1, s3), vec_mergel(s1, s3));
    return vec_add(vec_mergeh(a, b), vec_mergel(a, b));
}

// Sum of the four float lanes (once per output, not per block).
static FORGE_PPC_INLINE float ppc_hsum_f32(__vector float v) {
    v = vec_add(v, vec_sld(v, v, 8));
    v = vec_add(v, vec_sld(v, v, 4));
    return vec_extract(v, 0);
}

// *o = ppc_hsum_f32(v) without the vector -> FPR round trip.
static FORGE_PPC_INLINE void ppc_hsum_store(__vector float v, float* o) {
#    ifdef __LITTLE_ENDIAN__
    *o = ppc_hsum_f32(v);
#    else
    v = vec_add(v, vec_sld(v, v, 8));
    v = vec_add(v, vec_sld(v, v, 4));
    vec_ste(ppc_vspltw<0>(v), 0, o);
#    endif
}

// Lane j = ppc_hsum_f32(a_j), same additions in the same order.
static FORGE_PPC_INLINE __vector float ppc_reduce4_f32(__vector float a0, __vector float a1,
                                                      __vector float a2, __vector float a3) {
    const __vector float s = vec_add(vec_mergeh(a0, a2), vec_mergel(a0, a2));
    const __vector float t = vec_add(vec_mergeh(a1, a3), vec_mergel(a1, a3));
    return vec_add(vec_mergeh(s, t), vec_mergel(s, t));
}

// r[j] = lane j of the four result vectors: out[j * stride + i] = v_i[j].
static FORGE_PPC_INLINE void ppc_store_4x4t(__vector float v0, __vector float v1, __vector float v2,
                                            __vector float v3, float* o, size_t stride) {
    const __vector float a = vec_mergeh(v0, v2), b = vec_mergel(v0, v2);
    const __vector float c = vec_mergeh(v1, v3), d = vec_mergel(v1, v3);
    ppc_store(vec_mergeh(a, c), o);
    ppc_store(vec_mergel(a, c), o + stride);
    ppc_store(vec_mergeh(b, d), o + 2 * stride);
    ppc_store(vec_mergel(b, d), o + 3 * stride);
}

// *p broadcast to all four lanes straight from memory (no GPR/FPR). p is
// 4-byte aligned.
static FORGE_PPC_INLINE __vector float ppc_splat_f32_at(const float* p) {
#    ifdef __LITTLE_ENDIAN__
    return vec_splats(*p);
#    else
    __vector float v = vec_lde(0, p);
    v = vec_perm(v, v, vec_lvsl(0, p));
    return ppc_vspltw<0>(v);
#    endif
}

// The host-order fp16 at p in halfword lane 0, via lvehx + lvsl/vperm: memory
// -> vector register without touching a GPR. p MUST be 2-byte aligned (lvehx
// drops the low address bit). Block scales always are: GGUF tensor data is
// 32-byte aligned and every 32-element block size used here is even.
static FORGE_PPC_INLINE __vector unsigned short ppc_lde_half_lane0(const uint8_t* p) {
    const unsigned short* q = reinterpret_cast<const unsigned short*>(p);
    const __vector unsigned short v = vec_lde(0, q);
    return vec_perm(v, v, vec_lvsl(0, q));
}

// Four fp16 bit patterns (one per 32-bit lane, low half) -> float. Exact for
// zero, subnormal and normal inputs; Inf/NaN are not handled (block scales
// are always finite).
static FORGE_PPC_INLINE __vector float ppc_half_bits_to_f32(__vector unsigned int h) {
    const __vector unsigned int em = vec_and(h, vec_splats(0x7FFFu));
    const __vector unsigned int sign = vec_sl(vec_and(h, vec_splats(0x8000u)), vec_splats(16u));
    // Normal: move exponent/mantissa into place and rebias 15 -> 127.
    const __vector unsigned int norm = vec_add(vec_sl(em, vec_splats(13u)), vec_splats(112u << 23));
    // Zero/subnormal: value = em * 2^-24, exact as a float (em < 2^10).
    const __vector float sub = vec_ctf((__vector signed int)em, 24);
    const __vector __bool int small = vec_cmplt(em, vec_splats(0x400u));
    const __vector float mag = vec_sel((__vector float)norm, sub, small);
    return (__vector float)vec_or((__vector unsigned int)mag, sign);
}

// The fp16 values at p0..p3 (host order, 2-byte aligned) as one float vector.
static FORGE_PPC_INLINE __vector float ppc_half4_to_f32(const uint8_t* p0, const uint8_t* p1,
                                              const uint8_t* p2, const uint8_t* p3) {
    const __vector unsigned short ab = vec_mergeh(ppc_lde_half_lane0(p0), ppc_lde_half_lane0(p1));
    const __vector unsigned short cd = vec_mergeh(ppc_lde_half_lane0(p2), ppc_lde_half_lane0(p3));
    const __vector unsigned short abcd =
        (__vector unsigned short)vec_mergeh((__vector unsigned int)ab, (__vector unsigned int)cd);
    return ppc_half_bits_to_f32(
        (__vector unsigned int)vec_mergeh(vec_splats((unsigned short)0), abcd));
}

// ---------------------------------------------------------------------------
// Software prefetch for the weight-streaming GEMVs (G5).
//
// The 970's hardware prefetcher stops at every 4 KB page boundary and needs a
// few misses to re-arm, so a row sweep stalls on DRAM at each page. dcbt
// (via __builtin_prefetch) is a hint: it never faults, and an address past the
// end of the mapping is simply ignored. Do not use dst/dstt: they are
// execution-serializing on the 970.
//
// Run-time knobs (read once per process), so one build can be A/B tested:
//   FORGE_PPC_PF=<bytes>  prefetch distance ahead of the row cursor
//                         (default 768; 0 disables the dcbt entirely)
//   FORGE_PPC_ROWS=<1|2>  weight rows per pass in the M == 1 GEMVs (default 1;
//                         2 measured slower on the G5, jobs 014-016)
// ---------------------------------------------------------------------------
static inline int ppc_env_int(const char* name, int dflt, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return dflt;
    const int v = std::atoi(s);
    return v < lo ? lo : (v > hi ? hi : v);
}
// Read once at program start (C++17 inline variables), so the hot loops see a
// plain load rather than a call plus a guarded static.
// FORGE_PPC_G4: 32-bit builds are tuned for the PowerPC 7450 family (32-byte cache
// lines, 512 KB L2, five outstanding misses, no hardware streams). 64-bit
// builds keep the 970 code paths and defaults.
#if defined(__powerpc64__) || defined(__ppc64__) || defined(__LITTLE_ENDIAN__)
#    define FORGE_PPC_G4 0
#else
#    define FORGE_PPC_G4 1
#endif
inline const int g_ppc_pf_bytes = ppc_env_int("FORGE_PPC_PF", FORGE_PPC_G4 ? 256 : 768, 0, 8192);
inline const int g_ppc_gemv_rows = ppc_env_int("FORGE_PPC_ROWS", 1, 1, 2);
// FORGE_PPC_X4=0 turns off the 4-row prefill microkernels (A/B only).
inline const int g_ppc_prefill_x4 = ppc_env_int("FORGE_PPC_X4", 1, 0, 1);
// FORGE_PPC_ATTN=0 turns off the vector decode-attention kernel (A/B only).
inline const int g_ppc_attn = ppc_env_int("FORGE_PPC_ATTN", 1, 0, 1);
// FORGE_PPC_EXP=0 restores the baseline Taylor exp in silu/gelu/tanh (A/B only).
inline const int g_ppc_exp = ppc_env_int("FORGE_PPC_EXP", 1, 0, 1);
// FORGE_PPC_PATTN=0 restores the scalar prefill-attention GEMM/exp (A/B only).
inline const int g_ppc_pattn = ppc_env_int("FORGE_PPC_PATTN", 1, 0, 1);
// Prefill GEMM loop order: 1 = L1-blocked (K chunks of FORGE_PPC_KB K-quant
// blocks / 4*KB 32-element blocks, weights reused across the M tile), 0 = the
// old n-outer order. Job 024 (G5): Q8_0 0.5B prefill +4-7% with order 1 and
// KB >= 8; the 4B K-quants were 3% slower with it (they are compute-bound),
// so K-quants default to 0 and the 32-element formats to 1.
// FORGE_PPC_MT / FORGE_PPC_NT: M and N tile sizes (NT <= 64). MT = 0 (default)
// picks the largest M tile whose activations fit in half the L2 next to the
// weight tile (ppc_auto_mt): each weight is read from RAM once per M tile.
inline const int g_ppc_kq_order = ppc_env_int("FORGE_PPC_KQORD", 0, 0, 1);
inline const int g_ppc_q32_order = ppc_env_int("FORGE_PPC_Q32ORD", 1, 0, 1);
inline const int g_ppc_kb = ppc_env_int("FORGE_PPC_KB", 8, 1, 64);
// FORGE_PPC_KQX4=0 uses the float-epilogue K-quant prefill kernels (bit-identical
// to the per-row path) instead of the integer-epilogue ones (A/B only).
inline const int g_ppc_kqx4i = ppc_env_int("FORGE_PPC_KQX4", 1, 0, 1);
// FORGE_PPC_Q32I=0 uses the per-block lane reduction in the 32-element-block
// prefill kernels instead of block-interleaved quants (A/B only).
inline const int g_ppc_q32i = ppc_env_int("FORGE_PPC_Q32I", 1, 0, 1);
// FORGE_PPC_Q32R: prefill weights of the 32-element-block formats repacked on
// first use into the block-interleaved, 16-byte-aligned layout with fp32
// scales (dot_q32_x4r_range). 0 = off, 1 = Q8_0 only (default on 64-bit), 2 = every
// 32-element-block format. The repack is a second copy of each covered
// matrix (about 2.2x those bytes in total for Q8_0, more for Q4_x/Q5_x); it
// lives until exit. 0.5B Q8_0: 384 MB extra. FORGE_PPC_Q32R_LOG=1 prints the repack totals at exit.
// 32-bit builds default to 0: a second copy of the weights does not fit a 2 GB
// G4 (FORGE_PPC_Q32R=1 turns it back on for A/B tests).
inline const int g_ppc_q32r = ppc_env_int("FORGE_PPC_Q32R", sizeof(void*) > 4 ? 1 : 0, 0, 2);
inline const int g_ppc_q32r_log = ppc_env_int("FORGE_PPC_Q32R_LOG", 0, 0, 1);
// FORGE_PPC_Q32R_RESERVE: MB of address space a repack must leave free
// (32-bit builds only; 0 = no check).
inline const int g_ppc_q32r_reserve = ppc_env_int("FORGE_PPC_Q32R_RESERVE", 512, 0, 2048);
// FORGE_PPC_Q32W2=1: with repacked weights, two weight rows per pass over the
// four activation rows (dot_q32_w2x4r_range), so each activation load feeds
// two weight rows. Bit-identical; 0 = one row per pass (A/B only).
inline const int g_ppc_q32w2 = ppc_env_int("FORGE_PPC_Q32W2", 1, 0, 1);
// FORGE_PPC_QACT=1: AltiVec activation quantization and interleave for the
// 32-element-block GEMVs (bit-identical); 0 = the scalar code (A/B only).
inline const int g_ppc_qact = ppc_env_int("FORGE_PPC_QACT", 1, 0, 1);
inline const int g_ppc_mt = ppc_env_int("FORGE_PPC_MT", 0, 0, 256);
inline const int g_ppc_nt = ppc_env_int("FORGE_PPC_NT", 32, 1, 64);
// M tile for K-element activation rows of act_bytes each and a weight tile of
// tile_bytes: a multiple of 4 in [32, 256], or FORGE_PPC_MT (rounded to 4).
// FORGE_PPC_L2KB: KB of L2 a prefill tile may fill. 384 is three quarters of the
// 7447A's 512 KB (random replacement: a fuller tile evicts itself).
inline const int g_ppc_l2kb = ppc_env_int("FORGE_PPC_L2KB", FORGE_PPC_G4 ? 384 : 576, 64, 8192);
static inline int ppc_auto_mt(size_t act_bytes, size_t tile_bytes) {
    if (g_ppc_mt > 0) return g_ppc_mt < 4 ? 4 : g_ppc_mt & ~3;
    const size_t budget = (size_t)g_ppc_l2kb << 10;
    const size_t room = tile_bytes < budget ? budget - tile_bytes : 0;
    const size_t mt = room / (act_bytes ? act_bytes : 1) & ~size_t(3);
    return mt < 32 ? 32 : mt > 256 ? 256 : (int)mt;
}
// FORGE_PPC_KQ1I=1: integer-epilogue one-row K-quant kernels (decode);
// 0 = the float-epilogue *_block_vepi kernels (A/B only).
inline const int g_ppc_kq1i = ppc_env_int("FORGE_PPC_KQ1I", 1, 0, 1);
// FORGE_PPC_KQS=1: K-quant prefill kernels with the four rows' vmsummbm chains
// interleaved (latency-scheduled); same integer sums and float operations as
// the KQX4 kernels, bit-identical. 0 = the KQX4 order (A/B only).
inline const int g_ppc_kqs = ppc_env_int("FORGE_PPC_KQS", 1, 0, 1);
// FORGE_PPC_Q32P=1: with repacked weights, 2 weight rows x 4 activation rows
// from an interleaved activation panel, eight vmsummbm chains (bit-identical
// to the W2 kernel). 0 = the per-row activation layout (A/B only).
inline const int g_ppc_q32p = ppc_env_int("FORGE_PPC_Q32P", 1, 0, 1);
// FORGE_PPC_SSM=1: vector kernels for the recurrent layers (conv1d, Gated Delta
// Net, SiLU/sigmoid gates; ssm_kernels.h). 0 = the scalar loops.
inline const int g_ppc_ssm = ppc_env_int("FORGE_PPC_SSM", 1, 0, 1);
// FORGE_PPC_DENSE=1: threaded AltiVec kernels for FP32/FP16/BF16 weights
// (dense_kernels.h). 0 = the previous loops (FP16/BF16 scalar).
inline const int g_ppc_dense = ppc_env_int("FORGE_PPC_DENSE", 1, 0, 1);
static inline int ppc_pf_bytes() { return g_ppc_pf_bytes; }
static inline int ppc_gemv_rows() { return g_ppc_gemv_rows; }
// Touch the cache lines that hold [p, p + SPAN) (128-byte lines on the 970).
template <int SPAN>
static inline void ppc_dcbt_span(const uint8_t* p) {
    __builtin_prefetch(p, 0, 3);
    if (SPAN > 128) __builtin_prefetch(p + SPAN - 1, 0, 3);
    if (SPAN > 256) __builtin_prefetch(p + 128, 0, 3);
}
// FORGE_PPC_PFS=<bytes>: in the decode kernels, start a hardware prefetch
// stream (dcbt TH=1) on the next 4 KB page this many bytes before the cursor
// gets there, on top of the plain dcbt. 0 (default) = off: untimed on the G5.
inline const int g_ppc_pfs = ppc_env_int("FORGE_PPC_PFS", 0, 0, 3072);
// dcbt 0,ea with TH=1, encoded by hand (assemblers disagree on the operand
// order); a hint like any dcbt, it cannot fault.
static FORGE_PPC_INLINE void ppc_dcbt_stream(uintptr_t ea) {
    register uintptr_t r asm("r3") = ea;
    asm volatile(".long 0x7c201a2c" : : "r"(r));
}
// Call once per STEP bytes of a sequential sweep.
template <int STEP>
static FORGE_PPC_INLINE void ppc_stream_ahead(const uint8_t* p, int pfs) {
    const uintptr_t end = (uintptr_t)p + pfs + STEP;
    if (__builtin_expect((end & 4095) < (uintptr_t)STEP, 0)) ppc_dcbt_stream(end & ~(uintptr_t)4095);
}

// ---------------------------------------------------------------------------
// Weight prefetch for a sequential sweep in blocks of STEP bytes.
//   ppc_pf_head<STEP, SPAN>(x, pf)       once at the start of block x
//   ppc_pf_part<STEP, I, OF>(x, pf)      I = 1..OF-1, spread through the block
// 64-bit builds: head is ppc_dcbt_span<SPAN>(x + pf), parts are empty.
// G4 (none of these change results):
//   FORGE_PPC_LINE  32 (default) touches every 32-byte line once; 128 = the 970 pattern
//   FORGE_PPC_TLB   a dcbt to a page missing from the TLB is dropped, so prime the
//                   next page first: 1 (default) one-line dst, 2 a load, 0 off
//   FORGE_PPC_DST   1 = a dst stream over the next FORGE_PPC_PF bytes instead of
//                   dcbt, 2 = dstt (L1 only, transient), 0 (default) off
// ---------------------------------------------------------------------------
#if FORGE_PPC_G4
inline const int g_ppc_line = ppc_env_int("FORGE_PPC_LINE", 32, 32, 128);
inline const int g_ppc_tlb = ppc_env_int("FORGE_PPC_TLB", 1, 0, 2);
inline const int g_ppc_dst = ppc_env_int("FORGE_PPC_DST", 0, 0, 2);
// The weights being read. FORGE_PPC_TLB=2 only loads from pages inside it.
struct ppc_weight_range {
    const uint8_t* lo = nullptr;
    const uint8_t* hi = nullptr;
};
inline ppc_weight_range g_ppc_weights;
struct ppc_weights_scope {
    ppc_weights_scope(const uint8_t* w, size_t n) { g_ppc_weights = {w, w + n}; }
    ~ppc_weights_scope() {
        g_ppc_weights = {};
        if (g_ppc_dst) __asm__ volatile("dss 0\n\tdss 1");
    }
    ppc_weights_scope(const ppc_weights_scope&) = delete;
    ppc_weights_scope& operator=(const ppc_weights_scope&) = delete;
};
static FORGE_PPC_INLINE void ppc_touch(const uint8_t* p, long off) {
    __asm__ volatile("dcbt %0,%1" : : "b"(p), "r"(off));
}
// dst control word: 32-byte units, n of them, one after another.
static constexpr int ppc_dst_ctl(int n) { return (2 << 24) | (n << 16) | 32; }
template <int STEP>
static FORGE_PPC_INLINE void ppc_prime_page(const uint8_t* x, int pf) {
    // Early enough for the table walk, and before the touches get there.
    const int lead = pf + 256 > 512 ? pf + 256 : 512;
    const uintptr_t next = (uintptr_t)x + lead + STEP;
    if (__builtin_expect((next & 4095) >= (uintptr_t)STEP, 1)) return;
    const uint8_t* page = reinterpret_cast<const uint8_t*>(next & ~(uintptr_t)4095);
    if (g_ppc_tlb == 1) {
        __asm__ volatile("dst %0,%1,1" : : "b"(page), "r"(ppc_dst_ctl(1)));
    } else if (g_ppc_tlb == 2 && page >= g_ppc_weights.lo && page < g_ppc_weights.hi) {
        unsigned int t;
        __asm__ volatile("lbz %0,0(%1)" : "=r"(t) : "b"(page));
    }
}
template <int STEP, int I, int OF>
static FORGE_PPC_INLINE void ppc_touch_part(const uint8_t* x, int pf) {
    constexpr int lines = (STEP + 31) / 32;
#    pragma GCC unroll 16
    for (int l = lines * I / OF; l < lines * (I + 1) / OF; ++l) ppc_touch(x + 32 * l, pf);
}
#else
struct ppc_weights_scope {
    ppc_weights_scope(const uint8_t*, size_t) {}
};
#endif
template <int STEP, int SPAN = STEP, int OF = 1>
static FORGE_PPC_INLINE void ppc_pf_head(const uint8_t* x, int pf) {
#if FORGE_PPC_G4
    if (__builtin_expect(g_ppc_dst != 0, 0)) {
        const int n = (pf + STEP + 31) / 32, ctl = ppc_dst_ctl(n > 255 ? 255 : n);
        if (g_ppc_dst == 2) __asm__ volatile("dstt %0,%1,0" : : "b"(x), "r"(ctl));
        else __asm__ volatile("dst %0,%1,0" : : "b"(x), "r"(ctl));
        return;
    }
    if (g_ppc_tlb) ppc_prime_page<STEP>(x, pf);
    if (g_ppc_line == 32) {
        ppc_touch_part<STEP, 0, OF>(x, pf);
        return;
    }
#endif
    ppc_dcbt_span<SPAN>(x + pf);
}
template <int STEP, int I, int OF>
static FORGE_PPC_INLINE void ppc_pf_part(const uint8_t* x, int pf) {
#if FORGE_PPC_G4
    if (g_ppc_line == 32 && !g_ppc_dst) ppc_touch_part<STEP, I, OF>(x, pf);
#else
    (void)x;
    (void)pf;
#endif
}
// Touch one block of STEP bytes at p (not a sequential sweep).
template <int STEP>
static FORGE_PPC_INLINE void ppc_pf_next_row(const uint8_t* p) {
#if FORGE_PPC_G4
    ppc_touch_part<STEP, 0, 1>(p, 0);
#else
    ppc_dcbt_span<STEP>(p);
#endif
}
// FORGE_PPC_KQU=1: K-quant prefill unpacks each weight tile once and runs every
// prompt row against it (kqu_tiled in gemm.h); bit-identical to KQS. For
// FORGE_PPC_KQU_MIN or more rows. Tile: FORGE_PPC_UNT weight rows x
// FORGE_PPC_UCB blocks, which with four activation rows should fit the L1.
inline const int g_ppc_kqu = ppc_env_int("FORGE_PPC_KQU", FORGE_PPC_G4, 0, 1);
// FORGE_PPC_UNC: weight rows per L2 block in the three-level prompt loop of
// tiled.h (0 = the two-level loops), FORGE_PPC_UMT: prompt rows per block.
inline const int g_ppc_unc = ppc_env_int("FORGE_PPC_UNC", FORGE_PPC_G4 ? 64 : 0, 0, 512);
inline const int g_ppc_umt = ppc_env_int("FORGE_PPC_UMT", 96, 4, 1024);
// Prompts whose panels all fit FORGE_PPC_L2KB keep the two-level loops, which
// are up to 15% faster there; past that the three-level loop is up to 1.7x faster.
static inline bool ppc_use_tiled3(size_t panel_bytes) {
    return g_ppc_unc > 0 && panel_bytes > (size_t)g_ppc_l2kb << 10;
}
// FORGE_PPC_PANPF=1: while a weight tile runs against one activation panel, fetch
// the next panel from the L2 into the L1, one line per step inside the kernels.
inline const int g_ppc_panpf = ppc_env_int("FORGE_PPC_PANPF", FORGE_PPC_G4, 0, 1);
// FORGE_PPC_Q32T=1: prefill of the 32-element-block formats unpacks one weight
// tile at a time (FORGE_PPC_UNT rows x 2 * FORGE_PPC_UCB block groups) into the
// layout of FORGE_PPC_Q32R and runs its panel kernel: the same speed-up without a
// second copy of the model. Used when no Q32R copy exists; bit-identical to it.
inline const int g_ppc_q32t = ppc_env_int("FORGE_PPC_Q32T", FORGE_PPC_G4, 0, 1);
// FORGE_PPC_KQU2=1: two weight rows per pass, sharing the activation loads.
inline const int g_ppc_kqu2 = ppc_env_int("FORGE_PPC_KQU2", FORGE_PPC_G4, 0, 1);
inline const int g_ppc_kqu_min = ppc_env_int("FORGE_PPC_KQU_MIN", 8, 2, 4096);
inline const int g_ppc_unt = ppc_env_int("FORGE_PPC_UNT", 16, 1, 64);
inline const int g_ppc_ucb = ppc_env_int("FORGE_PPC_UCB", 2, 1, 32);

}  // namespace cpu
}  // namespace forge

#endif  // USE_ALTIVEC
