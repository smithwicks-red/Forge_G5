#pragma once
// PowerPC64 VSX elementwise kernels.
// Provides vectorised add / mul / silu_mul / gelu_mul for float32 vectors.
// VSX uses C operator overloading (+, -, *, &, |, ^) directly on vector types.

#include "ppc_simd.h"
#include <cmath>

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

// ---- add_f32_vec ----
static inline void add_f32_vec(const float* a, const float* b, float* out, int n) {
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
        ppc_store(a0 + b0, (float*)(out + i));
        ppc_store(a1 + b1, (float*)(out + i + 4));
        ppc_store(a2 + b2, (float*)(out + i + 8));
        ppc_store(a3 + b3, (float*)(out + i + 12));
    }
    for (; i + 3 < n; i += 4) {
        __vector float a0 = ppc_load((const float*)(a + i));
        __vector float b0 = ppc_load((const float*)(b + i));
        ppc_store(a0 + b0, (float*)(out + i));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

// ---- mul_f32_vec ----
static inline void mul_f32_vec(const float* a, const float* b, float* out, int n) {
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
        ppc_store(a0 * b0, (float*)(out + i));
        ppc_store(a1 * b1, (float*)(out + i + 4));
        ppc_store(a2 * b2, (float*)(out + i + 8));
        ppc_store(a3 * b3, (float*)(out + i + 12));
    }
    for (; i + 3 < n; i += 4) {
        __vector float a0 = ppc_load((const float*)(a + i));
        __vector float b0 = ppc_load((const float*)(b + i));
        ppc_store(a0 * b0, (float*)(out + i));
    }
    for (; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

// ---- ppc_exp_f32: Cephes expf, ~1-2 ulp ----
// The baseline cephes_exp_f32_taylor below uses the degree-6 Taylor series of
// 2^f on [0,1), whose truncation error reaches ~2e-5 relative as f -> 1
// (measured under qemu), not the 1e-6 it claimed. This is the original Cephes expf:
// n = round(x / ln2), r = x - n*ln2 with ln2 split in two (Cody-Waite) so r is
// exact, then a degree-5 minimax polynomial on |r| <= ln2/2. Inputs are
// clamped to [-87.3, 86.5]; exp(-87.3) ~ 1.2e-38 stays a normal float (AltiVec
// flushes denormals), which softmax callers treat as zero weight anyway. The
// upper bound keeps 1/(1 + exp(x)) normal too: above ~87.3 the reciprocal
// estimate in ppc_div is denormal, flushed to 0, and tanh/GELU/sigmoid break
// (GELU(x) came out as x/2 for x >= ~10.5 with 88.3).
static inline __vector float ppc_exp_f32(__vector float x) {
    const __vector float nz = vec_splats(-0.0f);
    x = vec_min(vec_max(x, vec_splats(-87.3f)), vec_splats(86.5f));
    // n = floor(x*log2e + 0.5)
    const __vector float fx = vec_floor(vec_madd(x, vec_splats(1.44269504088896341f),
                                                 vec_splats(0.5f)));
    // r = x - n*C1 - n*C2   (C1 + C2 = ln2, C1 exact in 9 bits)
    __vector float r = vec_nmsub(fx, vec_splats(0.693359375f), x);
    r = vec_nmsub(fx, vec_splats(-2.12194440e-4f), r);
    const __vector float r2 = vec_madd(r, r, nz);
    __vector float y = vec_splats(1.9875691500E-4f);
    y = vec_madd(y, r, vec_splats(1.3981999507E-3f));
    y = vec_madd(y, r, vec_splats(8.3334519073E-3f));
    y = vec_madd(y, r, vec_splats(4.1665795894E-2f));
    y = vec_madd(y, r, vec_splats(1.6666665459E-1f));
    y = vec_madd(y, r, vec_splats(5.0000001201E-1f));
    y = vec_madd(y, r2, r);
    y = y + vec_splats(1.0f);
    // * 2^n
    const __vector signed int n = vec_cts(fx, 0);
    const __vector unsigned int eb = vec_sl((__vector unsigned int)(n + vec_splats((signed int)127)),
                                            vec_splats((unsigned int)23));
    return vec_madd(y, (__vector float)eb, nz);
}

// ---- Cephes-style exp approximation (VSX) ----
// exp(x) = 2^(x/ln2), separate integer and fractional parts.
// Uses 6th-order polynomial for 2^f, f in [0,1).
// Measured max relative error 2.1e-5 (Taylor truncation near f -> 1), not the
// 1e-6 first claimed. Kept as the FORGE_PPC_EXP=0 path for A/B against the
// baseline; cephes_exp_f32_vsx below dispatches to ppc_exp_f32 by default.
// x * log2(e) is clamped to [-125, 125] (|x| <~ 86.6): beyond that the
// exponent bits built below would wrap. The bound also keeps exp(x) and
// 1 / (1 + exp(x)) normal floats.
static inline __vector float cephes_exp_f32_taylor(__vector float x) {
    const float log2e = 1.4426950408889634f;
    const float c1    = 0.6931471805599453f;
    const float c2    = 0.2402265069591007f;
    const float c3    = 0.05549525927235975f;
    const float c4    = 0.009608917886916534f;
    const float c5    = 0.001333355814681543f;
    const float c6    = 0.0001540353039338152f;

    __vector float xl = x * vec_splats(log2e);
    xl = vec_min(vec_max(xl, vec_splats(-125.0f)), vec_splats(125.0f));
    // floor(xl) via trunc + adjust for negative non-integers
    __vector signed int n = vec_cts(xl, 0);
    __vector float nf = vec_ctf(n, 0);
    __vector unsigned int lt_mask = (__vector unsigned int)vec_cmplt(xl, nf);
    n = n - (__vector signed int)(lt_mask & vec_splats((unsigned int)1));
    __vector float f = xl - vec_ctf(n, 0);   // f in [0, 1)

    // 2^f ≈ 1 + f*(c1 + f*(c2 + f*(c3 + f*(c4 + f*(c5 + f*c6)))))
    __vector float poly = vec_splats(c6);
    poly = vec_madd(poly, f, vec_splats(c5));
    poly = vec_madd(poly, f, vec_splats(c4));
    poly = vec_madd(poly, f, vec_splats(c3));
    poly = vec_madd(poly, f, vec_splats(c2));
    poly = vec_madd(poly, f, vec_splats(c1));
    poly = vec_madd(poly, f, vec_splats(1.0f));

    // Scale by 2^n: add 127 (bias) and shift into exponent bits
    __vector unsigned int exp_bits = vec_sl(
        (__vector unsigned int)(n + vec_splats((signed int)127)),
        vec_splats((unsigned int)23));
    return poly * (__vector float)exp_bits;
}

// The exp used by silu/gelu/tanh/sigmoid. FORGE_PPC_EXP=1 (default): Cephes
// expf, ~1.4 ulp. FORGE_PPC_EXP=0: the original Taylor version (bit-identical
// to the g5 baseline branch).
static FORGE_PPC_INLINE __vector float cephes_exp_f32_vsx(__vector float x) {
    return g_ppc_exp ? ppc_exp_f32(x) : cephes_exp_f32_taylor(x);
}

// ---- silu_mul_f32_vec: out[i] = silu(gate[i]) * up[i] ----
// silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
// Uses Cephes-style exp approximation (max error < 1e-6).
static inline void silu_mul_f32_vec(const float* gate, const float* up, float* out, int n) {
    __vector float one = vec_splats(1.0f);
    int i = 0;
    for (; i + 3 < n; i += 4) {
        __vector float x = ppc_load((const float*)(gate + i));
        __vector float u = ppc_load((const float*)(up + i));

        // sigmoid(x) = 1 / (1 + exp(-x))
        __vector float exp_neg = cephes_exp_f32_vsx(-x);
        __vector float sigmoid = ppc_div(one, one + exp_neg);

        __vector float silu_v = x * sigmoid;
        ppc_store(silu_v * u, (float*)(out + i));
    }
    for (; i < n; ++i) {
        float v = gate[i];
        float silu_v = v / (1.0f + std::exp(-v));
        out[i] = silu_v * up[i];
    }
}

// ---- gelu_mul_f32_vec: out[i] = gelu(gate[i]) * up[i] ----
// GELU(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
// tanh(z) = (exp(2z) - 1) / (exp(2z) + 1) via Cephes exp.
static inline void gelu_mul_f32_vec(const float* gate, const float* up, float* out, int n) {
    const float sqrt_2_over_pi = 0.7978845608028654f;
    const float coeff = 0.044715f;
    const float half = 0.5f;

    __vector float v_sqrt_2_over_pi = vec_splats(sqrt_2_over_pi);
    __vector float v_coeff = vec_splats(coeff);
    __vector float v_half = vec_splats(half);
    __vector float one = vec_splats(1.0f);

    int i = 0;
    for (; i + 3 < n; i += 4) {
        __vector float x = ppc_load((const float*)(gate + i));
        __vector float u = ppc_load((const float*)(up + i));

        // z = sqrt(2/pi) * (x + 0.044715*x^3)
        __vector float x2 = x * x;
        __vector float x3 = x2 * x;
        __vector float inner = vec_madd(x3, v_coeff, x);
        __vector float z = v_sqrt_2_over_pi * inner;

        // tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
        __vector float two_z = z + z;
        __vector float e2z = cephes_exp_f32_vsx(two_z);
        __vector float tanh_z = ppc_div(e2z - one, e2z + one);

        // gelu = 0.5 * x * (1 + tanh(z))
        __vector float gelu_val = v_half * (x * (tanh_z + one));

        ppc_store(gelu_val * u, (float*)(out + i));
    }
    for (; i < n; ++i) {
        float x = gate[i];
        float gelu_val = 0.5f * x * (1.0f + std::tanh(sqrt_2_over_pi * (x + coeff * x * x * x)));
        out[i] = gelu_val * up[i];
    }
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
