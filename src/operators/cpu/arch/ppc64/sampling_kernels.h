#pragma once
// PowerPC64 VSX sampling kernels.
// Provides vectorised argmax, max, softcap, exp-and-sum, scale-normalize
// for the greedy sampling pipeline.
//
// Uses fast-exp polynomial approximation identical to the x86/arm64 sampler
// path (max error ~1.5%), and Cephes-style exp-based tanh for softcap.
// cephes_exp_f32_vsx is defined in elementwise_kernels.h.

#include "ppc_simd.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

// ---- vector_tanh: tanh(z) = (exp(2z)-1)/(exp(2z)+1) via cephes_exp_f32_vsx ----
// (cephes_exp_f32_vsx is defined in elementwise_kernels.h)
static inline __vector float vector_tanh_vsx(__vector float z) {
    __vector float two_z = z + z;
    __vector float e2z = cephes_exp_f32_vsx(two_z);
    __vector float one = vec_splats(1.0f);
    return ppc_div(e2z - one, e2z + one);
}

// vec_max would keep a NaN in its lane and lose that lane's maximum.
static FORGE_PPC_INLINE __vector float max_skip_nan(__vector float m, __vector float x) {
    return vec_sel(m, x, vec_cmpgt(x, m));
}

// ---- max_f32: NaNs are ignored ----
static inline float max_f32(const float* data, int n) {
    float result = data[0] == data[0] ? data[0] : -__builtin_huge_valf();
    int i = 0;
    if (n >= 16) {
        __vector float m0 = vec_splats(result), m1 = m0, m2 = m0, m3 = m0;
        for (; i + 15 < n; i += 16) {
            m0 = max_skip_nan(m0, ppc_load(data + i));
            m1 = max_skip_nan(m1, ppc_load(data + i + 4));
            m2 = max_skip_nan(m2, ppc_load(data + i + 8));
            m3 = max_skip_nan(m3, ppc_load(data + i + 12));
        }
        alignas(16) float f[4];
        ppc_store_aligned(vec_max(vec_max(m0, m1), vec_max(m2, m3)), f);
        for (float v : f) result = v > result ? v : result;
    }
    for (; i < n; ++i) result = data[i] > result ? data[i] : result;
    return result;
}

// ---- argmax_f32: index of the first maximum ----
// Two streaming passes with no vector <-> scalar traffic: a running scalar best
// per vector costs load-hit-store flushes on every step on the 970.
static inline int argmax_f32(const float* data, int n) {
    const float best = max_f32(data, n);
    const __vector float vb = vec_splats(best);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        const __vector unsigned int e0 = (__vector unsigned int)vec_cmpeq(ppc_load(data + i), vb);
        const __vector unsigned int e1 = (__vector unsigned int)vec_cmpeq(ppc_load(data + i + 4), vb);
        const __vector unsigned int e2 = (__vector unsigned int)vec_cmpeq(ppc_load(data + i + 8), vb);
        const __vector unsigned int e3 = (__vector unsigned int)vec_cmpeq(ppc_load(data + i + 12), vb);
        if (vec_any_ne(vec_or(vec_or(e0, e1), vec_or(e2, e3)), vec_splats(0u))) break;
    }
    for (; i < n; ++i)
        if (data[i] == best) return i;
    return 0;
}

// ---- softcap: logits = tanh(logits / cap) * cap, in place ----
static inline void softcap_f32(float* data, int n, float cap) {
    const __vector float inv = vec_splats(1.0f / cap), vc = vec_splats(cap);
    int i = 0;
    for (; i + 3 < n; i += 4)
        ppc_store(vector_tanh_vsx(ppc_load(data + i) * inv) * vc, data + i);
    for (; i < n; ++i) data[i] = std::tanh(data[i] / cap) * cap;
}
static inline int softcap_and_argmax_f32(float* logits, int n, float cap) {
    softcap_f32(logits, n, cap);
    return argmax_f32(logits, n);
}
static inline float softcap_and_max_f32(float* data, int n, float cap) {
    softcap_f32(data, n, cap);
    return max_f32(data, n);
}

// ---- exp_and_sum_f32 (fast-exp approximation, ~1.5% error) ----
// exp(x) approximated as 2^(integer part) * 2^(fractional part):
//   2^f ≈ 1 + f*(c1 + f*(c2 + f*c3))
// where c1=0.693147, c2=0.240227, c3=0.055504
// Matches the x86 AVX2 / ARM64 NEON fast-exp sampler path exactly.
static inline float exp_and_sum_f32(const float* data, float* out, int n,
                                    float max_val, float inv_temp) {
    const float log2e = 1.4426950408889634f;
    const float c1 = 0.6931471805599453f;
    const float c2 = 0.2402265069591006f;
    const float c3 = 0.05550410866482158f;

    __vector float sum_all = vec_splats(0.0f);
    __vector float v_max = vec_splats(max_val);
    __vector float v_factor = vec_splats(inv_temp * log2e);
    __vector float v_c1 = vec_splats(c1);
    __vector float v_c2 = vec_splats(c2);
    __vector float v_c3 = vec_splats(c3);
    __vector float v_one = vec_splats(1.0f);

    int i = 0;
    for (; i + 3 < n; i += 4) {
        __vector float d = ppc_load((const float*)(data + i));
        // x = (d - max_val) * inv_temp * log2(e), clamped so that the
        // exponent added below stays in range (2^-125 is ~0 here anyway)
        __vector float x = (d - v_max) * v_factor;
        x = vec_min(vec_max(x, vec_splats(-125.0f)), vec_splats(125.0f));
        // Floor to get integer exponent
        __vector signed int x_int = vec_cts(x, 0);
        // Fractional part f = x - floor(x) in [0, 1)
        __vector float xf = vec_ctf(x_int, 0);
        __vector unsigned int lt_mask = (__vector unsigned int)vec_cmplt(x, xf);
        x_int = x_int - (__vector signed int)(lt_mask & vec_splats((unsigned int)1));
        __vector float f = x - vec_ctf(x_int, 0);

        // Polynomial: 1 + f*(c1 + f*(c2 + f*c3))
        __vector float poly = v_c3;
        poly = vec_madd(poly, f, v_c2);
        poly = vec_madd(poly, f, v_c1);
        poly = vec_madd(poly, f, v_one);

        // Scale by 2^int: add exponent bits
        __vector signed int exp_bits = vec_sl(x_int, vec_splats((unsigned int)23));
        __vector float result = (__vector float)((__vector signed int)poly + exp_bits);

        ppc_store(result, (float*)(out + i));
        sum_all = sum_all + result;
    }

    // Horizontal sum of the vector accumulator
    union { __vector float vf; float f[4]; } us;
    us.vf = sum_all;
    float sum = us.f[0] + us.f[1] + us.f[2] + us.f[3];

    for (; i < n; ++i) {
        float x = (data[i] - max_val) * inv_temp * log2e;
        x = std::min(std::max(x, -125.0f), 125.0f);
        int x_int = (int)x;
        if (x < (float)x_int) x_int--;  // floor for negative
        float f = x - (float)x_int;
        float poly = 1.0f + f * (c1 + f * (c2 + f * c3));
        // Scale by 2^x_int via integer bit addition
        int exp_bits_i = x_int << 23;
        int poly_bits;
        std::memcpy(&poly_bits, &poly, sizeof(int));
        poly_bits += exp_bits_i;
        float poly_scaled;
        std::memcpy(&poly_scaled, &poly_bits, sizeof(float));
        out[i] = poly_scaled;
        sum += poly_scaled;
    }
    return sum;
}

// ---- scale_normalize_f32 ----
static inline void scale_normalize_f32(float* data, int n, float inv_sum) {
    __vector float s = vec_splats(inv_sum);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __vector float d0 = ppc_load((const float*)(data + i));
        __vector float d1 = ppc_load((const float*)(data + i + 4));
        __vector float d2 = ppc_load((const float*)(data + i + 8));
        __vector float d3 = ppc_load((const float*)(data + i + 12));
        ppc_store(d0 * s, (float*)(data + i));
        ppc_store(d1 * s, (float*)(data + i + 4));
        ppc_store(d2 * s, (float*)(data + i + 8));
        ppc_store(d3 * s, (float*)(data + i + 12));
    }
    for (; i + 3 < n; i += 4) {
        __vector float d = ppc_load((const float*)(data + i));
        ppc_store(d * s, (float*)(data + i));
    }
    for (; i < n; ++i) {
        data[i] *= inv_sum;
    }
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
