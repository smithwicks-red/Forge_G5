#pragma once
// PowerPC64 VSX RMS normalization kernel.
// Processes one row: o_row = x_row * rms * w_row (optional weight).
// rms = 1/sqrt(sum(x^2)/cols + eps).

#include "ppc_simd.h"
#include <cmath>

namespace forge {
namespace cpu {

#ifdef USE_ALTIVEC

static inline void rms_norm_row_f32(const float* x_row, const float* w_row, float* o_row,
                                    int cols, float eps) {
    // Compute sum of squares using VSX
    __vector float sum_sq0 = vec_splats(0.0f);
    __vector float sum_sq1 = vec_splats(0.0f);
    __vector float sum_sq2 = vec_splats(0.0f);
    __vector float sum_sq3 = vec_splats(0.0f);

    int c = 0;
    for (; c + 15 < cols; c += 16) {
        __vector float v0 = ppc_load((const float*)(x_row + c));
        __vector float v1 = ppc_load((const float*)(x_row + c + 4));
        __vector float v2 = ppc_load((const float*)(x_row + c + 8));
        __vector float v3 = ppc_load((const float*)(x_row + c + 12));
        sum_sq0 = vec_madd(v0, v0, sum_sq0);
        sum_sq1 = vec_madd(v1, v1, sum_sq1);
        sum_sq2 = vec_madd(v2, v2, sum_sq2);
        sum_sq3 = vec_madd(v3, v3, sum_sq3);
    }
    for (; c + 3 < cols; c += 4) {
        __vector float v = ppc_load((const float*)(x_row + c));
        sum_sq0 = vec_madd(v, v, sum_sq0);
    }

    // Horizontal reduction of 4 accumulators
    sum_sq0 = sum_sq0 + sum_sq1;
    sum_sq2 = sum_sq2 + sum_sq3;
    sum_sq0 = sum_sq0 + sum_sq2;
    union { __vector float vf; float f[4]; } u;
    u.vf = sum_sq0;
    float sum_sq = u.f[0] + u.f[1] + u.f[2] + u.f[3];

    // Scalar tail
    for (; c < cols; ++c) {
        float v = x_row[c];
        sum_sq += v * v;
    }

    float rms = 1.0f / std::sqrt(sum_sq / cols + eps);

    // Apply norm with optional weight
    if (w_row) {
        int c2 = 0;
        for (; c2 + 15 < cols; c2 += 16) {
            __vector float x0 = ppc_load((const float*)(x_row + c2));
            __vector float x1 = ppc_load((const float*)(x_row + c2 + 4));
            __vector float x2 = ppc_load((const float*)(x_row + c2 + 8));
            __vector float x3 = ppc_load((const float*)(x_row + c2 + 12));
            __vector float w0 = ppc_load((const float*)(w_row + c2));
            __vector float w1 = ppc_load((const float*)(w_row + c2 + 4));
            __vector float w2 = ppc_load((const float*)(w_row + c2 + 8));
            __vector float w3 = ppc_load((const float*)(w_row + c2 + 12));
            __vector float s = vec_splats(rms);
            ppc_store((x0 * s) * w0, (float*)(o_row + c2));
            ppc_store((x1 * s) * w1, (float*)(o_row + c2 + 4));
            ppc_store((x2 * s) * w2, (float*)(o_row + c2 + 8));
            ppc_store((x3 * s) * w3, (float*)(o_row + c2 + 12));
        }
        for (; c2 + 3 < cols; c2 += 4) {
            __vector float x = ppc_load((const float*)(x_row + c2));
            __vector float w = ppc_load((const float*)(w_row + c2));
            __vector float s = vec_splats(rms);
            ppc_store((x * s) * w, (float*)(o_row + c2));
        }
        for (; c2 < cols; ++c2) {
            o_row[c2] = x_row[c2] * rms * w_row[c2];
        }
    } else {
        int c2 = 0;
        __vector float s = vec_splats(rms);
        for (; c2 + 15 < cols; c2 += 16) {
            __vector float x0 = ppc_load((const float*)(x_row + c2));
            __vector float x1 = ppc_load((const float*)(x_row + c2 + 4));
            __vector float x2 = ppc_load((const float*)(x_row + c2 + 8));
            __vector float x3 = ppc_load((const float*)(x_row + c2 + 12));
            ppc_store(x0 * s, (float*)(o_row + c2));
            ppc_store(x1 * s, (float*)(o_row + c2 + 4));
            ppc_store(x2 * s, (float*)(o_row + c2 + 8));
            ppc_store(x3 * s, (float*)(o_row + c2 + 12));
        }
        for (; c2 + 3 < cols; c2 += 4) {
            __vector float x = ppc_load((const float*)(x_row + c2));
            ppc_store(x * s, (float*)(o_row + c2));
        }
        for (; c2 < cols; ++c2) {
            o_row[c2] = x_row[c2] * rms;
        }
    }
}

#endif // USE_ALTIVEC

}  // namespace cpu
}  // namespace forge
