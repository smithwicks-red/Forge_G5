#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/thread_pool.h"
#include "forge/input_rotation.h"
#include "simd.h"

namespace forge {
namespace ops {

namespace {

// In-place Walsh-Hadamard transform of n = 2^k floats, scaled by 1/sqrt(n).
void fwht(float* x, int n) {
    for (int h = 1; h < n && h < 4; h *= 2) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(n));
#if defined(USE_ALTIVEC) && !defined(__LITTLE_ENDIAN__)
    if ((reinterpret_cast<uintptr_t>(x) & 15) == 0 && n >= 4) {
        for (int h = 4; h < n; h *= 2) {
            for (int i = 0; i < n; i += 2 * h) {
                float *p = x + i, *q = x + i + h;
                for (int j = 0; j < 4 * h; j += 16) {
                    const __vector float a = vec_ld(j, p), b = vec_ld(j, q);
                    vec_st(vec_add(a, b), j, p);
                    vec_st(vec_sub(a, b), j, q);
                }
            }
        }
        const __vector float s = vec_splats(scale), z = vec_splats(-0.0f);
        for (int j = 0; j < 4 * n; j += 16) vec_st(vec_madd(vec_ld(j, x), s, z), j, x);
        return;
    }
#endif
    for (int h = 4; h < n; h *= 2) {
        for (int i = 0; i < n; i += 2 * h) {
            float *p = x + i, *q = x + i + h;
            for (int j = 0; j < h; ++j) {
                const float a = p[j], b = q[j];
                p[j] = a + b;
                q[j] = a - b;
            }
        }
    }
    for (int j = 0; j < n; ++j) x[j] *= scale;
}

void check(const InputRotation& r, int K) {
    if (r.block <= 0 || K % r.block != 0 ||
        (!r.signs.empty() && r.signs.size() != static_cast<size_t>(K)) ||
        (r.perm_rep > 1 && r.perm_hd * r.perm_nk * r.perm_rep != K))
        throw std::runtime_error("Hadamard input rotation does not match the weight width");
}

}  // namespace

void rotate_input(const InputRotation& r, const float* in, float* out, int M, int K) {
    check(r, K);
    cpu::parallel_for_chunks(M, 1, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* x = in + static_cast<size_t>(m) * K;
            float* o = out + static_cast<size_t>(m) * K;
            if (r.perm_rep > 1) {
                float* d = o;
                for (int64_t k = 0; k < r.perm_nk; ++k)
                    for (int64_t v = 0; v < r.perm_rep; ++v, d += r.perm_hd)
                        std::memcpy(d, x + (v * r.perm_nk + k) * r.perm_hd,
                                    static_cast<size_t>(r.perm_hd) * sizeof(float));
                x = o;
            }
            if (!r.signs.empty()) {
                const float* s = r.signs.data();
                for (int i = 0; i < K; ++i) o[i] = x[i] * s[i];
            } else if (x != o) {
                std::memcpy(o, x, static_cast<size_t>(K) * sizeof(float));
            }
            for (int i = 0; i < K; i += r.block) fwht(o + i, r.block);
        }
    });
}

void unrotate_rows(const InputRotation& r, float* rows, int M, int K) {
    check(r, K);
    if (r.perm_rep > 1) throw std::runtime_error("unrotate_rows: permuted rotation");
    for (int m = 0; m < M; ++m) {
        float* x = rows + static_cast<size_t>(m) * K;
        for (int i = 0; i < K; i += r.block) fwht(x + i, r.block);
        if (!r.signs.empty())
            for (int i = 0; i < K; ++i) x[i] *= r.signs[i];
    }
}

}  // namespace ops
}  // namespace forge
