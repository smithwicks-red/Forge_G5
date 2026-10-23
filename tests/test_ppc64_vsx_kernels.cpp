// Unit tests for the PowerPC (AltiVec / VSX) kernel functions.
// Compiles on PPC64LE, or cross-compile + QEMU for verification on x86. Build
// with -DUSE_VSX for POWER7+, or -DUSE_ALTIVEC -mcpu=7450 -maltivec for the
// AltiVec-only path (run under qemu-ppc -cpu 7450).
//
// Build (native PPC64LE):
//   g++ -std=c++17 -mcpu=power8 -O2 -DUSE_VSX \
//       tests/test_ppc64_vsx_kernels.cpp -o test_vsx && ./test_vsx
//
// Build (cross-compile + QEMU):
//   powerpc64le-linux-gnu-g++ -std=c++17 -mcpu=power8 -O2 -DUSE_VSX \
//       tests/test_ppc64_vsx_kernels.cpp -o test_vsx_ppc64 -static
//   qemu-ppc64le-static ./test_vsx_ppc64
//
// Link src/operators/cpu/common/dequant.cpp and quant_tables.cpp as well: the
// quantized kernels are checked against the scalar dequant routines, which
// define the ggml block layouts.
//
// Expected: All tests PASS. Each VSX kernel is compared against a scalar
// reference implementation.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <algorithm>
#include <initializer_list>
#include <vector>

// Include the PPC64 VSX kernels (simulates what simd.h does)
#include "src/operators/cpu/arch/ppc64/kernels.h"
#include "src/operators/cpu/common/dequant.h"

static int tests_passed = 0;
static int tests_failed = 0;

// ---- Scalar Reference Implementations ----
// These match the generic/scalar path exactly, serving as the reference.

static void ref_add_f32_vec(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
static void ref_mul_f32_vec(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = a[i] * b[i];
}
static void ref_silu_mul_f32_vec(const float* gate, const float* up, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float v = gate[i];
        out[i] = (v / (1.0f + std::exp(-v))) * up[i];
    }
}
static void ref_gelu_mul_f32_vec(const float* gate, const float* up, float* out, int n) {
    const float s = 0.7978845608028654f;
    const float c = 0.044715f;
    for (int i = 0; i < n; ++i) {
        float x = gate[i];
        float gelu_val = 0.5f * x * (1.0f + std::tanh(s * (x + c * x * x * x)));
        out[i] = gelu_val * up[i];
    }
}
static void ref_rms_norm_row_f32(const float* x, const float* w, float* o,
                                 int cols, float eps) {
    float sum_sq = 0.0f;
    for (int c = 0; c < cols; ++c) { float v = x[c]; sum_sq += v * v; }
    float rms = 1.0f / std::sqrt(sum_sq / cols + eps);
    if (w) { for (int c = 0; c < cols; ++c) o[c] = x[c] * rms * w[c]; }
    else   { for (int c = 0; c < cols; ++c) o[c] = x[c] * rms; }
}
static float ref_dot_f32(const float* a, const float* b, int n) {
    float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}
static void ref_scale_f32(float* data, int n, float scale) {
    for (int i = 0; i < n; ++i) data[i] *= scale;
}
static void ref_fmadd_f32(float* acc, const float* src, int n, float w) {
    for (int i = 0; i < n; ++i) acc[i] += w * src[i];
}
static int ref_softcap_and_argmax_f32(float* logits, int n, float cap) {
    logits[0] = std::tanh(logits[0] / cap) * cap;
    int best = 0; float best_val = logits[0];
    for (int i = 1; i < n; ++i) {
        logits[i] = std::tanh(logits[i] / cap) * cap;
        if (logits[i] > best_val) { best_val = logits[i]; best = i; }
    }
    return best;
}
static int ref_argmax_f32(const float* data, int n) {
    int best = 0; float best_val = data[0];
    for (int i = 1; i < n; ++i) if (data[i] > best_val) { best_val = data[i]; best = i; }
    return best;
}
static float ref_max_f32(const float* data, int n) {
    float m = data[0]; for (int i = 1; i < n; ++i) if (data[i] > m) m = data[i]; return m;
}
static float ref_softcap_and_max_f32(float* data, int n, float cap) {
    data[0] = std::tanh(data[0] / cap) * cap;
    float max = data[0];
    for (int i = 1; i < n; ++i) {
        data[i] = std::tanh(data[i] / cap) * cap;
        if (data[i] > max) max = data[i];
    }
    return max;
}
static float ref_exp_and_sum_f32(const float* data, float* out, int n, float mx, float inv_t) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) { out[i] = std::exp((data[i] - mx) * inv_t); s += out[i]; }
    return s;
}
static void ref_scale_normalize_f32(float* data, int n, float inv_sum) {
    for (int i = 0; i < n; ++i) data[i] *= inv_sum;
}
static void ref_expand_kv_heads_f32(const float* kv, float* out,
                                    int seq, int nh, int nkh, int hd) {
    int groups = nh / nkh;
    for (int s = 0; s < seq; ++s)
        for (int h = 0; h < nh; ++h) {
            int kvh = h / groups;
            for (int d = 0; d < hd; ++d)
                out[s * nh * hd + h * hd + d] = kv[s * nkh * hd + kvh * hd + d];
        }
}

// ---- Test Helpers ----

static void check_close_f32(const char* name, const float* got, const float* expected,
                            int n, float tol) {
    int errors = 0;
    for (int i = 0; i < n && errors < 3; ++i) {
        float diff = std::fabs(got[i] - expected[i]);
        if (diff > tol) {
            std::printf("  FAIL %s[%d]: got=%.6f expected=%.6f diff=%.2e\n",
                        name, i, got[i], expected[i], diff);
            ++errors;
        }
    }
    if (errors == 0) { ++tests_passed; std::printf("  PASS %s (n=%d)\n", name, n); }
    else { ++tests_failed; }
}

static void check_eq_i32(const char* name, int got, int expected) {
    if (got == expected) { ++tests_passed; std::printf("  PASS %s = %d\n", name, got); }
    else {
        ++tests_failed;
        std::printf("  FAIL %s: got=%d expected=%d\n", name, got, expected);
    }
}

static void check_close_f32_scalar(const char* name, float got, float expected, float tol) {
    if (std::fabs(got - expected) <= tol) {
        ++tests_passed; std::printf("  PASS %s = %.6f\n", name, got);
    } else {
        ++tests_failed;
        std::printf("  FAIL %s: got=%.6f expected=%.6f diff=%.2e\n",
                    name, got, expected, std::fabs(got - expected));
    }
}

// Relative tolerance for the quantized kernels, whose integer-dot-then-scale
// arithmetic rounds differently from the dequantize-then-dot reference.
static void check_rel_f32(const char* name, const float* got, const float* expected,
                          int n, float rel_tol) {
    int errors = 0;
    for (int i = 0; i < n && errors < 3; ++i) {
        float diff = std::fabs(got[i] - expected[i]);
        if (diff > rel_tol * std::max(1.0f, std::fabs(expected[i]))) {
            std::printf("  FAIL %s[%d]: got=%.6f expected=%.6f diff=%.2e\n",
                        name, i, got[i], expected[i], diff);
            ++errors;
        }
    }
    if (errors == 0) { ++tests_passed; std::printf("  PASS %s (n=%d)\n", name, n); }
    else { ++tests_failed; }
}

static void check_rel_f32_scalar(const char* name, float got, float expected, float rel_tol) {
    check_rel_f32(name, &got, &expected, 1, rel_tol);
}

static void fill_random(std::mt19937& rng, float* data, int n, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (int i = 0; i < n; ++i) data[i] = dist(rng);
}

// ---- Tests ----

// ppc_div: VSX divides; AltiVec refines a reciprocal estimate. Either must be
// within a couple of ulps of the correctly rounded quotient.
static void test_ppc_div() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> mant(1.0f, 2.0f);
    std::uniform_int_distribution<int> expo(-60, 60);
    int bad = 0;
    for (int i = 0; i < 4096 && bad < 3; ++i) {
        alignas(16) float a[4], b[4], q[4];
        for (int j = 0; j < 4; ++j) {
            a[j] = std::ldexp(mant(rng), expo(rng)) * ((rng() & 1) ? -1.0f : 1.0f);
            b[j] = std::ldexp(mant(rng), expo(rng));
        }
        forge::cpu::ppc_store(forge::cpu::ppc_div(forge::cpu::ppc_load(a), forge::cpu::ppc_load(b)), q);
        for (int j = 0; j < 4; ++j) {
            const float want = a[j] / b[j];
            if (std::fabs(q[j] - want) > 2.5e-7f * std::fabs(want)) {
                std::printf("  FAIL ppc_div %g / %g: got=%.9g want=%.9g\n", a[j], b[j], q[j], want);
                ++bad;
            }
        }
    }
    if (bad) ++tests_failed;
    else { ++tests_passed; std::printf("  PASS ppc_div (4096 x 4)\n"); }
}

static void test_elementwise() {
    std::mt19937 rng(42);
    const int N = 1024;
    float a[N], b[N], out_vsx[N], out_ref[N];

    // Test multiple sizes to cover all loop unrolling paths
    for (int n : {1, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 1024}) {
        fill_random(rng, a, n, 10.0f);
        fill_random(rng, b, n, 10.0f);

        // add
        forge::cpu::add_f32_vec(a, b, out_vsx, n);
        ref_add_f32_vec(a, b, out_ref, n);
        check_close_f32("add_f32_vec", out_vsx, out_ref, n, 1e-6f);

        // mul
        forge::cpu::mul_f32_vec(a, b, out_vsx, n);
        ref_mul_f32_vec(a, b, out_ref, n);
        check_close_f32("mul_f32_vec", out_vsx, out_ref, n, 1e-6f);

        // silu_mul
        fill_random(rng, a, n, 5.0f);
        fill_random(rng, b, n, 5.0f);
        forge::cpu::silu_mul_f32_vec(a, b, out_vsx, n);
        ref_silu_mul_f32_vec(a, b, out_ref, n);
        check_close_f32("silu_mul_f32_vec", out_vsx, out_ref, n, 1e-4f);

        // gelu_mul
        fill_random(rng, a, n, 5.0f);
        forge::cpu::gelu_mul_f32_vec(a, b, out_vsx, n);
        ref_gelu_mul_f32_vec(a, b, out_ref, n);
        check_close_f32("gelu_mul_f32_vec", out_vsx, out_ref, n, 1e-4f);
    }

    // Activations far outside the exp approximation's range must saturate,
    // not wrap the float exponent.
    for (int n : {64, 1024}) {
        fill_random(rng, a, n, 200.0f);
        fill_random(rng, b, n, 5.0f);
        forge::cpu::silu_mul_f32_vec(a, b, out_vsx, n);
        ref_silu_mul_f32_vec(a, b, out_ref, n);
        check_rel_f32("silu_mul_f32_vec (wide range)", out_vsx, out_ref, n, 1e-4f);
        forge::cpu::gelu_mul_f32_vec(a, b, out_vsx, n);
        ref_gelu_mul_f32_vec(a, b, out_ref, n);
        check_rel_f32("gelu_mul_f32_vec (wide range)", out_vsx, out_ref, n, 1e-4f);
    }
}

static void test_norm() {
    std::mt19937 rng(42);
    const int N = 512;
    float x[N], w[N], o_vsx[N], o_ref[N];

    for (int cols : {1, 7, 8, 15, 16, 63, 64, 127, 128, 512}) {
        fill_random(rng, x, cols, 5.0f);
        fill_random(rng, w, cols, 2.0f);

        // With weight
        forge::cpu::rms_norm_row_f32(x, w, o_vsx, cols, 1e-5f);
        ref_rms_norm_row_f32(x, w, o_ref, cols, 1e-5f);
        check_close_f32("rms_norm (weighted)", o_vsx, o_ref, cols, 1e-6f);

        // Without weight
        forge::cpu::rms_norm_row_f32(x, nullptr, o_vsx, cols, 1e-5f);
        ref_rms_norm_row_f32(x, nullptr, o_ref, cols, 1e-5f);
        check_close_f32("rms_norm (no weight)", o_vsx, o_ref, cols, 1e-6f);
    }
}

static void test_attn() {
    std::mt19937 rng(42);
    const int N = 1024;
    float a[N], b[N], acc[N];

    for (int n : {1, 7, 8, 31, 32, 127, 128, 1024}) {
        fill_random(rng, a, n, 3.0f);
        fill_random(rng, b, n, 3.0f);

        // dot
        float d_vsx = forge::cpu::dot_f32(a, b, n);
        float d_ref = ref_dot_f32(a, b, n);
        check_close_f32_scalar("dot_f32", d_vsx, d_ref, 1e-4f);

        // scale
        std::memcpy(acc, a, n * sizeof(float));
        forge::cpu::scale_f32(acc, n, 2.5f);
        float acc_ref[N];
        std::memcpy(acc_ref, a, n * sizeof(float));
        ref_scale_f32(acc_ref, n, 2.5f);
        check_close_f32("scale_f32", acc, acc_ref, n, 1e-6f);

        // fmadd
        std::memcpy(acc, a, n * sizeof(float));
        forge::cpu::fmadd_f32(acc, b, n, 0.75f);
        std::memcpy(acc_ref, a, n * sizeof(float));
        ref_fmadd_f32(acc_ref, b, n, 0.75f);
        check_close_f32("fmadd_f32", acc, acc_ref, n, 1e-5f);
    }
}

static void test_sampling() {
    std::mt19937 rng(42);
    const int N = 512;
    float data[N], data_vsx[N], data_ref[N], out_vsx[N], out_ref[N];

    for (int n : {1, 3, 4, 7, 8, 15, 16, 63, 64, 512}) {
        // argmax
        fill_random(rng, data, n, 100.0f);
        int am_vsx = forge::cpu::argmax_f32(data, n);
        int am_ref = ref_argmax_f32(data, n);
        check_eq_i32("argmax_f32", am_vsx, am_ref);

        // max
        float mx_vsx = forge::cpu::max_f32(data, n);
        float mx_ref = ref_max_f32(data, n);
        check_close_f32_scalar("max_f32", mx_vsx, mx_ref, 1e-6f);

        // softcap_and_argmax
        std::memcpy(data_vsx, data, n * sizeof(float));
        std::memcpy(data_ref, data, n * sizeof(float));
        int sca_vsx = forge::cpu::softcap_and_argmax_f32(data_vsx, n, 30.0f);
        int sca_ref = ref_softcap_and_argmax_f32(data_ref, n, 30.0f);
        check_eq_i32("softcap_and_argmax", sca_vsx, sca_ref);
        check_close_f32("softcap_values", data_vsx, data_ref, n, 3e-4f);

        // softcap_and_max
        std::memcpy(data_vsx, data, n * sizeof(float));
        std::memcpy(data_ref, data, n * sizeof(float));
        float scm_vsx = forge::cpu::softcap_and_max_f32(data_vsx, n, 30.0f);
        float scm_ref = ref_softcap_and_max_f32(data_ref, n, 30.0f);
        check_close_f32_scalar("softcap_and_max", scm_vsx, scm_ref, 3e-4f);
        check_close_f32("softcap_and_max_values", data_vsx, data_ref, n, 3e-4f);

        // exp_and_sum_f32 + scale_normalize
        fill_random(rng, data, n, 10.0f);
        float mx = forge::cpu::max_f32(data, n);
        float st_vsx = forge::cpu::exp_and_sum_f32(data, out_vsx, n, mx, 1.0f);
        float st_ref = ref_exp_and_sum_f32(data, out_ref, n, mx, 1.0f);
        // NOTE: fast-exp approximation has ~1.5% error — use same tolerance as values
        check_close_f32_scalar("exp_and_sum (sum)", st_vsx, st_ref, 1e-1f);
        // NOTE: fast-exp approximation has ~1.5% error, use looser tolerance
        check_close_f32("exp_and_sum (values)", out_vsx, out_ref, n, 2e-2f);

        forge::cpu::scale_normalize_f32(out_vsx, n, 1.0f / st_vsx);
        ref_scale_normalize_f32(out_ref, n, 1.0f / st_ref);
        check_close_f32("scale_normalize", out_vsx, out_ref, n, 2e-2f);

        // Logits spread far below the max (exp underflows to ~0) must not
        // wrap the float exponent.
        fill_random(rng, data, n, 300.0f);
        mx = forge::cpu::max_f32(data, n);
        st_vsx = forge::cpu::exp_and_sum_f32(data, out_vsx, n, mx, 1.0f);
        st_ref = ref_exp_and_sum_f32(data, out_ref, n, mx, 1.0f);
        check_close_f32_scalar("exp_and_sum (wide range, sum)", st_vsx, st_ref, 1e-1f);
        check_close_f32("exp_and_sum (wide range, values)", out_vsx, out_ref, n, 2e-2f);
    }
}

static void test_kv() {
    std::mt19937 rng(42);
    const int max_dim = 128;
    float kv_data[4 * 8 * max_dim];
    float out_vsx[4 * 16 * max_dim];
    float out_ref[4 * 16 * max_dim];

    // Test: seq_len=1..4, heads=16, kv_heads=8, head_dim=8..128
    for (int seq : {1, 2, 4}) {
        for (int hd : {8, 16, 64, 128}) {
            int num_heads = 16;
            int num_kv_heads = 8;
            fill_random(rng, kv_data, seq * num_kv_heads * hd, 5.0f);

            forge::cpu::expand_kv_heads_f32(kv_data, out_vsx, seq, num_heads, num_kv_heads, hd);
            ref_expand_kv_heads_f32(kv_data, out_ref, seq, num_heads, num_kv_heads, hd);
            check_close_f32("expand_kv_heads_f32", out_vsx, out_ref, seq * num_heads * hd, 1e-6f);
        }
    }
}

// ---- Quantized Dot Product & GEMV Reference Implementations ----

static float fp16_to_f32_ref(uint16_t bits) {
    uint32_t sign     = (bits >> 15) & 1;
    uint32_t exponent = (bits >> 10) & 0x1F;
    uint32_t mantissa = bits & 0x3FF;
    float value;
    if (exponent == 0) value = std::ldexp((float)mantissa / 1024.0f, -14);
    else value = std::ldexp(1.0f + (float)mantissa / 1024.0f, (int)exponent - 15);
    return sign ? -value : value;
}

// Reference for the 32-element formats: dequantize the weight row with the
// scalar routine (the ground truth for the block layout) and dot it with the
// dequantized activations.
using DequantRowFn = void (*)(const uint8_t*, float*, int, int);
static float ref_vec_dot_dequant(DequantRowFn dequant, const uint8_t* w_row,
                                 const forge::cpu::block_q8_0_act* act, int nb) {
    std::vector<float> w((size_t)nb * 32);
    dequant(w_row, w.data(), nb * 32, 0);
    double acc = 0.0;
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < 32; ++j)
            acc += (double)w[(size_t)i * 32 + j] * act[i].qs[j] * act[i].d;
    return (float)acc;
}

static float ref_vec_dot_q4_0_q8_0(const uint8_t* w_row,
                                   const forge::cpu::block_q8_0_act* act, int nb) {
    return ref_vec_dot_dequant(forge::ops::dequantize_q4_0_row, w_row, act, nb);
}
static float ref_vec_dot_q4_1_q8_0(const uint8_t* w_row,
                                   const forge::cpu::block_q8_0_act* act, int nb) {
    return ref_vec_dot_dequant(forge::ops::dequantize_q4_1_row, w_row, act, nb);
}
static float ref_vec_dot_q5_0_q8_0(const uint8_t* w_row,
                                   const forge::cpu::block_q8_0_act* act, int nb) {
    return ref_vec_dot_dequant(forge::ops::dequantize_q5_0_row, w_row, act, nb);
}
static float ref_vec_dot_q5_1_q8_0(const uint8_t* w_row,
                                   const forge::cpu::block_q8_0_act* act, int nb) {
    return ref_vec_dot_dequant(forge::ops::dequantize_q5_1_row, w_row, act, nb);
}

// Scalar vec_dot_q8_0_q8_0
// Q8_0 block = 34 bytes: d[2] fp16 + qs[32] signed int8
static float ref_vec_dot_q8_0_q8_0(const uint8_t* w_row,
                                    const forge::cpu::block_q8_0_act* act,
                                    int nb) {
    float result = 0.0f;
    for (int i = 0; i < nb; ++i) {
        uint16_t ws;
        std::memcpy(&ws, w_row + i * 34, 2);
        float scale = fp16_to_f32_ref(ws) * act[i].d;
        const int8_t* wqs = (const int8_t*)(w_row + i * 34 + 2);
        int dot = 0;
        for (int j = 0; j < 32; ++j) dot += (int)wqs[j] * (int)act[i].qs[j];
        result += scale * (float)dot;
    }
    return result;
}

// fp16 encoding helper
static uint16_t encode_fp16(float val) {
    union { float f; uint32_t u; } fu; fu.f = val;
    uint32_t s = (fu.u >> 31) & 1;
    int e = ((fu.u >> 23) & 0xFF) - 127;
    uint32_t m = (fu.u & 0x7FFFFF);
    if (e <= -14) return (uint16_t)(s << 15) | (uint16_t)(((m | 0x800000) >> (-e + 1)) >> 13);
    else if (e <= 15) return (uint16_t)(s << 15) | (uint16_t)((e + 15) << 10) | (uint16_t)(m >> 13);
    else return (uint16_t)(s << 15) | 0x7BFF;
}

// Create synthetic Q8_0_act blocks from random floats
static void make_q8_0_act(std::mt19937& rng, forge::cpu::block_q8_0_act* act, int nb) {
    for (int i = 0; i < nb; ++i) {
        float src[32];
        fill_random(rng, src, 32, 3.0f);
        forge::cpu::quantize_row_q8_0_act(src, act + i, 32);
    }
}

// Create synthetic Q4_0 weight blocks from random floats
static void make_q4_0_blocks(std::mt19937& rng, uint8_t* w, int nb) {
    for (int i = 0; i < nb; ++i) {
        float src[32];
        fill_random(rng, src, 32, 3.0f);
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { float v = std::fabs(src[j]); if (v > amax) amax = v; }
        float d = amax / 7.0f;
        float id = (amax > 0.0f) ? 1.0f / d : 0.0f;

        uint8_t* blk = w + i * 18;
        uint16_t f16 = encode_fp16(d);
        std::memcpy(blk, &f16, 2);
        // Quantize to 4-bit nibbles
        for (int j = 0; j < 32; ++j) {
            float x = src[j] * id;
            int q = (int)((x >= 0) ? (x + 0.5f) : (x - 0.5f));
            if (q > 7) q = 7; if (q < -8) q = -8;
            uint8_t nib = (uint8_t)(q + 8);
            // ggml layout: byte j holds e_j (low nibble) and e_{j+16} (high)
            int byte_idx = j % 16;
            if (j < 16) blk[2 + byte_idx] = (blk[2 + byte_idx] & 0xF0) | (nib & 0x0F);
            else blk[2 + byte_idx] = (blk[2 + byte_idx] & 0x0F) | (nib << 4);
        }
    }
}

// Create Q8_0 weight blocks
static void make_q8_0_blocks(std::mt19937& rng, uint8_t* w, int nb) {
    for (int i = 0; i < nb; ++i) {
        float src[32];
        fill_random(rng, src, 32, 3.0f);
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { float v = std::fabs(src[j]); if (v > amax) amax = v; }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? 1.0f / d : 0.0f;
        uint16_t f16 = encode_fp16(d);
        std::memcpy(w + i * 34, &f16, 2);
        int8_t* qs = (int8_t*)(w + i * 34 + 2);
        for (int j = 0; j < 32; ++j) {
            float x = src[j] * id;
            int q = (int)((x >= 0) ? (x + 0.5f) : (x - 0.5f));
            if (q > 127) q = 127; if (q < -128) q = -128;
            qs[j] = (int8_t)q;
        }
    }
}

// Create synthetic Q4_1 weight blocks from random floats
static void make_q4_1_blocks(std::mt19937& rng, uint8_t* w, int nb) {
    for (int i = 0; i < nb; ++i) {
        float src[32];
        fill_random(rng, src, 32, 3.0f);
        float amax = 0.0f, amin = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (src[j] > amax) amax = src[j];
            if (src[j] < amin) amin = src[j];
        }
        float d = (amax - amin) / 15.0f;
        float m = amin;
        float id = (d > 0.0f) ? 1.0f / d : 0.0f;

        uint16_t f16_d = encode_fp16(d);
        uint16_t f16_m = encode_fp16(m);
        std::memcpy(w + i * 20, &f16_d, 2);
        std::memcpy(w + i * 20 + 2, &f16_m, 2);

        uint8_t* qs = w + i * 20 + 4;
        for (int j = 0; j < 16; ++j) qs[j] = 0;
        for (int j = 0; j < 32; ++j) {
            float x = (src[j] - m) * id;
            int qv = (int)((x >= 0) ? (x + 0.5f) : (x - 0.5f));
            if (qv > 15) qv = 15; if (qv < 0) qv = 0;
            int byte_idx = j % 16;
            if (j < 16) qs[byte_idx] = (qs[byte_idx] & 0xF0) | (qv & 0x0F);
            else qs[byte_idx] = (qs[byte_idx] & 0x0F) | (qv << 4);
        }
    }
}

// Create synthetic Q5_0 weight blocks from random floats
static void make_q5_0_blocks(std::mt19937& rng, uint8_t* w, int nb) {
    for (int i = 0; i < nb; ++i) {
        float src[32];
        fill_random(rng, src, 32, 3.0f);
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { float v = std::fabs(src[j]); if (v > amax) amax = v; }
        float d = amax / 16.0f;
        float id = (amax > 0.0f) ? 1.0f / d : 0.0f;

        uint8_t* blk = w + i * 22;
        uint16_t f16 = encode_fp16(d);
        std::memcpy(blk, &f16, 2);
        uint8_t* qh = blk + 2;
        uint8_t* qs = blk + 6;
        for (int j = 0; j < 4; ++j) qh[j] = 0;
        for (int j = 0; j < 16; ++j) qs[j] = 0;
        for (int j = 0; j < 32; ++j) {
            float x = src[j] * id;
            int q = (int)((x >= 0) ? (x + 0.5f) : (x - 0.5f));
            if (q > 15) q = 15; if (q < -16) q = -16;
            int val = q + 16;
            int nib = val & 0x0F;
            int bit5 = (val >> 4) & 1;
            int byte_idx = j % 16;
            if (j < 16) qs[byte_idx] = (qs[byte_idx] & 0xF0) | (nib & 0x0F);
            else qs[byte_idx] = (qs[byte_idx] & 0x0F) | (nib << 4);
            if (bit5) qh[j / 8] |= (uint8_t)(1 << (j % 8));
        }
    }
}

// Create synthetic Q5_1 weight blocks from random floats
static void make_q5_1_blocks(std::mt19937& rng, uint8_t* w, int nb) {
    for (int i = 0; i < nb; ++i) {
        float src[32];
        fill_random(rng, src, 32, 3.0f);
        float amax = 0.0f, amin = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (src[j] > amax) amax = src[j];
            if (src[j] < amin) amin = src[j];
        }
        float d = (amax - amin) / 31.0f;
        float m = amin;
        float id = (d > 0.0f) ? 1.0f / d : 0.0f;

        uint8_t* blk = w + i * 24;
        uint16_t f16_d = encode_fp16(d);
        uint16_t f16_m = encode_fp16(m);
        std::memcpy(blk, &f16_d, 2);
        std::memcpy(blk + 2, &f16_m, 2);
        uint8_t* qh = blk + 4;
        uint8_t* qs = blk + 8;
        for (int j = 0; j < 4; ++j) qh[j] = 0;
        for (int j = 0; j < 16; ++j) qs[j] = 0;
        for (int j = 0; j < 32; ++j) {
            float x = (src[j] - m) * id;
            int qv = (int)((x >= 0) ? (x + 0.5f) : (x - 0.5f));
            if (qv > 31) qv = 31; if (qv < 0) qv = 0;
            int nib = qv & 0x0F;
            int bit5 = (qv >> 4) & 1;
            int byte_idx = j % 16;
            if (j < 16) qs[byte_idx] = (qs[byte_idx] & 0xF0) | (nib & 0x0F);
            else qs[byte_idx] = (qs[byte_idx] & 0x0F) | (nib << 4);
            if (bit5) qh[j / 8] |= (uint8_t)(1 << (j % 8));
        }
    }
}

// ---- Quantized Dot Product Tests ----

static void test_vec_dot_q4_0() {
    std::mt19937 rng(42);
    for (int nb : {1, 2, 4, 8, 16}) {
        int K = nb * 32;
        std::vector<uint8_t> w_blocks(nb * 18);
        std::vector<forge::cpu::block_q8_0_act> act(nb);
        make_q4_0_blocks(rng, w_blocks.data(), nb);
        make_q8_0_act(rng, act.data(), nb);

        float vsx = forge::cpu::vec_dot_q4_0_q8_0_vsx(w_blocks.data(), act.data(), nb);
        float ref = ref_vec_dot_q4_0_q8_0(w_blocks.data(), act.data(), nb);
        check_rel_f32_scalar("vec_dot_q4_0_q8_0", vsx, ref, 1e-5f);
    }
}

static void test_vec_dot_q8_0() {
    std::mt19937 rng(42);
    for (int nb : {1, 2, 4, 8, 16}) {
        std::vector<uint8_t> w_blocks(nb * 34);
        std::vector<forge::cpu::block_q8_0_act> act(nb);
        make_q8_0_blocks(rng, w_blocks.data(), nb);
        make_q8_0_act(rng, act.data(), nb);

        float vsx = forge::cpu::vec_dot_q8_0_q8_0_vsx(w_blocks.data(), act.data(), nb);
        float ref = ref_vec_dot_q8_0_q8_0(w_blocks.data(), act.data(), nb);
        check_close_f32_scalar("vec_dot_q8_0_q8_0", vsx, ref, 1e-5f);
    }
}

static void test_vec_dot_q4_1() {
    std::mt19937 rng(42);
    for (int nb : {1, 2, 4, 8, 16}) {
        std::vector<uint8_t> w_blocks(nb * 20);
        std::vector<forge::cpu::block_q8_0_act> act(nb);
        make_q4_1_blocks(rng, w_blocks.data(), nb);
        make_q8_0_act(rng, act.data(), nb);

        float vsx = forge::cpu::vec_dot_q4_1_q8_0_vsx(w_blocks.data(), act.data(), nb);
        float ref = ref_vec_dot_q4_1_q8_0(w_blocks.data(), act.data(), nb);
        check_rel_f32_scalar("vec_dot_q4_1_q8_0", vsx, ref, 1e-5f);
    }
}

// ---- GEMV Tests ----

static void test_gemv_fp32() {
    std::mt19937 rng(42);
    for (int K : {8, 32, 64, 128}) {
        for (int N : {1, 4, 8, 16}) {
            std::vector<float> a(K), b(N * K), out_vsx(N), out_ref(N);
            fill_random(rng, a.data(), K, 3.0f);
            fill_random(rng, b.data(), N * K, 3.0f);

            forge::cpu::gemv_fp32_transB_vsx(a.data(), b.data(), out_vsx.data(), 1, K, N);

            // Reference: out[n] = sum_k(a[k] * b[n*K+k])
            for (int n = 0; n < N; ++n) {
                out_ref[n] = 0.0f;
                for (int k = 0; k < K; ++k) out_ref[n] += a[k] * b[n * K + k];
            }
            check_close_f32("gemv_fp32_transB", out_vsx.data(), out_ref.data(), N, 1e-4f);
        }
    }
}

static void test_gemv_q4_0() {
    std::mt19937 rng(42);
    for (int nb : {1, 4, 8}) {
        int K = nb * 32;
        for (int N : {1, 3, 5, 8}) {
            std::vector<float> a(K);
            fill_random(rng, a.data(), K, 3.0f);

            std::vector<uint8_t> w_blocks(N * nb * 18);
            for (int n = 0; n < N; ++n) {
                make_q4_0_blocks(rng, w_blocks.data() + n * nb * 18, nb);
            }

            std::vector<float> out_vsx(N), out_ref(N, 0.0f);
            forge::cpu::gemv_q4_0_transB_vsx(a.data(), w_blocks.data(), out_vsx.data(), 1, K, N);

            // Reference: same as vec_dot for each row
            std::vector<forge::cpu::block_q8_0_act> q8_act(nb);
            forge::cpu::quantize_row_q8_0_act(a.data(), q8_act.data(), K);
            for (int n = 0; n < N; ++n) {
                out_ref[n] = ref_vec_dot_q4_0_q8_0(
                    w_blocks.data() + n * nb * 18, q8_act.data(), nb);
            }
            check_rel_f32("gemv_q4_0_transB", out_vsx.data(), out_ref.data(), N, 1e-5f);
        }
    }
}

static void test_gemv_q8_0() {
    std::mt19937 rng(42);
    for (int nb : {1, 4, 8}) {
        int K = nb * 32;
        for (int N : {1, 3, 5, 8}) {
            std::vector<float> a(K);
            fill_random(rng, a.data(), K, 3.0f);

            std::vector<uint8_t> w_blocks(N * nb * 34);
            for (int n = 0; n < N; ++n) {
                make_q8_0_blocks(rng, w_blocks.data() + n * nb * 34, nb);
            }

            std::vector<float> out_vsx(N), out_ref(N, 0.0f);
            forge::cpu::gemv_q8_0_transB_vsx(a.data(), w_blocks.data(), out_vsx.data(), 1, K, N);

            // Reference: same as vec_dot for each row
            std::vector<forge::cpu::block_q8_0_act> q8_act(nb);
            forge::cpu::quantize_row_q8_0_act(a.data(), q8_act.data(), K);
            for (int n = 0; n < N; ++n) {
                out_ref[n] = ref_vec_dot_q8_0_q8_0(
                    w_blocks.data() + n * nb * 34, q8_act.data(), nb);
            }
            check_close_f32("gemv_q8_0_transB", out_vsx.data(), out_ref.data(), N, 1e-4f);
        }
    }
}

static void test_gemv_q5_0() {
    std::mt19937 rng(42);
    for (int nb : {1, 4, 8}) {
        int K = nb * 32;
        for (int N : {1, 3, 5, 8}) {
            std::vector<float> a(K);
            fill_random(rng, a.data(), K, 3.0f);

            std::vector<uint8_t> w_blocks(N * nb * 22);
            for (int n = 0; n < N; ++n) {
                make_q5_0_blocks(rng, w_blocks.data() + n * nb * 22, nb);
            }

            std::vector<float> out_vsx(N), out_ref(N, 0.0f);
            forge::cpu::gemv_q5_0_transB_vsx(a.data(), w_blocks.data(), out_vsx.data(), 1, K, N);

            std::vector<forge::cpu::block_q8_0_act> q8_act(nb);
            forge::cpu::quantize_row_q8_0_act(a.data(), q8_act.data(), K);
            for (int n = 0; n < N; ++n) {
                out_ref[n] = ref_vec_dot_q5_0_q8_0(
                    w_blocks.data() + n * nb * 22, q8_act.data(), nb);
            }
            check_rel_f32("gemv_q5_0_transB", out_vsx.data(), out_ref.data(), N, 1e-5f);
        }
    }
}

static void test_gemv_q5_1() {
    std::mt19937 rng(42);
    for (int nb : {1, 4, 8}) {
        int K = nb * 32;
        for (int N : {1, 3, 5, 8}) {
            std::vector<float> a(K);
            fill_random(rng, a.data(), K, 3.0f);

            std::vector<uint8_t> w_blocks(N * nb * 24);
            for (int n = 0; n < N; ++n) {
                make_q5_1_blocks(rng, w_blocks.data() + n * nb * 24, nb);
            }

            std::vector<float> out_vsx(N), out_ref(N, 0.0f);
            forge::cpu::gemv_q5_1_transB_vsx(a.data(), w_blocks.data(), out_vsx.data(), 1, K, N);

            std::vector<forge::cpu::block_q8_0_act> q8_act(nb);
            forge::cpu::quantize_row_q8_0_act(a.data(), q8_act.data(), K);
            for (int n = 0; n < N; ++n) {
                out_ref[n] = ref_vec_dot_q5_1_q8_0(
                    w_blocks.data() + n * nb * 24, q8_act.data(), nb);
            }
            check_rel_f32("gemv_q5_1_transB", out_vsx.data(), out_ref.data(), N, 1e-5f);
        }
    }
}

// ---- K-quant GEMM Tests ----

// Random K-quant blocks: random bytes everywhere, then sane positive fp16
// values at the given scale offsets (in host order, as the kernels read them).
static void make_random_kquant_blocks(std::mt19937& rng, uint8_t* w, int nblocks,
                                      int block_bytes, std::initializer_list<int> f16_offsets) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.01f, 0.1f);
    for (int i = 0; i < nblocks * block_bytes; ++i) w[i] = (uint8_t)byte(rng);
    for (int b = 0; b < nblocks; ++b)
        for (int off : f16_offsets) {
            uint16_t h = encode_fp16(scale(rng));
            std::memcpy(w + (size_t)b * block_bytes + off, &h, 2);
        }
}

// out[m][n] = sum_k dequant(w[n])[k] * dequant(q8_K(a[m]))[k]
static void ref_gemm_kquant(DequantRowFn dequant, const float* a, const uint8_t* w,
                            float* out, int M, int K, int N) {
    const int nb = K / 256;
    std::vector<forge::cpu::block_q8_K> q8((size_t)nb);
    std::vector<float> wrow(K);
    for (int m = 0; m < M; ++m) {
        forge::cpu::quantize_row_q8_K(a + (size_t)m * K, q8.data(), K);
        for (int n = 0; n < N; ++n) {
            dequant(w, wrow.data(), K, n);
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)wrow[k] * q8[k / 256].qs[k % 256] * q8[k / 256].d;
            out[(size_t)m * N + n] = (float)acc;
        }
    }
}

using GemmFn = void (*)(const float*, const uint8_t*, float*, int, int, int);
static void test_gemm_kquant(const char* name, GemmFn gemm, DequantRowFn dequant,
                             int block_bytes, std::initializer_list<int> f16_offsets) {
    std::mt19937 rng(7);
    for (int nb : {1, 2, 4}) {
        const int K = nb * 256;
        for (int M : {1, 3}) {
            for (int N : {1, 5, 8}) {
                std::vector<float> a((size_t)M * K);
                fill_random(rng, a.data(), M * K, 2.0f);
                std::vector<uint8_t> w((size_t)N * nb * block_bytes);
                make_random_kquant_blocks(rng, w.data(), N * nb, block_bytes, f16_offsets);
                std::vector<float> out((size_t)M * N), ref((size_t)M * N);
                gemm(a.data(), w.data(), out.data(), M, K, N);
                ref_gemm_kquant(dequant, a.data(), w.data(), ref.data(), M, K, N);
                check_rel_f32(name, out.data(), ref.data(), M * N, 1e-4f);
            }
        }
    }
}

int main() {
    std::printf("=== PPC64 VSX Kernel Unit Tests ===\n\n");

    std::printf("--- SIMD helpers ---\n");
    test_ppc_div();

    std::printf("\n--- Elementwise Kernels ---\n");
    test_elementwise();

    std::printf("\n--- RMS Norm Kernel ---\n");
    test_norm();

    std::printf("\n--- Attention Kernels ---\n");
    test_attn();

    std::printf("\n--- Sampling Kernels ---\n");
    test_sampling();

    std::printf("\n--- KV Cache Kernels ---\n");
    test_kv();

    std::printf("\n--- Quantized Dot Products ---\n");
    test_vec_dot_q4_0();
    test_vec_dot_q8_0();
    test_vec_dot_q4_1();

    std::printf("\n--- GEMV Kernels ---\n");
    test_gemv_fp32();
    test_gemv_q4_0();
    test_gemv_q8_0();
    test_gemv_q5_0();
    test_gemv_q5_1();

    std::printf("\n--- K-quant GEMM Kernels ---\n");
    test_gemm_kquant("gemm_q4_K", forge::cpu::gemm_q4_K_vsx, forge::ops::dequantize_q4_k_row,
                     144, {0, 2});
    test_gemm_kquant("gemm_q6_K", forge::cpu::gemm_q6_K_vsx, forge::ops::dequantize_q6_k_row,
                     210, {208});
    test_gemm_kquant("gemm_q2_K", forge::cpu::gemm_q2_K_vsx, forge::ops::dequantize_q2_k_row,
                     84, {80, 82});
    test_gemm_kquant("gemm_q3_K", forge::cpu::gemm_q3_K_vsx, forge::ops::dequantize_q3_k_row,
                     110, {108});
    test_gemm_kquant("gemm_q5_K", forge::cpu::gemm_q5_K_vsx, forge::ops::dequantize_q5_k_row,
                     176, {0, 2});

    std::printf("\n=== Results: %d passed, %d failed ===\n", tests_passed, tests_failed);
    return tests_failed > 0 ? 1 : 0;
}
