#include "cpu/common/thread_pool.h"
#include "forge/inference/layers/rope_executor.h"

#include <cmath>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/operators.h"


namespace forge {

// ============================================================================
// CPU RoPE helpers (行为与 GenericEngine 内原 file-local 版本一致)
// ============================================================================

// The angles depend only on (position, dimension), never on the head, so
// cos/sin are computed once per position and shared by every q and k head
// (previously pow/cos/sin ran num_heads * head_dim / 2 times per token). The
// expressions are unchanged, so the results are bit-identical. The rotation
// loops run along contiguous dimensions and vectorize.
static void rope_angles(int64_t pos, int half, const float* inv_freq, float* c, float* sn) {
    for (int d = 0; d < half; ++d) {
        const float angle = pos * inv_freq[d];
        c[d] = std::cos(angle);
        sn[d] = std::sin(angle);
    }
}

// dst[d], dst[d + half] = rotate(src[d], src[d + half]) for d < half; dims in
// [2 * half, head_dim) are copied when copy_tail is set.
static inline void rope_rotate_head(const float* src, float* dst, int half, int head_dim,
                                    const float* c, const float* sn, bool copy_tail) {
    for (int d = 0; d < half; ++d) {
        const float x0 = src[d];
        const float x1 = src[d + half];
        dst[d] = x0 * c[d] - x1 * sn[d];
        dst[d + half] = x0 * sn[d] + x1 * c[d];
    }
    if (copy_tail)
        for (int d = 2 * half; d < head_dim; ++d)
            dst[d] = src[d];
}

// Rotate-half RoPE over seq_len positions with per-dimension inverse
// frequencies; k heads are rotated for h < min(num_heads, num_kv_heads) as
// before.
static void apply_rope_halves_cpu(const float* q_data, const float* k_data, float* q_out,
                                  float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                  int head_dim, int half, int64_t start_pos,
                                  const std::vector<float>& inv_freq, bool copy_tail,
                                  bool all_kv_heads, float mscale = 1.0f) {
    const int q_stride = num_heads * head_dim;
    const int k_stride = num_kv_heads * head_dim;
    const int k_heads = all_kv_heads ? num_kv_heads
                                     : (num_kv_heads < num_heads ? num_kv_heads : num_heads);
    auto one = [&](int s) {
        std::vector<float> cs(2 * (size_t)half);
        float* c = cs.data();
        float* sn = cs.data() + half;
        rope_angles(start_pos + s, half, inv_freq.data(), c, sn);
        if (mscale != 1.0f)
            for (int d = 0; d < 2 * half; ++d)
                cs[d] *= mscale;
        for (int h = 0; h < num_heads; ++h) {
            const size_t o = (size_t)s * q_stride + (size_t)h * head_dim;
            rope_rotate_head(q_data + o, q_out + o, half, head_dim, c, sn, copy_tail);
        }
        for (int h = 0; h < k_heads; ++h) {
            const size_t o = (size_t)s * k_stride + (size_t)h * head_dim;
            rope_rotate_head(k_data + o, k_out + o, half, head_dim, c, sn, copy_tail);
        }
    };
    if (seq_len > 1)
        cpu::parallel_for(seq_len, one);
    else
        one(0);
}

static void apply_rope_standard_cpu(const float* q_data, const float* k_data, float* q_out,
                                    float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                    int head_dim, int64_t start_pos, float theta) {
    const int half_dim = head_dim / 2;
    std::vector<float> inv_freq(half_dim);
    for (int d = 0; d < half_dim; ++d)
        inv_freq[d] = 1.0f / std::pow(theta, 2.0f * d / head_dim);
    apply_rope_halves_cpu(q_data, k_data, q_out, k_out, seq_len, num_heads, num_kv_heads,
                          head_dim, half_dim, start_pos, inv_freq, false, false);
}

static void apply_rope_neox_cpu(const float* q_data, const float* k_data, float* q_out,
                                float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                int head_dim, int64_t start_pos, float theta) {
    apply_rope_standard_cpu(q_data, k_data, q_out, k_out, seq_len, num_heads, num_kv_heads,
                            head_dim, start_pos, theta);
}

static void apply_rope_mrope_cpu(const float* q_data, const float* k_data, float* q_out,
                                 float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                 int head_dim, int n_rot, int64_t start_pos, float theta) {
    const int half_rot = n_rot / 2;
    const float theta_scale = 1.0f / theta;
    std::vector<float> inv_freq(half_rot);
    for (int d = 0; d < half_rot; ++d)
        inv_freq[d] = std::pow(theta_scale, 2.0f * d / n_rot);
    apply_rope_halves_cpu(q_data, k_data, q_out, k_out, seq_len, num_heads, num_kv_heads,
                          head_dim, half_rot, start_pos, inv_freq, true, true);
}

// Proportional RoPE: same as NeoX but with per-dimension frequency scaling factors.
static void apply_rope_proportional_cpu(const float* q_data, const float* k_data, float* q_out,
                                        float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                        int head_dim, int64_t start_pos, float theta,
                                        const float* freq_factors) {
    const int half_dim = head_dim / 2;
    std::vector<float> inv_freq(half_dim);
    for (int d = 0; d < half_dim; ++d) {
        const float base_freq = 1.0f / std::pow(theta, 2.0f * d / head_dim);
        inv_freq[d] = freq_factors ? base_freq / freq_factors[d] : base_freq;
    }
    apply_rope_halves_cpu(q_data, k_data, q_out, k_out, seq_len, num_heads, num_kv_heads,
                          head_dim, half_dim, start_pos, inv_freq, false, false);
}

// NeoX (half-split) RoPE on the first n_rot dimensions of each head, with optional
// per-dimension frequency divisors and a magnitude scale on the rotated part. The
// remaining dimensions are copied unscaled (ggml_rope_ext semantics).
static void apply_rope_neox_ext_cpu(const float* q_data, const float* k_data, float* q_out,
                                    float* k_out, int seq_len, int num_heads, int num_kv_heads,
                                    int head_dim, int n_rot, int64_t start_pos, float theta,
                                    const float* freq_factors, float attn_factor) {
    const int half = n_rot / 2;
    std::vector<float> inv_freq(half);
    for (int d = 0; d < half; ++d) {
        const float f = 1.0f / std::pow(theta, 2.0f * d / n_rot);
        inv_freq[d] = freq_factors ? f / freq_factors[d] : f;
    }
    apply_rope_halves_cpu(q_data, k_data, q_out, k_out, seq_len, num_heads, num_kv_heads,
                          head_dim, half, start_pos, inv_freq, true, true, attn_factor);
}

void RopeExecutor::select_model_factors(const WeightStore& store, const ModelConfig& cfg,
                                        int n_ctx) {
    if (n_ctx == factors_n_ctx_)
        return;
    factors_n_ctx_ = n_ctx;
    TensorPtr f = store.get("rope_freqs");
    if (!f) {
        const bool use_long = cfg.rope_orig_ctx > 0 && n_ctx > cfg.rope_orig_ctx;
        f = store.get(use_long ? "rope_factors_long" : "rope_factors_short");
    }
    if (f && is_quantized_type(f->dtype()))
        f = ops::dequantize_weight(f);
    set_rope_freqs(f);
}

const float* RopeExecutor::freq_factors_cpu() {
    if (!rope_freqs_) return nullptr;
    if (rope_freqs_->device() == DeviceType::CUDA) {
        rope_freqs_cpu_ =
            std::make_shared<Tensor>(DataType::FP32, rope_freqs_->shape(), DeviceType::CPU);
        rope_freqs_cpu_->copy_from(*rope_freqs_);
    } else {
        rope_freqs_cpu_ = rope_freqs_;
    }
    return static_cast<const float*>(rope_freqs_cpu_->data());
}

RopeExecutor::Result RopeExecutor::apply(const TensorPtr& q, const TensorPtr& k,
                                        const ModelConfig& cfg, int64_t start_pos, int seq_len,
                                        DeviceType dev) {
    int num_heads = cfg.num_heads;
    int num_kv_heads = cfg.num_kv_heads;
    int head_dim = cfg.head_dim;

    // Determine RopeType
    RopeType rope_type = cfg.rope_type;
    if (cfg.use_mrope) {
        rope_type = RopeType::MRoPE;
    } else if (cfg.use_neox_rope) {
        rope_type = RopeType::NeoX;
    }

    auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), dev);
    auto k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), dev);

    // 显式 rope_dimension_count 优先 (partial rope / mrope): Qwen3 系 DFlash
    // 转换器把旋转维度放在 rope.dimension_sections ([64,0,0,0] → 64), 不解析时
    // 回退 head_dim 会让位置编码错用全头维。qwen3vl 解析器保证该字段非零,
    // 其余架构为 0 时回退 head_dim, 行为不变。
    int n_rot = cfg.rope_dimension_count > 0 ? cfg.rope_dimension_count : head_dim;
    if (n_rot <= 0) n_rot = head_dim;
    // Partial rotation, per-dimension factors or a magnitude scale on a NeoX model.
    const bool neox_ext = rope_type == RopeType::NeoX &&
                          (rope_freqs_ || n_rot != head_dim || cfg.rope_attn_factor != 1.0f);

    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        // For MRoPE with partial rotation or when QK-norm forced Q/K to CPU,
        // fall back to CPU RoPE
        bool use_cpu_rope = neox_ext || (rope_type == RopeType::MRoPE && n_rot < head_dim) ||
                            q->device() != DeviceType::CUDA || k->device() != DeviceType::CUDA;

        if (use_cpu_rope) {
            auto to_cpu = [](const TensorPtr& t) {
                if (t->device() == DeviceType::CPU) return t;
                auto c = std::make_shared<Tensor>(DataType::FP32, t->shape(), DeviceType::CPU);
                c->copy_from(*t);
                return c;
            };
            auto q_cpu = to_cpu(q);
            auto k_cpu = to_cpu(k);
            auto q_rope_cpu =
                std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CPU);
            auto k_rope_cpu =
                std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CPU);

            if (rope_type == RopeType::MRoPE) {
                apply_rope_mrope_cpu(static_cast<const float*>(q_cpu->data()),
                                     static_cast<const float*>(k_cpu->data()),
                                     static_cast<float*>(q_rope_cpu->data()),
                                     static_cast<float*>(k_rope_cpu->data()), seq_len, num_heads,
                                     num_kv_heads, head_dim, n_rot, start_pos, cfg.rope_theta);
            } else if (neox_ext) {
                apply_rope_neox_ext_cpu(static_cast<const float*>(q_cpu->data()),
                                        static_cast<const float*>(k_cpu->data()),
                                        static_cast<float*>(q_rope_cpu->data()),
                                        static_cast<float*>(k_rope_cpu->data()), seq_len,
                                        num_heads, num_kv_heads, head_dim, n_rot, start_pos,
                                        cfg.rope_theta, freq_factors_cpu(), cfg.rope_attn_factor);
            } else if (rope_type == RopeType::NeoX) {
                apply_rope_neox_cpu(static_cast<const float*>(q_cpu->data()),
                                    static_cast<const float*>(k_cpu->data()),
                                    static_cast<float*>(q_rope_cpu->data()),
                                    static_cast<float*>(k_rope_cpu->data()), seq_len, num_heads,
                                    num_kv_heads, head_dim, start_pos, cfg.rope_theta);
            } else if (rope_type == RopeType::Proportional) {
                apply_rope_proportional_cpu(
                    static_cast<const float*>(q_cpu->data()),
                    static_cast<const float*>(k_cpu->data()),
                    static_cast<float*>(q_rope_cpu->data()),
                    static_cast<float*>(k_rope_cpu->data()), seq_len, num_heads, num_kv_heads,
                    head_dim, start_pos, cfg.rope_theta, freq_factors_cpu());
            } else if (rope_type == RopeType::None) {
                q_rope_cpu->copy_from(*q_cpu);
                k_rope_cpu->copy_from(*k_cpu);
            } else {
                apply_rope_standard_cpu(static_cast<const float*>(q_cpu->data()),
                                        static_cast<const float*>(k_cpu->data()),
                                        static_cast<float*>(q_rope_cpu->data()),
                                        static_cast<float*>(k_rope_cpu->data()), seq_len, num_heads,
                                        num_kv_heads, head_dim, start_pos, cfg.rope_theta);
            }
            q_rope->copy_from(*q_rope_cpu);
            k_rope->copy_from(*k_rope_cpu);
        } else {
            // CUDA kernel path (standard/NeoX — same kernel handles both)
            cuda::launch_rope_gqa(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()), num_heads,
                num_kv_heads, head_dim, seq_len, start_pos, cfg.rope_theta);
        }
#else
        // CUDA not compiled — use CPU fallback
        apply_rope_standard_cpu(static_cast<const float*>(q->data()),
                                static_cast<const float*>(k->data()),
                                static_cast<float*>(q_rope->data()),
                                static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                num_kv_heads, head_dim, start_pos, cfg.rope_theta);
#endif
    } else {
        // CPU path
        switch (rope_type) {
            case RopeType::None:
                q_rope->copy_from(*q);
                k_rope->copy_from(*k);
                break;
            case RopeType::NeoX:
                if (neox_ext) {
                    apply_rope_neox_ext_cpu(
                        static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                        static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                        seq_len, num_heads, num_kv_heads, head_dim, n_rot, start_pos,
                        cfg.rope_theta, freq_factors_cpu(), cfg.rope_attn_factor);
                    break;
                }
                apply_rope_neox_cpu(static_cast<const float*>(q->data()),
                                    static_cast<const float*>(k->data()),
                                    static_cast<float*>(q_rope->data()),
                                    static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                    num_kv_heads, head_dim, start_pos, cfg.rope_theta);
                break;
            case RopeType::MRoPE:
                apply_rope_mrope_cpu(static_cast<const float*>(q->data()),
                                     static_cast<const float*>(k->data()),
                                     static_cast<float*>(q_rope->data()),
                                     static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                     num_kv_heads, head_dim, n_rot, start_pos, cfg.rope_theta);
                break;
            case RopeType::Proportional:
                apply_rope_proportional_cpu(
                    static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                    static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                    seq_len, num_heads, num_kv_heads, head_dim, start_pos, cfg.rope_theta,
                    freq_factors_cpu());
                break;
            default:
                // Standard, LinearScaling, NTK_Scaled all share the standard kernel
                apply_rope_standard_cpu(static_cast<const float*>(q->data()),
                                        static_cast<const float*>(k->data()),
                                        static_cast<float*>(q_rope->data()),
                                        static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                        num_kv_heads, head_dim, start_pos, cfg.rope_theta);
                break;
        }
    }

    // Apply Q scaling after RoPE (Gemma/Gemma2/Gemma4 pattern: rope_q_scale > 0)
    if (cfg.rope_q_scale > 0.0f) {
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        bool was_cuda = (q_rope->device() == DeviceType::CUDA);
        if (was_cuda) {
            auto q_cpu = std::make_shared<Tensor>(DataType::FP32, q_rope->shape(), DeviceType::CPU);
            q_cpu->copy_from(*q_rope);
            q_rope = q_cpu;
        }
        int n = static_cast<int>(q_rope->numel());
        float* data = static_cast<float*>(q_rope->data());
        for (int i = 0; i < n; ++i) {
            data[i] *= scale;
        }
        if (was_cuda) {
            auto q_back =
                std::make_shared<Tensor>(DataType::FP32, q_rope->shape(), DeviceType::CUDA);
            q_back->copy_from(*q_rope);
            q_rope = q_back;
        }
    }

    return {q_rope, k_rope};
}

RopeExecutor::Result RopeExecutor::apply_standard(const TensorPtr& q, const TensorPtr& k,
                                                 int num_heads, int num_kv_heads, int head_dim,
                                                 int seq_len, int64_t start_pos, float theta,
                                                 DeviceType dev) {
    auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), dev);
    auto k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), dev);

    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_rope_gqa(
            static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
            static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()), num_heads,
            num_kv_heads, head_dim, seq_len, start_pos, theta);
#endif
    } else {
        apply_rope_standard_cpu(
            static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
            static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()), seq_len,
            num_heads, num_kv_heads, head_dim, start_pos, theta);
    }

    return {q_rope, k_rope};
}

}  // namespace forge
