#include "cpu/common/thread_pool.h"
#include "forge/inference/layers/qwen35_rope.h"

#include <cmath>
#include <vector>

namespace forge {

int Qwen35Rope::rot_dim(const ModelConfig& cfg) {
    // 显式 rope_dimension_count 优先 (partial rope / mrope); 0 时回退全头维。
    if (cfg.rope_dimension_count > 0)
        return cfg.rope_dimension_count;
    return cfg.head_dim;
}

void Qwen35Rope::apply_cpu(const float* q_data, const float* k_data, float* q_out, float* k_out,
                           int seq_len, int num_heads, int num_kv_heads, int head_dim, int n_rot,
                           int64_t start_pos, float theta) {
    int half_rot = n_rot / 2;
    float theta_scale = 1.0f / theta;

    int q_stride = num_heads * head_dim;
    int k_stride = num_kv_heads * head_dim;

    // Angles depend only on (position, dimension): compute cos/sin once per
    // position for all heads (was num_heads + num_kv_heads times). Same
    // expressions, so the results are unchanged.
    std::vector<float> inv_freq(half_rot);
    for (int d = 0; d < half_rot; ++d)
        inv_freq[d] = std::pow(theta_scale, 2.0f * d / n_rot);

    cpu::parallel_for(seq_len, [&](int s) {
        int64_t pos = start_pos + s;
        std::vector<float> cs(2 * (size_t)half_rot);
        float* c = cs.data();
        float* sn = cs.data() + half_rot;
        for (int d = 0; d < half_rot; ++d) {
            float angle = pos * inv_freq[d];
            c[d] = std::cos(angle);
            sn[d] = std::sin(angle);
        }
        auto rotate = [&](const float* src, float* dst) {
            for (int d = 0; d < half_rot; ++d) {
                float x0 = src[d];
                float x1 = src[d + half_rot];
                dst[d] = x0 * c[d] - x1 * sn[d];
                dst[d + half_rot] = x0 * sn[d] + x1 * c[d];
            }
            for (int d = n_rot; d < head_dim; ++d)
                dst[d] = src[d];
        };
        for (int h = 0; h < num_heads; ++h)
            rotate(q_data + s * q_stride + h * head_dim, q_out + s * q_stride + h * head_dim);
        for (int h = 0; h < num_kv_heads; ++h)
            rotate(k_data + s * k_stride + h * head_dim, k_out + s * k_stride + h * head_dim);
        });
}

}  // namespace forge
