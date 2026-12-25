#include "forge/inference/layers/moe_ffn.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "cpu/gdn.h"
#include "cpu/simd.h"
#include "forge/operators.h"

namespace forge {

namespace {

float* f32(const TensorPtr& t) {
    return static_cast<float*>(t->data());
}

struct Pick {
    int token;
    float w;
};

// Drops every expert outside the best cfg.moe_group_used_count groups, a group
// scoring the sum of its two best experts.
void mask_groups(const ModelConfig& cfg, std::vector<float>& sel) {
    const int G = cfg.moe_group_count, used = cfg.moe_group_used_count;
    if (G <= 1 || used <= 0 || used >= G) return;
    const int per = static_cast<int>(sel.size()) / G;
    constexpr float kNone = -std::numeric_limits<float>::infinity();
    std::vector<float> score(G);
    std::vector<int> order(G);
    std::iota(order.begin(), order.end(), 0);
    for (int g = 0; g < G; ++g) {
        float a = kNone, b = kNone;
        for (int j = 0; j < per; ++j) {
            const float v = sel[g * per + j];
            if (v > a) {
                b = a;
                a = v;
            } else if (v > b) {
                b = v;
            }
        }
        score[g] = a + b;
    }
    std::partial_sort(order.begin(), order.begin() + used, order.end(), [&](int a, int b) {
        return score[a] != score[b] ? score[a] > score[b] : a < b;
    });
    for (int i = used; i < G; ++i)
        std::fill_n(sel.begin() + static_cast<size_t>(order[i]) * per, per, kNone);
}

// picks[e]: the tokens that chose expert e, with their weights.
std::vector<std::vector<Pick>> route(const TensorPtr& x, const ModelConfig& cfg,
                                     const LayerWeights& lw) {
    const int n = static_cast<int>(x->shape()[0]);
    const int E = cfg.n_expert, used = cfg.n_expert_used;
    std::vector<std::vector<Pick>> picks(E);
    const auto logits = ops::matmul_transB(x, lw.ffn_gate_inp());
    const float* bias = lw.ffn_exp_probs_b() ? f32(lw.ffn_exp_probs_b()) : nullptr;
    std::vector<float> p(E), sel(E);
    std::vector<int> idx(E);
    for (int t = 0; t < n; ++t) {
        const float* l = f32(logits) + static_cast<size_t>(t) * E;
        if (cfg.moe_gating_func == 2) {
            for (int e = 0; e < E; ++e) p[e] = 1.0f / (1.0f + std::exp(-l[e]));
        } else {
            const float mx = *std::max_element(l, l + E);
            float sum = 0.0f;
            for (int e = 0; e < E; ++e) sum += p[e] = std::exp(l[e] - mx);
            for (int e = 0; e < E; ++e) p[e] /= sum;
        }
        for (int e = 0; e < E; ++e) sel[e] = bias ? p[e] + bias[e] : p[e];
        mask_groups(cfg, sel);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + used, idx.end(), [&](int a, int b) {
            return sel[a] != sel[b] ? sel[a] > sel[b] : a < b;
        });
        float scale = cfg.moe_weights_scale != 0.0f ? cfg.moe_weights_scale : 1.0f;
        if (cfg.moe_weights_norm) {
            float sum = 0.0f;
            for (int i = 0; i < used; ++i) sum += p[idx[i]];
            scale /= std::max(sum, 6.103515625e-5f);  // llama.cpp's clamp: smallest normal F16
        }
        for (int i = 0; i < used; ++i) picks[idx[i]].push_back({t, p[idx[i]] * scale});
    }
    return picks;
}

}  // namespace

TensorPtr swiglu_cpu(const TensorPtr& x, const TensorPtr& gate, const TensorPtr& up,
                     const TensorPtr& down) {
    return ops::matmul_transB(
        ops::silu_multiply(ops::matmul_transB(x, gate), ops::matmul_transB(x, up)), down);
}

void add_routed_experts_cpu(const TensorPtr& x, const ModelConfig& cfg, const LayerWeights& lw,
                            const TensorPtr& out) {
    const int n = static_cast<int>(x->shape()[0]);
    const int dim = static_cast<int>(x->shape()[1]);
    const int E = cfg.n_expert, used = cfg.n_expert_used;
    if (E <= 0 || used <= 0 || used > E)
        throw std::runtime_error("mixture-of-experts layer without expert counts");
    const auto picks = route(x, cfg, lw);

    const auto expert = [&](const TensorPtr& t, int e) {
        auto view = ops::expert_quant_view(t, e, E);
        if (!view) throw std::runtime_error("unexpected expert tensor shape");
        return view;
    };

    if (n == 1) {
        // Decode: all chosen experts side by side in one parallel region, once
        // for gate and up, once for down.
        std::vector<TensorPtr> gate_up, down;
        std::vector<float> w;
        for (int e = 0; e < E; ++e)
            if (!picks[e].empty()) {
                w.push_back(picks[e][0].w);
                gate_up.push_back(expert(lw.ffn_gate_exps(), e));
                down.push_back(expert(lw.ffn_down_exps(), e));
            }
        for (int e = 0; e < E; ++e)
            if (!picks[e].empty()) gate_up.push_back(expert(lw.ffn_up_exps(), e));
        const auto gu = ops::matmul_transB_shared_input(x, gate_up);
        const int ff = static_cast<int>(gu->shape()[1]);
        const auto part = [&](int first) {
            return std::make_shared<Tensor>(
                Tensor::from_buffer(f32(gu) + static_cast<size_t>(first) * ff, DataType::FP32,
                                    {used, ff}, DeviceType::CPU, false));
        };
        const auto res =
            ops::matmul_transB_batched_pairs(ops::silu_multiply(part(0), part(used)), down);
        for (int i = 0; i < used; ++i)
            cpu::fmadd_f32(f32(out), f32(res) + static_cast<size_t>(i) * dim, dim, w[i]);
        return;
    }

    // Prompt: regrouped by expert, so each expert is one multi-row product over
    // the tokens that chose it and its weights are read once.
    for (int e = 0; e < E; ++e) {
        const auto& pe = picks[e];
        if (pe.empty()) continue;
        const int m = static_cast<int>(pe.size());
        auto in = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{m, dim},
                                           DeviceType::CPU);
        for (int i = 0; i < m; ++i)
            std::memcpy(f32(in) + static_cast<size_t>(i) * dim,
                        f32(x) + static_cast<size_t>(pe[i].token) * dim, dim * sizeof(float));
        const auto res = swiglu_cpu(in, expert(lw.ffn_gate_exps(), e), expert(lw.ffn_up_exps(), e),
                                    expert(lw.ffn_down_exps(), e));
        for (int i = 0; i < m; ++i)
            cpu::fmadd_f32(f32(out) + static_cast<size_t>(pe[i].token) * dim,
                           f32(res) + static_cast<size_t>(i) * dim, dim, pe[i].w);
    }
}

}  // namespace forge
