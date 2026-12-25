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
    const float* out_scale = lw.ffn_down_exps_s() ? f32(lw.ffn_down_exps_s()) : nullptr;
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
        for (int i = 0; i < used; ++i) {
            const int e = idx[i];
            picks[e].push_back({t, p[e] * scale * (out_scale ? out_scale[e] : 1.0f)});
        }
    }
    return picks;
}

TensorPtr gated(const TensorPtr& gate, const TensorPtr& up, bool gelu) {
    return gelu ? ops::gelu_multiply(gate, up) : ops::silu_multiply(gate, up);
}

// Splits [m, 2 ff] rows (gate, then up) into two [m, ff] tensors.
void split_gate_up(const TensorPtr& gu, TensorPtr& gate, TensorPtr& up) {
    const int64_t m = gu->shape()[0], ff = gu->shape()[1] / 2;
    const size_t bytes = static_cast<size_t>(ff) * sizeof(float);
    gate = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{m, ff}, DeviceType::CPU);
    up = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{m, ff}, DeviceType::CPU);
    for (int64_t i = 0; i < m; ++i) {
        std::memcpy(f32(gate) + i * ff, f32(gu) + 2 * i * ff, bytes);
        std::memcpy(f32(up) + i * ff, f32(gu) + (2 * i + 1) * ff, bytes);
    }
}

}  // namespace

TensorPtr swiglu_cpu(const TensorPtr& x, const TensorPtr& gate, const TensorPtr& up,
                     const TensorPtr& down) {
    if (x->shape()[0] == 1) {
        const std::vector<int64_t> row{1, gate->shape()[0]};
        const auto g = std::make_shared<Tensor>(DataType::FP32, row, DeviceType::CPU);
        const auto u = std::make_shared<Tensor>(DataType::FP32, row, DeviceType::CPU);
        ops::gemv_multi({{f32(x), gate, f32(g)}, {f32(x), up, f32(u)}});
        return ops::matmul_transB(ops::silu_multiply(g, u), down);
    }
    return ops::matmul_transB(
        ops::silu_multiply(ops::matmul_transB(x, gate), ops::matmul_transB(x, up)), down);
}

void add_routed_experts_cpu(const TensorPtr& x, const ModelConfig& cfg, const LayerWeights& lw,
                            const TensorPtr& out, const TensorPtr& router_in, bool gelu) {
    const int n = static_cast<int>(x->shape()[0]);
    const int dim = static_cast<int>(x->shape()[1]);
    const int E = cfg.n_expert, used = cfg.n_expert_used;
    if (E <= 0 || used <= 0 || used > E)
        throw std::runtime_error("mixture-of-experts layer without expert counts");
    const TensorPtr merged = lw.ffn_gate_up_exps();
    const TensorPtr w_gate = lw.ffn_gate_exps(), w_up = lw.ffn_up_exps(), w_down = lw.ffn_down_exps();
    if (!w_down || (!merged && (!w_gate || !w_up)))
        throw std::runtime_error("mixture-of-experts layer without expert weights");
    const auto picks = route(router_in ? router_in : x, cfg, lw);

    const auto expert = [&](const TensorPtr& t, int e) {
        auto view = ops::expert_quant_view(t, e, E);
        if (!view) throw std::runtime_error("unexpected expert tensor shape");
        return view;
    };

    if (n == 1) {
        // Decode: all chosen experts side by side in one parallel region, once
        // for gate and up (twice if their formats differ), once for down.
        std::vector<int> chosen;
        std::vector<TensorPtr> down;
        for (int e = 0; e < E; ++e)
            if (!picks[e].empty()) {
                chosen.push_back(e);
                down.push_back(expert(w_down, e));
            }
        const auto run = [&](std::initializer_list<TensorPtr> ts) {
            std::vector<TensorPtr> w;
            for (const auto& t : ts)
                for (int e : chosen) w.push_back(expert(t, e));
            return ops::matmul_transB_shared_input(x, w);
        };
        TensorPtr gate, up, both;
        if (merged) {
            split_gate_up(run({merged}), gate, up);
        } else if (w_gate->dtype() != w_up->dtype()) {
            gate = run({w_gate});
            up = run({w_up});
        } else {
            both = run({w_gate, w_up});
            const int64_t ff = both->shape()[1];
            const auto part = [&](int64_t first) {
                return std::make_shared<Tensor>(Tensor::from_buffer(
                    f32(both) + first * ff, DataType::FP32, {used, ff}, DeviceType::CPU, false));
            };
            gate = part(0);
            up = part(used);
        }
        const auto res = ops::matmul_transB_batched_pairs(gated(gate, up, gelu), down);
        for (int i = 0; i < used; ++i)
            cpu::fmadd_f32(f32(out), f32(res) + static_cast<size_t>(i) * dim, dim,
                           picks[chosen[i]][0].w);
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
        TensorPtr gate, up;
        if (merged) {
            split_gate_up(ops::matmul_transB(in, expert(merged, e)), gate, up);
        } else {
            gate = ops::matmul_transB(in, expert(w_gate, e));
            up = ops::matmul_transB(in, expert(w_up, e));
        }
        const auto res = ops::matmul_transB(gated(gate, up, gelu), expert(w_down, e));
        for (int i = 0; i < m; ++i)
            cpu::fmadd_f32(f32(out) + static_cast<size_t>(pe[i].token) * dim,
                           f32(res) + static_cast<size_t>(i) * dim, dim, pe[i].w);
    }
}

}  // namespace forge
