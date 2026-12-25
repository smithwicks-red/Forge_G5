#include "forge/engines/minicpm5_engine.h"

#include <stdexcept>
#include <string>

#include "cpu/gdn.h"
#include "forge/inference/layers/moe_ffn.h"
#include "forge/inference/layers/qwen35_rope.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

namespace forge {

namespace {

TensorPtr new_f32(int64_t rows, int64_t cols) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, cols},
                                    DeviceType::CPU);
}

float* f32(const TensorPtr& t) {
    return static_cast<float*>(t->data());
}

}  // namespace

Minicpm5Engine::Minicpm5Engine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx),
      attention_executor_(kv_cache_, kv_memory_ ? &kv_memory_->storage() : nullptr) {
    if (!init_weights())
        throw std::runtime_error("Minicpm5Engine: failed to initialize weights");
}

bool Minicpm5Engine::init_weights() {
    const auto& cfg = model_.config();
    if (!weights_.init(model_.weights(), cfg))
        return false;
    for (int il = 0; il < cfg.num_layers; ++il) {
        const auto& lw = weights_.layers[il];
        const std::string where = "Minicpm5Engine: layer " + std::to_string(il);
        if (!lw.attn_norm() || !lw.ffn_norm() || !lw.attn_gate())
            throw std::runtime_error(where + " is missing attention weights");
        const bool ok =
            il < cfg.leading_dense_block_count
                ? lw.w1() && lw.w2() && lw.w3()
                : lw.ffn_gate_inp() && lw.ffn_gate_exps() && lw.ffn_up_exps() &&
                      lw.ffn_down_exps() &&
                      (cfg.expert_shared_count == 0 ||
                       (lw.ffn_gate_shexp() && lw.ffn_up_shexp() && lw.ffn_down_shexp()));
        if (!ok)
            throw std::runtime_error(where + " is missing FFN weights");
    }
    return true;
}

TensorPtr Minicpm5Engine::attention(const TensorPtr& x, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int layer = lctx.layer_idx;
    const int n = lctx.seq_len();
    const int64_t q_dim = static_cast<int64_t>(cfg.num_heads) * cfg.head_dim;
    const int64_t kv_dim = static_cast<int64_t>(cfg.num_kv_heads) * cfg.head_dim;

    // ---- Q, K, V and the output gate, all from the same input ----
    TensorPtr q, k, v, gate;
    if (n == 1) {
        q = new_f32(1, q_dim);
        k = new_f32(1, kv_dim);
        v = new_f32(1, kv_dim);
        gate = new_f32(1, q_dim);
        ops::gemv_multi({{f32(x), lw.wq(), f32(q)},
                         {f32(x), lw.wk(), f32(k)},
                         {f32(x), lw.wv(), f32(v)},
                         {f32(x), lw.attn_gate(), f32(gate)}});
    } else {
        q = ops::matmul_transB(x, lw.wq());
        k = ops::matmul_transB(x, lw.wk());
        v = ops::matmul_transB(x, lw.wv());
        gate = ops::matmul_transB(x, lw.attn_gate());
    }
    ops::sigmoid_inplace(gate);

    auto q_rope = new_f32(n, q_dim);
    auto k_rope = new_f32(n, kv_dim);
    Qwen35Rope::apply_cpu(f32(q), f32(k), f32(q_rope), f32(k_rope), n, cfg.num_heads,
                          cfg.num_kv_heads, cfg.head_dim, Qwen35Rope::rot_dim(cfg),
                          lctx.rope_pos(), cfg.rope_theta);

    if (kv_memory_) {
        if (!kv_memory_->write_kv(layer, lctx.seq_id(), lctx.start_pos(), n, k_rope, v))
            throw KVOverflowError("minicpm5_moe: KV write failed at layer " +
                                  std::to_string(layer) + " (reduce --ctx-size)");
    } else if (kv_cache_.update(layer, lctx.seq_id(), lctx.start_pos(), k_rope, v, n) < 0) {
        throw KVOverflowError("minicpm5_moe: context too long for the KV cache at layer " +
                              std::to_string(layer) + ": position " +
                              std::to_string(lctx.start_pos()) + " + " + std::to_string(n) +
                              " exceeds " + std::to_string(kv_cache_.max_seq_len()));
    }

    const auto att = attention_executor_.attend(q_rope, cfg, layer, n, DeviceType::CPU, nullptr,
                                                lctx.seq_id(), /*causal=*/true);
    return ops::matmul_transB(ops::multiply(att, gate), lw.wo());
}

TensorPtr Minicpm5Engine::forward_layer(const TensorPtr& hidden,
                                        const LayerExecutionContext& lctx) {
    if (lctx.device.type != DeviceType::CPU)
        throw std::runtime_error("minicpm5_moe models run on the CPU only; use --n-gpu-layers 0");
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    TensorPtr h;
    {
        PERF_SCOPE("layer/attention");
        h = ops::add(hidden,
                     attention(ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps), lctx));
    }
    PERF_SCOPE("layer/ffn");
    const auto x = ops::rms_norm(h, lw.ffn_norm(), cfg.rms_norm_eps);
    if (lctx.layer_idx < cfg.leading_dense_block_count)
        return ops::add(h, swiglu_cpu(x, lw.w1(), lw.w3(), lw.w2()));
    TensorPtr out;
    if (cfg.expert_shared_count > 0) {
        out = swiglu_cpu(x, lw.ffn_gate_shexp(), lw.ffn_up_shexp(), lw.ffn_down_shexp());
    } else {
        out = new_f32(x->shape()[0], x->shape()[1]);
        out->zero_();
    }
    add_routed_experts_cpu(x, cfg, lw, out);
    return ops::add(h, out);
}

}  // namespace forge
