#pragma once

// Deepseek2Engine: llama.cpp "deepseek2" GGUFs (DeepSeek-V2/V2-Lite/V2.5/V3/R1,
// DeepSeek-Coder-V2, GigaChat3, GLM-4.7-Flash). CPU only.
//
// Attention is MLA with the key/value up-projections absorbed into the query
// and output side, which makes it plain attention with one shared KV head:
//
//   K row  = [ rms_norm(c) | rope(k_pe) ]     kv_lora + rope_dim values
//   V row  = [ rms_norm(c) | 0 ]
//   Q head = [ q_nope * Kb_h | rope(q_pe) ]
//   out_h  = attention(Q, K, V)[0:kv_lora] * Vb_h^T
//
// so the ordinary KV cache and AttentionExecutor are used with num_kv_heads = 1
// and head_dim = kv_lora + rope_dim (set by parse_deepseek2_config).
//
// Not to be confused with DeepSeekEngine ("deepseek_v2"/"deepseek_v3"), which
// reads a Forge-specific layout.

#include <cstdint>
#include <vector>

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/attention_executor.h"

namespace forge {

class Deepseek2Engine : public TransformerEngine {
public:
    Deepseek2Engine(Model& model, InferenceContext& ctx);

    std::string name() const override { return "deepseek2"; }

protected:
    bool init_weights() override;
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

private:
    // Per-head halves of the KV up-projection, all as matmul_transB weights.
    struct MlaHeads {
        std::vector<TensorPtr> kb;  // [kv_lora, qk_nope]
        std::vector<TensorPtr> vb;  // [v_dim, kv_lora]
    };

    MlaHeads split_heads(const LayerWeights& lw, int layer_idx) const;
    void update_rope(int64_t pos, int seq_len);
    void rotate(const float* src, float* dst, int t, float scale) const;
    void store_kv(const LayerExecutionContext& lctx, const TensorPtr& k, const TensorPtr& v);

    TensorPtr attention(const TensorPtr& x, const LayerExecutionContext& lctx);
    TensorPtr moe(const TensorPtr& x, const LayerExecutionContext& lctx);

    AttentionExecutor attention_executor_;
    std::vector<MlaHeads> heads_;

    int rope_dim_ = 0;
    int nope_dim_ = 0;
    int v_dim_ = 0;
    float q_scale_ = 1.0f;       // applied to Q; attend() divides by sqrt(head_dim)
    std::vector<float> freq_;    // [rope_dim / 2] angle per position
    float rope_mscale_ = 1.0f;
    std::vector<float> cos_sin_;  // [seq_len][rope_dim / 2][2] for the current request
    int64_t cs_pos_ = -1;
    int cs_len_ = 0;
};

}  // namespace forge
