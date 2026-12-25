#pragma once

// Minicpm5Engine: llama.cpp "minicpm5_moe" GGUFs (MiniCPM5-15B-A2.5B). CPU only.
//
// Pre-norm blocks with grouped-query attention, a per-value sigmoid gate on the
// attention output (computed from the same normed input as Q/K/V and applied
// before the output projection), and sigmoid-routed experts plus one shared
// expert after the leading dense layers.

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/attention_executor.h"

namespace forge {

class Minicpm5Engine : public TransformerEngine {
public:
    Minicpm5Engine(Model& model, InferenceContext& ctx);

    std::string name() const override { return "minicpm5_moe"; }

protected:
    bool init_weights() override;
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

private:
    TensorPtr attention(const TensorPtr& x, const LayerExecutionContext& lctx);

    AttentionExecutor attention_executor_;
};

}  // namespace forge
