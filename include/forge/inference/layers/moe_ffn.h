#pragma once

// CPU mixture-of-experts feed-forward shared by the engines whose GGUFs follow
// llama.cpp's layout (ffn_{gate,up,down}_exps with the expert axis outermost):
// deepseek2, bailingmoe3, lfm2moe, minicpm5_moe, gemma4.

#include "forge/model.h"

namespace forge {

// down(silu(gate(x)) * up(x))
TensorPtr swiglu_cpu(const TensorPtr& x, const TensorPtr& gate, const TensorPtr& up,
                     const TensorPtr& down);

// Adds the routed experts' output for x [n, hidden] to out [n, hidden], both
// FP32 on the CPU. Routing is llama.cpp's build_moe_ffn: probabilities by
// softmax or sigmoid (cfg.moe_gating_func), selection on probability plus the
// optional ffn_exp_probs_b bias, optional DeepSeek-V3 group pre-selection,
// weights from the unbiased probabilities, optionally normalized and scaled.
// Gate and up may be one tensor (ffn_gate_up_exps, gate rows first), and the
// optional ffn_down_exps_s scales each expert's output.
//   router_in  what the router sees instead of x (gemma4)
//   gelu       GELU instead of SiLU in the experts (gemma4)
void add_routed_experts_cpu(const TensorPtr& x, const ModelConfig& cfg, const LayerWeights& lw,
                            const TensorPtr& out, const TensorPtr& router_in = nullptr,
                            bool gelu = false);

}  // namespace forge
