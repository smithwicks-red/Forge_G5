#pragma once
// g5_gpu.h - optional OpenGL helper: the graphics card works on part of a layer
// while the CPU does the rest. Built only with -DFORGE_G5_GPU=ON, and then used
// only when the environment has FORGE_GPU=1.
//
//   FORGE_GPU=1            on
//   FORGE_GPU_MB=N         card memory to use (default: card size minus 96 MB)
//   FORGE_GPU_SHARE=auto   percent of each FFN given to the card (auto = measure)
//   FORGE_GPU_HEAD=auto    percent of the output projection given to the card
//   FORGE_GPU_LOG=1        per-stage times at exit
//
// Decode only (one token at a time), Q8_0 weights only. Everything else, and any
// failure to open the card, takes the ordinary CPU path. The card multiplies
// unquantized activations, so text can differ from the CPU path by rounding.
#include "tensor.h"

namespace forge {
namespace g5gpu {

// x is one FP32 row. Both place the weights on the card on first use and return
// nullptr when the caller should take the CPU path. Every placed layer is checked
// against the CPU first; a wrong answer or an OpenGL error turns the card off.
TensorPtr ffn(const TensorPtr& x, const TensorPtr& gate, const TensorPtr& up,
              const TensorPtr& down);
TensorPtr head(const TensorPtr& x, const TensorPtr& w);
// The same placement ahead of time, so the first tokens are not held up by it.
void prepare_ffn(const TensorPtr& gate, const TensorPtr& up, const TensorPtr& down);
void prepare_head(const TensorPtr& w);

}  // namespace g5gpu
}  // namespace forge
