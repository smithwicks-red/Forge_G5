#pragma once

#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "forge/input_rotation.h"
#include "forge/model_loader.h"
#include "forge/tensor.h"

namespace forge {

// The prism.hadamard.* metadata of a GGUF: which weights are stored multiplied
// by a sign-and-Hadamard rotation (see InputRotation). Such a file gives
// plausible-looking nonsense when the metadata is ignored, so everything this
// code does not implement throws.
class FoldedWeights {
public:
    // ssm_*: head geometry of the gated delta net, for ssm_out.
    FoldedWeights(const ModelLoader& loader, const std::string& arch, int64_t ssm_v_heads,
                  int64_t ssm_k_heads);

    bool any() const { return !names_.empty(); }
    // Tag t (tensor `name`) with its rotation when it is a folded weight.
    void attach(const std::string& name, const TensorPtr& t);

private:
    int block_ = 0;
    bool v_grouped_ = false;
    int64_t v_heads_, k_heads_;
    std::unordered_set<std::string> names_;
    std::map<int64_t, std::vector<float>> signs_;  // by input width
    std::map<std::pair<int64_t, bool>, InputRotationPtr> cache_;  // by (width, permuted)
};

}  // namespace forge
