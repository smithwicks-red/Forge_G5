#include "folded_weights.h"

#include <stdexcept>

#include "forge/logger.h"

namespace forge {

FoldedWeights::FoldedWeights(const ModelLoader& loader, const std::string& arch,
                             int64_t ssm_v_heads, int64_t ssm_k_heads)
    : v_heads_(ssm_v_heads), k_heads_(ssm_k_heads) {
    const std::string p = "prism.hadamard.";
    const int64_t version = loader.get_metadata_int(p + "version", 0);
    if (version == 0) return;
    auto need = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("prism.hadamard: unsupported or invalid " + what);
    };
    need(version == 1 || version == 2, "version " + std::to_string(version));
    // Other architectures may use weights without going through matmul_transB.
    need(arch == "qwen35", "architecture '" + arch + "'");
    const bool tied = loader.get_metadata_int(p + "tied_output", 0) != 0;
    need(tied == (version == 2), "tied_output");
    need(!(tied && loader.has_tensor("output.weight")), "output.weight in a tied model");
    const int64_t block = loader.get_metadata_int(p + "block_size", 0);
    need(block > 0 && block <= (1 << 20) && (block & (block - 1)) == 0, "block_size");
    block_ = static_cast<int>(block);
    need(loader.get_metadata_str(p + "transform") == "normalized-sylvester-walsh-hadamard",
         "transform");
    need(loader.get_metadata_str(p + "axis") == "input-last-dimension", "axis");
    const std::string sign_mode = loader.get_metadata_str(p + "sign_mode");
    need(sign_mode == "identity" || sign_mode == "explicit", "sign_mode");
    if (sign_mode == "explicit") {
        const auto widths = loader.get_metadata_int_array(p + "sign_widths");
        const auto values = loader.get_metadata_int_array(p + "sign_values");
        need(!widths.empty(), "sign_widths");
        size_t off = 0;
        for (int32_t w : widths) {
            need(w > 0 && w % block_ == 0 && off + w <= values.size() && !signs_.count(w),
                 "sign_widths");
            auto& s = signs_[w];
            for (int32_t i = 0; i < w; ++i) {
                need(values[off + i] == 1 || values[off + i] == -1, "sign_values");
                s.push_back(static_cast<float>(values[off + i]));
            }
            off += w;
        }
        need(off == values.size(), "sign_values length");
    }
    v_grouped_ = loader.get_metadata_int(p + "gdn_v_grouped", 0) != 0;

    static const char* const kKinds[] = {"attn_q",   "attn_k",   "attn_v", "attn_qkv",
                                         "attn_gate", "attn_output", "ffn_gate", "ffn_up",
                                         "ffn_down", "ssm_out"};
    const auto names = loader.get_metadata_str_array(p + "weight_names");
    need(!names.empty(), "weight_names");
    for (const auto& n : names) {
        bool ok = n == "output.weight";
        const size_t dot = n.compare(0, 4, "blk.") == 0 ? n.find('.', 4) : std::string::npos;
        if (dot != std::string::npos)
            for (const char* k : kKinds) ok = ok || n.substr(dot + 1) == std::string(k) + ".weight";
        need(ok && loader.has_tensor(n), "weight '" + n + "'");
        names_.insert(n);
    }
    const auto inverse = loader.get_metadata_str_array(p + "inverse_weight_names");
    for (const auto& n : inverse) need(n == "token_embd.weight", "inverse weight '" + n + "'");
    need(!tied || !inverse.empty(), "tied output without a folded token embedding");
    // An untied model needs its own output.weight: token_embd would be the
    // output head, and version 1 does not say that is allowed.
    need(tied || inverse.empty() || loader.has_tensor("output.weight"), "tied output");
    // embedding() undoes the rotation, matmul_transB (tied head) applies it.
    for (const auto& n : inverse) names_.insert(n);
    LOG_INFO("Hadamard-folded weights: " + std::to_string(names_.size()) + ", block " +
             std::to_string(block_));
}

void FoldedWeights::attach(const std::string& name, const TensorPtr& t) {
    if (!t || !names_.count(name)) return;
    // Fused kernels for the common formats read the input themselves and would
    // skip the rotation.
    if ((t->dtype() != DataType::Q2_0 && t->dtype() != DataType::TERNARY) ||
         t->ndim() != 2 || t->device() != DeviceType::CPU)
        throw std::runtime_error("Hadamard-folded weight '" + name +
                                 "' must be Q2_0 (or packed from it) and on the CPU, is " + dtype_name(t->dtype()));
    const int64_t K = t->shape()[1];
    const bool ssm_out = name.size() > 15 && name.compare(name.size() - 15, 15, ".ssm_out.weight") == 0;
    const bool permute = v_grouped_ && ssm_out;
    auto& r = cache_[{K, permute}];
    if (!r) {
        InputRotation n;
        n.block = block_;
        if (!signs_.empty()) {
            auto it = signs_.find(K);
            if (it == signs_.end())
                throw std::runtime_error("prism.hadamard: no signs for width " + std::to_string(K));
            n.signs = it->second;
        }
        if (permute) {
            if (k_heads_ <= 0 || v_heads_ <= 0 || v_heads_ % k_heads_ || K % v_heads_)
                throw std::runtime_error("prism.hadamard: bad delta-net head geometry");
            n.perm_hd = K / v_heads_;
            n.perm_nk = k_heads_;
            n.perm_rep = v_heads_ / k_heads_;
        }
        if (K % block_) throw std::runtime_error("prism.hadamard: block does not divide " + name);
        r = std::make_shared<const InputRotation>(std::move(n));
    }
    t->set_input_rotation(r);
}

}  // namespace forge
