#include "forge/engines/deepseek2_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#include "cpu/common/thread_pool.h"
#include "cpu/gdn.h"
#include "forge/inference/layers/yarn_rope.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"
#include "forge/quant_traits.h"

namespace forge {

namespace {

TensorPtr new_f32(int64_t rows, int64_t cols) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, cols},
                                    DeviceType::CPU);
}

float* f32(const TensorPtr& t) {
    return static_cast<float*>(t->data());
}

TensorPtr swiglu(const TensorPtr& x, const TensorPtr& gate, const TensorPtr& up,
                 const TensorPtr& down) {
    return ops::matmul_transB(
        ops::silu_multiply(ops::matmul_transB(x, gate), ops::matmul_transB(x, up)), down);
}

}  // namespace

Deepseek2Engine::Deepseek2Engine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx),
      attention_executor_(kv_cache_, kv_memory_ ? &kv_memory_->storage() : nullptr) {
    if (!init_weights())
        throw std::runtime_error("Deepseek2Engine: failed to initialize weights");
}

bool Deepseek2Engine::init_weights() {
    const auto& cfg = model_.config();
    if (!weights_.init(model_.weights(), cfg))
        return false;

    rope_dim_ = cfg.rope_dimension_count;
    nope_dim_ = cfg.mla_key_dim - rope_dim_;
    v_dim_ = cfg.mla_value_dim;

    // YaRN. ggml's rope multiplies cos/sin by attn_factor * (1 + 0.1 ln f);
    // the attention scale then carries mscale^2 (llama.cpp models/deepseek2.cpp).
    std::vector<float> yarn;
    build_yarn_freq_table(cfg, rope_dim_, yarn, rope_mscale_);
    float mscale = 1.0f;
    if (cfg.rope_yarn_enabled) {
        const float ln_f = std::log(1.0f / cfg.rope_yarn_freq_scale);
        mscale = cfg.rope_yarn_attn_factor * (1.0f + 0.1f * ln_f) *
                 (1.0f + 0.1f * cfg.rope_yarn_log_mul * ln_f);
    }
    q_scale_ = mscale * mscale *
               std::sqrt(static_cast<float>(cfg.head_dim) / static_cast<float>(cfg.mla_key_dim));
    freq_.resize(static_cast<size_t>(rope_dim_ / 2));
    for (int i = 0; i < rope_dim_ / 2; ++i) {
        const float f = std::pow(cfg.rope_theta, -2.0f * i / rope_dim_);
        freq_[i] = yarn.empty() ? f : f * yarn[2 * i];
    }

    heads_.reserve(static_cast<size_t>(cfg.num_layers));
    for (int il = 0; il < cfg.num_layers; ++il) {
        const auto& lw = weights_.layers[il];
        const std::string where = "Deepseek2Engine: layer " + std::to_string(il);
        const bool q_ok = lw.wq() || (lw.wq_a() && lw.wq_b() && lw.attn_q_a_norm());
        if (!lw.attn_norm() || !lw.ffn_norm() || !lw.wo() || !lw.kv_a_proj() || !lw.kv_a_norm() ||
            !q_ok)
            throw std::runtime_error(where + " is missing attention weights");
        const bool dense = il < cfg.leading_dense_block_count;
        if (dense ? !(lw.w1() && lw.w2() && lw.w3())
                  : !(lw.ffn_gate_inp() && lw.ffn_gate_exps() && lw.ffn_up_exps() &&
                      lw.ffn_down_exps() && lw.ffn_gate_shexp() && lw.ffn_up_shexp() &&
                      lw.ffn_down_shexp()))
            throw std::runtime_error(where + " is missing FFN weights");
        heads_.push_back(split_heads(lw, il));
    }
    return true;
}

// New files carry attn_k_b [H, kv_lora, nope] and attn_v_b [H, v, kv_lora], used
// in place. Older ones carry one attn_kv_b [H * (nope + v), kv_lora] whose key
// rows have to be transposed; the copy is kept as Q8_0 (FP32 if the file is not
// quantized).
Deepseek2Engine::MlaHeads Deepseek2Engine::split_heads(const LayerWeights& lw,
                                                       int layer_idx) const {
    const auto& cfg = model_.config();
    const int H = cfg.num_heads;
    const int L = cfg.kv_lora_rank;
    const std::string where = "Deepseek2Engine: layer " + std::to_string(layer_idx);
    MlaHeads out;
    out.kb.resize(H);
    out.vb.resize(H);

    if (lw.attn_k_b() && lw.attn_v_b()) {
        for (int h = 0; h < H; ++h) {
            out.kb[h] = ops::expert_quant_view(lw.attn_k_b(), h, H);
            out.vb[h] = ops::expert_quant_view(lw.attn_v_b(), h, H);
            if (!out.kb[h] || !out.vb[h])
                throw std::runtime_error(where + ": unexpected attn_k_b/attn_v_b shape");
        }
        return out;
    }

    const TensorPtr kv = lw.kv_b_proj();
    const int per_head = nope_dim_ + v_dim_;
    if (!kv || kv->shape().size() != 2 || kv->shape()[0] != static_cast<int64_t>(H) * per_head ||
        kv->shape()[1] != L)
        throw std::runtime_error(where + ": attn_kv_b missing or of unexpected shape");

    const DataType dt = kv->dtype();
    const auto row_fn = dt == DataType::FP32 ? nullptr : get_dequant_row_fn(dt);
    if (dt != DataType::FP32 && !row_fn)
        throw std::runtime_error(where + ": unsupported attn_kv_b dtype " + dtype_name(dt));
    const size_t row_bytes = kv->nbytes() / static_cast<size_t>(kv->shape()[0]);
    uint8_t* base = static_cast<uint8_t*>(kv->data());
    const bool to_q8 = is_quantized_type(dt) && nope_dim_ % 32 == 0;

    cpu::parallel_for_chunks(H, 1, [&](int h0, int h1) {
        std::vector<float> rows(static_cast<size_t>(nope_dim_) * L);
        for (int h = h0; h < h1; ++h) {
            uint8_t* head = base + static_cast<size_t>(h) * per_head * row_bytes;
            for (int r = 0; r < nope_dim_; ++r) {
                float* dst = rows.data() + static_cast<size_t>(r) * L;
                if (row_fn)
                    row_fn(head + static_cast<size_t>(r) * row_bytes, dst, L, 0);
                else
                    std::memcpy(dst, head + static_cast<size_t>(r) * row_bytes, row_bytes);
            }
            auto kb = new_f32(L, nope_dim_);
            float* k = f32(kb);
            for (int r = 0; r < nope_dim_; ++r)
                for (int c = 0; c < L; ++c)
                    k[static_cast<size_t>(c) * nope_dim_ + r] = rows[static_cast<size_t>(r) * L + c];
            out.kb[h] = kb;
            out.vb[h] = std::make_shared<Tensor>(
                Tensor::from_buffer(head + static_cast<size_t>(nope_dim_) * row_bytes, dt,
                                    {v_dim_, L}, DeviceType::CPU, false));
        }
    });
    if (to_q8)
        for (auto& kb : out.kb) kb = ops::quantize_q8_0_weight(kb);
    return out;
}

// cos/sin for positions pos .. pos + seq_len - 1, shared by every layer.
void Deepseek2Engine::update_rope(int64_t pos, int seq_len) {
    if (pos == cs_pos_ && seq_len == cs_len_)
        return;
    const int pairs = rope_dim_ / 2;
    cos_sin_.resize(static_cast<size_t>(seq_len) * rope_dim_);
    float* cs = cos_sin_.data();
    for (int t = 0; t < seq_len; ++t)
        for (int i = 0; i < pairs; ++i, cs += 2) {
            const float angle = static_cast<float>(pos + t) * freq_[i];
            cs[0] = std::cos(angle) * rope_mscale_;
            cs[1] = std::sin(angle) * rope_mscale_;
        }
    cs_pos_ = pos;
    cs_len_ = seq_len;
}

// Rotates the interleaved pairs of src by row t's angles, times scale.
void Deepseek2Engine::rotate(const float* src, float* dst, int t, float scale) const {
    const float* cs = cos_sin_.data() + static_cast<size_t>(t) * rope_dim_;
    for (int i = 0; i < rope_dim_; i += 2) {
        const float a = src[i] * scale;
        const float b = src[i + 1] * scale;
        dst[i] = a * cs[i] - b * cs[i + 1];
        dst[i + 1] = a * cs[i + 1] + b * cs[i];
    }
}

void Deepseek2Engine::store_kv(const LayerExecutionContext& lctx, const TensorPtr& k,
                               const TensorPtr& v) {
    const int layer = lctx.layer_idx;
    const int n = lctx.seq_len();
    const int64_t pos = lctx.start_pos();
    const std::string at = " at layer " + std::to_string(layer) + ": pos=" + std::to_string(pos) +
                           " seq_len=" + std::to_string(n);
    if (kv_memory_ && kv_memory_->is_paged()) {
        if (!kv_memory_->storage().write_kv_seq(layer, lctx.seq_id(), pos, n, f32(k), f32(v)))
            throw std::runtime_error("Paged KV write failed" + at + " (reduce --ctx-size)");
        return;
    }
    if (kv_cache_.update(layer, lctx.seq_id(), pos, k, v, n) < 0)
        throw std::runtime_error("KV cache overflow" + at + " exceeds max_seq_len=" +
                                 std::to_string(kv_cache_.max_seq_len()));
    if (kv_cache_.kv_dtype() != KVCacheDType::FP32)
        kv_cache_.dequantize_layer(layer);
}

TensorPtr Deepseek2Engine::attention(const TensorPtr& x, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const auto& heads = heads_[lctx.layer_idx];
    const int n = lctx.seq_len();
    const int H = cfg.num_heads;
    const int L = cfg.kv_lora_rank;
    const int D = cfg.head_dim;  // L + rope_dim
    const int key_dim = cfg.mla_key_dim;
    update_rope(lctx.rope_pos(), n);

    TensorPtr q = lw.wq() ? ops::matmul_transB(x, lw.wq())
                          : ops::matmul_transB(ops::rms_norm(ops::matmul_transB(x, lw.wq_a()),
                                                             lw.attn_q_a_norm(), cfg.rms_norm_eps),
                                               ops::flatten_rows(lw.wq_b()));

    // ---- latent K/V rows ----
    TensorPtr latent = ops::matmul_transB(x, lw.kv_a_proj());
    auto c = new_f32(n, L);
    for (int t = 0; t < n; ++t)
        std::memcpy(f32(c) + static_cast<size_t>(t) * L, f32(latent) + static_cast<size_t>(t) * D,
                    L * sizeof(float));
    c = ops::rms_norm(c, lw.kv_a_norm(), cfg.rms_norm_eps);
    auto k = new_f32(n, D);
    auto v = new_f32(n, D);
    for (int t = 0; t < n; ++t) {
        const float* ct = f32(c) + static_cast<size_t>(t) * L;
        float* kt = f32(k) + static_cast<size_t>(t) * D;
        float* vt = f32(v) + static_cast<size_t>(t) * D;
        std::memcpy(kt, ct, L * sizeof(float));
        rotate(f32(latent) + static_cast<size_t>(t) * D + L, kt + L, t, 1.0f);
        std::memcpy(vt, ct, L * sizeof(float));
        std::memset(vt + L, 0, rope_dim_ * sizeof(float));
    }
    store_kv(lctx, k, v);

    // ---- absorbed queries ----
    auto qa = new_f32(n, static_cast<int64_t>(H) * D);
    auto q_nope = new_f32(n, nope_dim_);
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < n; ++t) {
            const float* qt = f32(q) + (static_cast<size_t>(t) * H + h) * key_dim;
            std::memcpy(f32(q_nope) + static_cast<size_t>(t) * nope_dim_, qt,
                        nope_dim_ * sizeof(float));
            rotate(qt + nope_dim_, f32(qa) + (static_cast<size_t>(t) * H + h) * D + L, t, q_scale_);
        }
        const auto qk = ops::matmul_transB(q_nope, heads.kb[h]);
        for (int t = 0; t < n; ++t) {
            const float* src = f32(qk) + static_cast<size_t>(t) * L;
            float* dst = f32(qa) + (static_cast<size_t>(t) * H + h) * D;
            for (int i = 0; i < L; ++i) dst[i] = src[i] * q_scale_;
        }
    }

    const auto att = attention_executor_.attend(qa, cfg, lctx.layer_idx, n, DeviceType::CPU,
                                                nullptr, lctx.seq_id());

    // ---- values: per-head latent back to v_dim ----
    auto out = new_f32(n, static_cast<int64_t>(H) * v_dim_);
    if (n == 1) {
        auto lat = new_f32(H, L);
        for (int h = 0; h < H; ++h)
            std::memcpy(f32(lat) + static_cast<size_t>(h) * L,
                        f32(att) + static_cast<size_t>(h) * D, L * sizeof(float));
        const auto o = ops::matmul_transB_batched_pairs(lat, heads.vb);
        std::memcpy(f32(out), f32(o), static_cast<size_t>(H) * v_dim_ * sizeof(float));
    } else {
        auto lat = new_f32(n, L);
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < n; ++t)
                std::memcpy(f32(lat) + static_cast<size_t>(t) * L,
                            f32(att) + (static_cast<size_t>(t) * H + h) * D, L * sizeof(float));
            const auto o = ops::matmul_transB(lat, heads.vb[h]);
            for (int t = 0; t < n; ++t)
                std::memcpy(f32(out) + (static_cast<size_t>(t) * H + h) * v_dim_,
                            f32(o) + static_cast<size_t>(t) * v_dim_, v_dim_ * sizeof(float));
        }
    }
    return ops::matmul_transB(out, lw.wo());
}

// Routed experts plus the shared ones. A single token runs its experts side by
// side in one parallel region; a batch is regrouped by expert, so each expert
// is one matmul over the tokens that chose it.
TensorPtr Deepseek2Engine::moe(const TensorPtr& x, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int n = lctx.seq_len();
    const int E = cfg.n_expert;
    const int used = cfg.n_expert_used;
    const int dim = cfg.hidden_dim;

    auto out = swiglu(x, lw.ffn_gate_shexp(), lw.ffn_up_shexp(), lw.ffn_down_shexp());

    struct Pick {
        int token;
        float w;
    };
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
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + used, idx.end(), [&](int a, int b) {
            return sel[a] != sel[b] ? sel[a] > sel[b] : a < b;
        });
        float scale = cfg.moe_weights_scale != 0.0f ? cfg.moe_weights_scale : 1.0f;
        if (cfg.moe_weights_norm) {
            float sum = 0.0f;
            for (int i = 0; i < used; ++i) sum += p[idx[i]];
            scale /= std::max(sum, 1e-12f);
        }
        for (int i = 0; i < used; ++i) picks[idx[i]].push_back({t, p[idx[i]] * scale});
    }

    const auto expert = [&](const TensorPtr& t, int e) {
        auto view = ops::expert_quant_view(t, e, E);
        if (!view) throw std::runtime_error("Deepseek2Engine: unexpected expert tensor shape");
        return view;
    };
    const auto accumulate = [&](const float* src, const Pick& pk) {
        float* dst = f32(out) + static_cast<size_t>(pk.token) * dim;
        for (int i = 0; i < dim; ++i) dst[i] += pk.w * src[i];
    };

    if (n == 1) {
        std::vector<TensorPtr> gate_up, down;
        std::vector<Pick> order;
        for (int e = 0; e < E; ++e)
            if (!picks[e].empty()) {
                order.push_back(picks[e][0]);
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
        for (int i = 0; i < used; ++i) accumulate(f32(res) + static_cast<size_t>(i) * dim, order[i]);
        return out;
    }

    for (int e = 0; e < E; ++e) {
        const auto& pe = picks[e];
        if (pe.empty()) continue;
        auto in = new_f32(static_cast<int64_t>(pe.size()), dim);
        for (size_t i = 0; i < pe.size(); ++i)
            std::memcpy(f32(in) + i * dim, f32(x) + static_cast<size_t>(pe[i].token) * dim,
                        dim * sizeof(float));
        const auto res = swiglu(in, expert(lw.ffn_gate_exps(), e), expert(lw.ffn_up_exps(), e),
                                expert(lw.ffn_down_exps(), e));
        for (size_t i = 0; i < pe.size(); ++i) accumulate(f32(res) + i * dim, pe[i]);
    }
    return out;
}

TensorPtr Deepseek2Engine::forward_layer(const TensorPtr& hidden,
                                         const LayerExecutionContext& lctx) {
    if (lctx.device.type != DeviceType::CPU)
        throw std::runtime_error("deepseek2 models run on the CPU only; use --n-gpu-layers 0");
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    TensorPtr h;
    {
        PERF_SCOPE("layer/mla");
        h = ops::add(hidden,
                     attention(ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps), lctx));
    }
    PERF_SCOPE("layer/ffn");
    const auto x = ops::rms_norm(h, lw.ffn_norm(), cfg.rms_norm_eps);
    return ops::add(h, lctx.layer_idx < cfg.leading_dense_block_count
                           ? swiglu(x, lw.w1(), lw.w3(), lw.w2())
                           : moe(x, lctx));
}

}  // namespace forge
