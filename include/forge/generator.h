#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "context.h"
#include "model.h"
#include "sampler.h"
#include "tensor.h"

namespace forge {

class SpeculativeExecutor;

// What the model did to pick one token (see GenerationConfig::on_reading).
struct TokenReading {
    int32_t token = -1;
    // Best candidates first: {token, logit after repeat penalty}.
    std::vector<std::pair<int32_t, float>> candidates;
    // Wall time of each layer, in ms. Empty for the first token of a reply,
    // whose layers ran as part of reading the prompt.
    std::vector<float> layer_ms;
    // race[l][i]: score of candidates[i] if the model had stopped after layer l
    // (InferenceEngine::layer_logits). Empty for the first token.
    std::vector<std::vector<float>> race;
    // Time spent collecting this reading; the rest of the step is unaffected.
    double cost_ms = 0.0;
};

struct GenerationConfig {
    // Max tokens to generate. <= 0 means unlimited: generation then runs until
    // EOS, a stop token, an abort, or the KV context is exhausted (which is
    // reported, not a crash). The decode loop compares against this directly,
    // so a 0 here used to mean "generate nothing".
    int max_new_tokens = 256;
    float temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;  // Window size for repeat penalty (<=0 means use full history)
    bool do_sample = true;
    uint64_t seed = 0;
    int eos_token_id = -1;
    std::vector<int32_t> stop_token_ids;  // Additional stop tokens beyond eos
    bool reset_kv_cache = true;           // If false, append to existing KV (multi-turn)
    // Number of leading prompt tokens whose KV rows are already resident from a
    // previous request (session prefix reuse). Only prompt_tokens[prefix_len:]
    // is forwarded, starting at KV position prefix_len; the caller must
    // guarantee the cached positions really hold those token ids. Ignored when
    // 0. Implies reset_kv_cache == false.
    int prefix_len = 0;
    // When non-null and the pointee becomes true, generate() stops at the next
    // decode boundary and reports finish_reason "aborted". Owned by the caller
    // and must outlive the generate() call.
    const std::atomic<bool>* abort_flag = nullptr;
    // Called during the prompt forward (see ForwardRequest::on_progress) with the
    // share done, 0..1. Returning false stops it: generate() then returns no
    // tokens, finish_reason "aborted" and prefill_aborted. Under tiered KV the
    // return value is ignored, because the working set has already committed to
    // the window this forward is filling.
    std::function<bool(double)> prefill_progress;
    // Called for every token, just before the token callback. Which parts are
    // filled in, and paid for, is up to the switches below; without on_reading
    // nothing is collected. Turns speculative decoding off for the request,
    // because a drafted token has no step of its own to look at.
    std::function<void(const TokenReading&)> on_reading;
    int reading_candidates = 0;   // how many candidates; 0 = none
    bool reading_layers = false;  // layer_ms
    bool reading_race = false;    // race; needs reading_candidates > 0
};

struct GenerationResult {
    std::vector<int32_t> token_ids;
    std::string text;
    int num_prompt_tokens = 0;
    int num_generated_tokens = 0;
    bool finished = false;
    std::string finish_reason;
    // The prompt forward was stopped by prefill_progress. The first
    // prefill_kept rows of a contiguous KV cache still hold the prompt's leading
    // tokens; everything after them is gone.
    bool prefill_aborted = false;
    int prefill_kept = 0;
    const SpeculativeStats* spec_stats = nullptr;  // set by Generator after generate()

    // ---- Per-request timing (always populated, independent of FORGE_PROFILING) ----
    double prefill_ms = 0.0;  // prompt forward + first-token sample
    double decode_ms = 0.0;   // decode loop (excludes prefill; includes sampling)
    double prefill_ms_per_1k() const {
        return num_prompt_tokens > 0 ? prefill_ms * 1000.0 / num_prompt_tokens : 0.0;
    }
    double tokens_per_sec() const {
        // (generated - 1): the first generated token comes out of prefill.
        const int n = num_generated_tokens - 1;
        return n > 0 ? n / (decode_ms / 1000.0) : 0.0;
    }
};

class Generator {
public:
    Generator(InferenceContext& ctx, const SamplerConfig& sampler_cfg = SamplerConfig{});
    ~Generator();

    GenerationResult generate(const std::vector<int32_t>& prompt_tokens,
                              const GenerationConfig& config);

    using TokenCallback = std::function<void(int32_t token_id, int step)>;

    // `prefill_embeddings`, when non-null, is a [prompt_len, hidden_dim] tensor
    // of pre-computed embeddings (text token embeddings with vision embeddings
    // spliced in for multimodal requests). When supplied, the prefill skips the
    // token-embedding lookup and feeds these straight into the transformer
    // (ForwardRequest::from_embedding). Text-only requests always pass nullptr.
    GenerationResult generate(const std::vector<int32_t>& prompt_tokens,
                              const GenerationConfig& config, const TokenCallback& callback,
                              const TensorPtr& prefill_embeddings = nullptr);

    // Speculation statistics of the underlying executor (nullptr when the
    // speculative config is disabled).
    const SpeculativeStats* spec_stats() const;

private:
    InferenceContext& ctx_;
    Sampler sampler_;
    TensorPtr decode_input_gpu_;
    void* decode_token_buf_ = nullptr;
    std::unique_ptr<SpeculativeExecutor> spec_executor_;  // null when speculation disabled
};

}  // namespace forge
