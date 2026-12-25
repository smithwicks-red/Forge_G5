#include "cpu/common/thread_pool.h"
#include "forge/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "forge/cuda_kernels.h"
#include "forge/logger.h"
#include "forge/perf_profiler.h"

#include "cpu/simd.h"


#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {
// Distinct token ids in the repeat-penalty window (last `last_n` tokens of the
// history, or all of it when last_n <= 0). The penalty is applied ONCE per
// distinct token, as in llama.cpp (llama_sampler_penalties) and the CTRL paper.
// Applying it once per occurrence compounds it (x1.1^k): digits, which are
// single tokens, appear many times in a short window, so their logits were
// divided by 2x or more and greedy decoding garbled arithmetic (Qwen3.5,
// "x + (x + 1) = 1.50"). The CUDA kernel also raced on duplicate ids.
std::vector<int32_t> penalty_window_unique(const std::vector<int32_t>& hist, int last_n) {
    const int n = static_cast<int>(hist.size());
    const int start = (last_n > 0 && last_n < n) ? (n - last_n) : 0;
    std::vector<int32_t> ids(hist.begin() + start, hist.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}
}  // namespace

namespace {

// Parallel wrappers around the single-threaded SIMD sampling kernels.
// Decode logits are vocab-sized (e.g. 248K floats); the reduce/sort passes
// are pure streaming work that scales with threads. Chunked with fixed
// boundaries and ordered partial accumulation for run-to-run determinism.

constexpr int kSamplerParallelMinN = 16384;

inline void sampler_chunk(int n, int t, int nt, int& b, int& e) {
    b = static_cast<int>(static_cast<int64_t>(n) * t / nt);
    e = static_cast<int>(static_cast<int64_t>(n) * (t + 1) / nt);
}

float parallel_max_f32(const float* data, int n) {
    int nt = cpu::get_num_threads();
    if (nt > 1 && n >= kSamplerParallelMinN) {
        std::vector<float> partials(nt, -1e30f);
cpu::parallel_for_chunks_ex(n, 1, [&](int t, int nth, int g0, int g1) {
            int b = g0, e = g1;
            partials[t] = forge::cpu::max_f32(data + b, e - b);
        }
    );
        float m = partials[0];
        for (int t = 1; t < nt; ++t) m = std::max(m, partials[t]);
        return m;
    }
    return forge::cpu::max_f32(data, n);
}

float parallel_softcap_and_max_f32(float* data, int n, float cap) {
    int nt = cpu::get_num_threads();
    if (nt > 1 && n >= kSamplerParallelMinN) {
        std::vector<float> partials(nt, -1e30f);
cpu::parallel_for_chunks_ex(n, 1, [&](int t, int nth, int g0, int g1) {
            int b = g0, e = g1;
            partials[t] = forge::cpu::softcap_and_max_f32(data + b, e - b, cap);
        }
    );
        float m = partials[0];
        for (int t = 1; t < nt; ++t) m = std::max(m, partials[t]);
        return m;
    }
    return forge::cpu::softcap_and_max_f32(data, n, cap);
}

float parallel_exp_and_sum_f32(const float* data, float* out, int n, float max_val,
                               float inv_temp) {
    int nt = cpu::get_num_threads();
    if (nt > 1 && n >= kSamplerParallelMinN) {
        std::vector<float> partials(nt, 0.0f);
cpu::parallel_for_chunks_ex(n, 1, [&](int t, int nth, int g0, int g1) {
            int b = g0, e = g1;
            partials[t] = forge::cpu::exp_and_sum_f32(data + b, out + b, e - b, max_val, inv_temp);
        }
    );
        float sum = 0.0f;
        for (int t = 0; t < nt; ++t) sum += partials[t];
        return sum;
    }
    return forge::cpu::exp_and_sum_f32(data, out, n, max_val, inv_temp);
}

void parallel_scale_normalize_f32(float* data, int n, float inv) {
    int nt = cpu::get_num_threads();
    if (nt > 1 && n >= kSamplerParallelMinN) {
cpu::parallel_for_chunks_ex(n, 1, [&](int t, int nth, int g0, int g1) {
            int b = g0, e = g1;
            forge::cpu::scale_normalize_f32(data + b, e - b, inv);
        }
    );
        return;
    }
    forge::cpu::scale_normalize_f32(data, n, inv);
}

using ProbIdx = std::pair<float, int>;

// Descending probability; equal probabilities keep the lower token id first.
inline bool prob_before(const ProbIdx& a, const ProbIdx& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

// True if any of p[0..16) is greater than t.
inline bool any_gt_16(const float* p, float t) {
#if defined(USE_ALTIVEC) && !defined(USE_VSX)
    const __vector float vt = vec_splats(t);
    const __vector unsigned int m =
        vec_or(vec_or((__vector unsigned int)vec_cmpgt(forge::cpu::ppc_load(p), vt),
                      (__vector unsigned int)vec_cmpgt(forge::cpu::ppc_load(p + 4), vt)),
               vec_or((__vector unsigned int)vec_cmpgt(forge::cpu::ppc_load(p + 8), vt),
                      (__vector unsigned int)vec_cmpgt(forge::cpu::ppc_load(p + 12), vt)));
    return vec_any_ne(m, vec_splats(0u));
#else
    bool any = false;
    for (int i = 0; i < 16; ++i) any |= p[i] > t;
    return any;
#endif
}

// The k best of probs[b, e), unsorted (a heap whose front is the worst kept).
// Once the heap is full, whole blocks below its threshold are skipped, so this
// is one streaming read of the vocabulary and a few hundred heap updates.
void top_k_range(const float* probs, int b, int e, int k, std::vector<ProbIdx>& heap) {
    heap.clear();
    int i = b;
    for (; i < e && static_cast<int>(heap.size()) < k; ++i) heap.push_back({probs[i], i});
    std::make_heap(heap.begin(), heap.end(), prob_before);
    if (i >= e) return;
    float t = heap.front().first;
    const auto offer = [&](int j) {
        if (probs[j] > t) {
            std::pop_heap(heap.begin(), heap.end(), prob_before);
            heap.back() = {probs[j], j};
            std::push_heap(heap.begin(), heap.end(), prob_before);
            t = heap.front().first;
        }
    };
    for (; i + 16 <= e; i += 16) {
        if (any_gt_16(probs + i, t))
            for (int j = i; j < i + 16; ++j) offer(j);
    }
    for (; i < e; ++i) offer(i);
}

// Global top-k, descending, into out.
void parallel_top_k(const float* probs, std::vector<ProbIdx>& out, int n, int k) {
    const int nt = cpu::get_num_threads();
    if (nt > 1 && n >= kSamplerParallelMinN && k < n) {
        std::vector<std::vector<ProbIdx>> part(nt);
        cpu::parallel_for_chunks_ex(n, 16, [&](int t, int, int g0, int g1) {
            top_k_range(probs, g0, g1, k, part[t]);
        });
        out.clear();
        for (const auto& p : part) out.insert(out.end(), p.begin(), p.end());
    } else {
        top_k_range(probs, 0, n, k, out);
    }
    if (static_cast<int>(out.size()) > k) {
        std::nth_element(out.begin(), out.begin() + k, out.end(), prob_before);
        out.resize(k);
    }
    std::sort(out.begin(), out.end(), prob_before);
}

}  // namespace

Sampler::Sampler(const SamplerConfig& config) : config_(config) {
    rng_state_ = config.seed != 0 ? config.seed : 12345;
}

Sampler::~Sampler() {
#ifdef USE_CUDA
    if (cuda_argmax_buf_) {
        cudaFree(cuda_argmax_buf_);
        cuda_argmax_buf_ = nullptr;
    }
    if (d_token_history_) {
        cudaFree(d_token_history_);
        d_token_history_ = nullptr;
    }
#endif
}

uint64_t Sampler::next_rng() {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 7;
    rng_state_ ^= rng_state_ << 17;
    return rng_state_;
}

float Sampler::next_uniform() {
    return static_cast<float>(next_rng() & 0x7FFFFFFF) / static_cast<float>(0x7FFFFFFF);
}

int Sampler::sample(const TensorPtr& logits, int64_t pos) {
    if (!config_.do_sample || config_.temperature <= 0.0f) {
        int token_id = sample_greedy(logits);
        add_token_to_history(static_cast<int32_t>(token_id));
        return token_id;
    }
    int token_id = sample_temperature(logits, config_.temperature);
    add_token_to_history(static_cast<int32_t>(token_id));
    return token_id;
}

void Sampler::ensure_token_history_buffer(int n) {
#ifdef USE_CUDA
    if (n > d_token_history_capacity_) {
        if (d_token_history_) cudaFree(d_token_history_);
        cudaMalloc(&d_token_history_, n * sizeof(int32_t));
        d_token_history_capacity_ = n;
    }
#else
    (void)n;
#endif
}

void Sampler::ensure_scratch(int vocab_size) {
    logits_scratch_.resize(vocab_size);
    probs_scratch_.resize(vocab_size);
}

int Sampler::sample_greedy(const TensorPtr& logits) {
    int vocab_size = static_cast<int>(logits->numel());

    if (logits->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        SET_PERF_CONTEXT(-1, "sampler", -1, "cuda", 1);
        if (config_.repeat_penalty != 1.0f && !token_history_.empty()) {
            PERF_SCOPE("sampler/repeat_penalty_gpu");
            auto ids = penalty_window_unique(token_history_, config_.repeat_last_n);
            int hist_count = static_cast<int>(ids.size());
            ensure_token_history_buffer(hist_count);
            cudaMemcpy(d_token_history_, ids.data(),
                       hist_count * sizeof(int32_t), cudaMemcpyHostToDevice);
            cuda::launch_repeat_penalty(static_cast<float*>(logits->data()),
                                         d_token_history_,
                                         hist_count,
                                         config_.repeat_penalty, vocab_size);
        }
        {
            PERF_SCOPE("sampler/argmax_gpu");
            if (!cuda_argmax_buf_) {
                cudaMalloc(&cuda_argmax_buf_, sizeof(int32_t));
            }
            cuda::launch_argmax(static_cast<const float*>(logits->data()),
                                static_cast<int32_t*>(cuda_argmax_buf_), vocab_size);
        }
        int32_t result;
        {
            PERF_SCOPE("sampler/d2h_argmax");
            cudaMemcpy(&result, cuda_argmax_buf_, sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
        return result;
#endif
    }

    return greedy_sample_impl(static_cast<const float*>(logits->data()), vocab_size);
}

// Shared CPU core for greedy sampling: copies `logits` into scratch, applies
// repeat penalty, then argmax (with optional softcap).
int Sampler::greedy_sample_impl(const float* logits, int vocab_size) {
    SET_PERF_CONTEXT(-1, "sampler", -1, "cpu", 1);

    ensure_scratch(vocab_size);
    std::vector<float>& host_logits = logits_scratch_;
    {
        PERF_SCOPE("sampler/logits_memcpy");
        std::memcpy(host_logits.data(), logits,
                    static_cast<size_t>(vocab_size) * sizeof(float));
    }

    if (config_.repeat_penalty != 1.0f && !token_history_.empty()) {
        PERF_SCOPE("sampler/repeat_penalty");
        apply_repeat_penalty(host_logits.data(), vocab_size);
    }

    PERF_SCOPE("sampler/argmax_cpu");
    if (config_.logit_softcapping > 0.0f) {
        return forge::cpu::softcap_and_argmax_f32(host_logits.data(), vocab_size,
                                                  config_.logit_softcapping);
    }
    return forge::cpu::argmax_f32(host_logits.data(), vocab_size);
}

int Sampler::sample_ptr(const float* logits, int vocab_size) {
    if (!config_.do_sample || config_.temperature <= 0.0f)
        return sample_greedy_ptr(logits, vocab_size);
    return sample_temperature_ptr(logits, vocab_size, config_.temperature);
}

int Sampler::sample_greedy_ptr(const float* logits, int vocab_size) {
    return greedy_sample_impl(logits, vocab_size);
}

int Sampler::sample_temperature_ptr(const float* logits, int vocab_size, float temperature) {
    return temperature_sample_impl(logits, vocab_size, temperature);
}

int Sampler::sample_temperature(const TensorPtr& logits, float temperature) {
    int vocab_size = static_cast<int>(logits->numel());

    // GPU sampling path: Gumbel-max trick on device
    // Falls back to CPU when top_k > 0 or top_p < 1.0 (complex filtering)
    if (logits->device() == DeviceType::CUDA && config_.top_k <= 0 && config_.top_p >= 1.0f) {
#ifdef USE_CUDA
        {
            PERF_SCOPE("sampler/gumbel_gpu");
            if (config_.repeat_penalty != 1.0f && !token_history_.empty()) {
                auto ids = penalty_window_unique(token_history_, config_.repeat_last_n);
                int hist_count = static_cast<int>(ids.size());
                ensure_token_history_buffer(hist_count);
                cudaMemcpy(d_token_history_, ids.data(),
                           hist_count * sizeof(int32_t), cudaMemcpyHostToDevice);
                cuda::launch_repeat_penalty(static_cast<float*>(logits->data()),
                                            d_token_history_,
                                            hist_count,
                                            config_.repeat_penalty, vocab_size);
            }
            if (config_.logit_softcapping > 0.0f) {
                cuda::launch_logit_softcap(static_cast<float*>(logits->data()),
                                           config_.logit_softcapping, true,
                                           nullptr, 0, vocab_size);
            }
            if (!cuda_argmax_buf_) {
                cudaMalloc(&cuda_argmax_buf_, sizeof(int32_t));
            }
            cuda::launch_gumbel_sample(static_cast<const float*>(logits->data()),
                                        static_cast<int32_t*>(cuda_argmax_buf_),
                                        temperature, config_.seed, vocab_size);
        }
        int32_t result;
        cudaMemcpy(&result, cuda_argmax_buf_, sizeof(int32_t), cudaMemcpyDeviceToHost);
        return result;
#endif
    }

    // CUDA with top_k/top_p: D2H once, then run the CPU chain.
    if (logits->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        ensure_scratch(vocab_size);
        {
            PERF_SCOPE("sampler/logits_d2h");
            cudaMemcpy(logits_scratch_.data(), logits->data(), vocab_size * sizeof(float),
                       cudaMemcpyDeviceToHost);
        }
        return temperature_sample_impl(logits_scratch_.data(), vocab_size, temperature);
#endif
    }

    return temperature_sample_impl(static_cast<const float*>(logits->data()), vocab_size,
                                   temperature);
}

// Shared CPU core for temperature sampling: copies `logits` into scratch,
// applies repeat penalty + softcap, softmax(1/T), top-k and top-p filtering,
// then multinomial sampling.
int Sampler::temperature_sample_impl(const float* logits_in, int vocab_size, float temperature) {
    ensure_scratch(vocab_size);
    std::vector<float>& host_logits = logits_scratch_;
    {
        PERF_SCOPE("sampler/logits_memcpy");
        std::memcpy(host_logits.data(), logits_in,
                    static_cast<size_t>(vocab_size) * sizeof(float));
    }

    if (config_.repeat_penalty != 1.0f && !token_history_.empty()) {
        PERF_SCOPE("sampler/repeat_penalty");
        apply_repeat_penalty(host_logits.data(), vocab_size);
    }
    {
        PERF_SCOPE("sampler/softmax_sample");

        float max_val;
        bool has_softcap = (config_.logit_softcapping > 0.0f);
        if (has_softcap) {
            float cap = config_.logit_softcapping;
            max_val = parallel_softcap_and_max_f32(host_logits.data(), vocab_size, cap);
        } else {
            max_val = parallel_max_f32(host_logits.data(), vocab_size);
        }

        std::vector<float>& probs = probs_scratch_;
        float inv_temp = 1.0f / temperature;
        float sum = parallel_exp_and_sum_f32(host_logits.data(), probs.data(), vocab_size, max_val,
                                             inv_temp);
        parallel_scale_normalize_f32(probs.data(), vocab_size, 1.0f / sum);

        // Kept candidates in descending order. The filters only ever keep a
        // few tokens, so nothing below touches the whole vocabulary again.
        std::vector<ProbIdx>& kept = kept_scratch_;
        kept.clear();
        const auto renormalize = [&] {
            float total = 0.0f;
            for (const auto& c : kept) total += c.first;
            const float inv = 1.0f / total;
            for (auto& c : kept) c.first *= inv;
        };
        bool filtered = false;

        if (config_.top_k > 0 && config_.top_k < vocab_size) {
            parallel_top_k(probs.data(), kept, vocab_size, config_.top_k);
            renormalize();
            filtered = true;
        }

        if (config_.top_p < 1.0f) {
            // Without top_k, look at the best 256 first and widen only if their
            // mass does not reach top_p.
            for (int k = filtered ? static_cast<int>(kept.size()) : std::min(256, vocab_size);;
                 k = static_cast<int>(std::min<int64_t>(int64_t{k} * 8, vocab_size))) {
                if (!filtered) parallel_top_k(probs.data(), kept, vocab_size, k);
                float acc = 0.0f;
                size_t cutoff = 0;
                for (size_t i = 0; i < kept.size() && cutoff == 0; ++i) {
                    acc += kept[i].first;
                    if (acc > config_.top_p) cutoff = i + 1;
                }
                if (cutoff) kept.resize(cutoff);
                if (cutoff || filtered || k == vocab_size) break;
            }
            renormalize();
            filtered = true;
        }

        const float r = next_uniform();
        float cumsum = 0.0f;
        if (filtered) {
            // Walk in token-id order, as a scan over the full vocabulary would.
            std::sort(kept.begin(), kept.end(),
                      [](const ProbIdx& a, const ProbIdx& b) { return a.second < b.second; });
            for (const auto& c : kept) {
                cumsum += c.first;
                if (cumsum >= r) return c.second;
            }
            return kept.back().second;
        }
        for (int i = 0; i < vocab_size; ++i) {
            cumsum += probs[i];
            if (cumsum >= r)
                return i;
        }

        return vocab_size - 1;
    }
}

std::vector<std::pair<int32_t, float>> Sampler::last_candidates(int k) const {
    std::vector<std::pair<int32_t, float>> out;
    const int n = static_cast<int>(logits_scratch_.size());
    k = std::min(k, n);
    if (k <= 0) return out;
    std::vector<ProbIdx> best;
    parallel_top_k(logits_scratch_.data(), best, n, k);
    out.reserve(best.size());
    for (const auto& c : best) out.push_back({static_cast<int32_t>(c.second), c.first});
    return out;
}

void Sampler::set_config(const SamplerConfig& config) {
    config_ = config;
    if (config.seed != 0)
        rng_state_ = config.seed;
}

const SamplerConfig& Sampler::config() const {
    return config_;
}

void Sampler::apply_repeat_penalty(float* logits, int size) const {
    float penalty = config_.repeat_penalty;
    // last_n <= 0: use full history (legacy behavior); otherwise only the last N tokens.
    // Each distinct token is penalized once (see penalty_window_unique).
    for (int32_t tid : penalty_window_unique(token_history_, config_.repeat_last_n)) {
        if (tid >= 0 && tid < size) {
            if (logits[tid] > 0.0f) {
                logits[tid] /= penalty;
            } else {
                logits[tid] *= penalty;
            }
        }
    }
}

void Sampler::add_token_to_history(int32_t token_id) {
    token_history_.push_back(token_id);
}

void Sampler::clear_history() {
    token_history_.clear();
}

std::vector<BatchSampleResult> Sampler::sample_batch(const TensorPtr& logits_batch,
                                                      const InferenceBatch& batch) {
    std::vector<BatchSampleResult> results;
    if (!logits_batch || batch.empty())
        return results;

    // Determine vocab_size from logits shape
    auto& shape = logits_batch->shape();
    int vocab_size = static_cast<int>(shape.back());
    int total_rows = static_cast<int>(logits_batch->numel()) / vocab_size;

    // For the default sequential fallback, forward_batch() returns only
    // the last sequence's logits [1, vocab_size]. In that case we need
    // to call forward() individually per sequence.
    //
    // For a true batch implementation that returns [total_tokens, vocab],
    // we extract each sequence's last-token logits.
    //
    // Heuristic: if total_rows == 1, it's the sequential fallback.
    // If total_rows == batch.n_tokens(), it's a true batch result.
    if (total_rows == 1) {
        // Sequential fallback: only the last sequence's logits are available.
        // Sample only the last item that requested logits.
        for (int i = static_cast<int>(batch.items.size()) - 1; i >= 0; --i) {
            if (batch.items[i].logits) {
                BatchSampleResult r;
                r.seq_index = i;
                r.seq_id = batch.items[i].seq_id;
                r.token_id = static_cast<int32_t>(sample(logits_batch, batch.items[i].start_pos));
                results.push_back(r);
                break;  // only last sequence's logits available
            }
        }
    } else {
        // True batch: extract each sequence's last-token logits.
        // Logits are [total_tokens, vocab_size], and we need the last token
        // of each sequence.
        auto offsets = batch.token_offsets();

        // Ensure logits are on CPU for extraction
        TensorPtr logits_cpu = logits_batch;
        if (logits_batch->device() == DeviceType::CUDA) {
            logits_cpu = std::make_shared<Tensor>(DataType::FP32, logits_batch->shape(),
                                                   DeviceType::CPU);
            logits_cpu->copy_from(*logits_batch);
        }
        const float* data = static_cast<const float*>(logits_cpu->data());

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.items[i].logits)
                continue;

            int seq_len = static_cast<int>(batch.items[i].tokens.size());
            int last_row = offsets[i] + seq_len - 1;

            // Extract last-token logits for this sequence
            auto seq_logits = std::make_shared<Tensor>(DataType::FP32,
                                                        std::vector<int64_t>{vocab_size},
                                                        DeviceType::CPU);
            std::memcpy(seq_logits->data(), data + last_row * vocab_size,
                        vocab_size * sizeof(float));

            BatchSampleResult r;
            r.seq_index = i;
            r.seq_id = batch.items[i].seq_id;
            r.token_id = static_cast<int32_t>(sample(seq_logits, batch.items[i].start_pos + seq_len - 1));
            results.push_back(r);
        }
    }

    return results;
}

}  // namespace forge
