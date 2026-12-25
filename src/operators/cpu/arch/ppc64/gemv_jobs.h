#pragma once
// Several one-row products out = x * w^T in one parallel region (big-endian
// AltiVec). A mixture-of-experts layer or a recurrent layer needs many small
// matrices per token; run one at a time, each pays a pool wake-up, a barrier
// and a quantization of the same activations.
//
// The rows go through the same kernels as gemm_*_K_vsx / gemv_*_transB_vsx
// with M == 1, so every element is bit-identical to separate calls.
// FORGE_PPC_JOBS=0 turns this off.

#include "gemm.h"
#include "gemv.h"

#include <memory>
#include <vector>

namespace forge {
namespace cpu {

struct GemvJobPpc {
    DataType dt;
    const float* x;    // [K]
    const uint8_t* w;  // [N, K]
    float* out;        // [N]
    int K, N;
};

#ifdef FORGE_PPC_KQ_VEPI

inline const int g_ppc_jobs = ppc_env_int("FORGE_PPC_JOBS", 1, 0, 1);

struct GemvJobKernel {
    KQuantRow1 kq = nullptr;
    Q32RowSt q32 = nullptr;
    int block_bytes = 0;
};

static inline GemvJobKernel gemv_job_kernel(DataType dt, const uint8_t* w) {
    const bool al = (reinterpret_cast<uintptr_t>(w) & 15) == 0;
    switch (dt) {
        case DataType::Q4_K: return {al ? q4_K_row1<true> : q4_K_row1<false>, nullptr, 144};
        case DataType::Q5_K: return {al ? q5_K_row1<true> : q5_K_row1<false>, nullptr, 176};
        case DataType::Q6_K: return {q6_K_row1, nullptr, 210};
        case DataType::Q4_0: return {nullptr, dot_q4_0_row_st, 18};
        case DataType::Q5_0: return {nullptr, dot_q5_0_row_st, 22};
        case DataType::Q8_0: return {nullptr, dot_q8_0_row_st, 34};
        default: return {};
    }
}

// False (nothing written) if any job's format has no one-row kernel here.
static inline bool gemv_jobs(const std::vector<GemvJobPpc>& jobs) {
    if (!g_ppc_jobs || !g_ppc_kq1i || ppc_gemv_rows() >= 2) return false;
    const int n = static_cast<int>(jobs.size());
    std::vector<GemvJobKernel> kern(n);
    for (int j = 0; j < n; ++j) {
        kern[j] = gemv_job_kernel(jobs[j].dt, jobs[j].w);
        if (kern[j].block_bytes == 0 || jobs[j].K % (kern[j].kq ? 256 : 32) != 0) return false;
    }

    // Each distinct (x, block family) is quantized once.
    std::vector<std::unique_ptr<activations_q8_K>> ak;
    std::vector<std::unique_ptr<activations_q8_32>> a32;
    std::vector<int> act(n);
    std::vector<int64_t> cost(n + 1, 0);  // bytes of weights before job j
    std::vector<size_t> row_bytes(n);
    for (int j = 0; j < n; ++j) {
        const bool kq = kern[j].kq != nullptr;
        act[j] = -1;
        for (int i = j - 1; i >= 0 && act[j] < 0; --i)
            if (jobs[i].x == jobs[j].x && jobs[i].K == jobs[j].K && (kern[i].kq != nullptr) == kq)
                act[j] = act[i];
        if (act[j] < 0 && kq) {
            act[j] = static_cast<int>(ak.size());
            ak.emplace_back(new activations_q8_K(jobs[j].x, 1, jobs[j].K));
        } else if (act[j] < 0) {
            act[j] = static_cast<int>(a32.size());
            a32.emplace_back(new activations_q8_32(jobs[j].x, jobs[j].K));
        }
        row_bytes[j] = static_cast<size_t>(jobs[j].K / (kq ? 256 : 32)) * kern[j].block_bytes;
        cost[j + 1] = cost[j] + static_cast<int64_t>(row_bytes[j]) * jobs[j].N;
    }

    // Split by bytes of weights, not by rows: the matrices differ in width.
    constexpr int SLOTS = 1024;
    const int pf = ppc_pf_bytes();
    cpu::parallel_for_chunks(SLOTS, 1, [&](int s0, int s1) {
        const int64_t lo = cost[n] * s0 / SLOTS, hi = cost[n] * s1 / SLOTS;
        for (int j = 0; j < n; ++j) {
            const int64_t rb = static_cast<int64_t>(row_bytes[j]);
            // Rows whose first byte lies in [lo, hi).
            const auto first = [&](int64_t at) {
                const int64_t r = at <= cost[j] ? 0 : (at - cost[j] + rb - 1) / rb;
                return static_cast<int>(r < jobs[j].N ? r : jobs[j].N);
            };
            const uint8_t* w = jobs[j].w;
            const int r1 = first(hi);
            if (kern[j].kq) {
                const activations_q8_K& q = *ak[act[j]];
                for (int r = first(lo); r < r1; ++r)
                    kern[j].kq(w + r * rb, q.q(0, 0), q.bs(0, 0), q.bs8(0, 0), q.scale4(0, 0), q.nb,
                               pf, jobs[j].out + r);
            } else {
                const activations_q8_32& q = *a32[act[j]];
                for (int r = first(lo); r < r1; ++r) kern[j].q32(w + r * rb, q, jobs[j].out + r);
            }
        }
    });
    return true;
}

#else
static inline bool gemv_jobs(const std::vector<GemvJobPpc>&) { return false; }
#endif

}  // namespace cpu
}  // namespace forge
