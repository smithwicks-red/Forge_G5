#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace forge {

// Transform of a "Hadamard-folded" weight (GGUF metadata prism.hadamard.*, used
// by PrismML's ternary Bonsai 2 models). The file stores W_f = W * D * H, where
// D is a diagonal of +1/-1 and H the normalized Walsh-Hadamard matrix of size
// `block` repeated along the input. H and D are their own inverses, so
// W * x = W_f * (H * (D * x)): matmul_transB applies D, then H, to the input.
// A folded embedding table is read by row and undone with D * (H * row).
struct InputRotation {
    int block = 0;             // Hadamard size, a power of two
    std::vector<float> signs;  // one per input element; empty = all +1
    // rep > 1: reorder the input from [hd, nk, rep] to [hd, rep, nk] first
    // (value heads of a gated delta net: tiled order -> grouped by key head).
    int64_t perm_hd = 0;
    int64_t perm_nk = 0;
    int64_t perm_rep = 1;
};

using InputRotationPtr = std::shared_ptr<const InputRotation>;

namespace ops {

// out[M, K] = H * (D * perm(in[m])) for every row. in and out must not overlap.
void rotate_input(const InputRotation& r, const float* in, float* out, int M, int K);
// Inverse, in place, for rows looked up in a folded embedding table.
void unrotate_rows(const InputRotation& r, float* rows, int M, int K);

}  // namespace ops
}  // namespace forge
