#pragma once
// PowerPC SIMD kernels aggregate header (FORGE_ARCH_PPC + USE_ALTIVEC).
// Built for AltiVec (G4/G5, POWER6) and VSX (POWER7+) alike; ppc_simd.h wraps
// the few operations that differ. The "_vsx" suffix on kernel names is
// historical. Common CPU detection: always false on PowerPC (no AVX-512).

#include "ppc_simd.h"

#include "elementwise_kernels.h"
#include "norm_kernels.h"
#include "attn_kernels.h"
#include "sampling_kernels.h"
#include "kv_kernels.h"

#include "vec.h"
#include "vec_dot.h"
#include "gemv.h"
#include "gemm.h"
#include "gemv_jobs.h"
#include "dense_kernels.h"
#include "ternary_kernels.h"
#include "ssm_kernels.h"
#include "quants.h"

namespace forge {
namespace cpu {
inline bool cached_has_avx512_vnni() { return false; }
}  // namespace cpu
}  // namespace forge
