#pragma once
// Scratch buffer without the zero fill of scratch_vec. On a G4 clearing a
// buffer that is about to be overwritten costs as much as filling it: the
// allocator-backed vector clears element by element, and the lines then have to
// travel over the bus once more. Contents are undefined; every user writes
// before it reads. FORGE_PPC_SCRATCH: 1 = leave as is (G4 default), 0 = clear
// (the old behaviour, default elsewhere), 2 = fill with 0xA5 (for the tests).
#include <cstring>
#include "forge/host_mem_pool.h"
#include "ppc_simd.h"
namespace forge {
namespace cpu {
inline const int g_ppc_scratch = ppc_env_int("FORGE_PPC_SCRATCH", FORGE_PPC_G4, 0, 2);
template <typename T>
class raw_scratch {
    T* p_;
    size_t n_;
public:
    explicit raw_scratch(size_t n) : p_(n ? forge::host_mem::host_allocator<T>().allocate(n) : nullptr), n_(n) {
        if (n && g_ppc_scratch != 1) std::memset(static_cast<void*>(p_), g_ppc_scratch ? 0xA5 : 0, n * sizeof(T));
    }
    ~raw_scratch() { if (p_) forge::host_mem::host_allocator<T>().deallocate(p_, n_); }
    raw_scratch(const raw_scratch&) = delete;
    raw_scratch& operator=(const raw_scratch&) = delete;
    T* data() { return p_; }
    const T* data() const { return p_; }
    T& operator[](size_t i) { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }
};
}  // namespace cpu
}  // namespace forge
