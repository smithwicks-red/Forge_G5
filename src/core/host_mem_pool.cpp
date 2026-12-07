#include "forge/host_mem_pool.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdlib.h>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(_MSC_VER)
#include <malloc.h>
#endif
#if defined(__linux__)
#include <fstream>
#include <string>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace forge {
namespace host_mem {

namespace {

// 64 bytes covers AVX-512, NEON (16) and VSX (16) alignment requirements.
// Sizes are rounded up to a multiple of it by align_up().
constexpr size_t kAlignment = 64;

// MSVC has no C11 aligned_alloc, so use _aligned_malloc/_aligned_free there
// (note the argument order: _aligned_malloc(size, alignment)). Elsewhere use
// POSIX posix_memalign rather than std::aligned_alloc: the latter needs C11
// aligned_alloc in the C library, which e.g. macOS only gained in 10.15.
void* raw_aligned_alloc(size_t alignment, size_t size) {
#if defined(_MSC_VER)
    return _aligned_malloc(size, alignment);
#else
    void* ptr = nullptr;
    return posix_memalign(&ptr, alignment, size) == 0 ? ptr : nullptr;
#endif
}

void raw_aligned_free(void* ptr) {
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Cap on bytes retained in the cache. System RAM is cheap; keep it generous so
// the per-op working set never thrashes, but bounded so a growing allocation
// pattern (e.g. long prefill) returns memory to the OS.
constexpr size_t kMaxCachedBytes = 256ull * 1024 * 1024;

// Blocks larger than this are never cached (returned straight to the OS).
// Decode/prefill working-set buffers are at most a few MB; this prevents
// one-time load buffers (e.g. model preprocessing) from pinning RAM forever.
constexpr size_t kMaxCachedBlockBytes = 8ull * 1024 * 1024;

struct Pool {
    std::mutex mutex;

    // Free buffers, bucketed by aligned size.
    std::unordered_map<size_t, std::vector<void*>> free_list;

    // Authoritative pointer -> aligned bucket size for every buffer we know
    // about (both handed-out and cached), so deallocate() is self-describing.
    std::unordered_map<void*, size_t> sizes;

    size_t cached = 0;   // bytes currently sitting in the free list
    size_t allocs = 0;   // total allocate() calls
    size_t hits = 0;     // allocate() calls served from the free list

    static size_t align_up(size_t bytes) {
        return (bytes + kAlignment - 1) & ~(kAlignment - 1);
    }
};

Pool& pool() {
    static Pool p;
    return p;
}

}  // namespace

void* allocate(size_t bytes) {
    if (bytes == 0)
        return nullptr;
    Pool& p = pool();
    const size_t aligned = Pool::align_up(bytes);

    {
        std::lock_guard<std::mutex> lock(p.mutex);
        p.allocs++;
        auto it = p.free_list.find(aligned);
        if (it != p.free_list.end() && !it->second.empty()) {
            void* ptr = it->second.back();
            it->second.pop_back();
            p.cached -= aligned;
            p.hits++;
            return ptr;
        }
    }

    void* ptr = raw_aligned_alloc(kAlignment, aligned);
    if (!ptr) {
        // Allocation failed (or unsupported): drop the cache and retry once.
        clear_cache();
        ptr = raw_aligned_alloc(kAlignment, aligned);
    }
    if (!ptr) {
        std::fprintf(stderr, "[host_mem_pool] aligned_alloc(%zu) failed\n", aligned);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        p.sizes[ptr] = aligned;
    }
    return ptr;
}

void deallocate(void* ptr) {
    if (!ptr)
        return;
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);

    auto sit = p.sizes.find(ptr);
    if (sit == p.sizes.end()) {
        // Not one of ours: hand straight back to the OS.
        std::free(ptr);
        return;
    }
    const size_t aligned = sit->second;

    if (aligned > kMaxCachedBlockBytes || p.cached + aligned > kMaxCachedBytes) {
        // Block too large or cache full: release straight to the OS.
        raw_aligned_free(ptr);
        p.sizes.erase(sit);
        return;
    }

    p.free_list[aligned].push_back(ptr);
    p.cached += aligned;
}

void clear_cache() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    for (auto& [aligned, blocks] : p.free_list) {
        for (void* ptr : blocks) {
            raw_aligned_free(ptr);
            p.sizes.erase(ptr);
        }
        blocks.clear();
    }
    p.free_list.clear();
    p.cached = 0;
}

size_t cached_bytes() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    return p.cached;
}

size_t alloc_count() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    return p.allocs;
}

size_t hit_count() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    return p.hits;
}

size_t live_count() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    return p.sizes.size();
}

void print_stats() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lock(p.mutex);
    double hit_pct = p.allocs > 0 ? 100.0 * p.hits / p.allocs : 0.0;
    std::fprintf(stderr, "[host_mem_pool] allocs=%zu hits=%zu (%.1f%%) cached=%zuKB live=%zu\n",
                 p.allocs, p.hits, hit_pct, p.cached / 1024, p.sizes.size());
}

size_t available_system_bytes() {
#if defined(__linux__)
    std::ifstream in("/proc/meminfo");
    if (!in)
        return 0;
    std::string key;
    unsigned long long kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:")
            return static_cast<size_t>(
                std::min<unsigned long long>(kb * 1024ull, std::numeric_limits<size_t>::max()));
        std::string rest;
        std::getline(in, rest);  // consume the remainder of this line
    }
    return 0;
#elif defined(__APPLE__)
    // Free plus inactive pages: inactive pages are reclaimed without paging
    // anything out, which is about what Linux reports as MemAvailable. The
    // 32-bit vm_statistics form exists on every Darwin release
    // (host_statistics64 needs 10.6).
    mach_port_t host = mach_host_self();
    vm_statistics_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO_COUNT;
    vm_size_t page = 0;
    const bool ok = host_page_size(host, &page) == KERN_SUCCESS &&
                    host_statistics(host, HOST_VM_INFO, reinterpret_cast<host_info_t>(&vm),
                                    &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (!ok || page == 0)
        return 0;
    const uint64_t bytes =
        (static_cast<uint64_t>(vm.free_count) + static_cast<uint64_t>(vm.inactive_count)) *
        static_cast<uint64_t>(page);
    // A 32-bit process cannot use more than size_t anyway.
    return static_cast<size_t>(std::min<uint64_t>(bytes, std::numeric_limits<size_t>::max()));
#else
    return 0;
#endif
}

}  // namespace host_mem
}  // namespace forge
