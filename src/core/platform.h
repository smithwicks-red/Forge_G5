#pragma once
// Cross-platform portability helpers

#ifdef _WIN32
#define NOMINMAX
#include <BaseTsd.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>

typedef SSIZE_T ssize_t;
#define PROT_READ 0
#define MAP_PRIVATE 0
#define FORGE_MAP_FAILED ((void*)-1)

// POSIX compat wrappers (avoid macro conflicts with class method names)
static inline int forge_open(const char* path, int flags) {
    return _open(path, flags);
}
static inline int forge_close(int fd) {
    return _close(fd);
}
static inline ssize_t forge_read(int fd, void* buf, size_t count) {
    return static_cast<ssize_t>(_read(fd, buf, static_cast<unsigned int>(count)));
}

struct PortStat {
    long st_size;
};
typedef PortStat forge_stat_t;

static inline int forge_fstat(int fd, forge_stat_t* st) {
    struct _stat64 s;
    int r = _fstat64(fd, &s);
    st->st_size = static_cast<long>(s.st_size);
    return r;
}

static inline void* forge_mmap(void*, size_t length, int, int, int fd, long long) {
    HANDLE hFile = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (hFile == INVALID_HANDLE_VALUE)
        return (void*)-1;
    // Use 64-bit size so files >4GB map correctly (CreateFileMapping takes the
    // size as high/low DWORD parts; a plain cast to DWORD truncates to 4GB).
    ULARGE_INTEGER sz;
    sz.QuadPart = static_cast<ULONGLONG>(length);
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, sz.HighPart,
                                     sz.LowPart, nullptr);
    if (!hMap)
        return (void*)-1;
    void* ptr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    return ptr ? ptr : (void*)-1;
}

static inline int forge_munmap(void* addr, size_t) {
    return UnmapViewOfFile(addr) ? 0 : -1;
}

// Make a read-only file mapping privately writable (copy-on-write). Not
// supported for the read-only views created above.
static inline int forge_mprotect_rw(void*, size_t) {
    return -1;
}

// Eagerly pull the mapped range into memory (cold-cache readahead). No-op on
// Windows versions without PrefetchVirtualMemory (Win8+).
static inline void forge_prefetch(void* addr, size_t length) {
#if _WIN32_WINNT >= 0x0602
    WIN32_MEMORY_RANGE_ENTRY entry{addr, length};
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#endif
}

// Lock the mapped range into physical RAM (prevent paging). Returns 0 on success.
static inline int forge_mlock(const void* addr, size_t length) {
    return VirtualLock(const_cast<LPVOID>(addr), length) ? 0 : -1;
}
static inline int forge_munlock(const void* addr, size_t length) {
    return VirtualUnlock(const_cast<LPVOID>(addr), length) ? 0 : -1;
}

#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct stat forge_stat_t;
static inline int forge_fstat(int fd, forge_stat_t* st) {
    return fstat(fd, st);
}
static inline void* forge_mmap(void* a, size_t l, int p, int f, int fd, off_t o) {
    return mmap(a, l, p, f, fd, o);
}
static inline int forge_munmap(void* a, size_t l) {
    return munmap(a, l);
}
// Make a MAP_PRIVATE file mapping writable; writes go to copy-on-write pages
// and never reach the file.
static inline int forge_mprotect_rw(void* a, size_t l) {
    return mprotect(a, l, PROT_READ | PROT_WRITE);
}
static inline void forge_prefetch(void* addr, size_t length) {
    madvise(addr, length, MADV_WILLNEED);
}
static inline int forge_mlock(const void* addr, size_t length) {
    return mlock(addr, length);
}
static inline int forge_munlock(const void* addr, size_t length) {
    return munlock(addr, length);
}
#define FORGE_MAP_FAILED MAP_FAILED
static inline int forge_open(const char* path, int flags) {
    return open(path, flags);
}
static inline int forge_close(int fd) {
    return close(fd);
}
static inline ssize_t forge_read(int fd, void* buf, size_t count) {
    return read(fd, buf, count);
}
static inline ssize_t forge_pread(int fd, void* buf, size_t count, off_t off) {
    return pread(fd, buf, count, off);
}
// Zero-filled private memory, released with forge_munmap(). NULL on failure.
static inline void* forge_map_anon(size_t l) {
#ifdef MAP_ANON
    void* p = mmap(nullptr, l, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
#else
    void* p = mmap(nullptr, l, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#endif
    return p == MAP_FAILED ? nullptr : p;
}
#endif
