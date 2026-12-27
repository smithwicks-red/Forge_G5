// Memory microbenchmark for the PowerPC 7447A (PowerBook G4). No model needed.
//   A0 clock check   A1 memory latency   A2 weight-stream read   A3 is the L2's
//   "other half of the 64-byte line" prefetch on?
// A2 decides how Forge should prefetch weights on this chip.
//   bench_mem [MB, default 64] [rounds, default 3]
//   bench_mem clock        only the clock check
// Prints one line per result; "MHz <n>" is the measured clock.
#include <sys/time.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <altivec.h>
#undef vector
#undef pixel
#undef bool

#if defined(__APPLE__) && defined(__ppc64__)
#    error build this one as 32-bit
#endif

static double now() {
    timeval t;
    gettimeofday(&t, nullptr);
    return t.tv_sec + t.tv_usec * 1e-6;
}
static uint32_t rs = 2463534242u;
static uint32_t rnd() {
    rs ^= rs << 13;
    rs ^= rs >> 17;
    rs ^= rs << 5;
    return rs;
}
template <typename T>
static void shuffle(std::vector<T>& v) {
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[rnd() % i]);
}
static volatile uint32_t sink;

// ---- A0 -------------------------------------------------------------------
// Dependent addi: exactly one per cycle.
// (Spelled out: Apple's assembler has no .rept.)
#define A4 "addi %0,%0,1\n\taddi %0,%0,1\n\taddi %0,%0,1\n\taddi %0,%0,1\n\t"
#define A32 A4 A4 A4 A4 A4 A4 A4 A4
#define A256 A32 A32 A32 A32 A32 A32 A32 A32
static double measure_mhz() {
    double best = 0;
    for (int k = 0; k < 5; ++k) {
        uint32_t x = 0, n = 400000;
        const double t0 = now();
        __asm__ volatile(
            "mtctr %1\n\t"
            "1:\n\t"
            A256
            "bdnz 1b"
            : "+b"(x) : "r"(n) : "ctr");
        const double t = now() - t0;
        sink = x;
        best = std::max(best, 256.0 * n / t * 1e-6);
    }
    return best;
}

// ---- A1 -------------------------------------------------------------------
// Pointer chase through the byte offsets in `order` (each 4-byte aligned).
static double chase_ns(uint8_t* base, const std::vector<uint32_t>& order, double secs) {
    const size_t n = order.size();
    for (size_t i = 0; i < n; ++i)
        *reinterpret_cast<void**>(base + order[i]) = base + order[(i + 1) % n];
    void** p = reinterpret_cast<void**>(base + order[0]);
    for (size_t i = 0; i < n; ++i) p = reinterpret_cast<void**>(*p);
    size_t loads = 0;
    const double t0 = now();
    double t;
    do {
        for (size_t i = 0; i < 65536; ++i) p = reinterpret_cast<void**>(*p);
        loads += 65536;
        t = now() - t0;
    } while (t < secs);
    sink = (uint32_t)(uintptr_t)p;
    return t / loads * 1e9;
}

static void latency(uint8_t* buf, size_t bytes) {
    std::vector<uint32_t> o;
    for (uint32_t kb : {16u, 256u}) {
        o.clear();
        for (uint32_t i = 0; i < kb * 1024; i += 64) o.push_back(i);
        shuffle(o);
        printf("A1 latency  %-34s %7.1f ns\n", kb == 16 ? "L1 (16 KB)" : "L2 (256 KB, page table warm)",
               chase_ns(buf, o, 0.5));
    }
    const uint32_t pages = (uint32_t)(bytes / 4096);
    // Every load in a different page than the one before: cache miss + TLB miss.
    // Eight different lines per page keep the lines themselves out of the L2.
    o.clear();
    std::vector<uint32_t> pg(pages), slot;
    for (uint32_t i = 0; i < pages; ++i) pg[i] = i;
    for (int r = 0; r < 8; ++r) {
        shuffle(pg);
        for (uint32_t p : pg) o.push_back(p * 4096 + ((p * 5 + r * 8 + rnd() % 8) % 64) * 64);
    }
    std::vector<uint32_t> u(o);
    std::sort(u.begin(), u.end());
    if (std::unique(u.begin(), u.end()) != u.end()) printf("A1 warning: repeated line\n");
    const double far_ns = chase_ns(buf, o, 1.0);
    // All 64 lines of a page in random order, then the next page: cache miss only.
    o.clear();
    shuffle(pg);
    for (uint32_t i = 0; i < 64; ++i) slot.push_back(i);
    for (uint32_t p : pg) {
        shuffle(slot);
        for (uint32_t s : slot) o.push_back(p * 4096 + s * 64);
    }
    const double near_ns = chase_ns(buf, o, 1.0);
    printf("A1 latency  %-34s %7.1f ns\n", "RAM, new page every load", far_ns);
    printf("A1 latency  %-34s %7.1f ns\n", "RAM, 64 loads per page", near_ns);
    printf("A1 latency  %-34s %7.1f ns\n", "difference (about one TLB miss)", far_ns - near_ns);
}

// ---- A2 -------------------------------------------------------------------
typedef __vector unsigned int vu32;
// The loads are asm so the compiler cannot move them across the prefetches.
static inline __attribute__((always_inline)) vu32 lvx(const uint8_t* p, long off) {
    vu32 v;
    __asm__ volatile("lvx %0,%1,%2" : "=v"(v) : "b"(p), "r"(off));
    return v;
}
static inline __attribute__((always_inline)) vu32 lvxl(const uint8_t* p, long off) {
    vu32 v;
    __asm__ volatile("lvxl %0,%1,%2" : "=v"(v) : "b"(p), "r"(off));
    return v;
}
static inline __attribute__((always_inline)) void dcbt(const uint8_t* p, long off) {
    __asm__ volatile("dcbt %0,%1" : : "b"(p), "r"(off));
}
static uint32_t fold(vu32 a) {
    union {
        vu32 v;
        uint32_t u[4];
    } x;
    x.v = a;
    return x.u[0] ^ x.u[1] ^ x.u[2] ^ x.u[3];
}
// WORK = 1 adds a dependent chain of 20 four-cycle vmaddfp per 144 bytes, about
// the 80-90 cycles the Q4_K decode kernel needs, so the prefetch is judged at
// the pace it will really run at.
struct Work {
    __vector float f, k;
    Work() : f(vec_splats(1.0f)), k(vec_splats(0.5f)) {}
    template <int W>
    inline __attribute__((always_inline)) void run() {
        if (!W) return;
#define M4 "vmaddfp %0,%0,%1,%1\n\tvmaddfp %0,%0,%1,%1\n\tvmaddfp %0,%0,%1,%1\n\tvmaddfp %0,%0,%1,%1\n\t"
        __asm__ volatile(M4 M4 "vmaddfp %0,%0,%1,%1\n\tvmaddfp %0,%0,%1,%1" : "+v"(f) : "v"(k));
#undef M4
    }
};

enum { PF_NONE, PF_G5, PF_LINES };
enum { TLB_NONE, TLB_DST, TLB_LOAD };
static const long kLead = 512;

// One pass in 288-byte steps: two Q4_K blocks, nine 32-byte lines.
template <int PF, int TLB, int W>
static uint32_t pass_dcbt(const uint8_t* p, size_t n, long d) {
    const uint8_t* const end = p + n;
    vu32 a = vec_splats(0u), b = a;
    Work w;
    // Prime a page before the prefetches reach it, and at least kLead early.
    const long lead = std::max(kLead, d + 256);
    for (; p + 288 <= end; p += 288) {
        if (TLB != TLB_NONE) {
            const uintptr_t next = (uintptr_t)p + lead + 288;
            if (__builtin_expect((next & 4095) < 288, 0)) {
                const uint8_t* page = reinterpret_cast<const uint8_t*>(next & ~(uintptr_t)4095);
                if (page < end) {
                    if (TLB == TLB_DST) {
                        __asm__ volatile("dst %0,%1,0" : : "b"(page), "r"((2 << 24) | (1 << 16) | 32));
                    } else {
                        uint32_t t;
                        __asm__ volatile("lbz %0,0(%1)" : "=r"(t) : "b"(page));
                    }
                }
            }
        }
#define LINE(i)                                                  \
    if (PF == PF_LINES) dcbt(p + 32 * (i), d);                   \
    a = vec_xor(a, lvx(p, 32 * (i)));                            \
    b = vec_xor(b, lvx(p, 32 * (i) + 16));
        if (PF == PF_G5) { dcbt(p, d); dcbt(p + 255, d); }
        LINE(0) LINE(1) w.run<W>(); LINE(2) LINE(3) w.run<W>();
        if (PF == PF_G5) { dcbt(p + 144, d); dcbt(p + 144 + 255, d); }
        LINE(4) LINE(5) w.run<W>(); LINE(6) LINE(7) LINE(8) w.run<W>();
#undef LINE
    }
    if (TLB == TLB_DST) __asm__ volatile("dss 0");
    return fold(vec_xor(a, b)) ^ (uint32_t)fold((vu32)w.f);
}

// dst / dstt streams, restarted every R bytes to cover the next 2R bytes.
template <int R, int TRANSIENT, int LRU, int W>
static uint32_t pass_dst(const uint8_t* p, size_t n, long) {
    const uint8_t* const end = p + n;
    vu32 a = vec_splats(0u), b = a;
    Work w;
    const int ctl = (2 << 24) | ((2 * R / 32) << 16) | 32;
    for (; p + R <= end; p += R) {
        if (TRANSIENT) __asm__ volatile("dstt %0,%1,0" : : "b"(p), "r"(ctl));
        else __asm__ volatile("dst %0,%1,0" : : "b"(p), "r"(ctl));
        for (long o = 0; o < R; o += 64) {
            if (LRU) {
                a = vec_xor(a, lvxl(p, o)); b = vec_xor(b, lvxl(p, o + 16));
                a = vec_xor(a, lvxl(p, o + 32)); b = vec_xor(b, lvxl(p, o + 48));
            } else {
                a = vec_xor(a, lvx(p, o)); b = vec_xor(b, lvx(p, o + 16));
                a = vec_xor(a, lvx(p, o + 32)); b = vec_xor(b, lvx(p, o + 48));
            }
            w.run<W>();  // per 64 bytes here, 72 above
        }
    }
    __asm__ volatile("dss 0");
    return fold(vec_xor(a, b)) ^ (uint32_t)fold((vu32)w.f);
}

struct Cfg {
    const char* name;
    long d;
    uint32_t (*f[2])(const uint8_t*, size_t, long);
    double t[2][9];
};

static void stream(const uint8_t* buf, size_t bytes, int rounds) {
#define D(pf, tlb) { pass_dcbt<pf, tlb, 0>, pass_dcbt<pf, tlb, 1> }
#define S(r, tr, lru) { pass_dst<r, tr, lru, 0>, pass_dst<r, tr, lru, 1> }
    std::vector<Cfg> c;
    c.push_back({"no prefetch", 0, D(PF_NONE, TLB_NONE), {}});
    c.push_back({"g5 pattern (today)", 768, D(PF_G5, TLB_NONE), {}});
    for (long d : {96, 128, 160, 256, 384, 512, 768}) c.push_back({"every line", d, D(PF_LINES, TLB_NONE), {}});
    for (long d : {96, 128, 160, 256, 384, 512, 768}) c.push_back({"every line + dst page", d, D(PF_LINES, TLB_DST), {}});
    for (long d : {96, 128, 160, 256, 384, 512, 768}) c.push_back({"every line + load page", d, D(PF_LINES, TLB_LOAD), {}});
    c.push_back({"dst  refresh 256 lvx", 0, S(256, 0, 0), {}});
    c.push_back({"dst  refresh 512 lvx", 0, S(512, 0, 0), {}});
    c.push_back({"dst  refresh 256 lvxl", 0, S(256, 0, 1), {}});
    c.push_back({"dst  refresh 512 lvxl", 0, S(512, 0, 1), {}});
    c.push_back({"dstt refresh 256 lvx", 0, S(256, 1, 0), {}});
    c.push_back({"dstt refresh 512 lvx", 0, S(512, 1, 0), {}});
    c.push_back({"dstt refresh 256 lvxl", 0, S(256, 1, 1), {}});
    c.push_back({"dstt refresh 512 lvxl", 0, S(512, 1, 1), {}});
#undef D
#undef S
    const size_t n = bytes / (288 * 512) * (288 * 512);  // a multiple of both step sizes
    // The data must read back the same whatever the method.
    uint32_t want = 0;
    for (size_t i = 0; i < n; i += 4) want ^= *reinterpret_cast<const uint32_t*>(buf + i);
    const Work none;
    want ^= fold((vu32)none.f);
    int bad = 0;
    // Alternate the order so drift (heat, other programs) hits every method alike.
    for (int r = 0; r < rounds; ++r)
        for (size_t i = 0; i < c.size(); ++i) {
            Cfg& x = c[r & 1 ? c.size() - 1 - i : i];
            for (int w = 0; w < 2; ++w) {
                const double t0 = now();
                const uint32_t s = x.f[w](buf, n, x.d);
                x.t[w][r] = now() - t0;
                if (w == 0 && s != want) ++bad;
                sink = s;
            }
        }
    printf("A2 stream   %-24s %5s  %19s  %19s\n", "method", "ahead", "read only GB/s", "with work GB/s");
    printf("A2 stream   %-24s %5s  %6s %12s  %6s %12s\n", "", "", "median", "(low-high)", "median", "(low-high)");
    for (Cfg& x : c) {
        double g[2][3];
        for (int w = 0; w < 2; ++w) {
            std::sort(x.t[w], x.t[w] + rounds);
            g[w][0] = n / x.t[w][rounds / 2] * 1e-9;
            g[w][1] = n / x.t[w][rounds - 1] * 1e-9;
            g[w][2] = n / x.t[w][0] * 1e-9;
        }
        printf("A2 stream   %-24s %5ld  %6.3f (%.3f-%.3f)  %6.3f (%.3f-%.3f)\n", x.name, x.d, g[0][0], g[0][1],
               g[0][2], g[1][0], g[1][1], g[1][2]);
    }
    printf("A2 data check: %s\n", bad ? "FAILED" : "ok");
}

// ---- A3 -------------------------------------------------------------------
static void other_half(uint8_t* buf) {
    const uint32_t kLines = 2048;  // 128 KB: a quarter of the L2
    std::vector<uint32_t> o;
    for (uint32_t i = 0; i < kLines; ++i) o.push_back(i * 64);
    shuffle(o);
    for (int half = 0; half < 2; ++half)
        for (uint32_t i = 0; i < kLines; ++i)
            *reinterpret_cast<uint8_t**>(buf + o[i] + 32 * half) = buf + o[(i + 1) % kLines] + 32 * half;
    double sum[3] = {0, 0, 0};
    const int reps = 200;
    for (int r = 0; r < reps; ++r)
        for (int mode = 0; mode < 3; ++mode) {
            for (uint32_t i = 0; i < kLines * 64; i += 32) __asm__ volatile("dcbf 0,%0" : : "r"(buf + i));
            __asm__ volatile("sync");
            // 0: nothing read first. 1: the other half read first. 2: this half read first.
            uint8_t* p = buf + o[0] + (mode == 2 ? 32 : 0);
            if (mode) {
                for (uint32_t i = 0; i < kLines; ++i) p = *reinterpret_cast<uint8_t**>(p);
                const double w0 = now();
                while (now() - w0 < 50e-6) {}
            }
            sink = (uint32_t)(uintptr_t)p;
            p = buf + o[0] + 32;
            const double t0 = now();
            for (uint32_t i = 0; i < kLines; ++i) p = *reinterpret_cast<uint8_t**>(p);
            sum[mode] += now() - t0;
            sink = (uint32_t)(uintptr_t)p;
        }
    double ns[3];
    for (int m = 0; m < 3; ++m) ns[m] = sum[m] / reps / kLines * 1e9;
    printf("A3 half     %-34s %7.1f ns\n", "never read (RAM)", ns[0]);
    printf("A3 half     %-34s %7.1f ns\n", "other half read before", ns[1]);
    printf("A3 half     %-34s %7.1f ns\n", "itself read before (cache)", ns[2]);
    const double f = (ns[0] - ns[1]) / std::max(1e-9, ns[0] - ns[2]);
    printf("A3 verdict: L2 other-half prefetch looks %s\n", f > 0.6 ? "ON" : f < 0.25 ? "OFF" : "UNCLEAR");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 1 && !std::strcmp(argv[1], "clock")) {
        printf("MHz %.0f\n", measure_mhz());
        return 0;
    }
    const size_t mb = argc > 1 ? std::max(8, std::atoi(argv[1])) : 64;
    const int rounds = argc > 2 ? std::min(9, std::max(1, std::atoi(argv[2]))) : 3;
    const size_t bytes = mb << 20;
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(bytes + 4096));
    if (!raw) {
        printf("cannot get %lu MB of memory\n", (unsigned long)mb);
        return 1;
    }
    uint8_t* buf = reinterpret_cast<uint8_t*>(((uintptr_t)raw + 4095) & ~(uintptr_t)4095);
    printf("bench_mem: %lu MB buffer, %d rounds\n", (unsigned long)mb, rounds);
    printf("MHz %.0f\n", measure_mhz());
    for (size_t i = 0; i < bytes; i += 4) *reinterpret_cast<uint32_t*>(buf + i) = rnd();
    stream(buf, bytes, rounds);
    latency(buf, bytes);
    other_half(buf);
    printf("MHz %.0f (again, after the load)\n", measure_mhz());
    std::free(raw);
    return 0;
}
