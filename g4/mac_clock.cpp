// std::chrono clocks for Mac OS X 10.4 and 10.5. A cross-built libstdc++ finds
// neither clock_gettime nor gettimeofday at configure time and falls back to
// time(), so every timer in Forge counted whole seconds. Linked ahead of
// libstdc++.a, these replace its versions.
#include <chrono>
#include <sys/time.h>
#include <mach/mach_time.h>
namespace std { namespace chrono { inline namespace _V2 {
system_clock::time_point system_clock::now() noexcept {
    timeval t;
    gettimeofday(&t, nullptr);
    return time_point(duration(chrono::seconds(t.tv_sec) + chrono::microseconds(t.tv_usec)));
}
steady_clock::time_point steady_clock::now() noexcept {
    static mach_timebase_info_data_t b;
    if (!b.denom) mach_timebase_info(&b);
    const uint64_t t = mach_absolute_time();
    // Split so that ticks * numer cannot overflow.
    return time_point(duration(t / b.denom * b.numer + t % b.denom * b.numer / b.denom));
}
}}}
