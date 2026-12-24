// Thread pool stress: every chunk runs exactly once per region, with the
// join spin on, off (FORGE_POOL_JOIN_SPIN) and with parked workers
// (FORGE_POOL_SPIN=0). Hangs or wrong counts mean a lost wakeup.
#include "cpu/common/thread_pool.h"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace forge::cpu;
int main() {
    ThreadPool pool(2);
    std::vector<int> hits(64);
    long bad = 0;
    const int R = 30000;
    for (int r = 0; r < R; ++r) {
        const int n = 1 + r % 64;
        pool.parallel_for(n, 1, [&](int a, int b) {
            for (int i = a; i < b; ++i) hits[i]++;
        });
        for (int i = 0; i < n; ++i) bad += hits[i] != 1, hits[i] = 0;
        if (r % 5000 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    printf("%d regions, %ld wrong: %s\n", R, bad, bad ? "FAIL" : "ALL OK");
    return bad != 0;
}
