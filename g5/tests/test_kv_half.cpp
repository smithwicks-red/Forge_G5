// KV-cache fp16 conversion, every finite half value: the batch path of this
// build and the scalar helpers against ldexp. The scalar helpers used to
// corrupt subnormals (|x| < 6.1e-5), e.g. -3e-6 came back as about -1200.
//   link against the libforge*.a archives of a build tree with
//   -Wl,--allow-multiple-definition (kv_cache.cpp is compiled in here)
#include "../../src/inference/kv_cache.cpp"

#include <cmath>
#include <cstdio>

using namespace forge;

int main() {
    int widen_batch = 0, widen_scalar = 0, narrow_scalar = 0;
    for (int h = 0; h < 65536; h += 8) {
        uint16_t s[8];
        float ref[8], got[8];
        for (int i = 0; i < 8; ++i) {
            s[i] = static_cast<uint16_t>(h + i);
            const int e = (s[i] >> 10) & 31, m = s[i] & 1023;
            ref[i] = e ? std::ldexp(1024.f + m, e - 25) : std::ldexp(static_cast<float>(m), -24);
            if (s[i] >> 15) ref[i] = -ref[i];
        }
        if (((h >> 10) & 31) == 31) continue;  // Inf/NaN never reach the KV cache
        dequantize_f16_cpu(reinterpret_cast<const uint8_t*>(s), got, 8);
        for (int i = 0; i < 8; ++i) {
            widen_batch += got[i] != ref[i];
            widen_scalar += fp16_to_fp32(s[i]) != ref[i];
            narrow_scalar += fp32_to_fp16(ref[i]) != s[i];
        }
    }
    printf("wrong: batch widen %d, scalar widen %d, scalar narrow %d\n", widen_batch, widen_scalar, narrow_scalar);
    const bool ok = !widen_batch && !widen_scalar && !narrow_scalar;
    printf(ok ? "ALL OK\n" : "FAILED\n");
    return !ok;
}
