#include "ternary.h"

#include <cstring>

#include "dequant.h"
#include "forge/byteorder.h"

namespace forge {
namespace ternary {

namespace {

// Six weights (12 bits of Q2_0) -> two codes, or 0xFFFF if a weight is 2.
struct PairTable {
    uint16_t t[4096];
    PairTable() {
        for (int i = 0; i < 4096; ++i) {
            int c[2] = {0, 0};
            bool ok = true;
            for (int j = 0; j < 6; ++j) {
                static const int kPow[3] = {1, 3, 9};
                const int d = (i >> (2 * j)) & 3;
                ok = ok && d != 3;
                c[j / 3] += d * kPow[j % 3];
            }
            t[i] = ok ? static_cast<uint16_t>(c[0] | c[1] << 8) : uint16_t{0xFFFF};
        }
    }
};

// Non-negative finite fp16 -> the layout's scale; 0 for 0 (2^-24 gives 0x2000).
inline uint16_t scale_from_fp16(uint16_t h) {
    if (h >= 0x0400) return static_cast<uint16_t>(h + ((32 - 15) << 10));
    if (h == 0) return 0;
    int k = 9;  // highest set bit: h * 2^-24 = 2^(k - 24) * 1.xxx
    while (!(h >> k)) --k;
    return static_cast<uint16_t>((k - 24 + 32) << 10 | ((h << (10 - k)) & 0x3FF));
}

inline uint64_t load_le64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return kHostBigEndian ? __builtin_bswap64(v) : v;
}

// One row's 128 weights as 43 codes.
inline bool row_codes(const uint16_t* pairs, const uint8_t* b0, const uint8_t* b1, uint8_t* c) {
    const uint64_t q[5] = {load_le64(b0), load_le64(b0 + 8), load_le64(b1), load_le64(b1 + 8),
                           1};  // bits 256, 257: digit 1 (a zero weight) after the last weight
    unsigned bad = 0;
    for (int i = 0, bit = 0; i < 22; ++i, bit += 12) {
        const int k = bit >> 6, s = bit & 63;
        uint64_t v = q[k] >> s;
        if (s > 52) v |= q[k + 1] << (64 - s);
        const unsigned p = pairs[v & 4095];
        bad |= p;
        c[2 * i] = static_cast<uint8_t>(p);
        c[2 * i + 1] = static_cast<uint8_t>(p >> 8);
    }
    return !(bad & 0x80);
}

inline uint8_t get_code(const uint8_t* v, int lane, int i) {
    // v: the 27 code vectors of a group.
    const int b = i / 8, k = i % 8;
    const uint8_t* p = v + b * 80 + lane;
    if (b == 5) {
        if (k < 2) return p[k * 16] & 31;
        return static_cast<uint8_t>(p[0] >> 5 | (p[16] >> 5 & 3) << 3);
    }
    if (k < 5) return p[k * 16] & 31;
    if (k == 5) return static_cast<uint8_t>(p[0] >> 5 | (p[16] >> 5 & 3) << 3);
    if (k == 6) return static_cast<uint8_t>(p[32] >> 5 | (p[48] >> 5 & 3) << 3);
    return static_cast<uint8_t>(p[64] >> 5 | (p[16] >> 7) << 3 | (p[48] >> 7) << 4);
}

}  // namespace

bool pack_q2_0(const uint8_t* q2, int64_t K, int64_t strip0, int64_t strips, uint8_t* dst) {
    static const PairTable table;
    constexpr size_t kBlock = 18;  // Q2_0: fp16 scale, 64 weights
    const size_t row_bytes = static_cast<size_t>(K / 64) * kBlock;
    for (int64_t s = 0; s < strips; ++s, q2 += kStripRows * row_bytes) {
        for (int64_t g = 0; g < K / kGroupCols; ++g) {
            uint8_t* out = dst + offset(strip0 + s, g / kTileGroups, K) +
                           static_cast<size_t>(g % kTileGroups) * kGroupBytes;
            for (int r = 0; r < kStripRows; ++r) {
                const uint8_t* b0 = q2 + static_cast<size_t>(r) * row_bytes + g * 2 * kBlock;
                const uint8_t* b1 = b0 + kBlock;
                uint16_t d0, d1;
                std::memcpy(&d0, b0, 2);
                std::memcpy(&d1, b1, 2);
                if (d0 != d1 || d0 >= 0x7C00) return false;
                uint8_t c[44];
                if (!row_codes(table.t, b0 + 2, b1 + 2, c)) return false;
                d0 = scale_from_fp16(d0);
                if (d0 == 0) {  // there is no zero scale: 43 x (0, 0, 0)
                    std::memset(c, 13, sizeof(c));
                }
                std::memcpy(out + kCodeBytes + 2 * r, &d0, 2);
                uint8_t* o = out + row_lane(r);
                for (int b = 0; b < 5; ++b, o += 80) {
                    const uint8_t* x = c + 8 * b;
                    o[0] = static_cast<uint8_t>(x[0] | x[5] << 5);
                    o[16] = static_cast<uint8_t>(x[1] | (x[5] >> 3) << 5 | (x[7] >> 3) << 7);
                    o[32] = static_cast<uint8_t>(x[2] | x[6] << 5);
                    o[48] = static_cast<uint8_t>(x[3] | (x[6] >> 3) << 5 | (x[7] >> 4) << 7);
                    o[64] = static_cast<uint8_t>(x[4] | x[7] << 5);
                }
                o[0] = static_cast<uint8_t>(c[40] | c[42] << 5);
                o[16] = static_cast<uint8_t>(c[41] | (c[42] >> 3) << 5);
            }
        }
    }
    return true;
}

}  // namespace ternary

namespace ops {

// One row of a TERNARY matrix (embedding lookup and the reference path).
void dequantize_ternary_row(const uint8_t* q_data, float* out, int K, int row) {
    using namespace ternary;
    const int lane = row_lane(row % kStripRows);
    for (int g = 0; g < K / kGroupCols; ++g) {
        const uint8_t* p = q_data + offset(row / kStripRows, g / kTileGroups, K) +
                           static_cast<size_t>(g % kTileGroups) * kGroupBytes;
        uint16_t h;
        std::memcpy(&h, p + kCodeBytes + 2 * (row % kStripRows), 2);
        const uint32_t bits = (static_cast<uint32_t>(h) << 13) + kScaleBias;
        float s;
        std::memcpy(&s, &bits, 4);
        const float v[3] = {-s, 0.0f, s};
        for (int j = 0; j < kGroupCols; ++j) {
            static const int kPow[3] = {1, 3, 9};
            *out++ = v[get_code(p, lane, j / 3) / kPow[j % 3] % 3];
        }
    }
}

}  // namespace ops
}  // namespace forge
