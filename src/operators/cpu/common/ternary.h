#pragma once
// TERNARY: Forge's in-memory layout for matrices whose weights are only -s, 0
// or +s with one fp16 scale s per 128 columns (Ternary Bonsai 2). Made from
// Q2_0 at load time on big-endian AltiVec machines; never found in a file.
//
// Three weights form one 5-bit code (a + 3b + 9c, digits 0..2 = -1..1), so a
// 32-entry vperm looks up x0*w0 + x1*w1 + x2*w2 for 16 rows at once
// (arch/ppc64/ternary_kernels.h). 1.8125 bits per weight against Q2_0's 2.25:
// decode speed on the G5 is set by the bytes read per token.
//
//   strip = 16 rows, group = 128 columns, tile = 4 groups, panel = 32 strips
//   data[panel][tile][strip][group] = 464 bytes:
//     27 x 16 code bytes, then 16 two-byte scales (host order)
//
// A group has 43 codes (the last one holds two weights and a zero digit).
// Eight codes take five bytes per row: c0..c4 sit in the low five bits of
// bytes 0..4 (vperm ignores the rest), c5..c7 in the spare high bits:
//   byte0 = c0 | c5[2:0]<<5              byte1 = c1 | c5[4:3]<<5 | c7[3]<<7
//   byte2 = c2 | c6[2:0]<<5              byte3 = c3 | c6[4:3]<<5 | c7[4]<<7
//   byte4 = c4 | c7[2:0]<<5
// Codes 40..42 take the last two bytes the same way: 40 | 42[2:0], 41 | 42[4:3].
// Row r < 8 is byte lane 2r, row r >= 8 is byte lane 2(r - 8) + 1; the scales
// are in plain row order.
// A scale has no sign, 6 exponent bits (bias 32) and fp16's 10 mantissa bits,
// so every positive fp16, subnormal ones included, is exact and widens to
// fp32 with one shift and one add. A zero scale becomes 43 zero codes.

#include <cstddef>
#include <cstdint>

namespace forge {
namespace ternary {

constexpr int kStripRows = 16, kGroupCols = 128, kTileGroups = 4, kPanelStrips = 32;
constexpr int kTileCols = kGroupCols * kTileGroups;     // 512
constexpr int kPanelRows = kStripRows * kPanelStrips;   // 512
constexpr int kCodes = 43, kCodeBytes = 27 * 16;
constexpr uint32_t kScaleBias = (127u - 32u) << 23;     // fp32 bits = (scale << 13) + this
constexpr size_t kGroupBytes = kCodeBytes + 32;         // 464
constexpr size_t kTileBytes = kGroupBytes * kTileGroups;  // one strip of one tile

inline int row_lane(int r) { return r < 8 ? 2 * r : 2 * (r - 8) + 1; }

inline bool shape_ok(int64_t N, int64_t K) {
    return N > 0 && K > 0 && N % kPanelRows == 0 && K % kTileCols == 0;
}

// Byte offset of one strip of one tile in a matrix K columns wide.
inline size_t offset(int64_t strip, int64_t tile, int64_t K) {
    const int64_t tiles = K / kTileCols;
    return static_cast<size_t>((strip / kPanelStrips) * tiles * kPanelStrips +
                               tile * kPanelStrips + strip % kPanelStrips) * kTileBytes;
}

// Pack `strips` strips of Q2_0 rows (q2: host-order scales, first row of
// strip0) into dst, the start of the whole matrix. False if a row is not
// ternary (code 3), its scales are not equal in pairs, or a scale is negative
// or not finite; dst is then partly written.
bool pack_q2_0(const uint8_t* q2, int64_t K, int64_t strip0, int64_t strips, uint8_t* dst);

}  // namespace ternary
}  // namespace forge
