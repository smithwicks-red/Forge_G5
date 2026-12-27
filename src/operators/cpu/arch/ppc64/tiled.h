#pragma once
// Three-level tiling for prefill on the G4 (FORGE_PPC_UNC > 0).
//
// Measured on a 7447A, the prompt kernels run at 6-7 MAC/cycle from the L1 and
// at 1.2-3 on real matrices: the activation panels, not the weights, came from
// RAM again for every weight tile. Here a block of FORGE_PPC_UNC weight rows x
// FORGE_PPC_UMT prompt rows walks K in chunks. For one chunk the unpacked
// weights, the panels and the accumulators all fit the L2 together, and
// FORGE_PPC_UNT weight rows at a time are kept in the L1. Panels are stored in
// the order they are read, so the next one is simply the next address and needs
// no new TLB entry (dcbt is dropped on a TLB miss).
//
// Ops: PB  bytes of one panel unit (four prompt rows), UB bytes of one unpacked
//      weight unit, CU units per chunk;
//      pack(p, u, dst), touch(n, u, cu), unpack(n, u, cu, dst),
//      run2(tile, ws, panel, cu, acc, pf, pfs), run1(tile, panel, cu, acc),
//      store(p, n, acc).
#include "ppc_simd.h"
#include "scratch.h"
#include "../../common/thread_pool.h"
namespace forge {
namespace cpu {
template <typename Ops>
static void ppc_tiled3(const Ops& op, int M, int N, int nu) {
    typedef __vector float vf;
    const int np = (M + 3) / 4, CU = op.CU, NC = g_ppc_unc;
    const int NT = g_ppc_unt < 2 ? 2 : g_ppc_unt & ~1, PT = g_ppc_umt < 4 ? 1 : g_ppc_umt / 4;
    raw_scratch<uint8_t> pan((size_t)np * nu * Ops::PB);
    cpu::parallel_for_chunks((np + PT - 1) / PT, 1, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const int pt = b * PT, pw = pt + PT < np ? PT : np - pt;
            uint8_t* o = pan.data() + (size_t)pt * nu * Ops::PB;
            // Panel by panel: one prompt row set is read front to back.
            for (int p = 0; p < pw; ++p)
                for (int u0 = 0; u0 < nu; u0 += CU) {
                    const int cu = u0 + CU < nu ? CU : nu - u0;
                    uint8_t* d = o + ((size_t)u0 * pw + (size_t)p * cu) * Ops::PB;
                    for (int u = 0; u < cu; ++u) op.pack(pt + p, u0 + u, d + (size_t)u * Ops::PB);
                }
        }
    });
    cpu::parallel_for_chunks(N, NC, [&](int n0, int n1) {
        const size_t ws = (size_t)CU * Ops::UB;
        raw_scratch<uint8_t> tile((size_t)NC * ws);
        raw_scratch<vf> acc((size_t)4 * PT * NC);
        for (int nc = n0; nc < n1; nc += NC) {
            const int nn = nc + NC < n1 ? NC : n1 - nc;
            for (int pt = 0; pt < np; pt += PT) {
                const int pw = pt + PT < np ? PT : np - pt;
                const uint8_t* const o = pan.data() + (size_t)pt * nu * Ops::PB;
                for (int k = 0; k < 4 * pw * nn; ++k) vec_st(vec_splats(0.0f), 0, (float*)(acc.data() + k));
                for (int u0 = 0; u0 < nu; u0 += CU) {
                    const int cu = u0 + CU < nu ? CU : nu - u0;
                    for (int n = 0; n < nn; ++n) {
                        if (n + 2 < nn) op.touch(nc + n + 2, u0, cu, n);
                        op.unpack(nc + n, u0, cu, tile.data() + (size_t)n * ws);
                    }
                    const uint8_t* const pc = o + (size_t)u0 * pw * Ops::PB;
                    const size_t pb = (size_t)cu * Ops::PB;
                    for (int nt = 0; nt < nn; nt += NT) {
                        const int nw = nt + NT < nn ? NT : nn - nt;
                        for (int p = 0; p < pw; ++p) {
                            const uint8_t* a = pc + (size_t)p * pb;
                            // Accumulators by weight tile, then panel: read in order too.
                            vf* A = acc.data() + (size_t)4 * ((size_t)nt * pw + (size_t)p * nw);
                            // The next panel, a slice per call (16 lines per step of the kernel).
                            const uint8_t* nx = p + 1 < pw ? a + pb : pc;
                            const uint8_t* const nxe = g_ppc_panpf ? nx + pb : nx;
                            const uint8_t* t = tile.data() + (size_t)nt * ws;
                            int n = 0;
                            for (; n + 2 <= nw; n += 2, A += 8, t += 2 * ws) {
                                const bool on = nx < nxe;
                                op.run2(t, ws, a, cu, A, on ? nx : a, on ? 32 : 0);
                                nx += (size_t)cu * Ops::PF;
                            }
                            if (n < nw) op.run1(t, a, cu, A);
                        }
                    }
                }
                for (int nt = 0; nt < nn; nt += NT) {
                    const int nw = nt + NT < nn ? NT : nn - nt;
                    for (int p = 0; p < pw; ++p)
                        for (int n = 0; n < nw; ++n)
                            op.store(pt + p, nc + nt + n,
                                     acc.data() + (size_t)4 * ((size_t)nt * pw + (size_t)p * nw + n));
                }
            }
        }
    });
}
// Fetch `bytes` at p, translating the address if need be: a data stream does
// the table walk that dcbt skips. One of the four streams per tag.
static FORGE_PPC_INLINE void ppc_touch_row(const uint8_t* p, size_t bytes, int tag) {
#if FORGE_PPC_G4
    size_t v = (bytes + ((uintptr_t)p & 15) + 15) / 16;
    if (v > 32) v = 32;
    const int c = (int)((v & 31) << 24) | (1 << 16);
    switch (tag & 3) {
        case 0: vec_dst(p, c, 0); break;
        case 1: vec_dst(p, c, 1); break;
        case 2: vec_dst(p, c, 2); break;
        default: vec_dst(p, c, 3); break;
    }
#else
    for (size_t b = 0; b < bytes; b += 128) __builtin_prefetch(p + b);
#endif
}
}  // namespace cpu
}  // namespace forge
