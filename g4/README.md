# Forge on the PowerBook G4

**AI disclosure:** the code, tests and this README were written with an AI
assistant (Claude, by Anthropic). **Nothing here has been timed on a real G4
yet.** Correctness was checked in an emulator (QEMU, `-cpu 7447a`), whose speed
means nothing.

Target: PowerPC 7447A, 1.67 GHz, 2 GB RAM, Mac OS X 10.5.8 or 10.4.11. This
branch, `g4`, starts from `g5-all` at `c25ee24`. `g5/README.md` describes the
kernels and switches it inherits.

## Changes from g5-all

- **Compiler crash:** GCC 14.2 for 32-bit PowerPC crashed on
  `src/operators/cpu/arch/ppc64/lowbit.h`. `lb_ptr()` works around it. New
  kernels that pass an array member to `vec_ld`/`vec_st` need it too.
- **`FORGE_PPC_Q32R` defaults to 0 on 32-bit builds.** It keeps a second copy of
  Q8_0 weights, too much for 2 GB. `FORGE_PPC_Q32R=1` turns it back on.
- **Port patch 0028** (forge-llm port, by Sergey Fedorov): if repacking is on, stop before a 32-bit process
  runs out of address space (`FORGE_PPC_Q32R_RESERVE`). The port's other 27
  patches were already in `g5-all`.
- **`-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF`** is now honoured.
- **`g4/leopard_compat.h`:** stand-ins for `posix_memalign` and `strnlen`, which
  Leopard and Tiger lack.

## Test in the emulator

    # after a powerpc-linux-gnu build of forge-cli in BUILD
    BITS=32 g5/tests/run.sh BUILD

All 16 kernel tests pass.

## Build for the Mac (on Linux)

`g4/build-cross.sh` builds `forge-cli`, `bench_mem` and `bench_ops`. Toolchain:

- cctools-port, branch `877.8-ld64-253.9-ppc` (assembler and linker)
- iains/gcc-14-branch, tag `gcc-14.2-darwin-r2`: C and C++, no multilib, no shared
  libraries, LTO off. `powerpc-apple-darwin9` with MacOSX10.5.sdk for Leopard,
  `powerpc-apple-darwin8` with MacOSX10.4u.sdk for Tiger.
- GCC build fixes: a rule copying `emutls.o` to `emutls_s.o` in the libgcc
  Makefile, no `libgcc_ehs` in the `all` target of `t-slibgcc-darwin`, and
  `libgcc.a` copied to `libgcc_eh.a`.

## Measure on the Mac

`run-tests.sh` runs everything and writes one log to the Desktop.

- `g4/tests/bench_mem.cpp`: clock (A0), memory latency (A1), weight streaming
  with different prefetch methods and distances (A2), and whether the L2 fetches
  the other half of its 64-byte lines (A3). **A2 decides how prefetch is rewritten.**
- `g5/tests/bench_ops.cpp`: whole weight operations. Takes the clock in MHz and
  the thread count: `bench_ops 0.4 48 1667 1`.
