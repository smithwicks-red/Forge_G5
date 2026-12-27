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

## G4 speed work

All of it is **predicted to help, not yet timed**. None of it changes results:
output is bit-identical with every switch setting. 64-bit (G5) builds keep their
old defaults.

| Switch | Default on a G4 | What it does |
| --- | --- | --- |
| `FORGE_PPC_LINE` | 32 | Prefetch every 32-byte cache line once. 128 = the G5 pattern, which skips more than half of a G4's lines. |
| `FORGE_PPC_PF` | 256 | Prefetch distance in bytes (768 on the G5; a G4 can only have five misses waiting). |
| `FORGE_PPC_TLB` | 1 | The chip drops a prefetch to a page whose address it has not looked up. Look the next page up first: 1 = one-line `dst`, 2 = a load, 0 = off. |
| `FORGE_PPC_DST` | 0 | 1 or 2: `dst` / `dstt` hardware streams instead of `dcbt`. |
| `FORGE_PPC_KQU` | 1 | Prompt reading for Q4_K, Q5_K and Q6_K: unpack each weight tile once, then run all prompt rows against it. For `FORGE_PPC_KQU_MIN` (8) or more rows. |
| `FORGE_PPC_KQU2` | 1 | Two weight rows per pass in that kernel. |
| `FORGE_PPC_Q32T` | 1 | The same tile unpacking for Q8_0, Q4_0 and Q5_0 prompts (many "Q4_K_M" files hold Q5_0 when the model's width is not a multiple of 256). |
| `FORGE_PPC_UNT`, `FORGE_PPC_UCB` | 16, 2 | Size of that tile: weight rows x blocks. |
| `FORGE_PPC_UNC`, `FORGE_PPC_UMT` | 64, 96 | Weight rows x prompt rows per L2 block in the three-level loop (`tiled.h`). `UNC=0` turns it off. |
| `FORGE_PPC_PANPF` | 1 | Fetch the next activation panel while working on this one. |
| `FORGE_PPC_SCRATCH` | 1 | Do not clear scratch buffers (0 = clear, 2 = fill with garbage, for tests). |
| `FORGE_PPC_L2KB` | 384 | L2 space a prompt tile may fill (576 on the G5). |
| `FORGE_DEFAULT_CTX` | 2048 | Context when `-c` is not given, on 32-bit builds. 0 = the model's own length. |
| `FORGE_KV_RESERVE_MB` | 64 | Memory held back when sizing the context (256 elsewhere). The old value left a 2 GB Mac with 256 tokens. |

`g4/tests/cycle_model.py` estimates cycles for a compiled loop. For 1024
multiply-adds of prompt reading, with all data in the L1: Q4_K 175 -> 116,
Q5_K 208 -> 116, Q6_K 249 -> 128. It is a model, not a measurement.

## Measured on a PowerBook G4 (7447A, 1.67 GHz, Leopard), test build 4

167-token prompt, 32 generated tokens, one or two runs each. Tokens per second:

| Model | Prompt, build 1 | Prompt, build 4 | Reply, build 1 | Reply, build 4 |
| --- | --- | --- | --- | --- |
| Qwen2.5 0.5B Q4_K_M | 5.8 | 14 | 1.5 | 2.5 |
| Qwen2.5 0.5B Q8_0 | 6.2 | 14 | 1.1 | 2.0 |
| Llama 3.2 1B Q4_K_M | 2.3 | 5.2 | 0.7 | 1.3 |

Weights stream at 1.10 GB/s of the bus's 1.33 GB/s peak (0.60 with the G5
settings). The cycle model above was too optimistic: the inner kernel takes about
150 cycles from the L1 where the model says 116.

## Test in the emulator

    # after a powerpc-linux-gnu build of forge-cli in BUILD
    BITS=32 g5/tests/run.sh BUILD

All 16 kernel tests pass. `g4/tests/test_g4.cpp` checks the G4 paths, with every
matrix ending at an unreadable page. `g4/tests/run-switches.sh` repeats a test
under every switch setting.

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

`run-tests.sh` runs everything and writes one log to the Desktop. It also tries the
switch settings on the machine and saves the best in `tuned.env`, which the
`forge-cli` launcher then uses.

- `g4/tests/bench_mem.cpp`: clock (A0), memory latency (A1), weight streaming
  with different prefetch methods and distances (A2), and whether the L2 fetches
  the other half of its 64-byte lines (A3). A2 compares prefetch methods.
- `g5/tests/bench_ops.cpp`: whole weight operations. Takes the clock in MHz and
  the thread count: `bench_ops 0.4 48 1667 1`.
