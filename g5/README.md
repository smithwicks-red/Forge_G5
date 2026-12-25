# Forge on the Power Mac G5

Performance work on Forge for the Power Mac G5 (PowerPC 970, AltiVec,
Mac OS X 10.5, MacPorts GCC 16). Branch `g5` starts at upstream f90e765 (the
commit the MacPorts `forge-llm` port builds) with the port's 20 patches
applied as commits, so this work can go back to the port as patches 0021+.

**AI disclosure:** the code, tests and this README were written with an AI
assistant (Claude, by Anthropic). On `g5-ship`, every kernel was tested under QEMU against
a reference first (bit-exact where the summation order is unchanged, within
float rounding where it is not; see Run-time switches), then built and
measured on a real dual 2.3 GHz PowerPC 970MP with 12 GB RAM. Greedy output
(`g5/check.sh`) is identical to the `g5` baseline on both test models.

## Results

Dual 970MP 2.3 GHz, Leopard 10.5.8, `g5/build.sh` (GCC 16.2, -O3, no LTO).
Tokens per second; higher is better.

| Model | Measure | `g5` baseline | This branch |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct Q8_0 | Decode, 128 tokens (bench.sh) | 3.4 | 6.2 |
| Qwen2.5-0.5B-Instruct Q8_0 | Prefill, 32 / 128 / 512 tokens (bench.sh) | 4.5 / 4.7 / 4.5 | 20.4 / 26.4 / 23.9 |
| Qwen2.5-0.5B-Instruct Q8_0 | Prefill, 322-token prompt | ~4.5 | 24.5 |
| Qwen3.5-4B Q4_K_M | Decode | 0.7 | ~1.05 (about 950 ms/token) |
| Qwen3.5-4B Q4_K_M | Prefill, 322-token prompt | 0.9 | 3.1 |

0.5B decode is close to the G5's memory-bus limit (about 6.5-6.8 tok/s for
this model). Load time: 0.5B about 7.9 s, 4B about 25 s with a warm page cache.

The table is for branch `g5-ship`. Branch `g5-max` adds the changes marked
"(g5-max)" below. They are proven under QEMU only; **their speed on the G5 has
not been measured yet**.

## What changed

- **32-element block formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0):** AltiVec
  GEMV with in-register epilogues (no vector-to-scalar round trips), `dcbt`
  prefetch, 4-row prefill microkernels, L1-blocked prefill loop order,
  block-interleaved quants, and prefill weights repacked on first use into an
  aligned layout with fp32 scales (two weight rows per pass). Activation
  quantization in AltiVec.
- **K-quants (Q4_K, Q5_K, Q6_K):** vector epilogues, aligned block loads, and
  integer-epilogue 4-row prefill kernels.
- **Attention:** vector split-KV decode attention; tiled prefill attention
  with an AltiVec GEMM (register splats; GCC otherwise turns `vec_splat` of a
  loaded vector into a load-hit-store), vector softmax rows, dead-tile skip.
- **Elementwise:** accurate vector `expf` (Cephes) for SiLU/GELU; SiLU*up
  split across cores for prefill-sized inputs.
- **Qwen3.5 / RoPE:** trig hoisted per position; row-wise gated delta step.
- **Threads:** the startup thread-count probe is skipped on machines with
  two cores and no SMT (the answer there is always both cores).

- **(g5-max) Hidden load-hit-stores:** GCC also lowers `vec_splat` of a
  computed vector to a store and a load. `ppc_vspltw` forces the register form
  in every K-quant kernel; new latency-scheduled one-row and four-row kernels.
- **(g5-max) Q8_0 / Q4_0 / Q5_0 prefill:** panel kernel with eight independent
  `vmsummbm` chains over packed activations.
- **(g5-max) Qwen3.5 recurrent layers:** vector conv, gates, norm and delta
  update. A prompt is processed head by head, so the 48 MB state of the 4B
  model stays in L2 instead of crossing the bus once per token.
- **(g5-max) F32 / F16 / BF16 weights:** threaded AltiVec matmul.
- **(g5-max) Fused projections** (Qwen3.5 full attention, LFM2) read a prompt
  in batches, no longer one token at a time.
- **(g5-max) Sampling:** top-k and top-p without sorting the vocabulary.
- **(g5-max) Speculative decoding:** cheap rollback for recurrent models and
  reuse of accepted draft tokens. Off by default. Try `--spec --spec-draft 3`:
  the check then runs exactly four rows, which read the weights once.
- **(g5-max) Loader and threads:** GGUF data is read and byte-swapped in 512 KB
  pieces; the main thread spins briefly before sleeping on a join; vector
  denormals are flushed in the pool; f16 KV widening is exact.

## Build and test

    g5/build.sh                             # dev build in build-g5/
    g5/check.sh ~/models/model.gguf         # fixed greedy output for diffing
    g5/bench.sh ~/models/model.gguf         # benchmark, logged to g5/results/

Kernel tests run under QEMU on Linux (correctness checks against scalar
references; QEMU timings mean nothing):

    F="-std=c++20 -O2 -mcpu=970 -maltivec -DUSE_ALTIVEC -DFORGE_ARCH_PPC -Isrc -Isrc/operators -Iinclude"
    powerpc64-linux-gnu-g++ $F -c src/core/host_mem_pool.cpp -o hm.o
    for t in test_q32_vepi test_kquant_vepi test_prefill_attn test_attn_decode test_act_range \
             test_kq970 test_ssm test_pool test_dense test_tiles; do
      powerpc64-linux-gnu-g++ $F g5/tests/$t.cpp hm.o -static -pthread -o $t && qemu-ppc64 -cpu power7 ./$t
    done

`test_sampler`, `test_prefill_causal` and `test_kv_half` also need the Forge
libraries of a cross build to link.
`g5/tests/bench_kernels.cpp` is an on-G5 kernel microbenchmark (MAC/cycle);
`g5/tests/bench_ops.cpp` times whole weight operations and the memory bus.

Comparing greedy text between builds: the K-quant paths round activations to
int8, so a last-bit difference can move Qwen3.5 logits by about 0.1. Where two
words are that close, the text may change without a bug (the same happens when
switches of one build are flipped). Compare logits before blaming a kernel.

## Run-time switches

Most optimizations have an environment switch, read once at startup, so one
binary can be A/B tested. The `g5-ship` defaults are the measured best; the
`g5-max` ones are not measured yet. The `0` settings restore the earlier code
path. `Q32R`, `Q32W2`, `Q32I` and `QACT` are tested
bit-identical to their `0` settings; `PF` only changes prefetching. `KQX4`, `ATTN`, `PATTN` and `EXP` change the order or precision of
float arithmetic, so their results differ in the last bits (`EXP=0` is the old
`expf` with 2e-5 relative error; the default is about 1e-7). Some changes have
no switch and also round differently from the `g5` baseline: the decode
dot-product epilogues and the GDN recurrence step; on g5-max also the top-k and
top-p selection, batched fused projections, exact f16 KV widening and denormal
flushing. On `g5-ship` none of these changed the greedy output of `g5/check.sh`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FORGE_PPC_Q32R` | 1 | Repack prefill weights on first use: 0 off, 1 Q8_0 only, 2 all 32-element formats. Costs extra memory (about 384 MB for the 0.5B Q8_0 model; Q4/Q5 formats roughly double their weight memory at 2) and about 1.2 s once, in the first prompt. Set 0 on a low-memory machine. |
| `FORGE_PPC_Q32R_LOG` | 0 | 1 prints the repack totals at exit. |
| `FORGE_PPC_Q32W2` | 1 | Two repacked weight rows per pass. 0 also turns off the `Q32P` kernel. |
| `FORGE_PPC_Q32I` | 1 | Block-interleaved quants in the prefill kernel. |
| `FORGE_PPC_QACT` | 1 | AltiVec activation quantization. |
| `FORGE_PPC_X4` | 1 | 4-row prefill microkernels. |
| `FORGE_PPC_KQX4` | 1 | Integer-epilogue K-quant prefill kernels. |
| `FORGE_PPC_Q32ORD`, `FORGE_PPC_KQORD` | 1, 0 | L1-blocked prefill order for the 32-element formats / K-quants. |
| `FORGE_PPC_KB`, `FORGE_PPC_MT`, `FORGE_PPC_NT` | 8, auto, 32 | Prefill tile sizes (blocks of 4 x 32 elements, activation rows, weight rows). `MT` auto (0) takes 32 to 256 rows, as many as fit in half the L2; g5-ship used 32. |
| `FORGE_PPC_ATTN` | 1 | Vector decode attention. |
| `FORGE_PPC_PATTN` | 1 | Vector prefill attention. |
| `FORGE_PPC_EXP` | 1 | Accurate vector `expf`. |
| `FORGE_PPC_PF` | 768 | Prefetch distance in bytes for quantized and dense weights (0 disables it there; activation panels and the recurrent state are always prefetched). |
| `FORGE_PPC_PFS` | 0 | Decode kernels: also start a hardware prefetch stream (`dcbt` TH=1) on the next page this many bytes early (try 1024). Off until timed on a G5. |
| `FORGE_PPC_ROWS` | 1 | Weight rows per decode pass (2 measured slower; 2 also turns off the `KQ1I` decode kernels). |
| `FORGE_PPC_KQ1I` | 1 | One-row K-quant decode kernels with the integer epilogue (g5-max; bit-identical to the `KQX4` arithmetic). |
| `FORGE_PPC_KQS` | 1 | Interleaved four-row K-quant prefill kernels (g5-max; bit-identical to `KQX4`). |
| `FORGE_PPC_Q32P` | 1 | Panel prefill kernel for repacked weights: Q8_0, and Q4_0/Q5_0 with `Q32R=2` (g5-max; bit-identical to the `Q32W2` kernel). |
| `FORGE_PPC_SSM` | 1 | Vector Qwen3.5 recurrent layers and gates, LFM2 conv, SiLU of the fused K-quant FFN, and the cheap speculative rollback (g5-max). |
| `FORGE_PPC_DENSE` | 1 | AltiVec F32/F16/BF16 matmul (g5-max). |
| `FORGE_POOL_JOIN_SPIN` | 40000 | Spins before the main thread sleeps while waiting for workers; 0 sleeps at once. The default applies to AltiVec-only PowerPC with no more threads than CPUs (g5-max). |
| `FORGE_GGUF_READ` | 1 | Chunked read-and-convert loader; 0 converts the mapped file in place (g5-max). |

The CMake option `FORGE_PPC_NOSCHED_ALL` (default OFF) builds all AltiVec
code with `-fno-schedule-insns`; it slows 4B decode about 13% and exists for
experiments only. The K-quant prefill tile loops already use it per function.

`g5/audit.md` holds the AltiVec / G5 audit that motivated the changes.
