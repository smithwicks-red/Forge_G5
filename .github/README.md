# Forge_G5: Forge on the Power Mac G5

This is a fork of [Cyxuan0311/Forge](https://github.com/Cyxuan0311/Forge)
with AltiVec speedups for the PowerPC 970 (Power Mac G5) on
Mac OS X 10.5 Leopard. Maintained by smithwicks-red.

> **AI disclosure:** the code, tests and docs in this fork were written
> with an AI assistant (Claude, by Anthropic). Every kernel was tested
> under QEMU against a reference first, then built and measured on a real
> G5. Greedy output is identical to the unmodified build on both test
> models.

The `master` branch tracks upstream unchanged. This page lives in
`.github/README.md` so it never conflicts with upstream syncs; the
original Forge README is [README.md](https://github.com/smithwicks-red/Forge_G5/blob/master/README.md).

## Results

Dual 970MP 2.3 GHz, 12 GB, Leopard 10.5.8, MacPorts `forge-llm`
built with these patches (LTO, as the port builds it). Tokens per second.

| Model | Measure | MacPorts today | This fork |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct Q8_0 | Decode | 3.4 | 6.2 |
| Qwen2.5-0.5B-Instruct Q8_0 | Prefill (128 tokens) | 4.7 | 26.7 |
| Qwen3.5-4B Q4_K_M | Decode | 0.7 | 1.0 |
| Qwen3.5-4B Q4_K_M | Prefill (322 tokens) | 0.9 | 3.1 |

0.5B decode is close to the G5's memory-bus limit for that model.

## What changed

- **Q4_0/Q4_1/Q5_0/Q5_1/Q8_0:** AltiVec GEMV with in-register epilogues
  (no vector-to-scalar load-hit-store), `dcbt` prefetch, 4-row prefill
  microkernels, block-interleaved quants, and Q8_0 prefill weights
  repacked on first use into an aligned layout.
- **Q4_K/Q5_K/Q6_K:** vector epilogues, aligned loads, integer-epilogue
  4-row prefill kernels.
- **Attention:** vector split-KV decode attention; tiled AltiVec prefill
  attention with vector softmax and causal tile skipping.
- **Other:** accurate vector `expf` for SiLU/GELU (the old one had 2e-5
  error), SiLU split across both CPUs, vector activation quantize,
  RoPE trig hoisting, and no thread probe on two-core Macs.

## Branches

| Branch | What it is |
| --- | --- |
| [`g5-ship`](https://github.com/smithwicks-red/Forge_G5/tree/g5-ship) | **Use this to build from source.** Clean commits on `g5`, plus `g5/` scripts, QEMU tests and full notes ([g5/README.md](https://github.com/smithwicks-red/Forge_G5/blob/g5-ship/g5/README.md)). |
| [`port-0021`](https://github.com/smithwicks-red/Forge_G5/tree/port-0021) | MacPorts `llm/forge-llm` Portfile (revision 1) with patches 0021-0027. |
| `g5` | Baseline: the commit MacPorts builds plus the port's 20 patches. |
| `master` | Upstream Forge, unchanged. |

Other `g5-*` branches are development history.

## MacPorts

The patches are submitted to the port as
[macos-powerpc/powerpc-ports#372](https://github.com/macos-powerpc/powerpc-ports/pull/372).
Once merged, `sudo port selfupdate && sudo port upgrade forge-llm` picks
them up.

## Build from source

    git clone -b g5-ship https://github.com/smithwicks-red/Forge_G5.git
    cd Forge_G5
    g5/build.sh                          # build in build-g5/
    g5/check.sh ~/models/model.gguf      # greedy output, for diffing
    g5/bench.sh ~/models/model.gguf      # benchmark

## Run-time switches

Each change has an environment switch so one binary can be A/B tested.
Defaults are the measured best; `0` restores the earlier path.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FORGE_PPC_Q32R` | 1 | Repack prefill weights: 0 off, 1 Q8_0, 2 all 32-element formats. Uses extra RAM (~384 MB on the 0.5B); set 0 on low-memory Macs. |
| `FORGE_PPC_Q32W2` | 1 | Two repacked weight rows per pass. |
| `FORGE_PPC_Q32I` | 1 | Block-interleaved prefill quants. |
| `FORGE_PPC_QACT` | 1 | AltiVec activation quantize. |
| `FORGE_PPC_X4` | 1 | 4-row prefill kernels. |
| `FORGE_PPC_KQX4` | 1 | Integer-epilogue K-quant prefill. |
| `FORGE_PPC_ATTN` | 1 | Vector decode attention. |
| `FORGE_PPC_PATTN` | 1 | Vector prefill attention. |
| `FORGE_PPC_EXP` | 1 | Accurate vector `expf`. |
| `FORGE_PPC_PF` | 768 | Prefetch distance in bytes (0 = off). |

Tile sizes and loop-order switches are listed in
[g5/README.md](https://github.com/smithwicks-red/Forge_G5/blob/g5-ship/g5/README.md).

## License

MIT, same as [Forge](https://github.com/Cyxuan0311/Forge).
