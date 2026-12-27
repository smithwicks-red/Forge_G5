# Forge for the PowerBook G4: prebuilt downloads

**AI disclosure:** these builds and benchmarks were made with an AI assistant
(Claude, by Anthropic). The Leopard programs in build 4 were tested and timed on a
PowerBook G4 (7447A, 1.67 GHz). The Tiger programs have not been run on a real Mac.

For a PowerPC G4 (7450 family). MacPorts is not needed. This branch only holds
downloads: don't merge it. The source is on branch `g4`.

| File | What | MD5 |
| --- | --- | --- |
| **`forge-g4-build4.tar.gz`** | Test build 4, for 10.5.8 and 10.4.11: use this one | `fc7cf1de617a46c0c49f1755b83ecfcb` |
| `forge-g4-build2.tar.gz` | Test build 2, for 10.5.8 and 10.4.11, with benchmarks (`run-tests.sh`) | `f56df05d58eb4ae7714a2461789f9643` |
| `forge-g4-leopard.tar.gz` | Test build 1, for 10.5: the baseline | `a7b68cd7ef917ef8e0527a5e854cec69` |

Tokens per second on that PowerBook, 167-token prompt, one or two runs each:

| Model | Prompt, build 1 | Prompt, build 4 | Reply, build 1 | Reply, build 4 |
| --- | --- | --- | --- | --- |
| Qwen2.5 0.5B Q4_K_M | 5.8 | 14 | 1.5 | 2.5 |
| Qwen2.5 0.5B Q8_0 | 6.2 | 14 | 1.1 | 2.0 |
| Llama 3.2 1B Q4_K_M | 2.3 | 5.2 | 0.7 | 1.3 |

To use build 4: unpack it, run `./run-tests.sh` once (it tunes itself to your
machine), then `./forge-cli -m /path/model.gguf`.

Builds 2 and 4 are based on `g5-all`. Test build 3 was not posted.
Build 1 fixes a crash on models with no `output.weight`, such as Llama 3.2 1B.
Later builds also load Llama 3.2's position data, which build 1 ignores.
