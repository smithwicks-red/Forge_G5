# Forge for the PowerBook G4: prebuilt downloads

**AI disclosure:** these builds and benchmarks were made with an AI assistant
(Claude, by Anthropic). The code was tested in a G4 emulator. The Mac programs
themselves had not been run on a real Mac when they were posted.

For a PowerPC G4 (7450 family). MacPorts is not needed. This branch only holds
downloads: don't merge it. The source is on branch `g4`.

| File | What | MD5 |
| --- | --- | --- |
| `forge-g4-build2.tar.gz` | Test build 2, for 10.5.8 and 10.4.11, with benchmarks (`run-tests.sh`) | `f56df05d58eb4ae7714a2461789f9643` |
| `forge-g4-leopard.tar.gz` | Test build 1, for 10.5: the baseline | `a7b68cd7ef917ef8e0527a5e854cec69` |

Test build 2 is based on `g5-all`. Neither build has been timed yet.
Build 1 fixes a crash on models with no `output.weight`, such as Llama 3.2 1B.
Build 2 also loads Llama 3.2's position data, which build 1 ignores.
