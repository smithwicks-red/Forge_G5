# forge-llm port update (patches 0021-0027)

Drop-in for `llm/forge-llm` in macos-powerpc/powerpc-ports: the Portfile
(revision bumped, seven patches appended) and the new patch files
0021-0027. Patches 0001-0020 are unchanged and not repeated here.

- 0021: include `<stdlib.h>` so Leopard's LegacySupport `posix_memalign`
  is declared (the build stops without it).
- 0022-0027: Power Mac G5 / AltiVec performance work from
  https://github.com/smithwicks-red/Forge_G5 (branch `g5-ship`; results,
  tests and run-time switches in `g5/README.md` there).

Written with an AI assistant (Claude, by Anthropic); kernels tested under
QEMU and on a dual 2.3 GHz PowerPC 970MP.
