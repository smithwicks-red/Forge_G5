# forge-cli for G4 Leopard (test 1)

**Built with AI help:** Claude diagnosed the bug, made the fix and cross-compiled this binary.

Test build of `forge-cli` for a PowerPC G4 (7450 family) on Mac OS X 10.5 Leopard. No MacPorts needed to run it.

Fixes a bus error on the first reply with models that have no `output.weight` tensor, such as Llama 3.2 1B.

The same source, built for Linux, ran correctly in a G4 emulator. This Mac binary had not been run on a real Mac when it was posted.

Based on Forge `f90e765` plus the forge-llm 0.5.0-20261013_2 patches from macos-powerpc/powerpc-ports. The fix is included as a patch file.

MD5: `a7b68cd7ef917ef8e0527a5e854cec69`
