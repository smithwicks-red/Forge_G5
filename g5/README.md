# Forge_G5 working branch

Performance work on Forge for the Power Mac G5 (PowerPC 970, AltiVec,
Mac OS X 10.5, MacPorts GCC). Branch `g5` starts at upstream f90e765 (the
commit the MacPorts forge-llm port builds) with the port's 20 patches
applied as commits, so later work can go back to the port as patches 0021+.

Work is AI-assisted (Claude) and verified on real hardware.

    git pull && g5/build.sh                 # incremental dev build
    g5/bench.sh ~/models/model.gguf         # benchmark, logged to g5/results/
    g5/check.sh ~/models/model.gguf         # fixed greedy output for diffing

`g5/audit.md` holds the AltiVec / G5 audit that motivates the changes.
