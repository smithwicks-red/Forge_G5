#!/bin/sh
# Run a built test (test_g4, test_tiles, ...) under every G4 switch setting.
#   g4/tests/run-switches.sh "qemu-ppc -cpu 7447a ./test_g4"
n=0
while read -r s; do
  if env $s $1 > /dev/null 2>&1; then echo "ok   $s"; else echo "FAIL $s"; n=$((n + 1)); fi
done <<X
A=1
FORGE_PPC_KQU=0
FORGE_PPC_KQU2=0
FORGE_PPC_SCRATCH=0
FORGE_PPC_SCRATCH=2
FORGE_PPC_SCRATCH=2 FORGE_PPC_UNT=7 FORGE_PPC_KQU_MIN=2
FORGE_PPC_LINE=128
FORGE_PPC_TLB=0
FORGE_PPC_TLB=2
FORGE_PPC_TLB=2 FORGE_PPC_PF=768
FORGE_PPC_DST=1
FORGE_PPC_DST=2
FORGE_PPC_PF=0
FORGE_PPC_UNT=5 FORGE_PPC_UCB=3 FORGE_PPC_KQU_MIN=2
FORGE_PPC_UNT=16 FORGE_PPC_UCB=8 FORGE_PPC_L2KB=64
FORGE_PPC_UNT=32 FORGE_PPC_UCB=8
FORGE_PPC_UNT=1 FORGE_PPC_UCB=1
X
exit $n
