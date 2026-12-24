#!/bin/sh
# Benchmark a model with the dev build and log the result with the commit.
#   g5/bench.sh /path/to/model.gguf [extra forge-cli args]
set -e
cd "$(dirname "$0")/.."
BUILD=${BUILD:-build-g5}
M=${1:?model path}; shift
mkdir -p g5/results
OUT=g5/results/$(date +%Y%m%d-%H%M%S)-$(basename "$M" .gguf).txt
{
  if command -v git >/dev/null 2>&1 && git rev-parse --git-dir >/dev/null 2>&1; then
    echo "commit: $(git rev-parse --short HEAD) $(git log -1 --format=%s)"
  else
    echo "commit: $(sed 's/.*"sha": *"\([0-9a-f]\{10\}\).*/\1/' .commit 2>/dev/null)"
  fi
  echo "build:  $(cat $BUILD/.g5stamp 2>/dev/null)"
  echo "env:    FORGE_PPC_PF=${FORGE_PPC_PF-default} FORGE_PPC_ROWS=${FORGE_PPC_ROWS-default} FORGE_PPC_X4=${FORGE_PPC_X4-default} FORGE_PPC_ATTN=${FORGE_PPC_ATTN-default} FORGE_PPC_EXP=${FORGE_PPC_EXP-default} FORGE_PPC_PATTN=${FORGE_PPC_PATTN-default} FORGE_PPC_KQORD=${FORGE_PPC_KQORD-default} FORGE_PPC_Q32ORD=${FORGE_PPC_Q32ORD-default} FORGE_PPC_KB=${FORGE_PPC_KB-default} FORGE_PPC_MT=${FORGE_PPC_MT-default} FORGE_PPC_NT=${FORGE_PPC_NT-default} FORGE_PPC_KQX4=${FORGE_PPC_KQX4-default} FORGE_PPC_Q32I=${FORGE_PPC_Q32I-default} FORGE_PPC_Q32R=${FORGE_PPC_Q32R-default} FORGE_PPC_Q32R_LOG=${FORGE_PPC_Q32R_LOG-default} FORGE_PPC_Q32W2=${FORGE_PPC_Q32W2-default} FORGE_PPC_QACT=${FORGE_PPC_QACT-default} FORGE_PPC_KQ1I=${FORGE_PPC_KQ1I-default} FORGE_PPC_KQS=${FORGE_PPC_KQS-default} FORGE_PPC_Q32P=${FORGE_PPC_Q32P-default} FORGE_PPC_SSM=${FORGE_PPC_SSM-default} FORGE_PPC_DENSE=${FORGE_PPC_DENSE-default} FORGE_POOL_JOIN_SPIN=${FORGE_POOL_JOIN_SPIN-default} FORGE_GGUF_READ=${FORGE_GGUF_READ-default}"
  echo "model:  $M"
  echo "date:   $(date)"
  "$BUILD/forge-cli" -m "$M" --bench "$@" 2>&1
} | tee "$OUT"
echo "saved $OUT"
