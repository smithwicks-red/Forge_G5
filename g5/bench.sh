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
  echo "commit: $(git rev-parse --short HEAD) $(git log -1 --format=%s)"
  echo "dirty:  $(git status --porcelain | grep -v '^??' | wc -l | tr -d ' ') files"
  echo "build:  $(cat $BUILD/.g5stamp 2>/dev/null)"
  echo "model:  $M"
  echo "date:   $(date)"
  "$BUILD/forge-cli" -m "$M" --bench "$@" 2>&1
} | tee "$OUT"
echo "saved $OUT"
