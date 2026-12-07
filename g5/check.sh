#!/bin/sh
# Greedy-decode a fixed prompt so output can be diffed between builds.
#   g5/check.sh /path/to/model.gguf > before.txt   (then again > after.txt; diff)
cd "$(dirname "$0")/.."
BUILD=${BUILD:-build-g5}
M=${1:?model path}
"$BUILD/forge-cli" -m "$M" --temp 0 --seed 1 -n 48 -c 512 \
  -p "List the planets of the solar system in order from the Sun." 2>/dev/null
