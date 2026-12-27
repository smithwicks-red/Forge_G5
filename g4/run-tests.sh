#!/bin/sh
# Benchmarks for the PowerBook G4. Everything goes into one log on the Desktop.
#   ./run-tests.sh                     memory and kernel tests, no model
#   ./run-tests.sh /path/model.gguf    the same, then timed runs of the model
# Options, as in  RUNS=1 ./run-tests.sh model.gguf :
#   RUNS=n    rounds of model runs (default 3)     TOKENS=n  words per run (default 32)
#   ONLY=model  skip the memory and kernel tests   FORCE=1   run at a reduced clock
# Safe to stop with Ctrl-C: the log keeps everything so far.
D=$(cd "$(dirname "$0")" && pwd)
case "$(sw_vers -productVersion)" in 10.4*) V=10.4 ;; *) V=10.5 ;; esac
B="$D/bin-$V"
MODEL=$1
RUNS=${RUNS:-3}; TOKENS=${TOKENS:-32}
if [ -n "$MODEL" ] && [ ! -f "$MODEL" ]; then echo "No such model file: $MODEL"; exit 1; fi

MHZ=$("$B/bench_mem" clock | awk '/^MHz/ {print $2}')
if [ -z "$MHZ" ]; then echo "bench_mem did not run. Please send what you see above."; exit 1; fi
echo "Measured clock: $MHZ MHz"
if [ "$MHZ" -lt 1500 ] && [ "$FORCE" != 1 ]; then
  echo "That is below 1.67 GHz, so the results would be wrong."
  echo "Plug in the power adapter, then System Preferences > Energy Saver > Options >"
  echo "Processor Performance: Highest. Then run this again (FORCE=1 to test anyway)."
  exit 1
fi

[ -d "$HOME/Desktop" ] && OUT="$HOME/Desktop" || OUT="$D"
LOG="$OUT/forge-g4-results-$(date +%Y%m%d-%H%M%S).txt"
say() { echo "$@" | tee -a "$LOG"; }

{
  echo "Forge G4 test build 2, log format 1"
  date
  echo "== system"
  sw_vers
  uname -rm
  ioreg -l -w0 -p IODeviceTree | grep -i cpu-version
  for k in hw.model hw.cpufrequency hw.busfrequency hw.l1dcachesize hw.l2cachesize \
           hw.cachelinesize hw.ncpu hw.memsize; do sysctl $k; done
  echo "== power"
  pmset -g
  echo "== memory before"
  vm_stat
  echo "clock check: $MHZ MHz, tests for: $V"
} >> "$LOG" 2>&1

if [ "$ONLY" != model ]; then
  say "== A. memory (about a minute)"
  "$B/bench_mem" 64 3 2>&1 | tee -a "$LOG"
  say "== B. kernels (a few minutes)"
  "$B/bench_ops" 0.4 48 "$MHZ" 1 2>&1 | tee -a "$LOG"
fi

if [ -n "$MODEL" ]; then
  say "== C. model: $(basename "$MODEL"), $(ls -lL "$MODEL" | awk '{print $5}') bytes, $TOKENS tokens, $RUNS rounds"
  OLD=
  for f in "$HOME/forge-g4/forge-cli" "$HOME/Downloads/forge-g4-leopard/forge-cli"; do
    [ -z "$OLD" ] && [ -x "$f" ] && [ ! -d "$(dirname "$f")/bin-10.5" ] && OLD=$f
  done
  [ -n "$OLD" ] || say "(test build 1 not found, so no baseline row)"
  PROMPT="Copy this list exactly, then stop: red apple, green pear, red apple, blue plum, green pear, red apple, yellow lemon, blue plum, red apple, green pear."
  # one <name> <program> <settings> <extra options>
  one() {
    say "-- round $R: $1"
    T0=$(date +%s)
    env $3 "$2" -m "$MODEL" -p "$PROMPT" --temp 0 -n "$TOKENS" $4 > "$LOG.run" 2>&1
    RC=$?
    { echo "settings: $3 $4"; cat "$LOG.run"; echo; echo "exit $RC, $(($(date +%s) - T0)) s with loading"; } >> "$LOG"
    LC_ALL=C grep -a "prefill" "$LOG.run" | tail -1
    [ $RC = 0 ] || echo "   failed with exit code $RC (kept in the log)"
    rm -f "$LOG.run"
  }
  run() {
    case $1 in
      1) [ -n "$OLD" ] && one "baseline, test build 1" "$OLD" "A=1" ;;
      2) one "build 2" "$B/forge-cli" "FORGE_PPC_Q32R=0" ;;
      3) one "build 2, no prefetch" "$B/forge-cli" "FORGE_PPC_PF=0" ;;
      4) one "build 2, prefetch 256" "$B/forge-cli" "FORGE_PPC_PF=256" ;;
      5) one "build 2, L1-blocked prefill" "$B/forge-cli" "FORGE_PPC_KQORD=1 FORGE_PPC_NT=16 FORGE_PPC_KB=4" ;;
      6) one "build 2, speculation" "$B/forge-cli" "A=1" "--spec --spec-draft 3 --spec-stats" ;;
    esac
  }
  R=1
  while [ $R -le "$RUNS" ]; do
    # Every other round runs backwards, so heat and drift even out.
    if [ $((R % 2)) = 1 ]; then ORDER="1 2 3 4 5 6"; else ORDER="6 5 4 3 2 1"; fi
    for i in $ORDER; do run $i; done
    R=$((R + 1))
  done
fi
{ echo "== after"; "$B/bench_mem" clock; vm_stat; date; } >> "$LOG" 2>&1
echo
echo "Done. Send this file: $LOG"
