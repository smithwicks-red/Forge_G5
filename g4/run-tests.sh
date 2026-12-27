#!/bin/sh
# Benchmarks for the PowerBook G4. Everything goes into one log on the Desktop.
#   ./run-tests.sh                     memory and kernel tests, then tuning, no model
#   ./run-tests.sh /path/model.gguf    the same, then timed runs of the model
# Options, as in  RUNS=1 ./run-tests.sh model.gguf :
#   RUNS=n    rounds of model runs (default 3)     TOKENS=n  words per run (default 32)
#   ONLY=model  skip the memory and kernel tests   FORCE=1   run at a reduced clock
# Tuning tries the prefetch and tile settings on this machine and saves the best in
# tuned.env next to this script. forge-cli uses it. Delete the file to undo that.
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
  echo "Forge G4 test build 4, log format 2"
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

  say "== T. tuning (several minutes)"
  # rate <format> <rows> <ram|l2> <column> <settings>: best of three
  rate() {
    F=$1; M=$2; W=$3; C=$4; shift 4
    for k in 1 2 3; do env "$@" "$B/bench_ops" 0.3 48 "$MHZ" 1 $F $M $W; done 2>/dev/null |
      awk -v c=$C '$c+0 > b {b = $c+0} END {printf "%.4f\n", b}'
  }
  better() { awk -v a="$1" -v b="$2" -v f="$3" 'BEGIN {exit !(a > b * f)}'; }
  # Decode: weights from RAM, one row. GB/s, higher is better.
  G5="FORGE_PPC_LINE=128 FORGE_PPC_PF=768 FORGE_PPC_TLB=0"
  V5=$(rate q4_K 1 ram 2 $G5)
  say "T decode q4_K  $V5 GB/s  $G5  (the G5 pattern)"
  BEST="FORGE_PPC_LINE=32 FORGE_PPC_TLB=1 FORGE_PPC_PF=256"; VB=0; PB=256
  for pf in 256 96 128 192 320 384 512 768; do
    S="FORGE_PPC_LINE=32 FORGE_PPC_TLB=1 FORGE_PPC_PF=$pf"
    X=$(rate q4_K 1 ram 2 $S); say "T decode q4_K  $X GB/s  $S"
    # Change the default only for a gain of 2% or more.
    if better $X $VB 1.02; then BEST=$S; VB=$X; PB=$pf; fi
  done
  for S in "FORGE_PPC_LINE=32 FORGE_PPC_TLB=0 FORGE_PPC_PF=$PB" "FORGE_PPC_LINE=32 FORGE_PPC_TLB=2 FORGE_PPC_PF=$PB" \
           "FORGE_PPC_DST=1 FORGE_PPC_PF=128" "FORGE_PPC_DST=1 FORGE_PPC_PF=256" "FORGE_PPC_DST=1 FORGE_PPC_PF=512" \
           "FORGE_PPC_DST=2 FORGE_PPC_PF=128" "FORGE_PPC_DST=2 FORGE_PPC_PF=256" "FORGE_PPC_DST=2 FORGE_PPC_PF=512" \
           "FORGE_PPC_PF=0"; do
    X=$(rate q4_K 1 ram 2 $S); say "T decode q4_K  $X GB/s  $S"
    if better $X $VB 1.02; then BEST=$S; VB=$X; fi
  done
  if better $V5 $VB 1.02; then BEST=$G5; VB=$V5; fi
  say "T decode q6_K  $(rate q6_K 1 ram 2 $G5) GB/s with the G5 pattern, $(rate q6_K 1 ram 2 $BEST) with the best for q4_K"
  # Prompt reading: a 168-token prompt against a matrix of real size, so the
  # caches are used as in a model. MAC per cycle, higher is better.
  prate() {
    F=$1; K=$2; N=$3; shift 3
    env "$@" "$B/bench_prompt" "$MHZ" $F 168 $K $N 2>/dev/null | awk '{printf "%.4f\n", $5}'
  }
  OLDP="FORGE_PPC_KQU=0 FORGE_PPC_Q32T=0"
  say "T prefill q4_K $(prate q4_K 8192 1024 $OLDP) MAC/cycle  (the old kernels)"
  PBEST="FORGE_PPC_UNT=16 FORGE_PPC_UCB=2 FORGE_PPC_UNC=64 FORGE_PPC_UMT=96"
  VP=$(prate q4_K 8192 1024 $PBEST); say "T prefill q4_K $VP MAC/cycle  $PBEST"
  for S in "FORGE_PPC_UNT=8 FORGE_PPC_UCB=2 FORGE_PPC_UNC=64 FORGE_PPC_UMT=96" "FORGE_PPC_UNT=24 FORGE_PPC_UCB=2 FORGE_PPC_UNC=72 FORGE_PPC_UMT=96" \
           "FORGE_PPC_UNT=16 FORGE_PPC_UCB=2 FORGE_PPC_UNC=64 FORGE_PPC_UMT=64" "FORGE_PPC_UNT=16 FORGE_PPC_UCB=2 FORGE_PPC_UNC=96 FORGE_PPC_UMT=64" \
           "FORGE_PPC_UNT=16 FORGE_PPC_UCB=1 FORGE_PPC_UNC=64 FORGE_PPC_UMT=96" "FORGE_PPC_UNT=16 FORGE_PPC_UCB=3 FORGE_PPC_UNC=64 FORGE_PPC_UMT=64"; do
    X=$(prate q4_K 8192 1024 $S); say "T prefill q4_K $X MAC/cycle  $S"
    if better $X $VP 1.02; then PBEST=$S; VP=$X; fi
  done
  for f in "q6_K 8192 512" "q5_0 4864 896" "q8_0 4864 896"; do
    say "T prefill ${f%% *} $(prate $f $OLDP) MAC/cycle with the old kernels, $(prate $f $PBEST) with the best for q4_K"
  done
  if better $VB 0 1; then
    for x in $BEST $PBEST; do echo $x; done > "$D/tuned.env"
    say "T best: $BEST $PBEST"
    say "T saved in $D/tuned.env"
  else
    say "T tuning failed; keeping the built-in settings"
  fi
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
  TUNED=$(cat "$D/tuned.env" 2>/dev/null | tr '\n' ' ')
  say "tuned settings: ${TUNED:-none, using the built-in ones}"
  OLDSET="FORGE_PPC_LINE=128 FORGE_PPC_PF=768 FORGE_PPC_TLB=0 FORGE_PPC_KQU=0 FORGE_PPC_Q32T=0 FORGE_PPC_SCRATCH=0 FORGE_PPC_L2KB=576"
  run() {
    case $1 in
      1) [ -n "$OLD" ] && one "baseline, test build 1" "$OLD" "A=1" ;;
      2) one "build 4 with the G5 settings" "$B/forge-cli" "$OLDSET" ;;
      3) one "build 4, tuned" "$B/forge-cli" "A=1 $TUNED" ;;
      4) one "build 4, tuned, speculation" "$B/forge-cli" "A=1 $TUNED" "--spec --spec-draft 3 --spec-stats" ;;
    esac
  }
  R=1
  while [ $R -le "$RUNS" ]; do
    # Every other round runs backwards, so heat and drift even out.
    if [ $((R % 2)) = 1 ]; then ORDER="1 2 3 4"; else ORDER="4 3 2 1"; fi
    for i in $ORDER; do run $i; done
    R=$((R + 1))
  done
fi
{ echo "== after"; "$B/bench_mem" clock; vm_stat; date; } >> "$LOG" 2>&1
echo
echo "Done. Send this file: $LOG"
