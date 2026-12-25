#!/bin/bash
# Build and run every CPU kernel test against the Forge libraries of a build
# tree. Works on the G5 (after g5/build.sh) and in a Linux cross build (QEMU).
#   g5/tests/run.sh [BUILD_DIR] [test_name ...]     default build dir: build-g5
#   OUT=dir   where test programs and logs go       default: BUILD_DIR/g5-tests
#   JOBS=n    tests at a time                       default: 2
#   EXTRA=... more compiler flags
#   GOLDEN=f  golden.bin for test_lowbit        default: from branch g5-golden
# One line per test; the exit code is the number of tests that failed.
cd "$(dirname "$0")/../.." || exit 99
B=${1:-build-g5}; [ $# -gt 0 ] && shift
OUT=${OUT:-$B/g5-tests}; mkdir -p "$OUT" || exit 99
F="-std=c++20 -O2 -mcpu=970 -maltivec -DUSE_ALTIVEC -DFORGE_ARCH_PPC -Isrc -Isrc/operators -Iinclude $EXTRA"
A="$B/libforge_infer.a $B/libforge_model.a $B/src/operators/libforge_ops.a $B/libforge_core.a"
for a in $A; do [ -f $a ] || { echo "missing $a: build forge-cli first"; exit 99; }; done
if [ "$(uname)" = Darwin ]; then
  P=/opt/local; RUN=
  for v in 16 15 14; do [ -x $P/bin/g++-mp-$v ] && { CXX=${CXX:-$P/bin/g++-mp-$v}; break; }; done
  F="$F -m64 -I$P/include/LegacySupport"
  LS="$A $A -L$P/lib -lMacportsLegacySupport"
  DUP="-Wl,-multiply_defined,suppress"
else
  CXX=${CXX:-powerpc64-linux-gnu-g++}; RUN="qemu-ppc64 -cpu power7"
  LS="-Wl,--start-group $A -Wl,--end-group -static -pthread"
  DUP="-Wl,--allow-multiple-definition"
fi
T="$*"
[ -n "$T" ] || T="test_q32_vepi test_kquant_vepi test_kq970 test_tiles test_lowbit test_dense
  test_prefill_attn test_prefill_causal test_attn_decode test_act_range test_ssm test_kv_half
  test_pool test_sampler test_ternary"
case "$T" in *test_lowbit*)
  if [ -z "$GOLDEN" ]; then
    GOLDEN=$OUT/golden.bin
    [ -s "$GOLDEN" ] || git show origin/g5-golden:golden.bin.gz | gunzip -c > "$GOLDEN" ||
      echo "no golden.bin: git fetch origin g5-golden:refs/remotes/origin/g5-golden"
  fi ;;
esac
one() {
  t=$1; x=; a=
  [ $t = test_lowbit ] && a=$GOLDEN
  [ $t = test_kv_half ] && x=$DUP
  $CXX $F g5/tests/$t.cpp $x $LS -o "$OUT/$t" 2> "$OUT/$t.err" ||
    { echo "FAIL $t: does not build: $(grep -m1 -E 'error|ndefined' "$OUT/$t.err")"; return; }
  $RUN "$OUT/$t" $a > "$OUT/$t.log" 2>&1; r=$?
  if [ $r = 0 ]; then echo "ok   $t | $(tail -1 "$OUT/$t.log")"
  else echo "FAIL $t rc=$r | $(tail -1 "$OUT/$t.log")"; fi
}
export -f one; export CXX F LS RUN OUT DUP GOLDEN
echo $T | tr ' ' '\n' | xargs -P ${JOBS:-2} -I{} bash -c 'one {}' | tee "$OUT/summary.txt"
n=$(grep -c '^FAIL' "$OUT/summary.txt"); echo "tests failed: $n of $(echo $T | wc -w | tr -d ' ')"
exit $n
