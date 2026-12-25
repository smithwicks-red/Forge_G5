#!/bin/sh
# Development build of Forge_G5 on the Power Mac G5 (Mac OS X 10.5, MacPorts).
# Mirrors the forge-llm port's configuration, outside MacPorts, so rebuilds
# only recompile what changed.
#   g5/build.sh            incremental build (configures on first run)
#   LTO=ON g5/build.sh     link-time optimisation, for final numbers
#   CPU=970 g5/build.sh    add -mcpu=970 (reconfigures)
#   CLEAN=1 g5/build.sh    wipe the build folder first
#   CMAKE_EXTRA='-DFORGE_PROFILING=ON' BUILD=build-prof g5/build.sh   extra cmake args (reconfigures)
set -e
cd "$(dirname "$0")/.."
BUILD=${BUILD:-build-g5}
LTO=${LTO:-OFF}
CPU=${CPU:-}
P=/opt/local
CXX=${CXX:-}
if [ -z "$CXX" ]; then
  for c in g++-mp-16 g++-mp-15 g++-mp-14; do
    if [ -x $P/bin/$c ]; then CXX=$P/bin/$c; CC=$P/bin/$(echo $c | sed s/g++/gcc/); break; fi
  done
fi
[ -n "$CXX" ] || { echo "no MacPorts g++-mp-NN found"; exit 1; }
[ "$CLEAN" = 1 ] && rm -rf "$BUILD"
MARCH=""
[ -n "$CPU" ] && MARCH="-mcpu=$CPU"
CMAKE_EXTRA=${CMAKE_EXTRA:-}
STAMP="$CXX|$LTO|$MARCH${CMAKE_EXTRA:+|$CMAKE_EXTRA}"
if [ ! -f "$BUILD/CMakeCache.txt" ] || [ "$(cat $BUILD/.g5stamp 2>/dev/null)" != "$STAMP" ]; then
  rm -f "$BUILD/CMakeCache.txt"
  $P/bin/cmake -S . -B "$BUILD" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_C_FLAGS="-m64 -I$P/include/LegacySupport -I$P/include" \
    -DCMAKE_CXX_FLAGS="-m64 -I$P/include/LegacySupport -I$P/include" \
    -DCMAKE_EXE_LINKER_FLAGS="-m64 -L$P/lib -lMacportsLegacySupport" \
    -DCMAKE_SHARED_LINKER_FLAGS="-m64 -L$P/lib -lMacportsLegacySupport" \
    -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=$LTO \
    -DFORGE_TUNE_MARCH="$MARCH" \
    -DFORGE_BUILD_DASHBOARD=OFF -DFORGE_BUILD_PYTHON=OFF -DFORGE_BUILD_TESTS=OFF \
    -DFORGE_NATIVE_BUILD=OFF -DFORGE_USE_CUDA=OFF -DUSE_OPENBLAS=OFF \
    -DFORGE_CPU_FEATURES=ALTIVEC $CMAKE_EXTRA
  echo "$STAMP" > "$BUILD/.g5stamp"
fi
$P/bin/cmake --build "$BUILD" --target forge-cli forge-server -- -j2 2>&1 | tee "$BUILD/last-build.log" | grep -E "error|warning: unused|\[1?[0-9]?[05]0%\]|Linking|Built target" || true
test -x "$BUILD/forge-cli" && file "$BUILD/forge-cli"
