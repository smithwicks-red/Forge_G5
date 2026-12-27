#!/bin/sh
# Cross-build forge-cli and the benchmarks on Linux for a PowerPC G4 Mac.
#   G4_CROSS=/path/bin/powerpc-apple-darwin9- G4_SDK=/path/MacOSX10.5.sdk G4_MIN=10.5 \
#     g4/build-cross.sh BUILD_DIR OUT_DIR
# Tiger: powerpc-apple-darwin8-, MacOSX10.4u.sdk, G4_MIN=10.4. See g4/README.md
# for the toolchain. Nothing here runs on the Mac.
set -e
cd "$(dirname "$0")/.."
BUILD=${1:?build dir}; OUT=${2:?output dir}
: "${G4_CROSS:?}" "${G4_SDK:?}" "${G4_MIN:?}"; export G4_CROSS G4_SDK G4_MIN
mkdir -p "$BUILD" "$OUT"
CLOCK=$(cd "$BUILD" && pwd)/mac_clock.o
"${G4_CROSS}g++" -std=c++20 -O2 -mcpu=7450 -mmacosx-version-min="$G4_MIN" -c g4/mac_clock.cpp -o "$CLOCK"
LINK="-static-libgcc -static-libstdc++ $CLOCK"
cmake -S . -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$PWD/g4/cross.cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-mcpu=7450 -include $PWD/g4/leopard_compat.h" -DCMAKE_EXE_LINKER_FLAGS="$LINK" \
  -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF -DFORGE_CPU_FEATURES=ALTIVEC -DFORGE_NATIVE_BUILD=OFF \
  -DFORGE_BUILD_DASHBOARD=OFF -DFORGE_BUILD_PYTHON=OFF -DFORGE_BUILD_TESTS=OFF \
  -DFORGE_USE_CUDA=OFF -DUSE_OPENBLAS=OFF
cmake --build "$BUILD" --target forge-cli -- -j"${JOBS:-2}"
mkdir -p "$OUT"
X="${G4_CROSS}g++ -std=c++20 -O3 -mcpu=7450 -maltivec -mmacosx-version-min=$G4_MIN -include g4/leopard_compat.h $LINK"
$X g4/tests/bench_mem.cpp -o "$OUT/bench_mem"
L=$(find "$BUILD" -name '*.a')
$X -DUSE_ALTIVEC -DFORGE_ARCH_PPC -Isrc -Isrc/operators -Iinclude g5/tests/bench_ops.cpp $L $L $L -latomic -o "$OUT/bench_ops"
$X -DUSE_ALTIVEC -DFORGE_ARCH_PPC -Isrc -Isrc/operators -Iinclude g4/tests/bench_kqu.cpp $L $L $L -latomic -o "$OUT/bench_kqu"
$X -DUSE_ALTIVEC -DFORGE_ARCH_PPC -Isrc -Isrc/operators -Iinclude g4/tests/bench_prompt.cpp $L $L $L -latomic -o "$OUT/bench_prompt"
cp "$BUILD/forge-cli" "$OUT/"
