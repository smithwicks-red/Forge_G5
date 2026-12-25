#!/bin/bash
# Build and run the GPU probe and the GPU image decoder on the G5 (Leopard).
# Run it from Terminal on the G5 itself, or over ssh while the same user is
# logged in at the G5's screen. Needs only Xcode's gcc. No sudo.
cd "$(dirname "$0")" || exit 1
OUT=${OUT:-$HOME/g5jobs/gpu}
W=${W:-$HOME/models/sdxs/sdxs.safetensors}
mkdir -p "$OUT"
CC=/usr/bin/gcc
ARCH=
for a in ppc64 ppc; do
    if $CC -O2 -Werror-implicit-function-declaration -arch $a gpu_probe.c -o "$OUT/gpu_probe" -framework OpenGL &&
       $CC -O2 -Werror-implicit-function-declaration -arch $a taesd_gl.c -o "$OUT/taesd_gl" -framework OpenGL; then ARCH=$a; break; fi
done
[ -n "$ARCH" ] || { echo "BUILD FAILED"; exit 1; }
echo "built for $ARCH"; sw_vers; uptime
system_profiler SPDisplaysDataType | grep -v -i serial
echo "=== probe, correctness first"
"$OUT/gpu_probe" quick || echo "probe exit $?"
echo "=== probe, speed"
"$OUT/gpu_probe" | grep -v "ALL EXT"
if [ -f "$W" ]; then
    gunzip -c testdata/ref128.ppm.gz > "$OUT/ref128.ppm"
    for g in 1 2 4; do
        echo "=== decoder 128px G=$g"
        "$OUT/taesd_gl" "$W" testdata/z128.raw 128 128 "$OUT/d128-$g.ppm" $g "$OUT/ref128.ppm"
    done
    for g in 2 4 4; do
        echo "=== decoder 512px G=$g (the CPU took 33 s in job 055)"
        "$OUT/taesd_gl" "$W" testdata/z512.raw 512 512 "$OUT/d512-$g.ppm" $g
    done
    ls -l "$OUT"
else
    echo "no weights at $W, decoder skipped"
fi
echo "=== done"
