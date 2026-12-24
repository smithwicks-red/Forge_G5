# GPU experiments for the PCIe Power Mac G5

Written with AI assistance (Claude). Prototype: Forge does not use any of this.
**No speed here has been measured on a G5 yet.**

Plain C and GLSL 1.20 (`EXT_framebuffer_object`, `ARB_texture_rectangle`, float
textures). One set of shaders is meant for both the GeForce 6/7 family
(6600 LE, 6600, 7800 GT, Quadro FX 4500) and the Radeon X1900 G5 Mac Edition.

| File | What it is |
|---|---|
| `gpu_probe.c` | Driver report, correctness checks and speed of Q8_0 matvec, a Qwen2.5-0.5B sized FFN, 3x3 conv, bus transfers, and CPU streaming while the GPU is busy |
| `taesd_gl.c` | The whole TAESD/SDXS image decoder on the GPU, reading real weights |
| `chip_check.c` | Compiles the shaders with Mesa's NV47 and R580 compilers on a PC |
| `run.sh` | Builds and runs the first two on Leopard, no sudo |

## On the G5

Log in at the screen, then run `g5/gpu/run.sh` in Terminal. The decoder part
looks for `~/models/sdxs/sdxs.safetensors` (set `W=` to change it).

## On Linux, without the card

    gcc -O2 gpu_probe.c -o gpu_probe -lEGL -lGL -lm -lpthread
    ./gpu_probe quick      # Mesa's software renderer; timings mean nothing

`chip_check` needs Mesa built with `-Dgallium-drivers=nouveau,r300
-Dtools=drm-shim`, then `LD_PRELOAD=libnouveau_noop_drm_shim.so
NOUVEAU_CHIPSET=47` or `LD_PRELOAD=libradeon_noop_drm_shim.so
RADEON_GPU_ID=R580`. Shader input is limited to G <= 4 tiles per pass on both
(R580: 256 constants; Mesa's NV47 driver: 224).

## Checked so far (Mesa llvmpipe)

- Q8_0 matvec against the CPU: relative error 2e-7. FFN block: 5e-7.
- 512x512 decode of real SDXS weights against PyTorch: PSNR 52 dB, max difference 8/255.
- The GPU path multiplies unquantized activations, so its text would not be
  byte-identical to Forge's CPU path even when both are right.
