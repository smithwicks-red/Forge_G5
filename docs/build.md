# Build & Install

[中文](build_zh.md)

## Dependencies

| Dependency | Minimum Version | Required |
|-----------|----------------|----------|
| CMake | 3.18+ | Yes |
| C++ Compiler | C++17 support | Yes |
| CUDA Toolkit | 11.0+ | Yes |
| Python 3 | 3.8+ | Yes (for bindings) |
| NumPy | Any | Yes (for bindings) |
| OpenMP | Any | Optional (CPU parallelism) |

## Build from Source

```bash
git clone https://github.com/yourname/Forge.git
cd Forge

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

After building:
- `build/forge-cli` — CLI inference executable
- `build/forge*.so` — Python binding module

## Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `CMAKE_BUILD_TYPE` | `Release` | Build type (`Release` / `Debug`) |
| `CMAKE_CUDA_ARCHITECTURES` | `75;86;89` | Target CUDA architectures (comma-separated) |
| `USE_CUBLAS` | `ON` | Use cuBLAS for GPU GEMM; `OFF` uses pure CUDA tiled GEMM kernel |
| `USE_OPENBLAS` | `OFF` | Use OpenBLAS for CPU FP32 GEMM; default uses hand-tuned AVX2 kernels |

### Common Build Variants

**Fully self-contained (no cuBLAS, no OpenBLAS):**

```bash
cmake -B build -DUSE_CUBLAS=OFF -DUSE_OPENBLAS=OFF
cmake --build build -j
```

**With cuBLAS for GEMM acceleration:**

```bash
cmake -B build -DUSE_CUBLAS=ON
cmake --build build -j
```

**With OpenBLAS for CPU FP32 matmul:**

```bash
cmake -B build -DUSE_OPENBLAS=ON
cmake --build build -j
```

**Debug build:**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
```

### CUDA Architecture Targets

Set `CMAKE_CUDA_ARCHITECTURES` to match your GPU:

| GPU | Architecture |
|-----|-------------|
| RTX 4090, 4080, 3090, 3080 | `86` |
| RTX 5090, 5080 | `89` |
| RTX 3070, 2070, 2080 | `75` |
| Multi-GPU / portable | `75;86;89` |

## AVX2 Detection

CMake automatically detects AVX2 / FMA / F16C support at configure time. If supported, `USE_AVX2` is defined and the hand-tuned AVX2 GEMV/GEMM kernels are enabled. On CPUs without AVX2, scalar fallbacks are used.

## PowerPC (AltiVec / VSX)

The PowerPC kernels build for AltiVec (G4, G5, POWER6) and VSX (POWER7 and
later), 32- or 64-bit, big- or little-endian. CMake picks them from the CPU the
compiler targets:

- native builds (`FORGE_NATIVE_BUILD=ON`, the default) use `-mcpu=native`;
- otherwise name the CPU with `FORGE_TUNE_MARCH`, e.g. `-mcpu=7450` (G4),
  `-mcpu=970` (G5) or `-mcpu=power8`;
- or choose the kernel set directly with `-DFORGE_CPU_FEATURES=ALTIVEC` or
  `VSX` (an empty value selects the scalar kernels, e.g. for a G3).

A portable G4/G5 build:

```bash
cmake -B build -DFORGE_NATIVE_BUILD=OFF -DFORGE_CPU_FEATURES=ALTIVEC -DFORGE_BUILD_PYTHON=OFF
cmake --build build
```

The web dashboard and chat UI (`-DFORGE_BUILD_DASHBOARD=ON`) are normally built
with Vite, whose esbuild and Rollup 4 binaries do not exist for every platform
(PowerPC Macs among them). `-DFORGE_DASHBOARD_BUILDER=portable` builds them with
`tools/web-build` instead: plain JavaScript (Rollup 3, the Vue SFC compiler,
TypeScript's transpiler, terser) that needs only Node.js 18 or later. TypeScript
may come from `NODE_PATH` (it is an optional dependency there), and
`FORGE_NPM_CACHE` / `FORGE_NPM_CI_ARGS` (e.g. `--offline;--omit=optional`)
allow an offline install from a pre-filled npm cache.

Big-endian hosts load ordinary (little-endian) GGUF files: the tensor data is
converted to host byte order once at load time, in private copy-on-write pages,
so memory use matches a fully resident model. Big-endian GGUF files load without
conversion. 32-bit hosts map the whole model file at once, which in practice
limits models to roughly 1.5-2 GB.

## Python Package

After building, the `.so` file can be imported directly:

```python
import sys
sys.path.insert(0, "build")
import forge
```

Or install via pip:

```bash
pip install .
```

## Verify Installation

```python
import forge
print(forge.__version__)  # 0.5.0
```

## Docker

A Dockerfile is provided for reproducible builds:

```bash
docker build -t forge .
docker run --gpus all forge
```

## Troubleshooting

| Problem | Likely Cause | Solution |
|---------|-------------|----------|
| `CUDA not found` | CUDA Toolkit not installed or not in PATH | Install CUDA Toolkit 11.0+ and ensure `nvcc` is on `PATH` |
| `pybind11 not found` | Missing submodule | Run `git submodule update --init` or set `FETCHCONTENT_FETCH_ONE` |
| Slow CPU inference | AVX2 not detected | Check CPU supports AVX2; build on the target machine |
| Linking errors | CUDA architecture mismatch | Set `CMAKE_CUDA_ARCHITECTURES` to match your GPU |
