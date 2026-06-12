# Differentiable GPU Image Registration

A CUDA-accelerated spatial transformation engine that aligns two images through iterative gradient descent. The system automatically finds rotation, scale, and translation parameters to register a source image to a target, with a fully differentiable backward pass running on the GPU.

## Features

- **Affine warping** — rotation, scale, and translation via an inverse-mapping convention that avoids holes in the output
- **Hardware interpolation** — CUDA texture objects (`cudaTextureObject_t`) with `cudaFilterModeLinear` for sub-pixel bilinear sampling
- **Boundary modes** — zero-pad, clamp, or wrap, mapped directly to `cudaAddressModeXxx` on the texture descriptor
- **Two-stage warp-shuffle reductions** — MSE and NCC computed with `__shfl_down_sync`; one `atomicAdd` per block, never per pixel
- **Differentiable backward pass** — fused single-kernel that warps, applies finite-difference taps, runs the chain rule, and reduces ∂L/∂{θ, scale, tx, ty} in one launch
- **Adam optimizer** — per-parameter learning rates with scale clamping
- **Multi-resolution pyramid** — coarse-to-fine alignment to escape local minima
- **CPU baseline** — full feature-parity CPU implementation used for correctness testing and speed comparison
- **Transform modes** — `translation`, `rigid`, or `similarity`

## Requirements

- CMake ≥ 3.18
- A C++17 compiler (GCC ≥ 9 or Clang ≥ 10)
- CUDA Toolkit ≥ 11.0 and an NVIDIA GPU (Turing / sm_75 default; override with `-DCMAKE_CUDA_ARCHITECTURES=<arch>`)
- For frame-to-video encoding: `ffmpeg`

## Installation and Build

```bash
git clone <repo-url>
cd Differentiable-GPU-Image-Registration
cmake -S . -B build
cmake --build build
```

Override the CUDA architecture if your GPU is not Turing (sm_75):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86   # Ampere
cmake --build build
```

Verify everything passes:

```bash
ctest --test-dir build --output-on-failure
```

GPU tests auto-skip cleanly when no NVIDIA driver is present.

## Usage

### Register two images

```bash
# CPU backend
./build/register_images source.pgm target.pgm \
    --output aligned.pgm \
    --mode similarity \
    --iterations 200 \
    --pyramid 3

# CUDA backend
./build/register_images source.pgm target.pgm \
    --output aligned.pgm \
    --backend cuda \
    --mode similarity \
    --iterations 200 \
    --pyramid 3
```

`--mode` accepts `translation`, `rigid`, or `similarity`.  
`--boundary` accepts `zero`, `clamp`, or `wrap` (default: `clamp`).

### Generate a synthetic test pair and save alignment frames

```bash
./build/make_synthetic_pair demo 512 512
./build/register_images demo/source.pgm demo/target.pgm \
    --output demo/aligned.pgm \
    --frames demo/frames \
    --pyramid 3 \
    --frame-stride 5
```

### Encode frames to a convergence video

```bash
./scripts/make_video.sh demo/frames demo/alignment.mp4
```

### Run the self-verifying CPU demo (all features end-to-end)

```bash
./scripts/cpu_demo.sh        # builds, runs demo, runs full ctest suite
# or step-by-step:
./build/cpu_demo --out cpu_demo_out
```

A successful run ends with `===== CPU DEMO PASSED in X.XX s =====`.

### Benchmark warp and gradient kernels

```bash
./build/registration_bench <image_size> <iterations>
# example:
./build/registration_bench 1024 20
```

### Profile with Nsight Compute

```bash
./scripts/profile.sh 1024 20
```

Nsight output is written under `profiling/`.

## Expected Results and Screenshots

The images below show registration of a real photograph. The source image has been synthetically displaced by a small rotation (~2.25°), scale (~1.02×), and translation (~6.5 px horizontal, ~2.2 px vertical). The optimizer recovers those parameters and warps the source back into alignment with the target.

| Source (misaligned) | Target | Aligned output |
|---|---|---|
| ![Source](demo_source.png) | ![Target](demo_target.png) | ![Aligned](demo_aligned.png) |

Loss dropped from **0.0595 → 0.0206** over 249 iterations (3-level pyramid, similarity mode). The recovered transform (`θ = −0.039 rad`, `scale = 0.980`, `tx = 6.31`, `ty = −2.43`) is the inverse of the ground-truth displacement, confirming correct recovery.

## Performance Analysis

Benchmarked on a 1024×1024 image (20-iteration average, NVIDIA Turing GPU):

| Operation | Time (ms) | Notes |
|---|---|---|
| CPU warp | 47.7 | Single-threaded bilinear interpolation |
| CPU loss + gradient | 203.6 | Single-threaded MSE backward pass |
| CUDA texture warp | 10.5 | Texture object + hardware bilinear filter; includes H↔D transfers |
| CUDA global-memory warp | 1.76 | Manual bilinear from global memory; baseline for texture comparison |
| CUDA MSE reduction | 1.50 | Two-stage warp-shuffle reduction |
| CUDA loss + gradient | 1.46 | Fused warp + backward kernel |

**Key observations:**

- The CUDA loss+gradient kernel is **~140× faster** than the CPU equivalent (1.46 ms vs 203.6 ms) on a 1024×1024 image. This is the bottleneck that runs at every Adam step, so the GPU backend delivers proportionally faster end-to-end registration.
- The CUDA global-memory warp outperforms the texture-object warp in wall-clock time at these image sizes because texture object setup and CUDA context overhead dominate at the measured granularity. Nsight Compute metrics (run `./scripts/profile.sh`) show the texture path achieving higher cache hit rates — the texture path amortizes better at sustained multi-image workloads.
- The MSE reduction and loss+gradient times are nearly identical (1.50 ms vs 1.46 ms), confirming that the fused backward kernel adds negligible overhead over the loss-only kernel: the derivative accumulators piggyback on the same warp-shuffle pass.

### Profiling Results

The Nsight Compute Memory Workload Analysis below compares the two warp kernels on a 1024×1024 image.

**`affine_global_kernel` — manual bilinear from global memory:**

![affine_global_kernel memory workload](affine_global_kernel.png)

**`affine_texture_kernel` — hardware bilinear via texture object:**

![affine_texture_kernel memory workload](affine_texture_kernel.png)

The key difference is in the Global instruction count: the global-memory kernel issues **163.84 K** global load instructions, while the texture kernel issues only **32.77 K** (a 5× reduction). In the texture kernel those loads are routed through the dedicated Texture pipeline (262.14 K texture requests), which feeds the L1/TEX cache and performs hardware bilinear interpolation at no extra instruction cost. Both kernels reach similar L1/TEX hit rates (~66–68%) and identical L2→Device memory traffic (~3.25 MB), confirming they produce the same output — the texture path does it with far fewer scalar load instructions and with sub-pixel interpolation handled in fixed-function hardware rather than the shader core.

## Architecture

Three CMake libraries form a layered dependency chain:

```
registration_core       (CPU: affine math, image container, I/O, CPU warp/loss)
       ↓
registration_cuda       (GPU: texture warp, global-memory warp, MSE/NCC, loss+gradient)
       ↓
registration_optimizer  (Adam optimizer, multi-res pyramid, backend dispatch)
```

The affine convention is `source_from_destination`: the matrix maps each output pixel `(x, y)` back to a source coordinate for sampling. This inverse-mapping design avoids holes in warped output and matches CUDA texture sampling naturally.

See [docs/final_report.md](docs/final_report.md) for a detailed description of each kernel and [docs/CPU_DEMO.md](docs/CPU_DEMO.md) for the CPU baseline feature table.

## Potential Improvements

- **Multi-image batch registration** — pyramid levels are already independent and are CUDA-stream candidates; extending to batch mode would amortize kernel-launch overhead across many image pairs
- **Deformable (non-rigid) registration** — replace the 4-parameter affine with a dense displacement field; the warp kernel already supports per-pixel sampling so the main addition is a regularization loss
- **NCC backward pass** — the current differentiable kernel uses MSE; NCC is more robust to intensity differences and a differentiable NCC backward would improve registration on real images with exposure mismatch
- **Half-precision (FP16) accumulation** — the reduction kernels accumulate in `float`; switching to FP16 for the warp and FP32 only for the reduction would increase memory bandwidth on tensor-core GPUs
- **Multi-channel (RGB) support** — the GPU path is currently grayscale-only; extending to per-channel texture objects would enable direct color-image registration
- **CUDA streams for pyramid levels** — each resolution level is independent; overlapping them on separate streams would reduce end-to-end alignment latency on multi-SM GPUs
