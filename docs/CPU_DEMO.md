# CPU Demo — CS179 Week 3 Checkpoint

## 1. Purpose

This is the CS179 Week 3 graded checkpoint deliverable (due 2026-05-27). It is the
proof-of-concept and baseline that gates the GPU port: every CPU stage exercised
here has a corresponding CUDA implementation that must match it numerically. The
demo is a single self-verifying binary, [tools/cpu_demo.cpp](../tools/cpu_demo.cpp),
that walks through every feature end-to-end, asserts correctness inline with the
same `CHECK_*` macros used by the formal test suite ([tests/test_common.hpp](../tests/test_common.hpp)),
prints quantitative thresholds for each stage, and writes a sequence of frames
that ffmpeg can encode into a video of the optimizer visually converging.

If the demo prints `===== CPU DEMO PASSED =====` and exits 0, every CPU feature
is functioning within tolerance; if any assertion fails, the binary exits 1 with
`file:line` context and `ctest` surfaces the regression.

---

## 2. All features planned for the GPU version *(requirement #1)*

Every entry in this table is exercised by the demo. The right-hand column lists
the CUDA construct that will replace the CPU implementation in the device port
(several are already implemented in [src/gpu_registration.cu](../src/gpu_registration.cu)).

| Feature | CPU symbol (file) | Demo section | GPU implementation |
|---|---|---|---|
| Affine transform composition | `Affine2D::operator*` ([src/affine.cpp](../src/affine.cpp)) | §1 | Host-side; matrix uploaded via `cudaMemcpyToSymbol` to `__constant__` memory |
| Centered transform | `source_from_destination` ([src/affine.cpp](../src/affine.cpp)) | §1 | Same; one 6-float upload per Adam step |
| Bilinear sampling | `sample_bilinear` ([src/image.cpp](../src/image.cpp)) | §2 | `tex2D()` on a `cudaTextureObject_t` + `cudaFilterModeLinear` |
| Boundary modes (Zero / Clamp / Wrap) | `BoundaryMode` ([include/registration/image.hpp](../include/registration/image.hpp)) | §2 | `cudaAddressMode{Border, Clamp, Wrap}` on texture descriptor |
| Affine warp | `warp_affine_cpu` ([src/cpu_registration.cpp](../src/cpu_registration.cpp)) | §2, 5–8 | `affine_texture_kernel` ([src/gpu_registration.cu](../src/gpu_registration.cu)) — one CUDA thread per output pixel |
| Global-memory warp baseline | (CPU only via `sample_bilinear`) | §2 | `affine_global_kernel` (no texture) for profiling comparison |
| MSE loss | `mse_cpu` ([src/cpu_registration.cpp](../src/cpu_registration.cpp)) | §3 | `mse_cuda` — two-stage warp-shuffle reduction with `__shfl_down_sync`, one `atomicAdd` per block |
| NCC loss | `normalized_cross_correlation_cpu` ([src/cpu_registration.cpp](../src/cpu_registration.cpp)) | §3 | `ncc_cuda` — five reductions (`sum_a`, `sum_b`, `sum_a²`, `sum_b²`, `sum_ab`) fused into one grid pass |
| Differentiable backward (per-pixel ∂L/∂{θ, s, tx, ty}) | `loss_gradient_cpu` ([src/optimizer.cpp](../src/optimizer.cpp)) | §4 | `loss_gradient_cuda` — fused kernel: warp + image-derivative tex2D taps + 5-way warp-shuffle reduction |
| Adam optimizer | `apply_update` ([src/optimizer.cpp](../src/optimizer.cpp)) | §5, 6 | Host-driven; 4 scalars per step + per-param learning rates + scale clamping |
| Transform modes (translation / rigid / similarity) | `optimize_*` flags in [OptimizerOptions](../include/registration/optimizer.hpp) | §6 | Host-side flag masking; kernel always emits 4 partials → no warp divergence |
| Multi-resolution pyramid | `build_pyramid` + outer loop of `align_images` ([src/optimizer.cpp](../src/optimizer.cpp)) | §7 | Per-level downsample = stencil kernel (1 thread per output pixel, 4-tap read); levels independent → CUDA-stream candidates |
| Iteration callback / frame export | `IterationCallback` ([include/registration/optimizer.hpp](../include/registration/optimizer.hpp)) | §8 | Device→host copy only on callback hits; intervening iterations stay fully on-device |
| PGM / PPM I/O | `read_pnm` / `write_pnm` ([src/image_io.cpp](../src/image_io.cpp)) | §2, 8 | Host-only (libpng / file I/O is not parallelizable) |

---

## 3. Comments explaining parallelization strategy *(requirement #2)*

Two places hold the parallelization commentary, mirroring the same content so a
reader hitting either the demo or the library learns the same story:

1. **Inline `// GPU plan:` comment blocks above each function** in the CPU
   source files:
   - [src/cpu_registration.cpp](../src/cpu_registration.cpp) — `warp_affine_cpu`, `mse_cpu`, `normalized_cross_correlation_cpu`
   - [src/optimizer.cpp](../src/optimizer.cpp) — `build_pyramid`, `apply_update` (Adam step), `loss_gradient_cpu`, `align_images` (pyramid loop)
   - [src/image.cpp](../src/image.cpp) — `sample_bilinear`
   - [src/affine.cpp](../src/affine.cpp) — `source_from_destination`
2. **Inline comments next to each section** in [tools/cpu_demo.cpp](../tools/cpu_demo.cpp).
3. **This document**, consolidated by topic below.

### Warp kernel (sections 2, 5–8)
One CUDA thread per destination pixel. The manual `sample_bilinear` four-tap
mix on the CPU collapses to a single `tex2D()` call on a `cudaTextureObject_t`
configured with `cudaFilterModeLinear`, served by the L1 texture cache (hardware
bilinear interpolation). The Zero / Clamp / Wrap `BoundaryMode` enum maps 1:1
onto `cudaAddressMode{Border, Clamp, Wrap}` on the texture descriptor — no
branching in the kernel.

### Reductions (sections 3, 4)
Two-stage warp-shuffle block reduction (`__shfl_down_sync`) ending with one
`atomicAdd` per block — never one per pixel. MSE needs one accumulator. NCC
fuses five accumulators (sums + sum-of-squares + cross-product) into a single
grid pass; the mean / std math runs on the host from the five scalars without a
second device traversal.

### Differentiable backward (section 4)
A single fused kernel does, per pixel: the warp `tex2D`, four extra `tex2D` calls
for the image derivatives (finite-difference taps), the chain-rule arithmetic
that produces the four parameter partials, and contribution to a 5-way warp-
shuffle reduction. The whole backward pass is one kernel launch per Adam step
regardless of image size, returning a 5-float `LossGradient` to the host.

### Multi-resolution pyramid (section 7)
The pyramid is built once before the outer loop and lives in device memory
across all subsequent iterations. Each `downsample_half` step is a stencil
kernel (one thread per output pixel, 4-tap read from 2×2 source tile). Pyramid
levels are independent of one another, so they are CUDA-stream candidates if
multi-image batches are added later. Carrying parameters across levels stays on
the host — one 16-byte transfer per level boundary, negligible.

### Adam updates (sections 5, 6)
The 4-scalar update runs on the host. A kernel launch would cost more than it
saves at 4 parameters. The `optimize_translation` / `optimize_rotation` /
`optimize_scale` flags mask which slots get updated; the gradient kernel always
emits all four partials, so masking on the host avoids warp divergence inside
the kernel.

### Frame export (section 8)
The `IterationCallback` fires only every `callback_interval` steps, so the
optimization loop is fully on-device between callbacks. On callback hits, the
warped image is copied device→host and written to disk on the CPU (libpng is
not parallelizable).

---

## 4. Test cases and verification methods *(requirement #3)*

### 4.1 Inline assertions inside the demo

Every section runs `CHECK_*` macros from [tests/test_common.hpp](../tests/test_common.hpp).
Any failure calls `std::exit(1)` with `file:line` context. The thresholds are:

| Section | Assertion |
|---|---|
| §1 Affine math | All transform results within `1e-5` of analytical answer; `inverse * self ≈ identity` within `1e-5` tolerance |
| §2 Warp + boundary | Identity warp MSE within `1e-6` of 0; identity NCC within `1e-5` of 1; Zero / Clamp / Wrap each verified by direct pixel lookup |
| §3 MSE / NCC sanity | Identity MSE within `1e-6` of 0; identity NCC within `1e-5` of 1; tiny shift produces MSE > `1e-5`; NCC on constant images throws |
| §4 Gradient parity | For each of `{θ, scale, tx, ty}`: analytic gradient vs central finite-difference within 10% relative error or `1e-4` absolute |
| §5 Adam translation-only | Final loss < 10% of initial; recovered `tx` / `ty` within 0.35 px of truth; `iterations > 0`; aligned image has target shape |
| §6 Adam, all three modes | Each mode reduces loss to < 10% of initial; rigid recovers `θ` within 0.03 rad; similarity recovers `scale` within 0.05 |
| §7 Pyramid rescue | Pyramid drives loss to < 10% of initial; pyramid `tx` / `ty` within 0.6 px of truth; pyramid final loss < 50% of single-level final loss (pyramid is meaningfully better) |
| §8 Frame export | ≥ 1 frame written; `frame_00000.pgm` exists on disk; final loss < 10% of initial |

### 4.2 Formal test suite (ctest)

The demo is registered as a ctest in [CMakeLists.txt](../CMakeLists.txt), so the
grader can verify with a single command:

```bash
ctest --test-dir build --output-on-failure
```

The full suite covers the library symbols the demo depends on:

| Test | Validates |
|---|---|
| [test_affine.cpp](../tests/test_affine.cpp) | Affine math correctness within `1e-6` |
| [test_image.cpp](../tests/test_image.cpp) | Image container + bilinear sampling + all three boundary modes |
| [test_cpu_baseline.cpp](../tests/test_cpu_baseline.cpp) | CPU warp + MSE + NCC behavior |
| [test_image_io.cpp](../tests/test_image_io.cpp) | PNM round-trip within `1/255` quantization |
| [test_optimizer.cpp](../tests/test_optimizer.cpp) | E2E synthetic registration recovery |
| [test_gpu_warp.cpp](../tests/test_gpu_warp.cpp) | CPU↔GPU warp parity (MSE within `1e-5`) — enforces the GPU port's correctness against the CPU baseline shown here |
| [test_gpu_loss_gradient.cpp](../tests/test_gpu_loss_gradient.cpp) | CPU↔GPU loss + gradient parity per component |
| **cpu_demo** *(this deliverable)* | All of the above, exercised end-to-end with per-section thresholds |

### 4.3 Visual verification

`cpu_demo_out/cpu_demo.mp4` shows the optimizer converging from the initial
identity transform toward the truth transform. If the optimizer diverged, this
video would visibly oscillate. PGM snapshots of the boundary-mode tests
(`cpu_demo_out/section2_{zero,clamp,wrap}.pgm`) and the source / target images
are also written for direct inspection.

### 4.4 Exit-code semantics

| Code | Meaning |
|---|---|
| 0 | Every section passed |
| 1 | An assertion failed or a runtime error was thrown (full message + `file:line` on stderr) |
| 2 | Bad CLI arguments |

---

## 5. Clear running instructions *(requirement #4)*

### 5.1 One command

```bash
chmod +x scripts/cpu_demo.sh
./scripts/cpu_demo.sh
```

The script configures CMake, builds every target, runs the demo, runs the full
ctest suite, and (if `ffmpeg` is on `PATH`) encodes the captured frames to MP4
via [scripts/make_video.sh](../scripts/make_video.sh).

### 5.2 Step-by-step

```bash
# Configure + build
cmake -S . -B build
cmake --build build --target cpu_demo

# Run the demo (writes to cpu_demo_out/)
./build/cpu_demo --out cpu_demo_out

# Run the full test suite
ctest --test-dir build --output-on-failure

# Encode the alignment frames to MP4 (requires ffmpeg)
./scripts/make_video.sh cpu_demo_out/frames cpu_demo_out/cpu_demo.mp4 12 6
```

### 5.3 Expected outputs

On a successful run, the console ends with:

```
===== CPU DEMO PASSED in X.XX s =====
```

…and the following artifacts appear under `cpu_demo_out/`:

| Path | Contents |
|---|---|
| `cpu_demo_out/section2_zero.pgm` | Gradient warped with `BoundaryMode::Zero` |
| `cpu_demo_out/section2_clamp.pgm` | Gradient warped with `BoundaryMode::Clamp` |
| `cpu_demo_out/section2_wrap.pgm` | Gradient warped with `BoundaryMode::Wrap` |
| `cpu_demo_out/source.pgm` | The synthetic source image used in §8 |
| `cpu_demo_out/target.pgm` | The warped target the optimizer must recover |
| `cpu_demo_out/frames/frame_*.pgm` | One per recorded iteration (callback_interval = 4) |
| `cpu_demo_out/cpu_demo.mp4` | Animation of optimizer convergence (if ffmpeg present) |

---

## 6. Files touched by this deliverable

| Path | Action | Role |
|---|---|---|
| [tools/cpu_demo.cpp](../tools/cpu_demo.cpp) | new | Self-verifying 8-section demo binary |
| [scripts/cpu_demo.sh](../scripts/cpu_demo.sh) | new | One-command runner |
| [docs/CPU_DEMO.md](CPU_DEMO.md) | new | This document |
| [CMakeLists.txt](../CMakeLists.txt) | edited | Builds `cpu_demo`, registers it as a ctest |
| [src/cpu_registration.cpp](../src/cpu_registration.cpp) | edited | Added `// GPU plan:` comment blocks (no logic changes) |
| [src/optimizer.cpp](../src/optimizer.cpp) | edited | Added `// GPU plan:` comment blocks (no logic changes) |
| [src/image.cpp](../src/image.cpp) | edited | Added `// GPU plan:` comment block (no logic changes) |
| [src/affine.cpp](../src/affine.cpp) | edited | Added `// GPU plan:` comment block (no logic changes) |
