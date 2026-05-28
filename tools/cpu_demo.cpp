// CS179 Week 3 CPU Demo — proof-of-concept and baseline for the GPU port.
//
// This demo is a self-verifying walkthrough of every CPU feature that the
// GPU pipeline will mirror. Each section prints a banner, exercises a stage,
// runs inline CHECK_* assertions, and carries an inline `GPU plan:` comment
// describing how that stage will be parallelized on CUDA. On success the
// program prints "===== CPU DEMO PASSED =====" and exits 0. Any assertion
// failure exits 1 with file:line context (see tests/test_common.hpp).

#include "registration/affine.hpp"
#include "registration/cpu_registration.hpp"
#include "registration/image.hpp"
#include "registration/image_io.hpp"
#include "registration/optimizer.hpp"

#include "test_common.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace registration;
namespace fs = std::filesystem;

namespace {

void banner(const std::string& title) {
    std::cout << "\n===== " << title << " =====\n";
}

void log_params(const char* label, const TransformParams& p) {
    std::cout << "  " << label
              << "  theta=" << std::fixed << std::setprecision(4) << p.theta
              << "  scale=" << std::setprecision(4) << p.scale
              << "  tx=" << std::setprecision(3) << p.tx
              << "  ty=" << std::setprecision(3) << p.ty << "\n";
}

std::string frame_name(const fs::path& directory, int frame) {
    std::ostringstream name;
    name << "frame_" << std::setw(5) << std::setfill('0') << frame << ".png";
    return (directory / name.str()).string();
}

int parse_cli(int argc, char** argv, fs::path& out_dir) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) {
                std::cerr << "--out requires a value\n";
                return 2;
            }
            out_dir = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: cpu_demo [--out DIR]\n"
                      << "  --out DIR   Output directory (default: cpu_demo_out)\n";
            return 1;
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            return 2;
        }
    }
    return 0;
}

// --------------------------------------------------------------------------
// Section 1: Affine math
// --------------------------------------------------------------------------
// GPU plan: TransformParams stays on the host. The 6-float matrix produced by
// source_from_destination is computed once per iteration on the host and
// uploaded via cudaMemcpyToSymbol into __constant__ memory; every CUDA thread
// then reads the same six floats through the constant-memory broadcast path.
// This keeps per-thread register pressure low and avoids per-thread reloads
// of the transform matrix from global memory.
void section_affine_math() {
    banner("[1/8] Affine math");

    {
        const auto [x, y] = Affine2D::identity().transform(4.0f, -2.0f);
        std::cout << "  identity(4,-2)        = (" << x << ", " << y << ")\n";
        CHECK_NEAR(x, 4.0f, 1.0e-6f);
        CHECK_NEAR(y, -2.0f, 1.0e-6f);
    }
    {
        const auto [x, y] = Affine2D::translation(3.0f, -5.0f).transform(2.0f, 8.0f);
        std::cout << "  translate(3,-5)(2,8)  = (" << x << ", " << y << ")\n";
        CHECK_NEAR(x, 5.0f, 1.0e-6f);
        CHECK_NEAR(y, 3.0f, 1.0e-6f);
    }
    {
        const Affine2D composed = Affine2D::translation(10.0f, 0.0f) * Affine2D::scale(2.0f, 3.0f);
        const auto [x, y] = composed.transform(4.0f, 2.0f);
        std::cout << "  T(10,0)*S(2,3)(4,2)   = (" << x << ", " << y << ")\n";
        CHECK_NEAR(x, 18.0f, 1.0e-6f);
        CHECK_NEAR(y, 6.0f, 1.0e-6f);
    }
    {
        const auto [x, y] = Affine2D::rotation(static_cast<float>(M_PI) / 2.0f).transform(1.0f, 0.0f);
        std::cout << "  R(pi/2)(1,0)          = (" << std::fixed << std::setprecision(4)
                  << x << ", " << y << ")\n";
        CHECK_NEAR(x, 0.0f, 1.0e-5f);
        CHECK_NEAR(y, 1.0f, 1.0e-5f);
    }
    {
        const Affine2D composed = Affine2D::translation(3.0f, -1.0f)
                                  * Affine2D::rotation(0.7f)
                                  * Affine2D::scale(1.5f, 0.5f);
        const Affine2D round_trip = composed * composed.inverse();
        std::cout << "  inverse * self        = identity (tol 1e-5)\n";
        CHECK_TRUE(nearly_equal(round_trip, Affine2D::identity(), 1.0e-5f));
    }
    {
        const TransformParams p{0.0f, 1.0f, 2.0f, -3.0f};
        const auto [x, y] = source_from_destination(p, 5, 7, 5, 7).transform(1.0f, 1.0f);
        std::cout << "  source_from_destination centering check (" << x << ", " << y << ")\n";
        CHECK_NEAR(x, 3.0f, 1.0e-5f);
        CHECK_NEAR(y, -2.0f, 1.0e-5f);
    }
}

// --------------------------------------------------------------------------
// Section 2: Bilinear warp + boundary modes
// --------------------------------------------------------------------------
// GPU plan: warp_affine_cpu becomes a CUDA kernel that launches one thread
// per destination pixel. The manual sample_bilinear() four-tap mix below
// collapses to a single tex2D() on a cudaTextureObject_t with
// cudaFilterModeLinear set, which uses the L1 texture cache and hardware
// bilinear interpolation. The Zero/Clamp/Wrap BoundaryMode enum maps
// 1:1 onto cudaAddressMode{Border, Clamp, Wrap} on the texture descriptor.
void section_warp_boundary_modes(const fs::path& out_dir) {
    banner("[2/8] Bilinear warp & boundary modes");

    // Hand-crafted 3x2 image with values 1..6 makes boundary semantics easy to assert.
    const Image image(3, 2, 1, std::vector<float>{1, 2, 3, 4, 5, 6});

    // Identity warp: MSE ~= 0, NCC ~= 1.
    {
        const Image warped = warp_affine_cpu(image, 3, 2, Affine2D::identity(), BoundaryMode::Clamp);
        const float mse = mse_cpu(image, warped);
        const float ncc = normalized_cross_correlation_cpu(image, warped);
        std::cout << "  identity warp:        mse=" << std::scientific << std::setprecision(2)
                  << mse << "  ncc=" << std::fixed << std::setprecision(6) << ncc << "\n";
        CHECK_NEAR(mse, 0.0f, 1.0e-6f);
        CHECK_NEAR(ncc, 1.0f, 1.0e-5f);
    }

    // Translation +1 on x with Zero boundary: rightmost column reads from outside -> 0.
    {
        const Image translated = warp_affine_cpu(
            image, 3, 2, Affine2D::translation(1.0f, 0.0f), BoundaryMode::Zero);
        std::cout << "  translate +1 zero:    out[2,0]=" << std::fixed << std::setprecision(3)
                  << translated.at(2, 0) << " (expected 0)\n";
        CHECK_NEAR(translated.at(2, 0), 0.0f, 1.0e-6f);
    }
    // Translation +8 on x with Clamp boundary: every column samples the rightmost source pixel.
    {
        const Image clamped = warp_affine_cpu(
            image, 3, 2, Affine2D::translation(8.0f, 0.0f), BoundaryMode::Clamp);
        std::cout << "  translate +8 clamp:   out[0,0]=" << clamped.at(0, 0)
                  << "  out[2,1]=" << clamped.at(2, 1) << "\n";
        CHECK_NEAR(clamped.at(0, 0), 3.0f, 1.0e-6f);
        CHECK_NEAR(clamped.at(2, 1), 6.0f, 1.0e-6f);
    }
    // Translation +3 on x with Wrap boundary: shifts entire row by 3 mod 3 -> identity.
    {
        const Image wrapped = warp_affine_cpu(
            image, 3, 2, Affine2D::translation(3.0f, 0.0f), BoundaryMode::Wrap);
        std::cout << "  translate +3 wrap:    out[0,0]=" << wrapped.at(0, 0)
                  << "  out[2,1]=" << wrapped.at(2, 1) << "\n";
        CHECK_NEAR(wrapped.at(0, 0), 1.0f, 1.0e-6f);
        CHECK_NEAR(wrapped.at(2, 1), 6.0f, 1.0e-6f);
    }

    // Write a visual sample of each mode on a 64x48 gradient.
    const Image gradient = make_gradient(64, 48);
    const TransformParams shift{0.0f, 1.0f, 12.0f, 8.0f};
    write_image(warp_affine_cpu(gradient, 64, 48, shift, BoundaryMode::Zero),
               out_dir / "section2_zero.png");
    write_image(warp_affine_cpu(gradient, 64, 48, shift, BoundaryMode::Clamp),
               out_dir / "section2_clamp.png");
    write_image(warp_affine_cpu(gradient, 64, 48, shift, BoundaryMode::Wrap),
               out_dir / "section2_wrap.png");
    std::cout << "  wrote section2_{zero,clamp,wrap}.png to " << out_dir.string() << "\n";
}

// --------------------------------------------------------------------------
// Section 3: MSE / NCC loss sanity
// --------------------------------------------------------------------------
// GPU plan: mse_cuda and normalized_cross_correlation_cuda use a two-stage
// warp-shuffle block reduction (__shfl_down_sync) that ends with one
// atomicAdd per block — never one atomicAdd per pixel. NCC is implemented
// as a single grid pass that fuses five reductions (sum_a, sum_b, sum_a^2,
// sum_b^2, sum_ab) and then computes mean / std on the host from those five
// scalars, avoiding a second device traversal.
void section_loss_sanity() {
    banner("[3/8] MSE / NCC sanity");

    const Image pattern = make_registration_pattern(96, 72);

    const Image identity_warp = warp_affine_cpu(
        pattern, 96, 72, TransformParams{}, BoundaryMode::Clamp);
    const float mse_identity = mse_cpu(pattern, identity_warp);
    const float ncc_identity = normalized_cross_correlation_cpu(pattern, identity_warp);
    std::cout << "  identity: mse=" << std::scientific << std::setprecision(2) << mse_identity
              << "  ncc=" << std::fixed << std::setprecision(7) << ncc_identity << "\n";
    CHECK_NEAR(mse_identity, 0.0f, 1.0e-6f);
    CHECK_NEAR(ncc_identity, 1.0f, 1.0e-5f);

    const Image shifted = warp_affine_cpu(
        pattern, 96, 72, TransformParams{0.0f, 1.0f, 1.0f, 0.0f}, BoundaryMode::Clamp);
    const float mse_shifted = mse_cpu(pattern, shifted);
    const float ncc_shifted = normalized_cross_correlation_cpu(pattern, shifted);
    std::cout << "  tx=+1.0:  mse=" << std::scientific << std::setprecision(2) << mse_shifted
              << "  ncc=" << std::fixed << std::setprecision(4) << ncc_shifted << "\n";
    CHECK_TRUE(mse_shifted > 1.0e-5f);

    // NCC on two constant images is undefined (std = 0) and must throw.
    const Image constant_a(16, 16, 1, 0.5f);
    const Image constant_b(16, 16, 1, 0.5f);
    CHECK_THROWS(normalized_cross_correlation_cpu(constant_a, constant_b));
    std::cout << "  NCC correctly rejects constant images\n";
}

// --------------------------------------------------------------------------
// Section 4: Analytic gradient vs central finite-difference parity
// --------------------------------------------------------------------------
// GPU plan: loss_gradient_cuda fuses, in a single kernel, (a) the per-pixel
// warp, (b) the image derivative finite-difference taps (4 extra tex2D
// calls served from the same cudaTextureObject_t), and (c) a five-way
// warp-shuffle reduction for {loss, dL/dtheta, dL/dscale, dL/dtx, dL/dty}.
// The grid emits one atomicAdd per block per accumulator — five total per
// block — and never touches global memory in the inner loop.
void section_gradient_check() {
    banner("[4/8] Gradient parity (analytic vs central FD)");

    const Image src = make_registration_pattern(48, 40);
    const TransformParams probe{0.02f, 1.0f, 0.6f, -0.4f};
    const Image tgt = warp_affine_cpu(
        src, 48, 40, TransformParams{0.05f, 1.0f, 1.5f, -0.75f}, BoundaryMode::Clamp);

    const LossGradient analytic = loss_gradient_cpu(src, tgt, probe, BoundaryMode::Clamp);

    // probe_fd is the mutable working copy: central_diff perturbs one of its
    // members in place, calls loss_at(probe_fd), then restores. This works
    // because each `field` reference passed in below aliases the same
    // probe_fd struct that loss_at reads from.
    TransformParams probe_fd = probe;
    auto loss_at = [&](const TransformParams& p) -> double {
        const Image warped = warp_affine_cpu(src, 48, 40, p, BoundaryMode::Clamp);
        return static_cast<double>(mse_cpu(warped, tgt));
    };
    auto central_diff = [&](float& field, float h) -> double {
        const float original = field;
        field = original + h;
        const double plus = loss_at(probe_fd);
        field = original - h;
        const double minus = loss_at(probe_fd);
        field = original;
        return (plus - minus) / (2.0 * static_cast<double>(h));
    };

    auto check_grad = [&](const char* name, double analytic_v, double fd_v) {
        const double abs_err = std::fabs(analytic_v - fd_v);
        const double rel_err = (std::fabs(fd_v) > 1.0e-12)
                               ? (abs_err / std::fabs(fd_v))
                               : abs_err;
        std::cout << "  dL/d" << name
                  << "  analytic=" << std::scientific << std::setprecision(3) << analytic_v
                  << "  fd=" << std::setprecision(3) << fd_v
                  << "  rel=" << std::fixed << std::setprecision(2) << (rel_err * 100.0) << "%\n";
        // Loose tolerance: FD itself has O(h^2) truncation + float roundoff.
        CHECK_TRUE(rel_err < 0.10 || abs_err < 1.0e-4);
    };

    check_grad("theta ", static_cast<double>(analytic.gradient.theta),
               central_diff(probe_fd.theta, 1.0e-3f));
    check_grad("scale ", static_cast<double>(analytic.gradient.scale),
               central_diff(probe_fd.scale, 1.0e-3f));
    check_grad("tx    ", static_cast<double>(analytic.gradient.tx),
               central_diff(probe_fd.tx, 1.0e-2f));
    check_grad("ty    ", static_cast<double>(analytic.gradient.ty),
               central_diff(probe_fd.ty, 1.0e-2f));
}

// --------------------------------------------------------------------------
// Section 5: Adam recovery, translation-only
// --------------------------------------------------------------------------
// GPU plan: each Adam step on the GPU stays mostly host-driven — only the
// 4-float gradient + scalar loss comes back per iteration. The source and
// target images are uploaded once into device memory at the start of
// align_images and reused across iterations, so the only per-step traffic
// is the 20-byte LossGradient struct. The kernel handles the heavy work.
void section_adam_translation() {
    banner("[5/8] Adam recovery (translation only)");

    const Image src = make_registration_pattern(48, 40);
    const TransformParams truth{0.0f, 1.0f, 2.25f, -1.50f};
    const Image tgt = warp_affine_cpu(src, 48, 40, truth, BoundaryMode::Clamp);

    OptimizerOptions options;
    options.max_iterations = 120;
    options.pyramid_levels = 2;
    options.optimize_rotation = false;
    options.optimize_scale = false;
    options.learning_rate_translation = 0.35f;
    options.tolerance = 1.0e-9f;

    const RegistrationResult result =
        align_images(src, tgt, TransformParams{}, options);

    std::cout << "  initial_loss=" << std::scientific << std::setprecision(2) << result.initial_loss
              << "  truth(tx,ty)=(" << std::fixed << std::setprecision(2) << truth.tx
              << ", " << truth.ty << ")\n";
    std::cout << "  final_loss="   << std::scientific << std::setprecision(2) << result.final_loss
              << "  recovered(tx,ty)=(" << std::fixed << std::setprecision(2) << result.params.tx
              << ", " << result.params.ty << ")  iters=" << result.iterations << "\n";

    CHECK_TRUE(result.final_loss < result.initial_loss * 0.10f);
    CHECK_NEAR(result.params.tx, truth.tx, 0.35f);
    CHECK_NEAR(result.params.ty, truth.ty, 0.35f);
    CHECK_TRUE(result.iterations > 0);
    CHECK_TRUE(result.aligned.same_shape(tgt));
}

// --------------------------------------------------------------------------
// Section 6: Adam recovery across all three transform modes
// --------------------------------------------------------------------------
// GPU plan: the optimize_translation / _rotation / _scale flags only mask
// which parameter slots the host updates each step. The gradient kernel
// always emits all four partials (no branching to skip parameters), which
// avoids warp divergence inside the kernel and costs nothing because the
// 4-way reduction is already fused with the loss reduction.
void section_adam_modes() {
    banner("[6/8] Adam recovery across modes");

    const Image src = make_registration_pattern(160, 128);

    // Each mode is tested with a truth that exercises exactly its capability.
    // A translation-only optimizer cannot fully match a rotated target, so it
    // gets a translation-only truth; rigid gets rotation+translation;
    // similarity gets rotation+scale+translation.
    auto run_mode = [&](const char* label,
                         const TransformParams& truth,
                         bool opt_rot,
                         bool opt_scale,
                         int max_iters) -> RegistrationResult {
        const Image tgt = warp_affine_cpu(src, 160, 128, truth, BoundaryMode::Clamp);

        OptimizerOptions options;
        options.max_iterations = max_iters;
        options.pyramid_levels = 3;
        options.optimize_translation = true;
        options.optimize_rotation = opt_rot;
        options.optimize_scale = opt_scale;
        options.learning_rate_translation = 0.8f;
        options.learning_rate_theta = 0.01f;
        options.learning_rate_scale = 0.01f;
        options.tolerance = 1.0e-9f;

        const RegistrationResult result = align_images(src, tgt, TransformParams{}, options);
        std::cout << "  " << label << ": init=" << std::scientific << std::setprecision(2)
                  << result.initial_loss << "  final=" << result.final_loss
                  << std::fixed << std::setprecision(3)
                  << "  theta=" << result.params.theta
                  << "  scale=" << result.params.scale
                  << "  tx=" << result.params.tx
                  << "  ty=" << result.params.ty << "\n";
        return result;
    };

    const TransformParams t_truth{0.00f, 1.00f, 8.0f, -5.0f};
    std::cout << "  truth (translation): theta=0.000 scale=1.000 tx=8.0 ty=-5.0\n";
    const RegistrationResult translation = run_mode("translation", t_truth, false, false, 200);
    CHECK_TRUE(translation.final_loss < translation.initial_loss * 0.10f);
    CHECK_NEAR(translation.params.tx, t_truth.tx, 0.6f);
    CHECK_NEAR(translation.params.ty, t_truth.ty, 0.6f);

    const TransformParams r_truth{0.08f, 1.00f, 8.0f, -5.0f};
    std::cout << "  truth (rigid):       theta=0.080 scale=1.000 tx=8.0 ty=-5.0\n";
    const RegistrationResult rigid = run_mode("rigid      ", r_truth, true, false, 300);
    CHECK_TRUE(rigid.final_loss < rigid.initial_loss * 0.10f);
    CHECK_NEAR(rigid.params.theta, r_truth.theta, 0.03f);
    CHECK_NEAR(rigid.params.tx, r_truth.tx, 0.8f);
    CHECK_NEAR(rigid.params.ty, r_truth.ty, 0.8f);

    const TransformParams s_truth{0.08f, 1.05f, 8.0f, -5.0f};
    std::cout << "  truth (similarity):  theta=0.080 scale=1.050 tx=8.0 ty=-5.0\n";
    const RegistrationResult similarity = run_mode("similarity ", s_truth, true, true, 300);
    CHECK_TRUE(similarity.final_loss < similarity.initial_loss * 0.10f);
    CHECK_NEAR(similarity.params.theta, s_truth.theta, 0.03f);
    CHECK_NEAR(similarity.params.scale, s_truth.scale, 0.05f);
    CHECK_NEAR(similarity.params.tx, s_truth.tx, 0.8f);
    CHECK_NEAR(similarity.params.ty, s_truth.ty, 0.8f);
}

// --------------------------------------------------------------------------
// Section 7: Multi-resolution pyramid rescue
// --------------------------------------------------------------------------
// GPU plan: each pyramid level is an independent CUDA-stream candidate.
// The per-level downsample kernel is a stencil: one thread per output pixel
// reads four neighboring source samples that coalesce nicely in 2x2 tiles.
// Carrying parameters across pyramid levels stays on the host — just one
// 16-byte transfer per level boundary, negligible compared to one full
// optimization pass.
void section_pyramid_rescue() {
    banner("[7/8] Multi-resolution pyramid rescue");

    // Translation chosen to comfortably exceed single-level descent radius
    // (Adam with lr=0.8 reliably handles ~5 px in 250 iters on this pattern),
    // but small enough that 3-level pyramid (~4x downsample => ~2.5 px at
    // coarsest) lands inside the convex basin of the true minimum and
    // refines cleanly toward it.
    const Image src = make_registration_pattern(160, 128);
    const TransformParams truth{0.0f, 1.0f, 10.0f, -7.0f};
    const Image tgt = warp_affine_cpu(src, 160, 128, truth, BoundaryMode::Clamp);

    log_params("truth ", truth);

    OptimizerOptions baseline;
    baseline.max_iterations = 250;
    baseline.optimize_rotation = false;
    baseline.optimize_scale = false;
    baseline.learning_rate_translation = 0.8f;
    baseline.tolerance = 1.0e-9f;

    OptimizerOptions single = baseline;
    single.pyramid_levels = 1;
    const RegistrationResult single_result = align_images(src, tgt, TransformParams{}, single);
    std::cout << "  single-level: init=" << std::scientific << std::setprecision(2)
              << single_result.initial_loss << "  final=" << single_result.final_loss
              << "  ratio=" << std::fixed << std::setprecision(3)
              << (single_result.final_loss / single_result.initial_loss)
              << "  recovered tx=" << std::setprecision(2)
              << single_result.params.tx << " ty=" << single_result.params.ty << "\n";

    OptimizerOptions pyramid = baseline;
    pyramid.pyramid_levels = 3;
    const RegistrationResult pyramid_result = align_images(src, tgt, TransformParams{}, pyramid);
    std::cout << "  3-level pyr:  init=" << std::scientific << std::setprecision(2)
              << pyramid_result.initial_loss << "  final=" << pyramid_result.final_loss
              << "  ratio=" << std::fixed << std::setprecision(3)
              << (pyramid_result.final_loss / pyramid_result.initial_loss)
              << "  recovered tx=" << std::setprecision(2)
              << pyramid_result.params.tx << " ty=" << pyramid_result.params.ty << "\n";

    // Pyramid must drive loss down sharply and recover the correct params.
    CHECK_TRUE(pyramid_result.final_loss < pyramid_result.initial_loss * 0.10f);
    CHECK_NEAR(pyramid_result.params.tx, truth.tx, 0.6f);
    CHECK_NEAR(pyramid_result.params.ty, truth.ty, 0.6f);
    // Pyramid must be substantially better than single-level (the whole point
    // of coarse-to-fine on large initial misalignments).
    CHECK_TRUE(pyramid_result.final_loss < single_result.final_loss * 0.50f);
    std::cout << "  pyramid is " << std::fixed << std::setprecision(1)
              << (single_result.final_loss / pyramid_result.final_loss)
              << "x better than single-level on this misalignment\n";
}

// --------------------------------------------------------------------------
// Section 8: Frame export for MP4
// --------------------------------------------------------------------------
// GPU plan: in the device-resident pipeline, the IterationCallback runs only
// every Nth step (callback_interval), so the only device->host transfer
// during optimization is one full-resolution warped image per callback hit.
// Between callbacks, source/target/parameters all live on the device. File
// I/O (PNG/PGM) remains on the host because libpng is not parallelizable.
void section_export_frames(const fs::path& out_dir) {
    banner("[8/8] Frame export for MP4");

    const fs::path frames_dir = out_dir / "frames";
    fs::create_directories(frames_dir);

    const Image src = make_registration_pattern(160, 128);
    const TransformParams truth{0.08f, 1.0f, 8.0f, -5.0f};
    const Image tgt = warp_affine_cpu(src, 160, 128, truth, BoundaryMode::Clamp);

    write_image(src, out_dir / "source.png");
    write_image(tgt, out_dir / "target.png");

    OptimizerOptions options;
    options.max_iterations = 200;
    options.pyramid_levels = 3;
    options.optimize_translation = true;
    options.optimize_rotation = true;
    options.optimize_scale = true;
    options.learning_rate_translation = 0.8f;
    options.learning_rate_theta = 0.01f;
    options.learning_rate_scale = 0.01f;
    options.tolerance = 1.0e-9f;
    options.callback_interval = 4;

    int frame_index = 0;
    // The callback's `aligned` arrives at the current pyramid level's
    // resolution (see optimizer.cpp align_images()). ffmpeg's frame pattern
    // requires constant frame size, so always re-warp at full target
    // resolution for the video. The extra CPU warp per kept frame is cheap.
    IterationCallback callback = [&](const IterationRecord& record, const Image& /*aligned*/) {
        const Image full = warp_affine_cpu(
            src, tgt.width, tgt.height, record.params, BoundaryMode::Clamp);
        write_image(full, frame_name(frames_dir, frame_index++));
    };

    const RegistrationResult result = align_images(src, tgt, TransformParams{}, options, callback);

    std::cout << "  frames dir: " << frames_dir.string() << "\n";
    std::cout << "  callback_interval=" << options.callback_interval
              << "  pyramid=" << options.pyramid_levels
              << "  iters=" << result.iterations << "\n";
    std::cout << "  wrote " << frame_index << " frames\n";
    std::cout << "  final loss=" << std::scientific << std::setprecision(2) << result.final_loss
              << std::fixed << std::setprecision(3)
              << "  theta=" << result.params.theta
              << "  scale=" << result.params.scale
              << "  tx=" << result.params.tx
              << "  ty=" << result.params.ty << "\n";

    CHECK_TRUE(frame_index > 0);
    CHECK_TRUE(fs::exists(frames_dir / "frame_00000.png"));
    CHECK_TRUE(result.final_loss < result.initial_loss * 0.10f);
}

}  // namespace

int main(int argc, char** argv) {
    fs::path out_dir = "cpu_demo_out";
    const int parse_status = parse_cli(argc, argv, out_dir);
    if (parse_status != 0) {
        return parse_status == 1 ? 0 : 2;
    }

    try {
        fs::create_directories(out_dir);
        const auto t0 = std::chrono::steady_clock::now();

        section_affine_math();
        section_warp_boundary_modes(out_dir);
        section_loss_sanity();
        section_gradient_check();
        section_adam_translation();
        section_adam_modes();
        section_pyramid_rescue();
        section_export_frames(out_dir);

        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "\n===== CPU DEMO PASSED in " << std::fixed
                  << std::setprecision(2) << secs << " s =====\n";
    } catch (const std::exception& err) {
        std::cerr << "\nCPU DEMO FAILED: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
