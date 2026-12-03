#pragma once

#include "ozaki/types.hpp"

#include <cstddef>
#include <cstdint>

#ifdef OZAKI_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ozaki {

enum class BoundaryMode : int {
    ZeroPad = 0, // Out-of-bounds samples treated as 0.0
    Clamp = 1,   // Out-of-bounds samples clamped to nearest edge element
    Valid = 2    // Only windows/stencils completely inside input bounds (output shrinks)
};

enum class ScanAccuracy : int {
    StandardFp64 = 0, // Fast streaming FP64 scan
    Exact128 = 1      // Shared-exponent 128-bit exact integer scan (immune to cancellation!)
};

enum class StencilMode : int {
    NativeFp64 = 0,    // Standard shared-memory tiled FP64 stencil
    Int32Emulated = 1, // Shared-exponent 2-limb 27-bit INT32 Karatsuba emulated FP64 (~1e-16 accuracy)
    DoubleFloat = 2    // Pure FP32 Error-Free Transformation double-float stencil (~1e-14 accuracy, fastest on 1:64 GPUs!)
};

// =============================================================================
// Portable C++17 CPU Reference API
// =============================================================================

// 1D prefix-sum (inclusive or exclusive)
Status prefix_sum_1d(
    const double* in,
    double* out,
    size_t n,
    bool inclusive = true,
    ScanAccuracy accuracy = ScanAccuracy::Exact128);

// Batched row-wise prefix-sum (batch rows, each of length len, contiguous row-major)
Status batched_prefix_sum(
    const double* in,
    double* out,
    size_t batch,
    size_t len,
    bool inclusive = true,
    ScanAccuracy accuracy = ScanAccuracy::Exact128);

// 1D / Batched moving average along each row of length `len`.
// - If `causal == true`: averages [i - radius .. i] (window size = radius + 1).
//   If `guard_radius > 0`, excludes [i - guard_radius + 1 .. i] (or centered around i).
// - If `causal == false` (centered): averages [i - radius .. i + radius] excluding
//   [i - guard_radius .. i + guard_radius] when guard_radius > 0 (must have guard_radius < radius).
// - Under BoundaryMode::Valid, output length per row is:
//     causal:   len - radius
//     centered: len - 2 * radius
//   Under ZeroPad / Clamp, output length per row is `len`.
Status moving_average_1d(
    const double* in,
    double* out,
    size_t batch,
    size_t len,
    size_t radius,
    size_t guard_radius = 0,
    bool causal = false,
    BoundaryMode boundary = BoundaryMode::ZeroPad,
    ScanAccuracy accuracy = ScanAccuracy::Exact128);

// Batched 2D inclusive prefix-sum (summed-area table) on `batch` contiguous H x W planes:
//   out[b, y, x] = sum_{r=0..y} sum_{c=0..x} in[b, r, c]
Status batched_prefix_sum_2d(
    const double* in,
    double* out,
    size_t batch,
    size_t H,
    size_t W,
    ScanAccuracy accuracy = ScanAccuracy::Exact128);

// Batched 2D moving average on `batch` contiguous H x W planes (O(1)/cell via 2D prefix-sum).
// Averages [y - radius_y .. y + radius_y] x [x - radius_x .. x + radius_x], optionally
// excluding an inner guard box [y - guard_y .. y + guard_y] x [x - guard_x .. x + guard_x].
// - guard_y < 0 && guard_x < 0 : no guard exclusion (default)
// - guard_y == 0 && guard_x == 0: excludes the single 1x1 center cell (y, x)
// - guard_y >= 0 || guard_x >= 0: excludes (2*gy + 1) x (2*gx + 1) centered box (negative axis treated as 0)
// Under BoundaryMode::Valid, output shape is [batch, H - 2*radius_y, W - 2*radius_x].
Status moving_average_2d(
    const double* in,
    double* out,
    size_t batch,
    size_t H,
    size_t W,
    size_t radius_y,
    size_t radius_x,
    int guard_y = -1,
    int guard_x = -1,
    BoundaryMode boundary = BoundaryMode::ZeroPad,
    ScanAccuracy accuracy = ScanAccuracy::Exact128);

// 1D / Batched general weighted stencil along each row of length `len`.
// `weights` has odd length `kernel_size = 2 * R + 1` (centered at index R).
// Under BoundaryMode::Valid, output length per row is `len - kernel_size + 1`.
Status stencil_1d(
    const double* in,
    double* out,
    size_t batch,
    size_t len,
    const double* weights,
    size_t kernel_size,
    BoundaryMode boundary = BoundaryMode::ZeroPad);

// 2D general weighted stencil on an H x W row-major FP64 image/matrix.
// `weights` has odd dimensions kH x kW (row-major).
// Under BoundaryMode::Valid, output has dimensions (H - kH + 1) x (W - kW + 1).
Status stencil_2d(
    const double* in,
    double* out,
    size_t H,
    size_t W,
    const double* weights,
    size_t kH,
    size_t kW,
    BoundaryMode boundary = BoundaryMode::ZeroPad);

#ifdef OZAKI_ENABLE_CUDA
namespace cuda {

// Reusable GPU workspace for zero-allocation repeated calls on hot paths
struct SignalWorkspace {
    void* scratch = nullptr;
    size_t scratch_bytes = 0;

    SignalWorkspace() = default;
    ~SignalWorkspace();
    SignalWorkspace(const SignalWorkspace&) = delete;
    SignalWorkspace& operator=(const SignalWorkspace&) = delete;

    Status ensure(size_t bytes);
    void release();
};

// GPU 1D prefix-sum (device pointers d_in, d_out)
Status prefix_sum_1d(
    const double* d_in,
    double* d_out,
    size_t n,
    bool inclusive = true,
    ScanAccuracy accuracy = ScanAccuracy::Exact128,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

// GPU Batched row-wise prefix-sum (single launch for all `batch` rows of length `len`!)
Status batched_prefix_sum(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t len,
    bool inclusive = true,
    ScanAccuracy accuracy = ScanAccuracy::Exact128,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

// GPU 1D / Batched moving average (O(1)/element via Exact128 scan or fused shared-memory tile)
Status moving_average_1d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t len,
    size_t radius,
    size_t guard_radius = 0,
    bool causal = false,
    BoundaryMode boundary = BoundaryMode::ZeroPad,
    ScanAccuracy accuracy = ScanAccuracy::Exact128,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

// GPU Batched 2D inclusive prefix-sum (summed-area table) on `batch` contiguous H x W planes
Status batched_prefix_sum_2d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t H,
    size_t W,
    ScanAccuracy accuracy = ScanAccuracy::Exact128,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

// GPU Batched 2D moving average with optional 2D guard box exclusion (O(1)/cell via Exact128 SAT!)
Status moving_average_2d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t H,
    size_t W,
    size_t radius_y,
    size_t radius_x,
    int guard_y = -1,
    int guard_x = -1,
    BoundaryMode boundary = BoundaryMode::ZeroPad,
    ScanAccuracy accuracy = ScanAccuracy::Exact128,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

// GPU 1D / Batched stencil (`h_weights` is host pointer of length `kernel_size`)
Status stencil_1d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t len,
    const double* h_weights,
    size_t kernel_size,
    BoundaryMode boundary = BoundaryMode::ZeroPad,
    StencilMode mode = StencilMode::Int32Emulated,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

// GPU 2D stencil (`h_weights` is host pointer of length `kH * kW`)
Status stencil_2d(
    const double* d_in,
    double* d_out,
    size_t H,
    size_t W,
    const double* h_weights,
    size_t kH,
    size_t kW,
    BoundaryMode boundary = BoundaryMode::ZeroPad,
    StencilMode mode = StencilMode::Int32Emulated,
    SignalWorkspace* workspace = nullptr,
    cudaStream_t stream = nullptr);

} // namespace cuda
#endif // OZAKI_ENABLE_CUDA

} // namespace ozaki
