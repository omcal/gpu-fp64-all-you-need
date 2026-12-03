#pragma once

#include "ozaki/double_float.hpp"
#include "ozaki/types.hpp"

#include <cstddef>
#include <cstdint>

#ifdef OZAKI_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace ozaki {

// Binary-compatible with std::complex<double> and cuDoubleComplex
struct alignas(16) Complex64 {
    double re;
    double im;
};

enum class BatchLayout : int {
    // Standard AoS per-matrix contiguous layout:
    //   A[b * n * n + row * n + col], b_rhs[b * n + row], x[b * n + row]
    Interleaved = 0,
    // GPU-coalesced batch-strided layout:
    //   A[(row * n + col) * batch + b], b_rhs[row * batch + b], x[row * batch + b]
    BatchStrided = 1
};

enum class HermitianSolverMode : int {
    // Pure IEEE-754 FP64 LDL^H factorization + solve (baseline)
    NativeFp64 = 0,
    // Mixed-Precision Iterative Refinement (Carson-Higham 2017):
    //   FP32 LDL^H factorization & triangular solves + FP64 residual & update
    //   Achieves full FP64 accuracy (~1e-15) with 3x-5x less FP64 arithmetic.
    MixedFp32Fp64 = 1,
    // Zero-FP64 Mixed-Precision Iterative Refinement:
    //   FP32 LDL^H factorization & triangular solves + Double-Float (EFT) residual & update
    //   Eliminates FP64 pipe usage completely; achieves ~1e-14 accuracy at peak FP32 speed.
    MixedFp32DoubleFloat = 2
};

// =============================================================================
// Portable C++17 CPU Reference API
// =============================================================================

// Solve `batch` independent N x N complex Hermitian linear systems:
//   (A_b + diag_load * I) * x_b = rhs_b   for b = 0 .. batch - 1
// Only the lower triangle (row >= col) of each A_b is read; upper triangle is
// inferred by Hermitian symmetry A[row, col] = conj(A[col, row]).
// Supports N in [1, 32].
Status batched_hermitian_solve(
    const Complex64* A,
    const Complex64* rhs,
    Complex64* x,
    size_t batch,
    int n,
    HermitianSolverMode mode = HermitianSolverMode::MixedFp32Fp64,
    int refinement_steps = 2,
    double diag_load = 0.0,
    BatchLayout layout = BatchLayout::Interleaved);

// Direct Double-Float (cdf64) input overload: avoids double -> cdf64 conversion
// when upstream stages already accumulate Hermitian matrices in Double-Float!
Status batched_hermitian_solve_df64(
    const cdf64* A,
    const cdf64* rhs,
    Complex64* x,
    size_t batch,
    int n,
    int refinement_steps = 2,
    double diag_load = 0.0,
    BatchLayout layout = BatchLayout::Interleaved);

#ifdef OZAKI_ENABLE_CUDA
namespace cuda {

// GPU Batched Small Complex Hermitian Linear Solver (register-resident LDL^H + IR).
// All pointers (d_A, d_rhs, d_x) are device pointers. Supports N in [1, 32] with
// fully unrolled register-resident kernels for N <= 16.
Status batched_hermitian_solve(
    const Complex64* d_A,
    const Complex64* d_rhs,
    Complex64* d_x,
    size_t batch,
    int n,
    HermitianSolverMode mode = HermitianSolverMode::MixedFp32DoubleFloat,
    int refinement_steps = 2,
    double diag_load = 0.0,
    BatchLayout layout = BatchLayout::Interleaved,
    cudaStream_t stream = nullptr);

// GPU Zero-Conversion Direct Double-Float (cdf64) Batched Hermitian Solver.
// Takes pre-accumulated cdf64 matrices & RHS directly, eliminating double->cdf64 conversion!
Status batched_hermitian_solve_df64(
    const cdf64* d_A,
    const cdf64* d_rhs,
    Complex64* d_x,
    size_t batch,
    int n,
    int refinement_steps = 2,
    double diag_load = 0.0,
    BatchLayout layout = BatchLayout::Interleaved,
    cudaStream_t stream = nullptr);

} // namespace cuda
#endif // OZAKI_ENABLE_CUDA

} // namespace ozaki
