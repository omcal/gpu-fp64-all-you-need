#pragma once

#include "ozaki/engine.hpp"
#include "ozaki/types.hpp"

#include <cstddef>

namespace ozaki {

// Global default options & thread-local/shared drop-in engine control
void set_default_options(const EngineOptions& options);
EngineOptions get_default_options();

// Drop-in C++ BLAS-like DGEMM:
//   C = alpha * op(A) * op(B) + beta * C
Status dgemm(
    Layout layout,
    Transpose trans_a,
    Transpose trans_b,
    size_t M, size_t N, size_t K,
    double alpha,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double beta,
    double* C, size_t ldc);

// Convenience C++ overload for RowMajor C = A * B
Status matmul(
    size_t M, size_t N, size_t K,
    const double* A,
    const double* B,
    double* C);

} // namespace ozaki

#ifdef __cplusplus
extern "C" {
#endif

// Standard CBLAS-compatible enum values matching <cblas.h>
typedef enum ozaki_cblas_layout {
    OZAKI_ROW_MAJOR = 101,
    OZAKI_COL_MAJOR = 102
} ozaki_cblas_layout_t;

typedef enum ozaki_cblas_transpose {
    OZAKI_NO_TRANS = 111,
    OZAKI_TRANS = 112,
    OZAKI_CONJ_TRANS = 113
} ozaki_cblas_transpose_t;

// Drop-in replacement for cblas_dgemm(...)!
// Matches the exact signature and parameter semantics of CBLAS cblas_dgemm.
void ozaki_cblas_dgemm(
    ozaki_cblas_layout_t layout,
    ozaki_cblas_transpose_t transa,
    ozaki_cblas_transpose_t transb,
    int M, int N, int K,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc);

// Configure global C drop-in format / precision (e.g., 0=INT8, 2=E4M3, 6=E2M1)
int ozaki_configure(int format_id, unsigned int extra_bits_d, unsigned long long native_fallback_flops);

// Optional opt-in macro for zero-edit replacement of cblas_dgemm in legacy codebases:
//   #define OZAKI_REPLACE_CBLAS_DGEMM
//   #include <ozaki/blas_dropin.hpp>
#ifdef OZAKI_REPLACE_CBLAS_DGEMM
#define cblas_dgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) \
    ozaki_cblas_dgemm(                                                                   \
        static_cast<ozaki_cblas_layout_t>(Order),                                        \
        static_cast<ozaki_cblas_transpose_t>(TransA),                                    \
        static_cast<ozaki_cblas_transpose_t>(TransB),                                    \
        (M), (N), (K), (alpha), (A), (lda), (B), (ldb), (beta), (C), (ldc))
#endif

#ifdef __cplusplus
} // extern "C"
#endif
