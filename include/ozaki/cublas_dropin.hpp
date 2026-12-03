#pragma once

#include "ozaki/cuda_backend.hpp"

#ifdef OZAKI_ENABLE_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ozaki {
namespace cuda {

// Drop-in RAII wrapper mimicking cublasHandle_t lifecycle
class CublasDropinHandle {
public:
    explicit CublasDropinHandle(CudaEngineOptions options = {});
    ~CublasDropinHandle() = default;

    Status set_stream(cudaStream_t stream) { return engine_.set_stream(stream); }
    cudaStream_t stream() const noexcept { return engine_.stream(); }
    CudaEngine& engine() noexcept { return engine_; }

    // Exact cublasDgemm-compatible call (Column-Major, host pointers to alpha/beta):
    cublasStatus_t dgemm(
        cublasOperation_t transa,
        cublasOperation_t transb,
        int m, int n, int k,
        const double* alpha,
        const double* A, int lda,
        const double* B, int ldb,
        const double* beta,
        double* C, int ldc);

private:
    CudaEngine engine_;
};

} // namespace cuda
} // namespace ozaki

extern "C" {

typedef struct ozaki_cublas_handle* ozaki_cublas_handle_t;

cublasStatus_t ozaki_cublas_create(ozaki_cublas_handle_t* handle);
cublasStatus_t ozaki_cublas_create_with_options(
    ozaki_cublas_handle_t* handle,
    int format_id,
    unsigned int extra_bits_d,
    unsigned long long slab_kt);
cublasStatus_t ozaki_cublas_destroy(ozaki_cublas_handle_t handle);
cublasStatus_t ozaki_cublas_set_stream(ozaki_cublas_handle_t handle, cudaStream_t stream);

// Direct drop-in replacement for cublasDgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)!
// Accepts an existing cublasHandle_t (using its bound cudaStream_t automatically)
// so existing code only changes `cublasDgemm` -> `ozaki_cublas_dgemm` (or via macro)!
cublasStatus_t ozaki_cublas_dgemm(
    cublasHandle_t cublas_handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double* alpha,
    const double* A, int lda,
    const double* B, int ldb,
    const double* beta,
    double* C, int ldc);

// Handle-owned version (avoids per-call handle lookup overhead)
cublasStatus_t ozaki_cublas_dgemm_ex(
    ozaki_cublas_handle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double* alpha,
    const double* A, int lda,
    const double* B, int ldb,
    const double* beta,
    double* C, int ldc);

// Optional opt-in zero-edit drop-in macro for existing cuBLAS codebases:
//   #define OZAKI_REPLACE_CUBLAS_DGEMM
//   #include <ozaki/cublas_dropin.hpp>
#ifdef OZAKI_REPLACE_CUBLAS_DGEMM
#define cublasDgemm ozaki_cublas_dgemm
#endif

} // extern "C"

#endif // OZAKI_ENABLE_CUDA
