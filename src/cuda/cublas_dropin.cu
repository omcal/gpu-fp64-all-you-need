#include "ozaki/cublas_dropin.hpp"

#include <memory>
#include <mutex>
#include <unordered_map>

namespace ozaki {
namespace cuda {

namespace {

cublasStatus_t map_status(Status s) noexcept {
    switch (s) {
        case Status::Ok: return CUBLAS_STATUS_SUCCESS;
        case Status::InvalidArgument: return CUBLAS_STATUS_INVALID_VALUE;
        case Status::OutOfMemory: return CUBLAS_STATUS_ALLOC_FAILED;
        case Status::UnsupportedFormat: return CUBLAS_STATUS_NOT_SUPPORTED;
        default: return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

Transpose map_op(cublasOperation_t op) noexcept {
    return (op == CUBLAS_OP_N) ? Transpose::NoTrans : Transpose::Trans;
}

// Per-device default engine pool for zero-edit cublasDgemm drop-in calls
struct GlobalCudaPool {
    std::mutex mu;
    std::unordered_map<int, std::unique_ptr<CudaEngine>> by_device;

    CudaEngine* get_for_current_device() {
        int dev = 0;
        cudaGetDevice(&dev);
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_device.find(dev);
        if (it != by_device.end()) return it->second.get();
        CudaEngineOptions opt;
        opt.format = Format::INT8; // Exact INT32 Tensor Core IMMA path (sm_72+)
        auto eng = std::make_unique<CudaEngine>(opt);
        auto* raw = eng.get();
        by_device.emplace(dev, std::move(eng));
        return raw;
    }
};

GlobalCudaPool& global_cuda_pool() {
    static GlobalCudaPool pool;
    return pool;
}

} // namespace

CublasDropinHandle::CublasDropinHandle(CudaEngineOptions options)
    : engine_(std::move(options)) {}

cublasStatus_t CublasDropinHandle::dgemm(
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double* alpha,
    const double* A, int lda,
    const double* B, int ldb,
    const double* beta,
    double* C, int ldc) {
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    Status st = engine_.dgemm(
        Layout::ColMajor,
        map_op(transa),
        map_op(transb),
        static_cast<size_t>(m),
        static_cast<size_t>(n),
        static_cast<size_t>(k),
        *alpha,
        A, static_cast<size_t>(lda),
        B, static_cast<size_t>(ldb),
        *beta,
        C, static_cast<size_t>(ldc));
    return map_status(st);
}

} // namespace cuda
} // namespace ozaki

struct ozaki_cublas_handle {
    ozaki::cuda::CublasDropinHandle impl;
    explicit ozaki_cublas_handle(ozaki::cuda::CudaEngineOptions opt)
        : impl(std::move(opt)) {}
};

extern "C" {

cublasStatus_t ozaki_cublas_create(ozaki_cublas_handle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    try {
        *handle = new ozaki_cublas_handle(ozaki::cuda::CudaEngineOptions{});
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
}

cublasStatus_t ozaki_cublas_create_with_options(
    ozaki_cublas_handle_t* handle,
    int format_id,
    unsigned int extra_bits_d,
    unsigned long long slab_kt) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    try {
        ozaki::cuda::CudaEngineOptions opt;
        opt.format = static_cast<ozaki::Format>(format_id);
        opt.extra_bits_d = extra_bits_d;
        opt.slab_kt = static_cast<uint64_t>(slab_kt);
        *handle = new ozaki_cublas_handle(opt);
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
}

cublasStatus_t ozaki_cublas_destroy(ozaki_cublas_handle_t handle) {
    delete handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t ozaki_cublas_set_stream(ozaki_cublas_handle_t handle, cudaStream_t stream) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    return (handle->impl.set_stream(stream) == ozaki::Status::Ok)
               ? CUBLAS_STATUS_SUCCESS
               : CUBLAS_STATUS_EXECUTION_FAILED;
}

cublasStatus_t ozaki_cublas_dgemm_ex(
    ozaki_cublas_handle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double* alpha,
    const double* A, int lda,
    const double* B, int ldb,
    const double* beta,
    double* C, int ldc) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    return handle->impl.dgemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

cublasStatus_t ozaki_cublas_dgemm(
    cublasHandle_t cublas_handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double* alpha,
    const double* A, int lda,
    const double* B, int ldb,
    const double* beta,
    double* C, int ldc) {
    if (!alpha || !beta || m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    auto* eng = ozaki::cuda::global_cuda_pool().get_for_current_device();
    if (!eng) return CUBLAS_STATUS_NOT_INITIALIZED;

    cudaStream_t stream = nullptr;
    if (cublas_handle != nullptr) {
        cublasGetStream(cublas_handle, &stream);
    }
    eng->set_stream(stream);

    ozaki::Status st = eng->dgemm(
        ozaki::Layout::ColMajor,
        (transa == CUBLAS_OP_N) ? ozaki::Transpose::NoTrans : ozaki::Transpose::Trans,
        (transb == CUBLAS_OP_N) ? ozaki::Transpose::NoTrans : ozaki::Transpose::Trans,
        static_cast<size_t>(m),
        static_cast<size_t>(n),
        static_cast<size_t>(k),
        *alpha,
        A, static_cast<size_t>(lda),
        B, static_cast<size_t>(ldb),
        *beta,
        C, static_cast<size_t>(ldc));
    return ozaki::cuda::map_status(st);
}

} // extern "C"
