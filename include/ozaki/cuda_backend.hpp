#pragma once

#include "ozaki/engine.hpp"
#include "ozaki/form.hpp"
#include "ozaki/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#ifdef OZAKI_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cublasLt.h>
#endif

namespace ozaki {
namespace cuda {

struct DeviceInfo {
    int device_id = -1;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    size_t total_global_mem_bytes = 0;
    bool integrated_unified_mem = false; // true on integrated unified-memory GPUs
    bool supports_int8_tensor_cores = false; // sm_72+
    bool supports_exact_fp8_tensor_cores = false; // sm_100+ (Blackwell; Hopper/Ada sm_89/90 are NOT exact per Sec. VIII-D)
    bool supports_exact_fp4_tensor_cores = false; // sm_100+ (Blackwell)
    Format recommended_exact_format = Format::INT8;
};

struct CudaEngineOptions {
    Format format = Format::INT8;       // Default: INT8 (exact INT32 Tensor Core IMMA path on sm_72+)
    uint32_t extra_bits_d = 0;          // 53 + d exact mode (up to 256-bit P_M on GPU)
    uint64_t slab_kt = 0;               // 0 = auto (splits when K > kappa_acc or workspace limit)
    size_t max_workspace_bytes = 0;     // 0 = auto (uses up to 25% of available GPU/unified memory)
    bool allow_inexact_fp8_acc = false; // Explicitly required if forcing FP8 on sm_89/sm_90 (Section VIII-D warning)
    bool profile_phases = false;        // Measure per-phase GPU times (Scale/Reduce/GEMM/Epilogue/Reconstruct)
    uint64_t native_fallback_flops_threshold = 0;
    std::optional<Configuration> explicit_config;
};

// Query active CUDA device capabilities (detects SM version and supported exact Tensor Core formats)
Status query_device_info(DeviceInfo& out_info, int device_id = -1);

#ifdef OZAKI_ENABLE_CUDA

// Persistent GPU context holding cuBLASLt handle, cached optimal configurations,
// pre-uploaded CRT/Barrett tables, and reusable device workspace (zero cudaMalloc on hot path).
class CudaEngine {
public:
    explicit CudaEngine(CudaEngineOptions options = {});
    ~CudaEngine();

    CudaEngine(const CudaEngine&) = delete;
    CudaEngine& operator=(const CudaEngine&) = delete;

    Status set_stream(cudaStream_t stream);
    cudaStream_t stream() const noexcept;

    const DeviceInfo& device_info() const noexcept;
    const CudaEngineOptions& options() const noexcept;

    // Device-pointer DGEMM (matches cuBLAS ColMajor or C RowMajor):
    //   d_C = alpha * op(d_A) * op(d_B) + beta * d_C
    // All matrix pointers (d_A, d_B, d_C) are CUDA device pointers (or unified memory pointers).
    Status dgemm(
        Layout layout,
        Transpose trans_a,
        Transpose trans_b,
        size_t M, size_t N, size_t K,
        double alpha,
        const double* d_A, size_t lda,
        const double* d_B, size_t ldb,
        double beta,
        double* d_C, size_t ldc,
        ExecutionStats* stats = nullptr);

    // Pre-allocate workspace for up to (max_M, max_N, max_K) to avoid first-call allocation jitter
    Status reserve_workspace(size_t max_M, size_t max_N, size_t max_K);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // OZAKI_ENABLE_CUDA

} // namespace cuda
} // namespace ozaki
