#include "ozaki/cuda_backend.hpp"

#include "ozaki/crt.hpp"
#include "ozaki/optimizer.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace ozaki {
namespace cuda {

namespace kernels {
struct DeviceBarrett {
    uint32_t modulus;
    uint32_t mu32;
    uint32_t pow2_27_mod;
};
struct DeviceCrtConst {
    uint32_t num_channels;
    uint64_t P_5[5];
    uint64_t half_P_5[5];
    uint64_t neg_bound_5[5];
};
void launch_scale_a(int, int, size_t, size_t, const double*, size_t, uint32_t, int32_t*, cudaStream_t);
void launch_scale_b(int, int, size_t, size_t, const double*, size_t, uint32_t, int32_t*, cudaStream_t);
void launch_reduce_a_int8_batch(int, int, size_t, size_t, size_t, size_t, size_t,
                                const double*, size_t, const int32_t*, const DeviceBarrett*,
                                uint32_t, int8_t*, size_t, cudaStream_t);
void launch_reduce_b_int8_batch(int, int, size_t, size_t, size_t, size_t, size_t,
                                const double*, size_t, const int32_t*, const DeviceBarrett*,
                                uint32_t, int8_t*, size_t, cudaStream_t);
void launch_epilogue_i32_one_limb_u8(size_t, size_t, size_t, const int32_t*, DeviceBarrett, int, uint8_t*, cudaStream_t);
void launch_reconstruct_crt_u8(int, size_t, size_t, double, double, double*, size_t,
                               const int32_t*, const int32_t*, const uint8_t*,
                               DeviceCrtConst, const DeviceBarrett*, const uint32_t*,
                               const double*, const uint64_t*, cudaStream_t);
void launch_scale_c_only(int, size_t, size_t, double, double*, size_t, cudaStream_t);
} // namespace kernels

namespace {

inline size_t round_up_16(size_t x) noexcept {
    return (x + 15u) & ~size_t{15};
}

struct DevicePlan {
    CompiledPlan host_plan;
    kernels::DeviceCrtConst crt_const{};
    std::vector<kernels::DeviceBarrett> barretts;

    kernels::DeviceBarrett* d_barretts = nullptr;
    uint32_t* d_y_inv = nullptr;
    double*   d_inv_m = nullptr;
    uint64_t* d_M_5_flat = nullptr;

    ~DevicePlan() {
        if (d_barretts) cudaFree(d_barretts);
        if (d_y_inv) cudaFree(d_y_inv);
        if (d_inv_m) cudaFree(d_inv_m);
        if (d_M_5_flat) cudaFree(d_M_5_flat);
    }
};

struct CachedLtGemm {
    size_t M_p = 0, N_p = 0, K_p = 0;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;

    ~CachedLtGemm() { release(); }

    void release() {
        if (c_desc) { cublasLtMatrixLayoutDestroy(c_desc); c_desc = nullptr; }
        if (b_desc) { cublasLtMatrixLayoutDestroy(b_desc); b_desc = nullptr; }
        if (a_desc) { cublasLtMatrixLayoutDestroy(a_desc); a_desc = nullptr; }
        if (op_desc) { cublasLtMatmulDescDestroy(op_desc); op_desc = nullptr; }
        M_p = N_p = K_p = 0;
        has_algo = false;
    }

    Status prepare(cublasLtHandle_t lt_handle, size_t mp, size_t np, size_t kp, size_t ws_bytes) {
        if (op_desc && M_p == mp && N_p == np && K_p == kp) {
            return Status::Ok;
        }
        release();

        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS) {
            release();
            return Status::BackendError;
        }
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

        if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, kp, mp, kp) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, kp, np, kp) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, mp, np, mp) != CUBLAS_STATUS_SUCCESS) {
            release();
            return Status::BackendError;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            cublasLtMatmulHeuristicResult_t heuristic{};
            int returned = 0;
            if (cublasLtMatmulAlgoGetHeuristic(
                    lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                    pref, 1, &heuristic, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                algo = heuristic.algo;
                has_algo = true;
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }

        M_p = mp; N_p = np; K_p = kp;
        return Status::Ok;
    }
};

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t capacity = 0;

    ~DeviceBuffer() { release(); }

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            capacity = 0;
        }
    }

    Status ensure(size_t bytes) {
        if (bytes <= capacity) return Status::Ok;
        release();
        size_t alloc_bytes = bytes + (bytes >> 3);
        if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
            if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
                return Status::OutOfMemory;
            }
            capacity = bytes;
            return Status::Ok;
        }
        capacity = alloc_bytes;
        return Status::Ok;
    }
};

} // namespace

Status query_device_info(DeviceInfo& out_info, int device_id) {
    out_info = DeviceInfo{};
    int dev = device_id;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return Status::BackendError;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return Status::BackendError;
    }
    out_info.device_id = dev;
    out_info.name = prop.name;
    out_info.sm_major = prop.major;
    out_info.sm_minor = prop.minor;
    out_info.total_global_mem_bytes = prop.totalGlobalMem;
    out_info.integrated_unified_mem = (prop.integrated != 0);

    const int sm = prop.major * 10 + prop.minor;
    out_info.supports_int8_tensor_cores = (sm >= 72);
    out_info.supports_exact_fp8_tensor_cores = (sm >= 100);
    out_info.supports_exact_fp4_tensor_cores = (sm >= 100);
    out_info.recommended_exact_format = (sm >= 103) ? Format::E2M1 : Format::INT8;
    return Status::Ok;
}

struct CudaEngine::Impl {
    CudaEngineOptions options;
    DeviceInfo dev_info;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    cublasHandle_t fallback_cublas = nullptr;
    std::mutex mutex;

    DeviceBuffer d_mu_exp;
    DeviceBuffer d_nu_exp;
    DeviceBuffer d_U;
    DeviceBuffer d_V;
    DeviceBuffer d_W;
    DeviceBuffer d_residues; // Compact uint8_t residues (4x less VRAM & bandwidth!)
    DeviceBuffer d_lt_workspace;
    CachedLtGemm lt_cache;

    std::vector<std::shared_ptr<DevicePlan>> plans;

    explicit Impl(CudaEngineOptions opt) : options(std::move(opt)) {
        (void)query_device_info(dev_info, -1);
        cublasLtCreate(&lt_handle);
        cublasCreate(&fallback_cublas);
        size_t free_b = 0, total_b = 0;
        size_t lt_ws = 16ULL * 1024ULL * 1024ULL;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            lt_ws = std::min<size_t>(32ULL * 1024ULL * 1024ULL, free_b / 16u);
            lt_ws = std::max<size_t>(lt_ws, 4ULL * 1024ULL * 1024ULL);
        }
        (void)d_lt_workspace.ensure(lt_ws);
    }

    ~Impl() {
        lt_cache.release();
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (fallback_cublas) cublasDestroy(fallback_cublas);
    }

    Status upload_plan(const Configuration& cfg, std::shared_ptr<DevicePlan>& out) {
        auto dp = std::make_shared<DevicePlan>();
        Status st = CompiledPlan::create(cfg, dp->host_plan, false);
        if (st != Status::Ok) return st;

        const auto& crt = dp->host_plan.crt();
        if (!crt.fits_256bit()) {
            return Status::PrecisionExceeded;
        }

        const size_t c = crt.num_channels();
        dp->crt_const.num_channels = static_cast<uint32_t>(c);
        auto P5 = crt.modulus_product().to_fixed_limbs<5>();
        auto hP5 = crt.half_product().to_fixed_limbs<5>();
        auto nb5 = ((crt.modulus_product() - BigUInt(1)) / 2ULL).to_fixed_limbs<5>();
        std::memcpy(dp->crt_const.P_5, P5.data(), sizeof(dp->crt_const.P_5));
        std::memcpy(dp->crt_const.half_P_5, hP5.data(), sizeof(dp->crt_const.half_P_5));
        std::memcpy(dp->crt_const.neg_bound_5, nb5.data(), sizeof(dp->crt_const.neg_bound_5));

        dp->barretts.resize(c);
        for (size_t i = 0; i < c; ++i) {
            const auto& bp = dp->host_plan.barrett()[i];
            if (bp.modulus > 256u) return Status::UnsupportedFormat;
            dp->barretts[i] = {bp.modulus, bp.mu32, bp.pow2_27_mod};
        }

        std::vector<uint64_t> M5_flat(c * 5, 0ULL);
        for (size_t i = 0; i < c; ++i) {
            auto m5 = crt.M_terms()[i].to_fixed_limbs<5>();
            std::memcpy(M5_flat.data() + i * 5, m5.data(), 5 * sizeof(uint64_t));
        }

        if (cudaMalloc(&dp->d_barretts, c * sizeof(kernels::DeviceBarrett)) != cudaSuccess ||
            cudaMalloc(&dp->d_y_inv, c * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&dp->d_inv_m, c * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&dp->d_M_5_flat, c * 5 * sizeof(uint64_t)) != cudaSuccess) {
            return Status::OutOfMemory;
        }
        cudaMemcpy(dp->d_barretts, dp->barretts.data(), c * sizeof(kernels::DeviceBarrett), cudaMemcpyHostToDevice);
        cudaMemcpy(dp->d_y_inv, crt.y_inverses().data(), c * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dp->d_inv_m, crt.inv_moduli().data(), c * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dp->d_M_5_flat, M5_flat.data(), c * 5 * sizeof(uint64_t), cudaMemcpyHostToDevice);

        out = std::move(dp);
        return Status::Ok;
    }

    Status get_or_build_plan(uint64_t K, std::shared_ptr<DevicePlan>& out) {
        if (options.explicit_config.has_value()) {
            if (plans.empty()) {
                std::shared_ptr<DevicePlan> dp;
                Status st = upload_plan(*options.explicit_config, dp);
                if (st != Status::Ok) return st;
                plans.push_back(dp);
            }
            out = plans.front();
            return Status::Ok;
        }

        for (const auto& dp : plans) {
            if (K <= dp->host_plan.base_exactness().k_max) {
                out = dp;
                return Status::Ok;
            }
        }

        if (options.format != Format::INT8) {
            if (!dev_info.supports_exact_fp8_tensor_cores && !options.allow_inexact_fp8_acc) {
                return Status::UnsupportedFormat;
            }
            return Status::UnsupportedFormat;
        }

        const uint64_t k_design = std::max<uint64_t>(K, 16384ULL);
        auto res = optimize_scheme(Format::INT8, k_design, options.extra_bits_d);
        if (!res.found) {
            res = optimize_scheme(Format::INT8, K, options.extra_bits_d);
            if (!res.found) return Status::NoFeasibleScheme;
        }

        std::shared_ptr<DevicePlan> dp;
        Status st = upload_plan(res.config, dp);
        if (st != Status::Ok) return st;
        plans.push_back(dp);
        out = dp;
        return Status::Ok;
    }

    Status run_cublaslt_int8_gemm(
        size_t M_p, size_t N_p, size_t K_p,
        const int8_t* d_U, const int8_t* d_V, int32_t* d_W) {
        Status st = lt_cache.prepare(lt_handle, M_p, N_p, K_p, d_lt_workspace.capacity);
        if (st != Status::Ok) return st;

        const int32_t alpha_i = 1;
        const int32_t beta_i = 0;
        cublasStatus_t m_st = cublasLtMatmul(
            lt_handle,
            lt_cache.op_desc,
            &alpha_i,
            d_U, lt_cache.a_desc,
            d_V, lt_cache.b_desc,
            &beta_i,
            d_W, lt_cache.c_desc,
            d_W, lt_cache.c_desc,
            lt_cache.has_algo ? &lt_cache.algo : nullptr,
            d_lt_workspace.ptr,
            d_lt_workspace.capacity,
            stream);
        return (m_st == CUBLAS_STATUS_SUCCESS) ? Status::Ok : Status::BackendError;
    }
};

CudaEngine::CudaEngine(CudaEngineOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

CudaEngine::~CudaEngine() = default;

Status CudaEngine::set_stream(cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    impl_->stream = stream;
    cublasSetStream(impl_->fallback_cublas, stream);
    return Status::Ok;
}

cudaStream_t CudaEngine::stream() const noexcept {
    return impl_->stream;
}

const DeviceInfo& CudaEngine::device_info() const noexcept {
    return impl_->dev_info;
}

const CudaEngineOptions& CudaEngine::options() const noexcept {
    return impl_->options;
}

Status CudaEngine::reserve_workspace(size_t max_M, size_t max_N, size_t max_K) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    std::shared_ptr<DevicePlan> plan;
    Status st = impl_->get_or_build_plan(std::max<size_t>(max_K, 1), plan);
    if (st != Status::Ok) return st;

    const size_t M_p = round_up_16(max_M);
    const size_t N_p = round_up_16(max_N);
    const size_t K_p = round_up_16(max_K);
    const size_t num_ch = plan->host_plan.config().num_channels();

    if ((st = impl_->d_mu_exp.ensure(max_M * sizeof(int32_t))) != Status::Ok) return st;
    if ((st = impl_->d_nu_exp.ensure(max_N * sizeof(int32_t))) != Status::Ok) return st;
    if ((st = impl_->d_U.ensure(M_p * K_p * sizeof(int8_t))) != Status::Ok) return st;
    if ((st = impl_->d_V.ensure(N_p * K_p * sizeof(int8_t))) != Status::Ok) return st;
    if ((st = impl_->d_W.ensure(M_p * N_p * sizeof(int32_t))) != Status::Ok) return st;
    if ((st = impl_->d_residues.ensure(num_ch * max_M * max_N * sizeof(uint8_t))) != Status::Ok) return st;
    return Status::Ok;
}

Status CudaEngine::dgemm(
    Layout layout,
    Transpose trans_a,
    Transpose trans_b,
    size_t M, size_t N, size_t K,
    double alpha,
    const double* d_A, size_t lda,
    const double* d_B, size_t ldb,
    double beta,
    double* d_C, size_t ldc,
    ExecutionStats* stats) {
    if (stats) *stats = ExecutionStats{};
    if (M == 0 || N == 0) return Status::Ok;
    if (!d_C) return Status::InvalidArgument;
    if (K > 0 && alpha != 0.0 && (!d_A || !d_B)) return Status::InvalidArgument;

    const int lay_i = (layout == Layout::RowMajor) ? 0 : 1;
    const int ta_i = (trans_a == Transpose::NoTrans) ? 0 : 1;
    const int tb_i = (trans_b == Transpose::NoTrans) ? 0 : 1;

    std::lock_guard<std::mutex> lk(impl_->mutex);

    if (alpha == 0.0 || K == 0) {
        kernels::launch_scale_c_only(lay_i, M, N, beta, d_C, ldc, impl_->stream);
        if (stats) stats->used_native_fallback = true;
        return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
    }

    const uint64_t mnk = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    if (impl_->options.native_fallback_flops_threshold > 0 &&
        mnk < impl_->options.native_fallback_flops_threshold) {
        cublasSetStream(impl_->fallback_cublas, impl_->stream);
        cublasOperation_t opA = (trans_a == Transpose::NoTrans) ? CUBLAS_OP_N : CUBLAS_OP_T;
        cublasOperation_t opB = (trans_b == Transpose::NoTrans) ? CUBLAS_OP_N : CUBLAS_OP_T;
        cublasStatus_t cs = CUBLAS_STATUS_SUCCESS;
        if (layout == Layout::ColMajor) {
            cs = cublasDgemm(impl_->fallback_cublas, opA, opB,
                             static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                             &alpha, d_A, static_cast<int>(lda),
                             d_B, static_cast<int>(ldb),
                             &beta, d_C, static_cast<int>(ldc));
        } else {
            cs = cublasDgemm(impl_->fallback_cublas, opB, opA,
                             static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                             &alpha, d_B, static_cast<int>(ldb),
                             d_A, static_cast<int>(lda),
                             &beta, d_C, static_cast<int>(ldc));
        }
        if (stats) stats->used_native_fallback = true;
        return (cs == CUBLAS_STATUS_SUCCESS) ? Status::Ok : Status::BackendError;
    }

    std::shared_ptr<DevicePlan> plan;
    Status st = impl_->get_or_build_plan(K, plan);
    if (st != Status::Ok) return st;

    const auto& cfg = plan->host_plan.config();
    const auto& base_rep = plan->host_plan.base_exactness();
    if (K > base_rep.kappa_rec) return Status::PrecisionExceeded;

    uint64_t kt = (impl_->options.slab_kt > 0)
                      ? impl_->options.slab_kt
                      : std::min<uint64_t>(K, base_rep.kappa_acc);
    if (kt == 0 || kt > base_rep.kappa_acc) return Status::AccumulatorOverflow;
    if (kt > K) kt = K;

    const size_t M_p = round_up_16(M);
    const size_t N_p = round_up_16(N);
    const size_t num_ch = cfg.num_channels();

    if (impl_->options.max_workspace_bytes > 0) {
        size_t fixed_bytes = num_ch * M * N * sizeof(uint8_t) + M_p * N_p * sizeof(int32_t);
        if (impl_->options.max_workspace_bytes > fixed_bytes) {
            size_t avail = impl_->options.max_workspace_bytes - fixed_bytes;
            size_t max_kt = avail / std::max<size_t>(1, M_p + N_p);
            max_kt = (max_kt / 16u) * 16u;
            if (max_kt >= 16u && max_kt < kt) kt = max_kt;
        }
    }

    const size_t K_p_max = round_up_16(kt);

    // Choose fused channel micro-batch size (8, 4, 2, or 1) based on available VRAM!
    // Batching 8 channels cuts FP64 global memory reads in Reduce by 8x!
    size_t max_batch = std::min<size_t>(8u, num_ch);
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            // Account for already-allocated buffers we may reuse
            size_t avail = free_b + impl_->d_U.capacity + impl_->d_V.capacity;
            size_t per_ch_planes = (M_p + N_p) * K_p_max * sizeof(int8_t);
            while (max_batch > 1 && max_batch * per_ch_planes > (avail / 2)) {
                max_batch >>= 1;
            }
        }
    }

    if ((st = impl_->d_mu_exp.ensure(M * sizeof(int32_t))) != Status::Ok) return st;
    if ((st = impl_->d_nu_exp.ensure(N * sizeof(int32_t))) != Status::Ok) return st;
    if ((st = impl_->d_U.ensure(max_batch * M_p * K_p_max * sizeof(int8_t))) != Status::Ok) return st;
    if ((st = impl_->d_V.ensure(max_batch * N_p * K_p_max * sizeof(int8_t))) != Status::Ok) return st;
    if ((st = impl_->d_W.ensure(M_p * N_p * sizeof(int32_t))) != Status::Ok) return st;
    if ((st = impl_->d_residues.ensure(num_ch * M * N * sizeof(uint8_t))) != Status::Ok) return st;

    auto* d_mu = static_cast<int32_t*>(impl_->d_mu_exp.ptr);
    auto* d_nu = static_cast<int32_t*>(impl_->d_nu_exp.ptr);
    auto* d_U = static_cast<int8_t*>(impl_->d_U.ptr);
    auto* d_V = static_cast<int8_t*>(impl_->d_V.ptr);
    auto* d_W = static_cast<int32_t*>(impl_->d_W.ptr);
    auto* d_res = static_cast<uint8_t*>(impl_->d_residues.ptr);

    const bool prof = impl_->options.profile_phases && (stats != nullptr);
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
    if (prof) {
        cudaEventCreate(&ev_a);
        cudaEventCreate(&ev_b);
    }
    auto time_begin = [&]() {
        if (prof) cudaEventRecord(ev_a, impl_->stream);
    };
    auto time_end = [&](double& accum_ms) {
        if (prof) {
            cudaEventRecord(ev_b, impl_->stream);
            cudaEventSynchronize(ev_b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_a, ev_b);
            accum_ms += static_cast<double>(ms);
        }
    };

    double ms_scale = 0.0, ms_reduce = 0.0, ms_gemm = 0.0, ms_epi = 0.0, ms_rec = 0.0;

    // PHASE 1: SCALE
    time_begin();
    kernels::launch_scale_a(lay_i, ta_i, M, K, d_A, lda, cfg.extra_bits_d, d_mu, impl_->stream);
    kernels::launch_scale_b(lay_i, tb_i, K, N, d_B, ldb, cfg.extra_bits_d, d_nu, impl_->stream);
    time_end(ms_scale);

    // PHASES 2, 3, 4: REDUCE -> cuBLASLt INT8 IMMA GEMM -> EPILOGUE
    uint64_t num_slabs = 0;
    uint64_t total_gemms = 0;

    for (size_t k0 = 0; k0 < K; k0 += kt) {
        const size_t k_len = std::min<size_t>(kt, K - k0);
        const size_t K_p = round_up_16(k_len);
        const int add_to_existing = (num_slabs > 0) ? 1 : 0;
        ++num_slabs;

        const size_t u_plane_stride = M_p * K_p;
        const size_t v_plane_stride = N_p * K_p;

        for (size_t ch0 = 0; ch0 < num_ch;) {
            const size_t rem = num_ch - ch0;
            uint32_t batch = 1;
            if (max_batch >= 8 && rem >= 8) batch = 8;
            else if (max_batch >= 4 && rem >= 4) batch = 4;
            else if (max_batch >= 2 && rem >= 2) batch = 2;

            // Fused Reduce for `batch` channels in ONE single FP64 read pass over A and B!
            time_begin();
            kernels::launch_reduce_a_int8_batch(
                lay_i, ta_i, M, M_p, k0, k_len, K_p, d_A, lda, d_mu,
                plan->barretts.data() + ch0, batch, d_U, u_plane_stride, impl_->stream);
            kernels::launch_reduce_b_int8_batch(
                lay_i, tb_i, N, N_p, k0, k_len, K_p, d_B, ldb, d_nu,
                plan->barretts.data() + ch0, batch, d_V, v_plane_stride, impl_->stream);
            time_end(ms_reduce);

            for (uint32_t b_idx = 0; b_idx < batch; ++b_idx) {
                const size_t ch = ch0 + b_idx;
                const auto& bp = plan->barretts[ch];
                const int8_t* U_ch = d_U + static_cast<size_t>(b_idx) * u_plane_stride;
                const int8_t* V_ch = d_V + static_cast<size_t>(b_idx) * v_plane_stride;

                time_begin();
                st = impl_->run_cublaslt_int8_gemm(M_p, N_p, K_p, U_ch, V_ch, d_W);
                time_end(ms_gemm);
                if (st != Status::Ok) {
                    if (prof) { cudaEventDestroy(ev_a); cudaEventDestroy(ev_b); }
                    return st;
                }
                ++total_gemms;

                time_begin();
                kernels::launch_epilogue_i32_one_limb_u8(
                    M, N, M_p, d_W, bp, add_to_existing,
                    d_res + ch * M * N, impl_->stream);
                time_end(ms_epi);
            }
            ch0 += batch;
        }
    }

    // PHASE 5: RECONSTRUCT
    time_begin();
    kernels::launch_reconstruct_crt_u8(
        lay_i, M, N, alpha, beta, d_C, ldc,
        d_mu, d_nu, d_res, plan->crt_const,
        plan->d_barretts, plan->d_y_inv, plan->d_inv_m, plan->d_M_5_flat,
        impl_->stream);
    time_end(ms_rec);

    if (prof) {
        cudaEventDestroy(ev_a);
        cudaEventDestroy(ev_b);
    }

    if (cudaGetLastError() != cudaSuccess) return Status::BackendError;

    if (stats) {
        stats->num_channels = static_cast<uint32_t>(num_ch);
        stats->total_gemms_per_slab = cfg.total_gemms();
        stats->num_slabs = num_slabs;
        stats->total_gemms_executed = total_gemms;
        stats->k_max = base_rep.k_max;
        stats->used_native_fallback = false;
        stats->phase_scale_ms = ms_scale;
        stats->phase_reduce_ms = ms_reduce;
        stats->phase_gemm_ms = ms_gemm;
        stats->phase_epilogue_ms = ms_epi;
        stats->phase_reconstruct_ms = ms_rec;
    }
    return Status::Ok;
}

} // namespace cuda
} // namespace ozaki
