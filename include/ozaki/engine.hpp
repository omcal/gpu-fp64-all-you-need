#pragma once

#include "ozaki/backend.hpp"
#include "ozaki/crt.hpp"
#include "ozaki/exactness.hpp"
#include "ozaki/form.hpp"
#include "ozaki/optimizer.hpp"
#include "ozaki/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace ozaki {

struct EngineOptions {
    Format format = Format::INT8;
    std::optional<AccumulatorType> accumulator; // nullopt => default for format
    EpilogueOrder epilogue_order = EpilogueOrder::ReduceThenCombine;
    uint32_t extra_bits_d = 0;                  // 53 + d bits lossless mode (Section VIII-C)

    // Slabbing (Section V-B):
    //   0 => auto: single call if K <= kappa_acc, otherwise split into slabs of Kt <= kappa_acc
    //  >0 => explicit caller slab size Kt (must satisfy Kt <= kappa_acc)
    uint64_t slab_kt = 0;

    // Small-problem native FP64 fallback threshold on M*N*K (Section VIII-A/B).
    // Set to 0 to force Ozaki-II emulation at all sizes (recommended in unit tests).
    uint64_t native_fallback_flops_threshold = 0;

    // Optional explicit configuration (overrides automatic scheme optimization)
    std::optional<Configuration> explicit_config;

    // Strict check in CPU backend (detects any rounding/overflow inside accumulators)
    bool verify_config_on_build = true;
};

// Reusable workspace holding planes, channel residues, and single-channel accumulators
// (Section V-A: channels execute sequentially so accumulator memory is reused across channels).
struct HostWorkspace {
    std::vector<int32_t> mu_exp;          // size M (row exponents s_i^A)
    std::vector<int32_t> nu_exp;          // size N (col exponents s_j^B)
    std::vector<int32_t> plane_u;         // max_unique_a * M * K_slab
    std::vector<int32_t> plane_v;         // max_unique_b * K_slab * N
    std::vector<int32_t> acc_i32;         // max_accumulators * M * N
    std::vector<float>   acc_f32;         // max_accumulators * M * N
    std::vector<uint32_t> residues;       // num_channels * M * N (stored as [elem * num_channels + ch])
};

struct ExecutionStats {
    uint32_t num_channels = 0;
    uint32_t total_gemms_per_slab = 0;
    uint64_t num_slabs = 0;
    uint64_t total_gemms_executed = 0;
    uint64_t k_max = 0;
    bool used_native_fallback = false;

    // Optional per-phase timing breakdown in ms (populated when profile_phases == true)
    double phase_scale_ms = 0.0;
    double phase_reduce_ms = 0.0;
    double phase_gemm_ms = 0.0;
    double phase_epilogue_ms = 0.0;
    double phase_reconstruct_ms = 0.0;
};

// Precompiled execution plan for a specific Configuration (caches Barrett & CRT tables)
class CompiledPlan {
public:
    CompiledPlan() = default;
    static Status create(
        const Configuration& config,
        CompiledPlan& out_plan,
        bool verify_forms = false);

    const Configuration& config() const noexcept { return config_; }
    const CrtPlan& crt() const noexcept { return crt_; }
    const std::vector<BarrettParams>& barrett() const noexcept { return barrett_; }
    const ExactnessReport& base_exactness() const noexcept { return base_exactness_; }

private:
    Configuration config_;
    CrtPlan crt_;
    std::vector<BarrettParams> barrett_;
    ExactnessReport base_exactness_;
};

// High-level 5-phase Ozaki-II Execution Engine (Section V-A):
//   1. Scale       (row mu, col nu)
//   2. Reduce      (scale + trunc + Barrett mod m + unique plane encoding)
//   3. GEMMs       (W_k = U_k * V_k into accumulator arrays, with optional Kt slabbing)
//   4. Epilogue    (R |> C or C |> R modulo m, plus slab residue addition)
//   5. Reconstruct (exact CRT + single FP64 rounding + unscale + alpha/beta C update)
class Engine {
public:
    explicit Engine(EngineOptions options = {},
                    std::shared_ptr<GemmBackend> backend = nullptr);

    const EngineOptions& options() const noexcept { return options_; }
    void set_options(EngineOptions options);

    // Full BLAS-compatible DGEMM:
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
        double* C, size_t ldc,
        ExecutionStats* stats = nullptr);

    // Simple C = A * B (RowMajor, NoTrans)
    Status matmul(
        size_t M, size_t N, size_t K,
        const double* A,
        const double* B,
        double* C,
        ExecutionStats* stats = nullptr);

    // Resolve (or look up cached) compiled plan for inner dimension K
    Status get_or_build_plan(uint64_t K, std::shared_ptr<const CompiledPlan>& out_plan);

private:
    EngineOptions options_;
    std::shared_ptr<GemmBackend> backend_;
    HostWorkspace workspace_;
    std::mutex mutex_;

    // Cached optimal plans covering ranges [1, K_max]
    std::vector<std::shared_ptr<const CompiledPlan>> cached_plans_;
};

// Exact reference FP64 DGEMM (native baseline & fallback)
void native_dgemm(
    Layout layout,
    Transpose trans_a,
    Transpose trans_b,
    size_t M, size_t N, size_t K,
    double alpha,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double beta,
    double* C, size_t ldc);

// Exact FP64 scaling helper (shared by CPU engine and tests):
// Returns exponent shift s such that max_val * 2^s < 2^(53 + d), or 0 if max_val == 0.
int32_t compute_shared_scale_exponent(double max_abs, uint32_t extra_bits_d = 0) noexcept;

// Exact reduce of scaled-and-truncated double x by 2^scale_exp modulo m (works for arbitrary d >= 0,
// no overflow even for subnormals or 1e308, exact truncation toward zero!).
// Returns residue in [0, m).
uint32_t scale_trunc_mod(double x, int32_t scale_exp, const BarrettParams& bp) noexcept;

} // namespace ozaki
