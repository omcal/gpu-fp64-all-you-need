#pragma once

#include "ozaki/alphabet.hpp"
#include "ozaki/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace ozaki {

// Abstract low-precision GEMM backend interface.
// Computes C_acc += U * V (accumulate=true) or C_acc = U * V (accumulate=false),
// where U is M x K_slab (row-major) and V is K_slab x N (row-major),
// entries of U and V are integer alphabet elements (scaled by 2^{e_S}),
// and C_acc is M x N (row-major) in the accumulator format (INT32 or FP32).
class GemmBackend {
public:
    virtual ~GemmBackend() = default;

    virtual std::string name() const = 0;
    virtual bool supports_format(Format fmt, AccumulatorType acc) const noexcept = 0;

    // Accumulate integer product U (M x K, row-major) * V (K x N, row-major) into acc_out (M x N, row-major).
    // If accumulate == true, adds into existing values in acc_out.
    // Returns Status::AccumulatorOverflow if exactness violation is detected (e.g. in strict CPU verifier mode).
    virtual Status gemm_i32(
        size_t M, size_t N, size_t K,
        const int32_t* U, size_t ldu,
        const int32_t* V, size_t ldv,
        int32_t* C_acc, size_t ldc,
        bool accumulate) = 0;

    virtual Status gemm_f32(
        size_t M, size_t N, size_t K,
        const int32_t* U, size_t ldu,
        const int32_t* V, size_t ldv,
        float* C_acc, size_t ldc,
        bool accumulate) = 0;
};

// Exact portable C++17 CPU reference backend.
// Supports ALL formats and BOTH INT32 & FP32 accumulators.
// When strict_exactness_check == true, verifies every partial accumulation stays
// strictly within [-Lambda, Lambda] with zero rounding or overflow!
class CpuReferenceBackend final : public GemmBackend {
public:
    explicit CpuReferenceBackend(bool strict_exactness_check = false) noexcept
        : strict_check_(strict_exactness_check) {}

    std::string name() const override { return "CpuReferenceBackend"; }
    bool supports_format(Format, AccumulatorType) const noexcept override { return true; }

    Status gemm_i32(
        size_t M, size_t N, size_t K,
        const int32_t* U, size_t ldu,
        const int32_t* V, size_t ldv,
        int32_t* C_acc, size_t ldc,
        bool accumulate) override;

    Status gemm_f32(
        size_t M, size_t N, size_t K,
        const int32_t* U, size_t ldu,
        const int32_t* V, size_t ldv,
        float* C_acc, size_t ldc,
        bool accumulate) override;

    uint64_t gemm_call_count() const noexcept { return gemm_calls_; }
    void reset_counters() noexcept { gemm_calls_ = 0; }

private:
    bool strict_check_ = false;
    uint64_t gemm_calls_ = 0;
};

} // namespace ozaki
