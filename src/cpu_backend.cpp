#include "ozaki/backend.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace ozaki {

Status CpuReferenceBackend::gemm_i32(
    size_t M, size_t N, size_t K,
    const int32_t* U, size_t ldu,
    const int32_t* V, size_t ldv,
    int32_t* C_acc, size_t ldc,
    bool accumulate) {
    ++gemm_calls_;
    constexpr int64_t kMaxI32 = (int64_t{1} << 31) - 1;
    constexpr int64_t kMinI32 = -kMaxI32; // Paper exactness symmetric interval [-Lambda, Lambda]

    if (!strict_check_) {
        for (size_t i = 0; i < M; ++i) {
            int32_t* c_row = C_acc + i * ldc;
            if (!accumulate) {
                for (size_t j = 0; j < N; ++j) c_row[j] = 0;
            }
            const int32_t* u_row = U + i * ldu;
            for (size_t k = 0; k < K; ++k) {
                const int32_t u_ik = u_row[k];
                if (u_ik == 0) continue;
                const int32_t* v_row = V + k * ldv;
                for (size_t j = 0; j < N; ++j) {
                    c_row[j] += u_ik * v_row[j];
                }
            }
        }
        return Status::Ok;
    }

    // Strict exactness verification mode: verify every intermediate sum stays in [-Lambda, Lambda]
    for (size_t i = 0; i < M; ++i) {
        int32_t* c_row = C_acc + i * ldc;
        const int32_t* u_row = U + i * ldu;
        for (size_t j = 0; j < N; ++j) {
            int64_t sum = accumulate ? static_cast<int64_t>(c_row[j]) : 0;
            for (size_t k = 0; k < K; ++k) {
                int64_t prod = static_cast<int64_t>(u_row[k]) * static_cast<int64_t>(V[k * ldv + j]);
                if (prod < kMinI32 || prod > kMaxI32) {
                    return Status::AccumulatorOverflow;
                }
                sum += prod;
                if (sum < kMinI32 || sum > kMaxI32) {
                    return Status::AccumulatorOverflow;
                }
            }
            c_row[j] = static_cast<int32_t>(sum);
        }
    }
    return Status::Ok;
}

Status CpuReferenceBackend::gemm_f32(
    size_t M, size_t N, size_t K,
    const int32_t* U, size_t ldu,
    const int32_t* V, size_t ldv,
    float* C_acc, size_t ldc,
    bool accumulate) {
    ++gemm_calls_;
    constexpr int64_t kMaxF32 = int64_t{1} << 24;
    constexpr int64_t kMinF32 = -kMaxF32;

    if (!strict_check_) {
        for (size_t i = 0; i < M; ++i) {
            float* c_row = C_acc + i * ldc;
            if (!accumulate) {
                for (size_t j = 0; j < N; ++j) c_row[j] = 0.0f;
            }
            const int32_t* u_row = U + i * ldu;
            for (size_t k = 0; k < K; ++k) {
                const float u_ik = static_cast<float>(u_row[k]);
                if (u_ik == 0.0f) continue;
                const int32_t* v_row = V + k * ldv;
                for (size_t j = 0; j < N; ++j) {
                    c_row[j] += u_ik * static_cast<float>(v_row[j]);
                }
            }
        }
        return Status::Ok;
    }

    // Strict exactness verification mode: verify exact integer equality between FP32 and int64!
    for (size_t i = 0; i < M; ++i) {
        float* c_row = C_acc + i * ldc;
        const int32_t* u_row = U + i * ldu;
        for (size_t j = 0; j < N; ++j) {
            float fsum = accumulate ? c_row[j] : 0.0f;
            int64_t isum = accumulate ? static_cast<int64_t>(c_row[j]) : 0;
            for (size_t k = 0; k < K; ++k) {
                int64_t iprod = static_cast<int64_t>(u_row[k]) * static_cast<int64_t>(V[k * ldv + j]);
                float fprod = static_cast<float>(u_row[k]) * static_cast<float>(V[k * ldv + j]);
                isum += iprod;
                fsum += fprod;
                if (isum < kMinF32 || isum > kMaxF32 || static_cast<int64_t>(fsum) != isum) {
                    return Status::AccumulatorOverflow;
                }
            }
            c_row[j] = fsum;
        }
    }
    return Status::Ok;
}

} // namespace ozaki
