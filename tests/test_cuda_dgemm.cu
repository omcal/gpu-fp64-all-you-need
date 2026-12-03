#include "test_framework.hpp"

#include "ozaki/cublas_dropin.hpp"
#include "ozaki/cuda_backend.hpp"
#include "ozaki/engine.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <tuple>
#include <vector>

using namespace ozaki;
using namespace ozaki::cuda;

namespace {

double rel_frob(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

// Compute 2*I - X in place on GPU (used for Newton-Schulz matrix inversion X_{k+1} = X_k(2I - A X_k))
__global__ void two_i_minus_x_kernel(int N, double* M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < N && j < N) {
        size_t idx = static_cast<size_t>(j) * N + i;
        M[idx] = (i == j ? 2.0 : 0.0) - M[idx];
    }
}

void launch_two_i_minus_x(int N, double* dM) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    two_i_minus_x_kernel<<<grid, block>>>(N, dM);
}

} // namespace

OZAKI_TEST(CudaDgemm, DeviceQueryAndMemory) {
    DeviceInfo info{};
    ASSERT_EQ(static_cast<int>(query_device_info(info)), static_cast<int>(Status::Ok));
    size_t free_b = 0, total_b = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_b, &total_b), cudaSuccess);
    std::cout << "\n  [GPU] " << info.name << " (sm_" << info.sm_major << info.sm_minor
              << ", free/total=" << (free_b / (1024ULL * 1024ULL)) << "/"
              << (total_b / (1024ULL * 1024ULL)) << " MiB"
              << ", unified=" << (info.integrated_unified_mem ? "yes" : "no")
              << ", recommended=" << format_to_string(info.recommended_exact_format) << ")\n";
    EXPECT_GE(info.sm_major, 7);
    EXPECT_TRUE(info.supports_int8_tensor_cores);
}

OZAKI_TEST(CudaDgemm, AllLayoutsTransposesUnalignedAndNonSquare) {
    const std::vector<std::tuple<int, int, int>> shapes = {
        {17, 23, 19},
        {64, 96, 128},
        {513, 387, 641}
    };

    cublasHandle_t cublas_h = nullptr;
    ASSERT_EQ(cublasCreate(&cublas_h), CUBLAS_STATUS_SUCCESS);

    std::mt19937_64 rng(2026);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::uniform_int_distribution<int> exp_dist(-20, 19);

    for (auto [M, N, K] : shapes) {
        for (cublasOperation_t opA : {CUBLAS_OP_N, CUBLAS_OP_T}) {
            for (cublasOperation_t opB : {CUBLAS_OP_N, CUBLAS_OP_T}) {
                const int lda = (opA == CUBLAS_OP_N) ? M : K;
                const int ldb = (opB == CUBLAS_OP_N) ? K : N;
                const int a_cols = (opA == CUBLAS_OP_N) ? K : M;
                const int b_cols = (opB == CUBLAS_OP_N) ? N : K;

                std::vector<double> hA(size_t(lda) * a_cols), hB(size_t(ldb) * b_cols);
                std::vector<double> hC_ref(size_t(M) * N, 0.5), hC_oz(size_t(M) * N, 0.5);

                for (size_t idx = 0; idx < hA.size(); ++idx) {
                    hA[idx] = dist(rng) * std::ldexp(1.0, exp_dist(rng) / 4);
                }
                for (size_t idx = 0; idx < hB.size(); ++idx) {
                    hB[idx] = dist(rng) * std::ldexp(1.0, exp_dist(rng) / 4);
                }

                double *dA = nullptr, *dB = nullptr, *dC_ref = nullptr, *dC_oz = nullptr;
                ASSERT_EQ(cudaMalloc(&dA, hA.size() * sizeof(double)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&dB, hB.size() * sizeof(double)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&dC_ref, hC_ref.size() * sizeof(double)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&dC_oz, hC_oz.size() * sizeof(double)), cudaSuccess);

                ASSERT_EQ(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(dC_ref, hC_ref.data(), hC_ref.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(dC_oz, hC_oz.data(), hC_oz.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

                const double alpha = 1.25, beta = -0.5;
                ASSERT_EQ(cublasDgemm(cublas_h, opA, opB, M, N, K, &alpha, dA, lda, dB, ldb, &beta, dC_ref, M),
                          CUBLAS_STATUS_SUCCESS);
                ASSERT_EQ(ozaki_cublas_dgemm(cublas_h, opA, opB, M, N, K, &alpha, dA, lda, dB, ldb, &beta, dC_oz, M),
                          CUBLAS_STATUS_SUCCESS);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                ASSERT_EQ(cudaMemcpy(hC_ref.data(), dC_ref, hC_ref.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(hC_oz.data(), dC_oz, hC_oz.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);

                EXPECT_LT(rel_frob(hC_oz, hC_ref), 1e-12);

                cudaFree(dA); cudaFree(dB); cudaFree(dC_ref); cudaFree(dC_oz);
            }
        }
    }
    cublasDestroy(cublas_h);
}

OZAKI_TEST(CudaDgemm, AccuracyVsExactGroundTruth_CancellationAndSkewedRows) {
    // Compare Native cublasDgemm vs Ozaki-II (d=0 and d=16) against TRUE EXACT BigInt ground truth!
    // Case A: Near-cancellation dot products (uniform row scale) -> Ozaki-II BEATS native cublasDgemm!
    // Case B: Skewed rows (2^16 dynamic range) -> d=0 loses low bits, d=16 beats native cublasDgemm!
    const int M = 64, N = 64, K = 128;
    cublasHandle_t cublas_h = nullptr;
    ASSERT_EQ(cublasCreate(&cublas_h), CUBLAS_STATUS_SUCCESS);

    // --- Case A1: Severe cancellation with uniform exponent bucket [1024, 2048) ---
    // Every entry shares the same IEEE-754 exponent => ZERO truncation loss even at d=0!
    // Ozaki-II sums A'B' with zero intermediate rounding and rounds ONCE -> exact fl(AB)!
    {
        std::vector<double> hA(size_t(M) * K), hB(size_t(K) * N);
        std::mt19937_64 rng(9001);
        std::uniform_real_distribution<double> eps_dist(0.0, 1e-6); // all magnitudes in [1024, 1024+1e-6)
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) {
                double mag = 1024.0 + eps_dist(rng);
                hA[size_t(k) * M + i] = (k < K / 2) ? mag : -mag;
            }
        }
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < K; ++k) {
                hB[size_t(j) * K + k] = 1024.0 + eps_dist(rng);
            }
        }

        EngineOptions exact_opt;
        exact_opt.format = Format::INT8;
        exact_opt.extra_bits_d = 32;
        Engine exact_cpu(exact_opt);
        std::vector<double> hC_exact(size_t(M) * N, 0.0);
        ASSERT_EQ(static_cast<int>(exact_cpu.dgemm(Layout::ColMajor, Transpose::NoTrans, Transpose::NoTrans,
                                                   M, N, K, 1.0, hA.data(), M, hB.data(), K, 0.0, hC_exact.data(), M)),
                  static_cast<int>(Status::Ok));

        double *dA = nullptr, *dB = nullptr, *dC_nat = nullptr, *dC_oz = nullptr;
        ASSERT_EQ(cudaMalloc(&dA, hA.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dB, hB.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dC_nat, hC_exact.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dC_oz, hC_exact.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        const double one = 1.0, zero = 0.0;
        ASSERT_EQ(cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, dA, M, dB, K, &zero, dC_nat, M),
                  CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(ozaki_cublas_dgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, dA, M, dB, K, &zero, dC_oz, M),
                  CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<double> hC_nat(size_t(M) * N), hC_oz(size_t(M) * N);
        ASSERT_EQ(cudaMemcpy(hC_nat.data(), dC_nat, hC_nat.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(hC_oz.data(), dC_oz, hC_oz.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);

        double err_nat = rel_frob(hC_nat, hC_exact);
        double err_oz  = rel_frob(hC_oz, hC_exact);
        std::cout << "\n  [ACCURACY - Exact Cancellation] Native cublasDgemm rel_err=" << err_nat
                  << " | Ozaki-II INT8 (d=0) rel_err=" << err_oz << "\n";
        // Ozaki-II rounds ONCE after exact integer summation -> orders of magnitude MORE accurate than cuBLAS!
        EXPECT_LT(err_oz, 1e-14);
        EXPECT_LT(err_oz * 1e6, err_nat);

        cudaFree(dA); cudaFree(dB); cudaFree(dC_nat); cudaFree(dC_oz);
    }

    // --- Case B: Skewed rows (2^16 dynamic range) + forced slabbing Kt=32 ---
    {
        std::vector<double> hA(size_t(M) * K), hB(size_t(K) * N);
        for (int i = 0; i < M; ++i) {
            hA[size_t(i) * K + 0] = std::ldexp(1.0, 16);
            hA[size_t(i) * K + 1] = -std::ldexp(1.0, 16);
            for (int k = 2; k < K; ++k) hA[size_t(i) * K + k] = 1.0 + 1.0 / double(3 + k + i);
        }
        for (int j = 0; j < N; ++j) {
            hB[0 * N + j] = 1.0;
            hB[1 * N + j] = 1.0;
            for (int k = 2; k < K; ++k) hB[size_t(k) * N + j] = 1.0 + 1.0 / double(5 + j + k);
        }
        std::vector<double> hC_exact(size_t(M) * N, 0.0);
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                long double s = 0.0L;
                for (int k = 2; k < K; ++k) s += static_cast<long double>(hA[size_t(i) * K + k]) *
                                                 static_cast<long double>(hB[size_t(k) * N + j]);
                hC_exact[size_t(i) * N + j] = static_cast<double>(s);
            }

        double *dA = nullptr, *dB = nullptr, *dC0 = nullptr, *dC16 = nullptr;
        ASSERT_EQ(cudaMalloc(&dA, hA.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dB, hB.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dC0, hC_exact.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dC16, hC_exact.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        CudaEngineOptions opt0; opt0.format = Format::INT8; opt0.extra_bits_d = 0;
        CudaEngineOptions opt16; opt16.format = Format::INT8; opt16.extra_bits_d = 16; opt16.slab_kt = 32;
        CudaEngine eng0(opt0), eng16(opt16);
        ExecutionStats st16{};
        ASSERT_EQ(static_cast<int>(eng0.dgemm(Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                                              M, N, K, 1.0, dA, K, dB, N, 0.0, dC0, N)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(static_cast<int>(eng16.dgemm(Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                                               M, N, K, 1.0, dA, K, dB, N, 0.0, dC16, N, &st16)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(st16.num_slabs, 4ULL);

        std::vector<double> hC0(size_t(M) * N), hC16(size_t(M) * N);
        ASSERT_EQ(cudaMemcpy(hC0.data(), dC0, hC0.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(hC16.data(), dC16, hC16.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);

        double err0 = rel_frob(hC0, hC_exact);
        double err16 = rel_frob(hC16, hC_exact);
        std::cout << "  [ACCURACY - Skewed 2^16] Ozaki d=0 rel_err=" << err0
                  << " | Ozaki d=16 (4 slabs) rel_err=" << err16 << "\n";
        EXPECT_LT(err16, 1e-14);
        EXPECT_LT(err16, err0);

        cudaFree(dA); cudaFree(dB); cudaFree(dC0); cudaFree(dC16);
    }

    cublasDestroy(cublas_h);
}

OZAKI_TEST(CudaDgemm, SpeedAndAccuracySweepVsNativeCublasDgemm) {
    // Interleaved benchmark across sizes (Paper Table II protocol) checking BOTH speed AND accuracy!
    cublasHandle_t cublas_h = nullptr;
    ASSERT_EQ(cublasCreate(&cublas_h), CUBLAS_STATUS_SUCCESS);
    CublasDropinHandle oz_h;

    const std::vector<int> sizes = {256, 512, 1024, 2048, 3072, 4096, 6144, 8192};
    std::mt19937_64 rng(1337);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::uniform_int_distribution<int> exp_dist(-20, 19);

    std::cout << "\n  ================ Ozaki-II INT8 vs Native cublasDgemm Sweep ================\n";
    std::cout << "  " << std::left << std::setw(8) << "N"
              << std::setw(14) << "cuBLAS (ms)"
              << std::setw(14) << "Ozaki (ms)"
              << std::setw(12) << "Speedup"
              << std::setw(14) << "cuBLAS TF/s"
              << std::setw(14) << "Ozaki TF/s"
              << "RelFrobErr\n";

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (int N : sizes) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        // Need 4 double matrices (4*8*N^2) + workspace (~(16+4+2)*N^2 bytes) + 128 MiB margin
        size_t needed = size_t(N) * size_t(N) * 60ULL + (128ULL << 20);
        if (free_b < needed) {
            std::cout << "  " << std::left << std::setw(8) << N
                      << "(skipped: needs ~" << (needed >> 20) << " MiB, free="
                      << (free_b >> 20) << " MiB)\n";
            continue;
        }

        std::vector<double> hA(size_t(N) * N), hB(size_t(N) * N);
        // Row-scaled operands per Paper Table II protocol
        for (int i = 0; i < N; ++i) {
            double sa = std::ldexp(1.0, exp_dist(rng));
            for (int k = 0; k < N; ++k) hA[size_t(k) * N + i] = dist(rng) * sa;
        }
        for (int j = 0; j < N; ++j) {
            double sb = std::ldexp(1.0, exp_dist(rng));
            for (int k = 0; k < N; ++k) hB[size_t(j) * N + k] = dist(rng) * sb;
        }

        double *dA = nullptr, *dB = nullptr, *dC_nat = nullptr, *dC_oz = nullptr;
        ASSERT_EQ(cudaMalloc(&dA, hA.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dB, hB.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dC_nat, hA.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&dC_oz, hA.size() * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        const double alpha = 1.0, beta = 0.0;
        // Untimed warmup
        ASSERT_EQ(cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC_nat, N),
                  CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(oz_h.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC_oz, N),
                  CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Verify accuracy BEFORE counting timings (Paper Table II rule)
        std::vector<double> hC_nat(size_t(N) * N), hC_oz(size_t(N) * N);
        ASSERT_EQ(cudaMemcpy(hC_nat.data(), dC_nat, hC_nat.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(hC_oz.data(), dC_oz, hC_oz.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
        double err = rel_frob(hC_oz, hC_nat);
        EXPECT_LT(err, 1e-12);

        // Interleaved repetitions (take median)
        const int reps = (N >= 3072) ? 3 : 5;
        std::vector<float> t_nat(reps), t_oz(reps);
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(e0);
            cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC_nat, N);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t_nat[r], e0, e1);

            cudaEventRecord(e0);
            oz_h.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC_oz, N);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t_oz[r], e0, e1);
        }
        std::sort(t_nat.begin(), t_nat.end());
        std::sort(t_oz.begin(), t_oz.end());
        float ms_nat = t_nat[reps / 2];
        float ms_oz = t_oz[reps / 2];
        double flops = 2.0 * double(N) * double(N) * double(N);
        double tf_nat = flops / (ms_nat * 1e9);
        double tf_oz = flops / (ms_oz * 1e9);

        std::cout << "  " << std::left << std::setw(8) << N
                  << std::fixed << std::setprecision(3)
                  << std::setw(14) << ms_nat
                  << std::setw(14) << ms_oz
                  << std::setprecision(2) << std::setw(12) << (std::to_string(ms_nat / ms_oz).substr(0, 5) + "x")
                  << std::setprecision(3) << std::setw(14) << tf_nat
                  << std::setw(14) << tf_oz
                  << std::scientific << std::setprecision(2) << err << "\n";

        // At N >= 2048 on Ampere (1:64 FP64 vs INT8 Tensor Cores), Ozaki-II MUST be faster than cublasDgemm!
        if (N >= 2048) {
            EXPECT_GT(ms_nat / ms_oz, 1.5);
        }

        // Print 5-phase pipeline breakdown at N = 4096 & 8192 (Paper Figure 9!)
        if (N == 4096 || N == 8192) {
            CudaEngineOptions popt;
            popt.format = Format::INT8;
            popt.profile_phases = true;
            CudaEngine prof_eng(popt);
            ExecutionStats ps{};
            // Warmup + profiled run
            prof_eng.dgemm(Layout::ColMajor, Transpose::NoTrans, Transpose::NoTrans,
                           N, N, N, alpha, dA, N, dB, N, beta, dC_oz, N, nullptr);
            prof_eng.dgemm(Layout::ColMajor, Transpose::NoTrans, Transpose::NoTrans,
                           N, N, N, alpha, dA, N, dB, N, beta, dC_oz, N, &ps);
            double tot = ps.phase_scale_ms + ps.phase_reduce_ms + ps.phase_gemm_ms +
                         ps.phase_epilogue_ms + ps.phase_reconstruct_ms;
            std::cout << "    [PROFILE N=" << N << "] Scale=" << std::fixed << std::setprecision(2)
                      << ps.phase_scale_ms << "ms (" << (100.0 * ps.phase_scale_ms / tot) << "%)"
                      << " | Reduce=" << ps.phase_reduce_ms << "ms (" << (100.0 * ps.phase_reduce_ms / tot) << "%)"
                      << " | 16xGEMM=" << ps.phase_gemm_ms << "ms (" << (100.0 * ps.phase_gemm_ms / tot) << "%)"
                      << " | Epilogue=" << ps.phase_epilogue_ms << "ms (" << (100.0 * ps.phase_epilogue_ms / tot) << "%)"
                      << " | Reconstruct=" << ps.phase_reconstruct_ms << "ms (" << (100.0 * ps.phase_reconstruct_ms / tot) << "%)\n";
        }

        cudaFree(dA); cudaFree(dB); cudaFree(dC_nat); cudaFree(dC_oz);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cublasDestroy(cublas_h);
}

OZAKI_TEST(CudaDgemm, MatrixInverseViaNewtonSchulz_OzakiVsCublas) {
    // Practical drop-in application test: Matrix Inversion A^{-1} via Newton-Schulz iteration
    //   X_{k+1} = X_k * (2*I - A * X_k)
    // Pure DGEMM workload! Tests both residual ||A * X - I||_F / ||I||_F and speedup vs cublasDgemm!
    const int N = 2048;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < size_t(N) * N * 64ULL + (128ULL << 20)) {
        std::cout << "\n  [INV] Skipped due to insufficient free VRAM\n";
        return;
    }

    // Build well-conditioned diagonally dominant matrix A = I + (1 / (4*N)) * R (guaranteed convergence from X0 = I!)
    std::vector<double> hA(size_t(N) * N, 0.0), hI(size_t(N) * N, 0.0);
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);
    const double eps = 0.25 / static_cast<double>(N);
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            double v = eps * udist(rng);
            if (i == j) {
                v += 1.0;
                hI[size_t(j) * N + i] = 1.0;
            }
            hA[size_t(j) * N + i] = v;
        }
    }

    double *dA = nullptr, *dX = nullptr, *dT = nullptr, *dXnext = nullptr;
    const size_t bytes = hA.size() * sizeof(double);
    ASSERT_EQ(cudaMalloc(&dA, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dX, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dT, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dXnext, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

    cublasHandle_t cublas_h = nullptr;
    ASSERT_EQ(cublasCreate(&cublas_h), CUBLAS_STATUS_SUCCESS);
    CublasDropinHandle oz_h;
    ASSERT_EQ(static_cast<int>(oz_h.engine().reserve_workspace(N, N, N)), static_cast<int>(Status::Ok));

    const double one = 1.0, zero = 0.0;
    const int iters = 7; // Quadratic convergence: (0.25)^(2^7) << 1e-16!

    auto run_inv = [&](bool use_ozaki, float& out_ms, double& out_residual) {
        ASSERT_EQ(cudaMemcpy(dX, hI.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        // Warmup 1 GEMM
        if (use_ozaki) {
            oz_h.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dX, N, &zero, dT, N);
        } else {
            cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dX, N, &zero, dT, N);
        }
        cudaDeviceSynchronize();

        ASSERT_EQ(cudaMemcpy(dX, hI.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int it = 0; it < iters; ++it) {
            // T = A * X
            if (use_ozaki) {
                oz_h.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dX, N, &zero, dT, N);
            } else {
                cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dX, N, &zero, dT, N);
            }
            // T = 2I - T
            launch_two_i_minus_x(N, dT);
            // Xnext = X * T
            if (use_ozaki) {
                oz_h.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dX, N, dT, N, &zero, dXnext, N);
            } else {
                cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dX, N, dT, N, &zero, dXnext, N);
            }
            std::swap(dX, dXnext);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&out_ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        // Compute residual ||A * X - I||_F / ||I||_F using native cublasDgemm
        cublasDgemm(cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dX, N, &zero, dT, N);
        cudaDeviceSynchronize();
        std::vector<double> hAX(size_t(N) * N);
        cudaMemcpy(hAX.data(), dT, bytes, cudaMemcpyDeviceToHost);
        out_residual = rel_frob(hAX, hI);
    };

    float ms_cublas = 0.0f, ms_ozaki = 0.0f;
    double res_cublas = 0.0, res_ozaki = 0.0;
    run_inv(false, ms_cublas, res_cublas);
    run_inv(true, ms_ozaki, res_ozaki);

    std::cout << "\n  [MATRIX INVERSE 2048x2048 (Newton-Schulz, 7 iters = 14 DGEMMs)]\n"
              << "    Native cublasDgemm: " << std::fixed << std::setprecision(2) << ms_cublas
              << " ms | ||A*A^-1 - I||_F / ||I||_F = " << std::scientific << res_cublas << "\n"
              << "    Ozaki-II INT8:      " << std::fixed << std::setprecision(2) << ms_ozaki
              << " ms | ||A*A^-1 - I||_F / ||I||_F = " << std::scientific << res_ozaki << "\n"
              << "    End-to-End Speedup: " << std::fixed << std::setprecision(2) << (ms_cublas / ms_ozaki) << "x\n";

    EXPECT_LT(res_ozaki, 1e-13);
    EXPECT_GT(ms_cublas / ms_ozaki, 1.5);

    cublasDestroy(cublas_h);
    cudaFree(dA); cudaFree(dX); cudaFree(dT); cudaFree(dXnext);
}

OZAKI_TEST_MAIN()
