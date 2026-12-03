#include "test_framework.hpp"

#include "ozaki/signal_ops.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using ozaki::BoundaryMode;
using ozaki::ScanAccuracy;
using ozaki::Status;
using ozaki::StencilMode;
using ozaki::cuda::SignalWorkspace;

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

// Baseline naive GPU moving average using CUB inclusive scan + diff kernel (for fair benchmark!)
__global__ void diff_ma_from_scan_kernel(
    const double* __restrict__ scan, double* __restrict__ out,
    size_t len, size_t radius, size_t guard) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    size_t r_end = (i + radius < len) ? (i + radius) : (len - 1);
    double total = scan[r_end] - ((i > radius) ? scan[i - radius - 1] : 0.0);
    size_t count = r_end - ((i > radius) ? (i - radius) : 0) + 1;
    if (guard > 0) {
        size_t g_end = (i + guard < len) ? (i + guard) : (len - 1);
        double g_sum = scan[g_end] - ((i > guard) ? scan[i - guard - 1] : 0.0);
        size_t g_cnt = g_end - ((i > guard) ? (i - guard) : 0) + 1;
        total -= g_sum;
        count -= g_cnt;
    }
    out[i] = (count > 0) ? (total / static_cast<double>(count)) : 0.0;
}

// Naive 2D FP64 sliding-window moving average with 2D guard exclusion (baseline for benchmark!)
__global__ void naive_2d_ma_guard_fp64_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t H, size_t W,
    int ry, int rx, int gy, int gx) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const size_t b = blockIdx.z;
    if (b >= batch || y >= static_cast<int>(H) || x >= static_cast<int>(W)) return;
    const double* pin = in + b * H * W;
    const int r0 = (y - ry > 0) ? (y - ry) : 0;
    const int r1 = (y + ry < static_cast<int>(H) - 1) ? (y + ry) : (static_cast<int>(H) - 1);
    const int c0 = (x - rx > 0) ? (x - rx) : 0;
    const int c1 = (x + rx < static_cast<int>(W) - 1) ? (x + rx) : (static_cast<int>(W) - 1);
    double sum = 0.0;
    int cnt = 0;
    for (int r = r0; r <= r1; ++r) {
        const bool in_gy = (gy >= 0) && (r >= y - gy && r <= y + gy);
        const double* prow = pin + static_cast<size_t>(r) * W;
        for (int c = c0; c <= c1; ++c) {
            if (in_gy && c >= x - gx && c <= x + gx) continue;
            sum += prow[c];
            ++cnt;
        }
    }
    out[(b * H + y) * W + x] = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
}

} // namespace

OZAKI_TEST(CudaSignal, PrefixSum1DAndBatchedVsCub_SpeedAndSpikeAccuracy) {
    // 1. Accuracy under +1e15 / -1e15 spikes vs CUB DeviceScan::InclusiveSum
    {
        const size_t N = 65536;
        std::vector<double> h_in(N);
        h_in[0] = 1e15;
        for (size_t i = 1; i < N - 1; ++i) h_in[i] = 1.0 + 1.0 / double(i + 3);
        h_in[N - 1] = -1e15;

        long double true_sum = 0.0L;
        for (size_t i = 1; i < N - 1; ++i) true_sum += static_cast<long double>(h_in[i]);
        const double expected_last = static_cast<double>(true_sum);

        double *d_in = nullptr, *d_cub = nullptr, *d_exact = nullptr;
        ASSERT_EQ(cudaMalloc(&d_in, N * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_cub, N * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_exact, N * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), N * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        // CUB baseline
        void* d_tmp = nullptr;
        size_t tmp_bytes = 0;
        cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_cub, N);
        ASSERT_EQ(cudaMalloc(&d_tmp, tmp_bytes), cudaSuccess);
        ASSERT_EQ(cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_cub, N), cudaSuccess);

        // Ozaki Exact128 GPU scan
        SignalWorkspace ws;
        ASSERT_EQ(static_cast<int>(ozaki::cuda::prefix_sum_1d(
                      d_in, d_exact, N, true, ScanAccuracy::Exact128, &ws)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        double last_cub = 0.0, last_exact = 0.0;
        cudaMemcpy(&last_cub, d_cub + N - 1, sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&last_exact, d_exact + N - 1, sizeof(double), cudaMemcpyDeviceToHost);

        double err_cub = std::fabs(last_cub - expected_last) / std::fabs(expected_last);
        double err_exact = std::fabs(last_exact - expected_last) / std::fabs(expected_last);
        std::cout << "\n  [PREFIX-SUM 1D Spike 1e15, N=" << N << "] "
                  << "CUB FP64 rel_err=" << std::scientific << err_cub
                  << " | Ozaki Exact128 rel_err=" << err_exact << "\n";
        EXPECT_GT(err_cub, 1e-8);
        EXPECT_LT(err_exact, 1e-15);

        cudaFree(d_tmp); cudaFree(d_in); cudaFree(d_cub); cudaFree(d_exact);
    }

    // 2. Speed benchmark: 1D (N = 4M) and Batched (B = 4096 rows x L = 1024) vs CUB!
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    {
        const size_t N = 4ULL * 1024 * 1024; // 4M doubles (32 MiB)
        std::vector<double> h_in(N, 1.25);
        double *d_in = nullptr, *d_out = nullptr;
        ASSERT_EQ(cudaMalloc(&d_in, N * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_out, N * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), N * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        void* d_tmp = nullptr; size_t tmp_bytes = 0;
        cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_out, N);
        ASSERT_EQ(cudaMalloc(&d_tmp, tmp_bytes), cudaSuccess);
        SignalWorkspace ws;

        // Warmup
        cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_out, N);
        ozaki::cuda::prefix_sum_1d(d_in, d_out, N, true, ScanAccuracy::StandardFp64, &ws);
        ozaki::cuda::prefix_sum_1d(d_in, d_out, N, true, ScanAccuracy::Exact128, &ws);
        cudaDeviceSynchronize();

        auto time_fn = [&](auto fn) {
            cudaEventRecord(e0);
            for (int r = 0; r < 10; ++r) fn();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return ms / 10.0f;
        };

        float ms_cub = time_fn([&]() { cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_out, N); });
        float ms_std = time_fn([&]() { ozaki::cuda::prefix_sum_1d(d_in, d_out, N, true, ScanAccuracy::StandardFp64, &ws); });
        float ms_ex  = time_fn([&]() { ozaki::cuda::prefix_sum_1d(d_in, d_out, N, true, ScanAccuracy::Exact128, &ws); });
        double bytes_rw = 2.0 * double(N) * sizeof(double);
        std::cout << "  [BENCH PrefixSum 1D N=4M] CUB=" << std::fixed << std::setprecision(3) << ms_cub
                  << "ms (" << (bytes_rw / (ms_cub * 1e6)) << " GB/s)"
                  << " | Ozaki-Std=" << ms_std << "ms (" << (bytes_rw / (ms_std * 1e6)) << " GB/s)"
                  << " | Ozaki-Exact128=" << ms_ex << "ms (" << (bytes_rw / (ms_ex * 1e6)) << " GB/s)\n";

        cudaFree(d_tmp); cudaFree(d_in); cudaFree(d_out);
    }

    // 3. Batched Row-Wise Prefix-Sum (B = 4096 rows x L = 1024 = 4M doubles):
    //    Single-launch Batched Kernel vs Looped CUB DeviceScan!
    {
        const size_t B = 4096, L = 1024;
        const size_t total = B * L;
        std::vector<double> h_in(total), h_ref(total);
        std::mt19937_64 rng(101);
        std::uniform_real_distribution<double> u(-10.0, 10.0);
        for (double& x : h_in) x = u(rng);
        ASSERT_EQ(static_cast<int>(ozaki::batched_prefix_sum(h_in.data(), h_ref.data(), B, L, true, ScanAccuracy::Exact128)),
                  static_cast<int>(Status::Ok));

        double *d_in = nullptr, *d_out = nullptr;
        ASSERT_EQ(cudaMalloc(&d_in, total * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_out, total * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        void* d_tmp = nullptr; size_t tmp_bytes = 0;
        cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_out, L);
        ASSERT_EQ(cudaMalloc(&d_tmp, tmp_bytes), cudaSuccess);
        SignalWorkspace ws;

        // Verify GPU batched exactness vs CPU reference
        ASSERT_EQ(static_cast<int>(ozaki::cuda::batched_prefix_sum(
                      d_in, d_out, B, L, true, ScanAccuracy::Exact128, &ws)),
                  static_cast<int>(Status::Ok));
        cudaDeviceSynchronize();
        std::vector<double> h_gpu(total);
        cudaMemcpy(h_gpu.data(), d_out, total * sizeof(double), cudaMemcpyDeviceToHost);
        EXPECT_LT(rel_frob(h_gpu, h_ref), 1e-14);

        // Warmup
        for (size_t b = 0; b < B; ++b) cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in + b * L, d_out + b * L, L);
        ozaki::cuda::batched_prefix_sum(d_in, d_out, B, L, true, ScanAccuracy::StandardFp64, &ws);
        ozaki::cuda::batched_prefix_sum(d_in, d_out, B, L, true, ScanAccuracy::Exact128, &ws);
        cudaDeviceSynchronize();

        auto time_fn = [&](auto fn, int reps) {
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) fn();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return ms / float(reps);
        };

        float ms_cub_loop = time_fn([&]() {
            for (size_t b = 0; b < B; ++b)
                cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in + b * L, d_out + b * L, L);
        }, 3);
        float ms_b_std = time_fn([&]() {
            ozaki::cuda::batched_prefix_sum(d_in, d_out, B, L, true, ScanAccuracy::StandardFp64, &ws);
        }, 10);
        float ms_b_ex = time_fn([&]() {
            ozaki::cuda::batched_prefix_sum(d_in, d_out, B, L, true, ScanAccuracy::Exact128, &ws);
        }, 10);

        std::cout << "  [BENCH Batched PrefixSum 4096x1024] Looped-CUB=" << std::fixed << std::setprecision(3)
                  << ms_cub_loop << "ms | Ozaki-Batched-Std=" << ms_b_std << "ms (" << (ms_cub_loop / ms_b_std)
                  << "x) | Ozaki-Batched-Exact128=" << ms_b_ex << "ms (" << (ms_cub_loop / ms_b_ex) << "x)\n";
        EXPECT_GT(ms_cub_loop / ms_b_ex, 5.0);

        cudaFree(d_tmp); cudaFree(d_in); cudaFree(d_out);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

OZAKI_TEST(CudaSignal, MovingAverageWithGuardCells_SpeedAndSpikeImmunity) {
    // Batched 2048 rows x 2048 samples with guard cells and massive spikes!
    const size_t B = 2048, L = 2048;
    const size_t radius = 64, guard = 8;
    const size_t total = B * L;

    std::vector<double> h_in(total, 1.0);
    // Inject a massive 1e15 spike at index 200 of every row!
    for (size_t b = 0; b < B; ++b) {
        for (size_t i = 0; i < L; ++i) {
            h_in[b * L + i] = 1.0 + 0.01 * double((b + i) & 7);
        }
        h_in[b * L + 200] = 1e15;
    }

    // Exact CPU reference for row 0
    std::vector<double> h_ref_row0(L);
    ASSERT_EQ(static_cast<int>(ozaki::moving_average_1d(
                  h_in.data(), h_ref_row0.data(), 1, L, radius, guard,
                  false, BoundaryMode::ZeroPad, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));

    double *d_in = nullptr, *d_out_ex = nullptr, *d_out_std = nullptr, *d_scan = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out_ex, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out_std, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_scan, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    SignalWorkspace ws;
    ASSERT_EQ(static_cast<int>(ozaki::cuda::moving_average_1d(
                  d_in, d_out_std, B, L, radius, guard, false,
                  BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64, &ws)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(static_cast<int>(ozaki::cuda::moving_average_1d(
                  d_in, d_out_ex, B, L, radius, guard, false,
                  BoundaryMode::ZeroPad, ScanAccuracy::Exact128, &ws)),
              static_cast<int>(Status::Ok));
    cudaDeviceSynchronize();

    std::vector<double> h_row0_std(L), h_row0_ex(L);
    cudaMemcpy(h_row0_std.data(), d_out_std, L * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_row0_ex.data(), d_out_ex, L * sizeof(double), cudaMemcpyDeviceToHost);

    // Check accuracy past the spike (indices 300..1900)
    double max_err_std = 0.0, max_err_ex = 0.0;
    for (size_t i = 300; i < 1900; ++i) {
        max_err_std = std::max(max_err_std, std::fabs(h_row0_std[i] - h_ref_row0[i]));
        max_err_ex  = std::max(max_err_ex,  std::fabs(h_row0_ex[i]  - h_ref_row0[i]));
    }
    // Check right AT the spike (index 200: guard excludes spike!)
    double err_at_spike_ex = std::fabs(h_row0_ex[200] - h_ref_row0[200]);

    // Time batched Exact128 vs Standard vs Looped-CUB+Diff
    void* d_tmp = nullptr; size_t tmp_bytes = 0;
    cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in, d_scan, L);
    ASSERT_EQ(cudaMalloc(&d_tmp, tmp_bytes), cudaSuccess);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time_fn = [&](auto fn, int reps) {
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / float(reps);
    };

    float ms_cub = time_fn([&]() {
        for (size_t b = 0; b < B; ++b) {
            cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_in + b * L, d_scan + b * L, L);
            diff_ma_from_scan_kernel<<<(L + 255) / 256, 256>>>(d_scan + b * L, d_out_std + b * L, L, radius, guard);
        }
    }, 2);
    float ms_std = time_fn([&]() {
        ozaki::cuda::moving_average_1d(d_in, d_out_std, B, L, radius, guard, false, BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64, &ws);
    }, 10);
    float ms_ex = time_fn([&]() {
        ozaki::cuda::moving_average_1d(d_in, d_out_ex, B, L, radius, guard, false, BoundaryMode::ZeroPad, ScanAccuracy::Exact128, &ws);
    }, 10);

    std::cout << "\n  [MOVING AVG 2048x2048, R=64, Guard=8, Spike=1e15]\n"
              << "    Post-spike max_err: FP64-Scan=" << std::scientific << max_err_std
              << " | Exact128=" << max_err_ex << " (at spike=" << err_at_spike_ex << ")\n"
              << "    Runtime: Looped-CUB=" << std::fixed << std::setprecision(3) << ms_cub
              << "ms | Ozaki-Std=" << ms_std << "ms (" << (ms_cub / ms_std)
              << "x) | Ozaki-Exact128=" << ms_ex << "ms (" << (ms_cub / ms_ex) << "x)\n";

    EXPECT_LT(max_err_ex, 1e-14);
    EXPECT_LT(err_at_spike_ex, 1e-14);
    EXPECT_GT(max_err_std, 1e-5); // confirms standard FP64 scan got corrupted by the 1e15 spike!

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_tmp); cudaFree(d_in); cudaFree(d_out_ex); cudaFree(d_out_std); cudaFree(d_scan);
}

OZAKI_TEST(CudaSignal, Stencil1DAnd2D_Int32EmulatedVsNativeFp64) {
    // Compare Standard Shared-Memory FP64 Stencil vs Ozaki Shared-Exponent 2-Limb INT32 Karatsuba!
    // On 1:64 FP64 GPUs (e.g., RTX 3060 sm_86), FP64 ridge point is ~0.5 FLOP/byte,
    // so medium/large stencils are FP64 ALU-bound and INT32 emulation achieves multi-x speedup!
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    SignalWorkspace ws;

    std::mt19937_64 rng(555);
    std::normal_distribution<double> dist(0.0, 1.0);

    // --- 1D Stencil sweep (2048 x 2048 = 4M samples, taps = 5, 15, 31, 63) ---
    std::cout << "\n  ================ 1D Stencil (2048x2048): Native FP64 vs INT32-Emulated ================\n";
    {
        const size_t B = 2048, L = 2048;
        std::vector<double> h_in(B * L);
        for (double& x : h_in) x = dist(rng);

        double *d_in = nullptr, *d_nat = nullptr, *d_emu = nullptr;
        ASSERT_EQ(cudaMalloc(&d_in, B * L * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_nat, B * L * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_emu, B * L * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), B * L * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        for (size_t taps : {5u, 15u, 31u, 63u}) {
            std::vector<double> w(taps);
            for (double& v : w) v = dist(rng);

            // Warmup & accuracy check across all 3 modes: NativeFp64, Int32Emulated, DoubleFloat
            ASSERT_EQ(static_cast<int>(ozaki::cuda::stencil_1d(d_in, d_nat, B, L, w.data(), taps, BoundaryMode::ZeroPad, StencilMode::NativeFp64, &ws)),
                      static_cast<int>(Status::Ok));
            ASSERT_EQ(static_cast<int>(ozaki::cuda::stencil_1d(d_in, d_emu, B, L, w.data(), taps, BoundaryMode::ZeroPad, StencilMode::Int32Emulated, &ws)),
                      static_cast<int>(Status::Ok));
            cudaDeviceSynchronize();
            std::vector<double> h_nat(B * L), h_i32(B * L), h_df(B * L);
            cudaMemcpy(h_nat.data(), d_nat, B * L * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_i32.data(), d_emu, B * L * sizeof(double), cudaMemcpyDeviceToHost);

            ASSERT_EQ(static_cast<int>(ozaki::cuda::stencil_1d(d_in, d_emu, B, L, w.data(), taps, BoundaryMode::ZeroPad, StencilMode::DoubleFloat, &ws)),
                      static_cast<int>(Status::Ok));
            cudaDeviceSynchronize();
            cudaMemcpy(h_df.data(), d_emu, B * L * sizeof(double), cudaMemcpyDeviceToHost);

            double err_i32 = rel_frob(h_i32, h_nat);
            double err_df  = rel_frob(h_df, h_nat);
            EXPECT_LT(err_i32, 1e-13);
            EXPECT_LT(err_df, 1e-12);

            auto time_fn = [&](StencilMode mode) {
                cudaEventRecord(e0);
                for (int r = 0; r < 10; ++r)
                    ozaki::cuda::stencil_1d(d_in, d_emu, B, L, w.data(), taps, BoundaryMode::ZeroPad, mode, &ws);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                return ms / 10.0f;
            };
            float ms_nat = time_fn(StencilMode::NativeFp64);
            float ms_i32 = time_fn(StencilMode::Int32Emulated);
            float ms_df  = time_fn(StencilMode::DoubleFloat);
            std::cout << "    taps=" << std::setw(2) << taps
                      << " | FP64=" << std::fixed << std::setprecision(3) << ms_nat << "ms"
                      << " | INT32=" << ms_i32 << "ms (" << std::setprecision(2) << (ms_nat / ms_i32) << "x, err=" << std::scientific << std::setprecision(1) << err_i32 << ")"
                      << " | DF64=" << std::fixed << std::setprecision(3) << ms_df << "ms (" << std::setprecision(2) << (ms_nat / ms_df) << "x, err=" << std::scientific << std::setprecision(1) << err_df << ")\n";
        }
        cudaFree(d_in); cudaFree(d_nat); cudaFree(d_emu);
    }

    // --- 2D Stencil sweep (2048 x 2048 image, kernels = 3x3, 5x5, 7x7, 11x11, 15x15) ---
    std::cout << "  ================ 2D Stencil (2048x2048): Native FP64 vs INT32 vs DoubleFloat ================\n";
    {
        const size_t H = 2048, W = 2048;
        std::vector<double> h_in(H * W);
        for (double& x : h_in) x = dist(rng);

        double *d_in = nullptr, *d_nat = nullptr, *d_emu = nullptr;
        ASSERT_EQ(cudaMalloc(&d_in, H * W * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_nat, H * W * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_emu, H * W * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), H * W * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        for (size_t k : {3u, 5u, 7u, 11u, 15u}) {
            std::vector<double> w(k * k);
            for (double& v : w) v = dist(rng);

            ASSERT_EQ(static_cast<int>(ozaki::cuda::stencil_2d(d_in, d_nat, H, W, w.data(), k, k, BoundaryMode::ZeroPad, StencilMode::NativeFp64, &ws)),
                      static_cast<int>(Status::Ok));
            ASSERT_EQ(static_cast<int>(ozaki::cuda::stencil_2d(d_in, d_emu, H, W, w.data(), k, k, BoundaryMode::ZeroPad, StencilMode::Int32Emulated, &ws)),
                      static_cast<int>(Status::Ok));
            cudaDeviceSynchronize();
            std::vector<double> h_nat(H * W), h_i32(H * W), h_df(H * W);
            cudaMemcpy(h_nat.data(), d_nat, H * W * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_i32.data(), d_emu, H * W * sizeof(double), cudaMemcpyDeviceToHost);

            ASSERT_EQ(static_cast<int>(ozaki::cuda::stencil_2d(d_in, d_emu, H, W, w.data(), k, k, BoundaryMode::ZeroPad, StencilMode::DoubleFloat, &ws)),
                      static_cast<int>(Status::Ok));
            cudaDeviceSynchronize();
            cudaMemcpy(h_df.data(), d_emu, H * W * sizeof(double), cudaMemcpyDeviceToHost);

            double err_i32 = rel_frob(h_i32, h_nat);
            double err_df  = rel_frob(h_df, h_nat);
            EXPECT_LT(err_i32, 1e-13);
            EXPECT_LT(err_df, 1e-12);

            auto time_fn = [&](StencilMode mode) {
                cudaEventRecord(e0);
                for (int r = 0; r < 5; ++r)
                    ozaki::cuda::stencil_2d(d_in, d_emu, H, W, w.data(), k, k, BoundaryMode::ZeroPad, mode, &ws);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                return ms / 5.0f;
            };
            float ms_nat = time_fn(StencilMode::NativeFp64);
            float ms_i32 = time_fn(StencilMode::Int32Emulated);
            float ms_df  = time_fn(StencilMode::DoubleFloat);
            std::cout << "    " << std::setw(2) << k << "x" << std::left << std::setw(2) << k << std::right
                      << " (" << std::setw(3) << (k * k) << " taps)"
                      << " | FP64=" << std::fixed << std::setprecision(3) << ms_nat << "ms"
                      << " | INT32=" << ms_i32 << "ms (" << std::setprecision(2) << (ms_nat / ms_i32) << "x, err=" << std::scientific << std::setprecision(1) << err_i32 << ")"
                      << " | DF64=" << std::fixed << std::setprecision(3) << ms_df << "ms (" << std::setprecision(2) << (ms_nat / ms_df) << "x, err=" << std::scientific << std::setprecision(1) << err_df << ")\n";
            if (k >= 5) {
                EXPECT_GT(ms_nat / ms_df, 2.0);
            }
        }
        cudaFree(d_in); cudaFree(d_nat); cudaFree(d_emu);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

OZAKI_TEST(CudaSignal, PrefixSum2DAndMovingAverage2DWithGuard_SpeedAndSpikeImmunity) {
    // Multi-channel 2D grid (B = 36 channels x 256 x 256 = 2.36M FP64 cells!)
    // Tests 2D Summed-Area Table + 2D Moving Average with 15x15 outer window & 3x3 guard box!
    const size_t B = 36, H = 256, W = 256;
    const size_t ry = 7, rx = 7;
    const int gy = 1, gx = 1;
    const size_t total = B * H * W;

    std::vector<double> h_in(total);
    for (size_t b = 0; b < B; ++b) {
        for (size_t y = 0; y < H; ++y) {
            for (size_t x = 0; x < W; ++x) {
                h_in[(b * H + y) * W + x] = 1.0 + 0.01 * double((b + y + x) & 7);
            }
        }
        // Inject massive 1e15 spike at (40, 40) of every channel!
        h_in[(b * H + 40) * W + 40] = 1e15;
    }

    // Exact CPU reference for channel 0 (2D prefix-sum & 2D moving average)
    std::vector<double> h_ps_ref0(H * W), h_ma_ref0(H * W);
    ASSERT_EQ(static_cast<int>(ozaki::batched_prefix_sum_2d(
                  h_in.data(), h_ps_ref0.data(), 1, H, W, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(static_cast<int>(ozaki::moving_average_2d(
                  h_in.data(), h_ma_ref0.data(), 1, H, W, ry, rx, gy, gx,
                  BoundaryMode::ZeroPad, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));

    double *d_in = nullptr, *d_out_ex = nullptr, *d_out_std = nullptr, *d_out_naive = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out_ex, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out_std, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out_naive, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    SignalWorkspace ws;

    // 1. Verify GPU 2D Prefix-Sum accuracy vs CPU Exact128
    ASSERT_EQ(static_cast<int>(ozaki::cuda::batched_prefix_sum_2d(
                  d_in, d_out_ex, B, H, W, ScanAccuracy::Exact128, &ws)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<double> h_ps_gpu0(H * W);
    cudaMemcpy(h_ps_gpu0.data(), d_out_ex, H * W * sizeof(double), cudaMemcpyDeviceToHost);
    EXPECT_LT(rel_frob(h_ps_gpu0, h_ps_ref0), 1e-15);

    // 2. Verify GPU 2D Moving Average with 3x3 guard box under 1e15 spike!
    ASSERT_EQ(static_cast<int>(ozaki::cuda::moving_average_2d(
                  d_in, d_out_std, B, H, W, ry, rx, gy, gx,
                  BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64, &ws)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(static_cast<int>(ozaki::cuda::moving_average_2d(
                  d_in, d_out_ex, B, H, W, ry, rx, gy, gx,
                  BoundaryMode::ZeroPad, ScanAccuracy::Exact128, &ws)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> h_ma_std0(H * W), h_ma_ex0(H * W);
    cudaMemcpy(h_ma_std0.data(), d_out_std, H * W * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ma_ex0.data(), d_out_ex, H * W * sizeof(double), cudaMemcpyDeviceToHost);

    // Check accuracy across ENTIRE channel 0 for Exact128 (borders, spike, post-spike).
    // FP64 corruption check: cells whose window EXCLUDES the spike (|ref| < 10) but whose
    // prefix sums still pass through the 1e15 spike lose their fractional digits in FP64.
    double max_err_std = 0.0, max_err_ex = 0.0, max_err_all_ex = 0.0;
    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            const double ref = h_ma_ref0[y * W + x];
            double e_ex = std::fabs(h_ma_ex0[y * W + x] - ref);
            double rel_e = e_ex / (std::fabs(ref) + 1.0);
            max_err_all_ex = std::max(max_err_all_ex, rel_e);
            if (std::fabs(ref) < 10.0) {
                max_err_std = std::max(max_err_std, std::fabs(h_ma_std0[y * W + x] - ref));
                max_err_ex  = std::max(max_err_ex, e_ex);
            }
        }
    }
    // Check right AT the spike (40, 40) where 3x3 guard box excludes the spike!
    double err_at_spike_ex = std::fabs(h_ma_ex0[40 * W + 40] - h_ma_ref0[40 * W + 40]);

    // Also verify Clamp and Valid boundary modes on GPU vs CPU Exact128 reference!
    {
        std::vector<double> h_clamp_ref(H * W), h_clamp_gpu(H * W);
        ASSERT_EQ(static_cast<int>(ozaki::moving_average_2d(
                      h_in.data(), h_clamp_ref.data(), 1, H, W, ry, rx, gy, gx,
                      BoundaryMode::Clamp, ScanAccuracy::Exact128)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(static_cast<int>(ozaki::cuda::moving_average_2d(
                      d_in, d_out_ex, B, H, W, ry, rx, gy, gx,
                      BoundaryMode::Clamp, ScanAccuracy::Exact128, &ws)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaMemcpy(h_clamp_gpu.data(), d_out_ex, H * W * sizeof(double), cudaMemcpyDeviceToHost);
        EXPECT_LT(rel_frob(h_clamp_gpu, h_clamp_ref), 1e-14);

        const size_t vH = H - 2 * ry, vW = W - 2 * rx;
        std::vector<double> h_val_ref(vH * vW), h_val_gpu(vH * vW);
        ASSERT_EQ(static_cast<int>(ozaki::moving_average_2d(
                      h_in.data(), h_val_ref.data(), 1, H, W, ry, rx, gy, gx,
                      BoundaryMode::Valid, ScanAccuracy::Exact128)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(static_cast<int>(ozaki::cuda::moving_average_2d(
                      d_in, d_out_ex, B, H, W, ry, rx, gy, gx,
                      BoundaryMode::Valid, ScanAccuracy::Exact128, &ws)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaMemcpy(h_val_gpu.data(), d_out_ex, vH * vW * sizeof(double), cudaMemcpyDeviceToHost);
        EXPECT_LT(rel_frob(h_val_gpu, h_val_ref), 1e-14);
    }

    // 3. Benchmark: Naive 2D FP64 Sliding Window vs 2D Fused Ring Std vs 2D Fused Ring Exact128!
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    dim3 nblk(16, 16);
    dim3 ngrd(static_cast<unsigned int>((W + 15) / 16),
              static_cast<unsigned int>((H + 15) / 16),
              static_cast<unsigned int>(B));

    // Warmup
    naive_2d_ma_guard_fp64_kernel<<<ngrd, nblk>>>(d_in, d_out_naive, B, H, W, ry, rx, gy, gx);
    ozaki::cuda::batched_prefix_sum_2d(d_in, d_out_ex, B, H, W, ScanAccuracy::StandardFp64, &ws);
    ozaki::cuda::batched_prefix_sum_2d(d_in, d_out_ex, B, H, W, ScanAccuracy::Exact128, &ws);
    ozaki::cuda::moving_average_2d(d_in, d_out_std, B, H, W, ry, rx, gy, gx, BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64, &ws);
    ozaki::cuda::moving_average_2d(d_in, d_out_ex, B, H, W, ry, rx, gy, gx, BoundaryMode::ZeroPad, ScanAccuracy::Exact128, &ws);
    cudaDeviceSynchronize();

    auto time_fn = [&](auto fn, int reps) {
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        return ms / float(reps);
    };

    float ms_naive = time_fn([&]() {
        naive_2d_ma_guard_fp64_kernel<<<ngrd, nblk>>>(d_in, d_out_naive, B, H, W, ry, rx, gy, gx);
    }, 5);
    float ms_ps2d_std = time_fn([&]() {
        ozaki::cuda::batched_prefix_sum_2d(d_in, d_out_std, B, H, W, ScanAccuracy::StandardFp64, &ws);
    }, 10);
    float ms_ps2d_ex = time_fn([&]() {
        ozaki::cuda::batched_prefix_sum_2d(d_in, d_out_ex, B, H, W, ScanAccuracy::Exact128, &ws);
    }, 10);
    float ms_ma2d_std = time_fn([&]() {
        ozaki::cuda::moving_average_2d(d_in, d_out_std, B, H, W, ry, rx, gy, gx, BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64, &ws);
    }, 10);
    float ms_ma2d_ex = time_fn([&]() {
        ozaki::cuda::moving_average_2d(d_in, d_out_ex, B, H, W, ry, rx, gy, gx, BoundaryMode::ZeroPad, ScanAccuracy::Exact128, &ws);
    }, 10);

    const double io_bytes = 2.0 * double(total) * sizeof(double);
    std::cout << "\n  [2D PREFIX-SUM & MOVING AVG 36x256x256, 15x15 Outer, 3x3 Guard, Spike=1e15]\n"
              << "    Post-spike max_err: FP64=" << std::scientific << max_err_std
              << " | Exact128=" << max_err_ex << " (at spike=" << err_at_spike_ex
              << ", full-plane rel=" << max_err_all_ex << ")\n"
              << "    2D Prefix-Sum Runtime : StdFp64=" << std::fixed << std::setprecision(3) << ms_ps2d_std
              << "ms (" << std::setprecision(1) << (io_bytes / (ms_ps2d_std * 1e6)) << " GB/s)"
              << " | Exact128=" << std::setprecision(3) << ms_ps2d_ex
              << "ms (" << std::setprecision(1) << (io_bytes / (ms_ps2d_ex * 1e6)) << " GB/s)\n"
              << "    2D Moving Avg Runtime : Naive-FP64=" << std::setprecision(3) << ms_naive << "ms"
              << " | Fused-FP64=" << ms_ma2d_std << "ms (" << std::setprecision(2) << (ms_naive / ms_ma2d_std)
              << "x, " << std::setprecision(1) << (io_bytes / (ms_ma2d_std * 1e6)) << " GB/s)"
              << " | Fused-Exact128=" << std::setprecision(3) << ms_ma2d_ex << "ms (" << std::setprecision(2) << (ms_naive / ms_ma2d_ex)
              << "x, " << std::setprecision(1) << (io_bytes / (ms_ma2d_ex * 1e6)) << " GB/s)\n";

    EXPECT_LT(max_err_ex, 1e-14);
    EXPECT_LT(max_err_all_ex, 1e-14);
    EXPECT_LT(err_at_spike_ex, 1e-14);
    EXPECT_GT(max_err_std, 1e-5);
    EXPECT_GT(ms_naive / ms_ma2d_ex, 5.0);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_in); cudaFree(d_out_ex); cudaFree(d_out_std); cudaFree(d_out_naive);
}

OZAKI_TEST_MAIN()
