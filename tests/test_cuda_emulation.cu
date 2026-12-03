#include "test_framework.hpp"

#include "ozaki/double_float.hpp"
#include "ozaki/small_solver.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using ozaki::BatchLayout;
using ozaki::Complex64;
using ozaki::HermitianSolverMode;
using ozaki::Status;
using ozaki::cdf64;
using ozaki::df64;

namespace {

// =============================================================================
// Microbenchmark Kernels: Pure FP64 FMA vs Double-Float (EFT) FMA Throughput
// =============================================================================

__global__ void bench_fma_native_fp64_kernel(
    const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out,
    size_t n, int iters) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = a[i];
    double y = b[i];
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    const double x1 = x * 1.000001, x2 = x * 0.999999, x3 = x * 1.000002;
    #pragma unroll 4
    for (int k = 0; k < iters; ++k) {
        acc0 = fma(x,  y, acc0);
        acc1 = fma(x1, y, acc1);
        acc2 = fma(x2, y, acc2);
        acc3 = fma(x3, y, acc3);
        y = fma(y, 0.9999995, 1e-7);
    }
    out[i] = acc0 + acc1 + acc2 + acc3;
}

__global__ void bench_fma_df64_fast_kernel(
    const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out,
    size_t n, int iters) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const df64 x0 = df64::from_double(a[i]);
    const df64 x1 = df64::from_double(a[i] * 1.000001);
    const df64 x2 = df64::from_double(a[i] * 0.999999);
    const df64 x3 = df64::from_double(a[i] * 1.000002);
    df64 y = df64::from_double(b[i]);
    const df64 decay = df64::from_double(0.9999995);
    const df64 bias = df64::from_double(1e-7);

    df64 acc0, acc1, acc2, acc3;
    #pragma unroll 4
    for (int k = 0; k < iters; ++k) {
        acc0 = ozaki::df_fma_fast(x0, y, acc0);
        acc1 = ozaki::df_fma_fast(x1, y, acc1);
        acc2 = ozaki::df_fma_fast(x2, y, acc2);
        acc3 = ozaki::df_fma_fast(x3, y, acc3);
        y = ozaki::df_fma_fast(y, decay, bias);
    }
    df64 tot = ozaki::df_add(ozaki::df_add(acc0, acc1), ozaki::df_add(acc2, acc3));
    out[i] = tot.to_double();
}

__global__ void bench_fma_df64_unnorm_kernel(
    const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out,
    size_t n, int iters) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const df64 x0 = df64::from_double(a[i]);
    const df64 x1 = df64::from_double(a[i] * 1.000001);
    const df64 x2 = df64::from_double(a[i] * 0.999999);
    const df64 x3 = df64::from_double(a[i] * 1.000002);
    df64 y = df64::from_double(b[i]);
    const df64 decay = df64::from_double(0.9999995);
    const df64 bias = df64::from_double(1e-7);

    float h0 = 0.0f, l0 = 0.0f, h1 = 0.0f, l1 = 0.0f;
    float h2 = 0.0f, l2 = 0.0f, h3 = 0.0f, l3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < iters; ++k) {
        ozaki::df_fma_unnorm(x0, y, h0, l0);
        ozaki::df_fma_unnorm(x1, y, h1, l1);
        ozaki::df_fma_unnorm(x2, y, h2, l2);
        ozaki::df_fma_unnorm(x3, y, h3, l3);
        y = ozaki::df_fma_fast(y, decay, bias);
    }
    df64 tot = ozaki::df_add(
        ozaki::df_add(ozaki::df_renorm(h0, l0), ozaki::df_renorm(h1, l1)),
        ozaki::df_add(ozaki::df_renorm(h2, l2), ozaki::df_renorm(h3, l3)));
    out[i] = tot.to_double();
}

// Complex FMA microbenchmark (native FP64 vs cdf64)
__global__ void bench_cfma_native_fp64_kernel(
    const Complex64* __restrict__ a, const Complex64* __restrict__ b, Complex64* __restrict__ out,
    size_t n, int iters) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Complex64 x = a[i], y = b[i];
    double ar = 0.0, ai = 0.0;
    #pragma unroll 4
    for (int k = 0; k < iters; ++k) {
        ar = fma(x.re, y.re, fma(-x.im, y.im, ar));
        ai = fma(x.re, y.im, fma(x.im, y.re, ai));
        y.re = fma(y.re, 0.999999, 1e-7);
        y.im = fma(y.im, 0.999999, -1e-7);
    }
    out[i] = {ar, ai};
}

__global__ void bench_cfma_cdf64_kernel(
    const Complex64* __restrict__ a, const Complex64* __restrict__ b, Complex64* __restrict__ out,
    size_t n, int iters) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cdf64 x = cdf64::from_double(a[i].re, a[i].im);
    cdf64 y = cdf64::from_double(b[i].re, b[i].im);
    const df64 decay = df64::from_double(0.999999);
    const df64 bpos = df64::from_double(1e-7);
    const df64 bneg = df64::from_double(-1e-7);
    float rh = 0.0f, rl = 0.0f, ih = 0.0f, il = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < iters; ++k) {
        ozaki::cdf_fma_unnorm(x, y, rh, rl, ih, il);
        y.re = ozaki::df_fma_fast(y.re, decay, bpos);
        y.im = ozaki::df_fma_fast(y.im, decay, bneg);
    }
    out[i] = {ozaki::df_renorm(rh, rl).to_double(), ozaki::df_renorm(ih, il).to_double()};
}

double rel_err_real(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

double rel_err_cplx(const std::vector<Complex64>& got, const std::vector<Complex64>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double dr = got[i].re - ref[i].re;
        double di = got[i].im - ref[i].im;
        num += dr * dr + di * di;
        den += ref[i].re * ref[i].re + ref[i].im * ref[i].im;
    }
    return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

// Generate batch of HPD matrices with controlled condition number ~ (1 + 1/shift)
void generate_hpd_batch(
    size_t batch, int n, double diag_shift, double scale,
    std::vector<Complex64>& A_inter, std::vector<Complex64>& rhs_inter,
    std::vector<Complex64>& A_strid, std::vector<Complex64>& rhs_strid,
    std::vector<Complex64>& x_true_inter, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);

    A_inter.assign(batch * n * n, {0.0, 0.0});
    rhs_inter.assign(batch * n, {0.0, 0.0});
    A_strid.assign(batch * n * n, {0.0, 0.0});
    rhs_strid.assign(batch * n, {0.0, 0.0});
    x_true_inter.assign(batch * n, {0.0, 0.0});

    // Generate 256 unique random HPD templates and tile across the batch (fast host setup, realistic diversity!)
    const size_t n_tpl = std::min<size_t>(batch, 256);
    std::vector<std::complex<double>> M(static_cast<size_t>(n) * n);
    std::vector<Complex64> Ab(static_cast<size_t>(n) * n);
    std::vector<Complex64> xb(n);
    std::vector<Complex64> bb(n);

    for (size_t t = 0; t < n_tpl; ++t) {
        // Low-rank + diag_shift gives controlled condition number
        for (auto& z : M) z = {nd(rng) * 0.5, nd(rng) * 0.5};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                std::complex<double> s(0.0, 0.0);
                // Sum over n-1 outer products so minimum eigenvalue of M*M^H is ~0 -> kappa ~= norm / diag_shift
                for (int k = 0; k < std::max(1, n - 1); ++k) {
                    s += M[i * n + k] * std::conj(M[j * n + k]);
                }
                if (i == j) s = {s.real() + diag_shift, 0.0};
                Ab[i * n + j] = {s.real() * scale, s.imag() * scale};
            }
        }
        for (int i = 0; i < n; ++i) xb[i] = {nd(rng), nd(rng)};
        for (int i = 0; i < n; ++i) {
            double rr = 0.0, ri = 0.0;
            for (int j = 0; j < n; ++j) {
                rr += Ab[i * n + j].re * xb[j].re - Ab[i * n + j].im * xb[j].im;
                ri += Ab[i * n + j].re * xb[j].im + Ab[i * n + j].im * xb[j].re;
            }
            bb[i] = {rr, ri};
        }

        for (size_t b = t; b < batch; b += n_tpl) {
            for (int i = 0; i < n; ++i) {
                x_true_inter[b * n + i] = xb[i];
                rhs_inter[b * n + i] = bb[i];
                rhs_strid[i * batch + b] = bb[i];
                for (int j = 0; j < n; ++j) {
                    A_inter[b * n * n + i * n + j] = Ab[i * n + j];
                    A_strid[(i * n + j) * batch + b] = Ab[i * n + j];
                }
            }
        }
    }
}

} // namespace

OZAKI_TEST(CudaEmulation, DoubleFloatFmaThroughputVsFp64Pipe) {
    const size_t N = 262144;
    const int iters = 512; // 512 * 5 = 2560 FMAs per thread => 671M FMAs = 1.34 GFLOPs (100% compute-bound!)

    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    std::vector<double> h_a(N), h_b(N);
    for (size_t i = 0; i < N; ++i) { h_a[i] = u(rng); h_b[i] = u(rng); }

    double *d_a = nullptr, *d_b = nullptr, *d_nat = nullptr, *d_fast = nullptr, *d_unn = nullptr;
    ASSERT_EQ(cudaMalloc(&d_a, N * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b, N * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_nat, N * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fast, N * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_unn, N * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_a, h_a.data(), N * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_b, h_b.data(), N * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int blk = 256, grd = static_cast<int>((N + blk - 1) / blk);

    // Warmup & accuracy verify
    bench_fma_native_fp64_kernel<<<grd, blk>>>(d_a, d_b, d_nat, N, iters);
    bench_fma_df64_fast_kernel<<<grd, blk>>>(d_a, d_b, d_fast, N, iters);
    bench_fma_df64_unnorm_kernel<<<grd, blk>>>(d_a, d_b, d_unn, N, iters);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> h_nat(N), h_fast(N), h_unn(N);
    cudaMemcpy(h_nat.data(), d_nat, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fast.data(), d_fast, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_unn.data(), d_unn, N * sizeof(double), cudaMemcpyDeviceToHost);
    double err_fast = rel_err_real(h_fast, h_nat);
    double err_unn  = rel_err_real(h_unn, h_nat);

    auto time_fn = [&](auto fn) {
        cudaEventRecord(e0);
        for (int r = 0; r < 5; ++r) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / 5.0f;
    };

    float ms_nat  = time_fn([&]() { bench_fma_native_fp64_kernel<<<grd, blk>>>(d_a, d_b, d_nat, N, iters); });
    float ms_fast = time_fn([&]() { bench_fma_df64_fast_kernel<<<grd, blk>>>(d_a, d_b, d_fast, N, iters); });
    float ms_unn  = time_fn([&]() { bench_fma_df64_unnorm_kernel<<<grd, blk>>>(d_a, d_b, d_unn, N, iters); });

    const double gflops = 2.0 * double(N) * double(iters) * 5.0 / 1e9;
    std::cout << "\n  ================ Real FMA Microbenchmark (N=262K, 2560 FMAs/thread) ================\n"
              << "    Native FP64 FMA     : " << std::fixed << std::setprecision(3) << ms_nat << " ms ("
              << std::setprecision(1) << (gflops / (ms_nat * 1e-3)) << " GFLOP/s)\n"
              << "    Double-Float Fast   : " << std::setprecision(3) << ms_fast << " ms ("
              << std::setprecision(1) << (gflops / (ms_fast * 1e-3)) << " eq-GFLOP/s) | Speedup="
              << std::setprecision(2) << (ms_nat / ms_fast) << "x | rel_err=" << std::scientific << err_fast << "\n"
              << "    Double-Float Unnorm : " << std::fixed << std::setprecision(3) << ms_unn << " ms ("
              << std::setprecision(1) << (gflops / (ms_unn * 1e-3)) << " eq-GFLOP/s) | Speedup="
              << std::setprecision(2) << (ms_nat / ms_unn) << "x | rel_err=" << std::scientific << err_unn << "\n";

    EXPECT_LT(err_fast, 5e-13);
    EXPECT_LT(err_unn, 5e-13);
    EXPECT_GT(ms_nat / ms_unn, 3.0);

    // Complex FMA microbenchmark
    std::vector<Complex64> h_ca(N), h_cb(N);
    for (size_t i = 0; i < N; ++i) {
        h_ca[i] = {u(rng), u(rng)};
        h_cb[i] = {u(rng), u(rng)};
    }
    Complex64 *d_ca = nullptr, *d_cb = nullptr, *d_cnat = nullptr, *d_cdf = nullptr;
    ASSERT_EQ(cudaMalloc(&d_ca, N * sizeof(Complex64)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cb, N * sizeof(Complex64)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cnat, N * sizeof(Complex64)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cdf, N * sizeof(Complex64)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ca, h_ca.data(), N * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cb, h_cb.data(), N * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);

    bench_cfma_native_fp64_kernel<<<grd, blk>>>(d_ca, d_cb, d_cnat, N, iters);
    bench_cfma_cdf64_kernel<<<grd, blk>>>(d_ca, d_cb, d_cdf, N, iters);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<Complex64> h_cnat(N), h_cdf(N);
    cudaMemcpy(h_cnat.data(), d_cnat, N * sizeof(Complex64), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cdf.data(), d_cdf, N * sizeof(Complex64), cudaMemcpyDeviceToHost);
    double cerr = rel_err_cplx(h_cdf, h_cnat);

    float ms_cnat = time_fn([&]() { bench_cfma_native_fp64_kernel<<<grd, blk>>>(d_ca, d_cb, d_cnat, N, iters); });
    float ms_cdf  = time_fn([&]() { bench_cfma_cdf64_kernel<<<grd, blk>>>(d_ca, d_cb, d_cdf, N, iters); });
    const double cgflops = 2.0 * double(N) * double(iters) * 6.0 / 1e9;
    std::cout << "  ================ Complex FMA Microbenchmark (N=262K, 512 cFMAs/thread) ================\n"
              << "    Native Complex FP64 : " << std::fixed << std::setprecision(3) << ms_cnat << " ms ("
              << std::setprecision(1) << (cgflops / (ms_cnat * 1e-3)) << " GFLOP/s)\n"
              << "    Complex Double-Float: " << std::setprecision(3) << ms_cdf << " ms ("
              << std::setprecision(1) << (cgflops / (ms_cdf * 1e-3)) << " eq-GFLOP/s) | Speedup="
              << std::setprecision(2) << (ms_cnat / ms_cdf) << "x | rel_err=" << std::scientific << cerr << "\n";

    EXPECT_LT(cerr, 1e-12);
    EXPECT_GT(ms_cnat / ms_cdf, 3.0);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_nat); cudaFree(d_fast); cudaFree(d_unn);
    cudaFree(d_ca); cudaFree(d_cb); cudaFree(d_cnat); cudaFree(d_cdf);
}

OZAKI_TEST(CudaEmulation, BatchedHermitianMixedPrecision_SpeedAndAccuracy) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    const size_t batch = 65536;
    std::cout << "\n  ================ Batched Hermitian Solve (batch=65536, BatchStrided) ================\n";

    for (int n : {4, 6, 8, 12}) {
        std::vector<Complex64> A_i, rhs_i, A_s, rhs_s, x_true_i;
        // diag_shift = 0.01 => condition number kappa ~= 100-500 (typical diagonal loading)
        generate_hpd_batch(batch, n, 0.01, 1.0, A_i, rhs_i, A_s, rhs_s, x_true_i, 900 + n);

        Complex64 *d_As = nullptr, *d_bs = nullptr, *d_xs = nullptr;
        ASSERT_EQ(cudaMalloc(&d_As, A_s.size() * sizeof(Complex64)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_bs, rhs_s.size() * sizeof(Complex64)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_xs, rhs_s.size() * sizeof(Complex64)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_As, A_s.data(), A_s.size() * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_bs, rhs_s.data(), rhs_s.size() * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);

        auto unpack_and_err = [&]() {
            std::vector<Complex64> xs(rhs_s.size()), xi(rhs_s.size());
            cudaMemcpy(xs.data(), d_xs, xs.size() * sizeof(Complex64), cudaMemcpyDeviceToHost);
            for (size_t b = 0; b < batch; ++b)
                for (int r = 0; r < n; ++r) xi[b * n + r] = xs[r * batch + b];
            return rel_err_cplx(xi, x_true_i);
        };

        auto run_and_time = [&](HermitianSolverMode mode, int steps, double& err_out) {
            ASSERT_EQ(static_cast<int>(ozaki::cuda::batched_hermitian_solve(
                          d_As, d_bs, d_xs, batch, n, mode, steps, 0.0, BatchLayout::BatchStrided)),
                      static_cast<int>(Status::Ok));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            err_out = unpack_and_err();

            cudaEventRecord(e0);
            for (int r = 0; r < 10; ++r) {
                ozaki::cuda::batched_hermitian_solve(
                    d_As, d_bs, d_xs, batch, n, mode, steps, 0.0, BatchLayout::BatchStrided);
            }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return ms / 10.0f;
        };

        double err_fp64 = 0.0, err_m64_1 = 0.0, err_m64_2 = 0.0, err_mdf_1 = 0.0, err_mdf_2 = 0.0;
        float ms_fp64  = run_and_time(HermitianSolverMode::NativeFp64, 0, err_fp64);
        float ms_m64_1 = run_and_time(HermitianSolverMode::MixedFp32Fp64, 1, err_m64_1);
        float ms_m64_2 = run_and_time(HermitianSolverMode::MixedFp32Fp64, 2, err_m64_2);
        float ms_mdf_1 = run_and_time(HermitianSolverMode::MixedFp32DoubleFloat, 1, err_mdf_1);
        float ms_mdf_2 = run_and_time(HermitianSolverMode::MixedFp32DoubleFloat, 2, err_mdf_2);

        // Also benchmark direct zero-conversion cdf64 input API (batched_hermitian_solve_df64)
        std::vector<cdf64> A_df(A_s.size()), rhs_df(rhs_s.size());
        for (size_t i = 0; i < A_s.size(); ++i) A_df[i] = cdf64::from_double(A_s[i].re, A_s[i].im);
        for (size_t i = 0; i < rhs_s.size(); ++i) rhs_df[i] = cdf64::from_double(rhs_s[i].re, rhs_s[i].im);
        cdf64 *d_Adf = nullptr, *d_bdf = nullptr;
        ASSERT_EQ(cudaMalloc(&d_Adf, A_df.size() * sizeof(cdf64)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_bdf, rhs_df.size() * sizeof(cdf64)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_Adf, A_df.data(), A_df.size() * sizeof(cdf64), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_bdf, rhs_df.data(), rhs_df.size() * sizeof(cdf64), cudaMemcpyHostToDevice), cudaSuccess);

        ASSERT_EQ(static_cast<int>(ozaki::cuda::batched_hermitian_solve_df64(
                      d_Adf, d_bdf, d_xs, batch, n, 2, 0.0, BatchLayout::BatchStrided)),
                  static_cast<int>(Status::Ok));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        double err_dir_2 = unpack_and_err();
        cudaEventRecord(e0);
        for (int r = 0; r < 10; ++r) {
            ozaki::cuda::batched_hermitian_solve_df64(d_Adf, d_bdf, d_xs, batch, n, 2, 0.0, BatchLayout::BatchStrided);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_dir_2 = 0.0f; cudaEventElapsedTime(&ms_dir_2, e0, e1); ms_dir_2 /= 10.0f;
        cudaFree(d_Adf); cudaFree(d_bdf);

        std::cout << "    N=" << std::setw(2) << n << ":\n"
                  << "      Native FP64          : " << std::fixed << std::setprecision(3) << ms_fp64
                  << " ms (1.00x) | rel_err=" << std::scientific << err_fp64 << "\n"
                  << "      Mixed FP32+FP64 (1IR): " << std::fixed << std::setprecision(3) << ms_m64_1
                  << " ms (" << std::setprecision(2) << (ms_fp64 / ms_m64_1)
                  << "x) | rel_err=" << std::scientific << err_m64_1 << "\n"
                  << "      Mixed FP32+FP64 (2IR): " << std::fixed << std::setprecision(3) << ms_m64_2
                  << " ms (" << std::setprecision(2) << (ms_fp64 / ms_m64_2)
                  << "x) | rel_err=" << std::scientific << err_m64_2 << "\n"
                  << "      Mixed FP32+df64 (1IR): " << std::fixed << std::setprecision(3) << ms_mdf_1
                  << " ms (" << std::setprecision(2) << (ms_fp64 / ms_mdf_1)
                  << "x) | rel_err=" << std::scientific << err_mdf_1 << "\n"
                  << "      Mixed FP32+df64 (2IR): " << std::fixed << std::setprecision(3) << ms_mdf_2
                  << " ms (" << std::setprecision(2) << (ms_fp64 / ms_mdf_2)
                  << "x) | rel_err=" << std::scientific << err_mdf_2 << "\n"
                  << "      Direct cdf64    (2IR): " << std::fixed << std::setprecision(3) << ms_dir_2
                  << " ms (" << std::setprecision(2) << (ms_fp64 / ms_dir_2)
                  << "x) | rel_err=" << std::scientific << err_dir_2 << "\n";

        EXPECT_LT(err_fp64, 1e-13);
        EXPECT_LT(err_m64_2, 1e-13);
        EXPECT_LT(err_mdf_2, 5e-12);
        EXPECT_LT(err_dir_2, 5e-12);
        if (n >= 6) {
            EXPECT_GT(ms_fp64 / ms_mdf_1, 1.25);
            EXPECT_GT(ms_fp64 / ms_mdf_2, 1.10);
            EXPECT_GT(ms_fp64 / ms_dir_2, 1.35);
        }

        // Also test Interleaved layout on N=6 for drop-in AoS comparison
        if (n == 6) {
            Complex64 *d_Ai = nullptr, *d_bi = nullptr, *d_xi = nullptr;
            ASSERT_EQ(cudaMalloc(&d_Ai, A_i.size() * sizeof(Complex64)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_bi, rhs_i.size() * sizeof(Complex64)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_xi, rhs_i.size() * sizeof(Complex64)), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_Ai, A_i.data(), A_i.size() * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_bi, rhs_i.data(), rhs_i.size() * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);

            auto time_inter = [&](HermitianSolverMode mode, int steps, double& err_out) {
                ozaki::cuda::batched_hermitian_solve(d_Ai, d_bi, d_xi, batch, n, mode, steps, 0.0, BatchLayout::Interleaved);
                cudaDeviceSynchronize();
                std::vector<Complex64> xi(rhs_i.size());
                cudaMemcpy(xi.data(), d_xi, xi.size() * sizeof(Complex64), cudaMemcpyDeviceToHost);
                err_out = rel_err_cplx(xi, x_true_i);

                cudaEventRecord(e0);
                for (int r = 0; r < 10; ++r)
                    ozaki::cuda::batched_hermitian_solve(d_Ai, d_bi, d_xi, batch, n, mode, steps, 0.0, BatchLayout::Interleaved);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                return ms / 10.0f;
            };
            double ei0 = 0, ei1 = 0, ei2 = 0;
            float mi0 = time_inter(HermitianSolverMode::NativeFp64, 0, ei0);
            float mi1 = time_inter(HermitianSolverMode::MixedFp32Fp64, 2, ei1);
            float mi2 = time_inter(HermitianSolverMode::MixedFp32DoubleFloat, 2, ei2);
            std::cout << "    N= 6 (Interleaved AoS layout):\n"
                      << "      Native FP64          : " << std::fixed << std::setprecision(3) << mi0
                      << " ms (1.00x) | rel_err=" << std::scientific << ei0 << "\n"
                      << "      Mixed FP32+FP64 (2IR): " << std::fixed << std::setprecision(3) << mi1
                      << " ms (" << std::setprecision(2) << (mi0 / mi1)
                      << "x) | rel_err=" << std::scientific << ei1 << "\n"
                      << "      Mixed FP32+df64 (2IR): " << std::fixed << std::setprecision(3) << mi2
                      << " ms (" << std::setprecision(2) << (mi0 / mi2)
                      << "x) | rel_err=" << std::scientific << ei2 << "\n";
            EXPECT_LT(ei1, 1e-13);
            EXPECT_LT(ei2, 5e-12);
            cudaFree(d_Ai); cudaFree(d_bi); cudaFree(d_xi);
        }

        cudaFree(d_As); cudaFree(d_bs); cudaFree(d_xs);
    }

    // Condition number & extreme scaling stress test on N=6 (kappa ~ 10, 1e3, 1e5, and scale=1e-40)
    std::cout << "  ================ Condition Number & Scale Stress Test (N=6, batch=4096) ================\n";
    for (auto cfg : std::vector<std::pair<double, double>>{{1.0, 1.0}, {1e-3, 1.0}, {1e-5, 1.0}, {0.01, 1e-40}}) {
        const size_t sb = 4096;
        const int n = 6;
        std::vector<Complex64> A_i, rhs_i, A_s, rhs_s, x_true_i;
        generate_hpd_batch(sb, n, cfg.first, cfg.second, A_i, rhs_i, A_s, rhs_s, x_true_i, 4242);

        Complex64 *d_As = nullptr, *d_bs = nullptr, *d_xs = nullptr;
        ASSERT_EQ(cudaMalloc(&d_As, A_s.size() * sizeof(Complex64)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_bs, rhs_s.size() * sizeof(Complex64)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_xs, rhs_s.size() * sizeof(Complex64)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_As, A_s.data(), A_s.size() * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_bs, rhs_s.data(), rhs_s.size() * sizeof(Complex64), cudaMemcpyHostToDevice), cudaSuccess);

        auto eval_err = [&](HermitianSolverMode mode, int steps) {
            ozaki::cuda::batched_hermitian_solve(d_As, d_bs, d_xs, sb, n, mode, steps, 0.0, BatchLayout::BatchStrided);
            cudaDeviceSynchronize();
            std::vector<Complex64> xs(rhs_s.size()), xi(rhs_s.size());
            cudaMemcpy(xs.data(), d_xs, xs.size() * sizeof(Complex64), cudaMemcpyDeviceToHost);
            for (size_t b = 0; b < sb; ++b)
                for (int r = 0; r < n; ++r) xi[b * n + r] = xs[r * sb + b];
            return rel_err_cplx(xi, x_true_i);
        };

        const int ir_steps = (cfg.first < 1e-4) ? 4 : 2;
        double e_fp64 = eval_err(HermitianSolverMode::NativeFp64, 0);
        double e_fp32 = eval_err(HermitianSolverMode::MixedFp32Fp64, 0);
        double e_m64  = eval_err(HermitianSolverMode::MixedFp32Fp64, ir_steps);
        double e_mdf  = eval_err(HermitianSolverMode::MixedFp32DoubleFloat, ir_steps);
        std::cout << "    shift=" << std::scientific << std::setprecision(1) << cfg.first
                  << " scale=" << cfg.second
                  << " (" << ir_steps << "IR)"
                  << " | FP32-only=" << std::setprecision(2) << e_fp32
                  << " | FP64=" << e_fp64
                  << " | Mixed64=" << e_m64
                  << " | MixedDF=" << e_mdf << "\n";
        EXPECT_LT(e_m64, e_fp64 * 100.0 + 1e-9);
        EXPECT_LT(e_mdf, 1e-8);

        cudaFree(d_As); cudaFree(d_bs); cudaFree(d_xs);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

OZAKI_TEST_MAIN()
