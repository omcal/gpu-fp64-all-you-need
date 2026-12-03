// Exhaustive shape / window / boundary sweep for GPU 2D prefix-sum and 2D moving average.
// Verifies every GPU result against the portable CPU reference and prints a performance
// table versus a naive per-cell FP64 sliding-window baseline.
#include "test_framework.hpp"

#include "ozaki/signal_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using ozaki::BoundaryMode;
using ozaki::ScanAccuracy;
using ozaki::Status;
using ozaki::cuda::SignalWorkspace;

namespace {

struct Shape {
    size_t H, W;
};

struct WinCfg {
    size_t ry, rx;
    int gy, gx;
    BoundaryMode bnd;
    const char* name;
};

const char* bnd_name(BoundaryMode b) {
    switch (b) {
        case BoundaryMode::ZeroPad: return "ZeroPad";
        case BoundaryMode::Clamp: return "Clamp";
        default: return "Valid";
    }
}

// Naive per-cell FP64 sliding window with guard exclusion (ZeroPad), baseline for timing.
__global__ void naive_ma2d_kernel(const double* __restrict__ in, double* __restrict__ out,
                                  size_t batch, size_t H, size_t W, int ry, int rx, int gy, int gx) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const size_t b = blockIdx.z;
    if (b >= batch || y >= static_cast<int>(H) || x >= static_cast<int>(W)) return;
    const double* p = in + b * H * W;
    const int r0 = max(0, y - ry), r1 = min(static_cast<int>(H) - 1, y + ry);
    const int c0 = max(0, x - rx), c1 = min(static_cast<int>(W) - 1, x + rx);
    double s = 0.0;
    int cnt = 0;
    for (int r = r0; r <= r1; ++r) {
        const bool in_gy = (gy >= 0) && (r >= y - gy && r <= y + gy);
        for (int c = c0; c <= c1; ++c) {
            if (in_gy && c >= x - gx && c <= x + gx) continue;
            s += p[static_cast<size_t>(r) * W + c];
            ++cnt;
        }
    }
    out[(b * H + y) * W + x] = cnt ? s / cnt : 0.0;
}

void fill_plane(std::vector<double>& v, size_t off, size_t H, size_t W, std::mt19937_64& rng, bool spike) {
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    for (size_t i = 0; i < H * W; ++i) v[off + i] = 1.0 + u(rng);
    if (spike) {
        std::uniform_int_distribution<size_t> py(0, H - 1), px(0, W - 1);
        v[off + py(rng) * W + px(rng)] = 1e15;
        if (H * W > 4) v[off + py(rng) * W + px(rng)] = -3e14;
    }
}

// Per-cell error metric: |gpu - ref| / max(|ref|, 1)
double cell_err(const double* g, const double* r, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(g[i])) return 1e300;
        m = std::max(m, std::fabs(g[i] - r[i]) / std::max(std::fabs(r[i]), 1.0));
    }
    return m;
}

template <class F>
float time_ms(F fn, int reps) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / static_cast<float>(reps);
}

} // namespace

OZAKI_TEST(CudaSignal2DSweep, AccuracyAllShapesWindowsBoundaries) {
    const size_t dims[] = {64, 128, 256, 512, 1024, 2048};
    std::vector<Shape> shapes;
    for (size_t h : dims)
        for (size_t w : dims) shapes.push_back({h, w});
    // Irregular / degenerate shapes
    for (Shape s : {Shape{1, 2048}, Shape{2048, 1}, Shape{3, 5}, Shape{37, 100}, Shape{100, 37},
                    Shape{65, 129}, Shape{257, 63}, Shape{1, 1}})
        shapes.push_back(s);

    const WinCfg cfgs[] = {
        {7, 7, 1, 1, BoundaryMode::ZeroPad, "15x15/g3x3"},
        {3, 10, 0, 2, BoundaryMode::Clamp, "7x21/g1x5"},
        {16, 4, -1, -1, BoundaryMode::Valid, "33x9/none"},
        {1, 1, 0, 0, BoundaryMode::ZeroPad, "3x3/center"},
        {0, 5, -1, -1, BoundaryMode::Clamp, "1x11/none"},
        {40, 40, 5, 5, BoundaryMode::ZeroPad, "81x81/g11 (fallback)"},
    };

    SignalWorkspace ws;
    std::mt19937_64 rng(2026);
    int n_cases = 0, n_fail = 0;
    double worst_ex = 0.0, worst_f64 = 0.0, worst_ps = 0.0;

    for (const Shape& s : shapes) {
        const size_t H = s.H, W = s.W, plane = H * W;
        const size_t B = std::min<size_t>(8, std::max<size_t>(1, (size_t(1) << 20) / plane));
        std::vector<double> h_spk(B * plane), h_cln(B * plane);
        for (size_t b = 0; b < B; ++b) {
            fill_plane(h_spk, b * plane, H, W, rng, true);
            fill_plane(h_cln, b * plane, H, W, rng, false);
        }
        double *d_spk = nullptr, *d_cln = nullptr, *d_out = nullptr;
        ASSERT_EQ(cudaMalloc(&d_spk, B * plane * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_cln, B * plane * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_out, B * plane * sizeof(double)), cudaSuccess);
        cudaMemcpy(d_spk, h_spk.data(), B * plane * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cln, h_cln.data(), B * plane * sizeof(double), cudaMemcpyHostToDevice);

        const size_t check_ch[2] = {0, B - 1};

        // ---- 2D prefix-sum (Exact128 with spikes, StandardFp64 on clean data) ----
        for (int mode = 0; mode < 2; ++mode) {
            const bool ex = (mode == 0);
            const double* d_src = ex ? d_spk : d_cln;
            const std::vector<double>& h_src = ex ? h_spk : h_cln;
            ASSERT_EQ(static_cast<int>(ozaki::cuda::batched_prefix_sum_2d(
                          d_src, d_out, B, H, W, ex ? ScanAccuracy::Exact128 : ScanAccuracy::StandardFp64, &ws)),
                      static_cast<int>(Status::Ok));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            for (size_t ch : check_ch) {
                std::vector<double> ref(plane), got(plane);
                ozaki::batched_prefix_sum_2d(h_src.data() + ch * plane, ref.data(), 1, H, W, ScanAccuracy::Exact128);
                cudaMemcpy(got.data(), d_out + ch * plane, plane * sizeof(double), cudaMemcpyDeviceToHost);
                const double e = cell_err(got.data(), ref.data(), plane);
                const double tol = ex ? 1e-13 : 1e-11;
                ++n_cases;
                worst_ps = std::max(worst_ps, ex ? e : 0.0);
                if (!(e < tol)) {
                    ++n_fail;
                    std::printf("  [FAIL] prefix2d %s H=%zu W=%zu ch=%zu err=%.3e\n",
                                ex ? "Exact128" : "Fp64", H, W, ch, e);
                }
            }
        }

        // ---- 2D moving average across all window / guard / boundary configs ----
        for (const WinCfg& c : cfgs) {
            if (c.bnd == BoundaryMode::Valid && (H < 2 * c.ry + 1 || W < 2 * c.rx + 1)) continue;
            const size_t outH = (c.bnd == BoundaryMode::Valid) ? H - 2 * c.ry : H;
            const size_t outW = (c.bnd == BoundaryMode::Valid) ? W - 2 * c.rx : W;
            const size_t oplane = outH * outW;
            for (int mode = 0; mode < 2; ++mode) {
                const bool ex = (mode == 0);
                const double* d_src = ex ? d_spk : d_cln;
                const std::vector<double>& h_src = ex ? h_spk : h_cln;
                Status st = ozaki::cuda::moving_average_2d(
                    d_src, d_out, B, H, W, c.ry, c.rx, c.gy, c.gx, c.bnd,
                    ex ? ScanAccuracy::Exact128 : ScanAccuracy::StandardFp64, &ws);
                ASSERT_EQ(static_cast<int>(st), static_cast<int>(Status::Ok));
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                for (size_t ch : check_ch) {
                    std::vector<double> ref(oplane), got(oplane);
                    ozaki::moving_average_2d(h_src.data() + ch * plane, ref.data(), 1, H, W,
                                             c.ry, c.rx, c.gy, c.gx, c.bnd, ScanAccuracy::Exact128);
                    cudaMemcpy(got.data(), d_out + ch * oplane, oplane * sizeof(double), cudaMemcpyDeviceToHost);
                    const double e = cell_err(got.data(), ref.data(), oplane);
                    const double tol = ex ? 1e-14 : (2e-13 * static_cast<double>(plane) + 1e-11);
                    ++n_cases;
                    if (ex) worst_ex = std::max(worst_ex, e);
                    else worst_f64 = std::max(worst_f64, e);
                    if (!(e < tol)) {
                        ++n_fail;
                        std::printf("  [FAIL] ma2d %s H=%zu W=%zu B=%zu %s %s ch=%zu err=%.3e\n",
                                    ex ? "Exact128" : "Fp64", H, W, B, c.name, bnd_name(c.bnd), ch, e);
                    }
                }
            }
        }
        cudaFree(d_spk);
        cudaFree(d_cln);
        cudaFree(d_out);
    }
    std::printf("\n  [2D SWEEP] %zu shapes x %zu window configs: %d checks, %d failures\n"
                "             worst err: MA Exact128 (with +1e15/-3e14 spikes)=%.2e | MA Fp64 (clean)=%.2e | "
                "PS Exact128=%.2e\n",
                shapes.size(), sizeof(cfgs) / sizeof(cfgs[0]), n_cases, n_fail, worst_ex, worst_f64, worst_ps);
    EXPECT_EQ(n_fail, 0);
}

OZAKI_TEST(CudaSignal2DSweep, PerformanceAllShapes) {
    const size_t dims[] = {64, 128, 256, 512, 1024, 2048};
    const size_t ry = 7, rx = 7;
    const int gy = 1, gx = 1;
    SignalWorkspace ws;
    std::mt19937_64 rng(7);

    std::printf("\n  ===== 2D Moving Average 15x15 / guard 3x3 (ZeroPad), batch sized to ~4M cells =====\n");
    std::printf("  %-11s %5s | %9s | %9s %7s %7s | %9s %7s %7s | %8s %8s\n", "H x W", "B", "Naive ms",
                "Exact ms", "xNaive", "GB/s", "Fp64 ms", "xNaive", "GB/s", "PS-Ex ms", "PS-64 ms");
    double min_speedup = 1e30;
    for (size_t H : dims) {
        for (size_t W : dims) {
            const size_t plane = H * W;
            const size_t B = std::max<size_t>(1, (size_t(1) << 22) / plane);
            const size_t total = B * plane;
            std::vector<double> h(total);
            std::uniform_real_distribution<double> u(0.0, 2.0);
            for (double& v : h) v = u(rng);
            double *d_in = nullptr, *d_out = nullptr;
            ASSERT_EQ(cudaMalloc(&d_in, total * sizeof(double)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_out, total * sizeof(double)), cudaSuccess);
            cudaMemcpy(d_in, h.data(), total * sizeof(double), cudaMemcpyHostToDevice);

            const dim3 nb(32, 8);
            const dim3 ng(static_cast<unsigned>((W + 31) / 32), static_cast<unsigned>((H + 7) / 8),
                          static_cast<unsigned>(B));
            const float t_naive = time_ms([&] {
                naive_ma2d_kernel<<<ng, nb>>>(d_in, d_out, B, H, W, ry, rx, gy, gx);
            }, 3);
            const float t_ex = time_ms([&] {
                ozaki::cuda::moving_average_2d(d_in, d_out, B, H, W, ry, rx, gy, gx, BoundaryMode::ZeroPad,
                                               ScanAccuracy::Exact128, &ws);
            }, 10);
            const float t_64 = time_ms([&] {
                ozaki::cuda::moving_average_2d(d_in, d_out, B, H, W, ry, rx, gy, gx, BoundaryMode::ZeroPad,
                                               ScanAccuracy::StandardFp64, &ws);
            }, 10);
            const float t_psx = time_ms([&] {
                ozaki::cuda::batched_prefix_sum_2d(d_in, d_out, B, H, W, ScanAccuracy::Exact128, &ws);
            }, 10);
            const float t_ps6 = time_ms([&] {
                ozaki::cuda::batched_prefix_sum_2d(d_in, d_out, B, H, W, ScanAccuracy::StandardFp64, &ws);
            }, 10);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const double gb = 2.0 * double(total) * sizeof(double) / 1e6;
            char name[32];
            std::snprintf(name, sizeof(name), "%zux%zu", H, W);
            std::printf("  %-11s %5zu | %9.3f | %9.3f %6.1fx %7.1f | %9.3f %6.1fx %7.1f | %8.3f %8.3f\n", name, B,
                        t_naive, t_ex, t_naive / t_ex, gb / t_ex, t_64, t_naive / t_64, gb / t_64, t_psx, t_ps6);
            min_speedup = std::min(min_speedup, double(t_naive / t_ex));
            cudaFree(d_in);
            cudaFree(d_out);
        }
    }
    std::printf("  Minimum Exact128 speedup over naive FP64: %.2fx\n", min_speedup);
    EXPECT_GT(min_speedup, 2.0);
}

OZAKI_TEST_MAIN()
