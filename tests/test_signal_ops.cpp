#include "test_framework.hpp"

#include "ozaki/signal_ops.hpp"

#include <cmath>
#include <random>
#include <vector>

using namespace ozaki;

OZAKI_TEST(SignalOps, PrefixSum1DAndBatchedExactness) {
    // Test inclusive & exclusive prefix sum under extreme spike cancellation (+1e15, ..., -1e15)
    const size_t n = 1024;
    std::vector<double> in(n, 0.0);
    in[0] = 1e15;
    for (size_t i = 1; i < n - 1; ++i) in[i] = 1.0 + 1.0 / static_cast<double>(i + 2);
    in[n - 1] = -1e15;

    std::vector<double> out_std(n), out_exact(n);
    ASSERT_EQ(static_cast<int>(prefix_sum_1d(in.data(), out_std.data(), n, true, ScanAccuracy::StandardFp64)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(static_cast<int>(prefix_sum_1d(in.data(), out_exact.data(), n, true, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));

    // Exact sum of elements 1..n-2 (since in[0] + in[n-1] == 0!)
    long double true_sum = 0.0L;
    for (size_t i = 1; i < n - 1; ++i) true_sum += static_cast<long double>(in[i]);
    double expected_final = static_cast<double>(true_sum);

    double err_std = std::fabs(out_std[n - 1] - expected_final) / std::fabs(expected_final);
    double err_exact = std::fabs(out_exact[n - 1] - expected_final) / std::fabs(expected_final);
    EXPECT_GT(err_std, 1e-6);    // Standard FP64 loses precision across +1e15..-1e15
    EXPECT_LT(err_exact, 1e-15); // Exact128 recovers full FP64 machine precision!

    // Exclusive scan check
    std::vector<double> exc(n);
    ASSERT_EQ(static_cast<int>(prefix_sum_1d(in.data(), exc.data(), n, false, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    EXPECT_EQ(exc[0], 0.0);
    EXPECT_EQ(exc[1], in[0]);
    EXPECT_NEAR(exc[n - 1], 1e15 + expected_final, 1.0);

    // Batched prefix sum (5 rows of length 37)
    const size_t B = 5, L = 37;
    std::vector<double> bin(B * L), bout(B * L);
    for (size_t b = 0; b < B; ++b)
        for (size_t i = 0; i < L; ++i)
            bin[b * L + i] = static_cast<double>(b + 1) * static_cast<double>(i + 1);
    ASSERT_EQ(static_cast<int>(batched_prefix_sum(bin.data(), bout.data(), B, L, true, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    for (size_t b = 0; b < B; ++b) {
        double acc = 0.0;
        for (size_t i = 0; i < L; ++i) {
            acc += bin[b * L + i];
            EXPECT_EQ(bout[b * L + i], acc);
        }
    }
}

OZAKI_TEST(SignalOps, MovingAverageCenteredCausalGuardAndSpikeImmunity) {
    const size_t len = 200;
    const size_t radius = 16;
    const size_t guard = 4;

    // Constant signal with ONE massive spike at index 40:
    // After index 40 + radius, a centered moving average MUST return exact 1.0!
    // Naive FP64 prefix-diff gets corrupted for the entire rest of the signal!
    std::vector<double> in(len, 1.0);
    in[40] = 1e15;

    std::vector<double> out_std(len), out_exact(len);
    ASSERT_EQ(static_cast<int>(moving_average_1d(in.data(), out_std.data(), 1, len, radius, 0,
                                                 false, BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(static_cast<int>(moving_average_1d(in.data(), out_exact.data(), 1, len, radius, 0,
                                                 false, BoundaryMode::ZeroPad, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));

    // Past the spike (indices 80..180), exact moving average must be identically 1.0!
    for (size_t i = 80; i <= 180; ++i) {
        EXPECT_NEAR(out_exact[i], 1.0, 1e-15);
    }

    // Centered moving average WITH guard cells (radius=16, guard=4):
    // At index 40 (center == spike), guard excludes [36..44] so spike is EXCLUDED => exact 1.0!
    std::vector<double> out_guard(len);
    ASSERT_EQ(static_cast<int>(moving_average_1d(in.data(), out_guard.data(), 1, len, radius, guard,
                                                 false, BoundaryMode::ZeroPad, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    EXPECT_NEAR(out_guard[40], 1.0, 1e-15);
    // At index 40 + guard + 1 = 45, spike IS in the outer window (count = 2*(16-4) = 24)
    double expected_45 = (1e15 + 23.0) / 24.0;
    EXPECT_NEAR(out_guard[45], expected_45, 1e-3);

    // Valid causal moving average
    std::vector<double> seq = {1, 2, 3, 4, 5, 6};
    std::vector<double> out_causal(4);
    ASSERT_EQ(static_cast<int>(moving_average_1d(seq.data(), out_causal.data(), 1, 6, 2, 0,
                                                 true, BoundaryMode::Valid, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    EXPECT_NEAR(out_causal[0], 2.0, 1e-15); // (1+2+3)/3
    EXPECT_NEAR(out_causal[1], 3.0, 1e-15); // (2+3+4)/3
    EXPECT_NEAR(out_causal[2], 4.0, 1e-15); // (3+4+5)/3
    EXPECT_NEAR(out_causal[3], 5.0, 1e-15); // (4+5+6)/3
}

OZAKI_TEST(SignalOps, Stencil1DAnd2DCorrectness) {
    // 1D 5-tap symmetric stencil
    const double w1d[5] = {0.1, 0.2, 0.4, 0.2, 0.1};
    std::vector<double> x = {1, 2, 3, 4, 5, 6, 7};
    std::vector<double> y_valid(3), y_clamp(7);
    ASSERT_EQ(static_cast<int>(stencil_1d(x.data(), y_valid.data(), 1, 7, w1d, 5, BoundaryMode::Valid)),
              static_cast<int>(Status::Ok));
    EXPECT_NEAR(y_valid[0], 3.0, 1e-15);
    EXPECT_NEAR(y_valid[1], 4.0, 1e-15);
    EXPECT_NEAR(y_valid[2], 5.0, 1e-15);

    ASSERT_EQ(static_cast<int>(stencil_1d(x.data(), y_clamp.data(), 1, 7, w1d, 5, BoundaryMode::Clamp)),
              static_cast<int>(Status::Ok));
    // At i=0 with clamp: [1, 1, 1, 2, 3] . [0.1, 0.2, 0.4, 0.2, 0.1] = 1.4
    EXPECT_NEAR(y_clamp[0], 1.4, 1e-15);

    // 2D 3x3 Laplacian stencil on linear ramp f(r, c) = 2*r + 3*c -> interior Laplacian == 0!
    const size_t H = 8, W = 9;
    std::vector<double> img(H * W);
    for (size_t r = 0; r < H; ++r)
        for (size_t c = 0; c < W; ++c)
            img[r * W + c] = 2.0 * double(r) + 3.0 * double(c);
    const double lap[9] = {0, 1, 0, 1, -4, 1, 0, 1, 0};
    std::vector<double> out2d((H - 2) * (W - 2));
    ASSERT_EQ(static_cast<int>(stencil_2d(img.data(), out2d.data(), H, W, lap, 3, 3, BoundaryMode::Valid)),
              static_cast<int>(Status::Ok));
    for (double v : out2d) EXPECT_NEAR(v, 0.0, 1e-15);
}

OZAKI_TEST(SignalOps, PrefixSum2DAndMovingAverage2DWithGuard) {
    // 2 channels x 16 x 16 plane with fractional background (2.03) and a massive 1e15 spike at (5, 5).
    // Note: ulp(1e15) = 0.125 > 0.03, so standard FP64 SAT loses the fractional part past (5, 5)!
    const size_t B = 2, H = 16, W = 16;
    const double bg = 2.03;
    std::vector<double> in(B * H * W, bg);
    for (size_t b = 0; b < B; ++b) {
        in[(b * H + 5) * W + 5] = 1e15;
    }

    // 2D inclusive prefix-sum exactness
    std::vector<double> sat_exact(B * H * W);
    ASSERT_EQ(static_cast<int>(batched_prefix_sum_2d(in.data(), sat_exact.data(), B, H, W, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    // At (4, 4), spike at (5, 5) is NOT included -> 25 * bg
    EXPECT_NEAR(sat_exact[4 * W + 4], 25.0 * bg, 1e-13);
    // At (15, 15), total sum = (255 * bg + 1e15)
    EXPECT_NEAR(sat_exact[15 * W + 15], 1e15 + 255.0 * bg, 1.0);

    // 2D moving average: 5x5 outer (ry=2, rx=2), 3x3 guard (gy=1, gx=1), ZeroPad
    std::vector<double> ma_std(B * H * W), ma_exact(B * H * W);
    ASSERT_EQ(static_cast<int>(moving_average_2d(
                  in.data(), ma_std.data(), B, H, W, 2, 2, 1, 1,
                  BoundaryMode::ZeroPad, ScanAccuracy::StandardFp64)),
              static_cast<int>(Status::Ok));
    ASSERT_EQ(static_cast<int>(moving_average_2d(
                  in.data(), ma_exact.data(), B, H, W, 2, 2, 1, 1,
                  BoundaryMode::ZeroPad, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));

    // At (5, 5), the 3x3 guard box excludes the spike -> exact bg!
    EXPECT_NEAR(ma_exact[5 * W + 5], bg, 1e-14);
    // At (12, 12) (past the spike), Exact128 recovers exact bg while StandardFp64 is corrupted!
    EXPECT_NEAR(ma_exact[12 * W + 12], bg, 1e-14);
    EXPECT_NEAR(ma_exact[(1 * H + 12) * W + 12], bg, 1e-14);
    EXPECT_GT(std::fabs(ma_std[12 * W + 12] - bg), 1e-3);

    // Valid boundary mode output shape: (H - 4) x (W - 4) = 12 x 12
    std::vector<double> ma_valid(B * (H - 4) * (W - 4));
    ASSERT_EQ(static_cast<int>(moving_average_2d(
                  in.data(), ma_valid.data(), B, H, W, 2, 2, 1, 1,
                  BoundaryMode::Valid, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    // Valid index (3, 3) corresponds to input (5, 5) -> guard excludes spike -> exact bg!
    EXPECT_NEAR(ma_valid[3 * (W - 4) + 3], bg, 1e-14);
    // Valid index (10, 10) corresponds to input (12, 12) -> exact bg!
    EXPECT_NEAR(ma_valid[10 * (W - 4) + 10], bg, 1e-14);

    // Clamp boundary mode on constant 3.0 plane with single-cell center guard (gy=0, gx=0) -> 3.0 everywhere!
    std::vector<double> c3(H * W, 3.0), ma_clamp(H * W);
    ASSERT_EQ(static_cast<int>(moving_average_2d(
                  c3.data(), ma_clamp.data(), 1, H, W, 2, 2, 0, 0,
                  BoundaryMode::Clamp, ScanAccuracy::Exact128)),
              static_cast<int>(Status::Ok));
    for (double v : ma_clamp) EXPECT_NEAR(v, 3.0, 1e-15);
}

OZAKI_TEST_MAIN()
