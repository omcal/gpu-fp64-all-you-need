#include "test_framework.hpp"

#include "ozaki/double_float.hpp"
#include "ozaki/small_solver.hpp"

#include <cmath>
#include <complex>
#include <random>
#include <vector>

using namespace ozaki;

namespace {

// Build a well-conditioned N x N complex Hermitian positive-definite matrix
// A = U * diag(lambda) * U^H + diag_load * I via A = M * M^H + shift * I.
void make_hpd_matrix(
    std::mt19937_64& rng, int n, double shift, double scale,
    std::vector<Complex64>& A_out) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::complex<double>> M(static_cast<size_t>(n) * n);
    for (auto& z : M) z = {nd(rng), nd(rng)};

    A_out.assign(static_cast<size_t>(n) * n, {0.0, 0.0});
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            std::complex<double> s(0.0, 0.0);
            for (int k = 0; k < n; ++k) {
                s += M[i * n + k] * std::conj(M[j * n + k]);
            }
            if (i == j) s = {s.real() + shift, 0.0};
            A_out[i * n + j] = {s.real() * scale, s.imag() * scale};
        }
    }
}

double rel_err_vec(const std::vector<Complex64>& a, const std::vector<Complex64>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double dr = a[i].re - b[i].re;
        double di = a[i].im - b[i].im;
        num += dr * dr + di * di;
        den += b[i].re * b[i].re + b[i].im * b[i].im;
    }
    return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

} // namespace

OZAKI_TEST(DoubleFloat, BasicEftPrecisionBounds) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-100.0, 100.0);

    double max_roundtrip = 0.0;
    double max_add_err = 0.0;
    double max_mul_err = 0.0;
    double max_div_err = 0.0;

    for (int i = 0; i < 10000; ++i) {
        double a = u(rng);
        double b = u(rng);
        if (std::fabs(b) < 0.1) b = 1.25;

        df64 da = df64::from_double(a);
        df64 db = df64::from_double(b);

        max_roundtrip = std::max(max_roundtrip, std::fabs(da.to_double() - a) / (std::fabs(a) + 1e-30));

        double a_df_val = da.to_double();
        double b_df_val = db.to_double();

        double ref_add = a_df_val + b_df_val;
        double got_add = df_add(da, db).to_double();
        if (std::fabs(ref_add) > 1e-6) {
            max_add_err = std::max(max_add_err, std::fabs(got_add - ref_add) / std::fabs(ref_add));
        }

        double ref_mul = a_df_val * b_df_val;
        double got_mul = df_mul(da, db).to_double();
        max_mul_err = std::max(max_mul_err, std::fabs(got_mul - ref_mul) / std::fabs(ref_mul));

        double ref_div = a_df_val / b_df_val;
        double got_div = df_div(da, db).to_double();
        max_div_err = std::max(max_div_err, std::fabs(got_div - ref_div) / std::fabs(ref_div));
    }

    // 48-bit precision => ~3.55e-15 unit roundoff; Joldes-Muller-Popescu bounds < 1e-13
    EXPECT_LT(max_roundtrip, 1e-14);
    EXPECT_LT(max_add_err, 5e-14);
    EXPECT_LT(max_mul_err, 5e-14);
    EXPECT_LT(max_div_err, 1e-13);

    // Dot product test using df_fma_unnorm vs long double
    const int K = 128;
    long double ref_dot = 0.0L;
    float acc_hi = 0.0f, acc_lo = 0.0f;
    for (int k = 0; k < K; ++k) {
        double x = u(rng), y = u(rng);
        ref_dot += static_cast<long double>(x) * static_cast<long double>(y);
        df_fma_unnorm(df64::from_double(x), df64::from_double(y), acc_hi, acc_lo);
    }
    double got_dot = df_renorm(acc_hi, acc_lo).to_double();
    double dot_err = std::fabs(got_dot - static_cast<double>(ref_dot)) / std::fabs(static_cast<double>(ref_dot));
    EXPECT_LT(dot_err, 1e-13);
}

OZAKI_TEST(SmallSolver, CpuBatchedHermitianMixedPrecisionAndScaling) {
    std::mt19937_64 rng(777);
    std::normal_distribution<double> nd(0.0, 1.0);

    for (int n : {4, 6, 8, 12}) {
        const size_t batch = 32;
        std::vector<Complex64> A_inter(batch * n * n), rhs_inter(batch * n);
        std::vector<Complex64> A_strid(batch * n * n), rhs_strid(batch * n);
        std::vector<Complex64> x_true_inter(batch * n);

        const double diag_load = 0.25;
        for (size_t b = 0; b < batch; ++b) {
            std::vector<Complex64> Ab;
            // Test both O(1) matrices and extreme 1e-40 / 1e+40 scaling!
            double scale = (b == 1) ? 1e-40 : ((b == 2) ? 1e+40 : 1.0);
            make_hpd_matrix(rng, n, 0.5, scale, Ab);

            std::vector<Complex64> xb(n);
            for (int i = 0; i < n; ++i) {
                xb[i] = {nd(rng), nd(rng)};
                x_true_inter[b * n + i] = xb[i];
            }
            for (int i = 0; i < n; ++i) {
                double br = 0.0, bi = 0.0;
                for (int j = 0; j < n; ++j) {
                    Complex64 aij = Ab[i * n + j];
                    if (i == j) aij.re += diag_load * scale;
                    br += aij.re * xb[j].re - aij.im * xb[j].im;
                    bi += aij.re * xb[j].im + aij.im * xb[j].re;
                    A_inter[b * n * n + i * n + j] = Ab[i * n + j];
                    A_strid[(i * n + j) * batch + b] = Ab[i * n + j];
                }
                // For simplicity, bake diag_load into A diagonal for extreme-scaled entries
                if (b == 1 || b == 2) {
                    A_inter[b * n * n + i * n + i].re += diag_load * scale;
                    A_strid[(i * n + i) * batch + b].re += diag_load * scale;
                    // undo the fixed diag_load=0.25 below for b=1,2 by testing diag_load=0 on scaled batch
                }
                rhs_inter[b * n + i] = {br, bi};
                rhs_strid[i * batch + b] = {br, bi};
            }
        }

        // First test O(1) batch (b = 3..31) with explicit diag_load = 0.25
        std::vector<Complex64> A_o1((batch - 3) * n * n), rhs_o1((batch - 3) * n), x_true_o1((batch - 3) * n);
        std::copy(A_inter.begin() + 3 * n * n, A_inter.end(), A_o1.begin());
        std::copy(rhs_inter.begin() + 3 * n, rhs_inter.end(), rhs_o1.begin());
        std::copy(x_true_inter.begin() + 3 * n, x_true_inter.end(), x_true_o1.begin());

        std::vector<Complex64> x_fp64(x_true_o1.size()), x_m64(x_true_o1.size()), x_mdf(x_true_o1.size());
        ASSERT_EQ(batched_hermitian_solve(A_o1.data(), rhs_o1.data(), x_fp64.data(), batch - 3, n,
                                          HermitianSolverMode::NativeFp64, 0, diag_load),
                  Status::Ok);
        ASSERT_EQ(batched_hermitian_solve(A_o1.data(), rhs_o1.data(), x_m64.data(), batch - 3, n,
                                          HermitianSolverMode::MixedFp32Fp64, 2, diag_load),
                  Status::Ok);
        ASSERT_EQ(batched_hermitian_solve(A_o1.data(), rhs_o1.data(), x_mdf.data(), batch - 3, n,
                                          HermitianSolverMode::MixedFp32DoubleFloat, 2, diag_load),
                  Status::Ok);

        EXPECT_LT(rel_err_vec(x_fp64, x_true_o1), 1e-14);
        EXPECT_LT(rel_err_vec(x_m64, x_true_o1), 1e-14);
        EXPECT_LT(rel_err_vec(x_mdf, x_true_o1), 5e-13);

        // Test extreme scaling (1e-40 and 1e+40) with diag_load = 0.0
        std::vector<Complex64> A_ext(2 * n * n), rhs_ext(2 * n), x_true_ext(2 * n);
        std::copy(A_inter.begin() + 1 * n * n, A_inter.begin() + 3 * n * n, A_ext.begin());
        std::copy(rhs_inter.begin() + 1 * n, rhs_inter.begin() + 3 * n, rhs_ext.begin());
        std::copy(x_true_inter.begin() + 1 * n, x_true_inter.begin() + 3 * n, x_true_ext.begin());

        std::vector<Complex64> x_ext_m64(2 * n), x_ext_mdf(2 * n);
        ASSERT_EQ(batched_hermitian_solve(A_ext.data(), rhs_ext.data(), x_ext_m64.data(), 2, n,
                                          HermitianSolverMode::MixedFp32Fp64, 2, 0.0),
                  Status::Ok);
        ASSERT_EQ(batched_hermitian_solve(A_ext.data(), rhs_ext.data(), x_ext_mdf.data(), 2, n,
                                          HermitianSolverMode::MixedFp32DoubleFloat, 2, 0.0),
                  Status::Ok);
        EXPECT_LT(rel_err_vec(x_ext_m64, x_true_ext), 1e-14);
        EXPECT_LT(rel_err_vec(x_ext_mdf, x_true_ext), 5e-13);

        // Test BatchStrided layout on O(1) batch
        std::vector<Complex64> A_s_o1((batch - 3) * n * n), rhs_s_o1((batch - 3) * n), x_s_mdf((batch - 3) * n);
        for (size_t b = 3; b < batch; ++b) {
            for (int r = 0; r < n; ++r) {
                rhs_s_o1[r * (batch - 3) + (b - 3)] = rhs_inter[b * n + r];
                for (int c = 0; c < n; ++c) {
                    A_s_o1[(r * n + c) * (batch - 3) + (b - 3)] = A_inter[b * n * n + r * n + c];
                }
            }
        }
        ASSERT_EQ(batched_hermitian_solve(A_s_o1.data(), rhs_s_o1.data(), x_s_mdf.data(), batch - 3, n,
                                          HermitianSolverMode::MixedFp32DoubleFloat, 2, diag_load,
                                          BatchLayout::BatchStrided),
                  Status::Ok);
        std::vector<Complex64> x_s_unpacked(x_true_o1.size());
        for (size_t b = 0; b < batch - 3; ++b) {
            for (int r = 0; r < n; ++r) x_s_unpacked[b * n + r] = x_s_mdf[r * (batch - 3) + b];
        }
        EXPECT_LT(rel_err_vec(x_s_unpacked, x_true_o1), 5e-13);

        // Test direct cdf64 input API (batched_hermitian_solve_df64) on BatchStrided layout
        std::vector<cdf64> A_df(A_s_o1.size()), rhs_df(rhs_s_o1.size());
        for (size_t i = 0; i < A_s_o1.size(); ++i) A_df[i] = cdf64::from_double(A_s_o1[i].re, A_s_o1[i].im);
        for (size_t i = 0; i < rhs_s_o1.size(); ++i) rhs_df[i] = cdf64::from_double(rhs_s_o1[i].re, rhs_s_o1[i].im);
        std::vector<Complex64> x_s_dir(rhs_s_o1.size());
        ASSERT_EQ(batched_hermitian_solve_df64(A_df.data(), rhs_df.data(), x_s_dir.data(), batch - 3, n,
                                               2, diag_load, BatchLayout::BatchStrided),
                  Status::Ok);
        for (size_t b = 0; b < batch - 3; ++b) {
            for (int r = 0; r < n; ++r) x_s_unpacked[b * n + r] = x_s_dir[r * (batch - 3) + b];
        }
        EXPECT_LT(rel_err_vec(x_s_unpacked, x_true_o1), 5e-13);
    }
}

OZAKI_TEST_MAIN()
