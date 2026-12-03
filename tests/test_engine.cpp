#include "test_framework.hpp"

#include "ozaki/engine.hpp"
#include "ozaki/optimizer.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

using namespace ozaki;

namespace {

double relative_frobenius_error(const std::vector<double>& got,
                                const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double diff = got[i] - ref[i];
        num += diff * diff;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) return std::sqrt(num);
    return std::sqrt(num / den);
}

// Compute exact integer-truncated product (reference for checking bitwise Ozaki-II exactness)
void exact_truncated_reference(
    size_t M, size_t N, size_t K,
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C_out) {
    std::vector<int32_t> mu(M), nu(N);
    for (size_t i = 0; i < M; ++i) {
        double mx = 0.0;
        for (size_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(A[i * K + k]));
        mu[i] = compute_shared_scale_exponent(mx, 0);
    }
    for (size_t j = 0; j < N; ++j) {
        double mx = 0.0;
        for (size_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(B[k * N + j]));
        nu[j] = compute_shared_scale_exponent(mx, 0);
    }
    C_out.assign(M * N, 0.0);
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            BigInt sum(0);
            for (size_t k = 0; k < K; ++k) {
                int64_t a_int = static_cast<int64_t>(std::trunc(std::ldexp(A[i * K + k], mu[i])));
                int64_t b_int = static_cast<int64_t>(std::trunc(std::ldexp(B[k * N + j], nu[j])));
                bool neg = (a_int < 0) != (b_int < 0);
                uint64_t ua = static_cast<uint64_t>(a_int < 0 ? -a_int : a_int);
                uint64_t ub = static_cast<uint64_t>(b_int < 0 ? -b_int : b_int);
                BigUInt prod = BigUInt(ua) * ub;
                sum = sum + BigInt(neg, prod);
            }
            C_out[i * N + j] = std::ldexp(sum.to_double_exact_round(), -(mu[i] + nu[j]));
        }
    }
}

} // namespace

OZAKI_TEST(Engine, ScaleAndTruncModEdgeCases) {
    // Zero row => scale_exp = 0
    EXPECT_EQ(compute_shared_scale_exponent(0.0, 0), 0);
    // 1.0 => 2^52 * 1.0 = 2^52 < 2^53
    EXPECT_EQ(compute_shared_scale_exponent(1.0, 0), 52);

    // Check extreme exponents (1e250 and 1e-250) do NOT overflow/underflow!
    auto bp = make_barrett_params(239);
    double huge = std::ldexp(1.5, 900); // 1.5 * 2^900
    int32_t s_huge = compute_shared_scale_exponent(huge, 0);
    // huge * 2^s_huge = 1.5 * 2^52 = 3 * 2^51
    uint64_t expected_int = 3ULL << 51;
    EXPECT_EQ(scale_trunc_mod(huge, s_huge, bp), static_cast<uint32_t>(expected_int % 239));
    EXPECT_EQ(scale_trunc_mod(-huge, s_huge, bp),
              static_cast<uint32_t>((239 - (expected_int % 239)) % 239));

    // Tiny subnormal value
    double tiny = std::ldexp(1.0, -1040);
    int32_t s_tiny = compute_shared_scale_exponent(tiny, 0);
    uint64_t expected_tiny = 1ULL << 52;
    EXPECT_EQ(scale_trunc_mod(tiny, s_tiny, bp), static_cast<uint32_t>(expected_tiny % 239));
}

OZAKI_TEST(Engine, BitwiseExactAcrossAllFormats) {
    // Paper Section II-A (p. 2):
    // "When the conditions of Section III-C hold, A'B' is formed exactly...
    //  Accuracy is then the same however the integer product is formed."
    // Therefore INT8, E4M3, E2M3, E2M1, and INT4 MUST ALL produce BITWISE IDENTICAL outputs
    // matching exact_truncated_reference!
    const size_t M = 11, N = 13, K = 19;
    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::uniform_int_distribution<int> exp_dist(-20, 19); // Paper Table II protocol!

    std::vector<double> A(M * K), B(K * N);
    for (size_t i = 0; i < M; ++i) {
        double scale = std::ldexp(1.0, exp_dist(rng));
        for (size_t k = 0; k < K; ++k) A[i * K + k] = dist(rng) * scale;
    }
    for (size_t k = 0; k < K; ++k) {
        double scale = std::ldexp(1.0, exp_dist(rng));
        for (size_t j = 0; j < N; ++j) B[k * N + j] = dist(rng) * scale;
    }

    std::vector<double> ref_trunc, ref_native(M * N, 0.0);
    exact_truncated_reference(M, N, K, A, B, ref_trunc);
    native_dgemm(Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                 M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, ref_native.data(), N);

    // Run with strict_exactness_check = true to prove zero accumulator overflow/rounding!
    for (Format fmt : {Format::INT8, Format::E4M3, Format::E2M3, Format::E2M1, Format::INT4}) {
        auto backend = std::make_shared<CpuReferenceBackend>(true);
        EngineOptions opt;
        opt.format = fmt;
        Engine engine(opt, backend);

        std::vector<double> C(M * N, 0.0);
        ExecutionStats stats{};
        Status st = engine.matmul(M, N, K, A.data(), B.data(), C.data(), &stats);
        ASSERT_EQ(static_cast<int>(st), static_cast<int>(Status::Ok));
        EXPECT_FALSE(stats.used_native_fallback);
        EXPECT_GT(stats.total_gemms_executed, 0ULL);

        // BITWISE identical to exact truncated reference!
        for (size_t idx = 0; idx < M * N; ++idx) {
            EXPECT_EQ(C[idx], ref_trunc[idx]);
        }
        // And within 1e-12 relative Frobenius norm of native FP64 (Paper Table II check)
        EXPECT_LT(relative_frobenius_error(C, ref_native), 1e-12);
    }
}

OZAKI_TEST(Engine, ZeroRowsColsAndNonSquareDimensions) {
    const size_t M = 7, N = 5, K = 11;
    std::vector<double> A(M * K, 1.25);
    std::vector<double> B(K * N, -0.75);
    // Make row 3 of A all zeros and col 2 of B all zeros
    for (size_t k = 0; k < K; ++k) {
        A[3 * K + k] = 0.0;
        B[k * N + 2] = 0.0;
    }
    std::vector<double> C_oz(M * N, 0.0), C_ref(M * N, 0.0);
    native_dgemm(Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                 M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C_ref.data(), N);

    EngineOptions opt;
    opt.format = Format::INT8;
    Engine engine(opt);
    ASSERT_EQ(static_cast<int>(engine.matmul(M, N, K, A.data(), B.data(), C_oz.data())),
              static_cast<int>(Status::Ok));

    for (size_t i = 0; i < M * N; ++i) {
        EXPECT_EQ(C_oz[i], C_ref[i]);
    }
}

OZAKI_TEST(Engine, SlabbingMatchesSinglePassBitwise) {
    // Paper Section V-B: splitting K into slabs of Kt terms must produce
    // BITWISE identical residues and final FP64 output!
    const size_t M = 9, N = 8, K = 37;
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    std::vector<double> A(M * K), B(K * N);
    for (double& x : A) x = dist(rng);
    for (double& x : B) x = dist(rng);

    std::vector<double> C_single(M * N, 0.0), C_slabbed(M * N, 0.0);
    ExecutionStats st_single{}, st_slab{};

    EngineOptions opt1;
    opt1.format = Format::E2M1;
    opt1.slab_kt = 0;
    Engine eng1(opt1, std::make_shared<CpuReferenceBackend>(true));
    ASSERT_EQ(static_cast<int>(eng1.matmul(M, N, K, A.data(), B.data(), C_single.data(), &st_single)),
              static_cast<int>(Status::Ok));
    EXPECT_EQ(st_single.num_slabs, 1ULL);

    // Force slab size Kt = 7 => ceil(37/7) = 6 slabs!
    EngineOptions opt2 = opt1;
    opt2.slab_kt = 7;
    Engine eng2(opt2, std::make_shared<CpuReferenceBackend>(true));
    ASSERT_EQ(static_cast<int>(eng2.matmul(M, N, K, A.data(), B.data(), C_slabbed.data(), &st_slab)),
              static_cast<int>(Status::Ok));
    EXPECT_EQ(st_slab.num_slabs, 6ULL);
    EXPECT_EQ(st_slab.total_gemms_executed, st_single.total_gemms_executed * 6ULL);

    for (size_t i = 0; i < M * N; ++i) {
        EXPECT_EQ(C_slabbed[i], C_single[i]);
    }
}

OZAKI_TEST(Engine, ExtendedPrecision53PlusD_SolvesSkewedRowsLosslessly) {
    // Paper Section VIII-C & VIII-E + Example 5:
    // On a row with dynamic range 2^16 (e.g. [2^16, 1.0, 1.0, ...]) where the large entry
    // cancels out in the dot product, standard 53-bit truncation loses the bottom 16 bits
    // of the small entries, whereas 53 + d (d = 16) mode removes the loss completely!
    const size_t M = 4, N = 4, K = 16;
    std::vector<double> A(M * K, 0.0), B(K * N, 0.0);
    // Row 0 has a huge entry 2^40 at k=0, -2^40 at k=1, and tiny precise 1.0 + 2^-45 at k=2..15
    for (size_t i = 0; i < M; ++i) {
        A[i * K + 0] = std::ldexp(1.0, 16);
        A[i * K + 1] = -std::ldexp(1.0, 16);
        for (size_t k = 2; k < K; ++k) {
            // Non-zero bits all the way down to bit -52 (1/3 = 0.010101..._2)
            A[i * K + k] = 1.0 + 1.0 / static_cast<double>(3 + k + i);
        }
    }
    for (size_t j = 0; j < N; ++j) {
        B[0 * N + j] = 1.0;
        B[1 * N + j] = 1.0;
        for (size_t k = 2; k < K; ++k) {
            B[k * N + j] = 1.0 + 1.0 / static_cast<double>(5 + j + k);
        }
    }

    // Exact sum of (k=2..15) since k=0 and k=1 cancel identically!
    std::vector<double> C_exact(M * N, 0.0);
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double s = 0.0;
            for (size_t k = 2; k < K; ++k) s += A[i * K + k] * B[k * N + j];
            C_exact[i * N + j] = s;
        }
    }

    // Standard d=0 loses bits beyond 53-16 = 37 bits -> error ~ 2^-37 ~ 7e-12
    EngineOptions opt_d0;
    opt_d0.format = Format::INT8;
    opt_d0.extra_bits_d = 0;
    Engine eng0(opt_d0);
    std::vector<double> C_d0(M * N, 0.0);
    ASSERT_EQ(static_cast<int>(eng0.matmul(M, N, K, A.data(), B.data(), C_d0.data())),
              static_cast<int>(Status::Ok));

    // Extended d=16 keeps 53+16 = 69 bits -> ZERO truncation loss!
    EngineOptions opt_d16;
    opt_d16.format = Format::INT8;
    opt_d16.extra_bits_d = 16;
    Engine eng16(opt_d16);
    std::vector<double> C_d16(M * N, 0.0);
    ASSERT_EQ(static_cast<int>(eng16.matmul(M, N, K, A.data(), B.data(), C_d16.data())),
              static_cast<int>(Status::Ok));

    double err_d0 = relative_frobenius_error(C_d0, C_exact);
    double err_d16 = relative_frobenius_error(C_d16, C_exact);
    EXPECT_GT(err_d0, 1e-13);   // confirms truncation actually bit d=0!
    EXPECT_LT(err_d16, 1e-15);  // d=16 recovers full FP64 machine epsilon!
}

OZAKI_TEST(Engine, BlasLayoutTransposeAlphaBetaAndLeadingDims) {
    // Test all combinations of RowMajor/ColMajor, NoTrans/Trans, alpha, beta, padded lda/ldb/ldc
    const size_t M = 6, N = 5, K = 7;
    const size_t pad = 3;
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> dist(-3.0, 3.0);

    EngineOptions opt;
    opt.format = Format::INT8;
    Engine engine(opt);

    for (Layout layout : {Layout::RowMajor, Layout::ColMajor}) {
        for (Transpose ta : {Transpose::NoTrans, Transpose::Trans}) {
            for (Transpose tb : {Transpose::NoTrans, Transpose::Trans}) {
                const size_t a_rows = (ta == Transpose::NoTrans) ? M : K;
                const size_t a_cols = (ta == Transpose::NoTrans) ? K : M;
                const size_t b_rows = (tb == Transpose::NoTrans) ? K : N;
                const size_t b_cols = (tb == Transpose::NoTrans) ? N : K;

                const size_t lda = (layout == Layout::RowMajor ? a_cols : a_rows) + pad;
                const size_t ldb = (layout == Layout::RowMajor ? b_cols : b_rows) + pad;
                const size_t ldc = (layout == Layout::RowMajor ? N : M) + pad;

                const size_t a_size = (layout == Layout::RowMajor ? a_rows : a_cols) * lda;
                const size_t b_size = (layout == Layout::RowMajor ? b_rows : b_cols) * ldb;
                const size_t c_size = (layout == Layout::RowMajor ? M : N) * ldc;

                std::vector<double> A(a_size), B(b_size), C_oz(c_size), C_ref(c_size);
                for (double& x : A) x = dist(rng);
                for (double& x : B) x = dist(rng);
                for (double& x : C_oz) x = dist(rng);
                C_ref = C_oz;

                const double alpha = -2.25;
                const double beta = 0.75;

                native_dgemm(layout, ta, tb, M, N, K,
                             alpha, A.data(), lda, B.data(), ldb, beta, C_ref.data(), ldc);
                Status st = engine.dgemm(layout, ta, tb, M, N, K,
                                         alpha, A.data(), lda, B.data(), ldb, beta, C_oz.data(), ldc);
                ASSERT_EQ(static_cast<int>(st), static_cast<int>(Status::Ok));
                EXPECT_LT(relative_frobenius_error(C_oz, C_ref), 1e-13);
            }
        }
    }
}

OZAKI_TEST_MAIN()
