#include "test_framework.hpp"

#include "ozaki/blas_dropin.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace ozaki;

OZAKI_TEST(BlasDropin, CblasDgemmSignatureAndSemantics) {
    const int M = 10, N = 8, K = 12;
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> dist(-5.0, 5.0);

    std::vector<double> A(M * K), B(K * N), C_oz(M * N), C_ref(M * N);
    for (double& x : A) x = dist(rng);
    for (double& x : B) x = dist(rng);
    for (double& x : C_oz) x = dist(rng);
    C_ref = C_oz;

    // Force Ozaki emulation (disable small-size fallback)
    EXPECT_EQ(ozaki_configure(static_cast<int>(Format::INT8), 0, 0), 0);

    native_dgemm(Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                 M, N, K, 1.5, A.data(), K, B.data(), N, -0.5, C_ref.data(), N);
    ozaki_cblas_dgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.5, A.data(), K, B.data(), N, -0.5, C_oz.data(), N);

    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < C_ref.size(); ++i) {
        err += (C_oz[i] - C_ref[i]) * (C_oz[i] - C_ref[i]);
        norm += C_ref[i] * C_ref[i];
    }
    EXPECT_LT(std::sqrt(err / norm), 1e-13);
}

OZAKI_TEST(BlasDropin, BetaZeroDoesNotPropagateNaN) {
    // Standard BLAS contract: when beta == 0, C is overwritten without multiplying NaN*0
    const int M = 4, N = 4, K = 4;
    std::vector<double> A(M * K, 2.0), B(K * N, 3.0);
    std::vector<double> C(M * N, std::numeric_limits<double>::quiet_NaN());

    ozaki_cblas_dgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C.data(), N);
    for (double v : C) {
        EXPECT_FALSE(std::isnan(v));
        EXPECT_EQ(v, 24.0);
    }

    // Also when alpha == 0 and beta == 0
    std::fill(C.begin(), C.end(), std::numeric_limits<double>::quiet_NaN());
    ozaki_cblas_dgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 0.0, A.data(), K, B.data(), N, 0.0, C.data(), N);
    for (double v : C) {
        EXPECT_FALSE(std::isnan(v));
        EXPECT_EQ(v, 0.0);
    }
}

OZAKI_TEST(BlasDropin, NativeFallbackThreshold) {
    EngineOptions opt;
    opt.format = Format::INT8;
    opt.native_fallback_flops_threshold = 10000;
    Engine engine(opt);

    const size_t M = 4, N = 4, K = 4; // 64 < 10000 => fallback
    std::vector<double> A(M * K, 1.0), B(K * N, 2.0), C(M * N, 0.0);
    ExecutionStats st{};
    ASSERT_EQ(static_cast<int>(engine.matmul(M, N, K, A.data(), B.data(), C.data(), &st)),
              static_cast<int>(Status::Ok));
    EXPECT_TRUE(st.used_native_fallback);
    for (double v : C) EXPECT_EQ(v, 8.0);
}

OZAKI_TEST(BlasDropin, ConcurrentThreadSafety) {
    // Verify multiple threads calling ozaki::matmul concurrently are race-free
    EXPECT_EQ(ozaki_configure(static_cast<int>(Format::INT8), 0, 0), 0);
    const size_t M = 8, N = 8, K = 8;
    std::vector<double> A(M * K, 1.5), B(K * N, -2.0);

    std::vector<std::thread> threads;
    std::vector<int> ok(4, 0);
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            std::vector<double> C(M * N, 0.0);
            Status s = ozaki::matmul(M, N, K, A.data(), B.data(), C.data());
            bool match = (s == Status::Ok);
            for (double v : C) {
                if (v != -24.0) match = false;
            }
            ok[t] = match ? 1 : 0;
        });
    }
    for (auto& th : threads) th.join();
    for (int v : ok) EXPECT_EQ(v, 1);
}

OZAKI_TEST_MAIN()
