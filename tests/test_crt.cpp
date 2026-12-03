#include "test_framework.hpp"

#include "ozaki/crt.hpp"
#include "ozaki/optimizer.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace ozaki;

OZAKI_TEST(CRT, TwoStep32BitBarrettExactness) {
    // Exhaustive spot checks across moduli 2..2048 and values up to 2^53 - 1
    std::mt19937_64 rng(0x5A17C0DEULL);
    const uint64_t edge_vals[] = {
        0ULL, 1ULL, 2ULL, (1ULL << 27) - 1, (1ULL << 27), (1ULL << 27) + 1,
        (1ULL << 32) - 1, (1ULL << 32), (1ULL << 52), (1ULL << 53) - 1
    };
    for (uint32_t m : {2u, 3u, 7u, 11u, 13u, 115u, 169u, 239u, 251u, 255u, 256u, 1009u, 2039u}) {
        auto bp = make_barrett_params(m);
        for (uint64_t v : edge_vals) {
            EXPECT_EQ(barrett_reduce_u53(v, bp), static_cast<uint32_t>(v % m));
        }
        for (int i = 0; i < 2000; ++i) {
            uint64_t v = rng() & ((1ULL << 53) - 1);
            EXPECT_EQ(barrett_reduce_u53(v, bp), static_cast<uint32_t>(v % m));
        }
    }
}

OZAKI_TEST(CRT, ExactReconstructionAndBoundaryFallback) {
    // Use optimal INT8 16-channel moduli (~124 bits)
    Configuration cfg = make_preset_int8_optimal(16384);
    CrtPlan crt(cfg.moduli());
    ASSERT_TRUE(crt.valid());
    EXPECT_TRUE(crt.fits_256bit());

    const BigUInt& P = crt.modulus_product();
    const BigUInt half_P = crt.half_product();
    const BigUInt neg_bound = (P - BigUInt(1)) / 2ULL;

    auto check_value = [&](const BigInt& val) {
        std::vector<uint32_t> rem(crt.num_channels());
        for (size_t i = 0; i < crt.num_channels(); ++i) {
            uint32_t m = crt.moduli()[i];
            uint64_t r = val.mag % m;
            if (val.negative && r != 0) {
                r = m - r;
            }
            rem[i] = static_cast<uint32_t>(r);
        }
        BigInt rec = crt.reconstruct_exact(rem.data());
        EXPECT_EQ(rec, val);

        double expected_d = val.to_double_exact_round();
        double fast_d = crt.reconstruct_to_double(rem.data(), 0);
        EXPECT_EQ(fast_d, expected_d);
    };

    // Zero, small positive & negative
    check_value(BigInt(0));
    check_value(BigInt(1));
    check_value(BigInt(-1));
    check_value(BigInt(123456789012345LL));
    check_value(BigInt(-987654321098765LL));

    // Exact boundary values right next to +P/2 and -P/2 (exercises quotient-estimate fallback!)
    check_value(BigInt(false, half_P));
    check_value(BigInt(false, half_P - BigUInt(1)));
    check_value(BigInt(true, neg_bound));
    check_value(BigInt(true, neg_bound - BigUInt(1)));

    // Exact halfway rounding tie-to-even values across 120-bit range
    check_value(BigInt(false, BigUInt::from_pow2(110) + BigUInt::from_pow2(57)));
    check_value(BigInt(false, BigUInt::from_pow2(110) + BigUInt::from_pow2(57) + BigUInt(1)));
    check_value(BigInt(true, BigUInt::from_pow2(110) + BigUInt::from_pow2(57) + BigUInt(1)));
}

OZAKI_TEST(CRT, Extended256BitProductForD64) {
    // Paper Section VIII-C & Example 5: Reconstruct handles modulus products up to 256 bits!
    // Build a 32-modulus coprime set with P_M > 2^248 (as needed for d=64, K=2^14)
    auto r_d64 = optimize_scheme(Format::INT8, 1ULL << 14, 64);
    ASSERT_TRUE(r_d64.found);
    CrtPlan crt(r_d64.config.moduli());
    ASSERT_TRUE(crt.valid());
    EXPECT_GT(crt.modulus_product(), crt_window_fp64(1ULL << 14, 64));

    // Reconstruct a 240-bit signed integer and check exact round to FP64
    BigUInt mag = BigUInt::from_pow2(238) + BigUInt::from_pow2(190) + BigUInt(42);
    BigInt val(true, mag);
    std::vector<uint32_t> rem(crt.num_channels());
    for (size_t i = 0; i < crt.num_channels(); ++i) {
        uint32_t m = crt.moduli()[i];
        uint64_t r = val.mag % m;
        rem[i] = static_cast<uint32_t>(r == 0 ? 0 : m - r);
    }
    EXPECT_EQ(crt.reconstruct_exact(rem.data()), val);
    EXPECT_EQ(crt.reconstruct_to_double(rem.data(), 128),
              std::ldexp(val.to_double_exact_round(), -128));
}

OZAKI_TEST_MAIN()
