#include "test_framework.hpp"

#include "ozaki/bigint.hpp"

#include <cmath>
#include <cstdint>

using namespace ozaki;

OZAKI_TEST(BigUInt, BasicArithmeticAndPow2) {
    BigUInt a = BigUInt::from_pow2(107);
    EXPECT_EQ(a.bit_length(), 108u);
    EXPECT_TRUE(a.test_bit(107));
    EXPECT_FALSE(a.test_bit(106));

    BigUInt b = a * 16384ULL; // K = 2^14
    EXPECT_EQ(b, BigUInt::from_pow2(121));
    EXPECT_EQ(b, crt_window_fp64(16384ULL, 0));

    // Extended precision 53 + d (d=16 => 2d = 32 extra bits => K * 2^139 = 2^153)
    EXPECT_EQ(crt_window_fp64(16384ULL, 16), BigUInt::from_pow2(153));
    // d=64 => 2d = 128 extra bits => K * 2^235 = 2^249
    EXPECT_EQ(crt_window_fp64(16384ULL, 64), BigUInt::from_pow2(249));
}

OZAKI_TEST(BigUInt, MultiplyDivMod256Bit) {
    // Product of 16 primes around 200 -> ~122 bits
    BigUInt prod(1);
    const uint64_t primes[] = {179, 181, 191, 193, 197, 199, 211, 223,
                               227, 229, 233, 239, 241, 251, 257, 263};
    for (uint64_t p : primes) {
        prod *= p;
    }
    for (uint64_t p : primes) {
        BigUInt q;
        uint64_t r = 0;
        BigUInt::divmod_u64(prod, p, q, r);
        EXPECT_EQ(r, 0ULL);
        EXPECT_EQ(q * p, prod);
    }

    // General BigUInt division
    BigUInt big = BigUInt::from_pow2(250) + BigUInt(123456789ULL);
    BigUInt den = BigUInt::from_pow2(107) - BigUInt(1);
    BigUInt q, rem;
    BigUInt::divmod(big, den, q, rem);
    EXPECT_LT(rem, den);
    EXPECT_EQ(q * den + rem, big);
}

OZAKI_TEST(BigUInt, ExactSingleRoundToDoubleTieToEven) {
    // Exact 53-bit integers
    uint64_t v53 = (1ULL << 53) - 1;
    EXPECT_EQ(BigUInt(v53).to_double_exact_round(false), static_cast<double>(v53));
    EXPECT_EQ(BigUInt(v53).to_double_exact_round(true), -static_cast<double>(v53));

    // Exact halfway cases at bit 53 (ULP = 2):
    // 2^53 + 1 -> halfway between 2^53 (even) and 2^53 + 2 (odd) -> rounds DOWN to 2^53
    BigUInt tie_even = BigUInt::from_pow2(53) + BigUInt(1);
    EXPECT_EQ(tie_even.to_double_exact_round(false), std::ldexp(1.0, 53));

    // 2^53 + 3 -> halfway between 2^53 + 2 (odd LSB=1) and 2^53 + 4 (even) -> rounds UP to 2^53 + 4
    BigUInt tie_odd = BigUInt::from_pow2(53) + BigUInt(3);
    EXPECT_EQ(tie_odd.to_double_exact_round(false), std::ldexp(1.0, 53) + 4.0);

    // 2^120 + 2^67 (exact half-ULP when LSB=0) -> rounds to 2^120
    BigUInt half_120 = BigUInt::from_pow2(120) + BigUInt::from_pow2(67);
    EXPECT_EQ(half_120.to_double_exact_round(false), std::ldexp(1.0, 120));

    // 2^120 + 2^67 + 1 (strictly above half-ULP via sticky bit!) -> rounds UP to 2^120 + 2^68
    BigUInt above_half_120 = BigUInt::from_pow2(120) + BigUInt::from_pow2(67) + BigUInt(1);
    EXPECT_EQ(above_half_120.to_double_exact_round(false),
              std::ldexp(1.0, 120) + std::ldexp(1.0, 68));

    // Carry out of top 53 bits: (2^53 - 1) * 2^10 + 2^9 (rounds up to 2^63)
    BigUInt carry_case = (BigUInt::from_pow2(53) - BigUInt(1)) * BigUInt::from_pow2(10)
                       + BigUInt::from_pow2(9);
    EXPECT_EQ(carry_case.to_double_exact_round(false), std::ldexp(1.0, 63));
    EXPECT_EQ(carry_case.to_double_exact_round(true), -std::ldexp(1.0, 63));
}

OZAKI_TEST(BigUInt, ModInverseAndGcd) {
    EXPECT_EQ(gcd_u64(169, 115), 1ULL);
    EXPECT_EQ(gcd_u64(34, 51), 17ULL);
    for (uint64_t m : {7ULL, 11ULL, 115ULL, 169ULL, 239ULL, 256ULL}) {
        for (uint64_t a = 1; a < m; ++a) {
            if (gcd_u64(a, m) == 1) {
                uint64_t inv = mod_inverse(a, m);
                EXPECT_GT(inv, 0ULL);
                EXPECT_LT(inv, m);
                EXPECT_EQ((a * inv) % m, 1ULL);
            } else {
                EXPECT_EQ(mod_inverse(a, m), 0ULL);
            }
        }
    }
}

OZAKI_TEST_MAIN()
