#include "test_framework.hpp"

#include "ozaki/alphabet.hpp"
#include "ozaki/certifier.hpp"
#include "ozaki/optimizer.hpp"

using namespace ozaki;

OZAKI_TEST(Certifier, PaperExample3_INT8CountingBound) {
    // Paper Example 3 (p. 6):
    // "INT8 has 256 values, so at K = 2^14 every configuration that satisfies (7) has Q >= 16"
    // Table I footnote ¶: "the counting bound of Example 3 gives 16 at 2^16 as at 2^14."
    auto i8 = Alphabet::from_format(Format::INT8);
    EXPECT_EQ(counting_lower_bound(i8, 1ULL << 14), 16u);
    EXPECT_EQ(counting_lower_bound(i8, 1ULL << 16), 16u);

    auto opt14 = optimize_scheme(Format::INT8, 1ULL << 14);
    ASSERT_TRUE(opt14.found);
    auto cert = certify_configuration(opt14.config, 1ULL << 14, 256);
    EXPECT_TRUE(cert.certified_optimal);
    EXPECT_EQ(cert.lower_bound_q, 16u);
    EXPECT_EQ(cert.config_q, 16u);
    EXPECT_EQ(cert.counting_bound_q, 16u);
}

OZAKI_TEST(Certifier, PaperExample4_DecoderBounds) {
    // Paper Example 4 (p. 6):
    // "Over E2M1, |S * S| = 37. More than 2^99 products ab are distinct, and more than
    //  2^58 of their roundings, so a decoder that returns A'B' needs Q >= 20 and one
    //  that returns fl(A'B') needs Q >= 12."
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    EXPECT_EQ(e2m1.distinct_product_count(), 37u);
    EXPECT_EQ(decoder_product_lower_bound(e2m1, 99.0), 20u);
    EXPECT_EQ(decoder_product_lower_bound(e2m1, 58.0), 12u);
}

OZAKI_TEST(Certifier, PrimeSpanBoundAndCompositeMonotonicity) {
    // Paper Section III-F (p. 6):
    // "Over E2M1, N_S(p) >= 3 at every prime above 225, so every form modulo such
    //  a prime has rank at least five."
    auto e2m1 = Alphabet::from_format(Format::E2M1);

    // Primes covered by 1 limb (<= 11) have N_S(p) = 1 => rank >= 1
    EXPECT_EQ(prime_span_number_lower_bound(e2m1, 7), 1u);
    EXPECT_EQ(prime_span_number_lower_bound(e2m1, 11), 1u);
    EXPECT_EQ(rank_lower_bound_mod(e2m1, 11), 1u);

    // Primes > 15 up to 225 (e.g. 17, 43, 89) have N_S(p) >= 2 => rank >= 3
    EXPECT_GE(prime_span_number_lower_bound(e2m1, 17), 2u);
    EXPECT_GE(rank_lower_bound_mod(e2m1, 17), 3u);
    EXPECT_GE(rank_lower_bound_mod(e2m1, 89), 3u);

    // Primes > 225 (15^2 = 225): N_S(p) >= 3 => rank >= 5!
    EXPECT_GE(prime_span_number_lower_bound(e2m1, 227), 3u);
    EXPECT_GE(rank_lower_bound_mod(e2m1, 227), 5u);
    EXPECT_GE(rank_lower_bound_mod(e2m1, 467), 5u);

    // Composite monotonicity: m = 2 * 227 = 454 has prime factor 227 => rank >= 5
    EXPECT_GE(rank_lower_bound_mod(e2m1, 454), 5u);
    // Composite m = 17^2 = 289 has prime factor 17 (N_S(17)>=2 => rank >= 3) and 289 > 15^2 = 225
    EXPECT_GE(rank_lower_bound_mod(e2m1, 289), 3u);
    // Composite m = 256 > 15^2 = 225 => injective-tuple counting bound gives rank >= 3
    EXPECT_GE(rank_lower_bound_mod(e2m1, 256), 3u);
}

OZAKI_TEST(Certifier, E2M1LowerBoundValidAndSound) {
    // Verify that the certifier produces a sound lower bound <= 59 over D = [2, 256]
    // for E2M1 at K = 2^14 and matches the counting/analytical bounds!
    auto opt14 = optimize_scheme(Format::E2M1, 1ULL << 14);
    ASSERT_TRUE(opt14.found);
    EXPECT_EQ(opt14.optimal_q, 59u);

    auto cert = certify_configuration(opt14.config, 1ULL << 14, 256);
    // Lower bound L(m) must never exceed the valid configuration's cost Q = 59
    EXPECT_LE(cert.lower_bound_q, opt14.optimal_q);
    // Must strictly beat the naive counting bound ceil(121 / log2(15)) = 31!
    EXPECT_EQ(cert.counting_bound_q, 31u);
    EXPECT_GE(cert.lower_bound_q, 50u);
}

OZAKI_TEST_MAIN()
