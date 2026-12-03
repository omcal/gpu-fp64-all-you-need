#include "test_framework.hpp"

#include "ozaki/alphabet.hpp"

#include <vector>

using namespace ozaki;

OZAKI_TEST(Alphabet, E2M1ExactValuesAndProperties) {
    // Paper Section III-A (p. 2):
    // At e_S = 1, E2M1 has 15 values: {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}
    auto s = Alphabet::from_format(Format::E2M1);
    EXPECT_EQ(s.scale_exponent(), 1);
    EXPECT_EQ(s.size(), 15u);
    EXPECT_TRUE(s.is_symmetric());
    EXPECT_EQ(s.min_value(), -12);
    EXPECT_EQ(s.max_value(), 12);

    const std::vector<int32_t> expected = {
        -12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12
    };
    EXPECT_TRUE(s.values() == expected);

    // Paper Example 1 (p. 3): "With thirteen values within radius 8"
    EXPECT_EQ(s.within_radius(8).size(), 13u);
    EXPECT_FALSE(s.contains(5));
    EXPECT_TRUE(s.contains(-8));

    // Paper Example 4 (p. 6): "Over E2M1, |S * S| = 37"
    EXPECT_EQ(s.distinct_product_count(), 37u);

    // Completeness mod m for E2M1:
    // Paper Figure 2(a): E2M1 covers all classes mod 13 at radius gamma=8 (-8 == 5 mod 13),
    // does NOT cover mod 13 at radius 6, and cannot cover mod 14 or 17!
    EXPECT_TRUE(s.is_complete_mod(7));
    EXPECT_TRUE(s.is_complete_mod(8));
    EXPECT_TRUE(s.is_complete_mod(9));
    EXPECT_TRUE(s.is_complete_mod(11));
    EXPECT_TRUE(s.is_complete_mod(13));
    EXPECT_FALSE(s.is_complete_mod(13, 6));
    EXPECT_FALSE(s.is_complete_mod(14));
    EXPECT_FALSE(s.is_complete_mod(17));
}

OZAKI_TEST(Alphabet, E4M3AndE2M3AgreementAndCounts) {
    // Paper Example 2 (p. 5) & Section IV-A (p. 7):
    // "E4M3 agrees with E2M3 up to 60"
    // "Within radius 32 they hold 33 values against E4M3's and E2M3's 49"
    auto e4m3 = Alphabet::from_format(Format::E4M3);
    auto e2m3 = Alphabet::from_format(Format::E2M3);

    EXPECT_EQ(e2m3.scale_exponent(), 3);
    EXPECT_EQ(e4m3.scale_exponent(), 9);
    EXPECT_EQ(e2m3.max_value(), 60);
    EXPECT_TRUE(e4m3.agrees_within(e2m3, 60));
    EXPECT_EQ(e4m3.within_radius(32).size(), 49u);
    EXPECT_EQ(e2m3.within_radius(32).size(), 49u);

    // Section VII-B (p. 9): "admissibility requires only a member of the alphabet
    // in each class and admits m <= 49" (at radius 32 on E4M3/E2M3)
    EXPECT_TRUE(e4m3.is_complete_mod(49, 32));
}

OZAKI_TEST(Alphabet, E5M2AndE3M2AgreementAndCounts) {
    // Paper Example 2 (p. 5) & Section IV-A (p. 7):
    // "E5M2 with E3M2 up to 448"
    // "Within radius 32 they hold 33 values"
    auto e5m2 = Alphabet::from_format(Format::E5M2);
    auto e3m2 = Alphabet::from_format(Format::E3M2);

    EXPECT_EQ(e3m2.scale_exponent(), 4);
    EXPECT_EQ(e5m2.scale_exponent(), 16);
    EXPECT_EQ(e3m2.max_value(), 448);
    EXPECT_TRUE(e5m2.agrees_within(e3m2, 448));
    EXPECT_EQ(e5m2.within_radius(32).size(), 33u);
    EXPECT_EQ(e3m2.within_radius(32).size(), 33u);
}

OZAKI_TEST(Alphabet, IntegerFormatsINT4AndINT8) {
    // Paper Section IV-C (p. 7):
    // INT4 is {-8, ..., 7}, INT8 is {-128, ..., 127}
    auto i4 = Alphabet::from_format(Format::INT4);
    EXPECT_EQ(i4.scale_exponent(), 0);
    EXPECT_EQ(i4.size(), 16u);
    EXPECT_EQ(i4.min_value(), -8);
    EXPECT_EQ(i4.max_value(), 7);
    EXPECT_FALSE(i4.is_symmetric());
    EXPECT_TRUE(i4.is_complete_mod(16));
    EXPECT_FALSE(i4.is_complete_mod(17));

    auto i8 = Alphabet::from_format(Format::INT8);
    EXPECT_EQ(i8.scale_exponent(), 0);
    EXPECT_EQ(i8.size(), 256u);
    EXPECT_EQ(i8.min_value(), -128);
    EXPECT_EQ(i8.max_value(), 127);
    EXPECT_TRUE(i8.is_complete_mod(256));
    EXPECT_TRUE(i8.is_complete_mod(239, 119));
    EXPECT_FALSE(i8.is_complete_mod(257));
}

OZAKI_TEST_MAIN()
