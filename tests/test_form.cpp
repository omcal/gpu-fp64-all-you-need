#include "test_framework.hpp"

#include "ozaki/alphabet.hpp"
#include "ozaki/form.hpp"

using namespace ozaki;

OZAKI_TEST(Form, OneLimbExactnessAndMinimality) {
    auto i8 = Alphabet::from_format(Format::INT8);
    auto f239 = build_one_limb_form(i8, 239);
    ASSERT_TRUE(f239.has_value());
    EXPECT_EQ(f239->rank(), 1u);
    EXPECT_EQ(f239->channel_radius(), 119);
    EXPECT_TRUE(f239->verify_exact(i8));

    auto f256 = build_one_limb_form(i8, 256);
    ASSERT_TRUE(f256.has_value());
    EXPECT_EQ(f256->rank(), 1u);
    EXPECT_EQ(f256->channel_radius(), 128);
    EXPECT_TRUE(f256->verify_exact(i8));

    auto e2m1 = Alphabet::from_format(Format::E2M1);
    auto f11 = build_one_limb_form(e2m1, 11);
    ASSERT_TRUE(f11.has_value());
    EXPECT_EQ(f11->rank(), 1u);
    EXPECT_EQ(f11->channel_radius(), 6); // 5 mod 11 is -6
    EXPECT_TRUE(f11->verify_exact(e2m1));

    // 13 IS admissible at 1 limb on E2M1 at radius 8 (Figure 2a: gamma = 8),
    // but NOT at radius 6, and 17 is NOT admissible at 1 limb at all!
    auto f13 = build_one_limb_form(e2m1, 13);
    ASSERT_TRUE(f13.has_value());
    EXPECT_EQ(f13->channel_radius(), 8);
    EXPECT_TRUE(f13->verify_exact(e2m1));
    EXPECT_FALSE(build_one_limb_form(e2m1, 13, 6).has_value());
    EXPECT_FALSE(build_one_limb_form(e2m1, 17).has_value());
}

OZAKI_TEST(Form, PaperExample1SchoolbookChannels) {
    // Paper Example 1 (p. 3) & Figure 4 (p. 4):
    // Over E2M1 at b=13:
    // - (115, 13, 2): rank 4 (115 does not divide 13^2), radius 8
    //   class 57 stored as (-6, -4) representing -58 == 57 (mod 115)
    // - (169, 13, 2): rank 3 (169 | 13^2 drops A1*B1), radius 8
    auto e2m1 = Alphabet::from_format(Format::E2M1);

    auto f115 = build_schoolbook_form(e2m1, 115, 13, 2, SchoolbookGrouping::PerGroup, {8, 8});
    ASSERT_TRUE(f115.has_value());
    EXPECT_EQ(f115->rank(), 4u);
    EXPECT_EQ(f115->channel_radius(), 8);
    EXPECT_EQ(f115->accumulators.size(), 3u); // T0 (1), T1 (2 GEMMs), T2 (1)
    EXPECT_TRUE(f115->verify_exact(e2m1));
    // Verify class 57 encodes to a value congruent to 57 mod 115 with radius <= 6
    int32_t c0 = f115->unique_alpha_planes[0][57];
    int32_t c1 = f115->unique_alpha_planes[1][57];
    int32_t max_c = std::max(std::abs(c0), std::abs(c1));
    EXPECT_EQ(((c0 + 13 * c1) % 115 + 115) % 115, 57);
    EXPECT_LE(max_c, 6);

    auto f169 = build_schoolbook_form(e2m1, 169, 13, 2, SchoolbookGrouping::PerGemm, {8, 8});
    ASSERT_TRUE(f169.has_value());
    EXPECT_EQ(f169->rank(), 3u); // Eq. (5): 4 - 1 = 3 because 169 | 13^2!
    EXPECT_EQ(f169->channel_radius(), 8);
    EXPECT_EQ(f169->accumulators.size(), 3u); // per-GEMM
    EXPECT_TRUE(f169->verify_exact(e2m1));

    // At radius 8 (13 values), m=170 > 13^2 = 169 cannot be admitted by 2 limbs
    EXPECT_FALSE(build_schoolbook_form(e2m1, 170, 13, 2, SchoolbookGrouping::PerGemm, {8, 8}).has_value());
}

OZAKI_TEST(Form, Toom2ExactnessAndWeights) {
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    // Test multiple Toom-2 channels used in optimal E2M1 K=2^14 config
    for (auto [m, b] : std::vector<std::pair<uint32_t, uint32_t>>{
             {43, 6}, {59, 7}, {83, 8}, {89, 28}}) {
        auto f = build_toom2_form(e2m1, m, b);
        ASSERT_TRUE(f.has_value());
        EXPECT_EQ(f->rank(), 3u);
        EXPECT_EQ(f->accumulators.size(), 3u); // each GEMM in its own accumulator
        EXPECT_TRUE(f->verify_exact(e2m1));
    }

    // E4M3 Toom-2 channel at larger modulus
    auto e4m3 = Alphabet::from_format(Format::E4M3);
    auto f_e4 = build_toom2_form(e4m3, 1009, 32, 32);
    ASSERT_TRUE(f_e4.has_value());
    EXPECT_EQ(f_e4->rank(), 3u);
    EXPECT_LE(f_e4->channel_radius(), 32);
    EXPECT_TRUE(f_e4->verify_exact(e4m3));
}

OZAKI_TEST(Form, Toom3AndSubset3Exactness) {
    auto e2m1 = Alphabet::from_format(Format::E2M1);

    // Toom-3: rank 5, points {0, 1, -1, 2, inf}, exact integer weights over Z
    // Even for composite moduli divisible by 2 and 3 (e.g. m = 60 = 2^2 * 3 * 5)!
    auto f_toom3 = build_toom3_form(e2m1, 60, 7);
    ASSERT_TRUE(f_toom3.has_value());
    EXPECT_EQ(f_toom3->rank(), 5u);
    EXPECT_EQ(f_toom3->accumulators.size(), 5u);
    EXPECT_TRUE(f_toom3->verify_exact(e2m1));

    auto f_toom3_prime = build_toom3_form(e2m1, 193, 8);
    ASSERT_TRUE(f_toom3_prime.has_value());
    EXPECT_EQ(f_toom3_prime->rank(), 5u);
    EXPECT_TRUE(f_toom3_prime->verify_exact(e2m1));

    // All 4 Subset-3 variants (rank 6, exact integer weights over Z)
    for (uint32_t v = 0; v < 4; ++v) {
        auto f_sub = build_subset3_form(e2m1, 199, 7, v);
        ASSERT_TRUE(f_sub.has_value());
        EXPECT_EQ(f_sub->rank(), 6u);
        EXPECT_EQ(f_sub->accumulators.size(), 6u);
        EXPECT_TRUE(f_sub->verify_exact(e2m1));
    }
}

OZAKI_TEST(Form, Schoolbook3ShortcutDivisibility) {
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    // m = 216 = 6^3, base b = 6, l = 3:
    // Weights are 1, 6, 36, 216, 1296.
    // m=216 divides b^3 (group size 2: A1B2, A2B1) and b^4 (group size 1: A2B2)!
    // Eq. (5): rank = 9 - (2 + 1) = 6!
    auto f216 = build_schoolbook_form(e2m1, 216, 6, 3, SchoolbookGrouping::PerGemm);
    ASSERT_TRUE(f216.has_value());
    EXPECT_EQ(f216->rank(), 6u);
    EXPECT_TRUE(f216->verify_exact(e2m1));
}

OZAKI_TEST(Form, CustomSearchedFormValidation) {
    // Verify custom table form API accepts valid forms and rejects invalid ones
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    // Valid rank-1 form mod 7
    std::vector<int32_t> tbl = {0, 1, 2, 3, -3, -2, -1};
    auto valid = build_custom_form(e2m1, 7, {tbl}, {tbl}, {1});
    ASSERT_TRUE(valid.has_value());
    EXPECT_EQ(valid->rank(), 1u);
    EXPECT_TRUE(valid->verify_exact(e2m1));

    // Invalid: value 5 not in E2M1
    std::vector<int32_t> bad_val = {0, 1, 2, 3, 4, 5, 6};
    EXPECT_FALSE(build_custom_form(e2m1, 7, {bad_val}, {tbl}, {1}).has_value());

    // Invalid: wrong modular product
    std::vector<int32_t> bad_prod = {0, 1, 2, 3, -3, -2, 0};
    EXPECT_FALSE(build_custom_form(e2m1, 7, {bad_prod}, {tbl}, {1}).has_value());
}

OZAKI_TEST_MAIN()
