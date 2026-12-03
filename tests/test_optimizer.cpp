#include "test_framework.hpp"

#include "ozaki/exactness.hpp"
#include "ozaki/optimizer.hpp"

#include <algorithm>

using namespace ozaki;

OZAKI_TEST(Optimizer, PaperTable1_INT8) {
    // Paper Table I (p. 6): INT8 Q = 16, 16, 16, 18 at K = 2^12, 2^14, 2^16, 2^18
    // And Section IV-C (p. 7): at K = 2^14, maximizes K_max = 151 647 (moduli <= 239)
    auto r12 = optimize_scheme(Format::INT8, 1ULL << 12);
    auto r14 = optimize_scheme(Format::INT8, 1ULL << 14);
    auto r16 = optimize_scheme(Format::INT8, 1ULL << 16);
    auto r18 = optimize_scheme(Format::INT8, 1ULL << 18);

    ASSERT_TRUE(r12.found && r14.found && r16.found && r18.found);
    EXPECT_EQ(r12.optimal_q, 16u);
    EXPECT_EQ(r14.optimal_q, 16u);
    EXPECT_EQ(r16.optimal_q, 16u);
    EXPECT_EQ(r18.optimal_q, 18u);

    EXPECT_TRUE(r14.exactness.valid);
    EXPECT_EQ(r14.exactness.k_max, 151647ULL);
    for (uint32_t m : r14.config.moduli()) {
        EXPECT_LE(m, 239u);
    }
}

OZAKI_TEST(Optimizer, PaperTable1_E2M1_AndAblationLadder) {
    // Paper Table I (p. 6): E2M1 Q = 58, 59, 61, 62 at K = 2^12, 2^14, 2^16, 2^18
    auto r12 = optimize_scheme(Format::E2M1, 1ULL << 12);
    auto r14 = optimize_scheme(Format::E2M1, 1ULL << 14);
    auto r16 = optimize_scheme(Format::E2M1, 1ULL << 16);
    auto r18 = optimize_scheme(Format::E2M1, 1ULL << 18);

    ASSERT_TRUE(r12.found && r14.found && r16.found && r18.found);
    EXPECT_EQ(r12.optimal_q, 58u);
    EXPECT_EQ(r14.optimal_q, 59u);
    EXPECT_EQ(r16.optimal_q, 61u);
    EXPECT_EQ(r18.optimal_q, 62u);

    // Verify every single channel form in the K=2^14 optimal E2M1 config satisfies Eq. (3)
    auto full_check = check_configuration_exactness(r14.config, 1ULL << 14, true);
    EXPECT_TRUE(full_check.valid);
    EXPECT_TRUE(full_check.all_forms_exact);

    // Paper Section IV-B (p. 7) ablation ladder at K = 2^14:
    // - Base 13, 2-limb schoolbook only: 75 GEMMs (OzII-FP4)
    // - Base 11, 2-limb schoolbook only: 71 GEMMs
    // - Base 11, mixed 1- and 2-limb schoolbook: 68 GEMMs
    // - Per-channel base, mixed 1- and 2-limb schoolbook (Figure 5!): 66 GEMMs
    // - Adding Toom forms: 59 GEMMs
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    OptimizerOptions opt;
    opt.accumulator = AccumulatorType::FP32;
    opt.enable_toom_2 = false;
    opt.enable_toom_3 = false;
    opt.enable_schoolbook_3 = false;
    opt.enable_subset_3 = false;
    opt.maximize_k_max = false;

    // Fixed base 13, 2-limb only => 75
    opt.enable_one_limb = false;
    opt.fixed_base = 13;
    auto ab_b13 = optimize_scheme(e2m1, 16384, opt);
    ASSERT_TRUE(ab_b13.found);
    EXPECT_EQ(ab_b13.optimal_q, 75u);

    // Fixed base 11, 2-limb only => 71
    opt.fixed_base = 11;
    auto ab_b11 = optimize_scheme(e2m1, 16384, opt);
    ASSERT_TRUE(ab_b11.found);
    EXPECT_EQ(ab_b11.optimal_q, 71u);

    // Fixed base 11, mixed 1- and 2-limb => 68
    opt.enable_one_limb = true;
    auto ab_b11_mix = optimize_scheme(e2m1, 16384, opt);
    ASSERT_TRUE(ab_b11_mix.found);
    EXPECT_EQ(ab_b11_mix.optimal_q, 68u);

    // Per-channel base, mixed 1- and 2-limb schoolbook (Figure 5) => 66
    opt.fixed_base = 0;
    auto ab_per_base = optimize_scheme(e2m1, 16384, opt);
    ASSERT_TRUE(ab_per_base.found);
    EXPECT_EQ(ab_per_base.optimal_q, 66u);
}

OZAKI_TEST(Optimizer, PaperTable1_INT4) {
    // Paper Table I (p. 6): INT4 Q = 49, 50, 51, 52 at K = 2^12, 2^14, 2^16, 2^18
    auto r12 = optimize_scheme(Format::INT4, 1ULL << 12);
    auto r14 = optimize_scheme(Format::INT4, 1ULL << 14);
    auto r16 = optimize_scheme(Format::INT4, 1ULL << 16);
    auto r18 = optimize_scheme(Format::INT4, 1ULL << 18);

    ASSERT_TRUE(r12.found && r14.found && r16.found && r18.found);
    EXPECT_EQ(r12.optimal_q, 49u);
    EXPECT_EQ(r14.optimal_q, 50u);
    EXPECT_EQ(r16.optimal_q, 51u);
    EXPECT_EQ(r18.optimal_q, 52u);
}

OZAKI_TEST(Optimizer, PaperTable1_E4M3AndE2M3) {
    // Paper Table I (p. 6) & Section IV-A (p. 7):
    // E4M3 / E2M3 Q = 29, 30, 35, 49 at K = 2^12, 2^14, 2^16, 2^18
    // At K = 2^14: 30 GEMMs = 15 one-limb channels + 5 two-limb channels at rank 3
    auto r12 = optimize_scheme(Format::E4M3, 1ULL << 12);
    auto r14 = optimize_scheme(Format::E4M3, 1ULL << 14);
    auto r16 = optimize_scheme(Format::E4M3, 1ULL << 16);
    auto r18 = optimize_scheme(Format::E4M3, 1ULL << 18);

    ASSERT_TRUE(r12.found && r14.found && r16.found && r18.found);
    EXPECT_EQ(r12.optimal_q, 29u);
    EXPECT_EQ(r14.optimal_q, 30u);
    EXPECT_EQ(r16.optimal_q, 35u);
    EXPECT_EQ(r18.optimal_q, 49u);

    // Check K=2^14 structure: 15 one-limb + 5 rank-3 = 30
    uint32_t rank1_cnt = 0, rank3_cnt = 0;
    for (const auto& ch : r14.config.channels) {
        if (ch.rank() == 1) ++rank1_cnt;
        else if (ch.rank() == 3) ++rank3_cnt;
    }
    EXPECT_EQ(rank1_cnt, 15u);
    EXPECT_EQ(rank3_cnt, 5u);

    // Paper Example 2: E2M3 gives exact same Q=30 at K=2^14
    auto r14_fp6 = optimize_scheme(Format::E2M3, 1ULL << 14);
    ASSERT_TRUE(r14_fp6.found);
    EXPECT_EQ(r14_fp6.optimal_q, 30u);
}

OZAKI_TEST(Optimizer, PaperExample5_ExtendedPrecision53PlusD) {
    // Paper Example 5 (p. 11):
    // - d=16 (widens CRT window by 32 bits): raises E2M1 K=2^14 from 59 to 78 (exact match!)
    // - d=64 (widens CRT window by 128 bits, P_M > 2^249): paper reaches 134 using its offline
    //   searched rank-5/6 forms; constructive limb forms (1-limb + SB2/3 + Toom2/3 + Subset3)
    //   alone reach 137 GEMMs (within 3 of 134, and extra_candidates supports searched forms).
    auto r_d16 = optimize_scheme(Format::E2M1, 1ULL << 14, 16);
    ASSERT_TRUE(r_d16.found);
    EXPECT_EQ(r_d16.optimal_q, 78u);
    EXPECT_TRUE(r_d16.exactness.valid);

    auto r_d64 = optimize_scheme(Format::E2M1, 1ULL << 14, 64);
    ASSERT_TRUE(r_d64.found);
    EXPECT_GE(r_d64.optimal_q, 134u);
    EXPECT_LE(r_d64.optimal_q, 137u);
    EXPECT_TRUE(r_d64.exactness.valid);
    EXPECT_GT(r_d64.config.modulus_product(), crt_window_fp64(1ULL << 14, 64));
}

OZAKI_TEST(Optimizer, ExtraSearchedCandidateInjection) {
    // Paper Section III-E & V: optimizer & engine accept arbitrary table forms
    // (such as searched forms) alongside constructive limb forms.
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    // Inject a custom rank-1 form mod 7 into a pool with one-limb disabled -> optimizer must pick it
    auto f7 = build_one_limb_form(e2m1, 7);
    ASSERT_TRUE(f7.has_value());
    OptimizerOptions opt;
    opt.accumulator = AccumulatorType::FP32;
    opt.enable_one_limb = false;
    opt.enable_schoolbook_3 = false;
    opt.enable_toom_3 = false;
    opt.enable_subset_3 = false;
    opt.maximize_k_max = false;
    auto r_without = optimize_scheme(e2m1, 1ULL << 14, opt);
    ASSERT_TRUE(r_without.found);

    opt.extra_candidates.push_back(*f7);
    auto r_with = optimize_scheme(e2m1, 1ULL << 14, opt);
    ASSERT_TRUE(r_with.found);
    EXPECT_LE(r_with.optimal_q, r_without.optimal_q);
    auto mods = r_with.config.moduli();
    EXPECT_TRUE(std::find(mods.begin(), mods.end(), 7u) != mods.end());
}

OZAKI_TEST(Optimizer, ConflictBranchingStep5) {
    // Direct test of Section III-E Step 5 (Figure 5 panel 5):
    // Two members in L sharing a prime > tau (e.g. 34 = 2*17 and 51 = 3*17 with tau = 15)
    // must NEVER both be chosen!
    std::vector<CombinatorialItem> items = {
        {2, 1, 1000},
        {3, 1, 1000},
        {34, 1, 1000}, // 2 * 17
        {51, 1, 1000}, // 3 * 17
        {17, 1, 1000}, // prime > tau
        {19, 2, 1000},
        {23, 2, 1000}
    };
    // Target > 34 * 51 = 1734? No, 34 and 51 are NOT coprime!
    // Max coprime product of cost 3: 51 * 19 = 969 (cost 3) or 51 * 23 = 1173 (cost 3).
    // If Step 5 weren't implemented, solver would illegally pick 34 and 51 (cost 2, prod 1734)!
    auto sol = solve_combinatorial_program(items, BigUInt(1000));
    ASSERT_TRUE(sol.found);
    // Verify pairwise coprimality of chosen moduli!
    for (size_t i = 0; i < sol.chosen_moduli.size(); ++i) {
        for (size_t j = i + 1; j < sol.chosen_moduli.size(); ++j) {
            EXPECT_EQ(gcd_u64(sol.chosen_moduli[i], sol.chosen_moduli[j]), 1ULL);
        }
    }
    EXPECT_GT(sol.product, BigUInt(1000));
    EXPECT_EQ(sol.min_cost, 3u); // {51, 23} -> 1173 > 1000
}

OZAKI_TEST_MAIN()
