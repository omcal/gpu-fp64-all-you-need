#include "test_framework.hpp"

#include "ozaki/exactness.hpp"
#include "ozaki/optimizer.hpp"

using namespace ozaki;

OZAKI_TEST(Exactness, RMaxBoundFormula) {
    // Paper Example 2 (p. 5): FP32 at K = 2^14 => r_max(1) = sqrt(2^24 / 2^14) = 32
    EXPECT_EQ(r_max_bound(accumulator_bound(AccumulatorType::FP32), 1, 16384), 32);
    // Paper Section IV-C (p. 7): INT32 at K = 2^14 => r_max(1) = floor(sqrt((2^31-1)/2^14)) = 362
    EXPECT_EQ(r_max_bound(accumulator_bound(AccumulatorType::INT32), 1, 16384), 362);
}

OZAKI_TEST(Exactness, Int8OptimalVsOzIIInt8KMax) {
    // Paper Section IV-C (p. 7):
    // "Of the sets of sixteen, ours keeps its moduli up to 239, whose radius of 119
    //  gives the largest K_max, 151 647; OzII-INT8's reach 256 and stop at 131 071."
    Configuration ours = make_preset_int8_optimal(16384);
    auto rep_ours = check_configuration_exactness(ours, 16384, true);
    EXPECT_TRUE(rep_ours.valid);
    EXPECT_EQ(ours.total_gemms(), 16u);
    EXPECT_EQ(rep_ours.k_max, 151647ULL);

    Configuration ozii = make_preset_ozii_int8();
    auto rep_ozii = check_configuration_exactness(ozii, 16384, true);
    EXPECT_TRUE(rep_ozii.valid);
    EXPECT_EQ(ozii.total_gemms(), 16u);
    EXPECT_EQ(rep_ozii.k_max, 131071ULL);

    // At K = 151648 (> K_max), without slabbing it must fail, WITH slabbing it passes if <= kappa_rec
    auto rep_over = check_configuration_exactness(ours, 151648, false, false);
    EXPECT_FALSE(rep_over.valid);
    EXPECT_EQ(rep_over.status, Status::AccumulatorOverflow);

    auto rep_slab = check_configuration_exactness(ours, 151648, false, true, 65536);
    if (rep_ours.kappa_rec >= 151648) {
        EXPECT_TRUE(rep_slab.valid);
    }
}

OZAKI_TEST(Exactness, OzIIFp8ReduceThenCombineVsCombineThenReduce) {
    // Paper Table I caption (p. 6):
    // "C |> R caps OzII-FP8 at K = 243"
    // And Table I footnote ||:
    // "Exact at K=2^16 with each square modulus keeping its three products in separate accumulators;
    //  with its two cross products in one accumulator, K_max = 32 768."
    Configuration fp8 = make_preset_ozii_fp8(16384);
    EXPECT_EQ(fp8.total_gemms(), 42u);

    auto rep_rc = check_configuration_exactness(fp8, 16384, false);
    EXPECT_TRUE(rep_rc.valid);
    EXPECT_GE(rep_rc.k_max, 65536ULL);

    Configuration fp8_cr = fp8;
    fp8_cr.epilogue_order = EpilogueOrder::CombineThenReduce;
    auto rep_cr = check_configuration_exactness(fp8_cr, 16384, false);
    EXPECT_FALSE(rep_cr.valid);
    // kappa_com under C|>R is very small (<= ~250 due to large unreduced weights b^2 - b)
    EXPECT_LE(rep_cr.k_max, 300ULL);
    EXPECT_GT(rep_cr.k_max, 0ULL);
}

OZAKI_TEST(Exactness, RejectsNonCoprimeAndInsufficientWindow) {
    Configuration bad = make_preset_int8_optimal(16384);
    // Drop 2 channels -> P_M too small for K=16384
    bad.channels.pop_back();
    bad.channels.pop_back();
    auto rep_small = check_configuration_exactness(bad, 16384, false);
    EXPECT_FALSE(rep_small.valid);
    EXPECT_EQ(rep_small.status, Status::PrecisionExceeded);

    // Duplicate a modulus -> not pairwise coprime
    Configuration dup = make_preset_int8_optimal(16384);
    dup.channels.push_back(dup.channels.front());
    auto rep_dup = check_configuration_exactness(dup, 16384, false);
    EXPECT_FALSE(rep_dup.valid);
    EXPECT_EQ(rep_dup.status, Status::InvalidConfiguration);
}

OZAKI_TEST_MAIN()
