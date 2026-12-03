#pragma once

#include "ozaki/alphabet.hpp"
#include "ozaki/bigint.hpp"
#include "ozaki/exactness.hpp"
#include "ozaki/form.hpp"
#include "ozaki/types.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace ozaki {

struct OptimizerOptions {
    AccumulatorType accumulator = AccumulatorType::FP32;
    EpilogueOrder epilogue_order = EpilogueOrder::ReduceThenCombine;
    uint32_t extra_bits_d = 0;          // 53 + d precision (Section VIII-C)

    bool enable_one_limb = true;
    bool enable_schoolbook_2 = true;
    bool enable_toom_2 = true;
    bool enable_schoolbook_3 = true;
    bool enable_toom_3 = true;
    bool enable_subset_3 = true;
    bool maximize_k_max = true;         // Tie-break minimum Q by maximum K_max (Section III-E)

    // Optional restriction to a single fixed base (e.g. b=13 for OzII-FP4 ablation)
    uint32_t fixed_base = 0;            // 0 = optimize base per channel
    // Optional restriction on maximum modulus considered (0 = automatic from alphabet)
    uint32_t max_modulus_cap = 0;
    // Optional custom candidate forms injected into the pool (e.g. searched forms from Sec. III-F)
    std::vector<Form> extra_candidates;
};

struct PoolEntry {
    uint32_t modulus = 0;
    uint32_t rank = 0;
    uint64_t kappa_acc = 0;
    Form form;
};

struct OptimizationResult {
    bool found = false;
    Configuration config;
    ExactnessReport exactness;
    uint32_t optimal_q = 0;
    size_t pool_size = 0;
    uint32_t tau_cutoff = 0;
};

// Build candidate pool A at inner dimension K (Section III-E)
std::vector<PoolEntry> build_candidate_pool(
    const Alphabet& alphabet,
    uint64_t K,
    const OptimizerOptions& options);

// Exact 5-step combinatorial solver for Eq. (14) over an arbitrary pool of (modulus, cost)
// Returns optimal chosen moduli minimizing sum(q_m) subject to pairwise coprime & prod(m) > target_P.
struct CombinatorialItem {
    uint32_t modulus = 0;
    uint32_t cost = 0;
    uint64_t secondary_cap = 0; // e.g., kappa_acc for tie-breaking
};

struct CombinatorialSolution {
    bool found = false;
    uint32_t min_cost = 0;
    BigUInt product;
    std::vector<uint32_t> chosen_moduli;
    uint32_t tau_used = 0;
};

CombinatorialSolution solve_combinatorial_program(
    const std::vector<CombinatorialItem>& pool,
    const BigUInt& target_product,
    uint32_t max_q_hint = 0);

// Full scheme selection: solves Eq. (13) over candidate forms at inner dimension K,
// optionally maximizing K_max among minimum-Q configurations.
OptimizationResult optimize_scheme(
    const Alphabet& alphabet,
    uint64_t K,
    const OptimizerOptions& options);

// Convenience overload using Format's default accumulator
OptimizationResult optimize_scheme(
    Format fmt,
    uint64_t K,
    uint32_t extra_bits_d = 0);

// Sweep the Pareto frontier of least Q vs K_max from K_start to K_end (Figure 6)
std::vector<OptimizationResult> compute_k_frontier(
    const Alphabet& alphabet,
    uint64_t k_start,
    uint64_t k_end,
    const OptimizerOptions& options);

// Built-in prior / reference configurations from the paper (Table I & Section IV)
Configuration make_preset_int8_optimal(uint64_t K = 16384);
Configuration make_preset_ozii_int8();
Configuration make_preset_ozii_fp8(uint64_t K = 16384);
Configuration make_preset_ozii_fp4();

} // namespace ozaki
