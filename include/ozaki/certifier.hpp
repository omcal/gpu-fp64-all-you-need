#pragma once

#include "ozaki/alphabet.hpp"
#include "ozaki/bigint.hpp"
#include "ozaki/form.hpp"
#include "ozaki/optimizer.hpp"

#include <cstdint>
#include <vector>

namespace ozaki {

struct CertificateResult {
    bool certified_optimal = false;
    uint32_t lower_bound_q = 0;       // Minimum possible Q over domain D under lower bounds L(m)
    uint32_t config_q = 0;            // Q of the provided configuration
    uint32_t counting_bound_q = 0;    // Search-free bound ceil(log2(2*K*B_A*B_B + 1) / log2(|S|))
    uint32_t max_modulus_covered = 0;
    std::vector<uint32_t> lb_witness_moduli;
};

// Search-free counting lower bound (Section III-F, Example 3):
// Q >= ceil(log2(2 * K * B_A * B_B + 1) / log2(|S|))
uint32_t counting_lower_bound(
    const Alphabet& alphabet,
    uint64_t K,
    uint32_t extra_bits_d = 0);

uint32_t counting_lower_bound_general(
    const Alphabet& alphabet,
    uint64_t K,
    const BigUInt& B_A,
    const BigUInt& B_B);

// Information-theoretic decoder lower bound (Section III-F, Example 4):
// |S * S|^Q >= distinct_count
uint32_t decoder_product_lower_bound(
    const Alphabet& alphabet,
    double log2_distinct_targets);

// Prime linear-span number N_S(p): least n such that some nonzero c_1..c_n in (Z/p)^*
// cover all residue classes mod p as sum c_j s_j (s_j in S).
// Section III-F theorem: every form mod p has rank >= 2 * N_S(p) - 1.
uint32_t prime_span_number_lower_bound(const Alphabet& alphabet, uint32_t prime_p);

// Per-modulus rank lower bound L(m) <= rank_S(m) combining:
//  - completeness mod m (L(m) >= 1, or >= 2 if incomplete)
//  - prime span bound 2 * N_S(p) - 1 for every prime p | m
//  - composite divisor monotonicity L(m) >= max_{d | m} L(d)
uint32_t rank_lower_bound_mod(const Alphabet& alphabet, uint32_t m);

// Build lower-bound table L(m) for all m in [2, max_m] and certify a configuration
// over the domain D = {2, ..., max_m} (plus optional prime range up to max_prime).
CertificateResult certify_configuration(
    const Configuration& config,
    uint64_t K,
    uint32_t max_composite_m,
    uint32_t max_prime_m = 0);

} // namespace ozaki
