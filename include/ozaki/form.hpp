#pragma once

#include "ozaki/alphabet.hpp"
#include "ozaki/bigint.hpp"
#include "ozaki/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ozaki {

// A partition of GEMM indices sharing one accumulator of a common weight (Section III-C)
struct AccumulatorGroup {
    std::vector<uint32_t> gemm_indices; // indices k in [0, rank)
    int64_t weight = 1;                 // eta_j (equals lambda_k for all k in gemm_indices)
};

// A form of rank r modulo m over an alphabet S (Section III-A, Eq. 3):
//   sum_{k=0}^{r-1} lambda_k * alpha_k(t) * beta_k(u) == t * u  (mod m)
// for all t, u in Z/m.
struct Form {
    uint32_t modulus = 0;
    FormKind kind = FormKind::CustomTable;
    uint32_t base = 0;              // b_m (0 for one-limb or custom table)
    uint32_t num_limbs = 1;         // l_m
    SchoolbookGrouping grouping = SchoolbookGrouping::PerGemm;

    // alpha[k][t] and beta[k][u] for k in [0, rank), t, u in [0, m)
    // Values are integer elements of the alphabet S.
    std::vector<std::vector<int32_t>> alpha;
    std::vector<std::vector<int32_t>> beta;
    std::vector<int64_t> lambda;    // weights lambda_k (size == rank)

    // Accumulator grouping (disjoint partition of 0..rank-1, equal weights per group)
    std::vector<AccumulatorGroup> accumulators;

    // Cached plane radii rho_k^A = max_t |alpha[k][t]|, rho_k^B = max_u |beta[k][u]|
    std::vector<int32_t> rho_a;
    std::vector<int32_t> rho_b;

    // Deduplicated distinct planes for Reduce phase (Section V-A step 2):
    // unique_alpha_planes[a_plane_id[k]] == alpha[k], same for beta.
    std::vector<std::vector<int32_t>> unique_alpha_planes;
    std::vector<std::vector<int32_t>> unique_beta_planes;
    std::vector<uint32_t> a_plane_id; // size == rank
    std::vector<uint32_t> b_plane_id; // size == rank

    uint32_t rank() const noexcept { return static_cast<uint32_t>(lambda.size()); }
    int32_t channel_radius() const noexcept;

    // Recompute rho_a, rho_b, and deduplicated unique planes from alpha/beta
    void finalize_metadata();

    // Exhaustively verify Eq. (3) for all t, u in [0, m) and verify all entries in S
    bool verify_exact(const Alphabet& alphabet) const;
};

// Builders for Section III-B constructive forms
// Returns std::nullopt if modulus m is not admissible under the given parameters.

// One-limb form (rank 1): smallest-magnitude class representatives in S_{max_radius}
std::optional<Form> build_one_limb_form(
    const Alphabet& alphabet,
    uint32_t m,
    int32_t max_radius = -1);

// Schoolbook form at base b and l limbs (l in {1, 2, 3}),
// with optional per-limb radii rho_bar (empty => unconstrained in alphabet),
// dropping groups with m | b^g (Eq. 5).
std::optional<Form> build_schoolbook_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    uint32_t num_limbs,
    SchoolbookGrouping grouping = SchoolbookGrouping::PerGemm,
    const std::vector<int32_t>& limb_radii = {});

// Toom-2 form (Karatsuba at {0, 1, inf}, rank 3, weights (1-b, b, b^2-b))
std::optional<Form> build_toom2_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    int32_t max_radius = -1);

// Toom-3 form (points {0, 1, -1, 2, inf}, rank 5, exact integer weights over Z)
std::optional<Form> build_toom3_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    int32_t max_radius = -1);

// 3-limb Subset form (rank 6): 3 unit vectors + 3 of the 4 multi-1 vectors.
// variant in [0, 3]:
//   0: {(1,1,0), (1,0,1), (0,1,1)}   (omits (1,1,1), sums of at most 2 limbs)
//   1: {(1,1,0), (1,0,1), (1,1,1)}   (omits (0,1,1))
//   2: {(1,1,0), (0,1,1), (1,1,1)}   (omits (1,0,1))
//   3: {(1,0,1), (0,1,1), (1,1,1)}   (omits (1,1,0))
std::optional<Form> build_subset3_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    uint32_t variant = 0,
    int32_t max_radius = -1);

// General custom / searched table form (Section III-A & V)
std::optional<Form> build_custom_form(
    const Alphabet& alphabet,
    uint32_t m,
    std::vector<std::vector<int32_t>> alpha,
    std::vector<std::vector<int32_t>> beta,
    std::vector<int64_t> lambda,
    std::vector<AccumulatorGroup> accumulators = {});

// A complete Ozaki-II configuration (scheme)
struct Configuration {
    Alphabet alphabet;
    AccumulatorType accumulator = AccumulatorType::INT32;
    EpilogueOrder epilogue_order = EpilogueOrder::ReduceThenCombine;
    uint32_t extra_bits_d = 0; // 53 + d bits precision (Section VIII-C)

    std::vector<Form> channels; // pairwise-coprime moduli

    uint32_t total_gemms() const noexcept; // Q = sum rank(f_m)
    size_t num_channels() const noexcept { return channels.size(); }
    BigUInt modulus_product() const;       // P_M = prod m
    std::vector<uint32_t> moduli() const;
    bool are_moduli_pairwise_coprime() const noexcept;
};

} // namespace ozaki
