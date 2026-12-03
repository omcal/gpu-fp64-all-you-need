#pragma once

#include "ozaki/bigint.hpp"
#include "ozaki/form.hpp"
#include "ozaki/types.hpp"

#include <cstdint>
#include <string>

namespace ozaki {

struct ChannelExactness {
    uint32_t modulus = 0;
    uint64_t kappa_acc = 0;        // floor(Lambda / max_G sum_{k in G} rho_k^A rho_k^B)
    uint64_t kappa_com = 0;        // floor(Lambda_ep / sum_k |lambda_k| rho_k^A rho_k^B)
    bool epilogue_rc_ok = false;   // Eq. (11a): max(2m, (m-1) * sum_j eta_bar_j) <= Lambda_ep
    bool epilogue_cr_2m_ok = false;// 2m <= Lambda_ep
};

struct ExactnessReport {
    bool valid = false;
    Status status = Status::Ok;
    std::string message;

    BigUInt modulus_product;       // P_M
    uint64_t kappa_rec = 0;        // floor((P_M - 1) / (2 B_A B_B)) or UINT64_MAX if huge
    uint64_t kappa_acc = 0;        // min over channels & accumulators
    uint64_t kappa_com = 0;        // min over channels (relevant under C |> R)
    uint64_t k_max = 0;            // largest K guaranteed exact without slabbing
    uint64_t k_max_with_slabs = 0; // kappa_rec (when slabbing handles kappa_acc)

    bool pairwise_coprime = false;
    bool all_forms_exact = false;
    bool all_epilogues_ok = false;
};

// Analyze a single channel against accumulator Lambda and epilogue Lambda_ep
ChannelExactness analyze_channel_exactness(
    const Form& form,
    int64_t lambda_acc,
    int64_t lambda_ep);

// Full configuration exactness check for a given inner dimension K
// (checks pairwise coprimality, optional form Eq.3 verification, Eq. 6/7, Eq. 8, Eq. 11a/11b, Eq. 12)
ExactnessReport check_configuration_exactness(
    const Configuration& config,
    uint64_t K,
    bool verify_form_tables = false,
    bool allow_slabbing = false,
    uint64_t slab_kt = 0);

// General operand bounds B_A, B_B version (Eq. 6 & 12)
ExactnessReport check_configuration_exactness_general(
    const Configuration& config,
    uint64_t K,
    const BigUInt& B_A,
    const BigUInt& B_B,
    bool verify_form_tables = false,
    bool allow_slabbing = false,
    uint64_t slab_kt = 0);

// Helper: r_max(l_m) = floor(sqrt(Lambda / (l_m * K))) (Eq. 10)
int32_t r_max_bound(int64_t lambda_acc, uint32_t num_limbs, uint64_t K) noexcept;

} // namespace ozaki
