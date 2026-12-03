#include "ozaki/exactness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace ozaki {

namespace {

inline uint64_t mod_pos_u64(int64_t x, uint64_t m) noexcept {
    int64_t r = x % static_cast<int64_t>(m);
    if (r < 0) r += static_cast<int64_t>(m);
    return static_cast<uint64_t>(r);
}

} // namespace

int32_t r_max_bound(int64_t lambda_acc, uint32_t num_limbs, uint64_t K) noexcept {
    if (lambda_acc <= 0 || num_limbs == 0 || K == 0) return 0;
    // floor(sqrt(Lambda / (l_m * K))) using exact integer adjustment
    uint64_t den = static_cast<uint64_t>(num_limbs) * K;
    if (den / num_limbs != K) return 0; // overflow
    uint64_t q = static_cast<uint64_t>(lambda_acc) / den;
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<double>(q)));
    while ((r + 1) * (r + 1) <= q) ++r;
    while (r * r > q) --r;
    return static_cast<int32_t>(r);
}

ChannelExactness analyze_channel_exactness(
    const Form& form,
    int64_t lambda_acc,
    int64_t lambda_ep) {
    ChannelExactness res;
    res.modulus = form.modulus;
    if (form.modulus < 2 || form.rank() == 0 || lambda_acc <= 0 || lambda_ep <= 0) {
        return res;
    }

    const uint64_t lam_a = static_cast<uint64_t>(lambda_acc);
    const uint64_t lam_e = static_cast<uint64_t>(lambda_ep);

    // 1. Accumulation cap (Eq. 8 & 12): min_G floor(Lambda / sum_{k in G} rho_k^A * rho_k^B)
    uint64_t min_kacc = std::numeric_limits<uint64_t>::max();
    for (const auto& grp : form.accumulators) {
        uint64_t grp_sum = 0;
        for (uint32_t idx : grp.gemm_indices) {
            if (idx >= form.rho_a.size() || idx >= form.rho_b.size()) {
                return res;
            }
            uint64_t p = static_cast<uint64_t>(form.rho_a[idx]) * static_cast<uint64_t>(form.rho_b[idx]);
            grp_sum += p;
        }
        if (grp_sum == 0) {
            continue;
        }
        uint64_t cap = lam_a / grp_sum;
        if (cap < min_kacc) min_kacc = cap;
    }
    res.kappa_acc = min_kacc;

    // 2. Epilogue R |> C condition (Eq. 11a):
    //    max(2*m, (m - 1) * sum_j eta_bar_j) <= Lambda_ep
    const uint64_t m = static_cast<uint64_t>(form.modulus);
    uint64_t eta_bar_sum = 0;
    for (const auto& grp : form.accumulators) {
        eta_bar_sum += mod_pos_u64(grp.weight, m);
    }
    res.epilogue_cr_2m_ok = (2ULL * m <= lam_e);
    // Avoid overflow when multiplying (m - 1) * eta_bar_sum
    bool rc_sum_ok = false;
    if (eta_bar_sum == 0) {
        rc_sum_ok = true;
    } else if (m - 1 <= lam_e / eta_bar_sum) {
        rc_sum_ok = ((m - 1) * eta_bar_sum <= lam_e);
    }
    res.epilogue_rc_ok = res.epilogue_cr_2m_ok && rc_sum_ok;

    // 3. Composition cap for C |> R (Eq. 11b & 12):
    //    floor(Lambda_ep / sum_k |lambda_k| * rho_k^A * rho_k^B)
    uint64_t com_sum = 0;
    bool com_overflow = false;
    for (uint32_t k = 0; k < form.rank(); ++k) {
        uint64_t w_abs = static_cast<uint64_t>(std::llabs(form.lambda[k]));
        uint64_t p = static_cast<uint64_t>(form.rho_a[k]) * static_cast<uint64_t>(form.rho_b[k]);
        if (w_abs > 0 && p > lam_e / w_abs) {
            com_overflow = true;
            break;
        }
        uint64_t term = w_abs * p;
        if (term > lam_e - com_sum) {
            com_overflow = true;
            break;
        }
        com_sum += term;
    }
    if (!res.epilogue_cr_2m_ok || com_overflow) {
        res.kappa_com = 0;
    } else if (com_sum == 0) {
        res.kappa_com = std::numeric_limits<uint64_t>::max();
    } else {
        res.kappa_com = lam_e / com_sum;
    }

    return res;
}

ExactnessReport check_configuration_exactness_general(
    const Configuration& config,
    uint64_t K,
    const BigUInt& B_A,
    const BigUInt& B_B,
    bool verify_form_tables,
    bool allow_slabbing,
    uint64_t slab_kt) {
    ExactnessReport rep;
    if (K == 0) {
        rep.status = Status::InvalidArgument;
        rep.message = "K must be >= 1";
        return rep;
    }
    if (config.channels.empty()) {
        rep.status = Status::InvalidConfiguration;
        rep.message = "Configuration has no channels";
        return rep;
    }

    rep.pairwise_coprime = config.are_moduli_pairwise_coprime();
    if (!rep.pairwise_coprime) {
        rep.status = Status::InvalidConfiguration;
        rep.message = "Channel moduli are not pairwise coprime";
        return rep;
    }

    rep.all_forms_exact = true;
    if (verify_form_tables) {
        for (const auto& ch : config.channels) {
            if (!ch.verify_exact(config.alphabet)) {
                rep.all_forms_exact = false;
                rep.status = Status::InvalidConfiguration;
                rep.message = "Channel form failed exact Eq. (3) verification at m=" + std::to_string(ch.modulus);
                return rep;
            }
        }
    }

    const int64_t lam = accumulator_bound(config.accumulator);
    rep.modulus_product = config.modulus_product();

    // Compute kappa_rec = floor((P_M - 1) / (2 * B_A * B_B)) (Eq. 12)
    BigUInt denom = (B_A * B_B) << 1;
    if (denom.is_zero()) {
        rep.kappa_rec = std::numeric_limits<uint64_t>::max();
    } else if (rep.modulus_product <= BigUInt(1)) {
        rep.kappa_rec = 0;
    } else {
        BigUInt q = (rep.modulus_product - BigUInt(1)) / denom;
        if (q.bit_length() > 64) {
            rep.kappa_rec = std::numeric_limits<uint64_t>::max();
        } else {
            rep.kappa_rec = q.low64();
        }
    }

    rep.kappa_acc = std::numeric_limits<uint64_t>::max();
    rep.kappa_com = std::numeric_limits<uint64_t>::max();
    rep.all_epilogues_ok = true;

    for (const auto& ch : config.channels) {
        auto ce = analyze_channel_exactness(ch, lam, lam);
        rep.kappa_acc = std::min(rep.kappa_acc, ce.kappa_acc);
        rep.kappa_com = std::min(rep.kappa_com, ce.kappa_com);
        if (config.epilogue_order == EpilogueOrder::ReduceThenCombine) {
            if (!ce.epilogue_rc_ok) rep.all_epilogues_ok = false;
        } else {
            if (!ce.epilogue_cr_2m_ok) rep.all_epilogues_ok = false;
        }
    }

    rep.k_max_with_slabs = rep.all_epilogues_ok ? rep.kappa_rec : 0;
    if (!rep.all_epilogues_ok) {
        rep.k_max = 0;
        rep.status = Status::PrecisionExceeded;
        rep.message = "Channel epilogue overflows accumulator bound";
        return rep;
    }

    if (config.epilogue_order == EpilogueOrder::ReduceThenCombine) {
        rep.k_max = std::min(rep.kappa_rec, rep.kappa_acc);
    } else {
        rep.k_max = std::min({rep.kappa_rec, rep.kappa_acc, rep.kappa_com});
    }

    // Check K against CRT window (Eq. 6): slabbing CANNOT bypass kappa_rec!
    if (K > rep.kappa_rec) {
        rep.status = Status::PrecisionExceeded;
        rep.message = "K exceeds CRT reconstruction cap kappa_rec";
        return rep;
    }

    // Check K against accumulation / composition cap
    uint64_t eff_k = K;
    if (allow_slabbing) {
        uint64_t kt = (slab_kt > 0) ? slab_kt : std::min(K, rep.kappa_acc);
        if (kt == 0 || kt > rep.kappa_acc) {
            rep.status = Status::AccumulatorOverflow;
            rep.message = "Slab size Kt exceeds kappa_acc";
            return rep;
        }
        eff_k = kt;
    }

    if (eff_k > rep.kappa_acc) {
        rep.status = Status::AccumulatorOverflow;
        rep.message = "K exceeds accumulation cap kappa_acc (enable slabbing or choose a larger scheme)";
        return rep;
    }
    if (config.epilogue_order == EpilogueOrder::CombineThenReduce && eff_k > rep.kappa_com) {
        rep.status = Status::PrecisionExceeded;
        rep.message = "K exceeds C|>R composition cap kappa_com (switch to R|>C)";
        return rep;
    }

    rep.valid = true;
    rep.status = Status::Ok;
    return rep;
}

ExactnessReport check_configuration_exactness(
    const Configuration& config,
    uint64_t K,
    bool verify_form_tables,
    bool allow_slabbing,
    uint64_t slab_kt) {
    // Paper Eq. (7) & Section VIII-C:
    // For FP64 operands with 53 + d bits, P_M > K * 2^(107 + 2*d)
    // Equivalently kappa_rec = floor((P_M - 1) / 2^(107 + 2*d)).
    // Note: 2 * B_A * B_B = 2 * (2^(53+d) - 1)^2 < 2^(107 + 2*d); the paper uses (7)
    // everywhere ("Every number in this paper is for that window unless stated otherwise").
    BigUInt B_exact_half_window = BigUInt::from_pow2(53u + config.extra_bits_d);
    // 2 * (2^(53+d)) * (2^(53+d)) = 2^(107 + 2*d) -> exact match to Eq. (7)!
    return check_configuration_exactness_general(
        config, K, B_exact_half_window, B_exact_half_window,
        verify_form_tables, allow_slabbing, slab_kt);
}

} // namespace ozaki
