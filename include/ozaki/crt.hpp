#pragma once

#include "ozaki/bigint.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ozaki {

// Two-step 32-bit Barrett reduction parameters for reducing 53-bit unsigned integers
// modulo m (Section V-D(a): avoids 128-bit multiplication).
struct BarrettParams {
    uint32_t modulus = 1;
    uint32_t mu32 = 0;         // floor(2^32 / m)
    uint32_t pow2_27_mod = 0;  // 2^27 mod m
    uint32_t pow2_32_mod = 0;  // 2^32 mod m
};

BarrettParams make_barrett_params(uint32_t m) noexcept;

// Exact 32-bit Barrett reduction of x (for x < 2^31) modulo m <= 65535
inline uint32_t barrett_reduce_u32(uint32_t x, const BarrettParams& bp) noexcept {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * bp.mu32) >> 32);
    uint32_t r = x - q * bp.modulus;
    if (r >= bp.modulus) r -= bp.modulus;
    if (r >= bp.modulus) r -= bp.modulus;
    return r;
}

// Exact 2-step 32-bit Barrett reduction of a 53-bit unsigned integer v < 2^53
// modulo m (guaranteed exact for all m <= 2048; falls back cleanly for larger m).
inline uint32_t barrett_reduce_u53(uint64_t v, const BarrettParams& bp) noexcept {
    if (bp.modulus <= 4096) {
        uint32_t hi = static_cast<uint32_t>(v >> 27);           // < 2^26
        uint32_t lo = static_cast<uint32_t>(v & ((1ULL << 27) - 1)); // < 2^27
        uint32_t r_hi = barrett_reduce_u32(hi, bp);             // < m <= 4096
        // r_hi * pow2_27_mod + lo <= 4095*4095 + 2^27 < 1.52e8 < 2^31!
        uint32_t mid = r_hi * bp.pow2_27_mod + lo;
        return barrett_reduce_u32(mid, bp);
    }
    return static_cast<uint32_t>(v % bp.modulus);
}

// Precomputed CRT reconstruction tables (Section V-D(c)):
// Supports exact multi-word summation up to 512-bit P_M (covers 53+d up to d=180+),
// approximate quotient estimate q_hat = floor(sum(t_i / m_i) + 0.5) with exact fallback,
// and single IEEE-754 round-to-nearest-even conversion to FP64.
class CrtPlan {
public:
    CrtPlan() = default;
    explicit CrtPlan(const std::vector<uint32_t>& moduli);

    bool valid() const noexcept { return valid_; }
    size_t num_channels() const noexcept { return moduli_.size(); }
    const std::vector<uint32_t>& moduli() const noexcept { return moduli_; }
    const BigUInt& modulus_product() const noexcept { return P_; }
    const BigUInt& half_product() const noexcept { return half_P_; }

    // Precomputed per-channel constants:
    //   M_i = P / m_i
    //   y_i = M_i^{-1} mod m_i in [1, m_i - 1]
    //   inv_m_i = 1.0 / double(m_i)
    const std::vector<BigUInt>& M_terms() const noexcept { return M_terms_; }
    const std::vector<uint32_t>& y_inverses() const noexcept { return y_inv_; }
    const std::vector<double>& inv_moduli() const noexcept { return inv_m_; }

    // Exact balanced integer reconstruction V in (-P/2, P/2] from residues r_i in [0, m_i)
    BigInt reconstruct_exact(const uint32_t* residues) const;

    // Fast path: approximate-quotient with exact fallback + single FP64 rounding
    // and power-of-two unscaling by 2^{-exp_shift}.
    // Bitwise identical to ldexp(reconstruct_exact(residues).to_double_exact_round(), -exp_shift).
    double reconstruct_to_double(const uint32_t* residues, int32_t unscale_exp = 0) const noexcept;

    // Fast fixed-width 320-bit (5 x uint64_t limbs) reconstruction available when P < 2^256
    bool fits_256bit() const noexcept { return fits_256_; }

private:
    bool valid_ = false;
    bool fits_256_ = false;
    std::vector<uint32_t> moduli_;
    BigUInt P_;
    BigUInt half_P_;          // floor(P / 2)
    BigUInt neg_bound_;       // floor((P - 1) / 2)
    std::vector<BigUInt> M_terms_;
    std::vector<uint32_t> y_inv_;
    std::vector<double> inv_m_;

    // Fixed 5-limb (320-bit) mirror for zero-heap-allocation hot path
    std::array<uint64_t, 5> P_5_{};
    std::array<uint64_t, 5> half_P_5_{};
    std::array<uint64_t, 5> neg_bound_5_{};
    std::vector<std::array<uint64_t, 5>> M_5_;
};

} // namespace ozaki
