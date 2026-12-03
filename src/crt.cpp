#include "ozaki/crt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace ozaki {

namespace {

// Fixed 5-limb (320-bit) unsigned arithmetic helpers for zero-allocation CRT hot path
// Handles P_M up to 256 bits and sums up to c * P_M (c < 2^64) with zero overflow!
using U320 = std::array<uint64_t, 5>;

inline int cmp320(const U320& a, const U320& b) noexcept {
    for (int i = 4; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

inline void add_mul_u32_320(U320& acc, const U320& m, uint64_t t) noexcept {
    if (t == 0) return;
#if defined(__SIZEOF_INT128__)
    __extension__ unsigned __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        __extension__ unsigned __int128 cur =
            static_cast<unsigned __int128>(acc[i]) +
            static_cast<unsigned __int128>(m[i]) * static_cast<unsigned __int128>(t) +
            carry;
        acc[i] = static_cast<uint64_t>(cur);
        carry = cur >> 64;
    }
#else
    uint64_t carry = 0;
    for (int i = 0; i < 5; ++i) {
        uint64_t a0 = m[i] & 0xFFFFFFFFULL, a1 = m[i] >> 32;
        uint64_t p0 = a0 * t;
        uint64_t p1 = a1 * t;
        uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL);
        uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
        uint64_t hi = (p1 >> 32) + (mid >> 32);
        uint64_t s1 = acc[i] + lo;
        uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        acc[i] = s2;
        carry = hi + c1 + c2;
    }
#endif
}

inline U320 mul_u64_320(const U320& a, uint64_t b) noexcept {
    U320 out{};
    add_mul_u32_320(out, a, b);
    return out;
}

inline U320 sub320(const U320& a, const U320& b) noexcept {
    // Assumes a >= b
    U320 out{};
    uint64_t borrow = 0;
    for (int i = 0; i < 5; ++i) {
        uint64_t s1 = a[i] - b[i];
        uint64_t b1 = (a[i] < b[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 - borrow;
        uint64_t b2 = (s1 < borrow) ? 1ULL : 0ULL;
        out[i] = s2;
        borrow = b1 + b2;
    }
    return out;
}

inline unsigned clz64_fast(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return x == 0 ? 64u : static_cast<unsigned>(__builtin_clzll(x));
#else
    unsigned n = 0;
    if (x == 0) return 64u;
    while ((x & (uint64_t{1} << 63)) == 0) { x <<= 1; ++n; }
    return n;
#endif
}

inline double u320_to_double_exact_round(const U320& u, bool negative) noexcept {
    int top = 4;
    while (top >= 0 && u[top] == 0) --top;
    if (top < 0) return 0.0;

    const unsigned bits = static_cast<unsigned>(top) * 64u + (64u - clz64_fast(u[top]));
    if (bits <= 53u) {
        double v = static_cast<double>(u[0]);
        return negative ? -v : v;
    }

    const unsigned shift = bits - 53u;
    const unsigned lw = shift / 64u;
    const unsigned lb = shift % 64u;
    uint64_t top53 = u[lw] >> lb;
    if (lb > 11u && lw + 1u < 5u) {
        top53 |= u[lw + 1u] << (64u - lb);
    }
    top53 &= ((uint64_t{1} << 53) - 1ULL);

    const unsigned half_bit_pos = shift - 1u;
    const bool half = ((u[half_bit_pos / 64u] >> (half_bit_pos % 64u)) & 1ULL) != 0;

    bool sticky = false;
    if (shift >= 2u) {
        const unsigned st_pos = shift - 2u;
        const unsigned sw = st_pos / 64u;
        const unsigned sb = st_pos % 64u;
        for (unsigned w = 0; w < sw; ++w) {
            if (u[w] != 0) {
                sticky = true;
                break;
            }
        }
        if (!sticky) {
            uint64_t mask = (sb == 63u) ? ~uint64_t{0} : ((uint64_t{1} << (sb + 1u)) - 1ULL);
            if ((u[sw] & mask) != 0) sticky = true;
        }
    }

    unsigned final_shift = shift;
    if (half && (sticky || (top53 & 1ULL))) {
        ++top53;
        if (top53 == (uint64_t{1} << 53)) {
            top53 >>= 1;
            ++final_shift;
        }
    }

    double val = std::ldexp(static_cast<double>(top53), static_cast<int>(final_shift));
    return negative ? -val : val;
}

} // namespace

BarrettParams make_barrett_params(uint32_t m) noexcept {
    BarrettParams bp;
    bp.modulus = (m == 0) ? 1u : m;
    bp.mu32 = static_cast<uint32_t>((uint64_t{1} << 32) / bp.modulus);
    bp.pow2_27_mod = static_cast<uint32_t>((uint64_t{1} << 27) % bp.modulus);
    bp.pow2_32_mod = static_cast<uint32_t>((uint64_t{1} << 32) % bp.modulus);
    return bp;
}

CrtPlan::CrtPlan(const std::vector<uint32_t>& moduli) : moduli_(moduli) {
    if (moduli_.empty()) {
        valid_ = false;
        return;
    }

    // Check pairwise coprimality
    for (size_t i = 0; i < moduli_.size(); ++i) {
        if (moduli_[i] < 2) return;
        for (size_t j = i + 1; j < moduli_.size(); ++j) {
            if (gcd_u64(moduli_[i], moduli_[j]) != 1ULL) return;
        }
    }

    P_ = BigUInt(1);
    for (uint32_t m : moduli_) P_ *= static_cast<uint64_t>(m);

    half_P_ = P_ / 2ULL;                  // floor(P / 2)
    neg_bound_ = (P_ - BigUInt(1)) / 2ULL; // floor((P - 1) / 2)

    const size_t c = moduli_.size();
    M_terms_.resize(c);
    y_inv_.resize(c);
    inv_m_.resize(c);

    for (size_t i = 0; i < c; ++i) {
        const uint64_t mi = moduli_[i];
        M_terms_[i] = P_ / mi;
        uint64_t Mi_mod = M_terms_[i] % mi;
        uint64_t yi = mod_inverse(Mi_mod, mi);
        if (yi == 0) return;
        y_inv_[i] = static_cast<uint32_t>(yi);
        inv_m_[i] = 1.0 / static_cast<double>(mi);
    }

    // Enable zero-allocation 320-bit fixed-limb hot path whenever P < 2^256
    fits_256_ = (P_.bit_length() <= 256u);
    if (fits_256_) {
        P_5_ = P_.to_fixed_limbs<5>();
        half_P_5_ = half_P_.to_fixed_limbs<5>();
        neg_bound_5_ = neg_bound_.to_fixed_limbs<5>();
        M_5_.resize(c);
        for (size_t i = 0; i < c; ++i) {
            M_5_[i] = M_terms_[i].to_fixed_limbs<5>();
        }
    }

    valid_ = true;
}

BigInt CrtPlan::reconstruct_exact(const uint32_t* residues) const {
    const size_t c = moduli_.size();
    BigUInt X(0);
    double frac_sum = 0.0;
    for (size_t i = 0; i < c; ++i) {
        uint64_t mi = moduli_[i];
        uint64_t ti = (static_cast<uint64_t>(residues[i] % mi) * y_inv_[i]) % mi;
        if (ti != 0) {
            X += M_terms_[i] * ti;
            frac_sum += static_cast<double>(ti) * inv_m_[i];
        }
    }

    // Approximate quotient q_hat = floor(frac_sum + 0.5) (Section V-D(c))
    uint64_t q_hat = static_cast<uint64_t>(std::floor(frac_sum + 0.5));
    BigUInt qP = P_ * q_hat;

    // Signed difference V = X - q_hat * P, then exact fallback correction into (-P/2, P/2]
    BigInt V;
    int cmp = X.compare(qP);
    if (cmp >= 0) {
        V = BigInt(false, X - qP);
    } else {
        V = BigInt(true, qP - X);
    }

    // Exact fallback loop (at most 1 step since |q_hat - q_exact| <= 1)
    while (!V.negative && V.mag > half_P_) {
        V = V - BigInt(false, P_);
    }
    while (V.negative && V.mag > neg_bound_) {
        V = V + BigInt(false, P_);
    }
    return V;
}

double CrtPlan::reconstruct_to_double(const uint32_t* residues, int32_t unscale_exp) const noexcept {
    if (!fits_256_) {
        BigInt v = reconstruct_exact(residues);
        return std::ldexp(v.to_double_exact_round(), -unscale_exp);
    }

    // Zero-allocation 320-bit fixed-width exact CRT path (matches GPU kernel!)
    const size_t c = moduli_.size();
    U320 X{};
    double frac_sum = 0.0;
    for (size_t i = 0; i < c; ++i) {
        const uint32_t mi = moduli_[i];
        uint32_t ri = residues[i];
        if (ri >= mi) ri %= mi;
        uint64_t ti = (static_cast<uint64_t>(ri) * y_inv_[i]) % mi;
        if (ti != 0) {
            add_mul_u32_320(X, M_5_[i], ti);
            frac_sum += static_cast<double>(ti) * inv_m_[i];
        }
    }

    uint64_t q_hat = static_cast<uint64_t>(std::floor(frac_sum + 0.5));
    U320 qP = mul_u64_320(P_5_, q_hat);

    bool neg = false;
    U320 mag{};
    if (cmp320(X, qP) >= 0) {
        neg = false;
        mag = sub320(X, qP);
    } else {
        neg = true;
        mag = sub320(qP, X);
    }

    // Exact fallback into [-neg_bound_, +half_P_] (handles boundary & rare fp64 rounding of q_hat)
    while (!neg && cmp320(mag, half_P_5_) > 0) {
        if (cmp320(mag, P_5_) >= 0) {
            mag = sub320(mag, P_5_);
        } else {
            mag = sub320(P_5_, mag);
            neg = true;
        }
    }
    while (neg && cmp320(mag, neg_bound_5_) > 0) {
        if (cmp320(mag, P_5_) > 0) {
            mag = sub320(mag, P_5_);
        } else {
            mag = sub320(P_5_, mag);
            neg = false;
        }
    }

    double rounded = u320_to_double_exact_round(mag, neg);
    return std::ldexp(rounded, -unscale_exp);
}

} // namespace ozaki
