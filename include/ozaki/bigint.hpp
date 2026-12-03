#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace ozaki {

// Exact arbitrary-precision non-negative integer (little-endian 64-bit limbs).
// Used for CRT modulus product P_M (up to 256+ bits for 53+d exact mode),
// exact optimizer product comparison, and exact CRT reconstruction.
class BigUInt {
public:
    BigUInt() = default;
    BigUInt(uint64_t v);

    static BigUInt from_pow2(uint32_t exp);
    static BigUInt from_decimal(const std::string& dec);

    bool is_zero() const noexcept;
    size_t bit_length() const noexcept;
    size_t num_limbs() const noexcept { return limbs_.size(); }
    uint64_t limb(size_t i) const noexcept { return i < limbs_.size() ? limbs_[i] : 0; }
    uint64_t low64() const noexcept { return limbs_.empty() ? 0 : limbs_[0]; }
    bool test_bit(size_t bit) const noexcept;

    // Arithmetic
    BigUInt& operator+=(const BigUInt& rhs);
    BigUInt& operator-=(const BigUInt& rhs); // assumes *this >= rhs
    BigUInt& operator*=(uint64_t rhs);
    BigUInt& operator*=(const BigUInt& rhs);
    BigUInt& operator<<=(size_t shift);
    BigUInt& operator>>=(size_t shift);

    friend BigUInt operator+(BigUInt lhs, const BigUInt& rhs) { lhs += rhs; return lhs; }
    friend BigUInt operator-(BigUInt lhs, const BigUInt& rhs) { lhs -= rhs; return lhs; }
    friend BigUInt operator*(BigUInt lhs, uint64_t rhs) { lhs *= rhs; return lhs; }
    friend BigUInt operator*(const BigUInt& lhs, const BigUInt& rhs);
    friend BigUInt operator<<(BigUInt lhs, size_t shift) { lhs <<= shift; return lhs; }
    friend BigUInt operator>>(BigUInt lhs, size_t shift) { lhs >>= shift; return lhs; }

    // Division / modulo
    // Returns quotient and sets rem (optional)
    static void divmod_u64(const BigUInt& num, uint64_t den, BigUInt& quot, uint64_t& rem);
    static void divmod(const BigUInt& num, const BigUInt& den, BigUInt& quot, BigUInt& rem);

    BigUInt operator/(uint64_t den) const;
    uint64_t operator%(uint64_t den) const;
    BigUInt operator/(const BigUInt& den) const;
    BigUInt operator%(const BigUInt& den) const;

    // Comparisons
    int compare(const BigUInt& rhs) const noexcept;
    bool operator==(const BigUInt& rhs) const noexcept { return compare(rhs) == 0; }
    bool operator!=(const BigUInt& rhs) const noexcept { return compare(rhs) != 0; }
    bool operator<(const BigUInt& rhs) const noexcept { return compare(rhs) < 0; }
    bool operator<=(const BigUInt& rhs) const noexcept { return compare(rhs) <= 0; }
    bool operator>(const BigUInt& rhs) const noexcept { return compare(rhs) > 0; }
    bool operator>=(const BigUInt& rhs) const noexcept { return compare(rhs) >= 0; }

    // Single IEEE-754 round-to-nearest-even conversion to double (zero double-rounding!)
    double to_double_exact_round(bool negative = false) const noexcept;
    double log2_approx() const noexcept;
    std::string to_decimal() const;

    // Export up to N fixed 64-bit limbs (for GPU constant/device upload)
    template <size_t N>
    std::array<uint64_t, N> to_fixed_limbs() const noexcept {
        std::array<uint64_t, N> out{};
        for (size_t i = 0; i < N && i < limbs_.size(); ++i) {
            out[i] = limbs_[i];
        }
        return out;
    }

private:
    void trim() noexcept;
    std::vector<uint64_t> limbs_;
};

// Signed arbitrary-precision integer built on BigUInt
struct BigInt {
    bool negative = false;
    BigUInt mag;

    BigInt() = default;
    BigInt(int64_t v);
    BigInt(bool neg, BigUInt m);

    bool is_zero() const noexcept { return mag.is_zero(); }
    double to_double_exact_round() const noexcept {
        return mag.to_double_exact_round(negative);
    }

    friend BigInt operator+(const BigInt& a, const BigInt& b);
    friend BigInt operator-(const BigInt& a, const BigInt& b);
    friend bool operator==(const BigInt& a, const BigInt& b) noexcept;
    friend bool operator!=(const BigInt& a, const BigInt& b) noexcept { return !(a == b); }
    friend bool operator<(const BigInt& a, const BigInt& b) noexcept;
};

inline std::ostream& operator<<(std::ostream& os, const BigUInt& v) {
    return os << v.to_decimal();
}

inline std::ostream& operator<<(std::ostream& os, const BigInt& v) {
    if (v.negative && !v.is_zero()) os << '-';
    return os << v.mag.to_decimal();
}

// Compute the CRT window lower bound 2 * K * B_A * B_B (Eq. 6),
// or K * 2^(107 + 2*d) for FP64 operands with 53 + d bits (Eq. 7 & Sec. VIII-C).
BigUInt crt_window_general(uint64_t K, const BigUInt& B_A, const BigUInt& B_B);
BigUInt crt_window_fp64(uint64_t K, uint32_t extra_bits_d = 0);

// Exact modular inverse a^-1 mod m (returns 0 if gcd(a, m) != 1)
uint64_t mod_inverse(uint64_t a, uint64_t m) noexcept;
uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept;

} // namespace ozaki
