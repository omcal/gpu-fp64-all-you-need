#include "ozaki/bigint.hpp"
#include "ozaki/types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ozaki {

namespace {

inline unsigned clz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return x == 0 ? 64u : static_cast<unsigned>(__builtin_clzll(x));
#else
    unsigned n = 0;
    if (x == 0) return 64u;
    while ((x & (uint64_t{1} << 63)) == 0) {
        x <<= 1;
        ++n;
    }
    return n;
#endif
}

inline void mul64_128(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) noexcept {
#if defined(__SIZEOF_INT128__)
    __extension__ unsigned __int128 p =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#else
    const uint64_t a0 = a & 0xFFFFFFFFULL;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & 0xFFFFFFFFULL;
    const uint64_t b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

inline uint64_t div128_64(uint64_t hi, uint64_t lo, uint64_t den, uint64_t& rem) noexcept {
#if defined(__SIZEOF_INT128__)
    __extension__ unsigned __int128 num =
        (static_cast<unsigned __int128>(hi) << 64) | static_cast<unsigned __int128>(lo);
    uint64_t q = static_cast<uint64_t>(num / den);
    rem = static_cast<uint64_t>(num % den);
    return q;
#else
    // Bit-by-bit fallback when __int128 is unavailable
    uint64_t q = 0;
    uint64_t r = hi;
    for (int i = 63; i >= 0; --i) {
        bool top = (r >> 63) != 0;
        r = (r << 1) | ((lo >> i) & 1ULL);
        if (top || r >= den) {
            r -= den;
            q |= (1ULL << i);
        }
    }
    rem = r;
    return q;
#endif
}

} // namespace

const char* status_to_string(Status s) noexcept {
    switch (s) {
        case Status::Ok: return "Ok";
        case Status::InvalidArgument: return "InvalidArgument";
        case Status::InvalidConfiguration: return "InvalidConfiguration";
        case Status::PrecisionExceeded: return "PrecisionExceeded";
        case Status::AccumulatorOverflow: return "AccumulatorOverflow";
        case Status::NoFeasibleScheme: return "NoFeasibleScheme";
        case Status::UnsupportedFormat: return "UnsupportedFormat";
        case Status::BackendError: return "BackendError";
        case Status::OutOfMemory: return "OutOfMemory";
    }
    return "Unknown";
}

const char* format_to_string(Format fmt) noexcept {
    switch (fmt) {
        case Format::INT8: return "INT8";
        case Format::INT4: return "INT4";
        case Format::E4M3: return "E4M3";
        case Format::E5M2: return "E5M2";
        case Format::E2M3: return "E2M3";
        case Format::E3M2: return "E3M2";
        case Format::E2M1: return "E2M1";
        case Format::Custom: return "Custom";
    }
    return "Unknown";
}

BigUInt::BigUInt(uint64_t v) {
    if (v != 0) {
        limbs_.push_back(v);
    }
}

BigUInt BigUInt::from_pow2(uint32_t exp) {
    BigUInt out;
    size_t word = exp / 64;
    unsigned bit = exp % 64;
    out.limbs_.assign(word + 1, 0ULL);
    out.limbs_[word] = uint64_t{1} << bit;
    return out;
}

BigUInt BigUInt::from_decimal(const std::string& dec) {
    BigUInt out(0);
    for (char ch : dec) {
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument("Invalid decimal digit in BigUInt::from_decimal");
        }
        out *= 10ULL;
        out += BigUInt(static_cast<uint64_t>(ch - '0'));
    }
    return out;
}

void BigUInt::trim() noexcept {
    while (!limbs_.empty() && limbs_.back() == 0) {
        limbs_.pop_back();
    }
}

bool BigUInt::is_zero() const noexcept {
    return limbs_.empty();
}

size_t BigUInt::bit_length() const noexcept {
    if (limbs_.empty()) return 0;
    return (limbs_.size() - 1) * 64 + (64 - clz64(limbs_.back()));
}

bool BigUInt::test_bit(size_t bit) const noexcept {
    size_t word = bit / 64;
    if (word >= limbs_.size()) return false;
    return ((limbs_[word] >> (bit % 64)) & 1ULL) != 0;
}

BigUInt& BigUInt::operator+=(const BigUInt& rhs) {
    const size_t n = std::max(limbs_.size(), rhs.limbs_.size());
    limbs_.resize(n, 0ULL);
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t b = (i < rhs.limbs_.size()) ? rhs.limbs_[i] : 0ULL;
        uint64_t s1 = limbs_[i] + b;
        uint64_t c1 = (s1 < limbs_[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        limbs_[i] = s2;
        carry = c1 + c2;
    }
    if (carry) limbs_.push_back(carry);
    return *this;
}

BigUInt& BigUInt::operator-=(const BigUInt& rhs) {
    assert(compare(rhs) >= 0);
    uint64_t borrow = 0;
    for (size_t i = 0; i < limbs_.size(); ++i) {
        uint64_t b = (i < rhs.limbs_.size()) ? rhs.limbs_[i] : 0ULL;
        uint64_t a = limbs_[i];
        uint64_t sub1 = a - b;
        uint64_t b1 = (a < b) ? 1ULL : 0ULL;
        uint64_t sub2 = sub1 - borrow;
        uint64_t b2 = (sub1 < borrow) ? 1ULL : 0ULL;
        limbs_[i] = sub2;
        borrow = b1 + b2;
    }
    trim();
    return *this;
}

BigUInt& BigUInt::operator*=(uint64_t rhs) {
    if (rhs == 0 || is_zero()) {
        limbs_.clear();
        return *this;
    }
    if (rhs == 1) return *this;
    uint64_t carry = 0;
    for (size_t i = 0; i < limbs_.size(); ++i) {
        uint64_t hi = 0, lo = 0;
        mul64_128(limbs_[i], rhs, hi, lo);
        uint64_t sum = lo + carry;
        if (sum < lo) ++hi;
        limbs_[i] = sum;
        carry = hi;
    }
    if (carry) limbs_.push_back(carry);
    return *this;
}

BigUInt operator*(const BigUInt& lhs, const BigUInt& rhs) {
    if (lhs.is_zero() || rhs.is_zero()) return BigUInt(0);
    BigUInt out;
    out.limbs_.assign(lhs.limbs_.size() + rhs.limbs_.size(), 0ULL);
    for (size_t i = 0; i < lhs.limbs_.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < rhs.limbs_.size(); ++j) {
            uint64_t hi = 0, lo = 0;
            mul64_128(lhs.limbs_[i], rhs.limbs_[j], hi, lo);
            uint64_t s1 = out.limbs_[i + j] + lo;
            uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            out.limbs_[i + j] = s2;
            carry = hi + c1 + c2;
        }
        size_t k = i + rhs.limbs_.size();
        while (carry) {
            uint64_t s = out.limbs_[k] + carry;
            carry = (s < carry) ? 1ULL : 0ULL;
            out.limbs_[k] = s;
            ++k;
        }
    }
    out.trim();
    return out;
}

BigUInt& BigUInt::operator*=(const BigUInt& rhs) {
    *this = (*this) * rhs;
    return *this;
}

BigUInt& BigUInt::operator<<=(size_t shift) {
    if (is_zero() || shift == 0) return *this;
    const size_t word_shift = shift / 64;
    const unsigned bit_shift = static_cast<unsigned>(shift % 64);
    const size_t old_n = limbs_.size();
    limbs_.resize(old_n + word_shift + (bit_shift ? 1 : 0), 0ULL);
    if (bit_shift == 0) {
        for (size_t i = old_n; i-- > 0;) {
            limbs_[i + word_shift] = limbs_[i];
        }
    } else {
        uint64_t carry = 0;
        for (size_t i = old_n; i-- > 0;) {
            uint64_t v = limbs_[i];
            limbs_[i + word_shift + 1] = carry | (v >> (64 - bit_shift));
            carry = v << bit_shift;
        }
        limbs_[word_shift] = carry;
    }
    for (size_t i = 0; i < word_shift; ++i) limbs_[i] = 0ULL;
    trim();
    return *this;
}

BigUInt& BigUInt::operator>>=(size_t shift) {
    if (is_zero() || shift == 0) return *this;
    const size_t word_shift = shift / 64;
    const unsigned bit_shift = static_cast<unsigned>(shift % 64);
    if (word_shift >= limbs_.size()) {
        limbs_.clear();
        return *this;
    }
    const size_t new_n = limbs_.size() - word_shift;
    if (bit_shift == 0) {
        for (size_t i = 0; i < new_n; ++i) {
            limbs_[i] = limbs_[i + word_shift];
        }
    } else {
        for (size_t i = 0; i < new_n; ++i) {
            uint64_t lo = limbs_[i + word_shift] >> bit_shift;
            uint64_t hi = (i + word_shift + 1 < limbs_.size())
                              ? (limbs_[i + word_shift + 1] << (64 - bit_shift))
                              : 0ULL;
            limbs_[i] = lo | hi;
        }
    }
    limbs_.resize(new_n);
    trim();
    return *this;
}

void BigUInt::divmod_u64(const BigUInt& num, uint64_t den, BigUInt& quot, uint64_t& rem) {
    if (den == 0) throw std::domain_error("BigUInt division by zero");
    if (num.is_zero()) {
        quot = BigUInt(0);
        rem = 0;
        return;
    }
    quot.limbs_.assign(num.limbs_.size(), 0ULL);
    uint64_t r = 0;
    for (size_t i = num.limbs_.size(); i-- > 0;) {
        quot.limbs_[i] = div128_64(r, num.limbs_[i], den, r);
    }
    quot.trim();
    rem = r;
}

void BigUInt::divmod(const BigUInt& num, const BigUInt& den, BigUInt& quot, BigUInt& rem) {
    if (den.is_zero()) throw std::domain_error("BigUInt division by zero");
    int cmp = num.compare(den);
    if (cmp < 0) {
        quot = BigUInt(0);
        rem = num;
        return;
    }
    if (cmp == 0) {
        quot = BigUInt(1);
        rem = BigUInt(0);
        return;
    }
    if (den.limbs_.size() == 1) {
        uint64_t r64 = 0;
        divmod_u64(num, den.limbs_[0], quot, r64);
        rem = BigUInt(r64);
        return;
    }

    // Binary long division (fast and 100% exact for <= 512-bit integers)
    const size_t nbits = num.bit_length();
    quot.limbs_.assign((nbits + 63) / 64, 0ULL);
    rem = BigUInt(0);
    for (size_t i = nbits; i-- > 0;) {
        rem <<= 1;
        if (num.test_bit(i)) {
            if (rem.limbs_.empty()) rem.limbs_.push_back(1ULL);
            else rem.limbs_[0] |= 1ULL;
        }
        if (rem.compare(den) >= 0) {
            rem -= den;
            quot.limbs_[i / 64] |= (uint64_t{1} << (i % 64));
        }
    }
    quot.trim();
}

BigUInt BigUInt::operator/(uint64_t den) const {
    BigUInt q;
    uint64_t r = 0;
    divmod_u64(*this, den, q, r);
    return q;
}

uint64_t BigUInt::operator%(uint64_t den) const {
    if (den == 0) throw std::domain_error("BigUInt modulo by zero");
    uint64_t r = 0;
    for (size_t i = limbs_.size(); i-- > 0;) {
        div128_64(r, limbs_[i], den, r);
    }
    return r;
}

BigUInt BigUInt::operator/(const BigUInt& den) const {
    BigUInt q, r;
    divmod(*this, den, q, r);
    return q;
}

BigUInt BigUInt::operator%(const BigUInt& den) const {
    BigUInt q, r;
    divmod(*this, den, q, r);
    return r;
}

int BigUInt::compare(const BigUInt& rhs) const noexcept {
    if (limbs_.size() != rhs.limbs_.size()) {
        return limbs_.size() < rhs.limbs_.size() ? -1 : 1;
    }
    for (size_t i = limbs_.size(); i-- > 0;) {
        if (limbs_[i] != rhs.limbs_[i]) {
            return limbs_[i] < rhs.limbs_[i] ? -1 : 1;
        }
    }
    return 0;
}

double BigUInt::to_double_exact_round(bool negative) const noexcept {
    if (is_zero()) return negative ? -0.0 : 0.0;
    const size_t bits = bit_length();
    if (bits <= 53) {
        double v = static_cast<double>(limbs_[0]);
        return negative ? -v : v;
    }

    // Extract top 53 bits: [bits - 53, bits - 1]
    const size_t shift = bits - 53;
    const size_t low_word = shift / 64;
    const unsigned low_bit = static_cast<unsigned>(shift % 64);

    uint64_t top53 = limbs_[low_word] >> low_bit;
    if (low_bit > 11 && low_word + 1 < limbs_.size()) {
        top53 |= limbs_[low_word + 1] << (64 - low_bit);
    }
    top53 &= ((uint64_t{1} << 53) - 1ULL);

    // Inspect half bit (bit shift - 1) and sticky bit (any bit in [0, shift - 2])
    const bool half = test_bit(shift - 1);
    bool sticky = false;
    if (shift >= 2) {
        const size_t sticky_top = shift - 2;
        const size_t sw = sticky_top / 64;
        const unsigned sb = static_cast<unsigned>(sticky_top % 64);
        for (size_t w = 0; w < sw && w < limbs_.size(); ++w) {
            if (limbs_[w] != 0) {
                sticky = true;
                break;
            }
        }
        if (!sticky && sw < limbs_.size()) {
            uint64_t mask = (sb == 63) ? ~uint64_t{0} : ((uint64_t{1} << (sb + 1)) - 1ULL);
            if ((limbs_[sw] & mask) != 0) sticky = true;
        }
    }

    size_t final_shift = shift;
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

double BigUInt::log2_approx() const noexcept {
    if (is_zero()) return -std::numeric_limits<double>::infinity();
    const size_t bits = bit_length();
    if (bits <= 53) return std::log2(static_cast<double>(limbs_[0]));
    const size_t shift = bits - 53;
    const size_t w = shift / 64;
    const unsigned b = static_cast<unsigned>(shift % 64);
    uint64_t top53 = limbs_[w] >> b;
    if (b > 11 && w + 1 < limbs_.size()) {
        top53 |= limbs_[w + 1] << (64 - b);
    }
    top53 &= ((uint64_t{1} << 53) - 1ULL);
    return static_cast<double>(shift) + std::log2(static_cast<double>(top53));
}

std::string BigUInt::to_decimal() const {
    if (is_zero()) return "0";
    BigUInt cur = *this;
    std::string out;
    while (!cur.is_zero()) {
        BigUInt q;
        uint64_t r = 0;
        divmod_u64(cur, 1000000000ULL, q, r);
        cur = std::move(q);
        std::string chunk = std::to_string(r);
        if (!cur.is_zero() && chunk.size() < 9) {
            chunk = std::string(9 - chunk.size(), '0') + chunk;
        }
        out = chunk + out;
    }
    return out;
}

// BigInt
BigInt::BigInt(int64_t v) {
    if (v < 0) {
        negative = true;
        uint64_t mag_u = static_cast<uint64_t>(-(v + 1)) + 1ULL;
        mag = BigUInt(mag_u);
    } else {
        negative = false;
        mag = BigUInt(static_cast<uint64_t>(v));
    }
}

BigInt::BigInt(bool neg, BigUInt m) : negative(m.is_zero() ? false : neg), mag(std::move(m)) {}

BigInt operator+(const BigInt& a, const BigInt& b) {
    if (a.negative == b.negative) {
        return BigInt(a.negative, a.mag + b.mag);
    }
    int cmp = a.mag.compare(b.mag);
    if (cmp == 0) return BigInt(0);
    if (cmp > 0) return BigInt(a.negative, a.mag - b.mag);
    return BigInt(b.negative, b.mag - a.mag);
}

BigInt operator-(const BigInt& a, const BigInt& b) {
    BigInt nb = b;
    if (!nb.is_zero()) nb.negative = !nb.negative;
    return a + nb;
}

bool operator==(const BigInt& a, const BigInt& b) noexcept {
    if (a.is_zero() && b.is_zero()) return true;
    return a.negative == b.negative && a.mag == b.mag;
}

bool operator<(const BigInt& a, const BigInt& b) noexcept {
    if (a.is_zero() && b.is_zero()) return false;
    if (a.negative != b.negative) return a.negative;
    int cmp = a.mag.compare(b.mag);
    return a.negative ? (cmp > 0) : (cmp < 0);
}

BigUInt crt_window_general(uint64_t K, const BigUInt& B_A, const BigUInt& B_B) {
    BigUInt prod = B_A * B_B;
    prod *= K;
    prod <<= 1; // * 2
    return prod;
}

BigUInt crt_window_fp64(uint64_t K, uint32_t extra_bits_d) {
    // Paper Eq. (7) & Section VIII-C: P_M > K * 2^(107 + 2*d)
    BigUInt w(K);
    w <<= (107u + 2u * extra_bits_d);
    return w;
}

uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

uint64_t mod_inverse(uint64_t a, uint64_t m) noexcept {
    if (m <= 1) return 0;
    int64_t t = 0, newt = 1;
    int64_t r = static_cast<int64_t>(m);
    int64_t newr = static_cast<int64_t>(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0;
    if (t < 0) t += static_cast<int64_t>(m);
    return static_cast<uint64_t>(t);
}

} // namespace ozaki
