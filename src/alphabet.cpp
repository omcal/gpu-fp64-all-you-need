#include "ozaki/alphabet.hpp"

#include <algorithm>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace ozaki {

namespace {

std::vector<int32_t> generate_ocp_float_alphabet(int exp_bits, int mant_bits, bool has_inf, bool fn_single_nan) {
    // All finite values scaled by 2^{e_S} where e_S = bias - 1 + mant_bits
    // Subnormal (e=0): m
    // Normal (e >= 1): ((1 << mant_bits) + m) << (e - 1)
    const int max_e = (1 << exp_bits) - 1;
    const int mant_count = 1 << mant_bits;
    std::set<int32_t> vals;

    for (int e = 0; e <= max_e; ++e) {
        if (has_inf && e == max_e) continue; // all-ones exp is Inf/NaN
        for (int m = 0; m < mant_count; ++m) {
            if (!has_inf && fn_single_nan && e == max_e && m == mant_count - 1) {
                continue; // E4M3FN: only exp=15, mant=7 is NaN
            }
            int32_t v = (e == 0) ? m : ((mant_count + m) << (e - 1));
            vals.insert(v);
            vals.insert(-v);
        }
    }
    return std::vector<int32_t>(vals.begin(), vals.end());
}

} // namespace

Alphabet::Alphabet(Format fmt, std::string name, int32_t e_S, std::vector<int32_t> values)
    : format_(fmt), name_(std::move(name)), e_S_(e_S), values_(std::move(values)) {
    std::sort(values_.begin(), values_.end());
    values_.erase(std::unique(values_.begin(), values_.end()), values_.end());
}

Alphabet Alphabet::from_format(Format fmt) {
    switch (fmt) {
        case Format::INT8: {
            std::vector<int32_t> v(256);
            for (int32_t i = -128; i <= 127; ++i) v[static_cast<size_t>(i + 128)] = i;
            return Alphabet(Format::INT8, "INT8", 0, std::move(v));
        }
        case Format::INT4: {
            std::vector<int32_t> v(16);
            for (int32_t i = -8; i <= 7; ++i) v[static_cast<size_t>(i + 8)] = i;
            return Alphabet(Format::INT4, "INT4", 0, std::move(v));
        }
        case Format::E2M1: {
            // OCP FP4 E2M1: 1 sign, 2 exp (bias 1), 1 mantissa, no Inf/NaN -> e_S = 1
            return Alphabet(Format::E2M1, "E2M1", 1, generate_ocp_float_alphabet(2, 1, false, false));
        }
        case Format::E2M3: {
            // OCP FP6 E2M3: 1 sign, 2 exp (bias 1), 3 mantissa, no Inf/NaN -> e_S = 3
            return Alphabet(Format::E2M3, "E2M3", 3, generate_ocp_float_alphabet(2, 3, false, false));
        }
        case Format::E3M2: {
            // OCP FP6 E3M2: 1 sign, 3 exp (bias 3), 2 mantissa, no Inf/NaN -> e_S = 4
            return Alphabet(Format::E3M2, "E3M2", 4, generate_ocp_float_alphabet(3, 2, false, false));
        }
        case Format::E4M3: {
            // OCP FP8 E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa, no Inf, single NaN -> e_S = 9
            return Alphabet(Format::E4M3, "E4M3", 9, generate_ocp_float_alphabet(4, 3, false, true));
        }
        case Format::E5M2: {
            // IEEE FP8 E5M2: 1 sign, 5 exp (bias 15), 2 mantissa, Inf/NaN at e=31 -> e_S = 16
            return Alphabet(Format::E5M2, "E5M2", 16, generate_ocp_float_alphabet(5, 2, true, false));
        }
        case Format::Custom:
            throw std::invalid_argument("Use Alphabet::custom(...) for Format::Custom");
    }
    throw std::invalid_argument("Unknown Format");
}

Alphabet Alphabet::custom(std::string name, int32_t e_S, std::vector<int32_t> values) {
    return Alphabet(Format::Custom, std::move(name), e_S, std::move(values));
}

int32_t Alphabet::max_abs() const noexcept {
    if (values_.empty()) return 0;
    return std::max(std::abs(values_.front()), std::abs(values_.back()));
}

bool Alphabet::is_symmetric() const noexcept {
    const size_t n = values_.size();
    for (size_t i = 0; i < n; ++i) {
        if (values_[i] != -values_[n - 1 - i]) return false;
    }
    return true;
}

bool Alphabet::contains(int32_t v) const noexcept {
    return std::binary_search(values_.begin(), values_.end(), v);
}

std::vector<int32_t> Alphabet::within_radius(int32_t rho) const {
    if (rho < 0) return values_;
    auto lo = std::lower_bound(values_.begin(), values_.end(), -rho);
    auto hi = std::upper_bound(values_.begin(), values_.end(), rho);
    return std::vector<int32_t>(lo, hi);
}

uint32_t Alphabet::distinct_classes_mod(uint32_t m, int32_t max_radius) const {
    if (m == 0) return 0;
    std::vector<uint8_t> seen(m, 0);
    uint32_t count = 0;
    const int64_t mi = static_cast<int64_t>(m);
    for (int32_t v : values_) {
        if (max_radius >= 0 && std::abs(v) > max_radius) continue;
        int64_t r = v % mi;
        if (r < 0) r += mi;
        if (!seen[static_cast<size_t>(r)]) {
            seen[static_cast<size_t>(r)] = 1;
            ++count;
            if (count == m) break;
        }
    }
    return count;
}

bool Alphabet::is_complete_mod(uint32_t m, int32_t max_radius) const {
    return m > 0 && distinct_classes_mod(m, max_radius) == m;
}

size_t Alphabet::distinct_product_count() const {
    std::unordered_set<int64_t> prods;
    prods.reserve(values_.size() * values_.size());
    for (int32_t a : values_) {
        for (int32_t b : values_) {
            prods.insert(static_cast<int64_t>(a) * static_cast<int64_t>(b));
        }
    }
    return prods.size();
}

bool Alphabet::agrees_within(const Alphabet& other, int32_t radius) const noexcept {
    auto a = within_radius(radius);
    auto b = other.within_radius(radius);
    return a == b;
}

} // namespace ozaki
