#pragma once

#include "ozaki/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace ozaki {

// A low-precision format's integer alphabet S (Section III-A):
// all finite representable values scaled by 2^{e_S} (the least power of two
// making every value an integer).
class Alphabet {
public:
    Alphabet() = default;
    Alphabet(Format fmt, std::string name, int32_t e_S, std::vector<int32_t> values);

    static Alphabet from_format(Format fmt);
    static Alphabet custom(std::string name, int32_t e_S, std::vector<int32_t> values);

    Format format() const noexcept { return format_; }
    const std::string& name() const noexcept { return name_; }
    int32_t scale_exponent() const noexcept { return e_S_; }

    // Sorted unique integer values in S
    const std::vector<int32_t>& values() const noexcept { return values_; }
    size_t size() const noexcept { return values_.size(); }
    int32_t min_value() const noexcept { return values_.empty() ? 0 : values_.front(); }
    int32_t max_value() const noexcept { return values_.empty() ? 0 : values_.back(); }
    int32_t max_abs() const noexcept;
    bool is_symmetric() const noexcept;

    bool contains(int32_t v) const noexcept;

    // S_rho = { c in S : |c| <= rho }
    std::vector<int32_t> within_radius(int32_t rho) const;

    // Check if S (or S_rho) covers every residue class modulo m
    bool is_complete_mod(uint32_t m, int32_t max_radius = -1) const;

    // Count distinct residue classes mod m that S intersects
    uint32_t distinct_classes_mod(uint32_t m, int32_t max_radius = -1) const;

    // Count distinct products |S * S| (Section III-F, Example 4)
    size_t distinct_product_count() const;

    // Check if two alphabets have the exact same values within [-radius, radius]
    bool agrees_within(const Alphabet& other, int32_t radius) const noexcept;

private:
    Format format_ = Format::Custom;
    std::string name_;
    int32_t e_S_ = 0;
    std::vector<int32_t> values_; // strictly sorted
};

} // namespace ozaki
