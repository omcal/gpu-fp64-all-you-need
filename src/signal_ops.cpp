#include "ozaki/signal_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ozaki {

namespace {

struct I128 {
    uint64_t lo = 0;
    int64_t hi = 0;
};

inline I128 i128_add(I128 a, I128 b) noexcept {
    I128 r;
    r.lo = a.lo + b.lo;
    uint64_t carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    r.hi = a.hi + b.hi + static_cast<int64_t>(carry);
    return r;
}

inline I128 i128_sub(I128 a, I128 b) noexcept {
    I128 r;
    uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - static_cast<int64_t>(borrow);
    return r;
}

inline unsigned clz64_u(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return x == 0 ? 64u : static_cast<unsigned>(__builtin_clzll(x));
#else
    unsigned n = 0;
    if (x == 0) return 64u;
    while ((x & (uint64_t{1} << 63)) == 0) { x <<= 1; ++n; }
    return n;
#endif
}

inline int32_t ceil_log2_size(size_t n) noexcept {
    if (n <= 1) return 1;
    uint64_t v = static_cast<uint64_t>(n - 1);
    return static_cast<int32_t>(64u - clz64_u(v));
}

inline int32_t compute_i128_scale_exp(double max_abs, size_t n) noexcept {
    if (max_abs == 0.0 || !std::isfinite(max_abs)) return 0;
    int exp = 0;
    (void)std::frexp(max_abs, &exp);
    const int32_t headroom = std::min<int32_t>(30, std::max<int32_t>(1, ceil_log2_size(n) + 1));
    const int32_t elem_bits = 126 - headroom; // |x * 2^s| < 2^elem_bits, sum < 2^126
    return elem_bits - exp;
}

inline I128 double_to_i128_scaled(double x, int32_t scale_exp) noexcept {
    if (x == 0.0) return {0ULL, 0LL};
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const bool neg = (bits >> 63) != 0;
    const int32_t biased = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    uint64_t mant = bits & ((uint64_t{1} << 52) - 1ULL);
    int32_t raw_exp = 0;
    if (biased == 0) {
        raw_exp = -1074;
    } else {
        mant |= (uint64_t{1} << 52);
        raw_exp = biased - 1075;
    }

    const int32_t shift = raw_exp + scale_exp;
    uint64_t u_lo = 0, u_hi = 0;
    if (shift < 0) {
        int32_t rs = -shift;
        if (rs >= 53) return {0ULL, 0LL};
        u_lo = mant >> rs;
        u_hi = 0;
    } else if (shift < 64) {
        u_lo = mant << shift;
        u_hi = (shift == 0) ? 0ULL : (mant >> (64 - shift));
    } else if (shift < 127) {
        u_lo = 0ULL;
        u_hi = mant << (shift - 64);
    }

    if (!neg) {
        return {u_lo, static_cast<int64_t>(u_hi)};
    }
    uint64_t nlo = ~u_lo + 1ULL;
    uint64_t nhi = ~u_hi + (nlo == 0ULL ? 1ULL : 0ULL);
    return {nlo, static_cast<int64_t>(nhi)};
}

inline double i128_to_double_exact_unscale(I128 v, int32_t scale_exp) noexcept {
    if (v.lo == 0ULL && v.hi == 0LL) return 0.0;
    bool neg = (v.hi < 0);
    uint64_t u_lo = v.lo;
    uint64_t u_hi = static_cast<uint64_t>(v.hi);
    if (neg) {
        u_lo = ~u_lo + 1ULL;
        u_hi = ~u_hi + (u_lo == 0ULL ? 1ULL : 0ULL);
    }

    unsigned bits = (u_hi != 0ULL) ? (64u + (64u - clz64_u(u_hi)))
                                   : (64u - clz64_u(u_lo));
    double mag = 0.0;
    if (bits <= 53u) {
        mag = static_cast<double>(u_lo);
    } else {
        const unsigned shift = bits - 53u;
        uint64_t top53 = 0;
        bool half = false;
        bool sticky = false;
        if (shift < 64u) {
            top53 = (u_lo >> shift) | ((shift == 0) ? 0ULL : (u_hi << (64u - shift)));
            half = ((u_lo >> (shift - 1u)) & 1ULL) != 0;
            if (shift >= 2u) {
                sticky = (u_lo & ((uint64_t{1} << (shift - 1u)) - 1ULL)) != 0;
            }
        } else {
            unsigned hs = shift - 64u;
            top53 = u_hi >> hs;
            if (hs == 0u) {
                half = (u_lo >> 63) != 0;
                sticky = (u_lo & ((uint64_t{1} << 63) - 1ULL)) != 0;
            } else {
                half = ((u_hi >> (hs - 1u)) & 1ULL) != 0;
                sticky = (u_lo != 0ULL) || ((u_hi & ((uint64_t{1} << (hs - 1u)) - 1ULL)) != 0);
            }
        }
        top53 &= ((uint64_t{1} << 53) - 1ULL);
        unsigned fshift = shift;
        if (half && (sticky || (top53 & 1ULL))) {
            ++top53;
            if (top53 == (uint64_t{1} << 53)) {
                top53 >>= 1;
                ++fshift;
            }
        }
        mag = std::ldexp(static_cast<double>(top53), static_cast<int>(fshift));
    }
    double val = std::ldexp(mag, -scale_exp);
    return neg ? -val : val;
}

inline double sample_1d(const double* row, size_t len, int64_t idx, BoundaryMode boundary) noexcept {
    if (idx < 0) return (boundary == BoundaryMode::Clamp) ? row[0] : 0.0;
    if (idx >= static_cast<int64_t>(len)) {
        return (boundary == BoundaryMode::Clamp) ? row[len - 1] : 0.0;
    }
    return row[static_cast<size_t>(idx)];
}

inline double sample_2d(const double* img, size_t H, size_t W,
                        int64_t r, int64_t c, BoundaryMode boundary) noexcept {
    if (boundary == BoundaryMode::ZeroPad) {
        if (r < 0 || r >= static_cast<int64_t>(H) || c < 0 || c >= static_cast<int64_t>(W)) {
            return 0.0;
        }
        return img[static_cast<size_t>(r) * W + static_cast<size_t>(c)];
    }
    int64_t rr = std::max<int64_t>(0, std::min<int64_t>(static_cast<int64_t>(H) - 1, r));
    int64_t cc = std::max<int64_t>(0, std::min<int64_t>(static_cast<int64_t>(W) - 1, c));
    return img[static_cast<size_t>(rr) * W + static_cast<size_t>(cc)];
}

inline I128 i128_mul_u64_host(I128 a, uint64_t k) noexcept {
    I128 acc{0ULL, 0LL};
    I128 cur = a;
    uint64_t m = k;
    while (m > 0) {
        if (m & 1ULL) acc = i128_add(acc, cur);
        cur = i128_add(cur, cur);
        m >>= 1;
    }
    return acc;
}

} // namespace

Status prefix_sum_1d(
    const double* in,
    double* out,
    size_t n,
    bool inclusive,
    ScanAccuracy accuracy) {
    return batched_prefix_sum(in, out, 1, n, inclusive, accuracy);
}

Status batched_prefix_sum(
    const double* in,
    double* out,
    size_t batch,
    size_t len,
    bool inclusive,
    ScanAccuracy accuracy) {
    if (batch == 0 || len == 0) return Status::Ok;
    if (!in || !out) return Status::InvalidArgument;

    for (size_t b = 0; b < batch; ++b) {
        const double* r_in = in + b * len;
        double* r_out = out + b * len;

        if (accuracy == ScanAccuracy::StandardFp64) {
            double acc = 0.0;
            for (size_t i = 0; i < len; ++i) {
                double v = r_in[i];
                if (inclusive) {
                    acc += v;
                    r_out[i] = acc;
                } else {
                    r_out[i] = acc;
                    acc += v;
                }
            }
        } else {
            double max_abs = 0.0;
            for (size_t i = 0; i < len; ++i) max_abs = std::max(max_abs, std::fabs(r_in[i]));
            const int32_t s_exp = compute_i128_scale_exp(max_abs, len);
            I128 acc{0ULL, 0LL};
            for (size_t i = 0; i < len; ++i) {
                I128 cur = double_to_i128_scaled(r_in[i], s_exp);
                if (inclusive) {
                    acc = i128_add(acc, cur);
                    r_out[i] = i128_to_double_exact_unscale(acc, s_exp);
                } else {
                    r_out[i] = i128_to_double_exact_unscale(acc, s_exp);
                    acc = i128_add(acc, cur);
                }
            }
        }
    }
    return Status::Ok;
}

Status moving_average_1d(
    const double* in,
    double* out,
    size_t batch,
    size_t len,
    size_t radius,
    size_t guard_radius,
    bool causal,
    BoundaryMode boundary,
    ScanAccuracy accuracy) {
    if (batch == 0 || len == 0) return Status::Ok;
    if (!in || !out) return Status::InvalidArgument;
    if (guard_radius > 0 && guard_radius >= radius) return Status::InvalidArgument;

    size_t out_len = len;
    if (boundary == BoundaryMode::Valid) {
        size_t need = causal ? (radius + 1) : (2 * radius + 1);
        if (len < need) return Status::InvalidArgument;
        out_len = len - need + 1;
    }

    std::vector<double> scan_f64;
    std::vector<I128> scan_i128;
    if (accuracy == ScanAccuracy::StandardFp64) scan_f64.resize(len + 1);
    else scan_i128.resize(len + 1);

    for (size_t b = 0; b < batch; ++b) {
        const double* r_in = in + b * len;
        double* r_out = out + b * out_len;

        int32_t s_exp = 0;
        if (accuracy == ScanAccuracy::StandardFp64) {
            scan_f64[0] = 0.0;
            for (size_t i = 0; i < len; ++i) scan_f64[i + 1] = scan_f64[i] + r_in[i];
        } else {
            double max_abs = 0.0;
            for (size_t i = 0; i < len; ++i) max_abs = std::max(max_abs, std::fabs(r_in[i]));
            s_exp = compute_i128_scale_exp(max_abs, len);
            scan_i128[0] = {0ULL, 0LL};
            for (size_t i = 0; i < len; ++i) {
                scan_i128[i + 1] = i128_add(scan_i128[i], double_to_i128_scaled(r_in[i], s_exp));
            }
        }

        auto range_sum = [&](int64_t lo, int64_t hi) -> double {
            if (lo > hi) return 0.0;
            int64_t clo = std::max<int64_t>(0, lo);
            int64_t chi = std::min<int64_t>(static_cast<int64_t>(len) - 1, hi);
            int64_t left_pad = std::max<int64_t>(0, -lo);
            int64_t right_pad = std::max<int64_t>(0, hi - (static_cast<int64_t>(len) - 1));

            if (accuracy == ScanAccuracy::StandardFp64) {
                double s = (clo <= chi) ? (scan_f64[static_cast<size_t>(chi + 1)] - scan_f64[static_cast<size_t>(clo)]) : 0.0;
                if (boundary == BoundaryMode::Clamp) {
                    if (left_pad > 0) s += static_cast<double>(left_pad) * r_in[0];
                    if (right_pad > 0) s += static_cast<double>(right_pad) * r_in[len - 1];
                }
                return s;
            } else {
                I128 s = (clo <= chi)
                             ? i128_sub(scan_i128[static_cast<size_t>(chi + 1)], scan_i128[static_cast<size_t>(clo)])
                             : I128{0ULL, 0LL};
                if (boundary == BoundaryMode::Clamp) {
                    if (left_pad > 0) {
                        I128 e0 = double_to_i128_scaled(r_in[0], s_exp);
                        for (int64_t p = 0; p < left_pad; ++p) s = i128_add(s, e0);
                    }
                    if (right_pad > 0) {
                        I128 e1 = double_to_i128_scaled(r_in[len - 1], s_exp);
                        for (int64_t p = 0; p < right_pad; ++p) s = i128_add(s, e1);
                    }
                }
                return i128_to_double_exact_unscale(s, s_exp);
            }
        };

        auto range_sum_i128 = [&](int64_t lo, int64_t hi) -> I128 {
            if (lo > hi) return {0ULL, 0LL};
            int64_t clo = std::max<int64_t>(0, lo);
            int64_t chi = std::min<int64_t>(static_cast<int64_t>(len) - 1, hi);
            I128 s = (clo <= chi)
                         ? i128_sub(scan_i128[static_cast<size_t>(chi + 1)], scan_i128[static_cast<size_t>(clo)])
                         : I128{0ULL, 0LL};
            if (boundary == BoundaryMode::Clamp) {
                int64_t left_pad = std::max<int64_t>(0, -lo);
                int64_t right_pad = std::max<int64_t>(0, hi - (static_cast<int64_t>(len) - 1));
                if (left_pad > 0) {
                    I128 e0 = double_to_i128_scaled(r_in[0], s_exp);
                    for (int64_t p = 0; p < left_pad; ++p) s = i128_add(s, e0);
                }
                if (right_pad > 0) {
                    I128 e1 = double_to_i128_scaled(r_in[len - 1], s_exp);
                    for (int64_t p = 0; p < right_pad; ++p) s = i128_add(s, e1);
                }
            }
            return s;
        };

        for (size_t oi = 0; oi < out_len; ++oi) {
            int64_t center = static_cast<int64_t>(oi) +
                             ((boundary == BoundaryMode::Valid) ? static_cast<int64_t>(radius) : 0);
            int64_t lo = center - static_cast<int64_t>(radius);
            int64_t hi = causal ? center : (center + static_cast<int64_t>(radius));

            int64_t glo = 1, ghi = 0;
            if (guard_radius > 0) {
                if (causal) {
                    glo = center - static_cast<int64_t>(guard_radius) + 1;
                    ghi = center;
                } else {
                    glo = center - static_cast<int64_t>(guard_radius);
                    ghi = center + static_cast<int64_t>(guard_radius);
                }
            }

            // Active sample count for normalization
            auto active_count = [&](int64_t a, int64_t c) -> int64_t {
                if (a > c) return 0;
                if (boundary == BoundaryMode::ZeroPad) {
                    int64_t ca = std::max<int64_t>(0, a);
                    int64_t cc = std::min<int64_t>(static_cast<int64_t>(len) - 1, c);
                    return (ca <= cc) ? (cc - ca + 1) : 0;
                }
                return c - a + 1;
            };
            int64_t count = active_count(lo, hi) - active_count(glo, ghi);
            if (count <= 0) {
                r_out[oi] = 0.0;
                continue;
            }

            if (accuracy == ScanAccuracy::StandardFp64) {
                double s = range_sum(lo, hi) - range_sum(glo, ghi);
                r_out[oi] = s / static_cast<double>(count);
            } else {
                // Subtract guard sum IN 128-BIT INTEGER BEFORE rounding to FP64!
                I128 s = i128_sub(range_sum_i128(lo, hi), range_sum_i128(glo, ghi));
                r_out[oi] = i128_to_double_exact_unscale(s, s_exp) / static_cast<double>(count);
            }
        }
    }
    return Status::Ok;
}

Status batched_prefix_sum_2d(
    const double* in,
    double* out,
    size_t batch,
    size_t H,
    size_t W,
    ScanAccuracy accuracy) {
    if (batch == 0 || H == 0 || W == 0) return Status::Ok;
    if (!in || !out) return Status::InvalidArgument;

    const size_t plane = H * W;
    std::vector<I128> sat_i128;
    std::vector<double> sat_f64;
    if (accuracy == ScanAccuracy::Exact128) sat_i128.resize((H + 1) * (W + 1));
    else sat_f64.resize((H + 1) * (W + 1));

    for (size_t b = 0; b < batch; ++b) {
        const double* p_in = in + b * plane;
        double* p_out = out + b * plane;

        if (accuracy == ScanAccuracy::StandardFp64) {
            std::fill(sat_f64.begin(), sat_f64.end(), 0.0);
            for (size_t y = 0; y < H; ++y) {
                double row_acc = 0.0;
                for (size_t x = 0; x < W; ++x) {
                    row_acc += p_in[y * W + x];
                    double val = sat_f64[y * (W + 1) + (x + 1)] + row_acc;
                    sat_f64[(y + 1) * (W + 1) + (x + 1)] = val;
                    p_out[y * W + x] = val;
                }
            }
        } else {
            double max_abs = 0.0;
            for (size_t i = 0; i < plane; ++i) max_abs = std::max(max_abs, std::fabs(p_in[i]));
            const int32_t s_exp = compute_i128_scale_exp(max_abs, plane);
            std::fill(sat_i128.begin(), sat_i128.end(), I128{0ULL, 0LL});
            for (size_t y = 0; y < H; ++y) {
                I128 row_acc{0ULL, 0LL};
                for (size_t x = 0; x < W; ++x) {
                    row_acc = i128_add(row_acc, double_to_i128_scaled(p_in[y * W + x], s_exp));
                    I128 val = i128_add(sat_i128[y * (W + 1) + (x + 1)], row_acc);
                    sat_i128[(y + 1) * (W + 1) + (x + 1)] = val;
                    p_out[y * W + x] = i128_to_double_exact_unscale(val, s_exp);
                }
            }
        }
    }
    return Status::Ok;
}

Status moving_average_2d(
    const double* in,
    double* out,
    size_t batch,
    size_t H,
    size_t W,
    size_t radius_y,
    size_t radius_x,
    int guard_y,
    int guard_x,
    BoundaryMode boundary,
    ScanAccuracy accuracy) {
    if (batch == 0 || H == 0 || W == 0) return Status::Ok;
    if (!in || !out) return Status::InvalidArgument;

    const bool has_guard = (guard_y >= 0 || guard_x >= 0);
    const int64_t gy = has_guard ? std::max<int64_t>(0, guard_y) : -1;
    const int64_t gx = has_guard ? std::max<int64_t>(0, guard_x) : -1;
    if (has_guard) {
        if (gy > static_cast<int64_t>(radius_y) || gx > static_cast<int64_t>(radius_x)) {
            return Status::InvalidArgument;
        }
        if (gy == static_cast<int64_t>(radius_y) && gx == static_cast<int64_t>(radius_x)) {
            return Status::InvalidArgument;
        }
    }

    size_t outH = H, outW = W;
    if (boundary == BoundaryMode::Valid) {
        if (H < 2 * radius_y + 1 || W < 2 * radius_x + 1) return Status::InvalidArgument;
        outH = H - 2 * radius_y;
        outW = W - 2 * radius_x;
    }

    const size_t plane_in = H * W;
    const size_t plane_out = outH * outW;
    const size_t Wp = W + 1;
    std::vector<I128> sat_i128;
    std::vector<double> sat_f64;
    if (accuracy == ScanAccuracy::Exact128) sat_i128.resize((H + 1) * Wp);
    else sat_f64.resize((H + 1) * Wp);

    for (size_t b = 0; b < batch; ++b) {
        const double* p_in = in + b * plane_in;
        double* p_out = out + b * plane_out;
        int32_t s_exp = 0;

        if (accuracy == ScanAccuracy::StandardFp64) {
            std::fill(sat_f64.begin(), sat_f64.end(), 0.0);
            for (size_t y = 0; y < H; ++y) {
                double row_acc = 0.0;
                for (size_t x = 0; x < W; ++x) {
                    row_acc += p_in[y * W + x];
                    sat_f64[(y + 1) * Wp + (x + 1)] = sat_f64[y * Wp + (x + 1)] + row_acc;
                }
            }
        } else {
            double max_abs = 0.0;
            for (size_t i = 0; i < plane_in; ++i) max_abs = std::max(max_abs, std::fabs(p_in[i]));
            const size_t scale_cap = std::max<size_t>(
                plane_in, static_cast<size_t>((2 * radius_y + 1) * (2 * radius_x + 1)));
            s_exp = compute_i128_scale_exp(max_abs, scale_cap);
            std::fill(sat_i128.begin(), sat_i128.end(), I128{0ULL, 0LL});
            for (size_t y = 0; y < H; ++y) {
                I128 row_acc{0ULL, 0LL};
                for (size_t x = 0; x < W; ++x) {
                    row_acc = i128_add(row_acc, double_to_i128_scaled(p_in[y * W + x], s_exp));
                    sat_i128[(y + 1) * Wp + (x + 1)] = i128_add(sat_i128[y * Wp + (x + 1)], row_acc);
                }
            }
        }

        auto sat_rect_f64 = [&](int64_t r0, int64_t r1, int64_t c0, int64_t c1) -> double {
            if (r0 > r1 || c0 > c1) return 0.0;
            return sat_f64[(r1 + 1) * Wp + (c1 + 1)]
                 - sat_f64[r0 * Wp + (c1 + 1)]
                 - sat_f64[(r1 + 1) * Wp + c0]
                 + sat_f64[r0 * Wp + c0];
        };

        auto sat_rect_i128 = [&](int64_t r0, int64_t r1, int64_t c0, int64_t c1) -> I128 {
            if (r0 > r1 || c0 > c1) return {0ULL, 0LL};
            I128 a = i128_add(sat_i128[(r1 + 1) * Wp + (c1 + 1)], sat_i128[r0 * Wp + c0]);
            I128 d = i128_add(sat_i128[r0 * Wp + (c1 + 1)], sat_i128[(r1 + 1) * Wp + c0]);
            return i128_sub(a, d);
        };

        auto box_sum_f64 = [&](int64_t r0, int64_t r1, int64_t c0, int64_t c1) -> double {
            if (r0 > r1 || c0 > c1) return 0.0;
            int64_t cr0 = std::max<int64_t>(0, r0);
            int64_t cr1 = std::min<int64_t>(static_cast<int64_t>(H) - 1, r1);
            int64_t cc0 = std::max<int64_t>(0, c0);
            int64_t cc1 = std::min<int64_t>(static_cast<int64_t>(W) - 1, c1);
            double s = sat_rect_f64(cr0, cr1, cc0, cc1);
            if (boundary == BoundaryMode::Clamp) {
                int64_t tp = std::max<int64_t>(0, -r0);
                int64_t bp = std::max<int64_t>(0, r1 - (static_cast<int64_t>(H) - 1));
                int64_t lp = std::max<int64_t>(0, -c0);
                int64_t rp = std::max<int64_t>(0, c1 - (static_cast<int64_t>(W) - 1));
                if (tp > 0) s += static_cast<double>(tp) * sat_rect_f64(0, 0, cc0, cc1);
                if (bp > 0) s += static_cast<double>(bp) * sat_rect_f64(H - 1, H - 1, cc0, cc1);
                if (lp > 0) s += static_cast<double>(lp) * sat_rect_f64(cr0, cr1, 0, 0);
                if (rp > 0) s += static_cast<double>(rp) * sat_rect_f64(cr0, cr1, W - 1, W - 1);
                if (tp > 0 && lp > 0) s += static_cast<double>(tp * lp) * p_in[0];
                if (tp > 0 && rp > 0) s += static_cast<double>(tp * rp) * p_in[W - 1];
                if (bp > 0 && lp > 0) s += static_cast<double>(bp * lp) * p_in[(H - 1) * W];
                if (bp > 0 && rp > 0) s += static_cast<double>(bp * rp) * p_in[H * W - 1];
            }
            return s;
        };

        auto box_sum_i128 = [&](int64_t r0, int64_t r1, int64_t c0, int64_t c1) -> I128 {
            if (r0 > r1 || c0 > c1) return {0ULL, 0LL};
            int64_t cr0 = std::max<int64_t>(0, r0);
            int64_t cr1 = std::min<int64_t>(static_cast<int64_t>(H) - 1, r1);
            int64_t cc0 = std::max<int64_t>(0, c0);
            int64_t cc1 = std::min<int64_t>(static_cast<int64_t>(W) - 1, c1);
            I128 s = sat_rect_i128(cr0, cr1, cc0, cc1);
            if (boundary == BoundaryMode::Clamp) {
                int64_t tp = std::max<int64_t>(0, -r0);
                int64_t bp = std::max<int64_t>(0, r1 - (static_cast<int64_t>(H) - 1));
                int64_t lp = std::max<int64_t>(0, -c0);
                int64_t rp = std::max<int64_t>(0, c1 - (static_cast<int64_t>(W) - 1));
                if (tp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(0, 0, cc0, cc1), static_cast<uint64_t>(tp)));
                if (bp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(H - 1, H - 1, cc0, cc1), static_cast<uint64_t>(bp)));
                if (lp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(cr0, cr1, 0, 0), static_cast<uint64_t>(lp)));
                if (rp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(cr0, cr1, W - 1, W - 1), static_cast<uint64_t>(rp)));
                if (tp > 0 && lp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(0, 0, 0, 0), static_cast<uint64_t>(tp * lp)));
                if (tp > 0 && rp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(0, 0, W - 1, W - 1), static_cast<uint64_t>(tp * rp)));
                if (bp > 0 && lp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(H - 1, H - 1, 0, 0), static_cast<uint64_t>(bp * lp)));
                if (bp > 0 && rp > 0) s = i128_add(s, i128_mul_u64_host(sat_rect_i128(H - 1, H - 1, W - 1, W - 1), static_cast<uint64_t>(bp * rp)));
            }
            return s;
        };

        auto box_count = [&](int64_t r0, int64_t r1, int64_t c0, int64_t c1) -> int64_t {
            if (r0 > r1 || c0 > c1) return 0;
            if (boundary == BoundaryMode::ZeroPad) {
                int64_t cr0 = std::max<int64_t>(0, r0);
                int64_t cr1 = std::min<int64_t>(static_cast<int64_t>(H) - 1, r1);
                int64_t cc0 = std::max<int64_t>(0, c0);
                int64_t cc1 = std::min<int64_t>(static_cast<int64_t>(W) - 1, c1);
                return (cr0 <= cr1 && cc0 <= cc1) ? ((cr1 - cr0 + 1) * (cc1 - cc0 + 1)) : 0;
            }
            return (r1 - r0 + 1) * (c1 - c0 + 1);
        };

        for (size_t oy = 0; oy < outH; ++oy) {
            int64_t cy = static_cast<int64_t>(oy) + ((boundary == BoundaryMode::Valid) ? static_cast<int64_t>(radius_y) : 0);
            int64_t r0 = cy - static_cast<int64_t>(radius_y);
            int64_t r1 = cy + static_cast<int64_t>(radius_y);
            int64_t gr0 = has_guard ? (cy - gy) : 1;
            int64_t gr1 = has_guard ? (cy + gy) : 0;

            for (size_t ox = 0; ox < outW; ++ox) {
                int64_t cx = static_cast<int64_t>(ox) + ((boundary == BoundaryMode::Valid) ? static_cast<int64_t>(radius_x) : 0);
                int64_t c0 = cx - static_cast<int64_t>(radius_x);
                int64_t c1 = cx + static_cast<int64_t>(radius_x);
                int64_t gc0 = has_guard ? (cx - gx) : 1;
                int64_t gc1 = has_guard ? (cx + gx) : 0;

                int64_t cnt = box_count(r0, r1, c0, c1) - box_count(gr0, gr1, gc0, gc1);
                if (cnt <= 0) {
                    p_out[oy * outW + ox] = 0.0;
                    continue;
                }
                if (accuracy == ScanAccuracy::StandardFp64) {
                    double net = box_sum_f64(r0, r1, c0, c1) - box_sum_f64(gr0, gr1, gc0, gc1);
                    p_out[oy * outW + ox] = net / static_cast<double>(cnt);
                } else {
                    I128 net = i128_sub(box_sum_i128(r0, r1, c0, c1), box_sum_i128(gr0, gr1, gc0, gc1));
                    p_out[oy * outW + ox] = i128_to_double_exact_unscale(net, s_exp) / static_cast<double>(cnt);
                }
            }
        }
    }
    return Status::Ok;
}

Status stencil_1d(
    const double* in,
    double* out,
    size_t batch,
    size_t len,
    const double* weights,
    size_t kernel_size,
    BoundaryMode boundary) {
    if (batch == 0 || len == 0) return Status::Ok;
    if (!in || !out || !weights || kernel_size == 0 || (kernel_size % 2) == 0) {
        return Status::InvalidArgument;
    }
    const int64_t R = static_cast<int64_t>(kernel_size / 2);
    size_t out_len = len;
    if (boundary == BoundaryMode::Valid) {
        if (len < kernel_size) return Status::InvalidArgument;
        out_len = len - kernel_size + 1;
    }

    for (size_t b = 0; b < batch; ++b) {
        const double* r_in = in + b * len;
        double* r_out = out + b * out_len;
        for (size_t oi = 0; oi < out_len; ++oi) {
            int64_t center = static_cast<int64_t>(oi) + ((boundary == BoundaryMode::Valid) ? R : 0);
            double acc = 0.0;
            for (int64_t k = -R; k <= R; ++k) {
                acc += sample_1d(r_in, len, center + k, boundary) * weights[static_cast<size_t>(k + R)];
            }
            r_out[oi] = acc;
        }
    }
    return Status::Ok;
}

Status stencil_2d(
    const double* in,
    double* out,
    size_t H,
    size_t W,
    const double* weights,
    size_t kH,
    size_t kW,
    BoundaryMode boundary) {
    if (H == 0 || W == 0) return Status::Ok;
    if (!in || !out || !weights || kH == 0 || kW == 0 || (kH % 2) == 0 || (kW % 2) == 0) {
        return Status::InvalidArgument;
    }
    const int64_t Rh = static_cast<int64_t>(kH / 2);
    const int64_t Rw = static_cast<int64_t>(kW / 2);
    size_t outH = H, outW = W;
    if (boundary == BoundaryMode::Valid) {
        if (H < kH || W < kW) return Status::InvalidArgument;
        outH = H - kH + 1;
        outW = W - kW + 1;
    }

    for (size_t orow = 0; orow < outH; ++orow) {
        int64_t r = static_cast<int64_t>(orow) + ((boundary == BoundaryMode::Valid) ? Rh : 0);
        for (size_t ocol = 0; ocol < outW; ++ocol) {
            int64_t c = static_cast<int64_t>(ocol) + ((boundary == BoundaryMode::Valid) ? Rw : 0);
            double acc = 0.0;
            for (int64_t dr = -Rh; dr <= Rh; ++dr) {
                for (int64_t dc = -Rw; dc <= Rw; ++dc) {
                    acc += sample_2d(in, H, W, r + dr, c + dc, boundary) *
                           weights[static_cast<size_t>(dr + Rh) * kW + static_cast<size_t>(dc + Rw)];
                }
            }
            out[orow * outW + ocol] = acc;
        }
    }
    return Status::Ok;
}

} // namespace ozaki
