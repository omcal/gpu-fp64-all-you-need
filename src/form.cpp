#include "ozaki/form.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <tuple>

namespace ozaki {

namespace {

inline uint32_t mod_pos(int64_t x, uint32_t m) noexcept {
    int64_t r = x % static_cast<int64_t>(m);
    if (r < 0) r += static_cast<int64_t>(m);
    return static_cast<uint32_t>(r);
}

inline int64_t pow_i64(int64_t base, uint32_t exp) noexcept {
    int64_t res = 1;
    for (uint32_t i = 0; i < exp; ++i) res *= base;
    return res;
}

inline uint64_t pow_mod_u64(uint64_t base, uint32_t exp, uint64_t m) noexcept {
    uint64_t res = 1 % m;
    uint64_t b = base % m;
    while (exp > 0) {
        if (exp & 1u) res = (res * b) % m;
        b = (b * b) % m;
        exp >>= 1;
    }
    return res;
}

} // namespace

int32_t Form::channel_radius() const noexcept {
    int32_t r = 0;
    for (int32_t x : rho_a) r = std::max(r, x);
    for (int32_t x : rho_b) r = std::max(r, x);
    return r;
}

void Form::finalize_metadata() {
    const uint32_t r = rank();
    rho_a.assign(r, 0);
    rho_b.assign(r, 0);
    for (uint32_t k = 0; k < r; ++k) {
        int32_t ma = 0, mb = 0;
        for (int32_t v : alpha[k]) ma = std::max(ma, std::abs(v));
        for (int32_t v : beta[k]) mb = std::max(mb, std::abs(v));
        rho_a[k] = ma;
        rho_b[k] = mb;
    }

    // Deduplicate alpha planes and beta planes (Section V-A step 2)
    unique_alpha_planes.clear();
    unique_beta_planes.clear();
    a_plane_id.assign(r, 0);
    b_plane_id.assign(r, 0);

    for (uint32_t k = 0; k < r; ++k) {
        uint32_t aid = static_cast<uint32_t>(unique_alpha_planes.size());
        for (uint32_t u = 0; u < unique_alpha_planes.size(); ++u) {
            if (unique_alpha_planes[u] == alpha[k]) {
                aid = u;
                break;
            }
        }
        if (aid == unique_alpha_planes.size()) {
            unique_alpha_planes.push_back(alpha[k]);
        }
        a_plane_id[k] = aid;

        uint32_t bid = static_cast<uint32_t>(unique_beta_planes.size());
        for (uint32_t u = 0; u < unique_beta_planes.size(); ++u) {
            if (unique_beta_planes[u] == beta[k]) {
                bid = u;
                break;
            }
        }
        if (bid == unique_beta_planes.size()) {
            unique_beta_planes.push_back(beta[k]);
        }
        b_plane_id[k] = bid;
    }

    // Default accumulators if not provided: one per GEMM
    if (accumulators.empty() && r > 0) {
        accumulators.reserve(r);
        for (uint32_t k = 0; k < r; ++k) {
            accumulators.push_back(AccumulatorGroup{{k}, lambda[k]});
        }
    }
}

bool Form::verify_exact(const Alphabet& alphabet) const {
    if (modulus < 2) return false;
    const uint32_t r = rank();
    if (r == 0 || alpha.size() != r || beta.size() != r) return false;

    // Verify table sizes and membership in S
    for (uint32_t k = 0; k < r; ++k) {
        if (alpha[k].size() != modulus || beta[k].size() != modulus) return false;
        for (uint32_t t = 0; t < modulus; ++t) {
            if (!alphabet.contains(alpha[k][t])) return false;
            if (!alphabet.contains(beta[k][t])) return false;
        }
    }

    // Verify accumulators partition [0, r) with matching weights
    std::vector<uint8_t> covered(r, 0);
    for (const auto& grp : accumulators) {
        if (grp.gemm_indices.empty()) return false;
        for (uint32_t idx : grp.gemm_indices) {
            if (idx >= r || covered[idx]) return false;
            if (lambda[idx] != grp.weight) return false;
            covered[idx] = 1;
        }
    }
    for (uint8_t c : covered) {
        if (!c) return false;
    }

    // Reduce weights modulo m once
    std::vector<int64_t> w_mod(r);
    for (uint32_t k = 0; k < r; ++k) {
        w_mod[k] = static_cast<int64_t>(mod_pos(lambda[k], modulus));
    }

    // Exhaustively verify Eq. (3) over all t, u in [0, m)
    const int64_t mi = static_cast<int64_t>(modulus);
    for (uint32_t t = 0; t < modulus; ++t) {
        for (uint32_t u = 0; u < modulus; ++u) {
            int64_t sum = 0;
            for (uint32_t k = 0; k < r; ++k) {
                int64_t prod = static_cast<int64_t>(alpha[k][t]) * static_cast<int64_t>(beta[k][u]);
                prod %= mi;
                if (prod < 0) prod += mi;
                sum += (w_mod[k] * prod) % mi;
            }
            uint32_t lhs = mod_pos(sum, modulus);
            uint32_t rhs = static_cast<uint32_t>((static_cast<uint64_t>(t) * u) % modulus);
            if (lhs != rhs) return false;
        }
    }
    return true;
}

std::optional<Form> build_one_limb_form(
    const Alphabet& alphabet,
    uint32_t m,
    int32_t max_radius) {
    if (m < 2) return std::nullopt;
    auto vals = alphabet.within_radius(max_radius);
    if (vals.size() < m) return std::nullopt;

    std::vector<int32_t> table(m, 0);
    std::vector<uint8_t> seen(m, 0);
    uint32_t covered = 0;

    // Sort by |v| ascending (tie-break: prefer smaller absolute value, then positive)
    std::sort(vals.begin(), vals.end(), [](int32_t a, int32_t b) {
        int32_t aa = std::abs(a), ab = std::abs(b);
        if (aa != ab) return aa < ab;
        return a > b; // +x before -x
    });

    for (int32_t v : vals) {
        uint32_t r = mod_pos(v, m);
        if (!seen[r]) {
            seen[r] = 1;
            table[r] = v;
            ++covered;
            if (covered == m) break;
        }
    }
    if (covered < m) return std::nullopt;

    Form f;
    f.modulus = m;
    f.kind = FormKind::OneLimb;
    f.base = 0;
    f.num_limbs = 1;
    f.grouping = SchoolbookGrouping::PerGemm;
    f.alpha = {table};
    f.beta = {table};
    f.lambda = {1};
    f.accumulators = {AccumulatorGroup{{0}, 1}};
    f.finalize_metadata();
    return f;
}

std::optional<Form> build_schoolbook_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    uint32_t num_limbs,
    SchoolbookGrouping grouping,
    const std::vector<int32_t>& limb_radii) {
    if (m < 2 || num_limbs < 1 || num_limbs > 3) return std::nullopt;
    if (num_limbs == 1) {
        int32_t r0 = limb_radii.empty() ? -1 : limb_radii[0];
        return build_one_limb_form(alphabet, m, r0);
    }
    if (base < 2) return std::nullopt;

    std::vector<std::vector<int32_t>> S_limb(num_limbs);
    for (uint32_t i = 0; i < num_limbs; ++i) {
        int32_t rad = (i < limb_radii.size()) ? limb_radii[i] : -1;
        S_limb[i] = alphabet.within_radius(rad);
        if (S_limb[i].empty()) return std::nullopt;
    }

    std::vector<std::vector<int32_t>> limbs(num_limbs, std::vector<int32_t>(m, 0));
    std::vector<int32_t> best_rad(m, std::numeric_limits<int32_t>::max());
    uint32_t covered = 0;

    if (num_limbs == 2) {
        // Minimize max(|c0|, |c1|) for each residue class
        for (int32_t c0 : S_limb[0]) {
            int32_t a0 = std::abs(c0);
            for (int32_t c1 : S_limb[1]) {
                int32_t rad = std::max(a0, std::abs(c1));
                uint32_t r = mod_pos(static_cast<int64_t>(c0) + static_cast<int64_t>(base) * c1, m);
                if (best_rad[r] == std::numeric_limits<int32_t>::max()) ++covered;
                if (rad < best_rad[r]) {
                    best_rad[r] = rad;
                    limbs[0][r] = c0;
                    limbs[1][r] = c1;
                }
            }
        }
    } else { // num_limbs == 3
        const int64_t b1 = static_cast<int64_t>(base);
        const int64_t b2 = static_cast<int64_t>(pow_mod_u64(base, 2, m));
        for (int32_t c0 : S_limb[0]) {
            int32_t a0 = std::abs(c0);
            for (int32_t c1 : S_limb[1]) {
                int32_t a01 = std::max(a0, std::abs(c1));
                int64_t partial = static_cast<int64_t>(c0) + b1 * c1;
                for (int32_t c2 : S_limb[2]) {
                    int32_t rad = std::max(a01, std::abs(c2));
                    uint32_t r = mod_pos(partial + b2 * c2, m);
                    if (best_rad[r] == std::numeric_limits<int32_t>::max()) ++covered;
                    if (rad < best_rad[r]) {
                        best_rad[r] = rad;
                        limbs[0][r] = c0;
                        limbs[1][r] = c1;
                        limbs[2][r] = c2;
                    }
                }
            }
        }
    }

    if (covered < m) return std::nullopt;

    Form f;
    f.modulus = m;
    f.kind = FormKind::Schoolbook;
    f.base = base;
    f.num_limbs = num_limbs;
    f.grouping = grouping;

    const uint32_t max_g = 2 * num_limbs - 2;
    for (uint32_t g = 0; g <= max_g; ++g) {
        // Paper Eq. (5): once m divides b^g, this group and all heavier groups vanish mod m!
        if (pow_mod_u64(base, g, m) == 0) {
            break;
        }
        int64_t weight = pow_i64(static_cast<int64_t>(base), g);
        std::vector<uint32_t> group_indices;
        for (uint32_t i = 0; i < num_limbs; ++i) {
            if (g >= i && (g - i) < num_limbs) {
                uint32_t j = g - i;
                uint32_t gemm_idx = static_cast<uint32_t>(f.lambda.size());
                f.alpha.push_back(limbs[i]);
                f.beta.push_back(limbs[j]);
                f.lambda.push_back(weight);
                group_indices.push_back(gemm_idx);
            }
        }
        if (grouping == SchoolbookGrouping::PerGroup) {
            f.accumulators.push_back(AccumulatorGroup{std::move(group_indices), weight});
        } else {
            for (uint32_t idx : group_indices) {
                f.accumulators.push_back(AccumulatorGroup{{idx}, weight});
            }
        }
    }

    if (f.lambda.empty()) return std::nullopt;
    f.finalize_metadata();
    return f;
}

std::optional<Form> build_toom2_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    int32_t max_radius) {
    if (m < 2 || base < 2) return std::nullopt;
    auto S_r = alphabet.within_radius(max_radius);
    if (S_r.empty()) return std::nullopt;

    std::vector<int32_t> p0(m, 0), p1(m, 0), p2(m, 0);
    std::vector<int32_t> best_rad(m, std::numeric_limits<int32_t>::max());
    uint32_t covered = 0;

    for (int32_t c0 : S_r) {
        int32_t a0 = std::abs(c0);
        for (int32_t c1 : S_r) {
            int32_t sum = c0 + c1;
            if ((max_radius >= 0 && std::abs(sum) > max_radius) || !alphabet.contains(sum)) {
                continue;
            }
            int32_t rad = std::max({a0, std::abs(c1), std::abs(sum)});
            uint32_t r = mod_pos(static_cast<int64_t>(c0) + static_cast<int64_t>(base) * c1, m);
            if (best_rad[r] == std::numeric_limits<int32_t>::max()) ++covered;
            if (rad < best_rad[r]) {
                best_rad[r] = rad;
                p0[r] = c0;
                p1[r] = sum;
                p2[r] = c1;
            }
        }
    }
    if (covered < m) return std::nullopt;

    const int64_t b = static_cast<int64_t>(base);
    Form f;
    f.modulus = m;
    f.kind = FormKind::Toom2;
    f.base = base;
    f.num_limbs = 2;
    f.grouping = SchoolbookGrouping::PerGemm;
    f.alpha = {p0, p1, p2};
    f.beta = {p0, p1, p2};
    // Points {0, 1, inf}: T0 = W0, T2 = W2, T1 = W1 - W0 - W2
    // T0 + b*T1 + b^2*T2 = (1 - b)*W0 + b*W1 + (b^2 - b)*W2
    f.lambda = {1 - b, b, b * b - b};
    f.accumulators = {
        AccumulatorGroup{{0}, f.lambda[0]},
        AccumulatorGroup{{1}, f.lambda[1]},
        AccumulatorGroup{{2}, f.lambda[2]}
    };
    f.finalize_metadata();
    return f;
}

std::optional<Form> build_toom3_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    int32_t max_radius) {
    if (m < 2 || base < 2) return std::nullopt;
    auto S_r = alphabet.within_radius(max_radius);
    if (S_r.empty()) return std::nullopt;

    auto in_Sr = [&](int32_t v) noexcept -> bool {
        if (max_radius >= 0 && std::abs(v) > max_radius) return false;
        return alphabet.contains(v);
    };

    std::array<std::vector<int32_t>, 5> planes;
    for (auto& pl : planes) pl.assign(m, 0);
    std::vector<int32_t> best_rad(m, std::numeric_limits<int32_t>::max());
    uint32_t covered = 0;

    const int64_t b1 = static_cast<int64_t>(base);
    const int64_t b2 = static_cast<int64_t>(pow_mod_u64(base, 2, m));

    for (int32_t c0 : S_r) {
        int32_t a0 = std::abs(c0);
        for (int32_t c1 : S_r) {
            int32_t a01 = std::max(a0, std::abs(c1));
            int64_t partial = static_cast<int64_t>(c0) + b1 * c1;
            for (int32_t c2 : S_r) {
                int32_t v1 = c0 + c1 + c2;       // x = 1
                if (!in_Sr(v1)) continue;
                int32_t v2 = c0 - c1 + c2;       // x = -1
                if (!in_Sr(v2)) continue;
                int32_t v3 = c0 + 2 * c1 + 4 * c2; // x = 2
                if (!in_Sr(v3)) continue;

                int32_t rad = std::max({a01, std::abs(c2), std::abs(v1), std::abs(v2), std::abs(v3)});
                uint32_t r = mod_pos(partial + b2 * c2, m);
                if (best_rad[r] == std::numeric_limits<int32_t>::max()) ++covered;
                if (rad < best_rad[r]) {
                    best_rad[r] = rad;
                    planes[0][r] = c0;
                    planes[1][r] = v1;
                    planes[2][r] = v2;
                    planes[3][r] = v3;
                    planes[4][r] = c2;
                }
            }
        }
    }
    if (covered < m) return std::nullopt;

    // Exact integer Lagrange interpolation weights over Z for points {0, 1, -1, 2, inf}:
    const int64_t b = static_cast<int64_t>(base);
    const int64_t w0   = ((b - 1) * (b + 1) * (b - 2)) / 2;
    const int64_t w1   = -(b * (b + 1) * (b - 2)) / 2;
    const int64_t wm1  = -(b * (b - 1) * (b - 2)) / 6;
    const int64_t w2   = (b * (b - 1) * (b + 1)) / 6;
    const int64_t winf = b * (b - 1) * (b + 1) * (b - 2);

    Form f;
    f.modulus = m;
    f.kind = FormKind::Toom3;
    f.base = base;
    f.num_limbs = 3;
    f.grouping = SchoolbookGrouping::PerGemm;
    f.alpha = {planes[0], planes[1], planes[2], planes[3], planes[4]};
    f.beta = f.alpha;
    f.lambda = {w0, w1, wm1, w2, winf};
    for (uint32_t k = 0; k < 5; ++k) {
        f.accumulators.push_back(AccumulatorGroup{{k}, f.lambda[k]});
    }
    f.finalize_metadata();
    return f;
}

std::optional<Form> build_subset3_form(
    const Alphabet& alphabet,
    uint32_t m,
    uint32_t base,
    uint32_t variant,
    int32_t max_radius) {
    if (m < 2 || base < 2 || variant > 3) return std::nullopt;
    auto S_r = alphabet.within_radius(max_radius);
    if (S_r.empty()) return std::nullopt;

    auto in_Sr = [&](int32_t v) noexcept -> bool {
        if (max_radius >= 0 && std::abs(v) > max_radius) return false;
        return alphabet.contains(v);
    };

    // 4 multi-1 vectors:
    // v01=(1,1,0), v02=(1,0,1), v12=(0,1,1), v012=(1,1,1)
    static constexpr int kMulti[4][3][3] = {
        {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}, // variant 0
        {{1, 1, 0}, {1, 0, 1}, {1, 1, 1}}, // variant 1
        {{1, 1, 0}, {0, 1, 1}, {1, 1, 1}}, // variant 2
        {{1, 0, 1}, {0, 1, 1}, {1, 1, 1}}  // variant 3
    };

    std::array<std::vector<int32_t>, 6> planes;
    for (auto& pl : planes) pl.assign(m, 0);
    std::vector<int32_t> best_rad(m, std::numeric_limits<int32_t>::max());
    uint32_t covered = 0;

    const int64_t b1 = static_cast<int64_t>(base);
    const int64_t b2 = static_cast<int64_t>(pow_mod_u64(base, 2, m));

    for (int32_t c0 : S_r) {
        int32_t a0 = std::abs(c0);
        for (int32_t c1 : S_r) {
            int32_t a01 = std::max(a0, std::abs(c1));
            int64_t partial = static_cast<int64_t>(c0) + b1 * c1;
            for (int32_t c2 : S_r) {
                int32_t m0 = kMulti[variant][0][0] * c0 + kMulti[variant][0][1] * c1 + kMulti[variant][0][2] * c2;
                if (!in_Sr(m0)) continue;
                int32_t m1 = kMulti[variant][1][0] * c0 + kMulti[variant][1][1] * c1 + kMulti[variant][1][2] * c2;
                if (!in_Sr(m1)) continue;
                int32_t m2 = kMulti[variant][2][0] * c0 + kMulti[variant][2][1] * c1 + kMulti[variant][2][2] * c2;
                if (!in_Sr(m2)) continue;

                int32_t rad = std::max({a01, std::abs(c2), std::abs(m0), std::abs(m1), std::abs(m2)});
                uint32_t r = mod_pos(partial + b2 * c2, m);
                if (best_rad[r] == std::numeric_limits<int32_t>::max()) ++covered;
                if (rad < best_rad[r]) {
                    best_rad[r] = rad;
                    planes[0][r] = c0;
                    planes[1][r] = c1;
                    planes[2][r] = c2;
                    planes[3][r] = m0;
                    planes[4][r] = m1;
                    planes[5][r] = m2;
                }
            }
        }
    }
    if (covered < m) return std::nullopt;

    const int64_t b = static_cast<int64_t>(base);
    const int64_t bb = b * b;
    const int64_t b3 = bb * b;
    const int64_t b4 = bb * bb;

    std::vector<int64_t> w(6);
    switch (variant) {
        case 0: // {(1,1,0), (1,0,1), (0,1,1)}
            w = {1 - b - bb, -b + bb - b3, -bb - b3 + b4, b, bb, b3};
            break;
        case 1: // {(1,1,0), (1,0,1), (1,1,1)}
            w = {1 - b - bb + b3, -b + bb, -bb + b4, b - b3, bb - b3, b3};
            break;
        case 2: // {(1,1,0), (0,1,1), (1,1,1)}
            w = {1 - b, -b + 2 * bb - b3, -b3 + b4, b - bb, -bb + b3, bb};
            break;
        case 3: // {(1,0,1), (0,1,1), (1,1,1)}
            w = {1 - bb, bb - b3, b - bb - b3 + b4, -b + bb, -b + b3, b};
            break;
    }

    Form f;
    f.modulus = m;
    f.kind = FormKind::Subset3;
    f.base = base;
    f.num_limbs = 3;
    f.grouping = SchoolbookGrouping::PerGemm;
    f.alpha = {planes[0], planes[1], planes[2], planes[3], planes[4], planes[5]};
    f.beta = f.alpha;
    f.lambda = std::move(w);
    for (uint32_t k = 0; k < 6; ++k) {
        f.accumulators.push_back(AccumulatorGroup{{k}, f.lambda[k]});
    }
    f.finalize_metadata();
    return f;
}

std::optional<Form> build_custom_form(
    const Alphabet& alphabet,
    uint32_t m,
    std::vector<std::vector<int32_t>> alpha,
    std::vector<std::vector<int32_t>> beta,
    std::vector<int64_t> lambda,
    std::vector<AccumulatorGroup> accumulators) {
    if (m < 2 || lambda.empty() || alpha.size() != lambda.size() || beta.size() != lambda.size()) {
        return std::nullopt;
    }
    Form f;
    f.modulus = m;
    f.kind = FormKind::CustomTable;
    f.base = 0;
    f.num_limbs = 0;
    f.grouping = SchoolbookGrouping::PerGemm;
    f.alpha = std::move(alpha);
    f.beta = std::move(beta);
    f.lambda = std::move(lambda);
    f.accumulators = std::move(accumulators);
    f.finalize_metadata();
    if (!f.verify_exact(alphabet)) return std::nullopt;
    return f;
}

uint32_t Configuration::total_gemms() const noexcept {
    uint32_t q = 0;
    for (const auto& ch : channels) q += ch.rank();
    return q;
}

BigUInt Configuration::modulus_product() const {
    BigUInt prod(1);
    for (const auto& ch : channels) prod *= static_cast<uint64_t>(ch.modulus);
    return prod;
}

std::vector<uint32_t> Configuration::moduli() const {
    std::vector<uint32_t> out;
    out.reserve(channels.size());
    for (const auto& ch : channels) out.push_back(ch.modulus);
    return out;
}

bool Configuration::are_moduli_pairwise_coprime() const noexcept {
    for (size_t i = 0; i < channels.size(); ++i) {
        if (channels[i].modulus < 2) return false;
        for (size_t j = i + 1; j < channels.size(); ++j) {
            if (gcd_u64(channels[i].modulus, channels[j].modulus) != 1ULL) {
                return false;
            }
        }
    }
    return true;
}

} // namespace ozaki
