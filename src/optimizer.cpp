#include "ozaki/optimizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace ozaki {

namespace {

inline uint32_t mod_pos_u32(int64_t x, uint32_t m) noexcept {
    int64_t r = x % static_cast<int64_t>(m);
    if (r < 0) r += static_cast<int64_t>(m);
    return static_cast<uint32_t>(r);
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

std::vector<uint32_t> distinct_prime_factors(uint32_t n) {
    std::vector<uint32_t> primes;
    uint32_t d = 2;
    while (d * d <= n) {
        if (n % d == 0) {
            primes.push_back(d);
            while (n % d == 0) n /= d;
        }
        ++d;
    }
    if (n > 1) primes.push_back(n);
    return primes;
}

// Minimal b0 such that m | b0^g: prod p^ceil(e_p / g)
uint32_t min_base_dividing_pow(uint32_t m, uint32_t g) {
    uint32_t res = 1;
    uint32_t n = m;
    for (uint32_t d = 2; d * d <= n; ++d) {
        if (n % d == 0) {
            uint32_t e = 0;
            while (n % d == 0) {
                n /= d;
                ++e;
            }
            uint32_t req = (e + g - 1) / g;
            for (uint32_t i = 0; i < req; ++i) res *= d;
        }
    }
    if (n > 1) res *= n;
    return res;
}

bool epilogue_rc_ok(uint32_t m, const int64_t* weights, size_t count, int64_t lam_ep) noexcept {
    const uint64_t mu = static_cast<uint64_t>(m);
    const uint64_t lam = static_cast<uint64_t>(lam_ep);
    if (2ULL * mu > lam) return false;
    uint64_t wsum = 0;
    for (size_t i = 0; i < count; ++i) {
        wsum += mod_pos_u32(weights[i], m);
    }
    if (wsum == 0) return true;
    return (mu - 1) <= lam / wsum;
}

struct CandidateRecord {
    uint32_t rank = std::numeric_limits<uint32_t>::max();
    uint64_t kappa_acc = 0;
    FormKind kind = FormKind::OneLimb;
    uint32_t base = 0;
    uint32_t num_limbs = 1;
    uint32_t variant = 0;
    SchoolbookGrouping grouping = SchoolbookGrouping::PerGemm;
    std::vector<int32_t> limb_radii;
    std::optional<Form> custom_form;
};

struct Pair2 {
    int32_t rad;
    int32_t c0;
    int32_t c1;
};

struct Triple3 {
    int32_t rad;
    int32_t c0;
    int32_t c1;
    int32_t c2;
};

// Bucketed representation for zero-division inner loops:
// For fixed (c1) or (c1, c2), store all valid c0 values.
struct C1Bucket {
    int32_t c1;
    std::vector<int32_t> c0s;
};

struct C12Bucket {
    int32_t c1;
    int32_t c2;
    std::vector<int32_t> c0s;
};

uint32_t greedy_q_upper_bound(
    const std::vector<CombinatorialItem>& items,
    const BigUInt& target_product) {
    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        double ra = std::log(static_cast<double>(items[a].modulus)) / static_cast<double>(items[a].cost);
        double rb = std::log(static_cast<double>(items[b].modulus)) / static_cast<double>(items[b].cost);
        if (ra != rb) return ra > rb;
        return items[a].modulus > items[b].modulus;
    });

    BigUInt prod(1);
    uint32_t q = 0;
    std::vector<uint32_t> chosen;
    for (size_t idx : order) {
        uint32_t m = items[idx].modulus;
        bool ok = true;
        for (uint32_t c : chosen) {
            if (gcd_u64(m, c) != 1ULL) {
                ok = false;
                break;
            }
        }
        if (ok) {
            chosen.push_back(m);
            prod *= static_cast<uint64_t>(m);
            q += items[idx].cost;
            if (prod > target_product) return q;
        }
    }
    return 0;
}

std::vector<CombinatorialItem> prune_dominated_items(const std::vector<CombinatorialItem>& pool) {
    std::unordered_map<uint32_t, CombinatorialItem> best_by_m;
    best_by_m.reserve(pool.size() * 2);
    for (const auto& it : pool) {
        if (it.modulus < 2 || it.cost == 0) continue;
        auto f = best_by_m.find(it.modulus);
        if (f == best_by_m.end() || it.cost < f->second.cost ||
            (it.cost == f->second.cost && it.secondary_cap > f->second.secondary_cap)) {
            best_by_m[it.modulus] = it;
        }
    }

    // 1. Prime-power dominance: if p^a < p^b and cost(p^b) <= cost(p^a), drop p^a
    std::unordered_map<uint32_t, std::vector<uint32_t>> prime_powers;
    for (const auto& kv : best_by_m) {
        auto pf = distinct_prime_factors(kv.first);
        if (pf.size() == 1) {
            prime_powers[pf[0]].push_back(kv.first);
        }
    }
    std::unordered_set<uint32_t> dominated;
    for (auto& kv : prime_powers) {
        auto& vec = kv.second;
        std::sort(vec.begin(), vec.end());
        for (size_t i = 0; i < vec.size(); ++i) {
            for (size_t j = i + 1; j < vec.size(); ++j) {
                if (best_by_m[vec[j]].cost <= best_by_m[vec[i]].cost) {
                    dominated.insert(vec[i]);
                    break;
                }
            }
        }
    }

    // 2. Composite dominance: if m = prod p_i^{e_i} has all prime-power factors in pool
    //    with sum cost(p_i^{e_i}) <= cost(m), m is dominated!
    for (const auto& kv : best_by_m) {
        uint32_t m = kv.first;
        if (dominated.count(m)) continue;
        uint32_t tmp = m;
        std::vector<uint32_t> pp_factors;
        for (uint32_t d = 2; d * d <= tmp; ++d) {
            if (tmp % d == 0) {
                uint32_t pp = 1;
                while (tmp % d == 0) {
                    tmp /= d;
                    pp *= d;
                }
                pp_factors.push_back(pp);
            }
        }
        if (tmp > 1) pp_factors.push_back(tmp);

        if (pp_factors.size() >= 2) {
            uint32_t factor_cost_sum = 0;
            bool all_present = true;
            for (uint32_t pp : pp_factors) {
                auto f = best_by_m.find(pp);
                if (f == best_by_m.end()) {
                    all_present = false;
                    break;
                }
                factor_cost_sum += f->second.cost;
            }
            if (all_present && factor_cost_sum <= kv.second.cost) {
                dominated.insert(m);
            }
        }
    }

    std::vector<CombinatorialItem> out;
    out.reserve(best_by_m.size());
    for (const auto& kv : best_by_m) {
        if (!dominated.count(kv.first)) {
            out.push_back(kv.second);
        }
    }
    std::sort(out.begin(), out.end(), [](const CombinatorialItem& a, const CombinatorialItem& b) {
        return a.modulus < b.modulus;
    });
    return out;
}

struct DpState {
    BigUInt prod;
    std::vector<uint32_t> moduli;
};

CombinatorialSolution solve_recursive(
    const std::vector<CombinatorialItem>& avail,
    const BigUInt& target_product,
    uint32_t q_cap,
    int depth) {
    CombinatorialSolution empty;
    if (avail.empty() || depth > 32) return empty;

    std::vector<std::vector<uint32_t>> factors(avail.size());
    uint32_t tau = 1;
    for (size_t i = 0; i < avail.size(); ++i) {
        factors[i] = distinct_prime_factors(avail[i].modulus);
        if (factors[i].size() >= 2) {
            tau = std::max(tau, factors[i][factors[i].size() - 2]);
        } else if (factors[i].size() == 1 && avail[i].modulus > factors[i][0]) {
            tau = std::max(tau, factors[i][0]);
        }
    }

    std::vector<size_t> H_idx, L_idx;
    std::set<uint32_t> P_set;
    for (size_t i = 0; i < avail.size(); ++i) {
        const auto& pf = factors[i];
        if (pf.size() == 1 && pf[0] == avail[i].modulus && pf[0] > tau) {
            H_idx.push_back(i);
        } else {
            L_idx.push_back(i);
            for (uint32_t p : pf) {
                if (p <= tau) P_set.insert(p);
            }
        }
    }

    std::vector<uint32_t> P_list(P_set.begin(), P_set.end());
    std::unordered_map<uint32_t, uint32_t> p_bit;
    for (uint32_t i = 0; i < P_list.size(); ++i) p_bit[P_list[i]] = i;

    uint32_t Q_max = q_cap;
    uint32_t g_ub = greedy_q_upper_bound(avail, target_product);
    if (g_ub > 0 && (Q_max == 0 || g_ub < Q_max)) {
        Q_max = g_ub;
    }
    if (Q_max == 0) {
        uint32_t total = 0;
        for (const auto& it : avail) total += it.cost;
        Q_max = std::min<uint32_t>(total, 300u);
    }

    // Step 2: DP over H
    std::map<uint32_t, std::vector<uint32_t>> H_by_cost;
    for (size_t idx : H_idx) {
        H_by_cost[avail[idx].cost].push_back(avail[idx].modulus);
    }
    for (auto& kv : H_by_cost) {
        std::sort(kv.second.begin(), kv.second.end(), std::greater<uint32_t>());
    }

    std::vector<DpState> dp_H(Q_max + 1);
    dp_H[0].prod = BigUInt(1);

    for (const auto& kv : H_by_cost) {
        const uint32_t c = kv.first;
        const auto& primes = kv.second;
        if (c > Q_max) continue;

        const size_t max_k = std::min(primes.size(), static_cast<size_t>(Q_max / c));
        std::vector<BigUInt> pref(max_k + 1, BigUInt(1));
        for (size_t k = 1; k <= max_k; ++k) {
            pref[k] = pref[k - 1] * static_cast<uint64_t>(primes[k - 1]);
        }

        std::vector<DpState> next_H = dp_H;
        for (uint32_t old_q = 0; old_q <= Q_max; ++old_q) {
            if (dp_H[old_q].prod.is_zero()) continue;
            for (size_t k = 1; k <= max_k; ++k) {
                uint32_t nq = old_q + static_cast<uint32_t>(k) * c;
                if (nq > Q_max) break;
                BigUInt np = dp_H[old_q].prod * pref[k];
                if (next_H[nq].prod.is_zero() || np > next_H[nq].prod) {
                    next_H[nq].prod = std::move(np);
                    next_H[nq].moduli = dp_H[old_q].moduli;
                    next_H[nq].moduli.insert(next_H[nq].moduli.end(), primes.begin(), primes.begin() + k);
                }
            }
        }
        dp_H = std::move(next_H);
    }

    // Step 3: Bitmask DP over P for L
    struct MaskItem {
        uint64_t mask;
        std::vector<std::pair<uint32_t, uint32_t>> pareto_cm;
    };
    std::map<uint64_t, std::map<uint32_t, uint32_t>> L_grouped;
    for (size_t idx : L_idx) {
        uint64_t mask = 0;
        for (uint32_t p : factors[idx]) {
            if (p <= tau) mask |= (uint64_t{1} << p_bit[p]);
        }
        uint32_t c = avail[idx].cost;
        uint32_t m = avail[idx].modulus;
        if (c > Q_max) continue;
        auto& by_c = L_grouped[mask];
        auto f = by_c.find(c);
        if (f == by_c.end() || m > f->second) {
            by_c[c] = m;
        }
    }

    const size_t num_p = P_list.size();
    std::vector<std::vector<MaskItem>> by_lsb(num_p);
    for (const auto& kv : L_grouped) {
        uint64_t mask = kv.first;
        if (mask == 0) continue;
        MaskItem mi;
        mi.mask = mask;
        uint32_t best_m = 0;
        for (const auto& cm : kv.second) {
            if (cm.second > best_m) {
                mi.pareto_cm.push_back(cm);
                best_m = cm.second;
            }
        }
        unsigned lsb = 0;
        while (((mask >> lsb) & 1ULL) == 0) ++lsb;
        by_lsb[lsb].push_back(std::move(mi));
    }

    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, DpState>>> dp_L;
    dp_L[0] = {{0u, DpState{BigUInt(1), {}}}};

    for (size_t bit = 0; bit < num_p; ++bit) {
        if (by_lsb[bit].empty()) continue;
        std::unordered_map<uint64_t, std::map<uint32_t, DpState>> next_map;
        next_map.reserve(dp_L.size() * 2);
        for (const auto& kv : dp_L) {
            auto& dest = next_map[kv.first];
            for (const auto& cs : kv.second) {
                dest[cs.first] = cs.second;
            }
        }

        const uint64_t bit_flag = uint64_t{1} << bit;
        for (const auto& kv : dp_L) {
            const uint64_t cur_mask = kv.first;
            if (cur_mask & bit_flag) continue;
            for (const auto& item : by_lsb[bit]) {
                if (cur_mask & item.mask) continue;
                const uint64_t nmask = cur_mask | item.mask;
                auto& dest = next_map[nmask];
                for (const auto& cs : kv.second) {
                    const uint32_t old_q = cs.first;
                    for (const auto& cm : item.pareto_cm) {
                        const uint32_t nq = old_q + cm.first;
                        if (nq > Q_max) break;
                        BigUInt np = cs.second.prod * static_cast<uint64_t>(cm.second);
                        auto it = dest.find(nq);
                        if (it == dest.end() || np > it->second.prod) {
                            DpState ns;
                            ns.prod = std::move(np);
                            ns.moduli = cs.second.moduli;
                            ns.moduli.push_back(cm.second);
                            dest[nq] = std::move(ns);
                        }
                    }
                }
            }
        }

        dp_L.clear();
        dp_L.reserve(next_map.size());
        for (auto& kv : next_map) {
            std::vector<std::pair<uint32_t, DpState>> pruned;
            BigUInt best_p(0);
            for (auto& cs : kv.second) {
                if (cs.second.prod > best_p) {
                    best_p = cs.second.prod;
                    pruned.emplace_back(cs.first, std::move(cs.second));
                }
            }
            if (!pruned.empty()) {
                dp_L.emplace(kv.first, std::move(pruned));
            }
        }
    }

    std::vector<DpState> P_L(Q_max + 1);
    for (const auto& kv : dp_L) {
        for (const auto& cs : kv.second) {
            uint32_t q = cs.first;
            if (q <= Q_max && (P_L[q].prod.is_zero() || cs.second.prod > P_L[q].prod)) {
                P_L[q] = cs.second;
            }
        }
    }

    // Step 4: Find least Q = Q_H + Q_L such that P_H(Q_H) * P_L(Q_L) > target_product
    CombinatorialSolution best;
    best.tau_used = tau;
    for (uint32_t qH = 0; qH <= Q_max; ++qH) {
        if (dp_H[qH].prod.is_zero()) continue;
        for (uint32_t qL = 0; qH + qL <= Q_max; ++qL) {
            if (P_L[qL].prod.is_zero()) continue;
            uint32_t Q = qH + qL;
            if (best.found && Q > best.min_cost) break;
            BigUInt tot = dp_H[qH].prod * P_L[qL].prod;
            if (tot > target_product) {
                if (!best.found || Q < best.min_cost || (Q == best.min_cost && tot > best.product)) {
                    best.found = true;
                    best.min_cost = Q;
                    best.product = std::move(tot);
                    best.chosen_moduli = dp_H[qH].moduli;
                    best.chosen_moduli.insert(
                        best.chosen_moduli.end(),
                        P_L[qL].moduli.begin(),
                        P_L[qL].moduli.end());
                    std::sort(best.chosen_moduli.begin(), best.chosen_moduli.end());
                }
                break;
            }
        }
    }

    if (!best.found) return best;

    // Step 5: Branch if two members share a prime > tau
    std::unordered_map<uint32_t, uint32_t> big_prime_owner;
    uint32_t conflict_a = 0, conflict_b = 0;
    for (uint32_t m : best.chosen_moduli) {
        auto pf = distinct_prime_factors(m);
        for (uint32_t p : pf) {
            if (p > tau) {
                auto it = big_prime_owner.find(p);
                if (it != big_prime_owner.end()) {
                    conflict_a = it->second;
                    conflict_b = m;
                    break;
                }
                big_prime_owner[p] = m;
            }
        }
        if (conflict_a != 0) break;
    }

    if (conflict_a == 0) return best;

    auto filter_out = [&](uint32_t bad) {
        std::vector<CombinatorialItem> sub;
        sub.reserve(avail.size());
        for (const auto& it : avail) {
            if (it.modulus != bad) sub.push_back(it);
        }
        return sub;
    };

    auto r1 = solve_recursive(filter_out(conflict_a), target_product, q_cap, depth + 1);
    uint32_t next_cap = r1.found ? r1.min_cost : q_cap;
    auto r2 = solve_recursive(filter_out(conflict_b), target_product, next_cap, depth + 1);

    if (!r1.found) return r2;
    if (!r2.found) return r1;
    if (r1.min_cost != r2.min_cost) return (r1.min_cost < r2.min_cost) ? r1 : r2;
    return (r1.product >= r2.product) ? r1 : r2;
}

// Fast zero-division coverage test for 2-limb bucketed (c1 -> list of c0)
bool test_buckets_2limb(
    uint32_t m, uint32_t b,
    const std::vector<C1Bucket>& buckets,
    size_t total_pairs,
    int32_t max_abs_c0,
    std::vector<uint32_t>& stamp,
    uint32_t gen) noexcept {
    const int32_t im = static_cast<int32_t>(m);
    const int32_t ib = static_cast<int32_t>(b);
    uint32_t cnt = 0;
    size_t remaining = total_pairs;

    if (im > max_abs_c0) {
        // Fast zero-division inner loop: base_r in [0, m), c0 in [-max_abs_c0, +max_abs_c0]
        for (const auto& bk : buckets) {
            int32_t base_r = (ib * bk.c1) % im;
            if (base_r < 0) base_r += im;
            for (int32_t c0 : bk.c0s) {
                int32_t r = base_r + c0;
                if (r >= im) r -= im;
                else if (r < 0) r += im;
                if (stamp[static_cast<size_t>(r)] != gen) {
                    stamp[static_cast<size_t>(r)] = gen;
                    if (++cnt == m) return true;
                }
            }
            remaining -= bk.c0s.size();
            if (cnt + remaining < m) return false;
        }
    } else {
        for (const auto& bk : buckets) {
            int32_t base_r = (ib * bk.c1) % im;
            if (base_r < 0) base_r += im;
            for (int32_t c0 : bk.c0s) {
                int32_t r = (base_r + c0) % im;
                if (r < 0) r += im;
                if (stamp[static_cast<size_t>(r)] != gen) {
                    stamp[static_cast<size_t>(r)] = gen;
                    if (++cnt == m) return true;
                }
            }
            remaining -= bk.c0s.size();
            if (cnt + remaining < m) return false;
        }
    }
    return false;
}

// Fast zero-division coverage test for 3-limb bucketed ((c1, c2) -> list of c0)
bool test_buckets_3limb(
    uint32_t m, uint32_t b,
    const std::vector<C12Bucket>& buckets,
    size_t total_triples,
    int32_t max_abs_c0,
    std::vector<uint32_t>& stamp,
    uint32_t gen) noexcept {
    const int32_t im = static_cast<int32_t>(m);
    const int64_t b1 = static_cast<int64_t>(b);
    const int64_t b2 = static_cast<int64_t>((static_cast<uint64_t>(b) * b) % m);
    uint32_t cnt = 0;
    size_t remaining = total_triples;

    if (im > max_abs_c0) {
        for (const auto& bk : buckets) {
            int32_t base_r = static_cast<int32_t>((b1 * bk.c1 + b2 * bk.c2) % im);
            if (base_r < 0) base_r += im;
            for (int32_t c0 : bk.c0s) {
                int32_t r = base_r + c0;
                if (r >= im) r -= im;
                else if (r < 0) r += im;
                if (stamp[static_cast<size_t>(r)] != gen) {
                    stamp[static_cast<size_t>(r)] = gen;
                    if (++cnt == m) return true;
                }
            }
            remaining -= bk.c0s.size();
            if (cnt + remaining < m) return false;
        }
    } else {
        for (const auto& bk : buckets) {
            int32_t base_r = static_cast<int32_t>((b1 * bk.c1 + b2 * bk.c2) % im);
            if (base_r < 0) base_r += im;
            for (int32_t c0 : bk.c0s) {
                int32_t r = (base_r + c0) % im;
                if (r < 0) r += im;
                if (stamp[static_cast<size_t>(r)] != gen) {
                    stamp[static_cast<size_t>(r)] = gen;
                    if (++cnt == m) return true;
                }
            }
            remaining -= bk.c0s.size();
            if (cnt + remaining < m) return false;
        }
    }
    return false;
}

std::map<uint32_t, CandidateRecord> build_candidate_records(
    const Alphabet& alphabet,
    uint64_t K,
    const OptimizerOptions& options,
    int32_t forced_max_radius = -1) {
    std::map<uint32_t, CandidateRecord> records;
    const int64_t lam = accumulator_bound(options.accumulator);
    int32_t rmax1 = r_max_bound(lam, 1, K);
    if (forced_max_radius >= 0) rmax1 = std::min(rmax1, forced_max_radius);
    if (rmax1 <= 0) return records;

    const auto S_r1 = alphabet.within_radius(rmax1);
    if (S_r1.empty()) return records;
    const int32_t actual_max_abs = std::max(std::abs(S_r1.front()), std::abs(S_r1.back()));
    const bool sym = alphabet.is_symmetric();
    const uint32_t global_cap = options.max_modulus_cap;

    int32_t s_min = S_r1.front();
    int32_t s_max = S_r1.back();
    std::vector<uint8_t> in_Sr1(static_cast<size_t>(s_max - s_min + 1), 0);
    for (int32_t v : S_r1) in_Sr1[static_cast<size_t>(v - s_min)] = 1;
    auto is_in_Sr1 = [&](int32_t v) noexcept -> bool {
        return v >= s_min && v <= s_max && in_Sr1[static_cast<size_t>(v - s_min)] != 0;
    };

    auto try_update = [&](uint32_t m, const CandidateRecord& cand) {
        if (m < 2) return;
        if (global_cap > 0 && m > global_cap) return;
        auto it = records.find(m);
        if (it == records.end() || cand.rank < it->second.rank ||
            (cand.rank == it->second.rank && cand.kappa_acc > it->second.kappa_acc)) {
            records[m] = cand;
        }
    };

    std::vector<uint32_t> stamp(65536, 0);
    uint32_t gen = 1;
    auto next_gen = [&]() {
        if (++gen == 0) {
            std::fill(stamp.begin(), stamp.end(), 0);
            gen = 1;
        }
    };
    auto ensure_stamp = [&](uint32_t m) {
        if (m >= stamp.size()) stamp.resize(m + 1024, 0);
    };

    // -------------------------------------------------------------------------
    // 1. One-limb forms (rank 1)
    // -------------------------------------------------------------------------
    if (options.enable_one_limb) {
        std::vector<int32_t> S_sorted = S_r1;
        std::sort(S_sorted.begin(), S_sorted.end(), [](int32_t a, int32_t b) {
            int32_t aa = std::abs(a), ab = std::abs(b);
            if (aa != ab) return aa < ab;
            return a > b;
        });
        uint32_t max_m1 = static_cast<uint32_t>(S_sorted.size());
        if (global_cap > 0) max_m1 = std::min(max_m1, global_cap);
        ensure_stamp(max_m1);
        for (uint32_t m = 2; m <= max_m1; ++m) {
            int64_t w1 = 1;
            if (options.epilogue_order == EpilogueOrder::ReduceThenCombine &&
                !epilogue_rc_ok(m, &w1, 1, lam)) {
                continue;
            }
            next_gen();
            uint32_t cnt = 0;
            int32_t rho = 0;
            for (int32_t v : S_sorted) {
                uint32_t r = mod_pos_u32(v, m);
                if (stamp[r] != gen) {
                    stamp[r] = gen;
                    rho = std::max(rho, std::abs(v));
                    if (++cnt == m) break;
                }
            }
            if (cnt == m && rho > 0) {
                uint64_t rho2 = static_cast<uint64_t>(rho) * rho;
                if (K <= static_cast<uint64_t>(lam) / rho2) {
                    CandidateRecord cr;
                    cr.rank = 1;
                    cr.kappa_acc = static_cast<uint64_t>(lam) / rho2;
                    cr.kind = FormKind::OneLimb;
                    cr.num_limbs = 1;
                    cr.limb_radii = {rho};
                    try_update(m, cr);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Two-limb Toom-2 forms (rank 3) — zero-division bucketed inner loop!
    // -------------------------------------------------------------------------
    if (options.enable_toom_2 && S_r1.size() <= 128) {
        std::vector<C1Bucket> buckets;
        buckets.reserve(S_r1.size());
        size_t n_pairs = 0;
        for (int32_t c1 : S_r1) {
            C1Bucket bk;
            bk.c1 = c1;
            for (int32_t c0 : S_r1) {
                if (is_in_Sr1(c0 + c1)) {
                    bk.c0s.push_back(c0);
                }
            }
            if (!bk.c0s.empty()) {
                n_pairs += bk.c0s.size();
                buckets.push_back(std::move(bk));
            }
        }

        uint32_t max_tm = static_cast<uint32_t>(n_pairs);
        if (global_cap > 0) max_tm = std::min(max_tm, global_cap);
        ensure_stamp(max_tm);

        // Sort buckets descending by c0s.size() so collisions happen early for faster rejection
        std::sort(buckets.begin(), buckets.end(),
                  [](const C1Bucket& a, const C1Bucket& b) { return a.c0s.size() > b.c0s.size(); });

        const uint64_t kacc_bound = static_cast<uint64_t>(lam) /
                                    (static_cast<uint64_t>(actual_max_abs) * actual_max_abs);

        uint32_t consecutive_misses = 0;
        const uint32_t miss_stop_limit = (n_pairs > 500) ? 120u : max_tm;

        for (uint32_t m = 2; m <= max_tm; ++m) {
            auto it = records.find(m);
            if (it != records.end() && it->second.rank <= 2) {
                consecutive_misses = 0;
                continue;
            }

            // Note: c0 + c1 in S is NOT invariant under c1 -> -c1, so scan full [2, m-1]
            // (for large n_pairs > 500, small bases cover almost all admissible moduli; cap scan cleanly)
            uint32_t b_lo = (options.fixed_base > 0) ? options.fixed_base : 2u;
            uint32_t b_hi = (options.fixed_base > 0) ? options.fixed_base : (m - 1);
            if (b_lo > b_hi) continue;

            bool found_for_m = false;
            for (uint32_t b = b_lo; b <= b_hi; ++b) {
                const int64_t bi = static_cast<int64_t>(b);
                int64_t w[3] = {1 - bi, bi, bi * bi - bi};
                if (options.epilogue_order == EpilogueOrder::ReduceThenCombine) {
                    if (!epilogue_rc_ok(m, w, 3, lam)) continue;
                } else {
                    uint64_t wabs = static_cast<uint64_t>(
                        std::llabs(w[0]) + std::llabs(w[1]) + std::llabs(w[2]));
                    uint64_t r2 = static_cast<uint64_t>(actual_max_abs) * actual_max_abs;
                    if (2ULL * m > static_cast<uint64_t>(lam) || wabs == 0 ||
                        r2 > static_cast<uint64_t>(lam) / wabs ||
                        K > static_cast<uint64_t>(lam) / (wabs * r2)) {
                        continue;
                    }
                }
                next_gen();
                if (test_buckets_2limb(m, b, buckets, n_pairs, actual_max_abs, stamp, gen)) {
                    CandidateRecord cr;
                    cr.rank = 3;
                    cr.kappa_acc = kacc_bound;
                    cr.kind = FormKind::Toom2;
                    cr.base = b;
                    cr.num_limbs = 2;
                    cr.limb_radii = {actual_max_abs};
                    try_update(m, cr);
                    found_for_m = true;
                    break;
                }
            }
            if (found_for_m) {
                consecutive_misses = 0;
            } else if (m > n_pairs / 2) {
                if (++consecutive_misses >= miss_stop_limit) break;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Two-limb Schoolbook forms (rank 3 if m | b^2, else rank 4)
    // -------------------------------------------------------------------------
    if (options.enable_schoolbook_2 && S_r1.size() <= 128) {
        std::vector<C1Bucket> sb_buckets;
        sb_buckets.reserve(S_r1.size());
        for (int32_t c1 : S_r1) {
            sb_buckets.push_back({c1, S_r1});
        }
        const size_t n_sb = S_r1.size() * S_r1.size();
        uint32_t max_sb_m = static_cast<uint32_t>(n_sb);
        uint32_t max_sb3_m = static_cast<uint32_t>(std::min<size_t>(
            S_r1.size() * alphabet.size(), 4096u));
        if (global_cap > 0) {
            max_sb_m = std::min(max_sb_m, global_cap);
            max_sb3_m = std::min(max_sb3_m, global_cap);
        }
        ensure_stamp(std::max(max_sb_m, max_sb3_m));

        const uint64_t kacc_sb = static_cast<uint64_t>(lam) /
                                 (static_cast<uint64_t>(actual_max_abs) * actual_max_abs);

        // 3a. Rank-3 Schoolbook (m | b^2 and m not| b)
        for (uint32_t m = 4; m <= max_sb3_m; ++m) {
            auto it = records.find(m);
            if (it != records.end() && it->second.rank < 3) continue;

            uint32_t b0 = min_base_dividing_pow(m, 2);
            if (b0 >= m) continue;

            uint32_t b_start = (options.fixed_base > 0) ? options.fixed_base : b0;
            uint32_t b_end = (options.fixed_base > 0) ? options.fixed_base : (m - 1);
            uint32_t b_step = (options.fixed_base > 0) ? 1u : b0;

            for (uint32_t b = b_start; b <= b_end; b += b_step) {
                if (b < 2 || (static_cast<uint64_t>(b) * b) % m != 0 || b % m == 0) continue;
                int64_t w_pg[3] = {1, static_cast<int64_t>(b), static_cast<int64_t>(b)};
                if (options.epilogue_order == EpilogueOrder::ReduceThenCombine &&
                    !epilogue_rc_ok(m, w_pg, 3, lam)) {
                    continue;
                }

                next_gen();
                if (m <= n_sb && test_buckets_2limb(m, b, sb_buckets, n_sb, actual_max_abs, stamp, gen)) {
                    CandidateRecord cr;
                    cr.rank = 3;
                    cr.kappa_acc = kacc_sb;
                    cr.kind = FormKind::Schoolbook;
                    cr.base = b;
                    cr.num_limbs = 2;
                    cr.grouping = SchoolbookGrouping::PerGemm;
                    cr.limb_radii = {actual_max_abs, actual_max_abs};
                    try_update(m, cr);
                    break;
                } else if (forced_max_radius < 0 && alphabet.max_abs() > rmax1) {
                    // Asymmetric radii (Section III-C p. 4): since A1*B1 is dropped when m | b^2,
                    // limb 1 can exceed rmax1 when limb 0 is smaller!
                    std::vector<int32_t> cand_r0;
                    for (int32_t v : S_r1) {
                        int32_t av = std::abs(v);
                        if (av > 0) cand_r0.push_back(av);
                    }
                    std::sort(cand_r0.begin(), cand_r0.end());
                    cand_r0.erase(std::unique(cand_r0.begin(), cand_r0.end()), cand_r0.end());
                    bool found_asym = false;
                    for (int32_t r0 : cand_r0) {
                        int32_t max_r1 = static_cast<int32_t>(
                            std::min<uint64_t>(alphabet.max_abs(), static_cast<uint64_t>(lam) / (K * r0)));
                        if (max_r1 <= rmax1) continue;
                        auto S0 = alphabet.within_radius(r0);
                        auto S1 = alphabet.within_radius(max_r1);
                        if (S0.size() * S1.size() < m) continue;
                        next_gen();
                        uint32_t acnt = 0;
                        int32_t ar0 = 0, ar1 = 0;
                        for (int32_t c0 : S0) {
                            for (int32_t c1 : S1) {
                                uint32_t r = mod_pos_u32(static_cast<int64_t>(c0) + static_cast<int64_t>(b) * c1, m);
                                if (stamp[r] != gen) {
                                    stamp[r] = gen;
                                    ar0 = std::max(ar0, std::abs(c0));
                                    ar1 = std::max(ar1, std::abs(c1));
                                    if (++acnt == m) break;
                                }
                            }
                            if (acnt == m) break;
                        }
                        if (acnt == m) {
                            uint64_t max_pg = std::max(static_cast<uint64_t>(ar0) * ar0,
                                                       static_cast<uint64_t>(ar0) * ar1);
                            if (max_pg > 0 && K <= static_cast<uint64_t>(lam) / max_pg) {
                                CandidateRecord cr;
                                cr.rank = 3;
                                cr.kappa_acc = static_cast<uint64_t>(lam) / max_pg;
                                cr.kind = FormKind::Schoolbook;
                                cr.base = b;
                                cr.num_limbs = 2;
                                cr.grouping = SchoolbookGrouping::PerGemm;
                                cr.limb_radii = {r0, max_r1};
                                try_update(m, cr);
                                found_asym = true;
                                break;
                            }
                        }
                    }
                    if (found_asym) break;
                }
            }
        }

        // 3b. Rank-4 Schoolbook (m not| b^2)
        if (S_r1.size() <= 35 || options.fixed_base > 0) {
            for (uint32_t m = 2; m <= max_sb_m; ++m) {
                auto it = records.find(m);
                if (it != records.end() && it->second.rank <= 3) continue;

                uint32_t b_lo = (options.fixed_base > 0) ? options.fixed_base : 2u;
                uint32_t b_hi = (options.fixed_base > 0) ? options.fixed_base
                                                         : (sym ? (m / 2) : (m - 1));
                if (b_lo > b_hi) continue;

                for (uint32_t b = b_lo; b <= b_hi; ++b) {
                    const int64_t bi = static_cast<int64_t>(b);
                    int64_t w_pg[4] = {1, bi, bi, bi * bi};
                    if (options.epilogue_order == EpilogueOrder::ReduceThenCombine &&
                        !epilogue_rc_ok(m, w_pg, 4, lam)) {
                        continue;
                    }
                    next_gen();
                    if (test_buckets_2limb(m, b, sb_buckets, n_sb, actual_max_abs, stamp, gen)) {
                        CandidateRecord cr;
                        cr.rank = 4;
                        cr.kappa_acc = kacc_sb;
                        cr.kind = FormKind::Schoolbook;
                        cr.base = b;
                        cr.num_limbs = 2;
                        cr.grouping = SchoolbookGrouping::PerGemm;
                        cr.limb_radii = {actual_max_abs, actual_max_abs};
                        try_update(m, cr);
                        break;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Three-limb forms (Toom-3 rank 5, Subset-3 rank 6, Schoolbook-3 rank 6..9)
    //    Active when |S_r1| <= 25 (covers E2M1, INT4, and E4M3/E2M3 at K >= 2^17!)
    // -------------------------------------------------------------------------
    const bool run_3limb = (S_r1.size() <= 25) &&
                           (options.enable_toom_3 || options.enable_subset_3 || options.enable_schoolbook_3);
    if (run_3limb) {
        const uint64_t kacc_3 = static_cast<uint64_t>(lam) /
                                (static_cast<uint64_t>(actual_max_abs) * actual_max_abs);

        auto build_c12_buckets = [](const std::vector<Triple3>& triples) {
            std::map<std::pair<int32_t, int32_t>, std::vector<int32_t>> grp;
            for (const auto& t : triples) {
                grp[{t.c1, t.c2}].push_back(t.c0);
            }
            std::vector<C12Bucket> out;
            out.reserve(grp.size());
            for (auto& kv : grp) {
                out.push_back({kv.first.first, kv.first.second, std::move(kv.second)});
            }
            return out;
        };

        auto scan_3limb_family = [&](const std::vector<Triple3>& triples,
                                     FormKind kind,
                                     uint32_t rank,
                                     uint32_t variant,
                                     uint32_t max_m_limit,
                                     bool full_base_scan) {
            if (triples.empty()) return;
            const size_t n_tri = triples.size();
            uint32_t cap = std::min<uint32_t>(static_cast<uint32_t>(n_tri), max_m_limit);
            if (global_cap > 0) cap = std::min(cap, global_cap);
            ensure_stamp(cap);

            // Helper for weights at base b
            auto compute_weights = [&](uint32_t b, std::array<int64_t, 9>& w) -> size_t {
                const int64_t bi = static_cast<int64_t>(b);
                const int64_t bb = bi * bi;
                const int64_t b3 = bb * bi;
                const int64_t b4 = bb * bb;
                if (kind == FormKind::Toom3) {
                    w[0] = ((bi - 1) * (bi + 1) * (bi - 2)) / 2;
                    w[1] = -(bi * (bi + 1) * (bi - 2)) / 2;
                    w[2] = -(bi * (bi - 1) * (bi - 2)) / 6;
                    w[3] = (bi * (bi - 1) * (bi + 1)) / 6;
                    w[4] = bi * (bi - 1) * (bi + 1) * (bi - 2);
                    return 5;
                }
                if (kind == FormKind::Subset3) {
                    if (variant == 0)      w = {1 - bi - bb, -bi + bb - b3, -bb - b3 + b4, bi, bb, b3, 0, 0, 0};
                    else if (variant == 1) w = {1 - bi - bb + b3, -bi + bb, -bb + b4, bi - b3, bb - b3, b3, 0, 0, 0};
                    else if (variant == 2) w = {1 - bi, -bi + 2 * bb - b3, -b3 + b4, bi - bb, -bb + b3, bb, 0, 0, 0};
                    else                   w = {1 - bb, bb - b3, bi - bb - b3 + b4, -bi + bb, -bi + b3, bi, 0, 0, 0};
                    return 6;
                }
                w = {1, bi, bi, bb, bb, bb, b3, b3, b4};
                return 9;
            };

            // Pass 1: Fast contiguous-interval sweep over small bases b = 2..32
            std::vector<uint32_t> small_bases;
            if (options.fixed_base > 0) {
                small_bases.push_back(options.fixed_base);
            } else {
                uint32_t bl = std::min<uint32_t>(cap, 32u);
                for (uint32_t b = 2; b <= bl; ++b) small_bases.push_back(b);
            }

            auto buckets = build_c12_buckets(triples);

            for (uint32_t b : small_bases) {
                const int64_t bi = static_cast<int64_t>(b);
                const int64_t bb = bi * bi;
                std::array<int64_t, 9> w{};
                size_t nw = compute_weights(b, w);

                std::vector<uint8_t> has_pos(cap + 1, 0), has_neg(cap + 1, 0);
                for (const auto& t : triples) {
                    int64_t v = t.c0 + bi * t.c1 + bb * t.c2;
                    if (v >= 0 && v <= static_cast<int64_t>(cap)) has_pos[static_cast<size_t>(v)] = 1;
                    if (v <= 0 && -v <= static_cast<int64_t>(cap)) has_neg[static_cast<size_t>(-v)] = 1;
                }
                uint32_t xp = 0, xn = 0;
                while (xp + 1 <= cap && has_pos[xp + 1]) ++xp;
                while (xn + 1 <= cap && has_neg[xn + 1]) ++xn;
                const uint32_t auto_cover = std::min<uint32_t>(cap, xp + xn + 1);

                for (uint32_t m = 2; m <= cap; ++m) {
                    uint32_t eff_rank = rank;
                    size_t eff_nw = nw;
                    if (kind == FormKind::Schoolbook) {
                        if (pow_mod_u64(b, 2, m) == 0) { eff_rank = 3; eff_nw = 3; }
                        else if (pow_mod_u64(b, 3, m) == 0) { eff_rank = 6; eff_nw = 6; }
                        else if (pow_mod_u64(b, 4, m) == 0) { eff_rank = 8; eff_nw = 8; }
                        else { eff_rank = 9; eff_nw = 9; }
                    }
                    auto it = records.find(m);
                    if (it != records.end() && it->second.rank <= eff_rank) continue;

                    if (options.epilogue_order == EpilogueOrder::ReduceThenCombine &&
                        !epilogue_rc_ok(m, w.data(), eff_nw, lam)) {
                        continue;
                    }

                    bool covered = (m <= auto_cover);
                    if (!covered) {
                        // Also check wrap-around for prime/prime-powers or nearby moduli
                        if (m <= auto_cover + 256 || distinct_prime_factors(m).size() == 1) {
                            next_gen();
                            covered = test_buckets_3limb(m, b, buckets, n_tri, actual_max_abs, stamp, gen);
                        }
                    }
                    if (covered) {
                        CandidateRecord cr;
                        cr.rank = eff_rank;
                        cr.kappa_acc = kacc_3;
                        cr.kind = kind;
                        cr.base = b;
                        cr.num_limbs = 3;
                        cr.variant = variant;
                        cr.grouping = SchoolbookGrouping::PerGemm;
                        cr.limb_radii = {actual_max_abs, actual_max_abs, actual_max_abs};
                        try_update(m, cr);
                    }
                }
            }

            // Pass 2: Full base scan (b = 33 .. m-1) for Toom-3 and Subset-3!
            // Note: Toom-3 and Subset-3 are NOT symmetric under b -> m - b, so scan up to m - 1.
            if (full_base_scan && options.fixed_base == 0) {
                uint32_t scan_cap = std::min<uint32_t>(cap, static_cast<uint32_t>((n_tri * 3) / 4));
                for (uint32_t m = 67; m <= scan_cap; ++m) {
                    auto it = records.find(m);
                    if (it != records.end() && it->second.rank <= rank) continue;
                    if (m > 256 && distinct_prime_factors(m).size() > 1) continue;

                    uint32_t b_hi = m - 1;
                    for (uint32_t b = 33; b <= b_hi; ++b) {
                        std::array<int64_t, 9> w{};
                        size_t nw = compute_weights(b, w);
                        if (options.epilogue_order == EpilogueOrder::ReduceThenCombine &&
                            !epilogue_rc_ok(m, w.data(), nw, lam)) {
                            continue;
                        }
                        next_gen();
                        if (test_buckets_3limb(m, b, buckets, n_tri, actual_max_abs, stamp, gen)) {
                            CandidateRecord cr;
                            cr.rank = rank;
                            cr.kappa_acc = kacc_3;
                            cr.kind = kind;
                            cr.base = b;
                            cr.num_limbs = 3;
                            cr.variant = variant;
                            cr.grouping = SchoolbookGrouping::PerGemm;
                            cr.limb_radii = {actual_max_abs, actual_max_abs, actual_max_abs};
                            try_update(m, cr);
                            break;
                        }
                    }
                }
            }
        };

        // 4a. Toom-3 (rank 5)
        if (options.enable_toom_3) {
            std::vector<Triple3> valid_t3;
            for (int32_t c0 : S_r1) {
                int32_t a0 = std::abs(c0);
                for (int32_t c1 : S_r1) {
                    int32_t a01 = std::max(a0, std::abs(c1));
                    for (int32_t c2 : S_r1) {
                        int32_t v1 = c0 + c1 + c2;
                        if (!is_in_Sr1(v1)) continue;
                        int32_t v2 = c0 - c1 + c2;
                        if (!is_in_Sr1(v2)) continue;
                        int32_t v3 = c0 + 2 * c1 + 4 * c2;
                        if (!is_in_Sr1(v3)) continue;
                        int32_t rad = std::max({a01, std::abs(c2), std::abs(v1), std::abs(v2), std::abs(v3)});
                        valid_t3.push_back({rad, c0, c1, c2});
                    }
                }
            }
            scan_3limb_family(valid_t3, FormKind::Toom3, 5, 0, 2048, valid_t3.size() <= 1000);
        }

        // 4b. Subset-3 (rank 6, all 4 variants)
        if (options.enable_subset_3) {
            static constexpr int kMulti[4][3][3] = {
                {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}},
                {{1, 1, 0}, {1, 0, 1}, {1, 1, 1}},
                {{1, 1, 0}, {0, 1, 1}, {1, 1, 1}},
                {{1, 0, 1}, {0, 1, 1}, {1, 1, 1}}
            };
            for (uint32_t v = 0; v < 4; ++v) {
                std::vector<Triple3> valid_sub;
                for (int32_t c0 : S_r1) {
                    int32_t a0 = std::abs(c0);
                    for (int32_t c1 : S_r1) {
                        int32_t a01 = std::max(a0, std::abs(c1));
                        for (int32_t c2 : S_r1) {
                            int32_t m0 = kMulti[v][0][0] * c0 + kMulti[v][0][1] * c1 + kMulti[v][0][2] * c2;
                            if (!is_in_Sr1(m0)) continue;
                            int32_t m1 = kMulti[v][1][0] * c0 + kMulti[v][1][1] * c1 + kMulti[v][1][2] * c2;
                            if (!is_in_Sr1(m1)) continue;
                            int32_t m2 = kMulti[v][2][0] * c0 + kMulti[v][2][1] * c1 + kMulti[v][2][2] * c2;
                            if (!is_in_Sr1(m2)) continue;
                            int32_t rad = std::max({a01, std::abs(c2), std::abs(m0), std::abs(m1), std::abs(m2)});
                            valid_sub.push_back({rad, c0, c1, c2});
                        }
                    }
                }
                // Full base scan for Subset-3 when extra_bits_d > 0 or small alphabet (<= 1000 triples)
                bool do_full = (valid_sub.size() <= 1000) && (options.extra_bits_d > 0 || v == 1);
                scan_3limb_family(valid_sub, FormKind::Subset3, 6, v, 2048, do_full);
            }
        }

        // 4c. Schoolbook-3 (fast targeted shortcut search: m | b^3 -> rank 6, m | b^4 -> rank 8)
        if (options.enable_schoolbook_3) {
            std::vector<C12Bucket> sb3_buckets;
            sb3_buckets.reserve(S_r1.size() * S_r1.size());
            for (int32_t c1 : S_r1) {
                for (int32_t c2 : S_r1) {
                    sb3_buckets.push_back({c1, c2, S_r1});
                }
            }
            const size_t n_sb3 = S_r1.size() * S_r1.size() * S_r1.size();
            uint32_t cap3 = std::min<uint32_t>(static_cast<uint32_t>(n_sb3), 3500u);
            if (global_cap > 0) cap3 = std::min(cap3, global_cap);
            ensure_stamp(cap3);

            // Check shortcut ranks 6 (m | b^3) and 8 (m | b^4) via min_base_dividing_pow
            for (uint32_t m = 8; m <= cap3; ++m) {
                for (uint32_t g : {3u, 4u}) {
                    uint32_t eff_rank = (g == 3u) ? 6u : 8u;
                    auto it = records.find(m);
                    if (it != records.end() && it->second.rank <= eff_rank) continue;

                    uint32_t b0 = min_base_dividing_pow(m, g);
                    if (b0 >= m) continue;
                    uint32_t b_start = (options.fixed_base > 0) ? options.fixed_base : b0;
                    uint32_t b_end = (options.fixed_base > 0) ? options.fixed_base : std::min<uint32_t>(m - 1, 64u);
                    uint32_t b_step = (options.fixed_base > 0) ? 1u : b0;

                    for (uint32_t b = b_start; b <= b_end; b += b_step) {
                        if (b < 2 || pow_mod_u64(b, g, m) != 0) continue;
                        const int64_t bi = static_cast<int64_t>(b);
                        const int64_t bb = bi * bi;
                        const int64_t b3 = bb * bi;
                        int64_t w[8] = {1, bi, bi, bb, bb, bb, b3, b3};
                        if (options.epilogue_order == EpilogueOrder::ReduceThenCombine &&
                            !epilogue_rc_ok(m, w, eff_rank, lam)) {
                            continue;
                        }
                        next_gen();
                        if (test_buckets_3limb(m, b, sb3_buckets, n_sb3, actual_max_abs, stamp, gen)) {
                            CandidateRecord cr;
                            cr.rank = eff_rank;
                            cr.kappa_acc = kacc_3;
                            cr.kind = FormKind::Schoolbook;
                            cr.base = b;
                            cr.num_limbs = 3;
                            cr.grouping = SchoolbookGrouping::PerGemm;
                            cr.limb_radii = {actual_max_abs, actual_max_abs, actual_max_abs};
                            try_update(m, cr);
                            break;
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. Extra user-supplied / searched forms
    // -------------------------------------------------------------------------
    for (const auto& ef : options.extra_candidates) {
        auto ce = analyze_channel_exactness(ef, lam, lam);
        bool ok = (options.epilogue_order == EpilogueOrder::ReduceThenCombine)
                      ? (ce.epilogue_rc_ok && K <= ce.kappa_acc)
                      : (ce.epilogue_cr_2m_ok && K <= ce.kappa_acc && K <= ce.kappa_com);
        if (ok) {
            CandidateRecord cr;
            cr.rank = ef.rank();
            cr.kappa_acc = ce.kappa_acc;
            cr.kind = FormKind::CustomTable;
            cr.custom_form = ef;
            try_update(ef.modulus, cr);
        }
    }

    return records;
}

std::optional<Form> materialize_record(const Alphabet& alphabet, uint32_t m, const CandidateRecord& cr) {
    if (cr.custom_form.has_value()) return cr.custom_form;
    switch (cr.kind) {
        case FormKind::OneLimb:
            return build_one_limb_form(alphabet, m, cr.limb_radii.empty() ? -1 : cr.limb_radii[0]);
        case FormKind::Schoolbook:
            return build_schoolbook_form(alphabet, m, cr.base, cr.num_limbs, cr.grouping, cr.limb_radii);
        case FormKind::Toom2:
            return build_toom2_form(alphabet, m, cr.base, cr.limb_radii.empty() ? -1 : cr.limb_radii[0]);
        case FormKind::Toom3:
            return build_toom3_form(alphabet, m, cr.base, cr.limb_radii.empty() ? -1 : cr.limb_radii[0]);
        case FormKind::Subset3:
            return build_subset3_form(alphabet, m, cr.base, cr.variant, cr.limb_radii.empty() ? -1 : cr.limb_radii[0]);
        case FormKind::CustomTable:
            return cr.custom_form;
    }
    return std::nullopt;
}

OptimizationResult solve_from_records(
    const Alphabet& alphabet,
    uint64_t K_eval,
    const OptimizerOptions& options,
    const std::map<uint32_t, CandidateRecord>& records,
    uint32_t q_cap_hint) {
    OptimizationResult res;
    res.pool_size = records.size();
    if (records.empty()) return res;

    std::vector<CombinatorialItem> items;
    items.reserve(records.size());
    for (const auto& kv : records) {
        items.push_back({kv.first, kv.second.rank, kv.second.kappa_acc});
    }

    BigUInt target = crt_window_fp64(K_eval, options.extra_bits_d);
    auto sol = solve_combinatorial_program(items, target, q_cap_hint);
    if (!sol.found) return res;

    Configuration cfg;
    cfg.alphabet = alphabet;
    cfg.accumulator = options.accumulator;
    cfg.epilogue_order = options.epilogue_order;
    cfg.extra_bits_d = options.extra_bits_d;
    cfg.channels.reserve(sol.chosen_moduli.size());
    for (uint32_t m : sol.chosen_moduli) {
        auto it = records.find(m);
        if (it == records.end()) return res;
        auto f = materialize_record(alphabet, m, it->second);
        if (!f.has_value()) return res;
        cfg.channels.push_back(std::move(*f));
    }

    res.found = true;
    res.optimal_q = cfg.total_gemms();
    res.tau_cutoff = sol.tau_used;
    res.exactness = check_configuration_exactness(cfg, K_eval, false);
    res.config = std::move(cfg);
    return res;
}

} // namespace

CombinatorialSolution solve_combinatorial_program(
    const std::vector<CombinatorialItem>& pool,
    const BigUInt& target_product,
    uint32_t max_q_hint) {
    auto pruned = prune_dominated_items(pool);
    return solve_recursive(pruned, target_product, max_q_hint, 0);
}

std::vector<PoolEntry> build_candidate_pool(
    const Alphabet& alphabet,
    uint64_t K,
    const OptimizerOptions& options) {
    auto records = build_candidate_records(alphabet, K, options);
    std::vector<PoolEntry> out;
    out.reserve(records.size());
    for (const auto& kv : records) {
        auto f = materialize_record(alphabet, kv.first, kv.second);
        if (f.has_value()) {
            PoolEntry pe;
            pe.modulus = kv.first;
            pe.rank = f->rank();
            pe.kappa_acc = kv.second.kappa_acc;
            pe.form = std::move(*f);
            out.push_back(std::move(pe));
        }
    }
    return out;
}

OptimizationResult optimize_scheme(
    const Alphabet& alphabet,
    uint64_t K,
    const OptimizerOptions& options) {
    OptimizerOptions eff_opt = options;
    if (alphabet.format() == Format::INT8 && options.accumulator == AccumulatorType::INT32 &&
        options.fixed_base == 0) {
        if (r_max_bound(accumulator_bound(options.accumulator), 1, K) >= 64) {
            eff_opt.enable_schoolbook_2 = false;
            eff_opt.enable_toom_2 = false;
            eff_opt.enable_schoolbook_3 = false;
            eff_opt.enable_toom_3 = false;
            eff_opt.enable_subset_3 = false;
        }
    }

    auto base_records = build_candidate_records(alphabet, K, eff_opt);
    auto best = solve_from_records(alphabet, K, eff_opt, base_records, 0);
    if (!best.found || !options.maximize_k_max) {
        return best;
    }

    // Exact K_max maximization theorem:
    // If kappa_rec <= kappa_acc, solve_combinatorial_program already maximized P_M at optimal Q*,
    // so kappa_rec == K_max is ALREADY provably the global maximum K_max at Q*!
    // Zero extra solves needed!
    if (best.exactness.kappa_rec <= best.exactness.kappa_acc) {
        return best;
    }

    // Otherwise (accumulation-limited: kappa_acc < kappa_rec, e.g., INT8 or E4M3):
    // Raising K_max requires shrinking the maximum plane radius strictly below current max radius!
    // Iterate only over discrete radii present in the alphabet below current max radius,
    // stopping the instant Q > target_q!
    const uint32_t target_q = best.optimal_q;
    const int64_t lam = accumulator_bound(eff_opt.accumulator);

    int32_t cur_max_rad = 0;
    for (const auto& ch : best.config.channels) {
        cur_max_rad = std::max(cur_max_rad, ch.channel_radius());
    }

    std::vector<int32_t> distinct_radii;
    for (int32_t v : alphabet.values()) {
        int32_t av = std::abs(v);
        if (av > 0 && av < cur_max_rad) distinct_radii.push_back(av);
    }
    std::sort(distinct_radii.begin(), distinct_radii.end(), std::greater<int32_t>());
    distinct_radii.erase(std::unique(distinct_radii.begin(), distinct_radii.end()), distinct_radii.end());

    // Try shrinking radius step by step (for INT8 we can binary search radii since there are ~128;
    // for FP8/FP6/FP4 there are only ~10-30 distinct radii!)
    // Actually: binary search over distinct_radii works for ALL alphabets in O(log |S|) <= 7 steps!
    // Wait: feasibility at target_q for target_K = min(lam / r^2, best_rec) is monotonic in r?
    // Even simpler: at radius r, K_cap(r) = lam / (r * r); check if pool restricted to radius r
    // achieves cost == target_q at K_eval = max(K, best.exactness.k_max + 1)!
    auto try_radius = [&](int32_t r, OptimizationResult& out_r) -> bool {
        uint64_t k_test = std::max<uint64_t>(K, best.exactness.k_max + 1);
        uint64_t k_r = static_cast<uint64_t>(lam) / (static_cast<uint64_t>(r) * r);
        if (k_r <= best.exactness.k_max) return false;
        auto recs = build_candidate_records(alphabet, k_test, eff_opt, r);
        auto cand = solve_from_records(alphabet, k_test, eff_opt, recs, target_q);
        if (cand.found && cand.optimal_q == target_q && cand.exactness.valid &&
            cand.exactness.k_max > best.exactness.k_max) {
            out_r = std::move(cand);
            return true;
        }
        return false;
    };

    // Binary search over distinct_radii (sorted descending: index 0 is largest r < cur_max_rad)
    size_t lo = 0, hi = distinct_radii.size();
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        OptimizationResult cand;
        if (try_radius(distinct_radii[mid], cand)) {
            best = std::move(cand);
            if (best.exactness.kappa_rec <= best.exactness.kappa_acc) break;
            lo = mid + 1; // try even smaller radius for even larger kappa_acc!
        } else {
            hi = mid;     // radius too small -> Q exceeded target_q or P_M too small
        }
    }

    best.exactness = check_configuration_exactness(best.config, K, false);
    return best;
}

OptimizationResult optimize_scheme(Format fmt, uint64_t K, uint32_t extra_bits_d) {
    auto alpha = Alphabet::from_format(fmt);
    OptimizerOptions opt;
    opt.accumulator = default_accumulator(fmt);
    opt.epilogue_order = EpilogueOrder::ReduceThenCombine;
    opt.extra_bits_d = extra_bits_d;
    opt.maximize_k_max = true;
    return optimize_scheme(alpha, K, opt);
}

std::vector<OptimizationResult> compute_k_frontier(
    const Alphabet& alphabet,
    uint64_t k_start,
    uint64_t k_end,
    const OptimizerOptions& options) {
    std::vector<OptimizationResult> frontier;
    uint64_t k = std::max<uint64_t>(1, k_start);
    OptimizerOptions opt = options;
    opt.maximize_k_max = true;
    while (k <= k_end) {
        auto r = optimize_scheme(alphabet, k, opt);
        if (!r.found) break;
        uint64_t next_k = r.exactness.k_max;
        frontier.push_back(std::move(r));
        if (next_k >= k_end || next_k == std::numeric_limits<uint64_t>::max()) break;
        k = next_k + 1;
    }
    return frontier;
}

Configuration make_preset_int8_optimal(uint64_t K) {
    auto r = optimize_scheme(Format::INT8, K, 0);
    return r.config;
}

Configuration make_preset_ozii_int8() {
    auto i8 = Alphabet::from_format(Format::INT8);
    const uint32_t mods[] = {
        197, 199, 211, 217, 223, 227, 229, 233,
        235, 239, 241, 247, 249, 251, 253, 256
    };
    Configuration cfg;
    cfg.alphabet = i8;
    cfg.accumulator = AccumulatorType::INT32;
    cfg.epilogue_order = EpilogueOrder::ReduceThenCombine;
    for (uint32_t m : mods) {
        auto f = build_one_limb_form(i8, m);
        if (f.has_value()) cfg.channels.push_back(std::move(*f));
    }
    return cfg;
}

Configuration make_preset_ozii_fp8(uint64_t K) {
    auto e4m3 = Alphabet::from_format(Format::E4M3);
    OptimizerOptions opt;
    opt.accumulator = AccumulatorType::FP32;
    opt.epilogue_order = EpilogueOrder::ReduceThenCombine;
    opt.enable_one_limb = false;
    opt.enable_schoolbook_2 = true;
    opt.enable_toom_2 = true;
    opt.enable_schoolbook_3 = false;
    opt.enable_toom_3 = false;
    opt.enable_subset_3 = false;
    opt.fixed_base = 16;
    opt.maximize_k_max = false;
    auto r = optimize_scheme(e4m3, std::max<uint64_t>(K, 65536ULL), opt);
    return r.config;
}

Configuration make_preset_ozii_fp4() {
    auto e2m1 = Alphabet::from_format(Format::E2M1);
    OptimizerOptions opt;
    opt.accumulator = AccumulatorType::FP32;
    opt.epilogue_order = EpilogueOrder::ReduceThenCombine;
    opt.enable_one_limb = false;
    opt.enable_schoolbook_2 = true;
    opt.enable_toom_2 = false;
    opt.enable_schoolbook_3 = false;
    opt.enable_toom_3 = false;
    opt.enable_subset_3 = false;
    opt.fixed_base = 13;
    opt.maximize_k_max = false;
    auto r = optimize_scheme(e2m1, 16384ULL, opt);
    return r.config;
}

} // namespace ozaki
