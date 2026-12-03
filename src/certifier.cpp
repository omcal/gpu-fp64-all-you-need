#include "ozaki/certifier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ozaki {

namespace {

bool is_prime_u32(uint32_t n) noexcept {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if (n % 2 == 0 || n % 3 == 0) return false;
    for (uint32_t d = 5; d * d <= n; d += 6) {
        if (n % d == 0 || n % (d + 2) == 0) return false;
    }
    return true;
}

// Check if n = 2 weights (1, c) exist mod prime p so {s1 + c*s2 mod p} covers all p classes
bool prime_covered_by_two_terms(const std::vector<uint32_t>& S_mod, uint32_t p) {
    const size_t sz = S_mod.size();
    if (sz * sz < p) return false;
    std::vector<uint32_t> stamp(p, 0);
    uint32_t gen = 0;
    for (uint32_t c = 1; c < p; ++c) {
        ++gen;
        uint32_t cnt = 0;
        for (size_t i = 0; i < sz; ++i) {
            uint32_t base = S_mod[i];
            for (size_t j = 0; j < sz; ++j) {
                uint32_t r = (base + c * S_mod[j]) % p;
                if (stamp[r] != gen) {
                    stamp[r] = gen;
                    if (++cnt == p) return true;
                }
            }
        }
    }
    return false;
}

} // namespace

uint32_t counting_lower_bound_general(
    const Alphabet& alphabet,
    uint64_t K,
    const BigUInt& B_A,
    const BigUInt& B_B) {
    if (alphabet.size() <= 1 || K == 0) return 0;
    // Q >= ceil(log2(2*K*B_A*B_B + 1) / log2(|S|)) (Section III-F, Example 3)
    BigUInt window_plus_1 = crt_window_general(K, B_A, B_B) + BigUInt(1);
    // Exact integer check: smallest Q such that |S|^Q >= window_plus_1
    const uint64_t base = static_cast<uint64_t>(alphabet.size());
    BigUInt cur(1);
    uint32_t q = 0;
    while (cur < window_plus_1) {
        cur *= base;
        ++q;
    }
    return q;
}

uint32_t counting_lower_bound(
    const Alphabet& alphabet,
    uint64_t K,
    uint32_t extra_bits_d) {
    // Paper Eq. (7): P_M >= K * 2^(107 + 2*d) + 1
    if (alphabet.size() <= 1 || K == 0) return 0;
    BigUInt min_P = crt_window_fp64(K, extra_bits_d) + BigUInt(1);
    const uint64_t base = static_cast<uint64_t>(alphabet.size());
    BigUInt cur(1);
    uint32_t q = 0;
    while (cur < min_P) {
        cur *= base;
        ++q;
    }
    return q;
}

uint32_t decoder_product_lower_bound(
    const Alphabet& alphabet,
    double log2_distinct_targets) {
    size_t prod_cnt = alphabet.distinct_product_count();
    if (prod_cnt <= 1 || log2_distinct_targets <= 0.0) return 0;
    double log2_ss = std::log2(static_cast<double>(prod_cnt));
    return static_cast<uint32_t>(std::ceil(log2_distinct_targets / log2_ss));
}

uint32_t prime_span_number_lower_bound(const Alphabet& alphabet, uint32_t prime_p) {
    if (prime_p < 2) return 1;
    // Count distinct classes of S mod p
    std::vector<uint8_t> seen(prime_p, 0);
    std::vector<uint32_t> S_mod;
    for (int32_t v : alphabet.values()) {
        int64_t r = v % static_cast<int64_t>(prime_p);
        if (r < 0) r += prime_p;
        if (!seen[static_cast<size_t>(r)]) {
            seen[static_cast<size_t>(r)] = 1;
            S_mod.push_back(static_cast<uint32_t>(r));
        }
    }
    const uint64_t k = S_mod.size();
    if (k >= prime_p) return 1;

    // Counting lower bound on N_S(p): k^n >= p => n >= ceil(log(p)/log(k))
    uint32_t n_lb = 1;
    uint64_t cap = k;
    while (cap < prime_p) {
        if (cap > UINT64_MAX / k) {
            ++n_lb;
            break;
        }
        cap *= k;
        ++n_lb;
    }

    // Refine n=2 exactly for small alphabets/primes: if n_lb == 2 and no 2-term linear combo covers p,
    // then N_S(p) >= 3!
    if (n_lb == 2 && k <= 20 && prime_p <= 256) {
        if (!prime_covered_by_two_terms(S_mod, prime_p)) {
            return 3;
        }
    }
    return n_lb;
}

uint32_t rank_lower_bound_mod(const Alphabet& alphabet, uint32_t m) {
    if (m < 2) return 1;
    // 1. Completeness check: if S is complete mod m, rank can be 1; otherwise >= 2
    uint32_t lb = alphabet.is_complete_mod(m) ? 1u : 2u;

    // 2. Prime-divisor and prime-power lower bounds (Section III-F):
    //    Any form mod m is also a valid form mod every divisor d | m.
    //    - At every prime p | m: rank >= 2 * N_S(p) - 1.
    //    - At every prime power p^e | m (e >= 2) where S is not complete mod p^e:
    //      A rank-2 form requires a split 1 <= k <= e-1 (a = e - k) such that
    //      S is complete mod p^k and mod p^a, AND for every class r mod p^k the
    //      multiplicities n_k(r) = #{s in S : s == r (mod p^k)} satisfy
    //      min_r n_k(r) * max_r n_k(r) >= p^a (pigeonhole over lifts t0 + p^k t1).
    //      If no split satisfies this, rank_S(p^e) >= 3!
    uint32_t tmp = m;
    for (uint32_t d = 2; d * d <= tmp; ++d) {
        if (tmp % d == 0) {
            uint32_t e = 0;
            uint32_t pe = 1;
            while (tmp % d == 0) {
                tmp /= d;
                pe *= d;
                ++e;
            }
            uint32_t ns = prime_span_number_lower_bound(alphabet, d);
            uint32_t prime_lb = (ns >= 1) ? (2u * ns - 1u) : 1u;
            lb = std::max(lb, prime_lb);

            if (e >= 2 && lb < 3u && !alphabet.is_complete_mod(pe)) {
                bool rank2_split_possible = false;
                uint32_t pk = 1;
                for (uint32_t k = 1; k < e; ++k) {
                    pk *= d;
                    uint32_t pa = pe / pk;
                    if (!alphabet.is_complete_mod(pk) || !alphabet.is_complete_mod(pa)) {
                        continue;
                    }
                    // Count multiplicities n_k(r) = #{s in S : s == r (mod p^k)}
                    std::vector<uint32_t> mult(pk, 0);
                    for (int32_t v : alphabet.values()) {
                        int64_t r = v % static_cast<int64_t>(pk);
                        if (r < 0) r += pk;
                        ++mult[static_cast<size_t>(r)];
                    }
                    uint32_t n_min = *std::min_element(mult.begin(), mult.end());
                    uint32_t n_max = *std::max_element(mult.begin(), mult.end());
                    if (static_cast<uint64_t>(n_min) * n_max >= pa) {
                        rank2_split_possible = true;
                        break;
                    }
                }
                if (!rank2_split_possible) {
                    lb = 3u;
                }
            }
        }
    }
    if (tmp > 1) {
        uint32_t ns = prime_span_number_lower_bound(alphabet, tmp);
        uint32_t prime_lb = (ns >= 1) ? (2u * ns - 1u) : 1u;
        lb = std::max(lb, prime_lb);
    }

    // 3. Universal injective-tuple counting bound (holds for ALL moduli, prime or composite!):
    //    At u = 1, t == sum_{k=1}^r (lambda_k * beta_k(1)) * alpha_k(t) (mod m) must take all m
    //    distinct values as t ranges over Z/m, so |S_mod|^r >= m!
    {
        uint32_t k_classes = alphabet.distinct_classes_mod(m);
        if (k_classes > 0) {
            uint32_t count_lb = 1;
            uint64_t cap = k_classes;
            while (cap < m) {
                if (cap > UINT64_MAX / k_classes) {
                    ++count_lb;
                    break;
                }
                cap *= k_classes;
                ++count_lb;
            }
            lb = std::max(lb, count_lb);
        }
    }

    // 4. For small alphabets & moduli where lb == 2, check if ANY 2-term linear combination
    //    {c1*s1 + c2*s2 mod m} with gcd(c1, c2, m) = 1 can cover all m classes (necessary for rank 2!).
    if (lb == 2 && alphabet.size() <= 20 && m <= 256) {
        std::vector<uint8_t> seen(m, 0);
        std::vector<uint32_t> S_mod;
        for (int32_t v : alphabet.values()) {
            int64_t r = v % static_cast<int64_t>(m);
            if (r < 0) r += m;
            if (!seen[static_cast<size_t>(r)]) {
                seen[static_cast<size_t>(r)] = 1;
                S_mod.push_back(static_cast<uint32_t>(r));
            }
        }
        // Check if (1, c) or (d, c) covers all m classes:
        // Note: if gcd(c1, m) = g, then c2 must have gcd(c2, g) = 1.
        // Necessary condition: at least one pair (c1, c2) with c1 | m covers Z/m.
        bool two_term_possible = false;
        std::vector<uint32_t> stamp(m, 0);
        uint32_t gen = 0;
        for (uint32_t c1 = 1; c1 <= m && !two_term_possible; ++c1) {
            if (m % c1 != 0) continue; // only need representatives of divisor classes for c1
            for (uint32_t c2 = 1; c2 < m; ++c2) {
                if (gcd_u64(c1, gcd_u64(c2, m)) != 1ULL) continue;
                ++gen;
                uint32_t cnt = 0;
                for (uint32_t s1 : S_mod) {
                    uint32_t a = (c1 * s1) % m;
                    for (uint32_t s2 : S_mod) {
                        uint32_t r = (a + c2 * s2) % m;
                        if (stamp[r] != gen) {
                            stamp[r] = gen;
                            if (++cnt == m) {
                                two_term_possible = true;
                                break;
                            }
                        }
                    }
                    if (two_term_possible) break;
                }
                if (two_term_possible) break;
            }
        }
        if (!two_term_possible) {
            lb = 3;
        }
    }

    return lb;
}

CertificateResult certify_configuration(
    const Configuration& config,
    uint64_t K,
    uint32_t max_composite_m,
    uint32_t max_prime_m) {
    CertificateResult res;
    res.config_q = config.total_gemms();
    res.counting_bound_q = counting_lower_bound(config.alphabet, K, config.extra_bits_d);
    res.max_modulus_covered = std::max(max_composite_m, max_prime_m);

    // Check that all moduli of config lie inside the certificate domain D
    bool config_in_domain = true;
    for (uint32_t m : config.moduli()) {
        bool in_d = (m <= max_composite_m) || (m <= max_prime_m && is_prime_u32(m));
        if (!in_d) {
            config_in_domain = false;
            break;
        }
    }

    // Build lower-bound pool D with q_m = L(m) <= rank_S(m)
    std::vector<CombinatorialItem> lb_pool;
    lb_pool.reserve(max_composite_m);
    for (uint32_t m = 2; m <= max_composite_m; ++m) {
        uint32_t lm = rank_lower_bound_mod(config.alphabet, m);
        lb_pool.push_back({m, lm, 0});
    }

    // Add primes in (max_composite_m, max_prime_m] if requested:
    // For each rank bucket r = 2*n - 1, only the top ~40 largest primes in that bucket can
    // ever improve the knapsack over H!
    if (max_prime_m > max_composite_m) {
        const uint64_t s_sz = static_cast<uint64_t>(config.alphabet.size());
        // Group prime upper thresholds by n = 1, 2, 3, ... (boundary s_sz^n)
        uint64_t prev_b = max_composite_m;
        uint64_t cur_b = s_sz;
        uint32_t n = 1;
        while (prev_b < max_prime_m) {
            while (cur_b <= prev_b && cur_b <= max_prime_m) {
                if (cur_b > max_prime_m / s_sz) {
                    cur_b = max_prime_m;
                    ++n;
                    break;
                }
                cur_b *= s_sz;
                ++n;
            }
            uint32_t hi = static_cast<uint32_t>(std::min<uint64_t>(cur_b, max_prime_m));
            uint32_t lb_r = 2u * n - 1u;
            // Take top 32 primes <= hi above prev_b
            uint32_t taken = 0;
            for (uint32_t p = hi; p > prev_b && taken < 32; --p) {
                if (is_prime_u32(p)) {
                    lb_pool.push_back({p, lb_r, 0});
                    ++taken;
                }
            }
            if (hi >= max_prime_m) break;
            prev_b = hi;
        }
    }

    BigUInt target = crt_window_fp64(K, config.extra_bits_d);
    auto sol = solve_combinatorial_program(lb_pool, target, res.config_q);
    if (sol.found) {
        res.lower_bound_q = std::max(sol.min_cost, res.counting_bound_q);
        res.lb_witness_moduli = std::move(sol.chosen_moduli);
    } else {
        res.lower_bound_q = res.counting_bound_q;
    }

    auto rep = check_configuration_exactness(config, K, false);
    res.certified_optimal =
        config_in_domain && rep.valid && (res.lower_bound_q == res.config_q);
    return res;
}

} // namespace ozaki
