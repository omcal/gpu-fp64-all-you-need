#include "ozaki/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ozaki {

namespace {

inline double read_matrix(
    Layout layout, Transpose trans,
    const double* X, size_t ldx,
    size_t row, size_t col) noexcept {
    // Effective (row, col) of op(X)
    const size_t r = (trans == Transpose::NoTrans) ? row : col;
    const size_t c = (trans == Transpose::NoTrans) ? col : row;
    return (layout == Layout::RowMajor) ? X[r * ldx + c] : X[c * ldx + r];
}

inline double& write_matrix(
    Layout layout,
    double* C, size_t ldc,
    size_t row, size_t col) noexcept {
    return (layout == Layout::RowMajor) ? C[row * ldc + col] : C[col * ldc + row];
}

inline uint32_t pow2_mod_u32(uint32_t exp, uint32_t m) noexcept {
    uint64_t res = 1 % m;
    uint64_t base = 2 % m;
    while (exp > 0) {
        if (exp & 1u) res = (res * base) % m;
        base = (base * base) % m;
        exp >>= 1;
    }
    return static_cast<uint32_t>(res);
}

inline uint32_t mod_pos_i64(int64_t x, uint32_t m) noexcept {
    int64_t r = x % static_cast<int64_t>(m);
    if (r < 0) r += static_cast<int64_t>(m);
    return static_cast<uint32_t>(r);
}

bool has_non_finite(
    Layout layout, Transpose trans,
    size_t rows, size_t cols,
    const double* X, size_t ldx) noexcept {
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            if (!std::isfinite(read_matrix(layout, trans, X, ldx, i, j))) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

int32_t compute_shared_scale_exponent(double max_abs, uint32_t extra_bits_d) noexcept {
    if (max_abs == 0.0 || !std::isfinite(max_abs)) return 0;
    int exp = 0;
    // frexp(max_abs, &exp) yields m in [0.5, 1.0) with max_abs = m * 2^exp
    // so 2^(exp - 1) <= max_abs < 2^exp.
    // Multiplying by 2^(53 + d - exp) puts max_abs in [2^(52+d), 2^(53+d))!
    (void)std::frexp(max_abs, &exp);
    return static_cast<int32_t>(53 + static_cast<int32_t>(extra_bits_d) - exp);
}

uint32_t scale_trunc_mod(double x, int32_t scale_exp, const BarrettParams& bp) noexcept {
    if (x == 0.0) return 0u;

    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const bool neg = (bits >> 63) != 0;
    const int32_t biased_exp = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    uint64_t mant = bits & ((uint64_t{1} << 52) - 1ULL);

    int32_t raw_exp = 0;
    if (biased_exp == 0) {
        // Subnormal: value = mant * 2^(-1074)
        raw_exp = -1074;
    } else {
        // Normal: value = (2^52 + mant) * 2^(biased_exp - 1075)
        mant |= (uint64_t{1} << 52);
        raw_exp = biased_exp - 1075;
    }

    // Exact integer value before truncation is (-1)^neg * mant * 2^(raw_exp + scale_exp)
    const int32_t shift = raw_exp + scale_exp;
    uint32_t r = 0;
    if (shift < 0) {
        const int32_t rshift = -shift;
        if (rshift >= 53) {
            return 0u; // truncates completely to 0!
        }
        uint64_t int_mag = mant >> rshift; // unsigned right-shift == exact trunc toward zero
        r = barrett_reduce_u53(int_mag, bp);
    } else {
        // shift >= 0 (happens in 53+d extended precision mode):
        // mant * 2^shift is already an exact integer (may exceed 64 bits for large d!).
        uint32_t r_mant = barrett_reduce_u53(mant, bp);
        uint32_t r_pow2 = pow2_mod_u32(static_cast<uint32_t>(shift), bp.modulus);
        r = static_cast<uint32_t>((static_cast<uint64_t>(r_mant) * r_pow2) % bp.modulus);
    }

    if (neg && r != 0) {
        r = bp.modulus - r;
    }
    return r;
}

void native_dgemm(
    Layout layout,
    Transpose trans_a,
    Transpose trans_b,
    size_t M, size_t N, size_t K,
    double alpha,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double beta,
    double* C, size_t ldc) {
    if (M == 0 || N == 0) return;

    if (alpha == 0.0 || K == 0) {
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double& c_ij = write_matrix(layout, C, ldc, i, j);
                c_ij = (beta == 0.0) ? 0.0 : (beta * c_ij);
            }
        }
        return;
    }

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += read_matrix(layout, trans_a, A, lda, i, k) *
                       read_matrix(layout, trans_b, B, ldb, k, j);
            }
            double& c_ij = write_matrix(layout, C, ldc, i, j);
            if (beta == 0.0) {
                c_ij = alpha * sum;
            } else {
                c_ij = alpha * sum + beta * c_ij;
            }
        }
    }
}

Status CompiledPlan::create(
    const Configuration& config,
    CompiledPlan& out_plan,
    bool verify_forms) {
    if (config.channels.empty()) return Status::InvalidConfiguration;
    auto rep = check_configuration_exactness(config, 1, verify_forms);
    if (!rep.valid) return rep.status;

    CrtPlan crt(config.moduli());
    if (!crt.valid()) return Status::InvalidConfiguration;

    std::vector<BarrettParams> bp;
    bp.reserve(config.channels.size());
    for (const auto& ch : config.channels) {
        bp.push_back(make_barrett_params(ch.modulus));
    }

    out_plan.config_ = config;
    out_plan.crt_ = std::move(crt);
    out_plan.barrett_ = std::move(bp);
    out_plan.base_exactness_ = rep;
    return Status::Ok;
}

Engine::Engine(EngineOptions options, std::shared_ptr<GemmBackend> backend)
    : options_(std::move(options)),
      backend_(backend ? std::move(backend) : std::make_shared<CpuReferenceBackend>(false)) {}

void Engine::set_options(EngineOptions options) {
    std::lock_guard<std::mutex> lk(mutex_);
    options_ = std::move(options);
    cached_plans_.clear();
}

Status Engine::get_or_build_plan(uint64_t K, std::shared_ptr<const CompiledPlan>& out_plan) {
    if (K == 0) return Status::InvalidArgument;

    // 1. Explicit configuration path
    if (options_.explicit_config.has_value()) {
        if (cached_plans_.empty()) {
            auto plan = std::make_shared<CompiledPlan>();
            Status st = CompiledPlan::create(*options_.explicit_config, *plan, options_.verify_config_on_build);
            if (st != Status::Ok) return st;
            cached_plans_.push_back(plan);
        }
        out_plan = cached_plans_.front();
        return Status::Ok;
    }

    // 2. Check cached optimal plans (a plan optimal at K0 is valid up to its K_max!)
    for (const auto& p : cached_plans_) {
        const auto& rep = p->base_exactness();
        // If K <= k_max (single pass), OR if slabbing is enabled and K <= kappa_rec
        if (K <= rep.k_max) {
            out_plan = p;
            return Status::Ok;
        }
    }

    // 3. Optimize a scheme for K (using at least K_plan = max(K, 16384) to avoid
    //    re-optimizing on small K while keeping fast pool build & large K_max!)
    const uint64_t k_design = std::max<uint64_t>(K, 16384ULL);
    auto alpha = Alphabet::from_format(options_.format);
    OptimizerOptions opt;
    opt.accumulator = options_.accumulator.value_or(default_accumulator(options_.format));
    opt.epilogue_order = options_.epilogue_order;
    opt.extra_bits_d = options_.extra_bits_d;
    opt.maximize_k_max = true;

    auto res = optimize_scheme(alpha, k_design, opt);
    if (!res.found) {
        // Fallback: try exact K if k_design failed
        res = optimize_scheme(alpha, K, opt);
        if (!res.found) return Status::NoFeasibleScheme;
    }

    auto plan = std::make_shared<CompiledPlan>();
    Status st = CompiledPlan::create(res.config, *plan, options_.verify_config_on_build);
    if (st != Status::Ok) return st;

    cached_plans_.push_back(plan);
    out_plan = plan;
    return Status::Ok;
}

Status Engine::matmul(
    size_t M, size_t N, size_t K,
    const double* A,
    const double* B,
    double* C,
    ExecutionStats* stats) {
    return dgemm(Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                 M, N, K, 1.0, A, K, B, N, 0.0, C, N, stats);
}

Status Engine::dgemm(
    Layout layout,
    Transpose trans_a,
    Transpose trans_b,
    size_t M, size_t N, size_t K,
    double alpha,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double beta,
    double* C, size_t ldc,
    ExecutionStats* stats) {
    if (stats) *stats = ExecutionStats{};
    if (M == 0 || N == 0) return Status::Ok;
    if (!C) return Status::InvalidArgument;

    // Validate leading dimensions
    const size_t min_lda = (layout == Layout::RowMajor)
                               ? ((trans_a == Transpose::NoTrans) ? K : M)
                               : ((trans_a == Transpose::NoTrans) ? M : K);
    const size_t min_ldb = (layout == Layout::RowMajor)
                               ? ((trans_b == Transpose::NoTrans) ? N : K)
                               : ((trans_b == Transpose::NoTrans) ? K : N);
    const size_t min_ldc = (layout == Layout::RowMajor) ? N : M;
    if ((K > 0 && (!A || !B || lda < min_lda || ldb < min_ldb)) || ldc < min_ldc) {
        return Status::InvalidArgument;
    }

    // Standard BLAS alpha == 0 or K == 0 fast path (never reads NaN in C if beta == 0)
    if (alpha == 0.0 || K == 0) {
        native_dgemm(layout, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        if (stats) stats->used_native_fallback = true;
        return Status::Ok;
    }

    // Small-problem native fallback threshold (Section VIII-A/B) or non-finite input safety
    const uint64_t mnk = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    if ((options_.native_fallback_flops_threshold > 0 && mnk < options_.native_fallback_flops_threshold) ||
        !std::isfinite(alpha) || !std::isfinite(beta) ||
        has_non_finite(layout, trans_a, M, K, A, lda) ||
        has_non_finite(layout, trans_b, K, N, B, ldb)) {
        native_dgemm(layout, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        if (stats) stats->used_native_fallback = true;
        return Status::Ok;
    }

    std::lock_guard<std::mutex> lk(mutex_);

    std::shared_ptr<const CompiledPlan> plan;
    Status st = get_or_build_plan(K, plan);
    if (st != Status::Ok) return st;

    const auto& cfg = plan->config();
    const auto& crt = plan->crt();
    const auto& bps = plan->barrett();
    const auto& base_rep = plan->base_exactness();

    // Verify CRT window kappa_rec (cannot be bypassed by slabbing!)
    if (K > base_rep.kappa_rec) {
        return Status::PrecisionExceeded;
    }

    // Determine slab size Kt (Section V-B)
    uint64_t kt_limit = (cfg.epilogue_order == EpilogueOrder::ReduceThenCombine)
                            ? base_rep.kappa_acc
                            : std::min(base_rep.kappa_acc, base_rep.kappa_com);
    if (kt_limit == 0) return Status::PrecisionExceeded;

    uint64_t kt = (options_.slab_kt > 0) ? options_.slab_kt : std::min<uint64_t>(K, kt_limit);
    if (kt > kt_limit) return Status::AccumulatorOverflow;
    if (kt > K) kt = K;

    const size_t num_ch = cfg.num_channels();
    const size_t mn = M * N;

    // Prepare reusable workspace buffers (Section V-A: single channel accumulators reused!)
    size_t max_u_planes = 0, max_v_planes = 0, max_accs = 0;
    for (const auto& ch : cfg.channels) {
        max_u_planes = std::max(max_u_planes, ch.unique_alpha_planes.size());
        max_v_planes = std::max(max_v_planes, ch.unique_beta_planes.size());
        max_accs = std::max(max_accs, ch.accumulators.size());
    }

    workspace_.mu_exp.resize(M);
    workspace_.nu_exp.resize(N);
    workspace_.plane_u.resize(max_u_planes * M * kt);
    workspace_.plane_v.resize(max_v_planes * kt * N);
    workspace_.residues.assign(mn * num_ch, 0u);
    if (cfg.accumulator == AccumulatorType::INT32) {
        workspace_.acc_i32.resize(max_accs * mn);
    } else {
        workspace_.acc_f32.resize(max_accs * mn);
    }

    // =========================================================================
    // PHASE 1: SCALE (Eq. 1)
    // =========================================================================
    for (size_t i = 0; i < M; ++i) {
        double max_abs = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double v = std::fabs(read_matrix(layout, trans_a, A, lda, i, k));
            if (v > max_abs) max_abs = v;
        }
        workspace_.mu_exp[i] = compute_shared_scale_exponent(max_abs, cfg.extra_bits_d);
    }
    for (size_t j = 0; j < N; ++j) {
        double max_abs = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double v = std::fabs(read_matrix(layout, trans_b, B, ldb, k, j));
            if (v > max_abs) max_abs = v;
        }
        workspace_.nu_exp[j] = compute_shared_scale_exponent(max_abs, cfg.extra_bits_d);
    }

    // =========================================================================
    // PHASES 2, 3, 4: REDUCE -> LOW-PRECISION GEMMs -> EPILOGUE (per slab, per channel)
    // =========================================================================
    uint64_t num_slabs = 0;
    uint64_t total_gemms = 0;

    for (size_t k0 = 0; k0 < K; k0 += kt) {
        const size_t k_len = std::min<size_t>(kt, K - k0);
        ++num_slabs;

        for (size_t ch_idx = 0; ch_idx < num_ch; ++ch_idx) {
            const Form& form = cfg.channels[ch_idx];
            const BarrettParams& bp = bps[ch_idx];
            const uint32_t m = form.modulus;
            const size_t n_u = form.unique_alpha_planes.size();
            const size_t n_v = form.unique_beta_planes.size();

            // --- PHASE 2: REDUCE (write each distinct plane once per channel!) ---
            for (size_t i = 0; i < M; ++i) {
                const int32_t s_a = workspace_.mu_exp[i];
                for (size_t dk = 0; dk < k_len; ++dk) {
                    double a_val = read_matrix(layout, trans_a, A, lda, i, k0 + dk);
                    uint32_t r = scale_trunc_mod(a_val, s_a, bp);
                    for (size_t p = 0; p < n_u; ++p) {
                        workspace_.plane_u[(p * M + i) * k_len + dk] = form.unique_alpha_planes[p][r];
                    }
                }
            }
            for (size_t dk = 0; dk < k_len; ++dk) {
                for (size_t j = 0; j < N; ++j) {
                    double b_val = read_matrix(layout, trans_b, B, ldb, k0 + dk, j);
                    uint32_t r = scale_trunc_mod(b_val, workspace_.nu_exp[j], bp);
                    for (size_t p = 0; p < n_v; ++p) {
                        workspace_.plane_v[(p * k_len + dk) * N + j] = form.unique_beta_planes[p][r];
                    }
                }
            }

            // --- PHASE 3: LOW-PRECISION GEMMs (one array per accumulator group) ---
            const size_t n_accs = form.accumulators.size();
            for (size_t a_idx = 0; a_idx < n_accs; ++a_idx) {
                const auto& grp = form.accumulators[a_idx];
                bool first = true;
                for (uint32_t g_idx : grp.gemm_indices) {
                    const int32_t* U_ptr = workspace_.plane_u.data() + form.a_plane_id[g_idx] * M * k_len;
                    const int32_t* V_ptr = workspace_.plane_v.data() + form.b_plane_id[g_idx] * k_len * N;

                    Status gst = Status::Ok;
                    if (cfg.accumulator == AccumulatorType::INT32) {
                        int32_t* C_ptr = workspace_.acc_i32.data() + a_idx * mn;
                        gst = backend_->gemm_i32(M, N, k_len, U_ptr, k_len, V_ptr, N, C_ptr, N, !first);
                    } else {
                        float* C_ptr = workspace_.acc_f32.data() + a_idx * mn;
                        gst = backend_->gemm_f32(M, N, k_len, U_ptr, k_len, V_ptr, N, C_ptr, N, !first);
                    }
                    if (gst != Status::Ok) return gst;
                    ++total_gemms;
                    first = false;
                }
            }

            // --- PHASE 4: EPILOGUE (R |> C or C |> R, plus slab residue accumulation) ---
            std::vector<uint32_t> eta_bar(n_accs);
            for (size_t a_idx = 0; a_idx < n_accs; ++a_idx) {
                eta_bar[a_idx] = mod_pos_i64(form.accumulators[a_idx].weight, m);
            }

            for (size_t idx = 0; idx < mn; ++idx) {
                uint32_t slab_res = 0;
                if (cfg.epilogue_order == EpilogueOrder::ReduceThenCombine) {
                    int64_t comb = 0;
                    for (size_t a_idx = 0; a_idx < n_accs; ++a_idx) {
                        int64_t val = (cfg.accumulator == AccumulatorType::INT32)
                                          ? static_cast<int64_t>(workspace_.acc_i32[a_idx * mn + idx])
                                          : static_cast<int64_t>(workspace_.acc_f32[a_idx * mn + idx]);
                        uint32_t v_mod = mod_pos_i64(val, m);
                        comb += static_cast<int64_t>(eta_bar[a_idx]) * static_cast<int64_t>(v_mod);
                    }
                    slab_res = mod_pos_i64(comb, m);
                } else {
                    // C |> R: combine unreduced in accumulator format, then reduce once
                    int64_t comb = 0;
                    for (size_t a_idx = 0; a_idx < n_accs; ++a_idx) {
                        int64_t val = (cfg.accumulator == AccumulatorType::INT32)
                                          ? static_cast<int64_t>(workspace_.acc_i32[a_idx * mn + idx])
                                          : static_cast<int64_t>(workspace_.acc_f32[a_idx * mn + idx]);
                        comb += form.accumulators[a_idx].weight * val;
                    }
                    slab_res = mod_pos_i64(comb, m);
                }

                // Add slab residue into running residue modulo m (Section V-B)
                uint32_t& run_r = workspace_.residues[idx * num_ch + ch_idx];
                uint32_t sum_r = run_r + slab_res;
                if (sum_r >= m) sum_r -= m;
                run_r = sum_r;
            }
        }
    }

    // =========================================================================
    // PHASE 5: RECONSTRUCT (CRT + single FP64 rounding + unscale + alpha/beta)
    // =========================================================================
    for (size_t i = 0; i < M; ++i) {
        const int32_t s_a = workspace_.mu_exp[i];
        for (size_t j = 0; j < N; ++j) {
            const uint32_t* r_ptr = workspace_.residues.data() + (i * N + j) * num_ch;
            double prod_ij = crt.reconstruct_to_double(r_ptr, s_a + workspace_.nu_exp[j]);

            double& c_ij = write_matrix(layout, C, ldc, i, j);
            if (beta == 0.0) {
                c_ij = (alpha == 1.0) ? prod_ij : (alpha * prod_ij);
            } else {
                c_ij = ((alpha == 1.0) ? prod_ij : (alpha * prod_ij)) + beta * c_ij;
            }
        }
    }

    if (stats) {
        stats->num_channels = static_cast<uint32_t>(num_ch);
        stats->total_gemms_per_slab = cfg.total_gemms();
        stats->num_slabs = num_slabs;
        stats->total_gemms_executed = total_gemms;
        stats->k_max = base_rep.k_max;
        stats->used_native_fallback = false;
    }
    return Status::Ok;
}

} // namespace ozaki
