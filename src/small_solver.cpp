#include "ozaki/small_solver.hpp"
#include "ozaki/double_float.hpp"

#include <cmath>
#include <vector>

namespace ozaki {
namespace {

inline size_t a_idx(size_t b, int r, int c, size_t batch, int n, BatchLayout layout) {
    if (layout == BatchLayout::Interleaved) {
        return b * static_cast<size_t>(n) * static_cast<size_t>(n) + static_cast<size_t>(r) * n + c;
    }
    return (static_cast<size_t>(r) * n + c) * batch + b;
}

inline size_t v_idx(size_t b, int r, size_t batch, int n, BatchLayout layout) {
    if (layout == BatchLayout::Interleaved) {
        return b * static_cast<size_t>(n) + r;
    }
    return static_cast<size_t>(r) * batch + b;
}

inline int tri_idx(int i, int j) {
    // Strictly lower triangle index for 0 <= j < i
    return (i * (i - 1)) / 2 + j;
}

void solve_one_fp64(
    const Complex64* A, const Complex64* rhs, Complex64* x,
    size_t b, size_t batch, int n, double diag_load, BatchLayout layout) {
    const int ntri = (n * (n - 1)) / 2;
    std::vector<double> L_re(ntri, 0.0), L_im(ntri, 0.0);
    std::vector<double> D(n, 0.0), invD(n, 0.0);

    // LDL^H factorization in FP64
    for (int j = 0; j < n; ++j) {
        double dj = A[a_idx(b, j, j, batch, n, layout)].re + diag_load;
        for (int k = 0; k < j; ++k) {
            const int jk = tri_idx(j, k);
            const double lr = L_re[jk], li = L_im[jk];
            dj -= (lr * lr + li * li) * D[k];
        }
        D[j] = dj;
        invD[j] = (dj != 0.0) ? (1.0 / dj) : 0.0;

        for (int i = j + 1; i < n; ++i) {
            Complex64 aij = A[a_idx(b, i, j, batch, n, layout)];
            double sr = aij.re, si = aij.im;
            for (int k = 0; k < j; ++k) {
                const int ik = tri_idx(i, k);
                const int jk = tri_idx(j, k);
                const double dk = D[k];
                const double lir = L_re[ik], lii = L_im[ik];
                const double ljr = L_re[jk], lji = L_im[jk];
                // L_ik * D_k * conj(L_jk)
                sr -= dk * (lir * ljr + lii * lji);
                si -= dk * (lii * ljr - lir * lji);
            }
            const int ij = tri_idx(i, j);
            L_re[ij] = sr * invD[j];
            L_im[ij] = si * invD[j];
        }
    }

    // Forward solve: L y = rhs
    std::vector<double> yr(n), yi(n);
    for (int i = 0; i < n; ++i) {
        Complex64 bi = rhs[v_idx(b, i, batch, n, layout)];
        double sr = bi.re, si = bi.im;
        for (int k = 0; k < i; ++k) {
            const int ik = tri_idx(i, k);
            sr -= (L_re[ik] * yr[k] - L_im[ik] * yi[k]);
            si -= (L_re[ik] * yi[k] + L_im[ik] * yr[k]);
        }
        yr[i] = sr;
        yi[i] = si;
    }

    // Diagonal scale: z = D^{-1} y
    for (int i = 0; i < n; ++i) {
        yr[i] *= invD[i];
        yi[i] *= invD[i];
    }

    // Backward solve: L^H x = z
    for (int i = n - 1; i >= 0; --i) {
        double sr = yr[i], si = yi[i];
        for (int k = i + 1; k < n; ++k) {
            const int ki = tri_idx(k, i);
            // conj(L_ki) * x_k
            sr -= (L_re[ki] * yr[k] + L_im[ki] * yi[k]);
            si -= (L_re[ki] * yi[k] - L_im[ki] * yr[k]);
        }
        yr[i] = sr;
        yi[i] = si;
    }

    for (int i = 0; i < n; ++i) {
        x[v_idx(b, i, batch, n, layout)] = {yr[i], yi[i]};
    }
}

void factor_and_solve_fp32(
    const std::vector<float>& L_re, const std::vector<float>& L_im,
    const std::vector<float>& invD, int n,
    std::vector<float>& vr, std::vector<float>& vi) {
    // Forward solve L y = v
    for (int i = 0; i < n; ++i) {
        float sr = vr[i], si = vi[i];
        for (int k = 0; k < i; ++k) {
            const int ik = tri_idx(i, k);
            sr -= (L_re[ik] * vr[k] - L_im[ik] * vi[k]);
            si -= (L_re[ik] * vi[k] + L_im[ik] * vr[k]);
        }
        vr[i] = sr;
        vi[i] = si;
    }
    // Diagonal scale
    for (int i = 0; i < n; ++i) {
        vr[i] *= invD[i];
        vi[i] *= invD[i];
    }
    // Backward solve L^H x = z
    for (int i = n - 1; i >= 0; --i) {
        float sr = vr[i], si = vi[i];
        for (int k = i + 1; k < n; ++k) {
            const int ki = tri_idx(k, i);
            sr -= (L_re[ki] * vr[k] + L_im[ki] * vi[k]);
            si -= (L_re[ki] * vi[k] - L_im[ki] * vr[k]);
        }
        vr[i] = sr;
        vi[i] = si;
    }
}

inline int auto_scale_shift_host(double max_abs) {
    if (max_abs == 0.0 || !std::isfinite(max_abs)) return 0;
    int e = 0;
    (void)std::frexp(max_abs, &e);
    return (e < -20 || e > 20) ? (-e) : 0;
}

void solve_one_mixed(
    const Complex64* A, const Complex64* rhs, Complex64* x,
    size_t b, size_t batch, int n,
    HermitianSolverMode mode, int refinement_steps,
    double diag_load, BatchLayout layout) {
    double max_a = std::fabs(diag_load), max_b = 0.0;
    for (int i = 0; i < n; ++i) {
        max_a = std::max(max_a, std::fabs(A[a_idx(b, i, i, batch, n, layout)].re));
        Complex64 bi = rhs[v_idx(b, i, batch, n, layout)];
        max_b = std::max(max_b, std::max(std::fabs(bi.re), std::fabs(bi.im)));
    }
    const int s_a = auto_scale_shift_host(max_a);
    const int s_b = auto_scale_shift_host(max_b);
    const double dl_s = std::ldexp(diag_load, s_a);

    const int ntri = (n * (n - 1)) / 2;
    std::vector<float> L_re(ntri, 0.0f), L_im(ntri, 0.0f);
    std::vector<float> D(n, 0.0f), invD(n, 0.0f);

    // 1. FP32 LDL^H factorization
    for (int j = 0; j < n; ++j) {
        float dj = static_cast<float>(std::ldexp(A[a_idx(b, j, j, batch, n, layout)].re, s_a) + dl_s);
        for (int k = 0; k < j; ++k) {
            const int jk = tri_idx(j, k);
            const float lr = L_re[jk], li = L_im[jk];
            dj -= (lr * lr + li * li) * D[k];
        }
        D[j] = dj;
        invD[j] = (dj != 0.0f) ? (1.0f / dj) : 0.0f;

        for (int i = j + 1; i < n; ++i) {
            Complex64 aij = A[a_idx(b, i, j, batch, n, layout)];
            float sr = static_cast<float>(std::ldexp(aij.re, s_a));
            float si = static_cast<float>(std::ldexp(aij.im, s_a));
            for (int k = 0; k < j; ++k) {
                const int ik = tri_idx(i, k);
                const int jk = tri_idx(j, k);
                const float dk = D[k];
                const float lir = L_re[ik], lii = L_im[ik];
                const float ljr = L_re[jk], lji = L_im[jk];
                sr -= dk * (lir * ljr + lii * lji);
                si -= dk * (lii * ljr - lir * lji);
            }
            const int ij = tri_idx(i, j);
            L_re[ij] = sr * invD[j];
            L_im[ij] = si * invD[j];
        }
    }

    // 2. Initial FP32 solve
    std::vector<float> dr(n), di(n);
    for (int i = 0; i < n; ++i) {
        Complex64 bi = rhs[v_idx(b, i, batch, n, layout)];
        dr[i] = static_cast<float>(std::ldexp(bi.re, s_b));
        di[i] = static_cast<float>(std::ldexp(bi.im, s_b));
    }
    factor_and_solve_fp32(L_re, L_im, invD, n, dr, di);

    if (mode == HermitianSolverMode::MixedFp32Fp64) {
        std::vector<double> xr(n), xi(n);
        for (int i = 0; i < n; ++i) {
            xr[i] = static_cast<double>(dr[i]);
            xi[i] = static_cast<double>(di[i]);
        }

        for (int step = 0; step < refinement_steps; ++step) {
            for (int i = 0; i < n; ++i) {
                Complex64 bi = rhs[v_idx(b, i, batch, n, layout)];
                double rr = std::ldexp(bi.re, s_b), ri = std::ldexp(bi.im, s_b);
                for (int j = 0; j < n; ++j) {
                    if (j < i) {
                        Complex64 aij = A[a_idx(b, i, j, batch, n, layout)];
                        double ar = std::ldexp(aij.re, s_a), ai = std::ldexp(aij.im, s_a);
                        rr -= (ar * xr[j] - ai * xi[j]);
                        ri -= (ar * xi[j] + ai * xr[j]);
                    } else if (j == i) {
                        double aii = std::ldexp(A[a_idx(b, i, i, batch, n, layout)].re, s_a) + dl_s;
                        rr -= aii * xr[i];
                        ri -= aii * xi[i];
                    } else {
                        Complex64 aji = A[a_idx(b, j, i, batch, n, layout)];
                        double ar = std::ldexp(aji.re, s_a), ai = std::ldexp(aji.im, s_a);
                        rr -= (ar * xr[j] + ai * xi[j]);
                        ri -= (ar * xi[j] - ai * xr[j]);
                    }
                }
                dr[i] = static_cast<float>(rr);
                di[i] = static_cast<float>(ri);
            }
            factor_and_solve_fp32(L_re, L_im, invD, n, dr, di);
            for (int i = 0; i < n; ++i) {
                xr[i] += static_cast<double>(dr[i]);
                xi[i] += static_cast<double>(di[i]);
            }
        }
        const int s_out = s_a - s_b;
        for (int i = 0; i < n; ++i) {
            x[v_idx(b, i, batch, n, layout)] = {std::ldexp(xr[i], s_out), std::ldexp(xi[i], s_out)};
        }
    } else {
        std::vector<cdf64> xc(n);
        for (int i = 0; i < n; ++i) {
            xc[i] = cdf64(df64(dr[i], 0.0f), df64(di[i], 0.0f));
        }

        for (int step = 0; step < refinement_steps; ++step) {
            for (int i = 0; i < n; ++i) {
                float ax_re_hi = 0.0f, ax_re_lo = 0.0f;
                float ax_im_hi = 0.0f, ax_im_lo = 0.0f;

                for (int j = 0; j < n; ++j) {
                    if (j < i) {
                        Complex64 aij = A[a_idx(b, i, j, batch, n, layout)];
                        cdf64 a_df = cdf64::from_double(std::ldexp(aij.re, s_a), std::ldexp(aij.im, s_a));
                        cdf_fma_unnorm(a_df, xc[j], ax_re_hi, ax_re_lo, ax_im_hi, ax_im_lo);
                    } else if (j == i) {
                        df64 d_df = df64::from_double(std::ldexp(A[a_idx(b, i, i, batch, n, layout)].re, s_a) + dl_s);
                        df_fma_unnorm(d_df, xc[i].re, ax_re_hi, ax_re_lo);
                        df_fma_unnorm(d_df, xc[i].im, ax_im_hi, ax_im_lo);
                    } else {
                        Complex64 aji = A[a_idx(b, j, i, batch, n, layout)];
                        cdf64 a_df = cdf64::from_double(std::ldexp(aji.re, s_a), std::ldexp(aji.im, s_a));
                        cdf_conj_fma_unnorm(a_df, xc[j], ax_re_hi, ax_re_lo, ax_im_hi, ax_im_lo);
                    }
                }
                Complex64 bi = rhs[v_idx(b, i, batch, n, layout)];
                cdf64 b_df = cdf64::from_double(std::ldexp(bi.re, s_b), std::ldexp(bi.im, s_b));
                df64 rr = df_sub(b_df.re, df_renorm(ax_re_hi, ax_re_lo));
                df64 ri = df_sub(b_df.im, df_renorm(ax_im_hi, ax_im_lo));
                dr[i] = rr.hi;
                di[i] = ri.hi;
            }
            factor_and_solve_fp32(L_re, L_im, invD, n, dr, di);
            for (int i = 0; i < n; ++i) {
                xc[i].re = df_add(xc[i].re, dr[i]);
                xc[i].im = df_add(xc[i].im, di[i]);
            }
        }
        const int s_out = s_a - s_b;
        for (int i = 0; i < n; ++i) {
            x[v_idx(b, i, batch, n, layout)] = {
                std::ldexp(xc[i].re.to_double(), s_out),
                std::ldexp(xc[i].im.to_double(), s_out)};
        }
    }
}

} // namespace

Status batched_hermitian_solve(
    const Complex64* A,
    const Complex64* rhs,
    Complex64* x,
    size_t batch,
    int n,
    HermitianSolverMode mode,
    int refinement_steps,
    double diag_load,
    BatchLayout layout) {
    if (batch == 0) return Status::Ok;
    if (!A || !rhs || !x || n <= 0 || n > 32 || refinement_steps < 0) {
        return Status::InvalidArgument;
    }

    for (size_t b = 0; b < batch; ++b) {
        if (mode == HermitianSolverMode::NativeFp64) {
            solve_one_fp64(A, rhs, x, b, batch, n, diag_load, layout);
        } else {
            solve_one_mixed(A, rhs, x, b, batch, n, mode, refinement_steps, diag_load, layout);
        }
    }
    return Status::Ok;
}

Status batched_hermitian_solve_df64(
    const cdf64* A,
    const cdf64* rhs,
    Complex64* x,
    size_t batch,
    int n,
    int refinement_steps,
    double diag_load,
    BatchLayout layout) {
    if (batch == 0) return Status::Ok;
    if (!A || !rhs || !x || n <= 0 || n > 32 || refinement_steps < 0) {
        return Status::InvalidArgument;
    }
    const size_t total_a = batch * static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t total_v = batch * static_cast<size_t>(n);
    std::vector<Complex64> A_c64(total_a), rhs_c64(total_v);
    for (size_t i = 0; i < total_a; ++i) A_c64[i] = {A[i].re.to_double(), A[i].im.to_double()};
    for (size_t i = 0; i < total_v; ++i) rhs_c64[i] = {rhs[i].re.to_double(), rhs[i].im.to_double()};
    return batched_hermitian_solve(
        A_c64.data(), rhs_c64.data(), x, batch, n,
        HermitianSolverMode::MixedFp32DoubleFloat, refinement_steps, diag_load, layout);
}

} // namespace ozaki
