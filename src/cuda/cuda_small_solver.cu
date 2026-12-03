#include "ozaki/small_solver.hpp"
#include "ozaki/double_float.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace ozaki {
namespace cuda {

namespace {

__device__ __forceinline__ size_t a_idx_dev(size_t b, int r, int c, size_t batch, int n, int layout) {
    if (layout == 0) {
        return b * static_cast<size_t>(n) * static_cast<size_t>(n) + static_cast<size_t>(r) * n + c;
    }
    return (static_cast<size_t>(r) * n + c) * batch + b;
}

__device__ __forceinline__ size_t v_idx_dev(size_t b, int r, size_t batch, int n, int layout) {
    if (layout == 0) {
        return b * static_cast<size_t>(n) + r;
    }
    return static_cast<size_t>(r) * batch + b;
}

__device__ __forceinline__ constexpr int tri_idx_dev(int i, int j) {
    return (i * (i - 1)) / 2 + j;
}

__device__ __forceinline__ constexpr int low_idx_dev(int r, int c) {
    return (r * (r + 1)) / 2 + c;
}

// Constant-cache lookup tables for lower-triangle linear index e -> (row, col), N <= 16 (136 entries)
__device__ __constant__ uint8_t c_low_row[136] = {
    0,
    1,1,
    2,2,2,
    3,3,3,3,
    4,4,4,4,4,
    5,5,5,5,5,5,
    6,6,6,6,6,6,6,
    7,7,7,7,7,7,7,7,
    8,8,8,8,8,8,8,8,8,
    9,9,9,9,9,9,9,9,9,9,
    10,10,10,10,10,10,10,10,10,10,10,
    11,11,11,11,11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12,12,12,12,12,12,
    13,13,13,13,13,13,13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
};

__device__ __constant__ uint8_t c_low_col[136] = {
    0,
    0,1,
    0,1,2,
    0,1,2,3,
    0,1,2,3,4,
    0,1,2,3,4,5,
    0,1,2,3,4,5,6,
    0,1,2,3,4,5,6,7,
    0,1,2,3,4,5,6,7,8,
    0,1,2,3,4,5,6,7,8,9,
    0,1,2,3,4,5,6,7,8,9,10,
    0,1,2,3,4,5,6,7,8,9,10,11,
    0,1,2,3,4,5,6,7,8,9,10,11,12,
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
};

__device__ __forceinline__ bool double_needs_scale_dev(double x) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    const int32_t exp_d = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    return (exp_d != 0 && exp_d != 0x7FF && (exp_d < 980 || exp_d > 1100));
}

// Pure-integer exact power-of-2 exponent scaling (ZERO ldexp -> ZERO stack frame!)
__device__ __forceinline__ double scale_pow2_double_dev(double x, int32_t s) {
    if (s == 0) return x;
    uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    const int32_t exp_d = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    if (exp_d == 0 || exp_d == 0x7FF) return x;
    const int32_t ne = exp_d + s;
    if (ne >= 1 && ne <= 2046) {
        bits = (bits & ~(0x7FFULL << 52)) | (static_cast<uint64_t>(ne) << 52);
        return __longlong_as_double(static_cast<long long>(bits));
    }
    if (ne <= 0) return 0.0;
    const uint64_t inf_bits = (bits & (1ULL << 63)) | (0x7FFULL << 52);
    return __longlong_as_double(static_cast<long long>(inf_bits));
}

__device__ __forceinline__ int32_t auto_scale_shift_dev(uint64_t max_abits) {
    if (max_abits == 0ULL) return 0;
    const int32_t biased = static_cast<int32_t>(max_abits >> 52);
    if (biased == 0x7FF) return 0;
    const int32_t e = (biased > 0) ? (biased - 1022) : (-1010 - __clzll(static_cast<long long>(max_abits)));
    return (e < -20 || e > 20) ? (-e) : 0;
}

// =============================================================================
// Mode 0: Pure Native FP64 LDL^H Baseline (Register-resident 1-thread/system)
// =============================================================================

template <int N>
__global__ void hermitian_solve_fp64_kernel(
    const Complex64* __restrict__ A,
    const Complex64* __restrict__ rhs,
    Complex64* __restrict__ x,
    size_t batch, double diag_load, int layout) {
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    constexpr int NTRI = (N * (N - 1)) / 2 > 0 ? (N * (N - 1)) / 2 : 1;
    double L_re[NTRI], L_im[NTRI];
    double D[N], invD[N];

    #pragma unroll
    for (int j = 0; j < N; ++j) {
        double dj = A[a_idx_dev(b, j, j, batch, N, layout)].re + diag_load;
        #pragma unroll
        for (int k = 0; k < j; ++k) {
            const int jk = tri_idx_dev(j, k);
            const double lr = L_re[jk], li = L_im[jk];
            dj = fma(-(lr * lr + li * li), D[k], dj);
        }
        D[j] = dj;
        const double idj = (dj != 0.0) ? (1.0 / dj) : 0.0;
        invD[j] = idj;

        #pragma unroll
        for (int i = j + 1; i < N; ++i) {
            const Complex64 aij = A[a_idx_dev(b, i, j, batch, N, layout)];
            double sr = aij.re, si = aij.im;
            #pragma unroll
            for (int k = 0; k < j; ++k) {
                const int ik = tri_idx_dev(i, k);
                const int jk = tri_idx_dev(j, k);
                const double dk = D[k];
                const double lir = L_re[ik], lii = L_im[ik];
                const double ljr = L_re[jk], lji = L_im[jk];
                sr = fma(-dk, fma(lir, ljr, lii * lji), sr);
                si = fma(-dk, fma(lii, ljr, -lir * lji), si);
            }
            const int ij = tri_idx_dev(i, j);
            L_re[ij] = sr * idj;
            L_im[ij] = si * idj;
        }
    }

    double yr[N], yi[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const Complex64 bi = rhs[v_idx_dev(b, i, batch, N, layout)];
        double sr = bi.re, si = bi.im;
        #pragma unroll
        for (int k = 0; k < i; ++k) {
            const int ik = tri_idx_dev(i, k);
            sr = fma(-L_re[ik], yr[k], fma(L_im[ik], yi[k], sr));
            si = fma(-L_re[ik], yi[k], fma(-L_im[ik], yr[k], si));
        }
        yr[i] = sr;
        yi[i] = si;
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        yr[i] *= invD[i];
        yi[i] *= invD[i];
    }
    #pragma unroll
    for (int i = N - 1; i >= 0; --i) {
        double sr = yr[i], si = yi[i];
        #pragma unroll
        for (int k = i + 1; k < N; ++k) {
            const int ki = tri_idx_dev(k, i);
            sr = fma(-L_re[ki], yr[k], fma(-L_im[ki], yi[k], sr));
            si = fma(-L_re[ki], yi[k], fma(L_im[ki], yr[k], si));
        }
        yr[i] = sr;
        yi[i] = si;
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        x[v_idx_dev(b, i, batch, N, layout)] = {yr[i], yi[i]};
    }
}

// =============================================================================
// Mode 1: Carson-Higham Mixed-Precision IR (1-Thread/System, 100% FP64 Lane Utilization!)
// FP32 LDL^H factorization + FP32 solves + Row-by-Row FP64 residual (ZERO spills for N <= 8!)
// =============================================================================

template <int N>
__device__ __forceinline__ void ldlh_solve_fp32_dev(
    const float* L_re, const float* L_im, const float* invD,
    float* vr, float* vi) {
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        float sr = vr[i], si = vi[i];
        #pragma unroll
        for (int k = 0; k < i; ++k) {
            const int ik = tri_idx_dev(i, k);
            const float lr = L_re[ik], li = L_im[ik];
            sr = fmaf(-lr, vr[k], fmaf(li, vi[k], sr));
            si = fmaf(-lr, vi[k], fmaf(-li, vr[k], si));
        }
        vr[i] = sr;
        vi[i] = si;
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        vr[i] *= invD[i];
        vi[i] *= invD[i];
    }
    #pragma unroll
    for (int i = N - 1; i >= 0; --i) {
        float sr = vr[i], si = vi[i];
        #pragma unroll
        for (int k = i + 1; k < N; ++k) {
            const int ki = tri_idx_dev(k, i);
            const float lr = L_re[ki], li = L_im[ki];
            sr = fmaf(-lr, vr[k], fmaf(-li, vi[k], sr));
            si = fmaf(-lr, vi[k], fmaf(li, vr[k], si));
        }
        vr[i] = sr;
        vi[i] = si;
    }
}

template <int N>
__global__ void hermitian_solve_mixed_fp64_kernel(
    const Complex64* __restrict__ A,
    const Complex64* __restrict__ rhs,
    Complex64* __restrict__ x,
    size_t batch, int refinement_steps, double diag_load, int layout) {
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    uint64_t max_a = static_cast<uint64_t>(__double_as_longlong(diag_load)) & 0x7FFFFFFFFFFFFFFFULL;
    uint64_t max_b = 0ULL;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const uint64_t da = static_cast<uint64_t>(__double_as_longlong(A[a_idx_dev(b, i, i, batch, N, layout)].re)) & 0x7FFFFFFFFFFFFFFFULL;
        if (da > max_a) max_a = da;
        const Complex64 bi = rhs[v_idx_dev(b, i, batch, N, layout)];
        const uint64_t br = static_cast<uint64_t>(__double_as_longlong(bi.re)) & 0x7FFFFFFFFFFFFFFFULL;
        const uint64_t bmi = static_cast<uint64_t>(__double_as_longlong(bi.im)) & 0x7FFFFFFFFFFFFFFFULL;
        if (br > max_b) max_b = br;
        if (bmi > max_b) max_b = bmi;
    }
    const int32_t s_a = auto_scale_shift_dev(max_a);
    const int32_t s_b = auto_scale_shift_dev(max_b);
    const double dl_s = scale_pow2_double_dev(diag_load, s_a);
    const float dl_f = static_cast<float>(dl_s);

    constexpr int NTRI = (N * (N - 1)) / 2 > 0 ? (N * (N - 1)) / 2 : 1;
    float L_re[NTRI], L_im[NTRI];
    float D[N], invD[N];

    // FP32 LDL^H factorization
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float dj = static_cast<float>(scale_pow2_double_dev(A[a_idx_dev(b, j, j, batch, N, layout)].re, s_a)) + dl_f;
        #pragma unroll
        for (int k = 0; k < j; ++k) {
            const int jk = tri_idx_dev(j, k);
            const float lr = L_re[jk], li = L_im[jk];
            dj = fmaf(-(lr * lr + li * li), D[k], dj);
        }
        D[j] = dj;
        const float idj = (dj != 0.0f) ? __frcp_rn(dj) : 0.0f;
        invD[j] = idj;

        #pragma unroll
        for (int i = j + 1; i < N; ++i) {
            const Complex64 aij = A[a_idx_dev(b, i, j, batch, N, layout)];
            float sr = static_cast<float>(scale_pow2_double_dev(aij.re, s_a));
            float si = static_cast<float>(scale_pow2_double_dev(aij.im, s_a));
            #pragma unroll
            for (int k = 0; k < j; ++k) {
                const int ik = tri_idx_dev(i, k);
                const int jk = tri_idx_dev(j, k);
                const float dk = D[k];
                const float lir = L_re[ik], lii = L_im[ik];
                const float ljr = L_re[jk], lji = L_im[jk];
                sr = fmaf(-dk, fmaf(lir, ljr, lii * lji), sr);
                si = fmaf(-dk, fmaf(lii, ljr, -lir * lji), si);
            }
            const int ij = tri_idx_dev(i, j);
            L_re[ij] = sr * idj;
            L_im[ij] = si * idj;
        }
    }

    float dr[N], di[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const Complex64 bi = rhs[v_idx_dev(b, i, batch, N, layout)];
        dr[i] = static_cast<float>(scale_pow2_double_dev(bi.re, s_b));
        di[i] = static_cast<float>(scale_pow2_double_dev(bi.im, s_b));
    }
    ldlh_solve_fp32_dev<N>(L_re, L_im, invD, dr, di);

    double xr[N], xi[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        xr[i] = static_cast<double>(dr[i]);
        xi[i] = static_cast<double>(di[i]);
    }

    // Symmetric lower-triangle FP64 residual (reads each off-diagonal A(i,j) ONLY ONCE!)
    #pragma unroll 1
    for (int step = 0; step < refinement_steps; ++step) {
        double rr[N], ri[N];
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            const Complex64 bi = rhs[v_idx_dev(b, i, batch, N, layout)];
            const double aii = scale_pow2_double_dev(A[a_idx_dev(b, i, i, batch, N, layout)].re, s_a) + dl_s;
            rr[i] = fma(-aii, xr[i], scale_pow2_double_dev(bi.re, s_b));
            ri[i] = fma(-aii, xi[i], scale_pow2_double_dev(bi.im, s_b));
        }
        #pragma unroll
        for (int i = 1; i < N; ++i) {
            #pragma unroll
            for (int j = 0; j < i; ++j) {
                const Complex64 aij = A[a_idx_dev(b, i, j, batch, N, layout)];
                const double ar = scale_pow2_double_dev(aij.re, s_a);
                const double ai = scale_pow2_double_dev(aij.im, s_a);
                rr[i] = fma(-ar, xr[j], fma(ai, xi[j], rr[i]));
                ri[i] = fma(-ar, xi[j], fma(-ai, xr[j], ri[i]));
                rr[j] = fma(-ar, xr[i], fma(-ai, xi[i], rr[j]));
                ri[j] = fma(-ar, xi[i], fma(ai, xr[i], ri[j]));
            }
        }
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            dr[i] = static_cast<float>(rr[i]);
            di[i] = static_cast<float>(ri[i]);
        }
        ldlh_solve_fp32_dev<N>(L_re, L_im, invD, dr, di);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            xr[i] += static_cast<double>(dr[i]);
            xi[i] += static_cast<double>(di[i]);
        }
    }

    const int32_t s_out = s_a - s_b;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        x[v_idx_dev(b, i, batch, N, layout)] = {
            scale_pow2_double_dev(xr[i], s_out),
            scale_pow2_double_dev(xi[i], s_out)};
    }
}

// =============================================================================
// Mode 2: Coalesced Phase-A Double-Float Converted Sub-Warp Zero-FP64 Solver!
// - Phase A converts A lower-triangle + rhs from double -> cdf64 ONCE in a
//   compact non-unrolled coalesced loop (tiny instruction cache footprint!).
// - Phase B runs 1-lane-per-row FP32 LDL^H + pure-FP32 Double-Float EFT IR
//   entirely in registers with ZERO FP64 ops and ZERO double->df64 conversions!
// =============================================================================

template <int N, int SUBW>
__device__ __forceinline__ void subwarp_ldlh_factor_fp32_dev(
    int r,
    const float* a_row_re, const float* a_row_im,
    float* LU_re, float* LU_im, float& invD_r) {
    float D_all[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float dj = a_row_re[j];
        #pragma unroll
        for (int k = 0; k < j; ++k) {
            const float lr = LU_re[k], li = LU_im[k];
            dj = fmaf(-(lr * lr + li * li), D_all[k], dj);
        }
        dj = __shfl_sync(0xFFFFFFFFu, dj, j, SUBW);
        D_all[j] = dj;
        const float idj = (dj != 0.0f) ? __frcp_rn(dj) : 0.0f;
        if (r == j) invD_r = idj;

        float sr = a_row_re[j];
        float si = a_row_im[j];
        #pragma unroll
        for (int k = 0; k < j; ++k) {
            const float ljr = __shfl_sync(0xFFFFFFFFu, LU_re[k], j, SUBW);
            const float lji = __shfl_sync(0xFFFFFFFFu, LU_im[k], j, SUBW);
            const float dk = D_all[k];
            sr = fmaf(-dk, fmaf(LU_re[k], ljr, LU_im[k] * lji), sr);
            si = fmaf(-dk, fmaf(LU_im[k], ljr, -LU_re[k] * lji), si);
        }
        const float lrj = sr * idj;
        const float lij = si * idj;
        if (r > j && r < N) {
            LU_re[j] = lrj;
            LU_im[j] = lij;
        }
        #pragma unroll
        for (int i = j + 1; i < N; ++i) {
            const float tr = __shfl_sync(0xFFFFFFFFu, lrj, i, SUBW);
            const float ti = __shfl_sync(0xFFFFFFFFu, lij, i, SUBW);
            if (r == j) {
                LU_re[i] = tr;
                LU_im[i] = -ti;
            }
        }
    }
}

template <int N, int SUBW>
__device__ __forceinline__ void subwarp_ldlh_solve_fp32_dev(
    int r,
    const float* LU_re, const float* LU_im, float invD_r,
    float& vr, float& vi) {
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const float ykr = __shfl_sync(0xFFFFFFFFu, vr, k, SUBW);
        const float yki = __shfl_sync(0xFFFFFFFFu, vi, k, SUBW);
        if (r > k && r < N) {
            vr = fmaf(-LU_re[k], ykr, fmaf(LU_im[k], yki, vr));
            vi = fmaf(-LU_re[k], yki, fmaf(-LU_im[k], ykr, vi));
        }
    }
    vr *= invD_r;
    vi *= invD_r;
    #pragma unroll
    for (int k = N - 1; k >= 0; --k) {
        const float xkr = __shfl_sync(0xFFFFFFFFu, vr, k, SUBW);
        const float xki = __shfl_sync(0xFFFFFFFFu, vi, k, SUBW);
        if (r < k) {
            vr = fmaf(-LU_re[k], xkr, fmaf(LU_im[k], xki, vr));
            vi = fmaf(-LU_re[k], xki, fmaf(-LU_im[k], xkr, vi));
        }
    }
}

template <int N, int SUBW, int SYS_PER_BLK>
__global__ void hermitian_solve_subwarp_df64_kernel(
    const Complex64* __restrict__ A,
    const Complex64* __restrict__ rhs,
    Complex64* __restrict__ x,
    size_t batch, int refinement_steps, double diag_load, int layout) {
    constexpr int BLOCK = SYS_PER_BLK * SUBW;
    constexpr int NLOWER = (N * (N + 1)) / 2;
    constexpr int SYS_STRIDE = SYS_PER_BLK + 1;
    // Raw POD shared memory avoids dynamic-init warning; holds cdf64 (16B) in A/B and Complex64 (16B) in C!
    __shared__ float4 sbuf_raw[(NLOWER + N) * SYS_STRIDE];
    __shared__ int s_needs_scale;
    __shared__ int32_t s_sa[SYS_PER_BLK];
    __shared__ int32_t s_sb[SYS_PER_BLK];
    cdf64* sbuf = reinterpret_cast<cdf64*>(sbuf_raw);

    const size_t sys0 = static_cast<size_t>(blockIdx.x) * SYS_PER_BLK;
    const int tid = threadIdx.x;
    if (tid == 0) s_needs_scale = 0;
    __syncthreads();

    // Phase A (Optimistic Fast Path): ALL warps 100% coalesced load + single double->cdf64 conversion!
    // Automatically flags s_needs_scale only if any matrix has extreme exponents (< 1e-13 or > 1e+23).
    const int s_ld = tid & (SYS_PER_BLK - 1);
    const int w_ld = tid / SYS_PER_BLK;
    constexpr int W_STEP = BLOCK / SYS_PER_BLK;
    const bool has_dl = (diag_load != 0.0);
    const df64 dl_df_raw = has_dl ? df64::from_double(diag_load) : df64();

    if (sys0 + s_ld < batch) {
        const size_t sys_ld = sys0 + s_ld;
        int local_extreme = (has_dl && double_needs_scale_dev(diag_load)) ? 1 : 0;
        #pragma unroll 1
        for (int e = w_ld; e < NLOWER; e += W_STEP) {
            const int er = static_cast<int>(c_low_row[e]);
            const int ec = static_cast<int>(c_low_col[e]);
            const Complex64 aij = A[a_idx_dev(sys_ld, er, ec, batch, N, layout)];
            if (er == ec) {
                if (double_needs_scale_dev(aij.re)) local_extreme = 1;
                df64 ar = df64::from_double(aij.re);
                if (has_dl) ar = df_add(ar, dl_df_raw);
                sbuf[e * SYS_STRIDE + s_ld] = cdf64(ar, df64(0.0f, 0.0f));
            } else {
                sbuf[e * SYS_STRIDE + s_ld] = cdf64::from_double(aij.re, aij.im);
            }
        }
        #pragma unroll 1
        for (int i = w_ld; i < N; i += W_STEP) {
            const Complex64 bi = rhs[v_idx_dev(sys_ld, i, batch, N, layout)];
            if (double_needs_scale_dev(bi.re) || double_needs_scale_dev(bi.im)) local_extreme = 1;
            sbuf[(NLOWER + i) * SYS_STRIDE + s_ld] = cdf64::from_double(bi.re, bi.im);
        }
        if (local_extreme) s_needs_scale = 1;
    }
    __syncthreads();

    // Cold path: only runs for extreme-exponent matrices (e.g. 1e-40 or 1e+40)
    const bool scaled = (s_needs_scale != 0);
    if (scaled) {
        if (tid < SYS_PER_BLK) {
            int32_t sa = 0, sb = 0;
            if (sys0 + tid < batch) {
                const size_t sys_c = sys0 + tid;
                uint64_t ma = static_cast<uint64_t>(__double_as_longlong(diag_load)) & 0x7FFFFFFFFFFFFFFFULL;
                uint64_t mb = 0ULL;
                #pragma unroll 1
                for (int i = 0; i < N; ++i) {
                    const uint64_t da = static_cast<uint64_t>(__double_as_longlong(A[a_idx_dev(sys_c, i, i, batch, N, layout)].re)) & 0x7FFFFFFFFFFFFFFFULL;
                    if (da > ma) ma = da;
                    const Complex64 bi = rhs[v_idx_dev(sys_c, i, batch, N, layout)];
                    const uint64_t br = static_cast<uint64_t>(__double_as_longlong(bi.re)) & 0x7FFFFFFFFFFFFFFFULL;
                    const uint64_t bmi = static_cast<uint64_t>(__double_as_longlong(bi.im)) & 0x7FFFFFFFFFFFFFFFULL;
                    if (br > mb) mb = br;
                    if (bmi > mb) mb = bmi;
                }
                sa = auto_scale_shift_dev(ma);
                sb = auto_scale_shift_dev(mb);
            }
            s_sa[tid] = sa;
            s_sb[tid] = sb;
        }
        __syncthreads();

        if (sys0 + s_ld < batch) {
            const size_t sys_ld = sys0 + s_ld;
            const int32_t sa = s_sa[s_ld];
            const int32_t sb = s_sb[s_ld];
            const df64 dl_df = has_dl ? df64::from_double(scale_pow2_double_dev(diag_load, sa)) : df64();
            #pragma unroll 1
            for (int e = w_ld; e < NLOWER; e += W_STEP) {
                const int er = static_cast<int>(c_low_row[e]);
                const int ec = static_cast<int>(c_low_col[e]);
                const Complex64 aij = A[a_idx_dev(sys_ld, er, ec, batch, N, layout)];
                df64 ar = df64::from_double(scale_pow2_double_dev(aij.re, sa));
                df64 ai;
                if (er == ec) {
                    if (has_dl) ar = df_add(ar, dl_df);
                    ai = df64(0.0f, 0.0f);
                } else {
                    ai = df64::from_double(scale_pow2_double_dev(aij.im, sa));
                }
                sbuf[e * SYS_STRIDE + s_ld] = cdf64(ar, ai);
            }
            #pragma unroll 1
            for (int i = w_ld; i < N; i += W_STEP) {
                const Complex64 bi = rhs[v_idx_dev(sys_ld, i, batch, N, layout)];
                sbuf[(NLOWER + i) * SYS_STRIDE + s_ld] = cdf64::from_double(
                    scale_pow2_double_dev(bi.re, sb),
                    scale_pow2_double_dev(bi.im, sb));
            }
        }
        __syncthreads();
    }

    // Phase B: Pure-FP32 Sub-Warp Solve (ZERO double->df64 conversions, ZERO FP64 ops!)
    const int s = tid / SUBW;
    const int r = tid & (SUBW - 1);
    const bool active = (sys0 + s < batch) && (r < N);

    float Ar_hi[N], Ar_lo[N], Ai_hi[N], Ai_lo[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        Ar_hi[j] = 0.0f; Ar_lo[j] = 0.0f;
        Ai_hi[j] = 0.0f; Ai_lo[j] = 0.0f;
    }
    cdf64 b_df;
    if (active) {
        b_df = sbuf[(NLOWER + r) * SYS_STRIDE + s];
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const int e = (j <= r) ? low_idx_dev(r, j) : low_idx_dev(j, r);
            const cdf64 a = sbuf[e * SYS_STRIDE + s];
            Ar_hi[j] = a.re.hi;
            Ar_lo[j] = a.re.lo;
            Ai_hi[j] = (j <= r) ? a.im.hi : -a.im.hi;
            Ai_lo[j] = (j <= r) ? a.im.lo : -a.im.lo;
        }
    }

    float LU_re[N], LU_im[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) { LU_re[j] = 0.0f; LU_im[j] = 0.0f; }
    float invD_r = 0.0f;
    subwarp_ldlh_factor_fp32_dev<N, SUBW>(r, Ar_hi, Ai_hi, LU_re, LU_im, invD_r);

    float vr = b_df.re.hi;
    float vi = b_df.im.hi;
    subwarp_ldlh_solve_fp32_dev<N, SUBW>(r, LU_re, LU_im, invD_r, vr, vi);

    df64 xr(vr, 0.0f), xi(vi, 0.0f);

    #pragma unroll 1
    for (int step = 0; step < refinement_steps; ++step) {
        float ax_rh = 0.0f, ax_rl = 0.0f, ax_ih = 0.0f, ax_il = 0.0f;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float xj_rh = __shfl_sync(0xFFFFFFFFu, xr.hi, j, SUBW);
            const float xj_rl = __shfl_sync(0xFFFFFFFFu, xr.lo, j, SUBW);
            const float xj_ih = __shfl_sync(0xFFFFFFFFu, xi.hi, j, SUBW);
            const float xj_il = __shfl_sync(0xFFFFFFFFu, xi.lo, j, SUBW);
            const cdf64 a_df(df64(Ar_hi[j], Ar_lo[j]), df64(Ai_hi[j], Ai_lo[j]));
            const cdf64 x_j(df64(xj_rh, xj_rl), df64(xj_ih, xj_il));
            cdf_fma_unnorm(a_df, x_j, ax_rh, ax_rl, ax_ih, ax_il);
        }
        vr = df_sub(b_df.re, df_renorm(ax_rh, ax_rl)).hi;
        vi = df_sub(b_df.im, df_renorm(ax_ih, ax_il)).hi;
        subwarp_ldlh_solve_fp32_dev<N, SUBW>(r, LU_re, LU_im, invD_r, vr, vi);
        xr = df_add(xr, vr);
        xi = df_add(xi, vi);
    }

    // Phase C: 100% coalesced writeback via sbuf!
    __syncthreads();
    Complex64* sbuf_c64 = reinterpret_cast<Complex64*>(sbuf_raw);
    if (active) {
        double out_r = xr.to_double();
        double out_i = xi.to_double();
        if (scaled) {
            const int32_t s_out = s_sa[s] - s_sb[s];
            out_r = scale_pow2_double_dev(out_r, s_out);
            out_i = scale_pow2_double_dev(out_i, s_out);
        }
        sbuf_c64[r * SYS_STRIDE + s] = {out_r, out_i};
    }
    __syncthreads();
    if (sys0 + s_ld < batch) {
        const size_t sys_st = sys0 + s_ld;
        #pragma unroll 1
        for (int i = w_ld; i < N; i += W_STEP) {
            x[v_idx_dev(sys_st, i, batch, N, layout)] = sbuf_c64[i * SYS_STRIDE + s_ld];
        }
    }
}

// Direct Zero-Conversion cdf64 Input Sub-Warp Kernel (for chaining DF64 accumulation -> Solve!)
template <int N, int SUBW, int SYS_PER_BLK>
__global__ void hermitian_solve_subwarp_cdf64_direct_kernel(
    const cdf64* __restrict__ A,
    const cdf64* __restrict__ rhs,
    Complex64* __restrict__ x,
    size_t batch, int refinement_steps, df64 dl_df, int has_dl, int layout) {
    constexpr int BLOCK = SYS_PER_BLK * SUBW;
    constexpr int NLOWER = (N * (N + 1)) / 2;
    constexpr int SYS_STRIDE = SYS_PER_BLK + 1;
    __shared__ float4 sbuf_raw[(NLOWER + N) * SYS_STRIDE];
    cdf64* sbuf = reinterpret_cast<cdf64*>(sbuf_raw);

    const size_t sys0 = static_cast<size_t>(blockIdx.x) * SYS_PER_BLK;
    const int tid = threadIdx.x;
    const int s_ld = tid & (SYS_PER_BLK - 1);
    const int w_ld = tid / SYS_PER_BLK;
    constexpr int W_STEP = BLOCK / SYS_PER_BLK;

    // Phase A: Pure 128-bit coalesced copy (ZERO double->df64 conversion!)
    if (sys0 + s_ld < batch) {
        const size_t sys_ld = sys0 + s_ld;
        #pragma unroll 1
        for (int e = w_ld; e < NLOWER; e += W_STEP) {
            const int er = static_cast<int>(c_low_row[e]);
            const int ec = static_cast<int>(c_low_col[e]);
            cdf64 aij = A[a_idx_dev(sys_ld, er, ec, batch, N, layout)];
            if (er == ec) {
                if (has_dl) aij.re = df_add(aij.re, dl_df);
                aij.im = df64(0.0f, 0.0f);
            }
            sbuf[e * SYS_STRIDE + s_ld] = aij;
        }
        #pragma unroll 1
        for (int i = w_ld; i < N; i += W_STEP) {
            sbuf[(NLOWER + i) * SYS_STRIDE + s_ld] = rhs[v_idx_dev(sys_ld, i, batch, N, layout)];
        }
    }
    __syncthreads();

    // Phase B: Pure-FP32 Sub-Warp Solve
    const int s = tid / SUBW;
    const int r = tid & (SUBW - 1);
    const bool active = (sys0 + s < batch) && (r < N);

    float Ar_hi[N], Ar_lo[N], Ai_hi[N], Ai_lo[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        Ar_hi[j] = 0.0f; Ar_lo[j] = 0.0f;
        Ai_hi[j] = 0.0f; Ai_lo[j] = 0.0f;
    }
    cdf64 b_df;
    if (active) {
        b_df = sbuf[(NLOWER + r) * SYS_STRIDE + s];
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const int e = (j <= r) ? low_idx_dev(r, j) : low_idx_dev(j, r);
            const cdf64 a = sbuf[e * SYS_STRIDE + s];
            Ar_hi[j] = a.re.hi; Ar_lo[j] = a.re.lo;
            Ai_hi[j] = (j <= r) ? a.im.hi : -a.im.hi;
            Ai_lo[j] = (j <= r) ? a.im.lo : -a.im.lo;
        }
    }

    float LU_re[N], LU_im[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) { LU_re[j] = 0.0f; LU_im[j] = 0.0f; }
    float invD_r = 0.0f;
    subwarp_ldlh_factor_fp32_dev<N, SUBW>(r, Ar_hi, Ai_hi, LU_re, LU_im, invD_r);

    float vr = b_df.re.hi;
    float vi = b_df.im.hi;
    subwarp_ldlh_solve_fp32_dev<N, SUBW>(r, LU_re, LU_im, invD_r, vr, vi);

    df64 xr(vr, 0.0f), xi(vi, 0.0f);

    #pragma unroll 1
    for (int step = 0; step < refinement_steps; ++step) {
        float ax_rh = 0.0f, ax_rl = 0.0f, ax_ih = 0.0f, ax_il = 0.0f;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float xj_rh = __shfl_sync(0xFFFFFFFFu, xr.hi, j, SUBW);
            const float xj_rl = __shfl_sync(0xFFFFFFFFu, xr.lo, j, SUBW);
            const float xj_ih = __shfl_sync(0xFFFFFFFFu, xi.hi, j, SUBW);
            const float xj_il = __shfl_sync(0xFFFFFFFFu, xi.lo, j, SUBW);
            const cdf64 a_df(df64(Ar_hi[j], Ar_lo[j]), df64(Ai_hi[j], Ai_lo[j]));
            const cdf64 x_j(df64(xj_rh, xj_rl), df64(xj_ih, xj_il));
            cdf_fma_unnorm(a_df, x_j, ax_rh, ax_rl, ax_ih, ax_il);
        }
        vr = df_sub(b_df.re, df_renorm(ax_rh, ax_rl)).hi;
        vi = df_sub(b_df.im, df_renorm(ax_ih, ax_il)).hi;
        subwarp_ldlh_solve_fp32_dev<N, SUBW>(r, LU_re, LU_im, invD_r, vr, vi);
        xr = df_add(xr, vr);
        xi = df_add(xi, vi);
    }

    __syncthreads();
    Complex64* sbuf_c64 = reinterpret_cast<Complex64*>(sbuf_raw);
    if (active) {
        sbuf_c64[r * SYS_STRIDE + s] = {xr.to_double(), xi.to_double()};
    }
    __syncthreads();
    if (sys0 + s_ld < batch) {
        const size_t sys_st = sys0 + s_ld;
        #pragma unroll 1
        for (int i = w_ld; i < N; i += W_STEP) {
            x[v_idx_dev(sys_st, i, batch, N, layout)] = sbuf_c64[i * SYS_STRIDE + s_ld];
        }
    }
}

// Generic fallback for N = 1 or 17..32
__global__ void hermitian_solve_generic_kernel(
    const Complex64* __restrict__ A,
    const Complex64* __restrict__ rhs,
    Complex64* __restrict__ x,
    size_t batch, int n, int mode, int refinement_steps, double diag_load, int layout) {
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    if (mode == 0) {
        double L_re[496], L_im[496], D[32], invD[32], yr[32], yi[32];
        for (int j = 0; j < n; ++j) {
            double dj = A[a_idx_dev(b, j, j, batch, n, layout)].re + diag_load;
            for (int k = 0; k < j; ++k) {
                int jk = tri_idx_dev(j, k);
                dj -= (L_re[jk] * L_re[jk] + L_im[jk] * L_im[jk]) * D[k];
            }
            D[j] = dj;
            invD[j] = (dj != 0.0) ? (1.0 / dj) : 0.0;
            for (int i = j + 1; i < n; ++i) {
                Complex64 aij = A[a_idx_dev(b, i, j, batch, n, layout)];
                double sr = aij.re, si = aij.im;
                for (int k = 0; k < j; ++k) {
                    int ik = tri_idx_dev(i, k), jk = tri_idx_dev(j, k);
                    double dk = D[k];
                    sr -= dk * (L_re[ik] * L_re[jk] + L_im[ik] * L_im[jk]);
                    si -= dk * (L_im[ik] * L_re[jk] - L_re[ik] * L_im[jk]);
                }
                int ij = tri_idx_dev(i, j);
                L_re[ij] = sr * invD[j];
                L_im[ij] = si * invD[j];
            }
        }
        for (int i = 0; i < n; ++i) {
            Complex64 bi = rhs[v_idx_dev(b, i, batch, n, layout)];
            double sr = bi.re, si = bi.im;
            for (int k = 0; k < i; ++k) {
                int ik = tri_idx_dev(i, k);
                sr -= (L_re[ik] * yr[k] - L_im[ik] * yi[k]);
                si -= (L_re[ik] * yi[k] + L_im[ik] * yr[k]);
            }
            yr[i] = sr; yi[i] = si;
        }
        for (int i = 0; i < n; ++i) { yr[i] *= invD[i]; yi[i] *= invD[i]; }
        for (int i = n - 1; i >= 0; --i) {
            double sr = yr[i], si = yi[i];
            for (int k = i + 1; k < n; ++k) {
                int ki = tri_idx_dev(k, i);
                sr -= (L_re[ki] * yr[k] + L_im[ki] * yi[k]);
                si -= (L_re[ki] * yi[k] - L_im[ki] * yr[k]);
            }
            yr[i] = sr; yi[i] = si;
        }
        for (int i = 0; i < n; ++i) x[v_idx_dev(b, i, batch, n, layout)] = {yr[i], yi[i]};
        return;
    }

    float L_re[496], L_im[496], D[32], invD[32], dr[32], di[32];
    const float dl_f = static_cast<float>(diag_load);
    for (int j = 0; j < n; ++j) {
        float dj = static_cast<float>(A[a_idx_dev(b, j, j, batch, n, layout)].re) + dl_f;
        for (int k = 0; k < j; ++k) {
            int jk = tri_idx_dev(j, k);
            dj = fmaf(-(L_re[jk] * L_re[jk] + L_im[jk] * L_im[jk]), D[k], dj);
        }
        D[j] = dj;
        invD[j] = (dj != 0.0f) ? __frcp_rn(dj) : 0.0f;
        for (int i = j + 1; i < n; ++i) {
            Complex64 aij = A[a_idx_dev(b, i, j, batch, n, layout)];
            float sr = static_cast<float>(aij.re), si = static_cast<float>(aij.im);
            for (int k = 0; k < j; ++k) {
                int ik = tri_idx_dev(i, k), jk = tri_idx_dev(j, k);
                float dk = D[k];
                sr = fmaf(-dk, fmaf(L_re[ik], L_re[jk], L_im[ik] * L_im[jk]), sr);
                si = fmaf(-dk, fmaf(L_im[ik], L_re[jk], -L_re[ik] * L_im[jk]), si);
            }
            int ij = tri_idx_dev(i, j);
            L_re[ij] = sr * invD[j];
            L_im[ij] = si * invD[j];
        }
    }

    auto solve_fp32 = [&]() {
        for (int i = 0; i < n; ++i) {
            float sr = dr[i], si = di[i];
            for (int k = 0; k < i; ++k) {
                int ik = tri_idx_dev(i, k);
                sr = fmaf(-L_re[ik], dr[k], fmaf(L_im[ik], di[k], sr));
                si = fmaf(-L_re[ik], di[k], fmaf(-L_im[ik], dr[k], si));
            }
            dr[i] = sr; di[i] = si;
        }
        for (int i = 0; i < n; ++i) { dr[i] *= invD[i]; di[i] *= invD[i]; }
        for (int i = n - 1; i >= 0; --i) {
            float sr = dr[i], si = di[i];
            for (int k = i + 1; k < n; ++k) {
                int ki = tri_idx_dev(k, i);
                sr = fmaf(-L_re[ki], dr[k], fmaf(-L_im[ki], di[k], sr));
                si = fmaf(-L_re[ki], di[k], fmaf(L_im[ki], dr[k], si));
            }
            dr[i] = sr; di[i] = si;
        }
    };

    for (int i = 0; i < n; ++i) {
        Complex64 bi = rhs[v_idx_dev(b, i, batch, n, layout)];
        dr[i] = static_cast<float>(bi.re);
        di[i] = static_cast<float>(bi.im);
    }
    solve_fp32();

    double xr[32], xi[32];
    for (int i = 0; i < n; ++i) { xr[i] = dr[i]; xi[i] = di[i]; }
    for (int step = 0; step < refinement_steps; ++step) {
        for (int i = 0; i < n; ++i) {
            Complex64 bi = rhs[v_idx_dev(b, i, batch, n, layout)];
            double rr = bi.re, ri = bi.im;
            for (int j = 0; j < n; ++j) {
                if (j < i) {
                    Complex64 aij = A[a_idx_dev(b, i, j, batch, n, layout)];
                    rr = fma(-aij.re, xr[j], fma(aij.im, xi[j], rr));
                    ri = fma(-aij.re, xi[j], fma(-aij.im, xr[j], ri));
                } else if (j == i) {
                    double aii = A[a_idx_dev(b, i, i, batch, n, layout)].re + diag_load;
                    rr = fma(-aii, xr[i], rr);
                    ri = fma(-aii, xi[i], ri);
                } else {
                    Complex64 aji = A[a_idx_dev(b, j, i, batch, n, layout)];
                    rr = fma(-aji.re, xr[j], fma(-aji.im, xi[j], rr));
                    ri = fma(-aji.re, xi[j], fma(aji.im, xr[j], ri));
                }
            }
            dr[i] = static_cast<float>(rr);
            di[i] = static_cast<float>(ri);
        }
        solve_fp32();
        for (int i = 0; i < n; ++i) { xr[i] += dr[i]; xi[i] += di[i]; }
    }
    for (int i = 0; i < n; ++i) x[v_idx_dev(b, i, batch, n, layout)] = {xr[i], xi[i]};
}

template <int N, int SUBW, int SYS_PER_BLK>
void launch_specialized(
    const Complex64* d_A, const Complex64* d_rhs, Complex64* d_x,
    size_t batch, HermitianSolverMode mode, int refinement_steps,
    double diag_load, int lay, cudaStream_t stream) {
    if (mode == HermitianSolverMode::NativeFp64) {
        constexpr int BLOCK = 128;
        const unsigned int grid = static_cast<unsigned int>((batch + BLOCK - 1) / BLOCK);
        hermitian_solve_fp64_kernel<N><<<grid, BLOCK, 0, stream>>>(d_A, d_rhs, d_x, batch, diag_load, lay);
        return;
    }
    if (mode == HermitianSolverMode::MixedFp32Fp64) {
        constexpr int BLOCK = 128;
        const unsigned int grid = static_cast<unsigned int>((batch + BLOCK - 1) / BLOCK);
        hermitian_solve_mixed_fp64_kernel<N><<<grid, BLOCK, 0, stream>>>(
            d_A, d_rhs, d_x, batch, refinement_steps, diag_load, lay);
        return;
    }
    constexpr int BLOCK = SYS_PER_BLK * SUBW;
    const unsigned int grid = static_cast<unsigned int>((batch + SYS_PER_BLK - 1) / SYS_PER_BLK);
    hermitian_solve_subwarp_df64_kernel<N, SUBW, SYS_PER_BLK><<<grid, BLOCK, 0, stream>>>(
        d_A, d_rhs, d_x, batch, refinement_steps, diag_load, lay);
}

} // namespace

Status batched_hermitian_solve(
    const Complex64* d_A,
    const Complex64* d_rhs,
    Complex64* d_x,
    size_t batch,
    int n,
    HermitianSolverMode mode,
    int refinement_steps,
    double diag_load,
    BatchLayout layout,
    cudaStream_t stream) {
    if (batch == 0) return Status::Ok;
    if (!d_A || !d_rhs || !d_x || n <= 0 || n > 32 || refinement_steps < 0) {
        return Status::InvalidArgument;
    }

    const int lay = static_cast<int>(layout);
    switch (n) {
        case 2:  launch_specialized<2,  4, 32>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 3:  launch_specialized<3,  4, 32>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 4:  launch_specialized<4,  4, 32>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 5:  launch_specialized<5,  8, 16>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 6:  launch_specialized<6,  8, 16>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 7:  launch_specialized<7,  8, 16>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 8:  launch_specialized<8,  8, 16>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 10: launch_specialized<10, 16, 8>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 12: launch_specialized<12, 16, 8>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        case 16: launch_specialized<16, 16, 8>(d_A, d_rhs, d_x, batch, mode, refinement_steps, diag_load, lay, stream); break;
        default: {
            constexpr int BLOCK = 128;
            const unsigned int grid = static_cast<unsigned int>((batch + BLOCK - 1) / BLOCK);
            hermitian_solve_generic_kernel<<<grid, BLOCK, 0, stream>>>(
                d_A, d_rhs, d_x, batch, n, static_cast<int>(mode), refinement_steps, diag_load, lay);
            break;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

template <int N, int SUBW, int SYS_PER_BLK>
void launch_direct_df64(
    const cdf64* d_A, const cdf64* d_rhs, Complex64* d_x,
    size_t batch, int refinement_steps, df64 dl_df, int has_dl, int lay, cudaStream_t stream) {
    constexpr int BLOCK = SYS_PER_BLK * SUBW;
    const unsigned int grid = static_cast<unsigned int>((batch + SYS_PER_BLK - 1) / SYS_PER_BLK);
    hermitian_solve_subwarp_cdf64_direct_kernel<N, SUBW, SYS_PER_BLK><<<grid, BLOCK, 0, stream>>>(
        d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay);
}

Status batched_hermitian_solve_df64(
    const cdf64* d_A,
    const cdf64* d_rhs,
    Complex64* d_x,
    size_t batch,
    int n,
    int refinement_steps,
    double diag_load,
    BatchLayout layout,
    cudaStream_t stream) {
    if (batch == 0) return Status::Ok;
    if (!d_A || !d_rhs || !d_x || n <= 1 || n > 16 || refinement_steps < 0) {
        return Status::InvalidArgument;
    }
    const df64 dl_df = df64::from_double(diag_load);
    const int has_dl = (diag_load != 0.0) ? 1 : 0;
    const int lay = static_cast<int>(layout);
    switch (n) {
        case 2:  launch_direct_df64<2,  4, 32>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 3:  launch_direct_df64<3,  4, 32>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 4:  launch_direct_df64<4,  4, 32>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 5:  launch_direct_df64<5,  8, 16>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 6:  launch_direct_df64<6,  8, 16>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 7:  launch_direct_df64<7,  8, 16>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 8:  launch_direct_df64<8,  8, 16>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 9:  launch_direct_df64<9,  16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 10: launch_direct_df64<10, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 11: launch_direct_df64<11, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 12: launch_direct_df64<12, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 13: launch_direct_df64<13, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 14: launch_direct_df64<14, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 15: launch_direct_df64<15, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        case 16: launch_direct_df64<16, 16, 8>(d_A, d_rhs, d_x, batch, refinement_steps, dl_df, has_dl, lay, stream); break;
        default: return Status::InvalidArgument;
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

} // namespace cuda
} // namespace ozaki
