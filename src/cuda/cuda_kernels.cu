#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ozaki {
namespace cuda {
namespace kernels {

struct DeviceBarrett {
    uint32_t modulus;
    uint32_t mu32;
    uint32_t pow2_27_mod;
};

struct DeviceCrtConst {
    uint32_t num_channels;
    uint64_t P_5[5];
    uint64_t half_P_5[5];
    uint64_t neg_bound_5[5];
};

// =============================================================================
// Device Math Helpers (Zero-Division Barrett & Bit-Exact Mirror of CPU Engine)
// =============================================================================

__device__ __forceinline__ int32_t compute_shared_scale_exp_dev(
    double max_abs, uint32_t extra_bits_d) {
    if (max_abs == 0.0 || !isfinite(max_abs)) return 0;
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(max_abs));
    const int32_t biased = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    int32_t frexp_exp = 0;
    if (biased > 0) {
        frexp_exp = biased - 1022;
    } else {
        uint64_t mant = bits & ((1ULL << 52) - 1ULL);
        int lz = __clzll(static_cast<long long>(mant));
        frexp_exp = -1010 - lz;
    }
    return 53 + static_cast<int32_t>(extra_bits_d) - frexp_exp;
}

__device__ __forceinline__ uint32_t barrett_u32_dev(uint32_t x, DeviceBarrett bp) {
    uint32_t q = __umulhi(x, bp.mu32);
    uint32_t r = x - q * bp.modulus;
    if (r >= bp.modulus) r -= bp.modulus;
    if (r >= bp.modulus) r -= bp.modulus;
    return r;
}

__device__ __forceinline__ uint32_t barrett_u53_dev(uint64_t v, DeviceBarrett bp) {
    if (bp.modulus <= 4096u) {
        uint32_t hi = static_cast<uint32_t>(v >> 27);
        uint32_t lo = static_cast<uint32_t>(v & ((1ULL << 27) - 1ULL));
        uint32_t r_hi = barrett_u32_dev(hi, bp);
        uint32_t mid = r_hi * bp.pow2_27_mod + lo;
        return barrett_u32_dev(mid, bp);
    }
    return static_cast<uint32_t>(v % bp.modulus);
}

__device__ __forceinline__ uint32_t pow2_mod_dev(uint32_t exp, uint32_t m) {
    uint64_t res = 1 % m;
    uint64_t base = 2 % m;
    while (exp > 0) {
        if (exp & 1u) res = (res * base) % m;
        base = (base * base) % m;
        exp >>= 1;
    }
    return static_cast<uint32_t>(res);
}

__device__ __forceinline__ uint32_t scale_trunc_mod_dev(
    double x, int32_t scale_exp, DeviceBarrett bp) {
    if (x == 0.0) return 0u;
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    const bool neg = (bits >> 63) != 0;
    const int32_t biased_exp = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    uint64_t mant = bits & ((1ULL << 52) - 1ULL);

    int32_t raw_exp = 0;
    if (biased_exp == 0) {
        raw_exp = -1074;
    } else {
        mant |= (1ULL << 52);
        raw_exp = biased_exp - 1075;
    }

    const int32_t shift = raw_exp + scale_exp;
    uint32_t r = 0;
    if (shift < 0) {
        const int32_t rshift = -shift;
        if (rshift >= 53) return 0u;
        r = barrett_u53_dev(mant >> rshift, bp);
    } else {
        uint32_t r_mant = barrett_u53_dev(mant, bp);
        uint32_t r_pow2 = pow2_mod_dev(static_cast<uint32_t>(shift), bp.modulus);
        r = barrett_u32_dev(r_mant * r_pow2, bp);
    }

    if (neg && r != 0u) r = bp.modulus - r;
    return r;
}

__device__ __forceinline__ int8_t to_balanced_int8_dev(uint32_t r, uint32_t m) {
    const uint32_t half = (m - 1u) >> 1;
    const int32_t bal = (r > half) ? (static_cast<int32_t>(r) - static_cast<int32_t>(m))
                                   : static_cast<int32_t>(r);
    return static_cast<int8_t>(bal);
}

// Unpack a double ONCE for fused multi-channel reduction across B moduli!
struct UnpackedFp64 {
    bool is_zero;
    bool neg;
    int32_t shift; // raw_exp + scale_exp
    uint64_t mant; // 53-bit significand (or shifted int_mag when shift < 0)
};

__device__ __forceinline__ UnpackedFp64 unpack_scaled_fp64_dev(double x, int32_t scale_exp) {
    UnpackedFp64 u{};
    if (x == 0.0) {
        u.is_zero = true;
        return u;
    }
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    u.neg = (bits >> 63) != 0;
    const int32_t biased_exp = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    uint64_t mant = bits & ((1ULL << 52) - 1ULL);
    int32_t raw_exp = 0;
    if (biased_exp == 0) {
        raw_exp = -1074;
    } else {
        mant |= (1ULL << 52);
        raw_exp = biased_exp - 1075;
    }
    const int32_t shift = raw_exp + scale_exp;
    if (shift < 0) {
        const int32_t rshift = -shift;
        if (rshift >= 53) {
            u.is_zero = true;
            return u;
        }
        u.is_zero = false;
        u.shift = -1; // indicates mant already holds exact truncated int_mag < 2^53!
        u.mant = mant >> rshift;
        return u;
    }
    u.is_zero = false;
    u.shift = shift;
    u.mant = mant;
    return u;
}

__device__ __forceinline__ int8_t reduce_unpacked_to_int8_dev(
    const UnpackedFp64& u, DeviceBarrett bp) {
    if (u.is_zero) return 0;
    uint32_t r = 0;
    if (u.shift < 0) {
        r = barrett_u53_dev(u.mant, bp);
    } else {
        uint32_t r_mant = barrett_u53_dev(u.mant, bp);
        uint32_t r_pow2 = pow2_mod_dev(static_cast<uint32_t>(u.shift), bp.modulus);
        r = barrett_u32_dev(r_mant * r_pow2, bp);
    }
    if (u.neg && r != 0u) r = bp.modulus - r;
    return to_balanced_int8_dev(r, bp.modulus);
}

struct BarrettBatch8 {
    DeviceBarrett bp[8];
    uint32_t count;
};

__device__ __forceinline__ double read_mat_dev(
    int layout, int trans, const double* X, size_t ldx, size_t row, size_t col) {
    const size_t r = (trans == 0) ? row : col;
    const size_t c = (trans == 0) ? col : row;
    return (layout == 0) ? X[r * ldx + c] : X[c * ldx + r];
}

// =============================================================================
// PHASE 1: SCALE KERNELS (row max-abs of op(A), col max-abs of op(B))
// =============================================================================

__global__ void scale_a_kernel(
    int layout, int trans_a,
    size_t M, size_t K,
    const double* __restrict__ A, size_t lda,
    uint32_t extra_bits_d,
    int32_t* __restrict__ mu_exp) {
    const size_t i = blockIdx.x;
    if (i >= M) return;

    double local_max = 0.0;
    for (size_t k = threadIdx.x; k < K; k += blockDim.x) {
        double v = fabs(read_mat_dev(layout, trans_a, A, lda, i, k));
        if (v > local_max) local_max = v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        if (other > local_max) local_max = other;
    }

    __shared__ double warp_max[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        double v = (lane < num_warps) ? warp_max[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            double other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane == 0) {
            mu_exp[i] = compute_shared_scale_exp_dev(v, extra_bits_d);
        }
    }
}

__global__ void scale_b_kernel(
    int layout, int trans_b,
    size_t K, size_t N,
    const double* __restrict__ B, size_t ldb,
    uint32_t extra_bits_d,
    int32_t* __restrict__ nu_exp) {
    const size_t j = blockIdx.x;
    if (j >= N) return;

    double local_max = 0.0;
    for (size_t k = threadIdx.x; k < K; k += blockDim.x) {
        double v = fabs(read_mat_dev(layout, trans_b, B, ldb, k, j));
        if (v > local_max) local_max = v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        if (other > local_max) local_max = other;
    }

    __shared__ double warp_max[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        double v = (lane < num_warps) ? warp_max[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            double other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane == 0) {
            nu_exp[j] = compute_shared_scale_exp_dev(v, extra_bits_d);
        }
    }
}

// =============================================================================
// PHASE 2: REDUCE KERNELS (100% Coalesced for ALL layouts & transposes!)
//
// Target layout for canonical Ampere cuBLASLt IMMA TN Tensor Cores:
//   U_out[i * K_p + dk]  (K_p-contiguous per row i)
//   V_out[j * K_p + dk]  (K_p-contiguous per col j)
//
// When source matrix is ALREADY K-contiguous (e.g. RowMajor NoTrans A, ColMajor Trans A,
// ColMajor NoTrans B, RowMajor Trans B), direct coalesced kernel runs with zero shmem.
// When source matrix is M/N-contiguous (e.g. ColMajor NoTrans A in standard cublasDgemm!),
// 32x32 shared-memory tiled transpose-reduce achieves 100% coalesced reads AND writes!
// =============================================================================

__global__ void reduce_k_contig_int8_kernel(
    size_t outer_dim, size_t outer_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* __restrict__ X, size_t ldx, // X[outer * ldx + (k0 + dk)]
    const int32_t* __restrict__ exp_vec,
    DeviceBarrett bp,
    int8_t* __restrict__ Out) {
    const size_t dk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t o  = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (o >= outer_p || dk >= K_p) return;

    if (o >= outer_dim || dk >= k_len) {
        Out[o * K_p + dk] = 0;
        return;
    }

    const double val = X[o * ldx + (k0 + dk)];
    const uint32_t r = scale_trunc_mod_dev(val, exp_vec[o], bp);
    Out[o * K_p + dk] = to_balanced_int8_dev(r, bp.modulus);
}

// 32x32 tiled coalesced transpose-reduce:
// Reads X[(k0 + dk) * ldx + o] coalesced along o (threadIdx.x),
// Writes Out[o * K_p + dk] coalesced along dk (threadIdx.x)!
__global__ void reduce_outer_contig_tiled_int8_kernel(
    size_t outer_dim, size_t outer_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* __restrict__ X, size_t ldx, // X[(k0 + dk) * ldx + o]
    const int32_t* __restrict__ exp_vec,
    DeviceBarrett bp,
    int8_t* __restrict__ Out) {
    __shared__ int8_t tile[32][33]; // +1 bank-conflict padding

    const size_t o_base = static_cast<size_t>(blockIdx.x) * 32;
    const size_t k_base = static_cast<size_t>(blockIdx.y) * 32;

    const size_t o_in = o_base + threadIdx.x;
    const int32_t s_exp = (o_in < outer_dim) ? exp_vec[o_in] : 0;

    // Coalesced reads along o_in (threadIdx.x), loop 4x over 8 rows of k
    #pragma unroll
    for (int sub = 0; sub < 32; sub += 8) {
        const size_t dk = k_base + threadIdx.y + sub;
        int8_t v = 0;
        if (o_in < outer_dim && dk < k_len) {
            const double x = X[(k0 + dk) * ldx + o_in];
            const uint32_t r = scale_trunc_mod_dev(x, s_exp, bp);
            v = to_balanced_int8_dev(r, bp.modulus);
        }
        tile[threadIdx.x][threadIdx.y + sub] = v;
    }
    __syncthreads();

    // Coalesced writes along dk_out (threadIdx.x)
    const size_t dk_out = k_base + threadIdx.x;
    if (dk_out < K_p) {
        #pragma unroll
        for (int sub = 0; sub < 32; sub += 8) {
            const size_t o_out = o_base + threadIdx.y + sub;
            if (o_out < outer_p) {
                Out[o_out * K_p + dk_out] = tile[threadIdx.y + sub][threadIdx.x];
            }
        }
    }
}

// Fused multi-channel (up to 8 channels per pass) K-contiguous Reduce:
// Reads each FP64 element ONCE, unpacks ONCE, writes up to 8 INT8 planes!
template <int B>
__global__ void reduce_k_contig_batch_int8_kernel(
    size_t outer_dim, size_t outer_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* __restrict__ X, size_t ldx,
    const int32_t* __restrict__ exp_vec,
    BarrettBatch8 batch,
    int8_t* __restrict__ Out_base,
    size_t plane_stride) {
    const size_t dk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t o  = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (o >= outer_p || dk >= K_p) return;

    const size_t off = o * K_p + dk;
    if (o >= outer_dim || dk >= k_len) {
        #pragma unroll
        for (int c = 0; c < B; ++c) {
            Out_base[static_cast<size_t>(c) * plane_stride + off] = 0;
        }
        return;
    }

    const UnpackedFp64 u = unpack_scaled_fp64_dev(X[o * ldx + (k0 + dk)], exp_vec[o]);
    #pragma unroll
    for (int c = 0; c < B; ++c) {
        Out_base[static_cast<size_t>(c) * plane_stride + off] =
            reduce_unpacked_to_int8_dev(u, batch.bp[c]);
    }
}

// Fused multi-channel (up to 8 channels per pass) 32x32 Tiled Transpose-Reduce:
// Reads FP64 X[(k0 + dk)*ldx + o] ONCE coalesced along o, writes B coalesced INT8 planes along dk!
// Shared memory: B * 32 * 33 bytes (8.25 KiB for B=8, 4.1 KiB for B=4 -> high SM occupancy!).
template <int B>
__global__ void reduce_outer_contig_tiled_batch_int8_kernel(
    size_t outer_dim, size_t outer_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* __restrict__ X, size_t ldx,
    const int32_t* __restrict__ exp_vec,
    BarrettBatch8 batch,
    int8_t* __restrict__ Out_base,
    size_t plane_stride) {
    __shared__ int8_t tile[B][32][33];

    const size_t o_base = static_cast<size_t>(blockIdx.x) * 32;
    const size_t k_base = static_cast<size_t>(blockIdx.y) * 32;

    const size_t o_in = o_base + threadIdx.x;
    const int32_t s_exp = (o_in < outer_dim) ? exp_vec[o_in] : 0;

    #pragma unroll
    for (int sub = 0; sub < 32; sub += 8) {
        const size_t dk = k_base + threadIdx.y + sub;
        if (o_in < outer_dim && dk < k_len) {
            const UnpackedFp64 u = unpack_scaled_fp64_dev(X[(k0 + dk) * ldx + o_in], s_exp);
            #pragma unroll
            for (int c = 0; c < B; ++c) {
                tile[c][threadIdx.x][threadIdx.y + sub] =
                    reduce_unpacked_to_int8_dev(u, batch.bp[c]);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < B; ++c) {
                tile[c][threadIdx.x][threadIdx.y + sub] = 0;
            }
        }
    }
    __syncthreads();

    const size_t dk_out = k_base + threadIdx.x;
    if (dk_out < K_p) {
        #pragma unroll
        for (int sub = 0; sub < 32; sub += 8) {
            const size_t o_out = o_base + threadIdx.y + sub;
            if (o_out < outer_p) {
                const size_t off = o_out * K_p + dk_out;
                #pragma unroll
                for (int c = 0; c < B; ++c) {
                    Out_base[static_cast<size_t>(c) * plane_stride + off] =
                        tile[c][threadIdx.y + sub][threadIdx.x];
                }
            }
        }
    }
}

// =============================================================================
// PHASE 4: EPILOGUE KERNEL (Zero-Division Barrett + Compact uint8_t Residues!)
// 4x less VRAM & 4x less bandwidth for INT8 (all moduli <= 256)!
// =============================================================================

__global__ void epilogue_i32_one_limb_u8_kernel(
    size_t M, size_t N, size_t M_p,
    const int32_t* __restrict__ W_col,
    DeviceBarrett bp,
    int add_to_existing,
    uint8_t* __restrict__ ch_residues) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;

    const int32_t w = W_col[j * M_p + i];
    const uint32_t mag = (w < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(w))
                                 : static_cast<uint32_t>(w);
    uint32_t r = barrett_u32_dev(mag, bp);
    if (w < 0 && r != 0u) r = bp.modulus - r;

    const size_t out_idx = j * M + i;
    if (add_to_existing) {
        uint32_t sum = static_cast<uint32_t>(ch_residues[out_idx]) + r;
        if (sum >= bp.modulus) sum -= bp.modulus;
        ch_residues[out_idx] = static_cast<uint8_t>(sum);
    } else {
        ch_residues[out_idx] = static_cast<uint8_t>(r);
    }
}

// =============================================================================
// PHASE 5: RECONSTRUCT KERNEL (Exact 320-bit 5-limb CRT + Single FP64 Rounding)
// Reads compact uint8_t residues (4x bandwidth savings!), zero integer divisions!
// =============================================================================

__device__ __forceinline__ int cmp320_dev(const uint64_t a[5], const uint64_t b[5]) {
    #pragma unroll
    for (int i = 4; i >= 0; --i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

__device__ __forceinline__ void add_mul_u64_320_dev(
    uint64_t acc[5], const uint64_t m[5], uint64_t t) {
    if (t == 0) return;
    uint64_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        uint64_t lo = m[i] * t;
        uint64_t hi = static_cast<uint64_t>(__umul64hi(
            static_cast<unsigned long long>(m[i]),
            static_cast<unsigned long long>(t)));
        uint64_t s1 = acc[i] + lo;
        uint64_t c1 = (s1 < lo) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        acc[i] = s2;
        carry = hi + c1 + c2;
    }
}

__device__ __forceinline__ void sub320_dev(
    uint64_t out[5], const uint64_t a[5], const uint64_t b[5]) {
    uint64_t borrow = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        uint64_t s1 = a[i] - b[i];
        uint64_t b1 = (a[i] < b[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 - borrow;
        uint64_t b2 = (s1 < borrow) ? 1ULL : 0ULL;
        out[i] = s2;
        borrow = b1 + b2;
    }
}

__device__ __forceinline__ double u320_to_double_exact_round_dev(
    const uint64_t u[5], bool negative) {
    int top = 4;
    while (top >= 0 && u[top] == 0) --top;
    if (top < 0) return 0.0;

    const unsigned bits = static_cast<unsigned>(top) * 64u +
                          static_cast<unsigned>(64 - __clzll(static_cast<long long>(u[top])));
    if (bits <= 53u) {
        double v = static_cast<double>(u[0]);
        return negative ? -v : v;
    }

    const unsigned shift = bits - 53u;
    const unsigned lw = shift / 64u;
    const unsigned lb = shift % 64u;
    uint64_t top53 = u[lw] >> lb;
    if (lb > 11u && lw + 1u < 5u) {
        top53 |= u[lw + 1u] << (64u - lb);
    }
    top53 &= ((1ULL << 53) - 1ULL);

    const unsigned hb = shift - 1u;
    const bool half = ((u[hb / 64u] >> (hb % 64u)) & 1ULL) != 0;

    bool sticky = false;
    if (shift >= 2u) {
        const unsigned st = shift - 2u;
        const unsigned sw = st / 64u;
        const unsigned sb = st % 64u;
        for (unsigned w = 0; w < sw; ++w) {
            if (u[w] != 0) {
                sticky = true;
                break;
            }
        }
        if (!sticky) {
            uint64_t mask = (sb == 63u) ? ~0ULL : ((1ULL << (sb + 1u)) - 1ULL);
            if ((u[sw] & mask) != 0) sticky = true;
        }
    }

    unsigned final_shift = shift;
    if (half && (sticky || (top53 & 1ULL))) {
        ++top53;
        if (top53 == (1ULL << 53)) {
            top53 >>= 1;
            ++final_shift;
        }
    }

    double val = ldexp(static_cast<double>(top53), static_cast<int>(final_shift));
    return negative ? -val : val;
}

__global__ void reconstruct_crt_u8_kernel(
    int layout,
    size_t M, size_t N,
    double alpha, double beta,
    double* __restrict__ C, size_t ldc,
    const int32_t* __restrict__ mu_exp,
    const int32_t* __restrict__ nu_exp,
    const uint8_t* __restrict__ all_residues,
    DeviceCrtConst crt_const,
    const DeviceBarrett* __restrict__ barretts,
    const uint32_t* __restrict__ y_inv,
    const double* __restrict__ inv_m,
    const uint64_t* __restrict__ M_5_flat) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;

    const size_t mn = M * N;
    const size_t elem_off = j * M + i;
    const uint32_t c = crt_const.num_channels;

    uint64_t X[5] = {0, 0, 0, 0, 0};
    double frac_sum = 0.0;

    for (uint32_t ch = 0; ch < c; ++ch) {
        const DeviceBarrett bp = barretts[ch];
        const uint32_t ri = static_cast<uint32_t>(all_residues[static_cast<size_t>(ch) * mn + elem_off]);
        const uint32_t ti = barrett_u32_dev(ri * y_inv[ch], bp);
        if (ti != 0u) {
            add_mul_u64_320_dev(X, M_5_flat + static_cast<size_t>(ch) * 5, static_cast<uint64_t>(ti));
            frac_sum += static_cast<double>(ti) * inv_m[ch];
        }
    }

    const uint64_t q_hat = static_cast<uint64_t>(floor(frac_sum + 0.5));
    uint64_t qP[5] = {0, 0, 0, 0, 0};
    add_mul_u64_320_dev(qP, crt_const.P_5, q_hat);

    bool neg = false;
    uint64_t mag[5];
    if (cmp320_dev(X, qP) >= 0) {
        neg = false;
        sub320_dev(mag, X, qP);
    } else {
        neg = true;
        sub320_dev(mag, qP, X);
    }

    while (!neg && cmp320_dev(mag, crt_const.half_P_5) > 0) {
        uint64_t tmp[5];
        if (cmp320_dev(mag, crt_const.P_5) >= 0) {
            sub320_dev(tmp, mag, crt_const.P_5);
        } else {
            sub320_dev(tmp, crt_const.P_5, mag);
            neg = true;
        }
        #pragma unroll
        for (int w = 0; w < 5; ++w) mag[w] = tmp[w];
    }
    while (neg && cmp320_dev(mag, crt_const.neg_bound_5) > 0) {
        uint64_t tmp[5];
        if (cmp320_dev(mag, crt_const.P_5) > 0) {
            sub320_dev(tmp, mag, crt_const.P_5);
        } else {
            sub320_dev(tmp, crt_const.P_5, mag);
            neg = false;
        }
        #pragma unroll
        for (int w = 0; w < 5; ++w) mag[w] = tmp[w];
    }

    double rounded = u320_to_double_exact_round_dev(mag, neg);
    double prod_ij = ldexp(rounded, -(mu_exp[i] + nu_exp[j]));

    double& c_ref = (layout == 0) ? C[i * ldc + j] : C[j * ldc + i];
    if (beta == 0.0) {
        c_ref = (alpha == 1.0) ? prod_ij : (alpha * prod_ij);
    } else {
        c_ref = ((alpha == 1.0) ? prod_ij : (alpha * prod_ij)) + beta * c_ref;
    }
}

__global__ void scale_c_only_kernel(
    int layout, size_t M, size_t N, double beta, double* __restrict__ C, size_t ldc) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    double& c_ref = (layout == 0) ? C[i * ldc + j] : C[j * ldc + i];
    c_ref = (beta == 0.0) ? 0.0 : (beta * c_ref);
}

// =============================================================================
// Host Launch Wrappers
// =============================================================================

void launch_scale_a(
    int layout, int trans_a, size_t M, size_t K,
    const double* A, size_t lda, uint32_t extra_bits_d,
    int32_t* mu_exp, cudaStream_t stream) {
    constexpr int kThreads = 256;
    scale_a_kernel<<<static_cast<unsigned int>(M), kThreads, 0, stream>>>(
        layout, trans_a, M, K, A, lda, extra_bits_d, mu_exp);
}

void launch_scale_b(
    int layout, int trans_b, size_t K, size_t N,
    const double* B, size_t ldb, uint32_t extra_bits_d,
    int32_t* nu_exp, cudaStream_t stream) {
    constexpr int kThreads = 256;
    scale_b_kernel<<<static_cast<unsigned int>(N), kThreads, 0, stream>>>(
        layout, trans_b, K, N, B, ldb, extra_bits_d, nu_exp);
}

void launch_reduce_a_int8(
    int layout, int trans_a, size_t M, size_t M_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* A, size_t lda, const int32_t* mu_exp,
    DeviceBarrett bp, int8_t* U_out, cudaStream_t stream) {
    // op(A) is M x K:
    // RowMajor(0)+NoTrans(0) => A[i*lda + k] (K-contiguous!)
    // ColMajor(1)+Trans(1)   => A[i*lda + k] (K-contiguous!)
    // ColMajor(1)+NoTrans(0) => A[k*lda + i] (M-contiguous -> tiled transpose!)
    // RowMajor(0)+Trans(1)   => A[k*lda + i] (M-contiguous -> tiled transpose!)
    const bool k_contig = (layout == trans_a);
    if (k_contig) {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((K_p + 31) / 32),
                  static_cast<unsigned int>((M_p + 7) / 8));
        reduce_k_contig_int8_kernel<<<grid, block, 0, stream>>>(
            M, M_p, k0, k_len, K_p, A, lda, mu_exp, bp, U_out);
    } else {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((M_p + 31) / 32),
                  static_cast<unsigned int>((K_p + 31) / 32));
        reduce_outer_contig_tiled_int8_kernel<<<grid, block, 0, stream>>>(
            M, M_p, k0, k_len, K_p, A, lda, mu_exp, bp, U_out);
    }
}

void launch_reduce_b_int8(
    int layout, int trans_b, size_t N, size_t N_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* B, size_t ldb, const int32_t* nu_exp,
    DeviceBarrett bp, int8_t* V_out, cudaStream_t stream) {
    // op(B) is K x N:
    // ColMajor(1)+NoTrans(0) => B[j*ldb + k] (K-contiguous!)
    // RowMajor(0)+Trans(1)   => B[j*ldb + k] (K-contiguous!)
    // RowMajor(0)+NoTrans(0) => B[k*ldb + j] (N-contiguous -> tiled transpose!)
    // ColMajor(1)+Trans(1)   => B[k*ldb + j] (N-contiguous -> tiled transpose!)
    const bool k_contig = (layout != trans_b);
    if (k_contig) {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((K_p + 31) / 32),
                  static_cast<unsigned int>((N_p + 7) / 8));
        reduce_k_contig_int8_kernel<<<grid, block, 0, stream>>>(
            N, N_p, k0, k_len, K_p, B, ldb, nu_exp, bp, V_out);
    } else {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((N_p + 31) / 32),
                  static_cast<unsigned int>((K_p + 31) / 32));
        reduce_outer_contig_tiled_int8_kernel<<<grid, block, 0, stream>>>(
            N, N_p, k0, k_len, K_p, B, ldb, nu_exp, bp, V_out);
    }
}

void launch_reduce_a_int8_batch(
    int layout, int trans_a, size_t M, size_t M_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* A, size_t lda, const int32_t* mu_exp,
    const DeviceBarrett* bps, uint32_t count,
    int8_t* U_base, size_t plane_stride, cudaStream_t stream) {
    BarrettBatch8 batch{};
    batch.count = count;
    for (uint32_t c = 0; c < count; ++c) batch.bp[c] = bps[c];

    const bool k_contig = (layout == trans_a);
    if (k_contig) {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((K_p + 31) / 32),
                  static_cast<unsigned int>((M_p + 7) / 8));
        switch (count) {
            case 8: reduce_k_contig_batch_int8_kernel<8><<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, batch, U_base, plane_stride); break;
            case 4: reduce_k_contig_batch_int8_kernel<4><<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, batch, U_base, plane_stride); break;
            case 2: reduce_k_contig_batch_int8_kernel<2><<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, batch, U_base, plane_stride); break;
            default:
                for (uint32_t c = 0; c < count; ++c)
                    reduce_k_contig_int8_kernel<<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, bps[c], U_base + static_cast<size_t>(c) * plane_stride);
                break;
        }
    } else {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((M_p + 31) / 32),
                  static_cast<unsigned int>((K_p + 31) / 32));
        switch (count) {
            case 8: reduce_outer_contig_tiled_batch_int8_kernel<8><<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, batch, U_base, plane_stride); break;
            case 4: reduce_outer_contig_tiled_batch_int8_kernel<4><<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, batch, U_base, plane_stride); break;
            case 2: reduce_outer_contig_tiled_batch_int8_kernel<2><<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, batch, U_base, plane_stride); break;
            default:
                for (uint32_t c = 0; c < count; ++c)
                    reduce_outer_contig_tiled_int8_kernel<<<grid, block, 0, stream>>>(M, M_p, k0, k_len, K_p, A, lda, mu_exp, bps[c], U_base + static_cast<size_t>(c) * plane_stride);
                break;
        }
    }
}

void launch_reduce_b_int8_batch(
    int layout, int trans_b, size_t N, size_t N_p,
    size_t k0, size_t k_len, size_t K_p,
    const double* B, size_t ldb, const int32_t* nu_exp,
    const DeviceBarrett* bps, uint32_t count,
    int8_t* V_base, size_t plane_stride, cudaStream_t stream) {
    BarrettBatch8 batch{};
    batch.count = count;
    for (uint32_t c = 0; c < count; ++c) batch.bp[c] = bps[c];

    const bool k_contig = (layout != trans_b);
    if (k_contig) {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((K_p + 31) / 32),
                  static_cast<unsigned int>((N_p + 7) / 8));
        switch (count) {
            case 8: reduce_k_contig_batch_int8_kernel<8><<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, batch, V_base, plane_stride); break;
            case 4: reduce_k_contig_batch_int8_kernel<4><<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, batch, V_base, plane_stride); break;
            case 2: reduce_k_contig_batch_int8_kernel<2><<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, batch, V_base, plane_stride); break;
            default:
                for (uint32_t c = 0; c < count; ++c)
                    reduce_k_contig_int8_kernel<<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, bps[c], V_base + static_cast<size_t>(c) * plane_stride);
                break;
        }
    } else {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((N_p + 31) / 32),
                  static_cast<unsigned int>((K_p + 31) / 32));
        switch (count) {
            case 8: reduce_outer_contig_tiled_batch_int8_kernel<8><<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, batch, V_base, plane_stride); break;
            case 4: reduce_outer_contig_tiled_batch_int8_kernel<4><<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, batch, V_base, plane_stride); break;
            case 2: reduce_outer_contig_tiled_batch_int8_kernel<2><<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, batch, V_base, plane_stride); break;
            default:
                for (uint32_t c = 0; c < count; ++c)
                    reduce_outer_contig_tiled_int8_kernel<<<grid, block, 0, stream>>>(N, N_p, k0, k_len, K_p, B, ldb, nu_exp, bps[c], V_base + static_cast<size_t>(c) * plane_stride);
                break;
        }
    }
}

void launch_epilogue_i32_one_limb_u8(
    size_t M, size_t N, size_t M_p,
    const int32_t* W_col, DeviceBarrett bp, int add_to_existing,
    uint8_t* ch_residues, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned int>((M + 31) / 32),
              static_cast<unsigned int>((N + 7) / 8));
    epilogue_i32_one_limb_u8_kernel<<<grid, block, 0, stream>>>(
        M, N, M_p, W_col, bp, add_to_existing, ch_residues);
}

void launch_reconstruct_crt_u8(
    int layout, size_t M, size_t N, double alpha, double beta,
    double* C, size_t ldc,
    const int32_t* mu_exp, const int32_t* nu_exp,
    const uint8_t* all_residues,
    DeviceCrtConst crt_const,
    const DeviceBarrett* barretts, const uint32_t* y_inv,
    const double* inv_m, const uint64_t* M_5_flat,
    cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned int>((M + 31) / 32),
              static_cast<unsigned int>((N + 7) / 8));
    reconstruct_crt_u8_kernel<<<grid, block, 0, stream>>>(
        layout, M, N, alpha, beta, C, ldc,
        mu_exp, nu_exp, all_residues, crt_const, barretts, y_inv, inv_m, M_5_flat);
}

void launch_scale_c_only(
    int layout, size_t M, size_t N, double beta,
    double* C, size_t ldc, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned int>((M + 31) / 32),
              static_cast<unsigned int>((N + 7) / 8));
    scale_c_only_kernel<<<grid, block, 0, stream>>>(layout, M, N, beta, C, ldc);
}

} // namespace kernels
} // namespace cuda
} // namespace ozaki
