#include "ozaki/signal_ops.hpp"
#include "ozaki/double_float.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ozaki {
namespace cuda {

// =============================================================================
// SignalWorkspace
// =============================================================================

SignalWorkspace::~SignalWorkspace() { release(); }

void SignalWorkspace::release() {
    if (scratch) {
        cudaFree(scratch);
        scratch = nullptr;
        scratch_bytes = 0;
    }
}

Status SignalWorkspace::ensure(size_t bytes) {
    if (bytes <= scratch_bytes) return Status::Ok;
    release();
    size_t alloc_b = bytes + (bytes >> 3);
    if (cudaMalloc(&scratch, alloc_b) != cudaSuccess) {
        if (cudaMalloc(&scratch, bytes) != cudaSuccess) return Status::OutOfMemory;
        scratch_bytes = bytes;
        return Status::Ok;
    }
    scratch_bytes = alloc_b;
    return Status::Ok;
}

namespace {

// =============================================================================
// Device 128-Bit Signed Exact Integer & Shared-Exponent Scaling Helpers
// =============================================================================

struct alignas(16) DevI128 {
    uint64_t lo;
    int64_t hi;
};

__device__ __forceinline__ DevI128 i128_add(DevI128 a, DevI128 b) {
    DevI128 r;
    r.lo = a.lo + b.lo;
    uint64_t carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    r.hi = a.hi + b.hi + static_cast<int64_t>(carry);
    return r;
}

__device__ __forceinline__ DevI128 i128_sub(DevI128 a, DevI128 b) {
    DevI128 r;
    uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - static_cast<int64_t>(borrow);
    return r;
}

__device__ __forceinline__ DevI128 i128_from_i64(int64_t v) {
    return {static_cast<uint64_t>(v), (v < 0) ? -1LL : 0LL};
}

__device__ __forceinline__ DevI128 i128_shl(DevI128 a, unsigned s) {
    if (s == 0) return a;
    if (s < 64u) {
        uint64_t uhi = (static_cast<uint64_t>(a.hi) << s) | (a.lo >> (64u - s));
        return {a.lo << s, static_cast<int64_t>(uhi)};
    }
    if (s < 128u) {
        return {0ULL, static_cast<int64_t>(a.lo << (s - 64u))};
    }
    return {0ULL, 0LL};
}

__device__ __forceinline__ DevI128 i128_mul_u64(DevI128 a, uint64_t k) {
    uint64_t lo = a.lo * k;
    uint64_t hi_carry = __umul64hi(a.lo, k);
    int64_t hi = static_cast<int64_t>(static_cast<uint64_t>(a.hi) * k + hi_carry);
    return {lo, hi};
}

// Magnitude-symmetric right shift of signed 128-bit integer (preserves +x/-x cancellation!)
__device__ __forceinline__ DevI128 i128_sar(DevI128 a, int s) {
    if (s <= 0) return a;
    if (s >= 127) return {0ULL, 0LL};
    const bool neg = (a.hi < 0);
    uint64_t u_lo = a.lo;
    uint64_t u_hi = static_cast<uint64_t>(a.hi);
    if (neg) {
        u_lo = ~u_lo + 1ULL;
        u_hi = ~u_hi + (u_lo == 0ULL ? 1ULL : 0ULL);
    }
    uint64_t r_lo = 0ULL, r_hi = 0ULL;
    if (s < 64) {
        r_lo = (u_lo >> s) | (u_hi << (64 - s));
        r_hi = u_hi >> s;
    } else {
        r_lo = u_hi >> (s - 64);
        r_hi = 0ULL;
    }
    if (!neg) return {r_lo, static_cast<int64_t>(r_hi)};
    uint64_t nlo = ~r_lo + 1ULL;
    uint64_t nhi = ~r_hi + (nlo == 0ULL ? 1ULL : 0ULL);
    return {nlo, static_cast<int64_t>(nhi)};
}

static constexpr int32_t kZeroRowScale = 1000000;

__device__ __forceinline__ uint64_t double_abs_bits_dev(double x) {
    return static_cast<uint64_t>(__double_as_longlong(x)) & 0x7FFFFFFFFFFFFFFFULL;
}

__device__ __forceinline__ int32_t frexp_exp_from_abits_dev(uint64_t abits) {
    const int32_t biased = static_cast<int32_t>(abits >> 52);
    if (biased > 0) return biased - 1022;
    int lz = __clzll(static_cast<long long>(abits));
    return -1010 - lz;
}

__device__ __forceinline__ int32_t compute_i128_scale_from_abits_dev(uint64_t max_abits, size_t n) {
    if (max_abits == 0ULL || (max_abits >> 52) == 0x7FFULL) return 0;
    int32_t exp = frexp_exp_from_abits_dev(max_abits);
    int32_t clog2 = (n <= 1) ? 1 : (64 - __clzll(static_cast<long long>(n - 1)));
    int32_t headroom = min(30, max(1, clog2 + 1));
    int32_t elem_bits = 126 - headroom;
    return elem_bits - exp;
}

__device__ __forceinline__ DevI128 double_to_i128_dev(double x, int32_t scale_exp) {
    if (x == 0.0) return {0ULL, 0LL};
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    const bool neg = (bits >> 63) != 0;
    const int32_t biased = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    uint64_t mant = bits & ((1ULL << 52) - 1ULL);
    int32_t raw_exp = 0;
    if (biased == 0) {
        raw_exp = -1074;
    } else {
        mant |= (1ULL << 52);
        raw_exp = biased - 1075;
    }

    const int32_t shift = raw_exp + scale_exp;
    uint64_t u_lo = 0, u_hi = 0;
    if (shift < 0) {
        int32_t rs = -shift;
        if (rs >= 53) return {0ULL, 0LL};
        u_lo = mant >> rs;
        u_hi = 0ULL;
    } else if (shift < 64) {
        u_lo = mant << shift;
        u_hi = (shift == 0) ? 0ULL : (mant >> (64 - shift));
    } else if (shift < 127) {
        u_lo = 0ULL;
        u_hi = mant << (shift - 64);
    }

    if (!neg) return {u_lo, static_cast<int64_t>(u_hi)};
    uint64_t nlo = ~u_lo + 1ULL;
    uint64_t nhi = ~u_hi + (nlo == 0ULL ? 1ULL : 0ULL);
    return {nlo, static_cast<int64_t>(nhi)};
}

// Pure-integer IEEE-754 round-to-nearest-even unscaling (ZERO FP64 instructions / ZERO ldexp on fast path!)
__device__ __forceinline__ double i128_to_double_unscale_dev(DevI128 v, int32_t scale_exp) {
    if (v.lo == 0ULL && v.hi == 0LL) return 0.0;
    const bool neg = (v.hi < 0);
    uint64_t u_lo = v.lo;
    uint64_t u_hi = static_cast<uint64_t>(v.hi);
    if (neg) {
        u_lo = ~u_lo + 1ULL;
        u_hi = ~u_hi + (u_lo == 0ULL ? 1ULL : 0ULL);
    }

    const unsigned bits = (u_hi != 0ULL)
                              ? (64u + static_cast<unsigned>(64 - __clzll(static_cast<long long>(u_hi))))
                              : static_cast<unsigned>(64 - __clzll(static_cast<long long>(u_lo)));

    uint64_t top53 = 0;
    int32_t exp = 0;
    if (bits <= 53u) {
        top53 = u_lo << (53u - bits);
        exp = static_cast<int32_t>(bits) - 1 - scale_exp;
    } else {
        const unsigned shift = bits - 53u;
        bool half = false;
        bool sticky = false;
        if (shift < 64u) {
            top53 = (u_lo >> shift) | (u_hi << (64u - shift));
            half = ((u_lo >> (shift - 1u)) & 1ULL) != 0;
            if (shift >= 2u) {
                sticky = (u_lo & ((1ULL << (shift - 1u)) - 1ULL)) != 0;
            }
        } else {
            const unsigned hs = shift - 64u;
            top53 = u_hi >> hs;
            if (hs == 0u) {
                half = (u_lo >> 63) != 0;
                sticky = (u_lo & ((1ULL << 63) - 1ULL)) != 0;
            } else {
                half = ((u_hi >> (hs - 1u)) & 1ULL) != 0;
                sticky = (u_lo != 0ULL) || ((u_hi & ((1ULL << (hs - 1u)) - 1ULL)) != 0);
            }
        }
        top53 &= ((1ULL << 53) - 1ULL);
        unsigned fshift = shift;
        if (half && (sticky || (top53 & 1ULL))) {
            ++top53;
            if (top53 == (1ULL << 53)) {
                top53 >>= 1;
                ++fshift;
            }
        }
        exp = 52 + static_cast<int32_t>(fshift) - scale_exp;
    }

    const int32_t biased = exp + 1023;
    if (biased >= 1 && biased <= 2046) {
        const uint64_t out_bits = (neg ? (1ULL << 63) : 0ULL)
                                | (static_cast<uint64_t>(biased) << 52)
                                | (top53 & ((1ULL << 52) - 1ULL));
        return __longlong_as_double(static_cast<long long>(out_bits));
    }
    if (biased >= 2047) {
        const uint64_t inf_bits = (neg ? (1ULL << 63) : 0ULL) | (0x7FFULL << 52);
        return __longlong_as_double(static_cast<long long>(inf_bits));
    }
    // Cold subnormal path (biased <= 0): shift mantissa down with round-to-nearest-even
    const int32_t sub_shift = 1 - biased; // >= 1
    if (sub_shift >= 54) {
        return neg ? -0.0 : 0.0;
    }
    const uint64_t half_bit = 1ULL << (sub_shift - 1);
    const uint64_t rem_mask = (1ULL << sub_shift) - 1ULL;
    const uint64_t rem = top53 & rem_mask;
    uint64_t mant = top53 >> sub_shift;
    if (rem > half_bit || (rem == half_bit && (mant & 1ULL))) {
        ++mant;
    }
    const uint64_t out_bits = (neg ? (1ULL << 63) : 0ULL) | mant;
    return __longlong_as_double(static_cast<long long>(out_bits));
}

// Warp-level inclusive scan for DevI128 (pure integer shuffle, zero FP64!)
__device__ __forceinline__ DevI128 warp_inclusive_scan_i128(DevI128 val) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long lo_u = __shfl_up_sync(0xFFFFFFFFu, static_cast<unsigned long long>(val.lo), off);
        long long hi_u = __shfl_up_sync(0xFFFFFFFFu, static_cast<long long>(val.hi), off);
        if (lane >= off) {
            val = i128_add(val, DevI128{static_cast<uint64_t>(lo_u), static_cast<int64_t>(hi_u)});
        }
    }
    return val;
}

__device__ __forceinline__ double warp_inclusive_scan_f64(double val) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double up = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += up;
    }
    return val;
}

// Block-level inclusive scan (blockDim.x <= 1024, multiple of 32)
__device__ __forceinline__ DevI128 block_inclusive_scan_i128(DevI128 val, DevI128* warp_totals) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    val = warp_inclusive_scan_i128(val);
    if (lane == 31) warp_totals[warp] = val;
    __syncthreads();

    if (warp == 0) {
        DevI128 wt = (lane < num_warps) ? warp_totals[lane] : DevI128{0ULL, 0LL};
        wt = warp_inclusive_scan_i128(wt);
        if (lane < num_warps) warp_totals[lane] = wt;
    }
    __syncthreads();

    if (warp > 0) {
        val = i128_add(val, warp_totals[warp - 1]);
    }
    return val;
}

__device__ __forceinline__ double block_inclusive_scan_f64(double val, double* warp_totals) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    val = warp_inclusive_scan_f64(val);
    if (lane == 31) warp_totals[warp] = val;
    __syncthreads();

    if (warp == 0) {
        double wt = (lane < num_warps) ? warp_totals[lane] : 0.0;
        wt = warp_inclusive_scan_f64(wt);
        if (lane < num_warps) warp_totals[lane] = wt;
    }
    __syncthreads();

    if (warp > 0) val += warp_totals[warp - 1];
    return val;
}

// =============================================================================
// 1D Exact128 Global Prefix-Sum (3-pass: max-abs -> block scan -> prefix add)
// Uses CUB DeviceScan on DevI128 directly for single-pass decoupled look-back!
// =============================================================================

struct DevI128AddOp {
    __device__ __forceinline__ DevI128 operator()(const DevI128& a, const DevI128& b) const {
        return i128_add(a, b);
    }
};

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), off);
        if (static_cast<uint64_t>(o) > v) v = static_cast<uint64_t>(o);
    }
    return v;
}

__global__ void find_max_abs_1d_kernel(const double* __restrict__ in, size_t n, uint64_t* __restrict__ block_max) {
    uint64_t local_max = 0ULL;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint64_t ab = double_abs_bits_dev(in[i]);
        if (ab > local_max) local_max = ab;
    }
    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        uint64_t v = (lane < nw) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) block_max[blockIdx.x] = v;
    }
}

__global__ void finalize_scale_exp_kernel(
    const uint64_t* __restrict__ block_max, int num_blocks, size_t n, int32_t* __restrict__ out_exp) {
    uint64_t local_max = 0ULL;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        uint64_t v = block_max[i];
        if (v > local_max) local_max = v;
    }
    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        uint64_t v = (lane < nw) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) *out_exp = compute_i128_scale_from_abits_dev(v, n);
    }
}

// Transform iterator for zero-extra-buffer CUB decoupled-lookback DevI128 scan!
struct ScaledI128InputIter {
    const double* ptr;
    const int32_t* d_scale_exp;
    size_t offset;

    using value_type = DevI128;
    using difference_type = ptrdiff_t;
    using pointer = DevI128*;
    using reference = DevI128;
    using iterator_category = std::random_access_iterator_tag;

    __host__ __device__ __forceinline__ ScaledI128InputIter(const double* p, const int32_t* se, size_t off = 0)
        : ptr(p), d_scale_exp(se), offset(off) {}

    __device__ __forceinline__ DevI128 operator[](ptrdiff_t idx) const {
        return double_to_i128_dev(ptr[offset + idx], *d_scale_exp);
    }
    __device__ __forceinline__ DevI128 operator*() const {
        return double_to_i128_dev(ptr[offset], *d_scale_exp);
    }
    __host__ __device__ __forceinline__ ScaledI128InputIter operator+(ptrdiff_t n) const {
        return ScaledI128InputIter(ptr, d_scale_exp, offset + n);
    }
    __host__ __device__ __forceinline__ ScaledI128InputIter& operator++() { ++offset; return *this; }
    __host__ __device__ __forceinline__ ScaledI128InputIter operator++(int) { auto t = *this; ++offset; return t; }
    __host__ __device__ __forceinline__ bool operator==(const ScaledI128InputIter& o) const { return offset == o.offset; }
    __host__ __device__ __forceinline__ bool operator!=(const ScaledI128InputIter& o) const { return offset != o.offset; }
    __host__ __device__ __forceinline__ ptrdiff_t operator-(const ScaledI128InputIter& o) const {
        return static_cast<ptrdiff_t>(offset) - static_cast<ptrdiff_t>(o.offset);
    }
};

struct UnscaleI128OutputProxy {
    double* dst;
    const int32_t* d_scale_exp;
    __device__ __forceinline__ void operator=(const DevI128& v) const {
        *dst = i128_to_double_unscale_dev(v, *d_scale_exp);
    }
};

struct UnscaleI128OutputIter {
    double* ptr;
    const int32_t* d_scale_exp;
    size_t offset;

    using value_type = DevI128;
    using difference_type = ptrdiff_t;
    using pointer = DevI128*;
    using reference = UnscaleI128OutputProxy;
    using iterator_category = std::random_access_iterator_tag;

    __host__ __device__ __forceinline__ UnscaleI128OutputIter(double* p, const int32_t* se, size_t off = 0)
        : ptr(p), d_scale_exp(se), offset(off) {}

    __device__ __forceinline__ UnscaleI128OutputProxy operator[](ptrdiff_t idx) const {
        return UnscaleI128OutputProxy{ptr + offset + idx, d_scale_exp};
    }
    __device__ __forceinline__ UnscaleI128OutputProxy operator*() const {
        return UnscaleI128OutputProxy{ptr + offset, d_scale_exp};
    }
    __host__ __device__ __forceinline__ UnscaleI128OutputIter operator+(ptrdiff_t n) const {
        return UnscaleI128OutputIter(ptr, d_scale_exp, offset + n);
    }
    __host__ __device__ __forceinline__ UnscaleI128OutputIter& operator++() { ++offset; return *this; }
    __host__ __device__ __forceinline__ UnscaleI128OutputIter operator++(int) { auto t = *this; ++offset; return t; }
};

// =============================================================================
// Batched Row-Wise Prefix-Sum Kernels (ONE Launch for ALL B rows!)
// =============================================================================

__global__ void batched_prefix_sum_f64_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t len, int inclusive) {
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    double* r_out = out + row * len;

    __shared__ double warp_totals[32];
    double carry = 0.0;
    const int num_warps = blockDim.x >> 5;

    for (size_t base = 0; base < len; base += blockDim.x) {
        const size_t i = base + threadIdx.x;
        double x = (i < len) ? r_in[i] : 0.0;
        double inc = block_inclusive_scan_f64(x, warp_totals);
        double res = inclusive ? (carry + inc) : (carry + inc - x);
        if (i < len) r_out[i] = res;

        carry += warp_totals[num_warps - 1];
        __syncthreads();
    }
}

// Single-global-read, ZERO-FP64 register-cached Exact128 batched prefix-sum (for len <= 2048!)
template <int ITEMS>
__global__ void batched_prefix_sum_i128_reg_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t len, int inclusive) {
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    double* r_out = out + row * len;

    double regs[ITEMS];
    uint64_t local_max = 0ULL;
    #pragma unroll
    for (int t = 0; t < ITEMS; ++t) {
        const size_t i = static_cast<size_t>(t) * blockDim.x + threadIdx.x;
        double x = (i < len) ? r_in[i] : 0.0;
        regs[t] = x;
        if (i < len) {
            uint64_t ab = double_abs_bits_dev(x);
            if (ab > local_max) local_max = ab;
        }
    }

    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[32];
    __shared__ int32_t s_row_exp;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < num_warps) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) s_row_exp = compute_i128_scale_from_abits_dev(v, len);
    }
    __syncthreads();

    const int32_t s_exp = s_row_exp;
    __shared__ DevI128 warp_totals[32];
    DevI128 carry{0ULL, 0LL};

    #pragma unroll
    for (int t = 0; t < ITEMS; ++t) {
        const size_t i = static_cast<size_t>(t) * blockDim.x + threadIdx.x;
        DevI128 x = (i < len) ? double_to_i128_dev(regs[t], s_exp) : DevI128{0ULL, 0LL};
        DevI128 inc = block_inclusive_scan_i128(x, warp_totals);
        DevI128 val = inclusive ? i128_add(carry, inc) : i128_sub(i128_add(carry, inc), x);
        if (i < len) r_out[i] = i128_to_double_unscale_dev(val, s_exp);
        if (t + 1 < ITEMS) {
            carry = i128_add(carry, warp_totals[num_warps - 1]);
            __syncthreads();
        }
    }
}

__global__ void batched_prefix_sum_i128_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t len, int inclusive) {
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    double* r_out = out + row * len;

    uint64_t local_max = 0ULL;
    for (size_t i = threadIdx.x; i < len; i += blockDim.x) {
        uint64_t ab = double_abs_bits_dev(r_in[i]);
        if (ab > local_max) local_max = ab;
    }
    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[32];
    __shared__ int32_t s_row_exp;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < num_warps) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) s_row_exp = compute_i128_scale_from_abits_dev(v, len);
    }
    __syncthreads();

    const int32_t s_exp = s_row_exp;
    __shared__ DevI128 warp_totals[32];
    DevI128 carry{0ULL, 0LL};

    for (size_t base = 0; base < len; base += blockDim.x) {
        const size_t i = base + threadIdx.x;
        DevI128 x = (i < len) ? double_to_i128_dev(r_in[i], s_exp) : DevI128{0ULL, 0LL};
        DevI128 inc = block_inclusive_scan_i128(x, warp_totals);
        DevI128 val = inclusive ? i128_add(carry, inc) : i128_sub(i128_add(carry, inc), x);
        if (i < len) r_out[i] = i128_to_double_unscale_dev(val, s_exp);

        carry = i128_add(carry, warp_totals[num_warps - 1]);
        __syncthreads();
    }
}

// =============================================================================
// Fused Batched Moving Average Kernels
// - Single-pass in-shared-memory scan+diff when len <= 2048 (Exact128) or <= 4096 (FP64)
//   (ZERO intermediate global DRAM traffic, single read + single write!)
// - 2-pass global scratch fallback for arbitrarily long rows
// =============================================================================

__device__ __forceinline__ int64_t max_i64(int64_t a, int64_t b) { return (a > b) ? a : b; }
__device__ __forceinline__ int64_t min_i64(int64_t a, int64_t b) { return (a < b) ? a : b; }

__device__ __forceinline__ int64_t active_count_dev(
    int64_t a, int64_t c, size_t len, int boundary) {
    if (a > c) return 0;
    if (boundary == 0) { // ZeroPad
        int64_t ca = max_i64(0, a);
        int64_t cc = min_i64(static_cast<int64_t>(len) - 1, c);
        return (ca <= cc) ? (cc - ca + 1) : 0;
    }
    return c - a + 1;
}

template <int ITEMS>
__global__ void moving_average_1d_fused_i128_kernel(
    const double* __restrict__ in,
    double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    size_t radius, size_t guard_radius,
    int causal, int boundary,
    int64_t full_count, double inv_full_count) {
    extern __shared__ DevI128 smem_scan[];
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    double* r_out = out + row * out_len;

    __shared__ double s_edge0;
    __shared__ double s_edge1;
    double regs[ITEMS];
    uint64_t local_max = 0ULL;

    #pragma unroll
    for (int t = 0; t < ITEMS; ++t) {
        const size_t i = static_cast<size_t>(t) * blockDim.x + threadIdx.x;
        double x = (i < len) ? r_in[i] : 0.0;
        regs[t] = x;
        if (i < len) {
            uint64_t ab = double_abs_bits_dev(x);
            if (ab > local_max) local_max = ab;
            if (i == 0) s_edge0 = x;
            if (i == len - 1) s_edge1 = x;
        }
    }

    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[32];
    __shared__ int32_t s_row_exp;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < num_warps) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) {
            s_row_exp = compute_i128_scale_from_abits_dev(v, len);
            smem_scan[0] = {0ULL, 0LL};
        }
    }
    __syncthreads();

    const int32_t s_exp = s_row_exp;
    __shared__ DevI128 warp_totals[32];
    DevI128 carry{0ULL, 0LL};

    #pragma unroll
    for (int t = 0; t < ITEMS; ++t) {
        const size_t i = static_cast<size_t>(t) * blockDim.x + threadIdx.x;
        DevI128 x = (i < len) ? double_to_i128_dev(regs[t], s_exp) : DevI128{0ULL, 0LL};
        DevI128 inc = block_inclusive_scan_i128(x, warp_totals);
        if (i < len) smem_scan[i + 1] = i128_add(carry, inc);
        carry = i128_add(carry, warp_totals[num_warps - 1]);
        __syncthreads();
    }

    const DevI128 e0 = (boundary == 1) ? double_to_i128_dev(s_edge0, s_exp) : DevI128{0ULL, 0LL};
    const DevI128 e1 = (boundary == 1) ? double_to_i128_dev(s_edge1, s_exp) : DevI128{0ULL, 0LL};

    auto range_i128 = [&](int64_t a, int64_t c) -> DevI128 {
        if (a > c) return {0ULL, 0LL};
        int64_t ca = max_i64(0, a);
        int64_t cc = min_i64(static_cast<int64_t>(len) - 1, c);
        DevI128 s = (ca <= cc) ? i128_sub(smem_scan[cc + 1], smem_scan[ca]) : DevI128{0ULL, 0LL};
        if (boundary == 1) {
            int64_t lp = max_i64(0, -a);
            int64_t rp = max_i64(0, c - (static_cast<int64_t>(len) - 1));
            if (lp > 0) s = i128_add(s, i128_mul_u64(e0, static_cast<uint64_t>(lp)));
            if (rp > 0) s = i128_add(s, i128_mul_u64(e1, static_cast<uint64_t>(rp)));
        }
        return s;
    };

    for (size_t oi = threadIdx.x; oi < out_len; oi += blockDim.x) {
        const int64_t center = static_cast<int64_t>(oi) +
                               ((boundary == 2) ? static_cast<int64_t>(radius) : 0);
        const int64_t lo = center - static_cast<int64_t>(radius);
        const int64_t hi = causal ? center : (center + static_cast<int64_t>(radius));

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

        const int64_t count = active_count_dev(lo, hi, len, boundary) -
                              active_count_dev(glo, ghi, len, boundary);
        if (count <= 0) {
            r_out[oi] = 0.0;
            continue;
        }
        DevI128 net = i128_sub(range_i128(lo, hi), range_i128(glo, ghi));
        double num = i128_to_double_unscale_dev(net, s_exp);
        r_out[oi] = (count == full_count) ? (num * inv_full_count) : (num / static_cast<double>(count));
    }
}

__global__ void moving_average_1d_fused_f64_kernel(
    const double* __restrict__ in,
    double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    size_t radius, size_t guard_radius,
    int causal, int boundary,
    int64_t full_count, double inv_full_count) {
    extern __shared__ double smem_f64_scan[];
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    double* r_out = out + row * out_len;

    __shared__ double warp_totals[32];
    __shared__ double s_edge0;
    __shared__ double s_edge1;
    if (threadIdx.x == 0) smem_f64_scan[0] = 0.0;

    double carry = 0.0;
    const int num_warps = blockDim.x >> 5;
    for (size_t base = 0; base < len; base += blockDim.x) {
        const size_t i = base + threadIdx.x;
        double x = (i < len) ? r_in[i] : 0.0;
        if (i == 0) s_edge0 = x;
        if (i == len - 1) s_edge1 = x;
        double inc = block_inclusive_scan_f64(x, warp_totals);
        if (i < len) smem_f64_scan[i + 1] = carry + inc;
        carry += warp_totals[num_warps - 1];
        __syncthreads();
    }

    auto range_f64 = [&](int64_t a, int64_t c) -> double {
        if (a > c) return 0.0;
        int64_t ca = max_i64(0, a);
        int64_t cc = min_i64(static_cast<int64_t>(len) - 1, c);
        double s = (ca <= cc) ? (smem_f64_scan[cc + 1] - smem_f64_scan[ca]) : 0.0;
        if (boundary == 1) {
            int64_t lp = max_i64(0, -a);
            int64_t rp = max_i64(0, c - (static_cast<int64_t>(len) - 1));
            if (lp > 0) s += static_cast<double>(lp) * s_edge0;
            if (rp > 0) s += static_cast<double>(rp) * s_edge1;
        }
        return s;
    };

    for (size_t oi = threadIdx.x; oi < out_len; oi += blockDim.x) {
        const int64_t center = static_cast<int64_t>(oi) +
                               ((boundary == 2) ? static_cast<int64_t>(radius) : 0);
        const int64_t lo = center - static_cast<int64_t>(radius);
        const int64_t hi = causal ? center : (center + static_cast<int64_t>(radius));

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

        const int64_t count = active_count_dev(lo, hi, len, boundary) -
                              active_count_dev(glo, ghi, len, boundary);
        if (count <= 0) {
            r_out[oi] = 0.0;
            continue;
        }
        double num = range_f64(lo, hi) - range_f64(glo, ghi);
        r_out[oi] = (count == full_count) ? (num * inv_full_count) : (num / static_cast<double>(count));
    }
}

// Step 1 of general Exact128 batched moving average (len > 2048): build exact DevI128 prefix sum per row
__global__ void batched_scan_to_i128_buf_kernel(
    const double* __restrict__ in,
    DevI128* __restrict__ scan_out,   // size batch * (len + 1)
    int32_t* __restrict__ row_exps,   // size batch
    size_t batch, size_t len) {
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    DevI128* r_scan = scan_out + row * (len + 1);

    uint64_t local_max = 0ULL;
    for (size_t i = threadIdx.x; i < len; i += blockDim.x) {
        uint64_t ab = double_abs_bits_dev(r_in[i]);
        if (ab > local_max) local_max = ab;
    }
    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[32];
    __shared__ int32_t s_row_exp;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < num_warps) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) {
            s_row_exp = compute_i128_scale_from_abits_dev(v, len);
            row_exps[row] = s_row_exp;
            r_scan[0] = {0ULL, 0LL};
        }
    }
    __syncthreads();

    const int32_t s_exp = s_row_exp;
    __shared__ DevI128 warp_totals[32];
    DevI128 carry{0ULL, 0LL};

    for (size_t base = 0; base < len; base += blockDim.x) {
        const size_t i = base + threadIdx.x;
        DevI128 x = (i < len) ? double_to_i128_dev(r_in[i], s_exp) : DevI128{0ULL, 0LL};
        DevI128 inc = block_inclusive_scan_i128(x, warp_totals);
        if (i < len) r_scan[i + 1] = i128_add(carry, inc);
        carry = i128_add(carry, warp_totals[num_warps - 1]);
        __syncthreads();
    }
}

__global__ void ma_from_i128_scan_kernel(
    const double* __restrict__ in,
    const DevI128* __restrict__ scan_buf,
    const int32_t* __restrict__ row_exps,
    double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    size_t radius, size_t guard_radius,
    int causal, int boundary,
    int64_t full_count, double inv_full_count) {
    const size_t oi = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = blockIdx.y;
    if (row >= batch || oi >= out_len) return;

    const double* r_in = in + row * len;
    const DevI128* r_scan = scan_buf + row * (len + 1);
    const int32_t s_exp = row_exps[row];

    const int64_t center = static_cast<int64_t>(oi) +
                           ((boundary == 2) ? static_cast<int64_t>(radius) : 0);
    const int64_t lo = center - static_cast<int64_t>(radius);
    const int64_t hi = causal ? center : (center + static_cast<int64_t>(radius));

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

    auto range_i128 = [&](int64_t a, int64_t c) -> DevI128 {
        if (a > c) return {0ULL, 0LL};
        int64_t ca = max_i64(0, a);
        int64_t cc = min_i64(static_cast<int64_t>(len) - 1, c);
        DevI128 s = (ca <= cc) ? i128_sub(r_scan[cc + 1], r_scan[ca]) : DevI128{0ULL, 0LL};
        if (boundary == 1) {
            int64_t lp = max_i64(0, -a);
            int64_t rp = max_i64(0, c - (static_cast<int64_t>(len) - 1));
            if (lp > 0) s = i128_add(s, i128_mul_u64(double_to_i128_dev(r_in[0], s_exp), static_cast<uint64_t>(lp)));
            if (rp > 0) s = i128_add(s, i128_mul_u64(double_to_i128_dev(r_in[len - 1], s_exp), static_cast<uint64_t>(rp)));
        }
        return s;
    };

    const int64_t count = active_count_dev(lo, hi, len, boundary) -
                          active_count_dev(glo, ghi, len, boundary);
    if (count <= 0) {
        out[row * out_len + oi] = 0.0;
        return;
    }

    DevI128 net = i128_sub(range_i128(lo, hi), range_i128(glo, ghi));
    double num = i128_to_double_unscale_dev(net, s_exp);
    out[row * out_len + oi] = (count == full_count) ? (num * inv_full_count) : (num / static_cast<double>(count));
}

__global__ void batched_scan_to_f64_buf_kernel(
    const double* __restrict__ in,
    double* __restrict__ scan_out, // batch * (len + 1)
    size_t batch, size_t len) {
    const size_t row = blockIdx.x;
    if (row >= batch) return;
    const double* r_in = in + row * len;
    double* r_scan = scan_out + row * (len + 1);
    if (threadIdx.x == 0) r_scan[0] = 0.0;

    __shared__ double warp_totals[32];
    double carry = 0.0;
    const int num_warps = blockDim.x >> 5;
    for (size_t base = 0; base < len; base += blockDim.x) {
        const size_t i = base + threadIdx.x;
        double x = (i < len) ? r_in[i] : 0.0;
        double inc = block_inclusive_scan_f64(x, warp_totals);
        if (i < len) r_scan[i + 1] = carry + inc;
        carry += warp_totals[num_warps - 1];
        __syncthreads();
    }
}

__global__ void ma_from_f64_scan_kernel(
    const double* __restrict__ in,
    const double* __restrict__ scan_buf,
    double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    size_t radius, size_t guard_radius,
    int causal, int boundary,
    int64_t full_count, double inv_full_count) {
    const size_t oi = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = blockIdx.y;
    if (row >= batch || oi >= out_len) return;

    const double* r_in = in + row * len;
    const double* r_scan = scan_buf + row * (len + 1);

    const int64_t center = static_cast<int64_t>(oi) +
                           ((boundary == 2) ? static_cast<int64_t>(radius) : 0);
    const int64_t lo = center - static_cast<int64_t>(radius);
    const int64_t hi = causal ? center : (center + static_cast<int64_t>(radius));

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

    auto range_f64 = [&](int64_t a, int64_t c) -> double {
        if (a > c) return 0.0;
        int64_t ca = max_i64(0, a);
        int64_t cc = min_i64(static_cast<int64_t>(len) - 1, c);
        double s = (ca <= cc) ? (r_scan[cc + 1] - r_scan[ca]) : 0.0;
        if (boundary == 1) {
            int64_t lp = max_i64(0, -a);
            int64_t rp = max_i64(0, c - (static_cast<int64_t>(len) - 1));
            if (lp > 0) s += static_cast<double>(lp) * r_in[0];
            if (rp > 0) s += static_cast<double>(rp) * r_in[len - 1];
        }
        return s;
    };

    const int64_t count = active_count_dev(lo, hi, len, boundary) -
                          active_count_dev(glo, ghi, len, boundary);
    if (count <= 0) {
        out[row * out_len + oi] = 0.0;
        return;
    }
    double num = range_f64(lo, hi) - range_f64(glo, ghi);
    out[row * out_len + oi] = (count == full_count) ? (num * inv_full_count) : (num / static_cast<double>(count));
}

// =============================================================================
// 1D & 2D STENCILS: Native FP64 vs INT32 Karatsuba (~1e-16) vs Double-Float EFT (~1e-14)
// =============================================================================

struct alignas(16) SplitWeight27 {
    int32_t w0;
    int32_t w1;
    int32_t w01; // w0 + w1
    int32_t pad;
};

__host__ __device__ __forceinline__ int2 double_to_limb27_dev(double x, int32_t scale_exp) {
    if (x == 0.0) return {0, 0};
    int64_t v = 0;
#ifdef __CUDA_ARCH__
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
#else
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const bool neg = (bits >> 63) != 0;
    const int32_t biased = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    uint64_t mant = bits & ((1ULL << 52) - 1ULL);
    int32_t raw_exp = 0;
    if (biased == 0) {
        raw_exp = -1074;
    } else {
        mant |= (1ULL << 52);
        raw_exp = biased - 1075;
    }
    const int32_t shift = raw_exp + scale_exp;
    if (shift < 0) {
        int32_t rs = -shift;
        if (rs >= 53) return {0, 0};
        uint64_t mag = mant >> rs;
        v = neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
    } else {
        uint64_t mag = mant << shift;
        v = neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
    }
    int64_t low_u = v & ((int64_t{1} << 27) - 1);
    int32_t v0 = static_cast<int32_t>((low_u >= (int64_t{1} << 26)) ? (low_u - (int64_t{1} << 27)) : low_u);
    int32_t v1 = static_cast<int32_t>((v - static_cast<int64_t>(v0)) >> 27);
    return {v0, v1};
}

__device__ __forceinline__ double finish_karatsuba27_dev(
    int64_t acc0, int64_t acc1, int64_t acc2, int32_t total_scale_exp) {
    const int64_t mid = acc1 - acc0 - acc2;
    DevI128 sum = i128_from_i64(acc0);
    sum = i128_add(sum, i128_shl(i128_from_i64(mid), 27u));
    sum = i128_add(sum, i128_shl(i128_from_i64(acc2), 54u));
    return i128_to_double_unscale_dev(sum, total_scale_exp);
}

// --- 1D Stencil: Native FP64 Shared-Mem Tiled Baseline ---
__global__ void stencil_1d_fp64_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    const double* __restrict__ weights, int R, int boundary) {
    extern __shared__ double smem_f64[];
    const size_t row = blockIdx.y;
    if (row >= batch) return;
    const double* r_in = in + row * len;

    const int tile_w = blockDim.x;
    const int smem_w = tile_w + 2 * R;
    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * tile_w +
                               ((boundary == 2) ? R : 0) - R;

    for (int s = threadIdx.x; s < smem_w; s += blockDim.x) {
        int64_t idx = tile_start + s;
        double v = 0.0;
        if (idx >= 0 && idx < static_cast<int64_t>(len)) {
            v = r_in[idx];
        } else if (boundary == 1) {
            v = (idx < 0) ? r_in[0] : r_in[len - 1];
        }
        smem_f64[s] = v;
    }
    __syncthreads();

    const size_t oi = static_cast<size_t>(blockIdx.x) * tile_w + threadIdx.x;
    if (oi >= out_len) return;

    const int K = 2 * R + 1;
    double acc = 0.0;
    const double* base = smem_f64 + threadIdx.x;
    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        acc = fma(base[k], weights[k], acc);
    }
    out[row * out_len + oi] = acc;
}

// --- 1D Stencil: Single-Load In-Place INT32 Karatsuba with 4x Thread Coarsening ---
// 128 threads/block -> 512 outputs/block (4 strided bank-conflict-free outputs per thread)
__global__ void stencil_1d_int32_emu_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    const int4* __restrict__ sw4, int R, int32_t w_scale_exp, int boundary) {
    extern __shared__ int2 smem_i2[];
    double* smem_f64 = reinterpret_cast<double*>(smem_i2);

    const size_t row = blockIdx.y;
    if (row >= batch) return;
    const double* r_in = in + row * len;

    constexpr int BTHREADS = 128;
    constexpr int TILE_W = BTHREADS * 4; // 512
    const int smem_w = TILE_W + 2 * R;
    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * TILE_W +
                               ((boundary == 2) ? R : 0) - R;

    // Step 1: Single global load into shared mem + pure-integer max-abs reduction
    uint64_t local_max = 0ULL;
    for (int s = threadIdx.x; s < smem_w; s += BTHREADS) {
        int64_t idx = tile_start + s;
        double v = 0.0;
        if (idx >= 0 && idx < static_cast<int64_t>(len)) v = r_in[idx];
        else if (boundary == 1) v = (idx < 0) ? r_in[0] : r_in[len - 1];
        smem_f64[s] = v;
        uint64_t ab = double_abs_bits_dev(v);
        if (ab > local_max) local_max = ab;
    }
    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[4];
    __shared__ int32_t s_a_exp;
    __shared__ int s_tile_zero;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < 4) ? wm[lane] : 0ULL;
        uint64_t o2 = static_cast<uint64_t>(__shfl_down_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), 2));
        if (o2 > v) v = o2;
        uint64_t o1 = static_cast<uint64_t>(__shfl_down_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), 1));
        if (o1 > v) v = o1;
        if (lane == 0) {
            s_tile_zero = (v == 0ULL) ? 1 : 0;
            s_a_exp = (v == 0ULL || (v >> 52) == 0x7FFULL) ? 0 : (53 - frexp_exp_from_abits_dev(v));
        }
    }
    __syncthreads();

    const size_t base_oi = static_cast<size_t>(blockIdx.x) * TILE_W + threadIdx.x;
    if (s_tile_zero) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            size_t oi = base_oi + static_cast<size_t>(c) * BTHREADS;
            if (oi < out_len) out[row * out_len + oi] = 0.0;
        }
        return;
    }

    // Step 2: In-place double -> balanced 27-bit int2 conversion in shared memory (zero extra global reads!)
    const int32_t a_exp = s_a_exp;
    for (int s = threadIdx.x; s < smem_w; s += BTHREADS) {
        double v = smem_f64[s];
        smem_i2[s] = double_to_limb27_dev(v, a_exp);
    }
    __syncthreads();

    if (base_oi >= out_len) return;

    // Step 3: 4-output bank-conflict-free INT32 wide Karatsuba loop (weight amortized 4x!)
    const int K = 2 * R + 1;
    int64_t a0_0 = 0, a1_0 = 0, a2_0 = 0;
    int64_t a0_1 = 0, a1_1 = 0, a2_1 = 0;
    int64_t a0_2 = 0, a1_2 = 0, a2_2 = 0;
    int64_t a0_3 = 0, a1_3 = 0, a2_3 = 0;
    const int2* b0 = smem_i2 + threadIdx.x;
    const int2* b1 = b0 + BTHREADS;
    const int2* b2 = b0 + 2 * BTHREADS;
    const int2* b3 = b0 + 3 * BTHREADS;

    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        int4 w = __ldg(sw4 + k);
        int2 v0 = b0[k];
        a0_0 += static_cast<int64_t>(v0.x) * w.x;
        a2_0 += static_cast<int64_t>(v0.y) * w.y;
        a1_0 += static_cast<int64_t>(v0.x + v0.y) * w.z;

        int2 v1 = b1[k];
        a0_1 += static_cast<int64_t>(v1.x) * w.x;
        a2_1 += static_cast<int64_t>(v1.y) * w.y;
        a1_1 += static_cast<int64_t>(v1.x + v1.y) * w.z;

        int2 v2 = b2[k];
        a0_2 += static_cast<int64_t>(v2.x) * w.x;
        a2_2 += static_cast<int64_t>(v2.y) * w.y;
        a1_2 += static_cast<int64_t>(v2.x + v2.y) * w.z;

        int2 v3 = b3[k];
        a0_3 += static_cast<int64_t>(v3.x) * w.x;
        a2_3 += static_cast<int64_t>(v3.y) * w.y;
        a1_3 += static_cast<int64_t>(v3.x + v3.y) * w.z;
    }

    const int32_t tot_exp = a_exp + w_scale_exp;
    double* r_out = out + row * out_len;
    r_out[base_oi] = finish_karatsuba27_dev(a0_0, a1_0, a2_0, tot_exp);
    if (base_oi + BTHREADS < out_len) r_out[base_oi + BTHREADS] = finish_karatsuba27_dev(a0_1, a1_1, a2_1, tot_exp);
    if (base_oi + 2 * BTHREADS < out_len) r_out[base_oi + 2 * BTHREADS] = finish_karatsuba27_dev(a0_2, a1_2, a2_2, tot_exp);
    if (base_oi + 3 * BTHREADS < out_len) r_out[base_oi + 3 * BTHREADS] = finish_karatsuba27_dev(a0_3, a1_3, a2_3, tot_exp);
}

// --- 1D Stencil: Pure FP32 Double-Float EFT with 4x Thread Coarsening ---
// ZERO max-abs pass, ZERO FP64 inner loop, 12 FP32 ops/tap!
__global__ void stencil_1d_df64_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t batch, size_t len, size_t out_len,
    const df64* __restrict__ weights, int R, int boundary) {
    extern __shared__ df64 smem_df[];
    const size_t row = blockIdx.y;
    if (row >= batch) return;
    const double* r_in = in + row * len;

    constexpr int BTHREADS = 128;
    constexpr int TILE_W = BTHREADS * 4; // 512
    const int smem_w = TILE_W + 2 * R;
    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * TILE_W +
                               ((boundary == 2) ? R : 0) - R;

    for (int s = threadIdx.x; s < smem_w; s += BTHREADS) {
        int64_t idx = tile_start + s;
        double v = 0.0;
        if (idx >= 0 && idx < static_cast<int64_t>(len)) v = r_in[idx];
        else if (boundary == 1) v = (idx < 0) ? r_in[0] : r_in[len - 1];
        smem_df[s] = df64::from_double(v);
    }
    __syncthreads();

    const size_t base_oi = static_cast<size_t>(blockIdx.x) * TILE_W + threadIdx.x;
    if (base_oi >= out_len) return;

    const int K = 2 * R + 1;
    float h0 = 0.0f, l0 = 0.0f;
    float h1 = 0.0f, l1 = 0.0f;
    float h2 = 0.0f, l2 = 0.0f;
    float h3 = 0.0f, l3 = 0.0f;
    const df64* b0 = smem_df + threadIdx.x;
    const df64* b1 = b0 + BTHREADS;
    const df64* b2 = b0 + 2 * BTHREADS;
    const df64* b3 = b0 + 3 * BTHREADS;

    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        float2 wf = __ldg(reinterpret_cast<const float2*>(weights + k));
        df64 w(wf.x, wf.y);
        df_fma_unnorm(b0[k], w, h0, l0);
        df_fma_unnorm(b1[k], w, h1, l1);
        df_fma_unnorm(b2[k], w, h2, l2);
        df_fma_unnorm(b3[k], w, h3, l3);
    }

    double* r_out = out + row * out_len;
    r_out[base_oi] = df_renorm(h0, l0).to_double();
    if (base_oi + BTHREADS < out_len) r_out[base_oi + BTHREADS] = df_renorm(h1, l1).to_double();
    if (base_oi + 2 * BTHREADS < out_len) r_out[base_oi + 2 * BTHREADS] = df_renorm(h2, l2).to_double();
    if (base_oi + 3 * BTHREADS < out_len) r_out[base_oi + 3 * BTHREADS] = df_renorm(h3, l3).to_double();
}

// --- 2D Stencil: Native FP64 Shared-Mem Tiled Baseline (16x16 output tile) ---
__global__ void stencil_2d_fp64_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t H, size_t W, size_t outH, size_t outW,
    const double* __restrict__ weights, int Rh, int Rw, int boundary) {
    extern __shared__ double smem_f64[];
    const int tile_x = blockDim.x; // 16
    const int tile_y = blockDim.y; // 16
    const int sm_w = tile_x + 2 * Rw;
    const int sm_h = tile_y + 2 * Rh;

    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * tile_y + ((boundary == 2) ? Rh : 0) - Rh;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * tile_x + ((boundary == 2) ? Rw : 0) - Rw;

    const int tid = threadIdx.y * tile_x + threadIdx.x;
    const int nthreads = tile_x * tile_y;
    const int sm_tot = sm_h * sm_w;

    for (int idx = tid; idx < sm_tot; idx += nthreads) {
        int sy = idx / sm_w;
        int sx = idx - sy * sm_w;
        int64_t gr = r0 + sy;
        int64_t gc = c0 + sx;
        double v = 0.0;
        if (gr >= 0 && gr < static_cast<int64_t>(H) && gc >= 0 && gc < static_cast<int64_t>(W)) {
            v = in[gr * W + gc];
        } else if (boundary == 1) {
            int64_t cr = max_i64(0, min_i64(static_cast<int64_t>(H) - 1, gr));
            int64_t cc = max_i64(0, min_i64(static_cast<int64_t>(W) - 1, gc));
            v = in[cr * W + cc];
        }
        smem_f64[idx] = v;
    }
    __syncthreads();

    const size_t orow = static_cast<size_t>(blockIdx.y) * tile_y + threadIdx.y;
    const size_t ocol = static_cast<size_t>(blockIdx.x) * tile_x + threadIdx.x;
    if (orow >= outH || ocol >= outW) return;

    const int kH = 2 * Rh + 1;
    const int kW = 2 * Rw + 1;
    double acc = 0.0;
    for (int kr = 0; kr < kH; ++kr) {
        const double* srow = smem_f64 + (threadIdx.y + kr) * sm_w + threadIdx.x;
        const double* wrow = weights + kr * kW;
        #pragma unroll 4
        for (int kc = 0; kc < kW; ++kc) {
            acc = fma(srow[kc], wrow[kc], acc);
        }
    }
    out[orow * outW + ocol] = acc;
}

// --- 2D Stencil: 32x32 4-Row Sliding-Window INT32 Karatsuba (0.25 LDS + 0.25 LDG per tap!) ---
// Block = (32, 8) = 256 threads; each thread computes 4 vertically adjacent rows -> 32x32 tile.
// Weights are transposed (kc * kH + kr) as int4 for contiguous uniform broadcast!
__global__ void stencil_2d_int32_emu_32x32_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t H, size_t W, size_t outH, size_t outW,
    const int4* __restrict__ sw4_T, int Rh, int Rw, int32_t w_scale_exp, int boundary) {
    extern __shared__ int2 smem_i2[];
    double* smem_f64 = reinterpret_cast<double*>(smem_i2);

    constexpr int TILE_X = 32;
    constexpr int TILE_Y = 32;
    const int sm_w = TILE_X + 2 * Rw;
    const int sm_h = TILE_Y + 2 * Rh;
    const int sm_tot = sm_h * sm_w;

    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * TILE_Y + ((boundary == 2) ? Rh : 0) - Rh;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * TILE_X + ((boundary == 2) ? Rw : 0) - Rw;

    const int tid = threadIdx.y * 32 + threadIdx.x; // 0..255
    uint64_t local_max = 0ULL;
    for (int idx = tid; idx < sm_tot; idx += 256) {
        int sy = idx / sm_w;
        int sx = idx - sy * sm_w;
        int64_t gr = r0 + sy;
        int64_t gc = c0 + sx;
        double v = 0.0;
        if (gr >= 0 && gr < static_cast<int64_t>(H) && gc >= 0 && gc < static_cast<int64_t>(W)) {
            v = in[gr * W + gc];
        } else if (boundary == 1) {
            int64_t cr = max_i64(0, min_i64(static_cast<int64_t>(H) - 1, gr));
            int64_t cc = max_i64(0, min_i64(static_cast<int64_t>(W) - 1, gc));
            v = in[cr * W + cc];
        }
        smem_f64[idx] = v;
        uint64_t ab = double_abs_bits_dev(v);
        if (ab > local_max) local_max = ab;
    }

    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[8];
    __shared__ int32_t s_a_exp;
    __shared__ int s_tile_zero;
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < 8) ? wm[lane] : 0ULL;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), off);
            if (static_cast<uint64_t>(o) > v) v = static_cast<uint64_t>(o);
        }
        if (lane == 0) {
            s_tile_zero = (v == 0ULL) ? 1 : 0;
            s_a_exp = (v == 0ULL || (v >> 52) == 0x7FFULL) ? 0 : (53 - frexp_exp_from_abits_dev(v));
        }
    }
    __syncthreads();

    const int y_base = threadIdx.y * 4;
    const size_t orow0 = static_cast<size_t>(blockIdx.y) * TILE_Y + y_base;
    const size_t ocol = static_cast<size_t>(blockIdx.x) * TILE_X + threadIdx.x;
    if (s_tile_zero) {
        if (ocol < outW) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (orow0 + c < outH) out[(orow0 + c) * outW + ocol] = 0.0;
            }
        }
        return;
    }

    // In-place double -> balanced 27-bit int2 in shared memory
    const int32_t a_exp = s_a_exp;
    for (int idx = tid; idx < sm_tot; idx += 256) {
        double v = smem_f64[idx];
        smem_i2[idx] = double_to_limb27_dev(v, a_exp);
    }
    __syncthreads();

    if (ocol >= outW || orow0 >= outH) return;

    const int kH = 2 * Rh + 1;
    const int kW = 2 * Rw + 1;

    int64_t a0_0 = 0, a1_0 = 0, a2_0 = 0;
    int64_t a0_1 = 0, a1_1 = 0, a2_1 = 0;
    int64_t a0_2 = 0, a1_2 = 0, a2_2 = 0;
    int64_t a0_3 = 0, a1_3 = 0, a2_3 = 0;

    for (int kc = 0; kc < kW; ++kc) {
        const int2* scol = smem_i2 + y_base * sm_w + (threadIdx.x + kc);
        const int4* wcol = sw4_T + kc * kH;
        int2 v0 = scol[0];        int32_t s0 = v0.x + v0.y;
        int2 v1 = scol[sm_w];     int32_t s1 = v1.x + v1.y;
        int2 v2 = scol[2 * sm_w]; int32_t s2 = v2.x + v2.y;

        #pragma unroll 4
        for (int kr = 0; kr < kH; ++kr) {
            int2 v3 = scol[(kr + 3) * sm_w];
            int32_t s3 = v3.x + v3.y;
            int4 w = __ldg(wcol + kr);

            a0_0 += static_cast<int64_t>(v0.x) * w.x;
            a2_0 += static_cast<int64_t>(v0.y) * w.y;
            a1_0 += static_cast<int64_t>(s0)   * w.z;

            a0_1 += static_cast<int64_t>(v1.x) * w.x;
            a2_1 += static_cast<int64_t>(v1.y) * w.y;
            a1_1 += static_cast<int64_t>(s1)   * w.z;

            a0_2 += static_cast<int64_t>(v2.x) * w.x;
            a2_2 += static_cast<int64_t>(v2.y) * w.y;
            a1_2 += static_cast<int64_t>(s2)   * w.z;

            a0_3 += static_cast<int64_t>(v3.x) * w.x;
            a2_3 += static_cast<int64_t>(v3.y) * w.y;
            a1_3 += static_cast<int64_t>(s3)   * w.z;

            v0 = v1; s0 = s1;
            v1 = v2; s1 = s2;
            v2 = v3; s2 = s3;
        }
    }

    const int32_t tot_exp = a_exp + w_scale_exp;
    out[(orow0 + 0) * outW + ocol] = finish_karatsuba27_dev(a0_0, a1_0, a2_0, tot_exp);
    if (orow0 + 1 < outH) out[(orow0 + 1) * outW + ocol] = finish_karatsuba27_dev(a0_1, a1_1, a2_1, tot_exp);
    if (orow0 + 2 < outH) out[(orow0 + 2) * outW + ocol] = finish_karatsuba27_dev(a0_2, a1_2, a2_2, tot_exp);
    if (orow0 + 3 < outH) out[(orow0 + 3) * outW + ocol] = finish_karatsuba27_dev(a0_3, a1_3, a2_3, tot_exp);
}

// --- 2D Stencil: 32x32 4-Row Sliding-Window Pure FP32 Double-Float EFT ---
// ZERO max-abs pass, ZERO FP64 inner loop, 0.25 LDS + 0.25 LDG + 12 FP32 ops/tap!
__global__ void stencil_2d_df64_32x32_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t H, size_t W, size_t outH, size_t outW,
    const df64* __restrict__ w_T, int Rh, int Rw, int boundary) {
    extern __shared__ df64 smem_df[];

    constexpr int TILE_X = 32;
    constexpr int TILE_Y = 32;
    const int sm_w = TILE_X + 2 * Rw;
    const int sm_h = TILE_Y + 2 * Rh;
    const int sm_tot = sm_h * sm_w;

    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * TILE_Y + ((boundary == 2) ? Rh : 0) - Rh;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * TILE_X + ((boundary == 2) ? Rw : 0) - Rw;

    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int idx = tid; idx < sm_tot; idx += 256) {
        int sy = idx / sm_w;
        int sx = idx - sy * sm_w;
        int64_t gr = r0 + sy;
        int64_t gc = c0 + sx;
        double v = 0.0;
        if (gr >= 0 && gr < static_cast<int64_t>(H) && gc >= 0 && gc < static_cast<int64_t>(W)) {
            v = in[gr * W + gc];
        } else if (boundary == 1) {
            int64_t cr = max_i64(0, min_i64(static_cast<int64_t>(H) - 1, gr));
            int64_t cc = max_i64(0, min_i64(static_cast<int64_t>(W) - 1, gc));
            v = in[cr * W + cc];
        }
        smem_df[idx] = df64::from_double(v);
    }
    __syncthreads();

    const int y_base = threadIdx.y * 4;
    const size_t orow0 = static_cast<size_t>(blockIdx.y) * TILE_Y + y_base;
    const size_t ocol = static_cast<size_t>(blockIdx.x) * TILE_X + threadIdx.x;
    if (ocol >= outW || orow0 >= outH) return;

    const int kH = 2 * Rh + 1;
    const int kW = 2 * Rw + 1;

    float h0 = 0.0f, l0 = 0.0f;
    float h1 = 0.0f, l1 = 0.0f;
    float h2 = 0.0f, l2 = 0.0f;
    float h3 = 0.0f, l3 = 0.0f;

    for (int kc = 0; kc < kW; ++kc) {
        const df64* scol = smem_df + y_base * sm_w + (threadIdx.x + kc);
        const float2* wcol = reinterpret_cast<const float2*>(w_T + kc * kH);
        df64 v0 = scol[0];
        df64 v1 = scol[sm_w];
        df64 v2 = scol[2 * sm_w];

        #pragma unroll 4
        for (int kr = 0; kr < kH; ++kr) {
            df64 v3 = scol[(kr + 3) * sm_w];
            float2 wf = __ldg(wcol + kr);
            df64 w(wf.x, wf.y);

            df_fma_unnorm(v0, w, h0, l0);
            df_fma_unnorm(v1, w, h1, l1);
            df_fma_unnorm(v2, w, h2, l2);
            df_fma_unnorm(v3, w, h3, l3);

            v0 = v1; v1 = v2; v2 = v3;
        }
    }

    out[(orow0 + 0) * outW + ocol] = df_renorm(h0, l0).to_double();
    if (orow0 + 1 < outH) out[(orow0 + 1) * outW + ocol] = df_renorm(h1, l1).to_double();
    if (orow0 + 2 < outH) out[(orow0 + 2) * outW + ocol] = df_renorm(h2, l2).to_double();
    if (orow0 + 3 < outH) out[(orow0 + 3) * outW + ocol] = df_renorm(h3, l3).to_double();
}

// --- 2D Stencil: 16x16 Fallback for wide asymmetric stencils (>48 KB smem at 32x32) ---
__global__ void stencil_2d_int32_emu_16x16_kernel(
    const double* __restrict__ in, double* __restrict__ out,
    size_t H, size_t W, size_t outH, size_t outW,
    const int4* __restrict__ sw4, int Rh, int Rw, int32_t w_scale_exp, int boundary) {
    extern __shared__ int2 smem_i2[];
    double* smem_f64 = reinterpret_cast<double*>(smem_i2);
    const int tile_x = 16, tile_y = 16;
    const int sm_w = tile_x + 2 * Rw;
    const int sm_h = tile_y + 2 * Rh;
    const int sm_tot = sm_h * sm_w;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * tile_y + ((boundary == 2) ? Rh : 0) - Rh;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * tile_x + ((boundary == 2) ? Rw : 0) - Rw;
    const int tid = threadIdx.y * tile_x + threadIdx.x;

    uint64_t local_max = 0ULL;
    for (int idx = tid; idx < sm_tot; idx += 256) {
        int sy = idx / sm_w;
        int sx = idx - sy * sm_w;
        int64_t gr = r0 + sy, gc = c0 + sx;
        double v = 0.0;
        if (gr >= 0 && gr < static_cast<int64_t>(H) && gc >= 0 && gc < static_cast<int64_t>(W)) v = in[gr * W + gc];
        else if (boundary == 1) {
            v = in[max_i64(0, min_i64(static_cast<int64_t>(H) - 1, gr)) * W +
                   max_i64(0, min_i64(static_cast<int64_t>(W) - 1, gc))];
        }
        smem_f64[idx] = v;
        uint64_t ab = double_abs_bits_dev(v);
        if (ab > local_max) local_max = ab;
    }
    local_max = warp_max_u64(local_max);
    __shared__ uint64_t wm[8];
    __shared__ int32_t s_a_exp;
    __shared__ int s_tile_zero;
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) wm[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < 8) ? wm[lane] : 0ULL;
        for (int off = 4; off > 0; off >>= 1) {
            unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), off);
            if (static_cast<uint64_t>(o) > v) v = static_cast<uint64_t>(o);
        }
        if (lane == 0) {
            s_tile_zero = (v == 0ULL) ? 1 : 0;
            s_a_exp = (v == 0ULL || (v >> 52) == 0x7FFULL) ? 0 : (53 - frexp_exp_from_abits_dev(v));
        }
    }
    __syncthreads();
    const size_t orow = static_cast<size_t>(blockIdx.y) * tile_y + threadIdx.y;
    const size_t ocol = static_cast<size_t>(blockIdx.x) * tile_x + threadIdx.x;
    if (s_tile_zero) {
        if (orow < outH && ocol < outW) out[orow * outW + ocol] = 0.0;
        return;
    }
    const int32_t a_exp = s_a_exp;
    for (int idx = tid; idx < sm_tot; idx += 256) smem_i2[idx] = double_to_limb27_dev(smem_f64[idx], a_exp);
    __syncthreads();
    if (orow >= outH || ocol >= outW) return;

    const int kH = 2 * Rh + 1, kW = 2 * Rw + 1;
    int64_t acc0 = 0, acc1 = 0, acc2 = 0;
    for (int kr = 0; kr < kH; ++kr) {
        const int2* srow = smem_i2 + (threadIdx.y + kr) * sm_w + threadIdx.x;
        const int4* wrow = sw4 + kr * kW;
        for (int kc = 0; kc < kW; ++kc) {
            int2 a = srow[kc];
            int4 w = __ldg(wrow + kc);
            acc0 += static_cast<int64_t>(a.x) * w.x;
            acc2 += static_cast<int64_t>(a.y) * w.y;
            acc1 += static_cast<int64_t>(a.x + a.y) * w.z;
        }
    }
    out[orow * outW + ocol] = finish_karatsuba27_dev(acc0, acc1, acc2, a_exp + w_scale_exp);
}

// =============================================================================
// Batched 2D Prefix-Sum (Summed-Area Table) & 2D Moving Average (O(1)/cell!)
// Supports StandardFp64 and Spike-Immune Exact128 with Optional 2D Guard Box!
// =============================================================================

// =============================================================================
// High-Performance 2-Pass Aligned Dynamic-Exponent 2D Prefix-Sum Kernels
// (Eliminates find_plane_scale_exp DRAM pass + removes misaligned +1 stride!)
// =============================================================================

__global__ void sat_2d_row_scan_dyn_i128_kernel(
    const double* __restrict__ in,
    DevI128* __restrict__ sat,     // [batch, H, W] (100% aligned stride W!)
    int32_t* __restrict__ row_exps,// [batch, H]
    size_t batch, size_t H, size_t W, size_t scale_cap) {
    const size_t y = blockIdx.x;
    const size_t b = blockIdx.y;
    if (b >= batch || y >= H) return;

    const double* r_in = in + (b * H + y) * W;
    DevI128* r_sat = sat + (b * H + y) * W;
    const size_t plane_elems = scale_cap;

    __shared__ uint64_t wm[32];
    __shared__ int32_t s_row_s;
    __shared__ DevI128 warp_totals[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    if (W <= static_cast<size_t>(blockDim.x)) {
        // Single-chunk register-cached path: reads d_in ONCE!
        const double xv = (threadIdx.x < W) ? r_in[threadIdx.x] : 0.0;
        uint64_t lmax = warp_max_u64(double_abs_bits_dev(xv));
        if (lane == 0) wm[warp] = lmax;
        __syncthreads();
        if (warp == 0) {
            uint64_t v = (lane < num_warps) ? wm[lane] : 0ULL;
            v = warp_max_u64(v);
            if (lane == 0) {
                const int32_t rs = (v == 0ULL) ? kZeroRowScale
                                               : compute_i128_scale_from_abits_dev(v, plane_elems);
                s_row_s = rs;
                row_exps[b * H + y] = rs;
            }
        }
        __syncthreads();
        const int32_t rs = s_row_s;
        if (rs == kZeroRowScale) {
            if (threadIdx.x < W) r_sat[threadIdx.x] = {0ULL, 0LL};
            return;
        }
        DevI128 val = (threadIdx.x < W) ? double_to_i128_dev(xv, rs) : DevI128{0ULL, 0LL};
        DevI128 inc = block_inclusive_scan_i128(val, warp_totals);
        if (threadIdx.x < W) r_sat[threadIdx.x] = inc;
        return;
    }

    // General multi-chunk row path
    uint64_t lmax = 0ULL;
    for (size_t x = threadIdx.x; x < W; x += blockDim.x) {
        uint64_t ab = double_abs_bits_dev(r_in[x]);
        if (ab > lmax) lmax = ab;
    }
    lmax = warp_max_u64(lmax);
    if (lane == 0) wm[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        uint64_t v = (lane < num_warps) ? wm[lane] : 0ULL;
        v = warp_max_u64(v);
        if (lane == 0) {
            const int32_t rs = (v == 0ULL) ? kZeroRowScale
                                           : compute_i128_scale_from_abits_dev(v, plane_elems);
            s_row_s = rs;
            row_exps[b * H + y] = rs;
        }
    }
    __syncthreads();
    const int32_t rs = s_row_s;
    if (rs == kZeroRowScale) {
        for (size_t x = threadIdx.x; x < W; x += blockDim.x) r_sat[x] = {0ULL, 0LL};
        return;
    }
    DevI128 carry{0ULL, 0LL};
    for (size_t base = 0; base < W; base += blockDim.x) {
        const size_t x = base + threadIdx.x;
        DevI128 val = (x < W) ? double_to_i128_dev(r_in[x], rs) : DevI128{0ULL, 0LL};
        DevI128 inc = block_inclusive_scan_i128(val, warp_totals);
        if (x < W) r_sat[x] = i128_add(carry, inc);
        carry = i128_add(carry, warp_totals[num_warps - 1]);
        __syncthreads();
    }
}

__global__ void sat_2d_col_scan_dyn_unscale_i128_kernel(
    const DevI128* __restrict__ sat,      // [batch, H, W] (aligned)
    const int32_t* __restrict__ row_exps, // [batch, H]
    double* __restrict__ out,             // [batch, H, W]
    size_t batch, size_t H, size_t W) {
    const size_t x = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = blockIdx.y;
    if (b >= batch || x >= W) return;

    const DevI128* col_in = sat + b * H * W + x;
    const int32_t* p_exps = row_exps + b * H;
    double* col_out = out + b * H * W + x;

    DevI128 acc{0ULL, 0LL};
    int32_t acc_s = kZeroRowScale;
    for (size_t y = 0; y < H; ++y) {
        const int32_t rs = p_exps[y];
        if (rs != kZeroRowScale) {
            DevI128 v = col_in[y * W];
            if (acc_s == kZeroRowScale) {
                acc = v;
                acc_s = rs;
            } else if (rs < acc_s) {
                acc = i128_add(i128_sar(acc, acc_s - rs), v);
                acc_s = rs;
            } else if (rs > acc_s) {
                acc = i128_add(acc, i128_sar(v, rs - acc_s));
            } else {
                acc = i128_add(acc, v);
            }
        }
        col_out[y * W] = (acc_s == kZeroRowScale) ? 0.0 : i128_to_double_unscale_dev(acc, acc_s);
    }
}

__global__ void sat_2d_row_scan_aligned_f64_kernel(
    const double* __restrict__ in,
    double* __restrict__ sat, // [batch, H, W] (aligned stride W!)
    size_t batch, size_t H, size_t W) {
    const size_t y = blockIdx.x;
    const size_t b = blockIdx.y;
    if (b >= batch || y >= H) return;
    const double* r_in = in + (b * H + y) * W;
    double* r_sat = sat + (b * H + y) * W;
    __shared__ double warp_totals[32];
    double carry = 0.0;
    const int num_warps = blockDim.x >> 5;
    for (size_t base = 0; base < W; base += blockDim.x) {
        const size_t x = base + threadIdx.x;
        double v = (x < W) ? r_in[x] : 0.0;
        double inc = block_inclusive_scan_f64(v, warp_totals);
        if (x < W) r_sat[x] = carry + inc;
        carry += warp_totals[num_warps - 1];
        __syncthreads();
    }
}

__global__ void sat_2d_col_scan_aligned_f64_kernel(
    const double* __restrict__ sat, double* __restrict__ out, size_t batch, size_t H, size_t W) {
    const size_t x = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = blockIdx.y;
    if (b >= batch || x >= W) return;
    const double* col_in = sat + b * H * W + x;
    double* col_out = out + b * H * W + x;
    double acc = 0.0;
    for (size_t y = 0; y < H; ++y) {
        acc += col_in[y * W];
        col_out[y * W] = acc;
    }
}

// =============================================================================
// Unified 3-Pass Aligned Dynamic-Exponent 2D SAT Moving Average Kernels
//  - Zero find_plane_scale_exp pass (dynamic per-row scale aligned in-place)
//  - Zero misaligned +1 stride padding (100% coalesced aligned W stride)
//  - Single double->i128 and single i128->double conversion per cell
//  - True O(1)/cell runtime for ANY window size (3x3 up to 501x501)
// =============================================================================

__global__ void sat_2d_col_scan_inplace_dyn_i128_kernel(
    DevI128* __restrict__ sat,             // [batch, H, W] (aligned, row-scanned -> 2D SAT in-place)
    const int32_t* __restrict__ row_exps,  // [batch, H]
    int32_t* __restrict__ sat_row_exps,    // [batch, H] (running min scale per row)
    size_t batch, size_t H, size_t W) {
    const size_t x = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = blockIdx.y;
    if (b >= batch || x >= W) return;

    DevI128* col = sat + b * H * W + x;
    const int32_t* p_in_exps = row_exps + b * H;
    int32_t* p_out_exps = sat_row_exps + b * H;
    const bool write_exp = (x == 0);

    DevI128 acc{0ULL, 0LL};
    int32_t acc_s = kZeroRowScale;
    for (size_t y = 0; y < H; ++y) {
        const int32_t rs = p_in_exps[y];
        if (rs != kZeroRowScale) {
            DevI128 v = col[y * W];
            if (acc_s == kZeroRowScale) {
                acc = v;
                acc_s = rs;
            } else if (rs < acc_s) {
                acc = i128_add(i128_sar(acc, acc_s - rs), v);
                acc_s = rs;
            } else if (rs > acc_s) {
                acc = i128_add(acc, i128_sar(v, rs - acc_s));
            } else {
                acc = i128_add(acc, v);
            }
        }
        col[y * W] = acc;
        if (write_exp) p_out_exps[y] = acc_s;
    }
}

__global__ void sat_2d_col_scan_inplace_aligned_f64_kernel(
    double* __restrict__ sat, size_t batch, size_t H, size_t W) {
    const size_t x = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t b = blockIdx.y;
    if (b >= batch || x >= W) return;
    double* col = sat + b * H * W + x;
    double acc = 0.0;
    for (size_t y = 0; y < H; ++y) {
        acc += col[y * W];
        col[y * W] = acc;
    }
}

__global__ void ma_2d_from_aligned_sat_dyn_i128_kernel(
    const DevI128* __restrict__ sat,          // [batch, H, W] (aligned 2D SAT)
    const int32_t* __restrict__ sat_row_exps, // [batch, H] (monotonically non-increasing)
    double* __restrict__ out,                 // [batch, outH, outW]
    size_t batch, size_t H, size_t W, size_t outH, size_t outW,
    int ry, int rx, int has_guard, int gy, int gx,
    int boundary, int64_t full_count, double inv_full_count) {
    const int ox = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int oy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t b = blockIdx.z;
    if (b >= batch || oy >= static_cast<int>(outH) || ox >= static_cast<int>(outW)) return;

    const DevI128* ps = sat + b * H * W;
    const int32_t* s_exps = sat_row_exps + b * H;
    const int Hi = static_cast<int>(H), Wi = static_cast<int>(W);

    const int cy = oy + ((boundary == 2) ? ry : 0);
    const int cx = ox + ((boundary == 2) ? rx : 0);
    const int r0 = cy - ry, r1 = cy + ry;
    const int c0 = cx - rx, c1 = cx + rx;
    const int gr0 = has_guard ? (cy - gy) : 1, gr1 = has_guard ? (cy + gy) : 0;
    const int gc0 = has_guard ? (cx - gx) : 1, gc1 = has_guard ? (cx + gx) : 0;

    // Fast path for interior cells (and all Valid cells): zero clamping, zero count math!
    const bool interior = (boundary == 2) ||
                          (r0 >= 0 && r1 < Hi && c0 >= 0 && c1 < Wi);

    auto sat_rect_at = [&](int a0, int a1, int b0, int b1, int32_t target_s) -> DevI128 {
        if (a0 > a1 || b0 > b1) return {0ULL, 0LL};
        const int32_t s_bot = s_exps[a1];
        if (s_bot == kZeroRowScale) return {0ULL, 0LL};
        DevI128 bot = ps[static_cast<size_t>(a1) * W + b1];
        if (b0 > 0) bot = i128_sub(bot, ps[static_cast<size_t>(a1) * W + (b0 - 1)]);
        if (s_bot > target_s) bot = i128_sar(bot, s_bot - target_s);
        if (a0 > 0) {
            const int32_t s_top = s_exps[a0 - 1];
            if (s_top != kZeroRowScale) {
                DevI128 top = ps[static_cast<size_t>(a0 - 1) * W + b1];
                if (b0 > 0) top = i128_sub(top, ps[static_cast<size_t>(a0 - 1) * W + (b0 - 1)]);
                if (s_top > target_s) top = i128_sar(top, s_top - target_s);
                bot = i128_sub(bot, top);
            }
        }
        return bot;
    };

    const int ca1_outer = (r1 < Hi) ? r1 : (Hi - 1);
    const int32_t target_s = s_exps[ca1_outer];
    if (target_s == kZeroRowScale) {
        out[(b * outH + oy) * outW + ox] = 0.0;
        return;
    }

    if (interior) {
        DevI128 net = sat_rect_at(r0, r1, c0, c1, target_s);
        if (has_guard) {
            net = i128_sub(net, sat_rect_at(gr0, gr1, gc0, gc1, target_s));
        }
        out[(b * outH + oy) * outW + ox] = i128_to_double_unscale_dev(net, target_s) * inv_full_count;
        return;
    }

    auto box_i128 = [&](int a0, int a1, int b0, int b1) -> DevI128 {
        if (a0 > a1 || b0 > b1) return {0ULL, 0LL};
        const int ca0 = max(0, a0), ca1 = min(Hi - 1, a1);
        const int cb0 = max(0, b0), cb1 = min(Wi - 1, b1);
        DevI128 s = sat_rect_at(ca0, ca1, cb0, cb1, target_s);
        if (boundary == 1) {
            const int tp = max(0, -a0), bp = max(0, a1 - (Hi - 1));
            const int lp = max(0, -b0), rp = max(0, b1 - (Wi - 1));
            if (tp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(0, 0, cb0, cb1, target_s), static_cast<uint64_t>(tp)));
            if (bp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(Hi - 1, Hi - 1, cb0, cb1, target_s), static_cast<uint64_t>(bp)));
            if (lp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(ca0, ca1, 0, 0, target_s), static_cast<uint64_t>(lp)));
            if (rp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(ca0, ca1, Wi - 1, Wi - 1, target_s), static_cast<uint64_t>(rp)));
            if (tp > 0 && lp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(0, 0, 0, 0, target_s), static_cast<uint64_t>(tp) * lp));
            if (tp > 0 && rp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(0, 0, Wi - 1, Wi - 1, target_s), static_cast<uint64_t>(tp) * rp));
            if (bp > 0 && lp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(Hi - 1, Hi - 1, 0, 0, target_s), static_cast<uint64_t>(bp) * lp));
            if (bp > 0 && rp > 0) s = i128_add(s, i128_mul_u64(sat_rect_at(Hi - 1, Hi - 1, Wi - 1, Wi - 1, target_s), static_cast<uint64_t>(bp) * rp));
        }
        return s;
    };

    auto box_cnt = [&](int a0, int a1, int b0, int b1) -> int64_t {
        if (a0 > a1 || b0 > b1) return 0;
        if (boundary == 0) {
            const int ca0 = max(0, a0), ca1 = min(Hi - 1, a1);
            const int cb0 = max(0, b0), cb1 = min(Wi - 1, b1);
            return (ca0 <= ca1 && cb0 <= cb1) ? static_cast<int64_t>(ca1 - ca0 + 1) * (cb1 - cb0 + 1) : 0;
        }
        return static_cast<int64_t>(a1 - a0 + 1) * (b1 - b0 + 1);
    };

    const int64_t count = box_cnt(r0, r1, c0, c1) - box_cnt(gr0, gr1, gc0, gc1);
    if (count <= 0) {
        out[(b * outH + oy) * outW + ox] = 0.0;
        return;
    }
    DevI128 net = box_i128(r0, r1, c0, c1);
    if (has_guard) net = i128_sub(net, box_i128(gr0, gr1, gc0, gc1));
    const double num = i128_to_double_unscale_dev(net, target_s);
    out[(b * outH + oy) * outW + ox] = (count == full_count) ? (num * inv_full_count) : (num / static_cast<double>(count));
}

__global__ void ma_2d_from_aligned_sat_f64_kernel(
    const double* __restrict__ sat, // [batch, H, W] (aligned 2D SAT)
    double* __restrict__ out,       // [batch, outH, outW]
    size_t batch, size_t H, size_t W, size_t outH, size_t outW,
    int ry, int rx, int has_guard, int gy, int gx,
    int boundary, int64_t full_count, double inv_full_count) {
    const int ox = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int oy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t b = blockIdx.z;
    if (b >= batch || oy >= static_cast<int>(outH) || ox >= static_cast<int>(outW)) return;

    const double* ps = sat + b * H * W;
    const int Hi = static_cast<int>(H), Wi = static_cast<int>(W);

    const int cy = oy + ((boundary == 2) ? ry : 0);
    const int cx = ox + ((boundary == 2) ? rx : 0);
    const int r0 = cy - ry, r1 = cy + ry;
    const int c0 = cx - rx, c1 = cx + rx;
    const int gr0 = has_guard ? (cy - gy) : 1, gr1 = has_guard ? (cy + gy) : 0;
    const int gc0 = has_guard ? (cx - gx) : 1, gc1 = has_guard ? (cx + gx) : 0;

    auto sat_rect = [&](int a0, int a1, int b0, int b1) -> double {
        if (a0 > a1 || b0 > b1) return 0.0;
        double s = ps[static_cast<size_t>(a1) * W + b1];
        if (b0 > 0) s -= ps[static_cast<size_t>(a1) * W + (b0 - 1)];
        if (a0 > 0) {
            s -= ps[static_cast<size_t>(a0 - 1) * W + b1];
            if (b0 > 0) s += ps[static_cast<size_t>(a0 - 1) * W + (b0 - 1)];
        }
        return s;
    };

    const bool interior = (boundary == 2) ||
                          (r0 >= 0 && r1 < Hi && c0 >= 0 && c1 < Wi);
    if (interior) {
        double num = sat_rect(r0, r1, c0, c1);
        if (has_guard) num -= sat_rect(gr0, gr1, gc0, gc1);
        out[(b * outH + oy) * outW + ox] = num * inv_full_count;
        return;
    }

    auto box_f64 = [&](int a0, int a1, int b0, int b1) -> double {
        if (a0 > a1 || b0 > b1) return 0.0;
        const int ca0 = max(0, a0), ca1 = min(Hi - 1, a1);
        const int cb0 = max(0, b0), cb1 = min(Wi - 1, b1);
        double s = sat_rect(ca0, ca1, cb0, cb1);
        if (boundary == 1) {
            const int tp = max(0, -a0), bp = max(0, a1 - (Hi - 1));
            const int lp = max(0, -b0), rp = max(0, b1 - (Wi - 1));
            if (tp > 0) s += static_cast<double>(tp) * sat_rect(0, 0, cb0, cb1);
            if (bp > 0) s += static_cast<double>(bp) * sat_rect(Hi - 1, Hi - 1, cb0, cb1);
            if (lp > 0) s += static_cast<double>(lp) * sat_rect(ca0, ca1, 0, 0);
            if (rp > 0) s += static_cast<double>(rp) * sat_rect(ca0, ca1, Wi - 1, Wi - 1);
            if (tp > 0 && lp > 0) s += static_cast<double>(tp * lp) * sat_rect(0, 0, 0, 0);
            if (tp > 0 && rp > 0) s += static_cast<double>(tp * rp) * sat_rect(0, 0, Wi - 1, Wi - 1);
            if (bp > 0 && lp > 0) s += static_cast<double>(bp * lp) * sat_rect(Hi - 1, Hi - 1, 0, 0);
            if (bp > 0 && rp > 0) s += static_cast<double>(bp * rp) * sat_rect(Hi - 1, Hi - 1, Wi - 1, Wi - 1);
        }
        return s;
    };

    auto box_cnt = [&](int a0, int a1, int b0, int b1) -> int64_t {
        if (a0 > a1 || b0 > b1) return 0;
        if (boundary == 0) {
            const int ca0 = max(0, a0), ca1 = min(Hi - 1, a1);
            const int cb0 = max(0, b0), cb1 = min(Wi - 1, b1);
            return (ca0 <= ca1 && cb0 <= cb1) ? static_cast<int64_t>(ca1 - ca0 + 1) * (cb1 - cb0 + 1) : 0;
        }
        return static_cast<int64_t>(a1 - a0 + 1) * (b1 - b0 + 1);
    };

    const int64_t count = box_cnt(r0, r1, c0, c1) - box_cnt(gr0, gr1, gc0, gc1);
    if (count <= 0) {
        out[(b * outH + oy) * outW + ox] = 0.0;
        return;
    }
    double num = box_f64(r0, r1, c0, c1);
    if (has_guard) num -= box_f64(gr0, gr1, gc0, gc1);
    out[(b * outH + oy) * outW + ox] = (count == full_count) ? (num * inv_full_count) : (num / static_cast<double>(count));
}

inline size_t align_up_256(size_t x) noexcept { return (x + 255u) & ~size_t{255}; }

} // namespace

// =============================================================================
// Public CUDA Signal Operations Implementations
// =============================================================================

Status prefix_sum_1d(
    const double* d_in,
    double* d_out,
    size_t n,
    bool inclusive,
    ScanAccuracy accuracy,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (n == 0) return Status::Ok;
    if (!d_in || !d_out) return Status::InvalidArgument;

    SignalWorkspace local_ws;
    SignalWorkspace* ws = workspace ? workspace : &local_ws;

    if (accuracy == ScanAccuracy::StandardFp64) {
        size_t tmp_bytes = 0;
        if (inclusive) {
            cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, d_in, d_out, n, stream);
        } else {
            cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes, d_in, d_out, n, stream);
        }
        Status st = ws->ensure(std::max<size_t>(tmp_bytes, 256));
        if (st != Status::Ok) return st;
        cudaError_t ce = inclusive
            ? cub::DeviceScan::InclusiveSum(ws->scratch, tmp_bytes, d_in, d_out, n, stream)
            : cub::DeviceScan::ExclusiveSum(ws->scratch, tmp_bytes, d_in, d_out, n, stream);
        return (ce == cudaSuccess) ? Status::Ok : Status::BackendError;
    }

    // Exact128 single-pass decoupled-lookback scan via CUB + zero-copy pure-integer iterators!
    const int max_blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 512));
    const size_t bmax_bytes = align_up_256(static_cast<size_t>(max_blocks) * sizeof(uint64_t));
    const size_t exp_bytes = 256;

    ScaledI128InputIter in_it(d_in, nullptr);
    UnscaleI128OutputIter out_it(d_out, nullptr);
    size_t cub_bytes = 0;
    if (inclusive) {
        cub::DeviceScan::InclusiveScan(nullptr, cub_bytes, in_it, out_it, DevI128AddOp{}, n, stream);
    } else {
        cub::DeviceScan::ExclusiveScan(nullptr, cub_bytes, in_it, out_it, DevI128AddOp{}, DevI128{0ULL, 0LL}, n, stream);
    }

    Status st = ws->ensure(bmax_bytes + exp_bytes + cub_bytes);
    if (st != Status::Ok) return st;

    auto* base_p = static_cast<uint8_t*>(ws->scratch);
    auto* d_bmax = reinterpret_cast<uint64_t*>(base_p);
    auto* d_exp  = reinterpret_cast<int32_t*>(base_p + bmax_bytes);
    void* d_cub  = base_p + bmax_bytes + exp_bytes;

    find_max_abs_1d_kernel<<<max_blocks, 256, 0, stream>>>(d_in, n, d_bmax);
    finalize_scale_exp_kernel<<<1, 256, 0, stream>>>(d_bmax, max_blocks, n, d_exp);

    ScaledI128InputIter in_real(d_in, d_exp);
    UnscaleI128OutputIter out_real(d_out, d_exp);
    cudaError_t ce = inclusive
        ? cub::DeviceScan::InclusiveScan(d_cub, cub_bytes, in_real, out_real, DevI128AddOp{}, n, stream)
        : cub::DeviceScan::ExclusiveScan(d_cub, cub_bytes, in_real, out_real, DevI128AddOp{}, DevI128{0ULL, 0LL}, n, stream);
    return (ce == cudaSuccess) ? Status::Ok : Status::BackendError;
}

Status batched_prefix_sum(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t len,
    bool inclusive,
    ScanAccuracy accuracy,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (batch == 0 || len == 0) return Status::Ok;
    if (!d_in || !d_out) return Status::InvalidArgument;
    if (batch == 1) {
        return prefix_sum_1d(d_in, d_out, len, inclusive, accuracy, workspace, stream);
    }

    const int inc_i = inclusive ? 1 : 0;
    const unsigned int grid = static_cast<unsigned int>(batch);
    if (accuracy == ScanAccuracy::StandardFp64) {
        const int threads = (len <= 128) ? 128 : 256;
        batched_prefix_sum_f64_kernel<<<grid, threads, 0, stream>>>(d_in, d_out, batch, len, inc_i);
    } else if (len <= 256) {
        const int threads = (len <= 128) ? 128 : 256;
        batched_prefix_sum_i128_reg_kernel<1><<<grid, threads, 0, stream>>>(d_in, d_out, batch, len, inc_i);
    } else if (len <= 512) {
        batched_prefix_sum_i128_reg_kernel<2><<<grid, 256, 0, stream>>>(d_in, d_out, batch, len, inc_i);
    } else if (len <= 1024) {
        batched_prefix_sum_i128_reg_kernel<4><<<grid, 256, 0, stream>>>(d_in, d_out, batch, len, inc_i);
    } else if (len <= 2048) {
        batched_prefix_sum_i128_reg_kernel<8><<<grid, 256, 0, stream>>>(d_in, d_out, batch, len, inc_i);
    } else {
        batched_prefix_sum_i128_kernel<<<grid, 256, 0, stream>>>(d_in, d_out, batch, len, inc_i);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

Status moving_average_1d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t len,
    size_t radius,
    size_t guard_radius,
    bool causal,
    BoundaryMode boundary,
    ScanAccuracy accuracy,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (batch == 0 || len == 0) return Status::Ok;
    if (!d_in || !d_out) return Status::InvalidArgument;
    if (guard_radius > 0 && guard_radius >= radius) return Status::InvalidArgument;

    size_t out_len = len;
    if (boundary == BoundaryMode::Valid) {
        size_t need = causal ? (radius + 1) : (2 * radius + 1);
        if (len < need) return Status::InvalidArgument;
        out_len = len - need + 1;
    }

    const int64_t full_count =
        (causal ? (static_cast<int64_t>(radius) + 1) : (2 * static_cast<int64_t>(radius) + 1)) -
        ((guard_radius > 0) ? (causal ? static_cast<int64_t>(guard_radius)
                                      : (2 * static_cast<int64_t>(guard_radius) + 1))
                            : 0);
    const double inv_full_count = (full_count > 0) ? (1.0 / static_cast<double>(full_count)) : 0.0;
    const int causal_i = causal ? 1 : 0;
    const int bnd_i = static_cast<int>(boundary);

    // Fast path: Single-pass fused shared-memory scan + diff (ZERO global DRAM scratch!)
    if (accuracy == ScanAccuracy::Exact128 && len <= 2048) {
        const size_t smem_bytes = (len + 1) * sizeof(DevI128);
        const unsigned int grid = static_cast<unsigned int>(batch);
        if (len <= 256) {
            const int threads = (len <= 128) ? 128 : 256;
            moving_average_1d_fused_i128_kernel<1><<<grid, threads, smem_bytes, stream>>>(
                d_in, d_out, batch, len, out_len, radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
        } else if (len <= 512) {
            moving_average_1d_fused_i128_kernel<2><<<grid, 256, smem_bytes, stream>>>(
                d_in, d_out, batch, len, out_len, radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
        } else if (len <= 1024) {
            moving_average_1d_fused_i128_kernel<4><<<grid, 256, smem_bytes, stream>>>(
                d_in, d_out, batch, len, out_len, radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
        } else {
            moving_average_1d_fused_i128_kernel<8><<<grid, 256, smem_bytes, stream>>>(
                d_in, d_out, batch, len, out_len, radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
        }
        return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
    }

    if (accuracy == ScanAccuracy::StandardFp64 && len <= 4096) {
        const size_t smem_bytes = (len + 1) * sizeof(double);
        const int threads = (len <= 128) ? 128 : 256;
        moving_average_1d_fused_f64_kernel<<<static_cast<unsigned int>(batch), threads, smem_bytes, stream>>>(
            d_in, d_out, batch, len, out_len, radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
        return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
    }

    // General path for arbitrarily long rows
    SignalWorkspace local_ws;
    SignalWorkspace* ws = workspace ? workspace : &local_ws;

    const int threads = 256;
    const dim3 diff_block(256, 1);
    const dim3 diff_grid(static_cast<unsigned int>((out_len + 255) / 256),
                         static_cast<unsigned int>(batch));

    if (accuracy == ScanAccuracy::StandardFp64) {
        const size_t scan_bytes = align_up_256(batch * (len + 1) * sizeof(double));
        Status st = ws->ensure(scan_bytes);
        if (st != Status::Ok) return st;
        auto* d_scan = static_cast<double*>(ws->scratch);
        batched_scan_to_f64_buf_kernel<<<static_cast<unsigned int>(batch), threads, 0, stream>>>(
            d_in, d_scan, batch, len);
        ma_from_f64_scan_kernel<<<diff_grid, diff_block, 0, stream>>>(
            d_in, d_scan, d_out, batch, len, out_len,
            radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
    } else {
        const size_t scan_bytes = align_up_256(batch * (len + 1) * sizeof(DevI128));
        const size_t exp_bytes  = align_up_256(batch * sizeof(int32_t));
        Status st = ws->ensure(scan_bytes + exp_bytes);
        if (st != Status::Ok) return st;
        auto* base_p = static_cast<uint8_t*>(ws->scratch);
        auto* d_scan = reinterpret_cast<DevI128*>(base_p);
        auto* d_exps = reinterpret_cast<int32_t*>(base_p + scan_bytes);

        batched_scan_to_i128_buf_kernel<<<static_cast<unsigned int>(batch), threads, 0, stream>>>(
            d_in, d_scan, d_exps, batch, len);
        ma_from_i128_scan_kernel<<<diff_grid, diff_block, 0, stream>>>(
            d_in, d_scan, d_exps, d_out, batch, len, out_len,
            radius, guard_radius, causal_i, bnd_i, full_count, inv_full_count);
    }

    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

Status batched_prefix_sum_2d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t H,
    size_t W,
    ScanAccuracy accuracy,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (batch == 0 || H == 0 || W == 0) return Status::Ok;
    if (!d_in || !d_out) return Status::InvalidArgument;

    SignalWorkspace local_ws;
    SignalWorkspace* ws = workspace ? workspace : &local_ws;

    const int row_threads = (W <= 64) ? 64 : ((W <= 128) ? 128 : 256);
    const dim3 row_grid(static_cast<unsigned int>(H), static_cast<unsigned int>(batch));
    const int col_thr = (batch * ((W + 63) / 64) < 112 && W >= 32) ? 32 : 64;
    const dim3 col_grid(static_cast<unsigned int>((W + static_cast<size_t>(col_thr) - 1) / static_cast<size_t>(col_thr)),
                        static_cast<unsigned int>(batch));

    if (accuracy == ScanAccuracy::StandardFp64) {
        const size_t sat_bytes = align_up_256(batch * H * W * sizeof(double));
        Status st = ws->ensure(sat_bytes);
        if (st != Status::Ok) return st;
        auto* d_sat = static_cast<double*>(ws->scratch);
        sat_2d_row_scan_aligned_f64_kernel<<<row_grid, row_threads, 0, stream>>>(d_in, d_sat, batch, H, W);
        sat_2d_col_scan_aligned_f64_kernel<<<col_grid, col_thr, 0, stream>>>(d_sat, d_out, batch, H, W);
    } else {
        // 2-Pass Aligned Dynamic-Exponent Exact128 2D Scan (eliminates global max pass + misaligned stride!)
        const size_t sat_bytes = align_up_256(batch * H * W * sizeof(DevI128));
        const size_t exp_bytes = align_up_256(batch * H * sizeof(int32_t));
        Status st = ws->ensure(sat_bytes + exp_bytes);
        if (st != Status::Ok) return st;
        auto* base_p = static_cast<uint8_t*>(ws->scratch);
        auto* d_sat = reinterpret_cast<DevI128*>(base_p);
        auto* d_row_exps = reinterpret_cast<int32_t*>(base_p + sat_bytes);

        sat_2d_row_scan_dyn_i128_kernel<<<row_grid, row_threads, 0, stream>>>(
            d_in, d_sat, d_row_exps, batch, H, W, H * W);
        sat_2d_col_scan_dyn_unscale_i128_kernel<<<col_grid, col_thr, 0, stream>>>(
            d_sat, d_row_exps, d_out, batch, H, W);
    }
    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

Status moving_average_2d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t H,
    size_t W,
    size_t radius_y,
    size_t radius_x,
    int guard_y,
    int guard_x,
    BoundaryMode boundary,
    ScanAccuracy accuracy,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (batch == 0 || H == 0 || W == 0) return Status::Ok;
    if (!d_in || !d_out) return Status::InvalidArgument;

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

    const int64_t full_outer = static_cast<int64_t>(2 * radius_y + 1) * static_cast<int64_t>(2 * radius_x + 1);
    const int64_t full_guard = has_guard ? ((2 * gy + 1) * (2 * gx + 1)) : 0;
    const int64_t full_count = full_outer - full_guard;
    const double inv_full_count = (full_count > 0) ? (1.0 / static_cast<double>(full_count)) : 0.0;

    SignalWorkspace local_ws;
    SignalWorkspace* ws = workspace ? workspace : &local_ws;

    const int row_threads = (W <= 64) ? 64 : ((W <= 128) ? 128 : 256);
    const dim3 row_grid(static_cast<unsigned int>(H), static_cast<unsigned int>(batch));
    const int col_thr = (batch * ((W + 63) / 64) < 112 && W >= 32) ? 32 : 64;
    const dim3 col_grid(static_cast<unsigned int>((W + static_cast<size_t>(col_thr) - 1) / static_cast<size_t>(col_thr)),
                        static_cast<unsigned int>(batch));
    const dim3 diff_block(32, 8);
    const dim3 diff_grid(static_cast<unsigned int>((outW + 31) / 32),
                         static_cast<unsigned int>((outH + 7) / 8),
                         static_cast<unsigned int>(batch));

    if (accuracy == ScanAccuracy::StandardFp64) {
        const size_t sat_bytes = align_up_256(batch * H * W * sizeof(double));
        Status st = ws->ensure(sat_bytes);
        if (st != Status::Ok) return st;
        auto* d_sat = static_cast<double*>(ws->scratch);
        sat_2d_row_scan_aligned_f64_kernel<<<row_grid, row_threads, 0, stream>>>(d_in, d_sat, batch, H, W);
        sat_2d_col_scan_inplace_aligned_f64_kernel<<<col_grid, col_thr, 0, stream>>>(d_sat, batch, H, W);
        ma_2d_from_aligned_sat_f64_kernel<<<diff_grid, diff_block, 0, stream>>>(
            d_sat, d_out, batch, H, W, outH, outW,
            static_cast<int>(radius_y), static_cast<int>(radius_x),
            has_guard ? 1 : 0, static_cast<int>(gy), static_cast<int>(gx),
            static_cast<int>(boundary), full_count, inv_full_count);
    } else {
        const size_t sat_bytes = align_up_256(batch * H * W * sizeof(DevI128));
        const size_t exp_bytes = align_up_256(batch * H * sizeof(int32_t));
        Status st = ws->ensure(sat_bytes + 2 * exp_bytes);
        if (st != Status::Ok) return st;
        auto* base_p = static_cast<uint8_t*>(ws->scratch);
        auto* d_sat = reinterpret_cast<DevI128*>(base_p);
        auto* d_row_exps = reinterpret_cast<int32_t*>(base_p + sat_bytes);
        auto* d_sat_exps = reinterpret_cast<int32_t*>(base_p + sat_bytes + exp_bytes);
        const size_t scale_cap = std::max<size_t>(H * W, static_cast<size_t>(full_outer));

        sat_2d_row_scan_dyn_i128_kernel<<<row_grid, row_threads, 0, stream>>>(
            d_in, d_sat, d_row_exps, batch, H, W, scale_cap);
        sat_2d_col_scan_inplace_dyn_i128_kernel<<<col_grid, col_thr, 0, stream>>>(
            d_sat, d_row_exps, d_sat_exps, batch, H, W);
        ma_2d_from_aligned_sat_dyn_i128_kernel<<<diff_grid, diff_block, 0, stream>>>(
            d_sat, d_sat_exps, d_out, batch, H, W, outH, outW,
            static_cast<int>(radius_y), static_cast<int>(radius_x),
            has_guard ? 1 : 0, static_cast<int>(gy), static_cast<int>(gx),
            static_cast<int>(boundary), full_count, inv_full_count);
    }

    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

Status stencil_1d(
    const double* d_in,
    double* d_out,
    size_t batch,
    size_t len,
    const double* h_weights,
    size_t kernel_size,
    BoundaryMode boundary,
    StencilMode mode,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (batch == 0 || len == 0) return Status::Ok;
    if (!d_in || !d_out || !h_weights || kernel_size == 0 || (kernel_size % 2) == 0) {
        return Status::InvalidArgument;
    }
    const int R = static_cast<int>(kernel_size / 2);
    size_t out_len = len;
    if (boundary == BoundaryMode::Valid) {
        if (len < kernel_size) return Status::InvalidArgument;
        out_len = len - kernel_size + 1;
    }

    if (mode == StencilMode::Int32Emulated && kernel_size > 511u) {
        mode = StencilMode::DoubleFloat;
    }

    SignalWorkspace local_ws;
    SignalWorkspace* ws = workspace ? workspace : &local_ws;

    if (mode == StencilMode::NativeFp64) {
        const int tile_w = 256;
        const dim3 block(tile_w, 1);
        const dim3 grid(static_cast<unsigned int>((out_len + tile_w - 1) / tile_w),
                        static_cast<unsigned int>(batch));
        const size_t smem_bytes = static_cast<size_t>(tile_w + 2 * R) * sizeof(double);
        Status st = ws->ensure(kernel_size * sizeof(double));
        if (st != Status::Ok) return st;
        cudaMemcpy(ws->scratch, h_weights, kernel_size * sizeof(double), cudaMemcpyHostToDevice);
        stencil_1d_fp64_kernel<<<grid, block, smem_bytes, stream>>>(
            d_in, d_out, batch, len, out_len,
            static_cast<const double*>(ws->scratch), R, static_cast<int>(boundary));
    } else if (mode == StencilMode::DoubleFloat) {
        constexpr int tile_w = 512;
        const dim3 block(128, 1);
        const dim3 grid(static_cast<unsigned int>((out_len + tile_w - 1) / tile_w),
                        static_cast<unsigned int>(batch));
        const size_t smem_bytes = static_cast<size_t>(tile_w + 2 * R) * sizeof(df64);
        std::vector<df64> h_w(kernel_size);
        for (size_t i = 0; i < kernel_size; ++i) h_w[i] = df64::from_double(h_weights[i]);
        Status st = ws->ensure(kernel_size * sizeof(df64));
        if (st != Status::Ok) return st;
        cudaMemcpy(ws->scratch, h_w.data(), kernel_size * sizeof(df64), cudaMemcpyHostToDevice);
        stencil_1d_df64_kernel<<<grid, block, smem_bytes, stream>>>(
            d_in, d_out, batch, len, out_len,
            static_cast<const df64*>(ws->scratch), R, static_cast<int>(boundary));
    } else {
        constexpr int tile_w = 512;
        const dim3 block(128, 1);
        const dim3 grid(static_cast<unsigned int>((out_len + tile_w - 1) / tile_w),
                        static_cast<unsigned int>(batch));
        const size_t smem_bytes = static_cast<size_t>(tile_w + 2 * R) * sizeof(double);

        double wmax = 0.0;
        for (size_t i = 0; i < kernel_size; ++i) wmax = std::max(wmax, std::fabs(h_weights[i]));
        int w_exp_f = 0;
        if (wmax > 0.0) (void)std::frexp(wmax, &w_exp_f);
        const int32_t w_scale = (wmax > 0.0) ? (53 - w_exp_f) : 0;

        std::vector<SplitWeight27> h_sw(kernel_size);
        for (size_t i = 0; i < kernel_size; ++i) {
            int2 p = double_to_limb27_dev(h_weights[i], w_scale);
            h_sw[i] = {p.x, p.y, p.x + p.y, 0};
        }
        Status st = ws->ensure(kernel_size * sizeof(SplitWeight27));
        if (st != Status::Ok) return st;
        cudaMemcpy(ws->scratch, h_sw.data(), kernel_size * sizeof(SplitWeight27), cudaMemcpyHostToDevice);

        stencil_1d_int32_emu_kernel<<<grid, block, smem_bytes, stream>>>(
            d_in, d_out, batch, len, out_len,
            static_cast<const int4*>(ws->scratch), R, w_scale, static_cast<int>(boundary));
    }

    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

Status stencil_2d(
    const double* d_in,
    double* d_out,
    size_t H,
    size_t W,
    const double* h_weights,
    size_t kH,
    size_t kW,
    BoundaryMode boundary,
    StencilMode mode,
    SignalWorkspace* workspace,
    cudaStream_t stream) {
    if (H == 0 || W == 0) return Status::Ok;
    if (!d_in || !d_out || !h_weights || kH == 0 || kW == 0 || (kH % 2) == 0 || (kW % 2) == 0) {
        return Status::InvalidArgument;
    }
    const int Rh = static_cast<int>(kH / 2);
    const int Rw = static_cast<int>(kW / 2);
    size_t outH = H, outW = W;
    if (boundary == BoundaryMode::Valid) {
        if (H < kH || W < kW) return Status::InvalidArgument;
        outH = H - kH + 1;
        outW = W - kW + 1;
    }

    const size_t taps = kH * kW;
    if (mode == StencilMode::Int32Emulated && taps > 511u) {
        mode = StencilMode::DoubleFloat;
    }

    SignalWorkspace local_ws;
    SignalWorkspace* ws = workspace ? workspace : &local_ws;

    const size_t smem32_bytes = static_cast<size_t>(32 + 2 * Rh) * static_cast<size_t>(32 + 2 * Rw) * 8u;
    const size_t smem16_bytes = static_cast<size_t>(16 + 2 * Rh) * static_cast<size_t>(16 + 2 * Rw) * 8u;
    const bool use_32x32 = (smem32_bytes <= 46000u);

    if (mode == StencilMode::NativeFp64 || (!use_32x32 && mode == StencilMode::DoubleFloat)) {
        const dim3 block(16, 16);
        const dim3 grid(static_cast<unsigned int>((outW + 15) / 16),
                        static_cast<unsigned int>((outH + 15) / 16));
        Status st = ws->ensure(taps * sizeof(double));
        if (st != Status::Ok) return st;
        cudaMemcpy(ws->scratch, h_weights, taps * sizeof(double), cudaMemcpyHostToDevice);
        stencil_2d_fp64_kernel<<<grid, block, smem16_bytes, stream>>>(
            d_in, d_out, H, W, outH, outW,
            static_cast<const double*>(ws->scratch), Rh, Rw, static_cast<int>(boundary));
    } else if (mode == StencilMode::DoubleFloat) {
        const dim3 block(32, 8);
        const dim3 grid(static_cast<unsigned int>((outW + 31) / 32),
                        static_cast<unsigned int>((outH + 31) / 32));
        // Store transposed weights (kc * kH + kr) for contiguous inner-loop loads
        std::vector<df64> h_wT(taps);
        for (size_t kr = 0; kr < kH; ++kr) {
            for (size_t kc = 0; kc < kW; ++kc) {
                h_wT[kc * kH + kr] = df64::from_double(h_weights[kr * kW + kc]);
            }
        }
        Status st = ws->ensure(taps * sizeof(df64));
        if (st != Status::Ok) return st;
        cudaMemcpy(ws->scratch, h_wT.data(), taps * sizeof(df64), cudaMemcpyHostToDevice);
        stencil_2d_df64_32x32_kernel<<<grid, block, smem32_bytes, stream>>>(
            d_in, d_out, H, W, outH, outW,
            static_cast<const df64*>(ws->scratch), Rh, Rw, static_cast<int>(boundary));
    } else {
        double wmax = 0.0;
        for (size_t i = 0; i < taps; ++i) wmax = std::max(wmax, std::fabs(h_weights[i]));
        int w_exp_f = 0;
        if (wmax > 0.0) (void)std::frexp(wmax, &w_exp_f);
        const int32_t w_scale = (wmax > 0.0) ? (53 - w_exp_f) : 0;

        Status st = ws->ensure(taps * sizeof(SplitWeight27));
        if (st != Status::Ok) return st;

        if (use_32x32) {
            std::vector<SplitWeight27> h_swT(taps);
            for (size_t kr = 0; kr < kH; ++kr) {
                for (size_t kc = 0; kc < kW; ++kc) {
                    int2 p = double_to_limb27_dev(h_weights[kr * kW + kc], w_scale);
                    h_swT[kc * kH + kr] = {p.x, p.y, p.x + p.y, 0};
                }
            }
            cudaMemcpy(ws->scratch, h_swT.data(), taps * sizeof(SplitWeight27), cudaMemcpyHostToDevice);
            const dim3 block(32, 8);
            const dim3 grid(static_cast<unsigned int>((outW + 31) / 32),
                            static_cast<unsigned int>((outH + 31) / 32));
            stencil_2d_int32_emu_32x32_kernel<<<grid, block, smem32_bytes, stream>>>(
                d_in, d_out, H, W, outH, outW,
                static_cast<const int4*>(ws->scratch), Rh, Rw, w_scale, static_cast<int>(boundary));
        } else {
            std::vector<SplitWeight27> h_sw(taps);
            for (size_t i = 0; i < taps; ++i) {
                int2 p = double_to_limb27_dev(h_weights[i], w_scale);
                h_sw[i] = {p.x, p.y, p.x + p.y, 0};
            }
            cudaMemcpy(ws->scratch, h_sw.data(), taps * sizeof(SplitWeight27), cudaMemcpyHostToDevice);
            const dim3 block(16, 16);
            const dim3 grid(static_cast<unsigned int>((outW + 15) / 16),
                            static_cast<unsigned int>((outH + 15) / 16));
            stencil_2d_int32_emu_16x16_kernel<<<grid, block, smem16_bytes, stream>>>(
                d_in, d_out, H, W, outH, outW,
                static_cast<const int4*>(ws->scratch), Rh, Rw, w_scale, static_cast<int>(boundary));
        }
    }

    return (cudaGetLastError() == cudaSuccess) ? Status::Ok : Status::BackendError;
}

} // namespace cuda
} // namespace ozaki
