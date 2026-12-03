#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define OZAKI_HD __host__ __device__ __forceinline__
#else
#define OZAKI_HD inline
#endif

namespace ozaki {

// =============================================================================
// Double-Float (Double-Word / FP32 Error-Free Transformation) Arithmetic
//
// Reference:
//   M. Joldes, J.-M. Muller, V. Popescu,
//   "Tight and Rigorous Error Bounds for Basic Building Blocks of Double-Word
//    Arithmetic", ACM TOMS, Vol. 44, No. 2, Article 15, 2017.
//
// Represents a high-precision scalar x ~= hi + lo with |lo| <= 0.5 * ulp(hi),
// providing ~48 bits of significand precision (unit roundoff u^2 ~= 3.55e-15)
// using pure IEEE-754 single-precision (FP32) FMA instructions.
//
// On GPUs with 1:64 FP64:FP32 throughput (e.g., Ampere / Ada / Blackwell consumer & edge GPUs),
// FP32 EFT arithmetic runs 4x-8x faster than the hardware FP64 pipeline while
// achieving ~1e-14 relative accuracy.
// =============================================================================

namespace eft {

// Compiler-safe IEEE-754 non-reassociating FP32 arithmetic helpers.
// On CUDA devices, __fadd_rn / __fsub_rn / __fmul_rn / __fmaf_rn prevent
// the compiler from fusing or contracting Error-Free Transformations!
OZAKI_HD float fadd_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

OZAKI_HD float fsub_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

OZAKI_HD float fmul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

OZAKI_HD float fma_rn(float a, float b, float c) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

OZAKI_HD float fdiv_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

OZAKI_HD float fsqrt_rn(float a) {
#ifdef __CUDA_ARCH__
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

struct float_pair {
    float hi;
    float lo;
};

// Algorithm 1 (FastTwoSum / QuickTwoSum): requires |a| >= |b| (or e_a >= e_b).
// Exact: hi + lo == a + b with 3 FP32 ops.
OZAKI_HD float_pair quick_two_sum(float a, float b) {
    const float s = fadd_rn(a, b);
    const float z = fsub_rn(s, a);
    const float e = fsub_rn(b, z);
    return {s, e};
}

// Algorithm 2 (Knuth TwoSum): valid for any finite a, b.
// Exact: hi + lo == a + b with 6 FP32 ops, zero branches.
OZAKI_HD float_pair two_sum(float a, float b) {
    const float s = fadd_rn(a, b);
    const float bb = fsub_rn(s, a);
    const float aa = fsub_rn(s, bb);
    const float da = fsub_rn(a, aa);
    const float db = fsub_rn(b, bb);
    const float e = fadd_rn(da, db);
    return {s, e};
}

// Algorithm 3 (TwoProdFMA): exact product hi + lo == a * b in 2 FP32 ops!
OZAKI_HD float_pair two_prod_fma(float a, float b) {
    const float p = fmul_rn(a, b);
    const float e = fma_rn(a, b, -p);
    return {p, e};
}

} // namespace eft

struct alignas(8) df64 {
    float hi;
    float lo;

    OZAKI_HD df64() : hi(0.0f), lo(0.0f) {}
    OZAKI_HD df64(float h, float l) : hi(h), lo(l) {}
    OZAKI_HD explicit df64(float h) : hi(h), lo(0.0f) {}

    // Convert IEEE-754 double -> df64 (hi + lo).
    // Uses pure integer bit-splitting on CUDA device when in normal FP32 exponent
    // range to avoid touching the 1:64 FP64 pipe!
    OZAKI_HD static df64 from_double(double x) {
#ifdef __CUDA_ARCH__
        const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
        const uint32_t sign = static_cast<uint32_t>(bits >> 63);
        const int32_t exp_d = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
        // Fast pure-integer path for normal doubles whose hi and lo both fit in normal FP32
        // (exp_d - 1023 in [-74, 126] -> exp_d in [949, 1149] guarantees lo_exp >= 1 even for msb=0)
        if (exp_d >= 949 && exp_d <= 1149) {
            const uint64_t mant53 = (1ULL << 52) | (bits & ((1ULL << 52) - 1ULL));
            // Round mant53 to top 24 bits (shift right by 29) with round-to-nearest-even
            uint32_t hi_m = static_cast<uint32_t>(mant53 >> 29);
            const uint32_t rem = static_cast<uint32_t>(mant53 & ((1ULL << 29) - 1ULL));
            const uint32_t half = 1u << 28;
            bool round_up = (rem > half) || (rem == half && (hi_m & 1u));
            int32_t hi_exp = exp_d - 1023 + 127;
            int32_t lo_srem = static_cast<int32_t>(rem);
            if (round_up) {
                ++hi_m;
                lo_srem -= static_cast<int32_t>(1u << 29); // negative remainder in [-2^28, 0)
                if (hi_m == (1u << 24)) {
                    hi_m >>= 1;
                    ++hi_exp;
                }
            }
            const uint32_t hi_bits = (sign << 31) | (static_cast<uint32_t>(hi_exp) << 23) | (hi_m & 0x7FFFFFu);
            const float h = __int_as_float(static_cast<int>(hi_bits));

            if (lo_srem == 0) {
                return df64(h, 0.0f);
            }
            uint32_t lo_sign = sign ^ (lo_srem < 0 ? 1u : 0u);
            uint32_t lo_mag = static_cast<uint32_t>(lo_srem < 0 ? -lo_srem : lo_srem); // in [1, 2^28]
            // Normalize lo_mag: bit position of MSB is (31 - __clz(lo_mag)) in [0, 28].
            // Value of lo_mag * 2^(exp_d - 1075) = (lo_mag / 2^msb) * 2^(exp_d - 1075 + msb)
            const int msb = 31 - __clz(static_cast<int>(lo_mag));
            const int32_t lo_exp = (exp_d - 1075 + msb) + 127;
            uint32_t lo_m24 = 0;
            if (msb <= 23) {
                lo_m24 = lo_mag << (23 - msb);
            } else {
                const int rs = msb - 23; // in [1, 5]
                lo_m24 = lo_mag >> rs;
                const uint32_t lrem = lo_mag & ((1u << rs) - 1u);
                const uint32_t lhalf = 1u << (rs - 1);
                if (lrem > lhalf || (lrem == lhalf && (lo_m24 & 1u))) {
                    ++lo_m24;
                    if (lo_m24 == (1u << 24)) {
                        lo_m24 >>= 1;
                        const uint32_t lo_bits = (lo_sign << 31)
                            | (static_cast<uint32_t>(lo_exp + 1) << 23)
                            | (lo_m24 & 0x7FFFFFu);
                        return df64(h, __int_as_float(static_cast<int>(lo_bits)));
                    }
                }
            }
            const uint32_t lo_bits = (lo_sign << 31) | (static_cast<uint32_t>(lo_exp) << 23) | (lo_m24 & 0x7FFFFFu);
            return df64(h, __int_as_float(static_cast<int>(lo_bits)));
        }
        if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
            return df64(0.0f, 0.0f);
        }
#endif
        const float h = static_cast<float>(x);
        const float l = static_cast<float>(x - static_cast<double>(h));
        return df64(h, l);
    }

    // Convert df64 -> IEEE-754 double.
    OZAKI_HD double to_double() const {
        return static_cast<double>(hi) + static_cast<double>(lo);
    }
};

// Negation
OZAKI_HD df64 df_neg(df64 a) { return df64(-a.hi, -a.lo); }

// Algorithm 4 (DWPlusFP): df64 + float (10 FP32 ops, rel err <= 2*u^2)
OZAKI_HD df64 df_add(df64 x, float y) {
    const eft::float_pair s = eft::two_sum(x.hi, y);
    const float v = eft::fadd_rn(x.lo, s.lo);
    const eft::float_pair z = eft::quick_two_sum(s.hi, v);
    return df64(z.hi, z.lo);
}

// Algorithm 6 (SloppyDWPlusDW): df64 + df64 (11 FP32 ops, rel err <= 3*u^2 ~= 1.06e-14!)
// Accurate when operands have same sign or moderate cancellation; use df_add_accurate for heavy cancellation.
OZAKI_HD df64 df_add_sloppy(df64 x, df64 y) {
    const eft::float_pair s = eft::two_sum(x.hi, y.hi);
    const float v = eft::fadd_rn(x.lo, y.lo);
    const float w = eft::fadd_rn(s.lo, v);
    const eft::float_pair z = eft::quick_two_sum(s.hi, w);
    return df64(z.hi, z.lo);
}

// Algorithm 7 (AccurateDWPlusDW): df64 + df64 (20 FP32 ops, rel err <= 3*u^2 even under cancellation!)
OZAKI_HD df64 df_add(df64 x, df64 y) {
    const eft::float_pair s = eft::two_sum(x.hi, y.hi);
    const eft::float_pair t = eft::two_sum(x.lo, y.lo);
    const float c = eft::fadd_rn(s.lo, t.hi);
    const eft::float_pair v = eft::quick_two_sum(s.hi, c);
    const float w = eft::fadd_rn(t.lo, v.lo);
    const eft::float_pair z = eft::quick_two_sum(v.hi, w);
    return df64(z.hi, z.lo);
}

OZAKI_HD df64 df_sub(df64 x, df64 y) {
    return df_add(x, df64(-y.hi, -y.lo));
}

OZAKI_HD df64 df_sub_sloppy(df64 x, df64 y) {
    return df_add_sloppy(x, df64(-y.hi, -y.lo));
}

// Algorithm 9 (DWTimesFP3): df64 * float using hardware FMA (6 FP32 ops, rel err <= 2*u^2)
OZAKI_HD df64 df_mul(df64 x, float y) {
    const eft::float_pair c = eft::two_prod_fma(x.hi, y);
    const float cl3 = eft::fma_rn(x.lo, y, c.lo);
    const eft::float_pair z = eft::quick_two_sum(c.hi, cl3);
    return df64(z.hi, z.lo);
}

// Algorithm 12 (DWTimesDW3): df64 * df64 using hardware FMA (7 FP32 ops, rel err <= 5*u^2 ~= 1.77e-14!)
OZAKI_HD df64 df_mul(df64 x, df64 y) {
    const eft::float_pair c = eft::two_prod_fma(x.hi, y.hi);
    float tl = eft::fmul_rn(x.hi, y.lo);
    tl = eft::fma_rn(x.lo, y.hi, tl);
    const float cl = eft::fadd_rn(c.lo, tl);
    const eft::float_pair z = eft::quick_two_sum(c.hi, cl);
    return df64(z.hi, z.lo);
}

// Fast Fused Double-Float Multiply-Accumulate: acc += a * b
// Combines Algorithm 12 (without intermediate QuickTwoSum) + SloppyDWPlusDW:
// ONLY 15 FP32 ops total (4 mul + 6 TwoSum + 2 low-add + 3 QuickTwoSum)!
// On Ampere (128 FP32/clk/SM vs 2 FP64/clk/SM), peak throughput is >4x-8x native FP64!
OZAKI_HD df64 df_fma_fast(df64 a, df64 b, df64 acc) {
    // Product p_hi + p_lo = a * b (4 FP32 ops)
    const float p_hi = eft::fmul_rn(a.hi, b.hi);
    float p_lo = eft::fma_rn(a.hi, b.hi, -p_hi);
    p_lo = eft::fma_rn(a.hi, b.lo, p_lo);
    p_lo = eft::fma_rn(a.lo, b.hi, p_lo);

    // TwoSum(acc.hi, p_hi) (6 FP32 ops)
    const eft::float_pair s = eft::two_sum(acc.hi, p_hi);
    // Combine low terms and renormalize (5 FP32 ops)
    const float lo_sum = eft::fadd_rn(eft::fadd_rn(acc.lo, p_lo), s.lo);
    const eft::float_pair z = eft::quick_two_sum(s.hi, lo_sum);
    return df64(z.hi, z.lo);
}

// Accurate FMA (cancellation-safe, uses Algorithm 7 AccurateDWPlusDW): 24 FP32 ops
OZAKI_HD df64 df_fma(df64 a, df64 b, df64 acc) {
    const float p_hi = eft::fmul_rn(a.hi, b.hi);
    float p_lo = eft::fma_rn(a.hi, b.hi, -p_hi);
    p_lo = eft::fma_rn(a.hi, b.lo, p_lo);
    p_lo = eft::fma_rn(a.lo, b.hi, p_lo);
    return df_add(acc, df64(p_hi, p_lo));
}

// Unnormalized inner-loop FMA accumulator: ONLY 12 FP32 ops per FMA!
// Deferred renormalization: call df_renorm(acc) once after a reduction loop (or every ~32 terms).
OZAKI_HD void df_fma_unnorm(df64 a, df64 b, float& acc_hi, float& acc_lo) {
    const float p_hi = eft::fmul_rn(a.hi, b.hi);
    float p_lo = eft::fma_rn(a.hi, b.hi, -p_hi);
    p_lo = eft::fma_rn(a.hi, b.lo, p_lo);
    p_lo = eft::fma_rn(a.lo, b.hi, p_lo);

    const eft::float_pair s = eft::two_sum(acc_hi, p_hi);
    acc_hi = s.hi;
    acc_lo = eft::fadd_rn(acc_lo, eft::fadd_rn(p_lo, s.lo));
}

OZAKI_HD df64 df_renorm(float hi, float lo) {
    const eft::float_pair z = eft::two_sum(hi, lo);
    return df64(z.hi, z.lo);
}

// Algorithm 17 (DWDivDW2): df64 / df64 (rel err <= 15*u^2)
OZAKI_HD df64 df_div(df64 x, df64 y) {
    const float th = eft::fdiv_rn(x.hi, y.hi);
    const df64 r = df_sub(x, df_mul(y, th));
    const float tl = eft::fdiv_rn(eft::fadd_rn(r.hi, r.lo), y.hi);
    const eft::float_pair z = eft::quick_two_sum(th, tl);
    return df64(z.hi, z.lo);
}

// =============================================================================
// Complex Double-Float (cdf64) Helpers
// =============================================================================

struct alignas(16) cdf64 {
    df64 re;
    df64 im;

    OZAKI_HD cdf64() : re(), im() {}
    OZAKI_HD cdf64(df64 r, df64 i) : re(r), im(i) {}

    OZAKI_HD static cdf64 from_double(double r, double i) {
        return cdf64(df64::from_double(r), df64::from_double(i));
    }
};

OZAKI_HD cdf64 cdf_add(cdf64 a, cdf64 b) {
    return cdf64(df_add(a.re, b.re), df_add(a.im, b.im));
}

OZAKI_HD cdf64 cdf_sub(cdf64 a, cdf64 b) {
    return cdf64(df_sub(a.re, b.re), df_sub(a.im, b.im));
}

OZAKI_HD cdf64 cdf_conj(cdf64 a) {
    return cdf64(a.re, df_neg(a.im));
}

// Complex FMA: acc += a * b (using fast df_fma_unnorm: 48 FP32 ops per complex FMA!)
OZAKI_HD void cdf_fma_unnorm(
    cdf64 a, cdf64 b,
    float& re_hi, float& re_lo,
    float& im_hi, float& im_lo) {
    df_fma_unnorm(a.re, b.re, re_hi, re_lo);
    df_fma_unnorm(df_neg(a.im), b.im, re_hi, re_lo);
    df_fma_unnorm(a.re, b.im, im_hi, im_lo);
    df_fma_unnorm(a.im, b.re, im_hi, im_lo);
}

// Complex conjugate-A FMA: acc += conj(a) * b
OZAKI_HD void cdf_conj_fma_unnorm(
    cdf64 a, cdf64 b,
    float& re_hi, float& re_lo,
    float& im_hi, float& im_lo) {
    df_fma_unnorm(a.re, b.re, re_hi, re_lo);
    df_fma_unnorm(a.im, b.im, re_hi, re_lo);
    df_fma_unnorm(a.re, b.im, im_hi, im_lo);
    df_fma_unnorm(df_neg(a.im), b.re, im_hi, im_lo);
}

} // namespace ozaki
