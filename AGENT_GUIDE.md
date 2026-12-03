# `gpu-fp64-all-you-need` (`ozaki::ozaki`) — AI Agent Integration & Architecture Guide

> **Audience:** Autonomous coding agents integrating or extending this C++17 / CUDA library.  
> **Primary Paper Implemented (DGEMM Module):** Pratyai Mazumder, Alexandru Calotoiu, Torsten Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"* ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)).  
> **Primary Target Hardware:** 1:64 FP64 GPUs — NVIDIA Ampere (`sm_80+`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100+`) (auto-detected via `CMAKE_CUDA_ARCHITECTURES="native"`).

---

## 1. Core Architectural Contract (Read First)

1. **Five Distinct Techniques — Do Not Conflate Them:**
   - Although all modules ship under the CMake target `ozaki::ozaki` and namespace `ozaki::cuda::*`, **only the large DGEMM engine** uses the combinatorial RNS/CRT low-precision matrix-multiplication framework from [arXiv:2609.37693](https://arxiv.org/pdf/2609.37693) (which itself generalizes beyond classic fixed Ozaki-II to optimal multi-format schemes across `INT8`, `INT4`, `FP8`, `FP6`, and `FP4`).
   - **Prefix-Sum & Moving Average** use shared-exponent **128-bit exact integer scans (`Exact128`)** and **2D Summed-Area Tables (SAT)** — completely separate from modular DGEMM.
   - **Stencils** use **2-limb 27-bit INT32 Karatsuba** or **FP32 Double-Float EFT**.
   - **Custom FP64 Inner Loops** use **Joldes–Muller–Popescu (2017) Double-Float EFT (`df64` / `cdf64`)**.
   - **Batched Small Hermitian Solves** use **Carson–Higham (2017) Mixed-Precision Iterative Refinement** (`FP32 LDL^H` + `cdf64` or `FP64` residual).
2. **100% GPU Execution on Production Hot Paths:**
   - All `ozaki::cuda::*` APIs accept **CUDA device pointers** (or Unified Memory pointers), execute asynchronously on the caller's `cudaStream_t`, and perform **zero CPU fallbacks** and **zero host-device synchronization** on hot paths.
   - Never call top-level `ozaki::*` CPU reference functions inside GPU production loops; those exist strictly for portable unit testing and exact host verification.
3. **Zero Per-Call Allocations on Hot Paths:**
   - Reuse persistent `ozaki::cuda::CudaEngine` / `ozaki::cuda::CublasDropinHandle` (call `reserve_workspace(max_M, max_N, max_K)` once at startup) and `ozaki::cuda::SignalWorkspace` across frames/iterations.
   - `ozaki::cuda::batched_hermitian_solve*` requires **zero workspace** (fully register + shared-memory resident).

---

## 2. Workload-to-API Decision Matrix

Choose the exact primitive that matches the mathematical structure of the bottleneck. **Do not** force modular INT8 DGEMM onto small matrices, prefix sums, or elementwise loops.

| Workload Pattern | Recommended Header & GPU API | Underlying Technique | Typical Accuracy | Measured Speedup (RTX 3060 `sm_86`) | Notes / When NOT to Use |
|---|---|---|---|---|---|
| **1D / Batched Prefix-Sum** (high dynamic range / spike-prone) | `<ozaki/signal_ops.hpp>`<br>`ozaki::cuda::prefix_sum_1d`<br>`ozaki::cuda::batched_prefix_sum` | Shared-exponent **128-bit exact integer scan** (`ScanAccuracy::Exact128`) | **`0.0` rel err** even across $\pm 10^{15}$ spikes | **148.5×** vs looped CUB (`4096×1024`), **1.54×** faster than FP64 scan | Use `Exact128` whenever prefix sums are later differenced (moving average / window sums) |
| **1D Batched Moving Average** (with optional guard exclusion) | `<ozaki/signal_ops.hpp>`<br>`ozaki::cuda::moving_average_1d` | Single-pass fused shared-memory `Exact128` scan + $O(1)$/cell window diff | **`0.0` err** post-spike & at guarded spike | **47.0×** vs looped CUB (`2048×2048`, `R=64, G=8`) | Supports `causal` / centered, `guard_radius`, `ZeroPad` / `Clamp` / `Valid` |
| **2D Batched Prefix-Sum & 2D Moving Average** (with optional 2D guard box) | `<ozaki/signal_ops.hpp>`<br>`ozaki::cuda::batched_prefix_sum_2d`<br>`ozaki::cuda::moving_average_2d` | 3-pass aligned dynamic-exponent 2D SAT (`Exact128` row + coalesced in-place col scan) + $O(1)$/cell 4-corner diff | **`2.2e-16`–`4.4e-16`** post-spike, **`0.0`** at guarded spike | **9.11×** (`36×256×256`, `0.631 ms` — faster than FP64!) & **9.6×** (`512×512`, `1.07 ms`); scales $O(1)$ with window size | Verified across 44 shapes (`64×64`..`2048×2048` + rectangular & `1×1` edge cases, 1216/1216 checks) |
| **Large Dense FP64 MatMul** ($M,N,K \ge 512$) | `<ozaki/cublas_dropin.hpp>`<br>`ozaki_cublas_dgemm` / `CudaEngine::dgemm` | Combinatorial RNS-CRT ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)): INT8 Tensor Core IMMA (`CUBLAS_COMPUTE_32I`) + 320-bit CRT | `~1e-15` (exact `0.0` on cancellation; `53+d` lossless option) | **15.67×** (`4096³`)<br>**21.28×** (`8192³`) | Do NOT use for tiny matrices ($M,N,K < 128$); set `native_fallback_flops_threshold` to auto-fallback |
| **Large Dense Matrix Inverse** ($N \ge 512$) | `<ozaki/cuda_backend.hpp>`<br>Newton–Schulz via `CudaEngine::dgemm` | Coupled/classic Newton–Schulz iterations powered by Combinatorial INT8 RNS-CRT DGEMM | `~1e-14`–`1e-15` | **10.69×** (`2048×2048`) | For batched small $N \le 32$ Hermitian systems, use `small_solver.hpp` instead |
| **Custom FP64 Device Kernels** (outer products, reductions, inner loops) | `<ozaki/double_float.hpp>`<br>`df64`, `cdf64`, `df_fma_unnorm`, `cdf_fma_unnorm` | IEEE-754 FP32 Error-Free Transformations (Joldes–Muller–Popescu 2017) | `~1e-13`–`1e-14` (~48-bit significand) | **4.55×** (real FMA)<br>**4.65×** (complex FMA) | Keep accumulators unnormalized (`df_fma_unnorm`) inside inner loops; call `df_renorm` once at exit |
| **1D / 2D Weighted Stencils** | `<ozaki/signal_ops.hpp>`<br>`ozaki::cuda::stencil_1d`<br>`ozaki::cuda::stencil_2d` | `DoubleFloat` (pure FP32 EFT) or `Int32Emulated` (2-limb 27-bit INT32 Karatsuba) | `Int32Emulated`: **`~4e-16`**<br>`DoubleFloat`: **`~1e-14`** | **3.61×** (1D 63-tap)<br>**3.27×** (2D 15×15) | Use `DoubleFloat` for peak speed (~1e-14); `Int32Emulated` for full 53-bit (~4e-16) |
| **Batched Small Complex Hermitian Linear Solve** ($N \le 32$, many systems) | `<ozaki/small_solver.hpp>`<br>`ozaki::cuda::batched_hermitian_solve`<br>`ozaki::cuda::batched_hermitian_solve_df64` | Sub-warp cooperative FP32 `LDL^H` + zero-FP64 `cdf64` Iterative Refinement (Carson–Higham 2017) | `MixedFp32DoubleFloat`: **`~1e-12`–`1e-14`**<br>`MixedFp32Fp64`: **`~1e-14`–`1e-16`** | **1.42×–2.11×** on RTX 3060 (`Direct cdf64`, `N=4..12`); higher on lower FP64:DRAM ratio GPUs | Prefer `BatchLayout::BatchStrided`; use `batched_hermitian_solve_df64` if upstream already outputs `cdf64` |

### 2.1 Roofline Rule: Memory-Bound vs. FP64-ALU-Bound Kernels (1:64 FP64 GPUs)

On 1:64 FP64 GPUs, the hardware FP64 ridge point is extremely low:
- **Typical 1:64 Consumer / Edge GPUs:** `~0.50–0.65 FP64 FLOP/byte` (e.g., **RTX 3060 `sm_86`**: `~217 GFLOP/s` FP64 vs `~330 GB/s` practical GDDR6 → **ridge ≈ `0.65 FP64 FLOP/byte`**).

Before applying FP64 emulation to a stage in a pipeline, classify its arithmetic intensity:

1. **Memory-Bound Stages (`< 0.5 FP64 FLOP/byte`, e.g., elementwise transforms, low-intensity outer-product materialization, single-pass copies):**
   - `sizeof(df64) == sizeof(double) == 8 bytes` and `sizeof(cdf64) == sizeof(Complex64) == 16 bytes`. Replacing FP64 arithmetic with `df64`/`cdf64` inside a strictly DRAM-bound kernel **will not** beat the memory bandwidth ceiling on its own.
   - **What actually speeds up memory-bound stages:**
     - **Kernel fusion:** Fuse producer stages directly into downstream row-scans/reductions to eliminate intermediate global-memory write+read round-trips.
     - **Coalesced SoA layout:** Use `BatchLayout::BatchStrided` / planar channel layouts for 100% coalesced 128-byte transactions.
     - **Scan precision vs. traffic tradeoff:** In `moving_average_1d` / `moving_average_2d`, `ScanAccuracy::Exact128` stores `16 B/cell` in the intermediate scan buffer (essential when spikes/high dynamic range cause FP64 cancellation). If the input dynamic range is guaranteed narrow (no large outliers), `ScanAccuracy::StandardFp64` halves intermediate SAT memory traffic (`8 B/cell`).
2. **FP64-ALU-Bound Stages (`> 0.5 FP64 FLOP/byte`, e.g., dense GEMM, matrix inversion, multi-tap stencils, un-fused sliding windows, long FMA inner loops, batched small Hermitian solves $N \ge 4$):**
   - These stages stall on the narrow 1:64 FP64 pipe. Applying the matching primitive from Section 2 (`Combinatorial INT8 DGEMM`, `O(1)` 2D SAT, `DoubleFloat`/`Int32Emulated` stencils, `df_fma_unnorm`/`cdf_fma_unnorm`, or zero-FP64 `batched_hermitian_solve_df64`) directly removes the FP64 bottleneck and brings runtime down to the DRAM floor or Tensor Core peak.
   - When an upstream custom kernel accumulates in `cdf64`, pass that buffer straight into `batched_hermitian_solve_df64` to eliminate `double -> cdf64` conversion overhead in the solver.

---

## 3. CMake Build & Link Integration

### Option A: `add_subdirectory` (Recommended in Monorepos)
```cmake
set(OZAKI_ENABLE_CUDA ON CACHE STRING "" FORCE)
set(OZAKI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
# Automatically compiles for the native host GPU (CMake >= 3.24); override if cross-compiling:
# set(CMAKE_CUDA_ARCHITECTURES "86;89;90" CACHE STRING "" FORCE)

add_subdirectory(third_party/gpu-fp64-all-you-need)
target_link_libraries(your_app PRIVATE ozaki::ozaki)
```

### Option B: Installed Package (`find_package`)
```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DOZAKI_ENABLE_CUDA=ON \
      -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build-cuda -j
cmake --install build-cuda
```
```cmake
find_package(ozaki REQUIRED)
target_link_libraries(your_app PRIVATE ozaki::ozaki)
```

---

## 4. Module-by-Module API & GPU Integration Patterns

### 4.1 1D, Batched & 2D Prefix-Sum, Moving Average & Stencils (`<ozaki/signal_ops.hpp>`)

Always create **one** `ozaki::cuda::SignalWorkspace` per stream/worker and pass `&ws` to avoid repeated allocations:

```cpp
#include <ozaki/signal_ops.hpp>

ozaki::cuda::SignalWorkspace ws; // Reused across all frames on `stream`

// 1. 1D exact prefix-sum (inclusive or exclusive)
ozaki::cuda::prefix_sum_1d(
    d_in, d_out, N,
    /*inclusive=*/true,
    ozaki::ScanAccuracy::Exact128,
    &ws, stream);

// 2. Batched row-wise exact prefix-sum (B rows x L elements, contiguous row-major)
ozaki::cuda::batched_prefix_sum(
    d_in, d_out, B, L,
    /*inclusive=*/true,
    ozaki::ScanAccuracy::Exact128,
    &ws, stream);

// 3. 1D Batched moving average with optional guard exclusion (O(1)/cell, spike-immune!)
//    Centered: averages [i-R .. i+R] excluding [i-G .. i+G] when guard_radius > 0 (must have G < R).
//    Causal:   averages [i-R .. i]   excluding [i-G+1 .. i] when guard_radius > 0.
ozaki::cuda::moving_average_1d(
    d_in, d_out, B, L,
    /*radius=*/64, /*guard_radius=*/8, /*causal=*/false,
    ozaki::BoundaryMode::ZeroPad,
    ozaki::ScanAccuracy::Exact128,
    &ws, stream);

// 4. Batched 2D inclusive prefix-sum (Summed-Area Table on B contiguous H x W planes)
ozaki::cuda::batched_prefix_sum_2d(
    d_in, d_sat, B, H, W,
    ozaki::ScanAccuracy::Exact128,
    &ws, stream);

// 5. Batched 2D moving average with optional 2D guard box (O(1)/cell via Exact128 2D SAT!)
//    guard_y / guard_x semantics:
//      (-1, -1) : no guard exclusion
//      ( 0,  0) : excludes the single 1x1 center cell (y, x)
//      (gy, gx) : excludes centered (2*gy + 1) x (2*gx + 1) box (must have gy < radius_y && gx < radius_x)
//    Output shape:
//      ZeroPad / Clamp : [B, H, W]
//      Valid           : [B, H - 2*radius_y, W - 2*radius_x]
ozaki::cuda::moving_average_2d(
    d_in, d_out, B, H, W,
    /*radius_y=*/7, /*radius_x=*/7,
    /*guard_y=*/1,  /*guard_x=*/1,
    ozaki::BoundaryMode::ZeroPad,
    ozaki::ScanAccuracy::Exact128,
    &ws, stream);

// 6. 1D / 2D weighted stencil (StencilMode::DoubleFloat ~1e-14 fastest, or Int32Emulated ~4e-16)
ozaki::cuda::stencil_2d(
    d_in, d_out, H, W, h_weights, kH, kW,
    ozaki::BoundaryMode::ZeroPad,
    ozaki::StencilMode::DoubleFloat,
    &ws, stream);
```

**Why `ScanAccuracy::Exact128` matters:**
Standard FP64 prefix sums suffer catastrophic precision loss whenever a large outlier (e.g. $10^{15}$) enters the running sum: every subsequent subtraction `S[r] - S[l]` permanently loses fractional digits (`max_err ~ 1.2e-2` in 2D, `1.5e-3` in 1D). `Exact128` computes a per-row / per-plane max exponent on GPU, quantizes every sample into a fixed-point 128-bit signed integer (`int64 hi, uint64 lo`), performs exact integer prefix-sum + window subtraction in 128 bits, and converts back via pure-integer IEEE-754 bit-packing (zero `ldexp` calls) — yielding **`0.0`–`2.2e-16` error** at **faster** or equal speed to FP64 scan on 1:64 GPUs.

---

### 4.2 Combinatorial INT8 RNS-CRT DGEMM ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)) (`<ozaki/cublas_dropin.hpp>`, `<ozaki/cuda_backend.hpp>`)

```cpp
#include <ozaki/cublas_dropin.hpp>

ozaki::cuda::CudaEngineOptions opt;
opt.format = ozaki::Format::INT8;                     // Exact INT32 Tensor Core IMMA on sm_72+
opt.extra_bits_d = 0;                                 // Set 8..24 for 53+d lossless mode on skewed rows
opt.slab_kt = 0;                                      // 0 = automatic K-slabbing
opt.native_fallback_flops_threshold = 128ULL*128*128; // Native cuBLAS for small GEMMs

ozaki::cuda::CublasDropinHandle oz(opt);
oz.set_stream(stream);
oz.engine().reserve_workspace(4096, 4096, 4096);      // One-time allocation (zero malloc on hot path)

// Exact cublasDgemm signature (ColMajor, host alpha/beta, device dA/dB/dC):
oz.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, dA, lda, dB, ldb, &beta, dC, ldc);
```

- **Row-Major Native C++ Call:** Use `oz.engine().dgemm(ozaki::Layout::RowMajor, ...)` directly.
- **Zero-Edit Macro Swap:** Define `#define OZAKI_REPLACE_CUBLAS_DGEMM` before `#include <ozaki/cublas_dropin.hpp>` to redirect existing `cublasDgemm(handle, ...)` calls automatically (inherits the `cudaStream_t` attached to `cublasHandle_t`).

---

### 4.3 Custom Zero-FP64 CUDA Kernels (`<ozaki/double_float.hpp>`)

Use `df64` (8-byte aligned `{float hi, lo}`) and `cdf64` (16-byte aligned `{df64 re, im}`) inside custom `__global__` / `__device__` kernels to bypass the 1:64 FP64 pipe completely:

```cpp
#include <ozaki/double_float.hpp>

__global__ void custom_hermitian_accum_kernel(
    const ozaki::Complex64* __restrict__ x,
    ozaki::cdf64* __restrict__ out_df64, // Feed directly into batched_hermitian_solve_df64!
    int K, size_t batch) {
    size_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    float re_hi = 0.0f, re_lo = 0.0f;
    float im_hi = 0.0f, im_lo = 0.0f;
    for (int k = 0; k < K; ++k) {
        ozaki::cdf64 a = ozaki::cdf64::from_double(x[...].re, x[...].im);
        ozaki::cdf64 c = ozaki::cdf64::from_double(x[...].re, x[...].im);
        // Unnormalized complex FMA (acc += conj(c) * a): 48 FP32 ops, 0 FP64 ops!
        ozaki::cdf_conj_fma_unnorm(c, a, re_hi, re_lo, im_hi, im_lo);
    }
    // Single renormalization at end of reduction loop:
    out_df64[b] = ozaki::cdf64(ozaki::df_renorm(re_hi, re_lo),
                               ozaki::df_renorm(im_hi, im_lo));
}
```

Key primitives in `<ozaki/double_float.hpp>`:
- Conversion: `df64::from_double(double)` (pure integer bit-split for normal exponents `exp_d in [949, 1149]`, zero FP64 pipe), `df64::to_double()`, `cdf64::from_double(re, im)`.
- Arithmetic: `df_add`, `df_add_sloppy`, `df_sub`, `df_mul`, `df_div`, `df_fma_fast` (15 FP32 ops), `df_fma` (cancellation-safe, 24 FP32 ops), `df_fma_unnorm` (12 FP32 ops), `df_renorm`.
- Complex: `cdf_add`, `cdf_sub`, `cdf_conj`, `cdf_fma_unnorm`, `cdf_conj_fma_unnorm`.

---

### 4.4 Batched Small Complex Hermitian Linear Solver (`<ozaki/small_solver.hpp>`)

Solves `(A_b + diag_load * I) * x_b = rhs_b` for `b = 0 .. batch - 1` (`1 <= N <= 32`, specialized sub-warp kernels for `2 <= N <= 16`).

```cpp
#include <ozaki/small_solver.hpp>

// Layout recommendation:
//   BatchLayout::BatchStrided -> A[(row * n + col) * batch + b], rhs[row * batch + b] (optimal coalescing)
//   BatchLayout::Interleaved  -> A[b * n * n + row * n + col],   rhs[b * n + row]     (drop-in AoS)

// Option A: Standard Complex64 (cuDoubleComplex-compatible) input, ZERO FP64 pipe usage:
ozaki::cuda::batched_hermitian_solve(
    d_A, d_rhs, d_x, batch, /*n=*/6,
    ozaki::HermitianSolverMode::MixedFp32DoubleFloat,
    /*refinement_steps=*/2,
    /*diag_load=*/1e-3,
    ozaki::BatchLayout::BatchStrided,
    stream);

// Option B: Direct zero-conversion cdf64 input (FASTEST! Use when upstream kernel outputs cdf64):
ozaki::cuda::batched_hermitian_solve_df64(
    d_A_df64, d_rhs_df64, d_x, batch, /*n=*/6,
    /*refinement_steps=*/2,
    /*diag_load=*/1e-3,
    ozaki::BatchLayout::BatchStrided,
    stream);
```

**Choosing `HermitianSolverMode` & `refinement_steps`:**
- **`MixedFp32DoubleFloat` / `batched_hermitian_solve_df64` (Default on 1:64 GPUs):** Zero FP64 pipe usage! Achieves `~1e-12`–`1e-14` relative error. Fastest choice on 1:64 FP64 GPUs.
- **`MixedFp32Fp64`:** Full IEEE-754 FP64 accuracy (`~1e-15`–`1e-16`) via FP32 `LDL^H` + FP64 residual. Best when full 53-bit precision is strictly mandatory or $N \ge 12$.
- **Refinement step guide:**
  - $\kappa(A) \lesssim 10^2$: `1` IR step (`~1e-10`–`1e-11`) or `2` IR steps (`~1e-13`–`1e-14`).
  - $10^2 < \kappa(A) \lesssim 10^4$: `2` IR steps (`~1e-12`–`1e-13`).
  - $10^4 < \kappa(A) \lesssim 10^6$: `3`–`4` IR steps (`~1e-10`–`1e-11`).
- **Scale invariance:** Automatic per-matrix power-of-2 scaling handles inputs from $10^{-150}$ to $10^{+150}$ without FP32 underflow/overflow.
- **Matrix symmetry contract:** Only the **lower triangle** (`row >= col`) of `A_b` is read; upper triangle entries are inferred via $A_{ij} = \overline{A_{ji}}$ and diagonals are treated as real (`A[i, i].re + diag_load`).

---

## 5. Critical Pitfalls & Rules for Coding Agents

1. **NEVER put `using namespace ozaki;` in `.cu` files that include CUB or Thrust:**
   - CUDA 13 CCCL exposes `::cuda`, which collides with `ozaki::cuda` (`error: reference to 'cuda' is ambiguous`).
   - Always use explicit `using ozaki::Status;` or fully qualify `ozaki::cuda::...`.
2. **Do NOT enable `--use_fast_math` globally on translation units using `double_float.hpp`:**
   - Device EFT intrinsics (`__fadd_rn`, `__fsub_rn`, `__fmul_rn`, `__fmaf_rn`) prevent FMA contraction under `-O3`, but `--use_fast_math` relaxes division/sqrt and can degrade EFT error bounds in custom callers. Compile with `-O3 --expt-relaxed-constexpr` (already configured by `ozaki::ozaki`).
3. **Do NOT use `ldexp()` inside custom GPU device kernels:**
   - On 1:64 FP64 GPUs, `ldexp()` compiles to ~10 FP64 instructions + function calls and causes massive register spills (`255+` regs). Always use bit-manipulation or `ozaki::df64` helpers instead.
4. **CUDA Warp-Shuffle Safety on Volta+ (ITS):**
   - When extending sub-warp kernels, ensure active masks match all participating lanes in the warp (avoid partial masks inside divergent `if` branches).
5. **Hardware Exactness Rules ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693), Section VIII-D):**
   - `Format::INT8` is exact (`CUBLAS_COMPUTE_32I`) on `sm_72+` (Turing, Ampere, Ada, Hopper, Blackwell).
   - Do **not** force `Format::E4M3` / `E5M2` on `sm_89`/`sm_90` without understanding that their FP8 Tensor Core accumulation is truncated; exact FP8/FP4 accumulation requires Blackwell `sm_100+`.
6. **File Timestamps on Remote Syncs:**
   - If syncing files from macOS to a Linux GPU host via `tar`, `touch` extracted files before running `cmake --build` to avoid stale object files from clock skew.

---

## 6. Verification Checklist After Integration

Run the complete test suite to validate both CPU reference logic and GPU accuracy/speedup regressions:

```bash
# GPU build & full test suite (15 tests: 11 portable + 4 CUDA benchmark/accuracy suites; auto-detects native GPU)
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DOZAKI_ENABLE_CUDA=ON
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure

# Individual GPU suites (print full latency/accuracy tables)
./build-cuda/test_cuda_signal_ops       # 1D/Batched/2D Prefix-Sum, 1D/2D Moving Avg w/ Guard, 1D/2D Stencils
./build-cuda/test_cuda_signal_2d_sweep  # 44-shape x 6-window 2D Moving Avg & Prefix-Sum sweep (1216 checks)
./build-cuda/test_cuda_emulation        # df64/cdf64 FMA throughput + Batched Hermitian Solver (incl. Direct cdf64)
./build-cuda/test_cuda_dgemm            # Combinatorial INT8 RNS-CRT DGEMM + Newton-Schulz Inverse vs cublasDgemm
```

---

## 7. Repository Map

| Path | Responsibility |
|---|---|
| `include/ozaki/ozaki.hpp` | Umbrella header (includes all public headers) |
| `include/ozaki/signal_ops.hpp` | 1D/Batched/2D Prefix-Sum (`Exact128`), 1D/2D Moving Avg (w/ guard), 1D/2D Stencils (`Int32Emulated`/`DoubleFloat`) |
| `include/ozaki/double_float.hpp` | Header-only Host+Device `df64` / `cdf64` EFT arithmetic (Joldes–Muller–Popescu 2017) |
| `include/ozaki/small_solver.hpp` | Batched small $N \times N$ complex Hermitian `LDL^H` + IR solver (`Complex64` & direct `cdf64`, Carson–Higham 2017) |
| `include/ozaki/cublas_dropin.hpp`, `cuda_backend.hpp` | GPU Combinatorial INT8 RNS-CRT DGEMM engine ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)) & `cublasDgemm` drop-in |
| `include/ozaki/optimizer.hpp`, `certifier.hpp`, `crt.hpp`, `form.hpp`, `alphabet.hpp`, `exactness.hpp` | Combinatorial scheme optimizer, lower-bound certifier & exact multi-precision CRT |
| `src/cuda/cuda_signal_ops.cu` | GPU `Exact128` 1D/Batched/2D scans, fused guard-cell moving averages & INT32/DF64 stencils |
| `src/cuda/cuda_small_solver.cu` | GPU sub-warp cooperative `LDL^H` + `cdf64` / `FP64` IR kernels |
| `src/cuda/cuda_kernels.cu`, `cuda_backend.cu`, `cublas_dropin.cu` | 5-phase GPU Combinatorial INT8 Tensor Core engine |
| `tests/test_cuda_*.cu` | GPU accuracy, stress & speedup benchmark suites |
