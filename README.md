# GPU FP64 Is All You Need

[![arXiv:2609.37693](https://img.shields.io/badge/arXiv-2609.37693-b31b1b.svg)](https://arxiv.org/pdf/2609.37693)
[![CI](https://github.com/omcal/gpu-fp64-all-you-need/actions/workflows/ci.yml/badge.svg)](https://github.com/omcal/gpu-fp64-all-you-need/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12%20%7C%2013-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Targets](https://img.shields.io/badge/SM-sm__72%2B%20%7C%20native%20auto--detect-orange.svg)](#building-installing--testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **100% GPU-resident** C++17 / CUDA numerical library (`libozaki.a`, CMake target `ozaki::ozaki`) engineered to accelerate **IEEE-754 FP64 workloads on 1:64 FP64 GPUs** — including **NVIDIA Ampere (`sm_80+`)**, **Ada Lovelace (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_100+`)** (with automatic `CMAKE_CUDA_ARCHITECTURES="native"` host-GPU detection).

Consumer and edge GPUs ship with **1:64 FP64:FP32 hardware throughput**, leaving native `double` kernels severely ALU-bound. Rather than relying on a single technique, this repository combines **five distinct, workload-matched GPU FP64 emulation & acceleration methods** in one cohesive library:

1. **Combinatorial Low-Precision DGEMM Emulation & Certification ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)):** Implements the generalized combinatorial GEMM-count optimizer, lower-bound certifier, and 5-phase RNS/CRT GPU execution pipeline of Pratyai Mazumder, Alexandru Calotoiu, and Torsten Hoefler (ETH Zurich, 2026) — extending beyond classic fixed Ozaki-II to jointly optimize moduli, limb counts, bases, and multiplication forms across `INT8`, `INT4`, `FP8`, `FP6`, and `FP4` (**up to 21.28×** over `cublasDgemm`).
2. **GPU 1D, Batched & 2D Prefix-Sum + Guard-Cell Moving Average (`Exact128`):** Independent **shared-exponent 128-bit exact integer scans** and **aligned dynamic-exponent 2D Summed-Area Tables (SAT)** for spike-immune prefix sums (`prefix_sum_1d`, `batched_prefix_sum`, `batched_prefix_sum_2d`) and $O(1)$/cell moving averages with optional 1D/2D guard exclusion (`moving_average_1d`, `moving_average_2d`) — **148.5×** batched prefix-sum, **47.0×** 1D moving average, and **9.11×–9.6×** 2D `15×15` guard-box moving average (**faster than `StandardFp64`** with **`0.0`–`4.4e-16` error** across all 44 tested shapes `1×1`..`2048×2048` and $+10^{15}/-3\times 10^{14}$ spikes).
3. **GPU 1D & 2D FP64-Emulated Stencils:** Shared-exponent **2-limb 27-bit INT32 Karatsuba** (`~4e-16`) and pure **FP32 Double-Float EFT** (`~1e-14`) tiled CUDA kernels (**up to 3.61×** over native FP64).
4. **Header-Only Double-Float EFT (`df64` / `cdf64`):** Pure IEEE-754 FP32 **Error-Free Transformations** (Joldes–Muller–Popescu, ACM TOMS 2017) for custom FP64-grade GPU inner loops (**4.55×–4.65×** FMA throughput, `~990 eq-GFLOP/s`).
5. **Zero-FP64 Batched Small Complex Hermitian Linear Solver ($N \le 32$):** **Mixed-Precision Iterative Refinement** (Carson–Higham, SIAM 2017) with sub-warp cooperative FP32 `LDL^H` + `cdf64` (or `FP64`) residual, plus a zero-conversion direct `cdf64` input API (`batched_hermitian_solve_df64`).

> **Primary Paper Implemented (DGEMM Optimizer, Certifier & Pipeline):** Pratyai Mazumder, Alexandru Calotoiu, Torsten Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"*, ETH Zurich (2026) — [PDF](https://arxiv.org/pdf/2609.37693) · [arXiv:2609.37693](https://arxiv.org/abs/2609.37693).  
> **For AI Coding Agents:** See [AGENTS.md](AGENTS.md) (auto-discovered quick rules) and [AGENT_GUIDE.md](AGENT_GUIDE.md) (full workload-to-API decision matrix, roofline rules, CMake integration, zero-sync GPU contracts, and CUDA 12/13 best practices).

---

## Architecture: 5 Distinct GPU FP64 Techniques (Not One-Size-Fits-All)

> **Important Technical Distinction:** Only Module 1 (Large Dense DGEMM / Matrix Inverse) uses modular RNS/CRT low-precision matrix multiplication from [arXiv:2609.37693](https://arxiv.org/pdf/2609.37693) — which itself is a **general combinatorial scheme-optimization & certification framework** across all low-precision alphabets, not just classic fixed Ozaki-II. Modules 2–5 use completely separate numerical methods (128-bit fixed-point scans, INT32 Karatsuba, Double-Float EFT, and Mixed-Precision Iterative Refinement) matched to non-GEMM bottlenecks. *(All modules share the CMake target `ozaki::ozaki` and C++ namespace `ozaki::cuda::*` for convenient single-library integration.)*

```mermaid
flowchart LR
    A["FP64 GPU Workload"] --> B{"Operation Class"}
    B -->|"Large MatMul / Inverse<br/>(M,N,K >= 512)"| C["Combinatorial RNS-CRT DGEMM<br/>arXiv:2609.37693 INT8 IMMA + 320-bit CRT<br/>(cublasDgemm drop-in)"]
    B -->|"1D / Batched / 2D Prefix-Sum<br/>& Guard Moving Average"| D["Exact128 Integer Scans<br/>& 2D Summed-Area Tables<br/>(Spike-immune O(1)/cell)"]
    B -->|"1D / 2D Weighted<br/>Stencils"| E["Double-Float EFT (~1e-14)<br/>or 2-Limb INT32 Karatsuba (~4e-16)"]
    B -->|"Custom FP64 Inner Loops<br/>(Outer Products / Reductions)"| F["Header-Only df64 / cdf64<br/>Joldes-Muller-Popescu FP32 EFT<br/>(4.6x FP64 Pipe)"]
    B -->|"Batched Small Hermitian<br/>Systems (N <= 32)"| G["Carson-Higham Mixed-Precision IR<br/>Sub-Warp FP32 LDL^H + Zero-FP64 cdf64<br/>(Direct cdf64 Input)"]
```

### Module & Method Overview

| Module | GPU API (`ozaki::cuda::*`) | Underlying Mathematical Method | Header |
|---|---|---|---|
| **1. Large DGEMM & Matrix Inverse** | `ozaki_cublas_dgemm`, `CudaEngine::dgemm` | Combinatorial RNS-CRT scheme optimizer + lower-bound certifier + 5-phase INT8 Tensor Core IMMA ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)) | `<ozaki/cublas_dropin.hpp>`<br>`<ozaki/cuda_backend.hpp>` |
| **2. 1D / Batched / 2D Prefix-Sum & Moving Average** | `prefix_sum_1d`, `batched_prefix_sum`, `batched_prefix_sum_2d`, `moving_average_1d`, `moving_average_2d` | Shared-exponent **128-bit exact integer prefix-sum** (`Exact128`) & 2D Summed-Area Tables with optional 1D/2D guard exclusion | `<ozaki/signal_ops.hpp>` |
| **3. 1D & 2D Weighted Stencils** | `stencil_1d`, `stencil_2d` | Shared-exponent **2-limb 27-bit INT32 Karatsuba** (`Int32Emulated`) or **FP32 Double-Float EFT** (`DoubleFloat`) | `<ozaki/signal_ops.hpp>` |
| **4. Custom FP64 Device Arithmetic** | `df64`, `cdf64`, `df_fma_unnorm`, `cdf_fma_unnorm`, `cdf_conj_fma_unnorm` | IEEE-754 FP32 **Error-Free Transformations** (Joldes–Muller–Popescu, ACM TOMS 2017) | `<ozaki/double_float.hpp>` |
| **5. Batched Small Hermitian Solver** | `batched_hermitian_solve`, `batched_hermitian_solve_df64` | **Mixed-Precision Iterative Refinement** (Carson–Higham, SIAM 2017): sub-warp FP32 `LDL^H` + `cdf64` / `FP64` residual | `<ozaki/small_solver.hpp>` |

### Core Guarantees
- **100% GPU Execution on Production Hot Paths:** Every `ozaki::cuda::*` API accepts CUDA device pointers (or Unified Memory pointers), runs asynchronously on the caller's `cudaStream_t`, and reuses persistent workspaces (`CudaEngine` / `SignalWorkspace`) with **zero per-call `cudaMalloc`, zero CPU fallback, and zero host-device synchronization**.
- **Drop-In Compatibility:** Zero-edit `cublasDgemm` macro replacement (`#define OZAKI_REPLACE_CUBLAS_DGEMM`) and `cblas_dgemm` portable CPU reference (`#define OZAKI_REPLACE_CBLAS_DGEMM`).

---

## Verified GPU Benchmark Results

All benchmarks below were measured end-to-end on an **NVIDIA GeForce RTX 3060 (`sm_86`, 12 GiB VRAM, 1:64 FP64:FP32 ratio, 330 GB/s DRAM, CUDA 13.0.88)**. All **15/15 CUDA + CPU test suites** pass with strict accuracy and speedup assertions.

### 1. GPU 1D, Batched & 2D Prefix-Sum and Moving Average (with Guard Exclusion & $10^{15}$ Spike Immunity)

Standard FP64 prefix sums suffer catastrophic precision loss whenever a large outlier (e.g., $10^{15}$) enters the cumulative sum, permanently corrupting every subsequent differenced moving-average cell (`max_err ~ 1.5e-3` in 1D, `1.2e-2` in 2D). `ScanAccuracy::Exact128` computes a per-row/per-plane shared exponent on GPU, performs exact 128-bit integer scans and window subtractions, and converts back via pure-integer IEEE-754 bit-packing (zero `ldexp` calls).

| Operation & Shape | Baseline (CUB / Naive FP64) | GPU `StandardFp64` | GPU `Exact128` | Speedup (`Exact128` vs Baseline) | Max Error Past $10^{15}$ Spike |
|---|---:|---:|---:|---:|---|
| **1D Prefix-Sum** (`N = 65536`, $\pm 10^{15}$ spike) | CUB: `rel_err = 6.22e-07` | — | **`rel_err = 0.0`** | — | CUB `6.22e-07` vs **`Exact128` `0.0`** |
| **1D Prefix-Sum** (`N = 4M`, 32 MiB) | CUB: `0.204 ms` (`329 GB/s`) | `0.206 ms` (`326 GB/s`) | `0.415 ms` (`162 GB/s`) | `0.49×` (2× integer width) | **`0.0`** |
| **Batched 1D Prefix-Sum** (`4096 × 1024`, 4M) | Looped CUB: `47.114 ms` | `0.489 ms` (`96.3×`) | **`0.317 ms`** | **148.5×** (and **1.54×** faster than FP64!) | **`< 1e-14`** |
| **1D Moving Avg + Guard** (`2048 × 2048`, `R=64, G=8`, $10^{15}$ spike) | Looped CUB+Diff: `30.159 ms` | `0.636 ms` (`47.4×`) | **`0.641 ms`** | **47.0×** | FP64 `1.52e-03` vs **`Exact128` `0.0`** (at spike: **`0.0`**) |
| **2D Prefix-Sum (SAT)** (`36 × 256 × 256`, 2.36M) | — | `0.327 ms` (`115 GB/s`) | **`0.356 ms` (`106 GB/s`)** | — | **`0.0`** |
| **2D Moving Avg + 2D Guard Box** (`36 × 256 × 256`, `15×15` outer, `3×3` guard, $10^{15}$ spike) | Naive 2D FP64: `5.751 ms` | `0.646 ms` (`8.91×`) | **`0.631 ms`** | **9.11×** (**faster than FP64**, $O(1)$/cell!) | FP64-SAT `1.2e-02` vs **`Exact128` `2.2e-16`** (at spike: **`0.0`**) |
| **44-Shape 2D Sweep** (`64×64`..`2048×2048`, `64×512`, `2048×64`, `1×1`..`2048×1`, ~4M cells) | Naive 2D FP64: `9.7–10.3 ms` | `0.98–2.18 ms` (`4.8×–10.4×`) | **`1.07–1.55 ms`** (`256×512`: `1.068 ms`) | **6.6×–9.6×** (`1216/1216` checks passed) | Worst `Exact128` err (`+1e15/-3e14` spikes): **`4.44e-16`** |

---

### 2. Combinatorial INT8 Tensor Core DGEMM & Matrix Inverse ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)) vs Native `cublasDgemm`

| Workload | Native `cublasDgemm` | Combinatorial `INT8` RNS-CRT | Speedup | Emulated Throughput | Rel. Frobenius Error |
|---|---:|---:|---:|---:|---:|
| DGEMM `256 × 256 × 256` | `0.313 ms` | `0.220 ms` | **1.42×** | `0.15 TFLOP/s` | `6.66e-16` |
| DGEMM `512 × 512 × 512` | `1.538 ms` | `0.564 ms` | **2.73×** | `0.48 TFLOP/s` | `8.54e-16` |
| DGEMM `1024 × 1024 × 1024` | `23.828 ms` | `4.517 ms` | **5.28×** | `0.48 TFLOP/s` | `1.14e-15` |
| DGEMM `2048 × 2048 × 2048` | `194.866 ms` | `18.314 ms` | **10.64×** | `0.94 TFLOP/s` | `1.52e-15` |
| DGEMM `3072 × 3072 × 3072` | `298.798 ms` | `22.860 ms` | **13.07×** | `2.54 TFLOP/s` | `1.92e-15` |
| DGEMM `4096 × 4096 × 4096` | `709.882 ms` | `45.278 ms` | **15.67×** | `3.04 TFLOP/s` | `2.17e-15` |
| DGEMM `6144 × 6144 × 6144` | `2394.770 ms` | `126.577 ms` | **18.91×** | `3.67 TFLOP/s` | `2.66e-15` |
| DGEMM `8192 × 8192 × 8192` | `5677.400 ms` | `266.778 ms` | **21.28×** | `4.12 TFLOP/s` | `3.05e-15` |
| Matrix Inverse `2048 × 2048` (Newton–Schulz, 14 DGEMMs) | `1295.28 ms` | `121.19 ms` | **10.69×** | — | `9.55e-15` |
| Exact Cancellation Stress (`+1e15` / `-1e15`) | `rel_err = 4.14e-06` | **`rel_err = 0.0`** | — | — | **Bit-exact** |
| Skewed-Row `2^16` Lossless (`extra_bits_d = 16`, 4 slabs) | — | **`rel_err = 0.0`** | — | — | **Bit-exact (69-bit)** |

<details>
<summary>Per-phase GPU profiling breakdown (N = 4096 and N = 8192)</summary>

| Size | Scale | Reduce (Barrett) | 16× INT8 Tensor Core GEMMs | Epilogue | 320-bit CRT Reconstruct | Total |
|---|---:|---:|---:|---:|---:|---:|
| `4096³` | `1.35 ms` (3.0%) | `6.80 ms` (14.9%) | `23.79 ms` (52.3%) | `4.28 ms` (9.4%) | `9.29 ms` (20.4%) | **`45.28 ms`** |
| `8192³` | `5.98 ms` (2.3%) | `27.30 ms` (10.3%) | `176.60 ms` (66.5%) | `17.13 ms` (6.5%) | `38.42 ms` (14.5%) | **`266.78 ms`** |

</details>

---

### 3. 1D & 2D Weighted Stencils (`2048 × 2048`)

| Stencil Kernel | Native FP64 | `Int32Emulated` (2-Limb Karatsuba) | `DoubleFloat` (FP32 EFT) |
|---|---:|---:|---:|
| 1D 5-tap | `0.233 ms` | `0.263 ms` (`0.88×`, `3.4e-16`) | `0.203 ms` (**1.14×**, `3.1e-15`) |
| 1D 15-tap | `0.657 ms` | `0.334 ms` (**1.97×**, `3.8e-16`) | `0.286 ms` (**2.30×**, `5.6e-15`) |
| 1D 31-tap | `1.320 ms` | `0.466 ms` (**2.84×**, `3.7e-16`) | `0.442 ms` (**2.99×**, `1.1e-14`) |
| 1D 63-tap | `2.873 ms` | `0.805 ms` (**3.57×**, `4.1e-16`) | `0.795 ms` (**3.61×**, `1.9e-14`) |
| 2D `3×3` (9 taps) | `0.425 ms` | `0.499 ms` (`0.85×`, `2.7e-16`) | `0.332 ms` (**1.28×**, `4.3e-15`) |
| 2D `5×5` (25 taps) | `1.613 ms` | `0.650 ms` (**2.48×**, `3.7e-16`) | `0.536 ms` (**3.01×**, `8.6e-15`) |
| 2D `7×7` (49 taps) | `2.104 ms` | `1.040 ms` (**2.02×**, `4.0e-16`) | `0.839 ms` (**2.51×**, `1.5e-14`) |
| 2D `11×11` (121 taps) | `5.039 ms` | `2.084 ms` (**2.42×**, `5.0e-16`) | `1.676 ms` (**3.01×**, `3.5e-14`) |
| 2D `15×15` (225 taps) | `9.055 ms` | `3.367 ms` (**2.69×**, `6.0e-16`) | `2.772 ms` (**3.27×**, `5.9e-14`) |

---

### 4. Double-Float EFT FMA Microbenchmark (`N = 262K` threads, Compute-Bound)

| Kernel | Native FP64 | Double-Float (`df64` / `cdf64`) | Speedup | Equivalent Throughput | Rel. Error |
|---|---:|---:|---:|---:|---:|
| Real FMA (`2560` FMAs/thread) | `6.174 ms` (`217.4 GF/s`) | `1.356 ms` (`df_fma_unnorm`) | **4.55×** | **989.5 eq-GFLOP/s** | `2.05e-13` |
| Complex FMA (`512` cFMAs/thread) | `7.564 ms` (`212.9 GF/s`) | `1.625 ms` (`cdf_fma_unnorm`) | **4.65×** | **991.1 eq-GFLOP/s** | `6.35e-13` |

---

### 5. Batched Small Complex Hermitian Solver (`batch = 65536`, `BatchStrided`, $\kappa \approx 10^2$–$5\times 10^2$)

| Matrix Size $N$ | Native FP64 | `MixedFp32DoubleFloat` (1 IR / 2 IR) | **Direct `cdf64` (`batched_hermitian_solve_df64`, 2 IR)** | Rel. Error (2 IR) |
|---:|---:|---:|---:|---:|
| `N = 4` | `0.095 ms` | `0.071 ms` (`1.33×`) / `0.082 ms` (`1.15×`) | **`0.067 ms` (1.42×)** | `4.34e-13` |
| `N = 6` | `0.243 ms` | `0.174 ms` (`1.40×`) / `0.207 ms` (`1.17×`) | **`0.156 ms` (1.56×)** | `7.26e-13` |
| `N = 8` | `0.497 ms` | `0.295 ms` (`1.69×`) / `0.339 ms` (`1.46×`) | **`0.235 ms` (2.11×)** | `1.07e-12` |
| `N = 12` | `1.666 ms` | `1.158 ms` (`1.44×`) / `1.332 ms` (`1.25×`) | **`0.968 ms` (1.72×)** | `1.85e-12` |

> **Hardware Scaling Note:** On RTX 3060 (`330 GB/s` DRAM, `217 GF/s` FP64), `batch = 65536, N = 6` (`34.6 MB`) has a hard physical DRAM floor of `0.105 ms`; `Direct cdf64` (`0.156 ms`) already reaches **67% of peak DRAM bandwidth** with **zero FP64 instructions**. On 1:64 FP64 GPUs with lower native FP64 throughput relative to DRAM bandwidth, the exact same zero-FP64 kernel achieves **~3×–6×** speedup over native FP64.

<details>
<summary>Condition number & extreme scaling stress test (N = 6, batch = 4096)</summary>

| Diagonal Shift | Input Scale | IR Steps | FP32-Only Rel Err | Native FP64 | `MixedFp32Fp64` | `MixedFp32DoubleFloat` |
|---:|---:|---:|---:|---:|---:|---:|
| `1.0e+00` | `1.0` | `2` | `1.83e-07` | `3.91e-16` | `3.00e-16` | `1.23e-14` |
| `1.0e-03` | `1.0` | `2` | `8.47e-05` | `2.10e-13` | `1.42e-12` | `7.49e-12` |
| `1.0e-05` | `1.0` | `4` | `8.21e-03` | `2.07e-11` | `2.27e-10` | `7.28e-10` |
| `1.0e-02` | `1.0e-40` | `2` | `8.84e-06` | `2.02e-14` | `1.92e-14` | `7.59e-13` |

</details>

---

## Building, Installing & Testing

### 1. CUDA GPU Build (Hardware Auto-Detection)

CUDA is auto-detected and automatically compiles for the **native host GPU** (`CMAKE_CUDA_ARCHITECTURES="native"` on CMake ≥ 3.24, or `"all-major"` on older CMake):

```bash
git clone git@github.com:omcal/gpu-fp64-all-you-need.git
cd gpu-fp64-all-you-need

cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DOZAKI_ENABLE_CUDA=ON
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

Run individual GPU benchmark & accuracy suites:

```bash
./build-cuda/test_cuda_signal_ops       # 1D/Batched/2D Prefix-Sum, 1D/2D Moving Avg w/ Guard, 1D/2D Stencils
./build-cuda/test_cuda_signal_2d_sweep  # 44-shape x 6-window 2D Moving Avg & Prefix-Sum sweep (1216 checks)
./build-cuda/test_cuda_emulation        # df64/cdf64 FMA throughput + Batched Hermitian Solver (incl. Direct cdf64)
./build-cuda/test_cuda_dgemm            # Combinatorial INT8 RNS-CRT DGEMM + Newton-Schulz Inverse
```

To cross-compile or target specific SM architectures explicitly (e.g., **Blackwell `sm_100+`**):

```bash
cmake -S . -B build-bw -DCMAKE_BUILD_TYPE=Release -DOZAKI_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="86;89;90;100;120"
```

### 2. Portable C++17 CPU Reference Build (macOS / Linux, no GPU required)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 3. Installing & Consuming as a CMake Package

```bash
cmake --install build-cuda --prefix /usr/local
```

In your downstream `CMakeLists.txt`:

```cmake
# Option A: find_package (after install)
find_package(ozaki REQUIRED)
target_link_libraries(my_app PRIVATE ozaki::ozaki)

# Option B: add_subdirectory
add_subdirectory(third_party/gpu-fp64-all-you-need)
target_link_libraries(my_app PRIVATE ozaki::ozaki)
```

---

## GPU Usage Examples

> **CUDA 13 + CUB/Thrust Note:** Avoid `using namespace ozaki;` inside `.cu` files that include `<cub/cub.cuh>` or `<thrust/...>` to prevent `::cuda` vs `ozaki::cuda` ambiguity. Use qualified `ozaki::cuda::...` calls.

### 1. GPU 1D / Batched / 2D Prefix-Sum & Moving Average with Guard Exclusion (`Exact128`)

```cpp
#include <ozaki/signal_ops.hpp>

ozaki::cuda::SignalWorkspace ws; // Reused across frames (zero per-call allocation)

// 1D spike-immune Exact128 prefix-sum (inclusive or exclusive)
ozaki::cuda::prefix_sum_1d(
    d_in, d_out, N, /*inclusive=*/true,
    ozaki::ScanAccuracy::Exact128, &ws, stream);

// Batched 1D spike-immune Exact128 prefix-sum (B rows x L elements)
ozaki::cuda::batched_prefix_sum(
    d_in, d_out, B, L, /*inclusive=*/true,
    ozaki::ScanAccuracy::Exact128, &ws, stream);

// Batched 1D centered moving average (window 2*R+1, excluding inner 2*G+1 guard cells)
ozaki::cuda::moving_average_1d(
    d_in, d_out, B, L, /*radius=*/64, /*guard_radius=*/8,
    /*causal=*/false, ozaki::BoundaryMode::ZeroPad,
    ozaki::ScanAccuracy::Exact128, &ws, stream);

// Batched 2D inclusive prefix-sum (Summed-Area Table on B contiguous H x W planes)
ozaki::cuda::batched_prefix_sum_2d(
    d_in, d_sat, B, H, W,
    ozaki::ScanAccuracy::Exact128, &ws, stream);

// Batched 2D moving average with 2D guard box exclusion (O(1)/cell via Exact128 2D SAT)
// guard_y/guard_x: (-1,-1)=none, (0,0)=exclude 1x1 center cell, (gy,gx)=exclude (2*gy+1)x(2*gx+1) box
ozaki::cuda::moving_average_2d(
    d_in, d_out, B, H, W,
    /*radius_y=*/7, /*radius_x=*/7,
    /*guard_y=*/1,  /*guard_x=*/1,
    ozaki::BoundaryMode::ZeroPad,
    ozaki::ScanAccuracy::Exact128, &ws, stream);
```

### 2. Drop-In Replacement for `cublasDgemm` ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693) INT8 Engine)

```cpp
// Option A: Zero-edit macro swap
#include <cublas_v2.h>
#define OZAKI_REPLACE_CUBLAS_DGEMM
#include <ozaki/cublas_dropin.hpp>

cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc);

// Option B: Persistent RAII handle with pre-allocated workspace (zero malloc on hot path)
ozaki::cuda::CudaEngineOptions opt;
opt.format = ozaki::Format::INT8;     // Exact INT32 Tensor Core IMMA on sm_72+
opt.extra_bits_d = 0;                 // Set 16 for 69-bit lossless mode on skewed rows
opt.native_fallback_flops_threshold = 64ULL * 64 * 64;

ozaki::cuda::CublasDropinHandle oz(opt);
oz.set_stream(stream);
oz.engine().reserve_workspace(4096, 4096, 4096);
oz.dgemm(CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc);
```

### 3. GPU 1D / 2D FP64-Emulated Stencils

```cpp
#include <ozaki/signal_ops.hpp>

// StencilMode::DoubleFloat (~1e-14, fastest) or StencilMode::Int32Emulated (~4e-16)
ozaki::cuda::stencil_2d(
    d_in, d_out, H, W, h_weights, kH, kW,
    ozaki::BoundaryMode::ZeroPad,
    ozaki::StencilMode::DoubleFloat, &ws, stream);
```

### 4. Custom Zero-FP64 CUDA Kernels (`df64` / `cdf64`) + Direct Batched Hermitian Solver

```cpp
#include <ozaki/double_float.hpp>
#include <ozaki/small_solver.hpp>

// Stage 1: Accumulate complex inner loops directly into cdf64 (zero FP64 pipe usage!)
__global__ void my_accum_kernel(const ozaki::Complex64* x, ozaki::cdf64* d_A_df64, ...) {
    float rh = 0.0f, rl = 0.0f, ih = 0.0f, il = 0.0f;
    for (int k = 0; k < K; ++k) {
        ozaki::cdf_conj_fma_unnorm(a_k, b_k, rh, rl, ih, il);
    }
    d_A_df64[idx] = ozaki::cdf64(ozaki::df_renorm(rh, rl), ozaki::df_renorm(ih, il));
}

// Stage 2A: Zero-conversion solve directly from cdf64 buffers (fastest!)
ozaki::cuda::batched_hermitian_solve_df64(
    d_A_df64, d_rhs_df64, d_x, batch, /*n=*/6,
    /*refinement_steps=*/2, /*diag_load=*/1e-3,
    ozaki::BatchLayout::BatchStrided, stream);

// Stage 2B: Drop-in solve directly from Complex64 (cuDoubleComplex-compatible) buffers:
ozaki::cuda::batched_hermitian_solve(
    d_A, d_rhs, d_x, batch, /*n=*/6,
    ozaki::HermitianSolverMode::MixedFp32DoubleFloat,
    /*refinement_steps=*/2, /*diag_load=*/1e-3,
    ozaki::BatchLayout::BatchStrided, stream);
```

---

## Paper Implementation Coverage ([arXiv:2609.37693](https://arxiv.org/pdf/2609.37693))

For the dense DGEMM module, this repository implements the full combinatorial optimization and certification framework of Mazumder, Calotoiu, and Hoefler (2026) — generalizing classic fixed modular schemes (such as Ozaki-II) into an exact search and lower-bound framework verified in unit tests (`test_optimizer`, `test_certifier`, `test_crt`, `test_engine`, `test_cuda_dgemm`):

- **Exact 5-Step Combinatorial Scheme Optimizer (Section III-E & IV):** Jointly optimizes pairwise-coprime moduli $\mathcal{M}$, base $b_m$, limb counts (1–3 limbs), and multiplication forms (one-limb, Schoolbook per-group/per-GEMM with $m \mid b^g$ shortcut and asymmetric limb radii, Toom-2, Toom-3, all 4 Subset-3 variants, and searched table forms). Reproduces all **Paper Table I** GEMM counts:
  - `INT8`: **16 / 16 / 16 / 18** GEMMs at $K = 2^{12}, 2^{14}, 2^{16}, 2^{18}$ ($K_{\max} = 151\,647$ with moduli $\le 239$)
  - `E4M3` / `E2M3` (FP8 / FP6): **29 / 30 / 35 / 49** GEMMs
  - `E2M1` (FP4): **58 / 59 / 61 / 62** GEMMs
  - `INT4`: **49 / 50 / 51 / 52** GEMMs
- **Lower-Bound Certifier (Section III-F):** Implements the search-free counting bound, information-theoretic $|S \cdot S|$ decoder bound, prime span bound $2 N_S(p) - 1$, rank-2 prime-power pigeonhole bound, and domain certificate verifier.
- **5-Phase CUDA Execution Pipeline (Section V):** `Scale` → `Reduce` (2-step 32-bit Barrett; zero-table INT8 two's complement fast path) → `cuBLASLt` INT8 Tensor Core GEMMs (`CUBLAS_COMPUTE_32I`) with automatic/explicit $K_t$ slabbing → `Epilogue` ($R \triangleright C$ / $C \triangleright R$) → `Reconstruct` (exact 320-bit 5-limb CRT up to 256-bit $P_{\mathcal{M}}$ with approximate quotient + exact fallback and single tie-to-even FP64 rounding).
- **Extended $53 + d$ Lossless Mode (Section VIII-C/E, Example 5):** Eliminates shared-exponent truncation loss on skewed-row matrices (verified bit-exact `rel_err = 0.0` at `extra_bits_d = 16`).

---

## References & Citation

1. **Combinatorial Low-Precision DGEMM Optimization & Certification (Primary Paper Implemented):**  
   Pratyai Mazumder, Alexandru Calotoiu, Torsten Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"*, ETH Zurich, Sep. 2026.  
   [arXiv:2609.37693](https://arxiv.org/abs/2609.37693) · [PDF](https://arxiv.org/pdf/2609.37693)
2. **Double-Word (Double-Float) Error-Free Transformations:**  
   M. Joldes, J.-M. Muller, V. Popescu, *"Tight and Rigorous Error Bounds for Basic Building Blocks of Double-Word Arithmetic"*, ACM Transactions on Mathematical Software (TOMS), Vol. 44, No. 2, Article 15, 2017.
3. **Mixed-Precision Iterative Refinement:**  
   E. Carson, N. J. Higham, *"A New Analysis of Iterative Refinement and Its Application to Accurate Solution of Ill-Conditioned Sparse Linear Systems"*, SIAM J. Sci. Comput., 39(6), 2017.

```bibtex
@article{mazumder2026fp64,
  title   = {FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have},
  author  = {Mazumder, Pratyai and Calotoiu, Alexandru and Hoefler, Torsten},
  journal = {arXiv preprint arXiv:2609.37693},
  year    = {2026},
  url     = {https://arxiv.org/pdf/2609.37693}
}
```

## License

MIT License — see [LICENSE](LICENSE).
