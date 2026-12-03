# AGENTS.md — Quick Operating Rules for Coding Agents

Read [AGENT_GUIDE.md](AGENT_GUIDE.md) before modifying or integrating this library (`ozaki::ozaki`, `gpu-fp64-all-you-need`).

## Non-Negotiable Rules

1. **100% GPU Execution on Hot Paths:** Call `ozaki::cuda::*` with CUDA device pointers, an explicit `cudaStream_t`, and reusable workspaces (`CudaEngine` / `SignalWorkspace`). Never call CPU reference `ozaki::*` functions inside GPU hot paths.
2. **Pick the Right Method (5 Distinct Techniques):**
   - **1D / Batched / 2D Prefix-Sum & Guard-Box Moving Average:** `<ozaki/signal_ops.hpp>` (`Exact128` shared-exponent 128-bit integer scans / 2D SAT — *not* modular RNS / Ozaki-II).
   - **Large Dense DGEMM / Matrix Inverse ($M,N,K \ge 512$):** `<ozaki/cublas_dropin.hpp>` (Combinatorial RNS-CRT INT8 Tensor Core engine from [arXiv:2609.37693](https://arxiv.org/pdf/2609.37693)).
   - **1D / 2D Weighted Stencils:** `<ozaki/signal_ops.hpp>` (`DoubleFloat` ~1e-14 or `Int32Emulated` 2-limb Karatsuba ~4e-16).
   - **Custom FP64 Inner Loops:** `<ozaki/double_float.hpp>` (`df64` / `cdf64`, Joldes–Muller–Popescu 2017 FP32 EFT).
   - **Batched Small Complex Hermitian Linear Solves ($N \le 32$):** `<ozaki/small_solver.hpp>` (`batched_hermitian_solve` / direct zero-conversion `batched_hermitian_solve_df64`, Carson–Higham 2017 FP32 `LDL^H` + zero-FP64 `cdf64` IR).
3. **Check Roofline Before Emulating (1:64 FP64 GPUs, Ridge ≈ 0.5 FP64 FLOP/byte):**
   - If a kernel is strictly **memory-bound** (`< 0.5 FP64 FLOP/byte`), replacing `double` with 8-byte `df64` alone will not beat DRAM bandwidth — **fuse** producer/consumer kernels to cut global memory round-trips and use `BatchLayout::BatchStrided` (SoA).
   - If a kernel is **FP64-ALU-bound** (`> 0.5 FP64 FLOP/byte`), apply the matching zero-FP64 / INT8 / EFT primitive above.
4. **CUDA 13 / Compiler Pitfalls:**
   - Never write `using namespace ozaki;` in `.cu` files that include CUB or Thrust (`::cuda` vs `ozaki::cuda` collision).
   - Do not enable `--use_fast_math` on translation units using `<ozaki/double_float.hpp>`.
   - Avoid `ldexp()` inside Ampere device kernels (causes heavy FP64 calls and register spills).
5. **Verify Changes:**
   - Portable CPU tests: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure`
   - CUDA GPU tests (auto-detects native host GPU): `cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DOZAKI_ENABLE_CUDA=ON && cmake --build build-cuda -j && ctest --test-dir build-cuda --output-on-failure`

Full API signatures, condition-number tuning, copy-paste CUDA recipes, and repository map live in [AGENT_GUIDE.md](AGENT_GUIDE.md).
