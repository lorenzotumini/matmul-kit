# 6. Putting It All Together: Combined Kernels vs. BLAS Libraries

Each earlier kernel isolated **one** idea at a time—cache blocking, packing, OpenMP, SIMD, register tiling, coalescing, or prefetching. Real-world matrix multiplication puts **all of them** together in a single pipeline, and adjusts the tile geometry depending on the matrix size.

This guide explains how the `combined` kernels on CPU, CUDA, and OpenCL assemble those pieces, and compares them against production BLAS libraries (`OpenBLAS`, `cuBLAS`, `CLBlast`).

---

## 1. Combined CPU (`combined.c`, `combined_direct.c`, `combined_packed.c`)

[`kernels/cpu/combined.c`](../kernels/cpu/combined.c) is a runtime dispatcher (`cpu_combined`) that picks among three strategies based on CPU capabilities and matrix size:

1. **Large matrices on AVX-512 CPUs -> `matmul_cpu_packed`** (`m >= 128`, `n >= 32`, `m * n * k >= 8M`, `matmul_has_avx512()`):
   Uses the full **GotoBLAS / BLIS** style 5-loop + packing architecture in [`kernels/cpu/combined_packed.c`](../kernels/cpu/combined_packed.c):
   - **Cache tiles**: `MC = 32, NC = 256, KC = 256`.
   - **Shared `B` packing**: One thread (`#pragma omp single`) packs a `KC × NC` (`256 × 256`, 256 KiB) panel of `B` into `packed_b` in micro-panels of width `NR = 32`. All threads then read from `packed_b` in L2/L3 cache.
   - **Private `A` packing**: Each OpenMP thread packs its own `MC × KC` (`32 × 256`, 32 KiB) panel of `A` into `packed_a` in micro-panels of height `MR = 8`.
   - **AVX-512 `8 × 32` micro-kernel (`kernel_8x32`)**: Holds `16` `__m512` accumulators (`left[8]`, `right[8]`) in `zmm` registers. Because `pack_a` and `pack_b` zero-pad partial edges, the inner `p` loop has **zero branches**; only the final store to `C` uses AVX-512 bitmasks (`__mmask16`, `_mm512_mask_storeu_ps`) to stay within `n`.

2. **CPUs with AVX2/FMA (or smaller matrices) -> `matmul_cpu_direct`**:
   [`kernels/cpu/combined_direct.c`](../kernels/cpu/combined_direct.c) skips packing overhead and operates directly on the input arrays:
   - Uses `kernel_4x16` (`MR = 4, NR = 16`, 8 `__m256` accumulators) with an `accumulate` flag so multiple `KC = 256` depth blocks can add into the same `C` tile.
   - For small matrices (`m * n * k < 8M`), it skips OpenMP thread-team setup and runs serially on one core. For large matrices, it enables `MC = 64, NC = 128` cache tiles across OpenMP threads.

3. **Portable fallback -> `blocked`**:
   On CPUs without FMA (e.g., older x86 or ARM64 builds), it falls back to [`blocked.c`](../kernels/cpu/blocked.c).

---

## 2. Combined GPU (`cuda/combined.cu` & `opencl/combined.cl`)

Both [`kernels/cuda/combined.cu`](../kernels/cuda/combined.cu) and [`kernels/opencl/combined.cl`](../kernels/opencl/combined.cl) combine **every** GPU technique from Sections 4 and 5:

1. **Larger 2D register tiles per thread**:
   Instead of `2 × 2` (`4` accumulators per thread), each thread holds a `TM × TN` (CUDA) or `RM × RN` (OpenCL) grid of accumulators in registers:
   - **CUDA** (`dim3 block(32, 8)` = 256 threads, `BK = 16`):
     - `combined_kernel<32, 64>` -> `TM = 4, TN = 2` (8 registers/thread, `32 × 64` output tile)
     - `combined_kernel<64, 64>` -> `TM = 8, TN = 2` (16 registers/thread, `64 × 64` output tile)
     - `combined_kernel<128, 128>` -> `TM = 16, TN = 4` (64 registers/thread, `128 × 128` output tile)
   - **OpenCL** (`WX = 16, WY = 8` = 128 work-items, `BK = 16`):
     - `COMBINED_32` (`RM = 4, RN = 4`) -> `32 × 64` output tile (16 registers/item)
     - `COMBINED_64` (`RM = 8, RN = 4`) -> `64 × 64` output tile (32 registers/item)

2. **Warp-coalesced column mapping**:
   Notice how columns are assigned in both kernels:
   - CUDA: `col = col0 + lane + j * 32` (32 threads in a warp write 32 consecutive columns).
   - OpenCL: `col = col0 + x + j * WX` (adjacent `x` work-items write consecutive columns).

3. **Register prefetching + `#pragma unroll`**:
   Both kernels prefetch the next `BK = 16` tile into `next_a[]` and `next_b[]` registers while computing the current tile from shared/local memory, and unroll the inner `BK` and `TM × TN` loops so array indices resolve to fixed registers at compile time.

4. **Shape-based dispatch**:
   If a matrix is too small to fill the GPU with `64 × 64` or `128 × 128` blocks (e.g., `m < 32` or `n < 32`), `strategy()` (CUDA) and `combined_variant()` (OpenCL) fall back to the lighter `tile` or `register_tile` kernels so cores aren't left idle.

---

## 3. Comparing Against BLAS Libraries (`OpenBLAS`, `cuBLAS`, `CLBlast`)

The benchmark suite includes three production libraries as reference targets:
- **CPU**: [`kernels/cpu/openblas.c`](../kernels/cpu/openblas.c) (`cblas_sgemm`)
- **CUDA**: [`kernels/cuda/cublas.c`](../kernels/cuda/cublas.c) (`cublasSgemm`)
- **OpenCL**: [`kernels/opencl/clblast.c`](../kernels/opencl/clblast.c) (`CLBlastSgemm`)

*(Side note on `cublas.c`: cuBLAS expects column-major matrices, whereas this repo stores matrices row-major. Instead of copying and transposing bytes, `cublas.c` uses the identity $(A B)^T = B^T A^T$ and passes `b` first and `a` second with swapped `m` and `n`! It also sets `CUBLAS_PEDANTIC_MATH` so cuBLAS uses standard FP32 arithmetic rather than Tensor Cores, keeping the comparison apples-to-apples with our FP32 kernels.)*

### Why Production Libraries Can Still Be Faster

Our `combined` kernels get surprisingly close to BLAS performance, especially at medium-to-large sizes, using readable C/CUDA/OpenCL. Production libraries squeeze out the remaining gap using hardware-specific engineering:

- **Hand-tuned assembly / SASS**: OpenBLAS writes its inner micro-kernels in raw assembly (`x86_64`, `ARM64`) to control instruction scheduling and avoid compiler register spills. cuBLAS uses NVIDIA's internal SASS micro-kernels tuned per GPU generation.
- **Vectorized global loads (`float4` / `LDG.E.128`)**: Loading 128 bits (4 floats) per thread per instruction reduces instruction count and improves memory controller efficiency on GPUs.
- **Double-buffered shared memory & bank-conflict padding**: Using two shared-memory buffers (`__shared__ float tile[2][...]`) or padding shared rows (`[BK][BN + 4]`) eliminates shared-memory bank conflicts and removes one of the two barriers per `K` step.
- **Hardware-specific autotuning**: CLBlast and OpenBLAS tune tile sizes (`MC`, `NC`, `KC`, `BM`, `BN`, `BK`, `TM`, `TN`) to the exact cache sizes, register file size, and memory bandwidth of each specific CPU or GPU model.

---

**Back to:** [Documentation Index](README.md)
