# Matrix Multiplication Optimization Guide

This guide walks step by step from naive matrix multiplication to high-performance CPU, CUDA, and OpenCL kernels comparable to BLAS libraries. It assumes you are comfortable with C, computer architecture, caches, and linear algebra, and introduces parallel and GPU computing from scratch.

## Learning Path

| Part | Topics | Kernels Covered |
| --- | --- | --- |
| [1. Memory Order, Cache Blocking, and Packing](01-memory-order-and-cache.md) | Row-major layout, spatial & temporal locality, 3D cache tiling, panel packing | `dot_product.c`, `row_sweep.c`, `blocked.c`, `packed.c` |
| [2. Parallelizing Across CPU Cores](02-cpu-multithreading.md) | Lock-free output partitioning, OS threads, OpenMP, thread thresholds | `four_workers.c`, `openmp.c` |
| [3. SIMD and Register Tiling](03-simd-and-register-tiling.md) | Vector registers, FMA, compiler auto-vectorization & assembly, SSE/AVX/AVX-512, 2D register tiles | `simd_sse.c`, `simd_avx.c`, `simd_avx512.c`, `register_avx.c` |
| [4. GPU Basics and Memory Coalescing](04-gpu-basics-and-memory.md) | Latency hiding, threads/blocks/grids vs. work-items/work-groups, warps, coalesced access | `cuda/direct.cu`, `opencl/direct.cl`, `cuda/coalesced.cu` |
| [5. GPU Shared Memory, Register Tiling, and Prefetching](05-gpu-tiling-and-prefetching.md) | `__shared__` / `__local` tiling, barriers, 2D register tiles, register prefetching | `cuda/tile.cu`, `opencl/tile.cl`, `cuda/register_tile.cu`, `opencl/register_tile.cl`, `cuda/prefetch.cu` |
| [6. Combined Kernels vs. BLAS Libraries](06-combined-kernels-and-blas.md) | Multi-level CPU & GPU pipelines, runtime dispatch, `OpenBLAS` / `cuBLAS` / `CLBlast` | `cpu/combined*.c`, `cuda/combined.cu`, `opencl/combined.cl`, `openblas.c`, `cublas.c`, `clblast.c` |
