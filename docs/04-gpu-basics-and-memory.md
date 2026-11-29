# 4. Introduction to GPU Computing: Threads, Grids, and Memory Coalescing (CUDA & OpenCL)

A CPU is designed to make a **few** threads run as fast as possible: it spends most of its silicon on branch predictors, out-of-order execution, and large L1/L2/L3 caches to hide memory latency.

A GPU makes the opposite trade-off. It spends most of its silicon on **thousands of simple arithmetic units** and hides memory latency by keeping **tens of thousands of threads** in flight at once. When one group of threads stalls waiting for VRAM (global memory), the GPU hardware instantly switches to another ready group with zero context-switch overhead.

This repository implements the same GPU concepts in both **CUDA** (for NVIDIA GPUs) and **OpenCL** (for Intel integrated graphics and portable GPUs). Because the underlying hardware model is nearly identical, this guide covers both together.

---

## The GPU Execution Model (CUDA vs. OpenCL)

Instead of writing a `for (row)` and `for (col)` loop, on a GPU you write a **kernel** function that describes the work of **one thread**, and then launch a 2D **grid** of threads covering the `M × N` output matrix.

Threads are grouped into 2D **blocks** (e.g., `16 × 16 = 256` threads). Threads in the same block run on the same compute core (SM in NVIDIA terminology, Subslice/Xe-core in Intel terminology) and can share a fast, tiny on-chip scratchpad memory.

| Concept | CUDA | OpenCL |
| --- | --- | --- |
| Single thread | Thread | Work-item |
| Group of cooperating threads | Thread Block | Work-group |
| Entire launch | Grid | NDRange |
| Block dimensions | `blockDim.x`, `blockDim.y` | `get_local_size(0)`, `get_local_size(1)` |
| Thread index inside block | `threadIdx.x`, `threadIdx.y` | `get_local_id(0)`, `get_local_id(1)` |
| Block index inside grid | `blockIdx.x`, `blockIdx.y` | `get_group_id(0)`, `get_group_id(1)` |
| Global thread index | `blockIdx.x * blockDim.x + threadIdx.x` | `get_global_id(0)` |
| Off-chip VRAM | Global memory (default pointer) | `__global` |
| On-chip scratchpad | `__shared__` | `__local` |
| Block-wide barrier | `__syncthreads()` | `barrier(CLK_LOCAL_MEM_FENCE)` |

*(Important convention: **`x` / dimension `0` is the horizontal (column) axis**, and **`y` / dimension `1` is the vertical (row) axis**! We will see why this matters for memory coalescing in a moment.)*

---

## 1. The Naive GPU Kernel: `direct`

In [`kernels/cuda/direct.cu`](../kernels/cuda/direct.cu) and [`kernels/opencl/direct.cl`](../kernels/opencl/direct.cl), each thread computes **one** output element `C[row, col]` by running the full dot product over `K`:

```c
// kernels/cuda/direct.cu
__global__ void direct(Shape s, const float *a, const float *b, float *c) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= s.m || col >= s.n) {
        return;
    }
    float sum = 0;
    for (int p = 0; p < s.k; ++p) {
        sum += a[row * s.k + p] * b[p * s.n + col];
    }
    c[row * s.n + col] = sum;
}
```

```c
// kernels/opencl/direct.cl
__kernel void direct(int m, int n, int k, __global const float *a, __global const float *b,
                     __global float *c) {
    int row = get_global_id(1), col = get_global_id(0);
    if (row >= m || col >= n) {
        return;
    }
    float sum = 0;
    for (int p = 0; p < k; ++p) {
        sum += a[row * k + p] * b[p * n + col];
    }
    c[row * n + col] = sum;
}
```

Notice the bounds check `if (row >= m || col >= n) return;`: because the grid is launched in multiples of `16 × 16` blocks, edge blocks overhang the matrix whenever `M` or `N` is not divisible by 16.

### Why `direct` Is Slow

Each thread does `2K` FLOPs (one multiply + one add per `p`) and reads `2K` floats (`8K` bytes) from **global VRAM**. That is `0.25 FLOPs/byte`. Even a fast GPU has ~20–40× more compute FLOP/s than VRAM bandwidth, so `direct` leaves ~95% of the GPU's arithmetic units idle waiting on VRAM!

---

## 2. Memory Coalescing (`coalesced.cu`)

Before we fix the VRAM traffic with on-chip tiling, there is a fundamental GPU memory rule you need to know: **memory coalescing**.

A GPU does not execute threads one by one—it executes a group of 32 threads (called a **warp** in CUDA; Intel/OpenCL uses **subgroups** of 8, 16, or 32) in lockstep on the same instruction. When a warp executes a global load or store:
- If the 32 threads access **32 consecutive floats** in memory (stride `1`, e.g., `col, col+1, ..., col+31`), the hardware **coalesces** all 32 requests into a single 128-byte cache-line transaction.
- If the 32 threads access addresses with **stride 2 or more** (or down a column with stride `N`), the hardware has to issue multiple separate memory transactions, wasting bandwidth.

That is why `x` (`threadIdx.x` / `get_local_id(0)`) is always mapped to `col` (the contiguous dimension in row-major memory) and `y` (`threadIdx.y` / `get_local_id(1)`) is mapped to `row`!

### Seeing Coalescing in Action: `register_tile.cu` vs. `coalesced.cu`

In [`kernels/cuda/register_tile.cu`](../kernels/cuda/register_tile.cu) (which we'll study in detail in [Section 5](05-gpu-tiling-and-prefetching.md)), each thread computes a `2 × 2` patch of outputs:

```c
// register_tile.cu: adjacent threads (tx, tx+1) are 2 columns apart!
const size_t local_col = tx * 2;
// Thread 0 writes cols 0, 1; Thread 1 writes cols 2, 3; ...
c[row * n + col]     = sum00;
c[row * n + col + 1] = sum01;
```

When the 16 threads in a row (`tx = 0..15`) store `sum00`, their writes land at `col = 0, 2, 4, ..., 30`—stride 2, skipping every odd column, and then a second store hits `col = 1, 3, 5, ..., 31`.

[`kernels/cuda/coalesced.cu`](../kernels/cuda/coalesced.cu) keeps the exact same `32 × 32` output tile and `16 × 16` thread block, but remaps each thread's `2 × 2` outputs by spacing them `16` elements apart (`CUDA_TILE = 16`):

```c
// kernels/cuda/coalesced.cu
const size_t local_row0 = ty, local_row1 = ty + CUDA_TILE;
const size_t local_col0 = tx, local_col1 = tx + CUDA_TILE;
...
// Thread 0 writes col 0, Thread 1 writes col 1, ..., Thread 15 writes col 15!
if (row0 < m && col0 < n) c[row0 * n + col0] = sum00;
if (row0 < m && col1 < n) c[row0 * n + col1] = sum01;
if (row1 < m && col0 < n) c[row1 * n + col0] = sum10;
if (row1 < m && col1 < n) c[row1 * n + col1] = sum11;
```

Now all 16 threads in a row write `col0 = col_base + 0..15` in one contiguous, coalesced burst, and then `col1 = col_base + 16..31` in a second coalesced burst!

*(Note: In [`combined.cu`](../kernels/cuda/combined.cu) and [`combined.cl`](../kernels/opencl/combined.cl), this idea is extended to full warp width: `col = col0 + lane + j * 32`.)*

---

**Next:** [5. GPU Shared Memory, Register Tiling, and Prefetching (CUDA & OpenCL)](05-gpu-tiling-and-prefetching.md)
