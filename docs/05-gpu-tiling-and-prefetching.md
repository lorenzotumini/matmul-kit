# 5. GPU Shared Memory, Register Tiling, and Prefetching (CUDA & OpenCL)

In `direct`, every thread in a `16 × 16` block reads its own row of `A` and column of `B` straight from slow global VRAM. That means the 16 threads in the same row of the block all read the **exact same** row of `A` 16 separate times, and the 16 threads in the same column all read the **exact same** column of `B` 16 separate times!

This guide covers the three core GPU optimizations in [`kernels/cuda/`](../kernels/cuda/) and [`kernels/opencl/`](../kernels/opencl/) that eliminate redundant global memory traffic and hide memory latency:

1. **Shared / Local Memory Tiling** (`tile.cu`, `tile.cl`)
2. **2D Register Tiling** (`register_tile.cu`, `register_tile.cl`)
3. **Register Prefetching** (`prefetch.cu`)

---

## 1. Shared / Local Memory Tiling (`tile.cu`, `tile.cl`)

Every GPU compute unit has a small, programmer-managed on-chip SRAM (`__shared__` in CUDA, `__local` in OpenCL) that is roughly **10–100× faster** than global VRAM and shared by all threads in the same block.

In [`kernels/cuda/tile.cu`](../kernels/cuda/tile.cu) and [`kernels/opencl/tile.cl`](../kernels/opencl/tile.cl), a `16 × 16` block of 256 threads cooperates to load a `16 × 16` patch of `A` and a `16 × 16` patch of `B` into shared memory, multiply them, and repeat across `K` in steps of `16`:

```c
// kernels/cuda/tile.cu
__shared__ float a_tile[tile][tile], b_tile[tile][tile];
float sum = 0;

for (int p = 0; p < s.k; p += tile) {
    // Each thread brings one entry from each matrix into the shared patch.
    a_tile[y][x] = row < s.m && p + x < s.k ? a[row * s.k + p + x] : 0;
    b_tile[y][x] = p + y < s.k && col < s.n ? b[(p + y) * s.n + col] : 0;
    __syncthreads();

    // The row of A and column of B are now available to every neighbor.
    for (int i = 0; i < tile; ++i) {
        sum += a_tile[y][i] * b_tile[i][x];
    }

    // All readers must finish before any thread replaces its inputs.
    __syncthreads();
}
```

The OpenCL version in [`kernels/opencl/tile.cl`](../kernels/opencl/tile.cl) is line-for-line the same algorithm, just using OpenCL keywords (`__local` and `barrier(CLK_LOCAL_MEM_FENCE)` instead of `__shared__` and `__syncthreads()`).

### Three Crucial Details Here

1. **Two barriers per `p` step**:
   - The **first** barrier (`__syncthreads()` / `barrier(CLK_LOCAL_MEM_FENCE)`) guarantees every thread has finished writing its entry into `a_tile` and `b_tile` before *any* thread starts reading from them.
   - The **second** barrier at the bottom of the loop guarantees every thread has finished reading the current tile before the fastest warp loops around and overwrites `a_tile` / `b_tile` with the next `p` tile.
2. **No early `return`!**:
   In `direct`, out-of-bounds threads returned immediately. In `tile`, **all threads in the block must reach every barrier** (otherwise the hardware deadlocks waiting for threads that already exited). Instead of returning early, out-of-bounds threads load `0` into the shared tile and only skip the final write to `c[row * n + col]`.
3. **16× less global traffic**:
   Each `16 × 16` tile is loaded from global VRAM **once** (256 loads) and used for $16 \times 16 \times 16$ multiply-adds (`4096` operations)—a **16× reduction** in global memory reads!

---

## 2. 2D Register Tiling (`register_tile.cu`, `register_tile.cl`)

`tile` cuts global memory reads by 16×, but now the bottleneck shifts to **shared memory**: inside the `i` loop, every multiply-add (`a_tile[y][i] * b_tile[i][x]`) still performs 2 shared-memory loads (`1` from `a_tile`, `1` from `b_tile`).

Just like `register_avx.c` on the CPU, we can fix this by giving each thread a **2 × 2 tile of outputs** held in **4 registers** (`sum00, sum01, sum10, sum11`).
In [`kernels/cuda/register_tile.cu`](../kernels/cuda/register_tile.cu) and [`kernels/opencl/register_tile.cl`](../kernels/opencl/register_tile.cl):
- The thread block is still `16 × 16` (256 threads), and `K` still steps by `16`.
- Each block now computes a **`32 × 32` output tile** (`1024` outputs).
- Because `a_tile` (`32 × 16`) and `b_tile` (`16 × 32`) each have `512` elements while the block has `256` threads, each thread loads **2** elements of `A` and **2** elements of `B` per `K` tile.

Then, inside the inner `p` loop:

```c
// kernels/cuda/register_tile.cu (and identically in kernels/opencl/register_tile.cl)
for (size_t p = 0; p < CUDA_TILE; ++p) {
    // Two rows from A and two columns from B meet at the current depth.
    float a0 = a_tile[local_row + 0][p];
    float a1 = a_tile[local_row + 1][p];
    float b0 = b_tile[p][local_col + 0];
    float b1 = b_tile[p][local_col + 1];

    // Each A value feeds a pair of sums, and each B value serves both rows.
    sum00 += a0 * b0;
    sum01 += a0 * b1;
    sum10 += a1 * b0;
    sum11 += a1 * b1;
}
```

Look at the ratio:
- `4` shared-memory loads (`a0, a1, b0, b1`) feed **`4` multiply-adds** (8 FLOPs)—cutting shared-memory reads in **half** per FLOP, while also doubling the global-memory reuse from `16×` to `32×`!

---

## 3. Register Prefetching / Software Pipelining (`prefetch.cu`)

Even with `32 × 32` tiling, notice what happens at the top of each `p0` iteration in `register_tile`:
1. Issue global loads from VRAM -> wait for VRAM -> store into `a_tile` / `b_tile` -> `__syncthreads()`.
2. Compute on `a_tile` / `b_tile` -> `__syncthreads()`.

During step 1, the arithmetic units are waiting for global VRAM. During step 2, the global memory pipeline is idle.

[`kernels/cuda/prefetch.cu`](../kernels/cuda/prefetch.cu) overlaps them using **register prefetching** (without needing a second shared-memory buffer):

1. **Prime the pipeline** before the loop: load tile `p0 = 0` into `a_tile` / `b_tile` and `__syncthreads()`.
2. **Inside the `p0` loop**:
   - **First**, issue the global VRAM loads for the **next** tile (`next = p0 + 16`) into **private registers** `next_a[2]` and `next_b[2]`. Because `next_a` and `next_b` are registers, this does *not* overwrite `a_tile` or `b_tile`, so we don't need a barrier yet!
   - **Second**, immediately compute the **current** tile from `a_tile` / `b_tile`. While the GPU executes those `16 × 4 = 64` FMAs, the global loads for `next_a` / `next_b` are in flight in the background!
   - **Third**, `__syncthreads()` so all threads finish reading the current shared tile, then write `next_a` / `next_b` into `a_tile` / `b_tile`, and `__syncthreads()` again so the next iteration can read them.

```c
// kernels/cuda/prefetch.cu
if (next < k) {
    // Load NEXT tile from global VRAM into private registers
    ...
    next_a[half] = ...;
    next_b[half] = ...;
}

// Compute CURRENT tile from shared memory while global loads are in flight!
for (size_t p = 0; p < CUDA_TILE; ++p) {
    ...
}
__syncthreads();

if (next < k) {
    // Publish prefetched registers into shared memory for the next iteration
    ...
    a_tile[ar][tx] = next_a[half];
    b_tile[ty][bc] = next_b[half];
    __syncthreads();
}
```

Notice the comment in `prefetch.cu` on `if (next < k)`: because `next` and `k` are identical for every thread in the block (**uniform condition**), either *all* threads enter the `if` and hit `__syncthreads()`, or *none* of them do—keeping barriers safe from deadlock.

---

**Next:** [6. Putting It All Together: Combined Kernels vs. BLAS Libraries](06-combined-kernels-and-blas.md)
