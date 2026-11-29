# 1. Memory Order, Cache Blocking, and Packing (CPU)

Before touching threads, vector instructions, or GPUs, the single biggest speedup in matrix multiplication comes from respecting how the CPU cache works. A modern CPU can multiply and add floating-point numbers far faster than it can fetch them from main memory (RAM). If your loops walk memory in the wrong order, the arithmetic units sit idle waiting for cache lines.

This guide walks through four single-threaded CPU kernels in [`kernels/cpu/`](../kernels/cpu/) that go from naive memory access to cache-friendly data layout:

1. `dot_product` — the textbook definition (`row -> col -> p`)
2. `row_sweep` — reordering loops for sequential memory access (`row -> p -> col`)
3. `blocked` — 3D cache tiling so working sets stay in L1/L2 cache
4. `packed` — copying a tile of `B` into a contiguous buffer to eliminate stride and TLB pressure

---

## Row-Major Memory Layout

In C, a matrix of shape `rows × cols` is stored **row-major**: element `(r, c)` lives at `base[r * cols + c]`.

- Moving **across a row** (`c -> c + 1`) advances by `1` float (4 bytes). Adjacent elements share the same 64-byte cache line (16 floats), and the hardware prefetcher easily predicts sequential streams.
- Moving **down a column** (`r -> r + 1`) jumps by `cols` floats (`4 * cols` bytes). For a `1024 × 1024` matrix, each step jumps 4 KiB—a new cache line (and often a new memory page) on every single read.

For $C = A \times B$ where $A$ is $M \times K$, $B$ is $K \times N$, and $C$ is $M \times N$, we want our innermost loop to step through memory with stride `1`.

---

## 1. The Naive Baseline: `dot_product`

The textbook definition computes one output element `C[row, col]` at a time by taking the dot product of row `row` of `A` and column `col` of `B`:

```c
// kernels/cpu/dot_product.c
for (int row = 0; row < s.m; ++row) {
    for (int col = 0; col < s.n; ++col) {
        float sum = 0;
        for (int p = 0; p < s.k; ++p) {
            sum += a[row * s.k + p] * b[p * s.n + col];
        }
        c[row * s.n + col] = sum;
    }
}
```

Look at the inner `p` loop:
- `a[row * s.k + p]` walks sequentially across row `row` of `A` (good).
- `b[p * s.n + col]` jumps by `s.n` floats on every iteration (bad!).

Every time `p` increments, the CPU fetches an entire 64-byte cache line from `B`, uses **one** 4-byte float out of it, and throws away or evicts the other 15 floats before `col` ever comes back around to use them (assuming `K * N` is larger than the cache). On top of that, `dot_product` cannot easily vectorize across `p` without a horizontal reduction at the end.

---

## 2. Loop Reordering: `row_sweep`

Nothing in $C[row, col] = \sum_{p=0}^{K-1} A[row, p] \cdot B[p, col]$ requires us to finish one `C[row, col]` before starting the next. Addition is associative (up to floating-point rounding), so we can swap the `col` and `p` loops:

```c
// kernels/cpu/row_sweep.c
for (int row = 0; row < s.m; ++row) {
    for (int col = 0; col < s.n; ++col) {
        c[row * s.n + col] = 0;
    }

    for (int p = 0; p < s.k; ++p) {
        float value = a[row * s.k + p];
        // Both inner-loop addresses advance by just one float.
        for (int col = 0; col < s.n; ++col) {
            c[row * s.n + col] += value * b[p * s.n + col];
        }
    }
}
```

What changed?
- `value = a[row * s.k + p]` is loaded **once** and held in a scalar register for the entire `col` loop.
- `b[p * s.n + col]` and `c[row * s.n + col]` both advance by `1` float per iteration.
- Every 64-byte cache line fetched from `B` or `C` has all 16 of its floats used immediately, and the compiler can even auto-vectorize the `col` loop (we will inspect that assembly in [Section 3](03-simd-and-register-tiling.md)).

### Why `row_sweep` Still Hits a Wall

`row_sweep` fixes **spatial locality** (using every float in a cache line), but for large matrices it still lacks **temporal locality** (reusing data already in cache before it gets evicted).

In `row_sweep`, the `p` loop sweeps across all `K` rows of `B` (`K * N` floats) to finish a single row of `C`. If `K = N = 1024`, matrix `B` is `4 MiB`. By the time `row = 0` finishes, the early rows of `B` have been evicted from L1 and L2 cache. When `row = 1` starts at `p = 0`, it has to fetch all of `B` from L3 or RAM all over again.

---

## 3. Cache Blocking (Tiling): `blocked`

Instead of sweeping all the way across `N` and `K` for a single row, we partition the matrices into `TILE_SIZE × TILE_SIZE` blocks (`TILE_SIZE = 128` in [`kernels/cpu/blocked.c`](../kernels/cpu/blocked.c)):

```c
// kernels/cpu/blocked.c
enum { TILE_SIZE = 128 };

for (size_t row0 = 0; row0 < m; row0 += TILE_SIZE) {
    size_t row_end = row0 + TILE_SIZE < m ? row0 + TILE_SIZE : m;
    for (size_t col0 = 0; col0 < n; col0 += TILE_SIZE) {
        size_t col_end = col0 + TILE_SIZE < n ? col0 + TILE_SIZE : n;
        for (size_t p0 = 0; p0 < k; p0 += TILE_SIZE) {
            size_t p_end = p0 + TILE_SIZE < k ? p0 + TILE_SIZE : k;

            for (size_t row = row0; row < row_end; ++row) {
                for (size_t p = p0; p < p_end; ++p) {
                    float a_val = a[row * k + p];
                    for (size_t col = col0; col < col_end; ++col) {
                        c[row * n + col] += a_val * b[p * n + col];
                    }
                }
            }
        }
    }
}
```

Think about the working set inside the `(row0, col0, p0)` triple:
- A `128 × 128` tile of `float`s is $128 \times 128 \times 4\text{ bytes} = 64\text{ KiB}$.
- Three tiles (`A`, `B`, `C`) total `192 KiB`, which comfortably fits inside a modern CPU's L2 cache (typically 256 KiB–1 MiB per core).
- Now, all 128 rows in the `A` tile reuse the **same** `128 × 128` tile of `B` while it is still hot in cache, and all `128` depth steps accumulate into the **same** `128 × 128` tile of `C`.

Notice also how edge cases are handled cleanly without extra branches inside the inner loop: `row_end`, `col_end`, and `p_end` simply clip to `m`, `n`, and `k`.

---

## 4. Packing: `packed`

If a `128 × 128` tile of `B` already fits in L2 cache, why does [`kernels/cpu/packed.c`](../kernels/cpu/packed.c) go to the trouble of copying it into a temporary array `float panel[TILE * TILE]`?

```c
// kernels/cpu/packed.c
float panel[TILE * TILE]; /* Bounded automatic workspace: 64 KiB. */
...
// Lay consecutive short rows of B side by side in the panel.
for (size_t p = p0; p < depth_end; ++p) {
    memcpy(panel + (p - p0) * width, b + p * n + col0, width * sizeof(float));
}

// Every output row in this tile reads the same compact panel.
for (size_t row = row0; row < row_end; ++row) {
    for (size_t p = p0; p < depth_end; ++p) {
        float a_value = a[row * k + p];
        const float *packed_row = panel + (p - p0) * width;
        for (size_t j = 0; j < width; ++j) {
            c[row * n + col0 + j] += a_value * packed_row[j];
        }
    }
}
```

Even though the `B` tile only contains `64 KiB` of useful data, in the original `B` matrix its 128 short rows are separated by `N * 4` bytes. For a large `N` (say `2048` or `4096`):
1. **TLB misses**: Each row of the tile can land on a different 4 KiB virtual memory page. Reading 128 rows touches 128 different pages, which can overflow the L1 Data TLB (often 64 entries).
2. **Cache set conflicts**: Power-of-two strides like `N = 2048` (`8 KiB` per row) map different rows of the tile to the **exact same** cache sets, causing conflict evictions even though the cache isn't full.

Copying the tile into `panel` (`64 KiB` contiguous on the stack) pays an $O(\text{TILE}^2)$ `memcpy` cost once, and in return all `128` rows of `A` ($O(\text{TILE}^3)$ work) stream through a contiguous, TLB-friendly, conflict-free buffer.

In the final [combined CPU kernel](06-combined-kernels-and-blas.md), packing goes one step further: it also rearranges `A` and `B` into the exact order the SIMD register micro-kernel consumes them, eliminating strided loads completely.

---

**Next:** [2. Parallelizing Across CPU Cores (Threads & OpenMP)](02-cpu-multithreading.md)
