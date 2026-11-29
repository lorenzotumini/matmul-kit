# 2. Parallelizing Across CPU Cores (Threads & OpenMP)

All four kernels in [Section 1](01-memory-order-and-cache.md) run on **one** CPU core. Modern processors have 4, 8, 16, or more cores, each with its own L1/L2 cache and execution units. To use them, we need to split the work across multiple threads.

If you have never written parallel code before, matrix multiplication is the ideal place to start because of one crucial property: **the outputs are completely independent**.

---

## Why Matrix Multiplication Needs No Locks

When we compute $C = A \times B$:
- Matrices `A` and `B` are **read-only**. Any number of threads can read from `A` and `B` at the same time without interfering with each other.
- Each element `C[row, col]` is the sum of products for that specific `(row, col)` pair.

If we give Thread 0 rows `0..255` of `C`, Thread 1 rows `256..511`, and so on, **no two threads ever write to the same memory address**. There are no race conditions, no mutexes, and no atomic operations required.

*(Note: You should also avoid **false sharing**, where two threads write to different floats that happen to sit on the same 64-byte cache line, causing the cores to bounce ownership of that cache line back and forth. Assigning whole rows—or multi-row tiles—to each thread keeps each worker's writes in separate cache lines.)*

---

## 1. Manual OS Threads: `four_workers`

The kernel [`kernels/cpu/four_workers.c`](../kernels/cpu/four_workers.c) partitions `C` into four horizontal bands of rows and runs each band on its own OS thread via `run_four_threads`:

```c
// kernels/cpu/four_workers.c
static void multiply_band(int worker, void *context) {
    const Job *job = context;
    Shape s = job->shape;
    int first = s.m * worker / 4;
    int end = s.m * (worker + 1) / 4;

    // The band starts at its own first row in A and C. All workers read all of B.
    Shape band = {end - first, s.n, s.k};
    row_sweep(band, job->a + first * s.k, job->b, job->c + first * s.n);
}

void four_workers(Shape s, const float *a, const float *b, float *c) {
    Job job = {s, a, b, c};
    run_four_threads(multiply_band, &job);
}
```

Notice how clean the slice arithmetic is:
- Worker `w` owns rows `[first, end)` of `A` and `C`, so its pointers are simply `a + first * s.k` and `c + first * s.n`.
- Every worker passes the full `job->b`, because every row of `C` needs all of `B`.
- Each worker reuses the exact same `row_sweep` function from Section 1.

### Limitations of Hardcoded Threads

1. **Fixed core count**: Hardcoding `4` leaves cores idle on an 8- or 16-core machine, and oversubscribes a 2-core machine.
2. **Thread creation overhead**: Spawning and joining OS threads takes microseconds. For small matrices (e.g. `32 × 32`), thread startup costs more time than the entire multiplication.

---

## 2. Work-Sharing with OpenMP: `openmp`

OpenMP solves both problems with a single compiler pragma. The compiler and runtime manage a persistent **thread pool** sized to the machine's available cores:

```c
// kernels/cpu/openmp.c
void openmp(Shape s, const float *a, const float *b, float *c) {
    Shape one_row = {1, s.n, s.k};

#pragma omp parallel for schedule(static)
    for (int row = 0; row < s.m; ++row) {
        row_sweep(one_row, a + row * s.k, b, c + row * s.n);
    }
}
```

How this works:
- `#pragma omp parallel for` forks (or wakes up) the OpenMP thread team and splits the `0..s.m` iterations across the threads.
- `schedule(static)` divides the `s.m` rows into contiguous chunks (one chunk per thread) at loop entry with minimal scheduling overhead, because every row takes the same amount of work.
- Just like `four_workers`, every thread reads `b`, writes only to its own rows of `c`, and needs no locks.

---

## 3. Sharing Work in Real Kernels: Tiles, Barriers, and Thresholds

In `four_workers` and `openmp`, each thread calls `row_sweep`, so it still streams all of `B` repeatedly. When we combine multithreading with **cache blocking**, **packing**, and **SIMD** (in [`combined_direct.c`](../kernels/cpu/combined_direct.c) and [`combined_packed.c`](../kernels/cpu/combined_packed.c)), two new design rules appear:

1. **Skip threads when the matrix is small**:
   Both combined paths check whether the total work `m * n * k` is at least `8 * 1024 * 1024` (roughly a `200 × 200 × 200` multiply) before waking up the OpenMP thread team. Below that threshold, a single core finishes before threads can even synchronize.

2. **Share packed `B` across threads**:
   In `combined_packed.c`, all threads collaborate on the same `(NC × KC)` panel of `B`. One thread packs `B` into `packed_b` (`#pragma omp single`), an implicit barrier ensures `packed_b` is ready, and then all threads (`#pragma omp for schedule(static)`) pack their own private `packed_a` tiles and compute their rows of `C` simultaneously while reading the shared `packed_b` from L2/L3 cache.

Before we get to the combined kernels, however, there is one more level of parallelism *inside* each individual CPU core: **SIMD**.

---

**Next:** [3. Data-Level Parallelism: SIMD and Register Tiling (CPU)](03-simd-and-register-tiling.md)
