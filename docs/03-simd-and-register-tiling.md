# 3. Data-Level Parallelism: SIMD and Register Tiling (CPU)

Multithreading splits work across *different* CPU cores. **SIMD** (*Single Instruction, Multiple Data*) multiplies the throughput of *each individual core* by packing multiple floats into one wide vector register and operating on all of them in a single instruction.

This guide covers:
- How SIMD and FMA (Fused Multiply-Add) work
- **Auto-vectorization**: how a modern compiler already turns plain C into SIMD—and how to inspect the assembly to verify it
- **Why we still write SIMD by hand**
- Scaling across SSE (`simd_sse.c`), AVX2/FMA (`simd_avx.c`), and AVX-512 (`simd_avx512.c`)
- **Register tiling** (`register_avx.c`), which keeps an entire `4 × 16` output patch in CPU registers

---

## What SIMD and FMA Do

A normal scalar `float` instruction operates on one 32-bit float at a time. x86-64 CPUs provide wide vector registers that hold multiple floats side by side:

| Instruction Set | Register Width | Register Name | Floats per Instruction | Header / Intrinsic Prefix |
| --- | --- | --- | --- | --- |
| **SSE** | 128-bit | `xmm0`–`xmm15` | 4 (`__m128`) | `<xmmintrin.h>` / `_mm_` |
| **AVX / AVX2** | 256-bit | `ymm0`–`ymm15` | 8 (`__m256`) | `<immintrin.h>` / `_mm256_` |
| **AVX-512** | 512-bit | `zmm0`–`zmm31` | 16 (`__m512`) | `<immintrin.h>` / `_mm512_` |

In addition, **FMA** (*Fused Multiply-Add*) computes `a * b + c` in a **single instruction** (and with only one floating-point rounding step instead of two), doubling peak FLOP/s compared to separate multiply and add instructions.

---

## Wait: Doesn't `-O3` Already Use SIMD?

Yes! If you compile plain scalar C like [`kernels/cpu/row_sweep.c`](../kernels/cpu/row_sweep.c) with high optimization and target-specific flags, the compiler's **auto-vectorizer** automatically converts the inner `col` loop into SIMD instructions.

You can see this directly by asking GCC (or Clang) to emit assembly with `-S` instead of an object file:

```sh
gcc -O3 -mavx2 -mfma -S -masm=intel -I native kernels/cpu/row_sweep.c -o -
```

*(With Clang, the same flags work; on Windows MSVC, you can pass `/O2 /arch:AVX2 /FAs` to generate a `.asm` listing.)*

Looking inside the generated assembly for `row_sweep`, the scalar `for (int col = 0; col < s.n; ++col)` loop has been transformed into this 8-float-wide AVX2 + FMA loop:

```asm
.L8:
	vmovups	ymm0, YMMWORD PTR [rsi+rdx]
	vfmadd213ps	ymm0, ymm1, YMMWORD PTR [rcx+rdx]
	vmovups	YMMWORD PTR [rcx+rdx], ymm0
	add	rdx, 32
	cmp	rdx, rax
	jne	.L8
```

Here is what each instruction does:
- `ymm1` holds `a[row * k + p]` broadcast 8 times (via `vbroadcastss ymm1, xmm2` right before the loop).
- `vmovups ymm0, YMMWORD PTR [rsi+rdx]` loads 8 floats (32 bytes) from `B[p, col..col+7]`.
- `vfmadd213ps ymm0, ymm1, YMMWORD PTR [rcx+rdx]` multiplies those 8 `B` floats by `ymm1` and adds the 8 existing floats from `C[row, col..col+7]`.
- `vmovups YMMWORD PTR [rcx+rdx], ymm0` stores the 8 updated floats back to `C`.
- `add rdx, 32` advances the byte offset by 32 bytes (8 floats) for the next iteration.

### Then Why Write Manual SIMD Intrinsics?

If `-O3 -mavx2 -mfma` already emits `vfmadd213ps`, why do [`simd_sse.c`](../kernels/cpu/simd_sse.c), [`simd_avx.c`](../kernels/cpu/simd_avx.c), [`simd_avx512.c`](../kernels/cpu/simd_avx512.c), and [`register_avx.c`](../kernels/cpu/register_avx.c) exist?

1. **Portability and Runtime Dispatch**:
   If you compile an entire program with `-mavx2` or `-march=native`, the binary will crash with `SIGILL` (illegal instruction) on any CPU without AVX2. To ship one binary that runs everywhere, [`cmake/CPU.cmake`](../cmake/CPU.cmake) compiles the scalar code with baseline flags, compiles `simd_avx.c` and `register_avx.c` with `-mavx -mfma`, and compiles `simd_avx512.c` with `-mavx512f -mfma`. At runtime, [`native/cpu_features.c`](../native/cpu_features.c) checks CPUID and selects the widest SIMD kernel the CPU supports.

2. **Pointer Aliasing Prevents Register Accumulation**:
   Look closely at the auto-vectorized `.L8` loop above: on *every single iteration* of `p`, it loads `C` from memory, runs `vfmadd213ps`, and **stores `C` back to memory**. Why? Because in C, `a`, `b`, and `c` are raw `float *` pointers—the compiler cannot easily prove they don't overlap, and the loop order writes `C` across all `N` columns before advancing `p`. Every element of `C` is read and written `K` times!

3. **Explicit Micro-Kernel Shapes (Register Tiling)**:
   Compilers rarely restructure a 3-deep loop nest into a `4 × 16` or `8 × 32` register micro-kernel where 8 or 16 vector accumulators stay pinned in `ymm`/`zmm` registers for the entire `p` loop. With intrinsics, we control the exact register allocation and reuse.

---

## 1. Vectorizing `row_sweep`: SSE, AVX, and AVX-512

The three kernels [`simd_sse.c`](../kernels/cpu/simd_sse.c), [`simd_avx.c`](../kernels/cpu/simd_avx.c), and [`simd_avx512.c`](../kernels/cpu/simd_avx512.c) all follow the exact same structure as `row_sweep`, widened to 4, 8, or 16 floats per step:

1. **Broadcast** `a[row * k + p]` into every lane of a vector register (`_mm_set1_ps`, `_mm256_set1_ps`, `_mm512_set1_ps`).
2. **Vector loop** up to `vector_end = n - n % width`: load a vector from `B`, load a vector from `C`, multiply-add, store back to `C`.
3. **Scalar tail** for `col = vector_end .. n - 1`: handles leftover columns when `N` is not a multiple of the vector width (or when `N < width`).

Here is the inner loop across the three widths:

```c
// kernels/cpu/simd_sse.c (4 floats, no FMA)
__m128 b4 = _mm_loadu_ps(b_row + col);
__m128 c4 = _mm_loadu_ps(c_row + col);
__m128 products = _mm_mul_ps(a4, b4);
__m128 updated = _mm_add_ps(c4, products);
_mm_storeu_ps(c_row + col, updated);

// kernels/cpu/simd_avx.c (8 floats + FMA)
__m256 b8 = _mm256_loadu_ps(b_row + col);
__m256 c8 = _mm256_loadu_ps(c_row + col);
_mm256_storeu_ps(c_row + col, _mm256_fmadd_ps(a8, b8, c8));

// kernels/cpu/simd_avx512.c (16 floats + FMA)
__m512 b16 = _mm512_loadu_ps(b_row + col);
__m512 c16 = _mm512_loadu_ps(c_row + col);
_mm512_storeu_ps(c_row + col, _mm512_fmadd_ps(a16, b16, c16));
```

Notice the `u` in `loadu` / `storeu` (**unaligned**): even if the start of `B` or `C` is 64-byte aligned, an arbitrary matrix width `N` (like `N = 100`) means later rows won't be aligned. Modern x86 CPUs execute unaligned loads/stores at full speed whenever the access doesn't cross a cache-line boundary, and without crashing if it does.

---

## 2. Register Tiling: `register_avx`

`simd_avx` still loads and stores `C` on every `p` step, and it only uses each loaded `B` vector for **one** row of `A`.

[`kernels/cpu/register_avx.c`](../kernels/cpu/register_avx.c) fixes both problems using a **4 × 16 register tile** (`MR = 4, NR = 16`):
- **Output in registers**: `4` rows × `16` columns = `64` floats, held in **8 `ymm` registers** (`c00..c31`, two 8-float vectors per row). These 8 accumulators are initialized to zero *before* the `p` loop and stored to `C` *once* after the `p` loop finishes.
- **2D reuse**: On each `p` step, we load **2** vectors from `B` (`b0`, `b1`) and **4** scalars broadcast from `A` (`a0..a3`), then perform **8 FMAs**:

```c
// kernels/cpu/register_avx.c
for (size_t p = 0; p < k; ++p) {
    // All four rows reuse this pair of B vectors.
    __m256 b0 = _mm256_loadu_ps(b + p * n);
    __m256 b1 = _mm256_loadu_ps(b + p * n + 8);
    __m256 a0 = _mm256_set1_ps(a[p]);
    __m256 a1 = _mm256_set1_ps(a[k + p]);
    __m256 a2 = _mm256_set1_ps(a[2 * k + p]);
    __m256 a3 = _mm256_set1_ps(a[3 * k + p]);
    c00 = _mm256_fmadd_ps(a0, b0, c00);
    c01 = _mm256_fmadd_ps(a0, b1, c01);
    c10 = _mm256_fmadd_ps(a1, b0, c10);
    c11 = _mm256_fmadd_ps(a1, b1, c11);
    c20 = _mm256_fmadd_ps(a2, b0, c20);
    c21 = _mm256_fmadd_ps(a2, b1, c21);
    c30 = _mm256_fmadd_ps(a3, b0, c30);
    c31 = _mm256_fmadd_ps(a3, b1, c31);
}
```

Look at the arithmetic intensity (FLOPs per memory load) inside `kernel_4x16`:
- `simd_avx`: 1 `B` load + 1 `C` load + 1 `C` store per 1 FMA (8 flops).
- `register_avx`: 2 `B` loads + 4 `A` broadcasts (zero `C` traffic during the `p` loop!) for **8 FMAs** (64 flops).

Why `4 × 16` and not `8 × 32`? AVX2 only has **16** `ymm` registers (`ymm0`–`ymm15`). `8` accumulators + `2` `B` vectors + `4` `A` vectors = `14` registers, which fits without spilling to the stack. AVX-512 doubles the register file to **32** `zmm` registers, which is why [`combined_packed.c`](../kernels/cpu/combined_packed.c) uses an `8 × 32` micro-kernel (`16` accumulators).

*(Any incomplete tiles at the right or bottom edges of the matrix fall back to `edge_tile`, which processes remaining rows with 8-wide vectors and a scalar tail.)*

---

**Next:** [4. Introduction to GPU Computing: Threads, Grids, and Memory Coalescing (CUDA & OpenCL)](04-gpu-basics-and-memory.md)
