#include "combined_paths.h"
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Large-matrix reference: packed micro-panels + sixteen-float FMA + threads.
 * B is packed ONCE per column/reduction panel and shared by the team. Each
 * worker packs its own A rows. Packing and stack workspace are inside the call.
 * The dispatcher calls this only when enough work can amortize packing.
 */
enum { MC = 32, NC = 256, KC = 256, MR = 8, NR = 32 };

static size_t end_at(size_t start, size_t limit, size_t block) {
    return start + (limit - start < block ? limit - start : block);
}

/* Layout: [column micro-panel][reduction term][32 contiguous columns]. */
static void pack_b(size_t col0, size_t col_end, size_t p0, size_t depth, size_t n, const float *b,
                   float *packed) {
    size_t panels = (col_end - col0) / NR + ((col_end - col0) % NR != 0);
    for (size_t panel = 0; panel < panels; ++panel) {
        size_t col = col0 + panel * NR;
        size_t width = col_end - col < NR ? col_end - col : NR;
        for (size_t p = 0; p < depth; ++p) {
            float *dst = packed + (panel * depth + p) * NR;
            memcpy(dst, b + (p0 + p) * n + col, width * sizeof(float));
            for (size_t j = width; j < NR; ++j) {
                dst[j] = 0.0f;
            }
        }
    }
}

/* Layout: [row micro-panel][reduction term][8 rows' A values]. */
static void pack_a(size_t row0, size_t row_end, size_t p0, size_t depth, size_t k, const float *a,
                   float *packed) {
    size_t panels = (row_end - row0) / MR + ((row_end - row0) % MR != 0);
    for (size_t panel = 0; panel < panels; ++panel) {
        size_t row = row0 + panel * MR;
        size_t height = row_end - row < MR ? row_end - row : MR;
        for (size_t p = 0; p < depth; ++p) {
            for (size_t i = 0; i < MR; ++i) {
                packed[(panel * depth + p) * MR + i] =
                    i < height ? a[(row + i) * k + p0 + p] : 0.0f;
            }
        }
    }
}

/* Sixteen independent accumulators. Padded inputs allow a regular arithmetic
 * loop; masked stores and guarded row addresses keep edge outputs in bounds.
 */
static void kernel_8x32(size_t rows, size_t cols, size_t depth, size_t n, const float *ap,
                        const float *bp, float *c, int accumulate) {
    // Each row has two 16-lane sums. Masks protect partial output rows at the right edge.
    unsigned left_width = cols < 16 ? (unsigned)cols : 16;
    unsigned right_width = (unsigned)cols - left_width;
    __mmask16 left_mask = (__mmask16)((1u << left_width) - 1u);
    __mmask16 right_mask = (__mmask16)((1u << right_width) - 1u);
    __m512 left[MR], right[MR];

    for (size_t row = 0; row < MR; ++row) {
        left[row] = _mm512_setzero_ps();
        right[row] = _mm512_setzero_ps();
    }
    if (accumulate) {
        // A previous depth panel has already contributed to these outputs.
        for (size_t row = 0; row < rows; ++row) {
            left[row] = _mm512_maskz_loadu_ps(left_mask, c + row * n);
            if (right_width) {
                right[row] = _mm512_maskz_loadu_ps(right_mask, c + row * n + 16);
            }
        }
    }

    // Packing zero-pads the input edges, so all eight rows can take the same inner loop.
    for (size_t p = 0; p < depth; ++p) {
        __m512 b_left = _mm512_loadu_ps(bp + p * NR);
        __m512 b_right = _mm512_loadu_ps(bp + p * NR + 16);
        for (size_t row = 0; row < MR; ++row) {
            __m512 a_value = _mm512_set1_ps(ap[p * MR + row]);
            left[row] = _mm512_fmadd_ps(a_value, b_left, left[row]);
            right[row] = _mm512_fmadd_ps(a_value, b_right, right[row]);
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        _mm512_mask_storeu_ps(c + row * n, left_mask, left[row]);
        if (right_width) {
            _mm512_mask_storeu_ps(c + row * n + 16, right_mask, right[row]);
        }
    }
}

/* Keep large automatic buffers in this function so the small-problem path
 * does not pay for their stack probing. B uses 256 KiB; each A buffer 32 KiB.
 */
void matmul_cpu_packed(size_t m, size_t n, size_t k, const float *a, const float *b, float *c) {
    float packed_b[NC * KC];
    ptrdiff_t row_tiles = (ptrdiff_t)(m / MC + (m % MC != 0));
#ifdef _OPENMP
    int threads = omp_in_parallel() ? 1 : omp_get_max_threads();
    if ((ptrdiff_t)threads > row_tiles) {
        threads = (int)row_tiles;
    }
#pragma omp parallel num_threads(threads) if (threads > 1) default(none)                           \
    shared(m, n, k, a, b, c, packed_b, row_tiles)
#endif
    {
        float packed_a[MC * KC]; /* Private to each worker. */
        for (size_t col0 = 0; col0 < n;) {
            size_t col_end = end_at(col0, n, NC);
            for (size_t p0 = 0; p0 < k;) {
                size_t depth_end = end_at(p0, k, KC);
                size_t depth = depth_end - p0;
#ifdef _OPENMP
#pragma omp single
#endif
                {
                    pack_b(col0, col_end, p0, depth, n, b, packed_b);
                } /* Implicit barrier: the packed B panel is ready for readers. */
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (ptrdiff_t tile = 0; tile < row_tiles; ++tile) {
                    size_t row0 = (size_t)tile * MC;
                    size_t row_end = end_at(row0, m, MC);
                    pack_a(row0, row_end, p0, depth, k, a, packed_a);
                    for (size_t row = row0; row < row_end; row += MR) {
                        size_t rows = row_end - row < MR ? row_end - row : MR;
                        const float *ap = packed_a + ((row - row0) / MR) * depth * MR;
                        for (size_t col = col0; col < col_end; col += NR) {
                            size_t cols = col_end - col < NR ? col_end - col : NR;
                            const float *bp = packed_b + ((col - col0) / NR) * depth * NR;
                            kernel_8x32(rows, cols, depth, n, ap, bp, c + row * n + col, p0 != 0);
                        }
                    }
                } /* Implicit barrier: no worker still reads B before repacking. */
                p0 = depth_end;
            }
            col0 = col_end;
        }
    }
}
