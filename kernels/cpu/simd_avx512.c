#include "cpu.h"
#include <immintrin.h>
#include <math.h>

/* Same traversal as the eight-lane AVX version, widened to sixteen floats and with
 * fused multiply-add, including the scalar tail.
 */
void simd_avx512(Shape shape, const float *a, const float *b, float *c) {
    const size_t m = shape.m, n = shape.n, k = shape.k;

    if (!m || !n) {
        return;
    }
    for (size_t i = 0; i < m * n; ++i) {
        c[i] = 0.0f;
    }

    size_t vector_end = n - n % 16;
    for (size_t row = 0; row < m; ++row) {
        float *c_row = c + row * n;
        for (size_t p = 0; p < k; ++p) {
            float a_value = a[row * k + p];
            __m512 a16 = _mm512_set1_ps(a_value);
            const float *b_row = b + p * n;

            // Each lane updates a different column with the same A value.
            size_t col = 0;
            for (; col < vector_end; col += 16) {
                __m512 b16 = _mm512_loadu_ps(b_row + col);
                __m512 c16 = _mm512_loadu_ps(c_row + col);
                _mm512_storeu_ps(c_row + col, _mm512_fmadd_ps(a16, b16, c16));
            }

            // The final short group fits in scalar operations.
            for (; col < n; ++col) {
                c_row[col] = fmaf(a_value, b_row[col], c_row[col]);
            }
        }
    }
}
