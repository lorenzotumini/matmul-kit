#include "cpu.h"
#include <immintrin.h>
#include <math.h>

/* Eight-float AVX SIMD with explicit FMA, including the scalar tail.
 * The registry checks both AVX and FMA support before this function is used.
 */
void simd_avx(Shape shape, const float *a, const float *b, float *c) {
    const size_t m = shape.m, n = shape.n, k = shape.k;

    if (!m || !n) {
        return;
    }
    for (size_t i = 0; i < m * n; ++i) {
        c[i] = 0.0f;
    }

    size_t vector_end = n - n % 8;
    for (size_t row = 0; row < m; ++row) {
        float *c_row = c + row * n;
        for (size_t p = 0; p < k; ++p) {
            float a_value = a[row * k + p];
            __m256 a8 = _mm256_set1_ps(a_value);
            const float *b_row = b + p * n;

            // Each lane updates a different column with the same A value.
            size_t col = 0;
            for (; col < vector_end; col += 8) {
                __m256 b8 = _mm256_loadu_ps(b_row + col);
                __m256 c8 = _mm256_loadu_ps(c_row + col);
                _mm256_storeu_ps(c_row + col, _mm256_fmadd_ps(a8, b8, c8));
            }

            // The final short group fits in scalar operations.
            for (; col < n; ++col) {
                c_row[col] = fmaf(a_value, b_row[col], c_row[col]);
            }
        }
    }
}
