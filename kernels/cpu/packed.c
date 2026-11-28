#include "cpu.h"
#include <string.h>

/* Same 128-element cache tiles and row/p/col arithmetic as the blocked
 * baseline. The additional technique is a copy of each B panel into compact
 * workspace. Copying is timed, and there is no explicit SIMD or threading.
 */
void packed(Shape shape, const float *a, const float *b, float *c) {
    const size_t m = shape.m, n = shape.n, k = shape.k;

    enum { TILE = 128 };
    if (!m || !n) {
        return;
    }
    for (size_t i = 0; i < m * n; ++i) {
        c[i] = 0.0f;
    }
    if (!k) {
        return;
    }
    float panel[TILE * TILE]; /* Bounded automatic workspace: 64 KiB. */

    for (size_t row0 = 0; row0 < m;) {
        size_t row_end = row0 + (m - row0 < TILE ? m - row0 : TILE);
        for (size_t col0 = 0; col0 < n;) {
            size_t col_end = col0 + (n - col0 < TILE ? n - col0 : TILE);
            size_t width = col_end - col0;
            for (size_t p0 = 0; p0 < k;) {
                size_t depth_end = p0 + (k - p0 < TILE ? k - p0 : TILE);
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
                p0 = depth_end;
            }
            col0 = col_end;
        }
        row0 = row_end;
    }
}
