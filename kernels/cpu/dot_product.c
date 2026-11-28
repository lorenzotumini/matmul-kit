#include "cpu.h"

// Finish one dot product before moving across to the next column.
void dot_product(Shape s, const float *a, const float *b, float *c) {
    for (int row = 0; row < s.m; ++row) {
        for (int col = 0; col < s.n; ++col) {
            float sum = 0;

            // Move across A and down B to finish this one output.
            for (int p = 0; p < s.k; ++p) {
                sum += a[row * s.k + p] * b[p * s.n + col];
            }
            c[row * s.n + col] = sum;
        }
    }
}
