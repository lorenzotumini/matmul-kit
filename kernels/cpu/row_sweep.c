#include "cpu.h"

// Spend one A value across a row of B. Each C entry holds its own running sum.
void row_sweep(Shape s, const float *a, const float *b, float *c) {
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
}
