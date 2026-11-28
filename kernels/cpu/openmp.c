#include "cpu.h"

// Give consecutive output rows to the threads in the OpenMP team.
// Workers share B. Each row of C has exactly one writer, so the sums need no locks.
void openmp(Shape s, const float *a, const float *b, float *c) {
    Shape one_row = {1, s.n, s.k};

#pragma omp parallel for schedule(static)
    for (int row = 0; row < s.m; ++row) {
        row_sweep(one_row, a + row * s.k, b, c + row * s.n);
    }
}
