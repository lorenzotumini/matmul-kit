#include "cpu.h"
#include <cblas.h>

// CBLAS accepts row-major matrices directly. The leading dimensions are the
// row strides; beta = 0 starts a fresh output on every measured call.
void openblas(Shape s, const float *a, const float *b, float *c) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s.m, s.n, s.k, 1.0f, a, s.k, b, s.n,
                0.0f, c, s.n);
}
