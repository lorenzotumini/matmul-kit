#include "experiment.h"
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

static cublasHandle_t handle;

static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS SGEMM error %d\n", (int)status);
        exit(EXIT_FAILURE);
    }
}

static void release_handle(void) {
    check(cublasDestroy(handle));
}

void prepare_cublas(void) {
    int version;
    check(cublasCreate(&handle));
    check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    check(cublasGetVersion(handle, &version));
    printf("note\tcuBLAS %d, pedantic FP32 SGEMM\n", version);
    atexit(release_handle);
}

void launch_blas(Shape s, const float *a, const float *b, float *c) {
    const float one = 1.0f, zero = 0.0f;

    // cuBLAS sees row-major C as column-major C-transpose.
    // C-transpose = B-transpose times A-transpose, using the same bytes.
    check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, s.n, s.m, s.k, &one, b, s.n, a, s.k, &zero,
                      c, s.n));
}
