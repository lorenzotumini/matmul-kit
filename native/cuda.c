#include "experiment.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*Launch)(Shape, const float *, const float *, float *);
void launch_direct(Shape s, const float *a, const float *b, float *c);
void launch_tile(Shape s, const float *a, const float *b, float *c);

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

static void multiply(Launch launch, Shape s, const float *a, const float *b, float *c) {
    size_t a_bytes = s.m * s.k * sizeof *a;
    size_t b_bytes = s.k * s.n * sizeof *b;
    size_t c_bytes = s.m * s.n * sizeof *c;
    void *left, *right, *out;
    check(cudaMalloc(&left, a_bytes));
    check(cudaMalloc(&right, b_bytes));
    check(cudaMalloc(&out, c_bytes));
    check(cudaMemcpy(left, a, a_bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(right, b, b_bytes, cudaMemcpyHostToDevice));
    check(cudaMemset(out, 0xff, c_bytes));
    launch(s, left, right, out);
    check(cudaGetLastError());
    check(cudaMemcpy(c, out, c_bytes, cudaMemcpyDeviceToHost));
    check(cudaFree(out));
    check(cudaFree(right));
    check(cudaFree(left));
}

static void direct(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_direct, s, a, b, c);
}
static void tile(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_tile, s, a, b, c);
}

int main(void) {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
        (status == cudaSuccess && count == 0)) {
        fputs("No CUDA device with a compatible driver.\n", stderr);
        return 77;
    }
    check(status);
    struct cudaDeviceProp device;
    check(cudaGetDeviceProperties(&device, 0));
    const Method methods[] = {{"direct", direct}, {"tile", tile}};
    run_experiments(device.name, methods, 2);
    return 0;
}
