#include "experiment.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*Launch)(Shape, const float *, const float *, float *);
void launch_direct(Shape s, const float *a, const float *b, float *c);
void launch_tile(Shape s, const float *a, const float *b, float *c);

void prepare_cublas(void);
void launch_register_tile(Shape s, const float *a, const float *b, float *c);
void launch_coalesced(Shape s, const float *a, const float *b, float *c);
void launch_prefetch(Shape s, const float *a, const float *b, float *c);
void launch_combined(Shape s, const float *a, const float *b, float *c);
void launch_blas(Shape s, const float *a, const float *b, float *c);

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
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start, 0));
    launch(s, left, right, out);
    check(cudaEventRecord(stop, 0));
    check(cudaEventSynchronize(stop));
    float elapsed;
    check(cudaEventElapsedTime(&elapsed, start, stop));
    device_elapsed_ms = elapsed;
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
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

static void register_tile(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_register_tile, s, a, b, c);
}

static void coalesced(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_coalesced, s, a, b, c);
}

static void prefetch(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_prefetch, s, a, b, c);
}

static void combined(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_combined, s, a, b, c);
}

static void blas(Shape s, const float *a, const float *b, float *c) {
    multiply(launch_blas, s, a, b, c);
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
    prepare_cublas();
    const Method methods[] = {{"direct", direct},
                              {"tile", tile},
                              {"register_tile", register_tile},
                              {"coalesced", coalesced},
                              {"prefetch", prefetch},
                              {"combined", combined},
                              {"blas", blas}};
    run_experiments(device.name, methods, sizeof methods / sizeof methods[0]);
    return 0;
}
