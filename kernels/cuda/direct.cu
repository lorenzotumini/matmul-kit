#include <cuda_runtime.h>
#include "experiment.h"

enum { tile = 16 };

__global__ void direct(Shape s, const float *a, const float *b, float *c) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= s.m || col >= s.n) {
        return;
    }
    float sum = 0;
    for (int p = 0; p < s.k; ++p) {
        sum += a[row * s.k + p] * b[p * s.n + col];
    }
    c[row * s.n + col] = sum;
}

extern "C" void launch_direct(Shape s, const float *a, const float *b, float *c) {
    dim3 block(tile, tile);
    dim3 grid((s.n + tile - 1) / tile, (s.m + tile - 1) / tile);
    direct<<<grid, block>>>(s, a, b, c);
}
