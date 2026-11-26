#include <cuda_runtime.h>
#include "experiment.hpp"

constexpr int tile = 16;

__global__ void direct(Shape s, const float* a, const float* b, float* c) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= s.m || col >= s.n) return;
    float sum = 0;
    for (int p = 0; p < s.k; ++p)
        sum += a[row * s.k + p] * b[p * s.n + col];
    c[row * s.n + col] = sum;
}

__global__ void tiled(Shape s, const float* a, const float* b, float* c) {
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * tile + y;
    int col = blockIdx.x * tile + x;
    __shared__ float a_tile[tile][tile], b_tile[tile][tile];
    float sum = 0;

    for (int p = 0; p < s.k; p += tile) {
        a_tile[y][x] = row < s.m && p + x < s.k ? a[row * s.k + p + x] : 0;
        b_tile[y][x] = p + y < s.k && col < s.n ? b[(p + y) * s.n + col] : 0;
        __syncthreads();
        for (int i = 0; i < tile; ++i)
            sum += a_tile[y][i] * b_tile[i][x];
        // All readers must finish before any thread replaces its inputs.
        __syncthreads();
    }
    if (row < s.m && col < s.n) c[row * s.n + col] = sum;
}

void launch_cuda(bool use_tile, Shape s, const float* a, const float* b, float* c) {
    dim3 block(tile, tile);
    dim3 grid((s.n + tile - 1) / tile, (s.m + tile - 1) / tile);
    if (use_tile)
        tiled<<<grid, block>>>(s, a, b, c);
    else
        direct<<<grid, block>>>(s, a, b, c);
}
