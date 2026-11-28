#include "experiment.h"
#include <cuda_runtime.h>

enum { CUDA_TILE = 16, CUDA_REGISTER_MICRO = 2, CUDA_REGISTER_TILE = 32 };

/* Each thread owns four outputs, a 2x2 register tile.
 * A 16x16 thread block covers a 32x32 output tile. K still advances by 16.
 */
__global__ static void cuda_register_tiled_kernel(size_t m, size_t n, size_t k, const float *a,
                                                  const float *b, float *c) {
    const size_t tx = threadIdx.x, ty = threadIdx.y;
    const size_t row_base = (size_t)blockIdx.y * CUDA_REGISTER_TILE;
    const size_t col_base = (size_t)blockIdx.x * CUDA_REGISTER_TILE;
    const size_t local_row = ty * CUDA_REGISTER_MICRO;
    const size_t local_col = tx * CUDA_REGISTER_MICRO;
    const size_t row = row_base + local_row;
    const size_t col = col_base + local_col;

    __shared__ float a_tile[CUDA_REGISTER_TILE][CUDA_TILE]; /* 32 rows x 16 K */
    __shared__ float b_tile[CUDA_TILE][CUDA_REGISTER_TILE]; /* 16 K x 32 cols */
    float sum00 = 0.0f, sum01 = 0.0f, sum10 = 0.0f, sum11 = 0.0f;

    for (size_t p0 = 0; p0 < k; p0 += CUDA_TILE) {
        /* 512 slots in EACH shared tile, but only 256 threads: two loads
         * per input per thread. Loading ownership differs from output ownership.
         */
        for (size_t half = 0; half < CUDA_REGISTER_MICRO; ++half) {
            const size_t ar = ty + half * CUDA_TILE;
            const size_t bc = tx + half * CUDA_TILE;

            // A and B touch different edges, so each load has its own bounds check.
            a_tile[ar][tx] =
                (row_base + ar < m && p0 + tx < k) ? a[(row_base + ar) * k + (p0 + tx)] : 0.0f;
            b_tile[ty][bc] =
                (p0 + ty < k && col_base + bc < n) ? b[(p0 + ty) * n + (col_base + bc)] : 0.0f;
        }
        __syncthreads();

        for (size_t p = 0; p < CUDA_TILE; ++p) {
            // Two rows from A and two columns from B meet at the current depth.
            float a0 = a_tile[local_row + 0][p];
            float a1 = a_tile[local_row + 1][p];
            float b0 = b_tile[p][local_col + 0];
            float b1 = b_tile[p][local_col + 1];

            // Each A value feeds a pair of sums, and each B value serves both rows.
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
        __syncthreads(); /* All readers finish before the next tile overwrites. */
    }

    // A partial output tile can have one, two, or four valid stores per thread.
    if (row < m && col < n) {
        c[row * n + col] = sum00;
    }
    if (row < m && col + 1 < n) {
        c[row * n + col + 1] = sum01;
    }
    if (row + 1 < m && col < n) {
        c[(row + 1) * n + col] = sum10;
    }
    if (row + 1 < m && col + 1 < n) {
        c[(row + 1) * n + col + 1] = sum11;
    }
}

extern "C" void launch_register_tile(Shape s, const float *a, const float *b, float *c) {
    dim3 block(16, 16);
    dim3 grid((s.n + 31) / 32, (s.m + 31) / 32);
    cuda_register_tiled_kernel<<<grid, block>>>(s.m, s.n, s.k, a, b, c);
}
