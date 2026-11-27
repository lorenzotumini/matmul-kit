#define TILE 16

__kernel void tile(int m, int n, int k, __global const float *a, __global const float *b,
                   __global float *c) {
    int x = get_local_id(0), y = get_local_id(1);
    int row = get_global_id(1), col = get_global_id(0);
    __local float a_tile[TILE][TILE], b_tile[TILE][TILE];
    float sum = 0;

    for (int p = 0; p < k; p += TILE) {
        a_tile[y][x] = row < m && p + x < k ? a[row * k + p + x] : 0;
        b_tile[y][x] = p + y < k && col < n ? b[(p + y) * n + col] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = 0; i < TILE; ++i)
            sum += a_tile[y][i] * b_tile[i][x];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < m && col < n) c[row * n + col] = sum;
}
