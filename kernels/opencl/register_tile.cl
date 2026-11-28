#define TILE 16
#define OUTPUT_TILE 32

/* 16x16 work-items, 32x32 outputs, depth-16 reduction tiles.
 * Each work-item owns an adjacent 2x2 output group, held in four registers.
 * Do not return early: every work-item participates in loads and barriers.
 */
__attribute__((reqd_work_group_size(TILE, TILE, 1))) __kernel void
register_tile(const int m, const int n, const int k, __global const float *a,
              __global const float *b, __global float *c) {
    const size_t tx = get_local_id(0), ty = get_local_id(1);
    const size_t row_base = get_group_id(1) * OUTPUT_TILE;
    const size_t col_base = get_group_id(0) * OUTPUT_TILE;
    const size_t local_row = 2 * ty, local_col = 2 * tx;
    const size_t row = row_base + local_row, col = col_base + local_col;
    __local float a_tile[OUTPUT_TILE][TILE];
    __local float b_tile[TILE][OUTPUT_TILE];
    float sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0;

    for (size_t p0 = 0; p0 < k; p0 += TILE) {
        for (size_t part = 0; part < 2; ++part) {
            const size_t ar = ty + part * TILE, bc = tx + part * TILE;
            // Each worker brings in two entries per input. Pad a missing edge with zero.
            if (row_base + ar < m && p0 + tx < k) {
                a_tile[ar][tx] = a[(row_base + ar) * k + (p0 + tx)];
            } else {
                a_tile[ar][tx] = 0;
            }
            if (p0 + ty < k && col_base + bc < n) {
                b_tile[ty][bc] = b[(p0 + ty) * n + (col_base + bc)];
            } else {
                b_tile[ty][bc] = 0;
            }
        }
        /* Publish local loads with a work-group barrier. */
        barrier(CLK_LOCAL_MEM_FENCE);

        for (size_t p = 0; p < TILE; ++p) {
            // Two rows from A and two columns from B meet at the current depth.
            float a0 = a_tile[local_row][p];
            float a1 = a_tile[local_row + 1][p];
            float b0 = b_tile[p][local_col];
            float b1 = b_tile[p][local_col + 1];

            // Each A value feeds a pair of sums, and each B value serves both rows.
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }
        /* Protect readers before the next tile overwrites local data. */
        barrier(CLK_LOCAL_MEM_FENCE);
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
