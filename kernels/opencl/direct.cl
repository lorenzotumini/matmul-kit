__kernel void direct(int m, int n, int k, __global const float *a, __global const float *b,
                     __global float *c) {
    int row = get_global_id(1), col = get_global_id(0);
    if (row >= m || col >= n) {
        return;
    }
    float sum = 0;
    for (int p = 0; p < k; ++p) {
        sum += a[row * k + p] * b[p * n + col];
    }
    c[row * n + col] = sum;
}
