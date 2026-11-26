#include "experiment.hpp"
#include <algorithm>
#include <iostream>
#include <thread>

// Finish the dot product for one output before moving to the next column.
static void dot_product(Shape s, const float* a, const float* b, float* c) {
    for (int row = 0; row < s.m; ++row) {
        for (int col = 0; col < s.n; ++col) {
            float sum = 0;
            for (int p = 0; p < s.k; ++p)
                sum += a[row * s.k + p] * b[p * s.n + col];
            c[row * s.n + col] = sum;
        }
    }
}

// Spend one A value across a row of B. Each C entry holds its own running sum.
static void multiply_rows(Shape s, const float* a, const float* b, float* c, int first, int end) {
    for (int row = first; row < end; ++row) {
        std::fill_n(c + row * s.n, s.n, 0.0f);
        for (int p = 0; p < s.k; ++p) {
            float value = a[row * s.k + p];
            for (int col = 0; col < s.n; ++col)
                c[row * s.n + col] += value * b[p * s.n + col];
        }
    }
}

static void row_sweep(Shape s, const float* a, const float* b, float* c) {
    multiply_rows(s, a, b, c, 0, s.m);
}

static void parallel_rows(Shape s, const float* a, const float* b, float* c) {
    constexpr int workers = 4;
    std::thread threads[workers];
    for (int i = 0; i < workers; ++i) {
        int first = s.m * i / workers;
        int end = s.m * (i + 1) / workers;
        threads[i] = std::thread(multiply_rows, s, a, b, c, first, end);
    }
    for (auto& thread : threads)
        thread.join();
}

int main() try {
    run_experiments("CPU", {{"dot", dot_product}, {"rows", row_sweep}, {"threads", parallel_rows}});
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
