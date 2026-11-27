#include "cpu.h"

typedef struct {
    Shape shape;
    const float *a, *b;
    float *c;
} Job;

static void multiply_band(int worker, void *context) {
    const Job *job = context;
    Shape s = job->shape;
    int first = s.m * worker / 4;
    int end = s.m * (worker + 1) / 4;

    // The band starts at its own first row in A and C. All workers read all of B.
    Shape band = {end - first, s.n, s.k};
    row_sweep(band, job->a + first * s.k, job->b, job->c + first * s.n);
}

void four_workers(Shape s, const float *a, const float *b, float *c) {
    Job job = {s, a, b, c};
    run_four_threads(multiply_band, &job);
}
