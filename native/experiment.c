#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "experiment.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

double device_elapsed_ms = 0;

static double seconds(void) {
#ifdef _WIN32
    LARGE_INTEGER ticks, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&ticks);
    return (double)ticks.QuadPart / frequency.QuadPart;
#else
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + 1e-9 * time.tv_nsec;
#endif
}

void *allocate(size_t bytes) {
    void *memory = malloc(bytes);
    if (!memory) {
        fputs("Out of memory.\n", stderr);
        exit(EXIT_FAILURE);
    }
    return memory;
}

static void fill_input(float *data, int count, uint32_t *seed) {
    for (int i = 0; i < count; ++i) {
        *seed = 1664525u * *seed + 1013904223u;
        data[i] = ((int)((*seed >> 16) % 17) - 8) / 8.0f;
    }
}

static int compare_time(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static void benchmark(Shape s, const Method *methods, size_t count) {
    float *a = allocate(s.m * s.k * sizeof *a);
    float *b = allocate(s.k * s.n * sizeof *b);
    float *c = allocate(s.m * s.n * sizeof *c);
    double *answer = allocate(s.m * s.n * sizeof *answer);
    uint32_t seed = 42;
    fill_input(a, s.m * s.k, &seed);
    fill_input(b, s.k * s.n, &seed);
    for (int row = 0; row < s.m; ++row) {
        for (int col = 0; col < s.n; ++col) {
            double dot = 0;
            for (int p = 0; p < s.k; ++p)
                dot += (double)a[row * s.k + p] * b[p * s.n + col];
            answer[row * s.n + col] = dot;
        }
    }

    for (size_t i = 0; i < count; ++i) {
        double samples[5], device_samples[5] = {0};
        for (int call = -1; call < 5; ++call) { // First call warms the backend.
            for (int j = 0; j < s.m * s.n; ++j)
                c[j] = NAN;
            double start = seconds();
            device_elapsed_ms = 0;
            methods[i].multiply(s, a, b, c);
            double elapsed_ms = 1000.0 * (seconds() - start);
            for (int j = 0; j < s.m * s.n; ++j) {
                if (c[j] != answer[j]) {
                    fprintf(stderr, "%s produced an incorrect value at output %d\n",
                            methods[i].name, j);
                    exit(EXIT_FAILURE);
                }
            }
            if (call >= 0) { samples[call] = elapsed_ms; device_samples[call] = device_elapsed_ms; }
        }
        qsort(samples, 5, sizeof samples[0], compare_time);
        qsort(device_samples, 5, sizeof device_samples[0], compare_time);
        printf("result\t%s\t%d\t%d\t%d\t%.9g\t%.9g\n", methods[i].name, s.m, s.n, s.k, samples[2], device_samples[2]);
    }
    free(answer);
    free(c);
    free(b);
    free(a);
}

void run_experiments(const char *device, const Method *methods, size_t count) {
    const Shape shapes[] = {{64, 64, 64}, {256, 256, 256}, {512, 512, 512}, {96, 385, 127}};
    printf("device\t%s\n", device);
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; ++i)
        benchmark(shapes[i], methods, count);
}
