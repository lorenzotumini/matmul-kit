#ifndef KIT_CPU_H
#define KIT_CPU_H
#include "experiment.h"

void dot_product(Shape s, const float *a, const float *b, float *c);
void row_sweep(Shape s, const float *a, const float *b, float *c);
void four_workers(Shape s, const float *a, const float *b, float *c);
void run_four_threads(void (*work)(int, void *), void *context);

void blocked(Shape s, const float *a, const float *b, float *c);
void packed(Shape s, const float *a, const float *b, float *c);
void simd_sse(Shape s, const float *a, const float *b, float *c);
void simd_avx(Shape s, const float *a, const float *b, float *c);
void simd_avx512(Shape s, const float *a, const float *b, float *c);
void register_avx(Shape s, const float *a, const float *b, float *c);
void openmp(Shape s, const float *a, const float *b, float *c);
void cpu_combined(Shape s, const float *a, const float *b, float *c);
void openblas(Shape s, const float *a, const float *b, float *c);
#endif
