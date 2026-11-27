#ifndef KIT_CPU_H
#define KIT_CPU_H
#include "experiment.h"

void dot_product(Shape s, const float *a, const float *b, float *c);
void row_sweep(Shape s, const float *a, const float *b, float *c);
void four_workers(Shape s, const float *a, const float *b, float *c);
void run_four_threads(void (*work)(int, void *), void *context);
#endif
