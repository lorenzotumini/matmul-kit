#ifndef KIT_EXPERIMENT_H
#define KIT_EXPERIMENT_H
#include <stddef.h>

typedef struct {
    int m, n, k;
} Shape;
typedef void (*Multiply)(Shape, const float *, const float *, float *);
typedef struct {
    const char *name;
    Multiply multiply;
} Method;

void run_experiments(const char *device, const Method *methods, size_t count);
extern double device_elapsed_ms;
void *allocate(size_t bytes);
#endif
