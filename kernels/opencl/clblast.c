#define CL_TARGET_OPENCL_VERSION 120
#include <clblast_c.h>
#include "experiment.h"
#include <stdio.h>
#include <stdlib.h>

void launch_clblast(Shape s, cl_mem a, cl_mem b, cl_mem c, cl_command_queue *queue) {
    // Row-major strides count floats. beta = 0 makes C an output buffer.
    CLBlastStatusCode status =
        CLBlastSgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, CLBlastTransposeNo, s.m, s.n, s.k,
                     1.0f, a, 0, s.k, b, 0, s.n, 0.0f, c, 0, s.n, queue, NULL);
    if (status != CLBlastSuccess) {
        fprintf(stderr, "CLBlast SGEMM error %d\n", (int)status);
        exit(EXIT_FAILURE);
    }
}
