#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include "experiment.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static cl_device_id device;
static cl_context context;
static cl_command_queue queue;
static cl_kernel direct_kernel, tile_kernel;

static void check(cl_int status, const char *operation) {
    if (status != CL_SUCCESS) {
        fprintf(stderr, "%s (OpenCL error %d)\n", operation, status);
        exit(EXIT_FAILURE);
    }
}

static cl_device_id find_intel_gpu(void) {
    cl_uint count;
    cl_int status = clGetPlatformIDs(0, NULL, &count);
    if (status == -1001) return NULL; // CL_PLATFORM_NOT_FOUND_KHR
    check(status, "list platforms");
    if (!count) return NULL;
    cl_platform_id *platforms = allocate(count * sizeof *platforms);
    check(clGetPlatformIDs(count, platforms, NULL), "read platforms");
    cl_device_id selected = NULL;
    for (cl_uint i = 0; i < count && !selected; ++i) {
        cl_uint n;
        status = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &n);
        if (status == CL_DEVICE_NOT_FOUND) continue;
        check(status, "list GPUs");
        cl_device_id *devices = allocate(n * sizeof *devices);
        check(clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, n, devices, NULL), "read GPUs");
        for (cl_uint j = 0; j < n; ++j) {
            cl_uint vendor;
            cl_bool available, compiler;
            check(clGetDeviceInfo(devices[j], CL_DEVICE_VENDOR_ID, sizeof vendor, &vendor, NULL),
                  "GPU vendor");
            check(clGetDeviceInfo(devices[j], CL_DEVICE_AVAILABLE, sizeof available, &available,
                                  NULL),
                  "GPU availability");
            check(clGetDeviceInfo(devices[j], CL_DEVICE_COMPILER_AVAILABLE, sizeof compiler,
                                  &compiler, NULL),
                  "GPU compiler");
            if (vendor == 0x8086 && available && compiler) {
                selected = devices[j];
                break;
            }
        }
        free(devices);
    }
    free(platforms);
    return selected;
}

static cl_kernel compile(const char *path, const char *name) {
    FILE *input = fopen(path, "rb");
    if (!input || fseek(input, 0, SEEK_END)) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(EXIT_FAILURE);
    }
    long length = ftell(input);
    if (length <= 0 || fseek(input, 0, SEEK_SET)) {
        fprintf(stderr, "Empty or unreadable kernel %s\n", path);
        exit(EXIT_FAILURE);
    }
    char *text = allocate((size_t)length + 1);
    if (fread(text, 1, (size_t)length, input) != (size_t)length) {
        fprintf(stderr, "Cannot read %s\n", path);
        exit(EXIT_FAILURE);
    }
    fclose(input);
    text[length] = 0;
    const char *source = text;
    cl_int status;
    cl_program program = clCreateProgramWithSource(context, 1, &source, NULL, &status);
    free(text);
    check(status, "create program");
    status = clBuildProgram(program, 1, &device, "-cl-std=CL1.2", NULL, NULL);
    if (status != CL_SUCCESS) {
        size_t bytes;
        check(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &bytes),
              "build log size");
        char *log = allocate(bytes + 1);
        check(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, bytes, log, NULL),
              "build log");
        log[bytes] = 0;
        fprintf(stderr, "%s: %s\n", path, log);
        exit(EXIT_FAILURE);
    }
    cl_kernel kernel = clCreateKernel(program, name, &status);
    check(status, "create kernel");
    clReleaseProgram(program);
    return kernel;
}

static cl_mem buffer(size_t bytes, cl_mem_flags flags) {
    cl_int status;
    cl_mem value = clCreateBuffer(context, flags, bytes, NULL, &status);
    check(status, "allocate buffer");
    return value;
}

static void multiply(cl_kernel kernel, Shape s, const float *a, const float *b, float *c) {
    size_t a_bytes = s.m * s.k * sizeof *a;
    size_t b_bytes = s.k * s.n * sizeof *b;
    size_t c_bytes = s.m * s.n * sizeof *c;
    cl_mem left = buffer(a_bytes, CL_MEM_READ_ONLY);
    cl_mem right = buffer(b_bytes, CL_MEM_READ_ONLY);
    cl_mem out = buffer(c_bytes, CL_MEM_WRITE_ONLY);
    check(clEnqueueWriteBuffer(queue, left, CL_TRUE, 0, a_bytes, a, 0, NULL, NULL), "upload A");
    check(clEnqueueWriteBuffer(queue, right, CL_TRUE, 0, b_bytes, b, 0, NULL, NULL), "upload B");
    uint32_t nan = UINT32_MAX;
    check(clEnqueueFillBuffer(queue, out, &nan, sizeof nan, 0, c_bytes, 0, NULL, NULL), "clear C");
    check(clSetKernelArg(kernel, 0, sizeof s.m, &s.m), "bind M");
    check(clSetKernelArg(kernel, 1, sizeof s.n, &s.n), "bind N");
    check(clSetKernelArg(kernel, 2, sizeof s.k, &s.k), "bind K");
    check(clSetKernelArg(kernel, 3, sizeof left, &left), "bind A");
    check(clSetKernelArg(kernel, 4, sizeof right, &right), "bind B");
    check(clSetKernelArg(kernel, 5, sizeof out, &out), "bind C");
    const size_t local[] = {16, 16}, global[] = {(s.n + 15) / 16 * 16, (s.m + 15) / 16 * 16};
    check(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, NULL), "launch");
    check(clEnqueueReadBuffer(queue, out, CL_TRUE, 0, c_bytes, c, 0, NULL, NULL), "read C");
    clReleaseMemObject(out);
    clReleaseMemObject(right);
    clReleaseMemObject(left);
}

static void direct(Shape s, const float *a, const float *b, float *c) {
    if (!direct_kernel) direct_kernel = compile("opencl/direct.cl", "direct");
    multiply(direct_kernel, s, a, b, c);
}

static void tile(Shape s, const float *a, const float *b, float *c) {
    if (!tile_kernel) tile_kernel = compile("opencl/tile.cl", "tile");
    multiply(tile_kernel, s, a, b, c);
}

int main(void) {
    device = find_intel_gpu();
    if (!device) {
        fputs("No Intel OpenCL GPU with a compiler.\n", stderr);
        return 77;
    }
    cl_int status;
    context = clCreateContext(NULL, 1, &device, NULL, NULL, &status);
    check(status, "create context");
    queue = clCreateCommandQueue(context, device, 0, &status);
    check(status, "create queue");
    size_t length;
    check(clGetDeviceInfo(device, CL_DEVICE_NAME, 0, NULL, &length), "GPU name length");
    char *name = allocate(length);
    check(clGetDeviceInfo(device, CL_DEVICE_NAME, length, name, NULL), "GPU name");
    const Method methods[] = {{"direct", direct}, {"tile", tile}};
    run_experiments(name, methods, 2);
    free(name);
    clReleaseKernel(tile_kernel);
    clReleaseKernel(direct_kernel);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return 0;
}
