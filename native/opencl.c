#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include "opencl_plan.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static cl_device_id device;
static cl_context context;
static cl_command_queue queue;
// One description controls both compilation and launch geometry.
typedef struct {
    const char *source, *name, *flags;
    size_t workers_x, workers_y, output_cols, output_rows;
    cl_kernel kernel;
} KernelPlan;

#define CL12 "-cl-std=CL1.2"
#define COMBINED_FLAGS CL12 " -DWX=16 -DWY=8 -DRN=4 -DPREFETCH=1"
static KernelPlan plans[] = {
    [DIRECT] = {"opencl/direct.cl", "direct", CL12, 16, 16, 16, 16},
    [TILE] = {"opencl/tile.cl", "tile", CL12, 16, 16, 16, 16},
    [REGISTER_TILE] = {"opencl/register_tile.cl", "register_tile", CL12, 16, 16, 32, 32},
    [COMBINED_32] = {"opencl/combined.cl", "combined", COMBINED_FLAGS " -DRM=4", 16, 8, 64, 32},
    [COMBINED_64] = {"opencl/combined.cl", "combined", COMBINED_FLAGS " -DRM=8", 16, 8, 64, 64},
};

#ifdef KIT_CLBLAST
static void prepare_clblast(const char *driver) {
    const char *user = getenv("CLBLAST_BUILD_OPTIONS");
    // An older Intel compiler crashes lowering its optional builtin_assume hint.
    // CLBlast 1.7.0 appends its own flags directly, so retain a trailing space.
    const char *suffix = strcmp(driver, "30.0.100.9864") == 0 ? " -D__has_builtin(x)=0 " : " ";
    size_t bytes = strlen(user ? user : "") + strlen(suffix) + 1;
    char *options = allocate(bytes);
    snprintf(options, bytes, "%s%s", user ? user : "", suffix);

#ifdef _WIN32
    int error = _putenv_s("CLBLAST_BUILD_OPTIONS", options);
#else
    int error = setenv("CLBLAST_BUILD_OPTIONS", options, 1);
#endif
    if (error) {
        fputs("Cannot set CLBlast compiler options.\n", stderr);
        exit(EXIT_FAILURE);
    }
    printf("note\tCLBlast 1.7.0, default tuning database, driver %s, build options [%s]\n", driver,
           options);
    free(options);
}
void launch_clblast(Shape s, cl_mem a, cl_mem b, cl_mem c, cl_command_queue *queue);
#endif

static void check(cl_int status, const char *operation) {
    if (status != CL_SUCCESS) {
        fprintf(stderr, "%s (OpenCL error %d)\n", operation, status);
        exit(EXIT_FAILURE);
    }
}

static cl_device_id find_intel_gpu(void) {
    cl_uint count;
    cl_int status = clGetPlatformIDs(0, NULL, &count);
    if (status == -1001) {
        return NULL; // CL_PLATFORM_NOT_FOUND_KHR
    }
    check(status, "list platforms");
    if (!count) {
        return NULL;
    }
    cl_platform_id *platforms = allocate(count * sizeof *platforms);
    check(clGetPlatformIDs(count, platforms, NULL), "read platforms");
    cl_device_id selected = NULL;
    for (cl_uint i = 0; i < count && !selected; ++i) {
        cl_uint n;
        status = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &n);
        if (status == CL_DEVICE_NOT_FOUND) {
            continue;
        }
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

static cl_kernel compile(const char *path, const char *name, const char *flags) {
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
    status = clBuildProgram(program, 1, &device, flags, NULL, NULL);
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

static void dispatch(Variant variant, Shape s, cl_mem left, cl_mem right, cl_mem out) {
#ifdef KIT_CLBLAST
    if (variant == LIBRARY) {
        launch_clblast(s, left, right, out, &queue);
        return;
    }
#endif
    KernelPlan *plan = &plans[variant];
    if (!plan->kernel) {
        plan->kernel = compile(plan->source, plan->name, plan->flags);
    }
    cl_kernel kernel = plan->kernel;
    check(clSetKernelArg(kernel, 0, sizeof s.m, &s.m), "bind M");
    check(clSetKernelArg(kernel, 1, sizeof s.n, &s.n), "bind N");
    check(clSetKernelArg(kernel, 2, sizeof s.k, &s.k), "bind K");
    check(clSetKernelArg(kernel, 3, sizeof left, &left), "bind A");
    check(clSetKernelArg(kernel, 4, sizeof right, &right), "bind B");
    check(clSetKernelArg(kernel, 5, sizeof out, &out), "bind C");
    const size_t local[] = {plan->workers_x, plan->workers_y};
    const size_t global[] = {
        ((s.n + plan->output_cols - 1) / plan->output_cols) * plan->workers_x,
        ((s.m + plan->output_rows - 1) / plan->output_rows) * plan->workers_y,
    };
    check(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, NULL), "launch");
}

static void multiply(Variant variant, Shape s, const float *a, const float *b, float *c) {
    size_t a_bytes = s.m * s.k * sizeof *a;
    size_t b_bytes = s.k * s.n * sizeof *b;
    size_t c_bytes = s.m * s.n * sizeof *c;
    cl_mem left = buffer(a_bytes, CL_MEM_READ_ONLY);
    cl_mem right = buffer(b_bytes, CL_MEM_READ_ONLY);
    cl_mem out = buffer(c_bytes, CL_MEM_READ_WRITE);
    check(clEnqueueWriteBuffer(queue, left, CL_TRUE, 0, a_bytes, a, 0, NULL, NULL), "upload A");
    check(clEnqueueWriteBuffer(queue, right, CL_TRUE, 0, b_bytes, b, 0, NULL, NULL), "upload B");
    uint32_t nan = UINT32_MAX;
    check(clEnqueueFillBuffer(queue, out, &nan, sizeof nan, 0, c_bytes, 0, NULL, NULL), "clear C");
    cl_event start, stop;
    check(clEnqueueMarkerWithWaitList(queue, 0, NULL, &start), "start marker");
    dispatch(variant, s, left, right, out);
    check(clEnqueueMarkerWithWaitList(queue, 0, NULL, &stop), "stop marker");
    check(clWaitForEvents(1, &stop), "wait for computation");
    cl_ulong start_time, stop_time;
    check(clGetEventProfilingInfo(start, CL_PROFILING_COMMAND_END, sizeof start_time, &start_time, NULL), "start time");
    check(clGetEventProfilingInfo(stop, CL_PROFILING_COMMAND_END, sizeof stop_time, &stop_time, NULL), "stop time");
    device_elapsed_ms = (stop_time - start_time) * 1e-6;
    clReleaseEvent(start);
    clReleaseEvent(stop);
    // A blocking read on this in-order queue waits for all library kernels, including
    // postprocessing.
    check(clEnqueueReadBuffer(queue, out, CL_TRUE, 0, c_bytes, c, 0, NULL, NULL), "read C");
    clReleaseMemObject(out);
    clReleaseMemObject(right);
    clReleaseMemObject(left);
}

static void direct(Shape s, const float *a, const float *b, float *c) {
    multiply(DIRECT, s, a, b, c);
}

static void tile(Shape s, const float *a, const float *b, float *c) {
    multiply(TILE, s, a, b, c);
}

static void register_tile(Shape s, const float *a, const float *b, float *c) {
    multiply(REGISTER_TILE, s, a, b, c);
}

static void combined(Shape s, const float *a, const float *b, float *c) {
    multiply(combined_variant(s), s, a, b, c);
}

#ifdef KIT_CLBLAST
static void blas(Shape s, const float *a, const float *b, float *c) {
    multiply(LIBRARY, s, a, b, c);
}
#endif

int main(void) {
    device = find_intel_gpu();
    if (!device) {
        fputs("No Intel OpenCL GPU with a compiler.\n", stderr);
        return 77;
    }
    cl_int status;
    context = clCreateContext(NULL, 1, &device, NULL, NULL, &status);
    check(status, "create context");
    queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &status);
    check(status, "create queue");
    size_t length;
    check(clGetDeviceInfo(device, CL_DEVICE_NAME, 0, NULL, &length), "GPU name length");
    char *name = allocate(length);
    check(clGetDeviceInfo(device, CL_DEVICE_NAME, length, name, NULL), "GPU name");
#ifdef KIT_CLBLAST
    char driver[256];
    check(clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof driver, driver, NULL),
          "driver version");
    prepare_clblast(driver);
#endif
    const Method methods[] = {
        {"direct", direct},     {"tile", tile}, {"register_tile", register_tile},
        {"combined", combined},
#ifdef KIT_CLBLAST
        {"blas", blas},
#endif
    };
    run_experiments(name, methods, sizeof methods / sizeof methods[0]);
    free(name);
    for (size_t i = 0; i < sizeof plans / sizeof plans[0]; ++i) {
        if (plans[i].kernel) {
            clReleaseKernel(plans[i].kernel);
        }
    }
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return 0;
}
