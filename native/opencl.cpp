#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include "experiment.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

static void check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " (OpenCL error " +
                                 std::to_string(status) + ")");
}

// The worker uses a single device, context and in-order queue for one run.
static cl_device_id device;
static cl_context context;
static cl_command_queue queue;

static cl_device_id find_intel_gpu() {
    cl_uint count = 0;
    cl_int status = clGetPlatformIDs(0, nullptr, &count);
    if (status == -1001) return nullptr; // CL_PLATFORM_NOT_FOUND_KHR
    check(status, "list platforms");
    std::vector<cl_platform_id> platforms(count);
    if (count) check(clGetPlatformIDs(count, platforms.data(), nullptr), "read platforms");
    for (auto platform : platforms) {
        status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &count);
        if (status == CL_DEVICE_NOT_FOUND) continue;
        check(status, "list GPUs");
        std::vector<cl_device_id> devices(count);
        check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, count, devices.data(), nullptr),
              "read GPUs");
        for (auto gpu : devices) {
            cl_uint vendor = 0;
            cl_bool available = 0, compiler = 0;
            check(clGetDeviceInfo(gpu, CL_DEVICE_VENDOR_ID, sizeof vendor, &vendor, nullptr),
                  "GPU vendor");
            check(clGetDeviceInfo(gpu, CL_DEVICE_AVAILABLE, sizeof available, &available, nullptr),
                  "GPU availability");
            check(clGetDeviceInfo(gpu, CL_DEVICE_COMPILER_AVAILABLE, sizeof compiler, &compiler,
                                  nullptr),
                  "GPU compiler");
            if (vendor == 0x8086 && available && compiler) return gpu;
        }
    }
    return nullptr;
}

struct Kernel {
    cl_kernel handle;
    explicit Kernel(const char* name) {
        std::ifstream input(std::string(name) + ".cl");
        if (!input) throw std::runtime_error(std::string("Cannot read ") + name + ".cl");
        std::string source{std::istreambuf_iterator<char>(input), {}};
        const char* text = source.c_str();
        cl_int status;
        auto program = clCreateProgramWithSource(context, 1, &text, nullptr, &status);
        check(status, "create program");
        status = clBuildProgram(program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
        if (status != CL_SUCCESS) {
            size_t length = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
            std::vector<char> log(length + 1);
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, length, log.data(),
                                  nullptr);
            clReleaseProgram(program);
            throw std::runtime_error(std::string(name) + " build failed: " + log.data());
        }
        handle = clCreateKernel(program, name, &status);
        clReleaseProgram(program);
        check(status, "create kernel");
    }
    ~Kernel() { clReleaseKernel(handle); }
};

struct Buffer {
    cl_mem handle;
    size_t bytes;
    Buffer(int count, cl_mem_flags flags) : bytes(sizeof(float) * count) {
        cl_int status;
        handle = clCreateBuffer(context, flags, bytes, nullptr, &status);
        check(status, "allocate buffer");
    }
    ~Buffer() { clReleaseMemObject(handle); }
    void write(const float* values) {
        check(clEnqueueWriteBuffer(queue, handle, CL_TRUE, 0, bytes, values, 0, nullptr, nullptr),
              "upload input");
    }
};

template <bool tiled> static void multiply(Shape s, const float* a, const float* b, float* c) {
    static Kernel kernel(tiled ? "tile" : "direct"); // Built on the warmup call.
    Buffer left(s.m * s.k, CL_MEM_READ_ONLY), right(s.k * s.n, CL_MEM_READ_ONLY);
    Buffer out(s.m * s.n, CL_MEM_WRITE_ONLY);
    left.write(a);
    right.write(b);
    const uint32_t nan = 0xffffffff;
    check(
        clEnqueueFillBuffer(queue, out.handle, &nan, sizeof nan, 0, out.bytes, 0, nullptr, nullptr),
        "clear output");
    check(clSetKernelArg(kernel.handle, 0, sizeof s.m, &s.m), "bind M");
    check(clSetKernelArg(kernel.handle, 1, sizeof s.n, &s.n), "bind N");
    check(clSetKernelArg(kernel.handle, 2, sizeof s.k, &s.k), "bind K");
    check(clSetKernelArg(kernel.handle, 3, sizeof(cl_mem), &left.handle), "bind A");
    check(clSetKernelArg(kernel.handle, 4, sizeof(cl_mem), &right.handle), "bind B");
    check(clSetKernelArg(kernel.handle, 5, sizeof(cl_mem), &out.handle), "bind C");
    const size_t local[] = {16, 16};
    const size_t global[] = {static_cast<size_t>((s.n + 15) / 16 * 16),
                             static_cast<size_t>((s.m + 15) / 16 * 16)};
    check(clEnqueueNDRangeKernel(queue, kernel.handle, 2, nullptr, global, local, 0, nullptr,
                                 nullptr),
          "launch");
    check(clEnqueueReadBuffer(queue, out.handle, CL_TRUE, 0, out.bytes, c, 0, nullptr, nullptr),
          "read output");
}

int main() try {
    device = find_intel_gpu();
    if (!device) {
        std::cerr << "No Intel OpenCL GPU with a compiler.\n";
        return 77;
    }
    cl_int status;
    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    check(status, "create context");
    queue = clCreateCommandQueue(context, device, 0, &status);
    check(status, "create queue");
    size_t length;
    check(clGetDeviceInfo(device, CL_DEVICE_NAME, 0, nullptr, &length), "GPU name length");
    std::vector<char> name(length + 1);
    check(clGetDeviceInfo(device, CL_DEVICE_NAME, length, name.data(), nullptr), "GPU name");
    run_experiments(name.data(), {{"direct", multiply<false>}, {"tile", multiply<true>}});
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
