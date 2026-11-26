#include "experiment.hpp"
#include <cuda_runtime_api.h>
#include <iostream>
#include <stdexcept>

void launch_cuda(bool, Shape, const float*, const float*, float*);

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
    float* data = nullptr;
    size_t bytes;
    explicit Buffer(size_t count) : bytes(count * sizeof(float)) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), bytes));
    }
    ~Buffer() { cudaFree(data); }
};

template <bool tiled> static void multiply(Shape s, const float* a, const float* b, float* c) {
    Buffer left(s.m * s.k), right(s.k * s.n), out(s.m * s.n);
    check(cudaMemcpy(left.data, a, left.bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(right.data, b, right.bytes, cudaMemcpyHostToDevice));
    check(cudaMemset(out.data, 0xff, out.bytes));
    launch_cuda(tiled, s, left.data, right.data, out.data);
    check(cudaGetLastError());
    check(cudaMemcpy(c, out.data, out.bytes, cudaMemcpyDeviceToHost));
}

int main() try {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
        (status == cudaSuccess && count == 0)) {
        std::cerr << "No CUDA device with a compatible driver.\n";
        return 77;
    }
    check(status);
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    run_experiments(device.name, {{"direct", multiply<false>}, {"tile", multiply<true>}});
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
