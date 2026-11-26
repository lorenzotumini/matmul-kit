#include "experiment.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;

struct Problem {
    Shape shape;
    std::vector<float> a, b, c;
    std::vector<double> answer;

    explicit Problem(Shape s)
        : shape(s), a(s.m * s.k), b(s.k * s.n), c(s.m * s.n), answer(s.m * s.n) {
        // Multiples of 1/8 keep every product and partial sum exactly
        // representable at the kit's sizes. Every backend gets identical inputs.
        std::mt19937 rng(42);
        for (auto* input : {&a, &b}) {
            for (auto& x : *input)
                x = (static_cast<int>(rng() % 17) - 8) / 8.0f;
        }
        for (int row = 0; row < s.m; ++row) {
            for (int col = 0; col < s.n; ++col) {
                double dot = 0;
                for (int p = 0; p < s.k; ++p)
                    dot += static_cast<double>(a[row * s.k + p]) * b[p * s.n + col];
                answer[row * s.n + col] = dot;
            }
        }
    }

    double sample(Method method) {
        std::fill(c.begin(), c.end(), std::numeric_limits<float>::quiet_NaN());
        auto start = Clock::now();
        method.multiply(shape, a.data(), b.data(), c.data());
        auto stop = Clock::now();
        for (size_t i = 0; i < c.size(); ++i) {
            if (c[i] != answer[i])
                throw std::runtime_error(std::string(method.name) +
                                         " produced an incorrect value at output " +
                                         std::to_string(i));
        }
        return std::chrono::duration<double, std::milli>(stop - start).count();
    }
};
} // namespace

void run_experiments(const std::string& device, const std::vector<Method>& methods) {
    std::cout << "device\t" << device << '\n';
    const Shape shapes[] = {{64, 64, 64}, {256, 256, 256}, {512, 512, 512}, {96, 385, 127}};
    for (Shape s : shapes) {
        Problem problem(s);
        for (Method method : methods) {
            problem.sample(method); // Warm up and check before collecting times.
            std::vector<double> times;
            for (int i = 0; i < 5; ++i)
                times.push_back(problem.sample(method));
            std::sort(times.begin(), times.end());
            std::cout << "result\t" << method.name << '\t' << s.m << '\t' << s.n << '\t' << s.k
                      << '\t' << times[2] << '\n';
        }
    }
}
