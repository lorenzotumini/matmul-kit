#pragma once
#include <string>
#include <vector>

struct Shape {
    int m, n, k;
};
using Multiply = void (*)(Shape, const float*, const float*, float*);
struct Method {
    const char* name;
    Multiply multiply;
};

// A worker emits tab-separated rows for the report builder.
void run_experiments(const std::string& device, const std::vector<Method>& methods);
