cmake_minimum_required(VERSION 3.21)
project(matmul_kit LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(config Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${config}" upper)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${upper} "${CMAKE_BINARY_DIR}/bin")
endforeach()

add_library(harness STATIC native/experiment.c)
target_include_directories(harness PUBLIC native)
find_package(Threads REQUIRED)
add_executable(cpu native/cpu.c native/threads.c
    kernels/cpu/dot_product.c kernels/cpu/row_sweep.c kernels/cpu/four_workers.c)
target_link_libraries(cpu PRIVATE harness Threads::Threads)

option(KIT_REQUIRE_LIBRARIES "Require all CPU references in a distribution build" OFF)
include(cmake/CPU.cmake)

option(KIT_OPENCL "Build the Intel OpenCL worker" OFF)
if(KIT_OPENCL)
    find_package(OpenCL 1.2 REQUIRED)
    add_executable(intel native/opencl.c kernels/opencl/combined.c)
    if(MSVC)
        target_compile_definitions(intel PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    target_link_libraries(intel PRIVATE harness OpenCL::OpenCL)
    include(cmake/CLBlast.cmake)
endif()

option(KIT_CUDA "Build the NVIDIA CUDA worker" OFF)
if(KIT_CUDA)
    enable_language(CUDA)
    add_executable(nvidia kernels/cuda/direct.cu kernels/cuda/tile.cu kernels/cuda/register_tile.cu
        kernels/cuda/coalesced.cu kernels/cuda/prefetch.cu kernels/cuda/combined.cu kernels/cuda/cublas.c native/cuda.c)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(nvidia PRIVATE harness CUDA::cudart_static CUDA::cublas)
    set_target_properties(nvidia PROPERTIES CUDA_STANDARD 17 CUDA_RUNTIME_LIBRARY Static)
endif()

# A reconfigure can leave old executables on disk. Run the selected build only.
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/bin/workers.txt"
     CONTENT "cpu\n$<$<BOOL:${KIT_OPENCL}>:intel\n>$<$<BOOL:${KIT_CUDA}>:nvidia\n>")
