target_sources(cpu PRIVATE native/cpu_features.c kernels/cpu/blocked.c
    kernels/cpu/packed.c kernels/cpu/combined.c)

# LLVM's Windows installer places the import library next to clang's bin directory.
if(WIN32 AND CMAKE_C_COMPILER_ID STREQUAL "Clang" AND MSVC)
    get_filename_component(llvm_bin "${CMAKE_C_COMPILER}" DIRECTORY)
    find_library(OpenMP_omp_LIBRARY libomp HINTS "${llvm_bin}/../lib")
    if(OpenMP_omp_LIBRARY)
        set(OpenMP_C_FLAGS "/clang:-fopenmp")
        set(OpenMP_C_LIB_NAMES omp)
    endif()
endif()
find_package(OpenMP QUIET COMPONENTS C)
if(OpenMP_C_FOUND)
    target_sources(cpu PRIVATE kernels/cpu/openmp.c)
    target_link_libraries(cpu PRIVATE OpenMP::OpenMP_C)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    target_sources(cpu PRIVATE kernels/cpu/simd_sse.c kernels/cpu/simd_avx.c
        kernels/cpu/simd_avx512.c kernels/cpu/register_avx.c
        kernels/cpu/combined_direct.c kernels/cpu/combined_packed.c)
    target_compile_definitions(cpu PRIVATE KIT_X86 MATMUL_HAVE_CPU_DIRECT MATMUL_HAVE_CPU_PACKED)
    if(MSVC)
        set(avx "/arch:AVX2;/fp:strict")
        set(avx512 "/arch:AVX512;/fp:strict")
    else()
        set(avx "-mavx;-mfma;-ffp-contract=off")
        set(avx512 "-mavx512f;-mfma;-ffp-contract=off")
        target_link_libraries(cpu PRIVATE m)
    endif()
    # Keep the dispatcher and scalar files executable on older CPUs.
    set_source_files_properties(kernels/cpu/simd_avx.c kernels/cpu/register_avx.c
        kernels/cpu/combined_direct.c PROPERTIES COMPILE_OPTIONS "${avx}")
    set_source_files_properties(kernels/cpu/simd_avx512.c kernels/cpu/combined_packed.c
        PROPERTIES COMPILE_OPTIONS "${avx512}")
endif()

find_path(KIT_CBLAS_INCLUDE cblas.h HINTS "${OPENBLAS_ROOT}" ENV OPENBLAS_ROOT
    PATH_SUFFIXES include include/openblas openblas)
find_library(KIT_OPENBLAS_LIB NAMES openblas libopenblas HINTS "${OPENBLAS_ROOT}" ENV OPENBLAS_ROOT PATH_SUFFIXES lib)
if(KIT_OPENBLAS_LIB AND KIT_CBLAS_INCLUDE)
    target_sources(cpu PRIVATE kernels/cpu/openblas.c)
    target_include_directories(cpu PRIVATE "${KIT_CBLAS_INCLUDE}")
    target_link_libraries(cpu PRIVATE "${KIT_OPENBLAS_LIB}")
    target_compile_definitions(cpu PRIVATE KIT_OPENBLAS)
elseif(KIT_REQUIRE_LIBRARIES)
    message(FATAL_ERROR "Install OpenBLAS or set OPENBLAS_ROOT to its installation directory.")
endif()
if(KIT_REQUIRE_LIBRARIES AND NOT OpenMP_C_FOUND)
    message(FATAL_ERROR "OpenMP is required in the distribution build.")
endif()
