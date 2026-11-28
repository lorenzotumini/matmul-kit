#include "cpu.h"
#include "cpu_features.h"
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef KIT_OPENBLAS
#include <cblas.h>
#endif

int main(void) {
    Method methods[16];
    size_t count = 0;
    methods[count++] = (Method){"dot", dot_product};
    methods[count++] = (Method){"rows", row_sweep};
    methods[count++] = (Method){"blocked", blocked};
    methods[count++] = (Method){"packed", packed};

#ifdef KIT_X86
    methods[count++] = (Method){"sse", simd_sse};
    if (matmul_has_fma()) {
        methods[count++] = (Method){"avx", simd_avx};
    }
    if (matmul_has_avx512()) {
        methods[count++] = (Method){"avx512", simd_avx512};
    }
    if (matmul_has_fma()) {
        methods[count++] = (Method){"register_avx", register_avx};
    }
#endif
#ifdef KIT_X86
    if (!matmul_has_fma()) {
        puts("note\tAVX/FMA register kernels unavailable. Combined uses cache blocking.");
    }
    if (!matmul_has_avx512()) {
        puts("note\tAVX-512 kernels unavailable on this CPU.");
    }
#else
    puts("note\tThe x86 SIMD kernels are omitted on this architecture. Combined uses cache "
         "blocking.");
#endif
    methods[count++] = (Method){"threads", four_workers};
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    methods[count++] = (Method){"openmp", openmp};
#endif
    methods[count++] = (Method){"combined", cpu_combined};
#ifdef KIT_OPENBLAS
    openblas_set_num_threads(4);
    printf("note\t%s, %s, %d configured threads\n", openblas_get_config(), openblas_get_corename(),
           openblas_get_num_threads());
    methods[count++] = (Method){"blas", openblas};
#endif
    run_experiments("CPU", methods, count);
    return 0;
}
