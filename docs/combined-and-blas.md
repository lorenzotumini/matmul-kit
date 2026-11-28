# What would you actually run?

At 64 × 64, a packed B panel can be the whole matrix. At 512 × 512, many rows can reuse the same panel. Both sizes need exactly the same mathematical operation, but it makes sense to choose a different way to do it. Each device ends with a **combined** implementation. Start at its entry point and follow one shape through the decision.

| Device | Follow the decision | What the larger paths combine | Library on that device |
| --- | --- | --- | --- |
| CPU | [Choose a path](../kernels/cpu/combined.c) | [Direct AVX/FMA tiles](../kernels/cpu/combined_direct.c) or [packed AVX-512 tiles](../kernels/cpu/combined_packed.c), with cache blocking and OpenMP where useful | [OpenBLAS](../kernels/cpu/openblas.c) |
| Intel GPU | [Choose a work-group](../kernels/opencl/combined.c) | [Shared inputs, per-thread output tiles, and next-tile prefetch](../kernels/opencl/combined.cl) | [CLBlast](../kernels/opencl/clblast.c) |
| NVIDIA GPU | [Choose and launch a block](../kernels/cuda/combined.cu) | Warp-aligned output columns, shared inputs, register tiles, and prefetch | [cuBLAS](../kernels/cuda/cublas.c) |

## Trace a 256 × 256 square

On an AVX-512-capable CPU, the combined kernel packs a B panel once for the whole team. Each worker takes different rows of A, packs its own input, then holds an 8 × 32 patch of C in registers. Two workers can use the same B panel and write different pieces of C without locks in the arithmetic loop. For a small square, the direct path can skip the copies. A CPU without the required instruction set takes the next supported path, down to portable cache blocking.

On the Intel GPU, the same 256 square selects a 64 × 64 patch. Its 16 × 8 work-items each accumulate eight rows by four columns. On NVIDIA, 32 × 8 threads also cover a 64 × 64 patch, but each thread owns eight rows by two columns. In both cases the workers split up the input loads and keep their own unfinished outputs. The shapes and thresholds come from the original laptop experiments. A different GPU can favor different choices.

## Ask a library the same question

SGEMM is the single-precision matrix multiply in BLAS. Its operation is `C = alpha × A × B + beta × C`. Set alpha to one and beta to zero and it computes our familiar C = A × B. OpenBLAS and CLBlast have row-major entry points. cuBLAS expects column-major storage. The same bytes look like transposed matrices to cuBLAS, so its adapter passes B first and A second to compute the transpose of the answer. No matrix needs to be copied for that trick.

Open **Combined vs BLAS** in the report. A point at 2× means the library returned the answer in half the time of the combined kernel on that device. A point below 1× means the handwritten path finished first. Use **View measurements** to see the two times. The GPU clock includes getting A and B onto the device and returning C to the caller. At small sizes that round trip can make quite different kernels land close together.
