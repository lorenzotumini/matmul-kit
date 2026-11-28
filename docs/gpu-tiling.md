# Sharing a tile on a GPU

On a GPU we can assign a single output to each thread. Its coordinates tell it which row of A and column of B to read. Inside the thread is the same dot product we started with. But consider two threads next to each other in one output row. Both need the same values from A. And two threads stacked in an output column need the same values from B.

**Shared tile** groups threads into a 16 × 16 square. Each thread brings one A value and one B value into storage shared by the group. Once the group has loaded both tiles, each thread can perform 16 multiply-adds toward its own output. It can read values its neighbors brought in. The group then slides along the shared dimension and repeats.

There are two waits in the code. The first lets everyone finish loading before anyone uses a neighbor’s value. The second lets everyone finish reading before anyone overwrites the tile. At a ragged edge even a thread whose output lies outside C has to take part. It can contribute a zero for a missing input and skip the final store. The rectangular workload in the report exercises those edges. With 385 output columns, the final group has a single valid column, and with K = 127 the final input tile has 15 valid depth positions.

Between the two waits is a short dot product. Here it is in the OpenCL implementation.

```c
for (int i = 0; i < TILE; ++i)
    sum += a_tile[y][i] * b_tile[i][x];
```

Pick `a_tile[2][5]`. Every thread with `y = 2` uses that value when `i = 5`, each for a different output column. One cooperative load supplies sixteen multiplications. CUDA calls this storage *shared memory*. OpenCL calls it *local memory*. Follow the same value through both tiled kernels below.

| Technique | CUDA | OpenCL |
| --- | --- | --- |
| One output per thread | [direct.cu](../kernels/cuda/direct.cu) | [direct.cl](../kernels/opencl/direct.cl) |
| Reuse a shared tile | [tile.cu](../kernels/cuda/tile.cu) | [tile.cl](../kernels/opencl/tile.cl) |

## Give one thread four answers

The group has 256 threads. Can it produce a 32 × 32 output tile? Yes, if each thread takes four outputs. Give one thread two neighboring rows and two neighboring columns. At each depth step it can make four updates from just two A values and two B values.

~~~c
sum00 += a0 * b0;
sum01 += a0 * b1;
sum10 += a1 * b0;
sum11 += a1 * b1;
~~~

The group still advances 16 positions along K. It now needs a 32 × 16 patch of A and a 16 × 32 patch of B. Each patch contains 512 values, so each of the 256 threads brings in two values per input. The coordinates a thread *loads* and the outputs it *owns* serve different purposes. Near an edge, each of its four final stores needs its own bounds check. [CUDA register tile](../kernels/cuda/register_tile.cu) · [OpenCL register tile](../kernels/opencl/register_tile.cl)

## Fetch the next tile early

Follow the two barriers in the CUDA register tile. The current inputs are still being read, but each thread already knows where its next inputs live. It can request them now, hold them in private registers, and publish them to shared memory once every reader is finished. This keeps the same 2 × 2 ownership and arithmetic. The load schedule changes. More live registers have a cost, so compare **CUDA prefetch** with the register-tiled baseline in the report. [Prefetch](../kernels/cuda/prefetch.cu)

The CUDA coalesced kernel changes output ownership. The second output column is sixteen positions away from the first, letting neighboring lanes write neighboring columns in the same store. Choose **CUDA coalesced stores** in the report to compare it with the original register tile. [CUDA coalesced kernel](../kernels/cuda/coalesced.cu)

## Read the tiling curves

Select **GPU tiling** in the report. For each point, divide the direct kernel’s full-call time by the tiled kernel’s full-call time **on the same device**. A point at 0.8× means the tiled call took 1.25 times as long. A point at 2× means it finished in half the time. The two GPUs can land on different sides of the equal-time line at the same size.

The clock starts with A and B in host memory and stops when the finished C is back. It includes fresh buffers, copies and synchronization. The Intel GPU shares physical RAM with the CPU, but these kernels still use explicit OpenCL buffers and copies. Select a workload in **Time by technique** to compare elapsed milliseconds across the devices directly.
