# One matrix product, three ways to share the work

Pick one number in a matrix product. A row of A tells you which values to take from A. A column of B tells you which values to take from B. Multiply the pairs and add them. For the matrices below, the top left entry is `2 × 1 + 3 × 4 = 14`.

```text
    A              B                 C
              ┌ 1  2  3 ┐
[ 2  3 ]   ×  └ 4  5  6 ┘   =   [ 14  19  24 ]
```

There are several sensible orders in which to do this little job. They give the same three answers. They ask quite different things of the machine.

## Finish a column, or sweep a row?

The first CPU kernel calculates 14, writes it down, then starts on 19. Its inner loop follows one column of B down the page.

```cpp
for (int p = 0; p < s.k; ++p)
    sum += a[row * s.k + p] * b[p * s.n + col];
```

The arrays in this kit store rows consecutively. In memory B looks like `[1 2 3 | 4 5 6]`. To make 14, the loop reads 1 and then 4. On a matrix with 512 columns those two reads would be 512 floats apart. A CPU fetches adjacent bytes together in a cache line. Stepping across the array this way can leave much of each fetched line waiting for a later column.

Look again at the 2 in A. All three answers need it. We could keep that 2 for a moment and multiply it across the whole first row of B, giving `[2 4 6]`. Then add three times B’s second row, `[12 15 18]`. There are our answers, `[14 19 24]`.

```cpp
for (int p = 0; p < s.k; ++p) {
    float value = a[row * s.k + p];
    for (int col = 0; col < s.n; ++col)
        c[row * s.n + col] += value * b[p * s.n + col];
}
```

Now B and C both advance by one float. Each C entry holds a partial answer, which is why the kernel zeros the row before it starts. The neighboring columns are also independent. The compiler may be able to update several in one vector instruction. Compare **Dot product** and **Row sweep** in the report, then read their loops in [cpu.cpp](kernels/cpu.cpp).

## Give each worker some rows

Suppose two people are doing the multiplication on paper. Both can read B. If each gets half the output rows, they can write down their answers without asking what the other person has finished.

**Four workers** does exactly that with four CPU threads. The important line is the call to `multiply_rows`. It's the very same function used for **Row sweep**. Each thread gets a different interval of rows. There are no locks in the multiply because the output intervals never overlap.

Creating and joining the threads costs time. In the report, switch from the smallest square to the largest one and watch the gap between these two methods. The larger matrix gives each worker more arithmetic to do for the cost of starting it. [CPU implementations](kernels/cpu.cpp)

## Let a group of GPU threads share inputs

On a GPU we can assign a single output to each thread. Its coordinates tell it which row of A and column of B to read. Inside the thread is the same dot product we started with. But consider two threads next to each other in one output row. Both need the same values from A. And two threads stacked in an output column need the same values from B.

**Shared tile** groups threads into a 16 × 16 square. Each thread brings one A value and one B value into storage shared by the group. Once the group has loaded both tiles, each thread can perform 16 multiply-adds toward its own output. It can read values its neighbors brought in. The group then slides along the shared dimension and repeats.

There are two waits in the code. The first lets everyone finish loading before anyone uses a neighbor’s value. The second lets everyone finish reading before anyone overwrites the tile. At a ragged edge even a thread whose output lies outside C has to take part. It can contribute a zero for a missing input and skip the final store. The rectangular workload in the report exercises those edges.

CUDA calls this storage *shared memory*. OpenCL calls it *local memory*. Look for the same two waits and the same little dot product in both kernels. [CUDA kernels](kernels/cuda.cu) · [Direct OpenCL](kernels/direct.cl) · [Tiled OpenCL](kernels/tile.cl)

## Read a result

The report asks one question across devices. Starting with ordinary arrays in host memory, how long does a call take to return a finished C? GPU calls include allocation, explicit copies, output initialization and readback. That also applies to the Intel GPU, even though it shares physical memory with the CPU. A small multiply can finish so quickly that moving and preparing the data determines most of the time.

Each worker warms up, then measures five full calls. It checks every output after each call. The median drives the chart. All implementations receive the same deterministic, single-precision inputs. Values are small multiples of one eighth, so at these sizes every partial sum is exactly representable. An independent double-precision calculation supplies the expected answer.

Try comparing one pair at a time. Row sweep and four workers change the number of CPU workers. The two methods within either GPU group change how neighboring threads share inputs. A shorter bar tells you which change helped for that workload on the device you actually ran.
