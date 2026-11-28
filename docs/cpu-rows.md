# One row, several ways to compute it

Pick one number in a matrix product. A row of A tells you which values to take from A. A column of B tells you which values to take from B. Multiply the pairs and add them. For the matrices below, the top left entry is `2 × 1 + 3 × 4 = 14`.

```text
    A              B                 C
              ┌ 1  2  3 ┐
[ 2  3 ]   ×  └ 4  5  6 ┘   =   [ 14  19  24 ]
```

There are several sensible orders in which to do this little job. They give the same three answers. They ask quite different things of the machine.

## Finish a column, or sweep a row?

The first CPU kernel calculates 14, writes it down, then starts on 19. Its inner loop follows one column of B down the page.

```c
for (int p = 0; p < s.k; ++p)
    sum += a[row * s.k + p] * b[p * s.n + col];
```

The arrays in this kit store rows consecutively. In memory B looks like `[1 2 3 | 4 5 6]`. To make 14, the loop reads 1 and then 4. On a matrix with 512 columns those two reads would be 512 floats apart. A CPU fetches adjacent bytes together in a cache line. Stepping across the array this way can leave much of each fetched line waiting for a later column.

Look again at the 2 in A. All three answers need it. We could keep that 2 for a moment and multiply it across the whole first row of B, giving `[2 4 6]`. Then add three times B’s second row, `[12 15 18]`. There are our answers, `[14 19 24]`.

```c
for (int p = 0; p < s.k; ++p) {
    float value = a[row * s.k + p];
    for (int col = 0; col < s.n; ++col)
        c[row * s.n + col] += value * b[p * s.n + col];
}
```

Now B and C both advance by one float. Each C entry holds a partial answer, which is why the kernel zeros the row before it starts. The neighboring columns are also independent. The compiler may be able to update several in one vector instruction. Compare **Dot product** and **Row sweep** in the report, then trace the innermost loop in each file. [Dot product](../kernels/cpu/dot_product.c) · [Row sweep](../kernels/cpu/row_sweep.c)

## Give each worker some rows

Suppose two people are doing the multiplication on paper. Both can read B. If each gets half the output rows, they can write down their answers without asking what the other person has finished.

**Four workers** does exactly that with four CPU threads. The important line is the call to `row_sweep`. It runs the single-threaded kernel on a smaller matrix whose first row starts at the worker’s offset. Each thread gets a different interval of rows. There are no locks in the multiply because the output intervals never overlap.

Creating and joining the threads costs time. In the report, switch from the smallest square to the largest one and watch the gap between these two methods. The larger matrix gives each worker more arithmetic to do for the cost of starting it. [Four-worker implementation](../kernels/cpu/four_workers.c)

In **Speedup as matrices grow**, choose **Threading**. A point at 2× means the four workers completed the same multiply in half the time of one worker. Try **Loop order** to see a different comparison on the same three square sizes.

OpenMP offers a shorter spelling. A parallel loop assigns output rows to four workers, each calling the same row sweep. The OpenMP runtime can reuse its team across calls. Compare **OpenMP rows** with **Threading** to see how the cost of dividing up a small job changes. [OpenMP row loop](../kernels/cpu/openmp.c)

What happens when a row sweep outgrows the cache? [How many times can we use one load?](cpu-reuse.md)
