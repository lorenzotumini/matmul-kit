# How many times can we use one load?

Say a row of B contains 512 floats. The row sweep reads them in order, then moves to the next row of B. By the time it starts the next output row, it has walked through an entire matrix. We need those same floats again. Where are they now?

## Give the cache a smaller problem

Imagine covering C with a sheet of paper that has a square window cut into it. Fill just that window. For the next piece of the dot product, leave the window where it is and slide along the shared dimension of A and B. The pieces you are using together now have a chance to stay in cache. This is **blocking**. Inside the three tile loops is the same row sweep as before. Start at the innermost loop and read outward. [Cache blocks](../kernels/cpu/blocked.c)

A tile is a rectangle on the page, but it usually has gaps in memory. A 128-column panel cut from a 512-column B has 384 unwanted floats between the end of one panel row and the start of the next. **Packing** copies the useful pieces into a new buffer, row after row. Later rows of A get to read that compact panel. They have to reuse it enough to pay for the copy. Try **Packing** in the report to see what happened at each size. [Packed B panel](../kernels/cpu/packed.c)

## One instruction, several columns

With a single value from A, four neighboring columns can advance independently.

~~~text
B columns        0        1        2        3
B values       [ b0       b1       b2       b3  ]
A broadcast    [  a        a        a        a  ]
C update       [ c0+a*b0  c1+a*b1  c2+a*b2  c3+a*b3 ]
~~~

Those four slots are SIMD *lanes*. They are four outputs within one CPU thread. The SSE file loads four floats, multiplies them by a broadcast value, adds the products to the four running sums, then stores the vector. Look at column 384 of our 385-column example. It sits outside the last complete group, so a short scalar loop finishes it. [Four-lane SSE](../kernels/cpu/simd_sse.c)

An optimizing compiler can discover independent iterations in ordinary C and emit vector instructions itself. The row sweep makes that easier because both B and C advance one float at a time. In the explicit SIMD files you can read the instruction width directly in the source. The eight-lane version also uses fused multiply-add, which computes a product plus a sum with one final rounding. The sixteen-lane version does the same work twice as wide. All three traverse the same rows. [Eight-lane AVX/FMA](../kernels/cpu/simd_avx.c) · [Sixteen-lane AVX-512/FMA](../kernels/cpu/simd_avx512.c)

## Keep the answer in registers

The vector sweep still reads and writes C for every step along K. Turn the loop inside out once more. Pick four output rows and sixteen output columns. Two eight-lane vectors hold one row of this patch, so eight vectors can hold all 64 running sums. At each depth step, load the same two vectors of B once, then use them with four different values from A. Only after the last depth step do the finished sums go back to C. [Register tile](../kernels/cpu/register_avx.c)

Cache tiles keep input data nearby across loop iterations. This register tile also keeps unfinished output inside the processor while it accumulates. Both ideas can fit inside one multiply. [Putting the pieces together](combined-and-blas.md)
