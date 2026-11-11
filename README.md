# openmp-kernels

A collection of small, self-contained OpenMP programs in C++ that show common parallel patterns on arrays, matrices and images. Each program contains a serial baseline, one or more OpenMP versions, a correctness check against the serial result, and a timing table (time, speedup and parallel efficiency across thread counts).

## Programs

### Arrays and reductions

| Program | What it does |
|---|---|
| `vector_add` | Element-wise `c[i] = a[i] + b[i]` with `parallel for`, from 10^5 to 10^8 elements. |
| `array_sum` | Sums an array. Shows the data race in an unsynchronised sum, then fixes it with `reduction`, `atomic` and `critical` and compares their cost. |
| `min_max` | Finds the maximum and minimum and the index where each occurs, using built-in `max`/`min` reductions, a user-defined `(value, index)` reduction, per-thread partial results, and a `critical` section. |
| `even_odd_count` | Counts even and odd elements with a two-variable `reduction(+:even, odd)` and compares it with `atomic` updates. |
| `histogram` | Frequency count of values 0-9 with `atomic`, `critical`, array-section reduction and private per-thread bins. |

### Searching and sorting

| Program | What it does |
|---|---|
| `array_search` | Finds the first occurrence of a value, either by scanning everything with `reduction(min)` or by stopping early once an earlier match is known. |
| `parallel_sort` | Parallel bubble sort using odd-even transposition: alternating phases of independent compare-exchanges separated by barriers. Speedup is measured against the same algorithm on one thread; plain serial bubble sort and `std::sort` are shown for reference. |
| `merge_sort` | Recursive merge sort using OpenMP tasks and `taskwait`, with a serial cutoff for small sub-arrays and a sweep over cutoff values. |

### Matrices and images

| Program | What it does |
|---|---|
| `matrix_add` | Matrix addition, parallelising only the outer loop versus `collapse(2)`, on small, very wide and large matrices. |
| `matrix_multiply` | Naive matrix multiplication with the outer loop or `collapse(2)` parallelised, plus an `i-k-j` loop-order variant with better memory access. |
| `matrix_transpose` | Out-of-place transpose (plain, `collapse(2)`, tiled) and an in-place transpose with dynamic scheduling. |
| `convolution_2d` | Applies a 3x3 filter (box blur, Gaussian blur, sharpen, Sobel) to a grayscale image using valid positions only. |

### Scheduling

| Program | What it does |
|---|---|
| `loop_scheduling` | Compares `static`, `dynamic` and `guided` schedules on uniform, sawtooth, ramp and clustered workloads, and sweeps the chunk size. |

## Build

Requires `g++` with OpenMP support (GCC 9 or newer recommended) and `make`.

```
make
```

Binaries are placed in `build/`.

## Run

```
./build/vector_add
./build/merge_sort --threads=1,2,4
./build/histogram --quick
```

Options accepted by every program:

- `--threads=1,2,4,8` thread counts to sweep (default `1,2,4,8`)
- `--quick` smaller problem sizes for a fast run

To run everything and save the output of each program under `results/`:

```
make bench
```

## Results

The output of a full run is saved in `results/`, one text file per program (produced by `make bench`).

## How results are measured

- Each timing is the best of several runs after one untimed warm-up run.
- Speedup is `serial time / parallel time` and efficiency is `speedup / threads`. Every parallel result is compared with the serial result, and the `check` column shows `ok` or `FAIL`.
- Sizes that would not fit in free memory are skipped with a note (the 10^8 vector addition needs about 2.4 GB).

## Reading the results

- Simple streaming loops (`vector_add`, `matrix_add`, `array_sum`, `min_max`, `histogram`) are limited by memory bandwidth, so speedup levels off after a few threads. Compute-heavy programs (`matrix_multiply`, `loop_scheduling`, `even_odd_count`) scale much closer to the thread count.
- Efficiency above 100% is possible, usually from cache effects. `matrix_multiply` with `i-j-k` order at 1024 and the plain `matrix_transpose` baseline are the clearest cases: their strided memory access is slow on one thread, so the tiled and parallel versions look better than linear.
- Tiling is the biggest win in `matrix_transpose`: it keeps both reads and writes cache-friendly and beats the plain loops at every thread count.
- Thread counts above the number of physical cores gain little, and tiny inputs (for example 10^4 elements) can get slower with more threads because starting threads and tasks costs more than the work itself.
- The unsynchronised sum in `array_sum` loses updates and prints a wrong total on every run. The exact wrong value can repeat from run to run.
- `atomic` and `critical` serialise the updates, so they are much slower than `reduction` in every program that compares them.

## Layout

```
include/common.hpp   timing, result tables, argument parsing, data generation
src/                 one source file per program
Makefile
```
