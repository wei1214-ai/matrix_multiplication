# Matrix Multiplication

A collection of C++ matrix multiplication benchmarks and OpenMP parallelization strategies.

## Projects

| Directory | Description |
|-----------|-------------|
| `matmul_4openmp_strategies/` | Four OpenMP strategies: static, dynamic, 2D cache-blocked tiled, and 2D cache-tiled tasking |
| `matmul_openmp_tasked/` | Asynchronous 2D cache-tiled tasking with SIMD |
| `matrix_multiplication_sequentialcode/` | Sequential (single-thread) baseline |
| `matmul_dynamic_chunk_sweep/` | Parameterized dynamic scheduling chunk-size sweep (8, 16, 256) |
| `bench_matmul_tiled_block/` | Templated tiled-block benchmark across BLOCK = 64, 128, 256 |
| `sequential_thread_scaling/` | Sequential baseline run across thread counts 1–12 |

## Build

All sources are single-file C++ programs using OpenMP. Compile with OpenMP enabled, e.g.:

```bash
# MSVC (Windows)
cl /O2 /openmp matmul_4openmp_strategies\matmul_4openmp_strategies.cpp

# GCC / Clang (Linux / MinGW)
g++ -O2 -fopenmp matmul_4openmp_strategies/matmul_4openmp_strategies.cpp -o matmul_4openmp_strategies
```

Run the resulting executable to see timing output for each strategy/size.

## Notes

- Each `.cpp` is a self-contained `main()` benchmark — no shared headers or build system.
- OpenMP (`#include <omp.h>`) is required for the parallel variants.
- `__restrict` and `alignas(64)` are used for cache-line-friendly tiling.
