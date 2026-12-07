#include <iostream>
#include <vector>
#include <iomanip>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <omp.h>

using real = double;

struct TestDimension { int m; int n; };

// Strategy 4: Asynchronous 2D Cache-Tiled Tasking (BLOCK = 128) + Contiguous B-Tile + SIMD
void matmul_tasked(const real* __restrict a, const real* __restrict b, real* __restrict c, size_t m, size_t n) {
    constexpr size_t BLOCK = 128;
#pragma omp parallel
    {
#pragma omp single
        {
            for (size_t ii = 0; ii < m; ii += BLOCK) {
                for (size_t jj = 0; jj < n; jj += BLOCK) {
#pragma omp task firstprivate(ii, jj)
                    {
                        const size_t i_end = std::min(ii + BLOCK, m);
                        const size_t j_end = std::min(jj + BLOCK, n);
                        const size_t j_len = j_end - jj;

                        alignas(64) real b_tile[BLOCK * BLOCK];

                        for (size_t kk = 0; kk < n; kk += BLOCK) {
                            const size_t k_end = std::min(kk + BLOCK, n);
                            const size_t k_len = k_end - kk;

                            for (size_t k = 0; k < k_len; ++k) {
                                for (size_t j = 0; j < j_len; ++j) {
                                    b_tile[k * BLOCK + j] = b[(kk + k) * n + (jj + j)];
                                }
                            }

                            for (size_t i = ii; i < i_end; ++i) {
                                for (size_t k = 0; k < k_len; ++k) {
                                    const real a_ik = a[i * n + (kk + k)];
                                    const real* __restrict b_row = &b_tile[k * BLOCK];
                                    real* __restrict c_row = &c[i * n + jj];
#pragma omp simd
                                    for (size_t j = 0; j < j_len; ++j) {
                                        c_row[j] += a_ik * b_row[j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

int main() {
    // Warm up OpenMP thread pool before timing
    volatile int warmup = 0;
#pragma omp parallel
    {
#pragma omp atomic
        warmup++;
    }

    std::vector<TestDimension> test_sizes = {
        { 1000, 500 },{ 1500, 750 },{ 2000, 1000 },{ 2500, 1250 },{ 3000, 1500 }
    };

    constexpr int NUM_RUNS = 4;

    std::cout << "OpenMP Threads: " << omp_get_max_threads() << "\n\n";
    std::cout << std::left
        << std::setw(16) << "Matrix Size"
        << std::setw(10) << "Run"
        << std::setw(16) << "Tasked (s)" << "\n";
    std::cout << std::string(42, '-') << "\n";

    for (const auto& dim : test_sizes) {
        const size_t m = dim.m;
        const size_t n = dim.n;

        // Allocate and initialize before timing
        std::vector<real> A(m * n, 1.5);  // m x n
        std::vector<real> B(n * n, 2.0);  // n x n
        std::vector<real> C(m * n, 0.0);  // m x n

        const real* __restrict a = A.data();
        const real* __restrict b = B.data();
        real* __restrict c = C.data();

        double times[NUM_RUNS] = { 0.0 };
        double total_time = 0.0;
        const real expected = static_cast<real>(n) * 3.0;

        for (int run = 0; run < NUM_RUNS; ++run) {
            std::fill(C.begin(), C.end(), 0.0);

            auto start = std::chrono::high_resolution_clock::now();
            matmul_tasked(a, b, c, m, n);
            auto end = std::chrono::high_resolution_clock::now();

            times[run] = std::chrono::duration<double>(end - start).count();
            total_time += times[run];

            if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6) {
                std::cerr << "Result check failed for " << m << "x" << n
                    << " run " << (run + 1) << "\n";
            }
        }

        std::string size_str = std::to_string(m) + " x " + std::to_string(n);

        for (int run = 0; run < NUM_RUNS; ++run) {
            std::cout << std::left
                << std::setw(16) << (run == 0 ? size_str : "")
                << std::setw(10) << ("Run " + std::to_string(run + 1))
                << std::fixed << std::setprecision(4)
                << std::setw(16) << times[run] << "\n";
        }

        std::cout << std::left
            << std::setw(16) << ""
            << std::setw(10) << "Avg"
            << std::fixed << std::setprecision(4)
            << std::setw(16) << (total_time / NUM_RUNS) << "\n";

        std::cout << std::string(42, '-') << "\n";
    }

    return 0;
}