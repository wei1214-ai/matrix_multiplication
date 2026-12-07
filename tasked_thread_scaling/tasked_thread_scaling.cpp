#include <iostream>
#include <vector>
#include <iomanip>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <omp.h>

using real = double;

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
    const size_t m = 3000;
    const size_t n = 1500;
    constexpr int MAX_THREADS = 12;

    // Allocate and initialize once before timing
    std::vector<real> A(m * n, 1.5);  // m x n
    std::vector<real> B(n * n, 2.0);  // n x n
    std::vector<real> C(m * n, 0.0);  // m x n

    const real* __restrict a = A.data();
    const real* __restrict b = B.data();
    real* __restrict c = C.data();
    const real expected = static_cast<real>(n) * 3.0;

    std::cout << "Matrix Size: " << m << " x " << n << " (Strategy 4: Tasked)\n\n";
    std::cout << std::left
        << std::setw(10) << "Threads"
        << std::setw(16) << "Tasked (ms)" << "\n";
    std::cout << std::string(26, '-') << "\n";

    for (int threads = 1; threads <= MAX_THREADS; ++threads) {
        omp_set_num_threads(threads);

        // Warm up thread pool for the current thread count
        volatile int warmup = 0;
#pragma omp parallel
        {
#pragma omp atomic
            warmup++;
        }

        std::fill(C.begin(), C.end(), 0.0);

        auto start = std::chrono::high_resolution_clock::now();
        matmul_tasked(a, b, c, m, n);
        auto end = std::chrono::high_resolution_clock::now();

        double time_ms = std::chrono::duration<double>(end - start).count() * 1000.0;

        if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6) {
            std::cerr << "Result check failed for " << threads << " threads\n";
        }

        std::cout << std::left << std::setw(10) << threads
            << std::fixed << std::setprecision(3)
            << std::setw(16) << time_ms << "\n";
    }

    return 0;
}