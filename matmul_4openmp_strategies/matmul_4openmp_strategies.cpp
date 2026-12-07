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

// Strategy 1: Static Scheduling (equal contiguous row chunks per thread)
void matmul_static(const real* __restrict a, const real* __restrict b, real* __restrict c, size_t m, size_t n) {
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(m); ++i) {
        for (size_t k = 0; k < n; ++k) {
            const real a_ik = a[i * n + k];
            for (size_t j = 0; j < n; ++j) {
                c[i * n + j] += a_ik * b[k * n + j];
            }
        }
    }
}

// Strategy 2: Dynamic Scheduling (runtime work distribution in chunks of 16 rows)
void matmul_dynamic(const real* __restrict a, const real* __restrict b, real* __restrict c, size_t m, size_t n) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (long long i = 0; i < static_cast<long long>(m); ++i) {
        for (size_t k = 0; k < n; ++k) {
            const real a_ik = a[i * n + k];
            for (size_t j = 0; j < n; ++j) {
                c[i * n + j] += a_ik * b[k * n + j];
            }
        }
    }
}

// Strategy 3: 2D cache-blocked tiling (BLOCK = 128) + contiguous B-tile buffer
void matmul_tiled(const real* __restrict a, const real* __restrict b, real* __restrict c, size_t m, size_t n) {
    constexpr size_t BLOCK = 128;
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t ii = 0; ii < m; ii += BLOCK) {
        for (size_t jj = 0; jj < n; jj += BLOCK) {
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

// Strategy 4: 2D Cache-Tiled Tasking (BLOCK = 128) + Contiguous B-Tile + SIMD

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
        { 2000, 1000 },{ 3000, 1500 },{ 4000, 2000 },{ 5000, 2500 },{ 6000, 3000 }
    };

    constexpr int NUM_RUNS = 4;

    std::cout << "OpenMP Threads: " << omp_get_max_threads() << "\n\n";
    std::cout << std::left
        << std::setw(15) << "Matrix Size"
        << std::setw(8) << "Run"
        << std::setw(13) << "Static (s)"
        << std::setw(13) << "Dynamic (s)"
        << std::setw(13) << "Tiled (s)"
        << std::setw(13) << "Tasked (s)" << "\n";
    std::cout << std::string(75, '-') << "\n";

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

        double t_static[NUM_RUNS] = { 0.0 };
        double t_dynamic[NUM_RUNS] = { 0.0 };
        double t_simd[NUM_RUNS] = { 0.0 };
        double t_tasked[NUM_RUNS] = { 0.0 };

        double sum_static = 0.0, sum_dynamic = 0.0, sum_simd = 0.0, sum_tasked = 0.0;
        const real expected = static_cast<real>(n) * 3.0;

        for (int run = 0; run < NUM_RUNS; ++run) {
            // 1. Static
            std::fill(C.begin(), C.end(), 0.0);
            auto s1 = std::chrono::high_resolution_clock::now();
            matmul_static(a, b, c, m, n);
            auto e1 = std::chrono::high_resolution_clock::now();
            t_static[run] = std::chrono::duration<double>(e1 - s1).count();
            sum_static += t_static[run];
            if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
                std::cerr << "Static failed for " << m << "x" << n << " run " << (run + 1) << "\n";

            // 2. Dynamic
            std::fill(C.begin(), C.end(), 0.0);
            auto s2 = std::chrono::high_resolution_clock::now();
            matmul_dynamic(a, b, c, m, n);
            auto e2 = std::chrono::high_resolution_clock::now();
            t_dynamic[run] = std::chrono::duration<double>(e2 - s2).count();
            sum_dynamic += t_dynamic[run];
            if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
                std::cerr << "Dynamic failed for " << m << "x" << n << " run " << (run + 1) << "\n";

            // 3. Tiled
            std::fill(C.begin(), C.end(), 0.0);
            auto s3 = std::chrono::high_resolution_clock::now();
            matmul_tiled(a, b, c, m, n);
            auto e3 = std::chrono::high_resolution_clock::now();
            t_simd[run] = std::chrono::duration<double>(e3 - s3).count();
            sum_simd += t_simd[run];
            if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
                std::cerr << "Tiled failed for " << m << "x" << n << " run " << (run + 1) << "\n";

            // 4. Tasked
            std::fill(C.begin(), C.end(), 0.0);
            auto s4 = std::chrono::high_resolution_clock::now();
            matmul_tasked(a, b, c, m, n);
            auto e4 = std::chrono::high_resolution_clock::now();
            t_tasked[run] = std::chrono::duration<double>(e4 - s4).count();
            sum_tasked += t_tasked[run];
            if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
                std::cerr << "Tasked failed for " << m << "x" << n << " run " << (run + 1) << "\n";
        }

        std::string size_str = std::to_string(m) + " x " + std::to_string(n);

        for (int run = 0; run < NUM_RUNS; ++run) {
            std::cout << std::left
                << std::setw(15) << (run == 0 ? size_str : "")
                << std::setw(8) << ("Run " + std::to_string(run + 1))
                << std::fixed << std::setprecision(4)
                << std::setw(13) << t_static[run]
                << std::setw(13) << t_dynamic[run]
                << std::setw(13) << t_simd[run]
                << std::setw(13) << t_tasked[run] << "\n";
        }

        std::cout << std::left
            << std::setw(15) << ""
            << std::setw(8) << "Avg"
            << std::fixed << std::setprecision(4)
            << std::setw(13) << (sum_static / NUM_RUNS)
            << std::setw(13) << (sum_dynamic / NUM_RUNS)
            << std::setw(13) << (sum_simd / NUM_RUNS)
            << std::setw(13) << (sum_tasked / NUM_RUNS) << "\n";

        std::cout << std::string(75, '-') << "\n";
    }

    return 0;
}