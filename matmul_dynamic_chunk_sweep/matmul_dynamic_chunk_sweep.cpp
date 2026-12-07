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

// Parameterized Dynamic Scheduling for compile-time chunk sizes (8, 16, 256)
template <int CHUNK>
void matmul_dynamic(const real* __restrict a, const real* __restrict b, real* __restrict c, size_t m, size_t n) {
#pragma omp parallel for schedule(dynamic, CHUNK)
    for (long long i = 0; i < static_cast<long long>(m); ++i) {
        for (size_t k = 0; k < n; ++k) {
            const real a_ik = a[i * n + k];
            for (size_t j = 0; j < n; ++j) {
                c[i * n + j] += a_ik * b[k * n + j];
            }
        }
    }
}

int main() {
    // Lock OpenMP thread count to 12
    omp_set_num_threads(12);

    // Warm up OpenMP thread pool before timing
    volatile int warmup = 0;
#pragma omp parallel
    {
#pragma omp atomic
        warmup++;
    }

    // Note: Currently contains 5 sizes; if you only want 4 sizes, remove one entry below
    std::vector<TestDimension> test_sizes = {
        { 2000, 1000 },{ 3000, 1500 },{ 4000, 2000 },{ 5000, 2500 },{ 6000, 3000 }
    };

    std::cout << "OpenMP Threads: " << omp_get_max_threads() << "\n\n";
    std::cout << std::left
        << std::setw(15) << "Matrix Size"
        << std::setw(15) << "Chunk 8 (s)"
        << std::setw(15) << "Chunk 16 (s)"
        << std::setw(15) << "Chunk 256 (s)" << "\n";
    std::cout << std::string(60, '-') << "\n";

    double total_c8 = 0.0;
    double total_c16 = 0.0;
    double total_c256 = 0.0;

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
        const real expected = static_cast<real>(n) * 3.0;

        // Untimed warm-up run so cold cache does not penalize Chunk 8
        matmul_dynamic<16>(a, b, c, m, n);

        // 1. Chunk = 8 (1 run)
        std::fill(C.begin(), C.end(), 0.0);
        auto s1 = std::chrono::high_resolution_clock::now();
        matmul_dynamic<8>(a, b, c, m, n);
        auto e1 = std::chrono::high_resolution_clock::now();
        double t_c8 = std::chrono::duration<double>(e1 - s1).count();
        total_c8 += t_c8;
        if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
            std::cerr << "Chunk 8 failed for " << m << "x" << n << "\n";

        // 2. Chunk = 16 (1 run)
        std::fill(C.begin(), C.end(), 0.0);
        auto s2 = std::chrono::high_resolution_clock::now();
        matmul_dynamic<16>(a, b, c, m, n);
        auto e2 = std::chrono::high_resolution_clock::now();
        double t_c16 = std::chrono::duration<double>(e2 - s2).count();
        total_c16 += t_c16;
        if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
            std::cerr << "Chunk 16 failed for " << m << "x" << n << "\n";

        // 3. Chunk = 256 (1 run)
        std::fill(C.begin(), C.end(), 0.0);
        auto s3 = std::chrono::high_resolution_clock::now();
        matmul_dynamic<256>(a, b, c, m, n);
        auto e3 = std::chrono::high_resolution_clock::now();
        double t_c256 = std::chrono::duration<double>(e3 - s3).count();
        total_c256 += t_c256;
        if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6)
            std::cerr << "Chunk 256 failed for " << m << "x" << n << "\n";

        std::string size_str = std::to_string(m) + " x " + std::to_string(n);
        std::cout << std::left
            << std::setw(15) << size_str
            << std::fixed << std::setprecision(4)
            << std::setw(15) << t_c8
            << std::setw(15) << t_c16
            << std::setw(15) << t_c256 << "\n";
    }

    const size_t num_sizes = test_sizes.size();
    std::cout << std::string(60, '-') << "\n";
    std::cout << std::left
        << std::setw(15) << ("Avg (" + std::to_string(num_sizes) + " sizes)")
        << std::fixed << std::setprecision(4)
        << std::setw(15) << (total_c8 / num_sizes)
        << std::setw(15) << (total_c16 / num_sizes)
        << std::setw(15) << (total_c256 / num_sizes) << "\n";

    return 0;
}