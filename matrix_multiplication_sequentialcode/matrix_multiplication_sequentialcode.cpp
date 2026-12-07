#include <iostream>
#include <vector>
#include <iomanip>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>

using real = double;

struct TestDimension { int m; int n; };

int main() {
    std::vector<TestDimension> test_sizes = {
        { 1000, 500 },{ 1500, 750 },{ 2000, 1000 },{ 2500, 1250 },{ 3000, 1500 }
    };

    constexpr int NUM_RUNS = 4;
   
    std::cout << std::left
        << std::setw(16) << "Matrix Size"
        << std::setw(10) << "Run"
        << std::setw(16) << "Sequential (s)" << "\n";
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

            for (size_t i = 0; i < m; ++i) {
                for (size_t k = 0; k < n; ++k) {
                    const real a_ik = a[i * n + k];
                    for (size_t j = 0; j < n; ++j) {
                        c[i * n + j] += a_ik * b[k * n + j];
                    }
                }
            }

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