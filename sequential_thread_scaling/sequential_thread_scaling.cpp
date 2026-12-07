#include <iostream>
#include <vector>
#include <iomanip>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>

using real = double;

void matmul_sequential(const real* __restrict a, const real* __restrict b, real* __restrict c, size_t m, size_t n) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t k = 0; k < n; ++k) {
            const real a_ik = a[i * n + k];
            for (size_t j = 0; j < n; ++j) {
                c[i * n + j] += a_ik * b[k * n + j];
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

    std::cout << "Matrix Size: " << m << " x " << n << " (Sequential Baseline)\n\n";
    std::cout << std::left
        << std::setw(10) << "Threads"
        << std::setw(18) << "Sequential (ms)" << "\n";
    std::cout << std::string(28, '-') << "\n";

    // Warm-up pass before timing
    matmul_sequential(a, b, c, m, n);

    for (int threads = 1; threads <= MAX_THREADS; ++threads) {
        std::fill(C.begin(), C.end(), 0.0);

        auto start = std::chrono::high_resolution_clock::now();
        matmul_sequential(a, b, c, m, n);
        auto end = std::chrono::high_resolution_clock::now();

        double time_ms = std::chrono::duration<double>(end - start).count() * 1000.0;

        if (std::abs(C[0] - expected) > 1e-6 || std::abs(C[m * n - 1] - expected) > 1e-6) {
            std::cerr << "Result check failed for row " << threads << "\n";
        }

        std::cout << std::left << std::setw(10) << threads
            << std::fixed << std::setprecision(3)
            << std::setw(18) << time_ms << "\n";
    }

    return 0;
}