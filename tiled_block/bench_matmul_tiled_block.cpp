#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <iomanip>
#include <string>
#include <omp.h>

using real = double;

template <int BLOCK>
void matmul_tiled(const real* __restrict a, const real* __restrict b, real* __restrict c, long long m, long long n) {
#pragma omp parallel for collapse(2) schedule(static) num_threads(12)
    for (long long ii = 0; ii < m; ii += BLOCK) {
        for (long long jj = 0; jj < n; jj += BLOCK) {
            const long long i_end = std::min(ii + static_cast<long long>(BLOCK), m);
            const long long j_end = std::min(jj + static_cast<long long>(BLOCK), n);
            const long long j_len = j_end - jj;

            alignas(64) real b_tile[BLOCK * BLOCK];

            for (long long kk = 0; kk < n; kk += BLOCK) {
                const long long k_end = std::min(kk + static_cast<long long>(BLOCK), n);
                const long long k_len = k_end - kk;

                // Pack strided B sub-block into contiguous buffer
                for (long long k = 0; k < k_len; ++k) {
                    for (long long j = 0; j < j_len; ++j) {
                        b_tile[k * BLOCK + j] = b[(kk + k) * n + (jj + j)];
                    }
                }

                // Vectorized inner micro-kernel
                for (long long i = ii; i < i_end; ++i) {
                    for (long long k = 0; k < k_len; ++k) {
                        const real a_ik = a[i * n + (kk + k)];
                        const real* __restrict b_row = &b_tile[k * BLOCK];
                        real* __restrict c_row = &c[i * n + jj];
#pragma omp simd
                        for (long long j = 0; j < j_len; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

template <int BLOCK>
double run(const std::vector<real>& a, const std::vector<real>& b, std::vector<real>& c,
    long long m, long long n) {
    std::fill(c.begin(), c.end(), 0.0);
    double t0 = omp_get_wtime();
    matmul_tiled<BLOCK>(a.data(), b.data(), c.data(), m, n);
    double t1 = omp_get_wtime();
    return (t1 - t0) * 1000.0;
}

int main() {
    const int NUM_THREADS = 12;
    omp_set_num_threads(NUM_THREADS);

    const std::vector<std::pair<long long, long long>> sizes = {
        { 2000, 1000 },
        { 3000, 1500 },
        { 4000, 2000 },
        { 5000, 2500 },
        { 6000, 3000 }
    };

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<real> dist(0.0, 1.0);

    // Tiny dummy warm-up so thread-pool startup does not penalize the first matrix size
    {
        std::vector<real> wa(256 * 256, 1.0), wb(256 * 256, 1.0), wc(256 * 256, 0.0);
        matmul_tiled<128>(wa.data(), wb.data(), wc.data(), 256, 256);
    }

    std::cout << "Threads: " << NUM_THREADS << "\n";
    std::cout << "--------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(16) << "Matrix Size"
        << std::setw(18) << "BLOCK=64 (ms)"
        << std::setw(18) << "BLOCK=128 (ms)"
        << std::setw(18) << "BLOCK=256 (ms)" << "\n";
    std::cout << "--------------------------------------------------------------------------\n";
    std::cout << std::fixed << std::setprecision(2);

    double total_64 = 0.0, total_128 = 0.0, total_256 = 0.0;

    for (const auto& [m, n] : sizes) {
        std::vector<real> a(m * n);
        std::vector<real> b(n * n);
        std::vector<real> c(m * n, 0.0);

        for (auto& val : a) val = dist(rng);
        for (auto& val : b) val = dist(rng);

        double t_64 = run<64>(a, b, c, m, n);
        double t_128 = run<128>(a, b, c, m, n);
        double t_256 = run<256>(a, b, c, m, n);

        total_64 += t_64;
        total_128 += t_128;
        total_256 += t_256;

        std::string size_label = std::to_string(m) + "x" + std::to_string(n);
        std::cout << std::left << std::setw(16) << size_label
            << std::setw(18) << t_64
            << std::setw(18) << t_128
            << std::setw(18) << t_256 << "\n";
    }

    const double count = static_cast<double>(sizes.size());
    std::cout << "--------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(16) << "Average"
        << std::setw(18) << (total_64 / count)
        << std::setw(18) << (total_128 / count)
        << std::setw(18) << (total_256 / count) << "\n";
    std::cout << "--------------------------------------------------------------------------\n";
    return 0;
}