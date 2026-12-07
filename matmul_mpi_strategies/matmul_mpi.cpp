#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using real = double;

struct TestDimension { int m; int n; };

enum Strategy { SEND_RECV = 0, ISEND_IRECV, SCATTER_GATHER, BCAST_REDUCE, NUM_STRATEGIES };
static const char* STRATEGY_NAME[NUM_STRATEGIES] = {
    "Send/Recv", "Isend/Irecv", "Scatter/Gather", "Bcast/Reduce"
};

constexpr int MAX_RUNS = 10;
constexpr int TAG_B = 1, TAG_A = 2, TAG_C = 3;

static int cnt(size_t x)
{
    if (x > static_cast<size_t>(INT_MAX)) {
        std::cerr << "Message too large for an int count (" << x << " elements)\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return static_cast<int>(x);
}

// ----------------------------------------------------------------------------
struct Options {
    bool run_serial = true;
    bool large = false, large_only = false, preset_tables = false;
    std::vector<TestDimension> sizes;          // custom sizes (if given)
    std::vector<int> strategies = {0, 1, 2, 3};
    int runs = 4, warmup = 1;
    std::string csv;
    double maxgb = 12.0;
};

static std::vector<std::string> split(const std::string& s, char d)
{
    std::vector<std::string> out; std::string tok; std::stringstream ss(s);
    while (std::getline(ss, tok, d)) if (!tok.empty()) out.push_back(tok);
    return out;
}

static Options parse_args(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t eq = a.find('=');
        const std::string key = a.substr(0, eq);
        const std::string val = (eq == std::string::npos) ? "" : a.substr(eq + 1);
        if (key == "noserial") o.run_serial = false;
        else if (key == "large") o.large = true;
        else if (key == "largeonly") { o.large = true; o.large_only = true; }
        else if (key == "preset" && val == "tables") o.preset_tables = true;
        else if (key == "runs") o.runs = std::max(1, std::min(MAX_RUNS, std::atoi(val.c_str())));
        else if (key == "warmup") o.warmup = std::max(0, std::atoi(val.c_str()));
        else if (key == "csv") o.csv = val;
        else if (key == "maxgb") o.maxgb = std::atof(val.c_str());
        else if (key == "strategy" && val != "all") {
            o.strategies.clear();
            for (const auto& t : split(val, ',')) {
                const int k = std::atoi(t.c_str());
                if (k >= 1 && k <= NUM_STRATEGIES) o.strategies.push_back(k - 1);
            }
            if (o.strategies.empty()) o.strategies = {0, 1, 2, 3};
        }
        else if (key == "sizes") {
            for (const auto& t : split(val, ',')) {
                const auto mn = split(t, 'x');
                if (mn.size() == 2) o.sizes.push_back({ std::atoi(mn[0].c_str()), std::atoi(mn[1].c_str()) });
            }
        }
    }
    return o;
}

// ----------------------------------------------------------------------------
// Shared state for one matrix size
// ----------------------------------------------------------------------------
struct Ctx {
    int rank = 0, size = 1, slaves = 1;
    size_t m = 0, n = 0;
    std::vector<size_t> rows_of, row_off;
    std::vector<int> counts, displs;
    std::vector<real> A, B, C;
    std::vector<real> localA, localC;
    int prepared_kind = -1;                    // which buffer layout is allocated
    size_t my_rows() const { return rows_of[rank]; }
};

static void multiply_block(const real* a, const real* b, real* c, size_t rows, size_t n)
{
    for (size_t i = 0; i < rows; ++i)
        for (size_t k = 0; k < n; ++k) {
            const real a_ik = a[i * n + k];
            for (size_t j = 0; j < n; ++j)
                c[i * n + j] += a_ik * b[k * n + j];
        }
}

static void free_vec(std::vector<real>& v) { std::vector<real>().swap(v); }

// Estimated total memory (bytes) of one strategy: master + all slaves.
static double estimate_bytes(const Ctx& c, Strategy s)
{
    const double m = static_cast<double>(c.m), n = static_cast<double>(c.n);
    const double master = (2.0 * m * n + n * n) * 8.0;
    const double rows = std::ceil(m / c.slaves);
    const double slave = (s == BCAST_REDUCE) ? (n * n + 2.0 * m * n) * 8.0
                                              : (n * n + 2.0 * rows * n) * 8.0;
    return master + c.slaves * slave;
}

static void prepare(Ctx& c, Strategy s)
{
    const int kind = (s == BCAST_REDUCE) ? 1 : 0;
    if (c.rank == 0 || c.prepared_kind == kind) { c.prepared_kind = kind; return; }
    free_vec(c.A); free_vec(c.C); free_vec(c.localA); free_vec(c.localC);
    if (kind == 1) {
        c.A.assign(c.m * c.n, 0.0);
        c.C.assign(c.m * c.n, 0.0);
    } else {
        c.localA.assign(c.my_rows() * c.n, 0.0);
        c.localC.assign(c.my_rows() * c.n, 0.0);
    }
    c.prepared_kind = kind;
}

static void reset(Ctx& c, Strategy s)
{
    if (c.rank == 0 || s == BCAST_REDUCE) std::fill(c.C.begin(), c.C.end(), 0.0);
    if (c.rank != 0 && s != BCAST_REDUCE) std::fill(c.localC.begin(), c.localC.end(), 0.0);
}

// ---------------------------- Strategy 1 ------------------------------------
static double run_send_recv(Ctx& c)
{
    double comp = 0.0;
    if (c.rank == 0) {
        for (int r = 1; r < c.size; ++r) {
            MPI_Send(c.B.data(), cnt(c.n * c.n), MPI_DOUBLE, r, TAG_B, MPI_COMM_WORLD);
            MPI_Send(c.A.data() + c.row_off[r] * c.n, cnt(c.rows_of[r] * c.n),
                     MPI_DOUBLE, r, TAG_A, MPI_COMM_WORLD);
        }
        for (int r = 1; r < c.size; ++r)
            MPI_Recv(c.C.data() + c.row_off[r] * c.n, cnt(c.rows_of[r] * c.n),
                     MPI_DOUBLE, r, TAG_C, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        MPI_Recv(c.B.data(), cnt(c.n * c.n), MPI_DOUBLE, 0, TAG_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(c.localA.data(), cnt(c.my_rows() * c.n), MPI_DOUBLE, 0, TAG_A,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        const double t0 = MPI_Wtime();
        multiply_block(c.localA.data(), c.B.data(), c.localC.data(), c.my_rows(), c.n);
        comp = MPI_Wtime() - t0;
        MPI_Send(c.localC.data(), cnt(c.my_rows() * c.n), MPI_DOUBLE, 0, TAG_C, MPI_COMM_WORLD);
    }
    return comp;
}

// ---------------------------- Strategy 2 ------------------------------------
static double run_isend_irecv(Ctx& c)
{
    double comp = 0.0;
    if (c.rank == 0) {
        std::vector<MPI_Request> reqs(3 * c.slaves);
        int q = 0;
        for (int r = 1; r < c.size; ++r)
            MPI_Irecv(c.C.data() + c.row_off[r] * c.n, cnt(c.rows_of[r] * c.n),
                      MPI_DOUBLE, r, TAG_C, MPI_COMM_WORLD, &reqs[q++]);
        for (int r = 1; r < c.size; ++r) {
            MPI_Isend(c.B.data(), cnt(c.n * c.n), MPI_DOUBLE, r, TAG_B, MPI_COMM_WORLD, &reqs[q++]);
            MPI_Isend(c.A.data() + c.row_off[r] * c.n, cnt(c.rows_of[r] * c.n),
                      MPI_DOUBLE, r, TAG_A, MPI_COMM_WORLD, &reqs[q++]);
        }
        MPI_Waitall(q, reqs.data(), MPI_STATUSES_IGNORE);
    } else {
        MPI_Request in[2], out;
        MPI_Irecv(c.B.data(), cnt(c.n * c.n), MPI_DOUBLE, 0, TAG_B, MPI_COMM_WORLD, &in[0]);
        MPI_Irecv(c.localA.data(), cnt(c.my_rows() * c.n), MPI_DOUBLE, 0, TAG_A, MPI_COMM_WORLD, &in[1]);
        MPI_Waitall(2, in, MPI_STATUSES_IGNORE);
        const double t0 = MPI_Wtime();
        multiply_block(c.localA.data(), c.B.data(), c.localC.data(), c.my_rows(), c.n);
        comp = MPI_Wtime() - t0;
        MPI_Isend(c.localC.data(), cnt(c.my_rows() * c.n), MPI_DOUBLE, 0, TAG_C, MPI_COMM_WORLD, &out);
        MPI_Wait(&out, MPI_STATUS_IGNORE);
    }
    return comp;
}

// ---------------------------- Strategy 3 ------------------------------------
static double run_scatter_gather(Ctx& c)
{
    MPI_Bcast(c.B.data(), cnt(c.n * c.n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(c.A.data(), c.counts.data(), c.displs.data(), MPI_DOUBLE,
                 c.localA.data(), c.counts[c.rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double comp = 0.0;
    if (c.rank != 0) {
        const double t0 = MPI_Wtime();
        multiply_block(c.localA.data(), c.B.data(), c.localC.data(), c.my_rows(), c.n);
        comp = MPI_Wtime() - t0;
    }
    MPI_Gatherv(c.localC.data(), c.counts[c.rank], MPI_DOUBLE,
                c.C.data(), c.counts.data(), c.displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return comp;
}

// ---------------------------- Strategy 4 ------------------------------------
static double run_bcast_reduce(Ctx& c)
{
    MPI_Bcast(c.B.data(), cnt(c.n * c.n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(c.A.data(), cnt(c.m * c.n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double comp = 0.0;
    if (c.rank != 0) {
        const double t0 = MPI_Wtime();
        multiply_block(c.A.data() + c.row_off[c.rank] * c.n, c.B.data(),
                       c.C.data() + c.row_off[c.rank] * c.n, c.my_rows(), c.n);
        comp = MPI_Wtime() - t0;
    }
    if (c.rank == 0)
        MPI_Reduce(MPI_IN_PLACE, c.C.data(), cnt(c.m * c.n), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    else
        MPI_Reduce(c.C.data(), nullptr, cnt(c.m * c.n), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return comp;
}

static double run_strategy(Strategy s, Ctx& c)
{
    switch (s) {
        case SEND_RECV:      return run_send_recv(c);
        case ISEND_IRECV:    return run_isend_irecv(c);
        case SCATTER_GATHER: return run_scatter_gather(c);
        default:             return run_bcast_reduce(c);
    }
}

// ----------------------------------------------------------------------------
struct Result {
    std::vector<double> runs, comps;
    bool valid = false;
    double avg = 0, med = 0, mn = 0, comp = 0, comm = 0;
};

static double median_of(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    const size_t k = v.size();
    return (k % 2) ? v[k / 2] : 0.5 * (v[k / 2 - 1] + v[k / 2]);
}

static double serial_time(Ctx& c, int runs)       // master only
{
    std::vector<real> Cs(c.m * c.n);
    double total = 0.0;
    for (int i = 0; i < runs; ++i) {
        std::fill(Cs.begin(), Cs.end(), 0.0);
        const double t0 = MPI_Wtime();
        multiply_block(c.A.data(), c.B.data(), Cs.data(), c.m, c.n);
        total += MPI_Wtime() - t0;
    }
    return total / runs;
}

static void write_csv(const Options& o, const Ctx& c, unsigned hw, const std::string& size_key,
                      const std::vector<Result>& res, double serial_avg, bool have_serial)
{
    if (o.csv.empty()) return;
    std::ofstream f(o.csv, std::ios::app);
    if (!f) { std::cerr << "Cannot open CSV file " << o.csv << "\n"; return; }
    f.seekp(0, std::ios::end);
    if (f.tellp() == std::streampos(0)) {
        f << "processes,slaves,hw_threads,size,strategy,serial_s";
        for (int k = 1; k <= MAX_RUNS; ++k) f << ",run" << k;
        f << ",avg_s,median_s,min_s,compute_s,comm_s,avg_ms,speedup,eff_p_pct,eff_slaves_pct\n";
    }
    f << std::fixed << std::setprecision(6);
    for (int si = 0; si < NUM_STRATEGIES; ++si) {
        const Result& r = res[si];
        if (!r.valid) continue;
        f << c.size << "," << c.slaves << "," << hw << "," << size_key << "," << STRATEGY_NAME[si] << ",";
        if (have_serial) f << serial_avg;
        for (int k = 0; k < MAX_RUNS; ++k) {
            f << ",";
            if (k < (int)r.runs.size()) f << r.runs[k];
        }
        f << "," << r.avg << "," << r.med << "," << r.mn << "," << r.comp << "," << r.comm << ","
          << r.avg * 1000.0 << ",";
        if (have_serial) {
            const double sp = serial_avg / r.avg;
            f << sp << "," << sp / c.size * 100.0 << "," << sp / c.slaves * 100.0;
        } else f << ",,";
        f << "\n";
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    Ctx c;
    MPI_Comm_rank(MPI_COMM_WORLD, &c.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &c.size);

    if (c.size < 2) {
        if (c.rank == 0)
            std::cerr << "Needs at least 2 processes (1 master + 1 slave). Use: mpiexec -n 12 ...\n";
        MPI_Finalize();
        return 1;
    }
    c.slaves = c.size - 1;
    const Options opt = parse_args(argc, argv);
    const unsigned hw = std::thread::hardware_concurrency();

    std::vector<TestDimension> test_sizes = opt.sizes;
    if (test_sizes.empty() && opt.preset_tables)
        test_sizes = { { 1000, 500 }, { 1500, 750 }, { 2000, 1000 }, { 2500, 1250 }, { 3000, 1500 },
                       { 4000, 2000 }, { 5000, 2500 }, { 6000, 3000 } };
    else if (test_sizes.empty() && !opt.large_only)
        test_sizes = { { 1000, 500 }, { 1500, 750 }, { 2000, 1000 }, { 2500, 1250 }, { 3000, 1500 } };
    if (opt.large) {
        test_sizes.push_back({ 4000, 2000 });
        test_sizes.push_back({ 5000, 2500 });
        test_sizes.push_back({ 6000, 3000 });
    }

    if (c.rank == 0) {
        std::cout << "MPI Matrix Multiplication - strategies compared\n"
                  << "Processes: " << c.size << " (1 master + " << c.slaves << " slaves) | hardware threads: " << hw;
        if (hw && (unsigned)c.size > hw) std::cout << "  ** OVERSUBSCRIBED: more processes than hardware threads **";
        std::cout << "\n" << opt.runs << " timed runs + " << opt.warmup
                  << " warm-up, strategies interleaved run by run\n\n";
    }

    std::vector<std::string> size_labels;
    std::vector<std::vector<Result>> all_results;
    std::vector<double> serial_times;

    for (const auto& dim : test_sizes) {
        c.m = dim.m; c.n = dim.n;
        const real expected = static_cast<real>(c.n) * 3.0;
        const std::string label = std::to_string(c.m) + " x " + std::to_string(c.n);
        const std::string key = std::to_string(c.m) + "x" + std::to_string(c.n);

        // ---- which strategies fit in memory? (same decision on every rank) ----
        std::vector<int> todo;
        for (int si : opt.strategies) {
            const double gb = estimate_bytes(c, static_cast<Strategy>(si)) / 1e9;
            if (gb <= opt.maxgb) todo.push_back(si);
            else if (c.rank == 0)
                std::cout << "[" << label << "] " << STRATEGY_NAME[si] << " SKIPPED: needs about "
                          << std::fixed << std::setprecision(1) << gb << " GB (> maxgb=" << opt.maxgb << ")\n";
        }
        if (todo.empty()) continue;

        // ---- partition rows over slaves ----
        c.rows_of.assign(c.size, 0); c.row_off.assign(c.size, 0);
        c.counts.assign(c.size, 0);  c.displs.assign(c.size, 0);
        {
            const size_t base = c.m / c.slaves, rem = c.m % c.slaves;
            size_t off = 0;
            for (int r = 1; r < c.size; ++r) {
                const size_t rows = base + ((size_t)(r - 1) < rem ? 1 : 0);
                c.rows_of[r] = rows; c.row_off[r] = off;
                c.counts[r] = cnt(rows * c.n); c.displs[r] = cnt(off * c.n);
                off += rows;
            }
        }

        // ---- base buffers (not timed) ----
        free_vec(c.A); free_vec(c.C); free_vec(c.localA); free_vec(c.localC);
        c.prepared_kind = -1;
        c.B.assign(c.n * c.n, 0.0);
        if (c.rank == 0) {
            c.A.assign(c.m * c.n, 1.5);
            c.C.assign(c.m * c.n, 0.0);
            std::fill(c.B.begin(), c.B.end(), 2.0);
        }

        // ---- serial baseline, first half ----
        double serial_a = 0.0, serial_b = 0.0;
        if (opt.run_serial && c.rank == 0) serial_a = serial_time(c, opt.runs);
        MPI_Barrier(MPI_COMM_WORLD);

        // ---- parallel runs: strategies INTERLEAVED so drift hits all equally ----
        std::vector<Result> results(NUM_STRATEGIES);
        for (int run = -opt.warmup; run < opt.runs; ++run) {
            for (int si : todo) {
                const Strategy s = static_cast<Strategy>(si);
                prepare(c, s);
                reset(c, s);
                MPI_Barrier(MPI_COMM_WORLD);
                const double t_start = MPI_Wtime();
                const double my_comp = run_strategy(s, c);
                const double t_end = MPI_Wtime();
                double max_comp = 0.0;
                MPI_Reduce(&my_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

                if (c.rank == 0) {
                    size_t bad = 0;
                    for (size_t idx = 0; idx < c.m * c.n; ++idx)
                        if (std::abs(c.C[idx] - expected) > 1e-6) ++bad;
                    if (bad)
                        std::cerr << "Result check FAILED: " << STRATEGY_NAME[si] << " " << label
                                  << " (" << bad << " wrong)\n";
                    if (run >= 0) {
                        results[si].runs.push_back(t_end - t_start);
                        results[si].comps.push_back(max_comp);
                    }
                }
            }
        }

        // ---- serial baseline, second half (drift check) ----
        MPI_Barrier(MPI_COMM_WORLD);
        double serial_avg = 0.0; bool have_serial = false;
        if (opt.run_serial && c.rank == 0) {
            serial_b = serial_time(c, opt.runs);
            serial_avg = 0.5 * (serial_a + serial_b);
            have_serial = true;
        }
        if (c.rank != 0) { free_vec(c.A); free_vec(c.C); free_vec(c.localA); free_vec(c.localC); c.prepared_kind = -1; }

        // ---- statistics + report (master) ----
        if (c.rank == 0) {
            for (int si : todo) {
                Result& r = results[si];
                r.valid = true;
                double sum = 0, csum = 0;
                for (double x : r.runs) sum += x;
                for (double x : r.comps) csum += x;
                r.avg = sum / r.runs.size(); r.comp = csum / r.comps.size(); r.comm = r.avg - r.comp;
                r.med = median_of(r.runs); r.mn = *std::min_element(r.runs.begin(), r.runs.end());
            }
            size_labels.push_back(label); all_results.push_back(results);
            serial_times.push_back(have_serial ? serial_avg : 0.0);

            // ---- output laid out like the sequential / OpenMP programs ----
            static bool header_done = false;
            if (!header_done) {
                header_done = true;
                std::cout << std::left << std::setw(15) << "Matrix Size" << std::setw(12) << "Run";
                for (int si : todo) std::cout << std::setw(18) << (std::string(STRATEGY_NAME[si]) + " (s)");
                std::cout << "\n" << std::string(27 + 18 * todo.size(), '-') << "\n";
            }
            if (have_serial) {
                const double drift = std::abs(serial_a - serial_b) / serial_avg * 100.0;
                std::cout << "[" << label << "] built-in serial avg = " << std::fixed << std::setprecision(4) << serial_avg
                          << " s, drift start/end = " << std::setprecision(1) << drift << "%"
                          << (drift > 10.0 ? "  ** UNSTABLE MACHINE **" : "") << "\n";
            }
            std::cout << std::fixed << std::setprecision(4);
            for (int k = 0; k < opt.runs; ++k) {
                std::cout << std::left << std::setw(15) << (k == 0 ? label : "") << std::setw(12) << ("Run " + std::to_string(k + 1));
                for (int si : todo) std::cout << std::setw(18) << results[si].runs[k];
                std::cout << "\n";
            }
            auto row = [&](const char* name, double Result::* field) {
                std::cout << std::left << std::setw(15) << "" << std::setw(12) << name;
                for (int si : todo) std::cout << std::setw(18) << results[si].*field;
                std::cout << "\n";
            };
            row("Avg", &Result::avg);
            row("Median", &Result::med);
            row("Compute", &Result::comp);
            row("Comm", &Result::comm);
            if (have_serial) {
                std::cout << std::left << std::setw(15) << "" << std::setw(12) << "Speedup" << std::setprecision(2);
                for (int si : todo) std::cout << std::setw(18) << (serial_avg / results[si].avg);
                std::cout << "\n" << std::setw(15) << "" << std::setw(12) << "Eff(p) %";
                for (int si : todo) std::cout << std::setw(18) << (serial_avg / results[si].avg / c.size * 100.0);
                std::cout << "\n";
            }
            std::cout << std::string(27 + 18 * todo.size(), '-') << "\n";
            write_csv(opt, c, hw, key, results, serial_avg, have_serial);
        }
    }

    // ---------------- summary (only if more than one strategy ran) ----------------
    if (c.rank == 0 && opt.strategies.size() > 1 && !size_labels.empty()) {
        std::cout << "################ SUMMARY: average total time (s) ################\n"
                  << std::left << std::setw(16) << "Matrix Size";
        for (int si = 0; si < NUM_STRATEGIES; ++si) std::cout << std::setw(16) << STRATEGY_NAME[si];
        std::cout << "Best\n" << std::string(16 + 16 * NUM_STRATEGIES + 16, '-') << "\n";
        std::vector<double> sum_time(NUM_STRATEGIES, 0.0); std::vector<int> wins(NUM_STRATEGIES, 0), nsz(NUM_STRATEGIES, 0);
        for (size_t z = 0; z < size_labels.size(); ++z) {
            int best = -1;
            std::cout << std::left << std::setw(16) << size_labels[z] << std::fixed << std::setprecision(4);
            for (int si = 0; si < NUM_STRATEGIES; ++si) {
                const Result& r = all_results[z][si];
                if (!r.valid) { std::cout << std::setw(16) << "-"; continue; }
                std::cout << std::setw(16) << r.avg; sum_time[si] += r.avg; ++nsz[si];
                if (best < 0 || r.avg < all_results[z][best].avg) best = si;
            }
            if (best >= 0) { ++wins[best]; std::cout << STRATEGY_NAME[best]; }
            std::cout << "\n";
        }
        int overall = -1;
        for (int si = 0; si < NUM_STRATEGIES; ++si)
            if (nsz[si] == (int)size_labels.size() && (overall < 0 || sum_time[si] < sum_time[overall])) overall = si;
        std::cout << "\nTotal time over all sizes (s) / sizes won:\n";
        for (int si = 0; si < NUM_STRATEGIES; ++si)
            if (nsz[si]) std::cout << "  " << std::left << std::setw(16) << STRATEGY_NAME[si] << std::fixed << std::setprecision(4)
                                   << sum_time[si] << "   wins: " << wins[si] << "\n";
        if (overall >= 0) std::cout << "\nBest overall strategy (lowest total time): " << STRATEGY_NAME[overall] << "\n";
    }
    if (c.rank == 0 && !opt.csv.empty()) std::cout << "\nRows appended to " << opt.csv << "\n";

    MPI_Finalize();
    return 0;
}
