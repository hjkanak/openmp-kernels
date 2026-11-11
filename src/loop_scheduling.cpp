// Loop scheduling: static vs. dynamic vs. guided on uniform and uneven workloads.
// Every iteration runs a dependent floating-point chain whose length depends on the index.
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

enum class Pattern { Uniform, Sawtooth, Ramp, Clustered };

static const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::Uniform: return "uniform (20 steps each)";
        case Pattern::Sawtooth: return "sawtooth (cost = (i % 1000) / 25)";
        case Pattern::Ramp: return "ramp (cost grows with i)";
        case Pattern::Clustered: return "clustered (first 5% are 400x heavier)";
    }
    return "";
}

// Number of inner steps for iteration i; every pattern averages roughly 20.
static inline long work_for(Pattern p, long i, long n) {
    switch (p) {
        case Pattern::Uniform: return 20;
        case Pattern::Sawtooth: return (i % 1000) / 25;
        case Pattern::Ramp: return 40 * i / n;
        case Pattern::Clustered: return i < n / 20 ? 400 : 1;
    }
    return 0;
}

static inline double expensive(double x, long steps) {
    for (long j = 0; j < steps; ++j) x = x * 1.0000001 + 0.0000001;
    return x;
}

static void run_serial(const double* in, double* out, long n, Pattern p) {
    for (long i = 0; i < n; ++i) out[i] = expensive(in[i], work_for(p, i, n));
}

static void run_static(const double* in, double* out, long n, Pattern p) {
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) out[i] = expensive(in[i], work_for(p, i, n));
}

static void run_static_chunk(const double* in, double* out, long n, Pattern p, long chunk) {
#pragma omp parallel for schedule(static, chunk)
    for (long i = 0; i < n; ++i) out[i] = expensive(in[i], work_for(p, i, n));
}

static void run_dynamic(const double* in, double* out, long n, Pattern p, long chunk) {
#pragma omp parallel for schedule(dynamic, chunk)
    for (long i = 0; i < n; ++i) out[i] = expensive(in[i], work_for(p, i, n));
}

static void run_guided(const double* in, double* out, long n, Pattern p) {
#pragma omp parallel for schedule(guided)
    for (long i = 0; i < n; ++i) out[i] = expensive(in[i], work_for(p, i, n));
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{100000, 1000000}
                                              : std::vector<long>{100000, 1000000, 10000000};
    const Pattern patterns[] = {Pattern::Uniform, Pattern::Sawtooth, Pattern::Ramp, Pattern::Clustered};
    const long dyn_chunk = 100;

    for (long n : sizes) {
        std::vector<double> in(static_cast<std::size_t>(n)), out(in.size()), ref(in.size());
#pragma omp parallel for
        for (long i = 0; i < n; ++i) in[i] = static_cast<double>(i) * 0.001;
        const int reps = n >= 10000000 ? 2 : 3;

        for (Pattern p : patterns) {
            common::section("n = " + std::to_string(n) + ", " + pattern_name(p));
            const double t_serial = common::best_time(reps, [&] { run_serial(in.data(), ref.data(), n, p); });
            std::printf("serial: %.4f ms\n", t_serial * 1e3);
            std::printf("%7s | %-33s | %-33s | %-33s\n", "threads", "static", "dynamic,100", "guided");
            std::printf("%7s | %10s %9s %10s | %10s %9s %10s | %10s %9s %10s\n", "", "ms", "speedup", "efficiency",
                        "ms", "speedup", "efficiency", "ms", "speedup", "efficiency");

            for (int t : opt.threads) {
                omp_set_num_threads(t);
                double secs[3];
                bool ok[3];

                std::fill(out.begin(), out.end(), 0.0);
                secs[0] = common::best_time(reps, [&] { run_static(in.data(), out.data(), n, p); });
                ok[0] = out == ref;
                std::fill(out.begin(), out.end(), 0.0);
                secs[1] = common::best_time(reps, [&] { run_dynamic(in.data(), out.data(), n, p, dyn_chunk); });
                ok[1] = out == ref;
                std::fill(out.begin(), out.end(), 0.0);
                secs[2] = common::best_time(reps, [&] { run_guided(in.data(), out.data(), n, p); });
                ok[2] = out == ref;

                std::printf("%7d |", t);
                for (int k = 0; k < 3; ++k) {
                    const double speedup = t_serial / secs[k];
                    std::printf(" %10.3f %8.2fx %9.0f%% %s", secs[k] * 1e3, speedup, 100.0 * speedup / t,
                                k < 2 ? "|" : "");
                    if (!ok[k]) {
                        ++common::failure_count();
                        std::printf(" [MISMATCH]");
                    }
                }
                std::printf("\n");
            }
        }
    }

    // Chunk size sweep on a skewed workload.
    const long n = opt.quick ? 100000 : 1000000;
    const int threads = opt.threads.back();
    const Pattern p = Pattern::Ramp;
    common::section("chunk size sweep, n = " + std::to_string(n) + ", " + std::to_string(threads) + " threads, " + pattern_name(p));
    std::vector<double> in(static_cast<std::size_t>(n)), out(in.size()), ref(in.size());
    for (long i = 0; i < n; ++i) in[i] = static_cast<double>(i) * 0.001;
    const double t_serial = common::best_time(3, [&] { run_serial(in.data(), ref.data(), n, p); });
    common::table_header();
    common::table_row("serial", 1, t_serial, t_serial);
    omp_set_num_threads(threads);
    for (long chunk : {1L, 4L, 16L, 64L, 256L, 1024L, 4096L, 16384L}) {
        std::fill(out.begin(), out.end(), 0.0);
        double tp = common::best_time(3, [&] { run_dynamic(in.data(), out.data(), n, p, chunk); });
        common::table_row("dynamic, chunk " + std::to_string(chunk), threads, tp, t_serial, out == ref);
        std::fill(out.begin(), out.end(), 0.0);
        tp = common::best_time(3, [&] { run_static_chunk(in.data(), out.data(), n, p, chunk); });
        common::table_row("static, chunk " + std::to_string(chunk), threads, tp, t_serial, out == ref);
    }
    return common::exit_code();
}
