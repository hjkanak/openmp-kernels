// Shared helpers: timing, result tables, argument parsing, data generation.
#pragma once

#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace common {

// ---------------------------------------------------------------- options --

struct Options {
    bool quick = false;                  // smaller problem sizes for a fast run
    std::vector<int> threads{1, 2, 4, 8};  // thread counts to sweep
};

inline Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") {
            opt.quick = true;
        } else if (arg.rfind("--threads=", 0) == 0) {
            std::vector<int> parsed;
            std::stringstream ss(arg.substr(10));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const int v = std::atoi(tok.c_str());
                if (v > 0) parsed.push_back(v);
            }
            if (!parsed.empty()) opt.threads = parsed;
        } else {
            std::fprintf(stderr, "usage: %s [--quick] [--threads=1,2,4,8]\n", argv[0]);
            std::exit(2);
        }
    }
    return opt;
}

// ----------------------------------------------------------------- timing --

// Best (minimum) wall-clock time of `reps` runs of fn().
template <typename F>
double best_time(int reps, F&& fn) {
    if (reps > 1) fn();  // untimed warm-up
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        const double t0 = omp_get_wtime();
        fn();
        best = std::min(best, omp_get_wtime() - t0);
    }
    return best;
}

// Same, but setup() runs untimed before every repetition (e.g. to restore the input).
template <typename Setup, typename Run>
double best_time_with_setup(int reps, Setup&& setup, Run&& run) {
    if (reps > 1) {  // untimed warm-up
        setup();
        run();
    }
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        setup();
        const double t0 = omp_get_wtime();
        run();
        best = std::min(best, omp_get_wtime() - t0);
    }
    return best;
}

// ---------------------------------------------------------------- results --

inline int& failure_count() {
    static int n = 0;
    return n;
}

inline int exit_code() { return failure_count() == 0 ? 0 : 1; }

inline void section(const std::string& title) {
    std::printf("\n=== %s ===\n", title.c_str());
}

inline void table_header() {
    std::printf("%-28s %7s %13s %9s %11s %6s\n", "variant", "threads", "time (ms)",
                "speedup", "efficiency", "check");
}

inline void table_row(const std::string& name, int threads, double secs, double base_secs,
                      bool ok = true) {
    const double speedup = base_secs / secs;
    if (!ok) ++failure_count();
    std::printf("%-28s %7d %13.6f %8.2fx %10.0f%% %6s\n", name.c_str(), threads, secs * 1e3,
                speedup, 100.0 * speedup / threads, ok ? "ok" : "FAIL");
}

// ----------------------------------------------------------------- memory --

inline double available_memory_bytes() {
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                std::fclose(f);
                return static_cast<double>(kb) * 1024.0;
            }
        }
        std::fclose(f);
    }
    return 4.0e9;
}

// True if `bytes` fits comfortably in free memory; otherwise prints a note.
inline bool fits_in_memory(double bytes) {
    const double avail = available_memory_bytes();
    if (bytes <= 0.85 * avail) return true;
    std::printf("[skipped: needs about %.1f GB, only %.1f GB available]\n", bytes / 1e9,
                avail / 1e9);
    return false;
}

// ------------------------------------------------------------------- data --

inline std::uint64_t mix(std::uint64_t x) {  // splitmix64 finaliser
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Deterministic pseudo-random ints in [lo, hi], independent of the thread count.
inline std::vector<int> random_ints(std::size_t n, int lo, int hi, std::uint64_t seed = 1) {
    std::vector<int> v(n);
    const std::uint64_t span = static_cast<std::uint64_t>(static_cast<long>(hi) - lo) + 1;
    const long count = static_cast<long>(n);
#pragma omp parallel for
    for (long i = 0; i < count; ++i) {
        v[i] = lo + static_cast<int>(mix(seed * 0x9e3779b1ULL + static_cast<std::uint64_t>(i)) % span);
    }
    return v;
}

}  // namespace common
