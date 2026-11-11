// Frequency count of values 0..9, comparing ways of avoiding the race on the shared bins.
#include <array>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

constexpr int kBins = 10;
using Hist = std::array<long, kBins>;

static Hist hist_serial(const int* a, long n) {
    Hist h{};
    for (long i = 0; i < n; ++i) ++h[a[i]];
    return h;
}

static Hist hist_atomic(const int* a, long n) {
    Hist h{};
    long* bins = h.data();
#pragma omp parallel for
    for (long i = 0; i < n; ++i) {
#pragma omp atomic
        ++bins[a[i]];
    }
    return h;
}

static Hist hist_critical(const int* a, long n) {
    Hist h{};
    long* bins = h.data();
#pragma omp parallel for
    for (long i = 0; i < n; ++i) {
#pragma omp critical(histogram_bins)
        ++bins[a[i]];
    }
    return h;
}

// Array-section reduction (OpenMP 4.5): each thread gets private bins that are summed at the end.
static Hist hist_reduction(const int* a, long n) {
    long bins[kBins] = {0};
#pragma omp parallel for reduction(+ : bins[:kBins])
    for (long i = 0; i < n; ++i) ++bins[a[i]];
    Hist h{};
    for (int b = 0; b < kBins; ++b) h[b] = bins[b];
    return h;
}

// Same idea written out by hand: private bins, merged once per thread.
static Hist hist_private_copies(const int* a, long n) {
    Hist h{};
    long* bins = h.data();
#pragma omp parallel
    {
        long local[kBins] = {0};
#pragma omp for nowait
        for (long i = 0; i < n; ++i) ++local[a[i]];
#pragma omp critical(histogram_merge)
        for (int b = 0; b < kBins; ++b) bins[b] += local[b];
    }
    return h;
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{1000000, 10000000}
                                              : std::vector<long>{1000000, 10000000, 100000000};

    for (long n : sizes) {
        common::section("histogram of 0..9, n = " + std::to_string(n));
        if (!common::fits_in_memory(static_cast<double>(n) * sizeof(int))) continue;
        const auto data = common::random_ints(static_cast<std::size_t>(n), 0, kBins - 1);
        const int* a = data.data();

        Hist expected{};
        const int reps = n >= 100000000 ? 2 : 3;
        const double t_serial = common::best_time(reps, [&] { expected = hist_serial(a, n); });
        std::printf("counts:");
        for (long c : expected) std::printf(" %ld", c);
        std::printf("\n");
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial);

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            Hist got{};
            double tp = common::best_time(reps, [&] { got = hist_reduction(a, n); });
            common::table_row("array reduction", t, tp, t_serial, got == expected);

            tp = common::best_time(reps, [&] { got = hist_private_copies(a, n); });
            common::table_row("private bins + merge", t, tp, t_serial, got == expected);

            tp = common::best_time(1, [&] { got = hist_atomic(a, n); });
            common::table_row("atomic per element", t, tp, t_serial, got == expected);

            if (n <= 10000000) {  // too slow to be worth repeating at larger sizes
                tp = common::best_time(1, [&] { got = hist_critical(a, n); });
                common::table_row("critical per element", t, tp, t_serial, got == expected);
            }
        }
    }
    return common::exit_code();
}
