// Summing an array: a deliberate data race, then the fixes (reduction, critical, atomic).
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

static long sum_serial(const long* a, long n) {
    long sum = 0;
    for (long i = 0; i < n; ++i) sum += a[i];
    return sum;
}

// Intentionally broken: every thread updates the shared `sum` with no protection.
static long sum_racy(const long* a, long n) {
    long sum = 0;
#pragma omp parallel for
    for (long i = 0; i < n; ++i) sum += a[i];
    return sum;
}

static long sum_reduction(const long* a, long n) {
    long sum = 0;
#pragma omp parallel for reduction(+ : sum)
    for (long i = 0; i < n; ++i) sum += a[i];
    return sum;
}

static long sum_critical(const long* a, long n) {
    long sum = 0;
#pragma omp parallel for
    for (long i = 0; i < n; ++i) {
#pragma omp critical(array_sum)
        sum += a[i];
    }
    return sum;
}

static long sum_atomic(const long* a, long n) {
    long sum = 0;
#pragma omp parallel for
    for (long i = 0; i < n; ++i) {
#pragma omp atomic
        sum += a[i];
    }
    return sum;
}

static std::vector<long> make_data(long n) {
    std::vector<long> a(n);
#pragma omp parallel for
    for (long i = 0; i < n; ++i) a[i] = (i % 1000) + 1;
    return a;
}

static void race_demo(const common::Options& opt) {
    const long n = opt.quick ? 1000000 : 10000000;
    const int threads = opt.threads.back();
    const auto a = make_data(n);
    const long expected = sum_serial(a.data(), n);

    common::section("data race demo, n = " + std::to_string(n) + ", " + std::to_string(threads) + " threads");
    std::printf("expected sum: %ld\n", expected);
    omp_set_num_threads(threads);
    int wrong = 0;
    for (int run = 1; run <= 5; ++run) {
        const long got = sum_racy(a.data(), n);
        const bool ok = got == expected;
        if (!ok) ++wrong;
        std::printf("  unsynchronised run %d: %-14ld %s\n", run, got, ok ? "(matched by luck)" : "(wrong)");
    }
    std::printf("%d of 5 unsynchronised runs gave a wrong total\n", wrong);
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    race_demo(opt);

    const std::vector<long> sizes = opt.quick ? std::vector<long>{1000000, 10000000}
                                              : std::vector<long>{10000000, 100000000};
    for (long n : sizes) {
        common::section("array sum, n = " + std::to_string(n));
        if (!common::fits_in_memory(static_cast<double>(n) * sizeof(long))) continue;
        const auto a = make_data(n);

        long expected = 0;
        const int reps = n >= 100000000 ? 2 : 3;
        const double t_serial = common::best_time(reps, [&] { expected = sum_serial(a.data(), n); });
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial);

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            long got = 0;
            double tp = common::best_time(reps, [&] { got = sum_reduction(a.data(), n); });
            common::table_row("reduction(+:sum)", t, tp, t_serial, got == expected);

            tp = common::best_time(1, [&] { got = sum_atomic(a.data(), n); });
            common::table_row("atomic", t, tp, t_serial, got == expected);

            if (n <= 10000000) {  // far too slow to repeat at larger sizes
                tp = common::best_time(1, [&] { got = sum_critical(a.data(), n); });
                common::table_row("critical", t, tp, t_serial, got == expected);
            }
        }
    }
    return common::exit_code();
}
