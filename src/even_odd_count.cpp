// Counting even and odd elements: two reduction variables in one loop vs. atomic updates.
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

struct Counts {
    long even, odd;
    bool operator==(const Counts& o) const { return even == o.even && odd == o.odd; }
};

static Counts count_serial(const int* a, long n) {
    long even = 0, odd = 0;
    for (long i = 0; i < n; ++i) {
        if (a[i] % 2 == 0) ++even;
        else ++odd;
    }
    return {even, odd};
}

static Counts count_reduction(const int* a, long n) {
    long even = 0, odd = 0;
#pragma omp parallel for reduction(+ : even, odd)
    for (long i = 0; i < n; ++i) {
        if (a[i] % 2 == 0) ++even;
        else ++odd;
    }
    return {even, odd};
}

static Counts count_atomic(const int* a, long n) {
    long even = 0, odd = 0;
#pragma omp parallel for
    for (long i = 0; i < n; ++i) {
        if (a[i] % 2 == 0) {
#pragma omp atomic
            ++even;
        } else {
#pragma omp atomic
            ++odd;
        }
    }
    return {even, odd};
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{100000, 1000000}
                                              : std::vector<long>{100000, 1000000, 10000000, 100000000};

    for (long n : sizes) {
        common::section("even / odd count, n = " + std::to_string(n));
        if (!common::fits_in_memory(static_cast<double>(n) * sizeof(int))) continue;
        const auto data = common::random_ints(static_cast<std::size_t>(n), 0, 1000000000);
        const int* a = data.data();

        Counts expected{};
        const int reps = n >= 100000000 ? 2 : 5;
        const double t_serial = common::best_time(reps, [&] { expected = count_serial(a, n); });
        std::printf("even: %ld, odd: %ld\n", expected.even, expected.odd);
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial, expected.even + expected.odd == n);

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            Counts got{};
            double tp = common::best_time(reps, [&] { got = count_reduction(a, n); });
            common::table_row("reduction(+:even,odd)", t, tp, t_serial, got == expected && got.even + got.odd == n);

            tp = common::best_time(n >= 100000000 ? 1 : 3, [&] { got = count_atomic(a, n); });
            common::table_row("atomic", t, tp, t_serial, got == expected && got.even + got.odd == n);
        }
    }
    return common::exit_code();
}
