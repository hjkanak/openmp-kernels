// Parallel bubble sort via odd-even transposition sort.
// Plain bubble sort has a dependency between neighbouring comparisons; odd-even transposition
// splits the work into alternating phases whose compare-exchange pairs are independent.
// The barrier at the end of every phase is the only synchronisation needed.
// Speedups are measured against the same algorithm run serially.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

static void bubble_sort_serial(std::vector<int>& v) {
    const long n = static_cast<long>(v.size());
    for (long pass = 0; pass < n - 1; ++pass) {
        bool swapped = false;
        for (long j = 0; j < n - 1 - pass; ++j) {
            if (v[j] > v[j + 1]) {
                std::swap(v[j], v[j + 1]);
                swapped = true;
            }
        }
        if (!swapped) break;
    }
}

// Same algorithm as below on one thread: the fair baseline for speedup.
static void odd_even_sort_serial(std::vector<int>& v) {
    const long n = static_cast<long>(v.size());
    int* a = v.data();
    for (long phase = 0; phase < n; ++phase)
        for (long i = phase % 2; i < n - 1; i += 2)
            if (a[i] > a[i + 1]) std::swap(a[i], a[i + 1]);
}

static void odd_even_sort_parallel(std::vector<int>& v) {
    const long n = static_cast<long>(v.size());
    int* a = v.data();
#pragma omp parallel
    {
        for (long phase = 0; phase < n; ++phase) {
            const long first = phase % 2;  // even phase: pairs (0,1),(2,3)..  odd phase: (1,2),(3,4)..
#pragma omp for
            for (long i = first; i < n - 1; i += 2)
                if (a[i] > a[i + 1]) std::swap(a[i], a[i + 1]);
            // implicit barrier here: phase p+1 must see all swaps of phase p
        }
    }
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{500, 2000}
                                              : std::vector<long>{2000, 10000, 30000};

    for (long n : sizes) {
        common::section("bubble sort, n = " + std::to_string(n));
        const auto input = common::random_ints(static_cast<std::size_t>(n), 0, 1000000);
        auto expected = input;
        const double t_std = common::best_time(3, [&] {
            expected = input;
            std::sort(expected.begin(), expected.end());
        });

        std::vector<int> work;
        const int reps = n >= 10000 ? 1 : 3;
        const double t_bubble = common::best_time_with_setup(reps, [&] { work = input; }, [&] { bubble_sort_serial(work); });
        common::table_header();
        common::table_row("serial bubble sort", 1, t_bubble, t_bubble, work == expected);
        const double t_serial = common::best_time_with_setup(reps, [&] { work = input; }, [&] { odd_even_sort_serial(work); });
        common::table_row("serial odd-even (baseline)", 1, t_serial, t_serial, work == expected);

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            const double tp = common::best_time_with_setup(reps, [&] { work = input; }, [&] { odd_even_sort_parallel(work); });
            common::table_row("odd-even transposition", t, tp, t_serial, work == expected);
        }
        std::printf("(std::sort on the same input: %.4f ms)\n", t_std * 1e3);
    }
    return common::exit_code();
}
