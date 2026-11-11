// Searching an unsorted array for a value: report whether it exists and the index of its first occurrence.
#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

static long find_serial(const int* a, long n, int target) {
    for (long i = 0; i < n; ++i)
        if (a[i] == target) return i;
    return -1;
}

// Scans everything; reduction(min) keeps the lowest matching index.
static long find_reduction(const int* a, long n, int target) {
    long first = n;
#pragma omp parallel for reduction(min : first)
    for (long i = 0; i < n; ++i)
        if (a[i] == target && i < first) first = i;
    return first == n ? -1 : first;
}

// Blocks are dealt round-robin to threads. A thread stops as soon as its next block
// starts after the best match found so far, so the search ends early and still returns
// the first occurrence.
static long find_early_exit(const int* a, long n, int target) {
    const long block = 8192;
    const long nblocks = (n + block - 1) / block;
    std::atomic<long> best(n);
#pragma omp parallel
    {
        const int t = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        for (long b = t; b < nblocks; b += nt) {
            const long start = b * block;
            if (start >= best.load(std::memory_order_relaxed)) break;
            const long end = std::min(start + block, n);
            for (long i = start; i < end; ++i) {
                if (a[i] == target) {
                    long cur = best.load(std::memory_order_relaxed);
                    while (i < cur && !best.compare_exchange_weak(cur, i)) {
                    }
                    break;
                }
            }
        }
    }
    const long r = best.load();
    return r == n ? -1 : r;
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{100000, 1000000}
                                              : std::vector<long>{1000000, 10000000, 100000000};

    struct Case {
        const char* name;
        double position;  // fraction of the array where the value sits; < 0 means absent
    };
    const Case cases[] = {{"found early (10%)", 0.10}, {"found late (90%)", 0.90}, {"not present", -1.0}};

    for (long n : sizes) {
        if (!common::fits_in_memory(static_cast<double>(n) * sizeof(int))) continue;
        auto data = common::random_ints(static_cast<std::size_t>(n), 0, 1000000000);  // never negative

        for (const Case& c : cases) {
            common::section("array search, n = " + std::to_string(n) + ", " + c.name);
            int target = -2;  // absent
            if (c.position >= 0) {
                target = -1;
                const long pos = static_cast<long>(c.position * static_cast<double>(n));
                data[pos] = target;
                if (pos + n / 20 < n) data[pos + n / 20] = target;  // a later duplicate
            }

            const int reps = n >= 100000000 ? 2 : 3;
            long expected = 0;
            const double t_serial = common::best_time(reps, [&] { expected = find_serial(data.data(), n, target); });
            std::printf("first index: %ld\n", expected);
            common::table_header();
            common::table_row("serial", 1, t_serial, t_serial);

            for (int t : opt.threads) {
                omp_set_num_threads(t);
                long got = 0;
                double tp = common::best_time(reps, [&] { got = find_reduction(data.data(), n, target); });
                common::table_row("full scan, reduction(min)", t, tp, t_serial, got == expected);

                tp = common::best_time(reps, [&] { got = find_early_exit(data.data(), n, target); });
                common::table_row("early exit", t, tp, t_serial, got == expected);
            }

            if (c.position >= 0) {  // restore the original values before the next case
                const long pos = static_cast<long>(c.position * static_cast<double>(n));
                const auto fresh = common::random_ints(static_cast<std::size_t>(n), 0, 1000000000);
                data[pos] = fresh[pos];
                if (pos + n / 20 < n) data[pos + n / 20] = fresh[pos + n / 20];
            }
        }
    }
    return common::exit_code();
}
