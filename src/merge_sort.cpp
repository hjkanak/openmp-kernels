// Merge sort with recursive OpenMP tasks. Small sub-arrays fall back to the serial sort so the
// program doesn't drown in tiny tasks; the cutoff is swept at the end.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

// Merges the sorted ranges a[left..mid] and a[mid+1..right] (inclusive bounds) using tmp.
static void merge(int* a, int* tmp, long left, long mid, long right) {
    long i = left, j = mid + 1, k = left;
    while (i <= mid && j <= right) tmp[k++] = (a[j] < a[i]) ? a[j++] : a[i++];
    while (i <= mid) tmp[k++] = a[i++];
    while (j <= right) tmp[k++] = a[j++];
    std::copy(tmp + left, tmp + right + 1, a + left);
}

static void merge_sort_serial(int* a, int* tmp, long left, long right) {
    if (left >= right) return;
    const long mid = left + (right - left) / 2;
    merge_sort_serial(a, tmp, left, mid);
    merge_sort_serial(a, tmp, mid + 1, right);
    merge(a, tmp, left, mid, right);
}

static void merge_sort_tasks(int* a, int* tmp, long left, long right, long cutoff) {
    if (left >= right) return;
    if (right - left + 1 <= cutoff) {
        merge_sort_serial(a, tmp, left, right);
        return;
    }
    const long mid = left + (right - left) / 2;
    // The two halves are disjoint ranges of a and tmp, so the tasks never touch the same elements.
#pragma omp task firstprivate(a, tmp, left, mid, cutoff)
    merge_sort_tasks(a, tmp, left, mid, cutoff);
#pragma omp task firstprivate(a, tmp, mid, right, cutoff)
    merge_sort_tasks(a, tmp, mid + 1, right, cutoff);
    // Both halves must be finished before they can be merged.
#pragma omp taskwait
    merge(a, tmp, left, mid, right);
}

static void sort_serial(std::vector<int>& v, std::vector<int>& tmp) {
    merge_sort_serial(v.data(), tmp.data(), 0, static_cast<long>(v.size()) - 1);
}

static void sort_parallel(std::vector<int>& v, std::vector<int>& tmp, long cutoff) {
    int* a = v.data();
    int* t = tmp.data();
    const long n = static_cast<long>(v.size());
#pragma omp parallel
    {
#pragma omp single
        merge_sort_tasks(a, t, 0, n - 1, cutoff);
    }
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const long default_cutoff = 2048;
    const std::vector<long> sizes = opt.quick ? std::vector<long>{10000, 100000, 1000000}
                                              : std::vector<long>{10000, 100000, 1000000, 10000000};

    for (long n : sizes) {
        common::section("merge sort, n = " + std::to_string(n) + ", cutoff = " + std::to_string(default_cutoff));
        const auto input = common::random_ints(static_cast<std::size_t>(n), 0, 1000000000);
        std::vector<int> work, tmp(static_cast<std::size_t>(n));

        const int reps = n >= 10000000 ? 2 : 5;
        const double t_serial = common::best_time_with_setup(reps, [&] { work = input; }, [&] { sort_serial(work, tmp); });
        const std::vector<int> expected = work;
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial, std::is_sorted(work.begin(), work.end()));

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            const double tp = common::best_time_with_setup(reps, [&] { work = input; }, [&] { sort_parallel(work, tmp, default_cutoff); });
            common::table_row("tasks", t, tp, t_serial, work == expected);
        }
    }

    // Effect of the cutoff at a fixed size and thread count.
    const long n = opt.quick ? 1000000 : 10000000;
    const int threads = opt.threads.back();
    common::section("cutoff sweep, n = " + std::to_string(n) + ", " + std::to_string(threads) + " threads");
    const auto input = common::random_ints(static_cast<std::size_t>(n), 0, 1000000000);
    std::vector<int> work, tmp(static_cast<std::size_t>(n));
    const double t_serial = common::best_time_with_setup(2, [&] { work = input; }, [&] { sort_serial(work, tmp); });
    const std::vector<int> expected = work;
    common::table_header();
    common::table_row("serial", 1, t_serial, t_serial);
    omp_set_num_threads(threads);
    for (long cutoff : {16L, 128L, 1024L, 8192L, 65536L, 524288L, 4194304L}) {
        const double tp = common::best_time_with_setup(2, [&] { work = input; }, [&] { sort_parallel(work, tmp, cutoff); });
        common::table_row("cutoff " + std::to_string(cutoff), threads, tp, t_serial, work == expected);
    }
    return common::exit_code();
}
