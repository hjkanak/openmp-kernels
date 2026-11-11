// Maximum / minimum of an array, and the index where it occurs.
// Ties always resolve to the lowest index, so every variant agrees with the serial scan.
#include <climits>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

struct ValIdx {
    int val;
    long idx;
};

struct alignas(64) PaddedValIdx {  // one cache line per thread to avoid false sharing
    ValIdx v;
};

struct MaxPolicy {
    static bool better(int x, int y) { return x > y; }
    static int worst() { return INT_MIN; }
};

struct MinPolicy {
    static bool better(int x, int y) { return x < y; }
    static int worst() { return INT_MAX; }
};

// ------------------------------------------------------------ value only --

static int max_value(const int* a, long n) {
    int m = a[0];
#pragma omp parallel for reduction(max : m)
    for (long i = 1; i < n; ++i)
        if (a[i] > m) m = a[i];
    return m;
}

static int min_value(const int* a, long n) {
    int m = a[0];
#pragma omp parallel for reduction(min : m)
    for (long i = 1; i < n; ++i)
        if (a[i] < m) m = a[i];
    return m;
}

// --------------------------------------------------------- value + index --

template <class P>
static ValIdx extreme_serial(const int* a, long n) {
    ValIdx best{a[0], 0};
    for (long i = 1; i < n; ++i)
        if (P::better(a[i], best.val)) best = ValIdx{a[i], i};
    return best;
}

// Shared (value, index) pair guarded by a critical section on every iteration.
template <class P>
static ValIdx extreme_critical(const int* a, long n) {
    ValIdx best{a[0], 0};
#pragma omp parallel for
    for (long i = 1; i < n; ++i) {
#pragma omp critical(extreme_pair)
        {
            if (P::better(a[i], best.val) || (a[i] == best.val && i < best.idx)) best = ValIdx{a[i], i};
        }
    }
    return best;
}

// Each thread scans its own contiguous chunk, then one serial pass combines the results.
template <class P>
static ValIdx extreme_per_thread(const int* a, long n) {
    std::vector<PaddedValIdx> local(omp_get_max_threads(), PaddedValIdx{ValIdx{P::worst(), -1}});
#pragma omp parallel
    {
        const int t = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const long lo = n * t / nt;
        const long hi = n * (t + 1) / nt;
        ValIdx best{P::worst(), -1};
        for (long i = lo; i < hi; ++i)
            if (best.idx < 0 || P::better(a[i], best.val)) best = ValIdx{a[i], i};
        local[t].v = best;
    }
    ValIdx best{P::worst(), -1};
    for (const auto& slot : local) {  // chunks are in index order, so strict comparison keeps the lowest index
        if (slot.v.idx < 0) continue;
        if (best.idx < 0 || P::better(slot.v.val, best.val)) best = slot.v;
    }
    return best;
}

// User-defined reductions (OpenMP 4.0+) that combine (value, index) pairs.
static inline ValIdx pick_max(ValIdx x, ValIdx y) {
    return (y.val > x.val || (y.val == x.val && y.idx < x.idx)) ? y : x;
}
static inline ValIdx pick_min(ValIdx x, ValIdx y) {
    return (y.val < x.val || (y.val == x.val && y.idx < x.idx)) ? y : x;
}

#pragma omp declare reduction(maxloc : ValIdx : omp_out = pick_max(omp_out, omp_in)) \
    initializer(omp_priv = ValIdx{INT_MIN, LONG_MAX})
#pragma omp declare reduction(minloc : ValIdx : omp_out = pick_min(omp_out, omp_in)) \
    initializer(omp_priv = ValIdx{INT_MAX, LONG_MAX})

static ValIdx max_index_reduction(const int* a, long n) {
    ValIdx best{INT_MIN, LONG_MAX};
#pragma omp parallel for reduction(maxloc : best)
    for (long i = 0; i < n; ++i) best = pick_max(best, ValIdx{a[i], i});
    return best;
}

static ValIdx min_index_reduction(const int* a, long n) {
    ValIdx best{INT_MAX, LONG_MAX};
#pragma omp parallel for reduction(minloc : best)
    for (long i = 0; i < n; ++i) best = pick_min(best, ValIdx{a[i], i});
    return best;
}

// ---------------------------------------------------------------- driver --

template <class P>
static void run(const char* label, const std::vector<int>& data, const common::Options& opt,
                int (*value_fn)(const int*, long), ValIdx (*reduction_fn)(const int*, long)) {
    const long n = static_cast<long>(data.size());
    const int* a = data.data();
    const int reps = n >= 100000000 ? 2 : 3;

    ValIdx ref{};
    const double t_serial = common::best_time(reps, [&] { ref = extreme_serial<P>(a, n); });
    std::printf("\n%s (value %d, first at index %ld)\n", label, ref.val, ref.idx);
    common::table_header();
    common::table_row("serial value+index", 1, t_serial, t_serial);

    auto same = [&](ValIdx r) { return r.val == ref.val && r.idx == ref.idx; };
    for (int t : opt.threads) {
        omp_set_num_threads(t);
        int v = 0;
        ValIdx r{};
        double tp = common::best_time(reps, [&] { v = value_fn(a, n); });
        common::table_row("reduction (value only)", t, tp, t_serial, v == ref.val);

        tp = common::best_time(reps, [&] { r = reduction_fn(a, n); });
        common::table_row("declared reduction", t, tp, t_serial, same(r));

        tp = common::best_time(reps, [&] { r = extreme_per_thread<P>(a, n); });
        common::table_row("per-thread + combine", t, tp, t_serial, same(r));

        if (n <= 10000000) {  // a critical section per element is impractically slow beyond this
            tp = common::best_time(1, [&] { r = extreme_critical<P>(a, n); });
            common::table_row("critical section", t, tp, t_serial, same(r));
        }
    }
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{1000000, 10000000}
                                              : std::vector<long>{10000000, 100000000};
    for (long n : sizes) {
        common::section("max / min with index, n = " + std::to_string(n));
        if (!common::fits_in_memory(static_cast<double>(n) * sizeof(int))) continue;
        const auto data = common::random_ints(static_cast<std::size_t>(n), 0, 1000000);
        run<MaxPolicy>("maximum", data, opt, max_value, max_index_reduction);
        run<MinPolicy>("minimum", data, opt, min_value, min_index_reduction);
    }
    return common::exit_code();
}
