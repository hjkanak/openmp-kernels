// Element-wise vector addition c[i] = a[i] + b[i]: the simplest `parallel for`.
#include <string>
#include <vector>

#include "common.hpp"

static void add_serial(const double* a, const double* b, double* c, long n) {
    for (long i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

static void add_parallel(const double* a, const double* b, double* c, long n) {
#pragma omp parallel for
    for (long i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

// Inputs are small integers stored as doubles, so every sum is exact and the
// result can be compared bit-for-bit against a + b.
static bool exact(const std::vector<double>& a, const std::vector<double>& b,
                  const std::vector<double>& c) {
    const long n = static_cast<long>(a.size());
    long bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (long i = 0; i < n; ++i)
        if (c[i] != a[i] + b[i]) ++bad;
    return bad == 0;
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick
                                        ? std::vector<long>{100000, 1000000}
                                        : std::vector<long>{100000, 1000000, 10000000, 100000000};

    for (long n : sizes) {
        common::section("vector add, n = " + std::to_string(n));
        if (!common::fits_in_memory(3.0 * static_cast<double>(n) * sizeof(double))) continue;

        std::vector<double> a(n), b(n), c(n);
#pragma omp parallel for
        for (long i = 0; i < n; ++i) {
            a[i] = static_cast<double>(i % 100003);
            b[i] = static_cast<double>((i * 7) % 99991);
        }

        const int reps = n >= 100000000 ? 2 : 5;
        const double t_serial = common::best_time(reps, [&] { add_serial(a.data(), b.data(), c.data(), n); });
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial, exact(a, b, c));

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            std::fill(c.begin(), c.end(), 0.0);
            const double tp = common::best_time(reps, [&] { add_parallel(a.data(), b.data(), c.data(), n); });
            common::table_row("parallel for", t, tp, t_serial, exact(a, b, c));
        }
    }
    return common::exit_code();
}
