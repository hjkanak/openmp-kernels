// Matrix transpose (square, row-major): out-of-place variants and an in-place triangular swap.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

constexpr long kTile = 32;

static void transpose_serial(const double* A, double* B, long n) {
    for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j) B[j * n + i] = A[i * n + j];
}

static void transpose_outer(const double* A, double* B, long n) {
#pragma omp parallel for
    for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j) B[j * n + i] = A[i * n + j];
}

static void transpose_collapse(const double* A, double* B, long n) {
#pragma omp parallel for collapse(2)
    for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j) B[j * n + i] = A[i * n + j];
}

// Tiled: each task copies a kTile x kTile block, which keeps both the reads and the writes cache-friendly.
static void transpose_tiled(const double* A, double* B, long n) {
#pragma omp parallel for collapse(2)
    for (long ii = 0; ii < n; ii += kTile)
        for (long jj = 0; jj < n; jj += kTile) {
            const long imax = std::min(ii + kTile, n);
            const long jmax = std::min(jj + kTile, n);
            for (long i = ii; i < imax; ++i)
                for (long j = jj; j < jmax; ++j) B[j * n + i] = A[i * n + j];
        }
}

// In place: swap A[i][j] with A[j][i] for j > i. Rows get shorter as i grows, so use dynamic scheduling.
static void transpose_in_place_serial(double* A, long n) {
    for (long i = 0; i < n; ++i)
        for (long j = i + 1; j < n; ++j) std::swap(A[i * n + j], A[j * n + i]);
}

static void transpose_in_place_parallel(double* A, long n) {
#pragma omp parallel for schedule(dynamic, 16)
    for (long i = 0; i < n; ++i)
        for (long j = i + 1; j < n; ++j) std::swap(A[i * n + j], A[j * n + i]);
}

// A[i][j] holds i*n + j, so B must hold j*n + i at [i][j].
static bool is_transpose_of_original(const std::vector<double>& B, long n) {
    long bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j)
            if (B[i * n + j] != static_cast<double>(j * n + i)) ++bad;
    return bad == 0;
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<long> sizes = opt.quick ? std::vector<long>{256, 1024}
                                              : std::vector<long>{1024, 4096, 8192};

    for (long n : sizes) {
        common::section("transpose, " + std::to_string(n) + " x " + std::to_string(n));
        if (!common::fits_in_memory(2.0 * static_cast<double>(n) * static_cast<double>(n) * sizeof(double))) continue;

        const long total = n * n;
        std::vector<double> A(total), B(total);
#pragma omp parallel for
        for (long k = 0; k < total; ++k) A[k] = static_cast<double>(k);

        const int reps = 3;
        const double t_serial = common::best_time(reps, [&] { transpose_serial(A.data(), B.data(), n); });
        common::table_header();
        common::table_row("serial (out of place)", 1, t_serial, t_serial, is_transpose_of_original(B, n));

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            std::fill(B.begin(), B.end(), 0.0);
            double tp = common::best_time(reps, [&] { transpose_outer(A.data(), B.data(), n); });
            common::table_row("parallel for (outer)", t, tp, t_serial, is_transpose_of_original(B, n));

            std::fill(B.begin(), B.end(), 0.0);
            tp = common::best_time(reps, [&] { transpose_collapse(A.data(), B.data(), n); });
            common::table_row("parallel for collapse(2)", t, tp, t_serial, is_transpose_of_original(B, n));

            std::fill(B.begin(), B.end(), 0.0);
            tp = common::best_time(reps, [&] { transpose_tiled(A.data(), B.data(), n); });
            common::table_row("tiled, collapse(2)", t, tp, t_serial, is_transpose_of_original(B, n));
        }

        // In place. The matrix is reset before every run, so after the last run it holds exactly one transpose.
        std::vector<double>& M = B;
        auto reset = [&] {
#pragma omp parallel for
            for (long k = 0; k < total; ++k) M[k] = static_cast<double>(k);
        };
        std::printf("\nin place:\n");
        common::table_header();
        const double t_inplace = common::best_time_with_setup(reps, reset, [&] { transpose_in_place_serial(M.data(), n); });
        common::table_row("serial (in place)", 1, t_inplace, t_inplace, is_transpose_of_original(M, n));
        for (int t : opt.threads) {
            omp_set_num_threads(t);
            const double tp = common::best_time_with_setup(reps, reset, [&] { transpose_in_place_parallel(M.data(), n); });
            common::table_row("parallel, dynamic", t, tp, t_inplace, is_transpose_of_original(M, n));
        }
    }
    return common::exit_code();
}
