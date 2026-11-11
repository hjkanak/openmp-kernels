// Naive dense matrix multiplication C = A x B (row-major, flattened).
// Compares which loop is parallelised (i vs. collapse(i,j)) and the i-j-k vs. i-k-j loop order.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

// i-j-k: the inner loop walks down a column of B (strided access).
static void mm_ijk_serial(const double* A, const double* B, double* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

static void mm_ijk_outer(const double* A, const double* B, double* C, int n) {
#pragma omp parallel for
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

static void mm_ijk_collapse(const double* A, const double* B, double* C, int n) {
#pragma omp parallel for collapse(2)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

// i-k-j: the inner loop walks along rows of B and C (contiguous access).
static void mm_ikj_serial(const double* A, const double* B, double* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) C[i * n + j] = 0.0;
        for (int k = 0; k < n; ++k) {
            const double aik = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += aik * B[k * n + j];
        }
    }
}

static void mm_ikj_outer(const double* A, const double* B, double* C, int n) {
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) C[i * n + j] = 0.0;
        for (int k = 0; k < n; ++k) {
            const double aik = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += aik * B[k * n + j];
        }
    }
}

static bool close_enough(const std::vector<double>& x, const std::vector<double>& y) {
    double worst = 0.0;
    const long n = static_cast<long>(x.size());
#pragma omp parallel for reduction(max : worst)
    for (long i = 0; i < n; ++i) worst = std::max(worst, std::fabs(x[i] - y[i]));
    return worst < 1e-8;
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<int> sizes = opt.quick ? std::vector<int>{128, 256} : std::vector<int>{256, 512, 1024};

    for (int n : sizes) {
        common::section("matrix multiply, n = " + std::to_string(n));
        const long total = static_cast<long>(n) * n;
        std::vector<double> A(total), B(total), ref(total), C(total);
#pragma omp parallel for
        for (long k = 0; k < total; ++k) {
            A[k] = static_cast<double>((k * 7) % 13) / 13.0;
            B[k] = static_cast<double>((k * 5) % 11) / 11.0;
        }

        const int reps = n >= 1024 ? 1 : (n >= 512 ? 2 : 3);
        const double t_ijk = common::best_time(reps, [&] { mm_ijk_serial(A.data(), B.data(), ref.data(), n); });
        const double t_ikj = common::best_time(reps, [&] { mm_ikj_serial(A.data(), B.data(), C.data(), n); });

        common::table_header();
        common::table_row("serial i-j-k", 1, t_ijk, t_ijk);
        common::table_row("serial i-k-j", 1, t_ikj, t_ikj, close_enough(C, ref));

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            std::fill(C.begin(), C.end(), 0.0);
            double tp = common::best_time(reps, [&] { mm_ijk_outer(A.data(), B.data(), C.data(), n); });
            common::table_row("i-j-k, parallel i", t, tp, t_ijk, close_enough(C, ref));

            std::fill(C.begin(), C.end(), 0.0);
            tp = common::best_time(reps, [&] { mm_ijk_collapse(A.data(), B.data(), C.data(), n); });
            common::table_row("i-j-k, collapse(2)", t, tp, t_ijk, close_enough(C, ref));

            std::fill(C.begin(), C.end(), 0.0);
            tp = common::best_time(reps, [&] { mm_ikj_outer(A.data(), B.data(), C.data(), n); });
            common::table_row("i-k-j, parallel i", t, tp, t_ikj, close_enough(C, ref));
        }
    }
    return common::exit_code();
}
