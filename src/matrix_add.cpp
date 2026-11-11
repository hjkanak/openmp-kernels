// Matrix addition C = A + B on row-major (flattened) matrices:
// parallelising only the outer loop vs. collapse(2).
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

static void add_serial(const double* A, const double* B, double* C, long rows, long cols) {
    for (long i = 0; i < rows; ++i)
        for (long j = 0; j < cols; ++j) C[i * cols + j] = A[i * cols + j] + B[i * cols + j];
}

static void add_outer(const double* A, const double* B, double* C, long rows, long cols) {
#pragma omp parallel for
    for (long i = 0; i < rows; ++i)
        for (long j = 0; j < cols; ++j) C[i * cols + j] = A[i * cols + j] + B[i * cols + j];
}

static void add_collapse(const double* A, const double* B, double* C, long rows, long cols) {
#pragma omp parallel for collapse(2)
    for (long i = 0; i < rows; ++i)
        for (long j = 0; j < cols; ++j) C[i * cols + j] = A[i * cols + j] + B[i * cols + j];
}

struct Shape {
    long rows, cols;
    int calls;          // calls per timed run, so tiny matrices give measurable times
    const char* note;
};

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);
    const std::vector<Shape> shapes =
        opt.quick ? std::vector<Shape>{{8, 8, 2000, "tiny"}, {4, 262144, 3, "few rows, very wide"}, {512, 512, 5, "square"}}
                  : std::vector<Shape>{{8, 8, 20000, "tiny"},
                                       {4, 4194304, 3, "few rows, very wide"},
                                       {4096, 4096, 3, "large square"}};

    for (const Shape& s : shapes) {
        common::section("matrix add, " + std::to_string(s.rows) + " x " + std::to_string(s.cols) + " (" + s.note + "), time per call");
        const long total = s.rows * s.cols;
        if (!common::fits_in_memory(4.0 * static_cast<double>(total) * sizeof(double))) continue;

        std::vector<double> A(total), B(total), ref(total), C(total);
#pragma omp parallel for
        for (long k = 0; k < total; ++k) {
            A[k] = static_cast<double>(k % 1024) * 0.25;
            B[k] = static_cast<double>(k % 777) * 0.5;
        }

        const int calls = s.calls;
        const double t_serial =
            common::best_time(3, [&] { for (int c = 0; c < calls; ++c) add_serial(A.data(), B.data(), ref.data(), s.rows, s.cols); }) / calls;
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial);

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            std::fill(C.begin(), C.end(), 0.0);
            double tp = common::best_time(3, [&] { for (int c = 0; c < calls; ++c) add_outer(A.data(), B.data(), C.data(), s.rows, s.cols); }) / calls;
            common::table_row("parallel for (outer loop)", t, tp, t_serial, C == ref);

            std::fill(C.begin(), C.end(), 0.0);
            tp = common::best_time(3, [&] { for (int c = 0; c < calls; ++c) add_collapse(A.data(), B.data(), C.data(), s.rows, s.cols); }) / calls;
            common::table_row("parallel for collapse(2)", t, tp, t_serial, C == ref);
        }
    }
    return common::exit_code();
}
