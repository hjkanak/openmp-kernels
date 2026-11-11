// 2D convolution of an image with a 3x3 filter (valid positions only, no padding):
// an H x W image produces an (H-2) x (W-2) output.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"

struct Filter {
    const char* name;
    float k[9];
    float scale;
};

static const Filter kFilters[] = {
    {"box blur", {1, 1, 1, 1, 1, 1, 1, 1, 1}, 1.0f / 9.0f},
    {"gaussian blur", {1, 2, 1, 2, 4, 2, 1, 2, 1}, 1.0f / 16.0f},
    {"sharpen", {0, -1, 0, -1, 5, -1, 0, -1, 0}, 1.0f},
    {"sobel (horizontal edges)", {-1, 0, 1, -2, 0, 2, -1, 0, 1}, 1.0f},
};

static inline float apply(const float* in, long w, long i, long j, const Filter& f) {
    float s = 0.0f;
    for (int di = 0; di < 3; ++di)
        for (int dj = 0; dj < 3; ++dj) s += in[(i + di) * w + (j + dj)] * f.k[di * 3 + dj];
    return s * f.scale;
}

static void conv_serial(const float* in, float* out, long h, long w, const Filter& f) {
    const long oh = h - 2, ow = w - 2;
    for (long i = 0; i < oh; ++i)
        for (long j = 0; j < ow; ++j) out[i * ow + j] = apply(in, w, i, j, f);
}

static void conv_rows(const float* in, float* out, long h, long w, const Filter& f) {
    const long oh = h - 2, ow = w - 2;
#pragma omp parallel for
    for (long i = 0; i < oh; ++i)
        for (long j = 0; j < ow; ++j) out[i * ow + j] = apply(in, w, i, j, f);
}

static void conv_collapse(const float* in, float* out, long h, long w, const Filter& f) {
    const long oh = h - 2, ow = w - 2;
#pragma omp parallel for collapse(2)
    for (long i = 0; i < oh; ++i)
        for (long j = 0; j < ow; ++j) out[i * ow + j] = apply(in, w, i, j, f);
}

static void conv_rows_simd(const float* in, float* out, long h, long w, const Filter& f) {
    const long oh = h - 2, ow = w - 2;
#pragma omp parallel for
    for (long i = 0; i < oh; ++i) {
#pragma omp simd
        for (long j = 0; j < ow; ++j) out[i * ow + j] = apply(in, w, i, j, f);
    }
}

static bool close_enough(const std::vector<float>& x, const std::vector<float>& y) {
    float worst = 0.0f;
    const long n = static_cast<long>(x.size());
#pragma omp parallel for reduction(max : worst)
    for (long i = 0; i < n; ++i) worst = std::max(worst, std::fabs(x[i] - y[i]));
    return worst < 1e-3f;
}

static std::vector<float> make_image(long h, long w) {
    std::vector<float> img(static_cast<std::size_t>(h * w));
#pragma omp parallel for
    for (long i = 0; i < h; ++i)
        for (long j = 0; j < w; ++j) img[i * w + j] = static_cast<float>((i * 31 + j * 17) % 256);
    return img;
}

// Hand-checkable case: a 5x5 ramp with the box filter gives a 3x3 result centred on 70..190.
static bool small_example() {
    std::vector<float> img(25);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) img[i * 5 + j] = static_cast<float>(10 * (i * 5 + j + 1));
    std::vector<float> out(9);
    conv_serial(img.data(), out.data(), 5, 5, kFilters[0]);
    const float expect[9] = {70, 80, 90, 120, 130, 140, 170, 180, 190};
    for (int k = 0; k < 9; ++k)
        if (std::fabs(out[k] - expect[k]) > 1e-3f) return false;
    return true;
}

int main(int argc, char** argv) {
    const auto opt = common::parse_args(argc, argv);

    common::section("correctness");
    const bool example_ok = small_example();
    std::printf("5x5 example with box filter: %s\n", example_ok ? "ok" : "FAIL");
    if (!example_ok) ++common::failure_count();

    {
        const long h = opt.quick ? 300 : 700, w = opt.quick ? 400 : 900;
        const auto img = make_image(h, w);
        std::vector<float> ref(static_cast<std::size_t>((h - 2) * (w - 2))), out(ref.size());
        omp_set_num_threads(opt.threads.back());
        for (const Filter& f : kFilters) {
            conv_serial(img.data(), ref.data(), h, w, f);
            conv_rows(img.data(), out.data(), h, w, f);
            bool ok = close_enough(out, ref);
            conv_collapse(img.data(), out.data(), h, w, f);
            ok = ok && close_enough(out, ref);
            conv_rows_simd(img.data(), out.data(), h, w, f);
            ok = ok && close_enough(out, ref);
            std::printf("%-26s parallel matches serial: %s\n", f.name, ok ? "ok" : "FAIL");
            if (!ok) ++common::failure_count();
        }
    }

    const std::vector<long> sizes = opt.quick ? std::vector<long>{256, 1024} : std::vector<long>{512, 2048, 8192};
    for (long n : sizes) {
        common::section("convolution (box blur), image " + std::to_string(n) + " x " + std::to_string(n));
        const long on = n - 2;
        if (!common::fits_in_memory(static_cast<double>(n * n + on * on) * sizeof(float))) continue;
        const auto img = make_image(n, n);
        std::vector<float> ref(static_cast<std::size_t>(on * on)), out(ref.size());

        const Filter& f = kFilters[0];
        const double t_serial = common::best_time(3, [&] { conv_serial(img.data(), ref.data(), n, n, f); });
        common::table_header();
        common::table_row("serial", 1, t_serial, t_serial);

        for (int t : opt.threads) {
            omp_set_num_threads(t);
            std::fill(out.begin(), out.end(), 0.0f);
            double tp = common::best_time(3, [&] { conv_rows(img.data(), out.data(), n, n, f); });
            common::table_row("parallel for (rows)", t, tp, t_serial, close_enough(out, ref));

            std::fill(out.begin(), out.end(), 0.0f);
            tp = common::best_time(3, [&] { conv_collapse(img.data(), out.data(), n, n, f); });
            common::table_row("parallel for collapse(2)", t, tp, t_serial, close_enough(out, ref));

            std::fill(out.begin(), out.end(), 0.0f);
            tp = common::best_time(3, [&] { conv_rows_simd(img.data(), out.data(), n, n, f); });
            common::table_row("parallel for + simd", t, tp, t_serial, close_enough(out, ref));
        }
    }
    return common::exit_code();
}
