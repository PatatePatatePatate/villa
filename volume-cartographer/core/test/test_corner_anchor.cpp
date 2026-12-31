#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerAnchor.hpp"
#include "PinnedGrid.hpp"
#include "wide_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace
{
using vc::snap::fitAnchorPhase;
using vc::snap::PinnedGrid;

TEST_CASE("the free velocity solve keeps the constant mode and removes screening and bending")
{
    cv::setNumThreads(1);
    constexpr int rows = 7, cols = 9;
    constexpr double screen = .00035, bend = 3.5, pi = std::numbers::pi;
    const auto eigen = [](double a) { return 4 * std::pow(std::sin(a / 2), 2); };
    const double lambda = eigen(2 * pi / rows) + eigen(pi / cols);
    const double multiplier = lambda + bend * lambda * lambda + screen;
    cv::Mat1d signal(rows, cols), rhs(rows, cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double mode = std::cos(2 * pi * (r + .5) / rows) * std::cos(pi * (c + .5) / cols);
            signal(r, c) = 2.5 + mode;
            rhs(r, c) = 2.5 * screen + multiplier * mode;
        }
    }
    const PinnedGrid grid(rows, cols, 3, 3, bend, screen);
    CHECK(cv::norm(grid.solveFree(rhs), signal, cv::NORM_INF) < 1e-10);
    const auto precise = grid.solvePrecise(rhs);
    const auto previous = grid.solve(rhs);
    for (int i = 0; i < rows * cols; ++i) {
        REQUIRE(static_cast<float>(precise(i)) == previous[i]);
        if ((i / cols) % 3 == 0 && (i % cols) % 4 == 0)
            CHECK(precise(i) == 0.);
    }
    CHECK_THROWS_AS((void)PinnedGrid(rows, cols, 3, 3, bend, 0.).solveFree(rhs), std::invalid_argument);
    rhs(1, 1) = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS((void)grid.solveFree(rhs), std::invalid_argument);
}

TEST_CASE("stationary M7 profiles cause no drift across strip boundaries")
{
    constexpr int rows = 161, cols = 81;
    const std::vector<float> base(rows * cols);
    std::vector<float> m7(rows * cols * 89);
    for (int i = 0; i < rows * cols; ++i)
        m7[i * 89 + 44] = 1;
    CHECK(fitAnchorPhase(rows, cols, m7, base) == base);
}

TEST_CASE("a synthetic sheet jump is reduced on a rectangular chart without moving guides")
{
    constexpr int rows = 81, cols = 161;
    const auto m7 = wide_test::layers(rows, cols);
    std::vector<float> base(rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double t = std::sin(std::numbers::pi * r / 80) * std::sin(std::numbers::pi * c / 80);
            if (r % 80 || c % 80)
                base[r * cols + c] = static_cast<float>(wide_test::depth(r, c) + 12 * t * t);
        }
    }
    const auto original = base;
    const auto z = fitAnchorPhase(rows, cols, m7, base);
    REQUIRE(z.size() == base.size());
    CHECK(base == original);
    double before = 0, after = 0;
    for (int i = 0; i < rows * cols; ++i) {
        const int r = i / cols, c = i % cols;
        REQUIRE(std::abs(z[i]) <= 42);
        if (r % 80 == 0 && c % 80 == 0)
            CHECK(z[i] == 0.f);
        before += std::abs(base[i] - wide_test::depth(r, c));
        after += std::abs(z[i] - wide_test::depth(r, c));
    }
    CHECK(after < before);
    // Python smooth_anchor.fit on this exact float fixture, evaluated in
    // both cells, at the competing ridge and close to a shared guide.
    CHECK(std::abs(z[40 * cols + 40] - 16.475483f) < 2e-5f);
    CHECK(std::abs(z[40 * cols + 120] - 8.652139f) < 2e-5f);
    CHECK(std::abs(z[49 * cols + 123] - 7.4140744f) < 2e-5f);
    CHECK(std::abs(z[79 * cols + 80] - .2250294f) < 2e-5f);
}

TEST_CASE("anchor correction refuses invalid profiles, dimensions, and unpinned depths")
{
    constexpr int n = 81;
    std::vector<float> scores(n * n * 89), base(n * n);
    const auto fit = [&] { return fitAnchorPhase(n, n, scores, base); };
    CHECK_THROWS_AS(fit(), std::invalid_argument);
    scores[44] = 1;
    CHECK_THROWS_AS((void)fitAnchorPhase(82, n, scores, base), std::invalid_argument);
    for (float v : {-1.f, 1.001f, std::numeric_limits<float>::quiet_NaN()}) {
        scores[1] = v;
        CHECK_THROWS_AS(fit(), std::invalid_argument);
    }
    scores[1] = 0;
    base.back() = 1.e-7f;
    CHECK_THROWS_AS(fit(), std::invalid_argument);
    base.back() = 0;
    for (float v : {-42.003f, 42.01f, std::numeric_limits<float>::infinity()}) {
        base[1] = v;
        CHECK_THROWS_AS(fit(), std::invalid_argument);
    }
    base[1] = 42.002f;
    const auto rounded = fit();
    base[1] = 42.f;
    CHECK(fit() == rounded);
    base.pop_back();
    CHECK_THROWS_AS(fit(), std::invalid_argument);
    scores.pop_back();
    CHECK_THROWS_AS(fit(), std::invalid_argument);
}
}  // namespace
