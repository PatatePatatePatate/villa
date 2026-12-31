#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "PinnedGrid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using vc::snap::PinnedGrid;

struct Shape {
    int rows, cols, a, b;
    bool fixed(int i, int j) const
    {
        return i % ((rows - 1) / (a - 1)) == 0 && j % ((cols - 1) / (b - 1)) == 0;
    }
};

// Directly construct the graph Laplacian. Eliminate fixed degrees of freedom
// AFTER squaring the full operator. This oracle uses no cosine transforms.
std::vector<float> dense(Shape shape, double bend, double screen, const cv::Mat1d& rhs)
{
    const int n = shape.rows * shape.cols;
    cv::Mat1d l(n, n, 0.), values(n, 1);
    const auto edge = [&](int a, int b) {
        ++l(a,a); ++l(b,b); --l(a,b); --l(b,a);
    };
    for (int i = 0; i < shape.rows; ++i)
        for (int j = 0; j < shape.cols; ++j) {
            const int k = i * shape.cols + j;
            values(k) = rhs(i,j);
            if (i) edge(k, k - shape.cols);
            if (j) edge(k, k - 1);
        }
    cv::Mat1d op = l + bend * (l * l) + screen * cv::Mat1d::eye(n, n);
    for (int k = 0; k < n; ++k)
        if (shape.fixed(k / shape.cols, k % shape.cols)) {
            op.row(k).setTo(0);
            op.col(k).setTo(0);
            op(k,k) = 1;
            values(k) = 0;
        }
    cv::Mat1d solution;
    if (!cv::solve(op, values, solution, cv::DECOMP_CHOLESKY)) throw std::runtime_error("dense oracle failed");
    return std::vector<float>(solution.begin(), solution.end());
}

TEST_CASE("pinned transforms agree with dense equations on odd, even and strided rectangles")
{
    cv::setNumThreads(1);
    for (const auto& s : {Shape{2,2,2,2}, Shape{7,9,3,3}, Shape{8,10,2,4},
                          Shape{6,9,2,5}, Shape{9,6,5,2}, Shape{5,7,5,7}}) {
        cv::Mat1d storage(s.rows, s.cols + 3);
        cv::Mat1d rhs = storage.colRange(1, s.cols + 1);
        for (int i = 0; i < s.rows; ++i)
            for (int j = 0; j < s.cols; ++j)
                rhs(i,j) = ((17 * i + 13 * j + 23 * i * j) % 31 - 12) / 8.;
        const cv::Mat1d original = rhs.clone();
        for (double bend : {0., 1.5})
            for (double screen : {0., 1.e-14, .002, 1.3}) {
                const PinnedGrid grid(s.rows, s.cols, s.a, s.b, bend, screen);
                const auto expected = dense(s, bend, screen, rhs);
                const auto got = grid.solve(rhs);
                REQUIRE(got.size() == rhs.total());
                for (std::size_t k = 0; k < got.size(); ++k) {
                    REQUIRE(std::abs(got[k] - expected[k]) <= 1e-6);
                    if (s.fixed(int(k) / s.cols, int(k) % s.cols)) REQUIRE(got[k] == 0.f);
                }
                CHECK(grid.solve(rhs) == got);
                CHECK(cv::norm(rhs, original, cv::NORM_INF) == 0.);
            }
    }
}

cv::Mat1d laplacian(const cv::Mat1d& x)
{
    cv::Mat1d y(x.size(), 0.);
    for (int i = 0; i < x.rows; ++i)
        for (int j = 0; j < x.cols; ++j) {
            if (i) y(i,j) += x(i,j) - x(i-1,j);
            if (j) y(i,j) += x(i,j) - x(i,j-1);
            if (i+1 < x.rows) y(i,j) += x(i,j) - x(i+1,j);
            if (j+1 < x.cols) y(i,j) += x(i,j) - x(i,j+1);
        }
    return y;
}

TEST_CASE("recover a prescribed wide field despite additional forces at the guides")
{
    cv::setNumThreads(1);
    for (const auto& s : {Shape{81,81,2,2}, Shape{161,161,3,3}, Shape{641,321,9,5},
                          Shape{641,641,9,9}, Shape{79,8,40,2}}) {
        cv::Mat1d x(s.rows, s.cols);
        for (int i = 0; i < s.rows; ++i)
            for (int j = 0; j < s.cols; ++j)
                x(i,j) = s.fixed(i,j) ? 0 : ((17*i + 13*j + 19*i*j) % 127 - 60) / 16.;
        const auto l = laplacian(x);
        for (double screen : {0., .002}) {
            cv::Mat1d rhs = l + 1.5 * laplacian(l) + screen * x;
            for (int i = 0; i < s.rows; ++i)
                for (int j = 0; j < s.cols; ++j)
                    if (s.fixed(i,j)) rhs(i,j) += .125;
            const PinnedGrid grid(s.rows, s.cols, s.a, s.b, 1.5, screen);
            const auto got = grid.solve(rhs);
            REQUIRE(got.size() == x.total());
            double worst = 0;
            for (int i = 0; i < s.rows; ++i)
                for (int j = 0; j < s.cols; ++j) {
                    const float z = got[i * s.cols + j];
                    if (s.fixed(i,j)) REQUIRE(z == 0);
                    worst = std::max(worst, std::abs(z - x(i,j)));
                }
            CHECK(worst <= 1e-6);
        }
    }
}

TEST_CASE("reject invalid shapes, penalties and nonfinite or malformed right sides")
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (auto s : {Shape{1, 81, 2, 2}, Shape{641, 642, 9, 2}, Shape{81, 81, 1, 2},
                   Shape{81, 81, 2, 4}, Shape{10, 10, 10, 10}, Shape{81, 81, 1000000, 3}})
        CHECK_THROWS_AS(PinnedGrid(s.rows, s.cols, s.a, s.b, 0., 0.), std::invalid_argument);
    for (double bad : {-1., inf, nan}) {
        CHECK_THROWS_AS(PinnedGrid(4, 5, 2, 2, bad, 0.), std::invalid_argument);
        CHECK_THROWS_AS(PinnedGrid(4, 5, 2, 2, 0., bad), std::invalid_argument);
    }
    const PinnedGrid grid(4, 5, 2, 2, 1.5, 0.);
    CHECK_THROWS_AS((void)grid.solve(cv::Mat1d()), std::invalid_argument);
    CHECK_THROWS_AS((void)grid.solve(cv::Mat1d(5, 4, 0.)), std::invalid_argument);
    cv::Mat1d rhs(4, 5, 0.);
    for (double bad : {inf, nan}) {
        rhs(2, 3) = bad;
        CHECK_THROWS_AS((void)grid.solve(rhs), std::invalid_argument);
    }
}
} // namespace
