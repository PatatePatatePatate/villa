#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerDepths.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using vc::snap::applyDepthClicks;
using vc::snap::DepthClick;

constexpr int n = 81;
constexpr std::array corners{0, n - 1, (n - 1) * n, n * n - 1};
constexpr std::array<DepthClick, 5> clicks{{
    {16, 18, 4.75}, {24, 51, -0.5}, {38, 36, 6.25}, {53, 63, -3.25}, {64, 17, 1}
}};

std::vector<float> baseline()
{
    std::vector<float> values(n * n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            values[r * n + c] = ((r * 7 + c * 11) % 23 - 11) / 8.f;
    for (int i : corners) values[i] = 0;
    return values;
}

TEST_CASE("no clicks or zero residual preserves even signed zero")
{
    auto input = baseline();
    input[1000] = -0.f;
    input[36 * n + 52] = 0.75f;
    const auto empty = applyDepthClicks(input, {});
    const std::array same{DepthClick{36, 52, 0.75}};
    const auto unchanged = applyDepthClicks(input, same);
    REQUIRE(empty.size() == input.size());
    CHECK(std::memcmp(input.data(), empty.data(), input.size() * sizeof(float)) == 0);
    REQUIRE(unchanged.size() == input.size());
    CHECK(std::memcmp(input.data(), unchanged.data(), input.size() * sizeof(float)) == 0);
}

TEST_CASE("one through five absolute depths match a separate corner-conditioned solve")
{
    const auto input = baseline();
    // NumPy Schur complement on the four corner observations, before
    // interpolation of each increasing set of interior observations.
    const std::array expected{0.39933577, -0.096031584, 4.9797287, 5.0857177, 5.069375};
    for (std::size_t k = 1; k <= clicks.size(); ++k) {
        const auto active = std::span(clicks).first(k);
        const auto out = applyDepthClicks(input, active);
        REQUIRE(out.size() == n * n);
        for (int i : corners) CHECK(out[i] == 0);
        for (const auto& p : active) CHECK(out[p.row * n + p.col] == p.depth);
        CHECK(std::abs(out[39 * n + 32] - expected[k - 1]) < 1e-6);
    }
    const auto out = applyDepthClicks(input, clicks);
    CHECK(std::abs(out[5] - 0.3138815) < 1e-6);
    CHECK(std::abs(out[17 * n + 21] - 4.266417) < 1e-6);
    CHECK(std::abs(out[72 * n + 79] - 0.06826364) < 1e-6);
    CHECK(std::abs(out[80 * n + 17] + 0.0351227) < 1e-6);
    CHECK(input == baseline());
}

TEST_CASE("all 120 permutations have identical bits at every vertex")
{
    const auto input = baseline();
    const auto expected = applyDepthClicks(input, clicks);
    auto order = clicks;
    int count = 0;
    do {
        const auto result = applyDepthClicks(input, order);
        REQUIRE(result.size() == expected.size());
        CHECK(std::memcmp(expected.data(), result.data(), expected.size() * sizeof(float)) == 0);
        ++count;
    } while (std::next_permutation(order.begin(), order.end(), [](auto a, auto b) { return a.row < b.row; }));
    CHECK(count == 120);
}

TEST_CASE("valid endpoints, adjacent clicks and previously unchanged pins remain exact")
{
    const std::vector<float> flat(n * n);
    for (double depth : {-42., 42.}) {
        const auto result = applyDepthClicks(flat, std::array{DepthClick{40, 40, depth}});
        CHECK(result[40 * n + 40] == depth);
        for (float v : result) REQUIRE(std::abs(v) <= 42);
    }
    const std::array adjacent{DepthClick{16, 64, 0}, DepthClick{16, 63, 0.25}};
    const auto paired = applyDepthClicks(flat, adjacent);
    CHECK(paired[16 * n + 63] == 0.25);
    CHECK(paired[16 * n + 64] == 0);
}

TEST_CASE("validate all original depths even without clicks")
{
    auto input = baseline();
    CHECK_THROWS_AS((void)applyDepthClicks(std::span(input).subspan(1), {}), std::invalid_argument);
    input.push_back(0);
    CHECK_THROWS_AS((void)applyDepthClicks(input, {}), std::invalid_argument);
    input.pop_back();
    for (int i : corners) {
        input[i] = .25f;
        CHECK_THROWS_AS((void)applyDepthClicks(input, {}), std::invalid_argument);
        input[i] = 0;
    }
    for (float value : {42.1f, -43.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        input[99] = value;
        CHECK_THROWS_AS((void)applyDepthClicks(input, {}), std::invalid_argument);
    }
}

TEST_CASE("reject invalid, repeated and excessive clicks")
{
    const auto input = baseline();
    for (int bad : {-1, 15, 65, std::numeric_limits<int>::max()}) {
        CHECK_THROWS_AS((void)applyDepthClicks(input, std::array{DepthClick{bad, 40, 0}}), std::invalid_argument);
        CHECK_THROWS_AS((void)applyDepthClicks(input, std::array{DepthClick{40, bad, 0}}), std::invalid_argument);
    }
    for (double bad : {-42.25, 42.25, 0.125, std::nextafter(0.25, 1.0),
                       std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        CHECK_THROWS_AS((void)applyDepthClicks(input, std::array{DepthClick{40, 40, bad}}), std::invalid_argument);
    auto duplicate = clicks;
    duplicate[4] = clicks[0];
    CHECK_THROWS_AS((void)applyDepthClicks(input, duplicate), std::invalid_argument);
    duplicate[4].depth = -4;
    CHECK_THROWS_AS((void)applyDepthClicks(input, duplicate), std::invalid_argument);
    std::vector<DepthClick> six(clicks.begin(), clicks.end());
    six.push_back({40, 40, 0});
    CHECK_THROWS_AS((void)applyDepthClicks(input, six), std::invalid_argument);
}

TEST_CASE("reject ill-conditioned layouts and off-pin excursions without clipping")
{
    std::vector<float> flat(n * n);
    std::array<DepthClick, 5> line{};
    for (int i = 0; i < 5; ++i) line[i] = {40, i + 30, 0};
    CHECK_THROWS_AS((void)applyDepthClicks(flat, line), std::invalid_argument);
    for (float edge : {-42.f, 42.f}) {
        flat[40 * n + 41] = edge;
        const std::array pin{DepthClick{40, 40, std::copysign(1., edge)}};
        CHECK_THROWS_AS((void)applyDepthClicks(flat, pin), std::invalid_argument);
        CHECK(flat[40 * n + 41] == edge);
    }
}
} // namespace
