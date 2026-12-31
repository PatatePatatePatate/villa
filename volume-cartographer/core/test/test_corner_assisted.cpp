#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerAssisted.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using vc::snap::DepthClick;
using vc::snap::estimateDepthClicks;
constexpr int count = 81 * 81;
constexpr std::array corners{0, 80, 6480, 6560};
constexpr std::array<DepthClick, 5> clicks{{
    {16, 21, 2.25}, {64, 64, 15.25}, {40, 41, -0.5}, {40, 40, 1.25}, {40, 42, -25.5}
}};

struct Chart {
    std::vector<float> z;
    std::vector<std::uint8_t> bytes;

    Chart() : z(count), bytes(count * 89)
    {
        for (int i = 0; i < count; ++i) {
            const int r = i / 81, c = i % 81;
            z[i] = ((7 * r + 11 * c) % 23 - 11) / 8.f;
            for (int d = 0; d < 89; ++d)
                bytes[89 * i + d] = (13*r + 17*c + 5*d + 19*(r < c) + 71*(r < 10)) % 256;
        }
        for (int i : corners) z[i] = 0;
    }
};

TEST_CASE("assisted depth matches the reference mixture and preserves only corner pins")
{
    const Chart chart;
    const auto single = estimateDepthClicks(chart.z, chart.bytes, std::span(clicks).first(1));
    REQUIRE(single.suspicious.size() == 1);
    CHECK(std::abs(single.suspicious[0] - .01685235908770306) < 1e-10);
    CHECK(std::abs(single.offsets[16 * 81 + 21] - 1.99429061) < 1e-6);
    const auto full = estimateDepthClicks(chart.z, chart.bytes, clicks);
    REQUIRE(full.offsets.size() == count);
    REQUIRE(full.suspicious.size() == clicks.size());
    CHECK(full.clipped == 0);
    for (int i : corners) CHECK(full.offsets[i] == 0);
    // Independent float64 calculation using reflected convolution and
    // explicit matrix inverses, with all 96 scale/noise combinations.
    const std::array weights{.017365592945457826, .902047518015903, .021566748336653823,
                             .03349465352306059, .9999803219314084};
    const std::array probes{1, 12 * 81 + 72, 16 * 81 + 21, 40 * 81 + 40, 64 * 81 + 64};
    const std::array values{.0192266730, -1.3091079793, 1.9770243275, -.4777892561, 1.1098007618};
    for (std::size_t j = 0; j < weights.size(); ++j) {
        CHECK(std::abs(full.suspicious[j] - weights[j]) < 1e-10);
        CHECK(std::abs(full.offsets[probes[j]] - values[j]) < 1e-6);
    }
}

TEST_CASE("all assisted click orders preserve geometry and return weights in caller order")
{
    const Chart chart;
    const auto expected = estimateDepthClicks(chart.z, chart.bytes, clicks);
    std::array order{0, 1, 2, 3, 4};
    int tested = 0;
    do {
        auto shuffled = clicks;
        for (int i : order) shuffled[i] = clicks[order[i]];
        const auto result = estimateDepthClicks(chart.z, chart.bytes, shuffled);
        REQUIRE(result.offsets.size() == count);
        REQUIRE(result.suspicious.size() == clicks.size());
        CHECK(std::memcmp(expected.offsets.data(), result.offsets.data(), count * sizeof(float)) == 0);
        CHECK(result.clipped == expected.clipped);
        for (int i : order) CHECK(result.suspicious[i] == expected.suspicious[order[i]]);
        ++tested;
    } while (std::next_permutation(order.begin(), order.end()));
    CHECK(tested == 120);
}

TEST_CASE("assisted clipping counts only strict excursions and leaves original offsets intact")
{
    Chart chart;
    for (int sign : {-1, 1}) {
        for (float& v : chart.z) v = sign * 41.75f;
        for (int i : corners) chart.z[i] = 0;
        chart.z[40 * 81 + 40] = 0;
        const auto input = chart.z;
        const auto result = estimateDepthClicks(chart.z, chart.bytes, std::array{DepthClick{40, 40, sign * 35.25}});
        CHECK(result.clipped == 6536);
        for (float v : result.offsets) REQUIRE(std::abs(v) <= 42);
        CHECK(result.offsets[16 * 81 + 21] == sign * 42);
        CHECK(chart.z == input);
        chart.z[40 * 81 + 40] = sign * 42.f;
        const auto same = estimateDepthClicks(chart.z, chart.bytes, std::array{DepthClick{40, 40, sign * 42.}});
        CHECK(same.offsets == chart.z);
        CHECK(same.clipped == 0);
    }
}

TEST_CASE("observation noise regularizes adjacent clicks without relaxing hard constraints")
{
    std::vector<float> z(count);
    std::vector<std::uint8_t> m7(count * 89, 255);
    std::array<DepthClick, 5> line{};
    for (int j = 0; j < 5; ++j) line[j] = {40, 30 + j, j % 2 ? -42. : 42.};
    CHECK_THROWS_AS((void)vc::snap::applyDepthClicks(z, line), std::invalid_argument);
    const auto result = estimateDepthClicks(z, m7, line);
    CHECK(result.clipped == 0);
    CHECK(std::abs(result.offsets[40 * 81 + 40] - .4397589771) < 1e-6);
    for (double p : result.suspicious) CHECK((p > .99999 && p <= 1));
}

TEST_CASE("assisted reset validates both inputs before returning an exact copy")
{
    Chart chart;
    chart.z[44] = -0.f;
    const auto empty = estimateDepthClicks(chart.z, chart.bytes, {});
    REQUIRE(empty.offsets.size() == count);
    CHECK(std::memcmp(empty.offsets.data(), chart.z.data(), count * sizeof(float)) == 0);
    CHECK(empty.suspicious.empty());
    CHECK(empty.clipped == 0);
    CHECK_THROWS_AS((void)estimateDepthClicks(chart.z, std::span(chart.bytes).subspan(1), {}), std::invalid_argument);
    CHECK_THROWS_AS((void)estimateDepthClicks(std::span(chart.z).subspan(1), chart.bytes, {}), std::invalid_argument);
    const auto invalid = [&](DepthClick p) {
        const std::array pair{clicks[0], p};
        CHECK_THROWS_AS((void)estimateDepthClicks(chart.z, chart.bytes, pair), std::invalid_argument);
    };
    invalid({16, 21, 0});
    invalid({15, 20, 0});
    invalid({17, 65, 0});
    invalid({17, 20, .125});
    invalid({17, 20, 42.25});
    invalid({17, 20, std::numeric_limits<double>::quiet_NaN()});
    std::vector<DepthClick> six(clicks.begin(), clicks.end());
    six.push_back({24, 25, 0});
    CHECK_THROWS_AS((void)estimateDepthClicks(chart.z, chart.bytes, six), std::invalid_argument);
    for (float value : {42.25f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        chart.z[44] = value;
        CHECK_THROWS_AS((void)estimateDepthClicks(chart.z, chart.bytes, {}), std::invalid_argument);
    }
    chart.z[44] = 0;
    chart.z.back() = 0.25f;
    CHECK_THROWS_AS((void)estimateDepthClicks(chart.z, chart.bytes, {}), std::invalid_argument);
}
} // namespace
