#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "CornerPhase.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace {

using vc::snap::fitCornerPhase;

// Non-square grid with one curved ridge between two weaker competitors.
constexpr int rows = 23;
constexpr int cols = 34;
constexpr int depth = 89;

std::vector<float> ridgeProfiles()
{
    std::vector<float> profiles(rows * cols * depth);
    auto bell = [](double z) { return std::exp(-0.5 * z * z); };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double h = 6 * std::sin(std::numbers::pi * r / (rows - 1))
                               * std::sin(std::numbers::pi * c / (cols - 1));
            for (int d = 0; d < depth; ++d) {
                const double z = d - 44 - h;
                const double score = bell(z / 2.5) + 0.6 * bell((z - 14) / 3) + 0.35 * bell((z + 17) / 2.4);
                profiles[(r * cols + c) * depth + d] = static_cast<float>(std::min(score, 1.));
            }
        }
    }
    return profiles;
}

TEST_CASE("corner phase follows a curved sheet and fixes only the four ordered corners")
{
    auto input = ridgeProfiles();
    const auto h = fitCornerPhase(rows, cols, input);
    REQUIRE(h.size() == rows * cols);
    CHECK(h == fitCornerPhase(rows, cols, input));
    CHECK(h[0] == 0.f);
    CHECK(h[cols - 1] == 0.f);
    CHECK(h[(rows - 1) * cols] == 0.f);
    CHECK(h.back() == 0.f);
    CHECK(std::all_of(h.begin(), h.end(), [](float v) { return std::abs(v) <= 42.f; }));

    // Independent Python reference, including a non-corner boundary vertex.
    CHECK(std::abs(h[11 * cols + 17] - 5.5955524f) < 0.001f);
    CHECK(std::abs(h[4 * cols + 6] - 1.6319792f) < 0.001f);
    CHECK(std::abs(h[9] - 0.5912489f) < 0.001f);
    for (int p = 0; p < rows * cols; ++p)
        std::reverse(input.begin() + p * depth, input.begin() + (p + 1) * depth);
    const auto reversed = fitCornerPhase(rows, cols, input);
    float worst = 0;
    for (std::size_t p = 0; p < h.size(); ++p)
        worst = std::max(worst, std::abs(h[p] + reversed[p]));
    CHECK(worst < 0.001f);
}

TEST_CASE("corner phase rejects invalid dimensions, constant fields and invalid scores")
{
    using std::invalid_argument;
    auto input = ridgeProfiles();
    for (auto [r, c] : {std::pair{20, cols}, {rows, 20}, {182, cols}, {rows, 182}}) {
        auto wrongShape = input;
        wrongShape.resize(r * c * depth);
        CHECK_THROWS_AS((void)fitCornerPhase(r, c, wrongShape), invalid_argument);
    }
    CHECK_THROWS_AS((void)fitCornerPhase(std::numeric_limits<int>::max(), cols, input), invalid_argument);
    CHECK_THROWS_AS((void)fitCornerPhase(rows, cols, std::span(input).subspan(1)), invalid_argument);
    for (float v : {-0.001f, 1.001f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        input.back() = v;
        CHECK_THROWS_AS((void)fitCornerPhase(rows, cols, input), invalid_argument);
    }
    for (float v : {0.f, 0.5f, 1.f}) {
        std::fill(input.begin(), input.end(), v);
        CHECK_THROWS_AS((void)fitCornerPhase(rows, cols, input), invalid_argument);
    }
}

TEST_CASE("corner phase accepts the supported limits and preserves a centered plane")
{
    std::vector<float> profiles(21 * 181 * depth);
    for (int p = 0; p < 21 * 181; ++p) profiles[p * depth + 44] = 1.f;
    const auto plane = fitCornerPhase(21, 181, profiles);
    REQUIRE(plane.size() == 21 * 181);
    CHECK(std::all_of(plane.begin(), plane.end(), [](float v) { return std::abs(v) < 0.00001f; }));
}

TEST_CASE("guide phase fixes nine samples and leaves the internal row and column free between them")
{
    constexpr int side = 161;
    std::vector<float> profiles(side * side * depth);
    const auto bell = [](double z) { return std::exp(-0.5 * z * z); };
    for (int r = 0; r < side; ++r) {
        const double y = std::numbers::pi * r / (side - 1);
        for (int c = 0; c < side; ++c) {
            const double x = std::numbers::pi * c / (side - 1);
            // The strongest ridge deliberately misses some of the guides.
            const double h = 7.5 * std::sin(2 * x) * std::cos(y)
                - 3.4 * std::sin(2 * y) * (0.5 + x / std::numbers::pi)
                + 2.5 * std::sin(x) * std::sin(y) + 1.2 * std::sin(y);
            for (int d = 0; d < depth; ++d) {
                const double z = d - 44 - h;
                const double score = 0.82 * bell(z / 2.5) + 0.4 * bell((z - 13) / 2.8) + 0.32 * bell((z + 17) / 2.4);
                profiles[(r * side + c) * depth + d] = static_cast<float>(score);
            }
        }
    }

    const auto h = vc::snap::fitGuidePhase(side, side, profiles);
    REQUIRE(h.size() == side * side);
    for (int r : {0, 80, 160})
        for (int c : {0, 80, 160})
            CHECK(h[r * side + c] == 0.f);
    CHECK(std::all_of(h.begin(), h.end(), [](float v) { return std::abs(v) <= 42.f; }));

    // Independent Python joint fit, bend 4.5 and late ridge weight 0.0005.
    CHECK(std::abs(h[80 * side + 40] - 1.9660765f) < 0.001f);
    CHECK(std::abs(h[40 * side + 80] + 1.5595177f) < 0.001f);
    CHECK(std::abs(h[30 * side + 46] - 4.6911149f) < 0.001f);
    CHECK(std::abs(h[118 * side + 124] - 10.5177383f) < 0.001f);
    CHECK(std::abs(h[40] - 6.8867884f) < 0.001f);
}

TEST_CASE("guide phase requires a varying 161 by 161 grid of finite scores")
{
    using std::invalid_argument;
    using vc::snap::fitGuidePhase;
    std::vector<float> profiles(161 * 161 * depth, 0.5f);
    CHECK_THROWS_AS((void)fitGuidePhase(161, 161, profiles), invalid_argument);
    profiles.front() = 0.f;
    const auto shortGrid = std::span(profiles).first(160 * 161 * depth);
    CHECK_THROWS_AS((void)fitGuidePhase(160, 161, shortGrid), invalid_argument);
    CHECK_THROWS_AS((void)fitGuidePhase(161, 160, shortGrid), invalid_argument);
    CHECK_THROWS_AS((void)fitGuidePhase(161, 161, std::span(profiles).subspan(1)), invalid_argument);
    for (float v : {-0.001f, 1.001f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        profiles.back() = v;
        CHECK_THROWS_AS((void)fitGuidePhase(161, 161, profiles), invalid_argument);
    }
}

TEST_CASE("path phase follows a partially visible sheet across an entire regular lattice")
{
    for (int n : {81, 161}) {
        std::vector<float> profiles(n * n * depth);
        auto bell = [](double z) { return std::exp(-0.5 * z * z); };
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                const double h = 9 * std::sin(std::numbers::pi * c / 80) + 5 * std::sin(std::numbers::pi * r / 80);
                const double a = std::sin(c / 17.);
                for (int d = 0; d < depth; ++d) {
                    const double z = d - 44 - h;
                    const double score = (0.1 + 0.9 * a * a) * bell(z / 1.7)
                                       + bell((z - 14) / 1.7) + bell((z + 14) / 1.7);
                    profiles[(r * n + c) * depth + d] = static_cast<float>(std::min(score, 1.));
                }
            }
        }

        const auto h = vc::snap::fitPathPhase(n, n, profiles);
        REQUIRE(h.size() == static_cast<std::size_t>(n * n));
        CHECK(std::all_of(h.begin(), h.end(), [](float v) { return std::abs(v) <= 42.f; }));
        for (int r = 0; r < n; r += 80)
            for (int c = 0; c < n; c += 80)
                CHECK(h[r * n + c] == 0.f);

        // Independent Python path predictions, including an unlocked boundary
        // and a vertex on the far side of the middle guides in the larger grid.
        CHECK(std::abs(h[40] - (n == 81 ? 8.086836f : 8.122734f)) < 0.001f);
        CHECK(std::abs(h[20 * n + 63] - (n == 81 ? 9.140984f : 9.200534f)) < 0.001f);
        CHECK(std::abs(h[(n - 4) * n + n - 9] - (n == 81 ? 3.174928f : -2.205019f)) < 0.001f);
    }
}

TEST_CASE("path phase requires four or nine regular guides and valid prediction scores")
{
    using std::invalid_argument;
    using vc::snap::fitPathPhase;
    std::vector<float> input(81 * 81 * depth, 0.5f);
    CHECK_THROWS_AS((void)fitPathPhase(81, 81, input), invalid_argument);
    input.front() = 0.f;
    CHECK_THROWS_AS((void)fitPathPhase(81, 81, std::span(input).subspan(1)), invalid_argument);
    CHECK_THROWS_AS((void)fitPathPhase(161, 161, input), invalid_argument);
    CHECK_THROWS_AS((void)fitPathPhase(rows, cols, ridgeProfiles()), invalid_argument);
    for (float v : {-0.001f, 1.001f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        input.back() = v;
        CHECK_THROWS_AS((void)fitPathPhase(81, 81, input), invalid_argument);
    }
    input.back() = 0.f;
    input.resize(81 * 161 * depth, 0.f);
    CHECK_THROWS_AS((void)fitPathPhase(81, 161, input), invalid_argument);
    CHECK_THROWS_AS((void)fitPathPhase(161, 81, input), invalid_argument);
}

} // namespace
