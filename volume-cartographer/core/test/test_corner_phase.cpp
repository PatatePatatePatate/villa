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

} // namespace
