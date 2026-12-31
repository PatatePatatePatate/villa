#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerPhase.hpp"
#include "wide_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using vc::snap::fitWidePhase;

TEST_CASE("wide phase keeps all guide offsets at zero across strips and rectangular grids")
{
    // Independent joint_phase.predict reference means for this fixture.
    // The four-guide case uses the wide regularization too.
    struct Example { int rows, cols; double mean; };
    for (const auto& [rows, cols, mean] : {Example{81,81,.476927}, Example{161,241,.174628},
                                         Example{241,81,.270394}}) {
        const auto input = wide_test::layers(rows, cols);
        const auto z = fitWidePhase(rows, cols, input);
        REQUIRE(int(z.size()) == rows * cols);
        double total = 0, worst = 0;
        for (int i = 0; i < rows * cols; ++i) {
            const int r = i / cols, c = i % cols;
            if (r % 80 == 0 && c % 80 == 0) CHECK(z[i] == 0.f);
            REQUIRE(std::abs(z[i]) <= 42.f);
            const double error = std::abs(z[i] - wide_test::depth(r, c));
            total += error;
            worst = std::max(worst, error);
        }
        // A second ridge twelve voxels away competes in a weak region.
        CHECK(std::abs(total / z.size() - mean) < 1e-4);
        CHECK(worst < .8);
    }
}

TEST_CASE("wide phase uses the nine-guide objective on the original 161 grid")
{
    const auto input = wide_test::layers(161, 161);
    const auto old = vc::snap::fitGuidePhase(161, 161, input);
    const auto z = fitWidePhase(161, 161, input);
    REQUIRE(z.size() == old.size());
    for (std::size_t i = 0; i < z.size(); ++i)
        REQUIRE(std::abs(old[i] - z[i]) < 2e-5f);
}

TEST_CASE("wide phase requires complete finite normalized profiles on the exact guide lattice")
{
    std::vector<float> x(81 * 81 * 89);
    CHECK_THROWS_AS((void)fitWidePhase(81, 81, x), std::invalid_argument);
    x.back() = 1.f;
    for (int n : {-1, 0, 1, 80, 82, 160, 642, 721, std::numeric_limits<int>::max()}) {
        CHECK_THROWS_AS((void)fitWidePhase(n, 81, x), std::invalid_argument);
        CHECK_THROWS_AS((void)fitWidePhase(81, n, x), std::invalid_argument);
    }
    CHECK_THROWS_AS((void)fitWidePhase(641, 641, x), std::invalid_argument);
    for (float v : {-1.f, 1.01f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        x[100] = v;
        CHECK_THROWS_AS((void)fitWidePhase(81, 81, x), std::invalid_argument);
    }
    x[100] = 0.f;
    x.pop_back();
    CHECK_THROWS_AS((void)fitWidePhase(81, 81, x), std::invalid_argument);
}

TEST_CASE("wide path phase matches the guide trajectory reference on square and rectangular grids")
{
    // Independent guide_path.fit means on wide_test::layers.
    struct Example { int rows, cols; double mean; };
    for (const auto& [rows, cols, mean] : {Example{81,81,.22218194}, Example{161,241,.09952288},
                                         Example{241,81,.13304781}}) {
        const auto x = wide_test::layers(rows, cols);
        const auto z = vc::snap::fitWidePathPhase(rows, cols, x);
        REQUIRE(int(z.size()) == rows * cols);
        double total = 0;
        for (int i = 0; i < rows * cols; ++i) {
            const int r = i / cols, c = i % cols;
            if (r % 80 == 0 && c % 80 == 0) CHECK(z[i] == 0.f);
            const double error = std::abs(z[i] - wide_test::depth(r, c));
            REQUIRE(error < .5);
            total += error;
        }
        CHECK(std::abs(total / z.size() - mean) < 1e-4);
    }
}

TEST_CASE("wide path phase rejects incomplete guides and invalid or constant profiles")
{
    using vc::snap::fitWidePathPhase;
    std::vector<float> x(81 * 81 * 89);
    CHECK_THROWS_AS((void)fitWidePathPhase(81, 81, x), std::invalid_argument);
    x.back() = 1.f;
    for (int n : {-1, 0, 80, 82, 160, 642, 721, std::numeric_limits<int>::max()}) {
        CHECK_THROWS_AS((void)fitWidePathPhase(n, 81, x), std::invalid_argument);
        CHECK_THROWS_AS((void)fitWidePathPhase(81, n, x), std::invalid_argument);
    }
    for (float v : {-1.f, 1.01f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        x[100] = v;
        CHECK_THROWS_AS((void)fitWidePathPhase(81, 81, x), std::invalid_argument);
    }
    x[100] = 0.f;
    x.pop_back();
    CHECK_THROWS_AS((void)fitWidePathPhase(81, 81, x), std::invalid_argument);
}
} // namespace
