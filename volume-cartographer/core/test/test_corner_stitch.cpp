#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerStitch.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using vc::snap::joinGuideCells;

int indexOf(int tile, int row, int col, int axis = 2)
{
    return 3 * ((tile * 81 + row) * 81 + col) + axis;
}

std::vector<float> plane(int nr, int nc)
{
    std::vector<float> data(nr * nc * 81 * 81 * 3);
    for (int tile = 0; tile < nr * nc; ++tile) {
        for (int r = 0; r <= 80; ++r) {
            for (int c = 0; c <= 80; ++c) {
                data[indexOf(tile, r, c, 0)] = 2 * (80 * (tile % nc) + c);
                data[indexOf(tile, r, c, 1)] = 2 * (80 * (tile / nc) + r);
            }
        }
    }
    return data;
}
}  // namespace

TEST_CASE("shared corners and all untouched vertices stay exact at maximum size")
{
    const auto joined = joinGuideCells(9, 9, plane(8, 8));
    REQUIRE(joined.xyz.size() == 641 * 641 * 3);
    CHECK_FALSE(joined.fallback);
    CHECK(joined.selected().flaggedPrimary == 0);
    CHECK(joined.selected().flaggedOther == 0);
    CHECK(joined.selected().bandMaximum == 0);
    int changed = 0;
    for (int i = 0; i < 641 * 641; ++i)
        if (joined.xyz[3 * i] != 2 * (i % 641) || joined.xyz[3 * i + 1] != 2 * (i / 641) || joined.xyz[3 * i + 2] != 0)
            ++changed;
    CHECK(changed == 0);
}

TEST_CASE("a rectangular join smooths a six-voxel step and leaves both far sides alone")
{
    auto data = plane(1, 2);
    for (int r = 1; r < 80; ++r) {
        const double h = std::min({1., r / 8., (80 - r) / 8.});
        for (int c = 0; c <= 80; ++c) {
            data[indexOf(0, r, c)] = static_cast<float>(h * (4 + (80 - c) / 8.));
            data[indexOf(1, r, c)] = static_cast<float>(h * (-2 + c / 16.));
        }
    }
    const auto result = joinGuideCells(2, 3, data);
    REQUIRE(result.xyz.size() == 81 * 161 * 3);
    CHECK_FALSE(result.fallback);
    CHECK(result.selected().bandP95 < result.baseline.bandP95);
    const auto z = [&](int r, int c) { return result.xyz[3 * (r * 161 + c) + 2]; };
    CHECK(z(40, 80) == 1);
    CHECK(z(40, 79) < 2);
    CHECK(z(40, 81) > 0);
    CHECK(z(40, 49) == data[indexOf(0, 40, 49)]);
    CHECK(z(40, 111) == data[indexOf(1, 40, 31)]);
    CHECK(z(0, 80) == 0);
    CHECK(z(80, 80) == 0);
}

TEST_CASE("one spike is rejected while a corrupted stripe triggers the slope cap")
{
    auto data = plane(1, 2);
    data[indexOf(0, 40, 80)] = 14;
    const auto clean = joinGuideCells(2, 3, data);
    CHECK(clean.isolatedReplacements == 1);
    CHECK(clean.selected().bandMaximum == 0);
    data[indexOf(0, 40, 80)] = 0;
    for (int r = 0; r <= 80; ++r)
        data[indexOf(0, r, 79)] = 24;
    const auto stripe = joinGuideCells(2, 3, data);
    CHECK(stripe.pitchLimits[0] == 81);
    CHECK(stripe.pitchLimits[1] == 81);
}

TEST_CASE("if duplicate traces already cancel perfectly the entire plain chart wins")
{
    auto data = plane(1, 2);
    for (int r = 20; r < 60; ++r) {
        data[indexOf(0, r, 80)] = .125f;
        data[indexOf(1, r, 0)] = -.125f;
    }
    const auto result = joinGuideCells(2, 3, data);
    REQUIRE(result.fallback);
    CHECK(result.selected().bandMaximum == 0);
    CHECK(result.candidate.bandP95 > 0);
    CHECK(result.isolatedReplacements == 0);
    const std::vector<std::string> reasons{"band_turn_deg.p95", "band_turn_deg.maximum"};
    CHECK(result.fallbackReasons == reasons);
    int changed = 0;
    for (int i = 2; i < 81 * 161 * 3; i += 3)
        if (result.xyz[i] != 0)
            ++changed;
    CHECK(changed == 0);
}

TEST_CASE("geometry checks cover both diagonals and report undefined turns")
{
    auto data = plane(1, 1);
    data[indexOf(0, 1, 1, 0)] = data[indexOf(0, 1, 1, 1)] = .5f;
    const auto folded = joinGuideCells(2, 2, data);
    CHECK(folded.xyz == data);
    CHECK(folded.selected().flaggedPrimary == 0);
    CHECK(folded.selected().flaggedOther == 1);
    CHECK_FALSE(folded.selected().bandMaximum);
    const auto flat = joinGuideCells(3, 2, std::vector<float>(2 * 81 * 81 * 3));
    CHECK(flat.selected().flaggedPrimary == 25600);
    CHECK(flat.selected().flaggedOther == 25600);
    CHECK(flat.selected().invalidSeamTurns == 81);
    CHECK(flat.selected().invalidBandTurns == 729);
    CHECK_FALSE(flat.selected().bandP95);

    // Replacing a spike on a collapsed strip can erase the sole valid turn.
    std::vector<float> spike(2 * 81 * 81 * 3);
    spike[indexOf(0, 40, 80)] = 1;
    const auto keep = joinGuideCells(2, 3, spike);
    CHECK(keep.fallback);
    CHECK(keep.selected().invalidSeamTurns == 80);
    CHECK(keep.selected().invalidBandTurns == 728);
    CHECK(keep.xyz[3 * (40 * 161 + 80) + 2] == .5f);
    CHECK(keep.isolatedReplacements == 0);
}

TEST_CASE("reject malformed inputs, disagreeing corners and unrepresentable corrections")
{
    auto data = plane(2, 2);
    CHECK_THROWS_AS((void)joinGuideCells(1, 3, data), std::invalid_argument);
    CHECK_THROWS_AS((void)joinGuideCells(3, std::numeric_limits<int>::max(), data), std::invalid_argument);
    CHECK_THROWS_AS((void)joinGuideCells(2, 3, data), std::invalid_argument);
    for (int i : {indexOf(1, 0, 0), indexOf(2, 0, 0), indexOf(3, 0, 0)}) {
        data[i] = .00001f;
        CHECK_THROWS_AS((void)joinGuideCells(3, 3, data), std::invalid_argument);
        data[i] = 0;
    }
    data[8] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS((void)joinGuideCells(3, 3, data), std::invalid_argument);
    data[8] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS((void)joinGuideCells(3, 3, data), std::invalid_argument);
    const float limit = std::numeric_limits<float>::max();
    data = plane(1, 2);
    for (int r = 39; r <= 41; ++r)
        for (int c = 79; c <= 80; ++c)
            data[indexOf(0, r, c)] = limit;
    data[indexOf(0, 40, 80)] = 0;
    CHECK_THROWS_AS((void)joinGuideCells(2, 3, data), std::invalid_argument);
    for (int i = 2; i < 2 * 81 * 81 * 3; i += 3)
        data[i] = limit;
    for (int r = 1; r < 80; ++r)
        data[indexOf(0, r, 80)] = -limit;
    CHECK_THROWS_AS((void)joinGuideCells(2, 3, data), std::invalid_argument);
}
