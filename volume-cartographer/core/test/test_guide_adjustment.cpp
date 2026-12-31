#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "GuideAdjustment.hpp"
#include "CornerProfiles.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using vc::snap::adjustGuideDepths;
using vc::snap::GuideReading;

struct Chart {
    int rows, cols;
    std::vector<float> z, m7, disagreement;

    explicit Chart(int rows = 81, int cols = 81)
        : rows(rows), cols(cols), z(rows * cols), m7(rows * cols * 89), disagreement(rows * cols) {}

    auto fit(const std::vector<GuideReading>& points) const
    {
        return adjustGuideDepths(rows, cols, z, m7, disagreement, points);
    }
};

TEST_CASE("skips preserve the baseline and constant scores are allowed only for adjustment")
{
    Chart a(81, 161);
    a.z[1] = -12.375f;
    const auto out = a.fit({});
    CHECK(out.depth == a.z);
    CHECK(out.limited.empty());
    CHECK(out.trust.empty());
    CHECK(out.clipped == 0);
    CHECK_THROWS_AS(vc::snap::profile_detail::validateWideProfiles(a.rows, a.cols, a.m7), std::invalid_argument);
    CHECK(a.fit({{40, 40, 0}}).depth == a.z);
}

TEST_CASE("the M7 limit averages nine by nine aligned rays and interpolates five depth taps")
{
    Chart a;
    // At a half-sample this one ray contributes (3 + 2)/2 out of 9.
    a.m7[(40 * 81 + 40) * 89 + 56] = 1;
    const auto local = a.fit({{40, 40, 12.5}});
    CHECK(std::abs(local.limited[0] - (6 + 10. / (81 * 9))) < 1e-12);
    for (int i = 0; i < 81 * 81; ++i)
        std::fill_n(a.m7.begin() + i * 89 + 42, 5, 1.f);
    const auto strong = a.fit({{72, 40, 42}});
    CHECK(strong.limited[0] == 2.);
    CHECK(strong.clipped == 0);
    CHECK(*std::min_element(strong.depth.begin(), strong.depth.end()) >= 0);
    CHECK(*std::max_element(strong.depth.begin(), strong.depth.end()) <= 2);
    for (auto& m : a.m7) m = 1 - m;
    const auto weak = a.fit({{40, 40, -42}});
    CHECK(weak.limited[0] == -10.);
    CHECK(*std::min_element(weak.depth.begin(), weak.depth.end()) >= -10);
    CHECK(*std::max_element(weak.depth.begin(), weak.depth.end()) <= 0);
    CHECK(a.fit({{40, 40, -.125}}).limited[0] == -.125);
}

TEST_CASE("a lone observation has the guide-conditioned variance and a soft update")
{
    Chart a;
    std::fill(a.m7.begin(), a.m7.end(), 1);
    const auto out = a.fit({{8, 8, 42}});
    // With perfect M7 support and no shape or competing signal, scale = 1.5.
    double variance = 1;
    for (int r : {0, 80}) {
        for (int c : {0, 80}) {
            const double d = std::hypot(8 - c, 8 - r) / 80;
            const double k = std::pow(std::max(0., 1 - d), 4) * (1 + 4 * d);
            variance -= k * k;
        }
    }
    variance *= 2.25;
    const double extra = std::max(0., 6 * 6 / 9. - (variance + 2.25));
    CHECK(out.limited[0] == 6);
    CHECK(std::abs(out.trust[0] - (variance + 2.25) / (variance + 2.25 + extra)) < 1e-12);
    const int index = 8 * 81 + 8;
    CHECK(std::abs(out.depth[index] - 6 * variance / (variance + 2.25 + extra)) < 1e-6);
    std::fill(a.disagreement.begin(), a.disagreement.end(), 30);
    CHECK(a.fit({{8, 8, 42}}).depth[index] > out.depth[index]);
}

TEST_CASE("opposing observations update jointly and remain independent of input order")
{
    Chart a(81, 161);
    std::fill(a.m7.begin(), a.m7.end(), 1);
    const auto x = a.fit({{40, 88, 42}, {40, 72, -42}});
    const auto y = a.fit({{40, 72, -42}, {40, 88, 42}});
    CHECK(x.depth == y.depth);
    REQUIRE(x.trust.size() == 2);
    CHECK(x.limited[0] == y.limited[1]);
    CHECK(x.limited[1] == y.limited[0]);
    CHECK(x.trust[0] == y.trust[1]);
    CHECK(x.trust[1] == y.trust[0]);
    // Regression against the three leave-one-out passes of BalancedRepair.
    CHECK(std::abs(x.trust[0] - .6330875925150934) < 1e-12);
    CHECK(std::abs(x.depth[40 * a.cols + 88] - .6892371773719788) < 1e-6);
    for (int r : {0, 80})
        for (int c : {0, 80, 160})
            CHECK(x.depth[r * a.cols + c] == 0);
}

TEST_CASE("clipped counts vertices reaching the depth bound before conversion to float")
{
    for (int sign : {-1, 1}) {
        Chart a;
        std::fill(a.z.begin(), a.z.end(), sign * 41.875f);
        std::fill(a.disagreement.begin(), a.disagreement.end(), 1.f);
        for (int r : {0, 80})
            for (int c : {0, 80})
                a.z[81 * r + c] = 0;
        for (int r = 36; r <= 44; ++r)
            std::fill_n(a.z.begin() + r * 81 + 36, 9, sign * 32.f);
        const auto x = a.fit({{40, 40, sign * 42.}});
        CHECK(x.limited[0] == sign * 38.);
        CHECK(x.clipped == 6396);
        CHECK(std::all_of(x.depth.begin(), x.depth.end(), [](float v) { return std::abs(v) <= 42; }));
        CHECK(std::abs(x.depth[40 * 81 + 40] - sign * 37.76889) < 1e-5);
    }
}

TEST_CASE("only twelve distinct interior cells can contribute")
{
    Chart a(321, 321);
    std::vector<GuideReading> points;
    for (int i = 0; i < 12; ++i)
        points.push_back({80 * (i / 4) + 72, 80 * (i % 4) + 8, 3.125});
    const auto out = a.fit(points);
    CHECK(out.trust.size() == 12);
    for (int r = 0; r < a.rows; r += 80)
        for (int c = 0; c < a.cols; c += 80)
            CHECK(out.depth[r * a.cols + c] == 0);
    points.push_back({280, 40, 3.125});
    CHECK_THROWS_AS(a.fit(points), std::invalid_argument);
}

TEST_CASE("reject illegal readings and corrupt inputs even on a skipped chart")
{
    Chart a;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(a.fit({{40, 40, 3}, {40, 40, 4}}), std::invalid_argument);
    CHECK_THROWS_AS(a.fit({{8, 8, 2}, {72, 72, 1}}), std::invalid_argument);
    for (int bad : {-1, 0, 7, 73, 80, 88, std::numeric_limits<int>::max()}) {
        CHECK_THROWS_AS(a.fit({{bad, 40, 0}}), std::invalid_argument);
        CHECK_THROWS_AS(a.fit({{40, bad, 0}}), std::invalid_argument);
    }
    for (float bad : {nan, inf, -42.1f, 42.1f}) {
        CHECK_THROWS_AS(a.fit({{40, 40, bad}}), std::invalid_argument);
        a.z[1] = bad;
        CHECK_THROWS_AS(a.fit({}), std::invalid_argument);
        a.z[1] = 0;
    }
    for (float bad : {nan, inf, -.001f}) {
        a.disagreement[1] = bad;
        CHECK_THROWS_AS(a.fit({}), std::invalid_argument);
    }
    a.disagreement[1] = 0;
    for (float bad : {nan, -.01f, 1.01f}) {
        a.m7.back() = bad;
        CHECK_THROWS_AS(a.fit({}), std::invalid_argument);
    }
    a.m7.back() = 0;
    a.z.back() = 1;
    CHECK_THROWS_AS(a.fit({}), std::invalid_argument);
    a.z.back() = 0;
    CHECK_THROWS_AS((void)adjustGuideDepths(82, 81, a.z, a.m7, a.disagreement, {}), std::invalid_argument);
    CHECK_THROWS_AS((void)adjustGuideDepths(81, 81, {}, a.m7, a.disagreement, {}), std::invalid_argument);
    CHECK_THROWS_AS((void)adjustGuideDepths(81, 81, a.z, a.m7, {}, {}), std::invalid_argument);
    a.m7.pop_back();
    CHECK_THROWS_AS(a.fit({}), std::invalid_argument);
}

}  // namespace
