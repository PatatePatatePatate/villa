#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerBlend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
using vc::snap::blendGuidePatch;

struct Plane {
    static constexpr int rows = 81, cols = 161, count = rows * cols;
    std::vector<float> xyz, normals, global, guarded, joint;

    Plane() : xyz(3 * count), normals(3 * count), joint(count)
    {
        for (int i = 0; i < count; ++i) {
            xyz[3 * i] = 20 + 2 * (i % cols);
            xyz[3 * i + 1] = 30 + 2 * (i / cols);
            xyz[3 * i + 2] = 100;
            normals[3 * i + 2] = 1;
        }
        global = guarded = xyz;
    }

    static bool pin(int i) { return (i / cols) % 80 == 0 && (i % cols) % 80 == 0; }

    std::vector<float> solve() const { return blendGuidePatch(rows, cols, xyz, normals, global, guarded, joint); }
};
}  // namespace

TEST_CASE("a flat guide chart is fixed and the independent depth contributes one half")
{
    Plane p;
    CHECK(p.solve() == p.joint);
    p.joint[13] = -9;
    const auto offsets = p.solve();
    CHECK(offsets[13] == -4.5f);
    const std::vector<double> x(p.xyz.begin(), p.xyz.end()), n(p.normals.begin(), p.normals.end());
    CHECK(blendGuidePatch(p.rows, p.cols, x, n, p.global, p.guarded, p.joint) == offsets);
}

TEST_CASE("a displaced plane intersects at a different vertex and reverses with the normal")
{
    Plane p;
    for (int i = 0; i < p.count; ++i) {
        if (p.pin(i))
            continue;
        p.guarded[3 * i] += 4;
        p.guarded[3 * i + 1] -= 2;
        p.guarded[3 * i + 2] += 2 + .125f * (i % p.cols) - .25f * (i / p.cols);
    }
    const int center = 40 * p.cols + 50;
    p.joint[center] = 4;
    // At (40,50), the intersection on the shifted chart is (41,48).
    const float expected = .5f * (4 + .6f * (2 + .125f * 48 - .25f * 41));
    CHECK(std::abs(p.solve()[center] - expected) < 1e-6f);
    for (float& x : p.normals)
        x = -x;
    p.joint[center] *= -1;
    CHECK(std::abs(p.solve()[center] + expected) < 1e-6f);
}

TEST_CASE("reflected guide corrections overlap in row-major order and preserve pins")
{
    Plane p;
    for (int i = 0; i < p.count; ++i)
        if (!p.pin(i))
            p.global[3 * i + 2] += 7;
    const auto offsets = p.solve();
    // Independently computed from the Python implementation.
    CHECK(std::abs(offsets[1] - 1.0427974f) < 1e-5f);
    CHECK(std::abs(offsets[40] + 4.8100033f) < 1e-5f);
    CHECK(std::abs(offsets[40 * p.cols + 120] + 1.7948915f) < 1e-5f);
    for (int i = 0; i < p.count; ++i) {
        if (p.pin(i))
            CHECK(offsets[i] == 0);
        else
            p.global[3 * i + 2] = p.guarded[3 * i + 2] = 220;
    }
    const auto clipped = p.solve();
    CHECK(std::all_of(clipped.begin(), clipped.end(), [](float v) { return std::abs(v) <= 21; }));
}

TEST_CASE("reject inconsistent frames, shifted anchors and unbounded depths")
{
    Plane p;
    CHECK_THROWS_AS((void)blendGuidePatch(81, 160, p.xyz, p.normals, p.global, p.guarded, p.joint), std::invalid_argument);
    p.joint[80] = .01f;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.joint[80] = 0;
    p.joint[1] = 42.01f;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.joint[1] = 0;
    p.guarded[3 * 80] += .01f;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.guarded = p.xyz;
    p.global[2] += 1;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.global = p.xyz;
    // The squared length rounds just above the tolerance in float32.
    p.normals[0] = .36355475f;
    p.normals[1] = .8643427f;
    p.normals[2] = .34761998f;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.normals[0] = p.normals[1] = 0;
    p.normals[2] = 2;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.normals[2] = 0;
    p.normals[0] = 1;
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.normals[0] = 0;
    p.normals[2] = 1;
    p.guarded.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
    p.guarded.pop_back();
    CHECK_THROWS_AS(p.solve(), std::invalid_argument);
}
