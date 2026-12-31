#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace vc::snap {
namespace guide_detail {

using Point = std::array<double, 3>;
constexpr std::size_t step = 80;
constexpr std::size_t dense(std::size_t n) { return step * (n - 1) + 1; }

inline Point difference(const Point& a, const Point& b, double scale = 1.0)
{
    return {(a[0] - b[0]) * scale, (a[1] - b[1]) * scale, (a[2] - b[2]) * scale};
}

inline double dot(const Point& a, const Point& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double length(const Point& a) { return std::sqrt(dot(a, a)); }

inline Point cross(const Point& a, const Point& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

// Stored normals have been rounded to float. A difference of squared
// lengths can report artificial slip even for exactly parallel motion.
inline double tangentialMotion(const Point& delta, const Point& normal)
{
    return length(cross(delta, normal)) / length(normal);
}

inline void checkPoint(const Point& p, const char* message)
{
    for (double v : p)
        if (!(v >= 0 && v <= std::numeric_limits<float>::max()))
            throw std::invalid_argument(message);
}

// Rows of a cardinal natural spline. Solve the tridiagonal system once
// for all unit vectors, with zero second derivatives at the two ends.
template<std::size_t Max>
struct Basis {
    using Weights = std::array<double, Max>;
    std::array<Weights, dense(Max)> values;

    explicit Basis(std::size_t n)
    {
        if (n == 3) {
            // Keep the original three-knot expression and rounding order.
            for (std::size_t i = 0; i < dense(3); ++i) {
                const double t = static_cast<double>(i) * (2.0 / (dense(3) - 1));
                const double d = t <= 1 ? t : 2 - t;
                const double b = (std::pow(d, 3.0) - d) / 4;
                values[i] = {(t <= 1 ? 1 - d : 0) + b, d - 2 * b, (t > 1 ? 1 - d : 0) + b};
            }
            return;
        }
        std::array<Weights, Max> q{};
        Weights upper{};
        for (std::size_t i = 1; i + 1 < n; ++i) {
            q[i][i - 1] = q[i][i + 1] = 6;
            q[i][i] = -12;
            upper[i] = 1 / (4 - upper[i - 1]);
            for (std::size_t k = 0; k < n; ++k)
                q[i][k] = (q[i][k] - q[i - 1][k]) * upper[i];
        }
        for (std::size_t i = n - 2; i > 0; --i)
            for (std::size_t k = 0; k < n; ++k)
                q[i][k] -= upper[i] * q[i + 1][k];

        for (std::size_t i = 0; i < dense(n); ++i) {
            const std::size_t j = i / step == n - 1 ? n - 2 : i / step;
            const double d = static_cast<double>(i) / step - static_cast<double>(j);
            const double e = 1 - d;
            auto& w = values[i];
            for (std::size_t k = 0; k < n; ++k)
                w[k] = (q[j][k] * (e * e * e - e) + q[j + 1][k] * (d * d * d - d)) / 6;
            w[j] += e;
            w[j + 1] += d;
        }
    }

    Point blend(std::size_t i, const Point* p, std::size_t n, std::size_t stride) const
    {
        Point out;
        const auto& w = values[i];
        for (std::size_t k = 0; k < 3; ++k) {
            double v = w[0] * p[0][k];
            for (std::size_t j = 1; j < n; ++j)
                v = std::fma(w[j], p[j * stride][k], v);
            out[k] = v;
        }
        return out;
    }
};

inline void checkGuides(std::span<const Point> guides, std::size_t cols)
{
    // Match the caller's scale and shear test at all four corners of each cell.
    for (std::size_t i = cols; i < guides.size(); ++i) {
        if (i % cols == 0) continue;
        const auto& a = guides[i - cols - 1];
        const auto& b = guides[i - cols];
        const auto& c = guides[i - 1];
        const auto& d = guides[i];
        for (const Point& u : {difference(b, a), difference(d, c)}) {
            for (const Point& v : {difference(c, a), difference(d, b)}) {
                const double x = length(u), y = length(v);
                if (!(100 <= x && x <= 212 && 100 <= y && y <= 212))
                    throw std::invalid_argument("adjacent guides must be 100 to 212 level-zero voxels apart");
                if (!(std::abs(dot(u, v)) <= .65 * x * y))
                    throw std::invalid_argument("guide grid has excessive shear");
            }
        }
    }
}

// Inspect each incident dense edge. At the guide lines test the one-sided
// derivatives from both 81 x 81 cells as well as the global centered tangent.
struct Tangents {
    std::array<Point, 3> values;
    std::size_t count = 1;

    Tangents(const Point& before, const Point& p, const Point& after,
             std::size_t i, std::size_t n)
    {
        const bool interior = i != 0 && i + 1 < n;
        values[0] = difference(after, before, interior ? .5 : 1);
        if (interior && i % step == 0) {
            values[count++] = difference(p, before);
            values[count++] = difference(after, p);
        }
        const auto pitch = [](const Point& v) {
            const double l = length(v);
            if (!(l >= 1.2 && l <= 2.8))
                throw std::invalid_argument("dense guide pitch must be 1.2 to 2.8 voxels");
        };
        if (i + 1 < n) pitch(difference(after, p));
        for (std::size_t j = 0; j < count; ++j) pitch(values[j]);
    }
};

inline void checkFace(const Point& a, const Point& b, const Point& c, const Point& d, const Point& n)
{
    // Cell layout a b / c d. The two triangles must agree on each diagonal.
    const auto ab = difference(b, a), ac = difference(c, a), ad = difference(d, a);
    const auto f = cross(ab, ad), g = cross(ad, ac);
    const auto h = cross(ab, ac), k = cross(difference(d, b), difference(c, b));
    const Point sum{f[0] + g[0], f[1] + g[1], f[2] + g[2]};
    if (!(dot(f, g) > 0 && dot(h, k) > 0 && dot(sum, n) > 0))
        throw std::invalid_argument("guide surface has inconsistent triangle orientation");
}

template<bool Stored, class Row>
void checkDense(const Row& above, const Row& row, const Row& below, const Point& normal,
                std::size_t r, std::size_t c, std::size_t height, std::size_t width)
{
    const auto point = [](Point p) {
        if constexpr (Stored)
            for (double& v : p) v = static_cast<float>(v);
        return p;
    };
    const auto p = point(row[c]);
    const auto down = point(below[c]), right = point(row[c + 1 == width ? c : c + 1]);
    const Tangents dr(point(above[c]), p, down, r, height);
    const Tangents dc(point(row[c == 0 ? c : c - 1]), p, right, c, width);
    constexpr double limit = Stored ? .995 : .65;
    for (std::size_t i = 0; i < dr.count; ++i) {
        for (std::size_t j = 0; j < dc.count; ++j) {
            const auto& u = dr.values[i];
            const auto& v = dc.values[j];
            if (!(std::abs(dot(u, v)) <= limit * length(u) * length(v)))
                throw std::invalid_argument("dense guide grid has excessive shear");
        }
    }
    if (r + 1 < height && c + 1 < width)
        checkFace(p, right, down, point(below[c + 1]), normal);
}

template<bool Checked, class Scalar>
void sample(std::size_t nr, std::size_t nc, std::span<const Point> guides,
            std::span<Scalar> xyz, std::span<Scalar> normals)
{
    constexpr std::size_t maxGuides = Checked ? 9 : 3;
    const auto height = dense(nr), width = dense(nc);
    const auto count = 3 * height * width;
    if (xyz.size() != count || normals.size() != count)
        throw std::invalid_argument(Checked ? "incorrect dense guide buffer size" :
                                             "nine guides require two 161 x 161 x 3 buffers");
    const auto overlaps = [](auto a, auto b) {
        const std::less<const void*> less;
        return less(a.data(), b.data() + b.size()) && less(b.data(), a.data() + a.size());
    };
    if (overlaps(xyz, normals))
        throw std::invalid_argument("coordinates and normals must not overlap");
    if (overlaps(guides, xyz) || overlaps(guides, normals))
        throw std::invalid_argument("guides and outputs must not overlap");
    for (const auto& p : guides) checkPoint(p, "expected nonnegative finite XYZ guides");
    if constexpr (Checked) checkGuides(guides, nc);

    // Keep only three double-precision sample rows and the preceding normals.
    const Basis<maxGuides> vertical(nr), horizontal(nc);
    using Row = std::array<Point, dense(maxGuides)>;
    std::array<Row, 3> rows;
    Row previous;
    const auto sampleRow = [&](std::size_t r) {
        std::array<Point, maxGuides> p;
        for (std::size_t i = 0; i < nc; ++i)
            p[i] = vertical.blend(r, guides.data() + i, nr, nc);
        auto& row = rows[r % 3];
        for (std::size_t c = 0; c < width; ++c) {
            row[c] = horizontal.blend(c, p.data(), nc, 1);
            checkPoint(row[c], "guide surface leaves the valid XYZ range");
        }
    };
    const auto align = [](const Point& a, const Point& b) {
        if (!(Checked ? dot(a, b) > .5 : length(difference(a, b)) < 1))
            throw std::invalid_argument("guide surface normals turn too sharply");
    };

    sampleRow(0);
    for (std::size_t r = 0; r < height; ++r) {
        if (r + 1 < height) sampleRow(r + 1);
        const auto& row = rows[r % 3];
        const auto& above = r == 0 ? row : rows[(r - 1) % 3];
        const auto& below = r + 1 == height ? row : rows[(r + 1) % 3];
        for (std::size_t c = 0; c < width; ++c) {
            const auto dr = difference(below[c], above[c], (r == 0 || r + 1 == height) ? 1 : .5);
            const auto dc = difference(row[c + 1 == width ? c : c + 1], row[c == 0 ? c : c - 1],
                                       (c == 0 || c + 1 == width) ? 1 : .5);
            if constexpr (!Checked) {
                const double lr = length(dr), lc = length(dc);
                if (!(lr >= .25 && lc >= .25))
                    throw std::invalid_argument("guide surface has a collapsed tangent");
                double shear = 0;
                for (std::size_t k = 0; k < 3; ++k)
                    shear += (dr[k] / lr) * (dc[k] / lc);
                if (!(std::abs(shear) <= .995))
                    throw std::invalid_argument("guide surface tangents are nearly parallel");
            }
            Point n = cross(dc, dr);
            const double ln = length(n);
            if (!(ln >= 1e-8 && std::isfinite(ln)))
                throw std::invalid_argument("guide surface is degenerate");
            for (double& v : n) v /= ln;
            if constexpr (Checked) {
                checkDense<false>(above, row, below, n, r, c, height, width);
                checkDense<true>(above, row, below, n, r, c, height, width);
            }
            if (r) align(n, previous[c]);
            if (c) align(n, previous[c - 1]);
            previous[c] = n;
            const std::size_t start = 3 * (r * width + c);
            for (std::size_t k = 0; k < 3; ++k) {
                xyz[start + k] = static_cast<Scalar>(row[c][k]);
                normals[start + k] = static_cast<Scalar>(n[k]);
            }
        }
    }
}

} // namespace guide_detail

// Guides are row-major XYZ in level-zero voxels. The two disjoint interleaved
// XYZ outputs have height 80*(guideRows-1)+1 and width 80*(guideCols-1)+1.
// Normals point along column derivative cross row derivative. Discard both
// buffers on any validation failure.
inline void sampleGuidePatch(int guideRows, int guideCols,
                             std::span<const std::array<double, 3>> guides,
                             std::span<float> xyz, std::span<float> normals)
{
    if (guideRows < 2 || guideRows > 9 || guideCols < 2 || guideCols > 9 ||
        guides.size() != static_cast<std::size_t>(guideRows * guideCols))
        throw std::invalid_argument("expected a complete grid of 2 to 9 guides on each axis");
    guide_detail::sample<true>(static_cast<std::size_t>(guideRows), static_cast<std::size_t>(guideCols),
                               guides, xyz, normals);
}

// Compatibility API. The existing caller checks coarse pitch and shear.
inline void sampleGuideGrid(const std::array<std::array<double, 3>, 9>& guides,
                            std::span<float> xyz, std::span<float> normals)
{
    guide_detail::sample<false>(3, 3, guides, xyz, normals);
}

} // namespace vc::snap
