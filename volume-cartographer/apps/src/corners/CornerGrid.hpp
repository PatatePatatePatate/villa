#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace vc::snap {

// Guides are row-major XYZ in level-zero voxels. Both outputs are disjoint,
// interleaved 161 x 161 x 3 buffers. Discard both if validation throws.
inline void sampleGuideGrid(const std::array<std::array<double, 3>, 9>& guides,
                            std::span<float> xyz, std::span<float> normals)
{
    using Point = std::array<double, 3>;
    constexpr std::size_t side = 161;
    constexpr std::size_t count = 3 * side * side;
    if (xyz.size() != count || normals.size() != count)
        throw std::invalid_argument("nine guides require two 161 x 161 x 3 buffers");
    const std::less<const float*> less;
    if (less(xyz.data(), normals.data() + count) && less(normals.data(), xyz.data() + count))
        throw std::invalid_argument("coordinates and normals must not overlap");

    const auto valid = [](double x) { return x >= 0 && x <= std::numeric_limits<float>::max(); };
    for (const auto& p : guides)
        for (double x : p)
            if (!valid(x))
                throw std::invalid_argument("expected nonnegative finite XYZ guides");

    // Cardinal natural cubic over knots 0, 1, 2. Interpolate rows first,
    // then columns. The three cardinal rows reproduce all nine input points.
    static const auto weights = [] {
        std::array<Point, side> w;
        for (std::size_t i = 0; i < side; ++i) {
            const double t = static_cast<double>(i) * (2.0 / (side - 1));
            const double d = t <= 1 ? t : 2 - t;
            const double b = (std::pow(d, 3.0) - d) / 4;
            w[i] = {(t <= 1 ? 1 - d : 0) + b, d - 2 * b, (t > 1 ? 1 - d : 0) + b};
        }
        return w;
    }();
    const auto blend = [](const Point& w, const Point& a, const Point& b, const Point& c) {
        Point p;
        for (std::size_t k = 0; k < 3; ++k)
            p[k] = std::fma(w[2], c[k], std::fma(w[1], b[k], w[0] * a[k]));
        return p;
    };

    // Preserve double precision through the finite differences. Only three
    // adjacent rows and the preceding normals are needed, with no heap buffer.
    using Row = std::array<Point, side>;
    std::array<Row, 3> rows;
    Row previous;
    const auto sampleRow = [&](std::size_t r) {
        std::array<Point, 3> p;
        for (std::size_t i = 0; i < 3; ++i)
            p[i] = blend(weights[r], guides[i], guides[i + 3], guides[i + 6]);
        auto& row = rows[r % 3];
        for (std::size_t c = 0; c < side; ++c) {
            row[c] = blend(weights[c], p[0], p[1], p[2]);
            for (double v : row[c])
                if (!valid(v))
                    throw std::invalid_argument("guide surface leaves the valid XYZ range");
        }
    };
    const auto difference = [](const Point& a, const Point& b, double scale = 1.0) {
        return Point{(a[0] - b[0]) * scale, (a[1] - b[1]) * scale, (a[2] - b[2]) * scale};
    };
    const auto length = [](const Point& a) {
        return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    };
    const auto align = [&](const Point& a, const Point& b) {
        if (!(length(difference(a, b)) < 1))
            throw std::invalid_argument("guide surface normals turn too sharply");
    };

    sampleRow(0);
    for (std::size_t r = 0; r < side; ++r) {
        if (r + 1 < side) sampleRow(r + 1);
        const auto& row = rows[r % 3];
        const auto& above = r == 0 ? row : rows[(r - 1) % 3];
        const auto& below = r + 1 == side ? row : rows[(r + 1) % 3];
        for (std::size_t c = 0; c < side; ++c) {
            // Centered derivatives in the interior, one-sided at the outer edges.
            const auto dr = difference(below[c], above[c], (r == 0 || r + 1 == side) ? 1 : .5);
            const auto dc = difference(row[c + 1 == side ? c : c + 1], row[c == 0 ? c : c - 1],
                                       (c == 0 || c + 1 == side) ? 1 : .5);
            const double lr = length(dr), lc = length(dc);
            if (!(lr >= .25 && lc >= .25))
                throw std::invalid_argument("guide surface has a collapsed tangent");
            double shear = 0;
            for (std::size_t k = 0; k < 3; ++k)
                shear += (dr[k] / lr) * (dc[k] / lc);
            if (!(std::abs(shear) <= .995))
                throw std::invalid_argument("guide surface tangents are nearly parallel");

            Point n{dc[1] * dr[2] - dc[2] * dr[1], dc[2] * dr[0] - dc[0] * dr[2],
                    dc[0] * dr[1] - dc[1] * dr[0]};
            const double ln = length(n);
            if (!(ln >= 1e-8 && std::isfinite(ln)))
                throw std::invalid_argument("guide surface is degenerate");
            for (double& v : n) v /= ln;
            // previous[c] still belongs to the preceding row. previous[c - 1]
            // has already been replaced with this row's normal.
            if (r) align(n, previous[c]);
            if (c) align(n, previous[c - 1]);
            previous[c] = n;
            const std::size_t start = 3 * (r * side + c);
            for (std::size_t k = 0; k < 3; ++k) {
                xyz[start + k] = static_cast<float>(row[c][k]);
                normals[start + k] = static_cast<float>(n[k]);
            }
        }
    }
}

} // namespace vc::snap
