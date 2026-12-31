#include "CornerBlend.hpp"
#include "CornerGrid.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace vc::snap
{
namespace
{

using guide_detail::cross;
using guide_detail::difference;
using guide_detail::dot;
using guide_detail::length;
using guide_detail::Point;
using Floats = std::span<const float>;
constexpr int step = guide_detail::step;

template <class T>
Point point(std::span<const T> xyz, int i)
{
    Point p;
    std::copy_n(xyz.data() + 3 * i, 3, p.begin());
    return p;
}

float bounded(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("nonfinite projected depth");
    return static_cast<float>(std::clamp(value, -42., 42.));
}

// A stitched vertex can slide in the tangent plane. Intersect the natural
// normal with the local bilinear chart using three bounded Newton steps.
// Dampen extrapolation for grazing rays and large remaining tangent shifts.
float registeredDepth(Floats chart, int rows, int cols, int row, int col, const Point& q, const Point& n, double sign)
{
    double u = row, t = col;
    for (int k = 0;; ++k) {
        const int i = std::min(static_cast<int>(u), rows - 2), j = std::min(static_cast<int>(t), cols - 2);
        const int at = i * cols + j;
        const double f = u - i, g = t - j;
        const Point a = point(chart, at);
        const Point dx = difference(point(chart, at + 1), a);
        const Point dy = difference(point(chart, at + cols), a);
        const Point mixed = difference(difference(difference(point(chart, at + cols + 1), a), dx), dy);
        Point p, dc, dr;
        for (int d = 0; d < 3; ++d) {
            dc[d] = dx[d] + f * mixed[d];
            dr[d] = dy[d] + g * mixed[d];
            p[d] = a[d] + f * dy[d] + g * dc[d];
        }
        const Point face = cross(dc, dr), delta = difference(q, p);
        const double area = std::max(length(face), 1e-8), den = dot(face, n);
        const double divisor = sign * std::max(sign * den, .25 * area);
        const double du = dot(cross(dc, delta), n) / divisor;
        const double dt = dot(cross(delta, dr), n) / divisor;
        if (k == 3) {
            const double plain = -dot(delta, n);
            const double exact = -dot(face, delta) / divisor;
            const double trust = std::clamp((sign * den / area - .25) * 2, 0., 1.) / std::sqrt(1 + .12 * (du * du + dt * dt));
            return bounded(plain + trust * std::clamp(exact - plain, -3., 3.));
        }
        u = std::clamp(u + std::clamp(du, -6., 6.), 0., rows - 1.);
        t = std::clamp(t + std::clamp(dt, -6., 6.), 0., cols - 1.);
    }
}

// Only evaluate the reflected Gaussian at guide sites. Accumulate in double,
// rounding to the field precision after each axis, vertical first.
template <int sigma, class T>
T gaussian(const cv::Mat_<T>& src, int row, int col)
{
    constexpr int radius = 4 * sigma;
    std::array<double, radius + 1> weight;
    double sum = 0;
    for (int d = 0; d <= radius; ++d) {
        weight[d] = std::exp(-.5 * d * d / (sigma * sigma));
        sum += (d ? 2 : 1) * weight[d];
    }
    for (double& value : weight)
        value /= sum;
    const auto filter = [&](const auto& sample) {
        double value = weight[0] * sample(0);
        for (int i = radius; i > 0; --i)
            value += weight[i] * (sample(-i) + sample(i));
        return static_cast<T>(value);
    };
    return filter([&](int dc) -> double {
        const int c = cv::borderInterpolate(col + dc, src.cols, cv::BORDER_REFLECT);
        return filter([&](int dr) -> double { return src(cv::borderInterpolate(row + dr, src.rows, cv::BORDER_REFLECT), c); });
    });
}

template <class T>
T contrast(const cv::Mat_<T>& src, int r, int c)
{
    const T center = 3 * src(r, c);
    return center - 4 * gaussian<3>(src, r, c) + gaussian<6>(src, r, c);
}

// Interior screened phase response on a periodic 256-square. Store only
// the centered neighborhood used below. This is independent of chart size.
struct Response {
    static constexpr int radius = 76;
    cv::Mat1d green;
    double normalization;

    Response() : green(2 * radius + 1, 2 * radius + 1)
    {
        constexpr int size = 256;
        std::array<double, size> freq;
        for (int i = 0; i < size; ++i) {
            const double s = std::sin(std::numbers::pi * std::min(i, size - i) / size);
            freq[i] = 4 * s * s;
        }
        cv::Mat2d spectrum(size, size);
        for (int r = 0; r < size; ++r) {
            for (int c = 0; c < size; ++c) {
                const double lap = freq[r] + freq[c];
                spectrum(r, c) = {1. / (.0005 + lap + 4.5 * lap * lap), 0.};
            }
        }
        cv::Mat1d periodic;
        cv::dft(spectrum, periodic, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
        for (int r = -radius; r <= radius; ++r)
            for (int c = -radius; c <= radius; ++c)
                green(r + radius, c + radius) = periodic((r + size) % size, (c + size) % size) / periodic(0, 0);
        normalization = contrast(green, radius, radius);
    }
};

// Replace part of the narrow pin response with a wider one. Guide patches
// overlap, so accumulate in row-major guide order and clip only at the end.
void redistribute(const cv::Mat1f& base, std::vector<float>& field)
{
    static const Response response;
    constexpr int radius = Response::radius;
    for (int r = 0; r < base.rows; r += step) {
        for (int c = 0; c < base.cols; c += step) {
            const double a = contrast(base, r, c) / response.normalization;
            const double share = a * a / (9 + a * a), width = 18 + 18 * share;
            const double scale = (.7 + .5 * share) * 14 * std::tanh(a / 14);
            for (int i = std::max(0, r - radius); i <= std::min(base.rows - 1, r + radius); ++i) {
                for (int j = std::max(0, c - radius); j <= std::min(base.cols - 1, c + radius); ++j) {
                    const int d2 = (i - r) * (i - r) + (j - c) * (j - c);
                    if (d2 >= radius * radius)
                        continue;
                    const double taper = .5 + .5 * std::cos(std::numbers::pi * std::max(0., (std::sqrt(d2) - 37) / 39));
                    const double delta = std::exp(-.5 * d2 / (width * width)) - response.green(i - r + radius, j - c + radius);
                    float& v = field[i * base.cols + j];
                    v = static_cast<float>(v + scale * (delta * taper));
                }
            }
        }
    }
}

template <class T>
std::vector<float> blend(int rows, int cols, std::span<const T> xyz, std::span<const T> normals, Floats global, Floats guarded, Floats joint)
{
    const auto valid = [](int n) { return n >= step + 1 && n <= 8 * step + 1 && (n - 1) % step == 0; };
    if (!valid(rows) || !valid(cols) || joint.size() != static_cast<std::size_t>(rows * cols) || xyz.size() != 3 * joint.size() ||
        normals.size() != xyz.size() || global.size() != xyz.size() || guarded.size() != xyz.size())
        throw std::invalid_argument("expected matching grids with 2 to 9 guides at 80 sample intervals");

    for (int i = 0; i < rows * cols; ++i) {
        const bool pin = (i / cols) % step == 0 && (i % cols) % step == 0;
        if (!(std::abs(joint[i]) <= 42) || (pin && joint[i] != 0))
            throw std::invalid_argument("expected joint depths in [-42,42] with exact zero guide depths");
        // Keep projection and unit checks in the supplied frame precision.
        T squared = 0;
        for (int j = 3 * i; j < 3 * i + 3; ++j) {
            const T term = normals[j] * normals[j];
            squared += term;
            if (!(std::abs(xyz[j]) <= std::numeric_limits<float>::max()) || !std::isfinite(global[j]) || !std::isfinite(guarded[j]))
                throw std::invalid_argument("expected finite float-range XYZ coordinates");
            if (pin && (global[j] != static_cast<float>(xyz[j]) || guarded[j] != static_cast<float>(xyz[j])))
                throw std::invalid_argument("natural, global and guarded guides must agree");
        }
        if (!(std::abs(squared - 1) <= 1e-4))
            throw std::invalid_argument("expected unit normals");
    }
    const Point origin = point(xyz, 0);
    const auto first = cross(difference(point(xyz, 1), origin), difference(point(xyz, cols), origin));
    const double orientation = dot(first, point(normals, 0));
    if (orientation == 0)
        throw std::invalid_argument("degenerate first face or tangent normal");
    const double sign = orientation > 0 ? 1. : -1.;

    cv::Mat1f base(rows, cols);
    std::vector<float> field(rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int i = r * cols + c;
            if (!(r % step || c % step)) {
                base(r, c) = 0;
                continue;
            }
            T depth = 0;
            for (int j = 3 * i; j < 3 * i + 3; ++j) {
                const T term = (global[j] - xyz[j]) * normals[j];
                depth += term;
            }
            base(r, c) = bounded(depth);
            const float local = registeredDepth(guarded, rows, cols, r, c, point(xyz, i), point(normals, i), sign);
            const float localPart = .6f * local, basePart = .4f * base(r, c);
            field[i] = std::clamp(localPart + basePart, -42.f, 42.f);
        }
    }
    redistribute(base, field);
    for (int i = 0; i < rows * cols; ++i) {
        const bool pin = (i / cols) % step == 0 && (i % cols) % step == 0;
        field[i] = pin ? 0.f : .5f * (joint[i] + bounded(field[i]));
    }
    return field;
}

}  // namespace

std::vector<float> blendGuidePatch(int rows, int cols, Floats xyz, Floats normals, Floats global, Floats guarded, Floats joint)
{
    return blend(rows, cols, xyz, normals, global, guarded, joint);
}

std::vector<float> blendGuidePatch(int rows, int cols, std::span<const double> xyz, std::span<const double> normals, Floats global, Floats guarded, Floats joint)
{
    return blend(rows, cols, xyz, normals, global, guarded, joint);
}

}  // namespace vc::snap
