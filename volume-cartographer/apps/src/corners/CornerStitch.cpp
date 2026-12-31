#include "CornerStitch.hpp"
#include "CornerGrid.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace vc::snap
{
namespace
{

using guide_detail::cross;
using guide_detail::difference;
using guide_detail::dot;
using guide_detail::length;
using guide_detail::Point;
using Grid = std::vector<Point>;
constexpr int step = guide_detail::step, side = step + 1;
constexpr int strip = 32, freeSide = strip - 2, maxGuides = 9;

Point read(std::span<const float> xyz, int i)
{
    return {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
}

float checkedFloat(double v)
{
    if (!(std::abs(v) <= std::numeric_limits<float>::max()))
        throw std::invalid_argument("seam correction outside float32 range");
    return static_cast<float>(v);
}

// Retain both traces of a seam until both directional passes have finished.
struct Panels {
    int rows, cols, height, width;
    Grid raw, pins;

    Panels(int nr, int nc, std::span<const float> cells)
        : rows((nr - 1) * side), cols((nc - 1) * side), height(guide_detail::dense(nr)), width(guide_detail::dense(nc)), raw(rows * cols), pins(nr * nc)
    {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int tile = (r / side) * (nc - 1) + c / side;
                const int y = r % side, x = c % side;
                const Point p = read(cells, (tile * side + y) * side + x);
                raw[r * cols + c] = p;
                if (y % step || x % step)
                    continue;
                Point& pin = pins[(r / side + y / step) * nc + c / side + x / step];
                if (((r && !y) || (c && !x)) && p != pin)
                    throw std::invalid_argument("adjacent cells must agree exactly on shared guides");
                pin = p;
            }
        }
    }

    std::vector<float> collapse(const Grid& a, const Grid* b = nullptr) const
    {
        std::vector<float> xyz(3 * height * width);
        const auto expanded = [](int i) { return i + std::max(i - 1, 0) / step; };
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                const int i = expanded(r) * cols + expanded(c);
                Point p = a[i];
                if (b)
                    for (int d = 0; d < 3; ++d)
                        p[d] = .5 * (p[d] + (*b)[i][d]);
                if (!(r % step || c % step))
                    p = pins[(r / step) * (cols / side + 1) + c / step];
                for (int d = 0; d < 3; ++d)
                    xyz[3 * (r * width + c) + d] = checkedFloat(p[d]);
            }
        }
        return xyz;
    }

    // Same cardinal natural splines as the guide sampler. Stay in double for
    // orientation comparisons, even where a collapsed guide yields a warning.
    Grid frame() const
    {
        const int nr = rows / side + 1, nc = cols / side + 1;
        const guide_detail::Basis<maxGuides> y(nr), x(nc);
        Grid result(height * width);
        std::array<Point, maxGuides> line;
        for (int r = 0; r < height; ++r) {
            for (int j = 0; j < nc; ++j)
                line[j] = y.blend(r, pins.data() + j, nr, nc);
            for (int c = 0; c < width; ++c)
                result[r * width + c] = x.blend(c, line.data(), nc, 1);
        }
        return result;
    }
};

// Extrapolate only along rays contained in the original cell. Every test uses
// the unmodified input so a replacement cannot trigger further replacements.
int despike(Grid& clean, const Panels& p)
{
    const auto nearJoin = [](int t, int n) { return (t >= side && t % side <= 2) || (t < n - side && t % side >= step - 2); };
    int changed = 0;
    for (int r = 0; r < p.rows; ++r) {
        for (int c = 0; c < p.cols; ++c) {
            if (!(nearJoin(r, p.rows) || nearJoin(c, p.cols)))
                continue;
            const int y = r % side, x = c % side, i = r * p.cols + c;
            if (!(y % step || x % step))
                continue;
            std::array<Point, 8> pred;
            Point mean{};
            int count = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                if (y + 2 * dy < 0 || y + 2 * dy > step)
                    continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if ((!dy && !dx) || x + 2 * dx < 0 || x + 2 * dx > step)
                        continue;
                    const int delta = dy * p.cols + dx;
                    Point& q = pred[count++];
                    for (int d = 0; d < 3; ++d) {
                        q[d] = 2 * p.raw[i + delta][d] - p.raw[i + 2 * delta][d];
                        mean[d] += q[d];
                    }
                }
            }
            for (double& v : mean)
                v /= count;
            double spread = 0;
            for (int j = 0; j < count; ++j)
                spread = std::max(spread, length(difference(pred[j], mean)));
            if (length(difference(mean, p.raw[i])) > std::max(.5, 3 * spread)) {
                for (int d = 0; d < 3; ++d)
                    clean[i][d] = checkedFloat(mean[d]);
                ++changed;
            }
        }
    }
    return changed;
}

// Minimize squared first differences, 25 times squared second differences,
// displacement / 32 squared and the weighted seam slope residual. The two
// outermost positions on each side have zero displacement. Precompute the
// three responses to the two trace shifts and the slope defect once.
const cv::Mat1d& response()
{
    static const cv::Mat1d basis = [] {
        constexpr int n = strip + 1, count = 2 * freeSide;
        constexpr double bend = 25;
        cv::Mat1d m(2 * n, 2 * n, 0.);
        const auto add = [&](int start, const auto& terms, double weight) {
            for (int i = 0; i < static_cast<int>(terms.size()); ++i)
                for (int j = 0; j < static_cast<int>(terms.size()); ++j)
                    m(start + i, start + j) += weight * terms[i] * terms[j];
        };
        std::array<double, 2 * n> g{};
        for (int a : {0, n}) {
            g[a] = -1;
            g[a + 1] = 1;
            for (int i = 0; i < n; ++i)
                m(a + i, a + i) = 1. / (strip * strip);
            for (int i = 0; i < n - 1; ++i)
                add(a + i, std::array{-1, 1}, 1.);
            for (int i = 0; i < n - 2; ++i)
                add(a + i, std::array{1, -2, 1}, bend);
        }
        add(0, g, bend);
        const auto index = [](int i) { return (i / freeSide) * n + i % freeSide + 1; };
        cv::Mat1d system(count, count), rhs(count, 3), result;
        for (int i = 0; i < count; ++i) {
            const int k = index(i);
            for (int j = 0; j < count; ++j)
                system(i, j) = m(k, index(j));
            rhs(i, 0) = -m(k, 0);
            rhs(i, 1) = -m(k, n);
            rhs(i, 2) = -bend * g[k];
        }
        if (!cv::solve(system, rhs, result))
            throw std::runtime_error("could not solve seam response system");
        return result;
    }();
    return basis;
}

// A transposed view applies the same logic to joins on each axis.
struct Axis {
    int size, span, stride, tangent;
    Axis(int rows, int cols, bool transpose)
        : size(transpose ? cols : rows), span(transpose ? rows : cols), stride(transpose ? 1 : cols), tangent(transpose ? cols : 1)
    {
    }
    int operator()(int i, int j) const { return i * stride + j * tangent; }
};

std::vector<double> coherence(const Grid& v)
{
    const int n = static_cast<int>(v.size());
    std::vector<double> scores(n);
    for (int t = 0; t < n; ++t) {
        double product = 0, power = 0;
        for (int j = std::max(0, t - 6); j < std::min(n - 1, t + 6); ++j) {
            product += dot(v[j], v[j + 1]);
            power += dot(v[j], v[j]) + dot(v[j + 1], v[j + 1]);
        }
        scores[t] = std::clamp(2 * product / std::max(power, 1e-25), 0., 1.);
    }
    for (int t = side; t < n; t += side)
        scores[t - 1] = scores[t] = .5 * (scores[t - 1] + scores[t]);
    for (double& score : scores) {
        const double s = std::min(1., 2 * score);
        score = s * s;
    }
    return scores;
}

double pitch(const Grid& data, int start, int stride)
{
    std::array<double, 6> lengths;
    for (int j = 0; j < 6; ++j)
        lengths[j] = length(difference(data[start + j * stride], data[start + (j + 1) * stride]));
    std::sort(lengths.begin(), lengths.end());
    return .5 * (lengths[2] + lengths[3]);
}

int reconcile(Grid& data, Axis axis, bool meanOnly = false)
{
    int limited = 0;
    for (int k = side; k < axis.size; k += side) {
        Grid defect(axis.span);
        if (!meanOnly) {
            for (int t = 0; t < axis.span; ++t) {
                const int l = axis(k - 1, t), r = axis(k, t), s = axis.stride;
                const Point dl = difference(data[l - s], data[l]);
                const Point dr = difference(data[r + s], data[r]);
                for (int d = 0; d < 3; ++d) {
                    const double left = data[l - 2 * s][d] - data[l - s][d] - dl[d];
                    const double right = data[r + 2 * s][d] - data[r + s][d] - dr[d];
                    defect[t][d] = dl[d] + dr[d] - .5 * (left + right);
                }
            }
        }
        const auto weight = meanOnly ? std::vector<double>{} : coherence(defect);
        for (int t = 0; t < axis.span; ++t) {
            const int l = axis(k - 1, t), r = axis(k, t), s = axis.stride;
            Point common;
            for (int d = 0; d < 3; ++d)
                common[d] = .5 * (data[l][d] + data[r][d]);
            if (!meanOnly) {
                Point& v = defect[t];
                for (double& x : v)
                    x *= weight[t];
                const double cap = pitch(data, l, -s) + pitch(data, r, s);
                const double mag = length(v);
                if (mag > cap) {
                    for (double& x : v)
                        x *= cap / mag;
                    ++limited;
                }
                const auto dl = difference(common, data[l]), dr = difference(common, data[r]);
                const auto& basis = response();
                for (int j = 0; j < 2 * freeSide; ++j) {
                    const int i = j < freeSide ? l - (j + 1) * s : r + (j - freeSide + 1) * s;
                    for (int d = 0; d < 3; ++d)
                        data[i][d] += basis(j, 0) * dl[d] + basis(j, 1) * dr[d] + basis(j, 2) * v[d];
                }
            }
            data[l] = data[r] = common;
        }
    }
    return limited;
}

std::array<Point, 4> faces(const Point& a, const Point& b, const Point& c, const Point& d)
{
    const auto ab = difference(b, a), ac = difference(c, a), ad = difference(d, a);
    return {cross(ab, ac), cross(ac, ad), cross(ab, ad), cross(difference(c, b), difference(d, b))};
}

JoinQuality diagnose(const std::vector<float>& xyz, const Grid& frame, int height, int width)
{
    JoinQuality q;
    for (int r = 0; r < height - 1; ++r) {
        for (int c = 0; c < width - 1; ++c) {
            const int i = r * width + c, j = i + width;
            const auto f = faces(read(xyz, i), read(xyz, i + 1), read(xyz, j + 1), read(xyz, j));
            const auto g = faces(frame[i], frame[i + 1], frame[j + 1], frame[j]);
            for (int k = 0; k < 4; ++k) {
                const double den = length(f[k]) * length(g[k]);
                const double cosine = dot(f[k], g[k]) / std::max(den, 1e-15);
                if (den < 1e-10 || cosine <= 0 || !std::isfinite(cosine))
                    ++(k < 2 ? q.flaggedPrimary : q.flaggedOther);
            }
        }
    }

    std::vector<double> angles;
    for (bool transposed : {false, true}) {
        const Axis axis(height, width, transposed);
        for (int k = step; k < axis.size - 1; k += step) {
            for (int i = k - 4; i <= k + 4; ++i) {
                for (int t = 0; t < axis.span; ++t) {
                    const int j = axis(i, t);
                    const auto a = difference(read(xyz, j), read(xyz, j - axis.stride));
                    const auto b = difference(read(xyz, j + axis.stride), read(xyz, j));
                    const double angle = std::atan2(length(cross(a, b)), dot(a, b)) * (180 / std::numbers::pi);
                    if (length(a) < 1e-8 || length(b) < 1e-8 || !std::isfinite(angle)) {
                        ++q.invalidBandTurns;
                        if (i == k)
                            ++q.invalidSeamTurns;
                    } else {
                        angles.push_back(angle);
                        if (angle > 10)
                            ++q.bandOver10;
                    }
                }
            }
        }
    }
    if (!angles.empty()) {
        std::sort(angles.begin(), angles.end());
        const double rank = .95 * (angles.size() - 1);
        const auto lo = static_cast<std::size_t>(rank);
        const auto hi = static_cast<std::size_t>(std::ceil(rank));
        q.bandP95 = std::lerp(angles[lo], angles[hi], rank - lo);
        q.bandMaximum = angles.back();
    }
    return q;
}

std::vector<std::string> worse(const JoinQuality& a, const JoinQuality& b)
{
    std::vector<std::string> reasons;
    if (a.flaggedPrimary > b.flaggedPrimary)
        reasons.emplace_back("flagged_primary");
    if (a.flaggedOther > b.flaggedOther)
        reasons.emplace_back("flagged_other");
    if (a.invalidSeamTurns > b.invalidSeamTurns)
        reasons.emplace_back("seam_turn_deg.invalid");
    if (a.invalidBandTurns > b.invalidBandTurns)
        reasons.emplace_back("band_turn_deg.invalid");
    if (b.bandP95 && (!a.bandP95 || *a.bandP95 > *b.bandP95))
        reasons.emplace_back("band_turn_deg.p95");
    if (a.bandOver10 > b.bandOver10)
        reasons.emplace_back("band_turn_deg.over10");
    if (b.bandMaximum && (!a.bandMaximum || *a.bandMaximum > *b.bandMaximum))
        reasons.emplace_back("band_turn_deg.maximum");
    return reasons;
}

}  // namespace

JoinResult joinGuideCells(int guideRows, int guideCols, std::span<const float> cells)
{
    if (guideRows < 2 || guideRows > maxGuides || guideCols < 2 || guideCols > maxGuides ||
        cells.size() != static_cast<std::size_t>((guideRows - 1) * (guideCols - 1) * side * side * 3))
        throw std::invalid_argument("expected a grid of 2 to 9 guides per axis and 81 x 81 XYZ cells");
    for (float v : cells)
        if (!std::isfinite(v))
            throw std::invalid_argument("expected finite XYZ positions");
    Panels p(guideRows, guideCols, cells);
    const Axis rows(p.rows, p.cols, false), cols(p.rows, p.cols, true);
    JoinResult result;
    {
        Grid forward = p.raw;
        result.isolatedReplacements = despike(forward, p);
        Grid reverse;
        if (guideRows > 2 && guideCols > 2)
            reverse = forward;
        const auto solve = [](Grid& v, Axis first, Axis second) {
            const int n = reconcile(v, first);
            return n + reconcile(v, second);
        };
        result.pitchLimits[0] = solve(forward, rows, cols);
        result.pitchLimits[1] = reverse.empty() ? result.pitchLimits[0] : solve(reverse, cols, rows);
        result.xyz = p.collapse(forward, reverse.empty() ? nullptr : &reverse);
    }

    // The original traces are no longer needed. Reuse that storage for the control.
    reconcile(p.raw, rows, true);
    reconcile(p.raw, cols, true);
    auto baseline = p.collapse(p.raw);
    const auto frame = p.frame();
    result.candidate = diagnose(result.xyz, frame, p.height, p.width);
    result.baseline = diagnose(baseline, frame, p.height, p.width);
    result.fallbackReasons = worse(result.candidate, result.baseline);
    result.fallback = !result.fallbackReasons.empty();
    if (result.fallback) {
        result.xyz = std::move(baseline);
        result.isolatedReplacements = 0;
        result.pitchLimits = {};
    }
    return result;
}

}  // namespace vc::snap
