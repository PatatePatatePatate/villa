#include "GuideAdjustment.hpp"
#include "CornerGrid.hpp"
#include "CornerProfiles.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vc::snap
{
namespace
{

constexpr int step = guide_detail::step;
using profile_detail::kDepth;
using profile_detail::kRadius;
using profile_detail::square;

double sample(const float* ray, double index)
{
    const int lo = std::min(static_cast<int>(index), kDepth - 2);
    const double t = index - lo;
    return (1 - t) * ray[lo] + t * ray[lo + 1];
}

// Compare the original and shifted 9 x 9 patches, keeping the relative
// depth of each neighboring ray. Smooth along the ray with a triangular tap.
double support(int cols, std::span<const float> base, std::span<const float> m7,
               const GuideReading& p, double shift)
{
    double sum = 0;
    for (int r = p.row - 4; r <= p.row + 4; ++r) {
        for (int c = p.col - 4; c <= p.col + 4; ++c) {
            const int i = r * cols + c;
            const double z = std::clamp(base[i] + shift, -42., 42.);
            double local = 0;
            for (int d = -2; d <= 2; ++d)
                local += (3 - std::abs(d)) * sample(m7.data() + kDepth * i, z + (kRadius + d));
            sum += local / 9;
        }
    }
    return sum / 81;
}

// Reflected 81-sample running mean down each column, transposed so that
// the second pass averages the rows and restores the original layout.
cv::Mat1d average(const cv::Mat1d& src)
{
    cv::Mat1d out(src.cols, src.rows);
    constexpr int half = step / 2;
    for (int c = 0; c < src.cols; ++c) {
        const auto value = [&](int r) { return src(cv::borderInterpolate(r, src.rows, cv::BORDER_REFLECT), c); };
        double sum = 0;
        for (int r = -half; r <= half; ++r)
            sum += value(r);
        out(c, 0) = sum / (step + 1);
        for (int r = 1; r < src.rows; ++r) {
            sum += value(r + half) - value(r - half - 1);
            out(c, r) = sum / (step + 1);
        }
    }
    return out;
}

void smooth(cv::Mat1d& field)
{
    cv::Mat1d tmp;
    profile_detail::blurAxis(field, tmp, field.rows, field.cols, 4.);
    profile_detail::blurAxis(tmp, field, field.cols, 1, 4.);
}

// Weak support, disagreement, or local departure from the guide frame
// can increase the update scale. None can move a surface without a reading.
cv::Mat1d scales(int rows, int cols, std::span<const float> base,
                 std::span<const float> m7, std::span<const float> disagreement)
{
    cv::Mat1d z(rows, cols), risk(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        z(i) = base[i];
        const float m = static_cast<float>(sample(m7.data() + kDepth * i, z(i) + kRadius));
        const double weak = .78 * std::max(0., 1 - m / .7);
        risk(i) = 1 - (1 - weak) * (.1 + .9 * std::exp(-disagreement[i] / 9.));
    }
    cv::Mat1d shape = average(average(z));
    for (int i = 0; i < rows * cols; ++i)
        shape(i) = 1 - std::exp(-std::abs(z(i) * (z(i) - shape(i))) / 144.);
    smooth(risk);
    smooth(shape);
    for (int i = 0; i < rows * cols; ++i)
        risk(i) = 1.5 + 7.5 * std::max(risk(i), shape(i));
    return risk;
}

// Compact Wendland C2 correlation. Neighboring guides are exactly one
// radius apart, so the guide-to-guide covariance is the identity.
double kernel(cv::Point a, cv::Point b)
{
    const double d = std::sqrt(square(a.x - b.x) + square(a.y - b.y)) / step;
    return d >= 1 ? 0 : square(square(1 - d)) * (1 + 4 * d);
}

void spread(cv::Mat1d& change, cv::Point p, double coefficient)
{
    if (coefficient == 0) return;
    for (int r = std::max(0, p.y - step + 1); r < std::min(change.rows, p.y + step); ++r)
        for (int c = std::max(0, p.x - step + 1); c < std::min(change.cols, p.x + step); ++c)
            change(r, c) += coefficient * kernel(p, {c, r});
}

// Three simultaneous leave-one-out variance updates. Every observation
// retains at least the nominal 1.5-voxel noise standard deviation.
cv::Mat1d cautious(const cv::Mat1d& gram, const cv::Mat1d& residual,
                   std::span<const int> order, std::vector<double>& trust)
{
    constexpr double noise = 2.25;
    cv::Mat1d system = gram.clone();
    system.diag() += noise;
    for (int pass = 0; pass < 3; ++pass) {
        cv::Mat1d precision;
        if (!cv::invert(system, precision, cv::DECOMP_CHOLESKY))
            throw std::runtime_error("Invalid guide adjustment covariance");
        const cv::Mat1d weighted = precision * residual;
        for (int i = 0; i < gram.rows; ++i) {
            const double d = precision(i, i);
            const double innovation = weighted(i) / d;
            const double variance = 1 / d - (system(i, i) - gram(i, i)) + noise;
            if (!(variance > 0) || !std::isfinite(innovation))
                throw std::runtime_error("Invalid guide adjustment weight");
            const double extra = std::max(0., square(innovation) / 9 - variance);
            system(i, i) = gram(i, i) + (noise + extra);
            trust[order[i]] = variance / (variance + extra);
        }
    }
    cv::Mat1d beta;
    if (!cv::solve(system, residual, beta, cv::DECOMP_CHOLESKY))
        throw std::runtime_error("Cannot solve guide adjustments");
    return beta;
}

}  // namespace

void validateGuideReadings(int rows, int cols, std::span<const GuideReading> readings)
{
    if (!profile_detail::wideAxis(rows) || !profile_detail::wideAxis(cols) || readings.size() > 12)
        throw std::invalid_argument("Expected a complete guide grid and at most twelve readings");
    const auto interior = [](int i, int n) { return i >= 0 && i < n && i % step >= 8 && i % step <= step - 8; };
    std::array<bool, 8 * 8> used{};
    for (const auto& p : readings) {
        if (!interior(p.row, rows) || !interior(p.col, cols) || !(std::abs(p.depth) <= 42))
            throw std::invalid_argument("Expected cell-local indices 8..72 and signed depth in [-42,42]");
        auto& seen = used[(p.row / step) * (cols / step) + p.col / step];
        if (seen) throw std::invalid_argument("Use at most one reading per guide cell");
        seen = true;
    }
}

GuideUpdate adjustGuideDepths(int rows, int cols, std::span<const float> base,
                              std::span<const float> m7, std::span<const float> disagreement,
                              std::span<const GuideReading> readings)
{
    validateGuideReadings(rows, cols, readings);
    profile_detail::validateWideProfiles(rows, cols, m7, /*allowConstant=*/true);
    if (base.size() != std::size_t(rows * cols) || disagreement.size() != base.size())
        throw std::invalid_argument("Expected aligned depth and disagreement fields");
    for (int i = 0; i < rows * cols; ++i) {
        if (!(std::abs(base[i]) <= 42) || !std::isfinite(disagreement[i]) || disagreement[i] < 0)
            throw std::invalid_argument("Invalid guide depth or disagreement");
    }

    std::vector<cv::Point> guides;
    for (int r = 0; r < rows; r += step) {
        for (int c = 0; c < cols; c += step) {
            if (base[r * cols + c] != 0) throw std::invalid_argument("Guide depths must be zero");
            guides.emplace_back(c, r);
        }
    }
    GuideUpdate out;
    out.depth.assign(base.begin(), base.end());
    if (readings.empty()) return out;

    const int count = static_cast<int>(readings.size());
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    const auto index = [&](int i) { return readings[i].row * cols + readings[i].col; };
    std::sort(order.begin(), order.end(), [&](int a, int b) { return index(a) < index(b); });

    const cv::Mat1d scale = scales(rows, cols, base, m7, disagreement);
    std::vector<cv::Point> points;
    out.limited.resize(count);
    out.trust.resize(count);
    cv::Mat1d residual(count, 1), pins(count, static_cast<int>(guides.size())), gram(count, count);
    double lower = 0, upper = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = readings[order[i]];
        points.emplace_back(p.col, p.row);
        const double z = base[index(order[i])], delta = p.depth - z;
        const double limit = 6 + 4 * (support(cols, base, m7, p, delta) - support(cols, base, m7, p, 0));
        const double target = std::abs(delta) <= limit ? p.depth : z + std::copysign(limit, delta);
        out.limited[order[i]] = target;
        residual(i) = target - z;
        lower = std::min(lower, residual(i));
        upper = std::max(upper, residual(i));
        for (int j = 0; j < pins.cols; ++j)
            pins(i, j) = kernel(points[i], guides[j]);
        for (int j = 0; j <= i; ++j) {
            const double conditioned = kernel(points[i], points[j]) - pins.row(i).dot(pins.row(j));
            gram(i, j) = gram(j, i) = conditioned * (scale(points[i]) * scale(points[j]));
        }
    }

    cv::Mat1d coeff = cautious(gram, residual, order, out.trust);
    cv::Mat1d change(rows, cols, 0.);
    for (int i = 0; i < count; ++i) {
        coeff(i) *= scale(points[i]);
        spread(change, points[i], coeff(i));
    }
    const cv::Mat1d correction = -pins.t() * coeff;
    for (int j = 0; j < pins.cols; ++j)
        spread(change, guides[j], correction(j));

    for (int i = 0; i < rows * cols; ++i) {
        const double z = base[i] + std::clamp(change(i) * scale(i), lower, upper);
        if (!std::isfinite(z)) throw std::runtime_error("Non-finite guide adjustment");
        if (std::abs(z) > 42) ++out.clipped;
        out.depth[i] = static_cast<float>(std::clamp(z, -42., 42.));
    }
    for (const auto& p : guides)
        out.depth[p.y * cols + p.x] = 0;
    return out;
}

}  // namespace vc::snap
