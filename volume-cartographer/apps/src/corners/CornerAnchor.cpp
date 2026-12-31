#include "CornerAnchor.hpp"
#include "CornerGrid.hpp"
#include "CornerProfiles.hpp"
#include "PinnedGrid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vc::snap
{
namespace
{

using profile_detail::blurAxis;
using profile_detail::kDepth;
using profile_detail::kRadius;
using profile_detail::square;
constexpr int step = guide_detail::step;
constexpr double screen = .00035;

// Estimate the translation carrying one cumulative profile into the next.
// A broad window also allows a linear stretch in depth. Estimate reliability
// from the residual before clipping the velocity.
struct Motion {
    float shift, reliability;
};

template <bool Stretch>
Motion measure(const float* density, const float* change, float center)
{
    constexpr float width = Stretch ? 22.f : 8.f;
    float power = 0, target = 0, g = 0, h = 0, e = 0;
    std::array<float, kDepth> position, weight;
    for (int d = 0; d < kDepth; ++d) {
        const float r = (d - kRadius - center) / width;
        const float w = std::exp(-.5f * square(r));
        position[d] = r;
        weight[d] = w;
        const float a = w * density[d] * density[d];
        const float b = -w * density[d] * change[d];
        power += a;
        target += b;
        if constexpr (Stretch) {
            g += a * r;
            h += a * r * r;
            e += b * r;
        }
    }
    float shift, slope = 0;
    if constexpr (Stretch) {
        h = h + .18f * power + .008f;
        shift = (target - g * e / h) / (power - g * g / h + .006f);
        slope = (e - shift * g) / h;
    } else {
        shift = target / (power + .004f);
    }
    float error = 0;
    for (int d = 0; d < kDepth; ++d) {
        const float velocity = Stretch ? shift + position[d] * slope : shift;
        const float residual = change[d] + density[d] * velocity;
        error += weight[d] * residual * residual;
    }
    error /= power + .005f;
    return {std::clamp(shift, -3.f, 3.f), (power / (power + .065f)) / (1.f + error / .9f)};
}

struct Edges {
    cv::Mat1f shift, confidence;
    Edges(int rows, int cols) : shift(rows, cols), confidence(rows, cols) {}

    void set(int r, int c, Motion motion)
    {
        shift(r, c) = motion.shift;
        confidence(r, c) = motion.reliability;
    }
};

struct Band {
    Edges vertical, horizontal;
    Band(int rows, int cols) : vertical(rows - 1, cols), horizontal(rows, cols - 1) {}
};

// Keep only a row strip, its next neighbor and enough halo for smoothing.
// Integrate the smoothed signal before removing its low-frequency component.
void measureEdges(int rows, int cols, std::span<const float> m7, const std::vector<float>& depth, Band& near, Band& broad, cv::Mat1f& support)
{
    constexpr int strip = 16, halo = 4;
    for (int start = 0; start < rows; start += strip) {
        const int end = std::min(start + strip, rows);
        const int first = std::max(0, start - halo), last = std::min(rows, end + 1 + halo);
        cv::Mat1f block((last - first) * cols, kDepth);
        std::copy_n(m7.data() + first * cols * kDepth, block.total(), block[0]);
        const auto smooth = profile_detail::smooth(block, last - first, cols, .85, 1.);
        const cv::Mat1f raw = smooth.rowRange((start - first) * cols, (std::min(end + 1, rows) - first) * cols);
        cv::Mat1f density, integral(raw.size()), low;
        blurAxis(raw, density, kDepth, 1, 3.8);
        cv::subtract(raw, density, density);
        for (int i = 0; i < raw.rows; ++i) {
            integral(i, 0) = 0;
            for (int d = 1; d < kDepth; ++d)
                integral(i, d) = integral(i, d - 1) + .5f * (raw(i, d) + raw(i, d - 1));
        }
        blurAxis(integral, low, kDepth, 1, 3.8);
        cv::subtract(integral, low, integral);

        for (int r = start; r < end; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int i = (r - start) * cols + c, j = r * cols + c;
                const float z = kRadius + depth[j];
                const int d = static_cast<int>(z);
                support(r, c) = raw(i, d) + (z - d) * (raw(i, d + 1) - raw(i, d));
                const auto edge = [&](int stride, Edges& local, Edges& wide) {
                    const float center = .5f * (depth[j] + depth[j + stride]);
                    std::array<float, kDepth> rho, change;
                    for (int k = 0; k < kDepth; ++k) {
                        rho[k] = .5f * (density(i, k) + density(i + stride, k));
                        change[k] = integral(i + stride, k) - integral(i, k);
                    }
                    local.set(r, c, measure<false>(rho.data(), change.data(), center));
                    wide.set(r, c, measure<true>(rho.data(), change.data(), center));
                };
                if (r + 1 < rows)
                    edge(cols, near.vertical, broad.vertical);
                if (c + 1 < cols)
                    edge(1, near.horizontal, broad.horizontal);
            }
        }
    }
}

cv::Mat1f reflect(const cv::Mat1f& field, double sigma)
{
    cv::Mat1f tmp, result;
    blurAxis(field, tmp, field.rows, field.cols, sigma, true);
    blurAxis(tmp, result, field.cols, 1, sigma, true);
    return result;
}

// Integrate each band freely before removing its smooth guide discrepancy.
// Reweight disagreeing slopes four times around the previous solution.
cv::Mat1f integrate(const PinnedGrid& grid, const std::vector<float>& depth, Band& band)
{
    for (auto* e : {&band.vertical, &band.horizontal}) {
        const cv::Mat1f weight = e->confidence + .03f;
        const auto numerator = reflect(e->shift.mul(weight), .85);
        cv::divide(numerator, reflect(weight, .85), e->shift);
        e->confidence = reflect(e->confidence, .85);
    }
    const int rows = band.horizontal.shift.rows, cols = band.vertical.shift.cols;
    cv::Mat1d rhs(rows, cols);
    cv::Mat1f z;
    for (int pass = 0; pass <= 4; ++pass) {
        for (int i = 0; i < rows * cols; ++i)
            rhs(i) = screen * depth[i];
        const auto add = [&](const Edges& e, int stride) {
            for (int r = e.shift.rows - 1; r >= 0; --r) {
                for (int c = e.shift.cols - 1; c >= 0; --c) {
                    const int i = r * cols + c;
                    float v = e.shift(r, c);
                    if (pass) {
                        const float fitted = z(i + stride) - z(i);
                        const float error = v - fitted;
                        const float w = (.17f + .83f * e.confidence(r, c)) / std::hypot(1.f, error / .36f);
                        v = fitted + w * error;
                    }
                    rhs(i) -= v;
                    rhs(i + stride) += v;
                }
            }
        };
        add(band.vertical, cols);
        add(band.horizontal, 1);
        grid.solveFree(rhs).convertTo(z, CV_32F);
    }
    return z;
}

// Interpolate the two sets of signed guide residuals together. Subtract
// each before mixing, to avoid a localized point load on either field.
cv::Mat1d correctionRhs(const cv::Mat1f& near, const cv::Mat1f& broad, const cv::Mat1f& support, const std::vector<float>& depth)
{
    constexpr int maxGuides = 9;
    const int nr = near.rows / step + 1, nc = near.cols / step + 1;
    const guide_detail::Basis<maxGuides> y(nr), x(nc);
    std::array<guide_detail::Point, maxGuides * maxGuides> guides;
    for (int i = 0; i < nr; ++i)
        for (int j = 0; j < nc; ++j)
            guides[i * nc + j] = {near(i * step, j * step), broad(i * step, j * step), 0};
    cv::Mat1d rhs(near.size());
    for (int r = 0; r < near.rows; ++r) {
        std::array<guide_detail::Point, maxGuides> line;
        for (int j = 0; j < nc; ++j)
            line[j] = y.blend(r, guides.data() + j, nr, nc);
        for (int c = 0; c < near.cols; ++c) {
            const auto v = x.blend(c, line.data(), nc, 1);
            const float local = near(r, c) - static_cast<float>(v[0]);
            const float wide = broad(r, c) - static_cast<float>(v[1]);
            const float s = square(support(r, c));
            const float share = s / (s + .1764f);
            const float fused = wide + share * (local - wide);
            const float goal = .55f * std::clamp(fused - depth[r * near.cols + c], -18.f, 18.f);
            rhs(r, c) = (r % step || c % step) ? .18f * goal : 0.;
        }
    }
    return rhs;
}

}  // namespace

std::vector<float> fitAnchorPhase(int rows, int cols, std::span<const float> m7, std::span<const float> blend)
{
    profile_detail::validateWideProfiles(rows, cols, m7);
    if (blend.size() != static_cast<std::size_t>(rows * cols))
        throw std::invalid_argument("expected one Blend depth per vertex");
    std::vector<float> depth(blend.size());
    for (int i = 0; i < rows * cols; ++i) {
        const bool pin = (i / cols) % step == 0 && (i % cols) % step == 0;
        // Allow sub-voxel rounding from a projected float32 XYZ input.
        if (!(std::abs(blend[i]) <= 42.002f) || (pin && blend[i] != 0))
            throw std::invalid_argument("expected bounded finite Blend depths with exact guide zeros");
        depth[i] = std::clamp(blend[i], -42.f, 42.f);
    }
    const int nr = rows / step + 1, nc = cols / step + 1;
    cv::Mat1d rhs;
    {
        Band near(rows, cols), broad(rows, cols);
        cv::Mat1f support(rows, cols);
        measureEdges(rows, cols, m7, depth, near, broad, support);
        const PinnedGrid grid(rows, cols, nr, nc, 3.5, screen);
        const auto local = integrate(grid, depth, near);
        const auto wide = integrate(grid, depth, broad);
        rhs = correctionRhs(local, wide, reflect(support, 7.), depth);
    }
    const PinnedGrid correction(rows, cols, nr, nc, 1.5, .18);
    const auto delta = correction.solvePrecise(rhs);
    for (int i = 0; i < rows * cols; ++i)
        depth[i] = static_cast<float>(std::clamp(depth[i] + delta(i), -42., 42.));
    return depth;
}

}  // namespace vc::snap
