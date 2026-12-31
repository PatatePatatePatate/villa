#pragma once

#include "CornerDepths.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vc::snap {

struct AssistedResult {
    std::vector<float> offsets;
    std::vector<double> suspicious; // Posterior weight of the noisy component, in input order.
    int clipped = 0; // Vertices strictly outside [-42,42] before clipping and float conversion.
};

namespace assisted_detail {
using depth_detail::Column;
using depth_detail::Matrix;
using depth_detail::index;
constexpr int side = 81, count = side * side;

// Interpolate the displayed M7 bytes at the ORIGINAL fit. Smooth missing
// support with a separable sigma-9 Gaussian, truncated at four sigma.
// Half-sample reflection repeats the border sample once at each edge.
inline std::vector<double> deviations(std::span<const float> base, std::span<const std::uint8_t> m7)
{
    std::vector<double> gap(count), tmp(count);
    for (int i = 0; i < count; ++i) {
        const double z = double(base[i]) + 44;
        const int d = static_cast<int>(z), k = i * 89 + d;
        const double f = z - d;
        gap[i] = 1 - ((1 - f) * (m7[k] / 255.) + f * (m7[k + 1] / 255.));
    }
    constexpr int radius = 36;
    std::array<double, radius + 1> w{};
    double sum = 0;
    for (int i = 0; i <= radius; ++i) {
        w[i] = std::exp(-.5 * i * i / (9. * 9.));
        sum += i == 0 ? w[i] : 2 * w[i];
    }
    for (double& v : w) v /= sum;
    for (int step : {side, 1}) {
        for (int i = 0; i < count; ++i) {
            const int pos = i / step % side;
            const auto at = [&](int j) {
                if (j < 0) j = -j - 1;
                if (j >= side) j = 2 * side - j - 1;
                return gap[i + (j - pos) * step];
            };
            double v = w[0] * gap[i];
            for (int j = radius; j > 0; --j) v += w[j] * (at(pos - j) + at(pos + j));
            tmp[i] = v;
        }
        gap.swap(tmp);
    }
    const double loss = std::clamp(std::accumulate(gap.begin(), gap.end(), 0.) / count, 0., 1.);
    for (double& v : gap) v = .82 + 7 * (.9 * loss + .1 * v);
    return gap;
}

// Condition each spatial scale on the four zero corrections separately.
// Only the columns corresponding to actual observations are needed.
inline std::vector<Column> fields(std::span<const int> pins, std::span<const double> sigma)
{
    std::vector<Column> result(count);
    for (const auto& [width, share] : {std::pair{22., 1. - .13}, std::pair{11., .13}}) {
        const auto kernel = [width](int a, int b) {
            const int r = a / side - b / side, c = a % side - b % side;
            return std::exp(-.5 * (r * r + c * c) / (width * width));
        };
        const auto basis = [&](int i) {
            Column k{};
            for (int j = 0; j < 4; ++j) k[j] = kernel(i, index(depth_detail::corners[j]));
            return k;
        };
        Matrix gram{}, proj{};
        for (int i = 0; i < 4; ++i) gram[i] = basis(index(depth_detail::corners[i]));
        for (std::size_t j = 0; j < pins.size(); ++j)
            proj[j] = depth_detail::coefficients(gram, 4, basis(pins[j]));
        for (int i = 0; i < count; ++i) {
            const auto k = basis(i);
            for (std::size_t j = 0; j < pins.size(); ++j) {
                const double removed = std::inner_product(k.begin(), k.begin() + 4, proj[j].begin(), 0.);
                result[i][j] += share * (kernel(i, pins[j]) - removed);
            }
        }
    }
    for (int i = 0; i < count; ++i)
        for (std::size_t j = 0; j < pins.size(); ++j)
            result[i][j] *= sigma[i] * sigma[pins[j]];
    for (const auto& p : depth_detail::corners) result[index(p)] = {};
    return result;
}

struct Posterior {
    Column mean{}, suspicious{};
};

// Marginalize all three field scales and all 2^n subsets of noisy clicks.
// The common (1 - contamination)^n factor cancels in the normalization.
inline Posterior posterior(const Matrix& gram, const Column& y, int n)
{
    constexpr double noise = 2. + 1. / 192.; // Includes quarter-voxel rounding variance.
    const double logOdds = std::log(.05 / .95);
    struct Component { unsigned mask; double logWeight; Column coeff; };
    std::vector<Component> mixture;
    mixture.reserve(3u << n);
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& [scale, prior] : {std::pair{.55, .55}, std::pair{1.2, .37}, std::pair{3.8, .08}}) {
        const double variance = scale * scale;
        for (unsigned mask = 0; mask < (1u << n); ++mask) {
            Matrix a{};
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) a[i][j] = variance * gram[i][j];
                a[i][i] += (mask & (1u << i)) ? 100. : noise;
            }
            double logDet = 0;
            auto coeff = depth_detail::coefficients(a, n, y, &logDet);
            const double quad = std::inner_product(coeff.begin(), coeff.begin() + n, y.begin(), 0.);
            const double logWeight = std::log(prior) + std::popcount(mask) * logOdds - .5 * (logDet + quad);
            for (int i = 0; i < n; ++i) coeff[i] *= variance;
            mixture.push_back({mask, logWeight, coeff});
            best = std::max(best, logWeight);
        }
    }
    Posterior out;
    double sum = 0;
    for (const auto& part : mixture) {
        const double w = std::exp(part.logWeight - best);
        sum += w;
        for (int i = 0; i < n; ++i) {
            out.mean[i] += w * part.coeff[i];
            if (part.mask & (1u << i)) out.suspicious[i] += w;
        }
    }
    if (!(sum > 0)) throw std::invalid_argument("invalid depth posterior");
    for (int i = 0; i < n; ++i) {
        out.mean[i] /= sum;
        out.suspicious[i] /= sum;
    }
    return out;
}
} // namespace assisted_detail

// Always supply the original 81 x 81 phase offsets and their 89 displayed
// M7 bytes per vertex, with depth running from -44 to +44. Interior clicks
// are noisy absolute observations. Only the four corners are hard pins.
// Callers must still validate reconstructed XYZ faces and inspect the CT.
[[nodiscard]] inline AssistedResult estimateDepthClicks(
    std::span<const float> original, std::span<const std::uint8_t> m7, std::span<const DepthClick> clicks)
{
    using namespace assisted_detail;
    if (m7.size() != count * 89) throw std::invalid_argument("expected an 81 x 81 x 89 M7 byte stack");
    const auto order = depth_detail::orderedClicks(original, clicks);
    AssistedResult out{{original.begin(), original.end()}, std::vector<double>(order.size()), 0};
    if (order.empty()) return out;
    std::vector<int> pins;
    Column residual{};
    for (int j : order) {
        const int i = index(clicks[j]);
        residual[pins.size()] = clicks[j].depth - original[i];
        pins.push_back(i);
    }
    const auto k = fields(pins, deviations(original, m7));
    Matrix gram{};
    for (std::size_t j = 0; j < pins.size(); ++j) gram[j] = k[pins[j]];
    const auto post = posterior(gram, residual, static_cast<int>(pins.size()));
    for (std::size_t j = 0; j < order.size(); ++j) out.suspicious[order[j]] = post.suspicious[j];
    for (int i = 0; i < count; ++i) {
        const double delta = std::inner_product(k[i].begin(), k[i].begin() + pins.size(), post.mean.begin(), 0.);
        const double value = original[i] + delta;
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite assisted depth");
        if (std::abs(value) > 42) ++out.clipped;
        out.offsets[i] = static_cast<float>(std::clamp(value, -42., 42.));
    }
    return out;
}

} // namespace vc::snap
