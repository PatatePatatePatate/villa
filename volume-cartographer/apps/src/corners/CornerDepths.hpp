#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace vc::snap {

// A zero-based chart vertex and an absolute signed depth along its original
// scaffold normal, in native voxels. Point names belong to the caller.
struct DepthClick {
    int row;
    int col;
    double depth;
};

namespace depth_detail {
using Column = std::array<double, 9>;
using Matrix = std::array<Column, 9>;

// Solve the small positive definite system without smoothing the constraints.
// Include all four corner observations in the same solve as the interior ones.
inline Column coefficients(Matrix a, int n, Column rhs, double* logDet = nullptr)
{
    double norm = 0;
    for (int i = 0; i < n; ++i) {
        double sum = 0;
        for (int j = 0; j < n; ++j) sum += std::abs(a[i][j]);
        norm = std::max(norm, sum);
        // Cholesky factor in the lower triangle.
        for (int j = 0; j <= i; ++j) {
            double v = a[i][j];
            for (int k = 0; k < j; ++k) v -= a[i][k] * a[j][k];
            if (i == j && !(v > 0)) throw std::invalid_argument("singular depth constraints");
            a[i][j] = i == j ? std::sqrt(v) : v / a[j][j];
        }
    }
    const auto solve = [&](Column b) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) b[i] -= a[i][j] * b[j];
            b[i] /= a[i][i];
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j) b[i] -= a[j][i] * b[j];
            b[i] /= a[i][i];
        }
        return b;
    };

    // For this symmetric matrix the largest absolute column sum is also its
    // infinity norm. Reject unstable layouts even if today's residual is zero.
    for (int i = 0; i < n; ++i) {
        Column unit{};
        unit[i] = 1;
        double sum = 0;
        for (double value : solve(unit)) sum += std::abs(value);
        if (!(norm * sum <= 1e8)) throw std::invalid_argument("ill-conditioned depth constraints");
    }
    if (logDet) {
        *logDet = 0;
        for (int i = 0; i < n; ++i) *logDet += 2 * std::log(a[i][i]);
    }
    return solve(rhs);
}

inline constexpr std::array<DepthClick, 4> corners{{{0, 0, 0}, {0, 80, 0}, {80, 0, 0}, {80, 80, 0}}};
inline int index(const DepthClick& p) { return p.row * 81 + p.col; }

// Sort indices so both estimators use canonical arithmetic while per-click
// diagnostics can be mapped back to the caller's order.
inline std::vector<int> orderedClicks(std::span<const float> original, std::span<const DepthClick> clicks)
{
    if (original.size() != 81 * 81 || clicks.size() > 5)
        throw std::invalid_argument("expected an 81 x 81 chart and at most five clicks");
    for (float v : original)
        if (!(std::abs(v) <= 42)) throw std::invalid_argument("invalid original depth");
    for (const auto& p : corners)
        if (original[index(p)] != 0) throw std::invalid_argument("original corner depth must be zero");

    std::vector<int> order;
    for (const auto& p : clicks) {
        if (p.row < 16 || p.row > 64 || p.col < 16 || p.col > 64)
            throw std::invalid_argument("expected row and column in [16,64]");
        if (!(std::abs(p.depth) <= 42 && std::trunc(4 * p.depth) == 4 * p.depth))
            throw std::invalid_argument("expected quarter-voxel depth in [-42,42]");
        order.push_back(static_cast<int>(order.size()));
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return index(clicks[a]) < index(clicks[b]); });
    for (std::size_t i = 1; i < order.size(); ++i)
        if (index(clicks[order[i]]) == index(clicks[order[i - 1]]))
            throw std::invalid_argument("duplicate depth click");
    return order;
}
} // namespace depth_detail

// Always supply the ORIGINAL 81 x 81 row-major float offsets (zero corners)
// and the complete active set of 0..5 clicks. All four guides remain fixed.
// Throws std::invalid_argument for bad inputs, unstable interpolation or a
// depth outside [-42,42]. The caller checks the resulting XYZ faces.
[[nodiscard]] inline std::vector<float> applyDepthClicks(
    std::span<const float> original, std::span<const DepthClick> clicks)
{
    using depth_detail::index;
    constexpr int side = 81;
    const auto order = depth_detail::orderedClicks(original, clicks);
    if (order.empty()) return {original.begin(), original.end()};
    std::array<DepthClick, 9> pins{};
    std::copy(depth_detail::corners.begin(), depth_detail::corners.end(), pins.begin());
    int n = 4;
    for (int i : order) pins[n++] = clicks[i];

    const auto kernel = [](int r, int c, const DepthClick& p) {
        const int dr = r - p.row, dc = c - p.col;
        return std::exp(-(dr * dr + dc * dc) / (2.0 * 16 * 16));
    };
    depth_detail::Matrix gram{};
    depth_detail::Column delta{};
    for (int i = 0; i < n; ++i) {
        delta[i] = pins[i].depth - original[index(pins[i])];
        for (int j = 0; j < n; ++j) gram[i][j] = kernel(pins[i].row, pins[i].col, pins[j]);
    }
    const auto weights = depth_detail::coefficients(gram, n, delta);
    std::vector<float> out(original.begin(), original.end());
    if (std::all_of(delta.begin(), delta.end(), [](double v) { return v == 0; })) return out;
    for (int k = 0; k < side * side; ++k) {
        double value = original[k];
        int pin = -1;
        for (int i = 0; i < n; ++i) {
            value += weights[i] * kernel(k / side, k % side, pins[i]);
            if (k == index(pins[i])) pin = i;
        }
        if (pin >= 0) {
            if (!(std::abs(value - pins[pin].depth) <= 1e-6))
                throw std::invalid_argument("depth constraint residual exceeds tolerance");
            value = pins[pin].depth;
        }
        if (!(std::abs(value) <= 42)) throw std::invalid_argument("depth interpolation exceeds search range");
        out[k] = static_cast<float>(value);
    }
    return out;
}

} // namespace vc::snap
