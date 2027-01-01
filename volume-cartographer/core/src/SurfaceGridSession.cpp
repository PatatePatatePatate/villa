#include "vc/core/util/SurfaceGridSession.hpp"
#include "vc/core/util/SnapSurface.hpp"
#include "LocalPin.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vc::snap {

SurfaceGridSession::SurfaceGridSession(int height, int width, int layers,
                                       std::vector<float> unaryCosts, std::vector<uint8_t> validMask,
                                       std::vector<int32_t> pins, int maxStep, float smoothWeight)
    : height_(height), width_(width), layers_(layers), step_(maxStep), smooth_(smoothWeight),
      costs_(std::move(unaryCosts)), mask_(std::move(validMask)), pins_(std::move(pins))
{
    constexpr auto maxInt = std::numeric_limits<int32_t>::max();
    if (height <= 0 || width <= 0 || layers <= 0 || height > (maxInt - 2) / layers / width ||
        maxStep < 0 || !std::isfinite(smoothWeight) || smoothWeight < 0)
        throw std::invalid_argument("Invalid surface grid dimensions or options");
    step_ = std::min(maxStep, layers - 1);
    const auto n = static_cast<std::size_t>(height) * width;
    if (costs_.size() != n * layers || mask_.size() != n || (!pins_.empty() && pins_.size() != n))
        throw std::invalid_argument("Surface grid buffer dimensions disagree");
    if (pins_.empty()) pins_.assign(n, -1);

    // Match the exact solver's scale. Bound the total capacity of finite arcs
    // crossing a feasible cut strictly below its hard-constraint capacity.
    auto magnitude = [](float v) {
        const double q = std::abs(std::round(double(v) * 10000));
        if (!std::isfinite(q) || q > std::numeric_limits<int32_t>::max() / 2)
            throw std::invalid_argument("Surface grid cost outside fixed-point range");
        return static_cast<int64_t>(q);
    };
    int64_t maxCost = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (pins_[i] < -1 || pins_[i] >= layers || (!mask_[i] && pins_[i] >= 0))
            throw std::invalid_argument("Invalid surface grid pin");
        if (!mask_[i]) continue;
        for (int k = 0; k < layers; ++k)
            maxCost = std::max(maxCost, magnitude(costs_[i * layers + k]));
    }
    const int64_t charge = 2 * (maxCost + magnitude(smooth_));
    if (charge > ((int64_t{1} << 62) - 1) / static_cast<int64_t>(costs_.size()))
        throw std::invalid_argument("Surface grid exceeds safe capacity budget");

    labels_ = solve(height, width, costs_.data(), mask_.data(), pins_.data());
    local_pin::validate(height, width, layers, step_, mask_.data(), pins_.data(), labels_);
}

std::vector<int32_t> SurfaceGridSession::solve(int height, int width, const float* costs,
                                               const uint8_t* valid, const int32_t* pins) const
{
    GridSolveOptions options;
    options.tile_size = 0;
    options.max_step_delta = step_;
    options.smooth_weight = smooth_;
    return solveOptimalSurfaceGrid(height, width, layers_, costs, valid, options, pins);
}

SurfacePinUpdate SurfaceGridSession::addPin(int row, int column, int layer,
                                            int initialRadius, int maxAttempts)
{
    const auto n = static_cast<std::size_t>(height_) * width_;
    if (row < 0 || column < 0 || row >= height_ || column >= width_ ||
        labels_.size() != n || pins_.size() != n || mask_.size() != n ||
        costs_.size() != n * layers_)
        throw std::invalid_argument("Invalid surface grid position or empty session");
    const int i = row * width_ + column;
    const auto solver = [this](int h, int w, const float* c, const uint8_t* m, const int32_t* p) {
        return solve(h, w, c, m, p);
    };
    auto update = local_pin::add(height_, width_, layers_, step_, costs_.data(), mask_.data(),
                                 pins_.data(), labels_.data(), i, layer, initialRadius,
                                 maxAttempts, solver);
    // No state is committed until both the solution and the certificate exist.
    labels_.swap(update.labels);
    pins_[i] = layer;
    return {update.attempts, update.lastArea, update.changed, update.full};
}

} // namespace vc::snap
