#pragma once

#include <nlohmann/json_fwd.hpp>
#include <array>
#include <span>
#include <string>

namespace vcr::zarr {
struct OpenedArray;
}

namespace vc::snap::chart_detail {
struct Chart;
}

namespace vc::snap::section {

// An empty list selects the default landmarks while reviewing a fit.
void validateGuideSites(int rows, int cols, std::span<const std::array<int, 2>> sites);

struct GuideView {
    std::string name;
    std::span<const float> xyz;
};

// The first view is the saved proposal and determines all physical XY planes.
[[nodiscard]] nlohmann::json reviewGuidePatch(const vcr::zarr::OpenedArray& ct,
    int rows, int cols, std::span<const GuideView> views,
    std::span<const std::array<int, 2>> selected, std::span<const float> offsets,
    const std::array<int, 2>& weak, int disagreement);

// Ordered interior sites, with optional curved CT profiles on the
// unmodified guide chart. The projected traces follow the view order.
[[nodiscard]] nlohmann::json reviewSelectedGuidePatch(const vcr::zarr::OpenedArray& ct,
    int rows, int cols, std::span<const GuideView> views,
    std::span<const std::array<int, 2>> selected, const chart_detail::Chart* chart = nullptr);

// Native level-zero XYZ, row-major. Selected pairs are interior chart (row, column).
[[nodiscard]] nlohmann::json renderGuidePatch(const vcr::zarr::OpenedArray& ct,
    int rows, int cols, std::span<const float> xyz,
    std::span<const std::array<int, 2>> selected);

} // namespace vc::snap::section
