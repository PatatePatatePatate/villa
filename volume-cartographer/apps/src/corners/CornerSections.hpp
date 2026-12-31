#pragma once

#include "CornerSampling.hpp"

#include <nlohmann/json.hpp>
#include <array>
#include <span>
#include <vector>

namespace vc::snap::section {

// Display-only inputs. XYZ refers to the same native array for both fits.
// No absolute positions, point IDs or filenames are exported in the packet.
struct Selection {
    int rows, cols;
    std::array<int, 2> weak;
    int peak; // flat index of the largest difference when comparing
    bool pathFirst;
    std::span<const int> edits{}; // Up to five flat indices, paired with the original phase fit.
    bool assisted = false;         // Active measurements are soft observations, not exact constraints.
};

[[nodiscard]] nlohmann::json render(const vcr::zarr::OpenedArray& ct, const Box& box,
    Window window, const Selection& view, const std::vector<float>& primary,
    const std::vector<float>& alternative);

} // namespace vc::snap::section
