#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::snap
{

struct JoinQuality {
    int flaggedPrimary = 0, flaggedOther = 0;
    int invalidSeamTurns = 0, invalidBandTurns = 0;
    int bandOver10 = 0;
    std::optional<double> bandP95, bandMaximum;  // Degrees, empty without valid turns.
};

struct JoinResult {
    std::vector<float> xyz;
    bool fallback = false;  // True selects the arithmetic mean for the entire chart.
    JoinQuality candidate, baseline;
    std::vector<std::string> fallbackReasons;
    // Counts describe the chosen output and are zero on fallback.
    int isolatedReplacements = 0;
    std::array<int, 2> pitchLimits{};  // Row then column, column then row.

    [[nodiscard]] JoinQuality selected() const noexcept { return fallback ? baseline : candidate; }
};

// Each guide axis has 2..9 points. Cells are [guideRows-1, guideCols-1, 81, 81, 3]
// in row-major XYZ order, finite in one common voxel frame. Shared corner pins
// must match exactly. Output is [80*(guideRows-1)+1, 80*(guideCols-1)+1, 3].
// This compares geometry only. Neither choice guarantees a valid papyrus layer.
[[nodiscard]] JoinResult joinGuideCells(int guideRows, int guideCols, std::span<const float> cells);

}  // namespace vc::snap
