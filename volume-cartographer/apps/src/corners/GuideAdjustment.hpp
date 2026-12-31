#pragma once

#include <span>
#include <vector>

namespace vc::snap
{

struct GuideReading {
    int row, col;
    double depth;  // absolute signed depth in [-42,42] along the original guide-chart normal
};

struct GuideUpdate {
    std::vector<float> depth;
    std::vector<double> limited;  // capped targets in input order, before joint fitting
    std::vector<double> trust;    // robust weights in [0,1] in input order
    int clipped = 0;              // vertices that needed clipping to [-42,42]
};

// Check the cell and range constraints before loading a profile stack.
void validateGuideReadings(int rows, int cols, std::span<const GuideReading> readings);

// Fit up to 12 readings simultaneously relative to the original row-major
// grid. Each dense axis has 81..641 samples in steps of 80, with exact zero
// depths at all guides. Supply 89 normalized M7 values (-44..44) per vertex
// and one absolute Global vs Guarded normal displacement per vertex.
// Omit skipped readings. Use at most one per cell, 8..72 on each local axis.
// The caller must validate the reconstructed XYZ and both triangle splits.
[[nodiscard]] GuideUpdate adjustGuideDepths(int rows, int cols, std::span<const float> base,
                                            std::span<const float> m7, std::span<const float> disagreement,
                                            std::span<const GuideReading> readings);

}  // namespace vc::snap
