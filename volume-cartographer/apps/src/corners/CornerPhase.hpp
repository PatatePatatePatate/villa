#pragma once

#include <span>
#include <vector>

namespace vc::snap {

// Fit signed normal offsets to four fixed corners of a regular sampling grid.
// The input index is (row * cols + col) * 89 + depth + 44, for depth in
// [-44,44] native voxels and a nominal lateral pitch of two voxels.
// Returns rows * cols offsets in [-42,42] with all four corners exactly zero.
// Throws std::invalid_argument for a dimension outside [21,181], a size
// mismatch, nonfinite/out-of-range scores or a constant prediction field.
[[nodiscard]] std::vector<float> fitCornerPhase(int rows, int cols, std::span<const float> profiles);

} // namespace vc::snap
