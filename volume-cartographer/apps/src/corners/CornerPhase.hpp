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

// Fit one 161 x 161 grid with the same profile layout as fitCornerPhase.
// The nine guide vertices at rows and columns {0, 80, 160} stay at zero.
// Throws std::invalid_argument on other sizes or invalid prediction scores.
[[nodiscard]] std::vector<float> fitGuidePhase(int rows, int cols, std::span<const float> profiles);

// One global phase fit with the nine-guide regularization and exact zero
// offsets at all vertices whose row and column are multiples of 80. Each
// axis independently accepts 81..641 samples in steps of 80. Same input
// layout, range checks and row-major return format as fitCornerPhase.
[[nodiscard]] std::vector<float> fitWidePhase(int rows, int cols, std::span<const float> profiles);

// Joint guide paths on the fitWidePhase lattice. Propagate from the four
// guides of each cell, then reconcile the motion on the entire chart.
// Same input, guide constraints, limits and failure rules as fitWidePhase.
[[nodiscard]] std::vector<float> fitWidePathPhase(int rows, int cols, std::span<const float> profiles);

// Optional path correction for an 81 x 81 or 161 x 161 grid. Uses the
// fitCornerPhase profile layout and base settings for both sizes. All four
// or nine vertices with row and column divisible by 80 stay at zero.
// Throws std::invalid_argument on other sizes or invalid prediction scores.
[[nodiscard]] std::vector<float> fitPathPhase(int rows, int cols, std::span<const float> profiles);

} // namespace vc::snap
