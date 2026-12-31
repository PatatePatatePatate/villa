#pragma once

#include <span>
#include <vector>

namespace vc::snap
{

// Refine Blend depths using local M7 transport. Each grid axis has 81..641
// samples in steps of 80, with 89 scores per vertex in order -44 through +44.
// Blend depths are signed distances on the same natural normals, pinned to
// zero at every guide. Inputs with magnitude up to 42.002 are clipped to 42
// to accommodate projected float coordinates. Output stays in [-42,42]. The caller
// still checks reconstructed coordinates, triangle orientations and support.
[[nodiscard]] std::vector<float> fitAnchorPhase(int rows, int cols, std::span<const float> m7, std::span<const float> blend);

}  // namespace vc::snap
