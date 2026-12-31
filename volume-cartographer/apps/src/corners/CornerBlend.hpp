#pragma once

#include <span>
#include <vector>

namespace vc::snap
{

// Dense dimensions are 81..641 in steps of 80, independently on each axis.
// All four XYZ arrays are interleaved triplets on this grid. The global and
// guarded charts must share the natural guide positions after float rounding.
// jointOffsets are signed depths along the supplied unit normals in [-42,42]
// and zero at guides. Returns one float per vertex under the same constraints.
[[nodiscard]] std::vector<float> blendGuidePatch(
    int rows,
    int cols,
    std::span<const float> naturalXYZ,
    std::span<const float> normals,
    std::span<const float> globalXYZ,
    std::span<const float> guardedXYZ,
    std::span<const float> jointOffsets);

// Preserve an unrounded natural frame if the caller has one.
[[nodiscard]] std::vector<float> blendGuidePatch(
    int rows,
    int cols,
    std::span<const double> naturalXYZ,
    std::span<const double> normals,
    std::span<const float> globalXYZ,
    std::span<const float> guardedXYZ,
    std::span<const float> jointOffsets);

}  // namespace vc::snap
