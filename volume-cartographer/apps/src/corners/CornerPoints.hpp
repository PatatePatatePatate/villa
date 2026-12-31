#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::snap {

// Four VC3D point IDs or collection/point pairs in chart row order.
// Returns XYZ in level-zero voxels of the named volume. An explicit source
// scale supplies missing metadata and must agree with any declared scale.
[[nodiscard]] std::array<std::array<double, 3>, 4> loadCornerPoints(
    const std::filesystem::path& input, const std::array<std::string, 4>& ids,
    const std::string& volumeUuid, std::optional<double> sourceScale);

// Same ID and coordinate rules, with a 3 × 3 chart in row-major order.
// The caller selects the orientation. Entry 3 * row + column is never reordered.
[[nodiscard]] std::array<std::array<double, 3>, 9> loadGuidePoints(
    const std::filesystem::path& input, const std::array<std::string, 9>& ids,
    const std::string& volumeUuid, std::optional<double> sourceScale);

// Dynamic grids use the same point/frame checks. The caller validates the
// requested row and column counts before addressing the returned positions.
[[nodiscard]] std::vector<std::array<double, 3>> loadPatchPoints(
    const std::filesystem::path& input, std::span<const std::string> ids,
    const std::string& volumeUuid, std::optional<double> sourceScale);

} // namespace vc::snap
