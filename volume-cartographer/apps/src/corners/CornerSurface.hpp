#pragma once

#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>
#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace vc::snap {

using CornerCoordinates = std::array<std::array<double, 3>, 4>;

// The four vertices must be in row-major order, expressed in native XYZ
// voxels of the supplied level-zero M7 array. A fit is always unreviewed.
struct CornerOptions {
    std::string volumeUuid;
    std::optional<int> rows;
    std::optional<int> cols;
    bool allowSparse = false;
};

// Select the physical level zero of a local pyramid or a standalone array.
// The caller is responsible for registration when the source lacks metadata.
[[nodiscard]] std::shared_ptr<vcr::zarr::OpenedArray> openCornerVolume(
    const std::filesystem::path& path, const std::string& volumeUuid);

[[nodiscard]] vcr::tifxyz::Surface surfaceFromCorners(
    const CornerCoordinates& corners, const vcr::zarr::OpenedArray& m7, const CornerOptions& options);

} // namespace vc::snap
