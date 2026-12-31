#pragma once

#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::snap {

using CornerCoordinates = std::array<std::array<double, 3>, 4>;
using GuideCoordinates = std::array<std::array<double, 3>, 9>;

enum class GuideFit { Global, Joint, Guarded, Blend, Anchor, Adjusted };

// The four vertices must be in row-major order, expressed in native XYZ
// voxels of the supplied level-zero M7 array. A fit is always unreviewed.
struct CornerOptions {
    std::string volumeUuid;
    std::optional<int> rows;
    std::optional<int> cols;
    bool allowSparse = false;
    bool pathConsensus = false; // Save the path-corrected field instead of phase.
    bool comparePaths = false;  // Also inspect the other estimator on the same samples.
    bool sections = false;      // Local XY slices and flattened CT in the same window.
    bool editable = false;      // An 81 x 81 four-corner CT review for depth corrections.
    bool assisted = false;      // Also allow noisy observations. The active receipt selects the method.
    bool confirmLargeShift = false;
    std::optional<nlohmann::json> corrections; // Complete set, relative to the original phase fit.
    std::vector<std::array<int, 2>> sectionAt; // Guide patch only. Zero-based interior row, column.
    GuideFit guideFit = GuideFit::Global;
    // Global and Joint compare with each other. Cell-based fits show four estimates.
    bool compareGuides = false;
    bool keepFits = false; // Also materialize comparison meshes for later CT inspection.
};

struct CornerVolume {
    std::shared_ptr<vcr::zarr::OpenedArray> array;
    std::optional<std::array<double, 3>> spacingUm;

    void validateSpacing(const CornerVolume* reference = nullptr) const;
};

// Select level zero and check known physical voxel sizes against the reference.
// The caller is responsible for registration when the source lacks metadata.
// Share a cache only for inputs that stay immutable throughout its lifetime.
[[nodiscard]] CornerVolume openCornerVolume(
    const std::filesystem::path& path, const std::string& volumeUuid, const CornerVolume* reference = nullptr,
    std::shared_ptr<vcr::MemoryCache> cache = nullptr);

// Optional local review data. Only the M7 profiles enter the optimizer.
// A corner or nine-guide review stores 89 display values per vertex at
// offsets -44 through +44. A rectangular guide patch stores only sections.
struct CornerInspection {
    std::vector<float> offsets;
    std::vector<std::uint8_t> m7;
    std::vector<std::uint8_t> ct;
    std::vector<float> alternativeOffsets; // Optional overlay only, never a second output.
    std::vector<vcr::tifxyz::Surface> otherFits; // Extra meshes only for --keep-fits.
    nlohmann::json sections; // Null unless requested. The writer attaches the new surface UUID.
    nlohmann::json editing;  // Original offsets and the complete active correction list, if editable.
};

[[nodiscard]] vcr::tifxyz::Surface surfaceFromCorners(
    const CornerCoordinates& corners, const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection = nullptr, const vcr::zarr::OpenedArray* ct = nullptr);

// Nine guide vertices in row-major order. Fits the whole 161 x 161 chart
// with all nine guides locked, including the center and the four edge midpoints.
[[nodiscard]] vcr::tifxyz::Surface surfaceFromGuides(
    const GuideCoordinates& guides, const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection = nullptr, const vcr::zarr::OpenedArray* ct = nullptr);

// One surface through a rectangular grid. Guide positions are
// row-major and each consecutive pair spans 80 intervals in the output.
// By default this uses the global phase objective even for a 2 x 2 grid.
// Reviewing a guide patch requires sections and a registered CT.
[[nodiscard]] vcr::tifxyz::Surface surfaceFromGuidePatch(
    std::span<const std::array<double, 3>> guides, int guideRows, int guideCols,
    const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection = nullptr, const vcr::zarr::OpenedArray* ct = nullptr);

} // namespace vc::snap
