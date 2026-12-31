#pragma once

#include "CornerSurface.hpp"

#include <nlohmann/json.hpp>
#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace vc::snap::section {

// A review of previously saved meshes. The first mesh sets the common
// physical slices and binds an optional list from the offline inspector.
[[nodiscard]] nlohmann::json resliceGuidePatches(
    std::span<const std::string> paths, const CornerVolume& ct, const std::string& volumeUuid,
    std::span<const std::array<int, 2>> sites, const std::optional<std::filesystem::path>& request,
    bool transects = false);

} // namespace vc::snap::section
