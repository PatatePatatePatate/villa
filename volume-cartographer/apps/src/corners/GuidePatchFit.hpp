#pragma once

#include "CornerSurface.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

namespace vc::snap {

struct GuideFitInfo {
    GuideFit fit;
    const char* name;
    const char* option;
    const char* method;
};

inline constexpr std::array guideFits{
    GuideFitInfo{GuideFit::Global, "Global", "global", "guide-patch-phase-v1"},
    GuideFitInfo{GuideFit::Joint, "Joint", "joint", "guide-patch-joint-v1"},
    GuideFitInfo{GuideFit::Guarded, "Guarded", "guarded", "guide-patch-guarded-v1"},
    GuideFitInfo{GuideFit::Blend, "Blend", "blend", "guide-patch-blend-v1"},
    GuideFitInfo{GuideFit::Anchor, "Anchor", "anchor", "guide-patch-anchor-v1"}};

inline const GuideFitInfo& guideInfo(GuideFit mode)
{
    for (const auto& entry : guideFits)
        if (entry.fit == mode) return entry;
    throw std::invalid_argument("unknown guide fit");
}

inline const GuideFitInfo& guideMethod(std::string_view method)
{
    for (const auto& entry : guideFits)
        if (entry.method == method) return entry;
    throw std::invalid_argument("expected a saved rectangular guide patch");
}

} // namespace vc::snap
