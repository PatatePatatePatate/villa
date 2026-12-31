#pragma once

#include "CornerReview.hpp"
#include "CornerSurface.hpp"

#include <nlohmann/json.hpp>
#include <array>
#include <span>
#include <string>
#include <vector>

namespace vc::snap {
struct GuideCorrection;
}

// Shared implementation for the corner, nine-guide and rectangular fitters.
namespace vc::snap::chart_detail {

using Anchors = std::span<const std::array<double, 3>>;
using Volume = vcr::zarr::OpenedArray;
constexpr int radius = 44;
constexpr int layers = 2 * radius + 1;
constexpr int pitch = 2;

struct Chart {
    int rows, cols;
    std::vector<float> xyz, normals;
    int guideRows = 2, guideCols = 2;
    bool wide = false;
};

struct Report {
    std::array<int, 2> weakCell;
    std::vector<std::string> flags;
    nlohmann::json metrics;
};

Chart guidePatch(Anchors guides, int nr, int nc, const CornerOptions& options);
std::vector<float> sampleM7(const Chart& chart, const Volume& m7, bool allowSparse, bool centerOnly = false);
std::vector<float> displace(const Chart& chart, std::span<const float> offsets);
void checkGuides(const Chart& chart, Anchors anchors, const std::vector<float>& xyz);
double checkFaces(const Chart& chart, const std::vector<float>& xyz);
Report normalReport(const Chart& chart, std::span<const float> stack,
                    std::span<const float> offsets, double cosine);
vcr::tifxyz::Metadata metadata(const CornerOptions& options, const Chart& chart,
                              std::string method, Report report);

vcr::tifxyz::Surface fitPatch(Anchors guides, const Chart& chart,
    const Volume& m7, const CornerOptions& options, CornerInspection* inspection, const Volume* ct,
    const GuideCorrection* correction = nullptr);

} // namespace vc::snap::chart_detail
