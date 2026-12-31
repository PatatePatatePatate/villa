#include "CornerChart.hpp"
#include "CornerAnchor.hpp"
#include "CornerBlend.hpp"
#include "CornerGrid.hpp"
#include "CornerPhase.hpp"
#include "CornerStitch.hpp"
#include "GuidePatchSections.hpp"
#include "GuidePatchFit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vc::snap::chart_detail {
namespace {

struct Estimate {
    std::vector<float> xyz;
    std::vector<float> depth;
};

// Each cell needs its own bilinear rays. Cropping a global stack would
// silently sample a different region and remove independent seam evidence.
JoinResult joinCells(Anchors guides, const Chart& chart, const Volume& m7, bool sparse)
{
    const int nr = chart.guideRows, nc = chart.guideCols;
    std::vector<float> cells;
    cells.reserve((nr - 1) * (nc - 1) * 81 * 81 * 3);
    for (int r = 0; r + 1 < nr; ++r) {
        for (int c = 0; c + 1 < nc; ++c) {
            const int i = r * nc + c;
            const CornerCoordinates corners{guides[i], guides[i+1], guides[i+nc], guides[i+nc+1]};
            const auto cell = guidePatch(corners, 2, 2, {});
            const auto stack = sampleM7(cell, m7, sparse);
            const auto xyz = displace(cell, fitCornerPhase(81, 81, stack));
            checkGuides(cell, corners, xyz);
            cells.insert(cells.end(), xyz.begin(), xyz.end());
        }
    }
    return joinGuideCells(nr, nc, cells);
}

// The first estimate stays primary. Keep its three most useful comparisons
// within the four-view limit, even when further estimators are available.
std::span<const GuideFit> comparisonGroup(GuideFit mode)
{
    using enum GuideFit;
    static constexpr std::array normal{Global, Joint};
    static constexpr std::array cells{Global, Joint, Guarded, Blend};
    static constexpr std::array calibration{Anchor, Blend, Joint, Guarded};
    if (mode == Anchor) return calibration;
    if (mode == Global || mode == Joint) return normal;
    return cells;
}

// Registration uses sub-voxel distances at large native coordinates.
// Keep the natural frame in double precision until each output is stored.
struct NaturalFrame {
    std::vector<double> x, n;

    NaturalFrame(Anchors guides, const Chart& chart) : x(chart.xyz.size()), n(chart.xyz.size())
    {
        guide_detail::sample<true, double>(chart.guideRows, chart.guideCols, guides, x, n);
    }

    Estimate place(std::vector<float> z) const
    {
        std::vector<float> xyz(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            xyz[i] = static_cast<float>(x[i] + n[i] * z[i / 3]);
        return {std::move(xyz), std::move(z)};
    }
};

// Joined cells can move tangentially. Measure M7 at the actual XYZ
// positions, not at projections onto the natural chart. Project only
// to select the excursion and steep-step sections in the viewer.
Report joinedReport(Estimate& joined, const Chart& chart, const Volume& m7, bool sparse, double cosine)
{
    const int h = chart.rows, w = chart.cols;
    const Chart placed{h, w, joined.xyz, chart.normals, chart.guideRows, chart.guideCols, true};
    const auto samples = sampleM7(placed, m7, sparse, true);
    std::vector<double> signal(samples.begin(), samples.end());
    joined.depth.resize(h * w);
    double maxSlip = 0;
    for (int i = 0; i < h * w; ++i) {
        guide_detail::Point delta, normal;
        for (int a = 0; a < 3; ++a) {
            const int k = 3 * i + a;
            delta[a] = double(joined.xyz[k]) - chart.xyz[k];
            normal[a] = chart.normals[k];
        }
        const double depth = guide_detail::dot(delta, normal) / guide_detail::length(normal);
        joined.depth[i] = static_cast<float>(depth);
        maxSlip = std::max(maxSlip, guide_detail::tangentialMotion(delta, normal));
    }
    const double support = double(std::count_if(samples.begin(), samples.end(),
                                               [](float s) { return s >= .2f; })) / (h * w);
    std::vector<std::string> flags;
    if (cosine < .35) flags.emplace_back("steep local faces");
    if (support < .70) flags.emplace_back("weak M7 support");
    return {weakCornerCell(h, w, signal), std::move(flags),
            {{"m7_support", support}, {"min_face_cosine", cosine},
             {"max_tangential_displacement", maxSlip}}};
}

void describeJoin(Report& report, const JoinResult& join)
{
    const auto selected = join.selected();
    report.metrics["cell_join"] = {
        {"choice", join.fallback ? "average" : "guarded"},
        {"fallback_reasons", join.fallbackReasons},
        {"isolated_replacements", join.isolatedReplacements},
        {"pitch_limits", join.pitchLimits},
        {"flagged_primary", selected.flaggedPrimary},
        {"flagged_other", selected.flaggedOther},
        {"band_over_10_degrees", selected.bandOver10}};
    if (join.fallback)
        report.flags.emplace_back("using the average fallback for the cell join");
}

// Disagreement is the spread of stored XYZ positions at a common vertex,
// before any rounding to CT slice planes. Use the same rule for two or four.
int spread(std::span<const section::GuideView> views, int cols, nlohmann::json& fit)
{
    const int count = static_cast<int>(views.front().xyz.size() / 3);
    double sum = 0, peak = 0;
    int index = 0;
    for (int i = 0; i < count; ++i) {
        double largest = 0;
        for (std::size_t j = 0; j < views.size(); ++j) {
            for (std::size_t k = j + 1; k < views.size(); ++k) {
                double d2 = 0;
                for (int a = 0; a < 3; ++a) {
                    const double d = double(views[j].xyz[3*i+a]) - views[k].xyz[3*i+a];
                    d2 += d*d;
                }
                largest = std::max(largest, d2);
            }
        }
        const double value = std::sqrt(largest);
        sum += value;
        if (value > peak) {
            index = i;
            peak = value;
        }
    }
    fit["mean_guide_disagreement"] = sum / count;
    fit["max_guide_disagreement"] = peak;
    fit["guide_disagreement_cell"] = {index / cols, index % cols};
    return peak > 0 ? index : -1;
}

vcr::tifxyz::Surface applyHints(Anchors guides, const Chart& chart, const CornerOptions& options,
                                const GuideCorrection& request, const Estimate& original,
                                std::span<const float> global, std::span<const float> guarded,
                                std::vector<float>& stack, const Volume& ct, CornerInspection& inspection)
{
    // Reject stale edits even when two prediction arrays claim the same
    // volume UUID. Validate the entire input surface and its control.
    if (!std::ranges::equal(original.xyz, request.base) || !std::ranges::equal(guarded, request.guarded))
        throw std::invalid_argument("the M7 replay did not reproduce both saved meshes");
    const int h = chart.rows, w = chart.cols;
    NaturalFrame frame(guides, chart);
    std::vector<float> disagreement(h * w);
    for (int i = 0; i < h * w; ++i) {
        double shift = 0;
        for (int d = 0; d < 3; ++d) {
            const int j = 3 * i + d;
            shift += frame.n[j] * (double(global[j]) - guarded[j]);
        }
        disagreement[i] = static_cast<float>(std::abs(shift));
    }
    auto update = adjustGuideDepths(h, w, original.depth, stack, disagreement, request.readings);
    auto adjusted = frame.place(std::move(update.depth));
    checkGuides(chart, guides, adjusted.xyz);
    auto report = normalReport(chart, stack, adjusted.depth, checkFaces(chart, adjusted.xyz));
    std::vector<float>().swap(stack);

    const auto& base = guideInfo(options.guideFit);
    const std::array views{section::GuideView{adjustedInfo.name, adjusted.xyz},
                           section::GuideView{base.name, original.xyz}};
    auto& fit = report.metrics;
    fit["guide_fit"] = adjustedInfo.option;
    fit["compared_guides"] = {adjustedInfo.name, base.name};
    spread(views, w, fit);
    auto& record = fit["hint_update"];
    record = {{"surface_uuid", request.surfaceUuid}, {"guarded_uuid", request.guardedUuid},
              {"base_sha256", request.baseSha256}, {"clipped", update.clipped}};
    std::vector<std::array<int, 2>> sites;
    int limited = 0;
    bool large = false;
    for (std::size_t k = 0; k < request.readings.size(); ++k) {
        const auto [row, col, depth] = request.readings[k];
        const int i = row * w + col;
        sites.push_back({row, col});
        if (update.limited[k] != depth) ++limited;
        large |= std::abs(depth - original.depth[i]) > 6.;
        record["readings"].push_back({{"row", row}, {"col", col}, {"depth", depth},
            {"base", original.depth[i]}, {"limited", update.limited[k]},
            {"applied", adjusted.depth[i]}, {"weight", update.trust[k]}});
    }
    record["limited_readings"] = limited;
    if (large) report.flags.emplace_back("hint differs by more than six voxels");
    if (limited) report.flags.emplace_back("hint limited using M7 support");
    if (update.clipped) report.flags.emplace_back("adjusted depths clipped at the search limit");
    CornerInspection completed;
    completed.sections = section::reviewSelectedGuidePatch(ct, h, w, views, sites, &chart);
    inspection = std::move(completed);
    auto meta = metadata(options, chart, adjustedInfo.method, std::move(report));
    return vcr::tifxyz::Surface(h, w, std::move(adjusted.xyz), {}, std::move(meta));
}

} // namespace

vcr::tifxyz::Surface fitPatch(Anchors guides, const Chart& chart,
    const Volume& m7, const CornerOptions& options, CornerInspection* inspection, const Volume* ct,
    const GuideCorrection* correction)
{
    using enum GuideFit;
    const int h = chart.rows, w = chart.cols;
    const auto selected = options.guideFit;
    if (correction && (!inspection || !ct || (selected != Anchor && selected != Blend) ||
                       options.allowSparse || correction->readings.empty()))
        throw std::invalid_argument("hints require a complete Anchor or Blend review");
    const bool paired = options.compareGuides;
    const bool cells = selected == Guarded || selected == Blend || selected == Anchor;
    const bool wantBlend = cells && (selected != Guarded || paired);
    std::array<Estimate, guideFits.size()> estimates;
    const auto get = [&](GuideFit mode) -> Estimate& {
        return estimates.at(static_cast<std::size_t>(mode));
    };
    auto& saved = get(selected);
    JoinResult join;
    if (cells) {
        join = joinCells(guides, chart, m7, options.allowSparse);
        get(Guarded).xyz = std::move(join.xyz);
        checkGuides(chart, guides, get(Guarded).xyz);
    }

    std::vector<float> stack;
    if (selected != Guarded || paired) {
        stack = sampleM7(chart, m7, options.allowSparse);
        const auto solve = [&](GuideFit mode, std::vector<float> z) {
            auto& out = get(mode);
            out.xyz = displace(chart, z);
            out.depth = std::move(z);
        };
        if (selected == Global || paired || wantBlend) solve(Global, fitWidePhase(h, w, stack));
        if (selected == Joint || paired || wantBlend) solve(Joint, fitWidePathPhase(h, w, stack));
        if (wantBlend) {
            const NaturalFrame frame(guides, chart);
            get(Blend) = frame.place(blendGuidePatch(h, w, frame.x, frame.n, get(Global).xyz,
                                                     get(Guarded).xyz, get(Joint).depth));
            if (selected == Anchor)
                get(Anchor) = frame.place(fitAnchorPhase(h, w, stack, get(Blend).depth));
        }
    }
    if (correction)
        return applyHints(guides, chart, options, *correction, saved, get(Global).xyz, get(Guarded).xyz,
                          stack, *ct, *inspection);
    const auto describe = [&](GuideFit mode, double cosine, bool comparing) {
        auto& estimate = get(mode);
        auto report = mode == Guarded
            ? joinedReport(estimate, chart, m7, options.allowSparse, cosine)
            : normalReport(chart, stack, estimate.depth, cosine);
        if (mode == Guarded || mode == Blend || mode == Anchor) describeJoin(report, join);
        if (mode != Global || comparing) report.metrics["guide_fit"] = guideInfo(mode).option;
        return report;
    };
    checkGuides(chart, guides, saved.xyz);
    auto report = describe(selected, checkFaces(chart, saved.xyz), paired);
    if (inspection) {
        // Keep all views alive until the last contour has been rendered.
        std::vector<section::GuideView> views{{guideInfo(selected).name, saved.xyz}};
        CornerInspection review;
        int peak = -1;
        if (paired) {
            const auto group = comparisonGroup(selected);
            if (options.keepFits) review.otherFits.reserve(group.size() - 1);
            for (const auto mode : group) {
                if (mode == selected) continue;
                const auto& info = guideInfo(mode);
                auto& xyz = get(mode).xyz;
                checkGuides(chart, guides, xyz);
                const double cosine = checkFaces(chart, xyz);
                if (options.keepFits) {
                    auto meta = metadata(options, chart, info.method, describe(mode, cosine, false));
                    review.otherFits.emplace_back(h, w, std::move(xyz), std::vector<std::uint8_t>{},
                                                  std::move(meta));
                    views.push_back({info.name, review.otherFits.back().xyz()});
                } else {
                    views.push_back({info.name, xyz});
                }
            }
            peak = spread(views, w, report.metrics);
            if (cells) {
                for (const auto& view : views) report.metrics["compared_guides"].push_back(view.name);
            }
        }
        // The large depth stack is no longer needed while sampling CT.
        std::vector<float>().swap(stack);
        review.sections = section::reviewGuidePatch(*ct, h, w, views, options.sectionAt,
                                                    saved.depth, report.weakCell, peak);
        *inspection = std::move(review);
    }
    auto meta = metadata(options, chart, guideInfo(selected).method, std::move(report));
    return vcr::tifxyz::Surface(h, w, std::move(saved.xyz), {}, std::move(meta));
}

} // namespace vc::snap::chart_detail
