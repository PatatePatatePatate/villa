#include "GuidePatchReslice.hpp"
#include "GuidePatchFit.hpp"
#include "GuidePatchSections.hpp"
#include "CornerChart.hpp"
#include "CornerGrid.hpp"
#include "CornerJson.hpp"

#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_reader/tifxyz.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace vc::snap::section {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Knot = std::array<int, 2>;
using Point = guide_detail::Point;

int integer(const Json& value, int lo, int hi)
{
    if (!value.is_number_integer() || value.get<double>() < lo || value.get<double>() > hi)
        throw std::invalid_argument("expected an integer in the guide patch grid");
    return value.get<int>();
}

Knot pair(const Json& value, int lo, int hi)
{
    if (!value.is_array() || value.size() != 2)
        throw std::invalid_argument("expected a row and a column");
    return {integer(value[0], lo, hi), integer(value[1], lo, hi)};
}

std::vector<Knot> readSites(const fs::path& path, const std::string& uuid, Knot shape)
{
    if (!fs::is_regular_file(fs::symlink_status(path)))
        throw std::invalid_argument("expected a local guide section request file");
    const auto doc = readUniqueJson(path, "guide section request", 4096);
    if (!doc.is_object() || doc.size() != 4 || doc.at("format") != "vc-guide-sections-v1" ||
        doc.at("surface_uuid") != uuid || pair(doc.at("shape"), 81, 641) != shape)
        throw std::invalid_argument("the request must match the first saved guide patch");
    const auto& sites = doc.at("sites");
    if (!sites.is_array() || sites.empty() || sites.size() > 12)
        throw std::invalid_argument("expected one to twelve guide section requests");
    std::vector<Knot> result;
    for (const auto& site : sites) result.push_back(pair(site, 1, 639));
    validateGuideSites(shape[0], shape[1], result);
    return result;
}

void checkFrame(const Json& doc, const CornerVolume& ct, const std::string& volumeUuid)
{
    objects::mergeGeometryCoordinates(objects::volumeCoordinates(volumeUuid, 1),
                                       objects::sourceGeometryCoordinates(doc));
    if (doc.at("volume_uuid") != volumeUuid || doc.at("scale_factor") != 1 ||
        doc.at("review_status") != "unreviewed" || doc.contains("coordinate_binding"))
        throw std::invalid_argument("expected an unreviewed patch in the requested level-zero scan");
    // Early guide exports recorded only the volume ID and native frame.
    if (!doc.contains("guide_source")) return;
    const auto& source = doc.at("guide_source");
    if (source.at("shape_zyx") != Json(ct.array->meta.shape))
        throw std::invalid_argument("saved fit and CT volume dimensions differ");
    if (!source.contains("spacing_um_xyz")) return;
    const auto& spacing = source.at("spacing_um_xyz");
    if (!spacing.is_array() || spacing.size() != 3)
        throw std::invalid_argument("invalid source spacing");
    for (int i = 0; i < 3; ++i) {
        const double a = spacing[i].is_number() ? spacing[i].get<double>() : 0.;
        const double b = ct.spacingUm ? (*ct.spacingUm)[i] : a;
        if (!(a > 0) || std::abs(a - b) > 1e-6 * std::max(a, b))
            throw std::invalid_argument("saved fit and CT voxel spacing differ");
    }
}

std::vector<Point> readGuides(const Json& fit, Knot shape)
{
    const auto& knots = fit.at("anchors_xyz_level0");
    if (!knots.is_array() || knots.size() != std::size_t(shape[0] * shape[1]))
        throw std::invalid_argument("incomplete guide grid");
    std::vector<Point> guides;
    for (const auto& knot : knots) {
        if (!knot.is_array() || knot.size() != 3 ||
            !std::all_of(knot.begin(), knot.end(), [](const auto& x) {
                return x.is_number() && x >= 0 && x < (1 << 24);
            }))
            throw std::invalid_argument("invalid level-zero guide coordinates");
        guides.push_back(knot.get<Point>());
    }
    return guides;
}

} // namespace

nlohmann::json resliceGuidePatches(std::span<const std::string> paths, const CornerVolume& ct,
    const std::string& volumeUuid, std::span<const Knot> sites, const std::optional<fs::path>& request,
    bool transects)
{
    if (!ct.array || volumeUuid.empty() || paths.empty() || paths.size() > 4)
        throw std::invalid_argument("expected a CT volume and one to four saved guide patches");
    if (request.has_value() != sites.empty())
        throw std::invalid_argument("use either --section-at or --sections-from with --reslice");
    std::vector<Knot> selected(sites.begin(), sites.end());
    std::vector<Point> anchors;
    chart_detail::Chart chart{};
    std::vector<GuideView> views;
    std::vector<std::vector<float>> stored;
    stored.reserve(paths.size());
    std::set<std::string> uuids, methods;
    std::string primary;
    for (const auto& path : paths) {
        fs::path root(path);
        if (!root.has_filename()) root = root.parent_path();
        if (!fs::is_directory(fs::symlink_status(root)))
            throw std::invalid_argument("--reslice expects local tifxyz directories");
        for (const char* name : {"meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"})
            if (!fs::is_regular_file(fs::symlink_status(root / name)))
                throw std::invalid_argument("expected a complete saved guide patch with mask");
        const auto doc = readUniqueJson(root / "meta.json", "guide patch metadata", 1024 * 1024);
        checkFrame(doc, ct, volumeUuid);
        const auto uuid = doc.at("uuid").get<std::string>();
        if (objects::util::canonicalUuid(uuid) != uuid || uuid[14] != '4' ||
            std::string_view("89ab").find(uuid[19]) == std::string_view::npos ||
            !uuids.insert(uuid).second)
            throw std::invalid_argument("expected distinct saved guide patch UUIDs");
        const auto& info = guideMethod(doc.at("method").get<std::string>());
        const auto& fit = doc.at("corner_fit");
        if (!methods.insert(info.name).second || fit.value("guide_fit", "global") != info.option)
            throw std::invalid_argument("expected distinct and consistent guide methods");
        const auto grid = pair(fit.at("guide_grid"), 2, 9);
        const Knot shape{integer(fit.at("rows"), 81, 641), integer(fit.at("cols"), 81, 641)};
        if (shape[0] != int(guide_detail::dense(grid[0])) || shape[1] != int(guide_detail::dense(grid[1])))
            throw std::invalid_argument("saved shape does not match the guide spacing");
        const auto guides = readGuides(fit, grid);
        if (views.empty()) {
            primary = uuid;
            if (request) selected = readSites(*request, uuid, shape);
            validateGuideSites(shape[0], shape[1], selected);
            anchors = guides;
            chart = chart_detail::guidePatch(anchors, grid[0], grid[1], CornerOptions{});
        } else if (shape != Knot{chart.rows, chart.cols} || guides != anchors) {
            throw std::invalid_argument("all saved surfaces must share the same ordered guide grid");
        }
        // Check the header before decoding a bounded patch. The reader also
        // validates the Y and Z images, per-vertex mask and finite coordinates.
        vcr::tifxyz::Reader reader(fs::canonical(root).string());
        if (reader.metadata().scale != std::array{.5, .5} || reader.metadata().uuid != uuid ||
            reader.shape() != std::array<std::int64_t, 2>{chart.rows, chart.cols})
            throw std::invalid_argument("saved surface metadata, scale or dimensions differ");
        auto mesh = reader.whole();
        if (std::find(mesh.valid.begin(), mesh.valid.end(), 0) != mesh.valid.end())
            throw std::invalid_argument("missing or invalid vertex in the saved guide patch");
        chart_detail::checkGuides(chart, anchors, mesh.xyz);
        chart_detail::checkFaces(chart, mesh.xyz);
        stored.push_back(std::move(mesh.xyz));
        views.push_back({info.name, stored.back()});
    }
    auto packet = reviewSelectedGuidePatch(*ct.array, chart.rows, chart.cols, views, selected,
                                            transects ? &chart : nullptr);
    packet["surface_uuid"] = primary;
    packet["id"] = "Guide patch " + primary;
    return packet;
}

} // namespace vc::snap::section
