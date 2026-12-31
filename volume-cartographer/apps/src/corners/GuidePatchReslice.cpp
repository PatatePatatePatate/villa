#include "GuidePatchReslice.hpp"
#include "GuidePatchFit.hpp"
#include "GuidePatchSections.hpp"
#include "CornerChart.hpp"
#include "CornerGrid.hpp"
#include "CornerJson.hpp"
#include "CornerSampling.hpp"

#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_reader/sources.hpp>
#include <vc_reader/tifxyz.hpp>

#include <algorithm>
#include <bit>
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

void checkFrame(const Json& doc, CornerVolume& frame, const std::string& volumeUuid)
{
    objects::mergeGeometryCoordinates(objects::volumeCoordinates(volumeUuid, 1),
                                       objects::sourceGeometryCoordinates(doc));
    if (doc.at("volume_uuid") != volumeUuid || doc.at("scale_factor") != 1 ||
        doc.at("review_status") != "unreviewed" || doc.contains("coordinate_binding"))
        throw std::invalid_argument("expected an unreviewed patch in the requested level-zero scan");
    // Early guide exports recorded only the volume ID and native frame.
    if (!doc.contains("guide_source")) return;
    const auto& source = doc.at("guide_source");
    if (source.at("shape_zyx") != Json(frame.array->meta.shape))
        throw std::invalid_argument("saved fit and CT volume dimensions differ");
    if (!source.contains("spacing_um_xyz")) return;
    const auto& spacing = source.at("spacing_um_xyz");
    if (!spacing.is_array() || spacing.size() != 3)
        throw std::invalid_argument("invalid source spacing");
    // Resolve the first available spacing, including one supplied only
    // by a saved fit. Every other declaration must agree with it.
    if (!std::all_of(spacing.begin(), spacing.end(), [](const auto& n) { return n.is_number(); }))
        throw std::invalid_argument("invalid source spacing");
    CornerVolume sourceFrame{nullptr, spacing.get<std::array<double, 3>>()};
    sourceFrame.validateSpacing(&frame);
    if (!frame.spacingUm) frame.spacingUm = sourceFrame.spacingUm;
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

struct SavedPatch {
    std::vector<Point> anchors;
    chart_detail::Chart chart{};
    std::vector<std::vector<float>> stored;
    std::vector<GuideFit> fits;
    std::vector<std::string> ids;
    std::vector<bool> complete;
    std::optional<std::array<double, 3>> spacingUm;
    Json provenance;

    // Views refer to the vectors above for the duration of rendering only.
    std::vector<GuideView> views() const
    {
        std::vector<GuideView> result;
        for (std::size_t i = 0; i < stored.size(); ++i) {
            const auto& info = fits[i] == GuideFit::Adjusted ? adjustedInfo : guideInfo(fits[i]);
            result.push_back({info.name, stored[i]});
        }
        return result;
    }
};

SavedPatch readSaved(std::span<const std::string> paths, const CornerVolume& ct,
                     const std::string& volumeUuid)
{
    if (!ct.array || volumeUuid.empty() || paths.empty() || paths.size() > 4)
        throw std::invalid_argument("expected a CT volume and one to four saved guide patches");
    SavedPatch saved;
    auto frame = ct;
    frame.validateSpacing();
    auto& anchors = saved.anchors;
    auto& chart = saved.chart;
    auto& stored = saved.stored;
    stored.reserve(paths.size());
    std::set<std::string> uuids, methods;
    for (const auto& path : paths) {
        fs::path root(path);
        if (!root.has_filename()) root = root.parent_path();
        if (!fs::is_directory(fs::symlink_status(root)))
            throw std::invalid_argument("expected local tifxyz directories");
        for (const char* name : {"meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"})
            if (!fs::is_regular_file(fs::symlink_status(root / name)))
                throw std::invalid_argument("expected a complete saved guide patch with mask");
        const auto doc = readUniqueJson(root / "meta.json", "guide patch metadata", 1024 * 1024);
        checkFrame(doc, frame, volumeUuid);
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
        if (stored.empty()) {
            anchors = guides;
            // Keep the original point references for a later adjustment.
            // Legacy patches may only carry the coordinates.
            if (fit.contains("point_ids")) saved.provenance["point_ids"] = fit.at("point_ids");
            if (fit.contains("source_scale")) saved.provenance["source_scale"] = fit.at("source_scale");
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
        saved.fits.push_back(info.fit);
        saved.ids.push_back(uuid);
        saved.complete.push_back(fit.contains("allow_sparse") && fit.at("allow_sparse").is_boolean() &&
                                 !fit.at("allow_sparse").get<bool>());
    }
    saved.spacingUm = frame.spacingUm;
    return saved;
}

// Bind a request to the two meshes actually used by the correction. Stream
// the float32 bit patterns in bounded blocks to keep peak memory independent
// of serialized grid size. Other overlays and selected cuts may change.
Json meshIdentity(const SavedPatch& patch, std::size_t i)
{
    const auto& xyz = patch.stored[i];
    constexpr std::size_t block = 8192;
    std::vector<std::string> parts;
    for (std::size_t start = 0; start < xyz.size(); start += block) {
        const auto count = std::min(block, xyz.size() - start);
        std::vector<std::uint32_t> bits(count);
        for (std::size_t j = 0; j < count; ++j) bits[j] = std::bit_cast<std::uint32_t>(xyz[start + j]);
        parts.push_back(vcr::sources::snapshotSha256(bits));
    }
    return {{"uuid", patch.ids[i]}, {"method", guideInfo(patch.fits[i]).method}, {"xyz", parts}};
}

std::string hintBase(const SavedPatch& patch, const std::string& volumeUuid)
{
    const auto it = std::find(patch.fits.begin(), patch.fits.end(), GuideFit::Guarded);
    if (it == patch.fits.end() || (patch.fits.front() != GuideFit::Anchor && patch.fits.front() != GuideFit::Blend))
        throw std::invalid_argument("hints require Anchor or Blend first and a saved Guarded comparison");
    const auto index = static_cast<std::size_t>(it - patch.fits.begin());
    if (!patch.complete.front() || !patch.complete[index])
        throw std::invalid_argument("hints require two fits made without --allow-sparse");
    return vcr::sources::snapshotSha256({
        {"format", "vc-guide-hint-base-v1"}, {"volume", volumeUuid}, {"guides", patch.anchors},
        {"shape", {patch.chart.rows, patch.chart.cols}}, {"primary", meshIdentity(patch, 0)},
        {"guarded", meshIdentity(patch, index)}});
}

std::vector<GuideReading> readHints(const fs::path& file, const SavedPatch& patch, const std::string& digest)
{
    if (!fs::is_regular_file(fs::symlink_status(file)))
        throw std::invalid_argument("expected a local guide hint file");
    const auto doc = readUniqueJson(file, "guide hints", 8192);
    const auto& chart = patch.chart;
    if (!doc.is_object() || doc.size() != 5 || doc.at("format") != "vc-guide-hints-v1" ||
        doc.at("surface_uuid") != patch.ids.front() || doc.at("base_sha256") != digest ||
        pair(doc.at("shape"), 81, 641) != Knot{chart.rows, chart.cols})
        throw std::invalid_argument("these guide hints do not match the saved fits");
    const auto& items = doc.at("hints");
    if (!items.is_array() || items.empty() || items.size() > 12)
        throw std::invalid_argument("expected one to twelve guide hints");
    std::vector<GuideReading> result;
    for (const auto& item : items) {
        if (!item.is_object() || item.size() != 3 || !item.at("depth").is_number())
            throw std::invalid_argument("expected a row, column and absolute signed depth per hint");
        result.push_back({integer(item.at("row"), 1, chart.rows - 2),
                          integer(item.at("col"), 1, chart.cols - 2), item.at("depth").get<double>()});
    }
    validateGuideReadings(chart.rows, chart.cols, result);
    return result;
}

} // namespace

nlohmann::json resliceGuidePatches(std::span<const std::string> paths, const CornerVolume& ct,
    const std::string& volumeUuid, std::span<const Knot> sites, const std::optional<fs::path>& request,
    bool transects, bool prepareHints)
{
    if (request.has_value() != sites.empty())
        throw std::invalid_argument("use either --section-at or --sections-from with --reslice");
    if (prepareHints && !transects) throw std::invalid_argument("--prepare-hints requires --transects");
    const auto saved = readSaved(paths, ct, volumeUuid);
    const auto& chart = saved.chart;
    const auto& primary = saved.ids.front();
    const auto selected = request ? readSites(*request, primary, {chart.rows, chart.cols})
                                  : std::vector<Knot>(sites.begin(), sites.end());
    validateGuideSites(chart.rows, chart.cols, selected);
    const auto base = prepareHints ? hintBase(saved, volumeUuid) : std::string{};
    auto packet = reviewSelectedGuidePatch(*ct.array, chart.rows, chart.cols, saved.views(), selected,
                                            transects ? &chart : nullptr);
    if (prepareHints)
        packet["hint_base"] = {{"format", "vc-guide-hint-base-v1"}, {"sha256", base}};
    packet["surface_uuid"] = primary;
    packet["id"] = "Guide patch " + primary;
    return packet;
}

vcr::tifxyz::Surface adjustGuidePatches(std::span<const std::string> paths, const CornerVolume& ct,
    const CornerVolume& m7, const std::string& volumeUuid, const fs::path& hints, CornerInspection& inspection)
{
    if (paths.size() != 2 || !ct.array || !m7.array)
        throw std::invalid_argument("expected the original fit, Guarded, and registered M7 and CT arrays");
    checkInputs(*m7.array, ct.array.get(), /*distinct=*/true);
    // The scan may lack an NGFF transform even when M7 has one.
    m7.validateSpacing();
    ct.validateSpacing(&m7);
    const CornerVolume frame{ct.array, m7.spacingUm ? m7.spacingUm : ct.spacingUm};
    const auto saved = readSaved(paths, frame, volumeUuid);
    const auto base = hintBase(saved, volumeUuid);
    const auto readings = readHints(hints, saved, base);
    const GuideCorrection correction{saved.ids[0], saved.ids[1], base, saved.stored[0], saved.stored[1], readings};
    CornerOptions options;
    options.volumeUuid = volumeUuid;
    options.guideFit = saved.fits.front();
    auto result = chart_detail::fitPatch(saved.anchors, saved.chart, *m7.array, options, &inspection,
                                         ct.array.get(), &correction);
    auto& meta = result.metadata().extra;
    meta["corner_fit"]["anchors_xyz_level0"] = saved.anchors;
    meta["guide_source"]["shape_zyx"] = m7.array->meta.shape;
    if (saved.spacingUm) meta["guide_source"]["spacing_um_xyz"] = *saved.spacingUm;
    if (saved.provenance.is_object()) meta["corner_fit"].update(saved.provenance);
    return result;
}

} // namespace vc::snap::section
