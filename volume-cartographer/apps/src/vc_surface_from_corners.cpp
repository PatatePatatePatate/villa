#include "corners/CornerJson.hpp"
#include "corners/CornerPoints.hpp"
#include "corners/CornerSurface.hpp"
#include "corners/GuidePatchFit.hpp"
#include "corners/GuidePatchReslice.hpp"

#include <boost/program_options.hpp>
#include <vc_reader/cache.hpp>
#include <vc_reader/publication.hpp>
#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {
void requireOutside(const fs::path& input, const fs::path& dest)
{
    const auto source = fs::canonical(input);
    if (std::mismatch(source.begin(), source.end(), dest.begin(), dest.end()).first == source.end())
        throw std::invalid_argument("keep the output outside each input array");
}

nlohmann::json profilePacket(vc::snap::CornerInspection& review, const vcr::tifxyz::Surface& surface)
{
    // Keep absolute coordinates and point IDs in tifxyz only. The profile
    // samples still contain private scan material.
    const auto& fit = surface.metadata().extra.at("corner_fit");
    nlohmann::json result = {
        {"format", fit.contains("guide_grid") ? "vc-guide-review-v1" : "vc-corner-review-v1"},
        {"rows", fit.at("rows")}, {"cols", fit.at("cols")},
        {"review_priority", fit.at("review_priority")},
        {"weak_support_cell", fit.at("weak_support_cell")},
        {"flags", fit.at("flags")}, {"offsets", review.offsets}, {"m7_u8", review.m7}};
    if (!review.ct.empty()) result["ct_u8"] = review.ct;
    if (!review.editing.is_null()) result["editing"] = std::move(review.editing);
    if (fit.contains("fit_method")) result["fit_method"] = fit.at("fit_method");
    if (!review.alternativeOffsets.empty()) result["alternative_offsets"] = review.alternativeOffsets;
    return result;
}

fs::path newDirectory(fs::path target)
{
    if (!target.has_filename()) target = target.parent_path();
    if (!target.has_filename() || target.filename() == "." || target.filename() == "..")
        throw std::invalid_argument("choose a new output directory name");
    if (fs::exists(fs::symlink_status(target))) throw std::invalid_argument("output already exists");
    return target;
}

// Every output in a review becomes visible together, including optional
// alternate surfaces. A CT-only replay never writes to the original review.
template<class Write>
void publishReview(const fs::path& folder, Write write)
{
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto stage = folder.parent_path() / (".vc_corner_review_" + std::to_string(stamp));
    if (!fs::create_directory(stage)) throw std::runtime_error("cannot stage the local review");
    try {
        write(stage);
        vcr::files::publishPath(stage, folder, false);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(stage, ignored);
        throw;
    }
}

void writeSections(const fs::path& path, const nlohmann::json& packet)
{
    const auto bytes = packet.dump();
    if (bytes.size() > 48 * 1024 * 1024)
        throw std::runtime_error("the CT review is too large for the section viewer");
    vcr::zarr::atomicWrite(path, bytes, vcr::zarr::Durability::Fsync);
}

void saveInspection(const fs::path& folder, vc::snap::CornerInspection& review,
                    vcr::tifxyz::Surface& surface, const vcr::tifxyz::WriteOptions& settings)
{
    const bool patch = review.sections.is_object() && review.sections.value("format", "") == "wide-ct-v1";
    publishReview(folder, [&](const fs::path& stage) {
        vcr::tifxyz::write(stage / "proposal.tifxyz", surface, settings);
        for (auto& alternative : review.otherFits) {
            const auto& info = vc::snap::guideMethod(alternative.metadata().extra.at("method").get<std::string>());
            vcr::tifxyz::write(stage / (std::string(info.option) + ".tifxyz"), alternative, settings);
        }
        // The writer assigns the UUID when materializing a new surface.
        if (!patch) {
            auto result = profilePacket(review, surface);
            result["surface_uuid"] = surface.metadata().uuid;
            vcr::zarr::atomicWrite(stage / "profiles.json", result.dump(), vcr::zarr::Durability::Fsync);
        }
        if (!review.sections.is_null()) {
            review.sections["surface_uuid"] = surface.metadata().uuid;
            if (patch) review.sections["id"] = "Guide patch " + surface.metadata().uuid;
            writeSections(stage / (patch ? "ct.json" : "sections.json"), review.sections);
        }
    });
}

std::shared_ptr<vcr::MemoryCache> decodedCache(int cacheMiB)
{
    if (!cacheMiB) return {};
    vcr::cache::ProcessCacheSettings settings;
    settings.memoryBytes = std::size_t(cacheMiB) << 20;
    vcr::cache::configureProcessCaches(settings);
    return vcr::cache::processMemoryCache();
}

vcr::tifxyz::WriteOptions patchWriting()
{
    // One contiguous strip avoids decoding a full 1024 x 1024 tile for
    // patches whose largest possible dimension is 641.
    vcr::tifxyz::WriteOptions settings;
    settings.tile.reset();
    settings.compression = "none";
    settings.workers = 1;
    return settings;
}

void diagnostics(nlohmann::json info)
{
    // Individual hints and coordinates stay in the local review.
    info.erase("anchors_xyz_level0");
    info.erase("editing");
    info.erase("hint_update");
    std::cout << info.dump(2) << '\n';
    std::cerr << "Unreviewed proposal. Check the original CT, neighboring sheets and all four edges.\n";
}

void adjust(const po::variables_map& args, const po::parsed_options& command,
            std::span<const std::string> paths, const vc::snap::CornerOptions& options,
            const fs::path& m7, const fs::path& ct, const fs::path& review, int cacheMiB)
{
    constexpr std::string_view allowed[] = {"adjust-guides", "guide-hints", "volume-uuid",
                                            "m7", "ct", "review", "cache-mib"};
    for (const auto& opt : command.options)
        if (std::find(std::begin(allowed), std::end(allowed), opt.string_key) == std::end(allowed))
            throw std::invalid_argument("incompatible with --adjust-guides: --" + opt.string_key);
    if (!args.count("guide-hints") || paths.size() != 2 || !fs::is_directory(m7) ||
        !fs::is_directory(ct) || review.empty())
        throw std::invalid_argument("--adjust-guides needs two meshes, --guide-hints, --m7, --ct and --review");
    if (fs::equivalent(ct, m7)) throw std::invalid_argument("CT must be distinct from M7");
    const auto target = newDirectory(review);
    const auto dest = fs::weakly_canonical(fs::absolute(target));
    requireOutside(m7, dest);
    requireOutside(ct, dest);
    for (const auto& path : paths) requireOutside(path, dest);
    const auto cache = decodedCache(cacheMiB);
    const auto volume = vc::snap::openCornerVolume(m7, options.volumeUuid, nullptr, cache);
    const auto scan = vc::snap::openCornerVolume(ct, options.volumeUuid, &volume, cache);
    vc::snap::CornerInspection profile;
    auto mesh = vc::snap::section::adjustGuidePatches(
        paths, scan, volume, options.volumeUuid, args.at("guide-hints").as<std::string>(), profile);
    saveInspection(target, profile, mesh, patchWriting());
    std::cerr << "Saved surface UUID " << mesh.metadata().uuid << ". Keep the CT and edits private.\n";
    diagnostics(mesh.metadata().extra.at("corner_fit"));
}

void reslice(const po::variables_map& args, const po::parsed_options& command,
             std::span<const std::string> paths, const vc::snap::CornerOptions& options,
             const fs::path& ct, const fs::path& review, int cacheMiB)
{
    // Reject even explicitly disabled fitting flags. No CLI option here
    // should silently suggest a new surface will be computed.
    constexpr std::string_view allowed[] = {"reslice", "section-at", "sections-from", "transects", "prepare-hints",
                                             "ct", "volume-uuid", "review", "cache-mib"};
    for (const auto& opt : command.options)
        if (std::find(std::begin(allowed), std::end(allowed), opt.string_key) == std::end(allowed))
            throw std::invalid_argument("incompatible with --reslice: --" + opt.string_key);
    if (!fs::is_directory(ct) || review.empty() || paths.empty() || paths.size() > 4)
        throw std::invalid_argument("--reslice needs one to four meshes, --ct and a new --review directory");
    const auto target = newDirectory(review);
    const auto dest = fs::weakly_canonical(fs::absolute(target));
    requireOutside(ct, dest);
    for (const auto& path : paths) requireOutside(path, dest);
    std::optional<fs::path> request;
    if (args.count("sections-from")) request = args.at("sections-from").as<std::string>();
    const auto scan = vc::snap::openCornerVolume(ct, options.volumeUuid, nullptr, decodedCache(cacheMiB));
    const auto result = vc::snap::section::resliceGuidePatches(
        paths, scan, options.volumeUuid, options.sectionAt, request, args.at("transects").as<bool>(),
        args.at("prepare-hints").as<bool>());
    publishReview(target, [&](const fs::path& stage) { writeSections(stage / "ct.json", result); });
    nlohmann::json info = {{"shape", result.at("shape")}, {"surface_uuid", result.at("surface_uuid")},
                            {"sections", result.at("sections").size()}};
    for (const auto& method : result.at("methods")) info["methods"].push_back(method.at("name"));
    std::cout << info.dump(2) << '\n';
    std::cerr << "Unreviewed saved surfaces. Keep the new CT sections private.\n";
}
} // namespace

int main(int argc, char** argv)
{
    std::string input, m7, ct, output, review;
    std::vector<std::string> selected, savedFits, adjustFits;
    std::vector<int> guideShape, sectionsAt;
    vc::snap::CornerOptions options;
    bool dryRun = false, guideGrid = false;
    int cacheMiB;
    po::options_description help(
        "Fit a sheet from --points, --ids and --m7 or inspect saved guide meshes with --reslice");
    help.add_options()
        ("help,h", "Show this help")
        ("points,p", po::value(&input), "VC3D v1 point collection JSON")
        ("ids", po::value(&selected)->multitoken(),
            "IDs or collection/ID pairs in row order, starting at top left")
        ("guide-grid", po::bool_switch(&guideGrid),
            "Use nine IDs in 3 by 3 row order for one 161 by 161 surface instead of four corners")
        ("guide-shape", po::value(&guideShape)->multitoken(),
            "Use ROWS COLS guides (2 to 9 per axis) in row order, with 80 intervals per guide spacing")
        ("guide-fit", po::value<std::string>(),
            "With --guide-shape select global (default), joint, guarded, blend or anchor")
        ("compare-guides", po::bool_switch(&options.compareGuides),
            "Compare global and joint, or four fits with guarded, blend or anchor as primary")
        ("keep-fits", po::bool_switch(&options.keepFits),
            "Also save each alternate mesh from --compare-guides in the review")
        ("reslice", po::value(&savedFits)->multitoken(),
            "Use 1 to 4 saved guide tifxyz directories in order, with --ct, --review and section locations")
        ("transects", po::bool_switch(),
            "With --reslice also show CT along each requested guide row and column")
        ("prepare-hints", po::bool_switch(),
            "With --reslice --transects let the reviewer mark depth hints on Anchor or Blend")
        ("adjust-guides", po::value(&adjustFits)->multitoken(),
            "Recheck the original Anchor or Blend and Guarded meshes, then apply --guide-hints")
        ("guide-hints", po::value<std::string>(),
            "Local signed-depth hints for --adjust-guides, which requires --m7, --ct and --review")
        ("sections-from", po::value<std::string>(),
            "Use the inspector's section request JSON with --reslice instead of --section-at")
        ("path-consensus", po::bool_switch(&options.pathConsensus),
            "Use the experimental path fit (81 x 81 with four points, 161 x 161 with nine)")
        ("compare-paths", po::bool_switch(&options.comparePaths),
            "Include the other fit in --review for visual comparison (same grid restrictions)")
        ("volume-uuid", po::value(&options.volumeUuid)->required(), "Target catalog volume ID")
        ("source-scale", po::value<double>(), "Scale of exported XYZ relative to volume XYZ if missing in JSON")
        ("m7", po::value(&m7), "Local registered uint8 ZYX M7 store root (level zero)")
        ("rows", po::value<int>(), "Knot rows for four corners (21 to 181). Guide modes determine the size")
        ("cols", po::value<int>(), "Knot columns for four corners (21 to 181). Guide modes determine the size")
        ("cache-mib", po::value(&cacheMiB)->default_value(128),
            "Shared decoded M7 and CT chunk budget in MiB (0 disables reuse)")
        ("allow-sparse", po::bool_switch(&options.allowSparse), "Treat absent M7 chunks as intentional Zarr fill")
        ("output,o", po::value(&output), "New tifxyz directory outside the M7 array")
        ("review", po::value(&review), "New local review directory (--reslice writes ct.json only)")
        ("ct", po::value(&ct), "Optional aligned level-zero CT store for --review only")
        ("sections", po::bool_switch(&options.sections), "Add registered CT slices and flattened images to --review")
        ("section-at", po::value(&sectionsAt)->multitoken()->composing(),
            "Interior ROW COL with --guide-shape --sections or --reslice (zero-based, repeat up to 12 times)")
        ("editable", po::bool_switch(&options.editable), "Enable four-corner CT editing on an 81 x 81 phase review")
        ("assisted", po::bool_switch(&options.assisted), "Enable noisy depth estimates and suggestions with --editable")
        ("corrections", po::value<std::string>(), "Apply a complete inspector JSON edit list with --editable")
        ("confirm-large-shift", po::bool_switch(&options.confirmLargeShift),
            "Acknowledge possible layer changes for edits that shift any depth by 6 voxels or more")
        ("dry-run", po::bool_switch(&dryRun), "Print diagnostics without writing a surface");
    try {
        po::variables_map args;
        const auto command = po::parse_command_line(argc, argv, help);
        bool sawReslice = false, sawAdjust = false;
        for (const auto& opt : command.options) {
            // Boost concatenates repeated vector options. Keep the two
            // dimensions together so an incomplete flag cannot be hidden.
            if (opt.string_key == "reslice" && std::exchange(sawReslice, true))
                throw std::invalid_argument("specify --reslice once with meshes in display order");
            if (opt.string_key == "adjust-guides" && std::exchange(sawAdjust, true))
                throw std::invalid_argument("specify --adjust-guides once with both original meshes");
            if (opt.string_key == "guide-shape" && opt.value.size() != 2)
                throw std::invalid_argument("specify --guide-shape ROWS COLS together");
            if (opt.string_key == "section-at" && opt.value.size() != 2)
                throw std::invalid_argument("specify --section-at ROW COL for each section");
        }
        po::store(command, args);
        if (args.count("help")) {
            std::cout << help << '\n';
            return 0;
        }
        po::notify(args);
        if (cacheMiB < 0 || std::size_t(cacheMiB) > (std::numeric_limits<std::size_t>::max() >> 20))
            throw std::invalid_argument("expected a nonnegative --cache-mib that fits in memory size units");
        if (args.count("section-at")) {
            if (sectionsAt.empty() || sectionsAt.size() % 2 != 0 || sectionsAt.size() > 24)
                throw std::invalid_argument("use one to twelve --section-at pairs");
            for (std::size_t i = 0; i < sectionsAt.size(); i += 2)
                options.sectionAt.push_back({sectionsAt[i], sectionsAt[i + 1]});
        }
        if (args.count("reslice")) {
            reslice(args, command, savedFits, options, ct, review, cacheMiB);
            return 0;
        }
        if (args.count("adjust-guides")) {
            adjust(args, command, adjustFits, options, m7, ct, review, cacheMiB);
            return 0;
        }
        if (args.count("guide-hints"))
            throw std::invalid_argument("--guide-hints requires --adjust-guides");
        if (args.at("prepare-hints").as<bool>())
            throw std::invalid_argument("--prepare-hints requires --reslice --transects");
        if (args.at("transects").as<bool>())
            throw std::invalid_argument("--transects requires --reslice");
        if (args.count("sections-from"))
            throw std::invalid_argument("--sections-from requires --reslice");
        for (const char* key : {"points", "ids", "m7"})
            if (!args.count(key))
                throw std::invalid_argument(std::string("missing required --") + key + " for fitting");
        if (options.keepFits && !options.compareGuides)
            throw std::invalid_argument("--keep-fits requires --compare-guides");
        if (guideGrid && selected.size() != 9) throw std::invalid_argument("specify nine ordered --ids with --guide-grid");
        if (args.count("guide-shape")) {
            if (guideGrid) throw std::invalid_argument("choose --guide-shape or --guide-grid");
            if (guideShape.size() != 2 || std::any_of(guideShape.begin(), guideShape.end(),
                                                     [](int n) { return n < 2 || n > 9; }))
                throw std::invalid_argument("--guide-shape expects ROWS COLS with each count in [2,9]");
            if (selected.size() != std::size_t(guideShape[0] * guideShape[1]))
                throw std::invalid_argument("supply one ordered ID per guide in row order");
            if (options.pathConsensus || options.comparePaths || options.editable)
                throw std::invalid_argument("--guide-shape cannot use corner paths or edits");
            if (!review.empty() && !options.sections)
                throw std::invalid_argument("--guide-shape reviews require --ct and --sections");
        } else if (!guideGrid && selected.size() != 4) {
            throw std::invalid_argument("specify four ordered --ids");
        }
        if (args.count("guide-fit")) {
            const auto mode = args.at("guide-fit").as<std::string>();
            if (guideShape.empty()) throw std::invalid_argument("--guide-fit requires --guide-shape");
            const auto& fits = vc::snap::guideFits;
            const auto it = std::find_if(fits.begin(), fits.end(), [&](const auto& entry) {
                return mode == entry.option;
            });
            if (it == fits.end()) throw std::invalid_argument("choose --guide-fit global, joint, guarded, blend or anchor");
            options.guideFit = it->fit;
        }
        if (options.compareGuides && (guideShape.empty() || !options.sections))
            throw std::invalid_argument("--compare-guides requires --guide-shape and CT sections");
        if (!fs::is_directory(m7)) throw std::invalid_argument("expected a local M7 array directory");
        if (int(dryRun) + int(!output.empty()) + int(!review.empty()) != 1)
            throw std::invalid_argument("choose one of --output, --review or --dry-run");
        if (options.sections && (review.empty() || !args.count("ct")))
            throw std::invalid_argument("--sections requires --review and --ct");
        if (!sectionsAt.empty() && (guideShape.empty() || !options.sections))
            throw std::invalid_argument("use --section-at with --guide-shape and --sections");
        if (options.comparePaths && review.empty())
            throw std::invalid_argument("--compare-paths requires --review");
        if (args.count("ct") && (review.empty() || !fs::is_directory(ct) || fs::equivalent(ct, m7)))
            throw std::invalid_argument("supply a distinct CT directory with --review only");
        if (options.assisted && !options.editable)
            throw std::invalid_argument("--assisted requires --editable");
        if (options.editable && (guideGrid || options.pathConsensus || options.comparePaths ||
                                 ct.empty() || review.empty()))
            throw std::invalid_argument("--editable requires a four-corner phase fit with --review and --ct");
        if (options.confirmLargeShift && !args.count("corrections"))
            throw std::invalid_argument("--confirm-large-shift requires --corrections");
        if (args.count("corrections")) {
            if (!options.editable) throw std::invalid_argument("--corrections requires --editable");
            const fs::path edits = args.at("corrections").as<std::string>();
            if (!fs::is_regular_file(edits))
                throw std::invalid_argument("expected a local correction receipt of at most 8192 bytes");
            options.corrections = vc::snap::readUniqueJson(edits, "corner depth corrections", 8192);
        }
        fs::path target = review.empty() ? output : review;
        if (!dryRun) {
            target = newDirectory(target);
            const auto dest = fs::weakly_canonical(fs::absolute(target));
            requireOutside(m7, dest);
            if (!ct.empty()) requireOutside(ct, dest);
        }
        std::optional<double> scale;
        if (args.count("source-scale")) scale = args.at("source-scale").as<double>();
        if (args.count("rows")) options.rows = args.at("rows").as<int>();
        if (args.count("cols")) options.cols = args.at("cols").as<int>();
        // Both immutable inputs share one decoded-chunk budget for this invocation.
        auto cache = decodedCache(cacheMiB);
        vc::snap::CornerInspection profile;
        const auto fit = [&](const auto& anchors, auto solve) {
            const auto volume = vc::snap::openCornerVolume(m7, options.volumeUuid, nullptr, cache);
            const auto scan = ct.empty() ? vc::snap::CornerVolume{}
                                         : vc::snap::openCornerVolume(ct, options.volumeUuid, &volume, cache);
            auto result = solve(anchors, *volume.array, options, review.empty() ? nullptr : &profile, scan.array.get());
            const auto annotate = [&](vcr::tifxyz::Surface& surface) {
                auto& meta = surface.metadata().extra;
                auto& report = meta["corner_fit"];
                report["anchors_xyz_level0"] = anchors;
                report["point_ids"] = selected;
                if (scale) report["source_scale"] = *scale;
                if (!guideShape.empty()) {
                    auto& source = meta["guide_source"];
                    source["shape_zyx"] = volume.array->meta.shape;
                    const auto spacing = volume.spacingUm ? volume.spacingUm : scan.spacingUm;
                    if (spacing) source["spacing_um_xyz"] = *spacing;
                }
            };
            annotate(result);
            for (auto& other : profile.otherFits) annotate(other);
            return result;
        };
        auto surface = [&] {
            if (!guideShape.empty()) {
                const auto guides = vc::snap::loadPatchPoints(input, selected, options.volumeUuid, scale);
                return fit(guides, [&](const auto& points, const auto& array, const auto& opts,
                                        auto* inspection, auto* scan) {
                    return vc::snap::surfaceFromGuidePatch(points, guideShape[0], guideShape[1],
                                                           array, opts, inspection, scan);
                });
            }
            if (guideGrid) {
                std::array<std::string, 9> ids;
                std::copy(selected.begin(), selected.end(), ids.begin());
                return fit(vc::snap::loadGuidePoints(input, ids, options.volumeUuid, scale),
                           vc::snap::surfaceFromGuides);
            }
            std::array<std::string, 4> ids;
            std::copy(selected.begin(), selected.end(), ids.begin());
            return fit(vc::snap::loadCornerPoints(input, ids, options.volumeUuid, scale),
                       vc::snap::surfaceFromCorners);
        }();
        auto& meta = surface.metadata().extra;
        if (!dryRun) {
            const auto settings = patchWriting();
            if (review.empty()) {
                vcr::tifxyz::write(target, surface, settings);
            } else {
                saveInspection(target, profile, surface, settings);
                std::cerr << "Keep the local review and any CT sections private.\n";
            }
            std::cerr << "Saved surface UUID " << surface.metadata().uuid << '\n';
        }
        diagnostics(meta.at("corner_fit"));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vc_surface_from_corners: " << e.what() << '\n';
        return 1;
    }
}
