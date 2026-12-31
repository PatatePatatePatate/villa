#include "corners/CornerJson.hpp"
#include "corners/CornerPoints.hpp"
#include "corners/CornerSurface.hpp"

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
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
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

void saveInspection(const fs::path& folder, vc::snap::CornerInspection& review,
                    vcr::tifxyz::Surface& surface, const vcr::tifxyz::WriteOptions& settings)
{
    const bool patch = review.sections.is_object() && review.sections.value("format", "") == "wide-ct-v1";
    // Publish the review and the exact surface together. Neither is visible
    // under the requested name until both are complete.
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto stage = folder.parent_path() / (".vc_corner_review_" + std::to_string(stamp));
    if (!fs::create_directory(stage)) throw std::runtime_error("cannot stage the local review");
    try {
        vcr::tifxyz::write(stage / "proposal.tifxyz", surface, settings);
        // The writer assigns the UUID when materializing a new surface.
        if (!patch) {
            auto result = profilePacket(review, surface);
            result["surface_uuid"] = surface.metadata().uuid;
            vcr::zarr::atomicWrite(stage / "profiles.json", result.dump(), vcr::zarr::Durability::Fsync);
        }
        if (!review.sections.is_null()) {
            review.sections["surface_uuid"] = surface.metadata().uuid;
            if (patch) review.sections["id"] = "Guide patch " + surface.metadata().uuid;
            const auto bytes = review.sections.dump();
            if (bytes.size() > 48 * 1024 * 1024)
                throw std::runtime_error("the CT review is too large for the section viewer");
            vcr::zarr::atomicWrite(stage / (patch ? "ct.json" : "sections.json"), bytes,
                                   vcr::zarr::Durability::Fsync);
        }
        vcr::files::publishPath(stage, folder, false);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(stage, ignored);
        throw;
    }
}
} // namespace

int main(int argc, char** argv)
{
    std::string input, m7, ct, output, review;
    std::vector<std::string> selected;
    std::vector<int> guideShape, sectionsAt;
    vc::snap::CornerOptions options;
    bool dryRun = false, guideGrid = false;
    int cacheMiB;
    po::options_description help(
        "Propose one unreviewed surface from ordered VC3D points on the same sheet");
    help.add_options()
        ("help,h", "Show this help")
        ("points,p", po::value(&input)->required(), "VC3D v1 point collection JSON")
        ("ids", po::value(&selected)->multitoken()->required(),
            "IDs or collection/ID pairs in row order, starting at top left")
        ("guide-grid", po::bool_switch(&guideGrid),
            "Use nine IDs in 3 by 3 row order for one 161 by 161 surface instead of four corners")
        ("guide-shape", po::value(&guideShape)->multitoken(),
            "Use ROWS COLS guides (2 to 9 per axis) in row order, with 80 intervals per guide spacing")
        ("guide-fit", po::value<std::string>(),
            "With --guide-shape select global (default), joint, guarded or blend")
        ("compare-guides", po::bool_switch(&options.compareGuides),
            "Review global and joint on the same CT, or all four with guarded or blend. Save only the selected fit")
        ("path-consensus", po::bool_switch(&options.pathConsensus),
            "Use the experimental path fit (81 x 81 with four points, 161 x 161 with nine)")
        ("compare-paths", po::bool_switch(&options.comparePaths),
            "Include the other fit in --review for visual comparison (same grid restrictions)")
        ("volume-uuid", po::value(&options.volumeUuid)->required(), "Target catalog volume ID")
        ("source-scale", po::value<double>(), "Scale of exported XYZ relative to volume XYZ if missing in JSON")
        ("m7", po::value(&m7)->required(), "Local registered uint8 ZYX M7 store root (level zero)")
        ("rows", po::value<int>(), "Knot rows for four corners (21 to 181). Guide modes determine the size")
        ("cols", po::value<int>(), "Knot columns for four corners (21 to 181). Guide modes determine the size")
        ("cache-mib", po::value(&cacheMiB)->default_value(128),
            "Shared decoded M7 and CT chunk budget in MiB (0 disables reuse)")
        ("allow-sparse", po::bool_switch(&options.allowSparse), "Treat absent M7 chunks as intentional Zarr fill")
        ("output,o", po::value(&output), "New tifxyz directory outside the M7 array")
        ("review", po::value(&review), "New local directory for proposal.tifxyz and profiles.json (ct.json with --guide-shape)")
        ("ct", po::value(&ct), "Optional aligned level-zero CT store for --review only")
        ("sections", po::bool_switch(&options.sections), "Add registered CT slices and flattened images to --review")
        ("section-at", po::value(&sectionsAt)->multitoken()->composing(),
            "Choose an interior ROW COL for --guide-shape --sections (zero-based, repeat up to 12 times)")
        ("editable", po::bool_switch(&options.editable), "Enable four-corner CT editing on an 81 x 81 phase review")
        ("assisted", po::bool_switch(&options.assisted), "Enable noisy depth estimates and suggestions with --editable")
        ("corrections", po::value<std::string>(), "Apply a complete inspector JSON edit list with --editable")
        ("confirm-large-shift", po::bool_switch(&options.confirmLargeShift),
            "Acknowledge possible layer changes for edits that shift any depth by 6 voxels or more")
        ("dry-run", po::bool_switch(&dryRun), "Print diagnostics without writing a surface");
    try {
        po::variables_map args;
        const auto command = po::parse_command_line(argc, argv, help);
        for (const auto& opt : command.options) {
            // Boost concatenates repeated vector options. Keep the two
            // dimensions together so an incomplete flag cannot be hidden.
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
            using vc::snap::GuideFit;
            if (guideShape.empty()) throw std::invalid_argument("--guide-fit requires --guide-shape");
            if (mode == "joint") options.guideFit = GuideFit::Joint;
            else if (mode == "guarded") options.guideFit = GuideFit::Guarded;
            else if (mode == "blend") options.guideFit = GuideFit::Blend;
            else if (mode != "global")
                throw std::invalid_argument("choose --guide-fit global, joint, guarded or blend");
        }
        if (options.compareGuides && (guideShape.empty() || !options.sections))
            throw std::invalid_argument("--compare-guides requires --guide-shape and CT sections");
        if (!fs::is_directory(m7)) throw std::invalid_argument("expected a local M7 array directory");
        if (int(dryRun) + int(!output.empty()) + int(!review.empty()) != 1)
            throw std::invalid_argument("choose one of --output, --review or --dry-run");
        if (options.sections && (review.empty() || !args.count("ct")))
            throw std::invalid_argument("--sections requires --review and --ct");
        if (args.count("section-at")) {
            if (guideShape.empty() || !options.sections || sectionsAt.empty() ||
                sectionsAt.size() % 2 != 0 || sectionsAt.size() > 24)
                throw std::invalid_argument("use one to twelve --section-at pairs with --guide-shape and --sections");
            for (std::size_t i = 0; i < sectionsAt.size(); i += 2)
                options.sectionAt.push_back({sectionsAt[i], sectionsAt[i + 1]});
        }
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
            // The writer creates the parent directory before publication.
            // A trailing slash would make the destination its own parent.
            if (!target.has_filename()) target = target.parent_path();
            if (!target.has_filename() || target.filename() == "." || target.filename() == "..")
                throw std::invalid_argument("choose a new output directory name");
            if (fs::exists(fs::symlink_status(target))) throw std::invalid_argument("output already exists");
            const auto dest = fs::weakly_canonical(fs::absolute(target));
            requireOutside(m7, dest);
            if (!ct.empty()) requireOutside(ct, dest);
        }
        std::optional<double> scale;
        if (args.count("source-scale")) scale = args.at("source-scale").as<double>();
        if (args.count("rows")) options.rows = args.at("rows").as<int>();
        if (args.count("cols")) options.cols = args.at("cols").as<int>();
        // Both immutable inputs share one decoded-chunk budget for this invocation.
        std::shared_ptr<vcr::MemoryCache> cache;
        if (cacheMiB) {
            vcr::cache::ProcessCacheSettings settings;
            settings.memoryBytes = std::size_t(cacheMiB) << 20;
            vcr::cache::configureProcessCaches(settings);
            cache = vcr::cache::processMemoryCache();
        }
        vc::snap::CornerInspection profile;
        const auto fit = [&](const auto& anchors, auto solve) {
            const auto volume = vc::snap::openCornerVolume(m7, options.volumeUuid, nullptr, cache);
            const auto scan = ct.empty() ? vc::snap::CornerVolume{}
                                         : vc::snap::openCornerVolume(ct, options.volumeUuid, &volume, cache);
            auto result = solve(anchors, *volume.array, options, review.empty() ? nullptr : &profile, scan.array.get());
            result.metadata().extra["corner_fit"]["anchors_xyz_level0"] = anchors;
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
        meta["corner_fit"]["point_ids"] = selected;
        if (scale) meta["corner_fit"]["source_scale"] = *scale;
        if (!dryRun) {
            // A contiguous strip keeps patches up to 641 x 641 readable
            // without decoding full 1024 x 1024 tiles.
            vcr::tifxyz::WriteOptions settings;
            settings.tile.reset();
            settings.compression = "none";
            settings.workers = 1;
            if (review.empty()) {
                vcr::tifxyz::write(target, surface, settings);
            } else {
                saveInspection(target, profile, surface, settings);
                std::cerr << "Keep the local review and any CT sections private.\n";
            }
            std::cerr << "Saved surface UUID " << surface.metadata().uuid << '\n';
        }
        // Keep private point coordinates inside the local output.
        auto diagnostics = meta.at("corner_fit");
        diagnostics.erase("anchors_xyz_level0");
        diagnostics.erase("editing"); // Individual corrections stay in the local review.
        std::cout << diagnostics.dump(2) << '\n';
        std::cerr << "Unreviewed proposal. Check the original CT, neighboring sheets and all four edges.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vc_surface_from_corners: " << e.what() << '\n';
        return 1;
    }
}
