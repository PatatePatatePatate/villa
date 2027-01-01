#include "vc/core/types/Volume.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/SnapSurface.hpp"

#include <boost/program_options.hpp>
#include <nlohmann/json.hpp>
#include <omp.h>
#include <vc_reader/cache.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_metadata.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <optional>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace po = boost::program_options;

namespace {

// source.resolution of a derived store's metadata (surface predictions record the CT level
// they were computed from there), as an integer level; nullopt when absent.
std::optional<int> sourceResolution(const nlohmann::json& doc)
{
    if (!doc.is_object() || !doc.contains("source") || !doc["source"].is_object()) {
        return std::nullopt;
    }
    const auto& src = doc["source"];
    if (!src.contains("resolution")) {
        return std::nullopt;
    }
    const auto& res = src["resolution"];
    try {
        if (res.is_number_integer()) {
            return res.get<int>();
        }
        if (res.is_string()) {
            return std::stoi(res.get<std::string>());
        }
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

int detectVolumeBaseLevel(const Volume& volume, const std::string& location)
{
    if (auto r = sourceResolution(volume.metadata())) {
        return std::clamp(*r, 0, 16);
    }
    try {
        const auto meta = vcr::zarr::storeMetadata(volume.sourceLocation(), volume.uncachedSourceOpenOptions());
        for (const char* name : {"meta.json", "metadata.json"}) {
            if (meta.documents.contains(name)) {
                if (auto r = sourceResolution(meta.documents[name])) {
                    return std::clamp(*r, 0, 16);
                }
            }
        }
    } catch (const std::exception&) {
    }
    (void)location;
    return 0;
}

// A report must not replace a channel or metadata file. Check once before
// saving, then again with actual output directories for filesystem aliases.
void validateReport(const std::filesystem::path& report,
                    const std::vector<std::string>& directories)
{
    namespace fs = std::filesystem;
    if (report.empty()) {
        return;
    }
    if (fs::is_symlink(report) || (fs::exists(report) && !fs::is_regular_file(report))) {
        throw std::invalid_argument("Report must be a regular file");
    }
    const auto target = fs::weakly_canonical(fs::absolute(report));
    for (const auto& dir : directories) {
        if (dir.empty() || dir.find("://") != std::string::npos) {
            continue;
        }
        const auto root = fs::weakly_canonical(fs::absolute(dir));
        auto p = target;
        for (;;) {
            if (p == root || (fs::exists(root) && fs::exists(p) && fs::equivalent(p, root))) {
                throw std::invalid_argument("Report must be outside surface and volume directories");
            }
            if (p == p.root_path()) {
                break;
            }
            p = p.parent_path();
        }
    }
}

// Deliberately use triples. JSON null erases a constraint, while zero
// pins the original vertex. Reject nonintegers and out-of-range values
// before converting, including unsigned values that would wrap to int.
std::vector<vc::snap::SnapGuide> readGuides(const std::string& path)
{
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open guide script: " + path);
    }
    const auto doc = nlohmann::json::parse(input);
    if (!doc.is_array() || doc.empty()) {
        throw std::invalid_argument("Guide script must be a nonempty JSON array");
    }
    auto integer = [](const nlohmann::json& v) {
        if (v.is_number_unsigned()) {
            if (v.get<std::uint64_t>() <= std::numeric_limits<int>::max()) {
                return v.get<int>();
            }
        } else if (v.is_number_integer()) {
            const auto x = v.get<std::int64_t>();
            if (x >= std::numeric_limits<int>::min() && x <= std::numeric_limits<int>::max()) {
                return static_cast<int>(x);
            }
        }
        throw std::invalid_argument("Guide values must be representable integers");
    };
    std::vector<vc::snap::SnapGuide> result;
    result.reserve(doc.size());
    for (const auto& a : doc) {
        if (!a.is_array() || a.size() != 3) {
            throw std::invalid_argument("Expected [row, column, signed steps or null] per guide");
        }
        result.push_back({integer(a[0]), integer(a[1]), std::nullopt});
        if (!a[2].is_null()) {
            result.back().offset = integer(a[2]);
        }
    }
    return result;
}

}  // namespace

int main(int argc, char* argv[])
{
    std::string input_path;
    std::string output_path;
    std::string volume_path;
    std::string mode_str = "prediction";
    std::string report_path;
    std::string guide_path;
    int level_idx = 0;
    int volume_base_level = -1;
    float search_radius = 10.0f;
    float step = 1.0f;
    int max_delta = 1;
    float smooth_weight = 0.08f;
    float anchor_weight = 0.15f;
    float signal_sigma = 1.5f;
    float on_sheet_threshold = 0.20f;
    int tile_size = 192;
    int tile_overlap = 32;
    int threads = 0;
    bool no_subvoxel = false;
    bool dry_run = false;
    bool greedy_baseline = false;

    po::options_description desc(
        "vc_snap_surface: 3D surface-to-sheet graph-cut snapper\n\nOptions");
    desc.add_options()
        ("help,h", "Show this help message")
        ("input,i", po::value<std::string>(&input_path)->required(),
            "Input .tifxyz surface directory")
        ("output,o", po::value<std::string>(&output_path),
            "New .tifxyz directory or the input directory for an in-place edit")
        ("volume,v", po::value<std::string>(&volume_path)->required(),
            "Volume Zarr path or URL (local, s3://, https://)")
        ("level", po::value<int>(&level_idx)->default_value(0),
            "Pyramid level index inside the Zarr volume (default: 0)")
        ("volume-base-level", po::value<int>(&volume_base_level)->default_value(-1),
            "The volume's level 0 is the 2^N block-reduced level N of the surface's level-0 frame "
            "(e.g. 2 for an -L2 surface prediction). -1 = auto from the store's metadata.json "
            "source.resolution, else 0")
        ("mode", po::value<std::string>(&mode_str)->default_value("prediction"),
            "Signal mode: prediction | ct-peak | ct-recto")
        ("search-radius", po::value<float>(&search_radius)->default_value(10.0f),
            "Normal search half-width in level-0 voxels (default: 10)")
        ("step", po::value<float>(&step)->default_value(1.0f),
            "Normal sampling step in level-0 voxels (default: 1.0)")
        ("max-delta", po::value<int>(&max_delta)->default_value(1),
            "Limit on neighboring integer layer differences before subvoxel refinement")
        ("smooth-weight", po::value<float>(&smooth_weight)->default_value(0.08f),
            "Soft L1 smoothness penalty weight (default: 0.08)")
        ("anchor-weight", po::value<float>(&anchor_weight)->default_value(0.15f),
            "Quadratic anchor weight toward t=0 (default: 0.15)")
        ("signal-sigma", po::value<float>(&signal_sigma)->default_value(1.5f),
            "Gaussian smoothing of the signal along the normal, in layers; centres thick "
            "prediction bands (0 = off, default: 1.5)")
        ("on-sheet-threshold", po::value<float>(&on_sheet_threshold)->default_value(0.20f),
            "Signal threshold for before/after on-sheet fraction metrics (default: 0.20)")
        ("no-subvoxel", po::bool_switch(&no_subvoxel),
            "Disable 3-point parabolic sub-voxel peak refinement")
        ("tile-size", po::value<int>(&tile_size)->default_value(192),
            "Tile size for approximate solving (0 = exact global minimum of quantized discrete costs)")
        ("tile-overlap", po::value<int>(&tile_overlap)->default_value(32),
            "Tile overlap halo in vertices (default: 32)")
        ("threads", po::value<int>(&threads)->default_value(0),
            "OpenMP thread count (0 = default)")
        ("guide-script", po::value<std::string>(&guide_path),
            "JSON array of [row, column, signed steps or null] updates on one global cut (--tile-size 0)")
        ("report", po::value<std::string>(&report_path),
            "Write JSON metrics report to this path")
        ("dry-run", po::bool_switch(&dry_run),
            "Run snapping and report metrics without writing output surface")
        ("greedy-baseline", po::bool_switch(&greedy_baseline),
            "Use per-vertex argmin baseline instead of graph-cut (for A/B comparison)");

    po::variables_map vm;
    try {
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return EXIT_SUCCESS;
        }
        po::notify(vm);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n" << desc << "\n";
        return EXIT_FAILURE;
    }

    if (!dry_run && output_path.empty()) {
        std::cerr << "Error: --output is required unless --dry-run is specified\n";
        return EXIT_FAILURE;
    }

    if (threads > 0) {
        omp_set_num_threads(threads);
    }

    vc::snap::SnapOptions options;
    try {
        options.mode = vc::snap::parseSnapMode(mode_str);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
    options.search_radius = search_radius;
    options.step = step;
    options.max_step_delta = max_delta;
    options.smooth_weight = smooth_weight;
    options.anchor_weight = anchor_weight;
    options.signal_sigma = signal_sigma;
    options.on_sheet_threshold = on_sheet_threshold;
    options.subvoxel = !no_subvoxel;
    options.tile_size = tile_size;
    options.tile_overlap = tile_overlap;
    options.greedy_baseline = greedy_baseline;

    try {
        std::vector<vc::snap::SnapGuide> guides;
        if (vm.count("guide-script")) {
            if (tile_size != 0 || greedy_baseline) {
                throw std::invalid_argument("--guide-script requires --tile-size 0 and graph cut");
            }
            guides = readGuides(guide_path);
            if (!report_path.empty() && std::filesystem::exists(report_path) &&
                std::filesystem::equivalent(report_path, guide_path)) {
                throw std::invalid_argument("Refusing to overwrite the guide script with the report");
            }
        }
        const std::vector<std::string> data_paths{input_path, volume_path, output_path};
        validateReport(report_path, data_paths);
        constexpr std::size_t kCacheBytes = 2ull * 1024ull * 1024ull * 1024ull;
        vcr::cache::configureProcessCaches({.memoryBytes = kCacheBytes});

        QuadSurface surface(input_path);
        const bool in_place = !dry_run && std::filesystem::exists(output_path);
        if (in_place && !std::filesystem::equivalent(input_path, output_path)) {
            throw std::runtime_error("Output directory already exists: " + output_path);
        }

        std::shared_ptr<Volume> volume = Volume::Open(volume_path);
        const vcr::zarr::OpenedArray source = volume->openLevel(level_idx);
        if (volume_base_level < 0) {
            volume_base_level = detectVolumeBaseLevel(*volume, volume_path);
        }
        // The surface's level-0 frame inside the volume's level 0 (identity for N = 0).
        const vcr::zarr::LevelPlacement working = vc::snap::surfaceFramePlacement(volume_base_level);
        std::cout << "Volume: " << volume_path << " level " << level_idx << " (volume base level "
                  << volume_base_level << ", dtype " << source.meta.dtype << ")\n";

        vc::snap::GuidedSnapReport result;
        if (guides.empty()) {
            result.surface = vc::snap::snapSurface(surface, source, working, options);
        } else {
            const auto level = vcr::zarr::gridLevel(source, working);
            result = vc::snap::snapSurfaceWithGuides(surface, level, options, guides);
            std::cout << "Applied " << result.steps.size() << " guide operations\n";
        }
        const auto& report = result.surface;

        std::cout << std::fixed << std::setprecision(4)
                  << "vc_snap_surface (" << vc::snap::snapModeName(options.mode)
                  << (options.greedy_baseline ? ", greedy-baseline" : ", graph-cut") << "):\n"
                  << "  valid_vertices:           " << report.valid_vertices << "\n"
                  << "  snapped_vertices:         " << report.snapped_vertices << "\n"
                  << "  before_mean_signal:       " << report.before_mean_signal << "\n"
                  << "  after_mean_signal:        " << report.after_mean_signal << "\n"
                  << "  before_on_sheet_frac:     " << report.before_on_sheet_frac << "\n"
                  << "  after_on_sheet_frac:      " << report.after_on_sheet_frac << "\n"
                  << "  mean_abs_shift_voxels:    " << report.mean_abs_shift_voxels << "\n"
                  << "  p95_abs_shift_voxels:     " << report.p95_abs_shift_voxels << "\n"
                  << "  max_abs_shift_voxels:     " << report.max_abs_shift_voxels << "\n"
                  << "  max_neighbor_step_layers: " << report.max_neighbor_step_layers << "\n"
                  << "  max_neighbor_step_voxels: " << report.max_neighbor_step_voxels << "\n"
                  << "  elapsed_seconds:          " << report.elapsed_seconds << "\n";

        if (!dry_run && !in_place) {
            surface.saveAsNew(output_path);
        }

        if (!report_path.empty()) {
            const std::filesystem::path rp(report_path);
            validateReport(rp, data_paths);
            if (!rp.parent_path().empty()) {
                std::filesystem::create_directories(rp.parent_path());
            }
            nlohmann::json j = report.toJson();
            j["input"] = input_path;
            j["output"] = dry_run ? "" : output_path;
            j["volume"] = volume_path;
            j["level"] = level_idx;
            j["volume_base_level"] = volume_base_level;
            j["mode"] = vc::snap::snapModeName(options.mode);
            j["greedy_baseline"] = options.greedy_baseline;
            j["search_radius"] = options.search_radius;
            j["step"] = options.step;
            j["max_step_delta"] = options.max_step_delta;
            j["smooth_weight"] = options.smooth_weight;
            j["anchor_weight"] = options.anchor_weight;
            j["signal_sigma"] = options.signal_sigma;
            j["subvoxel"] = options.subvoxel;
            j["tile_size"] = options.tile_size;
            for (std::size_t i = 0; i < result.steps.size(); ++i) {
                const auto& s = result.steps[i];
                const auto& g = guides[i];
                j["guide_steps"].push_back({
                    {"row", g.row}, {"column", g.column},
                    {"requested", g.offset ? nlohmann::json(*g.offset) : nlohmann::json(nullptr)},
                    {"before", s.before}, {"after", s.after}, {"changed", s.update.changed},
                    {"solves", s.update.solves}, {"last_area", s.update.lastArea},
                    {"used_full_grid", s.update.usedFullGrid}});
            }

            vcr::zarr::atomicWrite(rp, j.dump(2) + "\n");
        }

        if (in_place) {
            surface.save(output_path, true);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
