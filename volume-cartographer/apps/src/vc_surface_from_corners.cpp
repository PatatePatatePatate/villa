#include "corners/CornerPoints.hpp"
#include "corners/CornerSurface.hpp"

#include <boost/program_options.hpp>
#include <vc_reader/cache.hpp>
#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace po = boost::program_options;

int main(int argc, char** argv)
{
    std::string input, m7, output;
    std::vector<std::string> selected;
    vc::snap::CornerOptions options;
    bool dryRun = false;
    po::options_description help(
        "Propose one unreviewed surface from four ordered VC3D points on the same sheet");
    help.add_options()
        ("help,h", "Show this help")
        ("points,p", po::value(&input)->required(), "VC3D v1 point collection JSON")
        ("ids", po::value(&selected)->multitoken()->required(),
            "Top left, top right, bottom left, bottom right. Use IDs or collection/ID pairs")
        ("volume-uuid", po::value(&options.volumeUuid)->required(), "Target catalog volume ID")
        ("source-scale", po::value<double>(), "Scale of exported XYZ relative to volume XYZ if missing in JSON")
        ("m7", po::value(&m7)->required(), "Local registered uint8 ZYX M7 store root (level zero)")
        ("rows", po::value<int>(), "Knot rows (21 to 181). Default uses the mean side length")
        ("cols", po::value<int>(), "Knot columns (21 to 181). Default uses the mean side length")
        ("allow-sparse", po::bool_switch(&options.allowSparse), "Treat absent M7 chunks as intentional Zarr fill")
        ("output,o", po::value(&output), "New tifxyz directory outside the M7 array")
        ("dry-run", po::bool_switch(&dryRun), "Print diagnostics without writing a surface");
    try {
        po::variables_map args;
        po::store(po::parse_command_line(argc, argv, help), args);
        if (args.count("help")) {
            std::cout << help << '\n';
            return 0;
        }
        po::notify(args);
        if (selected.size() != 4) throw std::invalid_argument("specify four ordered --ids");
        if (!fs::is_directory(m7)) throw std::invalid_argument("expected a local M7 array directory");
        if (dryRun != output.empty()) throw std::invalid_argument("choose either --output or --dry-run");
        if (!dryRun) {
            if (fs::exists(fs::symlink_status(output))) throw std::invalid_argument("output already exists");
            const auto source = fs::canonical(m7), dest = fs::weakly_canonical(fs::absolute(output));
            if (std::mismatch(source.begin(), source.end(), dest.begin(), dest.end()).first == source.end())
                throw std::invalid_argument("keep the output outside the input array");
        }
        std::optional<double> scale;
        if (args.count("source-scale")) scale = args.at("source-scale").as<double>();
        if (args.count("rows")) options.rows = args.at("rows").as<int>();
        if (args.count("cols")) options.cols = args.at("cols").as<int>();
        std::array<std::string, 4> ids;
        std::copy(selected.begin(), selected.end(), ids.begin());
        const auto corners = vc::snap::loadCornerPoints(input, ids, options.volumeUuid, scale);
        vcr::cache::ProcessCacheSettings cache;
        cache.memoryBytes = 256u << 20;
        vcr::cache::configureProcessCaches(cache);
        const auto volume = vc::snap::openCornerVolume(m7, options.volumeUuid);
        auto surface = vc::snap::surfaceFromCorners(corners, *volume, options);
        auto& meta = surface.metadata().extra;
        meta["corner_fit"]["point_ids"] = ids;
        meta["corner_fit"]["anchors_xyz_level0"] = corners;
        if (scale) meta["corner_fit"]["source_scale"] = *scale;
        if (!dryRun) {
            // At most 181 x 181. A contiguous strip keeps even the smallest
            // patches readable without decoding full 1024 x 1024 tiles.
            vcr::tifxyz::WriteOptions settings;
            settings.tile.reset();
            settings.compression = "none";
            settings.workers = 1;
            vcr::tifxyz::write(output, surface, settings);
        }
        // Keep private point coordinates inside the local output.
        auto diagnostics = meta.at("corner_fit");
        diagnostics.erase("anchors_xyz_level0");
        std::cout << diagnostics.dump(2) << '\n';
        std::cerr << "Unreviewed proposal. Check the original CT, neighboring sheets and all four edges.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vc_surface_from_corners: " << e.what() << '\n';
        return 1;
    }
}
