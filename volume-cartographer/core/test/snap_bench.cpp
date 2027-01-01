// End-to-end comparison through the public Villa API. No solver internals.
#include "vc/core/util/SnapSurface.hpp"

#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>

namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little && sizeof(cv::Vec3f) == 12);

void require(bool ok, const std::string& message)
{
    if (!ok) throw std::runtime_error(message);
}

int number(std::string_view s)
{
    int value{};
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    require(error == std::errc{} && end == s.data() + s.size(), "expected an integer");
    return value;
}

double peakMiB()
{
    struct rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
#ifdef __APPLE__
    return double(usage.ru_maxrss) / 1048576.0;
#else
    return double(usage.ru_maxrss) / 1024.0;
#endif
}

void save(const std::string& path, const cv::Mat& data)
{
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    for (int r = 0; r < data.rows; ++r)
        out.write(reinterpret_cast<const char*>(data.ptr(r)), data.cols * data.elemSize());
    out.close();
}
}  // namespace

int main(int argc, char** argv) try
{
    require(argc >= 7, "usage: snap_bench ARRAY SEED_XYZ.f32 N RADIUS DELTA OUT_PREFIX "
                       "[--tile-size N] [--tile-overlap N] [--stream-tiles]");
    const int n = number(argv[3]), radius = number(argv[4]), delta = number(argv[5]);
    require(radius == 10 || radius == 42, "radius must be 10 or 42");
    require(delta == 1 || delta == 2, "delta must be 1 or 2");
    require(n >= 2 && n <= std::numeric_limits<int>::max() / n / (2 * radius + 1),
            "grid must be at least 2 by 2 and fit the solver's integer indexing");
    const auto count = std::size_t(n) * n;
    const std::string prefix = argv[6];
    for (const auto* suffix : {".xyz.f32", ".shifts.f32", ".json"})
        require(!fs::exists(prefix + suffix), "output already exists: " + prefix + suffix);
    require(fs::is_directory(argv[1]), "expected a local Zarr array directory");
    require(fs::file_size(argv[2]) == 12 * count, "seed must contain exactly N*N XYZ triples");
    cv::setNumThreads(1);
    cv::Mat_<cv::Vec3f> seed(n, n);
    std::ifstream input(argv[2], std::ios::binary);
    require(seed.isContinuous() && input.read(reinterpret_cast<char*>(seed.data), 12 * count),
            "could not read seed");
    require(cv::checkRange(seed), "nonfinite seed coordinate");
    QuadSurface surface(seed, cv::Vec2f(1.f, 1.f));
    cv::Mat_<std::uint8_t> pins(n, n, std::uint8_t(0));
    for (int r : {0, n - 1})
        for (int c : {0, n - 1}) pins(r, c) = 1;

    vcr::zarr::OpenOptions reader;
    reader.threads = 1;
    reader.cacheWrites = false;
    reader.activity = std::make_shared<vcr::ActivityMeter>();
    auto volume = vcr::zarr::openArray(argv[1], reader);
    require(volume.meta.shape.size() == 3, "expected a ZYX array");
    vc::snap::SnapOptions options;
    options.mode = vc::snap::SnapMode::Prediction;
    options.search_radius = float(radius);
    options.max_step_delta = delta;
    options.tile_size = 192;
    options.tile_overlap = 32;
    bool stream = false;
    for (int i = 7; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--stream-tiles") {
            stream = true;
        } else if (flag == "--tile-size" && i + 1 < argc) {
            options.tile_size = number(argv[++i]);
            require(options.tile_size > 0, "expected a positive tile size");
        } else if (flag == "--tile-overlap" && i + 1 < argc) {
            options.tile_overlap = number(argv[++i]);
            require(options.tile_overlap >= 0, "expected nonnegative overlap");
        } else {
            throw std::invalid_argument("unknown or incomplete benchmark option");
        }
    }
    cv::Mat_<float> shifts;
    const double before = peakMiB();
    const auto start = Clock::now();
    const auto cpuStart = std::clock();
    const auto result = stream
        ? vc::snap::snapSurfaceStreamed(surface, volume, {}, options, &pins, &shifts)
        : vc::snap::snapSurface(surface, volume, {}, options, &pins, &shifts);
    const auto cpuEnd = std::clock();
    const double wall = std::chrono::duration<double>(Clock::now() - start).count();
    const double peak = peakMiB();
    require(cpuStart != std::clock_t(-1) && cpuEnd >= cpuStart, "CPU clock unavailable");

    const auto& xyz = *static_cast<const QuadSurface&>(surface).rawPointsPtr();
    require(result.valid_vertices == count && result.snapped_vertices == count,
            "expected a dense grid with a usable normal at every vertex");
    require(xyz.rows == n && xyz.cols == n && shifts.rows == n && shifts.cols == n,
            "unexpected output dimensions");
    require(cv::checkRange(xyz) && cv::checkRange(shifts), "nonfinite output");
    require(result.max_neighbor_step_layers <= delta, "discrete neighbor bound exceeded");
    std::size_t moved = 0;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            require(std::abs(shifts(r, c)) <= radius, "shift outside search window");
            moved += shifts(r, c) != 0.f;
            if (pins(r, c)) {
                require(shifts(r, c) == 0.f && xyz(r, c) == seed(r, c), "a corner moved");
            }
        }
    }

    auto report = result.toJson();
    report.erase("elapsed_seconds");
    for (const auto& value : report)
        require(value.is_number() && std::isfinite(value.get<double>()), "nonfinite report field");
    Json record = {
        {"n", n}, {"radius", radius}, {"delta", delta}, {"mode", "prediction"},
        {"tile_size", options.tile_size}, {"tile_overlap", options.tile_overlap},
        {"step", options.step}, {"subvoxel", options.subvoxel}, {"sample_order", options.sample_order},
        {"smooth_weight", options.smooth_weight}, {"anchor_weight", options.anchor_weight},
        {"signal_sigma", options.signal_sigma}, {"on_sheet_threshold", options.on_sheet_threshold},
        {"shape_zyx", volume.meta.shape}, {"chunks_zyx", volume.meta.chunks}, {"dtype", volume.meta.dtype},
        {"pins_exact", 4}, {"nonzero_shifts", moved}, {"report", report}
    };
    save(prefix + ".xyz.f32", xyz);
    save(prefix + ".shifts.f32", shifts);
    std::ofstream receipt;
    receipt.exceptions(std::ios::failbit | std::ios::badbit);
    receipt.open(prefix + ".json");
    receipt << record.dump(2) << '\n';
    receipt.close();

    // Keep machine-dependent counters out of the three exact comparison files.
    if (stream) {
        record["stream_tiles_requested"] = true;
        record["stream_tiles_active"] = n > options.tile_size;
    }
    record["cpu_s"] = double(cpuEnd - cpuStart) / CLOCKS_PER_SEC;
    record["wall_s"] = wall;
    record["peak_mib"] = peak;
    record["before_mib"] = before;
    record["disk_completed"] = reader.activity->disk_completed.load();
    std::cout << record.dump() << '\n';
    return 0;
}
catch (const std::exception& e) {
    std::cerr << "snap_bench: " << e.what() << '\n';
    return 1;
}
