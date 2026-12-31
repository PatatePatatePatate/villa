#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerSurface.hpp"
#include "support/TempDir.hpp"

#include <vc_reader/zarr_write.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace vc::snap;

const CornerCoordinates plane{{{8, 6, 48}, {66, 6, 48}, {8, 50, 48}, {66, 50, 48}}};

struct Fixture {
    vc::test::TempDir tmp{"corner_surface"};
    fs::path root = tmp.path / "m7.zarr";
    CornerOptions options;

    explicit Fixture(bool omitSecond = false, int fill = 0)
    {
        options.volumeUuid = "synthetic";
        vcr::zarr::CreateOptions cfg;
        cfg.shape = {104, 56, 80};
        cfg.chunks = {52, 56, 80};
        cfg.fillValue = fill;
        cfg.compressor = "none";
        auto writer = vcr::zarr::Writer::create(root / "0", cfg);
        std::vector<std::uint8_t> data(52 * 56 * 80);
        // Flat horizontal sheet at Z = 48. XYZ and ZYX swaps are observable.
        std::fill_n(data.begin() + 48 * 56 * 80, 56 * 80, 255);
        writer.writeChunk({0, 0, 0}, data.data(), data.size());
        if (!omitSecond) {
            std::fill(data.begin(), data.end(), 0);
            writer.writeChunk({1, 0, 0}, data.data(), data.size());
        }
    }

    auto open() const { return openCornerVolume(root, options.volumeUuid).array; }
};
} // namespace

TEST_CASE("A rectangular M7 fit round-trips exactly through tifxyz and keeps its review status")
{
    Fixture f;
    auto volume = f.open();
    auto out = surfaceFromCorners(plane, *volume, f.options);
    REQUIRE(out.rows() == 23);
    REQUIRE(out.cols() == 30);
    for (int r = 0; r < 23; ++r)
        for (int c = 0; c < 30; ++c) {
            const auto i = 3 * (r * 30 + c);
            CHECK(std::abs(out.xyz()[i] - (8 + 2 * c)) < 1e-4);
            CHECK(std::abs(out.xyz()[i + 1] - (6 + 2 * r)) < 1e-4);
            CHECK(std::abs(out.xyz()[i + 2] - 48) < 0.1);
        }
    const auto path = f.tmp.path / "proposal.tifxyz";
    vcr::tifxyz::WriteOptions settings;
    settings.tile.reset();
    settings.compression = "none";
    settings.workers = 1;
    vcr::tifxyz::write(path, out, settings);
    const auto read = vcr::tifxyz::read(path.string());
    CHECK(read.xyz() == out.xyz());
    CHECK(read.metadata().scale[0] == 0.5);
    CHECK(read.metadata().scale[1] == 0.5);
    CHECK(read.metadata().extra.at("review_status") == "unreviewed");
    CHECK(read.metadata().extra.at("volume_uuid") == "synthetic");
    CHECK(read.metadata().extra.at("corner_fit").at("m7_support") == 1.0);
    CHECK_THROWS(vcr::tifxyz::write(path, out, settings));
}

TEST_CASE("Inspection keeps CT out of the fit and uses depth-fastest samples")
{
    Fixture f;
    const auto volume = f.open();
    const auto expected = surfaceFromCorners(plane, *volume, f.options);
    CornerInspection review;
    const auto proposed = surfaceFromCorners(plane, *volume, f.options, &review);
    CHECK(proposed.xyz() == expected.xyz());
    REQUIRE(review.offsets.size() == 23 * 30);
    REQUIRE(review.m7.size() == 23 * 30 * 89);
    CHECK(review.ct.empty());
    for (int i = 0; i < 23 * 30; ++i) {
        CHECK(review.m7[89 * i + 44] == 255);
        CHECK(review.m7[89 * i + 43] == 0);
        CHECK(std::abs(review.offsets[i]) < 0.1);
    }

    vcr::zarr::CreateOptions cfg;
    cfg.shape = cfg.chunks = {104, 56, 80};
    cfg.compressor = "none";
    cfg.dtype = "<u2";
    const auto root = f.tmp.path / "ct.zarr";
    auto writer = vcr::zarr::Writer::create(root / "0", cfg);
    std::vector<std::uint16_t> ct(104 * 56 * 80);
    for (int z = 0; z < 104; ++z)
        std::fill_n(ct.begin() + z * 56 * 80, 56 * 80, 1000 + z * 90);
    writer.writeChunk({0, 0, 0}, reinterpret_cast<const std::uint8_t*>(ct.data()), ct.size() * sizeof(ct[0]));
    auto scan = openCornerVolume(root, f.options.volumeUuid).array;
    const auto inspected = surfaceFromCorners(plane, *volume, f.options, &review, scan.get());
    CHECK(inspected.xyz() == expected.xyz());
    REQUIRE(review.ct.size() == review.m7.size());
    CHECK(review.ct.front() == 0);
    CHECK(review.ct[88] == 255);
    CHECK(review.ct[44] >= 127);
    CHECK(review.ct[44] <= 128);
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options, nullptr, scan.get()), std::invalid_argument);
    CHECK_THROWS_AS(surfaceFromCorners(plane, *scan, f.options), std::invalid_argument);
    scan->placement.offset[0] = 4;
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options, &review, scan.get()), std::invalid_argument);
}

TEST_CASE("Trilinear sampling at saturation on a tilted subvoxel lattice")
{
    Fixture f;
    vcr::zarr::CreateOptions cfg;
    cfg.shape = {104, 56, 80};
    cfg.chunks = cfg.shape;
    cfg.compressor = "none";
    f.root = f.tmp.path / "band.zarr";
    auto writer = vcr::zarr::Writer::create(f.root / "0", cfg);
    std::vector<std::uint8_t> data(104 * 56 * 80);
    std::fill_n(data.begin() + 41 * 56 * 80, 16 * 56 * 80, 255);
    writer.writeChunk({0, 0, 0}, data.data(), data.size());
    const CornerCoordinates corners{{{8.18, 6.05, 48.6}, {66.03, 6.51, 49.7},
                                      {8.91, 50.09, 49.3}, {66.41, 50.34, 50.2}}};
    const auto out = surfaceFromCorners(corners, *f.open(), f.options);
    CHECK(out.metadata().extra.at("corner_fit").at("m7_support") == 1.0);
}

TEST_CASE("Reject crossed, nearly collinear, badly scaled or clipped normal searches")
{
    Fixture f;
    auto volume = f.open();
    auto corners = plane;
    std::swap(corners[0], corners[1]);
    CHECK_THROWS_AS(surfaceFromCorners(corners, *volume, f.options), std::invalid_argument);
    corners = {{{0, 1, 48}, {41, 1, 48}, {41, 1.01, 48}, {82, 1.01, 48}}};
    CHECK_THROWS_AS(surfaceFromCorners(corners, *volume, f.options), std::invalid_argument);
    corners = plane;
    for (auto& p : corners) p[2] = 43;
    CHECK_THROWS_AS(surfaceFromCorners(corners, *volume, f.options), std::out_of_range);
    f.options.cols = 80;
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options), std::invalid_argument);
    f.options.cols.reset();
    volume->placement.scale[0] = 2;
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options), std::invalid_argument);
    volume->placement.scale[0] = 1;
    volume->meta.chunks.clear();
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options), std::invalid_argument);
}

TEST_CASE("Only intentional zero fill can stand in for absent prediction chunks")
{
    Fixture f(true);
    auto volume = f.open();
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options), std::runtime_error);
    f.options.allowSparse = true;
    const auto out = surfaceFromCorners(plane, *volume, f.options);
    CHECK(out.metadata().extra.at("corner_fit").at("allow_sparse") == true);
    Fixture filled(true, 255);
    auto other = filled.open();
    CHECK_THROWS_AS(surfaceFromCorners(plane, *other, f.options), std::invalid_argument);
}

TEST_CASE("Sparse mode still rejects a damaged prediction chunk")
{
    Fixture f;
    fs::resize_file(f.root / "0" / "1.0.0", 3);
    auto volume = f.open();
    f.options.allowSparse = true;
    CHECK_THROWS_AS(surfaceFromCorners(plane, *volume, f.options), std::runtime_error);
}

TEST_CASE("Reject conflicting coordinate frames at either M7 scope")
{
    Fixture f;
    const auto array = f.root / "0";
    using Json = nlohmann::json;
    const auto translation = Json::array({{{"type", "translation"}, {"translation", {0, 0, 2}}}});
    for (const auto& path : {f.root, array}) {
        vcr::zarr::writeAttributes(path, {{"coordinates", {{"volume_uuid", "other"}}}});
        CHECK_THROWS_AS(f.open(), std::invalid_argument);
        vcr::zarr::writeAttributes(path, {{"scale_factor", 0.5}});
        CHECK_THROWS_AS(f.open(), std::invalid_argument);
        vcr::zarr::writeAttributes(path, {{"origin_xyz", {1, 2, 3}}});
        CHECK_THROWS_AS(f.open(), std::invalid_argument);
        vcr::zarr::writeAttributes(path, {{"coordinateTransformations", translation}});
        CHECK_THROWS_AS(f.open(), std::invalid_argument);
        vcr::zarr::writeAttributes(path, {{"coordinates", {{"volume_uuid", "synthetic"}}},
                                          {"scale_factor", 1}, {"origin_xyz", {0, 0, 0}}});
        REQUIRE(f.open() != nullptr);
    }
}

TEST_CASE("Use the store root, correct axes and the matching volume")
{
    Fixture f;
    CHECK_THROWS_AS(openCornerVolume(f.root / "0", "synthetic"), std::invalid_argument);
    vcr::zarr::writeAttributes(f.root / "0", {{"volume_uuid", "other"}});
    CHECK_THROWS_AS(f.open(), std::invalid_argument);
    vcr::zarr::writeAttributes(f.root / "0", {{"_ARRAY_DIMENSIONS", {"x", "y", "z"}}});
    CHECK_THROWS_AS(f.open(), std::invalid_argument);
    vcr::zarr::writeAttributes(f.root / "0", {{"_ARRAY_DIMENSIONS", {"z", "y", "x"}}});
    REQUIRE(f.open() != nullptr);
}
