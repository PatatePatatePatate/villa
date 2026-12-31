#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerSurface.hpp"
#include "CornerGrid.hpp"
#include "CornerReview.hpp"
#include "support/TempDir.hpp"

#include <vc_reader/zarr_write.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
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
    const auto& fit = read.metadata().extra.at("corner_fit");
    CHECK(fit.at("m7_support") == 1.0);
    CHECK(fit.at("mean_support_gap") == 0.0);
    CHECK(fit.at("review_priority") == 0.0);
    CHECK_THROWS(vcr::tifxyz::write(path, out, settings));
}

TEST_CASE("Low M7 support sets a review order without moving the surface")
{
    constexpr int h = 41, w = 61;
    std::vector<float> m7(h * w * 89, 0), offsets(h * w, 0);
    const auto empty = cornerReview(h, w, m7, offsets);
    CHECK(empty.priority == 10.0);
    CHECK(empty.rms == 0.0);
    CHECK(empty.weakCell[0] == h / 2);
    CHECK(empty.weakCell[1] == w / 2);
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c) {
            const bool low = std::abs(r - 8) <= 5 && std::abs(c - 42) <= 5;
            m7[89 * (r * w + c) + (low ? 48 : 44)] = 1;
        }
    const auto flat = cornerReview(h, w, m7, offsets);
    CHECK(flat.priority == flat.gap);
    CHECK(std::abs(flat.gap - 121. * 4 / (h * w)) < 1e-12);
    CHECK(flat.weakCell[0] == 8);
    CHECK(flat.weakCell[1] == 42);
    offsets[8 * w + 42] = 0.5f;
    const auto peak = cornerReview(h, w, m7, offsets);
    const double rms = std::sqrt(0.25 * (1. / ((h - 1) * w) + 1. / (h * (w - 1))));
    CHECK(std::abs(peak.gap - (121. * 4 - .5) / (h * w)) < 1e-12);
    CHECK(std::abs(peak.priority - peak.gap * .5 / rms) < 1e-12);
    CHECK(offsets[8 * w + 42] == .5f);
}

TEST_CASE("Review bounds and subvoxel interpolation match the native profile convention")
{
    constexpr int h = 21, w = 30;
    std::vector<float> m7(h * w * 89, 0), z(h * w, 0);
    for (int i = 0; i < h * w; ++i) {
        z[i] = i % 2 ? -42.f : 41.5f;
        m7[i * 89 + (i % 2 ? 2 : 86)] = .5f;
    }
    CHECK(cornerReview(h, w, m7, z).gap == 0.0);
    CHECK_THROWS_AS(cornerReview(w, w, m7, z), std::invalid_argument);
    z[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(cornerReview(h, w, m7, z), std::invalid_argument);
    z[0] = -42.1f;
    CHECK_THROWS_AS(cornerReview(h, w, m7, z), std::invalid_argument);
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

TEST_CASE("Only compatible level-zero volume declarations can coexist")
{
    Fixture f;
    const auto array = f.root / "0";
    using Json = nlohmann::json;
    for (const auto& path : {f.root, array}) {
        for (const auto* field : {"xyz_origin", "offset", "origin", "coordinate_binding"}) {
            vcr::zarr::writeAttributes(path, {{field, {0, 1, 0}}});
            CHECK_THROWS_AS(f.open(), std::invalid_argument);
        }
        vcr::zarr::writeAttributes(path, {{"level", 1}});
        CHECK_THROWS_AS(f.open(), std::invalid_argument);
        vcr::zarr::writeAttributes(path, {{"axes", {"z", "y", "x"}}, {"_ARRAY_DIMENSIONS", {"x", "y", "z"}}});
        CHECK_THROWS_AS(f.open(), std::invalid_argument);
        vcr::zarr::writeAttributes(path, {{"axes", {"z", "y", "x"}}, {"_ARRAY_DIMENSIONS", {"z", "y", "x"}},
                                         {"offset", {0, 0, 0}}, {"level", 0}});
        REQUIRE(f.open() != nullptr);
    }
    const auto transform = Json::array({{{"type", "scale"}, {"scale", {3.2, 3.2, 3.2}}}});
    vcr::zarr::writeAttributes(array, {{"coordinateTransformations", transform}});
    CHECK_THROWS_AS(f.open(), std::invalid_argument);
}

TEST_CASE("A repeated physical calibration on the first level keeps the series units")
{
    Fixture f;
    using Json = nlohmann::json;
    const auto transform = Json::array({{{"type", "scale"}, {"scale", {3.2, 3.2, 3.2}}}});
    auto axes = Json::array();
    for (const auto* name : {"z", "y", "x"})
        axes.push_back({{"name", name}, {"type", "space"}, {"unit", "micrometer"}});
    const auto sets = Json::array({{{"path", "0"}, {"coordinateTransformations", transform}}});
    const auto scales = Json::array({{{"axes", axes}, {"datasets", sets}}});
    vcr::zarr::writeAttributes(f.root, {{"multiscales", scales}});
    const auto first = openCornerVolume(f.root, f.options.volumeUuid);
    REQUIRE(first.spacingUm.has_value());
    CHECK(first.spacingUm->at(0) == 3.2);
    vcr::zarr::writeAttributes(f.root / "0", {{"coordinateTransformations", transform}});
    const auto repeated = openCornerVolume(f.root, f.options.volumeUuid, &first);
    CHECK(repeated.spacingUm == first.spacingUm);
}

TEST_CASE("A comparison needs inspection and the path grid must match its guide count")
{
    Fixture f;
    const auto volume = f.open();
    CornerInspection review;
    f.options.comparePaths = true;
    CHECK_THROWS_AS((void)surfaceFromCorners(plane, *volume, f.options), std::invalid_argument);
    CHECK_THROWS_AS((void)surfaceFromCorners(plane, *volume, f.options, &review), std::invalid_argument);
    f.options.pathConsensus = true;
    f.options.comparePaths = false;
    CHECK_THROWS_AS((void)surfaceFromCorners(plane, *volume, f.options), std::invalid_argument);
    CHECK(review.offsets.empty());
    CHECK(review.alternativeOffsets.empty());
}

TEST_CASE("A curved guide grid uses cardinal cubics across the central lines")
{
    GuideCoordinates points;
    for (int j = 0; j < 9; ++j)
        points[j] = {20.0 + 160 * (j % 3), 20.0 + 160 * (j / 3),
                     70.0 + (j % 3 == 1 ? 32 : 0) + (j / 3 == 1 ? 8 : 0)};
    std::vector<float> xyz(3 * 161 * 161), normals(xyz.size());
    sampleGuideGrid(points, xyz, normals);
    for (int j = 0; j < 9; ++j)
        for (int a = 0; a < 3; ++a)
            CHECK(xyz[3 * ((j / 3) * 80 * 161 + (j % 3) * 80) + a] == points[j][a]);
    // The midpoint of the first edge receives 11/16 of its height change.
    CHECK(xyz[3 * 40 + 2] == 92.0f);
    CHECK(normals[3 * (80 * 161 + 80) + 2] == 1.0f);
    CHECK(normals[3 * (80 * 161 + 79)] < 0);
    CHECK(normals[3 * (80 * 161 + 81)] > 0);
    CHECK_THROWS_AS(sampleGuideGrid(points, xyz, xyz), std::invalid_argument);
    points[4] = points[7];
    CHECK_THROWS_AS(sampleGuideGrid(points, xyz, normals), std::invalid_argument);
}

TEST_CASE("Nine guides fit one unreviewed patch with locked center and middle edges")
{
    vc::test::TempDir tmp{"guide_surface"};
    const auto root = tmp.path / "m7.zarr";
    vcr::zarr::CreateOptions cfg;
    cfg.shape = {96, 330, 330};
    cfg.chunks = {48, 330, 330};
    cfg.compressor = "none";
    {
        auto writer = vcr::zarr::Writer::create(root / "0", cfg);
        std::vector<std::uint8_t> data(48 * 330 * 330, 0);
        std::fill_n(data.begin() + 46 * 330 * 330, 330 * 330, 255);
        writer.writeChunk({0, 0, 0}, data.data(), data.size());
        std::fill(data.begin(), data.end(), 0);
        writer.writeChunk({1, 0, 0}, data.data(), data.size());
    }
    CornerOptions options;
    options.volumeUuid = "synthetic";
    const auto m7 = openCornerVolume(root, options.volumeUuid);
    GuideCoordinates guides;
    for (int j = 0; j < 9; ++j)
        guides[j] = {4.0 + 160 * (j % 3), 4.0 + 160 * (j / 3), 46.0};
    CornerInspection review;
    const auto out = surfaceFromGuides(guides, *m7.array, options, &review);
    REQUIRE(out.rows() == 161);
    REQUIRE(out.cols() == 161);
    const auto& meta = out.metadata().extra;
    CHECK(meta.at("review_status") == "unreviewed");
    CHECK(meta.at("method") == "nine-guide-phase-v1");
    const auto full = surfaceFromGuidePatch(guides, 3, 3, *m7.array, options);
    CHECK(full.xyz() == out.xyz());
    CHECK(full.metadata().extra.at("method") == "guide-patch-phase-v1");
    const std::span<const std::array<double, 3>> firstRows(guides.data(), 6);
    const auto strip = surfaceFromGuidePatch(firstRows, 2, 3, *m7.array, options);
    CHECK(strip.rows() == 81);
    CHECK(strip.cols() == 161);
    const auto& attrs = strip.metadata().extra.at("corner_fit");
    CHECK(attrs.at("guide_grid").at(0) == 2);
    CHECK(attrs.at("guide_grid").at(1) == 3);
    CHECK(attrs.at("m7_support") == 1.0);
    CHECK(strip.metadata().extra.at("review_status") == "unreviewed");
    CHECK(std::equal(strip.xyz().begin(), strip.xyz().end(), out.xyz().begin()));
    CHECK_THROWS_AS((void)surfaceFromGuidePatch(firstRows, 3, 3, *m7.array, options), std::invalid_argument);
    auto invalid = options;
    invalid.rows = 161;
    CHECK_THROWS_AS((void)surfaceFromGuidePatch(firstRows, 2, 3, *m7.array, invalid), std::invalid_argument);
    invalid = options;
    invalid.pathConsensus = true;
    CHECK_THROWS_AS((void)surfaceFromGuidePatch(firstRows, 2, 3, *m7.array, invalid), std::invalid_argument);
    const auto& grid = meta.at("corner_fit").at("guide_grid");
    CHECK(grid.at(0) == 3);
    CHECK(grid.at(1) == 3);
    REQUIRE(review.offsets.size() == 161 * 161);
    CHECK(review.m7.size() == 89 * 161 * 161);
    CHECK(review.ct.empty());
    for (int j = 0; j < 9; ++j) {
        const auto i = (j / 3) * 80 * 161 + (j % 3) * 80;
        CHECK(review.offsets[i] == 0.0f);
        for (int a = 0; a < 3; ++a)
            CHECK(out.xyz()[3 * i + a] == guides[j][a]);
    }

    CHECK(review.alternativeOffsets.empty());
    CHECK(!meta.at("corner_fit").contains("fit_method"));
    auto compare = options;
    compare.comparePaths = true;
    CornerInspection both;
    const auto shown = surfaceFromGuides(guides, *m7.array, compare, &both);
    CHECK(std::equal(out.xyz().begin(), out.xyz().end(), shown.xyz().begin()));
    CHECK(both.offsets == review.offsets);
    CHECK(both.m7 == review.m7);
    REQUIRE(both.alternativeOffsets.size() == both.offsets.size());
    const auto& stats = shown.metadata().extra.at("corner_fit");
    CHECK(stats.at("fit_method") == "phase");
    CHECK(stats.at("flags") == meta.at("corner_fit").at("flags"));
    CHECK(stats.at("review_priority") == meta.at("corner_fit").at("review_priority"));
    compare.pathConsensus = true;
    CornerInspection swapped;
    const auto path = surfaceFromGuides(guides, *m7.array, compare, &swapped);
    CHECK(path.metadata().extra.at("review_status") == "unreviewed");
    CHECK(path.metadata().extra.at("method") == "nine-guide-path-v1");
    CHECK(swapped.offsets == both.alternativeOffsets);
    CHECK(swapped.alternativeOffsets == both.offsets);
    CHECK(path.metadata().extra.at("corner_fit").at("path_disagreement_cell") ==
          stats.at("path_disagreement_cell"));

    options.cols = 81;
    CHECK_THROWS_AS((void)surfaceFromGuides(guides, *m7.array, options), std::invalid_argument);
    options.cols.reset();
    guides[1][0] -= 80;
    CHECK_THROWS_AS((void)surfaceFromGuides(guides, *m7.array, options), std::invalid_argument);
    guides[1][0] += 80;
    guides[4][1] = -1;
    CHECK_THROWS_AS((void)surfaceFromGuides(guides, *m7.array, options), std::invalid_argument);
}

TEST_CASE("Tangential slip excludes displacement parallel to a rounded unit normal")
{
    using namespace guide_detail;
    const double v = static_cast<float>(1. / std::sqrt(3.));
    const Point n{v, v, v};
    const Point along{33*v, 33*v, 33*v};
    CHECK(tangentialMotion(along, n) < 1.e-12);
    const Point tilted{33*v + .002, 33*v - .002, 33*v};
    CHECK(std::abs(tangentialMotion(tilted, n) - .002 * std::sqrt(2.)) < 1.e-12);
}

TEST_CASE("A rectangular guide chart preserves the affine frame and rejects ambiguous inputs")
{
    const int h = 161, w = 241;
    std::array<std::array<double, 3>, 12> p{};
    for (int i = 0; i < 12; ++i)
        p[i] = {128. + 160 * (i % 4), 6. + 144 * (i / 4), 80. + 8 * (i % 4) + 3 * (i / 4)};
    std::vector<float> xyz(3 * h * w), n(xyz.size());
    sampleGuidePatch(3, 4, p, xyz, n);
    for (int i = 0; i < 12; ++i) {
        const int start = 3 * ((i / 4) * 80 * w + (i % 4) * 80);
        for (int a = 0; a < 3; ++a) CHECK(xyz[start+a] == float(p[i][a]));
    }
    const int at = 3 * (47 * w + 160);
    CHECK(xyz[at] == 448.f);
    CHECK(xyz[at+1] == doctest::Approx(90.6));
    CHECK(xyz[at+2] == doctest::Approx(97.7625));
    CHECK(n[at] < 0.f);
    CHECK(n[at+1] < 0.f);
    CHECK(n[at+2] > .99f);
    CHECK_THROWS_AS(sampleGuidePatch(1, 12, p, xyz, n), std::invalid_argument);
    CHECK_THROWS_AS(sampleGuidePatch(3, 4, p, xyz, xyz), std::invalid_argument);
    CHECK_THROWS_AS(sampleGuidePatch(2, 6, p, xyz, n), std::invalid_argument);
    std::swap(p[5], p[6]);
    CHECK_THROWS_AS(sampleGuidePatch(3, 4, p, xyz, n), std::invalid_argument);
}

TEST_CASE("Support diagnostics see low support between guide columns across a large chart")
{
    const int h = 161, w = 641;
    std::vector<double> support(h*w, 1.);
    const std::array<int, 2> center{80, 320}, weak{96, 568};
    CHECK(weakCornerCell(h, w, support) == center);
    for (int i = -5; i <= 5; ++i)
        for (int j = -5; j <= 5; ++j)
            support[(weak[0]+i)*w + weak[1]+j] = 0.;
    CHECK(weakCornerCell(h, w, support) == weak);
    CHECK_THROWS_AS(weakCornerCell(182, 641, support), std::invalid_argument);
}
