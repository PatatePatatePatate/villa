#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "CornerSurface.hpp"
#include "CornerAssisted.hpp"
#include "CornerSections.hpp"
#include "CornerSlice.hpp"
#include "GuidePatchReslice.hpp"
#include "GuidePatchSections.hpp"
#include "CornerChart.hpp"
#include "support/TempDir.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/sampling.hpp>
#include <vc_reader/zarr_write.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
using namespace vc::snap;
using Json = nlohmann::json;
using Surface = vcr::tifxyz::Surface;

// Knots fall on even X and Y. Bright odd columns and rows make interpolation
// of vertex intensities visibly different from sampling CT at the midpoints.
int raw(int x, int y, int z)
{
    return 1000 + (911 * x + 2999 * y + 4051 * z) % 31000 + 14000 * (x % 2) + 6000 * (y % 2);
}

struct Scan {
    vc::test::TempDir tmp{"corner_sections"};
    int nx, ny;
    CornerOptions options;
    CornerCoordinates corners;
    CornerVolume m7, ct;

    template<class T>
    CornerVolume volume(const char* name, auto sample, bool missing = false) const
    {
        const auto dir = tmp.path / name;
        vcr::zarr::CreateOptions cfg;
        cfg.shape = cfg.chunks = {96, ny, nx};
        cfg.compressor = "none";
        cfg.dtype = sizeof(T) == 1 ? "|u1" : "<u2";
        auto writer = vcr::zarr::Writer::create(dir / "0", cfg);
        if (!missing) {
            std::vector<T> data(96 * ny * nx);
            for (int z = 0; z < 96; ++z)
                for (int y = 0; y < ny; ++y)
                    for (int x = 0; x < nx; ++x)
                        data[(z * ny + y) * nx + x] = static_cast<T>(sample(x, y, z));
            writer.writeChunk({0, 0, 0}, reinterpret_cast<const std::uint8_t*>(data.data()),
                              data.size() * sizeof(T));
        }
        return openCornerVolume(dir, options.volumeUuid);
    }

    Scan(int rows, int cols) : nx(2 * cols + 16), ny(2 * rows + 12)
    {
        options.volumeUuid = "synthetic";
        const double right = 8 + 2 * (cols - 1), bottom = 6 + 2 * (rows - 1);
        corners = {{{8, 6, 48}, {right, 6, 48}, {8, bottom, 48}, {right, bottom, 48}}};
        m7 = volume<std::uint8_t>("m7.zarr", [](int x, int y, int z) {
            // A curved layer with several non-coplanar Z intersections.
            const int dx = x - 76, dy = y - 85;
            const double layer = 48 + std::max(0., 8. - (dx * dx + dy * dy) / 610.);
            return std::lround(255 * std::max(0., 1. - std::abs(z - layer) / 2));
        });
        ct = volume<std::uint16_t>("ct.zarr", raw);
    }

    Surface fit(CornerInspection& review) const
    {
        return surfaceFromCorners(corners, *m7.array, options, &review, ct.array.get());
    }
};

void checkPixels(const Json& image, const Json& window, int width, int height, auto sample)
{
    const auto& hex = image.at("gray8").get_ref<const std::string&>();
    REQUIRE(hex.size() == std::size_t(2 * width * height));
    const auto lo = window.at(0).get<float>(), hi = window.at(1).get<float>();
    REQUIRE(hi > lo);
    for (int i = 0; i < width * height; ++i) {
        const char* p = hex.data() + 2 * i;
        unsigned value = 0;
        const auto decoded = std::from_chars(p, p + 2, value, 16);
        REQUIRE(decoded.ec == std::errc{});
        REQUIRE(decoded.ptr == p + 2);
        const float u = (sample(i % width, i / width) - lo) / (hi - lo);
        const float expected = 255 * std::clamp(u, 0.f, 1.f);
        // Allow half a gray level for rounding plus 0.05 for subvoxel float drift.
        REQUIRE_MESSAGE(std::abs(float(value) - expected) <= .55f,
                        "pixel " << i << " expected " << expected << " got " << value);
    }
}

void checkFit(const Json& sections, int index, const char* method, const Surface& surface)
{
    const int rows = static_cast<int>(surface.rows()), cols = static_cast<int>(surface.cols());
    const auto& fit = sections.at("fits").at(index);
    REQUIRE(fit.at("method") == method);
    const auto& units = fit.at("xyz32");
    auto xyz = surface.xyz();
    REQUIRE(units.size() == xyz.size());
    const auto width = sections.at("width").get<int>(), height = sections.at("height").get<int>();
    const int depth = sections.at("depth").get<int>();
    const std::array<int, 3> dims{width, height, depth};
    // Recover the common local origin from the locked top-left vertex. Tiny
    // scaffold roundoff can move a floor/ceil boundary by one native voxel.
    std::array<int, 3> origin{8, 6, 48};
    const std::array<int, 3> first{8, 6, 4}, last{8 + 2 * (cols - 1), 6 + 2 * (rows - 1), 92};
    for (int a = 0; a < 3; ++a) {
        const int pinned = sections.at("fits").at(0).at("xyz32").at(a).get<int>();
        REQUIRE(pinned % 32 == 0);
        origin[a] -= pinned / 32;
        REQUIRE(dims[a] >= 1);
        REQUIRE(dims[a] <= 1152);
        REQUIRE((origin[a] >= first[a] - 1 && origin[a] <= first[a]));
        const int end = origin[a] + dims[a] - 1;
        REQUIRE((end >= last[a] && end <= last[a] + 1));
    }
    for (std::size_t i = 0; i < xyz.size(); ++i) {
        xyz[i] -= origin[i % 3];
        REQUIRE(units.at(i).is_number_integer());
        const int q = units.at(i).get<int>();
        REQUIRE(q >= 0);
        REQUIRE(q <= 32 * (dims[i % 3] - 1));
        REQUIRE(std::abs(q - 32 * xyz[i]) <= .5f);
    }

    // Integer XY at every half-grid sample reduces trilinear CT to linear Z.
    // Evaluate Z on the unquantized surface, including all odd/odd cell centers.
    checkPixels(fit, sections.at("window"), 2 * cols - 1, 2 * rows - 1, [&](int x, int y) {
        const auto z = [&](int r, int c) { return surface.xyz()[3 * (r * cols + c) + 2]; };
        const int l = x / 2, r = (x + 1) / 2, t = y / 2, b = (y + 1) / 2;
        const float h = (z(t, l) + z(t, r) + z(b, l) + z(b, r)) / 4;
        const int k = static_cast<int>(std::floor(h));
        return std::lerp(float(raw(8 + x, 6 + y, k)), float(raw(8 + x, 6 + y, k + 1)), h - k);
    });

    // Rasterize the actual returned tifxyz geometry independently of xyz32.
    std::vector<std::int32_t> faces;
    for (int r = 0; r < rows - 1; ++r)
        for (int c = 0; c < cols - 1; ++c) {
            const int i = r * cols + c;
            faces.insert(faces.end(), {i, i + 1, i + cols + 1, i, i + cols + 1, i + cols});
        }
    std::vector<std::uint16_t> labels(faces.size() / 3), pixels(width * height);
    std::iota(labels.begin(), labels.end(), 1);
    const vcr::geometry::MeshSlice mesh{xyz.data(), faces.data(), labels.data(), xyz.size() / 3, labels.size()};
    const auto& slices = sections.at("slices");
    REQUIRE(slices.is_array());
    REQUIRE(slices.size() <= 16);
    std::set<int> planes;
    bool sawContour = false;
    for (const auto& slice : slices) {
        const int z = slice.at("z").get<int>();
        REQUIRE(z >= 0);
        REQUIRE(z < depth);
        if (!planes.empty()) REQUIRE(z > *planes.rbegin());
        planes.insert(z);
        if (index == 0)
            checkPixels(slice, sections.at("window"), width, height, [&](int x, int y) {
                return raw(x + origin[0], y + origin[1], z + origin[2]);
            });
        vcr::geometry::raster_slice(-1, mesh, z, {width, height, pixels.data()});
        std::vector<int> expected;
        for (int i = 0; i < width * height; ++i)
            if (pixels[i]) expected.insert(expected.end(), {i, pixels[i]});
        sawContour |= !expected.empty();
        REQUIRE(slice.at("contours").size() == sections.at("fits").size());
        REQUIRE(slice.at("contours").at(index) == expected);
    }
    CHECK(sawContour);
    const auto landmark = [&](int r, int c) {
        REQUIRE((r >= 0 && r < rows && c >= 0 && c < cols));
        const int z = static_cast<int>(std::lround(xyz[3 * (r * cols + c) + 2]));
        CHECK(planes.contains(z));
        if (sections.contains("edit_cells")) return; // Give all edits priority over context.
        if (index == 0 && z > 0) CHECK(planes.contains(z - 1));
        if (index == 0 && z + 1 < depth) CHECK(planes.contains(z + 1));
    };
    landmark(rows / 2, cols / 2);
    if (sections.contains("edit_cells"))
        for (const auto& cell : sections.at("edit_cells"))
            landmark(cell.at(0).get<int>(), cell.at(1).get<int>());
    for (const char* key : {"weak_support_cell", "path_disagreement_cell", "edit_peak_cell"})
        if (sections.contains(key)) landmark(sections.at(key).at(0).get<int>(), sections.at(key).at(1).get<int>());
}

void checkReview(const CornerInspection& review, const Surface& saved, const char* method,
                 const Surface* alternative = nullptr)
{
    const auto& s = review.sections;
    const auto& meta = saved.metadata().extra.at("corner_fit");
    REQUIRE(s.at("format") == "vc-ct-sections-v1");
    CHECK_FALSE(s.contains("surface_uuid")); // Assigned by the CLI after saving.
    CHECK(s.size() == (alternative ? 14u : 12u));
    CHECK(s.at("rows") == saved.rows());
    CHECK(s.at("cols") == saved.cols());
    CHECK(s.at("guide_grid") == 2);
    CHECK(s.at("flags") == meta.at("flags"));
    CHECK(s.at("weak_support_cell") == meta.at("weak_support_cell"));
    REQUIRE(s.at("fits").size() == (alternative ? 2u : 1u));
    for (const char* key : {"path_disagreement_cell", "max_path_disagreement"}) {
        if (alternative) CHECK(s.at(key) == meta.at(key));
        else CHECK_FALSE(s.contains(key));
    }

    // The common normal profiles are independent of the selected estimator.
    // Their 0.5% tails have no bright odd-X/odd-Y voxels from the XY slices.
    std::vector<int> samples;
    for (int r = 0; r < saved.rows(); ++r)
        for (int c = 0; c < saved.cols(); ++c)
            for (int z = 4; z <= 92; ++z) samples.push_back(raw(8 + 2 * c, 6 + 2 * r, z));
    REQUIRE(review.ct.size() == samples.size());
    std::sort(samples.begin(), samples.end());
    const auto tail = samples.size() / 200;
    REQUIRE(s.at("window").size() == 2);
    // The analytic profile coordinates ignore float interpolation roundoff.
    CHECK(std::abs(s.at("window").at(0).get<double>() - samples[tail]) < 2);
    CHECK(std::abs(s.at("window").at(1).get<double>() - samples[samples.size() - tail - 1]) < 2);
    checkFit(s, 0, method, saved);
    if (alternative) checkFit(s, 1, std::string(method) == "phase" ? "path" : "phase", *alternative);
}
} // namespace

TEST_CASE("A shared decoded cache reuses chunks without mixing M7 and CT")
{
    Scan f(35, 40);
    f.options.sections = true;
    CHECK_FALSE(f.m7.array->array->memory_cache());
    CHECK_FALSE(f.ct.array->array->memory_cache());
    CornerInspection before, after;
    const auto original = f.fit(before);

    auto cache = std::make_shared<vcr::MemoryCache>(8u << 20);
    f.m7 = openCornerVolume(f.tmp.path / "m7.zarr", f.options.volumeUuid, nullptr, cache);
    f.ct = openCornerVolume(f.tmp.path / "ct.zarr", f.options.volumeUuid, &f.m7, cache);
    const auto cached = f.fit(after);
    for (const auto& volume : {f.m7, f.ct}) {
        const auto& array = *volume.array->array;
        REQUIRE(array.memory_cache() == cache);
        CHECK(array.stats().memory_hits.load() > 0);
        CHECK(array.stats().disk_hits.load() == 1);
    }
    CHECK(cached.xyz() == original.xyz());
    CHECK(after.m7 == before.m7);
    CHECK(after.ct == before.ct);
    CHECK(after.sections == before.sections);
}

TEST_CASE("CT sections preserve the rectangular phase surface, review and native intensities")
{
    Scan scan(23, 30);
    CornerInspection review;
    CHECK(review.sections.is_null());
    const auto original = scan.fit(review);
    CHECK(review.sections.is_null());
    const auto profiles = review.ct;
    scan.options.sections = true;
    const auto saved = scan.fit(review);
    CHECK(saved.xyz() == original.xyz());
    CHECK(saved.metadata().extra == original.metadata().extra);
    CHECK(review.ct == profiles);
    checkReview(review, saved, "phase");
    scan.options.sections = false;
    (void)scan.fit(review);
    CHECK(review.sections.is_null()); // Reuse must not leak the previous CT sections.
}

TEST_CASE("Changing the saved estimator swaps both CT images and contour labels")
{
    Scan scan(81, 81);
    scan.options.sections = true;
    scan.options.comparePaths = true;
    CornerInspection phase, path;
    const auto a = scan.fit(phase);
    scan.options.pathConsensus = true;
    const auto b = scan.fit(path);
    REQUIRE(a.xyz() != b.xyz());
    CHECK(phase.ct == path.ct);
    CHECK(phase.sections.at("window") == path.sections.at("window"));
    checkReview(phase, a, "phase", &b);
    checkReview(path, b, "path", &a);

    scan.options.comparePaths = false;
    const auto single = scan.fit(path);
    CHECK(single.xyz() == b.xyz());
    checkReview(path, single, "path");
}

TEST_CASE("CT section requests need inspection and a complete registered scan with contrast")
{
    Scan scan(23, 30);
    scan.options.sections = true;
    CornerInspection review;
    const auto& m7 = *scan.m7.array;
    const auto& c = scan.corners;
    const auto& o = scan.options;
    CHECK_THROWS_AS((void)surfaceFromCorners(c, m7, o, &review), std::invalid_argument);
    CHECK_THROWS_AS((void)surfaceFromCorners(c, m7, o, nullptr, scan.ct.array.get()), std::invalid_argument);
    scan.ct.array->placement.offset[1] = 1;
    CHECK_THROWS_AS((void)scan.fit(review), std::invalid_argument);
    scan.ct = scan.volume<std::uint8_t>("flat.zarr", [](int, int, int) { return 127; });
    CHECK_THROWS_AS((void)scan.fit(review), std::invalid_argument);
    scan.options.allowSparse = true; // Applies to M7 only.
    scan.ct = scan.volume<std::uint16_t>("absent.zarr", raw, true);
    CHECK_THROWS_AS((void)scan.fit(review), std::runtime_error);
    CHECK(review.sections.is_null());
}

TEST_CASE("Editable CT review binds the original profiles and applies all corrections together")
{
    Scan scan(81, 81);
    CornerInspection before, after;
    scan.options.editable = true;
    const auto original = scan.fit(before);
    const auto hash = before.editing.at("base_sha256");
    REQUIRE(hash.get<std::string>().size() == 64);
    REQUIRE(before.editing.at("clicks").empty());
    const Json clicks = Json::array({
        {{"id", "A"}, {"row", 17}, {"col", 18}, {"depth", -3.25}},
        {{"id", "B"}, {"row", 40}, {"col", 40}, {"depth", 9.5}},
        {{"id", "C"}, {"row", 60}, {"col", 58}, {"depth", 2}},
        {{"id", "D"}, {"row", 16}, {"col", 64}, {"depth", 4.75}},
        {{"id", "E"}, {"row", 64}, {"col", 16}, {"depth", -11.5}}
    });
    const auto receipt = [&](const Json& active) {
        return Json{{"format", "vc-corner-edits-v1"}, {"mode", "fixed"},
                    {"base_sha256", hash}, {"clicks", active}};
    };
    scan.options.sections = true;
    scan.options.corrections = receipt(clicks);
    CHECK_THROWS_AS((void)scan.fit(after), std::invalid_argument);
    CHECK(after.editing.is_null());
    scan.options.confirmLargeShift = true;
    const auto saved = scan.fit(after);
    CHECK(saved.xyz() != original.xyz());
    CHECK(saved.metadata().extra.at("method") == "four-corner-edits-v1");
    CHECK(saved.metadata().extra.at("review_status") == "unreviewed");
    CHECK(before.m7 == after.m7);
    CHECK(before.ct == after.ct);
    CHECK(after.alternativeOffsets.empty());
    CHECK(after.editing.at("baseline_offsets") == before.offsets);
    CHECK(after.editing.at("max_change").get<double>() >= 6);
    CHECK(after.editing.at("base_sha256") == hash);
    CHECK(after.editing.at("clicks") == clicks);
    REQUIRE(after.sections.at("edit_cells").size() == clicks.size());
    for (const auto& pin : clicks) {
        const int row = pin.at("row"), col = pin.at("col");
        CHECK(after.offsets[row * 81 + col] == pin.at("depth").get<float>());
    }
    checkFit(after.sections, 0, "fixed", saved);
    checkFit(after.sections, 1, "phase", original);

    // Empty active set restores the phase proposal, including its original pins.
    scan.options.confirmLargeShift = false;
    scan.options.corrections = receipt(Json::array());
    const auto restored = scan.fit(after);
    CHECK(restored.xyz() == original.xyz());
    CHECK(before.offsets == after.offsets);
    CHECK(after.sections.at("fits").size() == 1);
    CHECK_FALSE(after.sections.contains("edit_cells"));
    scan.options.corrections->at("base_sha256") = std::string(64, '0');
    CHECK_THROWS_AS((void)scan.fit(after), std::invalid_argument);
    CHECK(before.offsets == after.offsets);
    scan.options.corrections.reset();
    CHECK_THROWS_AS((void)surfaceFromCorners(scan.corners, *scan.m7.array, scan.options,
                                             &after, scan.m7.array.get()), std::invalid_argument);
    scan.options.comparePaths = true;
    CHECK_THROWS_AS((void)scan.fit(after), std::invalid_argument);
}

TEST_CASE("An assisted review applies noisy measurements using the original displayed M7")
{
    Scan scan(81, 81);
    CornerInspection before, after;
    scan.options.assisted = true;
    CHECK_THROWS_AS((void)scan.fit(before), std::invalid_argument);
    scan.options.editable = true;
    scan.options.sections = true;
    const auto original = scan.fit(before);
    CHECK(before.editing.at("assistance") == true);
    CHECK(before.editing.at("mode") == "assisted");
    CHECK(before.editing.at("clicks").empty());
    CHECK(before.sections.at("fits").size() == 1);

    // A conflicting reading beside two consistent ones should be downweighted.
    const std::array<DepthClick, 3> clicks{{{40, 40, 2}, {40, 42, -24}, {40, 44, 2.25}}};
    Json points = Json::array();
    for (const auto& p : clicks) {
        points.push_back({{"id", "k" + std::to_string(p.col)}, {"row", p.row},
                          {"col", p.col}, {"depth", p.depth}});
    }
    scan.options.corrections = Json{{"format", "vc-corner-edits-v1"}, {"mode", "assisted"},
        {"base_sha256", before.editing.at("base_sha256")}, {"clicks", points}};
    scan.options.assisted = false;
    CHECK_THROWS_AS((void)scan.fit(after), std::invalid_argument);
    CHECK(after.editing.is_null());
    scan.options.assisted = true;
    scan.options.confirmLargeShift = true;
    const auto proposed = scan.fit(after);
    const auto expected = estimateDepthClicks(before.offsets, before.m7, clicks);
    CHECK(after.offsets == expected.offsets);
    CHECK(after.m7 == before.m7);
    CHECK(after.ct == before.ct);
    CHECK(after.editing.at("baseline_offsets") == before.offsets);
    CHECK(after.editing.at("clicks") == points);
    CHECK(after.editing.at("mode") == "assisted");
    CHECK(after.editing.at("assistance") == true);
    CHECK_FALSE(after.editing.contains("broad_noise_probability"));
    const auto& meta = proposed.metadata().extra;
    CHECK(meta.at("method") == "four-corner-assisted-v1");
    CHECK(meta.at("review_status") == "unreviewed");
    const auto& detail = meta.at("corner_fit").at("editing");
    CHECK(detail.at("broad_noise_probability") == expected.suspicious);
    CHECK(detail.at("clipped_vertices") == expected.clipped);
    REQUIRE(expected.suspicious.size() == clicks.size());
    CHECK(expected.suspicious[1] > .5);
    CHECK(std::abs(after.offsets[40 * 81 + 42] + 24) > 10);
    checkFit(after.sections, 0, "assisted", proposed);
    checkFit(after.sections, 1, "phase", original);
    CHECK(after.sections.at("edit_cells").size() == 3);

    // Switching the inspector to fixed mode is explicit in the receipt.
    auto& receipt = *scan.options.corrections;
    receipt["mode"] = "fixed";
    receipt["clicks"] = Json::array({points.at(0)});
    const auto fixed = scan.fit(after);
    CHECK(after.editing.at("mode") == "fixed");
    CHECK(after.editing.at("assistance") == true);
    CHECK(after.offsets[40 * 81 + 40] == 2);
    checkFit(after.sections, 0, "fixed", fixed);
    receipt["mode"] = "assisted";
    receipt["clicks"] = Json::array();
    const auto reset = scan.fit(after);
    CHECK(reset.xyz() == original.xyz());
    CHECK(after.sections.at("fits").size() == 1);
    CHECK_FALSE(after.sections.contains("edit_cells"));
    CHECK(after.editing.at("mode") == "assisted");
    receipt["mode"] = "automatic";
    CHECK_THROWS_AS((void)scan.fit(after), std::invalid_argument);
}

TEST_CASE("CT section comparison requires two complete charts with valid landmarks")
{
    Scan scan(21, 21);
    const section::Box box{{1, 1, 1}, {50, 50, 90}};
    section::Selection view{21, 21, {8, 8}, 40, false};
    const std::vector<float> grid(3 * 21 * 21, 12.f);
    const auto render = [&](const auto& second) {
        return section::render(*scan.ct.array, box, {}, view, grid, second);
    };
    CHECK_THROWS_AS((void)render(std::vector<float>(1)), std::invalid_argument);
    view.peak = 21 * 21;
    CHECK_THROWS_AS((void)render(grid), std::invalid_argument);
    view.peak = 0;
    view.weak[1] = -1;
    CHECK_THROWS_AS((void)render(grid), std::invalid_argument);
}

TEST_CASE("A guide patch review stores only matched sections and preserves the exact tifxyz")
{
    Scan scan(81, 81);
    const auto fit = [&](CornerInspection* out, const vcr::zarr::OpenedArray* ct) {
        return surfaceFromGuidePatch(scan.corners, 2, 2, *scan.m7.array, scan.options, out, ct);
    };
    const auto original = fit(nullptr, nullptr);
    CornerInspection review;
    review.offsets.push_back(30.f);
    review.ct.push_back(240);
    review.m7.push_back(255);
    const auto ct = scan.ct.array.get();
    CHECK_THROWS_AS((void)fit(&review, ct), std::invalid_argument);
    scan.options.sections = true;
    CHECK_THROWS_AS((void)fit(&review, nullptr), std::invalid_argument);
    CHECK_THROWS_AS((void)fit(&review, scan.m7.array.get()), std::invalid_argument);
    const auto actual = fit(&review, ct);
    CHECK(original.xyz() == actual.xyz());
    CHECK(original.metadata().extra == actual.metadata().extra);
    CHECK(review.offsets.empty());
    CHECK(review.ct.empty());
    CHECK(review.m7.empty());
    const auto& packet = review.sections;
    CHECK(packet.at("format") == "wide-ct-v1");
    CHECK(packet.at("shape") == Json::array({81, 81}));
    CHECK(packet.at("methods").size() == 1);
    CHECK(packet.at("methods").at(0).at("face").get<std::string>().starts_with("iVBOR"));
    std::set<std::array<int, 2>> seen;
    for (const auto& site : packet.at("sections")) {
        const int row = site.at("row"), col = site.at("col");
        CHECK((row > 0 && row < 80 && col > 0 && col < 80));
        CHECK(seen.insert({row, col}).second);
        CHECK(site.at("label").is_string());
        CHECK(site.at("xy").get<std::string>().starts_with("iVBOR"));
        CHECK(site.at("contours").size() == 1);
    }
    CHECK((seen.size() >= 5 && seen.size() <= 8));
    CHECK(seen.contains({40, 40}));
    CHECK(seen.contains(original.metadata().extra.at("corner_fit").at("weak_support_cell")
                            .get<std::array<int, 2>>()));
    scan.options.sectionAt = {{79, 1}, {1, 79}};
    CHECK_THROWS_AS((void)scan.fit(review), std::invalid_argument);
    CHECK(fit(&review, ct).xyz() == original.xyz());
    const auto& sites = review.sections.at("sections");
    REQUIRE(sites.size() == 2);
    CHECK(sites[0].at("row") == 79);
    CHECK(sites[0].at("col") == 1);
    CHECK(sites[1].at("row") == 1);
    CHECK(sites[1].at("col") == 79);
    for (auto q : {std::array{1, 79}, std::array{0, 5}, std::array{5, 80}, std::array{-1, 20}}) {
        scan.options.sectionAt.front() = q;
        CHECK_THROWS_AS((void)fit(&review, ct), std::invalid_argument);
    }
}

TEST_CASE("Patch contours preserve the original triangle number across uint16 batches")
{
    // A vertical sheet. Integer z slices are halfway between successive
    // vertex rows, so each marked pixel has an unambiguous source strip.
    constexpr int rows = 241, cols = 241, width = 256, height = 7;
    std::vector<float> xyz;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            xyz.insert(xyz.end(), {8.f + c, 3.f, 2.f * r});
    for (int r : {0, 136, 239}) {
        const auto mask = section::rasterFaces(xyz, rows, cols, width, height, 2 * r + 1);
        const auto first = std::uint32_t(2 * r * (cols - 1));
        REQUIRE(mask.size() == width * height);
        int covered = 0;
        for (int i = 0; i < width * height; ++i) {
            if (!mask[i]) continue;
            CHECK(i / width == 3);
            CHECK((mask[i] > first && mask[i] <= first + 2 * (cols - 1)));
            ++covered;
        }
        CHECK(covered >= 240);
    }
}

TEST_CASE("Guide fit comparison keeps the saved surface first and uses one physical CT plane")
{
    Scan scan(81, 81);
    CornerInspection review;
    const auto fit = [&](GuideFit method, bool pair) {
        scan.options.guideFit = method;
        scan.options.compareGuides = pair;
        return surfaceFromGuidePatch(scan.corners, 2, 2, *scan.m7.array, scan.options,
                                     &review, scan.ct.array.get());
    };
    CHECK_THROWS_AS((void)fit(GuideFit::Joint, true), std::invalid_argument);
    scan.options.sections = true;
    scan.options.sectionAt = {{20, 20}, {40, 40}};
    CHECK_THROWS_AS((void)scan.fit(review), std::invalid_argument);
    const auto global = fit(GuideFit::Global, false);
    const auto single = fit(GuideFit::Joint, false);
    CHECK(global.xyz() != single.xyz());
    CHECK(single.metadata().extra.at("method") == "guide-patch-joint-v1");
    CHECK(review.sections.at("methods").at(0).at("name") == "Joint");
    REQUIRE(review.sections.at("methods").size() == 1);

    const auto g = fit(GuideFit::Global, true);
    const auto forward = review.sections;
    const auto j = fit(GuideFit::Joint, true);
    const auto& reverse = review.sections;
    CHECK(g.xyz() == global.xyz());
    CHECK(j.xyz() == single.xyz());
    const auto& gf = g.metadata().extra.at("corner_fit");
    const auto& jf = j.metadata().extra.at("corner_fit");
    CHECK(gf.at("max_guide_disagreement").get<double>() > 0);
    for (const auto* key : {"guide_disagreement_cell", "max_guide_disagreement", "mean_guide_disagreement"})
        CHECK(gf.at(key) == jf.at(key));
    CHECK(forward.at("window") == reverse.at("window"));
    CHECK(forward.at("methods")[0] == reverse.at("methods")[1]);
    CHECK(forward.at("methods")[1] == reverse.at("methods")[0]);
    REQUIRE(reverse.at("sections").size() == 2);
    for (const auto& saved : reverse.at("sections")) {
        const auto& xyz = saved.at("xyz");
        REQUIRE(xyz.size() == 2);
        REQUIRE(saved.at("contours").size() == 2);
        CHECK(std::lround(xyz[0][2].get<double>()) == saved.at("z").get<int>());
        const int row = saved.at("row"), col = saved.at("col");
        for (int d = 0; d < 3; ++d) {
            const int k = (row * 81 + col) * 3 + d;
            CHECK(xyz[0][d].get<double>() - xyz[1][d].get<double>() ==
                  double(j.xyz()[k]) - g.xyz()[k]);
        }
    }
    scan.options.sectionAt.clear();
    const auto proposed = fit(GuideFit::Joint, true);
    const auto& extra = proposed.metadata().extra;
    const auto peak = extra.at("corner_fit").at("guide_disagreement_cell").get<std::array<int, 2>>();
    bool found = false;
    for (const auto& site : review.sections.at("sections")) {
        if (site.at("row") == std::clamp(peak[0], 1, 79) &&
            site.at("col") == std::clamp(peak[1], 1, 79))
            found = true;
    }
    CHECK(found);
}

TEST_CASE("Guarded preserves independent four-corner rays on a flat cell and samples the actual proposal")
{
    Scan scan(81, 81);
    const auto& volume = *scan.m7.array;
    const auto original = surfaceFromCorners(scan.corners, volume, scan.options);
    scan.options.guideFit = GuideFit::Guarded;
    const auto joined = surfaceFromGuidePatch(scan.corners, 2, 2, volume, scan.options);
    CHECK(joined.metadata().extra.at("method") == "guide-patch-guarded-v1");
    const auto& fit = joined.metadata().extra.at("corner_fit");
    CHECK(fit.at("cell_join").at("choice") == "guarded");
    // The positions are exactly planar in X and Y. Differentiating the
    // unrounded bilinear frame can leave a few ulps in its normals.
    CHECK(fit.at("max_tangential_displacement").get<double>() < 1.e-12);
    for (int i = 0; i < 81 * 81; ++i) {
        CHECK(joined.xyz()[3*i] == 8 + 2 * (i % 81));
        CHECK(joined.xyz()[3*i+1] == 6 + 2 * (i / 81));
    }
    CHECK_FALSE(fit.contains("mean_support_gap"));
    CHECK_FALSE(fit.contains("review_priority"));
    CHECK_FALSE(fit.contains("at_search_limit"));
    REQUIRE(original.xyz().size() == joined.xyz().size());
    double error = 0;
    for (std::size_t i = 0; i < original.xyz().size(); ++i)
        error = std::max(error, std::abs(double(original.xyz()[i]) - joined.xyz()[i]));
    CHECK(error < .0001);
    CHECK_THROWS_AS((void)surfaceFromCorners(scan.corners, volume, scan.options), std::invalid_argument);
    scan.options.guideFit = static_cast<GuideFit>(999);
    CHECK_THROWS_AS((void)surfaceFromGuidePatch(scan.corners, 2, 2, volume, scan.options), std::invalid_argument);
}

TEST_CASE("Four-way inspection preserves the chosen guide proposal on a two-cell patch")
{
    Scan scan(81, 161);
    using enum GuideFit;
    const std::array<std::array<double, 3>, 6> grid{{
        {8, 6, 48}, {168, 6, 49}, {328, 6, 48},
        {8, 166, 48}, {168, 166, 48}, {328, 166, 48}
    }};
    CornerInspection review;
    const auto fit = [&](GuideFit method, bool compare) {
        auto cfg = scan.options;
        cfg.guideFit = method;
        cfg.compareGuides = cfg.sections = compare;
        if (compare) cfg.sectionAt = {{20, 20}, {40, 80}, {72, 131}};
        return surfaceFromGuidePatch(grid, 2, 3, *scan.m7.array, cfg,
                                     compare ? &review : nullptr, compare ? scan.ct.array.get() : nullptr);
    };
    const auto g = fit(Global, false);
    const auto j = fit(Joint, false);
    const auto b = fit(Blend, false);
    const auto h = fit(Guarded, false);
    CHECK(b.metadata().extra.at("method") == "guide-patch-blend-v1");
    CHECK(b.xyz() != g.xyz());
    CHECK(b.xyz() != h.xyz());
    CHECK(b.xyz() != j.xyz());
    const auto check = [&](GuideFit selected, const Surface& first, const Surface& last) {
        const auto result = fit(selected, true);
        CHECK(result.xyz() == first.xyz());
        const auto& info = result.metadata().extra.at("corner_fit");
        const auto& packet = review.sections;
        REQUIRE(packet.at("methods").size() == 4);
        const char* names[] = {selected == Blend ? "Blend" : "Guarded", "Global", "Joint",
                               selected == Blend ? "Guarded" : "Blend"};
        const Surface* surfaces[] = {&first, &g, &j, &last};
        for (int k = 0; k < 4; ++k) {
            CHECK(info.at("compared_guides").at(k) == names[k]);
            CHECK(packet.at("methods").at(k).at("name") == names[k]);
            for (int r = 0; r <= 80; r += 80) {
                for (int c = 0; c <= 160; c += 80) {
                    for (int d = 0; d < 3; ++d)
                        CHECK(surfaces[k]->xyz()[(r * 161 + c) * 3 + d] == grid[r / 80 * 3 + c / 80][d]);
                }
            }
        }
        REQUIRE(packet.at("sections").size() == 3);
        for (const auto& saved : packet.at("sections")) {
            const auto idx = saved.at("row").get<int>() * 161 + saved.at("col").get<int>();
            REQUIRE(saved.at("contours").size() == 4);
            REQUIRE(saved.at("xyz").size() == 4);
            for (int k = 1; k < 4; ++k)
                for (int d = 0; d < 3; ++d) {
                    const double delta = saved.at("xyz")[0][d].get<double>() -
                                         saved.at("xyz")[k][d].get<double>();
                    CHECK(delta == double(first.xyz()[idx*3+d]) - surfaces[k]->xyz()[idx*3+d]);
                }
        }
        CHECK(info.at("max_guide_disagreement").get<double>() > 0);
        return info.at("max_guide_disagreement").get<double>();
    };
    const double spread = check(Blend, b, h);
    CHECK(check(Guarded, h, b) == spread);

    const auto a = fit(Anchor, false);
    CHECK(a.metadata().extra.at("method") == "guide-patch-anchor-v1");
    CHECK(a.xyz() != b.xyz());
    scan.options.keepFits = true;
    const auto saved = fit(Anchor, true);
    CHECK(saved.xyz() == a.xyz());
    const auto& report = saved.metadata().extra.at("corner_fit");
    CHECK(report.at("guide_fit") == "anchor");
    CHECK(report.at("compared_guides") == Json::array({"Anchor", "Blend", "Joint", "Guarded"}));
    CHECK(report.at("cell_join") == b.metadata().extra.at("corner_fit").at("cell_join"));
    REQUIRE(review.otherFits.size() == 3);
    const Surface* others[] = {&b, &j, &h};
    for (int i = 0; i < 3; ++i) {
        CHECK(review.otherFits[i].xyz() == others[i]->xyz());
        CHECK(review.otherFits[i].metadata().extra == others[i]->metadata().extra);
    }
    REQUIRE(review.sections.at("methods").size() == 4);
    for (int k = 0; k < 4; ++k)
        CHECK(review.sections.at("methods")[k].at("name") == report.at("compared_guides")[k]);
    for (int i = 0; i < 6; ++i)
        for (int d = 0; d < 3; ++d)
            CHECK(a.xyz()[3 * (80 * (i / 3) * 161 + 80 * (i % 3)) + d] == grid[i][d]);
}

TEST_CASE("Saved guide fits recreate a requested CT packet without M7 and reject a stale request")
{
    Scan scan(81, 81);
    auto& cfg = scan.options;
    cfg.sections = cfg.keepFits = true;
    cfg.guideFit = GuideFit::Blend;
    cfg.sectionAt = {{20, 32}, {61, 55}};
    CornerInspection review;
    const auto fit = [&] {
        return surfaceFromGuidePatch(scan.corners, 2, 2, *scan.m7.array, cfg, &review, scan.ct.array.get());
    };
    CHECK_THROWS_AS((void)fit(), std::invalid_argument);
    cfg.compareGuides = true;
    auto first = fit();
    REQUIRE(review.otherFits.size() == 3);

    std::vector<std::string> paths;
    vcr::tifxyz::WriteOptions settings;
    settings.tile.reset();
    settings.compression = "none";
    settings.workers = 1;
    const auto save = [&](Surface& mesh) {
        auto& meta = mesh.metadata().extra;
        meta["corner_fit"]["anchors_xyz_level0"] = scan.corners;
        meta["corner_fit"]["point_ids"] = {"1", "2", "3", "4"};
        meta["guide_source"] = {{"shape_zyx", scan.ct.array->meta.shape}, {"spacing_um_xyz", {5., 5., 8.}}};
        const auto dir = scan.tmp.path / (std::to_string(paths.size()) + ".tifxyz");
        vcr::tifxyz::write(dir, mesh, settings);
        paths.push_back(dir.string());
    };
    save(first);
    for (auto& other : review.otherFits) save(other);
    const auto uuid = first.metadata().uuid;
    auto expected = review.sections;
    expected["surface_uuid"] = uuid;
    expected["id"] = "Guide patch " + uuid;
    cfg.keepFits = false;
    CHECK(fit().xyz() == first.xyz());
    CHECK(review.otherFits.empty());

    auto prediction = scan.m7;
    scan.m7 = {};
    scan.ct.spacingUm = std::array{5., 5., 8.};
    const auto replay = [&] {
        return section::resliceGuidePatches(paths, scan.ct, cfg.volumeUuid, cfg.sectionAt, std::nullopt);
    };
    CHECK(replay() == expected);
    SUBCASE("A hint binds both fits, keeps the guides fixed and replays the original prediction")
    {
        const auto packet = section::resliceGuidePatches(paths, scan.ct, cfg.volumeUuid, cfg.sectionAt,
                                                         std::nullopt, true, true);
        const auto& base = packet.at("hint_base");
        REQUIRE(base.at("format") == "vc-guide-hint-base-v1");
        CHECK(base.at("sha256").get<std::string>().size() == 64);
        const std::array pair{paths.front(), paths.back()};
        const auto hintFile = scan.tmp.path / "hints.json";
        const Json hint{{"row", 20}, {"col", 32}, {"depth", -40.}};
        Json draft{{"format", "vc-guide-hints-v1"}, {"surface_uuid", uuid},
                   {"shape", {81, 81}}, {"base_sha256", base.at("sha256")},
                   {"hints", Json::array({hint})}};
        CornerInspection after;
        after.offsets = {3.f};
        after.editing = {{"source", "previous"}};
        const auto apply = [&] {
            std::ofstream(hintFile) << draft.dump();
            return section::adjustGuidePatches(pair, scan.ct, prediction, cfg.volumeUuid, hintFile, after);
        };
        // No physical metadata on either live volume. The saved frame
        // still constrains all methods and is retained on the proposal.
        const auto spacing = scan.ct.spacingUm;
        scan.ct.spacingUm.reset();
        auto changed = apply();
        CHECK(after.offsets.empty());
        CHECK(after.editing.is_null());
        CHECK(changed.metadata().extra.at("guide_source").at("spacing_um_xyz") == Json(*spacing));
        CHECK(changed.xyz() != first.xyz());
        for (int i : {0, 80, 80 * 81, 81 * 81 - 1})
            for (int d = 0; d < 3; ++d)
                CHECK(changed.xyz()[3 * i + d] == first.xyz()[3 * i + d]);
        const auto& fit = changed.metadata().extra.at("corner_fit");
        CHECK(fit.at("guide_fit") == "adjusted");
        CHECK(fit.at("point_ids") == Json::array({"1", "2", "3", "4"}));
        CHECK(fit.at("anchors_xyz_level0") == Json(scan.corners));
        const auto& audit = fit.at("hint_update");
        CHECK(audit.at("surface_uuid") == uuid);
        CHECK(audit.at("base_sha256") == base.at("sha256"));
        CHECK(audit.at("limited_readings") == 1);
        CHECK(audit.at("clipped") == 0);
        CHECK(audit.at("readings")[0].at("limited") != -40.);
        CHECK(after.sections.at("methods").size() == 2);
        CHECK(after.sections.at("transects").at("rows").size() == 1);
        CHECK_FALSE(after.sections.contains("hint_base"));

        const auto guarded = std::filesystem::path(paths.back()) / "meta.json";
        const auto prior = Json::parse(std::ifstream(guarded));
        auto stale = prior;
        stale["guide_source"]["spacing_um_xyz"][2] = 9.;
        std::ofstream(guarded) << stale.dump();
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
        CHECK_THROWS_AS((void)replay(), std::invalid_argument);
        std::ofstream(guarded) << prior.dump();
        scan.ct.spacingUm = spacing;

        auto originalCT = scan.ct;
        scan.ct = prediction;
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
        scan.ct = openCornerVolume(scan.tmp.path / "m7.zarr", cfg.volumeUuid);
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
        scan.ct = originalCT;
        // A 16-bit CT is legal for viewing but cannot act as the predictor.
        auto wrong = scan.volume<std::uint16_t>("m7-wide.zarr", raw);
        CHECK_THROWS_AS((void)section::adjustGuidePatches(pair, scan.ct, wrong, cfg.volumeUuid,
                                                         hintFile, after), std::invalid_argument);

        prediction.spacingUm = std::array{5., 5., 9.};
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
        scan.ct.spacingUm.reset();
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
        scan.ct.spacingUm = spacing;
        prediction.spacingUm = spacing;
        draft["hints"].push_back({{"row", 40}, {"col", 40}, {"depth", 2}});
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
        draft["hints"] = Json::array({hint});
        draft["base_sha256"] = std::string(64, '0');
        CHECK_THROWS_AS((void)apply(), std::invalid_argument);
    }
    auto extended = section::resliceGuidePatches(paths, scan.ct, cfg.volumeUuid, cfg.sectionAt,
                                                 std::nullopt, true);
    REQUIRE(extended.at("transects").at("rows").size() == 2);
    CHECK(extended.at("transects").at("cols")[0].at("offsets").size() == paths.size());
    extended.erase("transects");
    CHECK(extended == expected);
    const auto file = scan.tmp.path / "request.json";
    const auto request = [&](const Json& doc) {
        std::ofstream(file) << doc.dump();
        return section::resliceGuidePatches(paths, scan.ct, cfg.volumeUuid, {}, file);
    };
    Json doc = {{"format", "vc-guide-sections-v1"}, {"surface_uuid", uuid},
                {"shape", {81, 81}}, {"sites", cfg.sectionAt}};
    CHECK(request(doc) == expected);
    std::swap(paths[0], paths[1]);
    CHECK_THROWS_AS((void)request(doc), std::invalid_argument);
    const auto swapped = replay();
    CHECK(swapped.at("surface_uuid") != uuid);
    CHECK(swapped.at("methods")[0].at("name") == "Global");
    std::swap(paths[0], paths[1]);
    doc["sites"] = {{79, 1}};
    const auto other = request(doc);
    REQUIRE(other.at("sections").size() == 1);
    CHECK(other.at("sections")[0].at("row") == 79);
    for (const auto& sites : {Json::array(), Json::array({{79, 1}, {79, 1}}),
                              Json::array({{72.5, 1}}), Json::array({{2, 80}})}) {
        doc["sites"] = sites;
        CHECK_THROWS_AS((void)request(doc), std::invalid_argument);
    }
    doc["sites"] = cfg.sectionAt;
    doc["shape"] = {81, 161};
    CHECK_THROWS_AS((void)request(doc), std::invalid_argument);
    CHECK_THROWS_AS((void)section::resliceGuidePatches(paths, scan.ct, cfg.volumeUuid, cfg.sectionAt, file),
                    std::invalid_argument);
    paths[1] = paths[0];
    CHECK_THROWS_AS((void)replay(), std::invalid_argument);
    paths.resize(1);
    CHECK(replay().at("methods").size() == 1);
    scan.ct.spacingUm->at(2) = 5.;
    CHECK_THROWS_AS((void)replay(), std::invalid_argument);
}

TEST_CASE("Guide transects use shared chart rays and gap off-ray or out-of-range vertices")
{
    Scan scan(81, 81);
    chart_detail::Chart chart{};
    chart.rows = chart.cols = 81;
    for (int r = 0; r < 81; ++r) {
        for (int c = 0; c < 81; ++c) {
            chart.xyz.insert(chart.xyz.end(), {8.f + 2 * c, 6.f + 2 * r, 48.f});
            chart.normals.insert(chart.normals.end(), {0.f, 0.f, 2.f});
        }
    }
    auto moved = chart.xyz;
    const auto at = [](int r, int c) { return 3 * (r * 81 + c); };
    moved[at(70, 32)] += .25f;
    moved[at(70, 32) + 2] += 7.5f;
    moved[at(70, 33)] += .251f;
    moved[at(70, 34) + 2] -= 44.f;
    moved[at(70, 35) + 2] += 44.25f;
    const std::array views{section::GuideView{"A", chart.xyz}, section::GuideView{"B", moved}};
    const std::array<std::array<int, 2>, 3> sites{{{70, 32}, {9, 32}, {70, 11}}};
    const auto render = [&] {
        return section::reviewSelectedGuidePatch(*scan.ct.array, 81, 81, views, sites, &chart);
    };
    auto packet = render();
    const auto& t = packet.at("transects");
    REQUIRE(t.at("rows").size() == 2);
    REQUIRE(t.at("cols").size() == 2);
    CHECK(t.at("format") == "vc-guide-transects-v1");
    CHECK(t.at("radius") == 44);
    CHECK(t.at("max_slip") == .25);
    const auto& r = t.at("rows")[0];
    const auto& c = t.at("cols")[0];
    CHECK(r.at("index") == 70);
    CHECK(t.at("rows")[1].at("index") == 9);
    CHECK(c.at("index") == 32);
    CHECK(t.at("cols")[1].at("index") == 11);
    CHECK(r.at("image").get<std::string>().starts_with("iVBOR"));
    CHECK(c.at("image").get<std::string>().starts_with("iVBOR"));
    CHECK(r.at("offsets")[0][32] == 0.);
    CHECK(r.at("offsets")[1][32] == 7.5);
    CHECK(c.at("offsets")[1][70] == 7.5);
    CHECK(r.at("offsets")[1][33].is_null());
    CHECK(r.at("offsets")[1][34] == -44.);
    CHECK(r.at("offsets")[1][35].is_null());
    packet.erase("transects");
    CHECK(packet == section::reviewSelectedGuidePatch(*scan.ct.array, 81, 81, views, sites));
    chart.normals[at(70, 32) + 2] = 0;
    CHECK_THROWS_AS((void)render(), std::invalid_argument);
    chart.normals[at(70, 32) + 2] = 1;
    chart.xyz[at(70, 32) + 2] = 43;
    CHECK_THROWS_AS((void)render(), std::out_of_range);
    chart.normals.pop_back();
    CHECK_THROWS_AS((void)render(), std::invalid_argument);
}
