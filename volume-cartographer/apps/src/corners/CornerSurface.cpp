#include "CornerSurface.hpp"
#include "CornerAssisted.hpp"
#include "CornerEdits.hpp"
#include "CornerGrid.hpp"
#include "CornerPhase.hpp"
#include "CornerReview.hpp"
#include "CornerSections.hpp"
#include "GuidePatchSections.hpp"

#include <opencv2/core.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/native/rounding.hpp>
#include <vc_reader/source_reader.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vc::snap {
namespace {

constexpr int radius = 44;
constexpr int layers = 2 * radius + 1;
constexpr int pitch = 2;

cv::Vec3d point(const std::vector<float>& data, int index)
{
    return {data[3 * index], data[3 * index + 1], data[3 * index + 2]};
}

int samples(double a, double b, std::optional<int> requested)
{
    const double n = requested ? *requested : 1 + vcr::round_half_even((a + b) / (2 * pitch));
    if (!(n >= 21 && n <= 181)) {
        throw std::invalid_argument("use between 21 and 181 knots on each axis");
    }
    return static_cast<int>(n);
}

struct Chart {
    int rows, cols;
    std::vector<float> xyz, normals;
    int guideRows = 2, guideCols = 2;
    bool wide = false;
};

Chart scaffold(const CornerCoordinates& corners, const CornerOptions& options)
{
    std::vector<float> anchors;
    for (const auto& p : corners) {
        for (double v : p) {
            if (!(v >= 0 && v <= std::numeric_limits<float>::max())) {
                throw std::invalid_argument("expected nonnegative finite XYZ in level-zero voxels");
            }
            anchors.push_back(static_cast<float>(v));
        }
    }
    const auto length = [&](int a, int b) { return cv::norm(point(anchors, a) - point(anchors, b)); };
    const int h = samples(length(0, 2), length(1, 3), options.rows);
    const int w = samples(length(0, 1), length(2, 3), options.cols);
    Chart chart{h, w, std::vector<float>(3 * h * w), std::vector<float>(3 * h * w)};
    vcr::grid::SurfaceOptions linear;
    linear.interpolation = vcr::grid::Interpolation::Linear;
    const vcr::grid::Surface patch({anchors.data(), 2, 2, 6}, linear);
    patch.resample({0, 0, 1.0 / (w - 1), 1.0 / (h - 1), w, h}, chart.xyz.data(), chart.normals.data());

    const auto center = point(chart.normals, (h / 2) * w + w / 2);
    for (int i = 0; i < h * w; ++i) {
        if (!(point(chart.normals, i).dot(center) >= 0.45)) {
            throw std::invalid_argument("corners cross, collapse or fold too sharply");
        }
        const auto p = point(chart.xyz, i);
        const auto check = [&](int j) {
            const double d = cv::norm(point(chart.xyz, j) - p);
            if (!(0.60 * pitch <= d && d <= 1.40 * pitch)) {
                throw std::invalid_argument("corner spacing inconsistent with a two-voxel pitch");
            }
        };
        if (i % w) check(i - 1);
        if (i >= w) check(i - w);
        if (i % w && i >= w) {
            const auto u = p - point(chart.xyz, i - 1);
            const auto v = p - point(chart.xyz, i - w);
            if (cv::norm(u.cross(v)) < 0.1 * cv::norm(u) * cv::norm(v))
                throw std::invalid_argument("the corner chart is nearly collinear");
        }
    }
    return chart;
}

Chart scaffold(const GuideCoordinates& guides, const CornerOptions& options)
{
    constexpr int side = 161;
    if (options.rows.value_or(side) != side || options.cols.value_or(side) != side)
        throw std::invalid_argument("the guide grid requires exactly 161 rows and columns");

    // Each guide interval spans 80 knots. Check the physical scale and
    // shear of the four coarse cells before sampling any M7 or CT data.
    const auto at = [&](int i) {
        const auto& p = guides[i];
        return cv::Vec3d{p[0], p[1], p[2]};
    };
    for (const int tl : {0, 1, 3, 4}) {
        for (const int i : {tl, tl + 1, tl + 3, tl + 4}) {
            const auto across = at(i + (i % 3 == tl % 3 ? 1 : -1)) - at(i);
            const auto down = at(i + (i < tl + 3 ? 3 : -3)) - at(i);
            const double a = cv::norm(across), b = cv::norm(down);
            if (!(100 <= a && a <= 212 && 100 <= b && b <= 212))
                throw std::invalid_argument("adjacent guides must be 100 to 212 level-zero voxels apart");
            if (!(std::abs(across.dot(down)) <= .65 * a * b))
                throw std::invalid_argument("guide grid has excessive shear");
        }
    }
    Chart chart{side, side, std::vector<float>(3 * side * side), std::vector<float>(3 * side * side), 3, 3};
    sampleGuideGrid(guides, chart.xyz, chart.normals);
    return chart;
}

Chart guidePatch(std::span<const std::array<double, 3>> guides, int nr, int nc,
                 const CornerOptions& options)
{
    if (nr < 2 || nr > 9 || nc < 2 || nc > 9 || guides.size() != std::size_t(nr * nc))
        throw std::invalid_argument("specify a complete grid of 2 to 9 guides on each axis");
    const int h = 80 * (nr - 1) + 1, w = 80 * (nc - 1) + 1;
    if (options.rows.value_or(h) != h || options.cols.value_or(w) != w)
        throw std::invalid_argument("guide patch dimensions must agree with 80 intervals per guide spacing");
    Chart chart{h, w, std::vector<float>(3 * h * w), std::vector<float>(3 * h * w), nr, nc, true};
    sampleGuidePatch(nr, nc, guides, chart.xyz, chart.normals);
    return chart;
}

// Zarr legitimately represents an absent chunk by fill. For a local subset
// that can also mean an incomplete download. Require the whole bounding
// box of the trilinear footprint unless the user declares intentional sparsity.
section::Box checkSupport(const Chart& chart, const vcr::zarr::OpenedArray& volume, bool allowSparse, const char* channel)
{
    section::Box box;
    std::array<std::int64_t, 3> lo{}, hi{};
    for (int d = 0; d < 3; ++d) {
        double lower = std::numeric_limits<double>::infinity(), upper = -lower;
        for (int i = 2 - d; i < static_cast<int>(chart.xyz.size()); i += 3) {
            const double step = radius * std::abs(double(chart.normals[i]));
            lower = std::min(lower, chart.xyz[i] - step);
            upper = std::max(upper, chart.xyz[i] + step);
        }
        if (!(lower >= 0 && upper <= volume.meta.shape[d] - 1)) {
            throw std::out_of_range("the complete normal search must be inside the volume");
        }
        const auto chunk = volume.meta.chunks[d];
        box.first[2 - d] = static_cast<std::int64_t>(std::floor(lower));
        box.last[2 - d] = static_cast<std::int64_t>(std::ceil(upper));
        lo[d] = box.first[2 - d] / chunk;
        hi[d] = box.last[2 - d] / chunk;
    }
    if (allowSparse) return box;
    for (auto z = lo[0]; z <= hi[0]; ++z)
        for (auto y = lo[1]; y <= hi[1]; ++y)
            for (auto x = lo[2]; x <= hi[2]; ++x)
                if (!volume.array->chunk({z, y, x})) {
                    section::checkDecode(volume, channel);
                    throw std::runtime_error(std::string("missing ") + channel + " chunk at ZYX " + std::to_string(z) + "," +
                        std::to_string(y) + "," + std::to_string(x) + " in the search box");
                }
    return box;
}

std::vector<float> profiles(const Chart& chart, const vcr::zarr::OpenedArray& volume, const char* channel)
{
    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(volume)};
    request.reportInside = true;
    request.offsets.resize(layers);
    for (int k = 0; k < layers; ++k) request.offsets[k] = static_cast<float>(k - radius);
    const vcr::grid::Points grid{chart.xyz.data(), chart.normals.data(), chart.cols, chart.rows};
    return section::checkedSamples(vcr::grid::sample(grid, request), volume, channel,
                                   chart.rows * chart.cols, layers);
}

// A curved patch can cross a long diagonal of a volume. Checking the whole
// cuboid would demand chunks far away from any sampled point. Bound the
// checked footprint and vc_reader scratch by a local 20 x 20 tile. Retain
// the common chart normals across these boundaries.
std::vector<float> sampleM7(const Chart& chart, const vcr::zarr::OpenedArray& m7, bool allowSparse)
{
    if (!chart.wide) {
        checkSupport(chart, m7, allowSparse, "M7");
        return profiles(chart, m7, "M7");
    }

    constexpr int stride = 20;
    std::vector<float> stack(chart.rows * chart.cols * layers);
    Chart tile{};
    for (int r = 0; r < chart.rows; r += stride) {
        tile.rows = std::min(stride, chart.rows - r);
        for (int c = 0; c < chart.cols; c += stride) {
            tile.cols = std::min(stride, chart.cols - c);
            tile.xyz.resize(3 * tile.rows * tile.cols);
            tile.normals.resize(tile.xyz.size());
            for (int i = 0; i < tile.rows; ++i) {
                const int src = 3 * ((r + i) * chart.cols + c);
                const int dest = 3 * i * tile.cols;
                std::copy_n(chart.xyz.data() + src, 3 * tile.cols, tile.xyz.data() + dest);
                std::copy_n(chart.normals.data() + src, 3 * tile.cols, tile.normals.data() + dest);
            }
            checkSupport(tile, m7, allowSparse, "M7");
            const auto part = profiles(tile, m7, "M7");
            for (int i = 0; i < tile.rows; ++i) {
                const int src = layers * i * tile.cols;
                const int dest = layers * ((r + i) * chart.cols + c);
                std::copy_n(part.data() + src, layers * tile.cols, stack.data() + dest);
            }
        }
    }
    return stack;
}

// Test the two triangles on each diagonal against the corresponding
// triangles of the initial scaffold. This cannot rule out sheet switches.
double checkFaces(const Chart& chart, const std::vector<float>& xyz)
{
    double worst = 1.0;
    for (int r = 0; r + 1 < chart.rows; ++r) {
        for (int c = 0; c + 1 < chart.cols; ++c) {
            const int i = r * chart.cols + c;
            const int cell[] = {i, i + 1, i + 1 + chart.cols, i + chart.cols};
            for (int j = 0; j < 4; ++j) {
                const auto normal = [&](const std::vector<float>& p) {
                    const auto a = point(p, cell[j]);
                    return (point(p, cell[(j + 1) % 4]) - a).cross(point(p, cell[(j + 3) % 4]) - a);
                };
                const auto old = normal(chart.xyz), next = normal(xyz);
                const double base = cv::norm(old) * cv::norm(next);
                if (!(base > 1e-10 && old.dot(next) > 0)) {
                    throw std::runtime_error("a proposed face collapsed or reversed, inspect the anchors");
                }
                worst = std::min(worst, old.dot(next) / base);
            }
        }
    }
    return worst;
}

} // namespace

CornerVolume openCornerVolume(
    const std::filesystem::path& path, const std::string& volumeUuid, const CornerVolume* reference,
    std::shared_ptr<vcr::MemoryCache> cache)
{
    namespace fs = std::filesystem;
    const auto root = fs::canonical(path);
    if (!fs::is_directory(root) || volumeUuid.empty())
        throw std::invalid_argument("expected local array directory and volume ID");
    // openArray(level) would silently assign the identity placement even
    // to a reduced level. Resolve the physical level from its store instead.
    for (auto p = root.parent_path(); p != p.root_path(); p = p.parent_path()) {
        if (vcr::zarr::isLocalZarrNode(p) || p.extension() == ".zarr")
            throw std::invalid_argument("pass the Zarr store root, not a child of " + p.string());
    }
    vcr::zarr::OpenOptions local;
    local.threads = 1;
    local.memoryCache = std::move(cache);
    vcr::sources::Source source;
    source.id = "corner-input";
    source.axes = std::vector<std::string>{"z", "y", "x"};
    source.storage.location = root.string();
    source.storage.format = "zarr";
    const auto checkFrame = [&](const nlohmann::json& attrs, bool groupRoot) {
        // Honor both flat and nested declarations, including disagreements
        // between the array and the enclosing group.
        objects::mergeGeometryCoordinates(objects::volumeCoordinates(volumeUuid, 1),
                                          objects::sourceGeometryCoordinates(attrs));
        for (const auto* key : {"origin_xyz", "xyz_origin", "origin", "offset"}) {
            if (attrs.contains(key) && attrs.at(key) != nlohmann::json::array({0, 0, 0}))
                throw std::invalid_argument("cropped volume origin is unsupported");
        }
        if (attrs.contains("coordinate_binding") || (attrs.contains("level") && attrs.at("level") != 0))
            throw std::invalid_argument("expected an aligned level-zero volume");
        // SourceReader prefers axes over _ARRAY_DIMENSIONS. Check both if
        // present, including at the group root outside the multiscale series.
        for (const auto* key : {"axes", "_ARRAY_DIMENSIONS"}) {
            if (!attrs.contains(key)) continue;
            const auto& axes = attrs.at(key);
            if (!axes.is_array() || axes.size() != 3)
                throw std::invalid_argument("expected three volume axes");
            constexpr const char* names[] = {"z", "y", "x"};
            for (std::size_t i = 0; i < axes.size(); ++i) {
                const auto& axis = axes.at(i);
                if (axis != names[i] && !(axis.is_object() && axis.contains("name") && axis.at("name") == names[i]))
                    throw std::invalid_argument("expected consistent ZYX axes");
            }
        }
        if (attrs.contains("coordinateTransformations")) {
            const auto& transforms = attrs.at("coordinateTransformations");
            if (!transforms.is_array()) throw std::invalid_argument("invalid volume coordinate transformations");
            // Array transforms are resolved with the series' units below.
            // A group-level declaration outside multiscales has no such context.
            if (groupRoot) {
                const auto grid = vcr::sources::storageTransform({"z", "y", "x"}, {}, {transforms});
                if (grid.transform && grid.transform->forward != vcr::catalog::Affine::identity())
                    throw std::invalid_argument("volume coordinates must be native level-zero voxels");
            }
        }
    };
    if (!vcr::zarr::isArrayNode(root.string(), local)) {
        auto group = vcr::zarr::Group::open(root.string(), local);
        checkFrame(group.attributes(), true);
        const auto level = vcr::zarr::openPyramidLevel(root.string(), 0, local);
        source.storage.selection.arrayPath = fs::relative(level.location, root).generic_string();
    }
    vcr::sources::SourceReader::Settings settings;
    settings.options = [local](const std::string&) { return local; };
    vcr::sources::SourceReader reader(vcr::sources::finished(std::move(source)), std::move(settings));
    auto opened = reader.zarrArray();
    if (!opened || !reader.directArray() || reader.rawAxes() != std::vector<std::string>{"z", "y", "x"})
        throw std::invalid_argument("expected a scalar ZYX array");
    checkFrame(vcr::zarr::arrayAttributes(*opened, local), false);
    const auto& resolved = reader.resolved();
    CornerVolume input{opened, std::nullopt};
    // Storage spacing in physical units does not change level-zero indices.
    // Reject shifted origins and non-identity transforms in voxel units.
    if (resolved.storageFromArray) {
        const auto& t = resolved.storageFromArray->forward;
        if (t(0, 3) != 0 || t(1, 3) != 0 || t(2, 3) != 0 ||
            (!resolved.storageUnits && t != vcr::catalog::Affine::identity()))
            throw std::invalid_argument("volume coordinate frame is shifted or rescaled");
        if (resolved.storageUnits) {
            // The reader converts dimensional NGFF transforms to micrometers.
            if (*resolved.storageUnits != "micrometer")
                throw std::invalid_argument("unsupported physical spacing units");
            input.spacingUm = std::array<double, 3>{t(0, 0), t(1, 1), t(2, 2)};
            for (int d = 0; d < 3; ++d) {
                const double size = (*input.spacingUm)[d];
                if (!std::isfinite(size) || size <= 0)
                    throw std::invalid_argument("invalid physical voxel spacing");
                if (reference && reference->spacingUm) {
                    const double other = (*reference->spacingUm)[d];
                    if (std::abs(size - other) > 1e-6 * std::max(size, other))
                        throw std::invalid_argument("CT and M7 physical voxel spacing must match");
                }
            }
        }
    }
    return input;
}

namespace {

vcr::tifxyz::Surface fitSurface(
    std::span<const std::array<double, 3>> anchors, const Chart& chart,
    const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection, const vcr::zarr::OpenedArray* ct)
{
    if (options.sections && (!ct || !inspection))
        throw std::invalid_argument("CT sections require a review and a registered CT volume");
    if ((options.editable || chart.wide) && ct == &m7)
        throw std::invalid_argument("CT must be distinct from M7");
    if (ct && !inspection) throw std::invalid_argument("CT is only used for inspection");
    section::checkVolume(m7, false);
    if (ct) {
        section::checkVolume(*ct, true);
        if (ct->meta.shape != m7.meta.shape)
            throw std::invalid_argument("CT and M7 level-zero shapes must match");
    }
    const auto& spec = m7.array->spec();
    if (options.allowSparse && spec.fill != std::vector<std::uint8_t>{0})
        throw std::invalid_argument("sparse M7 must use zero as its missing-chunk fill");
    if (options.volumeUuid.empty()) throw std::invalid_argument("missing volume ID");
    const bool four = !chart.wide && anchors.size() == 4;
    const int h = chart.rows, w = chart.cols;
    if (chart.wide) {
        if (options.pathConsensus || options.comparePaths || options.editable)
            throw std::invalid_argument("a guide patch requires a global phase fit");
        if ((inspection || options.compareGuides) && !options.sections)
            throw std::invalid_argument("a guide patch review requires CT sections");
        if (options.guideFit != GuideFit::Global && options.guideFit != GuideFit::Joint)
            throw std::invalid_argument("unknown guide fit");
    } else if (options.guideFit != GuideFit::Global || options.compareGuides) {
        throw std::invalid_argument("guide fit selection requires a rectangular guide patch");
    }
    if (!options.sectionAt.empty()) {
        if (!chart.wide || !options.sections)
            throw std::invalid_argument("custom section positions require guide patch sections");
        section::validateGuideSites(h, w, options.sectionAt);
    }
    if (options.editable && (!four || h != 81 || w != 81 || options.pathConsensus ||
                             options.comparePaths || !ct || !inspection))
        throw std::invalid_argument("editing requires a four-corner 81 x 81 phase review with CT");
    if (options.assisted && !options.editable)
        throw std::invalid_argument("assisted measurements require an editable review");
    if (options.corrections && !options.editable)
        throw std::invalid_argument("corrections require an editable review");
    if (options.confirmLargeShift && !options.corrections)
        throw std::invalid_argument("large-shift confirmation requires a correction file");
    if (options.comparePaths && !inspection)
        throw std::invalid_argument("path comparison requires a review");
    if (options.pathConsensus || options.comparePaths) {
        // A 161 x 161 four-corner chart must not acquire five extra pins.
        const int size = four ? 81 : 161;
        if (h != size || w != size)
            throw std::invalid_argument(four ? "path fitting requires --rows 81 --cols 81 for four points"
                                               : "path fitting requires a 161 x 161 nine-guide chart");
    }
    const auto stack = sampleM7(chart, m7, options.allowSparse);
    const auto solve = [&](bool paths) {
        if (chart.wide) return paths ? fitWidePathPhase(h, w, stack) : fitWidePhase(h, w, stack);
        if (paths) return fitPathPhase(h, w, stack);
        return four ? fitCornerPhase(h, w, stack) : fitGuidePhase(h, w, stack);
    };
    const bool joint = options.guideFit == GuideFit::Joint;
    const auto original = solve(chart.wide ? joint : options.pathConsensus);
    const auto request = options.corrections ? edit::read(*options.corrections) : edit::Request{options.assisted, {}};
    if (request.assisted && !options.assisted)
        throw std::invalid_argument("use --assisted with this set of noisy measurements");
    // Match the exact input available to the offline inspector. The phase
    // estimate and the support diagnostics still use full-precision samples.
    std::vector<std::uint8_t> displayed;
    if (inspection && !chart.wide) displayed = section::displayBytes(stack);
    const bool edited = !request.clicks.empty();
    AssistedResult correction;
    if (edited) {
        if (request.assisted) correction = estimateDepthClicks(original, displayed, request.clicks);
        else correction.offsets = applyDepthClicks(original, request.clicks);
    }
    const auto& offsets = edited ? correction.offsets : original;
    std::vector<float> xyz = chart.xyz;
    int hits = 0, atLimit = 0;
    float maxStep = 0;
    for (int i = 0; i < h * w; ++i) {
        const float dz = offsets[i];
        if (!(std::abs(dz) <= radius - 2)) throw std::runtime_error("invalid normal offset");
        const int k = static_cast<int>(std::floor(dz)) + radius;
        const float signal = std::lerp(stack[i * layers + k], stack[i * layers + k + 1], dz + radius - k);
        hits += signal >= 0.2f;
        atLimit += std::abs(dz) >= radius - 2.01f;
        if (i % w) maxStep = std::max(maxStep, std::abs(dz - offsets[i - 1]));
        if (i >= w) maxStep = std::max(maxStep, std::abs(dz - offsets[i - w]));
        for (int a = 0; a < 3; ++a) xyz[3*i+a] += dz * chart.normals[3*i+a];
    }
    const int nr = chart.guideRows, nc = chart.guideCols;
    for (int j = 0; j < nr * nc; ++j) {
        const int row = (j / nc) * (h - 1) / (nr - 1);
        const int col = (j % nc) * (w - 1) / (nc - 1);
        for (int a = 0; a < 3; ++a)
            if (xyz[3 * (row * w + col) + a] != static_cast<float>(anchors[j][a]))
                throw std::runtime_error("a locked guide moved");
    }
    const double cosine = checkFaces(chart, xyz);
    const double support = double(hits) / (h * w);
    std::vector<std::string> flags;
    if (cosine < .35) flags.emplace_back("steep local faces");
    if (support < .70) flags.emplace_back("weak M7 support");
    if (atLimit) flags.emplace_back("normal search limit reached");
    if (maxStep > 3.5f) flags.emplace_back("large adjacent changes in depth");
    double totalDifference = 0;
    double maxDifference = 0;
    int peak = 0;
    // Legacy profiles report signed-depth differences. Guide comparisons
    // use Euclidean distances between the final float32 XYZ positions.
    const auto compare = [&](std::span<const float> proposal) {
        auto other = chart.xyz;
        for (int i = 0; i < h * w; ++i) {
            const float dz = proposal[i];
            if (!(std::abs(dz) <= radius - 2) ||
                ((i / w) % 80 == 0 && (i % w) % 80 == 0 && dz != 0))
                throw std::runtime_error("invalid comparison offset");
            for (int a = 0; a < 3; ++a) other[3*i+a] += dz * chart.normals[3*i+a];
            const double delta = chart.wide ? cv::norm(point(other, i) - point(xyz, i))
                                            : std::abs(double(dz) - offsets[i]);
            totalDifference += delta;
            if (delta > maxDifference) {
                maxDifference = delta;
                peak = i;
            }
        }
        checkFaces(chart, other);
        return other;
    };
    nlohmann::json editing;
    const auto diagnostics = cornerReview(h, w, stack, offsets);
    if (inspection && chart.wide) {
        // Keep only the rendered packet. A full normal-profile dump for
        // a 641 by 641 chart would contain over 73 million display values.
        CornerInspection review;
        std::vector<section::GuideView> views{{joint ? "Joint" : "Global", xyz}};
        std::vector<float> other;
        if (options.compareGuides) {
            const auto alternative = solve(!joint);
            other = compare(alternative);
            views.push_back({joint ? "Global" : "Joint", other});
        }
        review.sections = section::reviewGuidePatch(*ct, h, w, views, options.sectionAt, offsets,
                                                    diagnostics.weakCell, maxDifference > 0 ? peak : -1);
        *inspection = std::move(review);
    } else if (inspection) {
        CornerInspection review;
        std::vector<float> other;
        review.offsets = offsets;
        if (options.comparePaths || edited) {
            // Compare an edit against the immutable original. Never label that
            // curve as a path estimate in the exported profile inspector.
            if (options.comparePaths) review.alternativeOffsets = solve(!options.pathConsensus);
            const auto& comparison = edited ? original : review.alternativeOffsets;
            other = compare(comparison);
        }
        review.m7 = std::move(displayed);
        if (ct) {
            const auto box = checkSupport(chart, *ct, false, "CT");
            const auto samples = profiles(chart, *ct, "CT");
            const auto window = section::ctWindow(samples);
            review.ct = section::displayBytes(samples, window);
            if (options.editable) {
                if (samples == stack || review.ct == review.m7)
                    throw std::invalid_argument("CT and M7 have identical profiles, check the CT source");
                const auto base = edit::identity(options.volumeUuid, anchors, options.allowSparse,
                                                 original, review.m7, review.ct);
                if (options.corrections && options.corrections->at("base_sha256") != base)
                    throw std::invalid_argument("corrections do not match this original fit and CT review");
                if (maxDifference >= edit::warning) {
                    if (!options.confirmLargeShift)
                        throw std::invalid_argument("possible layer change (>=6 voxels). Inspect the CT before "
                                                    "using --confirm-large-shift");
                    flags.emplace_back("large depth correction, check neighboring sheets");
                }
                if (std::any_of(correction.suspicious.begin(), correction.suspicious.end(),
                                [](double p) { return p >= .5; }))
                    flags.emplace_back("one or more measurements have low confidence, recheck CT");
                if (correction.clipped)
                    flags.emplace_back("assisted depth clipped at the search limit");
                editing = {{"base_sha256", base}, {"mode", request.assisted ? "assisted" : "fixed"},
                    {"max_change", maxDifference},
                    {"clicks", edited ? options.corrections->at("clicks") : nlohmann::json::array()}};
                review.editing = editing;
                review.editing["baseline_offsets"] = original;
                if (options.assisted) review.editing["assistance"] = true;
                if (request.assisted) {
                    // Preserve per-point diagnostics only in local mesh metadata.
                    editing["broad_noise_probability"] = correction.suspicious;
                    editing["clipped_vertices"] = correction.clipped;
                }
            }
            if (options.sections) {
                std::vector<int> editIndices;
                for (const auto& p : request.clicks) editIndices.push_back(p.row * w + p.col);
                const section::Selection view{h, w, diagnostics.weakCell, peak,
                                              options.pathConsensus, editIndices, edited && request.assisted};
                auto& packet = review.sections;
                packet = section::render(*ct, box, window, view, xyz, other);
                packet["flags"] = flags;
                packet["guide_grid"] = nr;
                if (options.comparePaths) {
                    packet["path_disagreement_cell"] = {peak / w, peak % w};
                    packet["max_path_disagreement"] = maxDifference;
                } else if (edited) {
                    packet["edit_peak_cell"] = {peak / w, peak % w};
                    packet["max_change"] = maxDifference;
                }
            }
        }
        *inspection = std::move(review);
    }
    vcr::tifxyz::Metadata meta;
    meta.scale = {1.0 / pitch, 1.0 / pitch};
    meta.extra = {
        {"volume_uuid", options.volumeUuid}, {"scale_factor", 1},
        {"review_status", "unreviewed"}, {"method", four ? "four_corner_phase" :
            (chart.wide ? "guide-patch-phase-v1" : "nine-guide-phase-v1")},
        {"corner_fit", {{"rows", h}, {"cols", w}, {"flags", flags}, {"allow_sparse", options.allowSparse},
            {"m7_support", support}, {"min_face_cosine", cosine},
            {"review_priority", diagnostics.priority}, {"weak_support_cell", diagnostics.weakCell},
            {"mean_support_gap", diagnostics.gap}, {"rms_neighbor_offset_step", diagnostics.rms},
            {"max_neighbor_offset_step", maxStep}, {"at_search_limit", atLimit}}}};
    if (options.editable) {
        auto& fit = meta.extra["corner_fit"];
        fit["correction_count"] = editing.at("clicks").size();
        fit["max_change"] = maxDifference;
        fit["editing"] = std::move(editing);
        if (edited)
            meta.extra["method"] = request.assisted ? "four-corner-assisted-v1" : "four-corner-edits-v1";
    }
    if (!four) meta.extra["corner_fit"]["guide_grid"] = {nr, nc};
    if (joint) {
        meta.extra["method"] = "guide-patch-joint-v1";
        meta.extra["corner_fit"]["guide_fit"] = "joint";
    }
    if (options.compareGuides) {
        auto& fit = meta.extra["corner_fit"];
        fit["guide_fit"] = joint ? "joint" : "global";
        fit["mean_guide_disagreement"] = totalDifference / (h * w);
        fit["max_guide_disagreement"] = maxDifference;
        fit["guide_disagreement_cell"] = {peak / w, peak % w};
    }
    if (options.pathConsensus)
        meta.extra["method"] = four ? "four-corner-path-v1" : "nine-guide-path-v1";
    if (options.pathConsensus || options.comparePaths)
        meta.extra["corner_fit"]["fit_method"] = options.pathConsensus ? "path" : "phase";
    if (options.comparePaths) {
        auto& fit = meta.extra["corner_fit"];
        fit["mean_path_disagreement"] = totalDifference / (h * w);
        fit["max_path_disagreement"] = maxDifference;
        fit["path_disagreement_cell"] = {peak / w, peak % w};
    }
    return vcr::tifxyz::Surface(h, w, std::move(xyz), {}, std::move(meta));
}

} // namespace

vcr::tifxyz::Surface surfaceFromCorners(
    const CornerCoordinates& corners, const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection, const vcr::zarr::OpenedArray* ct)
{
    return fitSurface(corners, scaffold(corners, options), m7, options, inspection, ct);
}

vcr::tifxyz::Surface surfaceFromGuides(
    const GuideCoordinates& guides, const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection, const vcr::zarr::OpenedArray* ct)
{
    return fitSurface(guides, scaffold(guides, options), m7, options, inspection, ct);
}

vcr::tifxyz::Surface surfaceFromGuidePatch(
    std::span<const std::array<double, 3>> guides, int guideRows, int guideCols,
    const vcr::zarr::OpenedArray& m7, const CornerOptions& options,
    CornerInspection* inspection, const vcr::zarr::OpenedArray* ct)
{
    const auto chart = guidePatch(guides, guideRows, guideCols, options);
    return fitSurface(guides, chart, m7, options, inspection, ct);
}

} // namespace vc::snap
