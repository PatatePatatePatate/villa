#include "CornerSurface.hpp"
#include "CornerPhase.hpp"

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

void checkDecode(const vcr::zarr::OpenedArray& m7)
{
    // The reader can substitute fill for a damaged chunk. That is never
    // intentional sparsity, even when the caller allows absent chunks.
    if (m7.array->stats().corrupt.load())
        throw std::runtime_error("damaged M7 chunk: " + m7.array->last_corrupt_chunk());
}

// Zarr legitimately represents an absent chunk by fill. For a local subset
// that can also mean an incomplete download. Require the whole bounding
// box of the trilinear footprint unless the user declares intentional sparsity.
void checkSupport(const Chart& chart, const vcr::zarr::OpenedArray& m7, bool allowSparse)
{
    std::array<std::int64_t, 3> lo{}, hi{};
    for (int d = 0; d < 3; ++d) {
        double lower = std::numeric_limits<double>::infinity(), upper = -lower;
        for (int i = 2 - d; i < static_cast<int>(chart.xyz.size()); i += 3) {
            const double step = radius * std::abs(double(chart.normals[i]));
            lower = std::min(lower, chart.xyz[i] - step);
            upper = std::max(upper, chart.xyz[i] + step);
        }
        if (!(lower >= 0 && upper <= m7.meta.shape[d] - 1)) {
            throw std::out_of_range("the complete normal search must be inside the M7 volume");
        }
        const auto chunk = m7.meta.chunks[d];
        lo[d] = static_cast<std::int64_t>(std::floor(lower)) / chunk;
        hi[d] = static_cast<std::int64_t>(std::ceil(upper)) / chunk;
    }
    if (allowSparse) return;
    for (auto z = lo[0]; z <= hi[0]; ++z)
        for (auto y = lo[1]; y <= hi[1]; ++y)
            for (auto x = lo[2]; x <= hi[2]; ++x)
                if (!m7.array->chunk({z, y, x})) {
                    checkDecode(m7);
                    throw std::runtime_error("missing M7 chunk at ZYX " + std::to_string(z) + "," +
                        std::to_string(y) + "," + std::to_string(x) + " in the search box");
                }
}

std::vector<float> profiles(const Chart& chart, const vcr::zarr::OpenedArray& m7)
{
    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(m7)};
    request.reportInside = true;
    request.offsets.resize(layers);
    for (int k = 0; k < layers; ++k) request.offsets[k] = static_cast<float>(k - radius);
    const vcr::grid::Points grid{chart.xyz.data(), chart.normals.data(), chart.cols, chart.rows};
    const auto result = vcr::grid::sample(grid, request);
    checkDecode(m7);
    const int count = chart.rows * chart.cols;
    if (result.inside.size() != std::size_t(count) ||
        std::find(result.inside.begin(), result.inside.end(), 0) != result.inside.end()) {
        throw std::out_of_range("missing or out-of-volume M7 sample");
    }
    std::vector<float> stack(count * layers);
    // At saturation the float trilinear sum can overshoot 255 by a few
    // ulps. Only trim numerical noise, keeping non-finite samples invalid.
    if (result.values.size() != stack.size())
        throw std::runtime_error("incomplete sample stack");
    for (int k = 0; k < layers; ++k) {
        for (int i = 0; i < count; ++i) {
            const float s = result.values[k * count + i] / 255.0f;
            if (!(s >= -1e-6f && s <= 1.0f + 1e-6f))
                throw std::runtime_error("M7 interpolation outside the uint8 range");
            stack[i * layers + k] = std::clamp(s, 0.0f, 1.0f);
        }
    }
    return stack;
}

// Test the two triangles on each diagonal against the corresponding
// triangles of the bilinear scaffold. This cannot rule out sheet switches.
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

std::shared_ptr<vcr::zarr::OpenedArray> openCornerVolume(
    const std::filesystem::path& path, const std::string& volumeUuid)
{
    namespace fs = std::filesystem;
    const auto root = fs::canonical(path);
    if (!fs::is_directory(root) || volumeUuid.empty())
        throw std::invalid_argument("expected local M7 directory and volume ID");
    // openArray(level) would silently assign the identity placement even
    // to a reduced level. Resolve the physical level from its store instead.
    for (auto p = root.parent_path(); p != p.root_path(); p = p.parent_path()) {
        if (vcr::zarr::isLocalZarrNode(p) || p.extension() == ".zarr")
            throw std::invalid_argument("pass the M7 store root, not a child of " + p.string());
    }
    vcr::zarr::OpenOptions local;
    local.threads = 1;
    vcr::sources::Source source;
    source.id = "m7";
    source.axes = std::vector<std::string>{"z", "y", "x"};
    source.storage.location = root.string();
    source.storage.format = "zarr";
    const auto checkFrame = [&](const nlohmann::json& attrs) {
        // Honor both flat and nested declarations, including disagreements
        // between the array and the enclosing group.
        objects::mergeGeometryCoordinates(objects::volumeCoordinates(volumeUuid, 1),
                                          objects::sourceGeometryCoordinates(attrs));
        if (attrs.contains("origin_xyz") && attrs.at("origin_xyz") != nlohmann::json::array({0, 0, 0}))
            throw std::invalid_argument("cropped M7 origin is unsupported");
        if (attrs.contains("coordinateTransformations")) {
            const auto& transforms = attrs.at("coordinateTransformations");
            if (!transforms.is_array()) throw std::invalid_argument("invalid M7 coordinate transformations");
            const auto grid = vcr::sources::storageTransform({"z", "y", "x"}, {}, {transforms});
            if (grid.transform && grid.transform->forward != vcr::catalog::Affine::identity())
                throw std::invalid_argument("M7 coordinates must be native level-zero voxels");
        }
    };
    if (!vcr::zarr::isArrayNode(root.string(), local)) {
        auto group = vcr::zarr::Group::open(root.string(), local);
        checkFrame(group.attributes());
        const auto level = vcr::zarr::openPyramidLevel(root.string(), 0, local);
        source.storage.selection.arrayPath = fs::relative(level.location, root).generic_string();
    }
    vcr::sources::SourceReader::Settings settings;
    settings.options = [local](const std::string&) { return local; };
    vcr::sources::SourceReader reader(vcr::sources::finished(std::move(source)), std::move(settings));
    auto opened = reader.zarrArray();
    if (!opened || !reader.directArray() || reader.rawAxes() != std::vector<std::string>{"z", "y", "x"})
        throw std::invalid_argument("expected a scalar ZYX array");
    checkFrame(vcr::zarr::arrayAttributes(*opened, local));
    const auto& resolved = reader.resolved();
    // Storage spacing in physical units does not change level-zero indices.
    // Reject shifted origins and non-identity transforms in voxel units.
    if (resolved.storageFromArray) {
        const auto& t = resolved.storageFromArray->forward;
        if (t(0, 3) != 0 || t(1, 3) != 0 || t(2, 3) != 0 ||
            (!resolved.storageUnits && t != vcr::catalog::Affine::identity()))
            throw std::invalid_argument("M7 coordinate frame is shifted or rescaled");
    }
    return opened;
}

vcr::tifxyz::Surface surfaceFromCorners(
    const CornerCoordinates& corners, const vcr::zarr::OpenedArray& m7, const CornerOptions& options)
{
    if (!m7.array || m7.meta.shape.size() != 3 || m7.meta.type.kind != 'u' ||
        m7.meta.type.itemsize != 1 || m7.placement.scale != std::array<double, 3>{1, 1, 1} ||
        m7.placement.offset != std::array<double, 3>{0, 0, 0}) {
        throw std::invalid_argument("a scalar uint8 ZYX array registered at level zero is required");
    }
    const auto& spec = m7.array->spec();
    if (m7.meta.chunks.size() != 3 || m7.meta.chunks != spec.chunks || m7.meta.shape != spec.shape ||
        spec.itemsize != 1 || std::any_of(spec.chunks.begin(), spec.chunks.end(), [](auto c) { return c <= 0; }))
        throw std::invalid_argument("M7 grid does not match the stored array");
    if (options.allowSparse && spec.fill != std::vector<std::uint8_t>{0})
        throw std::invalid_argument("sparse M7 must use zero as its missing-chunk fill");
    if (options.volumeUuid.empty()) throw std::invalid_argument("missing volume ID");
    const auto chart = scaffold(corners, options);
    checkSupport(chart, m7, options.allowSparse);
    const auto stack = profiles(chart, m7);
    const int h = chart.rows, w = chart.cols;
    const auto offsets = fitCornerPhase(h, w, stack);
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
    const int cornerIndices[] = {0, w - 1, (h - 1) * w, h * w - 1};
    for (int j = 0; j < 4; ++j)
        for (int a = 0; a < 3; ++a)
            if (xyz[3 * cornerIndices[j] + a] != static_cast<float>(corners[j][a]))
                throw std::runtime_error("a locked corner moved");
    const double cosine = checkFaces(chart, xyz);
    const double support = double(hits) / (h * w);
    std::vector<std::string> flags;
    if (cosine < .35) flags.emplace_back("steep local faces");
    if (support < .70) flags.emplace_back("weak M7 support");
    if (atLimit) flags.emplace_back("normal search limit reached");
    if (maxStep > 3.5f) flags.emplace_back("large adjacent changes in depth");
    vcr::tifxyz::Metadata meta;
    meta.scale = {1.0 / pitch, 1.0 / pitch};
    meta.extra = {
        {"volume_uuid", options.volumeUuid}, {"scale_factor", 1},
        {"review_status", "unreviewed"}, {"method", "four_corner_phase"},
        {"corner_fit", {{"rows", h}, {"cols", w}, {"flags", flags}, {"allow_sparse", options.allowSparse},
            {"m7_support", support}, {"min_face_cosine", cosine},
            {"max_neighbor_offset_step", maxStep}, {"at_search_limit", atLimit}}}};
    return vcr::tifxyz::Surface(h, w, std::move(xyz), {}, std::move(meta));
}

} // namespace vc::snap
