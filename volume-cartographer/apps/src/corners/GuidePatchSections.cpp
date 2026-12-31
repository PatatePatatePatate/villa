#include "GuidePatchSections.hpp"
#include "CornerChart.hpp"
#include "CornerSampling.hpp"
#include "CornerSlice.hpp"

#include <vc_reader/image_write.hpp>
#include <boost/archive/iterators/base64_from_binary.hpp>
#include <boost/archive/iterators/transform_width.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vc::snap::section {
namespace {

using Volume = vcr::zarr::OpenedArray;
using XYZ = std::array<int, 3>;
using Knot = std::array<int, 2>;
constexpr int side = 321, half = side / 2;

std::string base64(std::span<const std::uint8_t> bytes)
{
    namespace iter = boost::archive::iterators;
    using Encoder = iter::base64_from_binary<iter::transform_width<const std::uint8_t*, 6, 8>>;
    if (bytes.empty()) return {};
    std::string text(Encoder(bytes.data()), Encoder(bytes.data() + bytes.size()));
    text.append((3 - bytes.size() % 3) % 3, '=');
    return text;
}

std::string png(const std::vector<std::uint8_t>& gray, int width, int height)
{
    return base64(vcr::sources::encodePng({gray.data(), "|u1", height, width}));
}

// reportInside tests the volume extent. An absent in-volume chunk can still
// read as fill. Require the exact union of trilinear supports within one tile.
class Coverage {
    const Volume& ct;
    std::set<std::array<std::int64_t, 3>> needed;

public:
    explicit Coverage(const Volume& source) : ct(source) {}

    void include(const XYZ& low, const XYZ& high)
    {
        const auto& c = ct.meta.chunks;
        for (auto z = low[2] / c[0]; z <= high[2] / c[0]; ++z)
            for (auto y = low[1] / c[1]; y <= high[1] / c[1]; ++y)
                for (auto x = low[0] / c[2]; x <= high[0] / c[2]; ++x)
                    needed.insert({z, y, x});
    }

    void include(const float* xyz)
    {
        XYZ low{}, high{};
        for (int d = 0; d < 3; ++d) {
            const float p = xyz[d];
            if (!(p >= 0 && p <= ct.meta.shape[2 - d] - 1))
                throw std::out_of_range("CT surface exceeds the native volume");
            low[d] = static_cast<int>(std::floor(p));
            high[d] = static_cast<int>(std::ceil(p));
        }
        include(low, high);
    }

    void require() const
    {
        for (const auto& [z, y, x] : needed) {
            if (!ct.array->chunk({z, y, x})) {
                checkDecode(ct, "CT");
                throw std::runtime_error("missing CT chunk in the sampled footprint");
            }
        }
        checkDecode(ct, "CT");
    }
};

std::vector<float> samplePoints(const Volume& ct, const vcr::grid::Request& request,
                                std::span<const float> points, int w, int h)
{
    Coverage coverage(ct);
    for (int i = 0; i < w * h; ++i) coverage.include(points.data() + 3 * i);
    coverage.require();
    const vcr::grid::Points grid{points.data(), nullptr, w, h};
    return checkedSamples(vcr::grid::sample(grid, request), ct, "CT", w * h, 1);
}

std::vector<float> flatten(const Volume& ct, int rows, int cols, std::span<const float> xyz,
                           const vcr::grid::Request& request)
{
    vcr::grid::SurfaceOptions linear;
    linear.interpolation = vcr::grid::Interpolation::Linear;
    const vcr::grid::Surface surface({xyz.data(), rows, cols, 3 * std::size_t(cols)}, linear);
    const int width = 2 * cols - 1, height = 2 * rows - 1;
    std::vector<float> face(width * height);
    constexpr int tile = 128;
    for (int y = 0; y < height; y += tile) {
        for (int x = 0; x < width; x += tile) {
            const int w = std::min(tile, width - x), h = std::min(tile, height - y);
            const vcr::grid::Raster raster{.5 * x, .5 * y, .5, .5, w, h};
            std::vector<float> points(3 * w * h);
            surface.resample(raster, points.data(), nullptr);
            const auto samples = samplePoints(ct, request, points, w, h);
            for (int j = 0; j < h; ++j)
                std::copy_n(samples.data() + j * w, w, face.data() + (y + j) * width + x);
        }
    }
    return face;
}

std::string contour(std::span<const float> xyz, int rows, int cols,
                    const XYZ& origin, const std::array<int, 4>& valid)
{
    std::vector<float> local(xyz.begin(), xyz.end());
    for (std::size_t k = 0; k < local.size(); k += 3) {
        local[k] -= origin[0];
        local[k + 1] -= origin[1];
    }
    const auto ids = rasterFaces(local, rows, cols, side, side, origin[2]);
    std::vector<std::uint8_t> bytes;
    auto append = [&](std::uint32_t value) {
        for (int i = 0; i < 4; ++i)
            bytes.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    };
    for (int y = valid[1]; y < valid[3]; ++y)
        for (int x = valid[0]; x < valid[2]; ++x) {
            const int p = y * side + x;
            if (ids[p]) {
                append(p);
                append(ids[p]);
            }
        }
    return base64(bytes);
}

// A curved transect samples the original guide normals, keeping the image
// fixed even when different saved surfaces are compared. A trace represents
// projected vertices. Off-ray vertices must leave a gap in that trace.
constexpr double maxSlip = .25;

nlohmann::json transect(const Volume& ct, const chart_detail::Chart& chart,
                         std::span<const GuideView> views, int index, bool row,
                         const vcr::grid::Request& request, Window window)
{
    using chart_detail::radius;
    using chart_detail::layers;
    const int width = row ? chart.cols : chart.rows;
    std::vector<float> samples(width * layers);
    std::vector<nlohmann::json> offsets(views.size(), nlohmann::json::array());
    constexpr int tile = 128;
    for (int x = 0; x < width; x += tile) {
        const int w = std::min(tile, width - x);
        std::vector<float> points(3 * w * layers);
        for (int k = 0; k < w; ++k) {
            const int v = row ? index * chart.cols + x + k : (x + k) * chart.cols + index;
            const auto* origin = chart.xyz.data() + 3 * v;
            const auto* n = chart.normals.data() + 3 * v;
            const double length = std::hypot(double(n[0]), double(n[1]), double(n[2]));
            if (!(length > 0) || !std::isfinite(length))
                throw std::invalid_argument("invalid guide normal in CT transect");
            const std::array<double, 3> unit{n[0] / length, n[1] / length, n[2] / length};
            for (int t = -radius; t <= radius; ++t) {
                auto* p = points.data() + 3 * ((t + radius) * w + k);
                for (int d = 0; d < 3; ++d)
                    p[d] = static_cast<float>(origin[d] + t * unit[d]);
            }
            for (std::size_t i = 0; i < views.size(); ++i) {
                std::array<double, 3> delta;
                double depth = 0, slip2 = 0;
                for (int d = 0; d < 3; ++d) {
                    delta[d] = double(views[i].xyz[3 * v + d]) - origin[d];
                    depth += delta[d] * unit[d];
                }
                for (int d = 0; d < 3; ++d) {
                    const double residual = delta[d] - depth * unit[d];
                    slip2 += residual * residual;
                }
                if (std::abs(depth) <= radius && slip2 <= maxSlip * maxSlip)
                    offsets[i].push_back(depth);
                else
                    offsets[i].push_back(nullptr);
            }
        }
        const auto values = samplePoints(ct, request, points, w, layers);
        for (int j = 0; j < layers; ++j)
            std::copy_n(values.data() + j * w, w, samples.data() + j * width + x);
    }
    return {{"index", index}, {"image", png(displayBytes(samples, window), width, layers)},
            {"offsets", std::move(offsets)}};
}

nlohmann::json transects(const Volume& ct, const chart_detail::Chart& chart,
                          std::span<const GuideView> views, std::span<const Knot> sites,
                          const vcr::grid::Request& request, Window window)
{
    nlohmann::json result{{"format", "vc-guide-transects-v1"}, {"radius", chart_detail::radius},
                          {"max_slip", maxSlip}};
    std::set<int> rows, cols;
    for (const auto& [r, c] : sites) {
        if (rows.insert(r).second)
            result["rows"].push_back(transect(ct, chart, views, r, true, request, window));
        if (cols.insert(c).second)
            result["cols"].push_back(transect(ct, chart, views, c, false, request, window));
    }
    return result;
}

nlohmann::json renderViews(const Volume& ct, int rows, int cols, std::span<const GuideView> views,
                           std::span<const Knot> selected, const chart_detail::Chart* chart = nullptr)
{
    checkVolume(ct, true);
    for (const auto dim : ct.meta.shape)
        if (dim < 1 || dim > (1 << 24))
            throw std::out_of_range("CT extent exceeds exact float32 voxel centers");
    auto axis = [](int n) { return n >= 81 && n <= 641 && (n - 1) % 80 == 0; };
    if (!axis(rows) || !axis(cols) || views.empty() || views.size() > 4 || selected.empty())
        throw std::invalid_argument("invalid guide patch or section count");
    std::set<std::string> names;
    for (const auto& [name, xyz] : views) {
        if (name.empty() || !names.insert(name).second || xyz.size() != 3 * std::size_t(rows) * cols)
            throw std::invalid_argument("invalid guide patch view");
        for (std::size_t i = 0; i < xyz.size(); ++i)
            if (!(xyz[i] >= 0 && xyz[i] <= ct.meta.shape[2 - i % 3] - 1))
                throw std::out_of_range("CT vertex outside the native scan");
    }

    validateGuideSites(rows, cols, selected);
    if (chart && (chart->rows != rows || chart->cols != cols ||
                  chart->xyz.size() != views.front().xyz.size() ||
                  chart->normals.size() != chart->xyz.size()))
        throw std::invalid_argument("guide transect grid does not match the saved surfaces");
    std::vector<XYZ> origins;
    XYZ shift{1 << 24, 1 << 24, 1 << 24};
    auto vertex = [&](const GuideView& view, Knot q) {
        return view.xyz.data() + 3 * (q[0] * cols + q[1]);
    };
    for (const auto& q : selected) {
        const auto* p = vertex(views.front(), q);
        XYZ origin{};
        for (int d = 0; d < 3; ++d) {
            origin[d] = static_cast<int>(std::lround(p[d])) - (d == 2 ? 0 : half);
            shift[d] = std::min({shift[d], origin[d], static_cast<int>(std::floor(p[d]))});
        }
        origins.push_back(origin);
    }

    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(ct)};
    request.reportInside = true;
    std::vector<std::vector<float>> faces;
    for (const auto& view : views) faces.push_back(flatten(ct, rows, cols, view.xyz, request));
    Window window;
    if (ct.meta.type.itemsize == 2) {
        // Every image in the packet shares a single contrast transform.
        std::vector<float> joined;
        joined.reserve(faces.size() * faces.front().size());
        for (const auto& face : faces) joined.insert(joined.end(), face.begin(), face.end());
        const auto [low, high] = std::minmax_element(joined.begin(), joined.end());
        if (*high - *low >= 1.f / sampleRange(ct)) window = ctWindow(joined);
    }
    const double scale = sampleRange(ct);
    nlohmann::json result = {{"format", "wide-ct-v1"}, {"id", "Guide patch"}, {"synthetic", false},
        {"shape", {rows, cols}}, {"center", 0}, {"window", {scale * window.lo, scale * window.hi}}};
    for (std::size_t i = 0; i < views.size(); ++i) {
        result["methods"].push_back({{"name", views[i].name},
            {"face", png(displayBytes(faces[i], window), 2 * cols - 1, 2 * rows - 1)}});
    }

    if (chart)
        result["transects"] = transects(ct, *chart, views, selected, request, window);
    request.order = 0;
    for (std::size_t i = 0; i < origins.size(); ++i) {
        const auto [x, y, z] = origins[i];
        const int x0 = std::max(x, 0), y0 = std::max(y, 0);
        const int x1 = std::min(x + side, int(ct.meta.shape[2]));
        const int y1 = std::min(y + side, int(ct.meta.shape[1]));
        const int w = x1 - x0, h = y1 - y0;
        Coverage coverage(ct);
        coverage.include({x0, y0, z}, {x1 - 1, y1 - 1, z});
        coverage.require();
        const vcr::grid::Plane plane{{float(x0), float(y0), float(z)},
            {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, w, h};
        const auto samples = checkedSamples(vcr::grid::sample(plane, request), ct, "CT", w * h, 1);
        const auto gray = displayBytes(samples, window);
        const std::array<int, 4> valid{x0 - x, y0 - y, x1 - x, y1 - y};
        std::vector<std::uint8_t> padded(side * side);
        for (int j = 0; j < h; ++j)
            std::copy_n(gray.data() + j * w, w, padded.data() + (valid[1] + j) * side + valid[0]);

        const auto q = selected[i];
        nlohmann::json site = {{"row", q[0]}, {"col", q[1]}, {"valid", valid},
            {"x", x - shift[0]}, {"y", y - shift[1]}, {"z", z - shift[2]},
            {"xy", png(padded, side, side)}};
        for (const auto& view : views) {
            const auto* p = vertex(view, q);
            site["xyz"].push_back({double(p[0]) - shift[0], double(p[1]) - shift[1],
                                    double(p[2]) - shift[2]});
            site["contours"].push_back(contour(view.xyz, rows, cols, origins[i], valid));
        }
        result["sections"].push_back(std::move(site));
    }
    return result;
}

} // namespace

nlohmann::json renderGuidePatch(const Volume& ct, int rows, int cols, std::span<const float> xyz,
                                std::span<const Knot> selected)
{
    const std::array views{GuideView{"Global", xyz}};
    return renderViews(ct, rows, cols, views, selected);
}

void validateGuideSites(int rows, int cols, std::span<const Knot> sites)
{
    if (sites.size() > 12)
        throw std::invalid_argument("specify at most twelve guide patch sections");
    std::set<Knot> seen;
    for (const auto& q : sites)
        if (q[0] <= 0 || q[1] <= 0 || q[0] >= rows - 1 || q[1] >= cols - 1 ||
            !seen.insert(q).second)
            throw std::invalid_argument("sections require distinct interior vertices");
}

nlohmann::json reviewSelectedGuidePatch(const Volume& ct, int rows, int cols,
                                          std::span<const GuideView> views,
                                          std::span<const Knot> selected,
                                          const chart_detail::Chart* chart)
{
    auto packet = renderViews(ct, rows, cols, views, selected, chart);
    for (auto& site : packet["sections"]) site["label"] = "Selected";
    return packet;
}

nlohmann::json reviewGuidePatch(const Volume& ct, int rows, int cols, std::span<const GuideView> views,
                                std::span<const Knot> selected, std::span<const float> offsets,
                                const Knot& weak, int disagreement)
{
    if (!selected.empty()) return reviewSelectedGuidePatch(ct, rows, cols, views, selected);
    if (rows < 3 || cols < 3 || rows > 641 || cols > 641 ||
        offsets.size() != std::size_t(rows) * cols)
        throw std::invalid_argument("invalid guide patch offsets");

    std::vector<Knot> sites;
    std::vector<std::string> labels;
    auto add = [&](Knot q, const char* label) {
        const auto it = std::find(sites.begin(), sites.end(), q);
        if (it == sites.end()) {
            sites.push_back(q);
            labels.emplace_back(label);
        } else {
            labels[it - sites.begin()] += std::string(" / ") + label;
        }
    };
    add({rows / 2, cols / 2}, "Center");
    add(weak, "Weak M7 support");
    add({rows / 4, cols / 4}, "Upper left");
    add({rows / 4, 3 * cols / 4}, "Upper right");
    add({3 * rows / 4, cols / 4}, "Lower left");
    add({3 * rows / 4, 3 * cols / 4}, "Lower right");
    // Reserve room for two further checks. These are inspection landmarks,
    // never classifications of which winding is correct.
    float excursion = 0, steepness = 0;
    Knot far{}, steep{};
    for (int r = 1; r + 1 < rows; ++r) {
        for (int c = 1; c + 1 < cols; ++c) {
            const int i = r * cols + c;
            const float size = std::abs(offsets[i]);
            if (size > excursion) {
                excursion = size;
                far = {r, c};
            }
            for (int j : {i - 1, i + 1, i - cols, i + cols}) {
                const float jump = std::abs(offsets[j] - offsets[i]);
                if (jump > steepness) {
                    steepness = jump;
                    steep = {r, c};
                }
            }
        }
    }
    if (excursion > 0) add(far, "Largest interior offset");
    if (steepness > 0) add(steep, "Largest step at an interior vertex");
    // Disagreement may occur at an edge. Show its nearest interior knot so
    // both contours have a common physical slice close to the discrepancy.
    if (disagreement >= rows * cols || disagreement < -1)
        throw std::invalid_argument("invalid comparison landmark");
    if (disagreement >= 0)
        add({std::clamp(disagreement / cols, 1, rows - 2),
             std::clamp(disagreement % cols, 1, cols - 2)}, "Near peak disagreement");
    auto packet = renderViews(ct, rows, cols, views, sites);
    for (std::size_t i = 0; i < labels.size(); ++i)
        packet["sections"][i]["label"] = labels[i];
    return packet;
}

} // namespace vc::snap::section
