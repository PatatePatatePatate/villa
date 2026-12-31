#include "CornerSections.hpp"

#include <vc_reader/sampling.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vc::snap::section {
namespace {

// ASCII hex encodes the exact displayed bytes in JSON without an image decoder,
// gamma conversion or a platform-dependent color profile.
std::string pixels(const vcr::grid::Result& result, int count,
                   const vcr::zarr::OpenedArray& ct, Window window)
{
    const auto gray = displayBytes(checkedSamples(result, ct, "CT", count, 1), window);
    constexpr char digits[] = "0123456789abcdef";
    std::string hex(gray.size() * 2, '0');
    for (std::size_t i = 0; i < gray.size(); ++i) {
        hex[2 * i] = digits[gray[i] >> 4];
        hex[2 * i + 1] = digits[gray[i] & 15];
    }
    return hex;
}

// The packet exposes local geometry only. Keep the unquantized positions for
// all vc_reader operations. The 1/32-voxel coordinates are for navigation.
struct Fit {
    std::vector<float> xyz;
    std::vector<std::uint16_t> cursor;

    Fit(const std::vector<float>& source, const Box& box)
        : xyz(source.size()), cursor(source.size())
    {
        for (std::size_t i = 0; i < source.size(); ++i) {
            const int d = i % 3;
            const double x = double(source[i]) - box.first[d];
            if (!(0 <= x && x <= box.last[d] - box.first[d]))
                throw std::out_of_range("CT section vertex outside the search box");
            xyz[i] = static_cast<float>(x);
            cursor[i] = static_cast<std::uint16_t>(std::lround(32 * x));
        }
    }
};

// One-based row-major face IDs. Zero is background. The largest chart
// (181 x 181) has 64,800 faces, within the reader's uint16 label range.
struct Faces {
    std::vector<std::int32_t> indices;
    std::vector<std::uint16_t> labels;

    Faces(int rows, int cols) : labels(2 * (rows - 1) * (cols - 1))
    {
        std::iota(labels.begin(), labels.end(), std::uint16_t{1});
        indices.reserve(3 * labels.size());
        for (int r = 0; r + 1 < rows; ++r)
            for (int c = 0; c + 1 < cols; ++c) {
                const int a = r * cols + c;
                indices.insert(indices.end(), {a, a + 1, a + cols + 1, a, a + cols + 1, a + cols});
            }
    }

    std::vector<int> contour(const Fit& fit, int width, int height, int z,
                             std::size_t& remaining) const
    {
        const vcr::geometry::MeshSlice mesh{fit.xyz.data(), indices.data(), labels.data(),
                                             fit.xyz.size() / 3, labels.size()};
        std::vector<std::uint16_t> raster(width * height);
        vcr::geometry::raster_slice(-1, mesh, z, {width, height, raster.data()});
        std::vector<int> sparse;
        for (int i = 0; i < width * height; ++i) {
            if (!raster[i]) continue;
            if (!remaining) throw std::runtime_error("too many CT contour pixels for local review");
            --remaining;
            sparse.push_back(i);
            sparse.push_back(raster[i]);
        }
        return sparse;
    }
};

std::set<int> planes(const std::vector<Fit>& fits, const Selection& view, int depth)
{
    // Reserve one XY plane per landmark in each fit before adding context.
    // Two fits times (5 corrections + center + weak + peak) need at most 16.
    std::set<int> z;
    const int center = (view.rows / 2) * view.cols + view.cols / 2;
    const int weak = view.weak[0] * view.cols + view.weak[1];
    const int peak = fits.size() > 1 ? view.peak : weak;
    std::vector<int> context;
    float lo = static_cast<float>(depth), hi = 0;
    for (std::size_t i = 0; i < fits.size(); ++i) {
        const auto& xyz = fits[i].xyz;
        for (int knot : {center, weak, peak}) {
            const int middle = static_cast<int>(std::lround(xyz[3 * knot + 2]));
            z.insert(middle);
            if (i == 0) {
                if (middle > 0) context.push_back(middle - 1);
                if (middle + 1 < depth) context.push_back(middle + 1);
            }
        }
        for (int knot : view.edits) z.insert(static_cast<int>(std::lround(xyz[3 * knot + 2])));
        for (std::size_t p = 2; p < xyz.size(); p += 3) {
            lo = std::min(lo, xyz[p]);
            hi = std::max(hi, xyz[p]);
        }
    }
    for (double t : {.25, .5, .75})
        context.push_back(static_cast<int>(std::lround(std::lerp(double(lo), double(hi), t))));
    for (int plane : context) {
        if (z.size() == 16) break;
        z.insert(plane);
    }
    return z;
}

} // namespace

nlohmann::json render(const vcr::zarr::OpenedArray& ct, const Box& box, Window window,
    const Selection& view, const std::vector<float>& primary, const std::vector<float>& alternative)
{
    std::array<int, 3> shape{};
    for (int i = 0; i < 3; ++i) {
        // Plane origins are float32 and must denote exact integer voxel centers.
        const auto dimension = box.last[i] - box.first[i] + 1;
        if (box.first[i] < 0 || box.last[i] >= (1 << 24) || dimension < 1 || dimension > 1152)
            throw std::out_of_range("CT section box exceeds the local review limits");
        shape[i] = static_cast<int>(dimension);
    }
    const auto [width, height, depth] = shape;
    const int rows = view.rows, cols = view.cols;
    if (rows < 21 || cols < 21 || rows > 181 || cols > 181 ||
        primary.size() != 3 * std::size_t(rows) * cols ||
        (!alternative.empty() && (alternative.size() != primary.size() || view.peak < 0 ||
                                  view.peak >= rows * cols)) ||
        view.weak[0] < 0 || view.weak[0] >= rows || view.weak[1] < 0 || view.weak[1] >= cols)
        throw std::invalid_argument("invalid CT section geometry or landmark");
    const double scale = sampleRange(ct);
    nlohmann::json packet = {
        {"format", "vc-ct-sections-v1"}, {"rows", rows}, {"cols", cols},
        {"width", width}, {"height", height}, {"depth", depth},
        {"weak_support_cell", view.weak}, {"window", {scale * window.lo, scale * window.hi}}};

    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(ct)};
    request.reportInside = true;
    vcr::grid::SurfaceOptions linear;
    linear.interpolation = vcr::grid::Interpolation::Linear;
    const vcr::grid::Raster raster{0, 0, .5, .5, 2 * cols - 1, 2 * rows - 1};
    std::vector<Fit> fits;
    auto add = [&](const std::vector<float>& source, const char* method) {
        auto& fit = fits.emplace_back(source, box);
        const vcr::grid::Surface surface({source.data(), rows, cols, 3 * std::size_t(cols)}, linear);
        const auto samples = vcr::grid::sample(surface, raster, request);
        packet["fits"].push_back({{"method", method}, {"xyz32", fit.cursor},
            {"gray8", pixels(samples, raster.width * raster.height, ct, window)}});
    };
    const bool edited = !view.edits.empty();
    if (view.assisted && !edited)
        throw std::invalid_argument("assisted comparison requires at least one observation");
    if (edited) {
        if (alternative.empty() || view.pathFirst || rows != 81 || cols != 81 || view.edits.size() > 5)
            throw std::invalid_argument("edited CT sections require the original 81 x 81 phase fit");
        for (int i : view.edits) {
            if (i < 0 || i >= rows * cols) throw std::invalid_argument("invalid correction index");
            packet["edit_cells"].push_back({i / cols, i % cols});
        }
    }
    const char* editMethod = view.assisted ? "assisted" : "fixed";
    add(primary, edited ? editMethod : (view.pathFirst ? "path" : "phase"));
    if (!alternative.empty()) add(alternative, edited || view.pathFirst ? "phase" : "path");

    const Faces faces(rows, cols);
    std::size_t remaining = 800000; // Bound JSON expansion even for coplanar faces.
    request.order = 0;
    for (int z : planes(fits, view, depth)) {
        const vcr::grid::Plane plane{
            {float(box.first[0]), float(box.first[1]), float(box.first[2] + z)},
            {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, width, height};
        nlohmann::json slice = {{"z", z},
            {"gray8", pixels(vcr::grid::sample(plane, request), width * height, ct, window)}};
        for (const auto& fit : fits)
            slice["contours"].push_back(faces.contour(fit, width, height, z, remaining));
        packet["slices"].push_back(std::move(slice));
    }
    return packet;
}

} // namespace vc::snap::section
