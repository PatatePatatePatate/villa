#pragma once

#include <vc_reader/sampling.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace vc::snap::section {

// Ordered triangle IDs for either section viewer. Native DDA uses uint16,
// with zero for background. Later batches overwrite only their covered pixels.
inline std::vector<std::uint32_t> rasterFaces(std::span<const float> xyz, int rows, int cols,
    int width, int height, int z)
{
    if (rows < 2 || cols < 2 || rows > 641 || cols > 641 ||
        xyz.size() != 3 * std::size_t(rows) * cols || width <= 0 || height <= 0)
        throw std::invalid_argument("invalid CT contour dimensions");
    const int count = 2 * (rows - 1) * (cols - 1);
    const int batch = std::min<int>(count, std::numeric_limits<std::uint16_t>::max());
    std::vector<std::uint16_t> labels(batch);
    std::iota(labels.begin(), labels.end(), 1);
    std::vector<std::int32_t> indices(3 * batch);
    std::vector<std::uint32_t> screen(std::size_t(width) * height);
    std::vector<std::uint16_t> local(screen.size());

    for (int first = 0; first < count; first += batch) {
        const int n = std::min(batch, count - first);
        for (int i = 0; i < n; ++i) {
            const int face = first + i, cell = face / 2;
            const int a = (cell / (cols - 1)) * cols + cell % (cols - 1);
            const int b = a + cols + 1;
            const auto tri = face % 2 ? std::array{a, b, a + cols} : std::array{a, a + 1, b};
            std::copy(tri.begin(), tri.end(), indices.begin() + 3 * i);
        }
        const vcr::geometry::MeshSlice mesh{xyz.data(), indices.data(), labels.data(),
                                             xyz.size() / 3, std::size_t(n)};
        vcr::geometry::raster_slice(-1, mesh, z, {width, height, local.data()});
        for (std::size_t i = 0; i < screen.size(); ++i)
            if (local[i]) screen[i] = first + local[i];
    }
    return screen;
}

} // namespace vc::snap::section
