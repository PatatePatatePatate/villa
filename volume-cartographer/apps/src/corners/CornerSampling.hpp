#pragma once

#include <vc_reader/array.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/zarr.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::snap::section {

// Native, inclusive XYZ centers covering the entire normal search.
struct Box {
    std::array<std::int64_t, 3> first{}, last{};
};

struct Window {
    float lo = 0.f, hi = 1.f;
};

inline void checkVolume(const vcr::zarr::OpenedArray& volume, bool ct)
{
    if (!volume.array || volume.meta.shape.size() != 3 || volume.meta.type.kind != 'u' ||
        (volume.meta.type.itemsize != 1 && (!ct || volume.meta.type.itemsize != 2)) ||
        volume.placement.scale != std::array<double, 3>{1, 1, 1} ||
        volume.placement.offset != std::array<double, 3>{0, 0, 0}) {
        throw std::invalid_argument(ct ? "expected uint8 or uint16 ZYX CT registered at level zero"
                                       : "expected uint8 ZYX M7 registered at level zero");
    }
    const auto& spec = volume.array->spec();
    if (volume.meta.chunks.size() != 3 || volume.meta.chunks != spec.chunks || volume.meta.shape != spec.shape ||
        spec.itemsize != volume.meta.type.itemsize ||
        std::any_of(spec.chunks.begin(), spec.chunks.end(), [](auto c) { return c <= 0; }))
        throw std::invalid_argument("sample grid does not match the stored array");
}

// The standard fit and a replay for local corrections must enforce the
// same dtype, level and registration checks before sampling any profiles.
inline void checkInputs(const vcr::zarr::OpenedArray& m7, const vcr::zarr::OpenedArray* ct,
                        bool distinct)
{
    checkVolume(m7, false);
    if (!ct) return;
    checkVolume(*ct, true);
    if (ct->meta.shape != m7.meta.shape)
        throw std::invalid_argument("CT and M7 level-zero shapes must match");
    if (distinct && (ct == &m7 || (!m7.location.empty() && ct->location == m7.location)))
        throw std::invalid_argument("CT must be distinct from M7");
}

inline float sampleRange(const vcr::zarr::OpenedArray& volume)
{
    return volume.meta.type.itemsize == 1 ? 255.f : 65535.f;
}

inline void checkDecode(const vcr::zarr::OpenedArray& volume, const char* channel)
{
    // The reader can substitute fill for a damaged chunk. That is never
    // intentional sparsity, even when the caller allows absent chunks.
    if (volume.array->stats().corrupt.load())
        throw std::runtime_error(std::string("damaged ") + channel + " chunk: " + volume.array->last_corrupt_chunk());
}

// Convert vc_reader layer-major values to a vertex-major, normalized stack.
// The raw XY and flattened CT planes are the one-layer case.
inline std::vector<float> checkedSamples(const vcr::grid::Result& result,
    const vcr::zarr::OpenedArray& volume, const char* channel, int count, int layers)
{
    checkDecode(volume, channel);
    if (result.inside.size() != std::size_t(count) ||
        std::find(result.inside.begin(), result.inside.end(), 0) != result.inside.end()) {
        throw std::out_of_range("missing or out-of-volume sample");
    }
    const float fullScale = sampleRange(volume);
    std::vector<float> stack(count * layers);
    // At saturation the float trilinear sum can exceed the type limit by a few
    // ulps. Only trim numerical noise, keeping non-finite samples invalid.
    if (result.values.size() != stack.size())
        throw std::runtime_error("incomplete sample stack");
    for (int k = 0; k < layers; ++k) {
        for (int i = 0; i < count; ++i) {
            const float s = result.values[k * count + i] / fullScale;
            if (!(s >= -1e-6f && s <= 1.0f + 1e-6f))
                throw std::runtime_error("interpolation outside the unsigned sample range");
            stack[i * layers + k] = std::clamp(s, 0.0f, 1.0f);
        }
    }
    return stack;
}

// Reuse the normal profile window across all sections and both estimates.
inline Window ctWindow(const std::vector<float>& input)
{
    float lo, hi;
    auto sorted = input;
    const auto tail = sorted.size() / 200;
    std::nth_element(sorted.begin(), sorted.begin() + tail, sorted.end());
    lo = sorted[tail];
    std::nth_element(sorted.begin(), sorted.end() - tail - 1, sorted.end());
    hi = sorted[sorted.size() - tail - 1];
    // A constant volume can still acquire a few ulps of interpolation
    // noise. Never stretch this into a high-contrast false structure.
    constexpr float minSpan = 8 * std::numeric_limits<float>::epsilon();
    if (hi - lo <= minSpan) {
        const auto extrema = std::minmax_element(input.begin(), input.end());
        lo = *extrema.first;
        hi = *extrema.second;
    }
    if (hi - lo <= minSpan) throw std::invalid_argument("no contrast in the CT search volume");
    return {lo, hi};
}

inline std::vector<std::uint8_t> displayBytes(const std::vector<float>& input, Window window = {})
{
    const auto [lo, hi] = window;
    std::vector<std::uint8_t> output(input.size());
    std::transform(input.begin(), input.end(), output.begin(), [lo, hi](float x) {
        return static_cast<std::uint8_t>(std::lround(255 * std::clamp((x - lo) / (hi - lo), 0.f, 1.f)));
    });
    return output;
}

} // namespace vc::snap::section
