#pragma once

#include "vc/core/util/SurfaceGridSession.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace vc::snap
{

struct SurfacePinPreview {
    std::vector<std::int32_t> labels;
    SurfacePinUpdate report;
};

// Fixed, four-neighbor integer surface with editable extra guides.
// The initial pins, sampling, grid and costs never change. The constructor
// runs a full compact cut. The cache keeps signed boundary information,
// not the full residual graph. No UI or external data source is required.
class SurfaceGuideCache
{
public:
    // Row-major arrays, layers contiguous at a site. Every valid sample
    // must quantize within [-1,000,000, 1,000,000] in units of 1e-4.
    // 1..128 layers, max 60M samples, smoothness in [0,6.5535].
    // Initial pins are -1 (free) or zero-based labels, never on a hole.
    // An empty pin vector means all free. A nonzero mask is valid.
    // Block side is 1..4096. At most 80M directed seam-layer entries.
    SurfaceGuideCache(
        int height,
        int width,
        int layers,
        std::vector<float> unaryCosts,
        std::vector<std::uint8_t> validMask,
        std::vector<std::int32_t> pins = {},
        int maxStep = 1,
        float smoothWeight = 0.08f,
        int blockSide = 16);
    ~SurfaceGuideCache();
    SurfaceGuideCache(SurfaceGuideCache&&) noexcept;
    SurfaceGuideCache& operator=(SurfaceGuideCache&&) noexcept;
    SurfaceGuideCache(const SurfaceGuideCache&) = delete;
    SurfaceGuideCache& operator=(const SurfaceGuideCache&) = delete;

    // Solve one independent alternative from the original pin set.
    // Ignores all user edits. Leaves the current solution untouched.
    [[nodiscard]] SurfacePinPreview previewFromBase(int row, int column, int label) const;

    // Replace a rectangle of unary costs in an independent preview.
    // Zero-based top left. Row-major, layers contiguous, same quantization
    // and limits as the constructor. All supplied entries are validated.
    // The mask, smoothness and original pins are fixed. Extra pins do not
    // participate. Neither the current edits nor the base costs change.
    [[nodiscard]] SurfacePinPreview previewCostsFromBase(
        int row, int column, int rows, int columns, const std::vector<float>& replacement) const;

    // Modify the current pin set. Existing extra pins may be replaced
    // or erased. Invalid or infeasible requests leave the state intact.
    SurfacePinUpdate setPin(int row, int column, int label);
    SurfacePinUpdate erasePin(int row, int column);
    void reset();

    // Invalid pixels have label -1. The labels view changes on each edit.
    [[nodiscard]] const std::vector<std::int32_t>& labels() const&;
    const std::vector<std::int32_t>& labels() const&& = delete;
    [[nodiscard]] const std::vector<std::int32_t>& baseLabels() const&;
    const std::vector<std::int32_t>& baseLabels() const&& = delete;
    // Return the active guide value, or -1 for no guide.
    [[nodiscard]] int pin(int row, int column) const;

    // Retained payload excluding the owned input costs, temporary memory
    // and allocator overhead. Includes original and current labels and pins.
    [[nodiscard]] std::size_t cacheBytes() const;
    // Storage reserved by the owned cost vector, including spare capacity.
    [[nodiscard]] std::size_t costBytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    [[nodiscard]] const Impl& checked() const;
    [[nodiscard]] int index(int row, int column) const;
    SurfacePinUpdate apply(int row, int column, int label);
};

}  // namespace vc::snap
