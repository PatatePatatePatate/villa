#pragma once

#include <cstdint>
#include <vector>

namespace vc::snap {

struct SurfacePinUpdate {
    int solves;              // Includes the full solve if a crop could not be certified.
    int lastArea;            // Pixels in the last solve, including masked pixels.
    int changed;             // Valid vertices whose label changed.
    bool usedFullGrid;
};

// Add one guide at a time to an immutable four-neighbor grid. The constructor
// runs a full, untiled solve. Every update gives the same least integer optimum
// as another full solve with all accumulated pins. The session owns its inputs.
// Rebuild it if costs, constraints, sampling or the scaffold change.
class SurfaceGridSession {
public:
    // Row-major unary costs, with layers contiguous at each vertex. A nonzero
    // mask entry marks a valid vertex. Initial pins are -1 (free) or a zero-based
    // layer index. Invalid vertices require -1. Empty means all free. Uses
    // the same 1e-4 quantization as solveOptimalSurfaceGrid, with no splits
    // between adjacent valid columns.
    SurfaceGridSession(int height, int width, int layers,
                       std::vector<float> unaryCosts, std::vector<std::uint8_t> validMask,
                       std::vector<std::int32_t> pins = {}, int maxStep = 1,
                       float smoothWeight = 0.08f);

    SurfaceGridSession(const SurfaceGridSession&) = default;
    SurfaceGridSession(SurfaceGridSession&&) noexcept = default;
    SurfaceGridSession& operator=(SurfaceGridSession&&) noexcept = default;
    SurfaceGridSession& operator=(const SurfaceGridSession& other)
    {
        if (this != &other) *this = SurfaceGridSession(other);
        return *this;
    }

    // Refuses invalid, duplicate or infeasible pins without changing the state.
    // The crop starts at the given radius and doubles on each inconclusive
    // attempt. Zero attempts selects a full solve. A guide that matches the
    // current solution is recorded without running either solver.
    SurfacePinUpdate addPin(int row, int column, int layer,
                            int initialRadius = 24, int maxAttempts = 3);

    // Row-major labels, -1 for invalid vertices. An update may replace storage.
    [[nodiscard]] const std::vector<std::int32_t>& labels() const & { return labels_; }
    [[nodiscard]] const std::vector<std::int32_t>& pins() const & { return pins_; }
    const std::vector<std::int32_t>& labels() const && = delete;
    const std::vector<std::int32_t>& pins() const && = delete;

private:
    [[nodiscard]] std::vector<std::int32_t> solve(int height, int width, const float* costs,
                                             const std::uint8_t* valid, const std::int32_t* pins) const;

    int height_;
    int width_;
    int layers_;
    int step_;
    float smooth_;
    std::vector<float> costs_;
    std::vector<std::uint8_t> mask_;
    std::vector<std::int32_t> pins_;
    std::vector<std::int32_t> labels_;
};

} // namespace vc::snap
