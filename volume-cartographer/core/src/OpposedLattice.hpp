#pragma once

#include <vc_reader/native/sheet_normal/normal.hpp>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <limits>
#include <memory>

namespace vcr::sheet_normal::opposed {

static_assert(sites == 33 && count == 33 * 33 * 33 && width == 109);
constexpr int middle = count / 2;

struct Scratch {
    // The nth_element buffer of CpuWorkspace is permuted, so it cannot be reused.
    float divisor[count];
    double kernel[middle + 1];
};

inline double gaussian(int i, const double* normal) {
    // Match contribution() at the lattice point, including operand types.
    constexpr float center[3] = {48.f, 48.f, 48.f};
    double x = 3 * (i % sites) - center[0], y = 3 * ((i / sites) % sites) - center[1],
           z = 3 * (i / (sites * sites)) - center[2];
    double exponent = (x*x + y*y + z*z) / 576.;
    const double along = x * normal[0] + y * normal[1] + z * normal[2];
    exponent += along * along * (1. / 16. - 1. / 576.);
    return exp(-.5 * exponent);
}

inline void add(const float* g, int i, double weight, double* sums) {
    const double gx = g[i], gy = g[count + i], gz = g[2 * count + i];
    sums[0] += weight * gx * gx;
    sums[1] += weight * gx * gy;
    sums[2] += weight * gx * gz;
    sums[3] += weight * gy * gy;
    sums[4] += weight * gy * gz;
    sums[5] += weight * gz * gz;
    sums[6] += weight;
}

inline void divisors(const float* g, float floor, float* dst) {
    for (int i = 0; i < count; ++i) {
        const float mag = magnitude(g[i], g[count + i], g[2 * count + i]);
        dst[i] = mag > floor ? mag : floor;
    }
}

inline void refine(const float* g, const double* normal, Scratch& tmp, double* sums) {
    // The Gaussian alone is even under i -> count-1-i. Each site's own divisor
    // and tensor contribution stay at their original position in the reduction.
    for (int i = 0; i <= middle; ++i)
        tmp.kernel[i] = gaussian(i, normal);
    for (int i = 0; i < count; ++i) {
        const double w = tmp.kernel[std::min(i, count - 1 - i)];
        add(g, i, w / tmp.divisor[i], sums);
    }
}

inline bool supported(const CpuPatch& patch, const float* center) {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || FLT_EVAL_METHOD != 0
    (void)patch;
    (void)center;
    return false;
#else
    return std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559 &&
           center[3] && center[0] == 48.f && center[1] == 48.f && center[2] == 48.f &&
           patch.floor > 0.f && std::isfinite(patch.floor) && std::fegetround() == FE_TONEAREST;
#endif
}

// CPU-only entry point for a noncontinuous field query on a prepared uint8 patch.
inline void evaluate(const CpuPatch& patch, const float* center, float* output) {
    if (!supported(patch, center)) {
        patch.evaluate(center, output);
        return;
    }
    std::fill_n(output, 4, 0.f);
    const float* g = patch.gradients.get();
    double normal[3]{}, gap = 0, coarse[7]{};
    const double* weights = lattice_weights();
    for (int i = 0; i < count; ++i) add(g, i, weights[i], coarse);
    if (!principal(coarse, normal, gap)) return;
    thread_local const auto tmp = std::make_unique_for_overwrite<Scratch>();
    g += 3 * count;
    divisors(g, patch.floor, tmp->divisor);
    for (int pass = 1; pass < 4; ++pass) {
        double sums[7]{};
        refine(g, normal, *tmp, sums);
        if (!principal(sums, normal, gap)) return;
    }
    for (int j = 0; j < 3; ++j) output[j] = float(normal[j]);
    output[3] = float(gap);
}

} // namespace vcr::sheet_normal::opposed
