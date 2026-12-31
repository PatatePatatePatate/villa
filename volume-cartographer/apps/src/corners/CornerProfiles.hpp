#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace vc::snap::profile_detail {

constexpr int kRadius = 44;
constexpr int kDepth = 2 * kRadius + 1;

template<class T>
T square(T x) { return x * x; }

// Profiles are contiguous rows, each with kDepth entries. Each separable
// pass rounds back to input precision. Profiles replicate their endpoints,
// while depth fields and edge weights reflect around the half-sample.
template<class T>
void blurAxis(const cv::Mat_<T>& src, cv::Mat_<T>& dst, int length, int stride,
              double sigma, bool reflect = false)
{
    const int radius = static_cast<int>(4 * sigma + 0.5);
    std::vector<double> kernel(radius + 1);
    double norm = 0;
    for (int d = 0; d <= radius; ++d) {
        kernel[d] = std::exp(-0.5 * square(d / sigma));
        norm += (d == 0 ? 1 : 2) * kernel[d];
    }
    for (auto& v : kernel) v /= norm;

    dst.create(src.size());
    const T* in = src[0];
    T* out = dst[0];
    // Extend the endpoints once per line, then process contiguous lanes
    // of the same kernel tap without changing the order of summation.
    std::vector<double> padded(length + 2 * radius), sum(length);
    double* line = padded.data() + radius;
    for (int base = 0; base < src.rows * src.cols; base += length * stride) {
        for (int lane = 0; lane < stride; ++lane) {
            for (int i = 0; i < length; ++i)
                line[i] = in[base + lane + i * stride];
            if (reflect) {
                for (int d = 0; d < radius; ++d) {
                    line[-d-1] = line[cv::borderInterpolate(-d-1, length, cv::BORDER_REFLECT)];
                    line[length+d] = line[cv::borderInterpolate(length+d, length, cv::BORDER_REFLECT)];
                }
            } else {
                std::fill_n(line - radius, radius, line[0]);
                std::fill_n(line + length, radius, line[length - 1]);
            }
            for (int i = 0; i < length; ++i)
                sum[i] = kernel[0] * line[i];
            for (int d = 1; d <= radius; ++d)
                for (int i = 0; i < length; ++i)
                    sum[i] += kernel[d] * (line[i - d] + line[i + d]);
            for (int i = 0; i < length; ++i)
                out[base + lane + i * stride] = static_cast<T>(sum[i]);
        }
    }
}

inline cv::Mat1f smooth(const cv::Mat1f& src, int rows, int cols, double lateral, double depth)
{
    cv::Mat1f a, b;
    blurAxis(src, a, rows, cols * kDepth, lateral);
    blurAxis(a, b, cols, kDepth, lateral);
    if (depth == 0) return b;
    blurAxis(b, a, kDepth, 1, depth);
    return a;
}

inline void validateProfiles(std::span<const float> profiles, bool allowConstant = false)
{
    if (profiles.empty() || std::any_of(profiles.begin(), profiles.end(), [](float v) { return !(v >= 0 && v <= 1); }))
        throw std::invalid_argument("Expected finite prediction scores in [0,1]");
    if (allowConstant) return;
    const auto [low, high] = std::minmax_element(profiles.begin(), profiles.end());
    if (*low == *high)
        throw std::invalid_argument("Constant prediction field");
}

constexpr bool wideAxis(int n) { return n >= 81 && n <= 641 && (n - 1) % 80 == 0; }

inline void validateWideProfiles(int rows, int cols, std::span<const float> profiles, bool allowConstant = false)
{
    if (!wideAxis(rows) || !wideAxis(cols) || profiles.size() != std::size_t(rows * cols * kDepth))
        throw std::invalid_argument("Expected 81..641 samples per axis in steps of 80, with 89 depths");
    validateProfiles(profiles, allowConstant);
}

} // namespace vc::snap::profile_detail
