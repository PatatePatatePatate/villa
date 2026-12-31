#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace wide_test {
inline double depth(int r, int c)
{
    return 7 * std::sin(std::numbers::pi * r / 80) + 4 * std::sin(std::numbers::pi * c / 80);
}

// A weak band across the first strip boundary in a 161 x 241 chart.
// The competing sheet lies twelve voxels along the chart normal.
inline std::vector<float> layers(int rows, int cols)
{
    std::vector<float> scores(rows * cols * 89);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double z = depth(r, c);
            const double strength = 1 - .84 * std::exp(-.005 * ((r-49)*(r-49) + (c-123)*(c-123)));
            for (int d = 0; d < 89; ++d) {
                const double t = d - 44 - z;
                const double value = strength * std::exp(-.13*t*t) + .47 * std::exp(-.16*(t-12)*(t-12));
                scores[(r*cols+c)*89+d] = static_cast<float>(std::min(value, 1.));
            }
        }
    }
    return scores;
}
} // namespace wide_test
