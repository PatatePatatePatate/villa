#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace vc::snap {

struct CornerReview {
    double priority;
    double gap;
    double rms;
    std::array<int, 2> weakCell;
};

inline bool validReviewSize(int rows, int cols)
{
    if (rows < 21 || cols < 21) return false;
    if (rows <= 181 && cols <= 181) return true;
    return rows <= 641 && cols <= 641 && (rows - 1) % 80 == 0 && (cols - 1) % 80 == 0;
}

// Pick a low-support neighborhood away from the boundary. Keep the original
// seven positions per axis for small charts. On wider grids visit every
// eighth vertex, including interior seams. Ties prefer the center, then
// row-major order.
inline std::array<int, 2> weakCornerCell(int rows, int cols, std::span<const double> support)
{
    if (!validReviewSize(rows, cols) || support.size() != std::size_t(rows) * cols)
        throw std::invalid_argument("invalid corner support dimensions");
    const bool wide = rows > 181 || cols > 181;
    const auto position = [wide](int length, int i) {
        if (wide) return i * 8;
        if (i == 5) return length / 2;
        const int n = (length - 1) * i, q = n / 10;
        return q + (n % 10 > 5 || (n % 10 == 5 && q % 2));
    };
    double best = std::numeric_limits<double>::infinity();
    int bestDistance = std::numeric_limits<int>::max();
    std::array<int, 2> cell{};
    const int lastRow = wide ? (rows - 1) / 8 - 2 : 8;
    const int lastCol = wide ? (cols - 1) / 8 - 2 : 8;
    for (int i = 2; i <= lastRow; ++i) {
        const int r = position(rows, i);
        const int r0 = std::max(r - 5, 0), r1 = std::min(r + 6, rows);
        for (int j = 2; j <= lastCol; ++j) {
            const int c = position(cols, j);
            const int c0 = std::max(c - 5, 0), c1 = std::min(c + 6, cols);
            double sum = 0;
            for (int y = r0; y < r1; ++y)
                for (int x = c0; x < c1; ++x) sum += support[y * cols + x];
            const double level = sum / ((r1 - r0) * (c1 - c0));
            const int dr = r - rows / 2, dc = c - cols / 2;
            const int distance = dr * dr + dc * dc;
            if (level < best - 1e-12 || (std::abs(level - best) <= 1e-12 && distance < bestDistance)) {
                best = level;
                bestDistance = distance;
                cell = {r, c};
            }
        }
    }
    return cell;
}

// Use full-precision samples, before conversion to display bytes. The
// ordering is meaningful within comparable grids. It is not a probability.
inline CornerReview cornerReview(int rows, int cols, std::span<const float> m7,
                                 std::span<const float> offsets)
{
    if (!validReviewSize(rows, cols) || offsets.size() != std::size_t(rows) * cols || m7.size() != offsets.size() * 89)
        throw std::invalid_argument("invalid corner review dimensions");
    // The phase fit already validated the normalized M7 field.
    double sum = 0, largest = 0, rowSq = 0, colSq = 0;
    std::vector<double> support(offsets.size());
    for (int i = 0; i < rows * cols; ++i) {
        const double z = offsets[i];
        if (!(std::abs(z) <= 42.0))
            throw std::invalid_argument("invalid corner review offset");
        const auto* p = m7.data() + 89 * i;
        const int k = static_cast<int>(std::floor(z)) + 44;
        const double f = z + 44 - k;
        support[i] = (1 - f) * p[k] + f * p[k + 1];
        if (support[i] < 0.2) {
            double nearest = 10.0;
            for (int t = 0; t < 89; ++t)
                if (p[t] >= 0.2f)
                    nearest = std::min(nearest, std::abs(z - (t - 44)));
            sum += nearest;
        }
        if (i >= cols) {
            const double d = z - offsets[i - cols];
            largest = std::max(largest, std::abs(d));
            rowSq += d * d;
        }
        if (i % cols) {
            const double d = z - offsets[i - 1];
            largest = std::max(largest, std::abs(d));
            colSq += d * d;
        }
    }
    const double gap = sum / (rows * cols);
    const double rms = std::sqrt(0.5 * (rowSq / ((rows - 1) * cols) + colSq / (rows * (cols - 1))));
    return {rms > 0 ? gap * largest / rms : gap, gap, rms, weakCornerCell(rows, cols, support)};
}

} // namespace vc::snap
