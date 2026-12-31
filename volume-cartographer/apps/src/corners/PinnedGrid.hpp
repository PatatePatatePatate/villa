#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace vc::snap {

// Solve (L + bend L² + screen I) z = rhs + Cᵀu, Cz = 0. L is the
// four-neighbor Neumann Laplacian. C selects a regular lattice of guides,
// including both endpoints on each axis. Reuse an instance across passes.
class PinnedGrid {
    // Orthonormal DCT-II with even frequencies first, odd frequencies last.
    // Mirrored samples have equal coefficients for even k and opposite ones
    // for odd k. Folding each input pair halves the dense transform work,
    // including for odd prime lengths. The inverse uses the transpose.
    struct Axis {
        cv::Mat1d even, odd, guides;
        std::vector<double> eigen;
        int step;

        Axis(int n, int locks)
        {
            if (n < 2 || n > 641 || locks < 2 || locks > 40 || (n - 1) % (locks - 1))
                throw std::invalid_argument("expected 2..641 samples and integral guide intervals");
            step = (n - 1) / (locks - 1);
            const int split = (n + 1) / 2;
            even.create(split, split);
            odd.create(n / 2, n / 2);
            guides.create(locks, n);
            eigen.resize(n);
            for (int k = 0; k < n; ++k) {
                const int slot = k / 2 + (k % 2 ? split : 0);
                const double angle = std::numbers::pi * k / n;
                const double s = std::sin(angle / 2);
                eigen[slot] = 4 * s * s;
                auto& block = k % 2 ? odd : even;
                const double scale = std::sqrt((k ? 2. : 1.) / n);
                for (int j = 0; j < block.cols; ++j)
                    block(k / 2, j) = scale * std::cos(angle * (j + .5));
                for (int i = 0; i < locks; ++i) {
                    const int j = i * step, other = n - 1 - j;
                    if (k % 2 && j == other) guides(i, slot) = 0;
                    else guides(i, slot) = (k % 2 && j > other ? -1 : 1) * block(k / 2, std::min(j, other));
                }
            }
        }

        cv::Mat1d transform(const cv::Mat1d& input, bool inverse) const
        {
            const int n = input.rows, split = even.rows;
            cv::Mat1d folded(input.size()), result(input.size());
            const auto& src = inverse ? folded : input;
            auto& dst = inverse ? result : folded;
            const auto multiply = [&] {
                const auto& x = inverse ? input : folded;
                auto& y = inverse ? folded : result;
                const int flags = inverse ? cv::GEMM_1_T : 0;
                cv::gemm(even, x.rowRange(0, split), 1., cv::noArray(), 0., y.rowRange(0, split), flags);
                cv::gemm(odd, x.rowRange(split, n), 1., cv::noArray(), 0., y.rowRange(split, n), flags);
            };
            if (inverse) multiply();
            for (int i = 0; i < odd.rows; ++i) {
                const double* a = src[i];
                const double* b = src[inverse ? split + i : n - 1 - i];
                double* sum = dst[i];
                double* diff = dst[inverse ? n - 1 - i : split + i];
                for (int j = 0; j < input.cols; ++j) {
                    sum[j] = a[j] + b[j];
                    diff[j] = a[j] - b[j];
                }
            }
            if (n % 2) src.row(n / 2).copyTo(dst.row(n / 2));
            if (!inverse) multiply();
            return result;
        }

        // Triangular storage for products of two guide rows in frequency space.
        static int pair(int a, int b)
        {
            const int i = std::max(a, b);
            return i * (i + 1) / 2 + std::min(a, b);
        }

        cv::Mat1d products() const
        {
            cv::Mat1d result(guides.rows * (guides.rows + 1) / 2, guides.cols);
            for (int i = 0; i < guides.rows; ++i)
                for (int j = 0; j <= i; ++j)
                    cv::multiply(guides.row(i), guides.row(j), result.row(pair(i, j)));
            return result;
        }
    };

    Axis rows_, cols_;
    cv::Mat1d inverse_, system_;

public:
    PinnedGrid(int rows, int cols, int guideRows, int guideCols, double bend, double screen)
        : rows_(rows, guideRows), cols_(cols, guideCols)
    {
        const int n = guideRows * guideCols;
        if (n > 81 || !(bend >= 0 && screen >= 0) || !std::isfinite(screen * rows * cols))
            throw std::invalid_argument("expected at most 81 guides and finite nonnegative penalties");
        inverse_.create(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                const double lambda = rows_.eigen[i] + cols_.eigen[j];
                const double d = lambda + bend * lambda * lambda + screen;
                if (!std::isfinite(d)) throw std::invalid_argument("invalid grid spectrum");
                inverse_(i, j) = i || j ? 1 / d : 0;
            }
        }
        // A guide pair samples one row product and one column product of the
        // inverse spectrum. No full response image is needed for any guide.
        const cv::Mat1d pairs = rows_.products() * inverse_ * cols_.products().t();
        system_.create(n + 1, n + 1);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j)
                system_(i, j) = pairs(Axis::pair(i / guideCols, j / guideCols),
                                      Axis::pair(i % guideCols, j % guideCols));
            system_(i, n) = system_(n, i) = 1;
        }
        // Isolate the constant depth even when screened, avoiding 1/screen
        // cancellation. Sum the original equations to obtain the last row.
        system_(n, n) = -screen * rows * cols;
    }

private:
    cv::Mat1d filtered(const cv::Mat1d& rhs) const
    {
        if (rhs.dims != 2 || rhs.size() != inverse_.size() || !cv::checkRange(rhs))
            throw std::invalid_argument("expected a finite RHS matching the pinned grid");
        cv::Mat1d spectrum = cols_.transform(rows_.transform(rhs, false).t(), false).t();
        cv::multiply(spectrum, inverse_, spectrum);
        return spectrum;
    }

    cv::Mat1d reconstruct(const cv::Mat1d& spectrum) const
    {
        return rows_.transform(cols_.transform(spectrum.t(), true).t(), true);
    }

public:
    // The same screened operator without point constraints. Recover its
    // constant mode from the sum of the RHS, before rounding to float.
    [[nodiscard]] cv::Mat1d solveFree(const cv::Mat1d& rhs) const
    {
        const int n = system_.rows - 1;
        const double mass = -system_(n, n);
        if (!(mass > 0)) throw std::invalid_argument("a free solve needs a positive screen");
        auto z = reconstruct(filtered(rhs));
        z += cv::sum(rhs)[0] / mass;
        if (!cv::checkRange(z)) throw std::runtime_error("invalid free grid solution");
        return z;
    }

    // Retain full precision when applying a correction to an existing field.
    [[nodiscard]] cv::Mat1d solvePrecise(const cv::Mat1d& rhs) const
    {
        const int n = system_.rows - 1;
        const auto& r = rows_.guides;
        const auto& c = cols_.guides;
        auto spectrum = filtered(rhs);
        const cv::Mat1d atGuides = r * spectrum * c.t();
        cv::Mat1d values(n + 1, 1), solution;
        for (int i = 0; i < n; ++i) values(i) = -atGuides(i);
        values(n) = -cv::sum(rhs)[0];
        if (!cv::solve(system_, values, solution, cv::DECOMP_LU))
            throw std::runtime_error("singular guide response system");

        // Add all point sources in frequency space before the one inverse DCT.
        const cv::Mat1d weights = solution.rowRange(0, n).reshape(1, r.rows);
        const cv::Mat1d correction = r.t() * weights * c;
        spectrum += correction.mul(inverse_);
        auto z = reconstruct(spectrum);
        for (int i = 0; i < z.rows; ++i) {
            for (int j = 0; j < z.cols; ++j) {
                const double v = z(i, j) + solution(n);
                if (!(std::abs(v) <= std::numeric_limits<float>::max()))
                    throw std::runtime_error("invalid pinned grid solution");
                const bool pinned = i % rows_.step == 0 && j % cols_.step == 0;
                if (pinned && std::abs(v) > 1e-6)
                    throw std::runtime_error("guide constraint residual exceeds tolerance");
                z(i, j) = pinned ? 0. : v;
            }
        }
        return z;
    }

    // The caller supplies the complete double RHS, including screen * target.
    // Return row-major float offsets without clipping, with exact zero guides.
    [[nodiscard]] std::vector<float> solve(const cv::Mat1d& rhs) const
    {
        const auto z = solvePrecise(rhs);
        return std::vector<float>(z[0], z[0] + z.total());
    }
};

} // namespace vc::snap
