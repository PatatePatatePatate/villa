// Standalone regression test for independent surface cost previews.
// Standard C++20. No network, external libraries, scanner or GUI required.
#include "vc/core/util/SurfaceGuideCache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
using Cache = vc::snap::SurfaceGuideCache;
using Labels = std::vector<std::int32_t>;
using Mask = std::vector<std::uint8_t>;

void check(bool value)
{
    if (!value)
        throw std::runtime_error("Cost preview check failed");
}

template<class Query>
void rejects(Query query)
{
    try {
        query();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid query was accepted");
}

void disconnectedTie()
{
    // One score breaks a tie in the entire right component. Removing it
    // must pick the pointwise least labeling throughout that component.
    constexpr int h = 9, w = 129, k = 3;
    std::vector<float> costs(h * w * k);
    Mask mask(h * w, 1);
    for (int r = 0; r < h; ++r)
        mask[r * w + 32] = 0;
    costs[(4 * w + 96) * k + 2] = -1;
    Cache grid(h, w, k, costs, mask, {}, 0, .08f, 2);
    const auto base = grid.baseLabels();
    grid.setPin(0, 0, 1);
    const auto edited = grid.labels();
    check(edited != base);
    const std::vector<float> tile(k);
    const auto result = grid.previewCostsFromBase(4, 96, 1, 1, tile);
    check(result.report.changed == 864 && result.report.usedFullGrid);
    for (int p = 0; p < h * w; ++p) {
        check(base[p] == (p % w < 32 ? 0 : p % w == 32 ? -1 : 2));
        check(result.labels[p] == (mask[p] ? 0 : -1));
    }
    check(grid.labels() == edited && grid.baseLabels() == base && grid.pin(0, 0) == 1);

    // Every input score is checked, even inside a hole.
    for (const float v : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -101.f, 101.f})
        rejects([&] { (void)grid.previewCostsFromBase(0, 32, 1, 1, {0, 0, v}); });
    rejects([&] { (void)grid.previewCostsFromBase(-1, 0, 1, 1, tile); });
    rejects([&] { (void)grid.previewCostsFromBase(0, w - 1, 1, std::numeric_limits<int>::max(), tile); });
    rejects([&] { (void)grid.previewCostsFromBase(h - 1, w - 1, 2, 1, tile); });
    rejects([&] { (void)grid.previewCostsFromBase(0, 0, 1, 0, {}); });
    rejects([&] { (void)grid.previewCostsFromBase(0, 0, 1, 1, {}); });
    check(grid.labels() == edited && grid.baseLabels() == base);
    grid.erasePin(0, 0);
    check(grid.labels() == base);
}

void exhaustive()
{
    // For a two-by-three grid, explicitly enumerate all 3^6 assignments.
    // These signed integer costs are exact float values. lambda is 1.
    constexpr int h = 2, w = 3, k = 3;
    std::mt19937 rng(20270101);
    auto value = [&]() { return static_cast<float>(static_cast<int>(rng() % 5) - 2); };
    int ties = 0;
    for (int t = 0; t < 144; ++t) {
        const int d = t % 3;
        std::vector<float> input(h * w * k);
        std::generate(input.begin(), input.end(), value);
        Labels pins(h * w, -1);
        if (t % 4 == 0)
            pins[t % (h * w)] = 1;
        Cache grid(h, w, k, input, Mask(h * w, 1), pins, d, 1.f, 1);
        const int y = static_cast<int>(rng() % h);
        const int x = static_cast<int>(rng() % (w - 1));
        std::vector<float> tile(2 * k);
        std::generate(tile.begin(), tile.end(), value);
        const auto z = grid.previewCostsFromBase(y, x, 1, 2, tile);
        std::copy(tile.begin(), tile.end(), input.begin() + (y * w + x) * k);
        int best = 1000000, count = 0;
        Labels least(h * w), row(h * w);
        for (int code = 0; code < 729; ++code) {
            int v = code, energy = 0;
            bool valid = true;
            for (int i = 0; i < h * w; ++i) {
                const int label = v % k;
                row[i] = label;
                v /= k;
                valid &= pins[i] < 0 || pins[i] == label;
                energy += static_cast<int>(input[i * k + label]);
                for (int j : {i % w ? i - 1 : -1, i - w}) {
                    if (j < 0)
                        continue;
                    const int slope = std::abs(label - row[j]);
                    valid &= slope <= d;
                    energy += slope;
                }
            }
            if (!valid || energy > best)
                continue;
            if (energy < best) {
                count = 0;
                best = energy;
                least = row;
            }
            ++count;
            for (int i = 0; i < h * w; ++i)
                least[i] = std::min(least[i], row[i]);
        }
        check(count && least == z.labels && grid.labels() == grid.baseLabels());
        ties += count > 1;
    }
    check(ties > 0);
}

void rectangularUpdates()
{
    // Non-square masks, partial edge blocks, permanent guides, very small
    // signed costs near rounding boundaries, and bidirectional changes.
    std::mt19937 rng(317);
    constexpr int h = 31, w = 43;
    int outside = 0, partial = 0;
    for (int k : {1, 2, 7, 21}) {
        for (int d : {0, 1, 5}) {
            Mask mask(h * w, 1);
            Labels pins(h * w, -1);
            for (int p = 0; p < h * w; ++p) {
                mask[p] = rng() % 15 != 0;
                if (mask[p] && rng() % 100 == 0)
                    pins[p] = k / 2;
            }
            auto value = [&]() { return (static_cast<int>(rng() % 19) - 9) * .00005f; };
            std::vector<float> costs(h * w * k);
            std::generate(costs.begin(), costs.end(), value);
            Cache grid(h, w, k, costs, mask, pins, d, .0002f, 4);
            const auto nominal = grid.baseLabels();
            for (int n = 0; n < 7; ++n) {
                const int rows = n == 0 ? h : 1 + static_cast<int>(rng() % 9);
                const int cols = n == 0 ? w : 1 + static_cast<int>(rng() % 10);
                const int y = (n == 1 ? h - rows : static_cast<int>(rng() % (h + 1 - rows)));
                const int x = (n == 1 ? w - cols : static_cast<int>(rng() % (w + 1 - cols)));
                std::vector<float> tile(rows * cols * k);
                std::generate(tile.begin(), tile.end(), value);
                auto fresh = costs;
                for (int r = 0; r < rows; ++r)
                    std::copy_n(tile.begin() + r * cols * k, cols * k, fresh.begin() + ((r + y) * w + x) * k);
                const auto z = grid.previewCostsFromBase(y, x, rows, cols, tile);
                Cache reference(h, w, k, fresh, mask, pins, d, .0002f, 4096);
                check(z.labels == reference.baseLabels() && grid.labels() == nominal);
                int changed = 0;
                for (int p = 0; p < h * w; ++p) {
                    if (z.labels[p] == nominal[p])
                        continue;
                    ++changed;
                    outside += p / w < y || p / w >= y + rows || p % w < x || p % w >= x + cols;
                }
                check(z.report.changed == changed && z.report.solves >= 1 && z.report.solves <= 7);
                check(z.report.lastArea >= rows * cols && z.report.lastArea <= h * w);
                check(z.report.usedFullGrid == (z.report.lastArea == h * w));
                partial += !z.report.usedFullGrid;
            }
        }
    }
    check(outside && partial);
}
} // namespace

int main()
try {
    disconnectedTie();
    exhaustive();
    rectangularUpdates();
    std::cout << "Cost previews passed. 144 exhaustive, 84 rectangular, disconnected tie, validation and state checks.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
