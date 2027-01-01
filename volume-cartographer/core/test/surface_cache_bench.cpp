// Compare cached edits with an untiled compact solve after every operation.
// Standard C++20 with a POSIX process clock. No scan or GUI required.
#include "vc/core/util/SurfaceGuideCache.hpp"
#include "../src/CompactSurfaceCut.hpp"
#include <utility>
#include <array>
#include <numeric>
#include <optional>
#include <cmath>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace
{
struct Timer {
    using Clock = std::chrono::steady_clock;
    double cpu = 0, wall = 0;

    template <class Run>
    void measure(Run run)
    {
        const auto start = Clock::now();
        const auto ticks = std::clock();
        run();
        const auto endTicks = std::clock();
        const auto end = Clock::now();
        if (ticks == std::clock_t(-1) || endTicks < ticks)
            throw std::runtime_error("Process CPU clock unavailable");
        cpu += double(endTicks - ticks) / CLOCKS_PER_SEC;
        wall += std::chrono::duration<double>(end - start).count();
    }
};

int side(int argc, char** argv)
{
    if (argc == 1)
        return 81;
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        if (arg == "81")
            return 81;
        if (arg == "161")
            return 161;
        if (arg == "321")
            return 321;
    }
    throw std::invalid_argument("Usage: surface_cache_bench [81|161|321]");
}
}  // namespace

int main(int argc, char** argv)
try {
    using namespace vc::snap;
    const int n = side(argc, argv);
    constexpr int k = 21;
    std::vector<float> costs(n * n * k);
    std::vector<std::uint8_t> valid(n * n, 1);
    std::vector<std::int32_t> pins(n * n, -1);

    // Two competing basins with integer texture. A shallow triangle wave
    // returns to zero displacement at the regularly spaced guide rows.
    for (int i = 0; i < n * n; ++i) {
        const int row = i / n, col = i % n;
        const int height = 10 + (20 - std::abs(row % 40 - 20)) / 5 - (20 - std::abs(col % 40 - 20)) / 5;
        for (int j = 0; j < k; ++j) {
            const int d = std::abs(j - height);
            const int v = std::abs(j - height - 5);
            const int texture = (31 * row + 17 * col + 7 * j) % 29;
            costs[i * k + j] = (std::min(70 * d, 43 + 52 * v) + texture) / 1024.0f;
        }
        if (row % 80 == 0 && col % 80 == 0)
            pins[i] = 10;
    }

    using Labels = std::vector<std::int32_t>;
    const Labels permanent = pins;
    Labels ids(n * n);
    std::iota(ids.begin(), ids.end(), 0);
    const std::vector<int> part(n, 0);
    auto reference = [&](const Labels& constraints) {
        Labels out(n * n, -1);
        compact::Grid grid{
            n, n, n, k, 1, 800, costs.data(), out.data(), [](double cost) { return static_cast<std::int32_t>(std::round(10000 * cost)); }, {}};
        if (!grid.prepare(ids, part, [&](int i) { return constraints[i]; }))
            throw std::runtime_error("Infeasible reference");
        compact::solve(grid);
        return out;
    };
    Timer initFull, initCache, full, update;
    Labels expected;
    std::optional<SurfaceGuideCache> cache;
    initFull.measure([&] { expected = reference(permanent); });
    initCache.measure([&] { cache.emplace(n, n, k, costs, valid, permanent); });
    if (cache->labels() != expected)
        throw std::runtime_error("Initial mismatch");
    std::size_t peak = cache->cacheBytes();
    int steps = 0, solves = 0, fallback = 0, changes = 0;

    // A preview is an independent counterfactual, even during a sequence.
    // The full reference takes a prepared ID array and borrows all costs.
    auto check = [&](int p, int label, bool preview = false) {
        Labels candidate;
        Labels alt;
        SurfacePinUpdate report{};
        if (preview) {
            alt = permanent;
            alt[p] = label;
        } else {
            pins[p] = label;
        }
        auto runCache = [&] {
            if (preview) {
                auto result = cache->previewFromBase(p / n, p % n, label);
                candidate = std::move(result.labels);
                report = result.report;
            } else {
                report = label < 0 ? cache->erasePin(p / n, p % n) : cache->setPin(p / n, p % n, label);
            }
        };
        auto runFull = [&] { expected = reference(preview ? alt : pins); };
        const Labels old = cache->labels();
        if (steps % 2 == 0)
            full.measure(runFull);
        update.measure(runCache);
        if (steps % 2 != 0)
            full.measure(runFull);
        if (expected != (preview ? candidate : cache->labels()) || (preview && old != cache->labels()) || cache->pin(p / n, p % n) != pins[p])
            throw std::runtime_error("Label or state mismatch");
        int changed = 0;
        const Labels& prior = preview ? cache->baseLabels() : old;
        for (int i = 0; i < n * n; ++i)
            changed += expected[i] != prior[i];
        if (changed != report.changed)
            throw std::runtime_error("Change count mismatch");
        peak = std::max(peak, cache->cacheBytes());
        solves += report.solves;
        fallback += report.usedFullGrid;
        changes += report.changed;
        ++steps;
    };

    constexpr int delta[] = {1, -1, 4, -4};
    const int stride = (n - 1) / 4;
    std::array<int, 16> sites{};
    for (int i = 0; i < 16; ++i) {
        const int row = stride / 2 + stride * (i / 4);
        const int col = stride / 2 + stride * (i % 4);
        const int p = row * n + col;
        sites[i] = p;
        check(p, cache->baseLabels()[p] + delta[(i / 4 + i % 4) % 4]);
    }
    for (int i : {0, 5, 10, 15}) {
        const int p = sites[i];
        const int target = cache->baseLabels()[p] - 3;
        check(p, target, true);
        check(p, target);
    }
    for (int i = 15; i >= 0; --i)
        check(sites[i], -1);
    if (pins != permanent || cache->labels() != cache->baseLabels())
        throw std::runtime_error("Restore mismatch");

    std::cout << std::fixed << std::setprecision(6) << "side=" << n << " steps=" << steps << " solves=" << solves
              << " fallback=" << fallback << " changed=" << changes << " cost_bytes=" << cache->costBytes() << " peak_cache_bytes=" << peak
              << " full_init_cpu=" << initFull.cpu << " cache_init_cpu=" << initCache.cpu << " full_updates_cpu=" << full.cpu
              << " cache_updates_cpu=" << update.cpu << " full_total_wall=" << initFull.wall + full.wall
              << " cache_total_wall=" << initCache.wall + update.wall << " matched=1\n";
    return EXIT_SUCCESS;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return EXIT_FAILURE;
}
