// Reproducible, sequential single-guide benchmark. No scan or GUI required.
#include "vc/core/util/SnapSurface.hpp"
#include "vc/core/util/SurfaceGridSession.hpp"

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

namespace {
struct Timer {
    using Clock = std::chrono::steady_clock;
    double cpu = 0, wall = 0;

    template<class Run>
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
    if (argc == 1) return 81;
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        if (arg == "81") return 81;
        if (arg == "161") return 161;
        if (arg == "321") return 321;
    }
    throw std::invalid_argument("Usage: surface_pin_bench [81|161|321]");
}
} // namespace

int main(int argc, char** argv) try {
    using namespace vc::snap;
    const int n = side(argc, argv);
    constexpr int k = 21;
    std::vector<float> costs(n*n*k);
    std::vector<uint8_t> valid(n*n, 1);
    std::vector<int32_t> pins(n*n, -1);

    // Two competing basins with integer texture. A shallow triangle wave
    // returns to zero displacement at the regularly spaced guide rows.
    for (int i = 0; i < n*n; ++i) {
        const int row = i / n, col = i % n;
        const int height = 10 + (20 - std::abs(row % 40 - 20)) / 5
                              - (20 - std::abs(col % 40 - 20)) / 5;
        for (int j = 0; j < k; ++j) {
            const int d = std::abs(j - height);
            const int v = std::abs(j - height - 5);
            const int texture = (31*row + 17*col + 7*j) % 29;
            costs[i*k+j] = (std::min(70*d, 43 + 52*v) + texture) / 1024.0f;
        }
        if (row % 80 == 0 && col % 80 == 0) pins[i] = 10;
    }

    GridSolveOptions opts;
    opts.tile_size = 0;
    auto reference = [&] {
        return solveOptimalSurfaceGrid(n, n, k, costs.data(), valid.data(), opts, pins.data());
    };
    Timer init, full, update;
    const auto t = Timer::Clock::now();
    const auto start = std::clock();
    SurfaceGridSession session(n, n, k, costs, valid, pins);
    const auto stop = std::clock();
    init.wall = std::chrono::duration<double>(Timer::Clock::now() - t).count();
    if (start == std::clock_t(-1) || stop < start)
        throw std::runtime_error("Process CPU clock unavailable");
    init.cpu = double(stop - start) / CLOCKS_PER_SEC;
    auto expected = reference();
    if (session.labels() != expected) throw std::runtime_error("Initial mismatch");

    constexpr int delta[] = {1, -1, 4, -4};
    int fallback = 0, changed = 0, solves = 0;
    const int stride = (n-1)/4;
    for (int i = 0; i < 16; ++i) {
        const int row = stride/2 + stride*(i/4);
        const int col = stride/2 + stride*(i%4);
        const int p = row*n + col;
        const int shift = delta[(i/4 + i%4)%4];
        int target = expected[p] + shift;
        if (target < 0 || target >= k) target = expected[p] - shift;
        pins[p] = target;
        SurfacePinUpdate report{};
        auto edit = [&] { report = session.addPin(row, col, target, 12); };
        auto redo = [&] { expected = reference(); };
        if ((i%4 < 2) == (i/4%2 == 0)) {
            update.measure(edit);
            full.measure(redo);
        } else {
            full.measure(redo);
            update.measure(edit);
        }
        if (session.labels() != expected || session.pins() != pins || expected[p] != target)
            throw std::runtime_error("Updated field or pin mismatch");
        fallback += report.usedFullGrid;
        changed += report.changed;
        solves += report.solves;
    }
    std::cout << std::fixed << std::setprecision(6)
              << "side=" << n << " matched=16 fallbacks=" << fallback
              << " solves=" << solves << " changed=" << changed
              << " init_cpu_s=" << init.cpu << " init_wall_s=" << init.wall
              << " full_cpu_s=" << full.cpu << " full_wall_s=" << full.wall
              << " update_cpu_s=" << update.cpu << " update_wall_s=" << update.wall << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
