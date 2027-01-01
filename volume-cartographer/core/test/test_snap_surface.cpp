#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/SnapSurface.hpp"
#include "vc/core/util/SurfaceGridSession.hpp"
#include "vc/core/util/SurfaceGuideCache.hpp"

#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using vc::snap::GridSolveOptions;
using vc::snap::SnapMode;
using vc::snap::SnapOptions;
using vc::snap::SnapReport;
using vc::snap::computeConsistentNormals;
using vc::snap::snapSurface;
using vc::snap::solveOptimalSurfaceGrid;

// Exact integer energy matching SnapSurface.cpp's fixed-point scaling (kCostScale = 10000).
int64_t gridEnergyFixedPoint(
    int H,
    int W,
    int K,
    const std::vector<float>& costs,
    const std::vector<uint8_t>& valid,
    const std::vector<int32_t>& layers,
    float smooth_weight)
{
    constexpr int32_t kScale = 10000;
    auto q = [](double v) -> int64_t { return static_cast<int64_t>(std::llround(v * kScale)); };
    const int64_t w = q(smooth_weight);

    int64_t total = 0;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * W + c;
            if (!valid[idx]) {
                continue;
            }
            const int k = layers[idx];
            total += q(costs[idx * K + k]);
            if (c + 1 < W && valid[idx + 1]) {
                total += w * std::abs(k - layers[idx + 1]);
            }
            if (r + 1 < H && valid[idx + W]) {
                total += w * std::abs(k - layers[idx + W]);
            }
        }
    }
    return total;
}

// Brute-force enumerate all feasible Lipschitz surfaces on a small H x W grid.
int64_t bruteForceMinEnergy(
    int H,
    int W,
    int K,
    int delta,
    float smooth_weight,
    const std::vector<float>& costs,
    const std::vector<uint8_t>& valid)
{
    std::vector<int32_t> cur(static_cast<std::size_t>(H) * W, -1);
    int64_t best = std::numeric_limits<int64_t>::max();

    auto dfs = [&](auto&& self, int pos) -> void {
        if (pos == H * W) {
            const int64_t e = gridEnergyFixedPoint(H, W, K, costs, valid, cur, smooth_weight);
            if (e < best) {
                best = e;
            }
            return;
        }
        const int r = pos / W;
        const int c = pos % W;
        if (!valid[static_cast<std::size_t>(pos)]) {
            cur[static_cast<std::size_t>(pos)] = -1;
            self(self, pos + 1);
            return;
        }
        int lo = 0;
        int hi = K - 1;
        if (c > 0 && valid[static_cast<std::size_t>(pos - 1)]) {
            lo = std::max(lo, cur[static_cast<std::size_t>(pos - 1)] - delta);
            hi = std::min(hi, cur[static_cast<std::size_t>(pos - 1)] + delta);
        }
        if (r > 0 && valid[static_cast<std::size_t>(pos - W)]) {
            lo = std::max(lo, cur[static_cast<std::size_t>(pos - W)] - delta);
            hi = std::min(hi, cur[static_cast<std::size_t>(pos - W)] + delta);
        }
        for (int k = lo; k <= hi; ++k) {
            cur[static_cast<std::size_t>(pos)] = k;
            self(self, pos + 1);
        }
    };

    dfs(dfs, 0);
    return best;
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag)
    {
        path = std::filesystem::temp_directory_path() / ("vc_test_snap_" + tag);
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Write a small uint8 3D Zarr array (Z, Y, X) and reopen it via vc_reader.
vcr::zarr::OpenedArray createSyntheticZarr(
    const std::filesystem::path& dir,
    int Z,
    int Y,
    int X,
    const std::vector<uint8_t>& data)
{
    vcr::zarr::CreateOptions opts;
    opts.shape = {Z, Y, X};
    opts.chunks = {Z, Y, X};
    opts.dtype = "|u1";
    auto writer = vcr::zarr::Writer::create(dir, opts);
    writer.writeChunk({0, 0, 0}, data.data(), data.size());

    vcr::zarr::OpenOptions open_opts;
    return vcr::zarr::openArray(dir.string(), open_opts);
}

QuadSurface makeFlatSurface(int H, int W, float z_plane, float origin_x = 10.0f, float origin_y = 10.0f)
{
    cv::Mat_<cv::Vec3f> pts(H, W);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            pts(r, c) = cv::Vec3f(origin_x + float(c), origin_y + float(r), z_plane);
        }
    }
    return QuadSurface(pts, cv::Vec2f(1.0f, 1.0f));
}

std::string readBytes(const std::filesystem::path& p)
{
    std::ifstream ifs(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

}  // namespace

TEST_CASE("1. Brute-force global optimality on 3x3 and 4x3 grids")
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const std::vector<std::pair<int, int>> shapes = {{3, 3}, {4, 3}};
    const std::vector<int> deltas = {1, 2};
    constexpr int K = 5;
    constexpr float smooth = 0.12f;

    for (const auto& [H, W] : shapes) {
        for (int delta : deltas) {
            for (int trial = 0; trial < 5; ++trial) {
                std::vector<float> costs(static_cast<std::size_t>(H) * W * K);
                for (float& c : costs) {
                    c = dist(rng);
                }
                std::vector<uint8_t> valid(static_cast<std::size_t>(H) * W, 1);
                if (trial == 4) {
                    valid[static_cast<std::size_t>(W) + 1] = 0;  // interior hole
                }

                GridSolveOptions opts;
                opts.max_step_delta = delta;
                opts.smooth_weight = smooth;
                opts.tile_size = 0;

                const auto solved = solveOptimalSurfaceGrid(H, W, K, costs.data(), valid.data(), opts);

                // Verify hard Lipschitz invariant on every 4-neighbor pair.
                for (int r = 0; r < H; ++r) {
                    for (int c = 0; c < W; ++c) {
                        const std::size_t idx = static_cast<std::size_t>(r) * W + c;
                        if (!valid[idx]) {
                            CHECK(solved[idx] == -1);
                            continue;
                        }
                        CHECK(solved[idx] >= 0);
                        CHECK(solved[idx] < K);
                        if (c + 1 < W && valid[idx + 1]) {
                            CHECK(std::abs(solved[idx] - solved[idx + 1]) <= delta);
                        }
                        if (r + 1 < H && valid[idx + W]) {
                            CHECK(std::abs(solved[idx] - solved[idx + W]) <= delta);
                        }
                    }
                }

                const int64_t solved_energy = gridEnergyFixedPoint(H, W, K, costs, valid, solved, smooth);
                const int64_t exact_min = bruteForceMinEnergy(H, W, K, delta, smooth, costs, valid);
                CHECK(solved_energy == exact_min);
            }
        }
    }
}

TEST_CASE("A single hard edge outweighs the cost of moving the smaller region")
{
    constexpr int W = 141;
    std::vector<uint8_t> valid(W, 1);
    std::vector<float> costs(W * 2, 0.0f);
    for (int i = 0; i < W; ++i) {
        costs[2 * i + (i < 70 ? 0 : 1)] = -800.0f;
    }
    GridSolveOptions opts;
    opts.max_step_delta = 0;
    opts.tile_size = 0;
    const auto layers = solveOptimalSurfaceGrid(1, W, 2, costs.data(), valid.data(), opts);
    CHECK(layers == std::vector<int32_t>(W, 1));

    const int32_t pins[] = {0, 1};
    CHECK_THROWS_AS(solveOptimalSurfaceGrid(1, 2, 2, costs.data(), valid.data(), opts, pins), std::invalid_argument);
}

TEST_CASE("Single-layer graph cuts validate costs even when the only label is pinned")
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const uint8_t valid[] = {1, 0, 1, 1, 1, 255};
    const int32_t pins[] = {-1, 99, -1, -1, -1, 0};
    const std::vector<int32_t> expected{0, -1, 0, 0, 0, 0};
    for (int tile_size : {0, 1}) {
        GridSolveOptions opts;
        opts.tile_size = tile_size;
        opts.tile_overlap = 0;
        float costs[] = {0, nan, 0, 0, 0, -107374.0f};
        const auto solve = [&]() {
            return solveOptimalSurfaceGrid(2, 3, 1, costs, valid, opts, pins);
        };
        CHECK(solve() == expected);
        for (float bad : {nan, std::numeric_limits<float>::infinity(), -107375.0f, 107375.0f}) {
            costs[5] = bad;
            CHECK_THROWS_AS(solve(), std::invalid_argument);
        }
        costs[5] = 0;
        for (float bad : {nan, -0.01f, 107375.0f}) {
            opts.smooth_weight = bad;
            CHECK_THROWS_AS(solve(), std::invalid_argument);
        }
    }
}

TEST_CASE("The global surface cut returns the smallest tied labels on each component")
{
    constexpr int H = 2, W = 5, K = 5;
    std::vector<float> costs(H * W * K, 0.0f);
    const uint8_t valid[] = {1, 1, 1, 1, 1, 1, 0, 1, 1, 1};
    const int32_t pins[] = {4, -1, -1, -1, 0, -1, 99, -1, -1, -1};
    const std::vector<std::pair<int, int>> components{{0, 3}, {3, 5}};
    GridSolveOptions opts;
    opts.tile_size = 0;
    opts.max_step_delta = 1;
    opts.smooth_weight = 0.0f;
    const auto solve = [&]() {
        return solveOptimalSurfaceGrid(H, W, K, costs.data(), valid, opts, pins, components);
    };
    const std::vector<int32_t> lower{4, 3, 2, 0, 0, 3, -1, 1, 0, 0};
    CHECK(solve() == lower);

    opts.smooth_weight = 0.25f;
    const std::vector<int32_t> constant{4, 4, 4, 0, 0, 4, -1, 4, 0, 0};
    CHECK(solve() == constant);
    opts.max_step_delta = 0;
    CHECK(solve() == constant);
    CHECK_THROWS_AS(solveOptimalSurfaceGrid(H, W, K, costs.data(), valid, opts, pins), std::invalid_argument);
}

TEST_CASE("An exact tie after residual flow keeps the smallest optimum")
{
    const float costs[] = {0, 1, 1, 0, 1, 0};
    const uint8_t valid[] = {1, 1, 1};
    GridSolveOptions opts;
    opts.max_step_delta = 1;
    opts.smooth_weight = 1.0f;
    // Both 011 and 111 cost one. The first is pointwise smaller.
    const std::vector<int32_t> expected{0, 1, 1};
    CHECK(solveOptimalSurfaceGrid(1, 3, 2, costs, valid, opts) == expected);
}

TEST_CASE("The global surface cut preserves large fixed point costs")
{
    const float costs[] = {-107374.f, 107374.f, 107374.f, -107374.f, 107374.f, -107374.f};
    const uint8_t valid[] = {1, 1, 1};
    GridSolveOptions opts;
    opts.smooth_weight = 107374.f;
    const std::vector<int32_t> expected{0, 1, 1};
    CHECK(solveOptimalSurfaceGrid(1, 3, 2, costs, valid, opts) == expected);
}

TEST_CASE("A height gap can defer a reachable threshold on a separate component")
{
    // After relabeling, the left component still has a path through the
    // level below a gap. Permanently dropping it changes the optimum.
    const float costs[] = {
        -12, 8, 16, 0, 0, 0,
         12, 16, 4, 0, 0, 0};
    const uint8_t valid[] = {1, 1, 1, 1};
    const int32_t pins[] = {-1, 1, -1, 1};
    const std::vector<std::pair<int, int>> components{{0, 1}, {1, 2}};
    GridSolveOptions opts;
    opts.tile_size = 0;
    opts.max_step_delta = 1;
    opts.smooth_weight = 0.0001f;
    const std::vector<int32_t> expected{0, 1, 0, 1};
    CHECK(solveOptimalSurfaceGrid(2, 2, 3, costs, valid, opts, pins, components) == expected);
}

TEST_CASE("Accumulated reverse flow exceeds a short counter without changing tie order")
{
    GridSolveOptions opts;
    opts.tile_size = 0;
    opts.max_step_delta = 0;
    opts.smooth_weight = 0;
    // The step bound makes every label equal. Opposing halves force
    // 60,000 units per site through one central edge. The longer chain
    // also exhausts the compact solver's sparse overflow budget.
    for (int w : {8, 256}) {
        const std::vector<uint8_t> valid(w, 1);
        std::vector<float> costs(2 * w);
        for (int i = 0; i < w; ++i) {
            costs[2 * i] = i < w / 2 ? -3.f : 3.f;
            costs[2 * i + 1] = -costs[2 * i];
        }
        const auto solve = [&]() {
            return solveOptimalSurfaceGrid(1, w, 2, costs.data(), valid.data(), opts);
        };
        CHECK(solve() == std::vector<int32_t>(w, 0));
        costs[0] += 0.0001f;
        CHECK(solve() == std::vector<int32_t>(w, 1));
    }
}

TEST_CASE("A seam conflicting with a later pin is retried without losing the global constraint")
{
    constexpr int H = 4, W = 6, K = 5;
    std::vector<float> costs(H * W * K, 0.0f);
    for (int i = 0; i < H * W; ++i) {
        costs[i * K] = -1.0f;
    }
    std::vector<uint8_t> valid(H * W, 1);
    std::vector<int32_t> pins(H * W, -1);
    pins[2] = 4;
    GridSolveOptions opts;
    opts.max_step_delta = 1;
    opts.smooth_weight = 0.08f;
    opts.tile_size = 2;
    opts.tile_overlap = 0;
    const std::vector<std::pair<int, int>> components{{0, 3}, {3, 6}};
    valid[W + 2] = 0;
    const auto solve = [&]() {
        return solveOptimalSurfaceGrid(H, W, K, costs.data(), valid.data(), opts, pins.data(), components);
    };

    // The first tile prefers zero. Its right seam cannot be adjacent to
    // label four in the next tile. The component boundary isolates column 3.
    const std::vector<int32_t> expected{
        2, 3,  4, 0, 0, 0,
        1, 2, -1, 0, 0, 0,
        0, 1,  0, 0, 0, 0,
        0, 0,  0, 0, 0, 0};
    CHECK(solve() == expected);

    // Clamp a halo to the remaining extent before adding it. A positive
    // overlap up to INT_MAX must have the same effect as the full extent.
    opts.tile_overlap = std::max(H, W);
    const auto full = solve();
    opts.tile_overlap = std::numeric_limits<int>::max();
    CHECK(solve() == full);
    opts.tile_overlap = 0;

    // Invalid unary costs must still fail, even at a pinned vertex.
    costs[2 * K] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(solve(), std::invalid_argument);
}

TEST_CASE("Unit tiles respect strided costs, split columns and global pins")
{
    constexpr int H = 2, W = 5, K = 2;
    const std::vector<int32_t> preferred{1, 0, 0, 0, 1, 0, 1, 1, 0, 0};
    std::vector<float> costs;
    for (auto k : preferred) {
        costs.push_back(static_cast<float>(k));
        costs.push_back(static_cast<float>(1 - k));
    }
    const std::vector<uint8_t> valid(H * W, 1);
    std::vector<int32_t> pins(H * W, -1);
    GridSolveOptions opts;
    opts.tile_size = 1;
    opts.tile_overlap = 0;
    opts.smooth_weight = 0;
    opts.max_step_delta = 1;
    const auto solve = [&]() {
        return solveOptimalSurfaceGrid(H, W, K, costs.data(), valid.data(), opts, pins.data(), {{0, 2}, {2, 5}});
    };
    CHECK(solve() == preferred);
    opts.max_step_delta = 0;
    const std::vector<int32_t> split{1, 1, 0, 0, 0, 1, 1, 0, 0, 0};
    CHECK(solve() == split);
    pins.back() = 1;
    CHECK(solve() == std::vector<int32_t>(H * W, 1));
}

TEST_CASE("Disjoint free label intervals preserve the smallest tied optimum")
{
    const float costs[4 * 6] = {};
    const uint8_t valid[] = {1, 1, 1, 1};
    const int32_t pins[] = {0, -1, -1, 5};
    GridSolveOptions opts;
    opts.tile_size = 0;
    opts.max_step_delta = 2;
    opts.smooth_weight = 0.25f;
    // The free intervals are [1,2] and [3,4]. Every feasible path has total variation 5.
    const std::vector<int32_t> expected{0, 1, 3, 5};
    CHECK(solveOptimalSurfaceGrid(1, 4, 6, costs, valid, opts, pins) == expected);
}

TEST_CASE("Ties and masked costs agree across the sparse cut threshold")
{
    GridSolveOptions opts;
    opts.tile_size = 0;
    opts.max_step_delta = 1;
    opts.smooth_weight = 1.0f;
    // With two valid cells, width 16 reaches the compact density threshold and 17 falls below it.
    for (int width : {16, 17}) {
        std::vector<float> costs(2 * width, std::numeric_limits<float>::quiet_NaN());
        std::vector<uint8_t> valid(width, 0);
        std::vector<int32_t> pins(width, 99);
        valid[0] = valid[1] = 1;
        pins[0] = pins[1] = -1;
        costs[0] = costs[3] = 0;
        costs[1] = costs[2] = 1;
        // 00, 01 and 11 all cost one.
        std::vector<int32_t> expected(width, -1);
        expected[0] = expected[1] = 0;
        CHECK(solveOptimalSurfaceGrid(1, width, 2, costs.data(), valid.data(), opts, pins.data()) == expected);
    }
}

TEST_CASE("Half-unit fixed-point unary costs round away from zero")
{
    // 0.03125 is exactly representable and scales to 312.5.
    const float positive[] = {0.03125f, 0.0312f};
    const float negative[] = {-0.0312f, -0.03125f};
    const uint8_t valid[] = {1};
    const std::vector<int32_t> expected{1};
    CHECK(solveOptimalSurfaceGrid(1, 1, 2, positive, valid) == expected);
    CHECK(solveOptimalSurfaceGrid(1, 1, 2, negative, valid) == expected);
}

TEST_CASE("Zero-step seam repair propagates a late pin across unit tiles")
{
    const float costs[] = {0, 1, 1, 0, 1, 1, 0, 1, 1};
    const uint8_t valid[] = {1, 1, 1};
    const int32_t pins[] = {-1, -1, 2};
    GridSolveOptions opts;
    opts.tile_size = 1;
    opts.tile_overlap = 0;
    opts.smooth_weight = 0;
    const std::vector<int32_t> expected{2, 2, 2};
    for (int delta : {0, std::numeric_limits<int>::min()}) {
        opts.max_step_delta = delta;
        CHECK(solveOptimalSurfaceGrid(1, 3, 3, costs, valid, opts, pins) == expected);
    }
}

TEST_CASE("2. Multi-sheet trap: stays locked on true sheet across hole while greedy jumps")
{
    constexpr int H = 20;
    constexpr int W = 20;
    constexpr int K = 21;  // t in [-10, +10], step = 1, k0 = 10
    constexpr int k_true = 14;       // t = +4
    constexpr int k_distractor = 4;  // t = -6

    std::vector<float> costs(static_cast<std::size_t>(H) * W * K, 0.0f);
    std::vector<uint8_t> valid(static_cast<std::size_t>(H) * W, 1);

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const bool in_hole = (r >= 7 && r < 13 && c >= 7 && c < 13);
            const std::size_t idx = static_cast<std::size_t>(r) * W + c;
            for (int k = 0; k < K; ++k) {
                const float t = float(k - 10);
                float sig = 0.0f;
                if (!in_hole) {
                    sig = std::max(sig, 0.85f * std::exp(-0.5f * (t - 4.0f) * (t - 4.0f)));
                }
                // Brighter distractor adjacent sheet at t = -6 everywhere (including inside the hole).
                const float distractor = (in_hole ? 1.00f : 0.70f) * std::exp(-0.5f * (t + 6.0f) * (t + 6.0f));
                sig = std::max(sig, distractor);
                costs[idx * K + k] = -sig + 0.05f * (t / 10.0f) * (t / 10.0f);
            }
        }
    }

    // Greedy argmin baseline jumps onto t = -6 inside the 6x6 hole -> |dk| = 10 cliff.
    GridSolveOptions greedy_opts;
    greedy_opts.greedy_baseline = true;
    const auto greedy = solveOptimalSurfaceGrid(H, W, K, costs.data(), valid.data(), greedy_opts);

    int greedy_jumps = 0;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * W + c;
            if (c + 1 < W && std::abs(greedy[idx] - greedy[idx + 1]) > 2) {
                ++greedy_jumps;
            }
            if (r + 1 < H && std::abs(greedy[idx] - greedy[idx + W]) > 2) {
                ++greedy_jumps;
            }
        }
    }
    CHECK(greedy[10 * W + 10] == k_distractor);
    CHECK(greedy_jumps > 0);

    // Graph-cut stays locked on t = +4 across the hole with 0 jumps and MAE < 0.1.
    GridSolveOptions gc_opts;
    gc_opts.max_step_delta = 1;
    gc_opts.smooth_weight = 0.12f;
    gc_opts.tile_size = 0;
    const auto snapped = solveOptimalSurfaceGrid(H, W, K, costs.data(), valid.data(), gc_opts);

    int gc_jumps = 0;
    double abs_err = 0.0;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * W + c;
            abs_err += std::abs(snapped[idx] - k_true);
            if (c + 1 < W && std::abs(snapped[idx] - snapped[idx + 1]) > 1) {
                ++gc_jumps;
            }
            if (r + 1 < H && std::abs(snapped[idx] - snapped[idx + W]) > 1) {
                ++gc_jumps;
            }
        }
    }
    const double mae = abs_err / double(H * W);
    CHECK(gc_jumps == 0);
    CHECK(mae < 0.1);
}

TEST_CASE("3. Hard Lipschitz invariant on adversarial random costs (global and tiled)")
{
    constexpr int H = 40;
    constexpr int W = 40;
    constexpr int K = 11;
    constexpr int delta = 1;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> costs(static_cast<std::size_t>(H) * W * K);
    for (float& c : costs) {
        c = dist(rng);
    }
    std::vector<uint8_t> valid(static_cast<std::size_t>(H) * W, 1);
    // Punch an irregular hole across a tile seam to stress seam consistency.
    for (int r = 14; r < 22; ++r) {
        for (int c = 14; c < 18; ++c) {
            valid[static_cast<std::size_t>(r) * W + c] = 0;
        }
    }

    for (int tile_size : {0, 16}) {
        GridSolveOptions opts;
        opts.max_step_delta = delta;
        opts.smooth_weight = 0.05f;
        opts.tile_size = tile_size;
        opts.tile_overlap = 6;

        const auto solved = solveOptimalSurfaceGrid(H, W, K, costs.data(), valid.data(), opts);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * W + c;
                if (!valid[idx]) {
                    CHECK(solved[idx] == -1);
                    continue;
                }
                if (c + 1 < W && valid[idx + 1]) {
                    CHECK(std::abs(solved[idx] - solved[idx + 1]) <= delta);
                }
                if (r + 1 < H && valid[idx + W]) {
                    CHECK(std::abs(solved[idx] - solved[idx + W]) <= delta);
                }
            }
        }
    }

    SUBCASE("Tiled U-shaped hole seam cliff > 2*delta is repaired to exact delta-Lipschitz")
    {
        // Tile 0 (cols 0..15) is split into two disconnected halves by an invalid row r = 10,
        // driving top half to k = 0 and bottom half to k = 10. Tile 1 (cols 16..31) bridges
        // across r = 10 with all rows valid and prefers k = 10, creating an infeasible seam pin
        // set (|10 - 0| = 10 > 2*delta) that exercises the unpinned fallback + enforceLipschitz.
        constexpr int UH = 21;
        constexpr int UW = 32;
        constexpr int UK = 11;
        constexpr int udelta = 1;

        std::vector<uint8_t> uvalid(static_cast<std::size_t>(UH) * UW, 1);
        for (int c = 0; c < 16; ++c) {
            uvalid[static_cast<std::size_t>(10) * UW + c] = 0;
        }
        std::vector<float> ucosts(static_cast<std::size_t>(UH) * UW * UK, 0.0f);
        for (int r = 0; r < UH; ++r) {
            for (int c = 0; c < UW; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * UW + c;
                const int target = (c < 16 && r < 10) ? 0 : 10;
                for (int k = 0; k < UK; ++k) {
                    ucosts[idx * UK + k] = (k == target) ? -1.0f : 0.0f;
                }
            }
        }

        GridSolveOptions uopts;
        uopts.max_step_delta = udelta;
        uopts.smooth_weight = 0.02f;
        uopts.tile_size = 16;
        uopts.tile_overlap = 2;

        const auto usolved = solveOptimalSurfaceGrid(UH, UW, UK, ucosts.data(), uvalid.data(), uopts);
        int max_step = 0;
        for (int r = 0; r < UH; ++r) {
            for (int c = 0; c < UW; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * UW + c;
                if (!uvalid[idx]) {
                    CHECK(usolved[idx] == -1);
                    continue;
                }
                CHECK(usolved[idx] >= 0);
                CHECK(usolved[idx] < UK);
                if (c + 1 < UW && uvalid[idx + 1]) {
                    max_step = std::max(max_step, std::abs(usolved[idx] - usolved[idx + 1]));
                }
                if (r + 1 < UH && uvalid[idx + UW]) {
                    max_step = std::max(max_step, std::abs(usolved[idx] - usolved[idx + UW]));
                }
            }
        }
        CHECK(max_step <= udelta);
    }
}

TEST_CASE("4. Sub-voxel parabolic recovery of Gaussian ridge at t = +2.35")
{
    TempDir tmp("subvoxel");
    constexpr int Z = 32;
    constexpr int Y = 32;
    constexpr int X = 32;
    constexpr float z_init = 15.0f;
    constexpr float true_shift = 2.35f;
    constexpr float z_true = z_init + true_shift;

    std::vector<uint8_t> vol(static_cast<std::size_t>(Z) * Y * X, 0);
    for (int z = 0; z < Z; ++z) {
        const float d = float(z) - z_true;
        const float val = 250.0f * std::exp(-0.5f * (d * d) / (1.2f * 1.2f));
        const uint8_t u = static_cast<uint8_t>(std::clamp(std::lround(val), 0l, 255l));
        for (int y = 0; y < Y; ++y) {
            for (int x = 0; x < X; ++x) {
                vol[(static_cast<std::size_t>(z) * Y + y) * X + x] = u;
            }
        }
    }

    auto opened = createSyntheticZarr(tmp.path / "vol.zarr", Z, Y, X, vol);
    QuadSurface surf = makeFlatSurface(10, 10, z_init, 8.0f, 8.0f);

    SnapOptions opts;
    opts.mode = SnapMode::Prediction;
    opts.search_radius = 8.0f;
    opts.step = 1.0f;
    opts.anchor_weight = 0.0f;
    opts.smooth_weight = 0.05f;
    opts.subvoxel = true;

    cv::Mat_<float> shifts;
    const SnapReport report = snapSurface(surf, opened, {}, opts, nullptr, &shifts);

    CHECK(report.valid_vertices == 100);
    CHECK(report.snapped_vertices == 100);
    CHECK(report.after_mean_signal > report.before_mean_signal);

    // Check recovered Z positions match z_true within 0.05 voxels.
    const auto* pts = surf.rawPointsPtr();
    double max_err = 0.0;
    for (int r = 0; r < pts->rows; ++r) {
        for (int c = 0; c < pts->cols; ++c) {
            max_err = std::max(max_err, std::abs(double((*pts)(r, c)[2]) - double(z_true)));
        }
    }
    CHECK(max_err < 0.05);
}

TEST_CASE("5. Edge cases: invalid vertices, disconnected components, flipped normals, NaN, radius=0, pinned, determinism")
{
    TempDir tmp("edge_cases");
    constexpr int Z = 24;
    constexpr int Y = 24;
    constexpr int X = 24;

    std::vector<uint8_t> vol(static_cast<std::size_t>(Z) * Y * X, 0);
    for (int z = 0; z < Z; ++z) {
        const float d = float(z) - 14.0f;
        const uint8_t u = static_cast<uint8_t>(std::lround(240.0f * std::exp(-0.5f * d * d)));
        for (int y = 0; y < Y; ++y) {
            for (int x = 0; x < X; ++x) {
                vol[(static_cast<std::size_t>(z) * Y + y) * X + x] = u;
            }
        }
    }
    auto opened = createSyntheticZarr(tmp.path / "vol.zarr", Z, Y, X, vol);

    SUBCASE("Invalid (-1) vertices, disconnected components, and BFS normal consistency")
    {
        cv::Mat_<cv::Vec3f> pts(8, 10, cv::Vec3f(-1.0f, -1.0f, -1.0f));
        // Component 1: cols 0..3
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 4; ++c) {
                pts(r, c) = cv::Vec3f(4.0f + float(c), 4.0f + float(r), 11.0f);
            }
        }
        // Component 2: cols 6..9 (separated by invalid cols 4..5)
        for (int r = 0; r < 8; ++r) {
            for (int c = 6; c < 10; ++c) {
                pts(r, c) = cv::Vec3f(4.0f + float(c), 4.0f + float(r), 11.0f);
            }
        }
        QuadSurface surf(pts, cv::Vec2f(1.0f, 1.0f));
        const auto nf = computeConsistentNormals(surf);
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 10; ++c) {
                if (c == 4 || c == 5) {
                    CHECK(nf.valid(r, c) == 0);
                } else {
                    CHECK(nf.valid(r, c) == 1);
                    if (c + 1 < 10 && nf.valid(r, c + 1)) {
                        CHECK(nf.normals(r, c).dot(nf.normals(r, c + 1)) >= 0.0f);
                    }
                    if (r + 1 < 8 && nf.valid(r + 1, c)) {
                        CHECK(nf.normals(r, c).dot(nf.normals(r + 1, c)) >= 0.0f);
                    }
                }
            }
        }

        SnapOptions opts;
        opts.search_radius = 6.0f;
        const SnapReport rep = snapSurface(surf, opened, {}, opts);
        CHECK(rep.valid_vertices == 64);
        CHECK(rep.snapped_vertices == 64);
        // Invalid sentinel vertices remain untouched.
        CHECK((*surf.rawPointsPtr())(0, 4)[0] == -1.0f);
        CHECK((*surf.rawPointsPtr())(7, 5)[0] == -1.0f);
    }

    SUBCASE("Out-of-volume / NaN samples stay smoothly anchored at t = 0")
    {
        QuadSurface surf = makeFlatSurface(6, 6, 100.0f, 100.0f, 100.0f);  // completely outside Z=24
        SnapOptions opts;
        opts.search_radius = 5.0f;
        opts.anchor_weight = 0.15f;
        const SnapReport rep = snapSurface(surf, opened, {}, opts);
        CHECK(rep.valid_vertices == 36);
        CHECK(rep.max_abs_shift_voxels == doctest::Approx(0.0).epsilon(1e-5));
    }

    SUBCASE("Subvoxel signal agrees with a fresh sample at the refined coordinates")
    {
        auto surf = makeFlatSurface(6, 6, 13.55f);
        const auto report = snapSurface(surf, opened);
        const auto check = snapSurface(surf, opened, {}, SnapOptions{.search_radius = 0.0f});
        CHECK(report.after_mean_signal == doctest::Approx(check.before_mean_signal));
    }

    SUBCASE("search_radius = 0 produces zero movement")
    {
        QuadSurface surf = makeFlatSurface(6, 6, 11.0f, 6.0f, 6.0f);
        SnapOptions opts;
        opts.search_radius = 0.0f;
        const SnapReport rep = snapSurface(surf, opened, {}, opts);
        CHECK(rep.valid_vertices == 36);
        CHECK(rep.max_abs_shift_voxels == doctest::Approx(0.0));
        CHECK((*surf.rawPointsPtr())(3, 3)[2] == doctest::Approx(11.0f));
    }

    SUBCASE("Pinned mask locks pinned vertices at t = 0")
    {
        QuadSurface surf = makeFlatSurface(8, 8, 11.0f, 6.0f, 6.0f);
        cv::Mat_<uint8_t> pinned(8, 8, uint8_t(0));
        pinned(0, 0) = 1;
        pinned(0, 1) = 1;

        SnapOptions opts;
        opts.search_radius = 6.0f;
        opts.max_step_delta = 1;
        cv::Mat_<float> shifts;
        (void)snapSurface(surf, opened, {}, opts, &pinned, &shifts);

        CHECK(shifts(0, 0) == doctest::Approx(0.0f));
        CHECK(shifts(0, 1) == doctest::Approx(0.0f));
        CHECK((*surf.rawPointsPtr())(0, 0)[2] == doctest::Approx(11.0f));
        // Far away vertices still snap toward z = 14.
        CHECK((*surf.rawPointsPtr())(7, 7)[2] > 13.5f);
    }

    SUBCASE("L2 LevelPlacement (surfaceFramePlacement) aligns level-0 surface with L2 Zarr")
    {
        // 4x downsampled volume: index_L2 = (p_L0 - 1.5) / 4.
        // Put a bright sheet at z_L2 = 5 -> z_L0 = 4 * 5 + 1.5 = 21.5.
        constexpr int LZ = 12, LY = 12, LX = 12;
        std::vector<uint8_t> l2_vol(static_cast<std::size_t>(LZ) * LY * LX, 0);
        for (int z = 0; z < LZ; ++z) {
            const float d = float(z) - 5.0f;
            const uint8_t u = static_cast<uint8_t>(std::lround(250.0f * std::exp(-0.5f * d * d)));
            for (int y = 0; y < LY; ++y) {
                for (int x = 0; x < LX; ++x) {
                    l2_vol[(static_cast<std::size_t>(z) * LY + y) * LX + x] = u;
                }
            }
        }
        auto l2_opened = createSyntheticZarr(tmp.path / "vol_l2.zarr", LZ, LY, LX, l2_vol);
        // Start flat surface at z_L0 = 17.5 (4 voxels below z_L0 = 21.5).
        QuadSurface surf = makeFlatSurface(6, 6, 17.5f, 16.0f, 16.0f);
        SnapOptions opts;
        opts.search_radius = 8.0f;
        opts.anchor_weight = 0.0f;
        opts.signal_sigma = 0.0f;
        const auto working = vc::snap::surfaceFramePlacement(2);
        const SnapReport rep = snapSurface(surf, l2_opened, working, opts);
        CHECK(rep.after_mean_signal > 0.90);
        CHECK((*surf.rawPointsPtr())(3, 3)[2] == doctest::Approx(21.5f).epsilon(0.15));
    }

    SUBCASE("CtPeak and CtRecto modes snap to raw intensity peak and positive gradient edge")
    {
        // Step edge from air (20) for z < 14 to bright papyrus (220) for z >= 14.
        std::vector<uint8_t> ct_vol(static_cast<std::size_t>(Z) * Y * X, 20);
        for (int z = 14; z < Z; ++z) {
            for (int y = 0; y < Y; ++y) {
                for (int x = 0; x < X; ++x) {
                    ct_vol[(static_cast<std::size_t>(z) * Y + y) * X + x] = (z == 16) ? 250 : 210;
                }
            }
        }
        auto ct_opened = createSyntheticZarr(tmp.path / "vol_ct.zarr", Z, Y, X, ct_vol);

        QuadSurface s_peak = makeFlatSurface(6, 6, 12.0f, 6.0f, 6.0f);
        SnapOptions opts_peak;
        opts_peak.mode = SnapMode::CtPeak;
        opts_peak.search_radius = 6.0f;
        opts_peak.signal_sigma = 0.0f;
        const SnapReport rep_peak = snapSurface(s_peak, ct_opened, {}, opts_peak);
        CHECK(rep_peak.after_mean_signal > rep_peak.before_mean_signal);
        CHECK((*s_peak.rawPointsPtr())(3, 3)[2] >= 15.0f);

        QuadSurface s_recto = makeFlatSurface(6, 6, 12.0f, 6.0f, 6.0f);
        SnapOptions opts_recto;
        opts_recto.mode = SnapMode::CtRecto;
        opts_recto.search_radius = 6.0f;
        opts_recto.signal_sigma = 0.0f;
        const SnapReport rep_recto = snapSurface(s_recto, ct_opened, {}, opts_recto);
        CHECK(rep_recto.after_mean_signal > rep_recto.before_mean_signal);
        CHECK((*s_recto.rawPointsPtr())(3, 3)[2] == doctest::Approx(14.0f).epsilon(1.1));
    }

    SUBCASE("Determinism: two runs produce byte-identical x/y/z.tif")
    {
        QuadSurface s1 = makeFlatSurface(8, 8, 11.0f, 6.0f, 6.0f);
        QuadSurface s2 = makeFlatSurface(8, 8, 11.0f, 6.0f, 6.0f);
        SnapOptions opts;
        opts.search_radius = 6.0f;
        (void)snapSurface(s1, opened, {}, opts);
        (void)snapSurface(s2, opened, {}, opts);

        const auto out1 = tmp.path / "out1.tifxyz";
        const auto out2 = tmp.path / "out2.tifxyz";
        s1.saveAsNew(out1, true);
        s2.saveAsNew(out2, true);

        CHECK(readBytes(out1 / "x.tif") == readBytes(out2 / "x.tif"));
        CHECK(readBytes(out1 / "y.tif") == readBytes(out2 / "y.tif"));
        CHECK(readBytes(out1 / "z.tif") == readBytes(out2 / "z.tif"));
    }
}

TEST_CASE("A long zero-step path can carry flow without recursion")
{
    constexpr int width = 120000;
    std::vector<uint8_t> valid(width, 1);
    std::vector<float> costs(2 * width, 0.0f);
    costs.back() = 0.5f;
    std::vector<int32_t> pins(width, -1);
    pins.front() = 1;
    GridSolveOptions opts;
    opts.max_step_delta = 0;
    opts.smooth_weight = 0;
    opts.tile_size = 0;
    const auto out = vc::snap::solveOptimalSurfaceGrid(
        1, width, 2, costs.data(), valid.data(), opts, pins.data());
    CHECK(out == std::vector<int32_t>(width, 1));
}

TEST_CASE("A certified update discards disjoint changes induced by the artificial boundary")
{
    // One sparse row, with the first four pixels valid. The local 3-vertex
    // solve may change the right endpoint, even though the full solve cannot.
    constexpr int w = 33;
    std::vector<uint8_t> valid(w, 0);
    std::fill_n(valid.begin(), 4, 1);
    for (int initial : {0, 1}) {
        std::vector<float> costs(w * 2, 0.0f);
        if (initial == 1) {
            for (int i = 0; i < 4; ++i) costs[2*i] = 1;
        }
        vc::snap::SurfaceGridSession s(1, w, 2, costs, valid, {}, 1, 0);
        const auto info = s.addPin(0, 0, 1 - initial, 2, 1);
        CHECK_FALSE(info.usedFullGrid);
        CHECK(info.solves == 1);
        CHECK(info.lastArea == 3);
        CHECK(info.changed == 1);
        std::vector<int32_t> expected(w, -1);
        std::fill_n(expected.begin(), 4, initial);
        expected[0] = 1 - initial;
        CHECK(s.labels() == expected);
    }
}

TEST_CASE("An inconclusive crop grows or returns to the full graph")
{
    constexpr int w = 9;
    vc::snap::SurfaceGridSession s(1, w, 2, std::vector<float>(2*w, 0.0f),
                                   std::vector<uint8_t>(w, 1));
    CHECK(s.labels() == std::vector<int32_t>(w, 0));
    const auto info = s.addPin(0, 0, 1, 1, 2);
    CHECK(info.usedFullGrid);
    CHECK(info.solves == 3);
    CHECK(info.changed == w);
    CHECK(s.labels() == std::vector<int32_t>(w, 1));
    CHECK(s.addPin(0, 5, 1).solves == 0);
    CHECK(s.pins()[5] == 1);
    CHECK_THROWS_AS(s.addPin(0, 5, 0), std::invalid_argument);
    CHECK(s.pins()[5] == 1);
}

TEST_CASE("A guide follows valid paths and never crosses a mask gap")
{
    const std::vector<uint8_t> valid{1,0,1, 1,0,1, 1,1,1};
    std::vector<int32_t> pins(9, -1);
    pins[2] = 0;
    vc::snap::SurfaceGridSession s(3, 3, 7, std::vector<float>(9*7, 0), valid, pins);
    s.addPin(0, 0, 6, 1);
    const std::vector<int32_t> expected{6,-1,0, 5,-1,1, 4,3,2};
    CHECK(s.labels() == expected);
    CHECK_THROWS_AS(s.addPin(1, 1, 0), std::invalid_argument);
    CHECK(s.labels() == expected);
}

TEST_CASE("Failed updates leave labels and pins untouched")
{
    std::vector<int32_t> pins(5, -1);
    pins.back() = 0;
    vc::snap::SurfaceGridSession s(1, 5, 2, std::vector<float>(10, 0.0f),
                                   std::vector<uint8_t>(5, 1), pins, 0);
    const auto before = s.labels();
    CHECK_THROWS_AS(s.addPin(0, 0, 1, 1, 1), std::invalid_argument);
    CHECK_THROWS_AS(s.addPin(0, 0, 1, 1, 0), std::invalid_argument);
    CHECK_THROWS_AS(s.addPin(1, 0, 1), std::invalid_argument);
    CHECK_THROWS_AS(s.addPin(0, 3, 2), std::invalid_argument);
    CHECK(s.labels() == before);
    CHECK(s.pins() == pins);
}

TEST_CASE("Successive local pins equal repeated global minimization")
{
    constexpr int h = 13, w = 15, k = 5;
    std::vector<float> costs(h*w*k, 1);
    for (int i = 0; i < h*w; ++i) costs[i*k+2] = 0;
    std::vector<uint8_t> valid(h*w, 1);
    vc::snap::SurfaceGridSession s(h, w, k, costs, valid);
    GridSolveOptions opts;
    opts.tile_size = 0;
    for (const auto& [i,t] : std::vector<std::pair<int,int>>{
             {6*w+7,4}, {1*w+1,0}, {8*w+12,1}, {2*w+9,3}}) {
        const auto edit = s.addPin(i/w, i%w, t, 4);
        if (i == 6*w + 7) CHECK_FALSE(edit.usedFullGrid);
        CHECK(s.labels() == vc::snap::solveOptimalSurfaceGrid(
            h, w, k, costs.data(), valid.data(), opts, s.pins().data()));
    }
}

TEST_CASE("A base-valued guide matters after neighboring patches merge")
{
    const std::vector<float> costs{
        0,.0003f, 0,.0003f, .0001f,0, .0003f,0, .0003f,0, .0003f,0
    };
    vc::snap::SurfaceGuideCache s(1, 6, 2, costs, std::vector<uint8_t>(6, 1), {}, 1, .0001f, 3);
    const auto check = [&](const std::vector<int32_t>& expected) {
        CHECK(s.labels() == expected);
    };
    check({0,0,1,1,1,1});
    s.setPin(0, 0, 1);
    check({1,0,1,1,1,1});
    CHECK(s.setPin(0, 2, 1).solves == 0);
    CHECK(s.pin(0, 2) == 1);
    s.setPin(0, 5, 0);
    check({1,0,1,1,1,0});
    s.setPin(0, 3, 0);
    check({1,0,1,0,1,0});
    s.erasePin(0, 2);
    check({1,0,0,0,1,0});
    CHECK(s.pin(0, 2) == -1);
    s.reset();
    CHECK(s.labels() == s.baseLabels());
    CHECK(s.pin(0, 0) == -1);
}

TEST_CASE("Preview, replace and erase agree with the corresponding global solve")
{
    constexpr int h = 17, w = 29, k = 7;
    std::vector<float> costs(h*w*k);
    std::mt19937 rng(31);
    for (auto& f : costs) f = static_cast<float>(rng()%11)/32.0f;
    std::vector<uint8_t> good(h*w, 1);
    for (int row = 2; row < 14; ++row) good[row*w+14] = 0;
    std::vector<int32_t> fixed(h*w, -1);
    fixed.front() = fixed.back() = 3;
    vc::snap::SurfaceGuideCache s(h, w, k, costs, good, fixed, 1, .08f, 4);
    GridSolveOptions opts;
    opts.tile_size = 0;
    const auto reference = [&](const std::vector<int32_t>& pins) {
        return vc::snap::solveOptimalSurfaceGrid(
            h, w, k, costs.data(), good.data(), opts, pins.data());
    };
    REQUIRE(s.baseLabels() == reference(fixed));
    auto pins = fixed;
    for (const auto& [i,t] : std::vector<std::pair<int,int>>{
             {5*w+6,6}, {9*w+22,0}, {8*w+6,4}, {5*w+6,1},
             {8*w+6,-1}, {9*w+22,4}, {5*w+6,-1}, {9*w+22,-1}}) {
        const auto before = s.labels();
        if (t >= 0) {
            auto preview = fixed;
            preview[i] = t;
            const auto one = s.previewFromBase(i/w, i%w, t);
            CHECK(one.labels == reference(preview));
            CHECK(s.labels() == before);
            CHECK(s.pin(i/w, i%w) == pins[i]);
        }
        const auto stats = t < 0 ? s.erasePin(i/w, i%w) : s.setPin(i/w, i%w, t);
        pins[i] = t;
        CHECK(s.labels() == reference(pins));
        CHECK(s.pin(i/w, i%w) == t);
        int changed = 0;
        for (int j = 0; j < h*w; ++j) changed += s.labels()[j] != before[j];
        CHECK(stats.changed == changed);
    }
    CHECK(s.labels() == s.baseLabels());
}

TEST_CASE("A rejected guide transaction preserves the previous certificate")
{
    std::vector<int32_t> pins(18, -1);
    pins[0] = 0;
    std::vector<uint8_t> mask(18, 1);
    mask[5] = 0;
    vc::snap::SurfaceGuideCache s(1, 18, 3, std::vector<float>(54, 0), mask, pins, 0, 0, 3);
    s.setPin(0, 6, 1);
    const auto copy = s.labels();
    CHECK_THROWS_AS(s.setPin(0, 9, 2), std::invalid_argument);
    CHECK_THROWS_AS(s.setPin(0, 3, 1), std::invalid_argument);
    CHECK_THROWS_AS(s.previewFromBase(0, 5, 1), std::invalid_argument);
    CHECK_THROWS_AS(s.erasePin(0, 0), std::invalid_argument);
    CHECK_THROWS_AS(s.setPin(0, 6, -1), std::invalid_argument);
    CHECK(s.labels() == copy);
    CHECK(s.pin(0, 6) == 1);
    CHECK(s.pin(0, 9) == -1);
    s.erasePin(0, 6);
    CHECK(s.labels() == s.baseLabels());
    CHECK(s.labels()[5] == -1);
}

TEST_CASE("Zero-step ties can require the full chart")
{
    constexpr int width = 129;
    std::vector<float> costs(2 * width, 0);
    costs.reserve(costs.size() + 16);
    const auto reserved = costs.capacity() * sizeof(float);
    vc::snap::SurfaceGuideCache s(1, width, 2, std::move(costs),
                                  std::vector<uint8_t>(width, 1), {}, 0, 0, 1);
    CHECK(s.costBytes() == reserved);
    CHECK(s.baseLabels() == std::vector<int32_t>(width, 0));
    const auto preview = s.previewFromBase(0, 64, 1);
    CHECK(preview.labels == std::vector<int32_t>(width, 1));
    CHECK(preview.report.usedFullGrid);
    const auto stats = s.setPin(0, 64, 1);
    CHECK(stats.changed == width);
    CHECK(stats.usedFullGrid);
    CHECK(s.labels() == preview.labels);
    CHECK(s.erasePin(0, 64).changed == width);
    CHECK(s.labels() == s.baseLabels());
}


namespace {

void checkSnapMatrixBytes(const cv::Mat& a, const cv::Mat& b)
{
    REQUIRE(a.type() == b.type());
    REQUIRE(a.rows == b.rows);
    REQUIRE(a.cols == b.cols);
    for (int r = 0; r < a.rows; ++r) {
        CAPTURE(r);
        CHECK(std::equal(a.ptr(r), a.ptr(r) + a.cols * a.elemSize(), b.ptr(r)));
    }
}

SnapReport comparePredictionTiles(
    const cv::Mat_<cv::Vec3f>& points,
    const vcr::zarr::OpenedArray& volume,
    const cv::Mat_<uint8_t>& pins,
    SnapOptions options,
    const std::vector<std::pair<int, int>>& components = {})
{
    QuadSurface reference(points.clone(), cv::Vec2f(1.0f, 1.0f));
    QuadSurface streamed(points.clone(), cv::Vec2f(1.0f, 1.0f));
    reference.setComponents(components);
    streamed.setComponents(components);
    cv::Mat_<float> expected, actual;
    auto a = snapSurface(reference, volume, {}, options, &pins, &expected);
    auto b = snapSurfaceStreamed(streamed, volume, {}, options, &pins, &actual);
    a.elapsed_seconds = b.elapsed_seconds = 0.0;
    CHECK(nlohmann::json::to_cbor(a.toJson()) == nlohmann::json::to_cbor(b.toJson()));
    checkSnapMatrixBytes(expected, actual);
    checkSnapMatrixBytes(*reference.rawPointsPtr(), *streamed.rawPointsPtr());
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            if (!pins(r, c) && points(r, c)[2] > 0.0f)
                continue;
            CHECK(actual(r, c) == 0.0f);
            for (int i = 0; i < 3; ++i)
                CHECK((*streamed.rawPointsPtr())(r, c)[i] == points(r, c)[i]);
        }
    }
    return b;
}

}  // namespace

TEST_CASE("Streamed prediction preserves split columns, holes, pins and partial edge tiles")
{
    TempDir tmp("stream_tiles");
    constexpr int Z = 24, Y = 18, X = 24, H = 11, W = 17;
    std::vector<uint8_t> data(Z * Y * X);
    for (int z = 0; z < Z; ++z) {
        for (int y = 0; y < Y; ++y) {
            for (int x = 0; x < X; ++x) {
                const double d = z - (x < 10 ? 9.35 : 14.15) - 0.07 * (y % 4);
                data[(z * Y + y) * X + x] = static_cast<uint8_t>(std::lround(250 * std::exp(-0.5 * d * d)));
            }
        }
    }
    auto volume = createSyntheticZarr(tmp.path / "ridge.zarr", Z, Y, X, data);
    auto surface = makeFlatSurface(H, W, 12.25f, 2.25f, 2.5f);
    auto& p = *surface.rawPointsPtr();
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            p(r, c)[2] += 0.03f * r + 0.04f * c;
    p(3, 4) = p(4, 5) = p(10, 14) = cv::Vec3f(-1, -1, -1);

    // Noncontiguous input mask. One pin is on a hole and another is on the final 3-by-1 tile.
    cv::Mat_<uint8_t> storage(H, W + 2, uint8_t(0));
    cv::Mat_<uint8_t> pins = storage.colRange(1, W + 1);
    pins(0, 0) = pins(3, 4) = pins(4, 11) = pins(H - 1, W - 1) = 1;
    SnapOptions opts;
    opts.tile_size = 4;
    opts.tile_overlap = 2;
    opts.search_radius = 4.5f;
    opts.step = 0.75f;
    for (int order : {0, 1}) {
        for (bool refine : {false, true}) {
            CAPTURE(order);
            CAPTURE(refine);
            opts.sample_order = order;
            opts.subvoxel = refine;
            const auto report = comparePredictionTiles(p, volume, pins, opts, {{0, 8}, {8, W}});
            CHECK(report.max_abs_shift_voxels > 0.0);
            CHECK(report.valid_vertices == H * W - 3);
        }
    }
    opts.search_radius = 0.0f;
    CHECK(comparePredictionTiles(p, volume, pins, opts).max_abs_shift_voxels == 0.0);
    opts.search_radius = 4.5f;
    opts.tile_size = 32;
    CHECK(comparePredictionTiles(p, volume, pins, opts).max_abs_shift_voxels > 0.0);
    opts.tile_size = 2;
    cv::Mat_<cv::Vec3f> sparse(H, W, cv::Vec3f(-1, -1, -1));
    for (int r = 6; r < 8; ++r)
        for (int c = 5; c < 7; ++c)
            sparse(r, c) = p(r, c);
    pins(6, 6) = 1;
    CHECK(comparePredictionTiles(sparse, volume, pins, opts).valid_vertices == 4);
    opts.search_radius = 0.0f;
    CHECK(comparePredictionTiles(sparse, volume, pins, opts).valid_vertices == 4);
    opts.search_radius = 4.5f;
    // Cross the valid-count threshold, leaving entire tiles empty even with a halo.
    sparse(6, 7) = p(6, 7);
    sparse(7, 7) = p(7, 7);
    CHECK(comparePredictionTiles(sparse, volume, pins, opts).valid_vertices == 6);
}

TEST_CASE("Streamed prediction refines the repaired layer after a late seam conflict")
{
    TempDir tmp("stream_repair");
    constexpr int N = 16, H = 5, W = 10;
    std::vector<uint8_t> data(N * N * N);
    for (int i = 0; i < N * N; ++i) {
        data[9 * N * N + i] = 90;
        data[10 * N * N + i] = 200;
        data[11 * N * N + i] = 130;
        data[13 * N * N + i] = 255;
    }
    auto volume = createSyntheticZarr(tmp.path / "peaks.zarr", N, N, N, data);
    auto surface = makeFlatSurface(H, W, 10.0f, 2.0f, 2.0f);
    cv::Mat_<uint8_t> pins(H, W, uint8_t(0));
    pins(H - 1, W - 1) = 1;
    SnapOptions opts;
    opts.tile_size = 2;
    opts.tile_overlap = 0;
    opts.max_step_delta = 0;
    opts.search_radius = 4.0f;
    opts.signal_sigma = opts.anchor_weight = 0.0f;
    // The early tiles prefer Z=13. The final pin forces Z=10, where the peak is asymmetric.
    const auto report = comparePredictionTiles(*surface.rawPointsPtr(), volume, pins, opts);
    CHECK(report.max_neighbor_step_layers == 0);
    CHECK(report.max_abs_shift_voxels == doctest::Approx(1.0 / 9.0));
}

TEST_CASE("Streamed prediction leaves earlier tiles untouched when a late vertex is invalid")
{
    TempDir tmp("stream_atomic");
    constexpr int N = 16;
    std::vector<uint8_t> data(N * N * N);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x)
            data[((x < 10 ? 8 : 4) * N + y) * N + x] = 255;
    auto volume = createSyntheticZarr(tmp.path / "edge.zarr", N, N, N, data);
    vcr::zarr::LevelPlacement placement;
    placement.offset[0] = 4.0;  // Rightmost tile chooses surface Z=0, which cannot be reloaded.
    SnapOptions opts;
    opts.tile_size = 4;
    opts.tile_overlap = 0;
    opts.search_radius = 3.0f;
    opts.max_step_delta = 4;
    opts.signal_sigma = opts.anchor_weight = opts.smooth_weight = 0.0f;
    opts.subvoxel = false;
    for (bool stream : {false, true}) {
        auto surface = makeFlatSurface(5, 10, 3.0f, 2.0f, 2.0f);
        const auto initial = surface.rawPointsPtr()->clone();
        cv::Mat_<float> shifts(1, 1, 17.0f);
        if (stream) {
            CHECK_THROWS_AS(snapSurfaceStreamed(surface, volume, placement, opts, nullptr, &shifts), std::runtime_error);
        } else {
            CHECK_THROWS_AS(snapSurface(surface, volume, placement, opts, nullptr, &shifts), std::runtime_error);
        }
        REQUIRE(shifts.rows == 1);
        REQUIRE(shifts.cols == 1);
        CHECK(shifts(0, 0) == 17.0f);
        checkSnapMatrixBytes(initial, *surface.rawPointsPtr());
    }
}

TEST_CASE("Streamed prediction validates the solve mode before reading or editing a surface")
{
    TempDir tmp("stream_options");
    constexpr int N = 16;
    auto volume = createSyntheticZarr(tmp.path / "test.zarr", N, N, N, std::vector<uint8_t>(N * N * N));
    const auto level = vcr::zarr::gridLevel(volume, {});
    auto surface = makeFlatSurface(6, 6, 7.0f, 2.0f, 2.0f);
    const auto initial = surface.rawPointsPtr()->clone();
    SnapOptions opts;
    opts.tile_size = 0;
    CHECK_THROWS_AS(snapSurfaceStreamed(surface, level, opts), std::invalid_argument);
    opts.tile_size = 2;
    opts.greedy_baseline = true;
    CHECK_THROWS_AS(snapSurfaceStreamed(surface, level, opts), std::invalid_argument);
    opts.greedy_baseline = false;
    for (const auto mode : {SnapMode::CtPeak, SnapMode::CtRecto}) {
        opts.mode = mode;
        CHECK_THROWS_AS(snapSurfaceStreamed(surface, level, opts), std::invalid_argument);
    }
    checkSnapMatrixBytes(initial, *surface.rawPointsPtr());
    opts.mode = SnapMode::Prediction;
    CHECK(snapSurfaceStreamed(surface, level, opts).valid_vertices == 36);
    QuadSurface empty;
    CHECK_THROWS_AS(snapSurfaceStreamed(empty, level, opts), std::invalid_argument);
    CHECK_THROWS_AS(snapSurface(empty, level, opts), std::invalid_argument);
}
