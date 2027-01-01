// Standalone CPU comparison. Requires the same pinned normal.hpp and FP flags as the CLI.
#include "OpposedLattice.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sn = vcr::sheet_normal;
namespace fast = sn::opposed;
using Patch = sn::CpuPatch;
using Point = std::array<float, 4>;

constexpr Point lattice{48.f, 48.f, 48.f, 1.f};
constexpr int N = sn::count, M = N / 2;

static void require(bool test, const char* message, int id, int pass = -1, int site = -1) {
    if (test) return;
    std::fprintf(stderr, "fixture %d pass %d site %d\n", id, pass, site);
    throw std::runtime_error(message);
}

template<bool accelerated>
static Point run(const Patch& p, Point center = lattice) {
    Point result{};
    if constexpr (accelerated) fast::evaluate(p, center.data(), result.data());
    else p.evaluate(center.data(), result.data());
    return result;
}

static bool compare(const Patch& p, Point center, int id) {
    const auto a = run<false>(p, center);
    const auto b = run<true>(p, center);
    require(!std::memcmp(a.data(), b.data(), 4 * sizeof(float)), "output mismatch", id);
    return a[3] > 0;
}

// A prefix comparison catches reordering, even if the final tensor would agree.
static int audit(const Patch& p, int id) {
    require(fast::supported(p, lattice.data()), "accelerator inactive, inspect FP mode", id);
    const float* g = p.gradients.get();
    auto scratch = std::make_unique_for_overwrite<fast::Scratch>();
    fast::divisors(g + 3 * N, p.floor, scratch->divisor);
    const double* table = sn::lattice_weights();
    double normal[3]{}, gap = 0;
    int passes = 0;
    for (int pass = 0; pass < 4; ++pass) {
        ++passes;
        const float* data = pass ? g + 3 * N : g;
        double expected[7]{}, actual[7]{}, production[7]{};
        if (pass) fast::refine(data, normal, *scratch, production);
        for (int i = 0; i < N; ++i) {
            sn::contribution(i, data, lattice.data(), normal, p.floor, pass != 0, expected);
            double w = table[i];
            if (pass) {
                w = scratch->kernel[std::min(i, N - 1 - i)] / scratch->divisor[i];
                double isolated[7]{};
                sn::contribution(i, data, lattice.data(), normal, p.floor, true, isolated);
                require(!std::memcmp(&w, isolated + 6, sizeof(w)), "weight mismatch", id, pass, i);
            }
            fast::add(data, i, w, actual);
            require(!std::memcmp(expected, actual, sizeof(actual)), "prefix mismatch", id, pass, i);
        }
        if (pass)
            require(!std::memcmp(expected, production, sizeof(expected)), "loop mismatch", id, pass);
        if (!sn::principal(expected, normal, gap)) break;
    }
    compare(p, lattice, id);
    return passes;
}

static void physical(Patch& p, int id, std::mt19937& rng) {
    constexpr int W = sn::width;
    std::vector<std::uint8_t> voxels(W * W * W);
    for (int z = 0; z < W; ++z) for (int y = 0; y < W; ++y) for (int x = 0; x < W; ++x) {
        const int u = x + 2 * y - 2 * z - 54;
        const int v = 2 * x - y + z - 108;
        auto& dst = voxels[(z * W + y) * W + x];
        switch (id) {
        case 0: dst = 0; break;
        case 1: dst = std::abs(u) < 4 ? 235 : 4; break;
        case 2: dst = (std::abs(u) < 4 ? 150 : 5) + (std::abs(v) < 5 ? 90 : 0); break;
        case 3: dst = 128 + (rng() & 1); break;
        case 4: dst = rng() & 255; break;
        case 5: dst = (x > 53 && x < 62 && y == 52 && z > 15 && z < 94) ? 127 : 0; break;
        }
    }
    sn::CpuWorkspace{}.prepare(voxels.data(), p);
}

static void asymmetric(Patch& p) {
    float* g = p.gradients.get();
    p.floor = .25f;
    const float d[] = {0.f, -0.f, std::nextafter(p.floor, 0.f), p.floor,
                       std::nextafter(p.floor, 1.f), 1.f, .0625f};
    for (int i = 0; i < N; ++i) {
        g[i] = .25f;
        g[N + i] = .125f;
        g[2 * N + i] = -.0625f;
        g[3 * N + i] = d[i % 7];
        g[4 * N + i] = i > M ? .125f : 0.f;
        g[5 * N + i] = i == M ? -.5f : 0.f;
    }
}

static void near_tie(Patch& p, int ulps) {
    float* g = p.gradients.get();
    p.floor = 1.e-8f;
    std::fill_n(g, 6 * N, 0.f);
    float y = 1.f;
    while (ulps-- > 0) y = std::nextafter(y, 0.f);
    g[M - 1] = g[3 * N + M - 1] = 1.f;
    g[N + M + 1] = g[4 * N + M + 1] = y;
}

// Optional, paired, warm-cache measurement. Preparation and auditing are excluded.
template<bool accelerated>
static std::pair<double, std::uint64_t> measure(const std::vector<Patch>& patches, int shift) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    std::uint64_t check = 0;
    for (int j = 0; j < 20; ++j) {
        Point v = run<accelerated>(patches[1 + (j + shift) % 4]);
        for (float f : v) check = (check * 1099511628211ULL) ^ std::bit_cast<std::uint32_t>(f);
    }
    return {std::chrono::duration<double>(Clock::now() - start).count(), check};
}

static void benchmark(const std::vector<Patch>& p) {
    double reference = 0, candidate = 0;
    for (int r = 0; r < 8; ++r) {
        const auto first = r % 2 ? measure<true>(p, r) : measure<false>(p, r);
        const auto second = r % 2 ? measure<false>(p, r) : measure<true>(p, r);
        require(first.second == second.second, "paired loop differs", r);
        const double a = r % 2 ? second.first : first.first;
        const double b = r % 2 ? first.first : second.first;
        std::printf("round=%d reference_s=%.8f opposed_s=%.8f\n", r, a, b);
        reference += a;
        candidate += b;
    }
    std::printf("160 prepared evaluations per arm, reference_s=%.8f opposed_s=%.8f ratio=%.4f\n",
                reference, candidate, reference / candidate);
}

int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--bench"))
        throw std::runtime_error("usage: check [--bench]");
    std::mt19937 rng(1827041);
    std::vector<Patch> p(7);
    int passes = 0, nvalid = 0;
    for (int j = 0; j < 7; ++j) {
        if (j < 6) physical(p[j], j, rng);
        else asymmetric(p[j]);
        passes += audit(p[j], j);
        nvalid += compare(p[j], lattice, j);
        for (const Point& c : std::array<Point, 4>{{
                 {std::nextafter(48.f, 49.f), 48.f, 48.f, 1.f},
                 {48.f, 46.75f, 49.375f, 1.f},
                 {48.f, 48.f, 48.f, 0.f},
                 {48.f, 50.25f, 50.99f, 1.f}}}) {
            require(!fast::supported(p[j], c.data()), "bad fallback", j);
            compare(p[j], c, j);
        }
    }
    require(nvalid > 0 && nvalid < 7, "failed to exercise valid and invalid patches", 0);
    int first_pass_only = 0;
    Patch tie;
    for (int j = 0; j < 14; ++j) {
        near_tie(tie, j);
        const int work = audit(tie, j + 7);
        first_pass_only += work == 1;
        passes += work;
    }
    require(first_pass_only > 0 && first_pass_only < 14, "gap threshold untested", 7);
    std::printf("21 lattice fixtures, 28 fallbacks, %d passes, %d site prefixes, scratch=%zu\n",
                passes, passes * N, sizeof(fast::Scratch));
    // More finite inputs, with uneven scales, partial zeros and asymmetric tensors.
    Patch mixed;
    std::mt19937 pgen(1511921);
    int stressPasses = 0;
    for (int j = 0; j < 48; ++j) {
        float* g = mixed.gradients.get();
        mixed.floor = std::ldexp(1.0f, -(j % 26 + 1));
        for (int a = 0; a < 6; ++a) {
            for (int i = 0; i < N; ++i) {
                const auto bits = static_cast<std::uint32_t>(pgen());
                const int scale = -22 - (j + a) % 12;
                float value = std::ldexp(float(int(bits & 0x7fffffU) - 0x400000), scale);
                if (int(bits >> 28) < (j % 14)) value = 0.f;
                g[a*N + i] = value;
            }
        }
        stressPasses += audit(mixed, 100 + j);
    }
    std::printf("48 mixed finite fixtures, %d passes, %d site prefixes\n", stressPasses, stressPasses * N);
    if (argc == 2) benchmark(p);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
