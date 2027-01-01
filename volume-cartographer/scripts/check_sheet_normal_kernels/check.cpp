// C++20 standalone differential check. Add the staged vc_reader include path
// for extra end-to-end comparisons against CpuWorkspace on synthetic volumes.
#include "BucketMedian.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if __has_include(<vc_reader/native/sheet_normal/normal.hpp>)
#include <vc_reader/native/sheet_normal/normal.hpp>
#define CHECK_NATIVE_PATCH 1
#endif

namespace {

constexpr std::size_t n = 33 * 33 * 33;
constexpr std::size_t middle = n / 2;
constexpr float cutoff = 1e-8f;
using vc::sheet_normal_detail::upperMedian;
using Row = std::vector<float>;
using Clock = std::chrono::steady_clock;

struct Example {
    std::string label;
    Row values;
    float expected;
};

std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }
float number(std::uint32_t b) { return std::bit_cast<float>(b); }

void require(bool ok, const std::string& context)
{
    if (!ok) throw std::runtime_error(context);
}

float reference(Row& values)
{
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    return values[middle];
}

Example check(std::string label, Row row)
{
    require(row.size() == n, "wrong sample count");
    auto a = row;
    auto b = row;
    const auto expected = reference(a);
    const auto actual = upperMedian<n>(b.data());
    require(bits(expected) == bits(actual), label + " median mismatch");
    require(bits(std::max(expected, cutoff)) == bits(std::max(actual, cutoff)),
            label + " floor mismatch");
    // Certify the order statistic independently of the library selector.
    std::size_t smaller = 0, larger = 0;
    for (float v : row) {
        smaller += v < actual;
        larger += v > actual;
    }
    require(smaller <= middle && larger <= middle, label + " wrong rank");
    return {std::move(label), std::move(row), expected};
}

template<std::size_t N>
std::size_t tiny()
{
    const std::array<float, 5> choices{0.f, 1.e-10f, 1.f, number(0x3f800001u), 2.f};
    std::size_t cases = 1;
    for (std::size_t i = 0; i < N; ++i) cases *= choices.size();
    for (std::size_t k = 0; k < cases; ++k) {
        std::array<float, N> x;
        std::size_t index = k;
        for (auto& value : x) {
            value = choices[index % choices.size()];
            index /= choices.size();
        }
        auto sorted = x;
        std::sort(sorted.begin(), sorted.end());
        require(bits(upperMedian<N>(x.data())) == bits(sorted[N / 2]), "tiny rank");
    }
    return cases;
}

#ifdef CHECK_NATIVE_PATCH
void native(std::vector<Example>& panel)
{
    namespace sn = vcr::sheet_normal;
    static_assert(sn::count == n && sn::width == 109);
    sn::CpuWorkspace workspace;
    sn::CpuPatch patch;
    constexpr int w = sn::width;
    std::vector<std::uint8_t> image(w * w * w);
    const char* names[] = {"zero", "layer", "crossing", "noise"};
    for (int kind = 0; kind < 4; ++kind) {
        std::mt19937 rng(558273u + kind);
        for (int z = 0; z < w; ++z) for (int y = 0; y < w; ++y) for (int x = 0; x < w; ++x) {
            const bool sheet = std::abs(z - 47 - x / 7) <= 2;
            const bool side = std::abs(x - 63 + y / 5) <= 2;
            const auto background = rng() % 24u;
            image[(z * w + y) * w + x] = static_cast<std::uint8_t>(
                kind == 0 ? 0u : kind == 1 ? (sheet ? 220u : 0u) :
                kind == 2 ? (sheet || side ? 220u : 0u) + background : rng() % 256u);
        }
        workspace.prepare(image.data(), patch);
        Row row(n);
        const auto* g = patch.gradients.get();
        for (std::size_t i = 0; i < n; ++i)
            row[i] = sn::magnitude(g[3 * n + i], g[4 * n + i], g[5 * n + i]);
        auto ex = check(std::string("native_") + names[kind], std::move(row));
        require(bits(std::max(ex.expected, cutoff)) == bits(patch.floor),
                ex.label + " CpuWorkspace mismatch");
        panel.push_back(std::move(ex));
    }
}
#endif

double measure(const Example& ex, Row& row, bool fast)
{
    std::copy(ex.values.begin(), ex.values.end(), row.begin());
    const auto start = Clock::now();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const float result = fast ? upperMedian<n>(row.data()) : reference(row);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const auto stop = Clock::now();
    require(bits(result) == bits(ex.expected), ex.label + " unstable benchmark result");
    return std::chrono::duration<double>(stop - start).count();
}

void benchmark(const std::vector<Example>& panel)
{
    Row work(n);
    constexpr int rounds = 8, repeats = 6;
    for (const auto& ex : panel) {
        for (bool fast : {false, true}) (void)measure(ex, work, fast);
        double total[2]{};
        for (int r = 0; r < rounds; ++r)
            for (int t = 0; t < 2; ++t) {
                const int fast = (r + t) % 2;
                for (int i = 0; i < repeats; ++i)
                    total[fast] += measure(ex, work, fast != 0);
            }
        std::printf("%-20s n=%d reference_s=%.8f bucket_s=%.8f ratio=%.4f\n",
                    ex.label.c_str(), rounds * repeats, total[0], total[1], total[0] / total[1]);
    }
}

void run(bool bench)
{
    const auto small = tiny<1>() + tiny<4>() + tiny<5>();
    Row maximum(65535, 1.f);
    require(upperMedian<65535>(maximum.data()) == 1.f, "maximum counter");

    std::mt19937 rng(128749u);
    std::vector<Example> panel;
    std::size_t checked = 0;
    const auto test = [&](const std::string& label, const Row& values, bool timing = false) {
        auto ex = check(label, values);
        if (timing) panel.push_back(std::move(ex));
        ++checked;
    };
    for (float v : {0.f, number(1u), cutoff, 1.f, std::numeric_limits<float>::max()})
        test("constant", Row(n, v));

    Row row(n);
    for (auto& v : row) v = number(0x3f800000u | (rng() & 0x7ffffu));
    test("one_prefix", row, true);
    for (auto& v : row) v = number(rng() % 0x7f800000u);
    test("wide", row, true);
    std::sort(row.begin(), row.end());
    test("sorted", row, true);
    std::reverse(row.begin(), row.end());
    test("reverse", row);
    for (std::size_t i = 0; i < n; ++i) {
        const auto prefix = static_cast<std::uint32_t>(i % 4080);
        row[i] = number((prefix << 19) | ((i / 4080) % 2 ? 0x7ffffu : 0u));
    }
    test("all_prefix_edges", row);

    for (const auto center : {bits(cutoff), 0x3f800000u, 0x3f880000u}) {
        for (int offset : {-1, 0, 1}) {
            const auto boundary = static_cast<std::uint32_t>(int(center) + offset);
            std::fill_n(row.begin(), middle, number(boundary - 1));
            row[middle] = number(boundary);
            std::fill(row.begin() + middle + 1, row.end(), number(boundary + 1));
            test("seam_sorted", row);
            std::shuffle(row.begin(), row.end(), rng);
            test("seam_shuffled", row);
        }
    }
    for (std::size_t i = 0; i < n; ++i) row[i] = float(i <= middle ? i : n - 1 - i);
    test("organ_pipe", row);
    for (auto& v : row) v = float(rng() % 5);
    test("ties", row, true);
    row[0] = -0.f;
    test("negative_zero", row);
    for (auto& v : row) v = float(int(rng() % 128) - 83);
    test("signed_fallback", row);

    for (int k = 0; k < 16; ++k) {
        for (auto& v : row) {
            const auto u = rng() % 100;
            v = u < static_cast<unsigned>(6 * k) ? 0.f :
                number(0x3c000000u + rng() % 0x02000000u);
        }
        test("sparse_" + std::to_string(k), row, k == 0 || k == 7 || k == 14);
    }

    std::size_t nativeCount = 0;
#ifdef CHECK_NATIVE_PATCH
    nativeCount = panel.size();
    native(panel);
    nativeCount = panel.size() - nativeCount;
#endif
    std::printf("%zu tiny arrays, one full counter, %zu generated and %zu native "
                "patches of %zu sites passed\n", small, checked, nativeCount, n);
    if (bench) benchmark(panel);
}
} // namespace

int main(int argc, char** argv)
{
    try {
        require(argc == 1 || (argc == 2 && std::string(argv[1]) == "--bench"),
                "usage: check [--bench]");
        run(argc == 2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
