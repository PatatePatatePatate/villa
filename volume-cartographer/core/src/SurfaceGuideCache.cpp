#include "vc/core/util/SurfaceGuideCache.hpp"
#include "CompactSurfaceCut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

// See docs/surface-guide-cache.md for the reduced-cost identity, the
// disconnected-component argument, and the behavior on tied optima.
namespace vc::snap
{
namespace
{
using compact::Grid;
using compact::Index;
using compact::Wide;
constexpr int kMaxLayers = 128;
constexpr int kLocalAttempts = 6;

Index quantize(double x)
{
    const double v = std::round(x * 10000.0);
    if (!std::isfinite(v) || std::abs(v) > 1000000)
        throw std::invalid_argument("Surface guide cost outside supported range");
    return static_cast<Index>(v);
}

// At every directed block seam the sum of incident net flows is an
// arbitrary integer function of the selected layer. Its value at a
// single layer can be subtracted from all choices without changing ties.
struct Prices {
    using Code = std::uint32_t;
    static constexpr Code missing = ~Code{0};
    static constexpr Code constant = missing - 1;
    static constexpr Code mask = (Code{1} << 30) - 1;
    std::vector<Code> starts;
    std::vector<std::uint8_t> small;
    std::vector<std::uint16_t> medium;
    std::vector<Code> large;
    std::vector<Wide> wide;
    int rows = 0, cols = 0, side = 0, nx = 0, ny = 0;

    // Each crossing has two independently priced sides. Positive and
    // negative sides of the same crossing occupy consecutive slots.
    void init(int h, int w, int block, int k)
    {
        rows = h;
        cols = w;
        side = block;
        nx = (w - 1) / block;
        ny = (h - 1) / block;
        const std::size_t n = 2 * (std::size_t(nx) * h + std::size_t(ny) * w);
        if (n * k > 80000000)
            throw std::length_error("price table");
        starts.assign(n, missing);
    }

    std::size_t slot(int i, int b) const
    {
        const int x = i % cols, y = i / cols, direction = b & 1;
        const int t = b < 2 ? x + direction : y + direction;
        if (t <= 0 || t >= (b < 2 ? cols : rows) || t % side)
            throw std::logic_error("misaligned seam");
        const int strip = t / side - 1;
        const int offset = b < 2 ? y * nx + strip : rows * nx + x * ny + strip;
        return std::size_t(2) * offset + direction;
    }

    template <class T>
    static Code append(std::vector<T>& dst, const Wide* p, int count, Wide low, Code tag)
    {
        if (dst.size() + count >= mask)
            throw std::length_error("price offset");
        const Code start = (tag << 30) | static_cast<Code>(dst.size());
        for (int i = 0; i < count; ++i)
            dst.push_back(static_cast<T>(p[i] - low));
        return start;
    }

    // The top two bits select a pool. Even the largest pool has at most
    // 80M values, so its offset cannot collide with the reserved codes.
    Code store(const Wide* p, int count)
    {
        auto [a, b] = std::minmax_element(p, p + count);
        if (*a == *b)
            return constant;
        if (*a < 0 && *b > std::numeric_limits<Wide>::max() + *a)
            throw std::length_error("price range");
        const auto span = *b - *a;
        if (span <= 255)
            return append(small, p, count, *a, 0);
        if (span <= 65535)
            return append(medium, p, count, *a, 1);
        if (span <= std::numeric_limits<Code>::max())
            return append(large, p, count, *a, 2);
        return append(wide, p, count, *a, 3);
    }

    template <class T>
    static void sum(const std::vector<T>& v, std::size_t start, int low, int high, Wide* out)
    {
        for (int l = low; l <= high; ++l)
            out[l] += v[start++];
    }

    void add(int i, int b, int first, int low, int high, Wide* out) const
    {
        const Code code = starts[slot(i, b)];
        if (code == missing)
            throw std::logic_error("missing seam price");
        if (code == constant)
            return;
        const std::size_t p = (code & mask) + static_cast<Code>(low - first);
        switch (code >> 30) {
            case 0:
                sum(small, p, low, high, out);
                break;
            case 1:
                sum(medium, p, low, high, out);
                break;
            case 2:
                sum(large, p, low, high, out);
                break;
            case 3:
                sum(wide, p, low, high, out);
                break;
        }
    }

    void finish()
    {
        small.shrink_to_fit();
        medium.shrink_to_fit();
        large.shrink_to_fit();
        wide.shrink_to_fit();
    }
    std::size_t bytes() const
    {
        return starts.capacity() * sizeof(Code) + small.capacity() + 2 * medium.capacity() + 4 * large.capacity() + sizeof(Wide) * wide.capacity();
    }
};

struct Rect {
    int y0, x0, y1, x1;

    bool overlaps(const Rect& r) const { return y0 < r.y1 && y1 > r.y0 && x0 < r.x1 && x1 > r.x0; }
    void absorb(std::vector<Rect>& others)
    {
        // A hull can intersect another rectangle that was already visited.
        // Disjoint boxes may share an edge without losing their certificates.
        for (std::size_t i = 0; i < others.size();) {
            const auto& r = others[i];
            if (!overlaps(r)) {
                ++i;
                continue;
            }
            y0 = std::min(y0, r.y0);
            x0 = std::min(x0, r.x0);
            y1 = std::max(y1, r.y1);
            x1 = std::max(x1, r.x1);
            others[i] = others.back();
            others.pop_back();
            i = 0;
        }
    }
    void grow(unsigned sides, int size, int h, int w)
    {
        if (sides & 1)
            x0 = std::max(0, x0 - size);
        if (sides & 2)
            x1 = std::min(w, x1 + size);
        if (sides & 4)
            y0 = std::max(0, y0 - size);
        if (sides & 8)
            y1 = std::min(h, y1 + size);
    }
};
}  // namespace

struct SurfaceGuideCache::Impl {
    int h, w, k, d, block, n;
    Index lambda;
    std::vector<float> costs;
    std::vector<std::uint8_t> good, lo, hi;
    std::vector<Index> base, pins, extra, current;
    std::vector<Rect> crops;
    Prices price;

    template <class Incoming>
    void extract(const Grid& g, Incoming net)
    {
        // Keep only the net flow into each column from each adjacent block.
        // The extra term restores thresholds fixed by the neighbor's range.
        for (Index i = 0; i < n; ++i) {
            if (!good[i])
                continue;
            const auto& c = g.columns[i];
            lo[i] = static_cast<std::uint8_t>(c.lo);
            hi[i] = static_cast<std::uint8_t>(c.hi);
            for (int b = 0; b < 4; ++b) {
                const int j = c.adj[b];
                if (j < 0 || (i / w / block == j / w / block && i % w / block == j % w / block))
                    continue;
                const auto& v = g.columns[j];
                std::array<Wide, kMaxLayers> slice;
                Wide sum = 0;
                for (int z = c.lo; z <= c.hi; ++z) {
                    if (z > c.lo)
                        sum += net(i, z, b);
                    const Wide adjustment = Wide(lambda) * std::abs(std::clamp(z, v.lo, v.hi) - z);
                    slice[z] = adjustment + sum;
                }
                price.starts[price.slot(i, b)] = price.store(slice.data() + c.lo, c.hi - c.lo + 1);
            }
        }
        price.finish();
    }

    Impl(int height, int width, int layers, std::vector<float> unary, std::vector<std::uint8_t> mask, std::vector<Index> initial, int step, float weight, int side)
        : h(height), w(width), k(layers), d(step), block(side), n(0), lambda(quantize(weight)), costs(std::move(unary)), good(std::move(mask)), pins(std::move(initial))
    {
        if (h < 1 || w < 1 || k < 1 || k > kMaxLayers || h > 60000000 / k / w || d < 0 || weight < 0 || lambda > 65535 || block < 1 || block > 4096)
            throw std::invalid_argument("Invalid guide cache dimensions or parameters");
        n = h * w;
        d = std::min(d, k - 1);
        const auto cells = static_cast<std::size_t>(n);
        if (costs.size() != cells * k || good.size() != cells || (!pins.empty() && pins.size() != cells))
            throw std::invalid_argument("Incorrect guide cache buffer size");
        if (pins.empty())
            pins.assign(n, -1);
        std::vector<Index> valid(n, -1);
        for (int i = 0; i < n; ++i) {
            if (good[i])
                valid[i] = i;
            if (pins[i] < -1 || pins[i] >= k || (!good[i] && pins[i] != -1))
                throw std::invalid_argument("Invalid initial guide");
        }
        price.init(h, w, block, k);
        base.assign(n, -1);
        extra.assign(n, -1);
        lo.resize(n);
        hi.resize(n);
        Grid g{h, w, w, k, d, lambda, costs.data(), base.data(), quantize, {}};
        if (!g.prepare(valid, std::vector<int>(w, 0), [&](int i) { return pins[i]; }))
            throw std::invalid_argument("Incompatible initial guides");

        // Bound cumulative flow charges on either side of every seam.
        // Each side sums at most 127 differences of two hard counters
        // plus the net flow on one symmetric edge.
        if (g.total_bound > (Wide(1) << 48))
            throw std::length_error("Guide cache flow budget exceeded");
        if (!g.n) {
            extract(g, [](int, int, int) -> Wide { throw std::logic_error("Fixed column has a threshold"); });
        } else {
            compact::solve(g, [&](const auto& cut) { extract(g, [&](int i, int z, int b) { return cut.incoming(i, z, b); }); });
        }
        current = base;
    }

    std::size_t bytes() const
    {
        return sizeof(*this) + sizeof(Index) * (base.capacity() + pins.capacity() + extra.capacity() + current.capacity()) + lo.capacity() +
               hi.capacity() + good.capacity() + price.bytes() + sizeof(Rect) * crops.capacity();
    }

    void validate(int at, int label) const
    {
        if (!good[at] || pins[at] != -1 || (label != -1 && (label < lo[at] || label > hi[at])))
            throw std::invalid_argument("Guide is masked, permanent or outside the feasible interval");
    }

    struct Tile {
        int rows, columns;
        const float* values;
    };

    // Work on scratch arrays until all changes forced by updated costs or
    // extra pins close, or solve the full problem with no artificial seams.
    template <class Target>
    SurfacePinUpdate update(int at, int direction, Target target, std::vector<Rect>& keep, std::vector<Index>& labels,
                            const Tile* tile = nullptr) const
    {
        const int row = at / w, col = at % w;
        Rect box{row / block * block, col / block * block, std::min(h, (row / block + 1) * block), std::min(w, (col / block + 1) * block)};
        if (tile) {
            box.y1 = std::min(h, ((row + tile->rows - 1) / block + 1) * block);
            box.x1 = std::min(w, ((col + tile->columns - 1) / block + 1) * block);
        }
        SurfacePinUpdate out{};
        for (int attempt = 0; attempt <= kLocalAttempts; ++attempt) {
            if (attempt == kLocalAttempts)
                box = {0, 0, h, w};
            box.absorb(keep);
            const auto [y0, x0, y1, x1] = box;
            const int a = y1 - y0, b = x1 - x0, m = a * b;
            auto id = [&](int v) { return (v / b + y0) * w + x0 + v % b; };
            std::vector<int> component;
            for (int v = 0; v < m; ++v) {
                const int i = id(v), t = target(i);
                if (t >= 0 && t != base[i])
                    component.push_back(v);
            }
            // No surviving guide forces a departure from the base field.
            if (!tile && component.empty()) {
                for (int v = 0; v < m; ++v) {
                    const int i = id(v);
                    out.changed += labels[i] != base[i];
                    labels[i] = base[i];
                }
                return out;
            }
            ++out.solves;
            out.lastArea = m;
            out.usedFullGrid = m == n;
            std::vector<Index> lower(m), upper(m), z(m, -1), valid(m, -1);
            std::vector<const Wide*> boundary(m);
            std::vector<Wide> adjustments(std::size_t(2) * (a + b) * k);
            std::size_t used = 0;
            const int delta[4] = {-1, 1, -w, w};
            std::vector<std::uint8_t> border(m), seen(m);
            for (int v = 0; v < m; ++v) {
                const int i = id(v);
                if (!good[i])
                    continue;
                // Only an independent one-pin preview can assume a direction.
                lower[v] = direction > 0 ? base[i] : lo[i];
                upper[v] = direction < 0 ? base[i] : hi[i];
                valid[v] = v;
                const int x = v % b, y = v / b;
                const bool edge[4] = {x == 0 && x0 > 0, x == b - 1 && x1 < w, y == 0 && y0 > 0, y == a - 1 && y1 < h};
                Wide* dst = nullptr;
                for (int side = 0; side < 4; ++side) {
                    if (!edge[side] || !good[i + delta[side]])
                        continue;
                    border[v] |= static_cast<std::uint8_t>(1 << side);
                    if (!dst) {
                        if (used + k > adjustments.size())
                            throw std::length_error("Boundary allocation");
                        dst = adjustments.data() + used;
                        used += k;
                        boundary[v] = dst;
                    }
                    price.add(i, side, lo[i], lower[v], upper[v], dst);
                }
            }
            // A replacement is quantized as a new cost, never as the
            // difference of two floats. Keep the old flow prices intact.
            const float* input = costs.data() + std::size_t(id(0)) * k;
            std::vector<float> work;
            if (tile) {
                work.resize(std::size_t(m) * k);
                for (int y = 0; y < a; ++y)
                    std::copy_n(input + std::size_t(y) * w * k, b * k, work.data() + std::size_t(y) * b * k);
                const int width = tile->columns * k;
                for (int y = 0; y < tile->rows; ++y) {
                    const int start = (row - y0 + y) * b + col - x0;
                    std::copy_n(tile->values + std::size_t(y) * width, width, work.data() + std::size_t(start) * k);
                }
                input = work.data();
            }
            Grid g{a, b, tile ? b : w, k, d, lambda, input, z.data(), quantize, {}};
            g.floor = lower.data();
            g.ceiling = upper.data();
            g.additive = boundary.data();
            try {
                if (!g.prepare(valid, std::vector<int>(b, 0), [&](int v) { return target(id(v)); }))
                    throw std::invalid_argument("Incompatible guides");
            } catch (const std::length_error&) {
                // With no seams the full solve has only the original
                // cost limits. Do not retry if the full grid itself fails.
                if (!tile || m == n)
                    throw;
                attempt = kLocalAttempts - 1;
                continue;
            }
            compact::solve(g);
            for (int v : component) {
                if (z[v] != target(id(v)))
                    throw std::logic_error("Guide not attained");
                seen[v] = 1;
            }
            // With a cost change there is no directional restriction.
            // Every changed component meeting the edited rectangle must
            // be retained, including changes in either direction on ties.
            if (tile) {
                for (int y = 0; y < tile->rows; ++y) {
                    const int start = (row - y0 + y) * b + col - x0;
                    for (int v = start; v < start + tile->columns; ++v) {
                        if (good[id(v)] && !seen[v] && z[v] != base[id(v)]) {
                            component.push_back(v);
                            seen[v] = 1;
                        }
                    }
                }
            }
            unsigned touched = 0;
            for (std::size_t j = 0; j < component.size(); ++j) {
                const int v = component[j];
                touched |= border[v];
                for (int u : g.columns[v].adj) {
                    if (u >= 0 && !seen[u] && z[u] != base[id(u)]) {
                        component.push_back(u);
                        seen[u] = 1;
                    }
                }
            }
            if (touched) {
                box.grow(touched, block * (1 << attempt), h, w);
                continue;
            }

            // Save only root-connected differences. Unrelated changes on
            // artificial boundaries can be discarded. Allocate before commit.
            keep.push_back(box);
            for (int v = 0; v < m; ++v) {
                const int i = id(v);
                const int t = seen[v] ? z[v] : base[i];
                out.changed += labels[i] != t;
                labels[i] = t;
            }
            return out;
        }
        throw std::logic_error("Full surface did not certify");
    }
};

SurfaceGuideCache::SurfaceGuideCache(
    int height, int width, int layers, std::vector<float> unaryCosts, std::vector<std::uint8_t> validMask, std::vector<std::int32_t> pins, int maxStep, float smoothWeight, int blockSide)
    : impl_(std::make_unique<Impl>(height, width, layers, std::move(unaryCosts), std::move(validMask), std::move(pins), maxStep, smoothWeight, blockSide))
{
}

SurfaceGuideCache::~SurfaceGuideCache() = default;
SurfaceGuideCache::SurfaceGuideCache(SurfaceGuideCache&&) noexcept = default;
SurfaceGuideCache& SurfaceGuideCache::operator=(SurfaceGuideCache&&) noexcept = default;

const SurfaceGuideCache::Impl& SurfaceGuideCache::checked() const
{
    if (!impl_)
        throw std::logic_error("Empty surface guide cache");
    return *impl_;
}

int SurfaceGuideCache::index(int row, int column) const
{
    const auto& s = checked();
    if (row < 0 || column < 0 || row >= s.h || column >= s.w)
        throw std::invalid_argument("Surface guide position outside grid");
    return row * s.w + column;
}

const std::vector<std::int32_t>& SurfaceGuideCache::labels() const&
{
    return checked().current;
}

const std::vector<std::int32_t>& SurfaceGuideCache::baseLabels() const&
{
    return checked().base;
}

int SurfaceGuideCache::pin(int row, int column) const
{
    const int i = index(row, column);
    return impl_->pins[i] >= 0 ? impl_->pins[i] : impl_->extra[i];
}

std::size_t SurfaceGuideCache::cacheBytes() const
{
    return checked().bytes();
}
std::size_t SurfaceGuideCache::costBytes() const
{
    return checked().costs.capacity() * sizeof(float);
}

SurfacePinPreview SurfaceGuideCache::previewFromBase(int row, int column, int label) const
{
    const int at = index(row, column);
    const auto& s = *impl_;
    if (label < 0)
        throw std::invalid_argument("Negative guide label");
    s.validate(at, label);
    SurfacePinPreview out{s.base, {}};
    if (label == s.base[at])
        return out;
    auto target = [&](int i) { return i == at ? label : s.pins[i]; };
    std::vector<Rect> scratch;
    out.report = s.update(at, label > s.base[at] ? 1 : -1, target, scratch, out.labels);
    return out;
}

SurfacePinPreview SurfaceGuideCache::previewCostsFromBase(
    int row, int column, int rows, int columns, const std::vector<float>& replacement) const
{
    const int at = index(row, column);
    const auto& s = *impl_;
    if (rows <= 0 || columns <= 0 || rows > s.h - row || columns > s.w - column ||
        replacement.size() != std::size_t(rows) * columns * s.k)
        throw std::invalid_argument("Invalid cost replacement rectangle");
    for (float v : replacement)
        (void)quantize(v);
    SurfacePinPreview out{s.base, {}};
    std::vector<Rect> scratch;
    const Impl::Tile tile{rows, columns, replacement.data()};
    out.report = s.update(at, 0, [&](int i) { return s.pins[i]; }, scratch, out.labels, &tile);
    return out;
}

SurfacePinUpdate SurfaceGuideCache::apply(int row, int column, int label)
{
    const int at = index(row, column);
    auto& s = *impl_;
    s.validate(at, label);
    if (label == s.extra[at])
        return {};
    // Adding a currently satisfied base-valued pin preserves the optimum.
    // Still remember it, since a future edit may reach this vertex.
    if (label == s.base[at] && s.current[at] == s.base[at] && s.extra[at] == -1) {
        s.extra[at] = label;
        return {};
    }
    const auto target = [&](int i) {
        if (i == at)
            return label;
        return s.pins[i] >= 0 ? s.pins[i] : s.extra[i];
    };
    auto keep = s.crops;
    const auto report = s.update(at, 0, target, keep, s.current);
    s.crops.swap(keep);
    s.extra[at] = label;
    return report;
}

SurfacePinUpdate SurfaceGuideCache::setPin(int row, int column, int label)
{
    if (label < 0)
        throw std::invalid_argument("Use erasePin to remove a guide");
    return apply(row, column, label);
}

SurfacePinUpdate SurfaceGuideCache::erasePin(int row, int column)
{
    return apply(row, column, -1);
}

void SurfaceGuideCache::reset()
{
    (void)checked();
    auto& s = *impl_;
    std::fill(s.extra.begin(), s.extra.end(), -1);
    std::copy(s.base.begin(), s.base.end(), s.current.begin());
    s.crops.clear();
}

}  // namespace vc::snap
