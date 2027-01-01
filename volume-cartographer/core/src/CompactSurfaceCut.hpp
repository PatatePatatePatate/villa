#pragma once

// Private implementation of an exact surface cut. Each true threshold
// represents label >= k. Reverse the network and swap terminals so that the
// vertices reaching the sink after preflow give the original minimum source
// set. This chooses the pointwise smallest optimal labeling on exact ties.
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vc::snap::compact
{
namespace
{

using Index = std::int32_t;
using Wide = std::int64_t;
using Quantize = std::int32_t (*)(double);
constexpr Index kMaxIndex = std::numeric_limits<Index>::max();

// Direction 0 points down the column, 1..4 across at the same layer,
// 5..8 along the reverse of a hard step constraint, 9..12 along that
// constraint, and 13 up the column. Each reverse pair shares a fixed sum.
constexpr int kReverse[14] = {13, 2, 1, 4, 3, 10, 9, 12, 11, 6, 5, 8, 7, 0};

struct Column {
    Index lo = 0, hi = 0, bias = 0;  // index = bias + k * pack for lo < k <= hi
    Index adj[4] = {-1, -1, -1, -1};
    // Neighbor positions differ by one constant offset per direction,
    // even when a pin has shortened one or both columns.
    Index step[14] = {};
    int size() const { return hi - lo; }
};

struct Grid {
    int h, w, stride, K, d;
    Index lambda;
    const float* unary;
    Index* labels;
    Quantize scale;
    std::vector<Column> columns;
    Index n = 0;
    Wide total_bound = 0;
    Wide edge_bound = 0;
    // Optional crop restrictions and exact integer costs from cut seams.
    // These are indexed locally. A null price row contributes zero.
    const Index* floor = nullptr;
    const Index* ceiling = nullptr;
    const Wide* const* additive = nullptr;

    // The mask, layers and seam pins use local indices. Unary costs can be
    // a strided window into the full grid, with its first sample at (0, 0).
    const float* costs(Index i) const
    {
        return unary + (std::size_t(i / w) * stride + i % w) * K;
    }

    // Project exact pins to lower/upper cones in the masked, split grid.
    // Return false for incompatible pins so the caller can retry a tile
    // without seam constraints. Invalid inputs still throw.
    template <class PinAt>
    bool prepare(const std::vector<Index>& ids, const std::vector<int>& part, PinAt pinAt)
    {
        const auto cells = static_cast<std::size_t>(h) * w;
        columns.resize(cells);
        std::vector<Index> queue(cells);
        std::vector<std::uint8_t> in_queue(cells);
        std::size_t first = 0, len = 0;
        auto enqueue = [&](Index i) {
            if (in_queue[i])
                return;
            in_queue[i] = 1;
            queue[(first + len) % cells] = i;
            ++len;
        };
        const Index neighbors[] = {-1, 1, -w, w};
        Index max_abs = 0;
        for (Index i = 0; i < static_cast<Index>(cells); ++i) {
            if (ids[i] < 0)
                continue;
            Column& u = columns[i];
            u.lo = floor ? floor[i] : 0;
            u.hi = ceiling ? ceiling[i] : K - 1;
            const Index pin = pinAt(i);
            if (pin >= 0) {
                if (pin < u.lo || pin > u.hi)
                    return false;
                u.lo = u.hi = pin;
            }
            if (u.lo || u.hi != K - 1)
                enqueue(i);
            const int c = i % w;
            for (int b = 0; b < 4; ++b) {
                if ((b == 0 && !c) || (b == 1 && c == w - 1) ||
                    (b == 2 && i < w) || (b == 3 && i >= static_cast<int>(cells) - w))
                    continue;
                Index j = i + neighbors[b];
                if (b < 2 && (part[c] < 0 || part[c] != part[j % w]))
                    continue;
                if (ids[j] >= 0)
                    u.adj[b] = j;
            }
            const float* data = costs(i);
            for (Index k = 0; k < K; ++k) {
                Index cost = scale(data[k]);
                max_abs = std::max(max_abs, std::abs(cost));
            }
        }
        while (len) {
            Index i = queue[first];
            first = (first + 1) % cells;
            --len;
            in_queue[i] = 0;
            const Column& u = columns[i];
            for (Index j : u.adj) {
                if (j < 0)
                    continue;
                Column& v = columns[j];
                Index lo = std::max(v.lo, u.lo - d);
                Index hi = std::min(v.hi, Index(std::min<Wide>(K - 1, Wide(u.hi) + d)));
                if (lo > hi)
                    return false;
                if (v.lo != lo || v.hi != hi) {
                    v.lo = lo;
                    v.hi = hi;
                    enqueue(j);
                }
            }
        }
        // Propagation brings adjacent endpoints within d. Distance from a
        // permitted label to a neighbor's interval is in [0,d] and 1-Lipschitz.
        // Thus each of at most four L1 adjustments varies by at most
        // lambda * min(d, hi - lo). Bound the unary range by twice max_abs.
        for (Index i = 0; i < static_cast<Index>(cells); ++i)
            if (ids[i] >= 0) {
                Column& u = columns[i];
                u.bias = n - u.lo - 1;
                n += u.size();
                labels[i] = u.lo;
                if (!u.size())
                    continue;
                Wide bound = 2 * Wide(max_abs) + 4 * Wide(lambda) * std::min(d, u.size());
                if (additive && additive[i]) {
                    const Wide* a = additive[i];
                    const auto mm = std::minmax_element(a + u.lo, a + u.hi + 1);
                    const Wide span = *mm.second - *mm.first;
                    if (span < 0 || span > std::numeric_limits<Wide>::max() - bound)
                        throw std::length_error("price span");
                    bound += span;
                }
                if (bound > std::numeric_limits<Wide>::max() - total_bound)
                    throw std::length_error("terminal capacity overflow");
                total_bound += bound;
                edge_bound = std::max(edge_bound, bound);
            }
        if (total_bound >= std::numeric_limits<Wide>::max() - edge_bound)
            throw std::length_error("residual capacity overflow");
        return true;
    }

    // A neighbor's fixed thresholds add lambda times the distance to
    // its allowed interval. For disjoint intervals this counts the gap
    // twice, adding only a constant to all feasible labelings.
    Wide cost(Index i, Index k, const float* data) const
    {
        Wide f = scale(data[k]);
        if (additive && additive[i])
            f += additive[i][k];
        for (Index j : columns[i].adj)
            if (j >= 0) {
                const Column& v = columns[j];
                f += Wide(lambda) * std::abs(std::clamp(k, v.lo, v.hi) - k);
            }
        return f;
    }
};

// The network is reversed. Excess starts at the top and sinks at the bottom.
// A node represents an unfixed threshold k. One finite counter per pair of
// vertical/hard arcs suffices, because the two residuals have constant sum.
// The fast path may retry with plain counters before publishing a labeling.
struct NeedPlain {};
template <typename Cap, bool compact = false>
class Lattice
{
    struct Node {
        Index height = 0, col = 0;
        std::uint16_t in = 0, out = 0;
        Cap excess = 0;
    };
    using Storage = std::conditional_t<compact, std::uint16_t, Cap>;
    struct Residual {
        Storage cap[7] = {};  // down, left, up-row, four reversed hard arcs
    };
    // Interleave eight adjacent grid sites per layer when their spans
    // are similar. The usual one-column layout is retained if padding
    // would exceed 12.5%, or a signed product could exceed its range.
    static Index arrange(Grid& g, Index& pack)
    {
        const Index count = static_cast<Index>(g.columns.size());
        pack = 8;
        if (g.K > kMaxIndex / pack) {
            pack = 1;
            return g.n;
        }
        const Wide budget = std::min<Wide>(kMaxIndex - 2, Wide(g.n) + g.n / 8);
        for (int pass = 0; pass < 2; ++pass) {
            Index used = 0;
            for (Index base = 0, end; base < count; base = end) {
                end = base + std::min(pack, count - base);
                Index low = g.K, high = 0;
                for (Index i = base; i < end; ++i) {
                    const auto& c = g.columns[i];
                    if (c.size()) {
                        low = std::min(low, c.lo);
                        high = std::max(high, c.hi);
                    }
                }
                if (low >= high)
                    continue;
                if (Wide(used) + Wide(high - low) * pack > budget) {
                    pack = 1;
                    return g.n;
                }
                if (pass)
                    for (Index i = base; i < end; ++i)
                        g.columns[i].bias = used - (low + 1) * pack + (i - base);
                used += (high - low) * pack;
            }
            if (pass)
                return used;
        }
        return g.n;
    }

    Grid& g;
    Index pack = 1;
    Index n;
    Cap limit;
    std::vector<Node> nodes;
    std::vector<Residual> arcs;
    std::vector<Index> queue, histogram, last;
    bool hard_intact = true;
    Index stop = 0;

    void increment(Index h)
    {
        // BFS and local relabels increase a neighbor's height by one.
        if (std::size_t(h) >= histogram.size())
            histogram.resize(std::min(std::size_t(n), std::max(std::size_t(h) + 1, histogram.size() * 2)));
        ++histogram[h];
    }
    // Only down and reversed hard arcs can spill. Lateral residuals are
    // complementary and sum to 2*lambda, strictly below kEscape on this path.
    // Escape entries remain allocated if a counter drops below kEscape.
    static constexpr Index kEscape = 65535;
    std::unordered_map<std::uint64_t, Cap> escaped;
    static std::uint64_t key(Index v, int a) { return std::uint64_t(v) * 7 + a; }
    Cap counter(Index v, int a) const
    {
        Cap x = arcs[v].cap[a];
        if constexpr (compact)
            if (x == kEscape) [[unlikely]]
                return escaped.at(key(v, a));
        return x;
    }
    void assign(Index v, int a, Cap x)
    {
        if constexpr (compact) {
            if (x >= kEscape) [[unlikely]] {
                if (escaped.size() >= std::size_t(n / 256 + 64))
                    throw NeedPlain{};
                escaped[key(v, a)] = x;
                x = kEscape;
            }
        }
        arcs[v].cap[a] = Storage(x);
    }
    std::size_t first = 0, pending = 0;
    void append(Index i)
    {
        if (pending == queue.size()) [[unlikely]] {
            std::vector<Index> expanded(2 * pending);
            std::copy(queue.begin() + first, queue.end(), expanded.begin());
            std::copy(queue.begin(), queue.begin() + first, expanded.begin() + (pending - first));
            queue.swap(expanded);
            first = 0;
        }
        queue[(first + pending++) & (queue.size() - 1)] = i;
    }
    Index pop()
    {
        const Index i = queue[first];
        first = (first + 1) & (queue.size() - 1);
        --pending;
        return i;
    }
    void enable(Index u, int a, Index v)
    {
        nodes[u].out |= std::uint16_t(1u << a);
        nodes[v].in |= std::uint16_t(1u << kReverse[a]);
    }
    void disable(Index u, int a, Index v)
    {
        if (a >= 9)
            hard_intact = false;
        nodes[u].out &= std::uint16_t(~(1u << a));
        nodes[v].in &= std::uint16_t(~(1u << kReverse[a]));
    }
    void connect(Index u, int a, Index v)
    {
        assert(u >= 0 && u < n && v >= 0 && v < n);
        enable(u, a, v);
        auto diff = Index(v - u);
        g.columns[nodes[u].col].step[a] = diff;
        g.columns[nodes[v].col].step[kReverse[a]] = -diff;
    }
    void build()
    {
        std::vector<Wide> cost(g.K);
        for (Index i = 0; i < static_cast<Index>(g.columns.size()); ++i) {
            Column& u = g.columns[i];
            if (!u.size())
                continue;
            for (Index k = u.lo + 1; k <= u.hi; ++k)
                nodes[u.bias + k * pack].col = i;
        }
        for (Index i = 0; i < static_cast<Index>(g.columns.size()); ++i) {
            const Column& u = g.columns[i];
            if (!u.size())
                continue;
            Wide mn = std::numeric_limits<Wide>::max();
            const float* data = g.costs(i);
            for (Index k = u.lo; k <= u.hi; ++k) {
                cost[k] = g.cost(i, k, data);
                mn = std::min(mn, cost[k]);
            }
            // A feasible label cuts exactly one vertical transition.
            // Subtracting the column minimum preserves every minimizer.
            // Saturate the source arc and store unused sink capacity as debt.
            nodes[u.bias + u.hi * pack].excess = Cap(cost[u.hi] - mn);
            nodes[u.bias + (u.lo + 1) * pack].excess -= Cap(cost[u.lo] - mn);
            for (Index k = u.lo + 1; k <= u.hi; ++k) {
                Index t = u.bias + k * pack;
                if (k > u.lo + 1) {
                    arcs[t].cap[0] = Storage(cost[k - 1] - mn);
                    if (arcs[t].cap[0])
                        connect(t, 0, t - pack);
                    connect(t - pack, 13, t);
                }
                for (int dir = 0; dir < 4; ++dir) {
                    Index j = u.adj[dir];
                    if (j < 0)
                        continue;
                    const Column& v = g.columns[j];
                    if (g.lambda && v.lo < k && k <= v.hi) {
                        if ((dir & 1) == 0)
                            arcs[t].cap[1 + dir / 2] = Storage(g.lambda);
                        connect(t, 1 + dir, v.bias + k * pack);
                    }
                    if (k <= v.hi - g.d && k > v.lo - g.d) {
                        connect(t, 9 + dir, v.bias + (k + g.d) * pack);
                    }
                }
            }
        }
    }

    // With intact unit-step hard arcs, reverse reachability is a prefix.
    // Charge zero to descending inside a column and one to all other
    // reverse moves. These waves give valid lower bounds on residual
    // distance. Taking the maximum with the old height keeps progress.
    Index relabel()
    {
        if (g.d != 1 || !hard_intact)
            return standard();
        std::fill(histogram.begin(), histogram.end(), 0);
        first = pending = 0;
        Index reached = 0;
        for (Index i = 0; i < static_cast<Index>(g.columns.size()); ++i) {
            const auto& c = g.columns[i];
            last[i] = c.lo;
            if (!c.size())
                continue;
            const Index t = c.bias + (c.lo + 1) * pack;
            if (nodes[t].excess < 0) {
                ++last[i];
                nodes[t].height = 0;
                append(t);
                ++reached;
            }
        }
        histogram[0] = reached;
        // Only the top of each newly reached interval needs to propagate.
        for (Index wave = 0; pending; ++wave) {
            for (std::size_t count = pending; count; --count) {
                const Index t = pop();
                const Node& u = nodes[t];
                const Index i = u.col;
                const auto& c = g.columns[i];
                const Index k = (t - c.bias) / pack;
                auto add = [&](Index j, Index top) {
                    const Index low = last[j];
                    if (low >= top)
                        return;
                    const auto& v = g.columns[j];
                    assert(low >= v.lo && top <= v.hi);
                    last[j] = top;
                    reached += top - low;
                    for (Index q = low + 1; q <= top; ++q) {
                        Index& height = nodes[v.bias + q * pack].height;
                        height = std::max(height, wave + 1);
                        assert(height < n);
                        increment(height);
                    }
                    append(v.bias + top * pack);
                };
                const unsigned mask = u.in;
                if (mask & (1u << 13))
                    add(i, k + 1);
                // The hard arc reaches k-1 in every adjacent column. To
                // reach k requires a lateral residual or a diagonal reverse
                // residual one level below. Only a diagonal reverse residual
                // at k reaches k+1. Lower levels add nothing.
                const unsigned up = mask >> 9;
                unsigned same = mask >> 1;
                if (k > c.lo + 1)
                    same |= unsigned(nodes[t - pack].in) >> 9;
                for (int b = 0; b < 4; ++b) {
                    const Index j = c.adj[b];
                    if (j >= 0 && last[j] <= k) {
                        const Index gain = (up >> b) & 1;
                        const Index drop = (((same | up) >> b) & 1) == 0;
                        add(j, k + gain - drop);
                    }
                }
            }
        }
        for (Index i = 0; i < static_cast<Index>(g.columns.size()); ++i) {
            const auto& c = g.columns[i];
            if (c.size())
                for (Index k = last[i] + 1; k <= c.hi; ++k)
                    nodes[c.bias + k * pack].height = n;
        }
        stop = n;
        return reached;
    }

    // Exact reverse distance to an unsaturated sink terminal.
    Index standard()
    {
        std::fill(histogram.begin(), histogram.end(), 0);
        Index tail = 0;
        pending = first = 0;
        for (Index i = 0; i < n; ++i) {
            Node& v = nodes[i];
            v.height = n;
            if (v.excess < 0) {
                v.height = 0;
                append(i);
                ++tail;
                ++histogram[0];
            }
        }
        while (pending) {
            Index i = pop();
            const Node& u = nodes[i];
            const Index* step = g.columns[u.col].step;
            for (unsigned m = u.in; m; m &= m - 1) {
                const int dir = std::countr_zero(m);
                const Index t = i + step[dir];
                Node& v = nodes[t];
                if (v.height == n) {
                    v.height = u.height + 1;
                    increment(v.height);
                    append(t);
                    ++tail;
                }
            }
        }
        stop = n;
        return tail;
    }

    template <class Activate>
    void discharge(Index i, Activate activate)
    {
        Node& u = nodes[i];
        const Index* step = g.columns[u.col].step;
        while (u.excess > 0 && u.height < stop) {
            Index next = stop;
            for (unsigned m = u.out; m; m &= m - 1) {
                const int a = std::countr_zero(m);
                const Index j = i + step[a];
                Node& v = nodes[j];
                if (v.height + 1 != u.height) {
                    next = std::min(next, v.height);
                    continue;
                }
                int b = kReverse[a];
                Cap f = u.excess;
                bool saturated = false;
                if (a >= 1 && a <= 4) {
                    const bool positive = a & 1;
                    Storage& shared = arcs[positive ? i : j].cap[(a + 1) / 2];
                    const Cap available = positive ? Cap(shared) : Cap(2) * g.lambda - shared;
                    f = std::min(f, available);
                    saturated = f == available;
                    shared = Storage(positive ? shared - f : shared + f);
                } else if (a < 9) {
                    const int dir = a ? a - 2 : 0;
                    const Cap available = counter(i, dir);
                    f = std::min(f, available);
                    saturated = f == available;
                    assign(i, dir, available - f);
                } else {
                    const int dir = b ? b - 2 : 0;
                    const Cap reverse = counter(j, dir);
                    if constexpr (compact) {
                        if (reverse >= kMaxIndex - f)
                            throw NeedPlain{};
                    } else {
                        f = std::min(f, Cap(limit - reverse));
                        saturated = reverse + f == limit;
                    }
                    assign(j, dir, reverse + f);
                }
                assert(f > 0);
                if constexpr (compact)
                    if (v.excess > kMaxIndex - f)
                        throw NeedPlain{};
                enable(j, b, i);
                if (saturated)
                    disable(i, a, j);
                u.excess -= f;
                bool was_inactive = v.excess <= 0;
                v.excess += f;
                if (was_inactive && v.excess > 0)
                    activate(j);
                if (!u.excess)
                    return;
            }
            // An empty distance level separates all higher levels from the sink.
            if (--histogram[u.height] == 0)
                stop = u.height;
            if (next >= stop - 1) {
                // A node deferred by a finite gap can still have a path
                // through a neighbor at stop - 1. Keep the valid lower
                // bound, reserving n for proved disconnection.
                u.height = stop;
                return;
            }
            u.height = next + 1;
            increment(u.height);
        }
    }

public:
    // Plain counters retain the original dominating capacity. Packed
    // counters use kMaxIndex but abandon the attempt if an infinite hard
    // direction would ever become saturated.
    // Net preflow from the neighboring column into threshold (i,k).
    // Remove the initial symmetric capacity. One hard-constraint counter
    // enters from k-d, and the opposite counter goes to k+d.
    Wide incoming(Index i, Index k, int b) const
    {
        const auto& c = g.columns[i];
        const auto& v = g.columns[c.adj[b]];
        const Index t = c.bias + k * pack;
        Wide value = 0;
        if (g.lambda && v.lo < k && k <= v.hi) {
            value = (b & 1) ? Wide(g.lambda) - counter(v.bias + k * pack, 1 + b / 2)
                            : Wide(counter(t, 1 + b / 2)) - g.lambda;
        }
        if (v.lo < k - g.d && k - g.d <= v.hi)
            value += Wide(counter(t, 3 + b));
        if (v.lo - g.d < k && k <= v.hi - g.d)
            value -= Wide(counter(v.bias + (k + g.d) * pack, 3 + (b ^ 1)));
        return value;
    }

    explicit Lattice(Grid& grid)
        : g(grid)
        , n(arrange(grid, pack))
        , limit(compact ? Cap(kMaxIndex) : Cap(grid.total_bound + grid.edge_bound + 1))
        , nodes(n)
        , arcs(n)
        , queue(std::bit_ceil(std::min<std::size_t>(n, 4096)))
        , histogram(std::min<Index>(n, 1024))
        , last(g.d == 1 ? g.columns.size() : 0)
    {
        build();
    }

    void solve()
    {
        for (;;) {
            Index reached = relabel();
            assert(!pending);
            for (Index i = 0; i < n; ++i)
                if (nodes[i].excess > 0 && nodes[i].height < n)
                    append(i);
            // Only a new reverse search can establish termination. No
            // positive excess can still reach a terminal with capacity.
            if (!pending)
                break;
            auto activate = [&](Index i) { append(i); };
            const Wide budget = std::max<Wide>(64, Wide(reached));
            for (Wide work = 0; pending && work < budget; ++work) {
                const Index i = pop();
                discharge(i, activate);
            }
        }
        for (Index i = 0; i < static_cast<Index>(g.columns.size()); ++i) {
            const auto& c = g.columns[i];
            if (c.size()) {
                Index k = c.hi;
                while (k > c.lo && nodes[c.bias + k * pack].height == n)
                    --k;
                g.labels[i] = k;
            }
        }
    }
};

template<class Observe>
void solve(Grid& g, Observe observe)
{
    if (!g.n)
        return;
    // Copy any information needed at block boundaries before releasing
    // the graph. The no-op observer in the regular solve is inlined away.
    auto finish = [&]<class Graph>() {
        Graph active(g);
        active.solve();
        observe(active);
    };
    // All initial finite counters fit. Large reverse residuals are exact
    // via sparse storage. On pressure or overflow, discard all residuals
    // and restart on the prepared intervals. Only solve's final pass writes
    // labels, and build initializes all offsets for newly connected arcs.
    if (g.edge_bound < 65535 && g.lambda < 32768) {
        try {
            finish.template operator()<Lattice<Index, true>>();
            return;
        } catch (const NeedPlain&) {
        }
    }
    if (g.edge_bound + g.total_bound < kMaxIndex)
        finish.template operator()<Lattice<Index>>();
    else
        finish.template operator()<Lattice<Wide>>();
}

void solve(Grid& g)
{
    solve(g, [](const auto&) {});
}

}  // namespace
}  // namespace vc::snap::compact
