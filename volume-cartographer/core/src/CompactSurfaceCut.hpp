#pragma once

// Private implementation of an exact surface cut. Each true threshold
// represents label >= k. Reverse the network and swap terminals so that the
// vertices reaching the sink after preflow give the original minimum source
// set. This chooses the pointwise smallest optimal labeling on exact ties.
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vc::snap::compact
{
namespace
{

using Index = int32_t;
using Wide = int64_t;
using Quantize = int32_t (*)(double);
constexpr Index kMaxIndex = std::numeric_limits<Index>::max();

// Direction 0 points down the column, 1..4 across at the same layer,
// 5..8 along the reverse of a hard step constraint, 9..12 along that
// constraint, and 13 up the column. Each reverse pair shares a fixed sum.
constexpr int kReverse[14] = {13, 2, 1, 4, 3, 10, 9, 12, 11, 6, 5, 8, 7, 0};

struct Column {
    Index lo = 0, hi = 0, bias = 0;  // indices bias + k are used for lo < k <= hi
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
        std::vector<uint8_t> in_queue(cells);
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
            u.hi = K - 1;
            const Index pin = pinAt(i);
            if (pin >= 0) {
                u.lo = u.hi = pin;
                enqueue(i);
            }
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
                const Wide bound = 2 * Wide(max_abs) + 4 * Wide(lambda) * std::min(d, u.size());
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
template <typename Cap>
class Lattice
{
    struct Node {
        Index height = 0, col = 0;
        uint16_t in = 0, out = 0;
        Cap excess = 0;
        Cap cap[9] = {};  // down, four lateral, four reversed hard arcs
    };
    Grid& g;
    Index n;
    Cap limit;
    std::vector<Node> nodes;
    std::vector<Index> queue, histogram;
    Index stop = 0;

    void enable(Index u, int a, Index v)
    {
        nodes[u].out |= uint16_t(1u << a);
        nodes[v].in |= uint16_t(1u << kReverse[a]);
    }
    void disable(Index u, int a, Index v)
    {
        nodes[u].out &= uint16_t(~(1u << a));
        nodes[v].in &= uint16_t(~(1u << kReverse[a]));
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
                nodes[u.bias + k].col = i;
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
            nodes[u.bias + u.hi].excess = Cap(cost[u.hi] - mn);
            nodes[u.bias + u.lo + 1].excess -= Cap(cost[u.lo] - mn);
            for (Index k = u.lo + 1; k <= u.hi; ++k) {
                Index t = u.bias + k;
                if (k > u.lo + 1) {
                    nodes[t].cap[0] = Cap(cost[k - 1] - mn);
                    if (nodes[t].cap[0])
                        connect(t, 0, t - 1);
                    connect(t - 1, 13, t);
                }
                for (int dir = 0; dir < 4; ++dir) {
                    Index j = u.adj[dir];
                    if (j < 0)
                        continue;
                    const Column& v = g.columns[j];
                    if (g.lambda && v.lo < k && k <= v.hi) {
                        nodes[t].cap[1 + dir] = Cap(g.lambda);
                        connect(t, 1 + dir, v.bias + k);
                    }
                    if (k <= v.hi - g.d && k > v.lo - g.d) {
                        connect(t, 9 + dir, v.bias + (k + g.d));
                    }
                }
            }
        }
    }

    // Exact reverse distance to an unsaturated sink terminal.
    Index relabel()
    {
        std::fill(histogram.begin(), histogram.end(), 0);
        Index tail = 0;
        for (Index i = 0; i < n; ++i) {
            Node& v = nodes[i];
            v.height = n;
            if (v.excess < 0) {
                v.height = 0;
                queue[tail++] = i;
                ++histogram[0];
            }
        }
        for (Index j = 0; j < tail; ++j) {
            Index i = queue[j];
            const Node& u = nodes[i];
            const Index* step = g.columns[u.col].step;
            for (unsigned m = u.in; m; m &= m - 1) {
                const int dir = std::countr_zero(m);
                const Index t = i + step[dir];
                Node& v = nodes[t];
                if (v.height == n) {
                    v.height = u.height + 1;
                    ++histogram[v.height];
                    queue[tail++] = t;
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
                Cap f = std::min(u.excess, a < 9 ? u.cap[a] : Cap(limit - v.cap[b]));
                assert(f > 0);
                if (a < 9)
                    u.cap[a] -= f;
                if (b < 9)
                    v.cap[b] += f;
                enable(j, b, i);
                if ((a < 9 ? u.cap[a] == 0 : v.cap[b] == limit))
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
                u.height = n;
                return;
            }
            u.height = next + 1;
            ++histogram[u.height];
        }
    }

public:
    // A hard residual pair may include a nonzero finite partner.
    // Its hard direction must still exceed the entire initial supply.
    explicit Lattice(Grid& grid)
        : g(grid)
        , n(grid.n)
        , limit(Cap(grid.total_bound + grid.edge_bound + 1))
        , nodes(n)
        , queue(n)
        , histogram(n)
    {
        build();
    }

    void solve()
    {
        for (;;) {
            Index reached = relabel();
            Index head = 0, pending = 0;
            for (Index idx = 0; idx < reached; ++idx) {
                Index i = queue[idx];
                if (nodes[i].excess > 0)
                    queue[pending++] = i;
            }
            // Only a new reverse search can establish termination. No
            // positive excess can still reach a terminal with capacity.
            if (!pending)
                break;
            auto activate = [&](Index i) {
                Index pos = static_cast<Index>((std::size_t(head) + pending) % n);
                queue[pos] = i;
                ++pending;
                assert(pending <= n);
            };
            const Wide budget = std::max<Wide>(64, Wide(4) * reached);
            for (Wide work = 0; pending && work < budget; ++work) {
                const Index i = queue[head];
                if (++head == n)
                    head = 0;
                --pending;
                discharge(i, activate);
            }
        }
        for (Index i = 0; i < n; ++i)
            if (nodes[i].height != n) {
                Index c = nodes[i].col;
                g.labels[c] = i - g.columns[c].bias;
            }
    }
};

void solve(Grid& g)
{
    if (!g.n)
        return;
    if (g.edge_bound + g.total_bound < kMaxIndex) {
        Lattice<Index>(g).solve();
    } else {
        Lattice<Wide>(g).solve();
    }
}

}  // namespace
}  // namespace vc::snap::compact
