#pragma once

// Incremental, exact addition of one hard guide. Four-neighbor grid only.
// The previous field MUST be the pointwise least global optimum for these
// same costs, mask, step cap, smoothness and old pins. A tiled result,
// a subvoxel field or a previous field from a changed cost volume is invalid.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace local_pin {

struct Result {
    std::vector<int32_t> labels;
    int attempts = 0;
    int lastArea = 0;
    int changed = 0;
    bool full = false;
};

template<class Visit>
void neighbors(int i, int w, int n, Visit visit)
{
    if (i % w) visit(i - 1);
    if (i % w < w - 1) visit(i + 1);
    if (i >= w) visit(i - w);
    if (i < n - w) visit(i + w);
}

inline void validate(int h, int w, int k, int step, const uint8_t* valid,
                     const int32_t* pins, const std::vector<int32_t>& z)
{
    const int n = h * w;
    if (z.size() != static_cast<std::size_t>(n))
        throw std::logic_error("wrong solution size");
    for (int i = 0; i < n; ++i) {
        if (!valid[i]) {
            if (z[i] != -1) throw std::logic_error("invalid vertex assigned");
            continue;
        }
        if (z[i] < 0 || z[i] >= k || (pins[i] >= 0 && z[i] != pins[i]))
            throw std::runtime_error("infeasible guide or invalid layer");
        neighbors(i, w, n, [&](int j) {
            if (i < j && valid[j] && std::abs(static_cast<int64_t>(z[i]) - z[j]) > step)
                throw std::runtime_error("infeasible guide or invalid step");
        });
    }
}

// solve(h,w,costs,valid,pins) must use an exact global graph and the same
// least-minimizer tie rule on EVERY rectangle, with no greedy or tile path.
template<class Solve>
Result add(int h, int w, int k, int step, const float* costs,
           const uint8_t* valid, const int32_t* pins, const int32_t* previous,
           int at, int target, int firstRadius, int localTries, Solve solve)
{
    constexpr auto maxInt = std::numeric_limits<int32_t>::max();
    if (h < 1 || w < 1 || k < 1 || h > (maxInt - 2) / k / w ||
        !costs || !valid || !pins || !previous || step < 0 ||
        at < 0 || at >= h*w || !valid[at] || pins[at] != -1 ||
        target < 0 || target >= k || previous[at] < 0 || previous[at] >= k ||
        firstRadius < 1 || localTries < 0)
        throw std::invalid_argument("invalid surface pin request");

    const int n = h*w;
    Result result;
    if (target == previous[at]) {
        result.labels.assign(previous, previous + n);
        return result;
    }
    const bool up = target > previous[at];
    const int row = at / w, col = at % w;
    int radius = firstRadius;
    for (int trial = 0; trial < localTries; ++trial) {
        const int r0 = std::max(0, row - radius), c0 = std::max(0, col - radius);
        const int r1 = row + 1 + std::min(h - row - 1, radius);
        const int c1 = col + 1 + std::min(w - col - 1, radius);
        const int rh = r1 - r0, rw = c1 - c0, count = rh * rw;
        if (count == n) break;
        ++result.attempts;
        result.lastArea = count;
        auto index = [&](int v) { return (r0 + v / rw) * w + c0 + v % rw; };
        const int root = (row - r0) * rw + col - c0;
        std::vector<float> sub(static_cast<std::size_t>(count) * k);
        std::vector<uint8_t> mask(count), border(count), seen(count);
        std::vector<int32_t> fixed(count), bound(count, k - 1);
        using Node = std::pair<int,int>;
        std::priority_queue<Node,std::vector<Node>,std::greater<Node>> queue;
        for (int v = 0; v < count; ++v) {
            const int i = index(v);
            mask[v] = valid[i];
            fixed[v] = -1;
            if (!mask[v]) continue;
            std::copy_n(costs + static_cast<std::size_t>(i)*k, k,
                        sub.data() + static_cast<std::size_t>(v)*k);
            fixed[v] = v == root ? target : pins[i];
            if (fixed[v] >= k) throw std::invalid_argument("invalid inherited guide");
            if (fixed[v] >= 0) {
                bound[v] = up ? fixed[v] : k - 1 - fixed[v];
                queue.emplace(bound[v], v);
            }
            neighbors(i, w, n, [&](int j) {
                if (valid[j] && (j/w < r0 || j/w >= r1 || j%w < c0 || j%w >= c1))
                    border[v] = 1;
            });
        }
        // Multi-source shortest paths on the actual mask. Reversing the
        // label axis switches between greatest and least feasible extensions.
        while (!queue.empty()) {
            const auto [b,v] = queue.top();
            queue.pop();
            if (b != bound[v] || step >= k - 1 - b) continue;
            const int next = b + step;
            neighbors(v, rw, count, [&](int q) {
                if (mask[q] && next < bound[q]) {
                    bound[q] = next;
                    queue.emplace(next, q);
                }
            });
        }
        for (int v = 0; v < count; ++v) {
            const int cap = up ? bound[v] : k - 1 - bound[v];
            if (fixed[v] >= 0 && fixed[v] != cap)
                throw std::invalid_argument("incompatible guides");
            if (border[v]) fixed[v] = cap;
        }
        auto b = solve(rh, rw, sub.data(), mask.data(), fixed.data());
        validate(rh, rw, k, step, mask.data(), fixed.data(), b);
        std::vector<int> component{root};
        seen[root] = 1;
        bool certified = true;
        for (std::size_t head = 0; head < component.size(); ++head) {
            const int v = component[head];
            if (border[v]) {
                certified = false;
                break;
            }
            neighbors(v, rw, count, [&](int q) {
                if (!seen[q] && mask[q] && b[q] != previous[index(q)]) {
                    component.push_back(q);
                    seen[q] = 1;
                }
            });
        }
        if (certified) {
            result.labels.assign(previous, previous + n);
            for (int v : component) result.labels[index(v)] = b[v];
            result.changed = static_cast<int>(component.size());
            return result;
        }
        if (radius >= std::max(h,w) / 2 + 1) break;
        radius *= 2;
    }
    // A touched border is inconclusive. The reference solve always decides.
    std::vector<int32_t> allPins(pins, pins + n);
    allPins[at] = target;
    ++result.attempts;
    result.lastArea = n;
    result.full = true;
    result.labels = solve(h, w, costs, valid, allPins.data());
    validate(h, w, k, step, valid, allPins.data(), result.labels);
    for (int i = 0; i < n; ++i) result.changed += result.labels[i] != previous[i];
    return result;
}

} // namespace local_pin
