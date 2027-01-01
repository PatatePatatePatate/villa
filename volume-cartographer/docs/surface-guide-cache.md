# Updating and undoing surface guides with a cached cut

Use `vc::snap::SurfaceGuideCache` to try a guide, change several guides
and undo them without resampling the volume. The cache always starts from
an untiled compact solve. After a successful edit its integer labels match
the **pointwise least** optimum of a fresh solve with the current pins,
including on exact ties. This property concerns the chosen grid objective.
A misplaced guide can still select the wrong papyrus layer.

```cpp
#include "vc/core/util/SurfaceGuideCache.hpp"

int main()
{
    constexpr int n = 81, k = 21;
    std::vector<float> costs(n*n*k, 1.0f);
    for (int i = 0; i < n*n; ++i) costs[i*k+10] = 0.0f;
    std::vector<std::uint8_t> good(n*n, 1);
    std::vector<std::int32_t> fixed(n*n, -1);
    fixed.front() = fixed.back() = 10;
    vc::snap::SurfaceGuideCache grid(n, n, k, costs, good, fixed);
    auto first = grid.setPin(40, 40, 12);
    auto other = grid.previewFromBase(40, 40, 8);
    if (other.labels[40*n+40] != 8 || grid.labels()[40*n+40] != 12)
        return 1;
    grid.setPin(40, 40, 11);
    grid.setPin(20, 20, 9);
    grid.erasePin(40, 40);
    grid.reset();
    return first.changed > 0 && grid.labels() == grid.baseLabels() ? 0 : 1;
}
```

## Input contract

The cache owns the arrays. Move them in if the caller can release them.
Use row-major order with the layer index varying fastest. Every valid site
chooses a layer in `[0,k)`. A mask hole removes the site and its edges,
and has output label −1. A pin of −1 means free. Only free sites of the
original problem can be edited. The original pins stay fixed.

Round the unary costs and the smoothness weight to units of 0.0001, with
halfway cases rounded away from zero. Minimize the sum of the selected
integer costs plus the quantized nonnegative weight times the sum of
absolute label differences across valid four-neighbor edges. Each such
difference must be at most `maxStep`. There are no column splits.
Rebuild if the mask, sampling, base costs, original pins or constraints change.
Subvoxel refinement and surface geometry checks belong to the caller.

- Use 1 to 128 layers and at most 60 million samples including holes.
  Quantized valid costs must lie in ±1,000,000. The maximum quantized
  smoothness weight is 65,535.
- The block side is 16 by default and can range from 1 to 4,096. There
  may be at most 80 million directed crossing slots times layers.
  Smaller blocks permit smaller initial crops but need more boundary data.
- Invalid coordinates, masked or permanent pins, and infeasible requests
  throw `std::invalid_argument`. A failed edit leaves the current pins and
  labels intact. Size and arithmetic limits can raise `std::length_error`.
  Calls on a moved-from cache throw `std::logic_error`.
- `previewFromBase` always tests a **single** new guide against the
  original field and returns a full copy. `setPin` adds or replaces an
  extra guide. `erasePin` has no effect at an already free site.
  `reset` clears all extra guides. Read `pin` to distinguish a free
  vertex from an active guide that happens to match its current label.
- Reports count solves, pixels in the final solve, changed labels and
  whether a full solve was required. An edit restoring the base can
  change many labels with zero solves. `cacheBytes()` estimates retained
  state including mask, pins, labels, intervals and price tables.
  `costBytes()` reports the cost vector's capacity in bytes separately.
  Both exclude transient graphs and allocator overhead.

The [addition-only session](surface-grid-session.md) uses less persistent
state. It is an alternative if pin changes and removals are unnecessary.

## Why a crop can certify the whole solution

Write `a` for the least original optimum. Label fields satisfying the
same constraints are closed under pointwise minimum and maximum. Unary
costs cancel between the two ordered fields and uncrossing an edge
cannot increase their total absolute difference. Hence the least optimum
exists. The same argument for one new pin above its original label shows
the new least solution is at least `a` everywhere. The order reverses for
a decrease. Only single-guide previews use these one-sided restrictions.

### Prices at block boundaries

In the reversed threshold graph let `y[u]` be one when the label reaches
threshold `u`, so that the threshold lies on the sink side. Write `e` for
signed excess and `r` for directed residual capacity. Up to a constant
the cost of every feasible cut is

```text
sum_u e[u] y[u] + sum_(u,v) r[u,v] (1 - y[u]) y[v].
```

A push subtracts its amount from the tail excess and forward residual,
and adds it to the head excess and reverse residual. These changes
cancel for every cut. At termination the original sink set consists of
thresholds that can reach negative excess. It has no positive excess
and no incoming residual from its complement. With `A` the bits of `a`,
the cost gap from `a` is therefore a sum of nonnegative terms

```text
sum_u |e[u]| [y[u] != A[u]] + sum_(u,v) r[u,v] (1 - y[u]) y[v].
```

Every term vanishes at `a`. No conversion of the final preflow to a
conserving flow is necessary. For each disjoint crop S, keep only the
terms internal to S, including its excess terms. Their sum D(S) gives a
lower bound on the total gap, as does the sum of D over disjoint crops.

To recover D(S) up to a constant, internal pushes cancel. On a crossing
from i inside to j outside, add this unary to the internal grid energy

```text
P(i,j,x) = lambda * distance(x, [lo[j], hi[j]])
         + sum_{lo[i] < k <= x} net_inflow(i,k,from j).
```

The distance term accounts for the neighbor thresholds fixed by interval
propagation. Use the **original** intervals and the final signed crossing
flows for the prices. In the compact representation, subtract the initial
symmetric capacity when reading its net flow. The hard arc from layer
`k-d` enters and the reverse direction to `k+d` leaves. Count both even
for `d = 0`. Adding the stored price after quantization avoids rounding.
Subtracting the minimum for each directed profile changes a constant
only. A constant code or an 8, 16, 32 or 64 bit pool then stores its span
losslessly. Only crossings of block boundaries survive the first solve.

The base total capacity bound is limited to 2^48. Each hard counter
is bounded by 2^49 + 1 and the symmetric net term by 65,535. The span
of a price across up to 127 thresholds stays below 2^56, including the
distance term. Combining at most four such prices fits signed 64 bits.
Preparation checks the aggregate residual budget again for every crop.

### A closed change set

For each crop enforce all current guides, including those equal to
`a`, and the inherited intervals. Find its least D minimizer `b`.
A root is a guide whose target differs from `a`. Keep the components
of `b != a` containing roots. If any reaches a vertex with a valid
neighbor outside, enlarge on those sides and solve again. Absorb
overlapping stored rectangles and take their hull until disjoint.
After six inconclusive attempts, solve the full grid. Unaffected
rectangles keep their certificates. A region with no roots restores
the original labels immediately.

Each kept component has a ring of unchanged neighbors. Splice only those
components into `a`. This is feasible. Every internal term touching a
kept component has its value at `b` and every other term vanishes at
`a`. Thus the splice still achieves each local minimum. The omitted
terms vanish, so the splice attains the global lower bound.

To check ties, let `z` be the new least global optimum. Its restriction
to each crop minimizes D, and lies between `b` and the splice. All three
agree on the kept components and their rings. Every component where
`z` differs from `a` must contain a root. Otherwise exchanging that
component between the old and new solutions would preserve feasibility
and combined energy. Both exchanged fields would also be optimal in
their respective problems, contradicting leastness in one direction.
This proves the splice equals `z`.

Recording a new, already satisfied base-valued pin leaves this proof
intact. Even if the untrimmed crop answer violates that pin, the splice
still attains the same minimum and satisfies it. The new least crop
answer is bounded below by the old least crop answer and above by the
splice. Both bounds coincide on the retained components and rings.

## Replacing local data costs

A patch of newly measured depth profiles may change the best layer
several blocks away. To test it while keeping the original mask,
sampling frame, hard guides and pairwise terms, use
`previewCostsFromBase`. Recompute each replacement cost from the new
measurements in the original frame. Supply all layers at every site in
the rectangle, including finite placeholders for masked sites.

```cpp
// Inside main above, before returning, try a 3 by 5 patch of scores.
std::vector<float> profileCosts(3 * 5 * k, 1.0f);
for (int p = 0; p < 15; ++p)
    profileCosts[p * k + 11] = 0.0f;
auto trial = grid.previewCostsFromBase(39, 38, 3, 5, profileCosts);
if (trial.labels.size() != grid.labels().size()) {
    return 1;
}
```

The first two arguments give the zero-based top left. The result owns
a complete label vector and a report. Changed labels are counted
against the original optimum. The call ignores temporary guide edits
and leaves them intact. Repeated previews are independent. The usual
constructor bounds apply to every supplied cost. An empty rectangle,
out-of-range extent or incorrect vector size raises
`std::invalid_argument`. Pay for a full result copy even when the solve
stays local. Rebuild to adopt new costs permanently.

### Why changes in both directions are safe

Use the original energy `E`, its least minimizer `a` and the change in
unary energy `Δ` on the edited sites. Replacement costs are rounded
individually before taking differences. The change can have either sign.
By the [boundary argument](#prices-at-block-boundaries), the internal
nonnegative residual terms `D` on any aligned crop containing the edit
satisfy

```text
E(x) + Δ(x) − E(a) ≥ D(x restricted to the crop) + Δ(x).
```

Solve the right side for its least optimum `b`, keeping the original
feasible intervals. In the four-neighbor graph of sites where `b`
differs from `a`, retain every component meeting the edit. If any such
component has a valid neighbor beyond the crop, expand and retry.
Use a full solve after six inconclusive attempts.

Once closed, paste the retained components into `a` to obtain `s`.
All neighbors on their boundary are unchanged. The splice is feasible,
keeps the edited values from `b`, and can only discard nonnegative
internal terms. It therefore attains the crop minimum. Omitted residual
terms vanish, so it attains the global minimum too.

For ties, let `z` be the least new global optimum. Its restriction must
also attain the crop bound, hence `b ≤ z ≤ s` inside the crop. These
three agree on the retained components, their unchanged ring and all
edited sites. Restore the retained components in `z` to their old
values, obtaining a feasible `q ≤ a`. By cancellation across the ring,

```text
E(q) − E(a) = E(z) + Δ(z) − E(s) − Δ(s) = 0.
```

Leastness of `a` gives `q = a`. Thus `z = s`, including for empty
changes and disconnected masks. This certificate applies to the
discrete model. A physically incorrect surface can still optimize it.

The `test_surface_cost_preview` target checks the least optimum by
enumeration, compares rectangles against fresh full solves and verifies
a tie where one altered site changes 863 other labels. To run it without
the application dependencies, start in `volume-cartographer`.

```sh
d=$(mktemp -d)
c++ -std=c++20 -O3 -ffp-contract=off -Icore/include \
    core/src/SurfaceGuideCache.cpp core/test/test_surface_cost_preview.cpp \
    -o "$d/test_surface_cost_preview"
"$d/test_surface_cost_preview"
```

## Standalone check

From `volume-cartographer`, a C++20 compiler and a POSIX process clock
are sufficient. No scan files or application dependencies are needed.

```sh
d=$(mktemp -d)
c++ -std=c++20 -O3 -DNDEBUG -ffp-contract=off -Icore/include \
    core/src/SurfaceGuideCache.cpp core/test/surface_cache_bench.cpp \
    -o "$d/surface_cache_bench"
"$d/surface_cache_bench" 81
"$d/surface_cache_bench" 161
```

The optional CMake target is `surface_cache_bench` on macOS and Linux.
The deterministic 21-layer grid contains two competing cost basins
and regularly spaced original guides. The benchmark checks the whole
initial field and each of 16 additions, four independent previews,
four replacements and 16 erasures. It verifies change counts, preview
isolation and final restoration. The comparison uses a direct full
compact solve with borrowed costs after every operation. Execution
order alternates. Cost generation, checks and output are outside the
timers. The cache construction includes copying the input costs.

Example totals for three runs on an Apple M2 with Apple Clang 21,
including one initial solve in each run, are shown below. Every field
matched. All 40 operations per run used a crop or restored labels
without solving. The sequence is identical across repetitions.

| Grid | Full CPU s | Cached CPU s | CPU ratio | Full wall s | Cached wall s |
|---|---:|---:|---:|---:|---:|
| 81 × 81 | 3.797 | 1.853 | 2.05× | 3.804 | 1.984 |
| 161 × 161 | 15.891 | 0.540 | 29.44× | 16.127 | 0.540 |

On the smaller grid the same 16 sites are closer to each other.
The solver revisited larger merged regions and spent more time on
updates in absolute terms. These figures apply to the generated case.

These edits can merge many crops into one large rectangle. A sequence
that repeatedly forces large changes can cost more than full solves.
Benchmark the expected guide locations, amplitudes and layer count
before choosing a cache configuration.

CPU seconds per run for the same three trials on the M2 are below.

| Grid | Solver | Mean | Min | Median | Max |
|---|---|---:|---:|---:|---:|
| 81 × 81 | full | 1.26565 | 1.16306 | 1.30555 | 1.32834 |
| 81 × 81 | cache | 0.61764 | 0.56529 | 0.62361 | 0.66402 |
| 161 × 161 | full | 5.29713 | 5.03656 | 5.35980 | 5.49503 |
| 161 × 161 | cache | 0.17990 | 0.15963 | 0.18841 | 0.19166 |

## Cumulative replay with sampled costs

A separate Linux check used one previously traced PHerc0306B chart.
The 641 × 641 grid used M7 profile costs, unit maximum step,
0.08 smoothness, blocks of 16, and 81 fixed center labels at multiples
of 80 on both axes. Both arms started from the same resident costs.
The reference was the untiled compact solver at `1d53b8500`.
The cache owns a copy of the costs. Both arms include returning a full field of 410,881 labels.
Sampling, geometry construction, comparisons and file I/O are excluded.

The simulated edits follow a widely spaced pattern. For indices i, j
from 0 to 3 in row-major order use row 40 + 160i and column 40 + 160j.
Add one guide at the original optimal label plus an offset. With 21
layers take entry (i + j) mod 4 of [1, −1, 4, −4], starting at zero.
With 85 layers use the four diagonal sites only, taking entry i. Keep
each guide in place while adding the next. Balance which arm runs first
within each sequence. The host was an AMD EPYC 9V74 running GCC 14.2
with C++20, `-O3 -DNDEBUG -ffp-contract=off`, one worker, one pass
per setting.

| Layers | Edits | Full setup s | Full edits s | Cache setup s | Cached edits s | CPU ratio including setup | Wall ratio including setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 16 | 20.057 | 281.099 | 18.384 | 0.131 | 16.27× | 16.27× |
| 85 | 4 | 150.059 | 536.085 | 144.460 | 0.036 | 4.75× | 4.75× |

All times in the previous table are process CPU seconds except the
last column, which compares elapsed times. The next table describes
variation **between different updates**. Each observation is a single
edit after setup, in CPU milliseconds.

| Layers | Solver | Mean | Min | Median | Max |
|---|---|---:|---:|---:|---:|
| 21 | full | 17568.69 | 15676.98 | 17448.73 | 19072.30 |
| 21 | cache | 8.20 | 0.91 | 2.34 | 47.30 |
| 85 | full | 134021.21 | 126017.98 | 133570.72 | 142925.44 |
| 85 | cache | 8.88 | 2.38 | 8.49 | 16.16 |

Both initial fields and every cumulative result matched byte for byte.
All 20 edits changed labels and none needed a full fallback. The largest
final crops covered 2,304 sites at 21 layers and 512 at 85 layers.
The peak retained cache estimates across the forward edits were 11.83
and 28.35 MiB, plus 32.92 and 133.23 MiB of owned costs respectively.
These estimates exclude transient memory needed to build or solve a cut.

The short sequences favor the cache because the edits have compact
effects. They measure repeatability of a discrete solve on one chart.
They do not measure tracing quality, user time, or recovered text.
