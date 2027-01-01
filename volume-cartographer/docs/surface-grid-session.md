# Exact surface updates after adding a guide

`vc::snap::SurfaceGridSession` adds a hard guide to a solved integer
surface. It owns a fixed cost volume, mask, pins and the pointwise least
global minimizer. An update either proves that a local result can be
spliced into that field or runs another full solve. It retains no residual
network. If nothing else changes, repeated additions give the same labels
as solving the full grid with all accepted guides after each addition.

```cpp
#include "vc/core/util/SurfaceGridSession.hpp"

constexpr int h = 81, w = 81, k = 21;
std::vector<float> costs(h*w*k, 1.0f);
for (int i = 0; i < h*w; ++i) costs[i*k + 10] = 0.0f;
std::vector<std::uint8_t> valid(h*w, 1);
std::vector<std::int32_t> pins(h*w, -1);
pins.front() = pins.back() = 10;
vc::snap::SurfaceGridSession grid(h, w, k, costs, valid, pins);
const auto update = grid.addPin(40, 40, 12);
const auto center = grid.labels()[40*w + 40]; // 12
```

Indices are zero based. Adjacent valid vertices are connected along rows
and columns. A mask hole removes a vertex and its incident edges. No column
splits, sampling, smoothing of output coordinates or subvoxel adjustment
are performed. To replace or remove a pin, rebuild with the desired pins.
Also rebuild whenever costs, sampling, scaffold, mask or options change.

- `addPin(row, column, layer, initialRadius = 24, maxAttempts = 3)`
  accepts a previously free valid location. An invalid or infeasible
  request throws and leaves labels and pins untouched. A pin matching the
  old answer still constrains future calls.
- Each inconclusive crop doubles the radius. A zero attempt limit requests
  a full solve for a changed label. The report counts solves, pixels in the
  last solve and changed valid labels. A matching pin needs zero solves.
- The constructor and each returned solution use the integer objective of
  `solveOptimalSurfaceGrid` with `tile_size = 0`. Keep the old grid on
  allocation failure. Each successful update can invalidate views into the
  previous label buffer.

## Why the splice is exact

Use labels in `[0,K]`, with K one less than the layer count. Each edge has
a hard step limit d and a nonnegative cost λ times the absolute difference.
Unary costs can be nonconvex. Let a denote the previous least optimum,
p the new pin, and z the new least global optimum when feasible.

1. Feasibility is closed under pointwise minimum and maximum for identical
   pins. The energy of the two ordered fields sums to at most the energy
   of the original fields. Unary terms cancel, and uncrossing two pairs
   on an edge cannot increase the sum of absolute differences. Thus least
   minimizers exist. When a pin increases, min(a,z) respects the old pins
   and max(a,z) the new pins. Optimality and leastness give a ≤ z.
   A decrease gives z ≤ a by the same argument.
2. On the crop, mark every vertex with a valid neighbor outside it. These
   are the artificial boundary B. For an increase, fix the label at each
   boundary vertex i to the minimum of K and all
   `pin(q) + d * distance(q,i)` over reachable crop pins, including p.
   Use shortest paths inside the mask. This is the greatest feasible
   extension because each bound is d-Lipschitz and follows from the hard
   constraints. Check it at every pin. Reverse the label axis to get the
   least feasible extension for a decrease.
3. Solve the crop with those boundary pins, taking its **least** optimum b
   in the original label order. With its own boundary fixed, z restricts
   to the least conditional optimum in the crop by replacement. Ordered
   boundary values imply ordered least optima by the min/max argument.
   Hence z ≤ b on the crop for an increase, and b ≤ z for a decrease.
4. Take the connected component C of `b != a` containing p. If C touches
   B, retry or solve globally. Otherwise install b on C only. Every outside
   neighbor of C is unchanged, so the splice is feasible. This proves
   existence of z even if feasibility was not checked globally in advance.
5. The global changes form one connected component containing p. A separate
   component could be exchanged between a and z without affecting the pin
   or feasibility. Its energy change must be zero by optimality in both
   directions, and leastness would force agreement. Within the crop, every
   global change is also a disagreement of b and a by step 3. Thus no global
   change can leave C without first meeting B. Both b and z now restrict
   to least solutions of the same conditional problem on C, so they agree.

Freezing B to the old labels would be unsafe. On a three-vertex path with
binary labels, zero unary costs and d = λ = 1, the old least field is 000.
Pin the first vertex to 1. Freezing the second to 0 can return 100 when
the new unique optimum is 111.

The comparison uses standard [submodular minimization on a lattice](https://doi.org/10.1287/opre.26.2.305).
For related work on reusing graph-cut state see [Kohli and Torr](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/iccv05.pdf).

## Reproduce the comparison

Follow the [Release build instructions](compact-surface-cut.md) with
`VC_TESTING=ON`. The additional benchmark is optional on macOS and Linux.

```sh
cmake --build reference --target test_snap_surface surface_pin_bench
cmake --build compact --target test_snap_surface surface_pin_bench
ctest --test-dir reference -R '^test_snap_surface$' --output-on-failure
ctest --test-dir compact -R '^test_snap_surface$' --output-on-failure
reference/bin/surface_pin_bench 81
compact/bin/surface_pin_bench 81
```

The benchmark uses a generated two-basin cost volume. It checks all labels
and pins after each of 16 cumulative edits against a fresh full solve.
Both arms run first equally often. Optional sides are 81, 161 and 321.
Initialization includes owning the inputs and computing the first optimum.
The separate reference check at initialization is outside both edit times.
A hard edit can force the full solve after several attempts. A fast edit
does not establish which physical sheet a point belongs to.

### When to use it

Prefer a full solve on small grids with the default graph. The extremal
boundary can make a small crop harder to solve than the original. The
compact solver can omit fixed columns and much of the infeasible search
range. The same schedule was faster with that build on this fixture.

The following are CPU seconds on one shared Apple M2, Release settings.
Each row averages two invocations, reversing the build order the second
time. The 16 updates include all unsuccessful crops. The ratio divides
the full solve time by the incremental time for the edits alone.
Initialization is separate. All checked labels and pins matched, including
the default build where the full solver was faster.

| Side | Build | Initialize | Recompute 16 | Update 16 | Ratio | Local solves |
|---|---|---:|---:|---:|---:|---:|
| 81 | default | 0.039 | 1.115 | 2.278 | 0.49× | 36 |
| 81 | compact | 0.028 | 0.512 | 0.204 | 2.51× | 36 |
| 161 | default | 0.252 | 6.093 | 8.312 | 0.73× | 38 |
| 161 | compact | 0.219 | 4.074 | 0.702 | 5.80× | 38 |

All edits finished without full fallback in this example. The synthetic
costs describe no particular scan. Timing excludes sampling and any
coordinate reconstruction. Report both timing arms and fallback counts
when testing a different workload.
