# Compact graph cuts for surface snapping

`-DVC_SNAP_COMPACT_CUT=ON` selects a lower-memory exact cut inside
`snapSurface`. The default is OFF. The public API, CLI arguments and on-disk
format stay the same. Use the same input, flags, compiler and build type when
checking two backends. Inspect CT and neighboring layers as usual. Matching the
discrete optimum does not identify a physical sheet.

## Build and compare

From `volume-cartographer`, with the usual Villa dependencies installed, build
two Release configurations. The optional benchmark is a test-only target on
macOS and Linux, on little-endian hosts with IEEE binary32 floats.

```sh
cmake -S . -B reference -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVC_TESTING=ON -DVC_SNAP_COMPACT_CUT=OFF
cmake -S . -B compact -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVC_TESTING=ON -DVC_SNAP_COMPACT_CUT=ON
cmake --build reference --target test_snap_surface snap_bench
cmake --build compact --target test_snap_surface snap_bench vc_snap_surface
ctest --test-dir reference -R '^test_snap_surface$' --output-on-failure
ctest --test-dir compact -R '^test_snap_surface$' --output-on-failure
python3 core/test/check_snap_bench.py reference/bin/snap_bench compact/bin/snap_bench
```

The smoke check generates a small bright slab in a temporary directory, reads
it through `vc_reader`, checks four pins and a displaced center, then compares
all vertex coordinates, shifts and the deterministic report byte for byte.
It requires only the Python standard library. The benchmark is excluded from
normal builds. Use a fresh output prefix for every invocation.

For local scan data, pass a registered **level-zero array** directory and a
dense square seed. Each point is three little-endian float32 XYZ values in
level-zero voxels, in row-major order, with no header. The next three arguments
are side length, radius (10 or 42) and maximum label step (1 or 2). The final
argument is the output prefix. The four corners are fixed at zero normal
offset. The benchmark uses prediction mode, a one-voxel step, defaults of
0.08 smoothing and 0.15 anchoring, tile size 192, overlap 32 and subvoxel
refinement.

```sh
reference/bin/snap_bench M7.zarr/0 seed.f32 81 42 2 ref > ref.run
compact/bin/snap_bench M7.zarr/0 seed.f32 81 42 2 opt > opt.run
cmp ref.xyz.f32 opt.xyz.f32
cmp ref.shifts.f32 opt.shifts.f32
cmp ref.json opt.json
```

The JSON on stdout includes timing and process peak resident memory. These
counters vary and are excluded from the three comparison files. Timing covers
the public `snapSurface` call, including volume sampling, costs, cuts, subvoxel
adjustments and report calculation. It excludes process startup, opening the
array and saving outputs. Peak RSS includes the process and reader. Use fresh
processes and alternate execution order. The seed and output files contain
scan geometry. Keep them with the licensed data.

## Why the labels agree

Each true threshold at layer k means that a label is at least k. The unary
term is the existing integer cost at that label. Adjacent columns pay the
quantized smoothness weight times the absolute label difference, subject to
a hard maximum step. Invalid pixels and split columns keep the same adjacency
rules. The quantization remains unchanged.

1. Propagate lower and upper label bounds outward from fixed labels using the
   maximum step. Every feasible set of labels stays in the narrowed ranges.
   Empty ranges detect infeasible pins. At convergence the lower endpoints
   themselves satisfy every step constraint.
2. Keep only the thresholds that can change. If a neighbor is restricted to
   the interval [l, u], add the smoothness weight times the distance of the
   label to [l, u] to its unary cost. Connect only the free thresholds shared
   by the two intervals. These two endpoint penalties and the shared
   disagreements recover the original absolute difference up to a constant
   for disjoint intervals.
3. Store residual capacities on a fixed lattice instead of explicit edge
   lists. Bound the initial supply and the range of a single finite counter
   before choosing a storage width.
   Reverse the graph and exchange the terminals. Reverse reachability from the
   sink at the end of preflow gives the smallest possible sink side. In the
   original orientation this is the smallest source side, exactly the
   pointwise smallest optimum returned by the reference solver on ties.

These arguments apply within the integer limits of both implementations.
Very sparse or oversized windows use the original solver. Each window sees
the same input pins, seam pins, retry rules and final step repair. The tiled
result remains an approximation to a global cut. Compare backends with the
**same** tile settings. Greedy selection bypasses both solvers.

## Storage and traversal

* A lateral pair has constant total residual capacity twice the quantized
  smoothness charge. Store its leftward or upward-row value once and obtain
  the opposite value by subtraction. Each free threshold needs seven counters.
* If the bound on finite initial counters and twice the smoothness charge
  are both below 65,535, a short counter stores small values and reserves
  that code for an exact sparse value. An exhausted table, a threatened excess overflow or saturation of
  a hard direction abandons this attempt. Rebuild on the same intervals with
  32- or 64-bit counters using the finite-capacity bound. Only a successful
  solve publishes final labels.
* Thresholds at like depths in eight nearby columns are laid out together
  when padding costs at most one eighth of the unpadded lattice. Otherwise
  each column is contiguous. A padded slot has no edges or excess.
* With a unit step bound and intact hard arcs, reverse reachability in each
  column is a prefix. A reverse move to a lower level in that column is
  always possible. A reached top at level k can reach at least k−1 in a
  neighboring column when that threshold is free. Propagated upper endpoints
  differ by at most one, so only moves from the top and the level immediately
  below it can extend the neighbor farther. The search queues each prefix
  increase. Larger step bounds, zero steps and depleted hard arcs use the
  full reverse search.
* Treating descent inside the column as free gives a lower bound on
  residual distance. Every residual edge still satisfies h(u) ≤ h(v) + 1.
  Taking the maximum with previously valid heights preserves this condition.
  A gap can defer a reachable vertex. Preserve the lower bound at that
  height until the next search establishes reachability. Only a fresh
  reverse search with no reachable positive excess ends the solve.

## Performance envelope

One development benchmark used Clang 23 on an Apple M2, the native reader
and four M7 patches, two each from PHerc0139 and PHerc0814. Each patch was
sampled at all three settings below. The 201² seeds use the same physical
spans at higher sampling density. OpenCV and the reader used one worker.
Each implementation ran three times per case in fresh processes. Order was
balanced within each setting and rotated across trials. The table compares
the default build with the opt-in build on the same input. A third arm used
the preceding compact implementation.
All 214,092 XYZ triplets and shifts, and all 12 deterministic reports,
matched byte for byte on every trial.

| Side, radius, step bound | Default CPU seconds | Compact CPU seconds | CPU ratio | Mean peak MiB, default → compact |
|---|---:|---:|---:|---:|
| 81, 10, 1 | 1.959 (0.374 / 1.928 / 3.538) | 0.288 (0.169 / 0.259 / 0.447) | 6.79× | 138.3 → 64.7 |
| 81, 42, 2 | 22.995 (5.625 / 19.485 / 45.749) | 0.928 (0.412 / 0.885 / 1.511) | 24.78× | 400.5 → 98.1 |
| 201, 10, 1 | 39.390 (5.743 / 41.117 / 72.777) | 1.903 (0.931 / 1.995 / 2.582) | 20.70× | 546.1 → 94.5 |

CPU cells give the mean followed by minimum, median and maximum. Ratios divide
the sums before rounding. Over these 36 calls per arm the default used
772.13 CPU seconds, the preceding compact version used 64.12 and the current
opt-in solver used 37.44. These four patches measure a narrow workload.
Expect different ratios as grid size, masking, signal, storage and thread
counts change. The benchmark excludes the rest of the application.

A main-thread sampling profile of a deep search placed 1,423 of 2,813 samples
in `solveSubgridExact` and 1,305 in `CsrDinic::dfs` as leaf functions. A
shorter compact profile still spent most samples in the solve, with additional
work visible in decompression and sampling. Sample counts identify hotspots.
The compact lattice targets allocation, graph construction and traversal,
leaving the image sampling and objective intact.

### Six-scroll comparison

On the same machine, a second comparison used the 81 × 81 setting across
96 archived M7 patches from PHerc0139, PHerc0211, PHerc0306B, PHerc0343,
PHerc0814 and PHerc0841. The four examples above are part of this set.
Both builds ran once per patch, in fresh processes, with order alternated
within each scan. All 629,856 XYZ triplets and shifts and all 96 reports
matched byte for byte.

| Radius, step bound | Total CPU seconds, default → compact | Ratio | Median paired ratio | CPU wins | Mean peak MiB, default → compact |
|---|---:|---:|---:|---:|---:|
| 10, 1 | 263.20 → 32.55 | 8.09× | 7.34× | 96/96 | 139.5 → 67.0 |

At radius 10, dropping the initial four patches leaves an 8.12× ratio.
Dropping one entire scan at a time gives 7.51–8.48×. These measurements
describe the cost of reproducing the same surface on this finite workload.
They do not measure reconstruction quality or end-to-end annotation speed.

The inputs came from the [Vesuvius Challenge dataset](https://scrollprize.org/data#how-to-cite).
See Giorgio Angelotti et al., *Vesuvius Challenge - CT Scans of Herculaneum
Papyri*, Vesuvius Challenge. Users must obtain their own inputs under the
[data terms](https://dl.ash2txt.org/LICENSE.txt).
