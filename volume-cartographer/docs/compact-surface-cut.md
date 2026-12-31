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
   lists. Bound the total finite capacity before choosing a storage width.
   Reverse the graph and exchange the terminals. Reverse reachability from the
   sink at the end of preflow gives the smallest possible sink side. In the
   original orientation this is the smallest source side, exactly the
   pointwise smallest optimum returned by the reference solver on ties.

These arguments apply within the integer limits of both implementations.
Very sparse or oversized windows use the original solver. Each window sees
the same input pins, seam pins, retry rules and final step repair. The tiled
result remains an approximation to a global cut. Compare backends with the
**same** tile settings. Greedy selection bypasses both solvers.

## Performance envelope

One illustrative Release measurement used Clang 23 on an Apple M2, the
native reader and four M7 development patches, two each from PHerc0139 and
PHerc0814. Each geometry was sampled at all three settings below, once per
backend in a fresh process, with execution order balanced within each setting.
The 201² seeds use the same physical spans at higher sampling density.
OpenCV and the reader were set to one worker. All 214,092 XYZ triplets and
shifts, and all 12 deterministic reports, matched byte for byte.

| Side, radius, step bound | Reference CPU seconds | Compact CPU seconds | CPU ratio | Mean peak MiB, reference → compact |
|---|---:|---:|---:|---:|
| 81, 10, 1 | 1.689 (0.514 / 1.773 / 2.697) | 0.387 (0.258 / 0.380 / 0.527) | 4.37× | 136.2 → 59.0 |
| 81, 42, 2 | 19.364 (9.546 / 17.243 / 33.422) | 1.520 (1.203 / 1.480 / 1.916) | 12.74× | 399.1 → 113.4 |
| 201, 10, 1 | 36.147 (3.980 / 35.921 / 68.767) | 3.317 (1.236 / 3.630 / 4.770) | 10.90× | 545.7 → 119.4 |

CPU cells give the mean followed by minimum, median and maximum. Ratios divide
the sums before rounding. These four patches measure a narrow workload.
Expect different ratios as grid size, masking, signal, storage and thread
counts change. They do not predict whole-application throughput.

A main-thread sampling profile of a deep search placed 1,423 of 2,813 samples
in `solveSubgridExact` and 1,305 in `CsrDinic::dfs` as leaf functions. A
shorter compact profile still spent most samples in the solve, with additional
work visible in decompression and sampling. Sample counts identify hotspots.
They are not paired timings. The compact lattice targets allocation, graph
construction and traversal, leaving the image sampling and objective intact.
