# Streaming a tiled prediction snap

Use `--stream-tiles` to limit the profile buffers used when snapping a
large surface to a prediction volume. This is an opt-in memory tradeoff.
Reading overlapping regions can increase CPU time and reader traffic.
Use stable inputs, preferably local or cached, for the entire call.

```sh
vc_snap_surface --input input.tifxyz --volume M7.zarr --level 0 \
  --mode prediction --tile-size 192 --tile-overlap 32 --stream-tiles \
  --search-radius 42 --max-delta 2 --dry-run --report preview.json
```

Check the prediction resolution and coordinate placement first. Use
`--volume-base-level` for predictions derived from a reduced volume level.
Use a fresh `--output` directory in place of `--dry-run` to save a result.
The JSON report identifies a request with `stream_tiles_requested` and
records whether the tile scheduler ran in `stream_tiles_active`.

## Contract

* The streaming entry point requires prediction mode, a positive tile size
  and graph cut. It rejects greedy and CT modes. The default CLI and the
  existing `snapSurface` API still use the full profile arrays.
* In C++, `vc::snap::snapSurfaceStreamed` accepts the same arguments as
  [snapSurface](../core/include/vc/core/util/SnapSurface.hpp). Both the
  opened Zarr array and the preconstructed reader level are supported.
  The options layout is unchanged. The two storage strategies work with
  either cut implementation. See [compact cuts](compact-surface-cut.md).
* Preserve tile size and overlap when comparing results. Tiling is an
  approximation to the global cut. Streaming preserves the original
  row-major schedule, seam pins, fallback and tie decisions. Changing
  the tile geometry can itself change the returned surface.
* A surface with at most `tile_size * tile_size` valid vertices retains a
  single graph, even if its bounding rectangle is larger. In that case,
  when fewer than one in eight positions are valid, the streaming entry
  point packs the rays in valid-vertex order for the sparse solver. The
  report's active flag then stays false because no tiles were scheduled.
  Empty surfaces still return without sampling.
* The volume, point mapping and interpolation must give consistent values
  on repeated reads. The byte comparisons below cover the CPU reader.
  They do not establish numerical equivalence across reader backends.
  Surface points and the optional shift matrix are published on success.

## Memory and reads

Normals are oriented once over the original surface. Recomputing normals
independently inside each tile would change the rays along the edges.
The reader samples a tile and its halo using the original points, normals
and valid mask. Cost and smoothing arrays are local to the same window.
The solver still addresses pins and component boundaries in the full grid.
Only each core's labels, original center signals and selected shifts survive
to the next tile.

If a seam is infeasible, the ordinary scheduler can retry with a wider
halo and subsequently repair the discrete labels. With subvoxel refinement,
only cores whose labels were changed by repair are sampled again. The
final point update and signal statistics are computed in the original
order. A final single-layer read measures the signal at the moved points.

For an H by W tiled surface with K offsets, B core size and R overlap, the
three large float buffers change from roughly `12 H W K` bytes to at most
`12 K (B + 2 max(R, 1))²` bytes, limited by the actual window. For example,
at 641 by 641 with K = 85, B = 192 and R = 32, this part alone changes
from about 400 MiB to at most 64 MiB. Additional memory for the graph,
reader cache, full-frame geometry, masks, labels and metrics is still
needed. Use measured process peaks when budgeting memory.

## Reproduce a comparison

Build the test-only `snap_bench` target as described in
[compact cuts](compact-surface-cut.md). Use a local array and an
N by N row-major little-endian float32 XYZ input. Both commands pin the
four corners and call the public API through the real reader. Choose new
output prefixes. Keep the command's timing and activity counters separate
from the three deterministic files.

```sh
compact/bin/snap_bench M7.zarr/0 seed.f32 641 42 2 normal > normal.run
compact/bin/snap_bench M7.zarr/0 seed.f32 641 42 2 streamed --stream-tiles > streamed.run
for ext in xyz.f32 shifts.f32 json
do
  cmp "normal.$ext" "streamed.$ext" || exit 1
done
```

Use radius 10 and neighbor bound 1 for a shallower search. Optional
`--tile-size` and `--tile-overlap` set the same controls on either
benchmark call. The benchmark requires dense valid input. The regression
suite also covers holes, split components, a non-contiguous mask and
a late seam repair.

## Measured CPU reader tradeoff

Use streaming if reducing peak memory justifies some extra work. For a
large job with a slow backing store the extra reads may be expensive.
The standard path remains the default.

The comparison used a 641 × 641 guide-derived surface from each of
PHerc0139, PHerc0211, PHerc0306B, PHerc0343, PHerc0814 and PHerc0841.
Each has 410,881 valid sites. A fresh process per chart and method ran
the commands above on local M7 arrays. The comparison used an
Apple M2, Homebrew Clang 23.1.5, C++23 Release flags (`-O3 -DNDEBUG`),
the compact cut, one configured reader thread and one OpenMP thread.
The reader may also use its own workers. The changed sources were built
with the existing CMake compilation and link commands. The measurement
covers the public snap call and excludes file output.

At each radius there were six observations per arm, one on each chart.
The order of the three methods rotated through all six permutations.
The baseline at `e8ac43b67`, the current ordinary call and the current
streamed call wrote identical XYZ, shifts and deterministic report files
for every chart at both radii. Across both settings that covers 4,930,572
returned positions per arm. The two radii are different experiments.

| Radius, neighbor bound | Method | Mean peak MiB | Peak min / median / max MiB | CPU min / median / max s | Total CPU s | Total elapsed s | Completed reads |
|---|---|---:|---:|---:|---:|---:|---:|
| 10, 1 | Baseline | 295.2 | 276.0 / 299.6 / 312.8 | 12.92 / 19.35 / 25.14 | 119.95 | 113.61 | 3942 |
| 10, 1 | Ordinary | 295.2 | 274.5 / 297.2 / 310.7 | 12.84 / 19.22 / 23.06 | 113.83 | 105.73 | 3925 |
| 10, 1 | Streamed | 191.4 | 179.9 / 190.7 / 207.2 | 14.18 / 20.88 / 24.88 | 123.98 | 115.73 | 4901 |
| 42, 2 | Baseline | 716.2 | 693.3 / 718.5 / 733.7 | 60.68 / 91.35 / 137.20 | 561.29 | 573.52 | 4743 |
| 42, 2 | Ordinary | 703.0 | 665.5 / 709.2 / 720.8 | 55.78 / 78.13 / 130.99 | 499.54 | 515.92 | 4750 |
| 42, 2 | Streamed | 414.2 | 402.9 / 411.9 / 432.0 | 64.15 / 94.58 / 147.20 | 590.11 | 588.18 | 6120 |

Relative to ordinary, mean peak fell 35.2% at radius 10 and 41.1% at
radius 42. CPU time increased 8.9% and 18.1% respectively.
Completed reader operations increased 24.9% and 28.8%. The size of each
read may vary. On this shared machine, CPU and
elapsed times vary with contention and filesystem caching. No claim
about improved sheet accuracy follows from the byte comparison.

For a separate check on PHerc0306B at radius 10, sampling both processes
for three seconds at 5 ms intervals showed work in the compact graph
solver, Zstandard decompression and point interpolation. The ordinary
run recorded 187 top-of-stack samples in the compact solver and 240 in
`ZSTD_decompressSequences`. The streamed run recorded 379 and 87.
Idle worker waits are excluded from these counts. This short early
window cannot estimate whole-call fractions. Both profiled outputs
matched their unprofiled files.

The inputs came from the [Vesuvius Challenge dataset](https://scrollprize.org/data#how-to-cite).
See Giorgio Angelotti et al., *Vesuvius Challenge - CT Scans of Herculaneum
Papyri*, Vesuvius Challenge. Users must obtain their own inputs under the
[data terms](https://dl.ash2txt.org/LICENSE.txt).
