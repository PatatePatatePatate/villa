# Correct a snapped surface with a sequence of guides

Use `--guide-script` with `vc_snap_surface` to apply several constraints
in the original normal frame. The command samples the volume once and
saves only the final surface. Its JSON report describes the discrete
changes after **each** operation. This can help check conflicting edits
or find a change that affects more of the sheet than intended.

## First use

With the project dependencies installed, run these commands from
`volume-cartographer`.

```sh
cmake -S . -B compact -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVC_TESTING=ON -DVC_SNAP_COMPACT_CUT=ON
cmake --build compact --target vc_snap_surface test_snap_surface
ctest --test-dir compact -R '^test_snap_surface$' --output-on-failure
```

The example assumes a compatible level-zero prediction volume and a
dense tifxyz surface at least 161 rows and columns wide. Replace these
paths and guide positions with your own. Choose a new output directory
and put reports outside all surface and volume directories.

```sh
cat > guides.json <<'EOF'
[
  [80,80,5],  [40,40,-4], [120,120,0], [40,120,-5],
  [120,40,4], [40,40,-4], [80,80,-3],  [120,120,null],
  [120,40,1], [40,120,null], [80,80,0], [40,120,2]
]
EOF
compact/bin/vc_snap_surface --input input.tifxyz --volume M7.zarr \
  --level 0 --volume-base-level 0 --mode prediction --threads 1 \
  --tile-size 0 --search-radius 10 --step 1 --max-delta 1 \
  --guide-script guides.json --dry-run --report preview.json
```

Inspect the preview, then replace `--dry-run --report preview.json` with
`--output revised.tifxyz --report revised.json` to save a new surface.
A new invocation starts from its supplied mesh. Use the same input for
a replay. Using the revised mesh as input would change the sampling frame.

## Semantics

* Each entry contains zero-based **row, column, signed offset**.
  The offset is an integer number of sampling steps along the oriented
  normal of the original surface. A value of `-3` with `--step 0.5`
  constrains the point to −1.5 level-zero voxels from its original XYZ.
  Check the normal direction on the scan before choosing a sign.
* An integer adds or replaces a constraint. Zero pins the original point.
  JSON `null` removes an extra constraint. Erasure permits the optimizer
  to move the point again. It need not restore the previous position.
  Do not use a quoted value, a decimal, or an empty array.
* The report's `guide_steps` entries preserve request order. `before`
  and `after` are signed discrete offsets at the requested vertex.
  `changed` counts all vertices whose discrete label changed. An edit
  with zero label changes can still suppress a subvoxel adjustment.
  `solves` counts cut solves during that update. `last_area` is the
  size of the last solve rectangle, and `used_full_grid` indicates a
  full recomputation. These counters exclude the initial solve.
* One global graph is required. Set `--tile-size 0` explicitly. Do not
  combine a script with the greedy baseline or with a mesh split into
  multiple column components. Use at most 63 samples on either side of
  the center, at most 60 million samples including holes, nonnegative
  finite smoothing and a smooth weight in [0, 6.5535]. The
  [cache limits](surface-guide-cache.md) also apply. Always allow
  memory for a full solve.
* Every operation must be feasible in order. Neighboring labels must
  satisfy `--max-delta`. Requests on missing sites, edits to permanent
  pins, out-of-range values and infeasible assignments fail the run.
  No edited surface is saved on an invalid request. A report and a
  surface are separate file operations. A later write failure can
  leave a previously saved output in place.
* Active pins skip subvoxel refinement. Free vertices keep the normal
  refinement policy. Check the result against the original CT and
  adjacent sheets. A feasible guide on the wrong sheet can propagate
  the mistake.

## C++ use

Call `vc::snap::snapSurfaceWithGuides` in
[`SnapSurface.hpp`](../core/include/vc/core/util/SnapSurface.hpp)
with a `vcr::grid::Level`. It returns a `GuidedSnapReport` with a final
`surface` report and a `steps` vector. A nonzero byte in the optional
original mask fixes a valid vertex permanently at the center. Set the
sample geometry and all objective options before the call. The fixed
integer costs are reused across edits by
[`SurfaceGuideCache`](surface-guide-cache.md). The optional shift
matrix and the surface are updated on success. Use the cache directly
when intermediate labels are needed between edits.

## Cost of a sequence

The cache helps when the effect of **each** operation matters. If only
the last set of constraints matters, a single solve using that set may
cost less. A short script or changes affecting a large fraction of the
grid can also make caching less attractive.

For a matched CPU comparison on an Apple M2, the control sampled once
and reused the same unary table. It ran the initial full cut and repeated
the full cut on changing a constraint, skipping identical requests and
additions already satisfied. The cached command ran its initial full cut
and updated locally where possible. Both used the same release build
settings (Clang, C++23, `-O3 -DNDEBUG`, compact cuts), TIFF and volume
reader, defaults shown above, one configured OpenMP thread, one fresh process
per arm per input and no changes to the guide order. The first arm
alternated on the six smaller cases. The full-cut control ran first on
the larger case. CPU includes process start, input, script, signal,
optimization, rendering, report and TIFF output.

The small cases were one central 161 × 161 crop per scan, in order
PHerc0139, PHerc0211, PHerc0306B, PHerc0343, PHerc0814 and PHerc0841.
The large case used the full 641 × 641 starting mesh for PHerc0306B.
Apply the example script to the small crops. Multiply both indices by
four for the larger mesh and leave all offsets unchanged. The control
recomputes the full cut using the same solver at each effective update.
The comparison implementation has no separate CLI option.

| Size | Method | CPU s, min / median / max | Total CPU s | Total elapsed s | Mean peak MiB |
|---|---|---:|---:|---:|---:|
| 6 × 161² | Full cut | 4.13 / 8.89 / 10.33 | 46.74 | 59.33 | 124.3 |
| 6 × 161² | Cached | 0.91 / 1.73 / 2.94 | 10.62 | 12.88 | 132.7 |
| 1 × 641² | Full cut | 139.65 | 139.65 | 187.71 | 943.7 |
| 1 × 641² | Cached | 16.89 | 16.89 | 23.47 | 970.2 |

The smaller cases spanned 3.39× to 6.28× in CPU ratio. The larger one
measured 8.27×. A separate one-second sample starting 0.35 seconds
after launch on PHerc0841 placed 101 and 102 top-of-stack samples in
compact cut routines, respectively, at a requested 5 ms interval
(ignoring symbols below five samples). This early window includes the
shared setup and does not characterize an entire sequence. Timing and
memory vary with the particular edits, reader cache and system load.

Across all 84 requests, both paths matched on requested constraints,
signed discrete offsets before and after the operation, and counts of
changed labels. The final deterministic geometry reports matched. So
did every bit of the final float32 XYZ arrays on all seven inputs.
Intermediate surfaces were not written or compared point by point.
The requests were synthetic. These timings do not measure tracing
accuracy or a human operator's speed.

The inputs use the [Vesuvius Challenge dataset](https://scrollprize.org/data#how-to-cite).
See Giorgio Angelotti et al., *Vesuvius Challenge - CT Scans of Herculaneum
Papyri*, Vesuvius Challenge. Users must obtain their own inputs under the
[data terms](https://dl.ash2txt.org/LICENSE.txt).
