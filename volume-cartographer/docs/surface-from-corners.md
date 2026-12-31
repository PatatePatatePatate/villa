# Follow a sheet from VC3D points

`vc_surface_from_corners` proposes an **unreviewed** tifxyz surface.
It uses four ordered points on one layer and the local M7 surface prediction.
The optional [nine-point mode](#fit-a-wider-area-from-a-three-by-three-grid)
covers four adjoining regions in a single fit. A [rectangular guide grid](#fit-a-rectangular-patch-from-a-larger-grid)
can cover up to 64 regions.
It does not train a model, read ink, or modify an existing surface. Use it where
you can identify the same sheet at the four corners and inspect the interior
against CT. An incorrect sheet can have excellent prediction support.

## Build and test

Start in `volume-cartographer` in a Villa checkout with its sibling
`vc_reader` and `vc_object_store` directories. The command uses the CPU.
Once M7 is available, no GPU or model weights are needed.

For the command and its twelve test targets alone, use the smaller build.
It does not build the Qt desktop. Use CMake 3.28 or newer, a C++23
compiler, Ninja, OpenCV core, Boost program_options, OpenSSL, SQLite
3.37 or newer and the [native reader](../../vc_reader/README.md)
dependencies. These include pkg-config, concurrentqueue, nlohmann_json,
curl, zlib, Blosc, Blosc2, zstd, LZ4, TIFF, PNG and JPEG. The reader can fetch vc_delta3d
if needed. For an offline build, supply its unpacked source with
`-DFETCHCONTENT_SOURCE_DIR_VC_DELTA3D=/path/to/vc-delta3d-0.3.2`.

```sh
cmake -S apps/src/corners -B build-corners -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-corners
ctest --test-dir build-corners --output-on-failure
build-corners/bin/vc_surface_from_corners --help
```

For the full Volume Cartographer build, use the usual dependencies and
the following targets.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVC_BUILD_APPS=ON -DVC_TESTING=ON
cmake --build build --target vc_surface_from_corners \
  test_corner_phase test_corner_points test_corner_surface test_corner_sections test_corner_depths test_corner_assisted \
  test_corner_stitch test_corner_blend test_corner_anchor test_guide_adjustment test_pinned_grid test_wide_phase
ctest --test-dir build -R '^(test_corner_(phase|points|surface|sections|depths|assisted|stitch|blend|anchor)|test_guide_adjustment|test_pinned_grid|test_wide_phase)$' --output-on-failure
build/bin/vc_surface_from_corners --help
```

## Place and export the four points

Choose a roughly square area about 160 native voxels on a side for a first
attempt. Follow the layer through neighboring sections to verify that all
four points lie on it. Export VC3D point collections as version 1 JSON.
The order of `--ids` defines the rows and columns. File order and creation
time are ignored.

If using a local object store, save the points in a single collection.
With Villa's object export tool available, export that collection to a
new file in an existing folder. Use the store's object UUID for the export
and the numeric keys under `points` for the fit.

```sh
vc_object_export --db /path/to/points.vcobj \
  --uuid COLLECTION_UUID --output points.json
```

```text
first (top left)       second (top right)
     41  ─────────────────── 13
      │                       │
      │       proposed        │
      │         sheet         │
      │                       │
     77  ───────────────────  5
third (bottom left)    fourth (bottom right)
```

Use either four unambiguous point IDs, as above, or four collection/point
pairs such as `20/41 20/13 32/77 32/5`. Use pairs if IDs repeat across
collections. Clockwise order would swap the two bottom points.

## Check the coordinate frame

* `--volume-uuid` is the annotation reference volume's catalog ID. Keep any
  leading zeros. Opening only the matching CT in VC3D avoids confusing
  the active view with the annotation reference in a multi-volume project.
  Exported coordinates are XYZ. The M7 array must be scalar uint8 ZYX.
  Supply the local Zarr store root, for a standalone level-zero array or a
  pyramid. Do not select a child level directly.
* Point locations use stored units per native voxel. A source scale factor
  of 0.5 maps a stored position of 50 to level-zero position 100. If the
  point file has no scale, supply the verified `--source-scale` explicitly.
  For an export in native global voxels without a declared scale, use
  `--source-scale 1`. Explicit arguments must agree with the metadata.
* Only global, aligned coordinates are supported. Crops with shifted origins,
  per-point frame changes and reduced prediction arrays are unsupported.
  The command refuses any `coordinate_binding`. An object-store export
  may preserve that field. Keep the original binding intact and use points
  placed in the native volume frame. If both `axes` and `_ARRAY_DIMENSIONS`
  are present, both must describe ZYX. Matching physical units on the
  multiscale dataset and its level-zero array are supported.
  When the Zarr store has no volume ID or transform, verify its registration
  yourself. Coordinates inside the array alone cannot establish alignment.
* Leave room for 44 voxels along both directions of every normal. By default
  all chunks covering the search box must be present. Use `--allow-sparse`
  only for a known intentionally sparse store with zero fill. An incomplete
  download can otherwise look like a region without sheet predictions.
  A corrupt chunk encountered during reading remains an error.

The tool reuses decoded chunks across the coverage check, profile sampling
and CT rendering. M7 and CT share a 128 MiB memory budget by default. This
can save repeated decompression when a normal crosses many small chunks.
The budget covers retained chunks only. Live samples, surfaces and other
working memory add to peak usage. Use `--cache-mib 32` to reduce the
budget or `--cache-mib 0` to turn off shared chunk reuse. No cache directory
is needed. Keep both inputs unchanged until the command exits.

## Preview and save

These example IDs are placeholders. Supply your own paths, catalog volume
ID, source scale and point IDs.

```sh
build/bin/vc_surface_from_corners \
  --points points.json --ids 41 13 77 5 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr --dry-run
```

`--dry-run` performs the complete fit and prints JSON diagnostics to stdout.
If the pitch and bounds look plausible, repeat the command with
`--output proposed.tifxyz` in place of `--dry-run`. Choose a new directory
outside the M7 store. The output contains float32 XYZ, a validity mask and
metadata, including the point IDs and the four anchors. Keep the output
with the licensed scan material.

Opposite edge lengths set the default number of intervals at about two
voxels per interval. Specify `--rows 81 --cols 81` to fix the output size
for a suitable patch. Each side must have 21 to 181 knots, including
endpoints, with local spacing between 1.2 and 2.8 voxels. Crossed, collapsed
or nearly collinear inputs and local triangle reversals are rejected.

## Fit a wider area from a three-by-three grid

With `--guide-grid`, supply nine IDs in row order over one continuous sheet.
Place a guide at the center, one at the midpoint of each side and one at
each corner. Verify all nine on the same layer through successive CT slices.
This mode creates one **161 × 161** proposal. The four-corner mode above
remains the default.

```text
41 ─── 13 ─── 77
│       │      │
 5 ─── 24 ─── 36
│       │      │
18 ─── 32 ─── 91
```

```sh
build/bin/vc_surface_from_corners \
  --points points.json --guide-grid --ids 41 13 77 5 24 36 18 32 91 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr --dry-run
```

Aim for about 160 native voxels **between adjacent guides**. Each interval
is sampled at 80 steps. The command accepts guide separations of 100 to
212 voxels and an absolute cosine of at most 0.65 between the coarse row
and column edges meeting at each cell corner. Omit `--rows` and `--cols`
or use 161 for either. The command rejects collapsed tangents, sudden
normal reversals, unsupported input dimensions and reversed output faces.

For inspection, replace `--dry-run` with `--review wide-review` and
optionally supply `--ct /path/to/registered-ct.zarr`. The new
`vc-guide-review-v1` packet tells the inspector to show nine fixed points.
The center is row 81, column 81 in the browser. Inspect both middle lines
and all four quadrants, especially where neighboring layers approach one
another. A smooth crossing can still be on the wrong sheet. Compare at
the center, at flagged locations and in the original XY sections in VC3D.

The initial XYZ chart is the tensor product of natural cubic splines through
the nine guides. Centered differences in the interior and one-sided edge
differences determine its normals. A single phase fit through all nine pins
uses bending weight 4.5 and final ridge weight 0.0005. The end result
has the same vertex format as the four-corner mode. Its metadata records
`method` as `nine-guide-phase-v1` and `corner_fit.guide_grid` as `[3,3]`.

## Fit a rectangular patch from a larger grid

Use `--guide-shape ROWS COLS` for two to nine guides per axis on a single
sheet. For example, twelve guides in three rows of four span six cells.
Put the IDs in row order, starting at the same end of each row. Walk
through adjacent CT sections between guides before fitting. A guide on a
neighboring winding can pull a substantial part of the fit onto it.

```sh
build/bin/vc_surface_from_corners \
  --points points.json --guide-shape 3 4 \
  --ids 41 13 77 19 5 24 36 83 18 32 91 17 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr --output sheet.tifxyz
```

Each gap takes 80 steps, so the example creates a **161 × 241** surface.
For 9 × 9 guides the output has 641 × 641 vertices. Keep the same pitch
and shear limits as in the nine-point example. Omit `--rows` and `--cols`
unless specifying these exact output dimensions. Use `--dry-run` in place
of `--output` for checks without a write. Open the saved candidate in
VC3D and inspect the whole region against CT before accepting any area.
The larger grid uses its own fit even with four or nine IDs. It cannot
be combined with `--guide-grid`, `--editable`,
`--path-consensus` or `--compare-paths`.

A tensor product of natural splines supplies the initial XYZ and normals.
The solver processes local observations in overlapping strips and solves
one constrained field over the entire patch at each iteration. It pins
every guide, limits normal displacements to 42 voxels, and checks triangle
orientation with both diagonals after rounding to float32. These tests
cannot detect every sheet switch or distant self-intersection. Metadata
records `guide-patch-phase-v1` and the guide grid dimensions. Keep both
the input points and the output with the scan.

A large fit can take a minute or more on a CPU. Peak memory depends on
the chunk layout. A 9 × 9 example used about 550 MiB with a 64 MiB
chunk cache on an Apple M2. Reducing `--cache-mib` only affects decoded
chunk reuse. The profile samples and solver have separate working memory.

### Inspect a rectangular guide patch against CT

Replace `--output` with `--review`, `--ct` and `--sections` to write the
exact fitted surface beside a compact visual review. For example, choose
two interior locations on the 161 × 241 grid above.

```sh
build/bin/vc_surface_from_corners \
  --points points.json --guide-shape 3 4 \
  --ids 41 13 77 19 5 24 36 83 18 32 91 17 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr \
  --ct /path/to/registered-ct.zarr --review patch-review --sections \
  --section-at 80 120 --section-at 110 175
```

Open [inspect_guide_patch.html](../scripts/inspect_guide_patch.html)
locally and choose `patch-review/ct.json`. The ID in the viewer includes
the UUID of the saved `patch-review/proposal.tifxyz`. Both files contain
private scan material. This mode skips the large normal-profile dump.
Keep both volumes unchanged and supply a complete CT. The CT must be a
distinct, registered scalar uint8 or uint16 volume with the same shape,
axis order and native voxel spacing as the M7 volume. A missing CT chunk
in the sampled footprint stops the review, even with `--allow-sparse`.

* Omit all `--section-at` flags for automatic coverage of the center,
  four quadrants, weak support, the largest interior displacement and
  the steepest depth step touching the interior. Coincident locations
  share a section. A flat offset field needs fewer locations.
* To inspect specific locations use one to twelve `--section-at ROW COL`
  pairs in the desired order. The viewer displays **zero-based** grid
  coordinates. Exclude the outermost row and column on every side. The
  flags replace the automatic list. Keep the same inputs and choose a
  fresh review folder when requesting more locations.
* Pick a numbered square on the flattened CT image. The right panel
  shows a 321 × 321 native XY section through the nearest integer Z at
  the selected vertex. Hatching marks the area beyond the volume. Toggle
  the cyan contour to compare it with the original CT. Zoom and pan to
  look for interrupted fibers or jumps to a neighboring sheet.
* Select a contour to locate its triangle on the flattened view. The
  probe marks the triangle centroid. Selecting a different location on
  the flattened image shows the nearest **saved** section. Check the
  indicated grid distance before drawing conclusions. Follow the layer
  through adjacent slices in VC3D as well.

The flattened view samples CT on the bilinear surface at half-grid
intervals. The contour intersects the triangulated saved mesh. Inside a
warped cell these geometries can differ. The same display window applies
to the flattened view and each section in a packet. Two packets from a
16-bit scan can have different display windows. The XYZ readout uses a
translated frame local to the packet.

### Compare the Global and Joint fits

Use `--guide-fit joint` to save a path-based estimate. The default,
`--guide-fit global`, uses the continuous phase estimate. The optional
`--compare-guides` switch renders both on the same physical CT sections.
Only the chosen estimate becomes `proposal.tifxyz`. To keep both estimates
for later inspection, add `--keep-fits`.

```sh
build/bin/vc_surface_from_corners \
  --points points.json --guide-shape 3 4 \
  --ids 41 13 77 19 5 24 36 83 18 32 91 17 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr \
  --ct /path/to/registered-ct.zarr --review compare-grid --sections \
  --guide-fit joint --compare-guides
```

Open `compare-grid/ct.json` in the guide patch inspector. The first
estimate is the saved proposal. **Pair** shows matching grid locations.
**Wipe** lets you drag a divider across the images. The two grids can
sample different physical layers. On the shared XY plane cyan marks A,
orange marks B and yellow marks pixels touched by both. Hide a contour
to check the underlying slice. Switching view order in the browser keeps
the original plane fixed.

The command reports mean and maximum Euclidean distance between the two
float32 XYZ estimates and the grid location of the maximum. If the two
surfaces differ and no custom positions are given, an automatic section
covers the nearest interior knot to that maximum. Large disagreement is
a reason to inspect the site. Either surface can be right, and both can
also follow the same wrong winding.

Joint propagates depth from each cell's four guides through the local M7
profiles. It combines those readings and measures slopes at the proposed
depth. Where the guide paths disagree, three further updates reduce the
weight of the proposed depth. Each update solves over the entire patch
with every guide fixed. The resulting tifxyz method is
`guide-patch-joint-v1`. Use these options only with `--guide-shape`.
The earlier `--path-consensus` and `--compare-paths` modes have different
estimators and grid requirements.

### Fit individual cells and compare four estimates

Replace `--guide-fit joint` in the example with `--guide-fit guarded` or
`--guide-fit blend`. Both methods work with `--output` or `--dry-run` using
only M7 and guides. Add `--ct`, `--review`, `--sections` and
`--compare-guides` to put all four methods in one CT inspection. The first
name in `compared_guides` identifies the saved mesh. Choose the other
views from the A and B menus. Global and Joint retain their two-method
comparison to avoid the cost and footprint of the independent cell fits.

**Guarded** fits each four-guide rectangle along its own bilinear normals.
It adjusts shared edges before assembling the cells and checks the result
against simple averaging. If the repair worsens the guarded geometry
checks, the entire patch falls back to averaging. See `cell_join.choice`
and `cell_join.fallback_reasons`. The usual guide and face checks still
apply to the final mesh. A fallback can fail those checks.

A joined vertex can move sideways relative to its original ray. Guarded
therefore samples M7 at the saved XYZ positions. It reports the largest
tangential displacement and selects weak areas using those samples. It
omits the search-limit, normal-profile gap and review-priority fields. The
automatic excursion and step sections use the component of displacement
along the original normal only to select inspection sites.

**Blend** combines Joint with a corrected mixture of Global and Guarded.
It aligns joined vertices to the natural chart along its normals before
mixing, preserving the original guides. It uses both the independent cell
and continuous M7 profiles. Expect extra reads, particularly near the
outer edges, and a longer fit. Missing chunks in either set of profiles
can stop the command. The method IDs are `guide-patch-guarded-v1` and
`guide-patch-blend-v1`.

With four views, the reported disagreement at each vertex is the largest
of the six pairwise XYZ distances. The command summarizes this field by
its mean, maximum and peak position. Choosing another primary estimate can
change the XY plane. Use the same packet for a fixed-plane comparison.

### Correct a Blend fit using neighboring depth profiles

Use `--guide-fit anchor` with `--guide-shape` to try a correction where
adjacent M7 peaks run together or change spacing. It uses the same guides
and M7 profiles as Blend. No additional point or CT image enters the fit.
Use the command in [the Joint example](#compare-the-global-and-joint-fits)
with these final options and a fresh review directory.

```sh
  --guide-fit anchor --compare-guides --keep-fits
```

The comparison shows **Anchor, Blend, Joint, Guarded** in that order.
`proposal.tifxyz` holds Anchor (`guide-patch-anchor-v1`). The other three
files are `blend.tifxyz`, `joint.tifxyz` and `guarded.tifxyz`. Omit
`--keep-fits` to save just the primary mesh and the comparison images.
Use `--output` or `--dry-run` without the comparison for a single fit.

Starting from Blend, Anchor estimates how far the peaks move between
neighboring profiles. It compares cumulative M7 values in two depth
windows. The broader window also allows a change in peak spacing. It
integrates the shifts over the grid, subtracts smooth interpolants of
the guide residuals, and favors the narrower estimate where local support
is strong. The correction target uses 55% of the difference from Blend,
clipped to ±18 voxels before scaling. A final smoothing solve fixes every
guide and the saved depths stay within ±42 voxels.

The correction can move a good estimate away from the desired winding.
In particular, peaks that disappear or exchange strength can produce
misleading shifts. Compare Anchor directly with Blend in the same XY
planes and check the raw CT on either side of the questionable region.

### Return to a saved fit for different CT sections

If the nearest saved section misses a suspicious region, select a knot in
the flattened view. Expand **Request sections** and add the probe, or press
Enter with the image focused. Move with the arrow keys (Shift moves ten
steps). Add up to twelve distinct interior knots in the desired order.
**Download request** saves `guide-sections.json`. Keep it with the original
proposal. Clear or replace the review only after saving your list.

Run `--reslice` with the original rectangular guide mesh and its registered
CT. For the `patch-review` example above, use a fresh destination.

```sh
build/bin/vc_surface_from_corners \
  --reslice patch-review/proposal.tifxyz \
  --volume-uuid 20250728152254 --ct /path/to/registered-ct.zarr \
  --sections-from guide-sections.json --review next-sections
```

Open `next-sections/ct.json` in the same inspector. This command writes only
that file. It leaves the original fitted mesh and its UUID unchanged. It
needs neither points nor M7. To choose knots on the command line, replace
`--sections-from guide-sections.json` with e.g. `--section-at 46 32
--section-at 87 154`. The only other option is `--cache-mib`. Use the same
verified level-zero CT even if the original fit was saved with `--output`.

To revisit a comparison, add `--keep-fits` **during the initial fit**
alongside `--compare-guides`, `--ct`, `--sections` and `--review`. The
selected surface is still `proposal.tifxyz`. Each other method gets its
own complete, unreviewed surface in the same directory. For example, a
Blend comparison saved to `grid-review` can be inspected again with

```sh
build/bin/vc_surface_from_corners \
  --reslice grid-review/proposal.tifxyz grid-review/global.tifxyz \
            grid-review/joint.tifxyz grid-review/guarded.tifxyz \
  --volume-uuid 20250728152254 --ct /path/to/registered-ct.zarr \
  --section-at 46 32 --section-at 87 154 --review compare-again
```

Provide one to four meshes with distinct methods and UUIDs. All must
cover the same ordered guide grid on the same scan. The first mesh sets
the physical XY planes. Keep that mesh first for a downloaded request,
even if you changed the displayed pair or swapped A and B. Use explicit
positions to choose a different primary mesh. Omitting methods can change
the common 16-bit display window.

A request holds four fields, `format` (`vc-guide-sections-v1`),
`surface_uuid`, `shape` (rows and columns) and `sites` (ordered zero-based
row and column pairs). It contains no images or world coordinates. Requests
from a different surface or shape are rejected. The UUID identifies the
first mesh, so keep its contents unchanged. Reopening checks the masks,
scale, dimensions, guides, face orientations and recorded volume ID. New
fits also record the source array shape and any available voxel spacing in
`guide_source`. Verify registration yourself when metadata is missing.
Use unmodified, local guide exports and keep the request and images private.

### Inspect a row and column through the sheet

Use `--transects` with `--reslice` to follow the CT signal between the
individual XY slices. This works with either a saved request or explicit
sites. For example, inspect two locations along the same row of an
Anchor comparison saved with `--keep-fits`.

```sh
build/bin/vc_surface_from_corners \
  --reslice anchor-review/proposal.tifxyz anchor-review/blend.tifxyz \
            anchor-review/joint.tifxyz anchor-review/guarded.tifxyz \
  --volume-uuid 20250728152254 --ct /path/to/registered-ct.zarr \
  --section-at 46 32 --section-at 46 70 --transects --review along-sheet
```

Open `along-sheet/ct.json` in the guide patch inspector. In the **row**
view the horizontal axis follows increasing column indices. In the
**column** view it follows increasing row indices. Each vertical column
of pixels samples a different unit normal to the original guide chart,
from −44 voxels at the top to +44 at the bottom. Depth zero follows the
initial chart, which can curve in the scan. Adjacent columns can be
different physical distances apart. Use the native XY view to check
physical alignment.

Each colored trace shows a saved vertex projected onto its chart normal.
A gap marks a displacement outside the displayed depths or a sideways
movement greater than one quarter voxel. A trace can cross another
trace in this view even when the meshes do not intersect in space.
Keep the CT visible and check both directions for a jump between sheets.

The command samples each distinct requested row or column once, in
first-request order. It reads CT through the entire profile using the
same contrast window as the other views. Missing samples or an incomplete
profile at a volume boundary stop the command. Omit `--transects` to
request only the XY slices and surface views.

### Adjust a saved patch with CT depth hints

Follow a visibly continuous band from the guides in both directions. If
you can locate the intended layer on a transect, request a new fit with
a depth reading. Skip ambiguous locations. The program treats a reading
as an estimate and keeps the original meshes intact.

Start with an Anchor or Blend proposal made with `--compare-guides` and
`--keep-fits`. Include its Guarded fit. Both must have been made without
`--allow-sparse`. Prepare the packet with the intended base mesh first.
You can include up to two more estimates to help read the CT.

```sh
build/bin/vc_surface_from_corners \
  --reslice anchor-review/proposal.tifxyz anchor-review/guarded.tifxyz \
  --volume-uuid 20250728152254 --ct /path/to/registered-ct.zarr \
  --section-at 46 32 --transects --prepare-hints --review select-depth
```

1. Open `select-depth/ct.json` in the [guide patch inspector](../scripts/inspect_guide_patch.html).
   Find the **Guide transects**. Turn off a trace to see the CT underneath.
   Click a band on a strip or move its cursor and press Enter.
2. In **Depth hints**, set the **absolute** signed depth in native voxels
   from the original guide chart. Increasing depth moves downward in a
   strip. A target of +3 with a base at +2 asks for one voxel of movement.
   Keep the target in [−42, +42]. Check the other strip at the same knot
   when available. Request another cut if needed.
3. Choose **Add hint**. Use at most one reading per 80 × 80 cell, at least
   eight knots from each edge. Each local row and column must be between
   8 and 72 inclusive. Check the list and choose **Download hints** to save
   one to twelve readings. Keep this file and both CT packets private.

```sh
build/bin/vc_surface_from_corners \
  --adjust-guides anchor-review/proposal.tifxyz anchor-review/guarded.tifxyz \
  --guide-hints guide-hints.json --volume-uuid 20250728152254 \
  --m7 /path/to/m7.zarr --ct /path/to/registered-ct.zarr \
  --review check-depth
```

Use the original M7 store and build. The request names the base UUID and
grid dimensions. Its digest covers the shared guide chart, volume ID,
methods, UUIDs and saved vertices of both participating meshes. The tool
also refits both meshes from M7 and requires identical XYZ values. An
export made on another machine may fail this check. These tests cannot
tell whether a particular CT array is correctly registered.

Open `check-depth/ct.json` to compare **Adjusted** with the original at
each requested knot. The new `proposal.tifxyz` is unreviewed. Check the
entire affected region, including the other side of a cell border. You can
reslice the result with the original. To change the readings, return to
the initial pair and submit the full replacement list to a new directory.
Further adjustments cannot start from an adjusted proposal.

The update limits each requested move according to local M7 support,
then fits the readings together with a smooth correction that pins the
guide knots. An isolated reading may have reduced influence. In
`proposal.tifxyz/meta.json`, `corner_fit.hint_update.readings` records
`depth` (requested), `base`, `limited` (M7 target), `applied` (final depth)
and `weight` for each reading. `limited_readings` counts changed targets.
`clipped` counts grid **vertices** that needed a final clamp to ±42.
A smooth, unclipped proposal can still cross into the wrong winding.

## Review the proposal

### Save the surface and inspect the same fit offline

Replace `--dry-run` with `--review new-directory` to write the fitted
`proposal.tifxyz` and its matching `profiles.json` together. The parent
directory must already exist. Keep both files with your local licensed data.
For a CT cross-check, include a **distinct**, registered level-zero CT array
with the same shape, voxel spacing, origin and orientation as M7. CT may
be uint8 or uint16. A missing CT chunk is an error even with
`--allow-sparse`. Where both stores declare physical spacing, the reader
converts units and the command checks all three axes. When metadata is
incomplete, verify the spacing and registration against the source scan.

```sh
build/bin/vc_surface_from_corners \
  --points points.json --ids 41 13 77 5 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr \
  --review patch-review --ct /path/to/level-zero-scan.zarr
```

Open the local [sheet inspector](../scripts/inspect_corners.html) in a browser
and choose `patch-review/profiles.json`. It runs offline. Select a point
on the map, then drag or use the arrow keys to follow its row and column.
Rows and columns start at 1. Compare **M7 scores** and **CT** at the same
location. Toggle the overlays to see weak bands and competing layers.
The plotted vertical axis is signed distance in native voxels along each
local normal. These are curved sections through the starting chart.

CT is optional and sampled only after the fit. One display window spans
the entire patch, trimming 0.5% at each end with a full-range fallback.
CT readings are display values from 0 to 255. M7 uses its original 0 to
255 scale, shown as 0 to 1. If CT has no measurable contrast, check the
input and its registration. Omit `--ct` for an M7-only view.

### Check native XY slices beside the flattened sheet

Add `--sections` to a review with registered CT to write a third local
file, `sections.json`. Use the same volume ID and points as in the
profile review. For a side-by-side comparison on the four-guide grid, run

```sh
build-corners/bin/vc_surface_from_corners \
  --points points.json --ids 41 13 77 5 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --rows 81 --cols 81 --m7 /path/to/level-zero-prediction.zarr \
  --ct /path/to/level-zero-scan.zarr --review linked-review \
  --compare-paths --sections
```

Open the [CT section inspector](../scripts/inspect_sections.html) locally,
choose `linked-review/sections.json` and check the surface UUID. Keep this
file private. It contains actual CT intensities and relative geometry.
The command stages all requested files together. It leaves the proposal
and its diagnostics unchanged. Omit `--compare-paths` for a single fit,
including on rectangular grids. The same viewer accepts nine-guide exports.

1. Choose **Weak support** or **Max gap** and inspect the layer between its
   neighbors on the left. Step through the saved Z slices. Toggle the
   colored contours or choose **Hide overlays** to see the CT underneath.
2. Select a contour pixel to highlight the contributing chart cell on both
   flattened images. The probe picks a nearby vertex of that triangle.
   The first image follows the saved surface. The second, when present,
   follows the comparison. Look for fiber continuity and abrupt layer jumps.
3. Pick a flattened point to inspect the nearest chart vertex. **Follow Z**
   chooses the fit that selects a slice. ΔZ is the vertex's Z minus the
   displayed slice's Z. Beyond half a voxel the XY point disappears. The
   viewer includes only selected slices. Open the source in VC3D to inspect
   missing depths or to follow the sheet outside the crop.

The CT viewer shows **zero-based** chart rows and columns, like the JSON
diagnostics. Add one to each index to find the point in the profile viewer.
World coordinates stay in the local tifxyz. The cursor uses positions
relative to the crop at 1/32 voxel for navigation only.

The left panel samples integer voxel centers on the native XY lattice,
with X right and Y down. The Z choices include the nearest slices at the
center, weak point and largest difference where available, neighbors on
the saved fit and three slices across the fitted Z range. Duplicate depths
collapse. The two flattened images sample CT by trilinear interpolation
on bilinear patches at half-grid steps, with even rows and columns at the
original mesh vertices. Flattening changes distances and aspect. All images
share the same window as the CT profiles, including the comparison.

Contour pixels use the reader's ordered triangle rasterizer. The diagonal
runs from top left to bottom right. The last face wins within a fit.
Coplanar faces can show their edges. Pixel rounding, triangulation and
bilinear sampling can disagree locally. An empty contour alone is not
evidence of a missing layer. These views cannot certify winding identity.

Each crop axis is limited to 1,152 voxels, with native voxel indices below
2²⁴ for exact integer coordinates. The export accepts at most 800,000
contour pixels across fits and slices, and the viewer accepts up to 48 MiB.
Use a smaller patch or omit `--sections` if these limits are reached.

### Correct a sheet using local CT

For a four-corner phase fit, add `--editable` with registered CT and
an **81 × 81** grid. Give the two reviews different names. Keep the
inputs and build unchanged. These examples use the smaller build.

```sh
fit_patch() {
  build-corners/bin/vc_surface_from_corners \
    --points points.json --ids 41 13 77 5 \
    --volume-uuid 20250728152254 --source-scale 1 \
    --rows 81 --cols 81 --m7 /path/to/level-zero-prediction.zarr \
    --ct /path/to/level-zero-scan.zarr --editable --sections "$@"
}
fit_patch --review original
```

1. Load `original/profiles.json` in the [sheet inspector](../scripts/inspect_corners.html).
   Select **CT**. Follow the intended sheet in both directions. Use **Pick
   in CT** on a profile or enter a depth in the box. A value of +3 means
   three voxels along the original normal from the starting chart. It is
   an absolute depth, independent of the current proposal.
2. Choose **Add point** before moving. Place up to five points at distinct
   locations within rows and columns 17–65 as displayed. Two points may share a row or
   column. Use quarter-voxel steps between −42 and +42. Review the preview
   and visit the peak change. Use **Undo** to recover a previous set or
   **Reset to four corners** to start over.
3. Choose **Download edits**. Use the complete saved list in a new review.
   A download alone does not change any surface.

```sh
fit_patch --corrections /path/to/downloaded-edits.json --review corrected
```

If any offset changes by six voxels or more, the command stops. Recheck
the peak and all intervening layers in the original CT. Only after that
check, add `--confirm-large-shift` to the second command to proceed.
Smaller changes can also cross sheets. The threshold is a reminder.
It cannot distinguish a correction from a jump to another winding.

Open `corrected/sections.json` in the [CT section inspector](../scripts/inspect_sections.html).
For a nonempty fixed edit the saved surface is **A · Edited** and its original
phase fit is **B · Phase**. Visit each correction and switch the fit
followed in Z. Up to 16 slices include the nearest XY plane at each edit
on **both** surfaces. Check the flattened views, the whole boundary and
continuity on the source scan. Use `corrected/profiles.json` to revise the
list and select a fresh output directory each time. This mode cannot be
combined with `--guide-grid`, `--path-consensus` or `--compare-paths`.

#### What the command applies

Every run starts from the original phase fit. In **Fixed** mode (the
default with `--editable` alone), a Gaussian interpolation of
the depth residuals (width 16 grid intervals) locks all four corners and
passes through the active constraints simultaneously. It can amplify
wrong depths and nearby contradictory clicks. The command rejects
ill-conditioned systems, any result outside the search range and invalid
faces. The browser has no XYZ mesh to check, so a preview can still fail.
An empty list restores the original phase result in a new review.

The download is a local `vc-corner-edits-v1` JSON object of at most
8,192 bytes. It stores `mode` (`fixed` or `assisted`), `base_sha256`, `format` and
`clicks`. Each click contains a unique short ASCII `id`, **zero-based**
`row` and `col` (16–64) and `depth`. The digest covers the volume ID,
resolved anchors, sparse setting, original offsets and displayed M7 and
CT bytes. It detects a mismatched review. It cannot certify registration
or the contents of the entire source. Keep all files with the scan.

#### When a reading is uncertain

Use **Fixed** for depths you trust. To compare it with a fit that can
discount an uncertain reading, add `--assisted` to **both** invocations
of the shell function above. Use the inspectors from the same checkout.

```sh
fit_patch --assisted --review measurements
# Open measurements/profiles.json and download the edits.
fit_patch --assisted --corrections /path/to/edits.json --review candidate
```

With this option a fresh review starts in **Assisted**. Switching to
**Fixed** keeps the point list and recomputes the preview from the same
original surface. Check which line you are following. Diamonds show the
depths you entered. The estimated surface can pass above or below them.
The two saved section views compare the new surface to the **original
phase fit**. To compare the two editing modes in native XY, save each
in a separate directory and load both sets of sections.

* **Go to suggestion** chooses a place to measure. It estimates the
  reduction in uncertainty over the patch, accounting for the remaining
  point budget. It does not choose a depth or check visibility in CT.
  If the layer is unclear, choose a different location manually.
* **Recheck** appears for a reading with at least 50% posterior weight
  on the broad noise component. This is a model diagnostic. It cannot
  tell you whether the winding is correct. Recheck a flagged point even
  if the surface barely moves. Review unflagged points as well.
* **Assisted** clips estimates beyond ±42 voxels. Check the count and
  revisit the initial four points if the fit hits the search limit.
  Both modes keep the six-voxel confirmation and mesh checks.
* The downloaded `mode` determines the actual fit. A fixed receipt
  stays fixed with `--assisted`. An assisted receipt requires that flag.
  An empty list in either mode gives the original phase fit. Inspect the
  local `corner_fit.editing` metadata for the mode, and in assisted mode
  the per-reading `broad_noise_probability` values and `clipped_vertices`.
  These details stay out of the command's standard output.

The estimator conditions two Gaussian kernels (widths 22 and 11 grid
intervals) on zero displacement at the corners. The original displayed
M7 support sets the local scale. It averages over three field amplitudes
and every possible subset of noisy readings, at most 96 components.
The browser scores candidate positions on a 13 × 13 lattice using a
20 × 20 sample of the patch. It recomputes suggestions after each change
to the accepted list.

#### How the two modes behaved in a stress test

On 80 previously studied patches, five simulated readings came from
the reference surface along the original normals. The precise condition
used quarter-voxel rounding. The stress condition deliberately moved
one of the five readings by 12 voxels, varying the point and direction.
Both modes received the same readings. Failed fits kept the initial
surface. The statistic is mean symmetric distance to the reference
triangles in native voxels over the interior 77 × 77 grid.

| Simulated readings | Fixed | Assisted | Patches favoring Assisted |
| --- | ---: | ---: | ---: |
| Precise | 1.237 | 1.332 | 15 of 80 |
| One displaced | 2.894 | 1.638 | 73 of 80 |

The warning caught 56 of 80 displaced readings. Five patches had neither
a warning about the displaced reading nor a large shift. These measurements
use a prescribed set of positions. They cannot establish operator accuracy,
time savings, or the frequency of winding errors in practice.

### Compare the two proposed paths

With `--compare-paths`, the solid curve is the saved surface. The pink
dashed curve shows how another estimator would follow the same profiles.
For example, to keep the default phase fit and inspect the path estimate
alongside it, start from points about 160 native voxels apart and run

```sh
build-corners/bin/vc_surface_from_corners \
  --points points.json --ids 41 13 77 5 \
  --volume-uuid 20250728152254 --source-scale 1 \
  --m7 /path/to/level-zero-prediction.zarr \
  --rows 81 --cols 81 --review compare-review --compare-paths \
  --ct /path/to/level-zero-scan.zarr
```

* **Inspect the disagreement.** Open `compare-review/profiles.json` in
  the [inspector](../scripts/inspect_corners.html). Choose **Absolute Δ**
  for a map of absolute differences in normal offset. Click **Largest
  difference** to visit the largest value, with ties broken in row order.
  Move along both sections and compare the underlying scan. The difference
  is in native voxels. It is not a probability or a distance to the true sheet.
* **Choose what to save.** Add `--path-consensus` and choose a different
  output directory to save the experimental path fit. With both flags the
  phase curve becomes the comparison. The `--path-consensus` option also
  works with `--output` or `--dry-run` alone. `--compare-paths` needs
  `--review`. A comparison writes one mesh, never two. A failed geometry
  check on either curve stops the paired export.
* **Use the tested lattice.** Either option requires 81 × 81 knots for
  four points or 161 × 161 for nine. For nine use `--guide-grid` and
  omit `--rows` and `--cols`. No automatic resizing occurs. The original
  four-point mode still accepts rectangular grids without these flags.

The options add `fit_method` (`phase` or `path`) to the review and command
diagnostics. The optional `alternative_offsets` in the review are a second
row-major array on the same grid with identical fixed points. With a
comparison, `mean_path_disagreement` and `max_path_disagreement` summarize
the absolute difference. `path_disagreement_cell` gives the zero-based
row and column of the first maximum. Flags, priority, weak point, M7 and CT
at the fit always refer to the saved mesh. Queuing files with explicit
methods requires the browser's local Web Crypto digest API. Opening one
file at a time does not.

Keep **Show weak area** and whole-surface inspection in the workflow.
Both fits can follow the same wrong sheet. The maximum difference often
falls at an edge, where the normal can miss the intended layer.

### Review a group of similar patches

Give each proposal a separate output directory. In your file manager,
search their common parent for `profiles.json`. Select the matches and
drop them together into the inspector. You can open up to 128 files,
32 MiB each and 512 MiB in total. The surface UUID distinguishes repeated
filenames. Use **Previous** and **Next** to step through the proposals.
The browser reads files locally and keeps only one decoded proposal for
display. Reopening a file requires access to the original local file.

For matching grid sizes and guide layouts, higher priorities appear first. A
priority is a relative ordering for comparable patch sizes and pitches.
There is no pass threshold. Older files without scores remain viewable.
A mix of grid sizes or guide layouts keeps input order.

Select **Show weak area** to jump to a neighborhood where the fitted
layer has poor M7 support. The command averages the fitted M7 values in
an 11 × 11 neighborhood at each of 49 interior sample centers, clipping
the window to the patch. It selects the lowest average, preferring the
center in a tie. This uses full-precision samples before display rounding.
Check the CT, the edges and neighboring sheets even if the marked point
looks correct. A bright response can belong to a different layer.

### Inspect the result in VC3D

The command prints the saved surface UUID to stderr. In the corresponding
VC3D project, select a writable surface store. Use **File → Stores → Import
from Folder…**, choose tifxyz surfaces and select only `proposal.tifxyz`.
For this native level-zero export, clear **Bind to the active volume**,
leave the UUID namespace blank and choose a distinct tag. Keep the
existing coordinates. The chart scale of 0.5 describes knot spacing.

Paste the printed UUID into the ID filter in **Surfaces**. The matching
row will usually be named `proposal`. Verify its source volume in the
tooltip, then double-click to focus it. With editing tools off, activate
the flattened segmentation view. With default shortcuts, press **M** to
reset offsets, hover over the spot and press **R** to inspect the linked
CT slices. The inspector's row and column refer to the surface grid.
The VC3D focus field expects volume coordinates.

Check adjacent layers before assigning review tags. VC3D reads those tags
separately from the file's `review_status` field. The offline inspector
has no approval or mesh editing operation.

### Read the command diagnostics

| JSON field | What to check |
|---|---|
| `m7_support` | Fraction of fits at or above 0.2 on the interpolated M7 profile. Low support can indicate missing signal. |
| `min_face_cosine` | Small values indicate steep faces relative to the starting surface. |
| `max_neighbor_offset_step` | Largest change in signed normal displacement between adjacent knots, in voxels. Inspect abrupt changes. |
| `at_search_limit` | Count of knots near the ±42 voxel bound. A smaller area can help. |
| `flags` | Heuristic warnings. An empty list cannot certify the layer. |
| `weak_support_cell` | Suggested inspection location as **zero-based** row and column. The inspector displays one-based values. |
| `mean_support_gap` | Mean distance to M7 support, capped at ten voxels. |
| `rms_neighbor_offset_step` | Root mean square of row and column steps with equal weight per axis. |
| `review_priority` | Gap times the ratio of largest to RMS step, or the gap for a flat field. Larger values come first. |

A knot with fitted M7 at least 0.2 contributes zero gap. Otherwise use
the distance along its sampling normal to the nearest integer depth
with M7 at least 0.2, or ten voxels if none is close enough. The maximum
step factor emphasizes abrupt changes. The ordering never moves a vertex.

Review sections through both axes, including the center, weak bands and
all four edges. Compare with adjacent windings in CT. If a sheet switch is
possible, use closer points or divide the patch. A four-corner fit does
not enforce agreement with the boundary of an existing hole. Do not paste
it into an existing mesh without checking every seam.

## Four-corner method

The reader constructs a bilinear surface between the four points and samples
89 M7 values along each unit normal, every voxel from −44 through +44.
Changes in analytic phase between neighboring profiles estimate the local
displacement of the sheet. The fitter integrates those edge estimates with
the four corners fixed. Six successively narrower bands reduce the influence
of competing layers. The final passes add a small attraction to nearby
ridges. Signed offsets stay within ±42 voxels, leaving room for interpolation
at either end. The output is a proposal even when every numerical check passes.

## Four-corner results

In an offline evaluation on 80 patches from PHerc0211, PHerc0306B, PHerc0343
and PHerc0841, 20 per scroll, the command received simulated exports containing
the four exact mesh corners and a registered M7 prediction. Each patch spanned
eight control intervals per side on a published mesh. We compared the 77 × 77
interior knots in each direction to the nearest triangles of the other
surface, weighting directions and patches equally. The reference was cubic
interpolation of the published surface. Two other scrolls informed development.

| Method with the same four anchors | Mean distance, voxels | Distances above 10 voxels |
|---|---:|---:|
| Bilinear scaffold | 6.773 | 22.78% |
| Graph with ±10 voxel search | 5.123 | 20.98% |
| Later graph tuned on development patches | 4.430 | 14.14% |
| Later four-point adaptation of Scrollphase | 2.753 | 4.46% |
| Four-point phase, native command | 2.448 | 4.88% |

The original graph used a narrower search. The tuned graph used ±42 voxels,
an integer step bound of one, L1 weight 0.12 and anchor weight 0.08. The
[Scrollphase](https://github.com/ScrollPrize/villa/pull/3135) comparison
adapts its local phase solver to four points, outside its normal rim-repair
workflow. It had fewer large errors. These later controls were added after
the first evaluation. All 524,880 native output vertices were within 0.003
voxel of the corresponding float32 Python reference fit, including all 320
fixed anchors. They need not be bit-identical.

A worst-case mean of 18.58 voxels is a reason to check interiors carefully.
The experiment measures agreement with existing geometry. The input model
and surface development may overlap. Actual human click errors, review time
and legibility were not measured. Data and derived geometry stay outside the
source tree. Credit goes to G. Angelotti et al., [Vesuvius Challenge – CT
Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), the
mesh contributors and the M7 prediction team.

### Additional comparison on two scrolls

We froze the method and comparators before assessing 64 more patches
from [Qual’s ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f/data),
32 each on PHerc0175A and PHerc0846A. The Python fit averaged 1.854
voxels against 4.847 for the tuned graph and 2.199 for adapted Scrollphase.
It won on mean error in 46 and 49 of 64 comparisons respectively.
Scrollphase had fewer distances above ten voxels (0.12% versus 0.30%).
The references are algorithmic, with possible shared processing and
local defects. All 64 cases were retained. All 419,904 native vertices
were within 0.0025 voxel of the corresponding float32 Python proposals.

In that group the first 12 sites by review priority contained 2,209 of
2,268 distances above ten voxels. The mean support gap alone selected
the same 12 sites. Both orders missed a site with a large discrepancy.
The findings concern the selected patches, with no universal safe cutoff.

## Nine-point results

We tested 32 larger patches, eight on each of PHerc0211, PHerc0306B,
PHerc0343 and PHerc0841. Each method used the same nine exact points.
The stitched comparison fitted four separate four-point patches and
averaged the duplicated XYZ coordinates on their edges. The joint fit
also changes the starting surface and regularization. This comparison
measures the combined effect of those choices.

| Method | Mean distance | Mean near joins | Excess turn | Distances above 10 voxels | Flagged faces |
|---|---:|---:|---:|---:|---:|
| Four patches with edges averaged | 3.403 | 2.595 | 17.70° | 131,009 | 1,439 |
| Joint nine-point fit | 3.197 | 2.227 | 2.09° | 125,841 | 0 |
| Nine-point adaptation of Scrollphase | 3.249 | 2.286 | 1.28° | 112,109 | 0 |

Distances are in native voxels. We queried 157 × 157 interior knots
in each direction per patch against the other surface's triangles
(1,577,536 distances per method). The join region covers five knots
across both internal lines. Excess turn is the average of each site's
95th percentile of positive excess in absolute tangent turn over the
reference at 322 crossings. A flagged face is collapsed or reverses
orientation relative to the starting cubic chart. This check cannot
identify a jump to another winding.

The joint fit reduced excess turn at all 32 sites and mean error around
the joins at 27. The whole-patch reduction of 6.0% missed the 10% target.
The 95% resampling interval ran from a 5.6% increase to a 16.8% reduction.
One site supplied about 80% of the net gain. All flagged faces in the
stitched result appeared during edge averaging. Scrollphase had fewer
large distances and lower excess turn than the joint fit.

The table uses unrounded Python proposals. On the same sites the native
command kept all 288 guides fixed and every one of the 829,472 output
positions lay within 0.0015 voxel of the Python fit. Review the sheet
in CT even when the joins look smooth.

## Large-grid results

We evaluated one contiguous 64-cell region on each of PHerc0139, PHerc0211,
PHerc0306B, PHerc0343, PHerc0814 and PHerc0841. All fits used the 81
reference guides. We measured the distance from each of the other 4,144
original knots per region to the nearest proposed triangle. Both the
endpoint and the sampling density differ from the nine-point comparison.
The sample overlaps earlier experiments. Treat it as a feasibility check.

| Method | Mean, voxels | Above 4 | Above 10 | Reversed faces on each triangulation |
|---|---:|---:|---:|---:|
| Natural splines alone | 5.834 | 11,446 | 4,268 | 0 / 0 |
| Separate fits with averaged edges | 1.798 | 2,818 | 592 | 4,763 / 4,758 |
| Separate fits with guarded boundary repair | 1.771 | 2,741 | 558 | 0 / 0 |
| Sparse adaptation of Scrollphase | 1.842 | 2,791 | 558 | 0 / 0 |
| Continuous guide patch | 1.829 | 2,732 | 643 | 0 / 0 |

All five Python methods kept the guides fixed. The continuous fit avoided
the reversed faces seen with simple averaging, but missed the target of
10% lower mean error. It improved four regions and increased the overall
mean by 1.75%. PHerc0343 accounted for 598 of its 643 distances above ten
voxels. Guarded boundary repair had the best mean, and that advantage over
the continuous fit disappeared when PHerc0343 was removed. Local triangle
orientation alone is a poor test of whether a fit follows the intended
sheet.

The native command fitted all six regions. All 486 saved guides were exact.
Across 2,465,286 vertices, the largest XYZ distance to the continuous
Python prediction was 0.00183 voxel. That comparison checks implementation
agreement. The 24,864 original non-guide knots supply the accuracy table.

### Development of the Joint estimate

On these same six regions, the Joint implementation in Python gave a
mean distance of 1.660 voxels with 2,392 distances above four voxels and
517 above ten. It improved four of six regional means relative to Global.
PHerc0343 contributed 501 of the 517 large distances. The worst distance
anywhere was 43.11 voxels. All guides stayed fixed and both local face
tests passed. The native offset solver agreed with the Python offsets
to 0.00001 voxel on the PHerc0306B and PHerc0343 profile arrays.

These numbers come from a search over 24 path variations after the six
regions had already been scored. Use them as development evidence only.
Inspect both estimates in CT when the choice affects a reconstruction.

### Which guide fit to try first

Global remains the default. In a separate transfer test on PHerc0125 and
PHerc0800, Global had the smallest mean nearest-triangle distance (2.216
voxels). Anchor improved on Blend during development but failed the
comparison on these two specimens. At 32 curved sites with nine exact
guides per site, Anchor had 39 errors over ten voxels along the original
chart normal, versus 28 for Blend, across 8,960 withheld control points.
It corrected six such errors and introduced seventeen. Its mean nearest
distance rose to 2.337 from 2.262 voxels. All outputs were saved before
scoring. These numbers measure agreement with reference meshes under
precise guide placement. Check the local CT before choosing a fit.

In a comparison on 44 additional curved regions before Anchor was
developed, Blend had the lowest mean distance to existing reference
meshes. Joint was close and uses only the natural
chart profiles. Use Joint to limit sampling, or compare all four when the
extra reads are affordable. Inspect the original CT before accepting
either proposal. Guide errors and disagreements near another sheet can
dominate these averages.

The comparison used PHerc0139, PHerc0306B, PHerc0814 and PHerc0841.
All four scans had appeared in development. The new sites avoided
previously recorded test locations and one another. We selected for
higher curvature within each group. Thirty-two sites used nine guides
and twelve used sixteen. At each site the methods received the same
precise guide coordinates from the reference surface. We compared each
remaining source knot to its nearest point on the dense mesh, then
weighted site means equally. The last two columns pool counts across
16,268 withheld knots per method.

| Python reference fit | Mean distance in voxels | Over 4 | Over 10 |
| --- | ---: | ---: | ---: |
| Blend | 2.566 | 3,096 | 372 |
| Joint | 2.644 | 3,211 | 458 |
| Sparse adaptation of Scrollphase | 2.744 | 3,537 | 420 |
| Global | 2.862 | 3,827 | 542 |
| Guarded | 3.024 | 4,121 | 601 |

We fixed the methods and decision rule before scoring and verified
all predictions before loading the withheld references. Blend improved
the primary comparison with Guarded by 15.14%, winning 35 of 44 sites.
It retained all 480 guides and passed both diagonal checks. The gain
ranged from 12.37% to 16.71% when omitting one scan at a time. At
matching grid indices the gain was only 2.75%. One PHerc0306B site
contributed 100 of the 372 distances above ten voxels.

The broader 10% target failed. Gains were 10.34% over Global, 6.50%
over the Scrollphase adaptation and 2.97% over Joint. The comparison
measures agreement with existing meshes under perfect guide placement.
Source meshes may contain errors and model overlap is unknown. These
numbers cannot establish correct layer identity, operator time savings
or performance on new scrolls.

## Experimental path consensus

Starting at each guide, follow the local phase shifts outward along the
grid. At a knot, combine estimates arriving from the row and column
directions, giving less weight to paths across weak responses. Combine
the resulting guide estimates with a robust weighted average. A smoothed
correction nudges the phase solution toward that consensus, with less
movement where the existing fit already has strong M7 support. For this
estimator the initial phase pass uses the four-point regularization on
both sizes. The default nine-guide phase fit uses stronger bending and
weaker ridge attraction.

These comparisons reuse previously opened sites. The estimator was
designed on 32 other four-guide patches. All placements were simulated
from existing surface coordinates. The units are mean symmetric distance
to the opposing triangles, in native voxels.

| Panel | Default phase | Path consensus | Lower mean with paths |
|---|---:|---:|---:|
| Remaining 64 four-guide sites from four scrolls | 2.666 | 2.390 | 39 of 64 |
| 64 four-guide ATLAS sites | 1.854 | 1.775 | 34 of 64 |
| 32 nine-guide sites | 3.197 | 3.073 | 16 of 32 |

On ATLAS the overall number of distances over ten voxels fell from 2,268
to 2,063, compared with 906 for the Scrollphase adaptation. On PHerc0846A
alone it rose from 1,578 to 1,725. The largest-disagreement location landed
on an edge in 33 of 64 cases. Its 11 × 11 neighborhood, clipped at edges,
identified a distance above ten voxels on only one of the eight affected
phase sites. The weak-support neighborhood found the same one. Neither
rule can clear a patch for use.

On the wider sites the range of plausible mean improvements included zero.
The path fit increased excess turn near joins on 25 of 32 patches. Keep
the default nine-point fit when smooth joins matter.

On the 64 earlier four-guide sites and all 32 nine-guide sites, the native
comparison ran in both save directions. Switching estimators swapped the
offsets exactly. The default mesh matched the earlier native output at
all 1,249,376 vertices. The path mesh differed from the Python path fit
by at most 0.00285 voxel in XYZ. This measures implementation agreement.
It cannot validate the choice of sheet.
