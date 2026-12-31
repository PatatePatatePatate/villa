# Follow a sheet from four VC3D points

`vc_surface_from_corners` proposes a small, **unreviewed** tifxyz surface.
It uses four ordered points on one layer and the local M7 surface prediction.
It does not train a model, read ink, or modify an existing surface. Use it where
you can identify the same sheet at the four corners and inspect the interior
against CT. An incorrect sheet can have excellent prediction support.

## Build and test

Use the usual Volume Cartographer dependencies, with the working directory
set to `volume-cartographer`. The command uses the CPU. No GPU or model
weights are needed once you have the M7 volume.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVC_BUILD_APPS=ON -DVC_TESTING=ON
cmake --build build --target vc_surface_from_corners \
  test_corner_phase test_corner_points test_corner_surface
ctest --test-dir build -R '^test_corner_(phase|points|surface)$' --output-on-failure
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
  An export with an unresolved `coordinate_binding` is refused. Re-export
  in the target frame. Keep the original binding intact.
  When the Zarr store has no volume ID or transform, verify its registration
  yourself. Coordinates inside the array alone cannot establish alignment.
* Leave room for 44 voxels along both directions of every normal. By default
  all chunks covering the search box must be present. Use `--allow-sparse`
  only for a known intentionally sparse store with zero fill. An incomplete
  download can otherwise look like a region without sheet predictions.
  A corrupt chunk encountered during reading remains an error.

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

### Review a group of similar patches

Give each proposal a separate output directory. In your file manager,
search their common parent for `profiles.json`. Select the matches and
drop them together into the inspector. You can open up to 128 files,
32 MiB each and 512 MiB in total. The surface UUID distinguishes repeated
filenames. Use **Previous** and **Next** to step through the proposals.
The browser reads files locally and keeps only one decoded proposal for
display. Reopening a file requires access to the original local file.

For matching grid sizes the inspector shows higher priorities first. A
priority is a relative ordering for comparable patch sizes and pitches.
There is no pass threshold. Older files without scores remain viewable.
A mix of grid sizes keeps input order.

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

## Method

The reader constructs a bilinear surface between the four points and samples
89 M7 values along each unit normal, every voxel from −44 through +44.
Changes in analytic phase between neighboring profiles estimate the local
displacement of the sheet. The fitter integrates those edge estimates with
the four corners fixed. Six successively narrower bands reduce the influence
of competing layers. The final passes add a small attraction to nearby
ridges. Signed offsets stay within ±42 voxels, leaving room for interpolation
at either end. The output is a proposal even when every numerical check passes.

## Where it can help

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
