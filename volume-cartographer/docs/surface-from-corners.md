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

* `--volume-uuid` is the catalog volume ID. Keep any leading zeros. Exported
  coordinates are XYZ, while the registered M7 array must be scalar uint8 ZYX.
  Supply the local Zarr store root, for a standalone level-zero array or a
  pyramid. Do not select a child level directly.
* Point locations use stored units per native voxel. A source scale factor
  of 0.5 maps a stored position of 50 to level-zero position 100. If the
  point file has no scale, supply the verified `--source-scale` explicitly.
  For an export in native global voxels without a declared scale, use
  `--source-scale 1`. Explicit arguments must agree with the metadata.
* Only global, aligned coordinates are supported. Crops with shifted origins,
  per-point frame changes and reduced prediction arrays are unsupported.
  When the Zarr store has no volume ID or transform, verify its registration
  yourself. Coordinates inside the array alone cannot establish alignment.
* Leave room for 44 voxels along both directions of every normal. By default
  all chunks covering the search box must be present. Use `--allow-sparse`
  only for a known intentionally sparse store with zero fill. An incomplete
  download can otherwise look like a region without sheet predictions.
  A corrupt chunk encountered during reading remains an error.

## Preview and save

These example IDs are placeholders. Replace the three paths, catalog volume
ID and point IDs with those for your own data.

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

| JSON field | What to check |
|---|---|
| `m7_support` | Fraction of fits at or above 0.2 on the interpolated M7 profile. Low support can indicate missing signal. |
| `min_face_cosine` | Small values indicate steep faces relative to the starting surface. |
| `max_neighbor_offset_step` | Largest change in signed normal displacement between adjacent knots, in voxels. Inspect abrupt changes. |
| `at_search_limit` | Count of knots near the ±42 voxel bound. A smaller area can help. |
| `flags` | Heuristic warnings. An empty list cannot certify the layer. |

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
