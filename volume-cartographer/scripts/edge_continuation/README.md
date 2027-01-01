# Review a 20-cell continuation from Villa

The [preview](vesuvius_edge/preview.py) follows local contours through a surface prediction to adjust a strip grown by `vc_extend_edge`. It keeps the old points fixed and writes a new coordinate-only tifxyz with a review report. Run it locally. It works offline and needs no editor. The default method needs only the existing surface prediction. An [optional calibration](#optional-calibration-on-traced-examples) can learn from locally held traced examples.

**Inspect every result on the source scan.** A smooth strip can cross onto the wrong sheet. Geometry alone can move points in areas with no signal. The optional reconstruction of folded strips introduces larger risks and is disabled by default.

## Try a synthetic example

Use Python 3.11 or newer. From the directory containing this file, in an isolated Python environment, run the following.

```sh
python3 -m pip install -r requirements.txt
python3 -IB test_preview.py
python3 -IB example.py
```

The example extends a flat grid toward a bending analytic sheet, adds a parallel sheet and then removes the signal entirely. It reports mean absolute vertical errors and identifies panels without contour support. This demonstration uses arrays. To exercise the native path too, provide the full path to a built [Villa command](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/volume-cartographer/apps/VC3D/cli/vc_extend_edge.cpp).

```sh
python3 -IB example.py --exe /path/to/vc_extend_edge --side right
```

The second command generates its own input surface, two small Zarr volumes in sequence and a fresh output directory for each run. Temporary examples are removed on exit. Only the two nonblank cases run through the native command. Both error measures are in voxels. The example uses vertical distance at the predicted XY, while the scroll study measures displacement along the reference normal.

## Use your own registered surface and prediction

Use absolute paths to an existing dense input and the matching aligned M7 group. Create a fresh working directory with room for two surfaces and a JSON report. Use a single growth direction, one round, projection with the midpoint integrator and no normal offset. Keep the report next to the files it describes.

```sh
EXE=/path/to/vc_extend_edge
EDGE=/path/to/input.tifxyz
M7=/path/to/m7.zarr
WORK=/path/to/new-working-directory
mkdir "$WORK" &&
"$EXE" -i "$EDGE" -n "$M7" -o "$WORK/grown.tifxyz" \
  --sides right --cells 20 --rounds 1 --threads 1 \
  --walk-mode projection --report "$WORK/growth.json" &&
python3 -B -m vesuvius_edge \
  --edge "$EDGE" --projection "$WORK/grown.tifxyz" \
  --volume "$M7" --growth-report "$WORK/growth.json" \
  --output "$WORK/review.tifxyz"
```

If the baseline has a fold and you want to examine an experimental rebuild, rerun the Python command with `--rescue` and a fresh output name. Do not feed the review copy into a new growth step. The tool refuses directories that already contain a `review.json` sidecar. Retain the original command product and original surface.

### What the inputs must contain

* A dense, finite XYZ grid with one float32 plane per file and positive scale factors in `meta.json`. Each directory must have exactly `x.tif`, `y.tif`, `z.tif` and `meta.json`. Each plane is limited to 4,000,000 pixels. Some compressed TIFFs, including LZW, may require the optional `imagecodecs` package. Additional channels, masked points and sentinels are outside the current scope. Do not remove channels from a working segment to bypass this check.
* At least five known columns in growth order and 24 to 512 rows along the edge. For top or bottom growth the roles of the axes swap. The growth report must describe one complete 20-cell step without rejected vertices or missing normals. It must reference the original inputs and exact projection. All observed coordinates must survive byte for byte.
* A local Zarr v2 group containing a C-ordered, level-zero ZYX array of uint8 probabilities, with no filters. Raw and Blosc blocks using Zstd, LZ4 or BloscLZ are supported with either slash or dot keys. Blocks must have at least two samples per axis and at most 32 MiB decoded. Missing chunks required by the base preview cause a refusal. Every 24-row panel must fit a padded box of at most 100 million voxels and at most 4,096 chunks. The user must verify registration and scan identity. Voxel coordinates alone cannot establish that two volumes are aligned.
* A new destination ending in `.tifxyz` in an existing directory outside all input trees. The destination filesystem must support hard links. Output retains XYZ and scale, with a new identifier based on the directory name, fresh bounds and actual grid dimensions. Use a unique name. Custom metadata and extra channels are not carried into the review copy.

Villa can retain optional width or height fields from the earlier surface. The command report and the three decoded TIFFs must agree. Only inherited values matching the old dimensions are tolerated and listed in `inherited_grid_fields`. Any other discrepancy is an error. Scale values must agree exactly after the same float32 conversion used by [QuadSurface](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/volume-cartographer/core/src/QuadSurface.cpp#L1261). A change in the JSON value that disappears at that precision is flagged in `scale_rounded`. A difference of one float32 step is rejected.

## How to inspect the result

1. Read `review.json`. Locate `largest_move_saved_tiff_index` and every entry of `moves_over_span_details`. Saved TIFF positions are zero-based row and column. The warning threshold equals twenty times the median known step length. It is a post hoc screen for review.
2. Locate every panel in `unsupported_panel_rows` and `unsupported_seam_rows`. Each entry is the starting line of a 24-line window along the edge. The first list indicates no usable reciprocal matches in that window. The second indicates none connecting the observed and new columns. Count support with `panels[].contours`. A strong neighboring sheet can create apparently good matches.
3. In a viewer, compare the input and both continuations against the same orthogonal CT slices. Check the join, both corners, the tip and all flagged points. Check continuity of fibers on the rendered surface, then check for intersections with the rest of the segment. If the assigned sheet is unclear, leave the original intact.

## Algorithm and limits

The algorithm takes 113 samples along the smoothed normal at each position. It pairs nearby profile crossings of like polarity in both directions. Consistent local displacements constrain a regularized surface estimate with the five observed columns fixed. A second step adjusts spacing and shear along the estimated surface. On longer edges it blends overlapping windows before the final checks. Optional fold repair starts from a separate intrinsic surface fit and damps both corrections.

The final [geometric test](vesuvius_edge/certificate.py) checks for an injective planar projection of the retained five columns and all twenty proposed columns. It uses exact signs for the saved float32 coordinates. The proof covers only the local chart. It cannot establish physical sheet identity or separation from remote parts of the segment. A refusal can occur for a valid surface with no acceptable projection.

## Optional calibration on traced examples

If you have a known example of where the projection drifts, you can fit a local correction. Use the same prediction version at training and review time. It is an experiment for edges of **exactly 24 or 64 rows** in growth order. The ordinary preview has no dependency on a calibration file.

### Run without scroll data

```sh
python3 -IB test_calibration.py
python3 -IB test_fit_local.py
python3 -IB test_adjustment_files.py
python3 -IB example_calibration.py
python3 -IB example_native_fit.py --exe /path/to/vc_extend_edge
```

The first example uses arrays and a flat extrapolation. The second runs the Villa executable on a known bent sheet and again on a different synthetic bend, then applies the command-line tool. Both examples measure vertical error at matching grid indices. The native example uses two temporary 224³ volumes and deletes them on exit. These demonstrations test the workflow. Training and test surfaces come from the same analytic family.

### Local calibration from a traced chart

Run from `edge_continuation` with a trusted Villa executable. Use a new filename in an existing private directory outside every reference and prediction tree.

```sh
python3 -IB fit_local.py --manifest /private/training.json --exe /path/to/vc_extend_edge --output /private/local.json
```

For example, the following `training.json` needs a chart with at least 96 rows and 26 columns.

```json
{
  "field_id": "M7-v1",
  "charts": [{
    "specimen": "A",
    "pitch_um": 7.91,
    "reference": "/data/known.tifxyz",
    "volume": "/data/prediction.zarr",
    "crops": [
      {"row": 0, "column": 0, "height": 24},
      {"row": 30, "column": 0, "height": 64}
    ]
  }]
}
```

Use the true field version and native voxel pitch in micrometers. Verify the registration of the dense XYZ grid to the level-zero M7 volume. Keep all entries for each physical specimen consecutive, with a consistent name and pitch. Reserve separate specimens for evaluation.

Offsets are zero-based in the stored chart, with growth toward increasing columns. Height H is 24 or 64. Each crop spans H + 2 rows and 26 columns, including support for centered differences. Native growth gets only the five observed columns `chart[1:-1, :5]` and the M7 volume in a fresh working directory. The held-back surface stays in Python. The script runs the public preview with fold rescue enabled, then fits against columns 5 through 24. A warning-only preview remains eligible. Missing sampled data, refused previews and duplicate seeds stop the fit.

### Apply the new weights

Run this from the same folder as the original preview. It uses the variables above and a different destination. Add `--rescue` only if you intend to examine an experimental reconstruction.

```sh
python3 -B -m vesuvius_edge \
  --edge "$EDGE" --projection "$WORK/grown.tifxyz" \
  --volume "$M7" --growth-report "$WORK/growth.json" \
  --model /private/local.json --field-id M7-v1 --pitch-um 7.91 \
  --output "$WORK/calibrated.tifxyz"
```

The field identifier must match the fit exactly. The voxel pitch must be one of the recorded training values. These are operator declarations. The code cannot independently confirm the alignment, spacing or the identity of the prediction. Keep the weights, manifest, surfaces and audit records private under the applicable data terms.

A failure of the original preview stops the command. If the optional step alone lacks coverage or fails the geometry checks, the output retains the original preview. A block that disappears or changes when read again causes an error. Read `review.json` before using the output. The `calibration` section records the model fingerprint, original preview hash, step size and any reason for skipping. A step of zero means the original preview was retained. A nonzero value gives the fraction of the proposed motion accepted by the geometry checks.

[Motion features](vesuvius_edge/motion.py) encode changes in the normal profiles and chart curvature at several scales. The [fit](vesuvius_edge/calibration.py) streams 100 features per position into a weighted ridge regression with a 0.05 penalty scaled by feature energy within each specimen. The target is signed displacement along the traced reference normal. Strong central contrast or little variation along the observed profiles suppresses the adjustment. Requested shifts are clipped at 12 voxels before scaling. The search tries one, one half, one quarter and one eighth of the resulting step and rechecks the geometry in float32 at each attempt.

### What changed on existing traces?

The table compares the native projection kernel at [Villa PR 3191](https://github.com/ScrollPrize/villa/pull/3191) revision `68febc250b21e51927e78717f2800ffc1fc862aa`, the [earlier preview](https://github.com/PatatePatatePatate/villa/tree/7ec159566065ce0c79b5a43ad4fde21179d3cd33/volume-cartographer/scripts/edge_continuation) with fold rescue enabled, and that same preview with the optional calibration. Each row covers the same 156,320 traced points. Errors are absolute displacements along the local reference normal in native voxels. For a refused preview the comparison charges the original Villa errors. The command itself produces no review copy in that case.

| Method | Mean error | Points >3 | Points >10 | Entire strips ≤10 |
| --- | ---: | ---: | ---: | ---: |
| Projection | 3.1864 | 57,183 | 8,764 | 164 / 279 |
| Basic preview | 2.6805 | 47,576 | 6,028 | 194 / 279 |
| Plus local calibration | 2.5019 | 43,778 | 5,062 | 205 / 279 |

The last row had **42.2% fewer errors over ten voxels** than projection. It removed 4,317 such errors and introduced 615. This is a retrospective breakdown of an experiment that also tried a separate transport repair. That repair is excluded here. The original experiment required 30 fully supported 64-row strips and obtained 28.

The fit used 308 historical 24-row strips with 147,840 labels from PHerc0814 and PHerc0841. Both scans were familiar during development. Of 445 other primary strips evaluated, 312 had full reference coverage and 279 also had the required projection support. These 279 comprise 251 short and 28 long edges. Nearby observations are correlated. Performance on a different scroll, correct sheet identity and new readable area remain unestablished. No learned parameters or experiment locations are bundled.

A separate replay fitted these modules from the archived inputs and reran them on all 451 placements, including six outside the main study. It reproduced every float32 coordinate across 224,640 proposed points on 398 accepted strips. It also reproduced seven refusals. The other 46 had no supported projection. These were array-level checks using saved native projections. The command-line examples above use generated files.

## Earlier evidence and failures

The offline suite includes 36 base tests and 28 tests of the calibration, local fit and file interface. It checks refusal conditions, protected inputs, folds, constant predictions, double layers, block boundaries, scale rounding, overlap and the four growth directions. On the synthetic native examples the same fixtures are reoriented for each direction. The test build gave mean absolute vertical errors of 0.310 → 0.062 voxels on one layer and 0.371 → 0.119 on two. This is a wiring check on generated inputs. The following comparisons use processed scroll traces and the reference normal, with errors in level-zero voxels.

| Panel | Supported / attempted | Scored positions | Errors above 3 | Errors above 10 |
| --- | ---: | ---: | ---: | ---: |
| Four growth directions, two known specimens | 308 / 384 | 147,840 | 51,493 → 42,557 | 7,468 → 4,472 |
| New target strips on four known charts | 39 / 42 | 780 | 99 → 85 | 24 → 24 |
| Reserved stencils on two of those charts | 3 / 3 | 60 | 12 → 12 | 0 → 0 |

All comparisons start with native projection and enable fold repair for invalid baselines. Unsupported projections are listed in the denominators. The first panel uses 96 traced charts and repeats 77.9% of target grid indices from a different square-gap study. It includes 267 ordinary projections and 41 reconstructed strips. The combined improvement is descriptive. Separate planned tests for normal adjustment with a fallback to the original and for rebuilding invalid strips missed their 15% goals at 14.93% and 14.38%. Although 3,615 severe errors cleared under the combined policy, 619 new ones appeared. The worst normal error rose from 44.7 to 86.5. The over-span warning marked seven reconstructed strips, including the worst corner.

The next two groups use twenty native control points per site on coarser charts. Each input comes only from the visible side, interpolated at one fifth of the original spacing. All 45 source stencils are disjoint. The 39 supported stress cases avoid the old nine-cell squares, although 732 of 780 target positions lie in the broader history of earlier experiments. This group missed its 15% target and two of four specimens improved. One severe error cleared and one appeared. The three reserved stencils avoid the recorded earlier rectangles. They are far too few to establish transfer. None of these studies establishes a new scroll reading or validates extending a long edge without inspection.

In a separate file compatibility check, 42 full native file round trips agreed exactly with earlier computations. The output contains each newly proposed point in a separate copy. For these 42 file round trips the native command source came from [Villa](https://github.com/ScrollPrize/villa/tree/9adb258d71716921549a73e20a0c6a15cc195cf9) with an output-matched [gradient cache](https://github.com/PatatePatatePatate/villa/commit/fe8e0cd28550ff99c35e9a654d69e2f4b463e9b6). The Python example needs no cache patch. The primary projection in the 39- and three-site comparisons ran through an instrumented version of the PR field. The test environment used macOS on Apple Silicon, Python 3.12.14, NumPy 2.6.0, SciPy 1.18.1, tifffile 2026.12.12 and numcodecs 0.18.0. Other software versions may change floating point decisions.

## Sources and acknowledgments

The measurements use processed reference surfaces, M7 predictions and scan data from [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite), including the work of the surface annotators, mesh generators and M7 contributors. Credit Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Data used for the legacy scans were obtained from EduceLab-Scrolls, EduceLab at the University of Kentucky. See [Parsons, Parker, Chapman, Hayashida and Seales, 2023](https://doi.org/10.48550/arXiv.2304.02084). Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt) for any private input or derived surface. This distribution contains code, generated examples and summary statistics only.

Codex contributed substantially to the method, implementation, numerical experiments, tests and documentation under Gueorgui Maissouradze’s direction. Independent human review is pending.
