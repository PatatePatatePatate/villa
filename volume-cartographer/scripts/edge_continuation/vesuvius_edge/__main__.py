"""Propose a new, coordinate-only review surface after vc_extend_edge."""

import argparse

from .files import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", required=True, help="original dense tifxyz directory")
    parser.add_argument("--projection", required=True, help="new vc_extend_edge tifxyz directory")
    parser.add_argument(
        "--volume", required=True, help="same local, aligned uint8 M7 Zarr v2 group"
    )
    parser.add_argument("--growth-report", required=True, help="vc_extend_edge --report file")
    parser.add_argument("--output", required=True, help="new, separate .tifxyz directory")
    parser.add_argument("--rescue", action="store_true", help="try the exploratory fold repair")
    parser.add_argument("--model", help="optional local calibration JSON from fit_local.py")
    parser.add_argument("--field-id", help="same prediction model and version used in training")
    parser.add_argument(
        "--pitch-um", type=float, help="original isotropic voxel pitch in micrometers"
    )
    try:
        info = run(**vars(parser.parse_args()))
    except (ValueError, TypeError, OSError, ArithmeticError, RuntimeError) as error:
        parser.exit(2, f"Preview refused. {error}\n")
    if "calibration" in info:
        policy = info["calibration"]
        print(
            "Calibration applied."
            if policy["step"]
            else f"Kept the original preview. {policy['reason']}."
        )
    if info["unsupported_panel_rows"]:
        print(
            "No contour support in 24-row panels starting at growth-order rows "
            f"{info['unsupported_panel_rows']}. Geometry alone can move these panels."
        )
    if info["unsupported_seam_rows"]:
        print(
            "No usable matches across the seam for panels starting at growth-order rows "
            f"{info['unsupported_seam_rows']}."
        )
    if info["large_motion"]:
        print(
            f"Large displacement. {info['moves_over_span']} moves exceed the estimated span. "
            "See moves_over_span_details in review.json for every saved TIFF position."
        )
    if info["rescue"]:
        print("Fold repair is experimental. Inspect the new strip on the scan.")
    if info["scale_rounded"]:
        print("Input and projection scales agree at native float32 precision.")
    if info["inherited_grid_fields"]:
        print(
            "The projected metadata used old dimensions. The preview uses the decoded TIFF dimensions."
        )
    print(
        f"Review required. {info['changed']} new vertices changed, "
        f"largest displacement {info['max_move']:.3f} voxels at zero-based TIFF "
        f"[row, column] {info['largest_move_saved_tiff_index']}. Read review.json."
    )
    print(
        "Geometry checks cover only five observed and twenty new positions along growth. "
        "Check sheet identity and intersections with the rest of the surface on the scan."
    )


if __name__ == "__main__":
    main()
