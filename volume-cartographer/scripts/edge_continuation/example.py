"""Show accepted, ambiguous and signal-free synthetic continuations with no downloads."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vesuvius_edge import PreviewRefused, refine
from vesuvius_edge.files import run

SIDE = 224


def height(x, y):
    """The target bends outside the five known columns, with a gentler slope across y."""
    return 96.0 + 0.003 * np.maximum(x - 78.0, 0.0) ** 2 + 0.03 * (y - 100.0)


def probability(x, y, z, kind):
    dz = z - height(x, y)
    if kind == "blank":
        return np.zeros_like(dz)
    value = 0.88 * np.exp(-0.5 * (dz / 1.8) ** 2)
    if kind == "two_layers":
        other = dz + 11.0 + 2.0 * np.sin(y / 16.0)
        value += 0.93 * np.exp(-0.5 * (other / 1.9) ** 2)
    return np.clip(value, 0.0, 1.0)


def plane():
    r, c = np.indices((24, 25))
    x, y = 66.0 + 3.0 * c, 66.0 + 3.0 * r
    return np.stack((x, y, height(np.minimum(78.0, x), y)), axis=-1).astype("<f4")


def grid(path):
    return np.stack([tifffile.imread(path / (a + ".tif")) for a in "xyz"], axis=-1)


def native_fixture(root, edge, kind, response=probability):
    src = root / "start.tifxyz"
    src.mkdir()
    for i, a in enumerate("xyz"):
        tifffile.imwrite(src / (a + ".tif"), edge[..., i], metadata=None, photometric="minisblack")
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "scale": [1 / 3, 1 / 3],
        "uuid": "synthetic",
        "name": "synthetic",
    }
    (src / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    zarr = root / "prediction.zarr"
    level = zarr / "0"
    level.mkdir(parents=True)
    (zarr / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    n = SIDE // 4
    spec = {
        "zarr_format": 2,
        "shape": [SIDE] * 3,
        "chunks": [n] * 3,
        "order": "C",
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "filters": None,
        "dimension_separator": "/",
    }
    (level / ".zarray").write_text(json.dumps(spec), encoding="utf-8")
    for idx in np.ndindex(4, 4, 4):
        z, y, x = np.ogrid[tuple(slice(i * n, (i + 1) * n) for i in idx)]
        path = level.joinpath(*map(str, idx))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.rint(response(x, y, z, kind) * 255).astype("u1").tofile(path)
    return src, zarr


def walk(exe, side, root, kind):
    # Reorient the input so every growth direction tests the same target sheet.
    edge = plane()[:, :5]
    if side in ("left", "up"):
        edge = edge[:, ::-1]
    if side in ("up", "down"):
        edge = edge.transpose(1, 0, 2)
    src, zarr = native_fixture(root, edge.copy(), kind)
    out, report, dest = root / "grown.tifxyz", root / "walk.json", root / "check.tifxyz"
    cmd = [
        str(exe),
        "-i",
        str(src),
        "-n",
        str(zarr),
        "-o",
        str(out),
        "--sides",
        side,
        "--cells",
        "20",
        "--rounds",
        "1",
        "--threads",
        "1",
        "--walk-mode",
        "projection",
        "--report",
        str(report),
    ]
    p = subprocess.run(cmd, capture_output=True, cwd=root, timeout=120, check=False)
    if p.returncode:
        raise RuntimeError((p.stderr + p.stdout)[-500:].decode(errors="replace"))
    info = run(src, out, zarr, report, dest)
    a, b = grid(out), grid(dest)
    if side in ("up", "down"):
        a, b = a.transpose(1, 0, 2), b.transpose(1, 0, 2)
    if side in ("left", "up"):
        a, b = a[:, ::-1], b[:, ::-1]
    if not np.array_equal(a[:, :5], b[:, :5]) or not np.array_equal(a[:, :5], plane()[:, :5]):
        raise RuntimeError("changed input coordinates")
    if info != json.loads((dest / "review.json").read_text(encoding="utf-8")):
        raise RuntimeError("saved report does not match preview")
    return a[:, 5:], b[:, 5:], info


def array_example(kind):
    xyz = plane()

    def sample(points):
        return probability(*np.moveaxis(points, -1, 0), kind).astype("<f4")

    p = xyz[:, 5:]
    q, info = refine(xyz[:, :5], p, (SIDE,) * 3, sample)
    if kind == "blank" and info["unsupported_panel_rows"] != [0]:
        raise RuntimeError("a blank prediction must generate a warning")
    return p, q, info


def vertical_error(xyz):
    x, y, z = np.moveaxis(xyz.astype(float), -1, 0)
    return round(float(np.abs(z - height(x, y)).mean()), 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="optional path to an installed vc_extend_edge")
    parser.add_argument("--side", choices=["right", "left", "up", "down"], default="right")
    args = parser.parse_args()
    if args.exe is None and args.side != "right":
        parser.error("--side is for the native example only")
    examples = []
    kinds = ("single_layer", "two_layers") if args.exe else ("single_layer", "two_layers", "blank")
    for kind in kinds:
        try:
            if args.exe:
                with tempfile.TemporaryDirectory(prefix="edge-example-") as tmp:
                    p, q, info = walk(
                        args.exe.resolve(strict=True), args.side, Path(tmp).resolve(), kind
                    )
            else:
                p, q, info = array_example(kind)
        except PreviewRefused as exc:
            parser.exit(2, f"Synthetic example {kind} refused. {exc}\n")
        examples.append(
            {
                "fixture": kind,
                "original_mean_abs_z": vertical_error(p),
                "preview_mean_abs_z": vertical_error(q),
                "unsupported_panel_rows": info["unsupported_panel_rows"],
                "unsupported_seam_rows": info["unsupported_seam_rows"],
                "review_required": info["review_required"],
            }
        )
    print(
        json.dumps(
            {
                "source": "synthetic",
                "mode": f"vc_extend_edge {args.side}"
                if args.exe
                else "flat extrapolation, array API",
                "units": "vertical distance to the analytic sheet in voxels",
                "examples": examples,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
