"""Fit a private local model from known dense charts and fresh rightward projections."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vesuvius_edge import files, preview
from vesuvius_edge.calibration import fit, training_case
from vesuvius_edge.preview import PreviewRefused, require


def _input(path):
    require(isinstance(path, (str, Path)) and Path(path).is_absolute(), "use absolute input paths")
    return Path(path).resolve(strict=True)


def _plan(manifest, dest):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), "duplicate manifest field")
        return obj

    plan = json.loads(files._bytes(manifest, 2**20), object_pairs_hook=unique)
    require(
        isinstance(plan, dict) and set(plan) == {"field_id", "charts"},
        "expected field_id and charts",
    )
    # fit validates field_id before requesting the first case.
    charts = plan["charts"]
    require(isinstance(charts, list) and charts, "expected at least one chart")
    pitches, previous = {}, None
    for chart in charts:
        require(
            isinstance(chart, dict)
            and set(chart) == {"specimen", "pitch_um", "reference", "volume", "crops"},
            "invalid chart fields",
        )
        label, pitch = chart["specimen"], chart["pitch_um"]
        require(
            isinstance(label, str)
            and 1 <= len(label) <= 256
            and label.strip() == label
            and label.isprintable(),
            "invalid specimen",
        )
        require(
            label == previous or label not in pitches, "keep charts for each specimen contiguous"
        )
        previous = label
        require(
            type(pitch) in (int, float) and 0 < pitch <= 1e100,
            "expected positive finite pitch_um",
        )
        require(pitches.setdefault(label, pitch) == pitch, "pitch changed within one specimen")
        for key in ("reference", "volume"):
            root = _input(chart[key])
            require(root.is_dir(), f"expected {key} directory")
            # Also check identities on case-insensitive filesystems, before any scratch writes.
            require(
                not dest.is_relative_to(root) and all(not p.samefile(root) for p in dest.parents),
                "keep output outside inputs",
            )
            chart[key] = root
        crops = chart["crops"]
        require(isinstance(crops, list) and crops, "expected at least one crop per chart")
        for crop in crops:
            require(
                isinstance(crop, dict)
                and set(crop) == {"row", "column", "height"}
                and all(type(n) is int and n >= 0 for n in crop.values())
                and crop["height"] in (24, 64),
                "expected nonnegative integer row and column, height 24 or 64",
            )
    return plan


def _project(exe, work, seed, scale, sampler):
    src, out, report = work / "seed.tifxyz", work / "grown.tifxyz", work / "growth.json"
    src.mkdir()
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(
            src / (axis + ".tif"), seed[..., i], metadata=None, photometric="minisblack"
        )
    # Never copy reference metadata such as its path, dimensions or bounding box.
    meta = {"format": "tifxyz", "type": "seg", "scale": scale, "uuid": "seed", "name": "seed"}
    (src / "meta.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")
    cmd = [
        str(exe),
        "-i",
        str(src),
        "-n",
        str(sampler.root),
        "-o",
        str(out),
        "--sides",
        "right",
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
    proc = subprocess.run(
        cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False
    )
    if proc.returncode:
        detail = (proc.stderr + proc.stdout)[-500:].decode(errors="replace")
        raise PreviewRefused(f"native projection failed ({proc.returncode}) {detail}")

    record = files._json(report)
    step = files._validate_growth(
        record, {"input": src, "output": out, "normals_volume": sampler.root}
    )
    h = len(seed)
    require(
        step.get("side") == "right"
        and step.get("lines") == h
        and record.get("grid_before") == [h, 5]
        and record.get("grid_after") == [h, 25]
        and record.get("added") == step.get("added") == h * 20,
        "incomplete right projection",
    )
    old, old_meta = files._read_grid(src)
    grown, grown_meta = files._read_grid(out, inherited=seed.shape[:2])
    require(old.shape == seed.shape and grown.shape == (h, 25, 3), "unexpected grid dimensions")
    require(old.tobytes() == seed.tobytes() == grown[:, :5].tobytes(), "changed seed coordinates")
    require(
        old_meta["scale"] == scale
        and np.array_equal(
            np.asarray(scale, dtype="<f4"), np.asarray(grown_meta["scale"], dtype="<f4")
        ),
        "changed surface scale",
    )
    require((grown < sampler.shape).all(), "projection outside volume")
    proposal, _ = preview.refine(seed, grown[:, 5:], sampler.shape, sampler, rescue=True)
    return proposal


def train(manifest, exe, output):
    manifest, exe = _input(manifest), _input(exe)
    require(exe.is_file() and os.access(exe, os.X_OK), "expected executable vc_extend_edge")
    output = Path(output)
    require(
        output.is_absolute() and output.parent.is_dir(),
        "use an absolute output path with an existing parent",
    )
    require(not os.path.lexists(output), "destination exists")
    dest = output.parent.resolve(strict=True) / output.name
    plan = _plan(manifest, dest)

    def cases():
        for i, spec in enumerate(plan["charts"], 1):
            try:
                xyz, meta = files._read_grid(spec["reference"])
                sampler = files.LocalM7(spec["volume"])
            except (
                ValueError,
                TypeError,
                OSError,
                ArithmeticError,
                RuntimeError,
                ImportError,
            ) as error:
                raise PreviewRefused(f"chart {i} could not be opened. {error}") from error
            for j, crop in enumerate(spec["crops"], 1):
                r, c, h = crop["row"], crop["column"], crop["height"]
                chart = xyz[r : r + h + 2, c : c + 26].copy()
                try:
                    require(chart.shape == (h + 2, 26, 3), "crop outside reference")
                    require((chart < sampler.shape).all(), "reference crop outside volume")
                    with tempfile.TemporaryDirectory(prefix=".fit-", dir=dest.parent) as tmp:
                        proposal = _project(
                            exe, Path(tmp), chart[1:-1, :5].copy(), meta["scale"], sampler
                        )
                    case = training_case(
                        spec["specimen"], spec["pitch_um"], chart, proposal, sampler
                    )
                except (
                    ValueError,
                    TypeError,
                    OSError,
                    ArithmeticError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as error:
                    raise PreviewRefused(f"chart {i}, crop {j} refused. {error}") from error
                yield case

    model = fit(cases(), field_id=plan["field_id"])
    model.save(dest)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="absolute path to training JSON"
    )
    parser.add_argument("--exe", type=Path, required=True, help="absolute path to vc_extend_edge")
    parser.add_argument(
        "--output", type=Path, required=True, help="new absolute model path outside inputs"
    )
    try:
        model = train(**vars(parser.parse_args()))
    except (ValueError, TypeError, OSError, ArithmeticError, RuntimeError, ImportError) as error:
        parser.exit(2, f"Training refused. {error}\n")
    print(f"Saved local model from {model.cases} cases and {model.observations} observations.")


if __name__ == "__main__":
    main()
