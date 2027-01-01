"""Train on one generated weak sheet, test on another using the real Villa command."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import example
from example_calibration import FIELD, PITCH, profile
from vesuvius_edge import certificate
from vesuvius_edge.calibration import Model
from vesuvius_edge.files import run


def fixture(work, z, bend, train):
    work.mkdir()
    chart, _, sample = profile(24, z, bend)
    edge = chart if train else chart[1:-1, :5]

    def response(x, y, z, kind):
        return sample(np.stack(np.broadcast_arrays(x, y, z), axis=-1))

    src, volume = example.native_fixture(work, edge, "weak", response)
    return src, volume, chart


def invoke(*args, cwd):
    proc = subprocess.run(
        list(map(str, args)), cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, timeout=180
    )
    if proc.returncode:
        raise RuntimeError((proc.stderr + proc.stdout)[-500:].decode(errors="replace"))


def exercise(root, exe):
    known, training, _ = fixture(root / "known", 101.0, 0.0018, True)
    manifest = root / "cases.json"
    model = root / "local.json"
    entry = {
        "specimen": "toy",
        "pitch_um": PITCH,
        "reference": str(known),
        "volume": str(training),
        "crops": [{"row": 0, "column": 0, "height": 24}],
    }
    manifest.write_text(json.dumps({"field_id": FIELD, "charts": [entry]}), encoding="utf-8")
    invoke(
        sys.executable,
        "-IB",
        HERE / "fit_local.py",
        "--manifest",
        manifest,
        "--exe",
        exe,
        "--output",
        model,
        cwd=root,
    )
    trained = Model.load(model)
    if (trained.specimens, trained.cases, trained.observations) != (1, 1, 480):
        raise RuntimeError("unexpected training counts")

    seed, volume, target = fixture(root / "next", 115.0, 0.0024, False)
    native, report = root / "raw.tifxyz", root / "growth.json"
    invoke(
        exe,
        "-i",
        seed,
        "-n",
        volume,
        "-o",
        native,
        "--sides",
        "right",
        "--cells",
        20,
        "--rounds",
        1,
        "--threads",
        1,
        "--walk-mode",
        "projection",
        "--report",
        report,
        cwd=root,
    )
    plain, fitted = root / "preview.tifxyz", root / "adjusted.tifxyz"
    initial = run(seed, native, volume, report, plain)
    invoke(
        sys.executable,
        "-B",
        "-m",
        "vesuvius_edge",
        "--edge",
        seed,
        "--projection",
        native,
        "--volume",
        volume,
        "--growth-report",
        report,
        "--model",
        model,
        "--field-id",
        FIELD,
        "--pitch-um",
        PITCH,
        "--output",
        fitted,
        cwd=HERE,
    )
    info = json.loads((fitted / "review.json").read_text(encoding="utf-8"))
    decision = info["calibration"]
    if (
        decision["model_sha256"] != trained.fingerprint()
        or decision["preview_sha256"] != initial["result_sha256"]
    ):
        raise RuntimeError("preview or model mismatch")
    values = {}
    for name, folder in (("native", native), ("basic", plain), ("fitted", fitted)):
        q = example.grid(folder)
        if q.shape != (24, 25, 3) or q[:, :5].tobytes() != target[1:-1, :5].tobytes():
            raise RuntimeError("changed input coordinates")
        values[name] = round(float(np.mean(np.abs(q[:, 5:, 2] - target[1:-1, 5:25, 2]))), 6)
    if not certificate.verify(q[:, :5], q[:, 5:], info["certificate"]["axis"])[0]:
        raise RuntimeError("could not reproduce the geometry certificate")
    return {
        "source": "two synthetic sheets",
        "step": decision["step"],
        "mean_absolute_Z_error_at_matching_indices": values,
        "review_required": info["review_required"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="path to vc_extend_edge")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="edge-fit-") as tmp:
        result = exercise(Path(tmp).resolve(), args.exe.resolve(strict=True))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
