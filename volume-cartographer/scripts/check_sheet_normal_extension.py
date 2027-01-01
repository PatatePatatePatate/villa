#!/usr/bin/env python3
"""Compare two stock vc_extend_edge programs on small synthetic sheets, entirely offline.

Requires Python >=3.11, NumPy, tifffile and two local executables on macOS or Linux.
Never replaces user files. Outputs a JSON record to stdout on success.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import tifffile


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def filehash(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(d):
    return {str(f.relative_to(d)): filehash(f) for f in sorted(d.rglob("*")) if f.is_file()}


def input_tiffs(d, points):
    height, width, n = points.shape
    require(n == 3 and points.dtype == np.dtype("<f4"), "expected float32 XYZ")
    require(np.isfinite(points).all() and (points >= 0).all(), "invalid inputs")
    d.mkdir()
    for i, channel in enumerate("xyz"):
        tifffile.imwrite(d / (channel + ".tif"), points[..., i],
                         metadata=None, photometric="minisblack")
    meta = dict(type="segmentation", format="tifxyz", scale=[1., 1.],
                uuid="input", name="input", width=width, height=height)
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def generated(root, shape, chunks):
    """Five columns covering the left margin, a near-parallel sheet and slow warp."""
    require(shape in ("level", "bend"), "unknown fixture")

    def height(x, y):
        wave = 6. * np.sin(.046 * x + .008 * y) + 2. * np.cos(.057 * y)
        return 91. + (wave if shape == "bend" else 0. * wave)

    rows, cols = np.indices((24, 5))
    x, y = 44. + 4. * cols, 50. + 4. * rows
    xyz = np.stack((x, y, height(x, y)), axis=-1).astype("<f4")
    input_tiffs(root / "input.tifxyz", xyz)
    z = root / "volume.zarr"
    a = z / "0"
    a.mkdir(parents=True)
    (z / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    meta = dict(zarr_format=2, shape=[192]*3, chunks=list(chunks), order="C", dtype="|u1",
                compressor=None, fill_value=0, filters=None, dimension_separator="/")
    (a / ".zarray").write_text(json.dumps(meta))
    grid = [range((192 + size - 1) // size) for size in chunks]
    for k, j, i in itertools.product(*grid):
        p = a / str(k) / str(j) / str(i)
        p.parent.mkdir(parents=True, exist_ok=True)
        rz, ry, rx = chunks
        cz, cy, cx = np.ogrid[rz*k:rz*(k+1), ry*j:ry*(j+1), rx*i:rx*(i+1)]
        offset = cz - height(cx, cy)
        intensity = 240. * np.exp(-.5 * (offset / 1.65) ** 2)
        if shape == "bend":
            other = offset - 14. + 2.2 * np.sin(.03 * cx)
            intensity += 182. * np.exp(-.5 * (other / 1.8) ** 2)
        block = np.rint(intensity).clip(0, 255).astype("u1")
        block[(cz >= 192) | (cy >= 192) | (cx >= 192)] = 0
        block.tofile(p)
    return xyz


def process(argv, work, env):
    """Collect per-child CPU and peak RSS. The parent never charges earlier children."""
    output = work / "run.log"
    with output.open("xb") as log:
        begin = time.monotonic()
        with subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT) as p:
            try:
                while True:
                    pid, status, usage = os.wait4(p.pid, os.WNOHANG)
                    if pid:
                        p.returncode = os.waitstatus_to_exitcode(status)
                        break
                    if time.monotonic() - begin > 240:
                        raise TimeoutError("vc_extend_edge exceeded 240 seconds")
                    time.sleep(.002)
            finally:
                if p.returncode is None:
                    p.kill()
                    p.wait()
            wall = time.monotonic() - begin
    if p.returncode != 0:
        msg = output.read_text(errors="replace")[-800:]
        raise RuntimeError(f"exit {p.returncode}\n{msg}")
    return dict(cpu_s=usage.ru_utime+usage.ru_stime, wall_s=wall,
                peak_mib=usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024))


def run(exe, root, tag, observed, rounds, cells):
    work = root / tag
    work.mkdir(mode=0o700)
    out = work / "out.tifxyz"
    receipt = work / "report.json"
    inp = root / "input.tifxyz"
    volume = root / "volume.zarr"
    cmd = [exe, "-i", inp, "-o", out, "-n", volume, "--sides", "right",
           "--cells", str(cells), "--rounds", str(rounds), "--threads", "1",
           "--walk-mode", "projection", "--report", receipt]
    env = dict(os.environ, HOME=str(work), TMPDIR=str(work), XDG_CACHE_HOME=str(work / "cache"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", QT_QPA_PLATFORM="offscreen")
    timing = process(cmd, work, env)
    require(receipt.is_file() and (out / "meta.json").is_file(), "missing report or output")
    info = json.loads(receipt.read_bytes())
    for item, loc in [("input", inp), ("output", out), ("normals_volume", volume)]:
        require(Path(info.pop(item)) == loc, "unexpected file in report")
    timing["command_s"] = info.pop("seconds")
    require(all(math.isfinite(x) and x > 0. for x in timing.values()), "invalid measurements")
    h, w, _ = observed.shape
    require(info["rounds"] == rounds and info["cells"] == cells, "wrong growth schedule")
    require(info["grid_before"] == [h, w] and info["grid_after"] == [h, w+cells*rounds],
            f"unexpected grid size {info}")
    require(info["walk_mode"] == "projection" and info["normal_step"] == 0, "walk options")
    require(info["added"] == h*cells*rounds and len(info["steps"]) == rounds,
            f"incomplete growth {info}")
    require(info["rejected_vertices"] == 0, "rejected vertices")
    for step in info["steps"]:
        require(step["side"] == "right" and step["lines"] == h and step["added"] == h*cells,
                "incomplete step")
        require(not step.get("skipped") and step["rejected_vertices"] == 0, "step skipped")
        require(step["steps_without_normal"] == 0, "missing normal")
    channels = [tifffile.imread(out / (u + ".tif")) for u in "xyz"]
    require(all(c.dtype == np.dtype("<f4") and list(c.shape) == info["grid_after"]
                for c in channels), "expected native float32 planes")
    saved = np.stack(channels, axis=-1)
    require(np.isfinite(saved).all() and (saved >= 0.).all(), "invalid saved positions")
    require(saved[:, :w].tobytes() == observed.tobytes(), "changed known vertices")
    return saved, dict(timing=timing, report=info, xyz=digest(saved.tobytes()),
                       growth=digest(saved[:, w:].tobytes()))


def pair(exes, root, order, observed, rounds, gate=lambda: None):
    before = {name: manifest(root / name) for name in ("input.tifxyz", "volume.zarr")}
    points, reports = {}, {}
    require(rounds in (1, 2), "unknown schedule")
    for tag in order:
        gate()
        points[tag], reports[tag] = run(exes[tag], root, tag, observed, rounds, 20 // rounds)
        for name, hashes in before.items():
            require(hashes == manifest(root / name), "changed input")
    a, b = order
    require(points[a].tobytes() == points[b].tobytes(), "changed output positions")
    require(reports[a]["report"] == reports[b]["report"], "changed deterministic report")
    return points[a], dict(order=list(order), results=reports)


def compare(exes, scratch, gate=lambda: None):
    hashes = {k: filehash(f) for k, f in exes.items()}
    items = {}
    fixtures = [
        ("level", (64, 64, 64)),
        ("bend", (64, 64, 64)),
        ("level", (109, 109, 109)),
        ("bend", (117, 32, 192)),
        ("level", (192, 192, 192)),
        ("bend", (192, 192, 192)),
    ]
    for j, (shape, chunks) in enumerate(fixtures):
        for i, rounds in enumerate((1, 2)):
            gate()
            order = tuple(exes)[::(-1 if (i+j) % 2 else 1)]
            with tempfile.TemporaryDirectory(dir=scratch, prefix="growth.") as temp:
                root = Path(temp).resolve()
                observed = generated(root, shape, chunks)
                saved, result = pair(exes, root, order, observed, rounds, gate)
                if shape == "level":
                    # Independent analytic check for this particular grid and sheet.
                    r, c = np.indices((24, 25))
                    wanted = np.stack([44.+4.*c, 50.+4.*r, 91.+0.*r], axis=2)
                    maximum = float(np.max(np.abs(saved-wanted)))
                    require(maximum < .002, f"planar walk drifted by {maximum}")
                    result["max_coordinate_error"] = maximum
                layout = "x".join(map(str, chunks))
                items[f"{shape}-{layout}-{rounds}"] = result
    require(hashes == {k: filehash(f) for k, f in exes.items()}, "binary changed during test")
    return dict(binaries=hashes, cases=items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    exes = {k: getattr(args, k).resolve(strict=True) for k in ("upstream", "current")}
    require(not exes["upstream"].samefile(exes["current"]), "provide distinct binaries")
    result = compare(exes, args.scratch.resolve(strict=True))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
