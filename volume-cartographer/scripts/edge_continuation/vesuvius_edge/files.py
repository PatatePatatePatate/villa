"""Strict local readers for dense, coordinate-only tifxyz and aligned uint8 M7."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from .preview import MissingSupport, PreviewRefused, digest, refine, require, sample_brick


def _bytes(path, limit):
    require(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        f"missing or unsupported file {path.name}",
    )
    return path.read_bytes()


def _json(path):
    value = json.loads(_bytes(path, 2**20))
    require(isinstance(value, dict), f"expected a JSON object in {path.name}")
    return value


def _sizes(value):
    require(
        isinstance(value, list)
        and len(value) == 3
        and all(type(n) is int and 1 <= n <= 2**31 for n in value),
        "invalid 3D dimensions",
    )
    return tuple(value)


class LocalM7:
    """Read only complete local chunks. Never fill a missing chunk with zeros."""

    def __init__(self, path):
        self.root = Path(path).resolve(strict=True)
        require(_json(self.root / ".zgroup").get("zarr_format") == 2, "expected Zarr v2 group")
        self.base = self.root / "0"
        require(self.base.is_dir() and not self.base.is_symlink(), "expected level zero")
        spec = _json(self.base / ".zarray")
        for field, want in {
            "zarr_format": 2,
            "order": "C",
            "dtype": "|u1",
            "filters": None,
        }.items():
            require(spec.get(field) == want, f"unsupported {field}")
        self.shape = _sizes(spec.get("shape"))[::-1]
        self.chunks = _sizes(spec.get("chunks"))
        self.size = math.prod(self.chunks)
        require(2 <= min(self.chunks) and self.size <= 32 * 2**20, "unsupported block dimensions")
        self.sep = spec.get("dimension_separator", ".")
        require(self.sep in (".", "/"), "unknown chunk layout")
        codec = spec.get("compressor")
        self.decoder = None
        if codec is not None:
            require(
                isinstance(codec, dict)
                and codec.get("id") == "blosc"
                and codec.get("cname") in ("zstd", "lz4", "blosclz"),
                "unsupported compression",
            )
            from numcodecs import Blosc

            self.decoder = Blosc()
        self.seen = {}
        self.spec_digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()

    def read(self, index):
        name = self.sep.join(map(str, index))
        path = self.base / name
        require(path.resolve().is_relative_to(self.base), "block outside the volume")
        if not os.path.lexists(path):
            require(name not in self.seen, "source block disappeared during read")
            raise MissingSupport(f"missing or unsupported file {path.name}")
        raw = _bytes(path, self.size + 65536)
        h = hashlib.sha256(raw).hexdigest()
        require(self.seen.setdefault(name, h) == h, "source block changed during read")
        if self.decoder is None:
            require(len(raw) == self.size, "incorrect uncompressed block size")
            return np.frombuffer(raw, "u1").reshape(self.chunks)
        require(
            len(raw) >= 16
            and int.from_bytes(raw[4:8], "little") == self.size
            and int.from_bytes(raw[12:16], "little") == len(raw),
            "incomplete Blosc block",
        )
        block = np.empty(self.chunks, dtype=np.uint8)
        self.decoder.decode(raw, out=block)
        return block

    def brick(self, low, high):
        require((high > low).all(), "invalid sampling box")
        if not ((low >= 0).all() and (high <= self.shape).all()):
            raise MissingSupport("requested region touches the outside of the volume")
        low = low[::-1]
        high = high[::-1]
        require(math.prod(map(int, high - low)) <= 100_000_000, "oversized sampling box")
        spans = [range(int(i) // c, int(j - 1) // c + 1) for i, j, c in zip(low, high, self.chunks)]
        require(math.prod(map(len, spans)) <= 4096, "too many blocks in sampling box")
        cube = np.empty(tuple(high - low), dtype=np.uint8)
        for index in itertools.product(*spans):
            a = np.array(index) * self.chunks
            u, v = np.maximum(a, low), np.minimum(a + self.chunks, high)
            dst = tuple(slice(i, j) for i, j in zip(u - low, v - low))
            src = tuple(slice(i, j) for i, j in zip(u - a, v - a))
            cube[dst] = self.read(index)[src]
        return cube

    def __call__(self, points):
        # Include the 109-voxel patch at every sampled knot and all interpolation
        # stencils along the new rays. No claim is made about earlier native reads.
        centers = points[..., 56, :].reshape(-1, 3)
        low = np.floor(centers.min(0)).astype(np.int64) - 57
        high = np.ceil(centers.max(0)).astype(np.int64) + 58
        return sample_brick(points, low, self.brick(low, high))


def _read_grid(path, *, inherited=None, staged=False):
    entries = {p.name for p in path.iterdir()}
    allowed = {"x.tif", "y.tif", "z.tif", "meta.json"}
    if staged:
        allowed.add("review.json")
    else:
        require("review.json" not in entries, "review-only previews cannot seed growth")
    require(entries <= allowed and "meta.json" in entries, "expected an XYZ-only tifxyz directory")
    meta = _json(path / "meta.json")
    require(meta.get("format", "tifxyz") == "tifxyz", "incorrect surface format")
    scale = meta.get("scale")
    require(
        isinstance(scale, list)
        and len(scale) == 2
        and all(type(v) in (float, int) and 0 < v <= float(np.finfo("f4").max) for v in scale)
        and np.all(np.asarray(scale, dtype="<f4") > 0),
        "expected two positive scale factors",
    )
    planes = []
    for channel in "xyz":
        f = path / (channel + ".tif")
        require(f.is_file() and not f.is_symlink(), "missing coordinate channel")
        with tifffile.TiffFile(f) as tif:
            require(len(tif.pages) == 1, "one plane per file required")
            page = tif.pages[0]
            require(
                len(page.shape) == 2
                and math.prod(page.shape) <= 4_000_000
                and page.dtype == np.dtype("<f4"),
                "expected a 2D float32 coordinate plane",
            )
            plane = page.asarray(maxworkers=1)
        require(np.isfinite(plane).all() and plane.min() >= 0, "only dense, valid grids supported")
        planes.append(plane)
    xyz = np.stack(planes, axis=-1)
    for field, v in zip(("height", "width"), xyz.shape[:2]):
        # vc_extend_edge can retain the original optional width/height extras.
        # The report and decoded TIFFs must still agree exactly with each other.
        old = None if inherited is None else inherited[0 if field == "height" else 1]
        value = meta.get(field, v)
        require(
            type(value) is int and value in (v, old), "surface metadata disagrees with dimensions"
        )
    return xyz, meta


def orient(x, side):
    if side == "right":
        return x
    if side == "left":
        return x[:, ::-1]
    if side == "down":
        return x.swapaxes(0, 1)
    if side == "up":
        return x.swapaxes(0, 1)[:, ::-1]
    raise PreviewRefused("unknown side")


def _saved_index(index, side, original_shape):
    """Map zero-based [line, outward step] to [row, column] in the saved grid."""
    i, j = index
    h, w = original_shape
    if side == "right":
        return [i, w + j]
    if side == "left":
        return [i, 19 - j]
    if side == "down":
        return [h + j, i]
    if side == "up":
        return [19 - j, i]
    raise PreviewRefused("unknown side")


def _validate_growth(report, inputs):
    for k, path in inputs.items():
        name = report.get(k)
        require(
            isinstance(name, str) and Path(name).resolve(strict=True) == path,
            "run from the same directory as the original command or use absolute paths",
        )
    require(
        report.get("cells") == 20
        and report.get("rounds") == 1
        and report.get("normal_step") == 0
        and report.get("walk_mode") == "projection"
        and report.get("integrator") == "midpoint",
        "expected one 20-cell projection",
    )
    steps = report.get("steps")
    require(
        isinstance(steps, list) and len(steps) == 1 and isinstance(steps[0], dict),
        "expected growth on exactly one side",
    )
    step = steps[0]
    require(
        not step.get("skipped")
        and step.get("steps_without_normal") == 0
        and step.get("rejected_vertices") == report.get("rejected_vertices") == 0,
        "incomplete projection or missing normals",
    )
    return step


def _publish(folder, xyz, scale, report):
    # A new directory is reserved exclusively. Publish meta.json last. No overwrite option.
    require(
        folder.name.endswith(".tifxyz") and folder.name != ".tifxyz", "new .tifxyz folder required"
    )
    require(folder.parent.is_dir(), "create the output parent directory first")
    label = folder.name[:-7]
    flat = xyz.reshape(-1, 3)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": label,
        "name": label,
        "width": xyz.shape[1],
        "height": xyz.shape[0],
        "scale": scale,
        "bbox": [flat.min(0).tolist(), flat.max(0).tolist()],
    }
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".preview-") as tmp:
        stage = Path(tmp)
        for i, name in enumerate("xyz"):
            tifffile.imwrite(
                stage / (name + ".tif"), xyz[..., i], metadata=None, photometric="minisblack"
            )
        for name, value in (("meta.json", meta), ("review.json", report)):
            (stage / name).write_text(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        check, _ = _read_grid(stage, staged=True)
        require(check.tobytes() == xyz.tobytes(), "round trip failed")
        folder.mkdir(mode=0o700, exist_ok=False)
        created = []
        try:
            for name in ("x.tif", "y.tif", "z.tif", "review.json", "meta.json"):
                # Link only staged files on this same filesystem. Never replace a file.
                src = stage / name
                dst = folder / name
                os.link(src, dst)
                created.append((src, dst))
        except BaseException:
            for src, dst in created:
                if dst.is_file() and dst.samefile(src):
                    dst.unlink()
            if not any(folder.iterdir()):
                folder.rmdir()
            raise


def run(
    edge,
    projection,
    volume,
    growth_report,
    output,
    *,
    rescue=False,
    model=None,
    field_id=None,
    pitch_um=None,
):
    """Refine the newly saved strip and write a separate, review-only copy."""
    if model is not None:
        from .calibration import Model

        model = Model.load(Path(model))
        model.check(field_id, pitch_um)
    else:
        require(field_id is None and pitch_um is None, "profile metadata requires --model")
    paths = {
        k: Path(v).resolve(strict=True)
        for k, v in (("input", edge), ("output", projection), ("normals_volume", volume))
    }
    output = Path(output)
    require(not os.path.lexists(output), "destination exists")
    dest = output.resolve()
    require(all(not dest.is_relative_to(x) for x in paths.values()), "keep output outside inputs")
    # Different spellings can refer to the same directory on case-insensitive
    # filesystems. Check identities as well as resolved path components.
    require(dest.parent.is_dir(), "create the output parent directory first")
    require(
        all(not parent.samefile(root) for parent in dest.parents for root in paths.values()),
        "keep output outside inputs",
    )
    report = _json(Path(growth_report))
    step = _validate_growth(report, paths)
    side = step.get("side")
    old, old_meta = _read_grid(paths["input"])
    grown, meta = _read_grid(paths["output"], inherited=old.shape[:2])
    # QuadSurface stores two float32 values, even when the input JSON encodes
    # more precision. Compare exactly at that precision, without a tolerance.
    require(
        np.array_equal(
            np.asarray(old_meta["scale"], dtype="<f4"), np.asarray(meta["scale"], dtype="<f4")
        ),
        "input and output scales differ",
    )
    require(
        report.get("grid_before") == list(old.shape[:2])
        and report.get("grid_after") == list(grown.shape[:2]),
        "report geometry mismatch",
    )
    original = orient(old, side)
    after = orient(grown, side)
    h, w, _ = original.shape
    require(
        w >= 5
        and after.shape == (h, w + 20, 3)
        and step.get("lines") == h
        and report.get("added") == step.get("added") == 20 * h,
        "incorrect growth dimensions",
    )
    require(original.tobytes() == after[:, :w].tobytes(), "changed observed positions")
    m7 = LocalM7(paths["normals_volume"])
    require((grown < m7.shape).all(), "coordinates exceed the volume")
    q, info = refine(original[:, -5:], after[:, w:], m7.shape, m7, rescue=rescue)
    if model is not None:
        from .calibration import _adjust

        q, info = _adjust(
            original[:, -5:],
            after[:, w:],
            m7.shape,
            m7,
            q,
            info,
            model,
            field_id=field_id,
            pitch_um=pitch_um,
        )
    result = grown.copy()
    orient(result, side)[:, w:] = q
    require(orient(result, side)[:, :w].tobytes() == original.tobytes(), "changed known surface")
    for move in info["moves_over_span_details"]:
        move["saved_tiff_index"] = _saved_index(move["growth_index"], side, old.shape[:2])
    # Keep paths and CT values out of the sidecar. Retain a deterministic local audit trail.
    info.update(
        largest_move_saved_tiff_index=_saved_index(info["largest_move_index"], side, old.shape[:2]),
        saved_tiff_units="zero-based [row, column] in each saved XYZ plane",
        scale_rounded=old_meta["scale"] != meta["scale"],
        inherited_grid_fields=[
            field
            for field, value in zip(("height", "width"), grown.shape[:2])
            if meta.get(field, value) != value
        ],
        side=side,
        grid_before=list(old.shape[:2]),
        grid_after=list(result.shape[:2]),
        source_sha256=digest(old),
        native_sha256=digest(grown),
        saved_sha256=digest(result),
        block_count=len(m7.seen),
        spec_sha256=m7.spec_digest,
        block_manifest_sha256=hashlib.sha256(
            json.dumps(m7.seen, sort_keys=True).encode()
        ).hexdigest(),
    )
    _publish(dest, result, meta["scale"], info)
    return info
