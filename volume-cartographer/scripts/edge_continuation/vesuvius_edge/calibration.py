"""Opt-in calibration for a *successful* 20-column review proposal.

Fit from independent, already traced charts. No weights, new data or automatic
mesh edits are supplied. A refused preview never enters the calibration pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import motion, preview
from .preview import PreviewRefused, digest, require

FORMAT = "vesuvius-edge-motion-v1"
FEATURES = 100
BATCH = 8192
HEIGHTS = (24, 64)


def _number(x):
    return type(x) in (float, int) and abs(x) <= 1e100 and math.isfinite(x)


def _pitch(x):
    require(_number(x) and x > 0, "positive finite voxel pitch in micrometers required")
    return float(x)


def _field(field):
    require(
        isinstance(field, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", field),
        "expected a short prediction model and version identifier",
    )


def _encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate model field")
    return result


@dataclass(frozen=True)
class Model:
    """Plain data, with a record of the allowed signal family and sampling pitches."""

    field_id: str
    pitches_um: tuple[float, ...]
    weights: tuple[float, ...]
    specimens: int
    cases: int
    observations: int
    training_sha256: str

    def __post_init__(self):
        _field(self.field_id)
        require(
            type(self.pitches_um) is tuple and 0 < len(self.pitches_um) <= 256, "invalid pitches"
        )
        pitches = tuple(_pitch(t) for t in self.pitches_um)
        require(pitches == tuple(sorted(set(pitches))), "expected distinct ordered pitches")
        require(
            type(self.weights) is tuple
            and len(self.weights) == FEATURES
            and all(_number(t) and abs(t) < 1.0e8 for t in self.weights),
            "invalid coefficients",
        )
        require(
            all(type(t) is int for t in (self.specimens, self.cases, self.observations))
            and len(pitches) <= self.specimens <= self.cases
            and 480 * self.cases <= self.observations <= 1280 * self.cases
            and (self.observations - 480 * self.cases) % 800 == 0,
            "invalid training counts",
        )
        require(
            isinstance(self.training_sha256, str)
            and re.fullmatch("[0-9a-f]{64}", self.training_sha256),
            "invalid training digest",
        )

    def check(self, field_id, pitch_um):
        _field(field_id)
        require(self.field_id == field_id, "different prediction model")
        require(_pitch(pitch_um) in self.pitches_um, "voxel pitch absent from local training set")

    def fingerprint(self):
        return hashlib.sha256(_encode({"format": FORMAT, **asdict(self)})).hexdigest()

    def save(self, path):
        """Write a new private JSON file exclusively. No executable serialization."""
        obj = {"format": FORMAT, **asdict(self), "sha256": self.fingerprint()}
        body = _encode(obj) + b"\n"
        dest = Path(path)
        # Keep even an interrupted write invisible to readers of the final name.
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".local-fit-") as tmp:
            stage = Path(tmp) / "candidate"
            fd = os.open(stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as stream:
                if stream.write(body) != len(body):
                    raise OSError("incomplete model write")
            if self.load(stage) != self:
                raise OSError("model round trip failed")
            os.link(stage, dest)

    @classmethod
    def load(cls, path):
        file = Path(path)
        require(
            file.is_file() and not file.is_symlink() and file.stat().st_size <= 32768,
            "expected a small regular calibration file",
        )
        obj = json.loads(file.read_bytes(), object_pairs_hook=_unique)
        require(
            isinstance(obj, dict) and obj.pop("format", None) == FORMAT, "wrong calibration format"
        )
        h = obj.pop("sha256", None)
        require(set(obj) == set(cls.__dataclass_fields__), "unexpected calibration fields")
        for key in ("pitches_um", "weights"):
            require(type(obj[key]) is list, "invalid model vector")
            obj[key] = tuple(obj[key])
        model = cls(**obj)
        require(h == model.fingerprint(), "calibration digest mismatch")
        return model


def _features(edge, q, sampler):
    """Derive normals and spatial modes globally, batching only the I/O."""
    x, n = preview._frame(edge, q)
    z = np.arange(-56, 57)[:, None]
    signal = np.empty((len(x), 25, 113), dtype="<f2")
    for start in range(0, len(x), 24):
        rows = slice(start, start + 24)
        points = x[rows, :, None, :] + n[rows, :, None, :] * z
        u = sampler(points)
        require(
            isinstance(u, np.ndarray)
            and not np.ma.isMaskedArray(u)
            and u.dtype == np.dtype("<f4")
            and u.shape == points.shape[:-1]
            and np.isfinite(u).all()
            and u.min() >= 0
            and u.max() <= 1,
            "incomplete or invalid M7 profiles",
        )
        signal[rows] = u
    features = motion.fields(x, n, signal)
    require(
        features.shape == (*q.shape[:2], FEATURES) and np.isfinite(features).all(),
        "invalid motion features",
    )
    return n[:, 5:], features, signal


@dataclass(frozen=True)
class _Case:
    group: str
    pitch: float
    seed: str
    x: np.ndarray
    y: np.ndarray


def training_case(specimen, pitch_um, chart, preview, sampler):
    """Make one training record. Use only a successfully returned uncalibrated preview.

    In growth order the reference has H+2 rows and 26 columns. The outer
    rows and last column are used for centered differences. The observed
    input is chart[1:-1,:5]. Its continuation must be generated independently
    of the held-back chart[1:-1,5:25].
    """
    require(
        isinstance(specimen, str) and 1 <= len(specimen) <= 256 and specimen.strip() == specimen,
        "expected a specimen name",
    )
    pitch = _pitch(pitch_um)
    for arr in (chart, preview):
        require(
            isinstance(arr, np.ndarray)
            and not np.ma.isMaskedArray(arr)
            and arr.dtype == np.dtype("<f4")
            and arr.ndim == 3
            and arr.size
            and np.isfinite(arr).all()
            and arr.min() >= 0,
            "invalid float32 training coordinates",
        )
    h = len(preview)
    require(
        h in HEIGHTS and preview.shape == (h, 20, 3) and chart.shape == (h + 2, 26, 3),
        "wrong chart or preview dimensions",
    )
    edge = chart[1:-1, :5]
    rays, f, _ = _features(edge, preview, sampler)
    ref = chart.astype(float)
    dy = 0.5 * (ref[2:, 5:25] - ref[:-2, 5:25])
    dx = 0.5 * (ref[1:-1, 6:26] - ref[1:-1, 4:24])
    normals = np.cross(dy, dx)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    require(np.isfinite(lengths).all() and lengths.min() > 1e-6, "unusable reference normal")
    normals /= lengths
    # Positive labels ask for the adjustment towards the traced surface.
    # Project both sides through the same normal, so its sign is immaterial.
    y = np.sum((ref[1:-1, 5:25] - preview) * normals, axis=-1)
    cos = np.sum(rays * normals, axis=-1)
    x = f.astype(float) * cos[..., None]
    return _Case(specimen, pitch, digest(edge), x.reshape(-1, FEATURES), y.ravel())


def fit(cases, *, field_id):
    """Stream ordered specimens into a robust ridge fit. Each case is used once."""
    _field(field_id)
    gram = np.zeros((FEATURES + 1, FEATURES + 1))
    penalty = np.zeros(FEATURES)
    current = np.zeros(FEATURES)
    block = np.empty((BATCH, FEATURES + 1))
    pitches = {}
    seeds = set()
    prev = None
    seen = total = filled = 0
    history = hashlib.sha256()

    def consume(k):
        a = block[:k]
        current[:] += np.einsum("ij,ij->j", a[:, :-1], a[:, :-1])
        a *= (1 + (a[:, -1:] / 3.5) ** 2) ** (-0.25)
        gram[:] += a.T @ a

    def finish():
        if filled:
            consume(filled)
        penalty[:] += np.maximum(current, 1e-6 * seen)
        current.fill(0.0)

    for case in cases:
        require(
            isinstance(case, _Case) and case.seed not in seeds, "invalid or duplicate training case"
        )
        seeds.add(case.seed)
        if case.group != prev:
            require(case.group not in pitches, "group records by physical specimen")
            if prev is not None:
                finish()
            prev = case.group
            pitches[prev] = case.pitch
            filled = seen = 0
        require(pitches[prev] == case.pitch, "pitch changed within one specimen")
        n = len(case.y)
        require(
            n in (480, 1280)
            and case.x.shape == (n, FEATURES)
            and np.isfinite(case.x).all()
            and np.isfinite(case.y).all(),
            "invalid training values",
        )
        history.update(_encode([case.group, case.pitch, case.seed, n]))
        history.update(case.x.astype("<f8", copy=False).tobytes())
        history.update(case.y.astype("<f8", copy=False).tobytes())
        seen += n
        total += n
        i = 0
        while i < n:
            m = min(n - i, BATCH - filled)
            block[filled : filled + m, :-1] = case.x[i : i + m]
            block[filled : filled + m, -1] = case.y[i : i + m]
            i += m
            filled += m
            if filled == BATCH:
                consume(filled)
                filled = 0
    require(total > 0, "empty training set")
    finish()
    coef = np.linalg.solve(gram[:-1, :-1] + 0.05 * np.diag(penalty), gram[:-1, -1])
    return Model(
        field_id,
        tuple(sorted(set(pitches.values()))),
        tuple(map(float, coef)),
        len(pitches),
        len(seeds),
        total,
        history.hexdigest(),
    )


def _evidence(signal):
    v = signal[:, :5].astype(float)
    contrast = v[:, :, 55:58].mean() - 0.5 * (v[:, :, 48:53].mean() + v[:, :, 60:65].mean())
    active = (np.ptp(v[:, :, 36:77], axis=2) > 0.15).mean()
    return dict(
        peak=float(contrast),
        active=float(active),
        factor=0.0 if active < 0.1 else float(np.clip((0.50 - contrast) / 0.28, 0.0, 1.0)),
    )


def _adjust(edge, p, shape, sampler, q, info, model, *, field_id, pitch_um):
    """Optional second pass. 'q' and 'info' come directly from preview.refine."""
    model.check(field_id, pitch_um)
    require(len(edge) in HEIGHTS, "calibration requires 24 or 64 rows")
    require(
        info["result_sha256"] == digest(q)
        and info["projection_sha256"] == digest(p)
        and info["edge_sha256"] == digest(edge),
        "preview input mismatch",
    )
    record = dict(
        model_sha256=model.fingerprint(),
        preview_sha256=digest(q),
        pitch_um=float(pitch_um),
        step=0.0,
    )

    def skip(reason):
        return q, dict(info, calibration={**record, "reason": reason})

    try:
        ray, features, signal = _features(edge, q, sampler)
    except preview.MissingSupport as err:
        return skip(str(err))
    record.update(_evidence(signal))
    if record["factor"] == 0:
        return skip("strong central response or inactive input")
    shift = features.astype(float) @ np.asarray(model.weights, dtype=float)
    request = (np.clip(shift, -12.0, 12.0) * record["factor"])[..., None] * ray
    shape = np.asarray(shape)
    folded = not preview.guard.valid(preview.guard.features(edge, p))
    for step in (1.0, 0.5, 0.25, 0.125):
        cand = (q.astype(float) + step * request).astype("<f4")
        motion_from_start = np.linalg.norm(cand.astype(float) - p, axis=-1)
        if not folded and motion_from_start.max() > 24.0:
            continue
        try:
            proof = preview._combined_safety(edge, p, cand, shape, folded)
        except PreviewRefused:
            continue
        if np.array_equal(cand, q):
            return skip("no change at stored precision")
        result, details = preview._describe(
            edge, p, cand, info["panels"], info["rescue"], proof, motion_from_start
        )
        details["calibration"] = {**record, "step": step}
        return result, details
    return skip("could not certify proposed displacement")


def refine(edge, projected, shape_xyz, sampler, model, *, field_id, pitch_um, rescue=False):
    """Try local calibration. A missing optional profile preserves the public preview."""
    model.check(field_id, pitch_um)
    q, info = preview.refine(edge, projected, shape_xyz, sampler, rescue=rescue)
    return _adjust(
        edge, projected, shape_xyz, sampler, q, info, model, field_id=field_id, pitch_um=pitch_um
    )
