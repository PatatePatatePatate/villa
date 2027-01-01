"""Use the normals of an existing projection as the sampling frame. No UI or network."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from . import carry, certificate, flow, repair
from . import local_guard as guard


class PreviewRefused(ValueError):
    """The input, context or final proposal did not pass the preview guards."""


class MissingSupport(PreviewRefused):
    """A sample needs unavailable coverage. Data integrity failures are separate."""


def require(ok, message):
    if not ok:
        raise PreviewRefused(message)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def _frame(edge, projected):
    chart = np.concatenate((edge, projected), axis=1).astype(float)
    smooth = gaussian_filter(chart, (1.0, 1.0, 0.0), mode="nearest")
    rows, cols = np.gradient(smooth, axis=(0, 1))
    v = np.cross(cols, rows)
    d = np.linalg.norm(v, axis=-1)
    require(np.isfinite(d).all() and d.min() >= 1.0e-6, "singular profile frame")
    return chart, v / d[..., None]


def _contour(edge, projected, shape, sample):
    xyz, n = _frame(edge, projected)
    p = xyz[..., None, :] + np.arange(-56, 57, dtype=float)[:, None] * n[..., None, :]
    values = sample(p)
    require(
        values.shape == (24, 25, 113) and values.dtype == np.dtype("<f4"),
        "expected one float32 value per sample",
    )
    require(
        np.isfinite(values).all() and values.min() >= 0.0 and values.max() <= 1.0,
        "invalid probabilities",
    )
    data = {"x": xyz, "n": n, "profile": values}
    contours = {}
    shifts = flow.estimate(data, None, support=contours)
    adjusted, check = guard.geometry(
        edge, projected, projected.astype(float) + n[:, 5:] * shifts[..., None], shape
    )
    return adjusted, {"samples": digest(values), "step": check, "contours": contours}


def _panel(edge, projected, shape, sample, rescue):
    if not guard.valid(guard.features(edge, projected)):
        require(rescue, "baseline contains a folded or degenerate cell, review required")

        def contour(q):
            return _contour(edge, q, shape, sample)

        _, result, info = repair.rebuild(edge, projected, shape, contour, carry.estimate)
        require(info["accepted"], "unresolved invalid baseline, review required")
        return result, {
            "mode": "rescue",
            "contours": info["profile"].pop("contours"),
            "witness": info,
        }
    normal, record = _contour(edge, projected, shape, sample)
    moved = carry.estimate({"edge": edge}, normal)
    q, status = guard.geometry(edge, projected, moved, shape, max_move=24.0)
    return q, {
        "mode": "contour",
        "contours": record.pop("contours"),
        "normal": record,
        "carry": status,
    }


def _blend_starts(height):
    # Include the last row, all panels full size, at most twelve rows between starts.
    count = (height - 24 + 11) // 12 + 1
    return np.rint(np.linspace(0, height - 24, count)).astype(int).tolist()


def _combined_safety(edge, original, proposed, shape, rescued):
    # The independent projection proof includes all five observed columns.
    require((proposed >= 0.0).all() and (proposed < shape).all(), "outside volume")
    if rescued:
        ok, proof = repair.qualify(edge, proposed, shape)
        require(ok, "rebuilt strip failed the final shape or overlap check")
    else:
        f = guard.features(edge, original)
        g = guard.features(edge, proposed)
        require(guard.valid(f) and guard.valid(g), "invalid seam or new cell")
        require(
            np.min(guard.dot(f[0], g[0])) > 0.15
            and np.all((g[1] >= 0.3 * f[1]) & (g[1] <= 2.5 * f[1]))
            and np.all((g[2] >= 0.55 * f[2]) & (g[2] <= 1.7 * f[2])),
            "unexpected distortion across a panel boundary",
        )
        ok, proof = certificate.certify(edge, proposed)
        require(ok, "no global chart certificate, review required")
    require(certificate.verify(edge, proposed, proof["axis"])[0], "invalid witness")
    return proof


def refine(edge, projected, shape_xyz, sampler: Callable, *, rescue=False):
    """Return a separate float32 strip and a JSON-compatible diagnostic report.

    Supply aligned XYZ in original level-zero voxels, in order toward growth.
    The input has 24 to 512 rows, with 5 known columns and 20 proposed columns.
    The sampler must cover every requested point. Missing data must raise.
    The caller must keep both source surfaces unchanged and review the result.
    A signal-free panel can still move under the geometric prior. Check
    unsupported_panel_rows before using the proposal for visual review.
    """
    for x, width in ((edge, 5), (projected, 20)):
        require(
            isinstance(x, np.ndarray)
            and not np.ma.isMaskedArray(x)
            and x.dtype == np.dtype("<f4")
            and x.ndim == 3
            and x.shape[1:] == (width, 3),
            "expected native float32 XYZ panels",
        )
    h = len(edge)
    require(24 <= h <= 512 and len(projected) == h, "expected 24 to 512 matching rows")
    shape = np.asarray(shape_xyz)
    require(
        shape.shape == (3,)
        and shape.dtype.kind in "iu"
        and shape.min() >= 2
        and shape.max() <= 2**31,
        "invalid volume shape",
    )
    for x in (edge, projected):
        require(
            np.isfinite(x).all() and x.min() >= 0 and (x < shape).all(),
            "invalid or unavailable positions",
        )
    require(guard.valid(guard.features(edge[:, :1], edge[:, 1:])), "invalid known edge")
    # Defensive copies keep the CLI and external callers isolated from solver work.
    edge = edge.copy()
    projected = projected.copy()
    total = np.zeros(projected.shape, dtype=float)
    mass = np.zeros((h, 1, 1))
    weights = (np.sin(np.pi * (np.arange(24) + 0.5) / 24.0) ** 2)[:, None, None]
    records = []
    for start in _blend_starts(h):
        rows = slice(start, start + 24)
        q, info = _panel(edge[rows], projected[rows], shape, sampler, rescue)
        records.append(dict(row=start, **info))
        total[rows] += weights * q.astype(float)
        mass[rows] += weights
    require(mass.min() > 0.0, "missing blend weights")
    candidate = (total / mass).astype("<f4")
    rescued = any(info["mode"] == "rescue" for info in records)
    displacement = np.linalg.norm(candidate.astype(float) - projected, axis=-1)
    if not rescued:
        require(displacement.max() <= 24.0, "unexpected displacement")
    proof = _combined_safety(edge, projected, candidate, shape, rescued)
    return _describe(edge, projected, candidate, records, rescued, proof, displacement)


def _describe(edge, projected, candidate, records, rescued, proof, displacement):
    """Measure the final saved positions, including any optional second pass."""
    pitch = float(np.median(np.linalg.norm(np.diff(edge.astype(float), axis=1), axis=2)))
    span = 20.0 * pitch
    worst = np.unravel_index(displacement.argmax(), displacement.shape)
    unsupported = [r["row"] for r in records if r["contours"]["no_contour_support"]]
    # List warnings by outward step, then by row along the seam. The file
    # adapter adds a second index in the saved TIFF's original orientation.
    flagged = [
        {"growth_index": [int(i), int(j)], "distance": float(displacement[i, j])}
        for j, i in np.argwhere(displacement.T > span)
    ]
    report = {
        "review_required": True,
        "unsupported_panel_rows": unsupported,
        "unsupported_seam_rows": [
            r["row"] for r in records if not r["contours"]["usable_seam_links"]
        ],
        "contour_scope": (
            "Counts precede robust weighting. Usable links have a reciprocal match and "
            "positive geometric trust. A panel without them can still move through geometry. "
            "Matches may belong to other layers."
        ),
        # A screen for human review, never a proof of sheet identity.
        "large_motion": bool(displacement.max() > span),
        "extension_span": float(span),
        "largest_move_index": [int(i) for i in worst],
        "moves_over_span": len(flagged),
        "moves_over_span_details": flagged,
        "review_priority": "inspect panels without contour support"
        if unsupported
        else "inspect large displacement"
        if displacement.max() > span
        else "inspect rebuilt strip"
        if rescued
        else "inspect continuation",
        "review_units": "level-zero voxels, zero-based indices in growth order",
        "max_move_by_step": [float(v) for v in displacement.max(axis=0)],
        "rescue": rescued,
        "panels": records,
        "max_move": float(displacement.max()),
        "mean_move": float(displacement.mean()),
        "changed": int(np.any(projected != candidate, axis=-1).sum()),
        "edge_sha256": digest(edge),
        "projection_sha256": digest(projected),
        "result_sha256": digest(candidate),
        "certificate": proof,
        "scope": "last 5 observed columns plus 20 new columns, in growth order",
        "certificate_limits": (
            "Local geometry only. Sheet identity and intersections with the rest of the "
            "surface are unchecked."
        ),
    }
    return candidate, report


def sample_brick(positions, lo, cube, mask=None):
    """Strict trilinear samples from a ZYX uint8 block with an optional coverage mask."""
    lo = np.asarray(lo)
    require(cube.ndim == 3 and cube.dtype == np.uint8 and lo.shape == (3,), "invalid brick")
    local = positions - lo
    require(np.isfinite(local).all(), "non-finite sample position")
    if not ((local >= 0).all() and (local < np.array(cube.shape[::-1]) - 1).all()):
        raise MissingSupport("incomplete sampling region")
    indices = np.moveaxis(local[..., ::-1], -1, 0)
    if mask is not None:
        require(mask.shape == cube.shape, "mask shape mismatch")
        if not mask.all():
            i, j, k = np.floor(indices).astype(np.int64)
            for a, b, c in np.ndindex(2, 2, 2):
                if not mask[i + a, j + b, k + c].all():
                    raise MissingSupport("incomplete sampling support")
    values = map_coordinates(cube, indices, order=1, mode="constant", cval=np.nan, output="d")
    return np.asarray(values / 255.0, dtype="<f4")
