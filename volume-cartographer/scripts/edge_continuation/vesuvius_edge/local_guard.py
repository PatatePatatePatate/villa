"""Local contract on all triangles incident to a newly grown strip. No editing."""

import numpy as np


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def features(edge, new):
    a = np.concatenate((edge[:, -1:], new), axis=1).astype(float)
    vv = [a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]]
    triangles = np.stack(
        [np.cross(vv[(i + 1) % 4] - v, vv[i - 1] - v) for i, v in enumerate(vv)], axis=0
    )
    lengths = np.stack(
        [np.linalg.norm(vv[(i + 1) % 4] - v, axis=-1) for i, v in enumerate(vv)], axis=0
    )
    mags = np.linalg.norm(triangles, axis=-1)
    units = triangles / np.maximum(mags[..., None], 1.0e-14)
    coherence = np.minimum(dot(units[0], units[2]), dot(units[1], units[3]))
    return units, mags, lengths, coherence


def status(f):
    _, mags, lengths, coherence = f
    return {
        "degenerate": int((mags < 1.0e-8).sum()),
        "opposing": int((coherence <= 0).sum()),
        "short": float(lengths.min()),
        "long": float(lengths.max()),
        "cosine": float(coherence.min()),
    }


def valid(f):
    _, mags, lengths, coherence = f
    return mags.min() >= 1.0e-8 and lengths.min() > 1.0e-6 and coherence.min() > 0


def geometry(edge, origin, candidate, shape, max_move=16.0):
    if (
        origin.dtype != np.dtype("<f4")
        or candidate.shape != origin.shape
        or origin.shape != (24, 20, 3)
    ):
        raise ValueError("expected proposed strip in native float32 XYZ")
    if edge.shape != (24, 5, 3) or not np.isfinite(origin).all() or not np.isfinite(edge).all():
        raise ValueError("invalid input coordinates")
    if len(shape) != 3 or min(shape) < 2 or not (origin >= 0.0).all() or not (origin < shape).all():
        raise ValueError("volume")
    if not np.isfinite(candidate).all() or not 0.0 < max_move <= 25.0:
        raise ValueError("invalid proposed coordinates or cap")
    ref = features(edge, origin)
    if not valid(ref):
        return origin.copy(), {"step": 0.0, "reason": "invalid original", "max": 0.0, "capped": 0}
    move = candidate.astype(float) - origin
    length = np.linalg.norm(move, axis=-1)
    cap = max_move - 0.005
    move *= np.minimum(1.0, cap / np.maximum(length, 1.0e-12))[..., None]
    reason = None
    for step in (1.0, 0.5, 0.25, 0.125):
        xyz = (origin + step * move).astype("<f4")
        now = features(edge, xyz)
        d = float(np.max(np.linalg.norm(xyz.astype(float) - origin, axis=-1)))
        if np.any(xyz < 0.0) or np.any(xyz >= shape) or d > max_move:
            reason = "bounds"
        elif not valid(now):
            reason = "fold"
        elif np.min(dot(ref[0], now[0])) <= 0.15:
            reason = "orientation"
        elif np.any(now[1] < 0.3 * ref[1]) or np.any(now[1] > 2.5 * ref[1]):
            reason = "area"
        elif np.any(now[2] < 0.55 * ref[2]) or np.any(now[2] > 1.70 * ref[2]):
            reason = "length"
        else:
            return xyz, {
                "step": step,
                "reason": reason,
                "max": d,
                "capped": int((length > cap).sum()),
            }
    return origin.copy(), {
        "step": 0.0,
        "reason": reason,
        "max": 0.0,
        "capped": int((length > cap).sum()),
    }
