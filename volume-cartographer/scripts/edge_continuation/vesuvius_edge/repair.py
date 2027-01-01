"""Rebuild only a collapsed new strip. The incoming five columns are fixed."""

import numpy as np

from . import certificate, light, sweep
from . import local_guard as lg


def qualify(edge, candidate, shape):
    """Fixed shape controls and a single injective projection of all saved triangles."""
    if not np.isfinite(candidate).all() or (candidate < 0.0).any() or (candidate >= shape).any():
        return False, {"reason": "volume bounds"}
    f = lg.features(edge, candidate)
    if not lg.valid(f):
        return False, {"reason": "local fold"}
    base = lg.features(edge[:, :1], edge[:, 1:])
    if not lg.valid(base):
        return False, {"reason": "input fold"}
    n, area, lengths, _ = f
    surface = sweep.unit(n.sum(0))
    agreement = min(
        lg.dot(surface[1:], surface[:-1]).min(), lg.dot(surface[:, 1:], surface[:, :-1]).min()
    )
    a = area / np.median(base[1])
    v = np.diff(candidate.astype(float), axis=0)
    h = np.diff(np.concatenate((edge[:, -2:], candidate), axis=1).astype(float), axis=1)
    h0 = np.median(sweep.norm(np.diff(edge.astype(float), axis=1)))
    v0 = np.median(sweep.norm(np.diff(edge.astype(float), axis=0)))
    pitch = np.concatenate(((sweep.norm(h[:, 1:]) / h0).ravel(), (sweep.norm(v) / v0).ravel()))
    bend = max(sweep.norm(np.diff(h, axis=1)).max() / h0, sweep.norm(np.diff(v, axis=0)).max() / v0)
    stats = {
        "area": [float(a.min()), float(a.max())],
        "pitch": [float(pitch.min()), float(pitch.max())],
        "bend": float(bend),
        "agreement": float(agreement),
        "longest": float(lengths.max()),
    }
    if (
        a.min() <= 0.30
        or a.max() >= 2.3
        or pitch.min() <= 0.45
        or pitch.max() >= 1.95
        or agreement <= 0.10
        or bend >= 1.25
    ):
        return False, dict(reason="distortion", **stats)
    ok, audit = certificate.certify(edge, candidate)
    return ok, dict(**audit, **stats)


def rebuild(edge, projection, shape, contour, carry):
    """Return original on refusal. Only candidates marked accepted have a witness."""
    if edge.dtype != np.dtype("<f4") or projection.dtype != np.dtype("<f4"):
        raise ValueError("use saved float32 XYZ values")
    if lg.valid(lg.features(edge, projection)):
        raise ValueError("this method applies only to invalid extensions")
    carrier = sweep.estimate(edge, projection).astype("<f4")
    ok, record = qualify(edge, carrier, shape)
    info = {"carrier": record, "accepted": False, "mode": "unchanged", "review": True}
    if not ok:
        return projection.copy(), projection.copy(), info
    info.update(mode="geometry", accepted=True)
    normal, evidence = contour(carrier)
    info["profile"] = evidence
    if normal is not None:
        proposed, safety = light.modest(edge, carrier, normal, 0.25, carry, lg.geometry, shape)
        valid, check = qualify(edge, proposed, shape)
        info.update(proposed=check, guard=safety)
        if valid and not np.array_equal(proposed, carrier):
            info["mode"] = "damped"
            return carrier, proposed, info
    return carrier, carrier.copy(), info
