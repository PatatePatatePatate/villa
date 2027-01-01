"""One-sided normal displacement from reciprocal topographic contour motion."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import spsolve

_SHAPE = (24, 25)
_KNOWN = 5
_IDX = np.arange(np.prod(_SHAPE)).reshape(_SHAPE)
_FREE = _IDX[:, _KNOWN:].ravel()


def _input(value, shape):
    if np.ma.isMaskedArray(value):
        raise ValueError("unobserved inputs are not supported")
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected a finite array with shape {shape}")
    return a


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _operator(ids, weights):
    rows = np.broadcast_to(np.arange(len(ids))[:, None], ids.shape)
    op = sparse.csr_matrix(
        (weights.ravel(), (rows.ravel(), ids.ravel())), shape=(len(rows), _IDX.size)
    )
    return op[:, _FREE]


def _geometry(x, ray):
    """Fixed-edge derivative, and linearized normal curvature of each stencil."""
    # The single-step slope joining columns 4 and 5 starts on the last fixed knot.
    left, free = _IDX[:, _KNOWN - 1 :], _IDX[:, _KNOWN:]
    u = np.r_[left[:, :-1].ravel(), free[:-1].ravel()]
    v = np.r_[left[:, 1:].ravel(), free[1:].ravel()]
    e = np.stack((u, v), axis=1)
    slope = _operator(e, np.broadcast_to([-1.0, 1.0], e.shape))
    step = np.linalg.norm(x[u] - x[v], axis=1)
    pitch = max(1.0e-6, np.median(step))
    scale = np.clip(step / pitch, 0.55, 1.8)
    reliability = np.clip(_dot(ray[u], ray[v]), 0.0, 1.0) ** 4
    reliability *= np.minimum(1.0, step / (0.45 * pitch))
    # Three-point nonuniform arclength stencils, normal at the middle point.
    pieces, baseline = [], []
    js = _IDX[:, _KNOWN - 2 :]
    for ids in (js, free.T):
        i, j, k = (ids[:, t : t + ids.shape[1] - 2].ravel() for t in range(3))
        first = np.clip(np.linalg.norm(x[j] - x[i], axis=1) / pitch, 0.55, 1.8)
        last = np.clip(np.linalg.norm(x[k] - x[j], axis=1) / pitch, 0.55, 1.8)
        a, b = 2.0 / (first * (first + last)), 2.0 / (last * (first + last))
        ids = np.stack((i, j, k), axis=1)
        w = np.stack((a, -a - b, b), axis=1)
        bend = _dot(ray[j], a[:, None] * (x[i] - x[j]) + b[:, None] * (x[k] - x[j]))
        baseline.append(bend)
        pieces.append(_operator(ids, w * _dot(ray[j, None], ray[ids])))
    # Both mixed derivatives contribute in the Hessian norm.
    i, j, k, l = (a.ravel() for a in (left[:-1, :-1], left[:-1, 1:], left[1:, :-1], left[1:, 1:]))
    ids = np.stack((i, j, k, l), axis=1)
    n = ray[ids].mean(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-6)
    area = np.linalg.norm(np.cross(x[j] - x[i], x[k] - x[i]), axis=1)
    c = np.sqrt(2.0) / np.clip(area / (pitch * pitch), 0.4, 2.5)
    w = np.stack((c, -c, -c, c), axis=1)
    baseline.append(c * _dot(n, (x[i] - x[j]) + (x[l] - x[k])))
    pieces.append(_operator(ids, w * _dot(n[:, None], ray[ids])))
    bend = sparse.vstack(pieces, format="csr")
    return u, v, slope, scale, reliability, bend, np.concatenate(baseline)


def _crossings(p, u, v):
    """Pair only reciprocal, nearest contours having the same polarity."""
    m = gaussian_filter(p, (0.32, 0.32, 0.85), mode="nearest").reshape(_IDX.size, -1)
    high = m >= 0.42
    changed = high[:, 1:] != high[:, :-1]
    vertex, knot = np.nonzero(changed)
    gradient = m[vertex, knot + 1] - m[vertex, knot]
    z = knot - 56 + (0.42 - m[vertex, knot]) / gradient
    strength = np.minimum(1.0, abs(gradient) / 0.25)
    sign = (gradient > 0).astype(int)
    # Large separation between codes prevents rays and polarities from mixing.
    code = 256.0 * (2 * vertex + sign) + z
    order = np.argsort(code)
    sorted_code = code[order]

    def nearest(site, event):
        key = 256.0 * (2 * site + sign[event]) + z[event]
        j = np.searchsorted(sorted_code, key)
        a, b = order[np.maximum(0, j - 1)], order[np.minimum(j, len(order) - 1)]
        return np.where(abs(code[a] - key) < abs(code[b] - key), a, b)

    if not len(vertex):
        empty = np.zeros(0)
        return np.zeros(0, int), empty, empty, empty
    lookup = np.zeros_like(changed, dtype=int)
    lookup[vertex, knot] = np.arange(len(vertex))
    ix, t = np.nonzero(changed[u])
    a = lookup[u[ix], t]
    b = nearest(v[ix], a)
    good = (
        (vertex[b] == v[ix])
        & (sign[a] == sign[b])
        & (nearest(u[ix], b) == a)
        & (abs(z[a] - z[b]) < 4.5)
    )
    a, b = a[good], b[good]
    return (ix[good], 0.5 * (z[a] + z[b]), z[b] - z[a], np.sqrt(strength[a] * strength[b]))


def _velocity(obs, a, b, width):
    """Local robust normal motion and its reliability over each chart edge."""
    i, z, dx, w = obs
    center = 0.5 * (a + b)
    diff = b - a
    kernel = w * np.exp(-0.5 * ((z - center[i]) / width) ** 2)
    raw = kernel / (1.0 + ((dx - diff[i]) / 1.8) ** 2)

    def sum_edges(weights):
        return np.bincount(i, weights, minlength=len(a))

    mass = sum_edges(raw)
    avg = sum_edges(raw * dx) / (mass + 1.0e-10)
    var = sum_edges(raw * (dx - avg[i]) ** 2) / (mass + 1.0e-10)
    weight = mass / (mass + 0.7) / (1.0 + var / 1.5)
    return avg, weight


def _features(d):
    x = _input(d["x"], (*_SHAPE, 3)).reshape(-1, 3)
    ray = _input(d["n"], (*_SHAPE, 3)).reshape(-1, 3)
    if np.max(abs(_dot(ray, ray) - 1.0)) > 1.0e-4:
        raise ValueError("rays must be unit vectors")
    p = _input(d["profile"], (*_SHAPE, 113))
    if p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("invalid M7 values")
    g = _geometry(x, ray)
    return g, _crossings(p, *g[:2])


def _two_scales(obs, a, b, width):
    """Use a second, wider neighborhood to support ambiguous surface gradients."""
    near, nw = _velocity(obs, a, b, width)
    far, fw = _velocity(obs, a, b, 10.0)
    fw *= 0.55 / (1.0 + ((near - far) / 0.9) ** 2)
    return (near * nw + far * fw) / (nw + fw + 1.0e-10), nw + fw


def _solve(
    features,
    absolute=1.0,
    widths=(12.0, 6.0, 4.0, 4.0),
    bending=0.90,
    damping=0.06,
    pin=0.0005,
    dual=False,
):
    (u, v, slope, scale, trust, bend, curv), obs = features
    h = np.zeros(_IDX.size)
    if np.ndim(bending):
        a, b = bending
        stiffness = np.repeat([a, b, np.sqrt(a * b)], [24 * 20, 22 * 20, 23 * 20])
        normal = bend.T @ sparse.diags(stiffness)
    else:
        normal = bending * bend.T
    prior = normal @ bend + pin * sparse.eye(_FREE.size)
    target = -absolute * (normal @ curv)
    response = _two_scales if dual else _velocity
    for width in widths:
        if width:
            velocity, confidence = response(obs, h[u], h[v], width)
            confidence *= trust
        else:
            velocity, confidence = np.zeros(len(u)), np.zeros(len(u))
        # Express slope and neighbor evidence per unit arclength.
        w = (confidence + damping) / (scale * scale)
        matrix = prior + slope.T @ slope.multiply(w[:, None])
        rhs = target + slope.T @ (velocity * confidence / (scale * scale))
        field = spsolve(matrix.tocsc(), rhs, permc_spec="MMD_AT_PLUS_A", use_umfpack=False)
        if not np.isfinite(field).all():
            raise ArithmeticError("nonfinite solution")
        h[_FREE] = np.clip(field, -24.0, 24.0)
    return h[_FREE].reshape(24, 20)


def _support(features):
    """Count reciprocal matches on distinct chart links, before robust weighting.

    Two crossings can simply mark the two sides of one band. Even a match
    with positive geometric trust cannot establish which layer was followed.
    """
    (u, v, _, _, trust, _, _), (links, _, _, _) = features
    counts = np.bincount(links, minlength=len(u))
    usable = (counts > 0) & (trust > 0.0)
    seam = (u % _SHAPE[1] == _KNOWN - 1) & (v == u + 1)
    return {
        "total_links": len(u),
        "reciprocal_pairs": len(links),
        "reciprocal_links": int(np.count_nonzero(counts)),
        "usable_links": int(np.count_nonzero(usable)),
        "seam_total": int(np.count_nonzero(seam)),
        "usable_seam_links": int(np.count_nonzero(usable & seam)),
        "links_over_two_pairs": int(np.count_nonzero(counts > 2)),
        "no_contour_support": not bool(usable.any()),
    }


def estimate(d, b, *, support=None):
    """Signed float64 voxels on d['n'][:,5:], before external geometry checks.

    Uses only x, n and profile from the issued input dictionary. The bundle
    is accepted for API compatibility. It is intentionally not a dependency.
    An explicitly unavailable profile gives a zero correction. When supplied,
    support receives match counts for a sampled panel. These are diagnostics.
    """
    if not d.get("can_profile", True):
        return np.zeros((24, 20), dtype=np.float64)
    features = _features(d)
    if support is not None:
        support.update(_support(features))
    return _solve(
        features, widths=(6.0, 3.0, 2.0, 2.0), bending=(5.0, 1.0), damping=0.10, dual=True
    )
