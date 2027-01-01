"""Reparameterize a 24 x 20 front using only its surface and five visible columns."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = ("estimate",)


def _check(x, columns):
    if np.ma.isMaskedArray(x):
        raise ValueError("the supplied chart must be complete")
    a = np.asarray(x)
    if a.shape != (24, columns, 3) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"expected a finite numeric chart (24, {columns}, 3)")
    return np.asarray(a, dtype=np.float64)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _length(a):
    return np.sqrt(_dot(a, a))


def _unit(a):
    return a / np.maximum(_length(a), 1.0e-10)[..., None]


def _intrinsic(z):
    """Split each advance into shear and forward length in its midpoint frame."""
    advance = np.diff(z, axis=1)
    row = np.gradient(z, axis=0)
    tangent = _unit(row[:, 1:] + row[:, :-1])
    shear = _dot(advance, tangent)
    forward = advance - shear[..., None] * tangent
    return shear, _length(forward), tangent, _unit(forward)


def _motion(edge, z):
    shear, height, _, _ = _intrinsic(edge)
    obs, step, t, f = _intrinsic(z)
    s0 = gaussian_filter1d(shear.mean(axis=1), 3.0, axis=0)[:, None]
    h0 = gaussian_filter1d(height.mean(axis=1), 2.0, axis=0)[:, None]
    # Avoid persisting all short-scale skew for 20 steps on a heterogeneous edge.
    s0 *= 1.0 - 0.3 * min(1.0, shear.std() / max(0.1 * height.mean(), 1.0e-10))

    # Use the nearest proper 2D rotation between successive (forward, row)
    # frames. A bend out of the plane alone must not create in-plane shear.
    sine = _dot(t[:, 1:], f[:, :-1]) - _dot(t[:, :-1], f[:, 1:])
    cosine = _dot(t[:, 1:], t[:, :-1]) + _dot(f[:, 1:], f[:, :-1])
    angle = np.pad(np.arctan2(sine, cosine), ((0, 0), (1, 0)))
    rotation = np.exp(1j * np.cumsum(angle, axis=1))

    # Develop the grown trajectory in the first frame, then express its
    # discrepancy from the visible heading in the current local frame.
    target = np.arange(1, 21) * (h0 + 1j * s0)
    grown = np.cumsum((step + 1j * obs) / rotation, axis=1)
    delta = (target - grown) * rotation
    return delta.real, delta.imag, obs, step


def _average(x):
    # The upstream redistribution shares the center's drift across rows.
    return 0.33 * gaussian_filter1d(x, 5.0, axis=0) + 0.67 * x.mean(axis=0, keepdims=True)


def _bounded(x, index):
    # Permit at most one knot of continuation past any free edge. A gradual
    # transition prevents a stack of samples at the last available knot.
    distance = np.where(x < 0.0, index, index.max() - index)
    limit = 1.0 + 0.30 * distance
    return x / (1.0 + (x / limit) ** 4) ** 0.25


def _sample(z, dr, dc):
    """Sample cells by chart index, continuing the two endpoint tangents."""
    i, j = np.indices(dr.shape)
    r, c = i + dr, j + 1 + dc
    a = np.clip(np.floor(r).astype(int), 0, z.shape[0] - 2)
    b = np.clip(np.floor(c).astype(int), 0, z.shape[1] - 2)
    r, c = (r - a)[..., None], (c - b)[..., None]
    x = z[a, b]
    dx = z[a, b + 1] - x
    dy = z[a + 1, b] - x
    return x + c * dx + r * dy + r * c * (z[a + 1, b + 1] - x - dx - dy)


def estimate(d, points):
    """Return a float64 XYZ proposal for a projected or normal-corrected strip.

    Read only d["edge"] and points. The caller must apply local_guard.geometry
    and the final chart checks before presenting any result for review.
    """
    edge = _check(d["edge"], 5)
    z = np.concatenate((edge[:, -1:], _check(points, 20)), axis=1)
    u, v, shear, forward = _motion(edge, z)
    # Solve the local triangular chart Jacobian for column then row offset.
    dc = _average(u) / np.maximum(2.0, _average(forward))
    spacing = _length(np.gradient(z[:, 1:], axis=0))
    dr = (_average(v) - dc * _average(shear)) / np.maximum(2.0, _average(spacing))
    i, j = np.indices(dr.shape)
    return _sample(z, _bounded(dr, i), _bounded(dc, j))
