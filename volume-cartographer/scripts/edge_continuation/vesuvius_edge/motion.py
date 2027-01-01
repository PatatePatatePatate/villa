"""One hundred local descriptors of profile motion and chart curvature.

Only the observed seam and the successful preview enter this transform.
Profile samples span [-56,+56] original voxels. Motion uses differences
of the scalar probability field along the chart and its normal.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def cap(a, m):
    """Smoothly bound the effect of extreme values before aggregation."""
    return m * np.tanh(a / m)


@lru_cache(maxsize=24)
def derivative(size, width):
    # Fit a local quadratic with an asymmetric neighborhood at either end.
    coord = np.arange(size, dtype=float)
    u = coord[None] - coord[:, None]
    basis = np.stack((np.ones_like(u), u, 0.5 * u * u), axis=-1)
    w = np.exp(-0.5 * (u / width) ** 2)
    rhs = (basis * w[..., None]).transpose(0, 2, 1)
    return np.linalg.solve(rhs @ basis, rhs)


def directional(a, axis, sigma, order):
    z = np.moveaxis(a, axis, 0)
    d = derivative(len(z), sigma)[:, order]
    return np.moveaxis((d @ z.reshape(len(z), -1)).reshape(z.shape), 0, axis)


@lru_cache(maxsize=16)
def neumann(h, s):
    """Separable inverse Hessian for a seam clamped at zero displacement."""
    # The first temporal difference measures displacement from the fixed seam.
    tx = np.eye(20) - np.eye(20, k=-1)
    val, vec = np.linalg.eigh(tx.T @ tx)
    row = 2.0 - 2.0 * np.cos(np.pi * np.arange(h) / h)
    return vec, 1.0 / (val[None, :] + s * row[:, None] + 0.001)


def integrate(dx, dy, s=1.0):
    """Least-squares integration of forward and lateral profile motion."""
    # dx indexed by end column, dy indexed by start row.
    rhs = dx.copy()
    rhs[:, :-1] -= dx[:, 1:]
    rhs[1:] += s * dy
    rhs[:-1] -= s * dy
    vec, inv = neumann(len(dx), s)
    return idct(((dct(rhs, axis=0, norm="ortho") @ vec) * inv) @ vec.T, axis=0, norm="ortho")


def profiles(signal):
    z = np.arange(-56, 57, dtype=float)

    # Estimate signed motion at each edge, combining both gradient signs.
    def motion(a, b, weights, eps):
        mid = (a + b) * 0.5
        sign = 0.5 * (mid[:, :, 2:] - mid[:, :, :-2])
        step = (b - a)[:, :, 1:-1]
        num = -np.einsum("ijk,ijk,k->ij", step, sign, weights[1:-1])
        den = np.einsum("ijk,ijk,k->ij", sign, sign, weights[1:-1])
        return num / (den + eps), den / (den + eps)

    raw = signal.astype(float)
    for xy, depth in ((0.42, 0.85), (1.2, 1.65)):
        p = gaussian_filter(raw, (xy, xy, depth), mode="nearest")
        for width in (4.0, 12.0, 32.0):
            wt = np.exp(-0.5 * (z / width) ** 2)
            eps = 0.035 * min(2.0, width / 6.0) / depth
            v, conf = motion(p[:, :-1], p[:, 1:], wt, eps)
            r, trust = motion(p[:-1, 5:], p[1:, 5:], wt, eps)
            delta = v[:, 4:]
            # Solve on the surface, then estimate any residual velocity at
            # the five incoming (fully constrained) columns separately.
            yield cap(integrate(delta, r), 10.0)
            yield cap(integrate(delta * conf[:, 4:], r * trust, 2.0), 10.0)
            seam = v[:, :4].mean(1, keepdims=True)
            yield cap(seam * np.arange(1.0, 21.0), 6.0)


def bending(x, n):
    for w in (1.1, 2.7, 5.5):
        for axis in (1, 0):
            a = gaussian_filter1d(x, 0.6 * w, axis=1 - axis, mode="nearest")
            s = directional(a, axis, w, 1)
            acc = directional(a, axis, w, 2)
            # Convert estimated normal curvature to a native-voxel scale.
            scale = 16.0 / np.clip(dot(s, s), 6.0, 40.0)
            val = cap(dot(acc, n) * scale, 0.75)
            base = val[:, 4:5]
            q = val[:, 5:]
            yield q
            yield base + np.zeros_like(q)
            yield cap((q - base) * np.minimum(1.0, np.arange(1.0, 21.0) / 6.0), 0.55)
            yield cap(np.cumsum(q, axis=1), 3.0)
    # Boundary prediction relative to actual step and rotation of the chart.
    for scale in (0.65, 2.5):
        u = gaussian_filter1d(x, scale, axis=0, mode="nearest")
        l = np.arange(1, 21, dtype=float)[None, :, None]
        advance = u[:, 4:5] - u[:, 3:4]
        if scale > 1.0:
            advance = (u[:, 4:5] - u[:, 1:2]) / 3.0
        step = u[:, 5:] - u[:, 4:-1]
        growth = dot(advance - step, n[:, 5:])
        for r in (2.0, 8.0):
            ref = gaussian_filter1d(growth, r, axis=1, mode="nearest")[:, :1]
            yield cap(l[..., 0] * ref, 8.0)
        # Compare actual local start heading to a centered least-squares fit.
        for r in (1.4, 4.0):
            s = directional(u, 1, r, 1)
            yield cap(dot(advance - s[:, 4:5], n[:, 4:5]) * l[..., 0], 9.0)


def fields(x, n, signals):
    """Combine the edge-wide component and smooth departures at each row."""
    geom = np.stack(list(bending(x, n)), axis=2)
    optical = np.stack(list(profiles(signals)), axis=2)
    rough = np.concatenate((geom, optical), axis=-1)
    low = gaussian_filter(rough, (3.2, 1.15, 0), mode="nearest")
    line = gaussian_filter1d(rough.mean(0, keepdims=True), 1.25, axis=1, mode="nearest")
    # Phase in the learned displacement away from the seam. Preserve the
    # quantization of the archived training features on both fit and replay.
    taper = 1.0 - np.exp(-np.arange(1.0, 21.0)[None, :, None] / 3.0)
    modes = np.concatenate((low - line, line + np.zeros_like(low)), axis=2)
    return np.ascontiguousarray(taper * modes, dtype="<f4").astype("<f2")
