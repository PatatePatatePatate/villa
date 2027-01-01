"""Fit an intrinsic material grid to a folded upstream XYZ projection.

All computation uses coordinates relative to the measured seam, in units
of median forward pitch. No case identifier, volume or response is used.
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def norm(v):
    return np.linalg.norm(v, axis=-1)


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def unit(v):
    return v / np.maximum(1.0e-12, norm(v))[..., None]


def frame(edge):
    """Right-handed axes (advance, seam, height), derived only from observations."""
    h = (edge[:, -1] - edge[:, 0]) * 0.25
    scale = np.median(norm(np.diff(edge, axis=1)))
    v = edge[-1, -1] - edge[0, -1]
    if norm(v) < scale:
        v = edge[:, -1].T @ np.arange(-11.5, 12)
    y = unit(v)
    z = unit(np.cross(h.mean(0), y))
    x = np.cross(y, z)
    return edge[:, -1].mean(0), np.stack((x, y, z), axis=-1), scale


def basis(uv):
    # Equally spaced cardinal cubic spline knots in units of measured pitch.
    axis = []
    for q, start, stop in zip(uv.T, (-9.0, -24.0), (30.0, 24.0)):
        knots = np.arange(start - 9.0, stop + 12.0, 3.0)
        a = BSpline.design_matrix(np.clip(q, start, stop), knots, 3).toarray()
        axis.append(a)
    A, B = axis
    return (A[:, :, None] * B[:, None, :]).reshape(len(A), -1), (A.shape[1], B.shape[1])


def fit(e, p, usable, lam=0.7):
    """Robust penalized spline for geometric height, independent of row IDs."""
    points = np.concatenate((e, p), axis=1).reshape(-1, 3)
    A, (nx, ny) = basis(points[:, :2])
    z = points[:, 2]
    base = np.ones((24, 25))
    base[:, :5] = [3, 4, 6, 12, 24]
    d = p - e[:, -1:]
    j = np.arange(1, 21)
    # Reject projections that turn back or gather on a narrow band.
    u, v = np.gradient(p, axis=(1, 0))
    jac = np.cross(u, v)[..., 2]
    support = np.clip(jac / 0.6, 0.04, 1) * np.clip(2.0 / np.maximum(norm(u), 1.0), 0.05, 1)
    advance = np.clip((d[..., 0] + 1) / (0.8 * j + 1), 0.0, 1.0)
    coverage = np.clip(np.mean(advance * support) / 0.72, 0.0, 1.0)
    base[:, 5:] = usable * support * advance**2 * coverage**2
    I, J = np.eye(nx), np.eye(ny)
    x, y = np.diff(I, axis=0), np.diff(J, axis=0)
    # Squared Hessian plus weak first differences to stabilize empty regions.
    R = np.vstack(
        [
            np.kron(np.diff(x, axis=0), J),
            np.kron(I, np.diff(y, axis=0)),
            np.sqrt(2) * np.kron(x, y),
            0.25 * np.kron(x, J),
            0.25 * np.kron(I, y),
        ]
    )
    reg = lam * R.T @ R + 1.0e-8 * np.eye(nx * ny)
    b = base.ravel()
    # IRLS approximates a pseudo-Huber loss with transition at .65 pitch.
    for _ in range(4):
        M = A.T * b
        coeff = solve(M @ A + reg, M @ z, assume_a="pos", check_finite=False)
        b = base.ravel() / np.sqrt(1.0 + ((A @ coeff - z) / 0.65) ** 2)
    return coeff


def target(e, p, coeff, usable):
    """Generate an initial grid with decaying variation in intrinsic pitch."""
    h = np.diff(e, axis=1)
    s = e[:, -1]
    a = np.mean(np.diff(h, axis=1), axis=(0, 1))
    tangent = h[:, -1].mean(0) + 0.5 * a
    uniform = np.exp(-np.mean(norm(h - h.mean((0, 1))) ** 2) / 0.03**2)
    dy = (0.8 + 0.2 * uniform) * tangent[1]
    # A strip-length bend of one radian gives equal weight to the incoming
    # and early projected headings when both agree in the normal direction.
    tilt = (20.0 * a[2]) ** 2
    curve = tilt / (1.0 + tilt)
    ahead = np.median(unit(p[:, 4] - s), axis=0)
    trust = curve / (1.0 + ((ahead[2] - tangent[2]) / 0.15) ** 2)
    dy = (1.0 - trust) * dy + trust * ahead[1]
    step = np.arange(1.0, 21.0)
    u = p[..., 0] - s[:, None, 0]
    coverage = np.mean(np.clip(u[:, -5:] / step[-5:], 0.0, 1.0))
    # If terminal advance collapses, keep only the furthest points that
    # still move forward. Without that support, relax toward the seam plane.
    alpha = np.clip((0.75 - coverage) / 0.25, 0.0, 1.0)
    slope = 0.0
    if alpha > 0.0:
        far = p[:, -5:, :].reshape(-1, 3)
        vel = np.diff(p[:, -6:, :], axis=1).reshape(-1, 3)
        sel = (far[:, 0] > max(np.percentile(far[:, 0], 80.0), 8.0)) & (vel[:, 0] > 0.4)
        if sel.sum() >= 6:
            direction = unit(np.median(unit(vel[sel]), axis=0))
            slopes = far[sel, 2] / far[sel, 0]
            slope = np.clip(
                0.5 * (np.median(slopes) + direction[2] / max(0.5, direction[0])), -0.55, 0.55
            )
            dy = (1.0 - alpha) * dy + alpha * direction[1]
    bound = 0.35 + 0.15 * alpha + 0.2 * uniform
    dy = np.clip(dy, -bound, bound)
    ds = gaussian_filter1d(norm(h).mean(1), 2.0, axis=0)
    dh = 1.0 + np.clip(ds[:, None] - 1.0, -0.24, 0.24) * np.exp(-step / 6.0)
    x = np.sqrt(dh**2 - dy**2)
    X = s[:, None, 0] + x.cumsum(1)
    Y = s[:, None, 1] + dy * step
    uv = np.stack((X, Y), axis=2)
    xy = np.concatenate((s[:, None, :2], uv), axis=1)
    z = (basis(xy.reshape(-1, 2))[0] @ coeff).reshape(24, 21)
    Z = z[:, 1:] + (s[:, 2:] - z[:, :1]) * np.exp(-step / 2.0)
    # Estimate relative cross-row support with a Gaussian of four forward
    # pitches by two seam pitches. Shrink extrapolation on uncovered flanks.
    d = np.array([0.5, 1.0])
    dist = cdist(uv.reshape(-1, 2) * d, p[usable, :2] * d, "sqeuclidean")
    support = np.exp(-dist / 8.0).sum(axis=1).reshape(24, 20)
    support /= np.maximum(np.median(support, axis=0), 0.1)
    blend = np.clip(1.0 - support / 0.7, 0.0, 1.0) * (1.0 - np.exp(-step / 4.0))
    plane = np.median(Z - s[:, 2:] * 0.6, axis=0) + s[:, 2:] * 0.6
    Z += blend * (plane - Z)
    discrepancy = tangent[2] - (Z[:, 2] - s[:, 2]).mean() / 3.0
    Z += curve * np.clip(discrepancy, -0.4, 0.4) * 6.0 * (1.0 - np.exp(-step / 6.0))
    broad = s[:, 2:] * np.exp(-step / 7.0) + slope * (X - s[:, :1])
    Z = Z * (1.0 - alpha) + alpha * broad
    return np.concatenate((uv, Z[..., None]), axis=2), dh, dy


def relax(e, t, dh, dy):
    """Hold the seam fixed and allow sliding along the fitted tangent planes."""
    s = e[:, -1:]
    row = norm(np.diff(s, axis=0))
    step = np.arange(1, 21)
    dv = np.median(row) + (gaussian_filter1d(row, 1.0, axis=0) - np.median(row)) * np.exp(
        -step / 6.0
    )
    T = np.concatenate((s, t), axis=1)
    n = unit(np.cross(*np.gradient(T, axis=(1, 0))))[:, 1:]

    def energy(x):
        q = x.reshape(t.shape)
        P = np.concatenate((s, q), axis=1)
        g = np.zeros_like(P)
        diff = q - t
        dz = dot(diff, n)
        val = 0.4 * np.sum(dz**2) + 0.02 * np.sum(diff**2)
        g[:, 1:] = 0.4 * dz[..., None] * n + 0.02 * diff
        h = np.diff(P, axis=1)
        v = np.diff(q, axis=0)
        ah = norm(h) - dh
        av = norm(v) - dv
        val += 4.0 * (np.sum(ah**2) + np.sum(av**2))
        gh = 4.0 * ah[..., None] * unit(h)
        gv = 4.0 * av[..., None] * unit(v)
        # The mixed metric term restrains shear between neighboring rows.
        diag = dot(h[1:] + h[:-1], v) / 2.0 - dy * dv
        val += 0.4 * np.sum(diag**2)
        dr = 0.2 * diag[..., None]
        gh[:-1] += dr * v
        gh[1:] += dr * v
        gv += dr * (h[1:] + h[:-1])
        # Thin plate bending and twist, including a one-sided seam derivative.
        bend = np.diff(h, axis=1)
        vbend = np.diff(v, axis=0)
        twist = np.diff(h, axis=0)
        val += np.sum(bend**2) + np.sum(vbend**2) + np.sum(twist**2)
        gh[:, 1:] += bend
        gh[:, :-1] -= bend
        gv[1:] += vbend
        gv[:-1] -= vbend
        gh[1:] += twist
        gh[:-1] -= twist
        seam = h[:, 0] - (e[:, -1] - e[:, -2])
        val += 1.25 * np.sum(seam**2)
        gh[:, 0] += 1.25 * seam
        g[:, 1:] += gh
        g[:, :-1] -= gh
        g[1:, 1:] += gv
        g[:-1, 1:] -= gv
        # Every energy carries a factor of one half in its gradient above.
        return float(val * 0.5), g[:, 1:].ravel()

    result = minimize(
        energy, t.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 45, "ftol": 1.0e-10}
    )
    return result.x.reshape(t.shape)


def _quality(seam, q):
    """Both diagonals, neighboring normals and scale-relative edge lengths."""
    full = np.concatenate((seam, q), axis=1)
    h = np.diff(full, axis=1)
    v = np.diff(full, axis=0)
    row = np.median(norm(v[:, 0]))
    lh, lv = norm(h), norm(v[:, 1:])
    if lh.min() < 0.45 or lh.max() > 1.95 or lv.min() < 0.35 * row or lv.max() > 2.2 * row:
        return False
    tri = np.stack(
        [
            np.cross(h[r], v[:, c])
            for r in (slice(None, -1), slice(1, None))
            for c in (slice(None, -1), slice(1, None))
        ]
    )
    if norm(tri).min() < 0.18 * row:
        return False
    n = unit(tri)
    if np.min(dot(n[:2], n[3:1:-1])) <= 0.2:
        return False
    face = unit(n.sum(0))
    return np.min(dot(face[:, :-1], face[:, 1:])) > 0.1 and np.min(dot(face[:-1], face[1:])) > 0.1


def _safeguard(seam, q):
    if np.isfinite(q).all() and _quality(seam, q):
        return q
    # In a distorted chart retreat toward a ruled strip. Choose a common
    # extrusion transverse to every local seam tangent in the measured frame.
    v = unit(np.diff(seam[:, 0], axis=0))
    axes = unit(np.array([[1.0, 0.0, s] for s in (0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75)]))
    score = norm(np.cross(v[:, None], axes[None, :])).min(0) - 0.12 * abs(axes[:, 2])
    d = axes[np.argmax(score)]
    safe = seam + np.arange(1.0, 21.0)[:, None] * d
    if np.isfinite(q).all():
        for weight in (0.75, 0.5, 0.25, 0.125):
            partial = safe + weight * (q - safe)
            if _quality(seam, partial):
                return partial
    return safe


def estimate(edge, projection):
    """Float64 (24,20,3) continuation in absolute XYZ. Inputs are never changed.

    The known edge must define both an advancing axis and a seam axis. A
    rank-deficient edge gets a finite repeated-seam sentinel, which a caller
    should reject with the same final validity check as all other candidates.
    """
    edge = np.asarray(edge, dtype=float)
    projection = np.asarray(projection, dtype=float)
    if edge.shape != (24, 5, 3) or projection.shape != (24, 20, 3):
        raise ValueError("expected 24 rows, 5 edge and 20 projected columns, XYZ")
    if not np.isfinite(edge).all():
        raise ValueError("known edge must be finite")
    origin, B, scale = frame(edge)
    if scale < 1.0e-9 or np.linalg.det(B) < 0.99:
        return np.repeat(edge[:, -1:], 20, axis=1)
    e = (edge - origin) @ B / scale
    # Suppress missing or grossly displaced points before gradients and fitting.
    with np.errstate(over="ignore", invalid="ignore"):
        p = (projection - origin) @ B / scale
        usable = np.isfinite(p).all(axis=2) & (
            norm(p - e[:, -1:]) < 3.0 * np.arange(1.0, 21.0) + 8.0
        )
    p = np.where(usable[..., None], p, e[:, -1:])
    coeff = fit(e, p, usable)
    t, dh, dy = target(e, p, coeff, usable)
    q = _safeguard(e[:, -1:], relax(e, t, dh, dy))
    return (q @ B.T) * scale + origin
