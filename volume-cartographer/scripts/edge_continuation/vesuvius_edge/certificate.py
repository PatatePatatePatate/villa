"""Sufficient injectivity test for a rows x (5+20) XYZ chart. Only NumPy required."""

from math import sqrt

import numpy as np


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _xyz(x, width):
    if np.ma.isMaskedArray(x):
        raise ValueError("masked")
    x = np.asarray(x)
    if (
        x.ndim != 3
        or x.shape[1:] != (width, 3)
        or not 24 <= x.shape[0] <= 512
        or x.dtype.kind not in "iuf"
        or x.itemsize > 8
    ):
        raise ValueError("shape or dtype")
    # This limit also keeps accepted integer coordinates exactly representable.
    if not np.isfinite(x).all() or x.max() > 1e12 or x.min() < -1e12:
        raise ValueError("coordinate range")
    return x.astype(np.float64, copy=False)


def _grid(edge, new):
    x = np.concatenate((_xyz(edge, 5), _xyz(new, 20)), axis=1)
    pairs = [float(v).as_integer_ratio() for v in x.flat]
    # Every denominator is a power of two. Use only Python ints from here.
    scale = max(d for _, d in pairs)
    vals = [n * (scale // d) for n, d in pairs]
    rows = [
        list(zip(vals[i : i + 75 : 3], vals[i + 1 : i + 75 : 3], vals[i + 2 : i + 75 : 3]))
        for i in range(0, len(vals), 75)
    ]
    ring = rows[0][:-1] + [r[-1] for r in rows[:-1]] + rows[-1][:0:-1] + [r[0] for r in rows[:0:-1]]
    return rows, ring, scale


def _faces(rows, scale):
    normals = []
    s2 = scale * scale
    s4 = s2 * s2
    for i in range(len(rows) - 1):
        a, b = rows[i : i + 2]
        for j in range(24):
            quad = a[j], a[j + 1], b[j + 1], b[j]
            edges = [_sub(quad[(k + 1) % 4], q) for k, q in enumerate(quad)]
            if any(_dot(e, e) * 10**12 <= s2 for e in edges):
                return [], {"reason": "short edge", "cell": [i, j]}
            ns = [_cross(edges[k - 1], e) for k, e in enumerate(edges)]
            if any(_dot(n, n) * 10**16 < s4 for n in ns):
                return [], {"reason": "small area", "cell": [i, j]}
            if _dot(ns[0], ns[2]) <= 0 or _dot(ns[1], ns[3]) <= 0:
                return [], {"reason": "opposing triangles", "cell": [i, j]}
            normals.extend(ns)
    return normals, None


def _axis(normals):
    # Approximate search only. Success is always checked with integers below.
    unit = np.array([[x / max(map(abs, n)) for x in n] for n in normals])
    unit /= np.sqrt((unit * unit).sum(axis=1))[:, None]
    v = unit.mean(axis=0)
    # Move toward the most opposed unit normal using the closest point on
    # their segment to zero. A separating direction need not be unique.
    for _ in range(128):
        m = np.linalg.norm(v)
        if m < 1e-10:
            return []
        d = unit @ v
        k = d.argmin()
        if d[k] > 0.002 * m:
            break
        delta = unit[k] - v
        v += np.clip(-(delta @ v) / (delta @ delta), 0.0, 1.0) * delta
    m = np.linalg.norm(v)
    return [] if m < 1e-10 else [round(float(x / m) * 2**30) for x in v]


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])


def _meet(a, b, c, d):
    for k in (0, 1):
        if max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k]):
            return False
    return _turn(a, b, c) * _turn(a, b, d) <= 0 and _turn(c, d, a) * _turn(c, d, b) <= 0


def _simple(ring, axis):
    i = min(range(3), key=lambda k: abs(axis[k]))
    x = _cross(axis, [int(k == i) for k in range(3)])
    y = _cross(axis, x)  # x cross y is a positive multiple of axis
    p = [(_dot(x, q), _dot(y, q)) for q in ring]
    n = len(p)
    for i, a in enumerate(p):
        b = p[(i + 1) % n]
        z = p[i - 1]
        if a == b:
            return {"reason": "collapsed boundary", "segment": i}
        if _turn(z, a, b) == 0 and sum((z[k] - a[k]) * (b[k] - a[k]) for k in (0, 1)) >= 0:
            return {"reason": "boundary reversal", "segment": i}
        for j in range(i + 2, n - int(i == 0)):
            if _meet(a, b, p[j], p[(j + 1) % n]):
                return {"reason": "boundary intersection", "segments": [i, j]}
    return None


def _check(edge, new, witness):
    try:
        rows, ring, scale = _grid(edge, new)
    except (ValueError, TypeError, OverflowError):
        return False, {"reason": "invalid input"}
    normals, bad = _faces(rows, scale)
    if bad:
        return False, bad
    axis = _axis(normals) if witness is None else witness
    if (
        type(axis) not in (list, tuple)
        or len(axis) != 3
        or any(type(x) is not int or abs(x) > 2**31 for x in axis)
        or not any(axis)
    ):
        return False, {"reason": "no axis"}
    aa = _dot(axis, axis)
    margin = 1.0
    for k, n in enumerate(normals):
        a = _dot(axis, n)
        den = aa * _dot(n, n)
        if a <= 0 or a * a * 10**6 <= den:
            return False, {
                "reason": "projection margin",
                "cell": [k // 96, k // 4 % 24],
                "corner": k % 4,
            }
        margin = min(margin, a * a / den)
    bad = _simple(ring, axis)
    if bad:
        return False, bad
    return True, {
        "reason": None,
        "axis": list(axis),
        "min_cos": sqrt(margin),
        "triangles": len(normals),
        "boundary": len(ring),
    }


def certify(edge, new):
    """Certify either diagonal independently per cell on this exact chart.

    Returns (True, diagnostics) only for an injective piecewise-linear surface.
    Failure is inconclusive. The observed five columns are part of the test.
    """
    return _check(edge, new, None)


def verify(edge, new, axis):
    """Recheck a previously emitted integer axis without floating-point search."""
    if axis is None:
        return False, {"reason": "no axis"}
    return _check(edge, new, axis)
