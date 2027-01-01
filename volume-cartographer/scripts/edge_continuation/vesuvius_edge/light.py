"""Light correction of a reconstructed material grid. Geometry controls are separate."""

import numpy as np


def modest(edge, carrier, normal, amount, transport, geometry, shape):
    """Dampen normal response, retain only part of the predicted chart shear."""
    A = carrier.astype(float)
    delta = normal.astype(float) - A
    # Keep a motion of up to about three voxels when permitting a quarter step.
    d = np.linalg.norm(delta, axis=2, keepdims=True)
    corrected = A + amount * delta / np.sqrt(1.0 + (d / 12.0) ** 2)
    if transport:
        moved = transport({"edge": edge}, corrected)
        corrected = 0.5 * (corrected + moved)
    return geometry(edge, carrier, corrected, shape, 16.0)
