"""A local fit on weak synthetic signals, followed by a separate bent sheet."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vesuvius_edge as edge
from vesuvius_edge import calibration

FIELD = "toy-m7-v1"
SHAPE = (512, 512, 512)
PITCH = 9.0


def profile(h, z0, bend, signal=0.34):
    i, j = np.indices((h + 2, 26))
    x = 85.0 + 3.0 * j
    y = 80.0 + 3.0 * i

    def surface(x, y):
        return (
            z0
            + 0.035 * (y - 80.0)
            + bend * np.maximum(x - 97.0, 0.0) ** 2 * (1.0 + 0.18 * np.sin(y / 53.0))
        )

    def sample(points):
        u, v, w = np.moveaxis(points, -1, 0)
        d = w - surface(u, v)
        return (signal * np.exp(-0.5 * (d / 2.1) ** 2)).astype("<f4")

    chart = np.stack((x, y, surface(x, y)), axis=-1).astype("<f4")
    seed = chart[1:-1, :5]
    raw = seed[:, -1:] + np.arange(1, 21, dtype="<f4")[None, :, None] * (
        seed[:, -1:] - seed[:, -2:-1]
    )
    return chart, raw, sample


def inputs(h, z, bend, signal=0.34):
    chart, p, sample = profile(h, z, bend, signal)
    e = chart[1:-1, :5].copy()
    q, info = edge.refine(e, p, SHAPE, sample)
    return chart, e, p, sample, q, info


def fit_example():
    def cases():
        for h, z, bend in ((24, 180.0, 0.0018), (64, 240.0, 0.003), (24, 320.0, -0.0021)):
            chart, _, _, sample, q, _ = inputs(h, z, bend)
            yield calibration.training_case("generated", PITCH, chart, q, sample)

    return calibration.fit(cases(), field_id=FIELD)


def demo():
    model = fit_example()
    for height in (24, 64):
        chart, known, projected, sample, baseline, _ = inputs(height, 212.0, 0.0024)
        result, details = calibration.refine(
            known, projected, SHAPE, sample, model, field_id=FIELD, pitch_um=PITCH
        )

        def error(x):
            return float(np.mean(np.abs(x[..., 2] - chart[1:-1, 5:25, 2])))

        print(f"{height} rows, mean absolute Z error in voxels")
        print(
            f"Seed extension {error(projected):.4f}, public preview {error(baseline):.4f}, "
            f"local adjustment {error(result):.4f}, accepted fraction {details['calibration']['step']:g}"
        )
    print("Synthetic profiles and projections only. No scroll or native command is needed.")


if __name__ == "__main__":
    demo()
