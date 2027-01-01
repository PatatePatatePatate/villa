"""Generated-only checks for the optional fitted adjustment."""

import dataclasses
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import example_calibration as ex
from vesuvius_edge import PreviewRefused, certificate, preview
from vesuvius_edge import calibration as c


def refit(edge, p, sample, model, **kw):
    return c.refine(edge, p, ex.SHAPE, sample, model, field_id=ex.FIELD, pitch_um=ex.PITCH, **kw)


class MotionFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ex.fit_example()
        cls.inputs = ex.inputs(24, 212.0, 0.0024)
        chart, _, _, sample, q, _ = cls.inputs
        cls.case = c.training_case("A", ex.PITCH, chart, q, sample)

    def test_training_counts(self):
        self.assertEqual(self.model.cases, 3)
        self.assertEqual(self.model.specimens, 1)
        self.assertEqual(self.model.observations, (24 * 2 + 64) * 20)
        self.assertEqual(self.model.pitches_um, (ex.PITCH,))
        self.assertEqual(len(self.model.weights), 100)

    def test_against_unbatched_fit(self):
        # Cross the implementation's streaming boundary and the group boundary.
        rng = np.random.default_rng(216104)
        cases = []
        for i in range(22):
            a = rng.standard_normal((480, 100))
            y = rng.standard_normal(480) * 6.0
            a[:, 15] = 0.0
            cases.append(
                dataclasses.replace(self.case, group="A" if i < 19 else "B", seed=str(i), x=a, y=y)
            )
        model = c.fit(iter(cases), field_id=ex.FIELD)
        g = np.zeros((100, 100))
        b = np.zeros(100)
        diag = np.zeros(100)
        for group in (cases[:19], cases[19:]):
            x = np.concatenate([a.x for a in group])
            y = np.concatenate([a.y for a in group])
            w = 1 / np.sqrt(1 + (y / 3.5) ** 2)
            g += x.T @ (w[:, None] * x)
            b += x.T @ (w * y)
            diag += np.maximum(np.sum(x * x, axis=0), 1e-6 * len(y))
        expected = np.linalg.solve(g + 0.05 * np.diag(diag), b)
        np.testing.assert_allclose(model.weights, expected, rtol=1.0e-10, atol=2.0e-12)
        self.assertEqual(model.weights[15], 0.0)

    def test_bad_training_order_pitch_and_seeds(self):
        a = self.case
        b = dataclasses.replace(a, group="B", seed="2")
        for cases in (
            [],
            [a, a],
            [a, b, dataclasses.replace(a, seed="3")],
            [a, dataclasses.replace(a, pitch=2.0, seed="2")],
        ):
            with self.assertRaises(PreviewRefused):
                c.fit(cases, field_id=ex.FIELD)

    def test_invalid_training_chart(self):
        chart, _, _, sample, q, _ = self.inputs
        for bad in (chart[:-1], chart.astype(float), chart * 0, np.ma.array(chart)):
            with self.assertRaises(PreviewRefused):
                c.training_case("A", ex.PITCH, bad, q, sample)

    def test_profiles_batch_without_splitting_geometry(self):
        for height in (24, 64):
            _, e, _, sample, q, _ = ex.inputs(height, 216.0, -0.0012)
            sizes = []

            def small(points):
                sizes.append(len(points))
                return sample(points)

            ray, f, s = c._features(e, q, small)
            self.assertEqual(sizes, [24] if height == 24 else [24, 24, 16])
            x, n = preview._frame(e, q)
            full = sample(x[:, :, None, :] + n[:, :, None, :] * np.arange(-56, 57)[:, None])
            np.testing.assert_array_equal(s, full.astype("<f2"))
            np.testing.assert_array_equal(ray, n[:, 5:])
            np.testing.assert_array_equal(f, c.motion.fields(x, n, s))

    def test_model_round_trip_and_collision(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "weights.json"
            self.model.save(f)
            self.assertEqual(c.Model.load(f), self.model)
            data = f.read_bytes()
            with self.assertRaises(FileExistsError):
                self.model.save(f)
            self.assertEqual(f.read_bytes(), data)
            j = json.loads(data)
            j["weights"][0] += 1.0
            f.write_text(json.dumps(j))
            with self.assertRaisesRegex(PreviewRefused, "digest"):
                c.Model.load(f)
            f.write_bytes(b'{"format":"wrong",' + data[1:])
            with self.assertRaisesRegex(PreviewRefused, "duplicate"):
                c.Model.load(f)

    def test_invalid_model(self):
        for kwargs in (
            dict(weights=(1.0,) * 99),
            dict(weights=(np.nan,) * 100),
            dict(weights=(True,) * 100),
            dict(pitches_um=(1.0, 1.0)),
            dict(field_id=""),
            dict(observations=13),
            dict(specimens=0),
        ):
            with self.assertRaises(PreviewRefused):
                dataclasses.replace(self.model, **kwargs)
        for f, p in (("other", ex.PITCH), (ex.FIELD, None), (None, ex.PITCH), (ex.FIELD, 7.0)):
            with self.assertRaises(PreviewRefused):
                self.model.check(f, p)

    def test_weak_signal_and_guarded_report(self):
        for h in (24, 64):
            chart, e, p, sample, q, base = ex.inputs(h, 212.0, 0.0024)
            before = (e.tobytes(), p.tobytes())
            z, info = refit(e, p, sample, self.model)
            err = lambda x: np.abs(x[..., 2] - chart[1:-1, 5:25, 2]).mean()
            self.assertLess(err(z), err(q) * 0.6)
            self.assertEqual(before, (e.tobytes(), p.tobytes()))
            self.assertTrue(info["review_required"])
            self.assertIn(info["calibration"]["step"], (0.125, 0.25, 0.5, 1.0))
            self.assertEqual(info["calibration"]["preview_sha256"], base["result_sha256"])
            self.assertEqual(info["calibration"]["model_sha256"], self.model.fingerprint())
            self.assertEqual(info["result_sha256"], hashlib.sha256(z.tobytes()).hexdigest())
            self.assertEqual(info["changed"], int(np.any(z != p, axis=-1).sum()))
            self.assertEqual(
                info["max_move"], float(np.linalg.norm(z.astype(float) - p, axis=-1).max())
            )
            self.assertLessEqual(info["max_move"], 24.0)
            self.assertTrue(certificate.verify(e, z, info["certificate"]["axis"])[0])
            self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), info)

    def test_primary_refusal_still_stops(self):
        _, e, p, sample, _, _ = self.inputs
        with self.assertRaises(PreviewRefused):
            refit(e[:23], p[:23], sample, self.model)
        with self.assertRaises(PreviewRefused):
            refit(e, p, lambda points: np.full(points.shape[:-1], np.nan, "f4"), self.model)

    def test_missing_optional_profiles_returns_preview(self):
        _, e, p, sample, q, base = self.inputs
        count = 0

        def incomplete(points):
            nonlocal count
            count += 1
            if count > 1:
                raise preview.MissingSupport("missing support")
            return sample(points)

        z, info = refit(e, p, incomplete, self.model)
        self.assertEqual(count, 2)
        self.assertEqual(z.tobytes(), q.tobytes())
        self.assertEqual(info.pop("calibration")["reason"], "missing support")
        self.assertEqual(info, base)

    def test_changed_source_is_fatal_on_optional_pass(self):
        _, e, p, sample, _, _ = self.inputs
        count = 0

        def damaged(points):
            nonlocal count
            count += 1
            if count == 2:
                raise PreviewRefused("source block changed during read")
            return sample(points)

        with self.assertRaisesRegex(PreviewRefused, "source block changed"):
            refit(e, p, damaged, self.model)
        self.assertEqual(count, 2)

    def test_invalid_signal_cannot_silently_keep_a_preview(self):
        _, e, p, sample, q, base = self.inputs

        def bad(points):
            values = sample(points)
            values[0, 1, 1] = np.inf
            return values

        with self.assertRaisesRegex(PreviewRefused, "invalid M7 profiles"):
            c._adjust(
                e, p, ex.SHAPE, bad, q, base, self.model, field_id=ex.FIELD, pitch_um=ex.PITCH
            )

    def test_failed_model_write(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "model.json"
            with patch.object(c.os, "link", side_effect=OSError("no space")):
                with self.assertRaisesRegex(OSError, "no space"):
                    self.model.save(out)
            self.assertEqual(list(Path(d).iterdir()), [])
            self.model.save(out)
            self.assertEqual(c.Model.load(out), self.model)

    def test_guard_retries_and_abstention(self):
        _, e, p, sample, q, base = self.inputs
        original = preview._combined_safety
        calls = []

        def decline(*args):
            calls.append(args[2])
            raise PreviewRefused("test")

        with patch.object(preview, "_combined_safety", side_effect=decline):
            z, info = c._adjust(
                e, p, ex.SHAPE, sample, q, base, self.model, field_id=ex.FIELD, pitch_um=ex.PITCH
            )
        self.assertEqual(len(calls), 4)
        self.assertEqual(z.tobytes(), q.tobytes())
        self.assertEqual(info["calibration"]["step"], 0)
        self.assertEqual(info["certificate"], base["certificate"])
        trials = [0]

        def accept_later(*args):
            trials[0] += 1
            if trials[0] < 3:
                raise PreviewRefused("test")
            return original(*args)

        with patch.object(preview, "_combined_safety", side_effect=accept_later):
            z, info = c._adjust(
                e, p, ex.SHAPE, sample, q, base, self.model, field_id=ex.FIELD, pitch_um=ex.PITCH
            )
        self.assertEqual(info["calibration"]["step"], 0.25)
        np.testing.assert_array_equal(z, calls[2])

    def test_zero_and_strong_signal(self):
        for signal in (0.0, 1.0):
            _, e, p, sample, q, base = ex.inputs(24, 212.0, 0.0024, signal)
            z, info = refit(e, p, sample, self.model)
            self.assertEqual(info["calibration"]["factor"], 0.0)
            self.assertEqual(info["calibration"]["step"], 0.0)
            self.assertEqual(z.tobytes(), q.tobytes())
            self.assertEqual(info["result_sha256"], base["result_sha256"])

    def test_gate_thresholds_and_bound(self):
        hist = np.zeros((24, 25, 113), dtype="<f2")
        hist[:2, :5, 56] = 0.9
        self.assertEqual(c._evidence(hist)["factor"], 0.0)
        hist[2, :5, 56] = 0.9
        self.assertEqual(c._evidence(hist)["factor"], 1.0)
        hist[:, :5, 55:58] = 0.375
        self.assertAlmostEqual(c._evidence(hist)["factor"], 0.125 / 0.28)


if __name__ == "__main__":
    unittest.main()
