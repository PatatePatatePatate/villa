"""Calibrated CLI and storage checks on a generated, low-contrast local volume."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import example_calibration as ex
import test_preview as fixture
from vesuvius_edge import PreviewRefused, calibration, certificate, files, preview
from vesuvius_edge import __main__ as cli


class FileAdjustment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.volume = cls.root / "signal.zarr"
        original = fixture.signal
        with patch.object(fixture, "signal", lambda x, y, z: 0.40 * original(x, y, z)):
            fixture.make_volume(cls.volume)
        cls.original = fixture.manifest(cls.volume)
        cls.model = cls.root / "fitted.json"
        ex.fit_example().save(cls.model)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.src = self.work / "input.tifxyz"
        self.native = self.work / "projected.tifxyz"
        self.growth = self.work / "grow.json"
        self.out = self.work / "review.tifxyz"

    def prepare(self, side="right", fold=False, h=24):
        x = fixture.grid(h, 5)
        if fold:
            x[7, 14] = x[7, 13]
            x[-1, -1, 0] = 18.0
        old = fixture.in_file_order(x[:, :5], side)
        grown = fixture.in_file_order(x, side)
        fixture.write_grid(self.src, old, old.shape[:2])
        fixture.write_grid(self.native, grown, old.shape[:2])
        step = dict(
            side=side, round=1, lines=h, added=20 * h, rejected_vertices=0, steps_without_normal=0
        )
        fixture.write_json(
            self.growth,
            dict(
                input=str(self.src),
                output=str(self.native),
                normals_volume=str(self.volume),
                walk_mode="projection",
                integrator="midpoint",
                normal_step=0,
                rounds=1,
                cells=20,
                grid_before=old.shape[:2],
                grid_after=grown.shape[:2],
                added=20 * h,
                rejected_vertices=0,
                steps=[step],
            ),
        )

    def launch(self, *, rescue=False, pitch=ex.PITCH, field=ex.FIELD):
        args = [
            "vesuvius_edge",
            "--edge",
            str(self.src),
            "--projection",
            str(self.native),
            "--volume",
            str(self.volume),
            "--growth-report",
            str(self.growth),
            "--output",
            str(self.out),
            "--model",
            str(self.model),
            "--field-id",
            field,
            "--pitch-um",
            str(pitch),
        ]
        if rescue:
            args.append("--rescue")
        with (
            patch.object(sys, "argv", args),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            cli.main()

    def verify(self, side):
        info = json.loads((self.out / "review.json").read_bytes())
        q = fixture.read_grid(self.out)
        before = fixture.read_grid(self.native)
        seed = fixture.read_grid(self.src)
        local = files.orient(q, side)
        self.assertEqual(local[:, :5].tobytes(), files.orient(seed, side).tobytes())
        self.assertTrue(
            certificate.verify(local[:, :5], local[:, 5:], info["certificate"]["axis"])[0]
        )
        self.assertEqual(fixture.sha(q), info["saved_sha256"])
        self.assertEqual(fixture.sha(local[:, 5:]), info["result_sha256"])
        self.assertEqual(fixture.sha(seed), info["source_sha256"])
        self.assertEqual(fixture.sha(before), info["native_sha256"])
        self.assertEqual(
            info["calibration"]["model_sha256"], calibration.Model.load(self.model).fingerprint()
        )
        self.assertEqual(fixture.manifest(self.volume), self.original)
        delta = np.linalg.norm(q.astype(float) - before, axis=-1)
        self.assertEqual(float(delta.max()), info["max_move"])
        self.assertEqual(
            float(delta[tuple(info["largest_move_saved_tiff_index"])]), info["max_move"]
        )
        self.assertEqual(
            np.argwhere(delta > info["extension_span"]).tolist(),
            sorted(r["saved_tiff_index"] for r in info["moves_over_span_details"]),
        )
        self.assertEqual(int((delta > 0).sum()), info["changed"])
        self.assertNotIn(str(self.root), json.dumps(info))
        return info

    def test_sides(self):
        for side in ("left", "up", "right", "down"):
            with self.subTest(side=side), tempfile.TemporaryDirectory(dir=self.root) as d:
                self.src = Path(d) / "input.tifxyz"
                self.native = Path(d) / "projected.tifxyz"
                self.growth = Path(d) / "grow.json"
                self.out = Path(d) / "review.tifxyz"
                self.prepare(side)
                snapshot = fixture.manifest(Path(d))
                self.launch()
                info = self.verify(side)
                self.assertGreater(info["calibration"]["step"], 0)
                self.assertNotEqual(info["result_sha256"], info["calibration"]["preview_sha256"])
                now = fixture.manifest(Path(d))
                self.assertEqual(snapshot, {k: now[k] for k in snapshot})
                with self.assertRaises(SystemExit):
                    self.launch()
                self.assertEqual(fixture.manifest(Path(d)), now)

    def test_explicit_rescue_and_saved_flags(self):
        self.prepare("up", fold=True)
        with self.assertRaises(SystemExit):
            self.launch()
        self.assertFalse(self.out.exists())
        self.launch(rescue=True)
        info = self.verify("up")
        self.assertTrue(info["rescue"])
        self.assertGreater(info["moves_over_span"], 0)

    def test_metadata_required(self):
        self.prepare()
        for opts in (dict(field="v2"), dict(pitch=ex.PITCH + 0.01)):
            with self.assertRaises(SystemExit):
                self.launch(**opts)
            self.assertFalse(self.out.exists())

    def test_ineligible_height(self):
        self.prepare(h=31)
        with self.assertRaises(SystemExit):
            self.launch()
        self.assertFalse(self.out.exists())

    def test_source_change_after_primary_read(self):
        self.prepare()
        original = calibration._features

        def damaged(e, q, sampler):
            # Simulate a changed digest without modifying any stored input.
            self.assertTrue(sampler.seen)
            for name in sampler.seen:
                sampler.seen[name] = "0" * 64
            return original(e, q, sampler)

        with patch.object(calibration, "_features", side_effect=damaged):
            with self.assertRaisesRegex(PreviewRefused, "source block changed"):
                files.run(
                    self.src,
                    self.native,
                    self.volume,
                    self.growth,
                    self.out,
                    model=self.model,
                    field_id=ex.FIELD,
                    pitch_um=ex.PITCH,
                )
        self.assertFalse(self.out.exists())
        self.assertEqual(fixture.manifest(self.volume), self.original)

    def test_new_missing_block_and_disappearing_block(self):
        source = files.LocalM7(self.volume)
        with self.assertRaises(preview.MissingSupport):
            source.read((40, 0, 0))
        source.read((0, 0, 0))
        with patch.object(files.os.path, "lexists", return_value=False):
            with self.assertRaisesRegex(PreviewRefused, "source block disappeared") as cm:
                source.read((0, 0, 0))
        self.assertNotIsInstance(cm.exception, preview.MissingSupport)


if __name__ == "__main__":
    unittest.main()
