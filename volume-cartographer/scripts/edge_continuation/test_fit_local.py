"""Generated XYZ and M7 only. Mock native growth, run the real preview and fit."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_local
from test_preview import grid, make_volume, manifest, write_grid, write_json
from vesuvius_edge import PreviewRefused, files, preview
from vesuvius_edge.calibration import Model


class LocalFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.volume = cls.root / "volume.zarr"
        make_volume(cls.volume)
        cls.original = manifest(cls.volume)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.path, self.out = self.work / "training.json", self.work / "local.json"
        self.exe = Path(sys.executable).resolve()
        self.ref = self.work / "known.tifxyz"
        self.xyz = grid(70, 10)
        self.xyz[..., 1] = 62 + np.arange(70)[:, None]
        self.xyz[:, 8:, 2] += 3  # Make hidden targets distinct from native extrapolation.
        write_grid(self.ref, self.xyz, self.xyz.shape[:2])
        self.crop = {"row": 2, "column": 3, "height": 24}
        self.spec = {
            "specimen": "A",
            "pitch_um": 7.91,
            "reference": str(self.ref),
            "volume": str(self.volume),
            "crops": [self.crop],
        }
        self.plan = {"field_id": "M7-v1", "charts": [self.spec]}
        self.seeds, self.dirs = [], []
        self.fault = None
        self.native = self.enterContext(patch.object(subprocess, "run", side_effect=self.project))

    def project(self, cmd, *, cwd, **kwargs):
        self.assertEqual(cmd[0], str(self.exe))
        args = dict(zip(cmd[1::2], cmd[2::2], strict=True))
        src, out, report = (Path(args.pop(k)) for k in ("-i", "-o", "--report"))
        self.assertEqual(
            args,
            {
                "-n": str(self.volume),
                "--sides": "right",
                "--cells": "20",
                "--rounds": "1",
                "--threads": "1",
                "--walk-mode": "projection",
            },
        )
        self.assertTrue(all(path.parent == cwd for path in (src, out, report)))
        self.assertEqual(list(cwd.iterdir()), [src])
        seed, meta = files._read_grid(src)
        self.assertEqual(set(meta), {"format", "type", "scale", "name", "uuid"})
        self.assertEqual(meta["scale"], [0.25, 0.5])
        self.dirs.append(cwd)
        self.seeds.append(seed)
        h = len(seed)
        grown = np.repeat(seed[:, :1], 25, axis=1)
        grown[..., 0] += 2 * np.arange(25)
        if self.fault == "changed":
            grown[0, 0, 2] += 1
        write_grid(out, grown, seed.shape[:2])
        step = {
            "side": "left" if self.fault == "left" else "right",
            "lines": h,
            "added": 20 * h,
            "rejected_vertices": 0,
            "steps_without_normal": int(self.fault == "missing"),
        }
        write_json(
            report,
            {
                "input": str(src),
                "output": str(out),
                "normals_volume": str(self.volume),
                "walk_mode": "projection",
                "integrator": "midpoint",
                "normal_step": 0,
                "rounds": 1,
                "cells": 20,
                "grid_before": [h, 5],
                "grid_after": [h, 25],
                "added": 20 * h,
                "rejected_vertices": 0,
                "steps": [step],
            },
        )
        return subprocess.CompletedProcess(cmd, 0)

    def refuse(self, message):
        write_json(self.path, self.plan)
        before = manifest(self.work)
        with self.assertRaisesRegex(PreviewRefused, message):
            fit_local.train(self.path, self.exe, self.out)
        self.assertEqual(before, manifest(self.work))
        self.assertFalse(list(self.work.glob(".fit-*")))

    def test_isolated_native_seed_and_public_preview(self):
        self.spec["crops"].append({"row": 1, "column": 1, "height": 64})
        write_json(self.path, self.plan)
        before = manifest(self.work)
        argv = [
            "fit_local.py",
            "--manifest",
            str(self.path),
            "--exe",
            str(self.exe),
            "--output",
            str(self.out),
        ]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()),
            patch.object(preview, "refine", wraps=preview.refine) as refine,
            patch.object(fit_local, "training_case", wraps=fit_local.training_case) as cases,
        ):
            fit_local.main()
        model = Model.load(self.out)
        self.assertEqual(
            (model.field_id, model.specimens, model.cases, model.observations),
            ("M7-v1", 1, 2, 1760),
        )
        self.assertEqual(len(set(self.dirs)), 2)
        self.assertFalse(any(d.exists() for d in self.dirs))
        for i, expected in enumerate([self.xyz[2:28, 3:29], self.xyz[1:67, 1:27]]):
            label, pitch, chart, q, sampler = cases.call_args_list[i].args
            self.assertEqual((label, pitch, sampler.root), ("A", 7.91, self.volume))
            self.assertEqual(chart.tobytes(), expected.tobytes())
            self.assertEqual(self.seeds[i].tobytes(), expected[1:-1, :5].tobytes())
            self.assertEqual(refine.call_args_list[i].kwargs, {"rescue": True})
            self.assertIs(refine.call_args_list[i].args[3], sampler)
            self.assertEqual(q.shape, (len(expected) - 2, 20, 3))
            self.assertEqual(q.dtype, np.dtype("<f4"))
            self.assertFalse(np.array_equal(q, expected[1:-1, 5:25]))
        after = manifest(self.work)
        del after[self.out.name]
        self.assertEqual(before, after)
        self.assertEqual(self.original, manifest(self.volume))
        self.refuse("destination exists")

    def test_hidden_targets_change_fit_but_leave_preview_identical(self):
        write_json(self.path, self.plan)
        alternate = self.work / "other.tifxyz"
        shifted = self.xyz.copy()
        shifted[:, 8:, 2] += 1
        write_grid(alternate, shifted, shifted.shape[:2])
        with patch.object(fit_local, "training_case", wraps=fit_local.training_case) as cases:
            first = fit_local.train(self.path, self.exe, self.out)
            self.spec["reference"] = str(alternate)
            write_json(self.path, self.plan)
            second = fit_local.train(self.path, self.exe, self.work / "other.json")
        a, b = cases.call_args_list
        self.assertEqual(self.seeds[0].tobytes(), self.seeds[1].tobytes())
        self.assertEqual(a.args[3].tobytes(), b.args[3].tobytes())
        self.assertNotEqual(first.training_sha256, second.training_sha256)
        self.assertNotEqual(first.weights, second.weights)

    def test_invalid_plan(self):
        self.path.write_text('{"field_id": "M7", "field_id": "other"}', encoding="utf-8")
        with self.assertRaisesRegex(PreviewRefused, "duplicate manifest field"):
            fit_local.train(self.path, self.exe, self.out)
        for obj, key, value in [
            (self.plan, "field_id", "x/y"),
            (self.spec, "pitch_um", float("nan")),
            (self.spec, "pitch_um", True),
            (self.spec, "reference", "relative"),
            (self.crop, "row", False),
            (self.crop, "height", 24.0),
            (self.crop, "column", -1),
            (self.crop, "row", 45),
        ]:
            with self.subTest(key=key, value=value), patch.dict(obj, {key: value}):
                self.refuse("expected|invalid|absolute|outside")
        with patch.dict(self.plan, {"charts": [self.spec, dict(self.spec, pitch_um=2)]}):
            self.refuse("pitch changed")
        self.plan["charts"] += [dict(self.spec, specimen="B"), self.spec]
        self.refuse("contiguous")
        self.native.assert_not_called()

    def test_protect_inputs(self):
        alias = self.work / "alias"
        alias.symlink_to(self.volume, target_is_directory=True)
        for folder in (self.ref, self.volume / "0", alias):
            self.out = folder / "new.json"
            self.refuse("outside inputs")
        self.out = self.work / "bad.json"
        self.out.symlink_to(self.work / "absent")
        self.refuse("destination exists")
        self.out = self.work / "new.json"
        write_json(self.ref / "review.json", {})
        self.refuse("review-only")
        self.native.assert_not_called()

    def test_refused_growth(self):
        for self.fault in ("left", "missing", "changed"):
            with self.subTest(fault=self.fault):
                self.refuse("chart 1, crop 1 refused")
        self.native.side_effect = None
        self.native.return_value = subprocess.CompletedProcess([], 3, b"", b"bad volume")
        self.refuse("bad volume")

    def test_missing_chunk_aborts_entire_fit(self):
        self.spec["crops"] *= 2
        read = files.LocalM7.read

        def incomplete(sampler, index):
            if len(self.seeds) == 2:
                raise PreviewRefused("missing chunk")
            return read(sampler, index)

        with patch.object(files.LocalM7, "read", incomplete):
            self.refuse("chart 1, crop 2 refused. missing chunk")


if __name__ == "__main__":
    unittest.main()
