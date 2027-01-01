"""Offline checks for the local growth preview. Run with python -IB test_preview.py.

Every volume and surface in this file is generated from equations inside the test.
No scan data, existing segments, external executable or network connection is used.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vesuvius_edge import (
    PreviewRefused,
    certificate,
    files,
    local_guard,
    preview,
    refine,
)
from vesuvius_edge.__main__ import main as cli

SHAPE = (189, 193, 195)  # XYZ, deliberately different in every direction
CHUNKS = (50, 66, 64)  # on-disk ZYX


def grid(rows=24, known=5):
    r, c = np.indices((rows, known + 20))
    return np.stack((62 + 2 * c, 62 + 2 * r, 88 + 0 * r), axis=-1).astype("<f4")


def surface(x):
    return 88.0 + 0.002 * np.maximum(x - 76.0, 0.0) ** 2


def signal(x, y, z):
    primary = np.exp(-0.5 * ((z - surface(x)) / 1.8) ** 2)
    return 227.0 * primary + 0.05 * y


def sampler(p):
    return (signal(*np.moveaxis(p, -1, 0)) / 255.0).astype("<f4")


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class Geometry(unittest.TestCase):
    def test_constant_signal_warns_even_when_geometry_moves(self):
        x = grid()
        x[:, 5:, 2] += 0.003 * np.arange(1, 21, dtype=float) ** 2
        for value in (0.0, 0.39, 1.0):
            with self.subTest(value=value):
                q, report = refine(
                    x[:, :5],
                    x[:, 5:],
                    SHAPE,
                    lambda p, v=value: np.full(p.shape[:-1], v, dtype="<f4"),
                )
                self.assertGreater(float(abs(q - x[:, 5:]).max()), 0.0)
                self.assertEqual(report["unsupported_panel_rows"], [0])
                self.assertEqual(report["unsupported_seam_rows"], [0])
                self.assertTrue(report["review_required"])
                self.assertIn("without contour support", report["review_priority"])
                support = report["panels"][0]["contours"]
                self.assertTrue(support["no_contour_support"])
                self.assertEqual(support["total_links"], 940)
                self.assertEqual(support["reciprocal_links"], 0)
                self.assertEqual(support["usable_links"], 0)
                self.assertEqual(support["reciprocal_pairs"], 0)

    def test_double_layer_counts_links_once(self):
        x = grid()

        def double(p):
            z = p[..., 2]
            bands = [np.exp(-0.5 * ((z - height) / 1.6) ** 2) for height in (88.0, 104.0)]
            return np.maximum(*bands).astype("<f4")

        _, report = refine(x[:, :5], x[:, 5:], SHAPE, double)
        support = report["panels"][0]["contours"]
        self.assertEqual(support["reciprocal_pairs"], 4 * 940)
        self.assertEqual(support["reciprocal_links"], 940)
        self.assertEqual(support["usable_links"], 940)
        self.assertEqual(support["links_over_two_pairs"], 940)
        self.assertEqual((support["usable_seam_links"], support["seam_total"]), (24, 24))
        self.assertEqual(report["unsupported_panel_rows"], [])
        self.assertEqual(report["unsupported_seam_rows"], [])
        self.assertTrue(report["review_required"])
        self.assertIn("other layers", report["contour_scope"])

    def test_seam_support_is_distinct_from_panel_support(self):
        x = grid(31)

        def missing_seam(p):
            values = sampler(p)
            values[:, :9] = 0.0
            return values

        _, report = refine(x[:, :5], x[:, 5:], SHAPE, missing_seam)
        self.assertEqual(report["unsupported_panel_rows"], [])
        self.assertEqual(report["unsupported_seam_rows"], [0, 7])
        for row in report["panels"]:
            self.assertGreater(row["contours"]["usable_links"], 0)
            self.assertEqual(row["contours"]["usable_seam_links"], 0)

    def test_flat_sheet_and_single_seam(self):
        x = grid()
        p = x[:, 5:]
        x.flags.writeable = p.flags.writeable = False

        def profile(z):
            return np.exp(-0.5 * ((z[..., 2] - 88.0) / 1.6) ** 2).astype("<f4")

        q, d = refine(x[:, :5], p, SHAPE, profile)
        self.assertFalse(np.shares_memory(q, p))
        self.assertEqual(q.dtype, np.dtype("<f4"))
        np.testing.assert_allclose(q, p, rtol=0.0, atol=0.0002)
        self.assertEqual(d["certificate"]["triangles"], 23 * 24 * 4)
        self.assertEqual(d["certificate"]["boundary"], 2 * (23 + 24))
        self.assertTrue(certificate.verify(x[:, :5], q, d["certificate"]["axis"])[0])
        self.assertTrue(d["review_required"])
        self.assertFalse(d["rescue"])
        self.assertEqual(d["result_sha256"], sha(q))

    def test_bent_signal_and_blending(self):
        x = grid(49, 8)
        e = x[:, 3:8]
        p = x[:, 8:]
        before = sha(x)
        q, d = refine(e, p, SHAPE, sampler)
        self.assertEqual(sha(x), before)
        starts = [m["row"] for m in d["panels"]]
        self.assertEqual(starts, [0, 8, 17, 25])
        expected = surface(p[..., 0].astype(float))
        self.assertLess(
            float(np.mean(abs(q[..., 2] - expected))), float(np.mean(abs(p[..., 2] - expected)))
        )
        self.assertGreater(d["changed"], 0)
        self.assertLessEqual(d["max_move"], 24.0)
        self.assertEqual(d["certificate"]["triangles"], 48 * 24 * 4)
        self.assertLess(float(np.max(abs(np.diff(q[..., 2], axis=0)))), 0.25)
        self.assertTrue(certificate.verify(e, q, d["certificate"]["axis"])[0])

    def test_independent_uneven_overlap(self):
        # A varying height field makes disagreement between windows observable.
        h = 37
        x = grid(h, 8)
        edge, projected = x[:, 3:8], x[:, 8:]

        def curved(samples):
            xx, yy, zz = np.moveaxis(samples, -1, 0)
            center = surface(xx) + 1.2 * np.sin(0.16 * yy)
            return np.exp(-0.5 * ((zz - center) / 1.8) ** 2).astype("<f4")

        merged, log = refine(edge, projected, SHAPE, curved)
        starts = [0, 6, 13]
        self.assertEqual([p["row"] for p in log["panels"]], starts)
        pieces = [refine(edge[j : j + 24], projected[j : j + 24], SHAPE, curved)[0] for j in starts]
        self.assertGreater(float(abs(pieces[0][6:] - pieces[1][:18]).max()), 0.0001)
        for row in range(h):
            contributions = []
            weights = []
            for j, piece in zip(starts, pieces):
                offset = row - j
                if 0 <= offset < 24:
                    contributions.append(piece[offset].astype(float))
                    # Equivalent cosine taper evaluated separately per output row.
                    weights.append(0.5 - 0.5 * np.cos((offset + 0.5) * np.pi / 12.0))
            reference = np.average(contributions, axis=0, weights=weights).astype("<f4")
            np.testing.assert_allclose(merged[row], reference, rtol=0.0, atol=2e-5)

    def test_all_supported_window_sizes(self):
        for h in range(24, 513):
            starts = preview._blend_starts(h)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1], h - 24)
            self.assertTrue(all(1 <= b - a <= 12 for a, b in itertools.pairwise(starts)))

    def test_bad_projection_requires_opt_in(self):
        x = grid()
        p = x[:, 5:].copy()
        p[7, 9] = p[7, 8]
        before = sha(p)
        with self.assertRaisesRegex(PreviewRefused, "folded|degenerate"):
            refine(x[:, :5], p, SHAPE, sampler)
        q, report = refine(x[:, :5], p, SHAPE, sampler, rescue=True)
        self.assertEqual(sha(p), before)
        self.assertTrue(report["review_required"] and report["rescue"])
        self.assertTrue(certificate.verify(x[:, :5], q, report["certificate"]["axis"])[0])
        self.assertTrue(local_guard.valid(local_guard.features(x[:, :5], q)))
        self.assertFalse(certificate.verify(x[:, :5], p, report["certificate"]["axis"])[0])

    def test_span_warning(self):
        x = grid()
        p = x[:, 5:].copy()
        p[7, 9] = p[7, 8]
        p[23, 19, 0] = 18.0
        q, info = refine(x[:, :5], p, SHAPE, sampler, rescue=True)
        self.assertTrue(info["large_motion"] and info["review_required"])
        self.assertAlmostEqual(info["extension_span"], 40.0)
        distance = np.linalg.norm(q.astype(float) - p, axis=-1)
        self.assertEqual(info["largest_move_index"], [23, 19])
        self.assertEqual(info["moves_over_span"], int((distance > 40.0).sum()))
        self.assertEqual(info["max_move_by_step"], distance.max(axis=0).tolist())

    def test_ordinary_movement(self):
        x = grid()
        _, info = refine(x[:, :5], x[:, 5:], SHAPE, sampler)
        self.assertFalse(info["large_motion"])
        self.assertFalse(info["rescue"])
        self.assertEqual(info["moves_over_span"], 0)
        self.assertEqual(info["moves_over_span_details"], [])
        self.assertTrue(info["review_required"])

    def test_wrapped_annulus_fails_global_check(self):
        # Twenty-four angular steps complete more than one revolution. Every
        # individual quad passes the local test, but the strip covers itself.
        r, c = np.indices((24, 25))
        theta = c * (2.0 * np.pi / 19.0)
        x = np.stack(
            (95.0 + (12.0 + r) * np.cos(theta), 97.0 + (12.0 + r) * np.sin(theta), 88.0 + 0 * r), -1
        ).astype("<f4")
        self.assertTrue(local_guard.valid(local_guard.features(x[:, :5], x[:, 5:])))
        self.assertFalse(certificate.certify(x[:, :5], x[:, 5:])[0])

    def test_invalid_inputs_never_sample(self):
        x = grid()
        e, p = x[:, :5], x[:, 5:]

        def never(points):
            self.fail("attempted to sample an invalid projection")

        for a, b, s in [
            (e[:-1], p[:-1], SHAPE),
            (e, p[:, :19], SHAPE),
            (e, np.ma.array(p), SHAPE),
            (e.astype(float), p, SHAPE),
            (e, p, (1, 1, 1)),
            (e, p, (89, 91, 92.0)),
            (e * 0, p, SHAPE),
        ]:
            with self.assertRaises(PreviewRefused):
                refine(a, b, s, never, rescue=True)
        for v in (np.nan, np.inf, -1.0, SHAPE[0]):
            invalid = p.copy()
            invalid[2, 3, 0] = v
            with self.assertRaises(PreviewRefused):
                refine(e, invalid, SHAPE, never, rescue=True)

    def test_invalid_probabilities(self):
        x = grid()
        for value in (np.nan, 1.001, -0.1):
            with self.assertRaises(PreviewRefused):
                refine(
                    x[:, :5],
                    x[:, 5:],
                    SHAPE,
                    lambda p, v=value: np.full(p.shape[:-1], v, dtype="<f4"),
                )
        with self.assertRaises(PreviewRefused):
            refine(x[:, :5], x[:, 5:], SHAPE, lambda p: sampler(p)[..., :111])

    def test_interpolation_stencil_and_zyx(self):
        k, j, i = np.indices((5, 6, 7))
        cube = (17 * k + 8 * j + 3 * i).astype("u1")
        xyz = np.array([[5.25, 4.125, 3.75], [0.5, 0.75, 1.5]])
        lo = np.array([33, 46, 99])
        actual = preview.sample_brick(xyz + lo, lo, cube)
        expected = (xyz @ np.array([3.0, 8.0, 17.0])) / 255.0
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=4e-8)
        for dz, dy, dx in itertools.product((0, 1), repeat=3):
            mask = np.ones_like(cube, dtype=bool)
            mask[3 + dz, 4 + dy, 5 + dx] = False
            with self.assertRaisesRegex(PreviewRefused, "support"):
                preview.sample_brick(xyz + lo, lo, cube, mask)
        for v in ([6.0, 1.0, 1.0], [-0.01, 2.0, 1.0], [1.0, 2.0, 4.0]):
            with self.assertRaisesRegex(PreviewRefused, "sampling region"):
                preview.sample_brick(np.asarray([v]) + lo, lo, cube)


def make_volume(path):
    level = path / "0"
    level.mkdir(parents=True)
    write_json(path / ".zgroup", {"zarr_format": 2})
    write_json(
        level / ".zarray",
        {
            "zarr_format": 2,
            "shape": SHAPE[::-1],
            "chunks": CHUNKS,
            "order": "C",
            "dtype": "|u1",
            "compressor": None,
            "filters": None,
            "fill_value": 0,
            "dimension_separator": "/",
        },
    )
    spans = [range((n + c - 1) // c) for n, c in zip(SHAPE[::-1], CHUNKS)]
    for index in itertools.product(*spans):
        bounds = [slice(i * c, (i + 1) * c) for i, c in zip(index, CHUNKS)]
        z, y, x = np.ogrid[tuple(bounds)]
        pixels = np.rint(signal(x, y, z)).astype("u1")
        pixels[(z >= SHAPE[2]) | (y >= SHAPE[1]) | (x >= SHAPE[0])] = 0
        block = level.joinpath(*map(str, index))
        block.parent.mkdir(parents=True, exist_ok=True)
        pixels.tofile(block)


def in_file_order(x, side):
    # Independent inverse from each physical edge, unrelated to files.orient.
    return {
        "left": x[:, ::-1],
        "right": x,
        "up": x[:, ::-1].transpose(1, 0, 2),
        "down": x.transpose(1, 0, 2),
    }[side].copy()


def write_grid(path, xyz, dimensions):
    path.mkdir()
    for i, channel in enumerate("xyz"):
        tifffile.imwrite(
            path / (channel + ".tif"), xyz[..., i], metadata=None, photometric="minisblack"
        )
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "scale": [0.25, 0.5],
        "name": path.stem,
        "uuid": path.stem,
        "height": dimensions[0],
        "width": dimensions[1],
    }
    write_json(path / "meta.json", meta)


def read_grid(path):
    return np.stack([tifffile.imread(path / (c + ".tif")) for c in "xyz"], axis=-1)


def manifest(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="edge-tests-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.volume = cls.root / "aligned.zarr"
        make_volume(cls.volume)
        cls.snapshot = manifest(cls.volume)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.new = self.work / "review.tifxyz"
        self.old = self.work / "old.tifxyz"
        self.grown = self.work / "grown.tifxyz"
        self.report = self.work / "grow.json"

    def prepare(self, side="right", inherit=True):
        g = grid(rows=31, known=8)
        x = in_file_order(g, side)
        old = in_file_order(g[:, :8], side)
        before, after = old.shape[:2], x.shape[:2]
        write_grid(self.old, old, before)
        write_grid(self.grown, x, before if inherit else after)
        step = {
            "side": side,
            "round": 1,
            "lines": 31,
            "added": 620,
            "rejected_vertices": 0,
            "steps_without_normal": 0,
        }
        t = {
            "input": str(self.old),
            "output": str(self.grown),
            "normals_volume": str(self.volume),
            "walk_mode": "projection",
            "integrator": "midpoint",
            "normal_step": 0,
            "rounds": 1,
            "cells": 20,
            "grid_before": before,
            "grid_after": after,
            "added": 620,
            "rejected_vertices": 0,
            "steps": [step],
        }
        write_json(self.report, t)
        return t

    def execute(self):
        return files.run(self.old, self.grown, self.volume, self.report, self.new)

    def refuse(self):
        before = manifest(self.work)
        with self.assertRaises((PreviewRefused, ValueError, OSError)):
            self.execute()
        self.assertFalse(self.new.exists())
        self.assertEqual(manifest(self.work), before)
        self.assertEqual(list(self.work.glob(".preview-*")), [])

    def roundtrip(self, side, inherit):
        self.prepare(side, inherit)
        before = manifest(self.work)
        info = self.execute()
        for name, value in before.items():
            self.assertEqual(hashlib.sha256((self.work / name).read_bytes()).hexdigest(), value)
        self.assertEqual(manifest(self.volume), self.snapshot)
        self.assertEqual(
            {f.name for f in self.new.iterdir()},
            {"meta.json", "review.json", "x.tif", "y.tif", "z.tif"},
        )
        raw = read_grid(self.new)
        original = read_grid(self.old)
        native = read_grid(self.grown)
        old_part = {"left": raw[:, 20:], "right": raw[:, :-20], "down": raw[:-20], "up": raw[20:]}[
            side
        ]
        self.assertEqual(old_part.tobytes(), original.tobytes())
        self.assertEqual(raw.dtype, np.dtype("<f4"))
        self.assertEqual(info["side"], side)
        self.assertEqual(info["saved_sha256"], sha(raw))
        self.assertEqual(info["native_sha256"], sha(native))
        self.assertEqual(info["source_sha256"], sha(original))
        self.assertEqual(info["changed"], int(np.any(raw != native, axis=-1).sum()))
        self.assertGreater(info["changed"], 0)
        self.assertGreater(info["block_count"], 1)
        self.assertEqual(info["review_required"], True)
        field = "width" if side in ("left", "right") else "height"
        self.assertEqual(info["inherited_grid_fields"], [field] if inherit else [])
        self.assertEqual(info["grid_before"], list(original.shape[:2]))
        self.assertEqual(info["grid_after"], list(raw.shape[:2]))
        self.assertEqual(info, json.loads((self.new / "review.json").read_bytes()))
        self.assertNotIn(str(self.root), json.dumps(info))
        meta = json.loads((self.new / "meta.json").read_bytes())
        self.assertEqual([meta["height"], meta["width"]], list(raw.shape[:2]))
        self.assertEqual(meta["scale"], [0.25, 0.5])
        self.assertEqual(meta["name"], "review")
        self.assertEqual(meta["uuid"], "review")
        self.assertEqual(meta["bbox"], [raw.min((0, 1)).tolist(), raw.max((0, 1)).tolist()])
        # Reconstruct independently, in canonical growth order, from the actual
        # quantized data on disk. A wrong side can preserve shape but flip the data.
        g = grid(31, 8)
        direct, _ = refine(g[:, 3:8], g[:, 8:], SHAPE, files.LocalM7(self.volume))
        g[:, 8:] = direct
        self.assertEqual(raw.tobytes(), in_file_order(g, side).tobytes())
        after = manifest(self.work)
        with self.assertRaises(PreviewRefused):
            self.execute()
        self.assertEqual(manifest(self.work), after)

    def test_right(self):
        self.roundtrip("right", True)

    def test_up(self):
        self.roundtrip("up", True)

    def test_left(self):
        self.roundtrip("left", False)

    def test_down(self):
        self.roundtrip("down", False)

    def check_flagged_positions(self, side):
        self.prepare(side)
        g = grid(31, 8)
        g[29, 8 + 16, 0] = 15.0
        g[30, 8 + 19, 0] = 18.0
        projected = in_file_order(g, side)
        for i, channel in enumerate("xyz"):
            tifffile.imwrite(self.grown / (channel + ".tif"), projected[..., i], metadata=None)
        before = manifest(self.work)
        report = files.run(self.old, self.grown, self.volume, self.report, self.new, rescue=True)
        self.assertEqual(json.loads((self.new / "review.json").read_bytes()), report)
        for name, value in before.items():
            self.assertEqual(hashlib.sha256((self.work / name).read_bytes()).hexdigest(), value)
        distances = np.linalg.norm(read_grid(self.new).astype(float) - projected, axis=-1)
        flags = report["moves_over_span_details"]
        self.assertGreaterEqual(len(flags), 2)
        self.assertEqual(len(flags), report["moves_over_span"])
        expected = np.argwhere(distances > report["extension_span"])
        self.assertEqual(sorted(m["saved_tiff_index"] for m in flags), expected.tolist())
        self.assertEqual(
            report["largest_move_saved_tiff_index"],
            list(np.unravel_index(distances.argmax(), distances.shape)),
        )
        self.assertTrue(report["rescue"] and report["large_motion"])
        self.assertTrue(all("contours" in row for row in report["panels"]))
        indices = [m["growth_index"] for m in flags]
        self.assertEqual(indices, sorted(indices, key=lambda pair: pair[::-1]))
        for move in flags:
            i, j = move["growth_index"]
            r, c = move["saved_tiff_index"]
            np.testing.assert_array_equal(projected[r, c], g[i, 8 + j])
            self.assertAlmostEqual(move["distance"], float(distances[r, c]))

    def test_right_saved_flags(self):
        self.check_flagged_positions("right")

    def test_left_saved_flags(self):
        self.check_flagged_positions("left")

    def test_down_saved_flags(self):
        self.check_flagged_positions("down")

    def test_up_saved_flags(self):
        self.check_flagged_positions("up")

    def test_read_across_every_chunk_boundary(self):
        # Nonzero starts, asymmetric box, a partial last chunk on every axis.
        data = files.LocalM7(self.volume)
        for low, high in (([61, 61, 46], [70, 72, 56]), ([125, 129, 148], SHAPE)):
            block = data.brick(np.array(low), np.array(high))
            z, y, x = np.ogrid[tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1]))]
            np.testing.assert_array_equal(block, np.rint(signal(x, y, z)).astype("u1"))
        with self.assertRaises(PreviewRefused):
            data.brick(np.array([1, 1, 1]), np.array([192, 192, 192]))

    def test_bad_growth_reports(self):
        t = self.prepare()
        for field, value in (
            ("normal_step", 1),
            ("cells", 19),
            ("grid_before", [31, 9]),
            ("grid_after", [31, 27]),
            ("steps", []),
            ("rounds", 2),
            ("walk_mode", "other"),
            ("integrator", "other"),
            ("input", str(self.grown)),
            ("added", 619),
        ):
            with self.subTest(field=field):
                write_json(self.report, {**t, field: value})
                self.refuse()
        for field, value in (
            ("side", "both"),
            ("lines", 1),
            ("rejected_vertices", 1),
            ("steps_without_normal", 1),
            ("skipped", "incomplete"),
            ("added", 619),
        ):
            with self.subTest(step=field):
                step = {**t["steps"][0], field: value}
                write_json(self.report, {**t, "steps": [step]})
                self.refuse()

    def test_accept_native_round_trip_of_nonbinary_scale(self):
        self.prepare()
        source_scale = [1 / 3, 0.1]
        stored_scale = np.array(source_scale, dtype="<f4").tolist()
        self.assertNotEqual(source_scale, stored_scale)
        for directory, scale in ((self.old, source_scale), (self.grown, stored_scale)):
            f = directory / "meta.json"
            write_json(f, {**json.loads(f.read_bytes()), "scale": scale})
        info = self.execute()
        self.assertTrue(info["scale_rounded"])
        self.assertEqual(json.loads((self.new / "meta.json").read_bytes())["scale"], stored_scale)

    def test_reject_one_float32_step_scale_difference(self):
        self.prepare()
        f = self.grown / "meta.json"
        different = float(np.nextafter(np.float32(0.25), np.float32(1)))
        write_json(f, {**json.loads(f.read_bytes()), "scale": [different, 0.5]})
        self.refuse()

    def test_reject_unrepresentable_identical_scales(self):
        self.prepare()
        for value in (1e-80, 1e48, float("inf"), float("nan"), 0.0, False):
            with self.subTest(value=value):
                for folder in (self.old, self.grown):
                    f = folder / "meta.json"
                    write_json(f, {**json.loads(f.read_bytes()), "scale": [value, 0.5]})
                self.refuse()

    def test_grid_failures(self):
        self.prepare()
        path = self.grown / "meta.json"
        meta = json.loads(path.read_bytes())
        for field, value in (
            ("scale", [0.25, 1.0]),
            ("width", 24),
            ("height", 0),
            ("format", "other"),
        ):
            write_json(path, {**meta, field: value})
            self.refuse()
        write_json(path, meta)
        extra = self.grown / "confidence.tif"
        extra.touch()
        self.refuse()
        extra.unlink()
        channel = self.grown / "x.tif"
        x = tifffile.imread(channel)
        for value in (x[1, 2] + 1.0, np.nan, -1.0):
            a = x.copy()
            a[1, 2] = value
            tifffile.imwrite(channel, a)
            self.refuse()
        tifffile.imwrite(channel, x.astype("<f8"))
        self.refuse()

    def test_missing_truncated_and_changed_blocks(self):
        self.prepare()
        target = self.volume / "0" / "1" / "1" / "1"
        b = target.read_bytes()
        reader = files.LocalM7(self.volume)
        reader.read((1, 1, 1))
        try:
            target.unlink()
            self.refuse()
            target.write_bytes(b[:-1])
            self.refuse()
            target.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
            with self.assertRaises(PreviewRefused):
                reader.read((1, 1, 1))
        finally:
            target.write_bytes(b)

    def test_no_output_inside_sources(self):
        self.prepare()
        for root in (self.old, self.grown, self.volume):
            self.new = root / "nested.tifxyz"
            self.refuse()
        self.assertEqual(manifest(self.volume), self.snapshot)

    def test_no_output_inside_alias(self):
        self.prepare()
        alias = self.work / "also-volume"
        alias.mkdir()
        (alias / "child").mkdir()
        self.new = alias / "child" / "nested.tifxyz"
        samefile = Path.samefile

        def same(a, b):
            return (a == alias and b == self.volume) or samefile(a, b)

        with patch.object(Path, "samefile", same):
            self.refuse()

    def test_refuse_review_only_sources(self):
        self.prepare()
        for root in (self.old, self.grown):
            note = root / "review.json"
            write_json(note, {"review_required": True})
            self.refuse()
            note.unlink()

    def test_publish_failure_removes_only_own_files(self):
        self.prepare()
        link = os.link

        def fail(src, dst):
            if Path(dst).name == "review.json":
                raise OSError("mock late filesystem failure")
            return link(src, dst)

        with patch.object(files.os, "link", side_effect=fail):
            self.refuse()

    def test_compressed_and_dot_layout(self):
        try:
            from numcodecs import Blosc, blosc
        except ImportError:
            self.skipTest("numcodecs needed for optional compressed test")
        old = blosc.set_nthreads(1)
        self.addCleanup(blosc.set_nthreads, old)
        folder = self.work / "compressed"
        level = folder / "0"
        level.mkdir(parents=True)
        write_json(folder / ".zgroup", {"zarr_format": 2})
        codec = Blosc(cname="zstd", clevel=1, shuffle=1)
        write_json(
            level / ".zarray",
            {
                "shape": [17, 18, 19],
                "chunks": [17, 18, 19],
                "zarr_format": 2,
                "dtype": "|u1",
                "order": "C",
                "filters": None,
                "fill_value": 0,
                "compressor": codec.get_config(),
            },
        )
        block = np.arange(17 * 18 * 19, dtype="u1").reshape(17, 18, 19)
        obj = level / "0.0.0"
        data = codec.encode(block)
        obj.write_bytes(data)
        np.testing.assert_array_equal(files.LocalM7(folder).read((0, 0, 0)), block)
        obj.write_bytes(data[:-1])
        with self.assertRaises(PreviewRefused):
            files.LocalM7(folder).read((0, 0, 0))

    def test_command_exit(self):
        self.prepare("up")
        opts = [
            "vesuvius_edge",
            "--edge",
            str(self.old),
            "--projection",
            str(self.grown),
            "--volume",
            str(self.volume),
            "--growth-report",
            str(self.report),
            "--output",
            str(self.new),
        ]
        with patch.object(sys, "argv", opts):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                cli()
                saved = manifest(self.new)
                with self.assertRaises(SystemExit) as exc:
                    cli()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("Review required", out.getvalue())
            self.assertIn("Preview refused", err.getvalue())
            self.assertEqual(manifest(self.new), saved)

    def test_command_flags_no_support(self):
        self.prepare("left")
        opts = [
            "vesuvius_edge",
            "--edge",
            str(self.old),
            "--projection",
            str(self.grown),
            "--volume",
            str(self.volume),
            "--growth-report",
            str(self.report),
            "--output",
            str(self.new),
        ]

        def blank(reader, positions):
            return np.zeros(positions.shape[:-1], dtype="<f4")

        out = io.StringIO()
        with (
            patch.object(sys, "argv", opts),
            patch.object(files.LocalM7, "__call__", blank),
            redirect_stdout(out),
        ):
            cli()
        warning = out.getvalue()
        self.assertIn("No contour support", warning)
        self.assertIn("No usable matches across the seam", warning)
        self.assertIn("Check sheet identity", warning)
        self.assertIn("zero-based TIFF", warning)
        self.assertIn("[0, 7]", warning)


if __name__ == "__main__":
    unittest.main()
