"""Compare two already-built programs on a temporary, uncompressed Zarr v2 array."""

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def fixture(root):
    array = root / "prediction"
    array.mkdir()
    shape = [96, 40, 40]
    meta = dict(
        zarr_format=2, shape=shape, chunks=shape, dtype="|u1",
        compressor=None, fill_value=0, order="C", filters=None,
    )
    (array / ".zarray").write_text(json.dumps(meta))
    # A bright slab centered at z = 49.5. The seed lies in darkness at z = 46.
    block = bytearray(96 * 40 * 40)
    block[48 * 1600 : 52 * 1600] = b"\xff" * (4 * 1600)
    (array / "0.0.0").write_bytes(block)
    seed = root / "seed.f32"
    seed.write_bytes(b"".join(struct.pack("<fff", c + 3, r + 3, 46)
                              for r in range(33) for c in range(33)))
    return array, seed


def run(program, array, seed, prefix):
    args = [program, array, seed, "33", "10", "1", prefix]
    counters = json.loads(subprocess.check_output(args))
    xyz, shifts, receipt = [prefix.with_suffix(s).read_bytes()
                             for s in (".xyz.f32", ".shifts.f32", ".json")]
    if len(xyz) != 33**2 * 12 or len(shifts) != 33**2 * 4:
        raise ValueError("incorrect output grid size")
    if counters["disk_completed"] < 1:
        raise ValueError("no local chunk read")
    if "elapsed_seconds" in json.loads(receipt)["report"]:
        raise ValueError("timing leaked into receipt")
    for i in (0, 32, 32 * 33, 33**2 - 1):
        x, y, z = struct.unpack_from("<fff", xyz, 12 * i)
        if (x, y, z) != (i % 33 + 3, i // 33 + 3, 46) or struct.unpack_from("<f", shifts, 4 * i)[0]:
            raise ValueError("pinned corner changed")
    center = 16 * 33 + 16
    _, _, z = struct.unpack_from("<fff", xyz, 12 * center)
    shift = struct.unpack_from("<f", shifts, 4 * center)[0]
    if not (48 <= z <= 51 and abs(abs(shift) - (z - 46)) < 1e-4):
        raise ValueError("center failed to reach the bright slab")
    return xyz, shifts, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default", type=Path)
    parser.add_argument("compact", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        array, seed = fixture(root)
        baseline = run(args.default.resolve(), array, seed, root / "baseline")
        candidate = run(args.compact.resolve(), array, seed, root / "candidate")
        if baseline != candidate:
            raise ValueError("XYZ, shift or deterministic report mismatch")
        print("PASS 33x33 synthetic slab, real Zarr reads, four pins, center, all three files identical")
