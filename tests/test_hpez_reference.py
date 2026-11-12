"""Adapter contracts with a transparent fake CLI, not performance measurements."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import hpez_reference as ref
from trajectory_codec import container
from trajectory_codec.mesh.mesh_archive import MeshRecord


def fixture():
    clock = np.array([0.0, 0.1, 0.4, 0.8, 1.0], np.float64)
    seed = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    x = seed[:, None] + np.stack([clock * 0.03, clock**2 * 0.02, clock * 0.01], axis=1)[
        None
    ].astype(np.float32)
    return x, clock, np.array([[0, 1, 2], [0, 2, 3]], np.uint32)


class TransparentAuthor:
    """Store raw test values; decode sees only the serialized stream and dims."""

    def __init__(self):
        self.calls = []

    def __call__(self, command, directory, budget, file_limit):
        args = list(map(str, command))
        self.calls.append(args)
        self.assert_layout = next(a for a in args if a in ("-2", "-3"))
        count = int(self.assert_layout[1:])
        at = args.index(self.assert_layout)
        dims = [int(v) for v in args[at + 1 : at + 1 + count]]
        stream = Path(args[args.index("-z") + 1])
        if "-i" in args:
            data = Path(args[args.index("-i") + 1]).read_bytes()
            if len(data) != math.prod(dims) * 4:
                raise AssertionError("Fastest-first author dimensions do not match data")
            if args[-4:] != ["-q", "4", "-T", "CR"]:
                raise AssertionError("Full paper configuration and CR target required")
            stream.write_bytes(b"TESTONLY" + data)
        else:
            if (directory / "input.f32").exists():
                raise AssertionError("Decoder must not have the original source file")
            data = stream.read_bytes()
            if not data.startswith(b"TESTONLY"):
                raise AssertionError("Decoder did not receive the serialized author stream")
            if len(data) - 8 != math.prod(dims) * 4:
                raise AssertionError("Decode dimensions must come from archive layout")
            Path(args[args.index("-o") + 1]).write_bytes(data[8:])
        return 0.001


class HpezReferenceContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hpez tests with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / "author qoz"
        self.binary.write_bytes(b"transparent fixture only\n")
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()

    def encode(self, layout="planes-nt", runner=None, **kwargs):
        runner = runner or TransparentAuthor()
        with patch.object(ref, "_run", side_effect=runner):
            return ref.encode_candidate(
                self.x, self.clock, self.faces, 0.005, binary=self.binary, layout=layout, **kwargs
            )

    def test_complete_archive_roundtrips_all_layouts_without_original_source(self):
        for layout in ref.LAYOUTS:
            with self.subTest(layout=layout):
                cli = TransparentAuthor()
                blob, row = self.encode(layout, runner=cli)
                with patch.object(ref, "_run", side_effect=cli):
                    restored = ref.decode_archive(blob, binary=self.binary)
                np.testing.assert_array_equal(restored.positions, self.x)
                np.testing.assert_array_equal(restored.times, self.clock)
                np.testing.assert_array_equal(restored.triangles, self.faces)
                self.assertEqual(row["complete_bytes"], len(blob))
                self.assertEqual(
                    row["raw_geometry_bytes"], self.x.nbytes + self.clock.nbytes + self.faces.nbytes
                )
                self.assertEqual(row["visible_samples"], 20)
                self.assertTrue(row["audit_passed"] and row["full_coverage"])
                self.assertEqual(row["options"]["tuning_target"], "CR")
                self.assertFalse(row["normal_metrics"]["self_intersections_certified"])
                a, m = container.unpack(blob)
                self.assertEqual(m["scalar_tolerance"], math.nextafter(0.005 / math.sqrt(3), 0))
                self.assertEqual(
                    len([k for k in a if k.startswith("stream")]), 1 if layout == "joint-dnt" else 3
                )
                top, tm = container.unpack(a["topology"].tobytes())
                np.testing.assert_array_equal(top["triangles"], self.faces)
                self.assertEqual(tm, dict(schema=1, vertices=4))

    def test_author_dimensions_are_fastest_first_for_each_axis_layout(self):
        for layout, flag, dims in (
            ("planes-nt", "-2", [5, 4]),
            ("planes-tn", "-2", [4, 5]),
            ("joint-dnt", "-3", [5, 4, 3]),
        ):
            cli = TransparentAuthor()
            self.encode(layout, runner=cli)
            for args in cli.calls:
                at = args.index(flag)
                self.assertEqual(args[at + 1 : at + 1 + len(dims)], list(map(str, dims)))
            self.assertEqual(len(cli.calls), 2 if layout == "joint-dnt" else 6)

    def test_invalid_source_and_work_limits_reject_before_author_launch(self):
        cases = [
            dict(X=self.x.astype(np.float64)),
            dict(epsilon=0),
            dict(times=self.clock.astype(np.float32)),
            dict(layout="unknown"),
            dict(max_work_bytes=1 << 20),
            dict(triangles=np.array([[0, 0, 1]], np.uint32)),
            dict(author_commit="not-a-commit"),
        ]
        nan = self.x.copy()
        nan[0, 0, 0] = np.nan
        cases.append(dict(X=nan))
        with patch.object(ref, "_run", side_effect=AssertionError("author must not run")):
            for changed in cases:
                args = dict(
                    X=self.x,
                    times=self.clock,
                    triangles=self.faces,
                    epsilon=0.005,
                    binary=self.binary,
                    layout="planes-nt",
                )
                args.update(changed)
                with self.subTest(changed=list(changed)), self.assertRaises(
                    (ValueError, MemoryError)
                ):
                    ref.encode_candidate(**args)

    def test_decoder_binary_identity_and_outer_layout_checked_before_author(self):
        blob, _ = self.encode()
        self.binary.write_bytes(b"changed binary\n")
        with patch.object(ref, "_run", side_effect=AssertionError("author must not run")):
            with self.assertRaisesRegex(ValueError, "binary differs"):
                ref.decode_archive(blob, binary=self.binary)
        arrays, metadata = container.unpack(blob)
        for changed in [
            dict(shape=[8193, 5, 3]),
            dict(quality_level=3),
            dict(tuning_target="PSNR"),
            dict(epsilon=True),
            dict(layout="unknown"),
        ]:
            bad = container.pack(arrays, dict(metadata, **changed), compression="none")
            with self.subTest(changed=changed), patch.object(
                ref, "_run", side_effect=AssertionError("author must not run")
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)
        compressed = container.pack(arrays, metadata, compression="zstd")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            ref.decode_archive(compressed, binary=self.binary)

    def test_fresh_float32_euclidean_audit_rejects_a_bad_decoder(self):
        original = ref._decode

        def shifted(*args, **kwargs):
            d = original(*args, **kwargs)
            return MeshRecord(d.positions + 0.01, d.times, d.triangles, d.metadata)

        with patch.object(ref, "_decode", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "Euclidean error"):
                self.encode()

    def test_wrong_decoder_size_and_nonfinite_values_are_not_accepted(self):
        cli = TransparentAuthor()

        def bad_size(command, directory, budget, file_limit):
            cli(command, directory, budget, file_limit)
            args = list(map(str, command))
            if "-o" in args:
                Path(args[args.index("-o") + 1]).write_bytes(b"")

        with self.assertRaisesRegex(ValueError, "wrong output size"):
            self.encode(runner=bad_size)

        def bad_finite(command, directory, budget, file_limit):
            cli(command, directory, budget, file_limit)
            args = list(map(str, command))
            if "-o" in args:
                target = Path(args[args.index("-o") + 1])
                a = np.fromfile(target, np.float32)
                a[0] = np.nan
                a.tofile(target)

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.encode(runner=bad_finite)

    def test_no_native_fallback_after_author_failure_or_deadline(self):
        for failure in (RuntimeError("author failed"), TimeoutError("deadline")):
            with self.subTest(failure=type(failure).__name__):
                with self.assertRaises(type(failure)):
                    self.encode(runner=lambda *a: (_ for _ in ()).throw(failure))
        with self.assertRaisesRegex(TimeoutError, "budget"):
            self.encode(wall_seconds=1e-15)

    def test_stream_descriptors_cannot_hide_other_arrays_or_oversized_outputs(self):
        blob, _ = self.encode()
        arrays, metadata = container.unpack(blob)
        bad = container.pack(
            dict(arrays, unexpected=np.zeros(1, np.uint8)), metadata, compression="none"
        )
        with patch.object(ref, "_run", side_effect=AssertionError("author must not run")):
            with self.assertRaisesRegex(ValueError, "descriptors"):
                ref.decode_archive(bad, binary=self.binary)
        _, size, checksum = container.PREFIX.unpack_from(blob)
        header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
        header["raw_bytes"] = 1 << 30
        raw = json.dumps(header).encode()
        wrong = (
            container.PREFIX.pack(container.MAGIC, len(raw), checksum)
            + raw
            + blob[container.PREFIX.size + size :]
        )
        with patch.object(ref, "_run", side_effect=AssertionError("author must not run")):
            with self.assertRaises((ValueError, MemoryError)):
                ref.decode_archive(wrong, binary=self.binary)


if __name__ == "__main__":
    unittest.main()
