"""MDZ transport contracts using a transparent fake, never benchmark results."""

from __future__ import annotations
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from trajectory_codec.author import reference_mdz as ref
from trajectory_codec import container
from trajectory_codec.mesh.mesh_archive import MeshRecord


def fixture():
    clock = np.array([0.0, 0.1, 0.4, 0.8, 1.0], np.float64)
    seed = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    motion = np.stack([clock * 0.03, clock**2 * 0.02, clock * 0.01], axis=1).astype(np.float32)
    return seed[:, None] + motion[None], clock, np.array([[0, 1, 2], [0, 2, 3]], np.uint32)


class TransparentAuthor:
    """Test-only raw transport; a fresh decode receives neither source nor dims."""

    def __init__(self):
        self.calls = []
        self.planes = []

    def __call__(self, command, directory, budget, file_limit):
        args = list(map(str, command))
        self.calls.append(args)
        if args[1] == "encode":
            self.assert_encode(args, directory)
        elif args[1] == "decode":
            if len(args) != 4 or (directory / "input.f32").exists():
                raise AssertionError("Independent decoding must only receive stream/output paths")
            raw = Path(args[2]).read_bytes()
            if not raw.startswith(b"TESTONLY"):
                raise AssertionError("Decoder did not receive the serialized native transport")
            t, n = struct.unpack("<QQ", raw[8:24])
            if len(raw) - 24 != t * n * 4:
                raise AssertionError("Transport must contain its own dimensions")
            Path(args[3]).write_bytes(raw[24:])
        else:
            raise AssertionError("Unknown transport action")
        return 0.001

    def assert_encode(self, args, directory):
        if len(args) != 9 or args[-1] != "-1":
            raise AssertionError("Frozen authored adaptive method is required")
        t, n = map(int, args[4:6])
        raw = Path(args[2]).read_bytes()
        if len(raw) != t * n * 4:
            raise AssertionError("Native MDZ dimensions must match frame-major scalar plane")
        if float(args[6]) != math.nextafter(0.005 / math.sqrt(3), 0):
            raise AssertionError("All three scalar planes require a conservative XYZ bound")
        self.planes.append(np.frombuffer(raw, np.float32).reshape(t, n).copy())
        Path(args[3]).write_bytes(b"TESTONLY" + struct.pack("<QQ", t, n) + raw)


class MdzReferenceContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mdz tests with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / "author transport"
        self.binary.write_bytes(b"transparent test fixture only\n")
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()

    def encode(self, profile="adp-batch10", runner=None, **kwargs):
        with patch.object(ref, "_run", side_effect=runner or TransparentAuthor()):
            return ref.encode_candidate(
                self.x, self.clock, self.faces, 0.005, binary=self.binary, profile=profile, **kwargs
            )

    def test_complete_archives_roundtrip_both_profiles_without_source(self):
        self.assertEqual(tuple(ref.PROFILES), ("adp-batch10", "adp-full"))
        for profile, batch in ref.PROFILES.items():
            with self.subTest(profile=profile):
                cli = TransparentAuthor()
                blob, row = self.encode(profile, cli)
                with patch.object(ref, "_run", side_effect=cli):
                    restored = ref.decode_archive(blob, binary=self.binary)
                np.testing.assert_array_equal(restored.positions, self.x)
                np.testing.assert_array_equal(restored.times, self.clock)
                np.testing.assert_array_equal(restored.triangles, self.faces)
                for axis, plane in enumerate(cli.planes):
                    np.testing.assert_array_equal(plane, self.x[:, :, axis].T)
                self.assertEqual(len(cli.calls), 9)
                for args in cli.calls:
                    if args[1] == "encode":
                        self.assertEqual(args[4:6], ["5", "4"])
                        self.assertEqual(args[-2:], [str(batch), "-1"])
                self.assertEqual(row["complete_bytes"], len(blob))
                self.assertEqual(
                    row["raw_geometry_bytes"], self.x.nbytes + self.clock.nbytes + self.faces.nbytes
                )
                self.assertTrue(row["audit_passed"] and row["full_coverage"])
                self.assertEqual(row["visible_samples"], 20)
                arrays, metadata = container.unpack(blob)
                self.assertEqual(
                    set(arrays), {"times", "topology", "stream0", "stream1", "stream2"}
                )
                self.assertEqual(metadata["batch_size"], batch)
                self.assertEqual(metadata["author_commit"], ref.AUTHOR_COMMIT)
                self.assertEqual(
                    metadata["scalar_tolerance"], math.nextafter(0.005 / math.sqrt(3), 0)
                )
                self.assertEqual(
                    row["author_stream_bytes"], sum(arrays[f"stream{i}"].nbytes for i in range(3))
                )
                top, tm = container.unpack(arrays["topology"].tobytes())
                np.testing.assert_array_equal(top["triangles"], self.faces)
                self.assertEqual(tm, dict(schema=1, vertices=4))

    def test_invalid_source_limits_profile_and_commit_fail_before_launch(self):
        cases = [
            dict(X=self.x.astype(np.float64)),
            dict(epsilon=0),
            dict(epsilon=True),
            dict(times=self.clock.astype(np.float32)),
            dict(profile="unknown"),
            dict(max_work_bytes=1 << 20),
            dict(author_commit="not-a-pinned-commit"),
            dict(triangles=np.array([[0, 0, 1]], np.uint32)),
        ]
        nan = self.x.copy()
        nan[0, 0, 0] = np.nan
        cases.append(dict(X=nan))
        with patch.object(ref, "_run", side_effect=AssertionError("must not launch author")):
            for changed in cases:
                args = dict(
                    X=self.x,
                    times=self.clock,
                    triangles=self.faces,
                    epsilon=0.005,
                    binary=self.binary,
                    profile="adp-batch10",
                )
                args.update(changed)
                with self.subTest(changed=list(changed)), self.assertRaises(
                    (ValueError, MemoryError)
                ):
                    ref.encode_candidate(**args)

    def test_binary_identity_and_archived_settings_checked_before_author(self):
        blob, _ = self.encode()
        arrays, metadata = container.unpack(blob)
        for changed in [
            dict(shape=[8193, 5, 3]),
            dict(adaptive_method=2),
            dict(block_size=64),
            dict(quantbin_count=65536),
            dict(layout="planes-nt"),
            dict(epsilon=True),
            dict(profile="adp-full"),
            dict(batch_size=0),
            dict(author_commit="x" * 40),
        ]:
            bad = container.pack(arrays, dict(metadata, **changed), compression="none")
            with self.subTest(changed=changed), patch.object(
                ref, "_run", side_effect=AssertionError("must not launch author")
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)
        self.binary.write_bytes(b"modified fixture\n")
        with patch.object(ref, "_run", side_effect=AssertionError("must not launch author")):
            with self.assertRaisesRegex(ValueError, "binary differs"):
                ref.decode_archive(blob, binary=self.binary)

    def test_complete_container_and_descriptor_budgets_are_enforced(self):
        blob, _ = self.encode()
        arrays, metadata = container.unpack(blob)
        bads = [
            container.pack(arrays, metadata, compression="zstd"),
            container.pack(
                dict(arrays, unexpected=np.zeros(1, np.uint8)), metadata, compression="none"
            ),
        ]
        _, size, checksum = container.PREFIX.unpack_from(blob)
        header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
        header["raw_bytes"] = 1 << 30
        raw = json.dumps(header).encode()
        bads.append(
            container.PREFIX.pack(container.MAGIC, len(raw), checksum)
            + raw
            + blob[container.PREFIX.size + size :]
        )
        for bad in bads:
            with patch.object(ref, "_run", side_effect=AssertionError("must not launch author")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)

    def test_wrong_decoder_size_or_nonfinite_values_fail(self):
        cli = TransparentAuthor()

        def broken(command, directory, budget, file_limit):
            cli(command, directory, budget, file_limit)
            args = list(map(str, command))
            if args[1] == "decode":
                Path(args[3]).write_bytes(b"")

        with self.assertRaisesRegex(ValueError, "output size"):
            self.encode(runner=broken)

        def nonfinite(command, directory, budget, file_limit):
            cli(command, directory, budget, file_limit)
            args = list(map(str, command))
            if args[1] == "decode":
                target = Path(args[3])
                a = np.fromfile(target, np.float32)
                a[0] = np.nan
                a.tofile(target)

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.encode(runner=nonfinite)

    def test_fresh_float32_xyz_error_audit_rejects_bad_decoder(self):
        original = ref._decode

        def shifted(*args, **kwargs):
            d = original(*args, **kwargs)
            return MeshRecord(d.positions + 0.01, d.times, d.triangles, d.metadata)

        with patch.object(ref, "_decode", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "Euclidean error"):
                self.encode()

    def test_author_failure_and_deadline_do_not_fall_back_to_native(self):
        for failure in (RuntimeError("author failed"), TimeoutError("deadline")):
            with self.subTest(failure=type(failure).__name__), self.assertRaises(type(failure)):
                self.encode(runner=lambda *a: (_ for _ in ()).throw(failure))
        with self.assertRaisesRegex(TimeoutError, "budget"):
            self.encode(wall_seconds=1e-15)


if __name__ == "__main__":
    unittest.main()
