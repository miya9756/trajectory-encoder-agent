"""Geometry/identity contracts with transparent test-only Mix-Piece transport."""

import hashlib, json, math, struct, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from trajectory_codec.author import reference_mixpiece as ref
from tests.test_mdz_reference import fixture
from trajectory_codec import container
from trajectory_codec.mesh.mesh_archive import MeshRecord


class TransparentMix:
    def __init__(self):
        self.calls = []
        self.planes = []

    def __call__(self, command, directory, budget, file_limit):
        budget.remaining()
        a = list(map(str, command))
        self.calls.append(a)
        if a[1] == "encode":
            assert len(a) == 8
            n, t = int(a[4]), int(a[5])
            q = float(a[6])
            layout = ref.PROFILES.index(a[7])
            count = 1 if layout == 0 else n
            assert q == ref._scalar(0.005) and q <= math.nextafter(0.005 / math.sqrt(3), 0)
            raw = Path(a[2]).read_bytes()
            assert len(raw) == n * t * 8
            self.planes.append(np.frombuffer(raw, "<f8").reshape(n, t).copy())
            streams = [raw] if layout == 0 else [raw[i * t * 8 : (i + 1) * t * 8] for i in range(n)]
            native = ref.NATIVE_HEADER.pack(b"MIXP0001", n, t, q, layout, count)
            for stream in streams:
                native += struct.pack(">i", len(stream) + 8) + b"TESTONLY" + stream
            Path(a[3]).write_bytes(native)
        else:
            assert len(a) == 4 and not (directory / "input.f64").exists()
            raw = Path(a[2]).read_bytes()
            magic, n, t, q, layout, count = ref.NATIVE_HEADER.unpack_from(raw)
            at = ref.NATIVE_HEADER.size
            result = b""
            for _ in range(count):
                length = struct.unpack_from(">i", raw, at)[0]
                at += 4
                stream = raw[at : at + length]
                at += length
                assert stream[:8] == b"TESTONLY"
                result += stream[8:]
            assert at == len(raw) and len(result) == n * t * 8
            Path(a[3]).write_bytes(result)
        return 0.001


class MixPieceContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mix piece tests with spaces ")
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / "author launcher"
        self.binary.write_bytes(b"test fixture only")
        self.binary.chmod(0o755)
        self.dep = Path(self.temp.name) / "runtime.jar"
        self.dep.write_bytes(b"test runtime only")
        self.save_dependencies()
        self.x, self.times, self.faces = fixture()

    def save_dependencies(self):
        Path(str(self.binary) + ".deps.json").write_text(
            json.dumps(
                dict(
                    schema=1,
                    files={"runtime.jar": hashlib.sha256(self.dep.read_bytes()).hexdigest()},
                )
            )
        )

    def encode(self, profile="flat-nt", engine=None, **kwargs):
        with patch.object(ref, "_run", side_effect=engine or TransparentMix()):
            return ref.encode_candidate(
                self.x, self.times, self.faces, 0.005, binary=self.binary, profile=profile, **kwargs
            )

    def test_both_layouts_roundtrip_all_positions_clock_faces_and_complete_bytes(self):
        self.assertEqual(ref.PROFILES, ("flat-nt", "per-track"))
        for profile in ref.PROFILES:
            engine = TransparentMix()
            blob, row = self.encode(profile, engine)
            with patch.object(ref, "_run", side_effect=engine):
                decoded = ref.decode_archive(blob, binary=self.binary)
            np.testing.assert_array_equal(decoded.positions, self.x)
            np.testing.assert_array_equal(decoded.times, self.times)
            np.testing.assert_array_equal(decoded.triangles, self.faces)
            for axis, plane in enumerate(engine.planes):
                np.testing.assert_array_equal(plane, self.x[:, :, axis].astype(np.float64))
            a, m = container.unpack(blob)
            self.assertEqual(set(a), {"times", "topology", "stream0", "stream1", "stream2"})
            for axis in range(3):
                _, n, t, q, layout, count = ref.NATIVE_HEADER.unpack_from(
                    a[f"stream{axis}"].tobytes()
                )
                self.assertEqual((n, t), (4, 5))
                self.assertEqual(count, 1 if profile == "flat-nt" else 4)
                self.assertEqual(layout, ref.PROFILES.index(profile))
                self.assertEqual(q, ref._scalar(0.005))
            self.assertEqual(row["complete_bytes"], len(blob))
            self.assertEqual(
                row["author_stream_bytes"], sum(a[f"stream{i}"].nbytes for i in range(3))
            )
            self.assertEqual(
                row["raw_geometry_bytes"], self.x.nbytes + self.times.nbytes + self.faces.nbytes
            )
            self.assertTrue(row["audit_passed"] and row["full_coverage"])
            self.assertEqual(len(engine.calls), 9)
            self.assertEqual(m["decoder_files_sha256"], ref._dependencies(self.binary))
            self.assertIn("sample index", m["time_parameterization"])

    def test_decoder_artifact_bytes_and_archived_dependency_identity_are_checked(self):
        blob, _ = self.encode()
        self.dep.write_bytes(b"changed runtime")
        with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(ValueError, "dependency changed"):
                ref.decode_archive(blob, binary=self.binary)
        self.save_dependencies()
        with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(ValueError, "dependencies differ"):
                ref.decode_archive(blob, binary=self.binary)

    def test_outer_metadata_and_native_dimensions_reject_before_decoder_launch(self):
        blob, _ = self.encode()
        a, m = container.unpack(blob)
        for changed in [
            dict(shape=[8193, 5, 3]),
            dict(profile="sim"),
            dict(epsilon=True),
            dict(author_commit="0" * 40),
            dict(scalar_tolerance=0.005),
            dict(extra=True),
        ]:
            bad = container.pack(a, dict(m, **changed), compression="none")
            with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)
        stream = bytearray(a["stream0"].tobytes())
        struct.pack_into(">i", stream, 8, 3)
        bad = container.pack(
            dict(a, stream0=np.frombuffer(stream, np.uint8)), m, compression="none"
        )
        with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(ValueError, "native dimensions"):
                ref.decode_archive(bad, binary=self.binary)
        self.binary.write_bytes(b"changed launcher")
        with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(ValueError, "binary/dependencies differ"):
                ref.decode_archive(blob, binary=self.binary)

    def test_input_budget_quantization_range_and_profile_reject_before_author(self):
        cases = [
            dict(X=self.x.astype(np.float64)),
            dict(X=self.x * 1e20),
            dict(epsilon=0),
            dict(epsilon=True),
            dict(times=self.times.astype(np.float32)),
            dict(profile="unknown"),
            dict(author_commit="0" * 40),
            dict(max_work_bytes=1 << 20),
            dict(max_work_bytes=512 << 20),
        ]
        for changed in cases:
            args = dict(
                X=self.x,
                times=self.times,
                triangles=self.faces,
                epsilon=0.005,
                binary=self.binary,
                profile="flat-nt",
            )
            args.update(changed)
            with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.encode_candidate(**args)

    def test_wrong_output_size_and_float32_cast_overflow_reject(self):
        engine = TransparentMix()

        def bad(command, directory, budget, limit):
            engine(command, directory, budget, limit)
            if str(command[1]) == "decode":
                Path(command[3]).write_bytes(b"")

        with self.assertRaisesRegex(ValueError, "output size"):
            self.encode(engine=bad)

        def overflow(command, directory, budget, limit):
            engine(command, directory, budget, limit)
            if str(command[1]) == "decode":
                p = Path(command[3])
                x = np.fromfile(p, "<f8")
                x[0] = 1e100
                x.tofile(p)

        with self.assertRaisesRegex(ValueError, "nonfinite float32"):
            self.encode(engine=overflow)

    def test_independent_original_float32_xyz_audit_rejects_bad_decoder(self):
        original = ref._decode

        def shifted(*a, **kw):
            r = original(*a, **kw)
            return MeshRecord(r.positions + 0.01, r.times, r.triangles, r.metadata)

        with patch.object(ref, "_decode", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "source Euclidean error"):
                self.encode()

    def test_extra_arrays_compressed_outer_and_dependency_path_escape_reject(self):
        blob, _ = self.encode()
        a, m = container.unpack(blob)
        for bad in [
            container.pack(dict(a, extra=np.zeros(1, np.uint8)), m, compression="none"),
            container.pack(a, m, compression="zstd"),
        ]:
            with patch.object(ref, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises(ValueError):
                    ref.decode_archive(bad, binary=self.binary)
        Path(str(self.binary) + ".deps.json").write_text(
            json.dumps(dict(schema=1, files={"../outside.jar": "0" * 64}))
        )
        with self.assertRaisesRegex(ValueError, "artifact identity"):
            ref.decode_archive(blob, binary=self.binary)

    def test_native_failure_and_whole_deadline_never_produce_a_fallback(self):
        for error in [RuntimeError("JVM failed"), TimeoutError("deadline")]:
            with patch.object(ref, "_run", side_effect=error):
                with self.assertRaises(type(error)):
                    ref.encode_candidate(
                        self.x, self.times, self.faces, 0.005, binary=self.binary, profile="flat-nt"
                    )
        with self.assertRaises(TimeoutError):
            self.encode(wall_seconds=1e-15)


if __name__ == "__main__":
    unittest.main()
