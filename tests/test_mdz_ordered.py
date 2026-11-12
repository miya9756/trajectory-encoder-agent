"""Contract tests for lossless ordering around authored MDZ; no performance claims."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from trajectory_codec.author import reference_mdz_ordered as ref
from tests.test_mdz_reference import TransparentAuthor, fixture
from trajectory_codec import container
from trajectory_codec.native import ordering
from trajectory_codec.mesh.mesh_archive import MeshRecord


class OrderedMdzContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ordered mdz tests with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / "author transport"
        self.binary.write_bytes(b"transparent fixture only\n")
        self.binary.chmod(0o755)
        self.x, self.times, self.faces = fixture()
        self.permutation = np.array([2, 0, 3, 1], np.int32)

    def encode(self, profile="morton", cli=None, **kwargs):
        with patch.object(ref.base, "_run", side_effect=cli or TransparentAuthor()):
            return ref.encode_candidate(
                self.x, self.times, self.faces, 0.005, binary=self.binary, profile=profile, **kwargs
            )

    def test_both_profiles_restore_exact_original_vertex_and_face_identity(self):
        for profile in ref.PROFILES:
            with self.subTest(profile=profile):
                cli = TransparentAuthor()
                with patch.object(
                    ordering, "order", return_value=(self.permutation, {"mode": profile})
                ) as order:
                    blob, row = self.encode(profile, cli)
                self.assertEqual(order.call_args.kwargs["mode"], profile)
                with patch.object(ref.base, "_run", side_effect=cli):
                    decoded = ref.decode_archive(blob, binary=self.binary)
                np.testing.assert_array_equal(decoded.positions, self.x)
                np.testing.assert_array_equal(decoded.times, self.times)
                np.testing.assert_array_equal(decoded.triangles, self.faces)
                np.testing.assert_array_equal(cli.planes[0], self.x[self.permutation, :, 0].T)
                a, m = container.unpack(blob)
                ia, im = container.unpack(a["inner"].tobytes())
                self.assertEqual(set(a), {"inner", "permutation"})
                np.testing.assert_array_equal(a["permutation"], self.permutation)
                self.assertEqual(a["permutation"].dtype, np.int32)
                self.assertEqual(im["profile"], "adp-full")
                inverse = np.argsort(self.permutation)
                topology, _ = container.unpack(ia["topology"].tobytes())
                np.testing.assert_array_equal(topology["triangles"], inverse[self.faces])
                self.assertEqual(row["complete_bytes"], len(blob))
                self.assertEqual(row["permutation_bytes"], 16)
                self.assertGreater(len(blob), row["inner_complete_bytes"] + 16)
                self.assertEqual(
                    row["raw_geometry_bytes"], self.x.nbytes + self.times.nbytes + self.faces.nbytes
                )
                self.assertTrue(row["audit_passed"] and row["full_coverage"])
                self.assertEqual(
                    len(cli.calls), 9
                )  # one complete source verification plus external decode

    def test_real_native_orderers_are_used_without_changing_coverage(self):
        for profile in ref.PROFILES:
            blob, _ = self.encode(profile)
            a, m = container.unpack(blob)
            np.testing.assert_array_equal(np.sort(a["permutation"]), np.arange(len(self.x)))
            self.assertEqual(m["profile"], profile)

    def test_bad_permutation_rejects_before_any_author_process(self):
        blob, _ = self.encode()
        arrays, metadata = container.unpack(blob)
        for values in [
            np.array([0, 0, 2, 3], np.int32),
            np.array([-1, 1, 2, 3], np.int32),
            np.array([0, 1, 2, 4], np.int32),
            np.arange(4, dtype=np.int64),
            np.arange(3, dtype=np.int32),
        ]:
            bad = container.pack(dict(arrays, permutation=values), metadata, compression="none")
            with patch.object(ref.base, "_run", side_effect=AssertionError("author must not run")):
                with self.assertRaisesRegex(ValueError, "permutation|descriptors"):
                    ref.decode_archive(bad, binary=self.binary)
        with patch.object(ordering, "order", return_value=(np.zeros(4, np.int32), {})):
            with patch.object(ref.base, "_run", side_effect=AssertionError("author must not run")):
                with self.assertRaisesRegex(ValueError, "permutation"):
                    ref.encode_candidate(
                        self.x, self.times, self.faces, 0.005, binary=self.binary, profile="morton"
                    )

    def test_wrapper_and_inner_settings_must_agree_before_author_launch(self):
        blob, _ = self.encode()
        arrays, m = container.unpack(blob)
        for changes in [
            dict(epsilon=0.004),
            dict(shape=[4, 4, 3]),
            dict(inner_profile="adp-batch10"),
            dict(author_commit="0" * 40),
            dict(binary_sha256="0" * 64),
            dict(profile="plas"),
            dict(permutation_direction="inverse"),
            dict(full_coverage=False),
        ]:
            bad = container.pack(arrays, dict(m, **changes), compression="none")
            with self.subTest(changes=changes), patch.object(
                ref.base, "_run", side_effect=AssertionError("author must not run")
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)
        self.binary.write_bytes(b"different binary\n")
        with patch.object(ref.base, "_run", side_effect=AssertionError("author must not run")):
            with self.assertRaisesRegex(ValueError, "binary differs"):
                ref.decode_archive(blob, binary=self.binary)

    def test_input_and_workspace_preflight_reject_before_author(self):
        cases = [
            dict(profile="plas"),
            dict(author_commit="0" * 40),
            dict(X=self.x.astype(np.float64)),
            dict(epsilon=True),
            dict(max_work_bytes=1 << 20),
        ]
        with patch.object(ref.base, "_run", side_effect=AssertionError("author must not run")):
            for changes in cases:
                args = dict(
                    X=self.x,
                    times=self.times,
                    triangles=self.faces,
                    epsilon=0.005,
                    binary=self.binary,
                    profile="morton",
                )
                args.update(changes)
                with self.subTest(changes=list(changes)), self.assertRaises(
                    (ValueError, MemoryError)
                ):
                    ref.encode_candidate(**args)

    def test_outer_original_order_error_audit_is_independent(self):
        original = ref._decode

        def shifted(*args, **kwargs):
            d = original(*args, **kwargs)
            return MeshRecord(d.positions + 0.01, d.times, d.triangles, d.metadata)

        with patch.object(ref, "_decode", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "source Euclidean error"):
                self.encode()

    def test_author_failure_and_outer_deadline_propagate_without_fallback(self):
        for failure in (RuntimeError("author failed"), TimeoutError("deadline")):
            with patch.object(ref.base, "_run", side_effect=failure), self.assertRaises(
                type(failure)
            ):
                ref.encode_candidate(
                    self.x, self.times, self.faces, 0.005, binary=self.binary, profile="motion"
                )
        with self.assertRaisesRegex(TimeoutError, "budget"):
            self.encode(wall_seconds=1e-15)

    def test_extra_arrays_and_compressed_wrappers_reject_before_author(self):
        blob, _ = self.encode()
        a, m = container.unpack(blob)
        for bad in [
            container.pack(dict(a, extra=np.zeros(1, np.uint8)), m, compression="none"),
            container.pack(a, m, compression="zstd"),
        ]:
            with patch.object(ref.base, "_run", side_effect=AssertionError("author must not run")):
                with self.assertRaises(ValueError):
                    ref.decode_archive(bad, binary=self.binary)


if __name__ == "__main__":
    unittest.main()
