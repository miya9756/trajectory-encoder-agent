"""Shared-predictor contracts with test-only transparent MDZ transport.

No author executable is launched and these raw mock bytes are not compression
measurements. Actual MDZ engine benchmarks require a separate frozen run.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_codec.author import reference_mdz_models as ref
from trajectory_codec import api, container
from trajectory_codec.field import Field


def fixture():
    clock = np.array([0.0, 0.03, 0.1, 0.21, 0.4, 0.7, 1.0], np.float64)
    seed = np.array(
        [(a, b, c) for a in (0.0, 0.2, 0.4) for b in (0.0, 0.3) for c in (0.0, 0.1)], np.float32
    )
    x = seed[:, None, :].astype(np.float64) + clock[None, :, None] * [0.1, 0.03, -0.02]
    x[:, :, 0] += seed[:, None, 1] * clock[None, :] ** 2 * 0.2
    x[:, :, 2] += np.sin(seed[:, None, 0] * 5) * clock[None, :] ** 3 * 0.01
    faces = np.array([[0, 4, 2], [4, 6, 2], [1, 3, 5], [3, 7, 5]], np.uint32)
    return x.astype(np.float32), clock, faces


class TransparentMdz:
    """Decoding uses only the framed serialized stream, with no stored source."""

    def __init__(self):
        self.calls = []
        self.planes = []

    def __call__(self, command, directory, budget, file_limit):
        args = list(map(str, command))
        self.calls.append(args)
        budget.remaining()
        if args[1] == "encode":
            if len(args) != 9 or args[-2:] != ["0", "-1"]:
                raise AssertionError("Hybrid must use unchanged MDZ adp-full")
            t, n = map(int, args[4:6])
            if float(args[6]) != math.nextafter(0.005 * ref.RESIDUAL_FRACTION / math.sqrt(3), 0):
                raise AssertionError("Correction must receive its explicit conservative bound")
            raw = Path(args[2]).read_bytes()
            if len(raw) != t * n * 4:
                raise AssertionError("Correction scalar plane differs from full shape")
            self.planes.append(np.frombuffer(raw, "<f4").reshape(t, n).copy())
            Path(args[3]).write_bytes(b"TESTMDZ1" + struct.pack("<QQ", t, n) + raw)
        elif args[1] == "decode":
            if len(args) != 4 or (directory / "input.f32").exists():
                raise AssertionError("Fresh decoder must not read encoder input")
            raw = Path(args[2]).read_bytes()
            if raw[:8] != b"TESTMDZ1":
                raise AssertionError("Decoder did not receive the serialized transport")
            t, n = struct.unpack("<QQ", raw[8:24])
            if len(raw) != 24 + t * n * 4:
                raise AssertionError("Test stream does not carry its own dimensions")
            Path(args[3]).write_bytes(raw[24:])
        else:
            raise AssertionError("Unknown MDZ operation")
        return 0.001


class MdzModelContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mdz model test ")
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / "test-only author transport"
        self.binary.write_bytes(b"transparent mock only")
        self.binary.chmod(0o755)
        self.x, self.clock, self.faces = fixture()

    def encode(self, profile="affine", engine=None, **options):
        engine = engine or TransparentMdz()
        with mock.patch.object(ref.mdz, "_run", side_effect=engine):
            return ref.encode_candidate(
                self.x,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                profile=profile,
                **options,
            )

    def test_all_profiles_roundtrip_complete_identity_and_byte_accounting(self):
        motion = ("translation", "affine", "lattice", "lowrank4")
        rigs = ("rig16", "rig32", "rig64", "rig128")
        integer = ("basis16", "basis32", "basis64") + rigs + tuple(r + "-basis64" for r in rigs)
        self.assertEqual(ref.PROFILES, motion + integer)
        # The integer profiles have their own modules: test_integer_basis, test_integer_rig.
        for profile in motion:
            with self.subTest(profile=profile):
                engine = TransparentMdz()
                blob, row = self.encode(profile, engine)
                with mock.patch.object(ref.mdz, "_run", side_effect=engine):
                    decoded = ref.decode_archive(blob, binary=self.binary)
                self.assertTrue(
                    api.audit(self.x, decoded.positions, np.ones(self.x.shape[:2], bool), 0.005)[
                        "passed"
                    ]
                )
                self.assertEqual(decoded.positions.dtype, self.x.dtype)
                np.testing.assert_array_equal(decoded.positions[:, 0], self.x[:, 0])
                np.testing.assert_array_equal(decoded.times, self.clock)
                np.testing.assert_array_equal(decoded.triangles, self.faces)
                arrays, m = container.unpack(blob)
                self.assertEqual(set(arrays), {"model", "residual"})
                inner, im = container.unpack(arrays["residual"].tobytes())
                self.assertEqual(im["profile"], "adp-full")
                self.assertEqual(im["epsilon"], 0.005 * 0.999)
                self.assertEqual(set(inner), {"times", "topology", "stream0", "stream1", "stream2"})
                model_arrays, features = ref._decode_model(
                    arrays["model"].tobytes(), self.x.shape, profile, 256 << 20
                )
                prediction = ref._predict(model_arrays, features)
                expected = (self.x.astype(np.float64) - prediction).astype(np.float32)
                for axis, plane in enumerate(engine.planes):
                    np.testing.assert_array_equal(plane, expected[:, :, axis].T)
                self.assertEqual(row["complete_bytes"], len(blob))
                self.assertEqual(row["model_bytes"], arrays["model"].nbytes)
                self.assertEqual(row["residual_geometry_bytes"], arrays["residual"].nbytes)
                self.assertEqual(
                    row["complete_bytes"],
                    row["model_bytes"] + row["residual_geometry_bytes"] + row["outer_header_bytes"],
                )
                self.assertEqual(
                    row["author_stream_bytes"], sum(inner[f"stream{k}"].nbytes for k in range(3))
                )
                self.assertEqual(
                    row["raw_geometry_bytes"], self.x.nbytes + self.clock.nbytes + self.faces.nbytes
                )
                self.assertTrue(row["audit_passed"] and row["full_coverage"])
                self.assertEqual(row["visible_samples"], self.x.shape[0] * self.x.shape[1])
                self.assertIn("normal_p95_degrees", row)
                self.assertEqual(m["author_commit"], ref.AUTHOR_COMMIT)
                self.assertEqual(len(engine.calls), 9)

    def test_residual_is_based_on_saved_model_and_fresh_decode_needs_no_fit(self):
        original_fit = ref._fit_model

        def altered_model(x, profile):
            arrays, m = container.unpack(original_fit(x, profile))
            curves = arrays["curves"].copy()
            curves[0, 2:, 0] += 0.123
            return container.pack(dict(arrays, curves=curves), m, compression="zstd")

        engine = TransparentMdz()
        with mock.patch.object(ref, "_fit_model", side_effect=altered_model):
            blob, _ = self.encode("translation", engine)
        expected = self.x.copy()
        self.x.fill(np.nan)
        with mock.patch.object(
            ref, "_fit_model", side_effect=AssertionError("decoder must not fit a source")
        ), mock.patch.object(ref.mdz, "_run", side_effect=engine):
            decoded = ref.decode_archive(blob, binary=self.binary)
        self.assertTrue(
            api.audit(expected, decoded.positions, np.ones(expected.shape[:2], bool), 0.005)[
                "passed"
            ]
        )

    def test_lowrank_is_deterministic_and_svd_has_at_most_eight_rows(self):
        original = np.linalg.svd
        shapes = []

        def small_svd(matrix, **kwargs):
            shapes.append(matrix.shape)
            self.assertLessEqual(matrix.shape[0], 8)
            self.assertEqual(matrix.shape[1], self.x.shape[1] * 3)
            return original(matrix, **kwargs)

        with mock.patch.object(np.linalg, "svd", side_effect=small_svd):
            first = ref._fit_model(self.x, "lowrank4")
            second = ref._fit_model(self.x, "lowrank4")
        self.assertEqual(first, second)
        self.assertEqual(shapes, [(8, 21), (8, 21)])
        arrays, m = container.unpack(first)
        self.assertEqual(set(arrays), {"seed", "curves", "weights"})
        self.assertEqual(arrays["weights"].shape, (12, 4))
        self.assertEqual(arrays["curves"].dtype, np.dtype("<f8"))
        self.assertEqual((m["rank"], m["power_passes"], m["rng_seed"]), (4, 2, 0))

    def test_lattice_handles_planar_and_constant_seeds(self):
        for constant in (False, True):
            source = self.x.copy()
            if constant:
                source[:] = np.array([0.25, -0.5, 0.75], np.float32)
            else:
                source[:, :, 2] = 0
            model = ref._fit_model(source, "lattice")
            arrays, features = ref._decode_model(model, source.shape, "lattice", 256 << 20)
            self.assertEqual(features.shape[1], 1 if constant else 4)
            self.assertTrue(np.all(np.isfinite(ref._predict(arrays, features))))

    def test_input_profile_commit_and_workspace_fail_before_fitting_or_author(self):
        cases = [
            dict(profile="unknown"),
            dict(author_commit="0" * 40),
            dict(max_work_bytes=32 << 20),
            dict(max_work_bytes=512 << 20),
            dict(epsilon=True),
            dict(X=self.x.astype(np.float64)),
        ]
        bad = self.x.copy()
        bad[0, 1, 0] = np.nan
        cases.append(dict(X=bad))
        for changed in cases:
            args = dict(
                X=self.x,
                times=self.clock,
                triangles=self.faces,
                epsilon=0.005,
                binary=self.binary,
                profile="affine",
            )
            args.update(changed)
            with self.subTest(changed=list(changed)), mock.patch.object(
                ref, "_fit_model", side_effect=AssertionError("must preflight")
            ), mock.patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.encode_candidate(**args)

    def test_bad_outer_metadata_descriptors_and_binary_reject_before_author(self):
        blob, _ = self.encode()
        arrays, m = container.unpack(blob)
        bads = [
            container.pack(arrays, dict(m, **changed), compression="none")
            for changed in [
                dict(shape=[8193, 7, 3]),
                dict(profile="other"),
                dict(residual_fraction=1.0),
                dict(epsilon=True),
                dict(author_commit="0" * 40),
                dict(unexpected=True),
            ]
        ]
        bads += [
            container.pack(dict(arrays, times=self.clock), m, compression="none"),
            container.pack(arrays, m, compression="zstd"),
        ]
        for bad in bads:
            with mock.patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)
        self.binary.write_bytes(b"different decoder")
        with mock.patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(ValueError, "binary differs"):
                ref.decode_archive(blob, binary=self.binary)

    def test_bad_model_settings_and_numerical_descriptors_reject_before_author(self):
        blob, _ = self.encode()
        arrays, m = container.unpack(blob)
        ma, mm = container.unpack(arrays["model"].tobytes())
        bad_models = [
            container.pack(ma, dict(mm, **changed), compression="zstd")
            for changed in [
                dict(basis_count=5),
                dict(rcond=1e-6),
                dict(shape=[12, 8, 3]),
                dict(extra=1),
            ]
        ]
        shifted = ma["curves"].copy()
        shifted[:, 0] = 0.1
        center = ma["center"].copy()
        center[0] += 0.1
        nonfinite = ma["curves"].copy()
        nonfinite[0, 1, 0] = np.nan
        for changes in [
            dict(curves=ma["curves"].astype(np.float32)),
            dict(curves=shifted),
            dict(center=center),
            dict(curves=nonfinite),
            dict(extra=np.zeros(1)),
        ]:
            bad_models.append(container.pack(dict(ma, **changes), mm, compression="zstd"))
        for model in bad_models:
            bad = container.pack(
                dict(arrays, model=np.frombuffer(model, np.uint8)), m, compression="none"
            )
            with mock.patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises(ValueError):
                    ref.decode_archive(bad, binary=self.binary)

    def test_nested_residual_identity_is_validated_before_author(self):
        blob, _ = self.encode()
        arrays, m = container.unpack(blob)
        ia, im = container.unpack(arrays["residual"].tobytes())
        for changed in [
            dict(epsilon=0.005),
            dict(profile="adp-batch10"),
            dict(shape=[12, 8, 3]),
            dict(binary_sha256="0" * 64),
            dict(author_commit="0" * 40),
        ]:
            inner = container.pack(ia, dict(im, **changed), compression="none")
            bad = container.pack(
                dict(arrays, residual=np.frombuffer(inner, np.uint8)), m, compression="none"
            )
            with mock.patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaisesRegex(ValueError, "residual identity"):
                    ref.decode_archive(bad, binary=self.binary)

    def test_lowrank_factor_shapes_types_and_frozen_sketch_settings(self):
        blob, _ = self.encode("lowrank4")
        arrays, m = container.unpack(blob)
        ma, mm = container.unpack(arrays["model"].tobytes())
        bad_models = [
            container.pack(ma, dict(mm, **changed), compression="zstd")
            for changed in [
                dict(rank=3),
                dict(sketch_width=9),
                dict(power_passes=3),
                dict(rng_seed=False),
            ]
        ]
        nonfinite = ma["weights"].copy()
        nonfinite[0, 0] = np.inf
        for changed in [
            dict(weights=ma["weights"][:, :3]),
            dict(weights=ma["weights"].astype(np.float32)),
            dict(weights=nonfinite),
        ]:
            bad_models.append(container.pack(dict(ma, **changed), mm, compression="zstd"))
        for model in bad_models:
            bad = container.pack(
                dict(arrays, model=np.frombuffer(model, np.uint8)), m, compression="none"
            )
            with mock.patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises(ValueError):
                    ref.decode_archive(bad, binary=self.binary)

    def test_outer_original_xyz_audit_rejects_wrong_correction(self):
        original = ref.mdz.decode_archive

        def shifted(*args, **kwargs):
            d = original(*args, **kwargs)
            return Field(d.positions + 0.02, d.times, triangles=d.triangles, metadata=d.metadata)

        with mock.patch.object(ref.mdz, "decode_archive", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "source Euclidean error"):
                self.encode()

    def test_float32_residual_rounding_requires_final_original_source_audit(self):
        original_fit, original_encode = ref._fit_model, ref.mdz._encode_payload
        inner_errors = []

        def cancellation_model(x, profile):
            arrays, m = container.unpack(original_fit(x, profile))
            curves = arrays["curves"].copy()
            curves[0, 1:, 0] = 1e20
            return container.pack(dict(arrays, curves=curves), m, compression="zstd")

        def checked_inner(*args, **kwargs):
            packet, row = original_encode(*args, **kwargs)
            inner_errors.append((row["audit_passed"], row["audit_status"], row["max_error"]))
            return packet, row

        # The fake MDZ engine reconstructs R exactly, but float32 subtraction
        # has already discarded information when P dwarfs X. A .999 budget
        # fraction is not a proof; the outer original-X audit must reject it.
        with mock.patch.object(
            ref, "_fit_model", side_effect=cancellation_model
        ), mock.patch.object(ref.mdz, "_encode_payload", side_effect=checked_inner):
            with self.assertRaisesRegex(ValueError, "source Euclidean error"):
                self.encode("translation")
        self.assertEqual(inner_errors, [(False, "unverified-payload", None)])

    def test_author_failure_and_deadline_do_not_produce_a_fallback(self):
        for error in (RuntimeError("author failure"), TimeoutError("trial deadline")):
            with self.subTest(error=type(error).__name__), self.assertRaises(type(error)):
                self.encode(engine=lambda *args: (_ for _ in ()).throw(error))
        with self.assertRaises(TimeoutError):
            self.encode(wall_seconds=1e-15)


if __name__ == "__main__":
    unittest.main()
