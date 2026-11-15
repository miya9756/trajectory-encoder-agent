"""Fixed Morton/lattice transport contracts; mock streams are not measurements."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from trajectory_codec.author import reference_mdz_ordered_models as ref
from tests.test_mdz_models import fixture, TransparentMdz
from trajectory_codec import api, container
from trajectory_codec.native import ordering
from trajectory_codec.field import Field


class OrderedModelMdzContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="combined mdz tests with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / "author transport"
        self.binary.write_bytes(b"transparent fixture only\n")
        self.binary.chmod(0o755)
        self.x, self.times, self.faces = fixture()
        self.order = np.array([8, 1, 10, 3, 6, 5, 0, 7, 4, 9, 2, 11], np.int32)

    def encode(self, engine=None, **kwargs):
        with patch.object(ref.mdz, "_run", side_effect=engine or TransparentMdz()):
            return ref.encode_candidate(
                self.x,
                self.times,
                self.faces,
                0.005,
                binary=self.binary,
                profile="morton-lattice",
                **kwargs,
            )

    def test_fixed_composition_orders_original_field_then_fits_lattice_and_restores_ids(self):
        self.assertEqual(ref.PROFILES[0], "morton-lattice")
        self.assertEqual(ref.PROFILES[1:], tuple("morton-" + p for p in ref.model.INTEGER_PROFILES))
        engine = TransparentMdz()
        original_fit = ref.model._fit_model
        fitted = []

        def inspect_fit(x, profile):
            fitted.append((x.copy(), profile))
            return original_fit(x, profile)

        with patch.object(
            ordering, "order", return_value=(self.order, {"mode": "morton"})
        ) as sorter, patch.object(ref.model, "_fit_model", side_effect=inspect_fit):
            blob, row = self.encode(engine)
        self.assertIs(sorter.call_args.args[0], self.x)
        self.assertEqual(sorter.call_args.kwargs["mode"], "morton")
        np.testing.assert_array_equal(fitted[0][0], self.x[self.order])
        self.assertEqual(fitted[0][1], "lattice")
        arrays, m = container.unpack(blob)
        self.assertEqual(set(arrays), {"permutation", "inner"})
        np.testing.assert_array_equal(arrays["permutation"], self.order)
        model_arrays, mm = container.unpack(arrays["inner"].tobytes())
        self.assertEqual(mm["profile"], "lattice")
        self.assertEqual(mm["residual_profile"], "adp-full")
        residual, rm = container.unpack(model_arrays["residual"].tobytes())
        topology, _ = container.unpack(residual["topology"].tobytes())
        np.testing.assert_array_equal(topology["triangles"], np.argsort(self.order)[self.faces])
        with patch.object(ref.mdz, "_run", side_effect=engine):
            decoded = ref.decode_archive(blob, binary=self.binary)
        self.assertEqual(decoded.positions.dtype, np.float32)
        np.testing.assert_array_equal(decoded.positions[:, 0], self.x[:, 0])
        np.testing.assert_array_equal(decoded.times, self.times)
        np.testing.assert_array_equal(decoded.triangles, self.faces)
        self.assertTrue(
            api.audit(self.x, decoded.positions, np.ones(self.x.shape[:2], bool), 0.005)["passed"]
        )
        self.assertEqual(row["complete_bytes"], len(blob))
        self.assertEqual(row["permutation_bytes"], len(self.x) * 4)
        self.assertEqual(
            len(blob),
            row["inner_complete_bytes"] + row["permutation_bytes"] + row["outer_header_bytes"],
        )
        self.assertEqual(
            row["raw_geometry_bytes"], self.x.nbytes + self.times.nbytes + self.faces.nbytes
        )
        self.assertTrue(row["audit_passed"] and row["full_coverage"])
        self.assertEqual(
            len(engine.calls), 9
        )  # one complete source verification plus external decode

    def test_every_integer_base_composes_with_the_order_and_names_its_inner_profile(self):
        from tests.test_integer_basis import AnyBoundMdz

        for profile in ("morton-basis16", "morton-rig16", "morton-rig16-basis64"):
            with self.subTest(profile=profile):
                with patch.object(ref.mdz, "_run", side_effect=AnyBoundMdz()):
                    blob, metrics = ref.encode_candidate(
                        self.x, self.times, self.faces, 0.005, binary=self.binary, profile=profile
                    )
                    decoded = ref.decode_archive(blob, binary=self.binary)
                meta = container.packet_info(blob)["metadata"]
                self.assertEqual((meta["profile"], meta["inner_profile"]), (profile, profile[7:]))
                self.assertEqual(decoded.triangles.tobytes(), self.faces.tobytes())
                everywhere = np.ones(self.x.shape[:2], bool)
                self.assertTrue(api.audit(self.x, decoded.positions, everywhere, 0.005)["passed"])
                # The wrapper and the inner archive must agree on the base.
                arrays, _ = container.unpack(blob)
                other = dict(meta, profile="morton-lattice", inner_profile="lattice")
                with patch.object(ref.mdz, "_run") as run:
                    with self.assertRaises(ValueError):
                        ref.decode_archive(
                            container.pack(arrays, other, compression="none"), binary=self.binary
                        )
                    run.assert_not_called()

    def test_actual_morton_orderer_and_source_free_decoder_do_not_refit_original(self):
        engine = TransparentMdz()
        blob, _ = self.encode(engine)
        expected = self.x.copy()
        self.x[:] = np.nan
        with patch.object(
            ref.model,
            "_fit_model",
            side_effect=AssertionError("decoder cannot access original source"),
        ), patch.object(
            ordering,
            "order",
            side_effect=AssertionError("decoder cannot recompute source ordering"),
        ), patch.object(ref.mdz, "_run", side_effect=engine):
            decoded = ref.decode_archive(blob, binary=self.binary)
        self.assertTrue(
            api.audit(expected, decoded.positions, np.ones(expected.shape[:2], bool), 0.005)[
                "passed"
            ]
        )
        np.testing.assert_array_equal(decoded.triangles, self.faces)

    def test_permutation_domain_and_dtype_are_validated_before_author(self):
        blob, _ = self.encode()
        a, m = container.unpack(blob)
        wrong = np.arange(len(self.x), dtype=np.int32)
        wrong[0] = wrong[1]
        for values in [
            wrong,
            np.arange(len(self.x), dtype=np.int64),
            np.arange(len(self.x) - 1, dtype=np.int32),
            np.full(len(self.x), -1, np.int32),
        ]:
            bad = container.pack(dict(a, permutation=values), m, compression="none")
            with patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaisesRegex(ValueError, "permutation"):
                    ref.decode_archive(bad, binary=self.binary)
        with patch.object(ordering, "order", return_value=(wrong, {})), patch.object(
            ref.mdz, "_run", side_effect=AssertionError("must not launch")
        ):
            with self.assertRaisesRegex(ValueError, "permutation"):
                self.encode()

    def test_nested_profile_epsilon_binary_and_shape_identities_reject_before_author(self):
        blob, _ = self.encode()
        a, m = container.unpack(blob)
        bads = [
            container.pack(a, dict(m, **changes), compression="none")
            for changes in [
                dict(profile="motion-lattice"),
                dict(inner_profile="affine"),
                dict(epsilon=0.006),
                dict(residual_profile="adp-batch10"),
                dict(binary_sha256="0" * 64),
                dict(shape=[12, 8, 3]),
                dict(author_commit="0" * 40),
                dict(extra=True),
                dict(schema=True),
            ]
        ]
        inner, im = container.unpack(a["inner"].tobytes())
        for changes in [
            dict(profile="affine"),
            dict(epsilon=0.006),
            dict(binary_sha256="0" * 64),
            dict(author_commit="0" * 40),
        ]:
            packet = container.pack(inner, dict(im, **changes), compression="none")
            bads.append(
                container.pack(
                    dict(a, inner=np.frombuffer(packet, np.uint8)), m, compression="none"
                )
            )
        for bad in bads:
            with patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(bad, binary=self.binary)
        self.binary.write_bytes(b"different executable")
        with patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(ValueError, "binary differs"):
                ref.decode_archive(blob, binary=self.binary)

    def test_budgets_invalid_input_profile_and_commit_preflight_before_fitting(self):
        cases = [
            dict(profile="morton-affine"),
            dict(author_commit="0" * 40),
            dict(epsilon=True),
            dict(X=self.x.astype(np.float64)),
            dict(max_work_bytes=1 << 20),
            dict(max_work_bytes=512 << 20),
        ]
        for changes in cases:
            args = dict(
                X=self.x,
                times=self.times,
                triangles=self.faces,
                epsilon=0.005,
                binary=self.binary,
                profile="morton-lattice",
            )
            args.update(changes)
            with patch.object(
                ref.model, "_fit_model", side_effect=AssertionError("must preflight")
            ), patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises((ValueError, MemoryError)):
                    ref.encode_candidate(**args)

    def test_fresh_original_order_audit_rejects_bad_reconstruction(self):
        original = ref._decode

        def shifted(*args, **kwargs):
            record = original(*args, **kwargs)
            return Field(
                record.positions + 0.02,
                record.times,
                triangles=record.triangles,
                metadata=record.metadata,
            )

        with patch.object(ref, "_decode", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "source Euclidean error"):
                self.encode()

    def test_extra_arrays_and_compressed_outer_payloads_are_rejected(self):
        blob, _ = self.encode()
        a, m = container.unpack(blob)
        for bad in [
            container.pack(dict(a, extra=np.zeros(1, np.uint8)), m, compression="none"),
            container.pack(a, m, compression="zstd"),
        ]:
            with patch.object(ref.mdz, "_run", side_effect=AssertionError("must not launch")):
                with self.assertRaises(ValueError):
                    ref.decode_archive(bad, binary=self.binary)

    def test_failures_and_whole_deadline_propagate_without_fallback(self):
        for error in (RuntimeError("native failure"), TimeoutError("wall deadline")):
            with patch.object(ref.mdz, "_run", side_effect=error):
                with self.assertRaises(type(error)):
                    ref.encode_candidate(
                        self.x,
                        self.times,
                        self.faces,
                        0.005,
                        binary=self.binary,
                        profile="morton-lattice",
                    )
        with self.assertRaises(TimeoutError):
            self.encode(wall_seconds=1e-15)


if __name__ == "__main__":
    unittest.main()
