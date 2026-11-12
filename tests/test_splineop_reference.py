"""Transport and catalogue contracts; mocked fits are not benchmark evidence."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from benchmarks import splineop_reference as ref
from trajectory_codec import container


class TransparentAuthor:
    def __init__(self, correction=0.0, certificates=True):
        self.calls = []
        self.correction = correction
        self.certificates = certificates

    def __call__(self, command, directory, budget):
        args = list(map(str, command))
        self.calls.append(args)
        budget.remaining()
        source = Path(args[2]).read_bytes()
        if source[:8] != b"SPOPIN01":
            raise AssertionError("source framing")
        frames, dimensions = struct.unpack_from("<II", source, 8)
        values = np.frombuffer(source, dtype="<f8", offset=16).reshape(frames, dimensions).copy()
        values[:, 0] += self.correction
        root = dict(
            version=1,
            frames=frames,
            dimensions=dimensions,
            knots=list(range(frames)),
            values=values.tolist(),
            initial_velocity=[0.0, 0.0, 0.0],
            segments=frames - 1,
            author_objective=0.0,
            direct_half_open_sse=0.0,
            terminal_sse=0.0,
            all_sample_sse=0.0,
            objective_certificate_error=0.0,
            objective_certificate_tolerance=1e-8,
            propagated_velocity_error=0.0,
            initial_velocity_distance=0.0,
            solve_seconds=0.0001,
            objective_certificate_passed=self.certificates,
        )
        Path(args[3]).write_text(json.dumps(root))
        return 0.001


class SplineOPContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="splineop mock ")
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / "author binary"
        self.binary.write_bytes(b"mock executable, never launched")
        self.binary.chmod(0o755)
        self.X = np.arange(2 * 8 * 3, dtype=np.float32).reshape(2, 8, 3) * 0.01
        self.clock = 0.5 + np.arange(8, dtype=np.float64) / 60
        self.ids = np.array([27, 5], np.uint32)

    def encode(self, engine=None, **options):
        engine = engine or TransparentAuthor()
        with mock.patch.object(ref, "_run", side_effect=engine):
            return ref.encode_candidate(
                self.X,
                self.clock,
                self.ids,
                0.005,
                binary=self.binary,
                profile="observed",
                **options,
            )

    def test_packet_has_only_decoder_state_and_exact_identity(self):
        engine = TransparentAuthor()
        blob, row = self.encode(engine)
        restored = ref.decode_archive(blob)
        np.testing.assert_array_equal(restored.positions, self.X)
        np.testing.assert_array_equal(restored.times, self.clock)
        np.testing.assert_array_equal(restored.original_track_ids, self.ids)
        self.assertEqual(restored.positions.dtype, np.float32)
        arrays, meta = container.unpack(blob)
        self.assertEqual(set(meta), {"v", "shape", "format"})
        self.assertEqual(
            set(arrays),
            {"ends", "values", "initial_velocity", "track_segments", "times", "track_ids"},
        )
        self.assertEqual(row["complete_bytes"], len(blob))
        self.assertEqual(row["header_bytes"] + row["compressed_payload_bytes"], len(blob))
        self.assertEqual(row["parameter_scalars"], 3 * (row["segments"] + 2 * len(self.X)))
        self.assertEqual(len(row["catalogue"]), len(self.X) * len(ref.BETA_MULTIPLIERS))
        self.assertEqual(len(row["operating_points"]), len(ref.BETA_MULTIPLIERS))
        self.assertEqual(len(engine.calls), len(self.X) * len(ref.BETA_MULTIPLIERS))
        self.assertTrue(row["audit_passed"])
        self.assertEqual(row["selected_catalogue_policy"], "global-beta")
        self.assertEqual(engine.calls[0][4:8], ["1", "0.0", "1", "0.0"])
        self.assertEqual(engine.calls[0][8:], ["3", "8"])

    def test_fresh_decode_has_no_source_author_or_search_dependency(self):
        blob, _ = self.encode()
        expected = self.X.copy()
        self.X.fill(np.nan)
        with mock.patch.object(
            ref, "_run", side_effect=AssertionError("decoder must not fit")
        ), mock.patch.object(
            ref.RUNTIME.__class__, "binary", side_effect=AssertionError("no author binary")
        ):
            np.testing.assert_array_equal(ref.decode_archive(blob).positions, expected)

    def test_full_vector_error_after_float32_cast_is_authoritative(self):
        with self.assertRaises(ref.SelectionFailure) as caught:
            self.encode(TransparentAuthor(correction=0.006))
        metrics = caught.exception.metrics
        self.assertIsNone(metrics["complete_bytes"])
        self.assertEqual(len(caught.exception.catalogue), 12)
        self.assertTrue(
            all(
                v["complete_bytes"] is None and v["diagnostic_packet_bytes"] > 0
                for v in metrics["operating_points"]
            )
        )
        self.assertIn("failure", metrics)

    def test_success_reports_complete_fit_catalogue_without_failure_context(self):
        _, row = self.encode()
        self.assertEqual(row["expected_fit_count"], 12)
        self.assertEqual(row["completed_fit_count"], 12)
        self.assertTrue(row["catalogue_complete"])
        self.assertIsNone(row["failure_context"])

    def test_hard_bound_rejection_preserves_complete_catalogue_evidence(self):
        with self.assertRaises(ref.SelectionFailure) as caught:
            self.encode(TransparentAuthor(correction=0.006))
        row = caught.exception.metrics
        self.assertEqual(row["expected_fit_count"], 12)
        self.assertEqual(row["completed_fit_count"], 12)
        self.assertTrue(row["catalogue_complete"])
        self.assertEqual(
            row["failure_context"], dict(phase="hard-bound-selection", track=None, beta_index=None)
        )

    def test_partial_author_failure_records_track_beta_and_phase(self):
        engine = TransparentAuthor()

        def fail_second(command, directory, budget):
            if len(engine.calls) == 1:
                raise RuntimeError("Synthetic author launch failure")
            return engine(command, directory, budget)

        with self.assertRaisesRegex(RuntimeError, "Synthetic author launch failure") as caught:
            self.encode(fail_second)
        row = caught.exception.metrics
        self.assertEqual(row["expected_fit_count"], 12)
        self.assertEqual(row["completed_fit_count"], 1)
        self.assertFalse(row["catalogue_complete"])
        self.assertEqual(len(caught.exception.catalogue), 1)
        self.assertEqual(
            row["failure_context"],
            dict(
                phase="author-fit",
                track=0,
                original_track_id=27,
                beta_index=1,
                beta_multiplier=0.01,
                beta=0.01 * 0.005 * 0.005,
            ),
        )
        self.assertIsNone(row["complete_bytes"])

    def test_bad_objective_certificate_is_never_ranked(self):
        with self.assertRaisesRegex(ValueError, "certificate"):
            self.encode(TransparentAuthor(certificates=False))

    def test_c1_quadratic_recurrence_reconstructs_polynomial(self):
        frames = 12
        t = np.arange(frames, dtype=np.float64)
        values = np.column_stack((t * t + 3 * t + 10, 0.5 * t * t - 2 * t, 2 + 0 * t))
        ends = np.array([2, 7, 11], np.int32)
        path = dict(
            ends=ends, values=values[[0, 2, 7, 11]], initial_velocity=np.array([3.0, -2.0, 0.0])
        )
        blob, _ = ref._packet(
            [path], np.arange(frames, dtype=np.float64), self.ids[:1], (1, frames, 3)
        )
        np.testing.assert_array_equal(
            ref.decode_archive(blob).positions[0], values.astype(np.float32)
        )
        # The recurrence at every knot equals the derivative arriving from the
        # preceding quadratic. Derivatives refer to the analytic curve, not a
        # step function through float32 samples.
        v = path["initial_velocity"].copy()
        a = 0
        for i, b in enumerate(ends):
            alpha = (path["values"][i + 1] - path["values"][i] - v * (b - a)) / (b - a) ** 2
            arriving = v + 2 * alpha * (b - a)
            outgoing = 2 * (path["values"][i + 1] - path["values"][i]) / (b - a) - v
            np.testing.assert_allclose(arriving, outgoing, atol=1e-14)
            v = outgoing
            a = b

    def test_decode_rejects_malformed_knots_offsets_and_parameters(self):
        blob, _ = self.encode()
        arrays, meta = container.unpack(blob)
        for name, mutate in (
            ("ends", lambda a: a.__setitem__(0, 0)),
            ("track_segments", lambda a: a.__setitem__(-1, 1)),
            ("values", lambda a: a.__setitem__((0, 0), np.inf)),
        ):
            with self.subTest(name=name):
                changed = {k: v.copy() for k, v in arrays.items()}
                mutate(changed[name])
                bad = container.pack(changed, meta, compression="zstd", level=3)
                with self.assertRaises(ValueError):
                    ref.decode_archive(bad)
        badmeta = dict(meta, author_commit=ref.AUTHOR_COMMIT)
        with self.assertRaisesRegex(ValueError, "metadata"):
            ref.decode_archive(container.pack(arrays, badmeta, compression="zstd", level=3))

    def test_decode_rejects_checksum_truncation_and_forged_shapes(self):
        blob, _ = self.encode()
        with self.assertRaises(ValueError):
            ref.decode_archive(blob[:-1])
        arrays, meta = container.unpack(blob)
        meta = dict(meta, shape=[2, 10**9, 3])
        with self.assertRaises(ValueError):
            ref.decode_archive(container.pack(arrays, meta))
        arrays["values"] = arrays["values"].astype(np.float32)
        with self.assertRaises(ValueError):
            ref.decode_archive(container.pack(arrays, dict(meta, shape=[2, 8, 3])))

    def test_frozen_jitter_profile_has_declared_scales_seed_and_speed_windows(self):
        engine = TransparentAuthor()
        with mock.patch.object(ref, "_run", side_effect=engine):
            _, row = ref.encode_candidate(
                self.X, self.clock, self.ids, 0.005, binary=self.binary, profile="jitter5"
            )
        self.assertEqual(row["options"]["nstates"], 5)
        self.assertEqual(row["options"]["seed"], 1)
        self.assertAlmostEqual(row["options"]["state_noise_sd"], 0.005 / (4 * np.sqrt(3)))
        self.assertEqual(
            [float(a[7]) for a in engine.calls[:6]],
            [v * 0.005 * 0.005 for v in ref.BETA_MULTIPLIERS],
        )

    def test_input_and_work_limits_fail_before_author_run(self):
        cases = [dict(max_work_bytes=1 << 20), dict(wall_seconds=87), dict(author_commit="other")]
        with mock.patch.object(ref, "_run", side_effect=AssertionError("no launch")):
            for options in cases:
                with self.subTest(options=options), self.assertRaises((ValueError, MemoryError)):
                    ref.encode_candidate(
                        self.X,
                        self.clock,
                        self.ids,
                        0.005,
                        binary=self.binary,
                        profile="observed",
                        **options,
                    )
            clock = self.clock.copy()
            clock[3] += 0.001
            with self.assertRaisesRegex(ValueError, "uniform"):
                ref.encode_candidate(
                    self.X, clock, self.ids, 0.005, binary=self.binary, profile="observed"
                )
            with self.assertRaises(ValueError):
                ref.encode_candidate(
                    self.X.astype(np.float64),
                    self.clock,
                    self.ids,
                    0.005,
                    binary=self.binary,
                    profile="observed",
                )

    def test_manifest_checks_source_and_binary_digests(self):
        path = Path(self.temp.name) / "source.cpp"
        path.write_text("unchanged")
        manifest = dict(
            status="complete",
            author_commit=ref.AUTHOR_COMMIT,
            binary=str(self.binary),
            binary_sha256=ref.sha(self.binary),
            files_sha256={str(path): ref.sha(path)},
        )
        self.assertEqual(ref.validate_author(manifest)["author_commit"], ref.AUTHOR_COMMIT)
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            ref.validate_author(manifest)


if __name__ == "__main__":
    unittest.main()
