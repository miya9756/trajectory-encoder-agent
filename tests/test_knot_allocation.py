"""Fair allocation objectives, common framing, and source-free pilot contracts."""

from __future__ import annotations
from dataclasses import replace
import math
import unittest
from unittest import mock
import numpy as np
from benchmarks import knot_allocation as pilot
from trajectory_codec import container
from trajectory_codec.native import temporal


def fixture(frames=12):
    times = np.linspace(0, 1, frames, dtype=np.float64) ** 1.3
    u = times
    a = np.column_stack((u, 0.3 * u * u, 0.08 * np.sin(u * 7)))
    b = np.column_stack((u * 0.3 + 0.7, 0.15 * np.maximum(u - 0.37, 0), 0.09 * np.cos(u * 9)))
    return np.array([a, b], np.float32), times, np.array([4294967295, 17], np.uint32)


class KnotAllocationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.clock, cls.ids = fixture()
        cls.encoded = {
            p: pilot.encode_candidate(cls.X, cls.clock, cls.ids, 0.008, profile=p)
            for p in pilot.PROFILES
        }

    def test_every_profile_preserves_all_float32_samples_times_and_u32_ids(self):
        for profile, (blob, metrics) in self.encoded.items():
            with self.subTest(profile=profile):
                record = pilot.decode_archive(blob)
                error = np.linalg.norm(
                    self.X.astype(np.float64) - record.positions.astype(np.float64), axis=2
                )
                np.testing.assert_array_equal(record.times, self.clock)
                np.testing.assert_array_equal(record.track_ids, self.ids)
                np.testing.assert_array_equal(record.original_track_ids, self.ids)
                self.assertEqual(record.track_ids.dtype, np.uint32)
                self.assertEqual(record.positions.dtype, np.float32)
                self.assertLessEqual(float(error.max()), 0.008)
                self.assertTrue(metrics['audit_passed'])
                self.assertTrue(metrics['full_coverage'])
                self.assertEqual(metrics['visible_samples'], self.X.shape[0] * self.X.shape[1])
                self.assertEqual(metrics['complete_bytes'], len(blob))
                self.assertAlmostEqual(metrics['max_error'], float(error.max()))
                self.assertAlmostEqual(metrics['rms_error'], float(np.sqrt(np.mean(error**2))))

    def test_all_policies_share_quantization_payload_and_minimal_zstd3_framing(self):
        common = None
        for index, profile in enumerate(pilot.PROFILES):
            blob, metrics = self.encoded[profile]
            arrays, metadata = container.unpack(blob)
            with self.subTest(profile=profile):
                self.assertEqual(
                    set(metadata), {'v', 'shape', 'q', 'origin', 'format', 'algorithm_id'}
                )
                self.assertEqual(metadata['algorithm_id'], index + 1)
                self.assertEqual(len(str(metadata['algorithm_id'])), 1)
                self.assertEqual(set(arrays), {*pilot.PAYLOAD_NAMES, 'times', 'track_ids'})
                self.assertEqual(metadata['q'], 0.008 * 0.5 / math.sqrt(3))
                current = (metadata['q'], metadata['origin'], arrays['controls'].dtype)
                if common is None:
                    common = current
                self.assertEqual(current, common)
                self.assertEqual(
                    metrics['preentropy_bytes'], sum(a.nbytes for a in arrays.values())
                )
                self.assertEqual(
                    metrics['temporal_payload_bytes'],
                    sum(arrays[k].nbytes for k in pilot.PAYLOAD_NAMES),
                )
                self.assertEqual(metrics['segments'], len(arrays['ends']))
                self.assertEqual(metrics['stored_control_vectors'], len(arrays['controls']))
                self.assertEqual(
                    metrics['additive_arc_bytes'],
                    5 * len(arrays['ends'])
                    + (len(arrays['controls']) - len(self.X))
                    * 3
                    * arrays['controls'].dtype.itemsize,
                )
                self.assertEqual(metrics['options']['storage_layout'], 'absolute')
                self.assertEqual(metrics['options']['compression'], 'zstd')
                self.assertEqual(metrics['options']['level'], 3)
                self.assertEqual(
                    blob, container.pack(arrays, metadata, compression='zstd', level=3)
                )

    def test_byte_dp_minimizes_preentropy_objective_not_post_zstd_size(self):
        # A common source, scalar lattice, integer width and record grammar make
        # these additive inequalities meaningful. No Zstd-byte inequality follows.
        m = {p: r[1] for p, r in self.encoded.items()}
        for competitor in ('uniform-linear', 'greedy-linear'):
            self.assertLessEqual(
                m['dp-linear']['preentropy_bytes'], m[competitor]['preentropy_bytes']
            )
        for competitor in pilot.PROFILES:
            self.assertLessEqual(
                m['dp-mixed']['preentropy_bytes'], m[competitor]['preentropy_bytes']
            )
            self.assertLessEqual(m['dp-count']['segments'], m[competitor]['segments'])

    def test_uniform_never_calls_temporal_encode_or_dp(self):
        with mock.patch.object(
            temporal, 'encode', side_effect=AssertionError('uniform called native allocator')
        ):
            with mock.patch.object(
                temporal.kernels, '_dp_run', side_effect=AssertionError('uniform called DP')
            ):
                for profile in ('uniform-linear', 'uniform-mixed'):
                    blob, metrics = pilot.encode_candidate(
                        self.X, self.clock, self.ids, 0.008, profile=profile
                    )
                    self.assertEqual(len(metrics['chosen_uniform_steps']), len(self.X))
                    self.assertTrue(metrics['audit_passed'])
                    self.assertEqual(pilot.decode_archive(blob).positions.shape, self.X.shape)

    def test_uniform_tests_every_integer_step_and_minimizes_bytes_not_span_count(self):
        X, clock, ids = fixture(8)
        X = X[:1]
        setup = pilot._quantization(X, 0.008)
        calls = []

        def oracle(
            x, times, endpoints, origin, q, qmax, cast32, epsilon, a, b, mixed, temporary, best
        ):
            calls.append((a, b))
            best[:] = 0
            return 0 if (a, b) in ((0, 3), (3, 6), (6, 7)) else 3 if (a, b) == (0, 7) else 1

        with mock.patch.object(temporal.kernels, '_best_candidate', side_effect=oracle):
            arrays, widths = pilot._uniform(X, clock, 0.008, True, setup, pilot._Budget(10))
        self.assertEqual({b for a, b in calls if a == 0}, set(range(1, 8)))
        self.assertEqual(widths, [3])
        self.assertEqual(arrays['ends'].tolist(), [3, 6, 7])
        self.assertEqual(arrays['degrees'].tolist(), [0, 0, 0])
        self.assertEqual(len(arrays['controls']), 1)

    def test_source_free_decode_needs_no_encoder_or_source_audit(self):
        blob, _ = self.encoded['dp-mixed']
        with mock.patch.object(
            temporal, 'encode', side_effect=AssertionError('decoder used encoder')
        ):
            record = pilot.decode_archive(bytes(bytearray(blob)))
        self.assertEqual(record.positions.shape, self.X.shape)
        np.testing.assert_array_equal(record.times, self.clock)
        np.testing.assert_array_equal(record.track_ids, self.ids)

    def test_malformed_metadata_descriptors_and_identities_are_rejected(self):
        blob, _ = self.encoded['dp-mixed']
        arrays, m = container.unpack(blob)
        for field, value in [
            ('algorithm_id', 0),
            ('algorithm_id', True),
            ('shape', [2, 65, 3]),
            ('q', 0.0),
            ('origin', [0.0, float('inf'), 0.0]),
        ]:
            with self.subTest(field=field):
                # Nonfinite JSON is rejected by framing itself.
                with self.assertRaises((ValueError, MemoryError)):
                    pilot.decode_archive(
                        container.pack(arrays, dict(m, **{field: value}), compression='zstd')
                    )
        with self.assertRaises(ValueError):
            pilot.decode_archive(
                container.pack(arrays, dict(m, method='hidden'), compression='zstd')
            )
        changes = [
            dict(arrays, times=arrays['times'].astype(np.float32)),
            dict(arrays, track_ids=np.zeros(2, np.uint32)),
            dict(arrays, controls=arrays['controls'][:, :2]),
            dict(arrays, run_segments=arrays['run_segments'][:-1]),
        ]
        clock = arrays['times'].copy()
        clock[1] = clock[0]
        changes.append(dict(arrays, times=clock))
        ends = arrays['ends'].copy()
        ends[-1] -= 1
        changes.append(dict(arrays, ends=ends))
        for changed in changes:
            with self.assertRaises((ValueError, MemoryError)):
                pilot.decode_archive(container.pack(changed, m, compression='zstd'))

    def test_shape_budget_dtype_time_ids_and_nonfinite_source_are_preflighted(self):
        X, clock, ids = self.X, self.clock, self.ids
        cases = [
            (X.astype(np.float64), clock, ids, 0.008),
            (np.zeros((9, 12, 3), np.float32), clock, np.arange(9), 0.008),
            (np.zeros((2, 65, 3), np.float32), np.arange(65, dtype=np.float64), ids, 0.008),
            (X, clock.astype(np.float32), ids, 0.008),
            (X, clock, np.array([7, 7]), 0.008),
            (X, clock, np.array([-1, 7]), 0.008),
            (X, clock, np.array([2**32, 7], np.uint64), 0.008),
            (X, clock, ids, True),
        ]
        bad = X.copy()
        bad[0, 0, 0] = np.nan
        cases.append((bad, clock, ids, 0.008))
        with mock.patch.object(temporal, 'encode') as run:
            for args in cases:
                with self.assertRaises(ValueError):
                    pilot.encode_candidate(*args, profile='dp-linear')
            with self.assertRaises(MemoryError):
                pilot.encode_candidate(
                    X, clock, ids, 0.008, profile='dp-linear', max_work_bytes=1 << 20
                )
            with self.assertRaises(ValueError):
                pilot.encode_candidate(
                    X, clock, ids, 0.008, profile='dp-linear', max_work_bytes=128 << 20
                )
            with self.assertRaises(ValueError):
                pilot.encode_candidate(X, clock, ids, 0.008, profile='unknown')
            run.assert_not_called()

    def test_final_decoded_float32_error_is_authoritative(self):
        original = pilot.decode_archive

        def wrong(blob, **kwargs):
            record = original(blob, **kwargs)
            return replace(record, positions=(record.positions + 0.1).astype(np.float32))

        with mock.patch.object(pilot, 'decode_archive', side_effect=wrong):
            with self.assertRaisesRegex(ValueError, 'Euclidean error'):
                pilot.encode_candidate(
                    self.X, self.clock, self.ids, 0.008, profile='uniform-linear'
                )

    def test_singletons_constants_and_wide_integer_controls(self):
        for X, clock, ids, epsilon in [
            (np.ones((2, 1, 3), np.float32), np.array([0.123], np.float64), self.ids, 0.001),
            (np.ones((2, 6, 3), np.float32), np.linspace(0, 1, 6), self.ids, 0.001),
            (self.X[:1, :4], self.clock[:4], self.ids[:1], 1e-10),
        ]:
            widths = set()
            for profile in ('uniform-linear', 'dp-linear', 'dp-mixed', 'dp-count'):
                blob, metrics = pilot.encode_candidate(X, clock, ids, epsilon, profile=profile)
                arrays, _ = container.unpack(blob)
                widths.add(arrays['controls'].dtype.itemsize)
                self.assertTrue(metrics['audit_passed'])
                np.testing.assert_array_equal(pilot.decode_archive(blob).track_ids, ids)
            self.assertEqual(widths, {8} if epsilon == 1e-10 else {4})


if __name__ == '__main__':
    unittest.main()
