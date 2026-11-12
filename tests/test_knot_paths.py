"""Complete-packet objective, exact witnesses and finite search acceptance."""

from __future__ import annotations
from types import SimpleNamespace
import time
import unittest
from unittest import mock
import numpy as np
from benchmarks import knot_allocation as pilot, knot_paths
from trajectory_codec import container


def fixture():
    clock = np.linspace(0, 1, 12, dtype=np.float64) ** 1.3
    a = np.column_stack((clock, 0.3 * clock**2, 0.08 * np.sin(clock * 7)))
    b = np.column_stack(
        (clock * 0.3 + 0.7, 0.15 * np.maximum(clock - 0.37, 0), 0.09 * np.cos(clock * 9))
    )
    return np.asarray([a, b], np.float32), clock, np.array([4294967295, 17], np.uint32)


class KnotPathContracts(unittest.TestCase):
    def test_complete_packet_never_exceeds_any_unchanged_baseline_and_preserves_identity(self):
        x, clock, ids = fixture()
        eps = 0.008
        baseline = {
            p: pilot.encode_candidate(x, clock, ids, eps, profile=p)[0]
            for p in knot_paths.BASELINES
        }
        for k in (1, 4, 8):
            blob, m = knot_paths.encode_candidate(x, clock, ids, eps, k_paths=k)
            with self.subTest(k=k):
                self.assertLessEqual(len(blob), min(map(len, baseline.values())))
                self.assertEqual(m['complete_bytes'], len(blob))
                self.assertTrue(m['audit_passed'])
                self.assertTrue(m['full_coverage'])
                if m['chosen_witness'] in baseline:
                    self.assertEqual(blob, baseline[m['chosen_witness']])
                r = knot_paths.decode_archive(blob)
                self.assertEqual(r.positions.dtype, np.float32)
                self.assertEqual(r.times.tobytes(), clock.tobytes())
                self.assertEqual(r.track_ids.tobytes(), ids.tobytes())
                error = np.linalg.norm(
                    r.positions.astype(np.float64) - x.astype(np.float64), axis=2
                )
                self.assertLessEqual(float(error.max()), eps)
                self.assertAlmostEqual(m['max_error'], float(error.max()))
                self.assertAlmostEqual(m['rms_error'], float(np.sqrt(np.mean(error * error))))
                s = m['search']
                self.assertTrue(s['all_declared_search_completed'])
                self.assertTrue(s['final_winner_fresh_audit'])
                self.assertLessEqual(s['executed_packet_trials'], s['planned_packet_upper_bound'])
                self.assertLessEqual(s['planned_packet_upper_bound'], 128)
                self.assertEqual(s['fresh_trial_packet_audits'], s['executed_packet_trials'])
                if k == 1:
                    self.assertEqual(s['executed_packet_trials'], 3)

    def test_common_metadata_layout_and_all_payload_bytes_are_counted(self):
        x, clock, ids = fixture()
        blob, m = knot_paths.encode_candidate(x, clock, ids, 0.008, k_paths=4)
        arrays, metadata = container.unpack(blob)
        self.assertEqual(set(metadata), {'v', 'shape', 'origin', 'q', 'format', 'algorithm_id'})
        self.assertIn(metadata['algorithm_id'], (5, 6, 7))
        self.assertEqual(m['algorithm_id'], metadata['algorithm_id'])
        self.assertEqual(set(arrays), {*pilot.PAYLOAD_NAMES, 'times', 'track_ids'})
        self.assertEqual(m['preentropy_bytes'], sum(a.nbytes for a in arrays.values()))
        self.assertEqual(
            m['temporal_payload_bytes'], sum(arrays[k].nbytes for k in pilot.PAYLOAD_NAMES)
        )
        self.assertEqual(
            m['additive_arc_bytes'],
            5 * m['segments']
            + (m['stored_control_vectors'] - len(x)) * 3 * arrays['controls'].dtype.itemsize,
        )
        self.assertEqual(blob, container.pack(arrays, metadata, compression='zstd', level=3))
        self.assertEqual(m['options']['storage_layout'], 'absolute')
        self.assertEqual(m['options']['quantization_ratio'], 0.5)
        self.assertIn('not entropy-global', m['optimality_scope'])

    def test_dedup_reuses_size_witness_and_source_free_decoder_ignores_encoder(self):
        x, clock, ids = fixture()
        blob, m = knot_paths.encode_candidate(x, clock, ids, 0.008, k_paths=8)
        search = m['search']
        self.assertGreater(search['duplicate_path_proposals'], 0)
        self.assertEqual(
            search['executed_packet_trials'],
            3 + search['requested_path_proposals'] - search['duplicate_path_proposals'],
        )
        with mock.patch.object(
            knot_paths, 'encode_candidate', side_effect=AssertionError('decoder invoked encoder')
        ):
            r = knot_paths.decode_archive(blob)
        self.assertEqual(r.positions.shape, x.shape)

    def test_packet_cap_workspace_and_input_rejections_precede_seed_work(self):
        x, clock, ids = fixture()
        with mock.patch.object(
            pilot, 'encode_candidate', side_effect=AssertionError('encoded before preflight')
        ):
            for kwargs, error in (
                (dict(max_packet_trials=3, k_paths=8), ValueError),
                (dict(max_work_bytes=8 << 20), MemoryError),
                (dict(k_paths=2), ValueError),
                (dict(max_packet_trials=129), ValueError),
                (dict(wall_seconds=89), ValueError),
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(error):
                    knot_paths.encode_candidate(x, clock, ids, 0.008, **kwargs)

    def test_deadline_after_seed_work_cannot_return_partial_winner(self):
        x, clock, ids = fixture()

        class StopBeforeFirstProposal:
            def __init__(self, *a, **kw):
                self.start_cpu = 0.0
                self.deadline = time.monotonic() + 10
                self.calls = 0

            def remaining(self):
                self.calls += 1
                if self.calls >= 8:
                    raise TimeoutError('forced whole-search deadline')
                return 10.0, 90

            def cpu(self):
                return 0.0

        with mock.patch.object(knot_paths, 'Budget', StopBeforeFirstProposal):
            with self.assertRaisesRegex(TimeoutError, 'whole-search'):
                knot_paths.encode_candidate(x, clock, ids, 0.008, k_paths=4)

    def test_local_dp_state_can_progress_below_dp_even_when_global_greedy_is_better(self):
        # DP100 -> local90 -> local70 is required to beat the greedy80 seed.
        # Tying local advancement to the global winner would incorrectly stop.
        x = np.zeros((2, 2, 3), np.float32)
        clock = np.array([0.0, 1.0])
        ids = np.array([8, 3], np.uint32)
        metadata = pilot._metadata(x.shape, np.zeros(3), 1.0, 'dp-mixed')
        normal = dict(
            ends=np.array([1, 1], np.int32),
            degrees=np.ones(2, np.uint8),
            controls=np.zeros((4, 3), np.int32),
            run_segments=np.array([0, 1, 2], np.int64),
            run_controls=np.array([0, 2, 4], np.int64),
            times=clock,
            track_ids=ids,
        )
        costs = {(0, 0): 100, (1, 0): 90, (0, 1): 95, (1, 1): 70}
        packets = {}
        blobs = {'dp-mixed': b'D' * 100, 'greedy-mixed': b'G' * 80, 'dp-count': b'C' * 90}
        seed_codes = {'dp-mixed': (0, 0), 'greedy-mixed': (-1, -1), 'dp-count': (-2, -2)}
        for name, blob in blobs.items():
            packets[blob] = dict(normal, rankcode=np.array(seed_codes[name], np.int32))

        def seed(*a, profile, **kw):
            return blobs[profile], dict(
                preentropy_bytes=80,
                segments=2,
                stored_control_vectors=4,
                max_error=0.0,
                rms_error=0.0,
            )

        def unpack(blob, **kw):
            return packets[blob], dict(metadata)

        def payload(ranks=None):
            return dict(normal, rankcode=np.array((0, 0) if ranks is None else ranks, np.int32)), {}

        catalogue = SimpleNamespace(
            q=1.0,
            origin=np.zeros(3),
            runs=[SimpleNamespace(paths=(0, 1)), SimpleNamespace(paths=(0, 1))],
            evidence={},
            payload=payload,
        )

        def pack(arrays, m, **kw):
            code = tuple(arrays['rankcode'])
            size = costs[code]
            blob = ('P' + str(code)).encode().ljust(size, b'_')
            packets[blob] = arrays
            return blob

        quality = dict(passed=True, max_error=0.0, rms_error=0.0)
        from trajectory_codec.native import temporal_paths

        with mock.patch.object(pilot, 'encode_candidate', side_effect=seed), mock.patch.object(
            container, 'unpack', side_effect=unpack
        ), mock.patch.object(container, 'pack', side_effect=pack), mock.patch.object(
            container, 'packet_info', return_value=dict(header_bytes=10, payload_bytes=60)
        ), mock.patch.object(
            knot_paths, '_audit', return_value=(quality, 0.0, 0.0)
        ), mock.patch.object(
            knot_paths, '_signature', side_effect=lambda arrays, m: tuple(arrays['rankcode'])
        ), mock.patch.object(temporal_paths, 'build_catalogue', return_value=catalogue):
            blob, m = knot_paths.encode_candidate(x, clock, ids, 0.01, k_paths=4)
        self.assertEqual(len(blob), 70)
        self.assertEqual(m['chosen_witness'], 'k-path-catalogue')
        self.assertEqual(m['chosen_path_ranks'], [1, 1])
        self.assertEqual(m['search']['final_local_path_ranks'], [1, 1])


if __name__ == '__main__':
    unittest.main()
