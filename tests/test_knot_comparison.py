"""Allocation guarantees and bounded comparison/timing contracts."""

import hashlib
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from benchmarks import knot_allocation as pilot
from benchmarks import knot_comparison as study


class NativeAllocationTheoryContracts(unittest.TestCase):
    def test_farthest_mixed_greedy_can_cost_more_than_two_linear_pieces(self):
        clock = np.array([0.0, 0.5, 1.0, 1.5, 2.0], np.float64)
        x = np.zeros((1, 5, 3), np.float32)
        x[0, :, 2] = [1.0, 0.5, 0.0, 0.5, 1.0]
        ids = np.array([17], np.uint32)
        epsilon = 2 * math.sqrt(3) * 2**-10
        dp, dm = pilot.encode_candidate(x, clock, ids, epsilon, profile='dp-mixed')
        greedy, gm = pilot.encode_candidate(x, clock, ids, epsilon, profile='greedy-mixed')
        self.assertEqual(dm['segments'], 2)
        self.assertEqual(dm['degree_histogram'], {'0': 0, '1': 2, '2': 0, '3': 0})
        self.assertEqual(dm['additive_arc_bytes'], 34)
        self.assertEqual(gm['segments'], 2)
        self.assertEqual(gm['degree_histogram'], {'0': 0, '1': 1, '2': 0, '3': 1})
        self.assertEqual(gm['additive_arc_bytes'], 58)
        for blob in (dp, greedy):
            restored = pilot.decode_archive(blob)
            self.assertLessEqual(
                float(np.linalg.norm(restored.positions - x, axis=2).max()), epsilon
            )

    def test_rejected_least_squares_proposal_does_not_prove_arc_infeasible(self):
        from trajectory_codec import container
        from trajectory_codec.native import temporal

        clock = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float64)
        x = np.zeros((1, 5, 3), np.float32)
        x[0, 2, 2] = 1.0
        ids = np.array([29], np.uint32)
        epsilon = 0.47
        x64, endpoints, origin, q, qmax, dtype = pilot._quantization(x, epsilon)
        temporary = np.zeros((4, 3), np.int64)
        chosen = np.zeros_like(temporary)
        admitted = temporal.kernels._best_candidate(
            x64[0],
            clock,
            endpoints[0],
            origin,
            q,
            qmax,
            True,
            epsilon,
            0,
            4,
            True,
            temporary,
            chosen,
        )
        self.assertEqual(admitted, -1)
        # A different quantized quadratic in precisely the same grammar passes:
        # endpoints zero, middle Bezier handle 8q along the third coordinate.
        arrays = dict(
            ends=np.array([4], np.int32),
            degrees=np.array([2], np.uint8),
            controls=np.array([[0, 0, 0], [0, 0, 8], [0, 0, 0]], dtype),
            run_segments=np.array([0, 1], np.int64),
            run_controls=np.array([0, 3], np.int64),
            times=clock,
            track_ids=ids,
        )
        blob = container.pack(
            arrays, pilot._metadata(x.shape, origin, q, 'dp-mixed'), compression='zstd', level=3
        )
        restored = pilot.decode_archive(blob)
        error = np.linalg.norm(restored.positions.astype(np.float64) - x.astype(np.float64), axis=2)
        self.assertLess(float(error.max()), epsilon)
        self.assertGreater(float(error.max()), 0.45)


class ComparisonContracts(unittest.TestCase):
    @staticmethod
    def candidate(family, profile):
        return dict(
            family=family,
            profile=profile,
            status='pass',
            complete_bytes=123,
            verified_encode_seconds=0.2,
            decode_seconds={'median': 0.01},
            archive_sha256='a' * 64,
            encode_decoded_sha256='b' * 64,
            decoded_sha256='b' * 64,
            independent_audit=dict(max_error=0.0, audit_passed=True),
        )

    def groups(self):
        native = [self.candidate('native', p) for p in study.NATIVE_PROFILES]
        author = [self.candidate('splineop', p) for p in study.AUTHOR_PROFILES]
        group = lambda rows: dict(status='complete', process_returncode=0, candidates=rows)
        decoder = group([dict(r) for r in native + author])
        decoder['source_loaded_after_all_decode_timers'] = True
        return group(native), group(author), decoder

    def test_complete_point_has_nine_distinct_matched_policy_rows(self):
        rows = study.merge_point(*self.groups(), dict(id='clip', initial_bbox_diagonal=10.0), 0.001)
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({(r['method'], r['profile']) for r in rows}), 9)
        self.assertTrue(all(r['status'] == 'pass' and r['epsilon'] == 0.01 for r in rows))
        self.assertTrue(all(r['source_loaded_after_all_decode_timers'] for r in rows))

    def test_abnormal_group_cannot_advertise_partial_winning_bytes(self):
        native, author, decoder = self.groups()
        author.update(process_returncode=-9, status='budget_failure')
        rows = study.merge_point(
            native, author, decoder, dict(id='clip', initial_bbox_diagonal=10.0), 0.001
        )
        failed = [r for r in rows if r['method'] == 'splineop']
        self.assertEqual(len(failed), 2)
        self.assertTrue(
            all(
                r['complete_bytes'] is None
                and r['encoding'] is None
                and r['failure_phase'] == 'encoding'
                for r in failed
            )
        )
        self.assertEqual(sum(r['status'] == 'pass' for r in rows), 7)

    def test_decode_rejection_nulls_bytes_even_after_successful_encode(self):
        native, author, decoder = self.groups()
        decoder['candidates'][0].update(status='failed', complete_bytes=None)
        rows = study.merge_point(
            native, author, decoder, dict(id='clip', initial_bbox_diagonal=10.0), 0.001
        )
        self.assertEqual(rows[0]['status'], 'failed')
        self.assertIsNone(rows[0]['complete_bytes'])
        self.assertIsNone(rows[0]['verified_encode_seconds'])
        self.assertEqual(rows[0]['failure_phase'], 'source-free-decode')

    def test_source_free_replay_must_match_packet_and_geometry_witnesses(self):
        for key in ('archive_sha256', 'decoded_sha256'):
            native, author, decoder = self.groups()
            decoder['candidates'][0][key] = 'c' * 64
            rows = study.merge_point(
                native, author, decoder, dict(id='clip', initial_bbox_diagonal=10.0), 0.001
            )
            self.assertEqual(rows[0]['status'], 'failed')
            self.assertIsNone(rows[0]['complete_bytes'])
            self.assertIn('witness differs', rows[0]['error'])

    def test_source_arrays_load_only_after_all_warm_and_timed_decodes(self):
        clock = np.arange(3, dtype=np.float64)
        ids = np.array([19], np.uint32)
        x = np.zeros((1, 3, 3), np.float32)
        record = SimpleNamespace(positions=x, times=clock, track_ids=ids)
        events = []

        def decode(family, blob, work):
            self.assertNotIn('source', events)
            self.assertGreaterEqual(work, 8 << 20)
            events.append('decode')
            return record

        def load(sample):
            events.append('source')
            self.assertEqual(events.count('decode'), 8)
            return x, clock, ids

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            entries = []
            for family, profile in (('native', 'dp-mixed'), ('splineop', 'observed')):
                blob = (family + '-fake-source-free-packet').encode()
                path = folder / (family + '.trc')
                path.write_bytes(blob)
                entries.append(
                    dict(
                        family=family,
                        profile=profile,
                        archive_path=str(path),
                        archive_sha256=hashlib.sha256(blob).hexdigest(),
                        complete_bytes=len(blob),
                    )
                )
            q = dict(accepted=entries, sample={'id': 'synthetic'}, epsilon=0.01)
            with patch.object(study, 'decode', side_effect=decode), patch.object(
                study, 'load_source', side_effect=load
            ):
                out = study.decode_group(q, folder)
        self.assertEqual(events, ['decode'] * 8 + ['source'])
        self.assertTrue(out['source_loaded_after_all_decode_timers'])
        self.assertTrue(
            all(
                r['status'] == 'pass' and len(r['decode_repetitions']) == 3
                for r in out['candidates']
            )
        )

    def test_changed_accepted_packet_is_rejected_before_source_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'x.trc'
            path.write_bytes(b'changed')
            entry = dict(
                family='splineop',
                profile='observed',
                archive_path=str(path),
                archive_sha256=hashlib.sha256(b'original').hexdigest(),
                complete_bytes=7,
            )
            with patch.object(study, 'load_source') as load:
                with self.assertRaisesRegex(ValueError, 'archive changed'):
                    study.decode_group(dict(accepted=[entry]), folder)
                load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
