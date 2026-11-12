"""Finite RD protocol and paired transport contracts, without field datasets."""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from benchmarks import rd_sweep as rd, unified
from trajectory_codec import container


class RDSweepContracts(unittest.TestCase):
    def paired(self, folder):
        record = SimpleNamespace(
            positions=np.zeros((1, 3, 3), np.float32),
            times=np.arange(3, dtype=np.float64),
            valid=np.ones((1, 3), bool),
            track_ids=np.array([17], np.uint32),
            organ_labels=np.array([2], np.uint32),
        )
        plain = container.pack(
            dict(a=np.arange(9, dtype=np.int32)), dict(v=1), compression='zstd', level=3
        )
        path = folder / 'plain.trc'
        path.write_bytes(plain)
        compact = rd.make_compact(plain, folder)
        q = dict(
            corpus='growfields',
            sample=dict(shape=[1, 3, 3]),
            pair_index=1,
            definition={},
            authors={},
            epsilon=0.5,
            archive_path=str(path),
            complete_bytes=len(plain),
            archive_sha256=hashlib.sha256(plain).hexdigest(),
            compact=compact,
            encode_decoded_sha256=rd.grow.decoded_digest(record),
        )
        return q, record, plain, Path(compact['archive_path']).read_bytes()

    def test_finite_grids_cover_every_original_method_and_field(self):
        samples = [dict(id=str(i), split='evaluation') for i in range(6)]
        mesh = rd.finite_plan('cloth', samples, unified.definitions())
        self.assertEqual(len(mesh), 144)
        self.assertEqual(len({(s['id'], e, m) for s, e, m in mesh}), 144)
        self.assertEqual({e for _, e, _ in mesh}, set(rd.MESH_RATIOS))
        grow = rd.finite_plan(
            'growfields', [dict(id='grow', initial_bbox_diagonal=128.0)], rd.grow.definitions()
        )
        self.assertEqual(len(grow), 65)
        self.assertEqual({e * 128 for _, e, _ in grow}, set(rd.GROW_EPSILONS))
        self.assertEqual(len({(e, m) for _, e, m in grow}), 65)

    def test_new_grid_does_not_mutate_original_worker_constants(self):
        self.assertEqual(unified.RATIOS, (0.0001, 0.0005, 0.001))
        self.assertEqual(unified.REPEATS, 3)
        self.assertEqual(rd.grow.EPSILON, 0.5)
        self.assertEqual(rd.ENCODE_REPEATS, 1)
        self.assertEqual(rd.DECODE_REPEATS, 3)
        self.assertEqual(
            [rd.limits(c)['study_wall_seconds'] for c in ('cloth', 'dt4d', 'growfields')],
            [1500, 1500, 900],
        )

    def test_compact_preserves_exact_plain_witness_and_wrapper_only_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record, plain, compact = self.paired(Path(tmp))
            from trajectory_codec import archive_envelope

            self.assertEqual(archive_envelope.unwrap(compact), plain)
            self.assertEqual(q['compact']['original_archive_sha256'], q['archive_sha256'])
            self.assertEqual(len(q['compact']['wrapper_seconds']['samples']), 1)
            self.assertIn('excluded', q['compact']['timing_scope'])

    def test_both_transport_timers_finish_before_any_source_arrays_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record, plain, compact = self.paired(Path(tmp))
            events = []

            def decode(*args):
                self.assertNotIn('source', events)
                events.append('decode')
                return record

            def source(*args):
                self.assertEqual(events.count('decode'), 8)
                events.append('source')
                return ()

            with mock.patch.object(rd, 'decode_call', side_effect=decode), mock.patch.object(
                rd, 'load_source', side_effect=source
            ), mock.patch.object(rd, 'audit_source', return_value=dict(audit_passed=True)):
                result = rd.decode_phase(q)
            self.assertEqual(events, ['decode'] * 8 + ['source'])
            self.assertTrue(result['source_loaded_after_all_decode_timers'])
            self.assertTrue(result['compact']['decoded_bitwise_equal'])
            self.assertEqual(len(result['decode_repetitions']), 3)
            self.assertEqual(len(result['compact']['decode_repetitions']), 3)

    def test_compact_decode_failure_does_not_erase_valid_plain(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record, plain, compact = self.paired(Path(tmp))
            events = []

            def decode(corpus, definition, authors, blob, work):
                self.assertNotIn('source', events)
                events.append('decode')
                if blob == compact:
                    raise ValueError('explicit optional mode failure')
                return record

            def source(*args):
                events.append('source')
                return ()

            with mock.patch.object(rd, 'decode_call', side_effect=decode), mock.patch.object(
                rd, 'load_source', side_effect=source
            ), mock.patch.object(rd, 'audit_source', return_value=dict(audit_passed=True)):
                result = rd.decode_phase(q)
            self.assertEqual(result['status'], 'pass')
            self.assertEqual(result['compact']['status'], 'failed')
            self.assertIsNone(result['compact']['complete_bytes'])
            self.assertEqual(events, ['decode'] * 5 + ['source'])

    def test_plain_decode_failure_can_leave_independently_audited_compact(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record, plain, compact = self.paired(Path(tmp))
            events = []

            def decode(corpus, definition, authors, blob, work):
                self.assertNotIn('source', events)
                events.append('decode')
                if blob == plain:
                    raise ValueError('explicit plain mode failure')
                return record

            def source(*args):
                events.append('source')
                return ()

            with mock.patch.object(rd, 'decode_call', side_effect=decode), mock.patch.object(
                rd, 'load_source', side_effect=source
            ), mock.patch.object(rd, 'audit_source', return_value=dict(audit_passed=True)):
                result = rd.decode_phase(q)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['compact']['status'], 'pass')
            self.assertTrue(result['compact']['matches_encoded_output'])
            self.assertIsNone(result['compact']['decoded_bitwise_equal'])
            self.assertEqual(events, ['decode'] * 5 + ['source'])

    def test_corrupt_optional_compact_packet_does_not_erase_valid_plain(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record, plain, compact = self.paired(Path(tmp))
            Path(q['compact']['archive_path']).write_bytes(b'corrupt')
            with mock.patch.object(rd, 'decode_call', return_value=record), mock.patch.object(
                rd, 'load_source', return_value=()
            ), mock.patch.object(rd, 'audit_source', return_value=dict(audit_passed=True)):
                result = rd.decode_phase(q)
            self.assertEqual(result['status'], 'pass')
            self.assertEqual(result['compact']['status'], 'failed')
            self.assertIsNone(result['compact']['complete_bytes'])

    def test_changed_encoded_output_is_ineligible_even_with_a_passing_mock_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record, plain, compact = self.paired(Path(tmp))
            record.positions[0, 0, 0] = 1
            with mock.patch.object(rd, 'decode_call', return_value=record), mock.patch.object(
                rd, 'load_source', return_value=()
            ), mock.patch.object(rd, 'audit_source', return_value=dict(audit_passed=True)):
                result = rd.decode_phase(q)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['compact']['status'], 'failed')
            self.assertIsNone(result['complete_bytes'])

    def test_independent_compact_witness_cannot_escape_an_abnormal_whole_worker(self):
        a = dict(
            method='temporal',
            sample_id='grow',
            epsilon_ratio=0.01,
            epsilon=0.5,
            status='pass',
            complete_bytes=100,
            archive_sha256='plain',
            encode_decoded_sha256='positions',
            metrics={},
            compact=dict(
                status='pass',
                complete_bytes=80,
                archive_sha256='compact',
                original_archive_sha256='plain',
            ),
        )
        b = dict(
            status='failed',
            complete_bytes=None,
            process_returncode=2,
            compact=dict(
                status='pass',
                complete_bytes=80,
                archive_sha256='compact',
                matches_encoded_output=True,
                exact_inner_bytes=True,
                source_loaded_after_all_decode_timers=True,
            ),
        )
        result = rd.merge_case(a, b, 'growfields')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['compact']['status'], 'pass')
        b['process_returncode'] = -9
        result = rd.merge_case(a, b, 'growfields')
        self.assertEqual(result['compact']['status'], 'failed')
        self.assertIsNone(result['compact']['complete_bytes'])


if __name__ == '__main__':
    unittest.main()
