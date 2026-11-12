"""Minimax-study packet/timing contracts; mock fits are not benchmark evidence."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import knot_allocation as native
from benchmarks import minimax_allocation as study


class MinimaxPacketContracts(unittest.TestCase):
    def test_ls_packet_matches_existing_same_grammar_dp_packet(self):
        clock = np.linspace(0.25, 1.25, 7)
        x = np.zeros((1, 7, 3), np.float32)
        x[0, :, 0] = np.linspace(0, 1, 7) ** 2
        ids = np.array([91], np.uint32)
        expected, _ = native.encode_candidate(x, clock, ids, 0.01, profile='dp-mixed')
        blob, metrics, witnesses = study.encode_candidate(x, clock, ids, 0.01, profile='ls-dp')
        self.assertEqual(blob, expected)
        self.assertEqual(witnesses, dict(baseline=expected, raw_proposal=expected))
        self.assertEqual(metrics['selected'], 'ls-incumbent')
        self.assertEqual(
            metrics['raw_proposal']['archive_sha256'], hashlib.sha256(expected).hexdigest()
        )
        self.assertIsNone(metrics['lp'])

    def test_equal_cost_larger_raw_packet_keeps_exact_accepted_incumbent(self):
        # Transparent structural fits isolate the complete-byte decision. This
        # is not a claim that LS chooses a redundant quadratic on zero data.
        x = np.zeros((1, 5, 3), np.float32)
        clock = np.arange(5, dtype=np.float64)
        ids = np.array([17], np.uint32)
        epsilon = 0.1
        q = epsilon * 0.5 / math.sqrt(3)
        baseline = dict(
            ends=np.array([4], np.int32),
            degrees=np.array([2], np.uint8),
            controls=np.zeros((3, 3), np.int32),
            run_segments=np.array([0, 1], np.int64),
            run_controls=np.array([0, 3], np.int64),
        )
        proposal = {k: a.copy() for k, a in baseline.items()}
        proposal['controls'][1, 0] = 1
        details = dict(format='polynomial-runs', q=q, origin=[0.0, 0.0, 0.0], lp={'calls': 3})
        with patch(
            'trajectory_codec.native.temporal_lp.encode_with_baseline',
            return_value=(proposal, details, baseline),
        ) as engine:
            blob, row, witnesses = study.encode_candidate(x, clock, ids, epsilon, profile='scan-lp')
        self.assertEqual(engine.call_count, 1)
        self.assertEqual(
            row['baseline']['additive_arc_bytes'], row['raw_proposal']['additive_arc_bytes']
        )
        self.assertGreaterEqual(
            row['raw_proposal']['complete_bytes'], row['baseline']['complete_bytes']
        )
        self.assertEqual(blob, witnesses['baseline'])
        self.assertEqual(row['selected'], 'ls-incumbent')
        self.assertEqual(row['lp']['calls'], 3)
        self.assertTrue(row['raw_proposal_audit']['audit_passed'])

    def test_lp_uses_frozen_options_and_identical_decoder_metadata(self):
        x = np.zeros((1, 5, 3), np.float32)
        clock = np.arange(5, dtype=np.float64)
        ids = np.array([31], np.uint32)
        from trajectory_codec import container
        from trajectory_codec.native import temporal

        arrays, details = temporal.encode(
            x, clock, np.ones((1, 5), bool), 0.01, method='dp-mixed', **study.TEMPORAL_OPTIONS
        )
        details = dict(details, lp={'calls': 0})
        with patch(
            'trajectory_codec.native.temporal_lp.encode_with_baseline',
            return_value=(arrays, details, arrays),
        ) as engine:
            blob, _, _ = study.encode_candidate(x, clock, ids, 0.01, profile='incumbent-lp')
        self.assertEqual(engine.call_args.kwargs['lp_strategy'], 'incumbent')
        for key, value in study.LP_OPTIONS.items():
            self.assertEqual(engine.call_args.kwargs[key], value)
        _, metadata = container.unpack(blob)
        self.assertEqual(metadata['algorithm_id'], native.PROFILES.index('dp-mixed') + 1)
        self.assertNotIn('lp', metadata)
        self.assertNotIn('profile', metadata)


class MinimaxStudyContracts(unittest.TestCase):
    @staticmethod
    def groups():
        enc = [
            dict(
                profile=p,
                status='pass',
                process_returncode=0,
                complete_bytes=123,
                archive_sha256=p + '-archive',
                encode_decoded_sha256=p + '-decoded',
                verified_encode_seconds=0.1,
            )
            for p in study.PROFILES
        ]
        decoder = dict(
            status='complete',
            process_returncode=0,
            source_loaded_after_all_decode_timers=True,
            candidates=[
                dict(
                    profile=p,
                    status='pass',
                    complete_bytes=123,
                    archive_sha256=p + '-archive',
                    decoded_sha256=p + '-decoded',
                    decode_seconds={'median': 0.01},
                    independent_audit={'audit_passed': True},
                )
                for p in study.PROFILES
            ],
        )
        return enc, decoder

    def test_three_distinct_matched_profiles(self):
        rows = study.merge_point(*self.groups(), dict(id='clip', initial_bbox_diagonal=10.0), 0.001)
        self.assertEqual(len(rows), 3)
        self.assertEqual(tuple(r['profile'] for r in rows), study.PROFILES)
        self.assertTrue(all(r['status'] == 'pass' and r['epsilon'] == 0.01 for r in rows))

    def test_abnormal_encode_cannot_contribute_winning_bytes(self):
        enc, decoder = self.groups()
        enc[1]['process_returncode'] = -9
        rows = study.merge_point(enc, decoder, dict(id='clip', initial_bbox_diagonal=1.0), 0.001)
        self.assertEqual(rows[1]['status'], 'failed')
        self.assertIsNone(rows[1]['complete_bytes'])
        self.assertIsNone(rows[1]['encoding'])
        self.assertEqual(rows[1]['failure_phase'], 'encoding')

    def test_mismatched_replay_or_length_cannot_win(self):
        for key in ('archive_sha256', 'decoded_sha256', 'complete_bytes'):
            with self.subTest(key=key):
                enc, decoder = self.groups()
                decoder['candidates'][0][key] = 'changed' if key != 'complete_bytes' else 124
                rows = study.merge_point(
                    enc, decoder, dict(id='clip', initial_bbox_diagonal=1.0), 0.001
                )
                self.assertEqual(rows[0]['status'], 'failed')
                self.assertIsNone(rows[0]['complete_bytes'])

    def test_source_loads_only_after_all_warm_and_timed_decodes(self):
        clock = np.arange(3, dtype=np.float64)
        ids = np.array([9], np.uint32)
        x = np.zeros((1, 3, 3), np.float32)
        restored = SimpleNamespace(positions=x, times=clock, track_ids=ids)
        events = []

        def decode(blob, *, max_work_bytes):
            self.assertNotIn('source', events)
            events.append('decode')
            return restored

        def load(sample):
            self.assertEqual(len(events), 12)
            events.append('source')
            return x, clock, ids

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            entries = []
            for profile in study.PROFILES:
                blob = profile.encode()
                path = folder / (profile + '.trc')
                path.write_bytes(blob)
                entries.append(
                    dict(
                        profile=profile,
                        archive_path=str(path),
                        complete_bytes=len(blob),
                        archive_sha256=hashlib.sha256(blob).hexdigest(),
                    )
                )
            with patch.object(study.native, 'decode_archive', side_effect=decode), patch.object(
                study, 'load_source', side_effect=load
            ):
                result = study.decode_worker(
                    dict(accepted=entries, sample={'id': 'fake'}, epsilon=0.01), folder
                )
        self.assertEqual(events, ['decode'] * 12 + ['source'])
        self.assertTrue(result['source_loaded_after_all_decode_timers'])
        self.assertTrue(all(r['status'] == 'pass' for r in result['candidates']))

    def test_tampered_packet_rejected_before_source_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'packet.trc'
            path.write_bytes(b'changed')
            entry = dict(
                profile='ls-dp',
                archive_path=str(path),
                complete_bytes=7,
                archive_sha256=hashlib.sha256(b'original').hexdigest(),
            )
            with patch.object(study, 'load_source') as source:
                with self.assertRaisesRegex(ValueError, 'packet changed'):
                    study.decode_worker(dict(accepted=[entry]), folder)
                source.assert_not_called()


if __name__ == '__main__':
    unittest.main()
