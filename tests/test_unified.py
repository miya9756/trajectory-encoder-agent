"""Measurement boundary and failure accounting contracts, without real jobs."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from benchmarks import unified


class UnifiedContracts(unittest.TestCase):
    def test_fixed_methods_and_bounded_plan(self):
        methods = unified.definitions()
        self.assertEqual(len(methods), 12)
        self.assertEqual(methods['hrtc']['profile'], 'qp25')
        self.assertEqual(methods['mdz']['profile'], 'adp-full')
        self.assertEqual(methods['selector-four']['options']['model_storage'], 'auto-bitplanes')
        self.assertEqual(unified.LIMITS['worker_hard_address_space_bytes'], 768 << 20)
        self.assertLessEqual(unified.LIMITS['concurrent_effective_address_space_bytes'], 2 << 30)
        self.assertEqual(unified.LIMITS['trial_cpu_upper_bound_seconds'], 90)
        self.assertEqual(unified.LIMITS['trial_wall_seconds'], 90)
        self.assertEqual(unified.LIMITS['study_wall_seconds'], 2700)
        methods['hrtc']['profile'] = 'bad'
        self.assertEqual(unified.definitions()['hrtc']['profile'], 'qp25')

    def test_common_warmup_is_an_isolated_child_in_the_same_process_group(self):
        def run(command, **kwargs):
            self.assertEqual(command[-1], '--warmup-worker')
            self.assertNotIn('start_new_session', kwargs)
            self.assertNotIn('preexec_fn', kwargs)
            self.assertEqual(kwargs['timeout'], 30)
            kwargs['stdout'].write(
                json.dumps(dict(status='pass', numba_threads=1, numba_threading_layer='omp')) + '\n'
            )
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(unified.subprocess, 'run', side_effect=run):
                result = unified.common_warmup(Path(directory) / 'warmup.log')
        self.assertEqual(result['observed']['numba_threading_layer'], 'omp')
        self.assertEqual(result['process_returncode'], 0)

    def test_failed_or_timed_out_warmup_cannot_become_a_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'warmup.log'
            with mock.patch.object(
                unified.subprocess, 'run', return_value=SimpleNamespace(returncode=2)
            ):
                with self.assertRaisesRegex(RuntimeError, 'exited abnormally'):
                    unified.common_warmup(path)
            with mock.patch.object(
                unified.subprocess,
                'run',
                side_effect=unified.subprocess.TimeoutExpired('warmup', 30),
            ):
                with self.assertRaisesRegex(TimeoutError, 'exceeded 30'):
                    unified.common_warmup(path)

    def test_process_record_keeps_startup_and_warmup_costs_separate(self):
        row = dict(
            status='pass',
            setup_seconds=0.2,
            warmup_seconds=0.3,
            elapsed_seconds=5.0,
            warmup_report=dict(seconds=0.3),
            cpu_seconds=4.0,
        )
        self.assertEqual(unified._process_record(row), row)

    def test_encoding_clock_encloses_public_api_fresh_decode_and_audit(self):
        events = []

        def clock():
            events.append('clock')
            return float(len(events))

        def encode():
            events.append('whole-public-encode')
            return b'packet', dict(complete_bytes=6, audit_passed=True, full_coverage=True)

        def decode(blob):
            events.append('fresh-decode')
            self.assertEqual(blob, b'packet')
            return 'geometry'

        def audit(geometry):
            events.append('audit')
            self.assertEqual(geometry, 'geometry')
            return dict(full_coverage=True)

        blob, metrics, quality, seconds = unified.verified_encode(
            encode, decode, audit, timer=clock
        )
        self.assertEqual(events, ['clock', 'whole-public-encode', 'fresh-decode', 'audit', 'clock'])
        self.assertEqual(seconds, 4.0)
        self.assertEqual(blob, b'packet')

    def test_bad_packet_or_failed_audit_cannot_return_latency(self):
        decode = mock.Mock()
        audit = mock.Mock(side_effect=ValueError('bad original-source error'))
        good = lambda: (b'x', dict(complete_bytes=1, audit_passed=True, full_coverage=True))
        with self.assertRaisesRegex(ValueError, 'bad original-source'):
            unified.verified_encode(good, decode, audit)
        decode.reset_mock()
        with self.assertRaises(ValueError):
            unified.verified_encode(
                lambda: (b'x', dict(complete_bytes=2, audit_passed=True, full_coverage=True)),
                decode,
                audit,
            )
        decode.assert_not_called()

    def test_decoder_has_exactly_one_unmeasured_and_three_timed_calls(self):
        calls = []
        ticks = iter(range(20))

        def clock():
            calls.append('clock')
            return next(ticks)

        def decode(blob):
            calls.append('decode')
            self.assertEqual(blob, b'archive')
            return object()

        with mock.patch.object(unified.gc, 'collect'):
            restored, reps, warm = unified.timed_decodes(
                b'archive', decode, timer=clock, fingerprint=lambda record: 'identical-geometry'
            )
        self.assertEqual(calls, ['clock', 'decode', 'clock'] * 4)
        self.assertEqual([r['decode_seconds'] for r in reps], [1, 1, 1])
        self.assertEqual(warm['seconds'], 1)
        self.assertEqual([r['decoded_sha256'] for r in reps], ['identical-geometry'] * 3)
        self.assertIsNotNone(restored)

    def test_decode_repeat_geometry_cannot_escape_final_source_audit(self):
        fingerprints = iter(['warmup', 'warmup', 'changed'])
        with self.assertRaisesRegex(ValueError, 'Repeated decoder geometry changed'):
            unified.timed_decodes(
                b'archive', lambda blob: object(), fingerprint=lambda record: next(fingerprints)
            )

    def test_whole_selector_call_forwards_all_four_members_and_no_witness(self):
        module = SimpleNamespace(encode_candidate=mock.Mock(return_value=('blob', 'metrics')))
        definition = unified.definitions()['selector-four']
        with mock.patch.object(unified.importlib, 'import_module', return_value=module):
            self.assertEqual(
                unified.encode_call(
                    definition, {'mdz': {'binary': 'author'}}, 'x', 'clock', 'faces', 0.1
                ),
                ('blob', 'metrics'),
            )
        kwargs = module.encode_candidate.call_args.kwargs
        self.assertEqual(kwargs['model_profile'], 'lattice')
        self.assertEqual(kwargs['ordering_profile'], 'morton')
        self.assertEqual(kwargs['combined_profile'], 'morton-lattice')
        self.assertNotIn('native_witness', kwargs)

    def test_partial_phase_does_not_get_pooled_storage_credit(self):
        encoding = dict(
            method='test',
            sample_id='clip',
            epsilon_ratio=0.0005,
            epsilon=0.1,
            status='pass',
            complete_bytes=10,
            encode_repetitions=[dict(verified_encode_seconds=1.0)],
            archive_sha256='hash',
            metrics={},
        )
        for decoding in (None, dict(status='budget_failure', complete_bytes=None)):
            row = unified.merge_case(encoding, decoding)
            self.assertEqual(row['status'], 'failed')
            self.assertIsNone(row['complete_bytes'])
        decoding = dict(
            status='pass',
            complete_bytes=10,
            independent_audit=dict(full_coverage=True),
            decode_seconds=dict(median=0.2),
            decode_repetitions=[dict(decode_seconds=0.2)],
            source_loaded_after_all_decode_timers=True,
        )
        row = unified.merge_case(encoding, decoding)
        self.assertEqual(row['status'], 'pass')
        self.assertEqual(row['complete_bytes'], 10)

    def test_summary_reports_descriptive_median_and_range(self):
        self.assertEqual(
            unified.summary([3.0, 1.0, 2.0]),
            dict(median=2.0, minimum=1.0, maximum=3.0, samples=[3.0, 1.0, 2.0]),
        )
        for values in ([], [True], [float('nan')], [-1.0]):
            with self.assertRaises(ValueError):
                unified.summary(values)


if __name__ == '__main__':
    unittest.main()
