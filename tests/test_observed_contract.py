"""Independent field-acceptance contracts using tiny synthetic observations.

These checks inject failures at codec/decode boundaries. They do not invoke an
external author executable or open a real trajectory field.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import archive, observed
from trajectory_codec import archive_envelope


class IndependentObservedContracts(unittest.TestCase):
    def setUp(self):
        self.times = np.array(
            [-2.0, -0.0, 0.13, 0.3, 0.7, 1.2, 1.4, 2.0, 2.9, 4.0, 6.0], np.float64
        )
        seed = np.arange(18, dtype=np.float64).reshape(6, 3) / 5
        self.X = (seed[:, None, :] + self.times[None, :, None] * 0.07).astype(np.float32)
        self.valid = np.ones((6, 11), bool)
        self.valid[1, :3] = False  # birth
        self.valid[2, 7:] = False  # retirement
        self.valid[3, 3:8] = False  # two visible intervals
        self.valid[4] = False
        self.valid[4, 5] = True
        self.valid[5] = False  # persistent empty row
        self.X[~self.valid] = np.nan
        self.ids = np.array([90, 2, 81, 7, 1, 2**32 - 1], np.uint32)
        self.labels = np.array([-9, 4, 4, 2, 7, -1], np.int16)
        self.epsilon = 0.01
        # Source drift has its own integration checks. Do not let concurrent
        # source authoring make these synthetic acceptance tests nondeterministic.
        patcher = mock.patch.object(
            observed, 'source_fingerprints', return_value={'synthetic': 'contract-v1'}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def kwargs(self, **extra):
        return dict(
            track_ids=self.ids,
            organ_labels=self.labels,
            max_work_bytes=128 << 20,
            wall_seconds=10.0,
            **extra,
        )

    def record(self, **changes):
        result = SimpleNamespace(
            positions=self.X.copy(),
            times=self.times.copy(),
            valid=self.valid.copy(),
            track_ids=self.ids.copy(),
            organ_labels=self.labels.copy(),
        )
        result.__dict__.update(changes)
        return result

    def audit(self, record, *, X=None, times=None, ids=None, labels='original', epsilon=None):
        return observed.audit_record(
            self.X if X is None else X,
            self.times if times is None else times,
            self.valid,
            record,
            self.epsilon if epsilon is None else epsilon,
            track_ids=self.ids if ids is None else ids,
            organ_labels=self.labels if labels == 'original' else labels,
        )

    def accepted_packet(self):
        return observed.encode_candidate(
            self.X, self.times, self.valid, self.epsilon, candidate='native-delta', **self.kwargs()
        )[0]

    def test_tiled_audit_covers_multiruns_and_ignores_unobserved_source_values(self):
        source = self.X.astype(np.float64)
        source[~self.valid] = np.inf
        restored = self.X.astype(np.float64)
        restored[0, 0] += [0.003, 0.004, 0.0]
        result = self.audit(self.record(positions=restored), X=source)
        count = int(self.valid.sum())
        self.assertEqual(result['visible_samples'], count)
        self.assertEqual(result['original_track_rows'], 6)
        self.assertAlmostEqual(result['max_error'], 0.005, places=12)
        self.assertAlmostEqual(result['rms_error'], 0.005 / math.sqrt(count), places=12)
        self.assertTrue(result['full_coverage'])

    def test_every_identity_coverage_or_source_dtype_drift_fails_acceptance(self):
        def shifted(record):
            record.positions[0, 0, 0] += 1.0

        def removed(record):
            record.valid[0, 0] = False
            record.positions[0, 0] = np.nan

        def invented(record):
            record.valid[1, 0] = True
            record.positions[1, 0] = 0.0

        def hidden_value(record):
            record.positions[1, 0] = 0.0

        def zero_sign(record):
            record.times[1] = 0.0

        def id_type(record):
            record.track_ids = record.track_ids.astype(np.uint64)

        def label_type(record):
            record.organ_labels = record.organ_labels.astype(np.int32)

        def missing_labels(record):
            record.organ_labels = None

        def source_type(record):
            record.positions = record.positions.astype(np.float64)

        for change in (
            shifted,
            removed,
            invented,
            hidden_value,
            zero_sign,
            id_type,
            label_type,
            missing_labels,
            source_type,
        ):
            with self.subTest(change=change.__name__):
                record = self.record()
                change(record)
                with self.assertRaises(ValueError):
                    self.audit(record)

    def test_standalone_audit_rejects_invalid_epsilon_and_original_identity(self):
        for epsilon in (float('nan'), float('inf'), 0.0, -1.0, True):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                self.audit(self.record(), epsilon=epsilon)
        for clock in (np.full(11, np.nan), np.ones(11), self.times[::-1].copy()):
            with self.subTest(clock=clock.tolist()), self.assertRaises(ValueError):
                self.audit(self.record(times=clock.copy()), times=clock)
        duplicate = self.ids.copy()
        duplicate[1] = duplicate[0]
        with self.assertRaises(ValueError):
            self.audit(self.record(track_ids=duplicate.copy()), ids=duplicate)

    def test_absent_labels_cannot_be_replaced_by_an_invented_zero_category(self):
        record = self.record(organ_labels=None)
        self.assertTrue(self.audit(record, labels=None)['audit_passed'])
        record.organ_labels = np.zeros(6, np.uint32)
        with self.assertRaises(ValueError):
            self.audit(record, labels=None)

    def test_candidate_requires_fresh_common_decode_not_encoder_claims(self):
        real_decode = archive.decode_archive

        def corrupt(blob, **kwargs):
            record = real_decode(blob, **kwargs)
            record.times[1] = 0.0  # Numeric equality holds; IEEE identity differs.
            return record

        with mock.patch.object(archive, 'decode_archive', side_effect=corrupt):
            with self.assertRaises(ValueError):
                observed.encode_candidate(
                    self.X,
                    self.times,
                    self.valid,
                    self.epsilon,
                    candidate='native-delta',
                    **self.kwargs(),
                )

    def test_selected_winner_receives_an_additional_final_decode(self):
        real_decode = archive.decode_archive
        calls = []

        def corrupt_late(blob, **kwargs):
            calls.append(len(blob))
            record = real_decode(blob, **kwargs)
            if len(calls) == 2:
                record.positions[0, 0, 0] += 1.0
            return record

        with mock.patch.object(archive, 'decode_archive', side_effect=corrupt_late):
            with self.assertRaises(observed.FieldSelectionFailure) as failure:
                observed.select_field_encoder(
                    self.X,
                    self.times,
                    self.valid,
                    self.epsilon,
                    candidates=['native-delta'],
                    **self.kwargs(),
                )
        self.assertEqual(len(calls), 2)
        self.assertEqual(failure.exception.plan['status'], 'failed')
        self.assertIsNone(failure.exception.plan['selected'])

    def test_float64_keeps_dtype_and_skips_authors_without_calling_them(self):
        from trajectory_codec.author import reference_observed, reference_observed_mdz

        source = self.X.astype(np.float64)
        with mock.patch.object(reference_observed, 'encode_candidate') as direct, mock.patch.object(
            reference_observed_mdz, 'encode_candidate'
        ) as spatial:
            blob, plan = observed.select_field_encoder(
                source,
                self.times,
                self.valid,
                self.epsilon,
                candidates=['native-delta', 'mdz', 'mdz-lattice', 'hrtc'],
                **self.kwargs(),
            )
        direct.assert_not_called()
        spatial.assert_not_called()
        decoded = archive.decode_archive(blob)
        self.assertEqual(decoded.positions.dtype, source.dtype)
        self.assertEqual(plan['selected']['label'], 'native-delta')
        self.assertEqual(
            [row['status'] for row in plan['candidates']], ['pass', 'skipped', 'skipped', 'skipped']
        )
        for row in plan['candidates'][1:]:
            self.assertEqual(row['skip_reason'], 'incompatible_dtype')
            self.assertIsNone(row['complete_bytes'])

    def test_failed_candidate_has_null_bytes_and_cannot_hide_a_later_winner(self):
        original = observed._encode_inner

        def failing(candidate, *args):
            if candidate['label'] == 'native-delta':
                raise MemoryError('synthetic bounded-work failure')
            return original(candidate, *args)

        with mock.patch.object(observed, '_encode_inner', side_effect=failing):
            blob, plan = observed.select_field_encoder(
                self.X,
                self.times,
                self.valid,
                self.epsilon,
                candidates=['native-delta', 'native-raw'],
                **self.kwargs(),
            )
        self.assertEqual(plan['selected']['label'], 'native-raw')
        self.assertEqual(plan['selected']['complete_bytes'], len(blob))
        failed = plan['candidates'][0]
        self.assertEqual(failed['status'], 'budget_failure')
        self.assertFalse(failed['passed'])
        self.assertIsNone(failed['complete_bytes'])

    def test_actual_complete_bytes_stable_ties_and_incumbent_work_accounting(self):
        packet = self.accepted_packet()
        work = []

        def encode(candidate, source, epsilon, binaries, batch, budget, wall):
            work.append(budget)
            return packet, {'complete_bytes': len(packet)}

        with mock.patch.object(observed, '_encode_inner', side_effect=encode):
            blob, plan = observed.select_field_encoder(
                self.X,
                self.times,
                self.valid,
                self.epsilon,
                candidates=['native-delta', 'native-raw'],
                **self.kwargs(),
            )
        self.assertEqual(blob, packet)
        self.assertEqual(plan['selected']['label'], 'native-delta')
        self.assertEqual(work[0], (128 << 20) - plan['limits']['own_workspace_bytes'])
        self.assertEqual(work[1], work[0] - len(packet))
        with mock.patch.object(
            observed, '_encode_inner', return_value=(packet, {'complete_bytes': len(packet) - 1})
        ):
            with self.assertRaises(ValueError):
                observed.encode_candidate(
                    self.X,
                    self.times,
                    self.valid,
                    self.epsilon,
                    candidate='native-delta',
                    **self.kwargs(),
                )

    def test_compact_objective_preserves_exact_inner_and_original_observations(self):
        plain = self.accepted_packet()
        compact, metrics = observed.encode_candidate(
            self.X,
            self.times,
            self.valid,
            self.epsilon,
            candidate='native-delta',
            objective='compact',
            **self.kwargs(),
        )
        self.assertTrue(archive_envelope.is_envelope(compact))
        self.assertEqual(archive_envelope.unwrap(compact), plain)
        self.assertEqual(metrics['complete_bytes'], len(compact))
        self.assertEqual(metrics['plain_complete_bytes'], len(plain))
        self.assertEqual(metrics['objective'], 'compact')
        self.assertTrue(self.audit(archive.decode_archive(compact))['audit_passed'])

    def test_deadline_exhaustion_does_not_publish_an_accepted_prefix(self):
        packet = self.accepted_packet()
        expired = [False]
        remaining = observed._remaining

        def encode(candidate, *args):
            if candidate['label'] == 'native-raw':
                expired[0] = True
            return packet, {'complete_bytes': len(packet)}

        def clock(deadline):
            if expired[0]:
                raise TimeoutError('synthetic cumulative deadline')
            return remaining(deadline)

        with mock.patch.object(observed, '_encode_inner', side_effect=encode), mock.patch.object(
            observed, '_remaining', side_effect=clock
        ):
            with self.assertRaises(observed.FieldSelectionTimeout) as failure:
                observed.select_field_encoder(
                    self.X,
                    self.times,
                    self.valid,
                    self.epsilon,
                    candidates=['native-delta', 'native-raw'],
                    **self.kwargs(),
                )
        plan = failure.exception.plan
        self.assertEqual(plan['candidates'][0]['status'], 'pass')
        self.assertIsNone(plan['selected'])
        self.assertEqual(plan['status'], 'timed-out')


if __name__ == '__main__':
    unittest.main()
