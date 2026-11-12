"""Focused public observed selection and bounded diagnostic contracts."""

import unittest
from unittest import mock
import numpy as np
from trajectory_agent import observed
from trajectory_agent.archive import decode_archive
from trajectory_common import observed_policies


class ObservedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(3 * 7 * 3, dtype=np.float32).reshape(3, 7, 3) / 10
        self.valid = np.ones((3, 7), bool)
        self.valid[0, :2] = False
        self.valid[1, 2:4] = False
        self.valid[2] = False
        self.x[~self.valid] = np.nan
        self.times = np.array([-1.0, -0.0, 0.1, 0.2, 0.7, 1.0, 3.0], np.float64)
        self.ids = np.array([2**40, 17, 3], np.uint64)
        self.options = dict(track_ids=self.ids, max_work_bytes=128 << 20, wall_seconds=30)
        patcher = mock.patch.object(
            observed, 'source_fingerprints', return_value={'test': 'stable'}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_progress_cannot_change_order_ledger_or_selected_winner(self):
        snapshots = []

        def observer(snapshot):
            snapshots.append(snapshot)
            snapshot['requested_candidates'][:] = ['invalid']
            snapshot['candidates'].clear()
            snapshot['selected'] = {'label': 'invalid'}

        blob, plan = observed.select_field_encoder(
            self.x,
            self.times,
            self.valid,
            0.01,
            candidates=['native-delta'],
            progress=observer,
            **self.options,
        )
        self.assertEqual(plan['selected']['label'], 'native-delta')
        self.assertEqual(plan['requested_candidates'], ['native-delta'])
        self.assertEqual(len(plan['candidates']), 1)
        self.assertGreater(len(snapshots), 1)
        record = decode_archive(blob)
        self.assertIsNone(record.organ_labels)
        self.assertEqual(record.track_ids.dtype, self.ids.dtype)
        np.testing.assert_array_equal(record.track_ids, self.ids)

    def test_all_invisible_float64_field_and_defaults_survive(self):
        source = np.full((2, 3, 3), np.nan, np.float64)
        blob, plan = observed.select_field_encoder(
            source, epsilon=0.02, candidates=['native-delta'], max_work_bytes=128 << 20
        )
        record = decode_archive(blob)
        self.assertEqual(record.positions.dtype, np.float64)
        self.assertFalse(record.valid.any())
        self.assertTrue(np.isnan(record.positions).all())
        self.assertIsNone(record.organ_labels)
        np.testing.assert_array_equal(record.track_ids, np.arange(2, dtype=np.uint32))
        self.assertEqual(plan['selected']['independent_audit']['visible_samples'], 0)

    def test_explicit_visibility_never_drops_bad_declared_source(self):
        bad = self.x.copy()
        bad[0, 3, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'declared visible'):
            observed.select_field_encoder(
                bad, self.times, self.valid, 0.01, candidates=['native-delta'], **self.options
            )

    def test_identity_is_not_silently_cast_and_labels_are_optional(self):
        invalids = (
            np.array([1, 1, 2], np.uint32),
            np.array([1.0, 2.0, 3.0]),
            np.array([1, 2, 3], dtype='>i4'),
        )
        for ids in invalids:
            with self.subTest(dtype=ids.dtype), self.assertRaises(ValueError):
                observed.encode_candidate(self.x, self.times, self.valid, 0.01, track_ids=ids)

    def test_excessive_metrics_are_budget_failure_with_null_bytes(self):
        original = observed._encode_inner

        def verbose(*args, **kwargs):
            blob, metrics = original(*args, **kwargs)
            metrics['diagnostics'] = 'x' * (observed.MAX_METRICS_BYTES + 1)
            return blob, metrics

        with mock.patch.object(observed, '_encode_inner', side_effect=verbose):
            with self.assertRaises(observed.FieldSelectionFailure) as result:
                observed.select_field_encoder(
                    self.x,
                    self.times,
                    self.valid,
                    0.01,
                    candidates=['native-delta'],
                    **self.options,
                )
        row = result.exception.plan['candidates'][0]
        self.assertIsNone(row['complete_bytes'])
        self.assertEqual(row['status'], 'budget_failure')

    def test_large_diagnostics_are_rejected_before_retaining_pass_row(self):
        original = observed._encode_inner

        def verbose(*args, **kwargs):
            blob, metrics = original(*args, **kwargs)
            metrics['diagnostics'] = 'x' * 6000
            return blob, metrics

        with mock.patch.object(observed, 'MAX_PLAN_BYTES', 5000), mock.patch.object(
            observed, '_encode_inner', side_effect=verbose
        ):
            with self.assertRaises(observed.FieldSelectionFailure) as result:
                observed.select_field_encoder(
                    self.x,
                    self.times,
                    self.valid,
                    0.01,
                    candidates=['native-delta'],
                    **self.options,
                )
        row = result.exception.plan['candidates'][0]
        self.assertIsNone(row['complete_bytes'])
        self.assertNotIn('encoder_metrics', row)
        self.assertEqual(row['status'], 'budget_failure')

    def test_static_catalogue_is_immutable_and_description_is_detached(self):
        with self.assertRaises(TypeError):
            observed_policies.CANDIDATES[0]['label'] = 'other'
        rows = observed_policies.candidate_descriptions()
        rows[0]['options']['new'] = 1
        self.assertNotIn('new', observed_policies.candidate_descriptions()[0]['options'])
        self.assertEqual(len(observed_policies.PROFILES['balanced']), 10)


if __name__ == '__main__':
    unittest.main()
