import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from benchmarks import round2_knots as runner
from benchmarks import round2_knots_validation as validation


class FrozenKnotPilotContracts(unittest.TestCase):
    def setUp(self):
        path = runner.ROOT / 'docs/demos/cloth/round2/protocol/knot-pilot.json'
        self.recipe = json.loads(path.read_text())

    def test_frozen_hash_recipe_and_plan_have_exact_split_profile_ratio_coverage(self):
        samples = runner.validate_recipe(self.recipe)
        tasks = runner.plan([dict(id=s['sample_id'], **s) for s in samples])
        self.assertEqual(len(tasks), 168)
        self.assertEqual(sum(m == 'native' for m, *_ in tasks), 147)
        self.assertEqual(sum(m == 'bbsolver' for m, *_ in tasks), 21)
        self.assertEqual(sum(s['split'] == 'calibration' for _, _, s, _ in tasks), 24)
        seen = {(m, p, s['id'], ratio) for m, p, s, ratio in tasks}
        self.assertEqual(len(seen), len(tasks))
        self.assertTrue(
            all(
                ratio == 0.0005 for _, _, sample, ratio in tasks if sample['split'] == 'calibration'
            )
        )

    def test_duplicate_clip_source_or_changed_hash_selected_ids_and_window_are_rejected(self):
        mutations = []
        bad = copy.deepcopy(self.recipe)
        bad['samples'][1] = copy.deepcopy(bad['samples'][0])
        mutations.append(bad)
        bad = copy.deepcopy(self.recipe)
        bad['samples'][1]['source_sample']['source_npz_sha256'] = bad['samples'][0][
            'source_sample'
        ]['source_npz_sha256']
        mutations.append(bad)
        bad = copy.deepcopy(self.recipe)
        bad['samples'][0]['original_track_ids'].reverse()
        mutations.append(bad)
        bad = copy.deepcopy(self.recipe)
        bad['samples'][0]['frame_start'] += 1
        mutations.append(bad)
        bad = copy.deepcopy(self.recipe)
        bad['samples'][0]['split'] = 'evaluation'
        mutations.append(bad)
        for recipe in mutations:
            with self.subTest(sample=recipe['samples'][0]['sample_id']):
                with self.assertRaises(ValueError):
                    runner.validate_recipe(recipe)

    def test_pilot_arrays_preserve_nonzero_original_times_and_unsorted_ids(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            source = np.arange(10 * 80 * 3, dtype=np.float32).reshape(10, 80, 3)
            clock = np.arange(80, dtype=np.float64) / 60 + 5
            np.save(path / 'X.npy', source)
            np.save(path / 'times.npy', clock)
            ids = [9, 2, 7, 1, 5, 8, 0, 3]
            sample = dict(
                source_sample=dict(
                    positions_path=str(path / 'X.npy'),
                    times_path=str(path / 'times.npy'),
                    shape=[10, 80, 3],
                ),
                original_track_ids=ids,
                frame_start=11,
            )
            x, times, actual_ids = runner.pilot_arrays(sample)
            np.testing.assert_array_equal(x, source[ids, 11:75])
            np.testing.assert_array_equal(times, clock[11:75])
            np.testing.assert_array_equal(actual_ids, np.asarray(ids, np.uint32))
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(times.dtype, np.float64)
            identity = runner.pilot_identity(x, times, actual_ids)
            self.assertEqual(identity['raw_bytes'], x.nbytes + times.nbytes + actual_ids.nbytes)

    def test_independent_original_f32_audit_catches_identity_clock_dtype_and_error(self):
        x = np.zeros((2, 4, 3), np.float32)
        clock = np.arange(4, dtype=np.float64) / 60 + 0.5
        ids = np.array([19, 3], np.uint32)
        record = SimpleNamespace(positions=x.copy(), times=clock.copy(), track_ids=ids.copy())
        self.assertTrue(runner.replay_audit(x, clock, ids, record, 0.005)['audit_passed'])
        wrong = []
        wrong.append(SimpleNamespace(positions=x.astype(np.float64), times=clock, track_ids=ids))
        wrong.append(SimpleNamespace(positions=x, times=clock - 0.5, track_ids=ids))
        wrong.append(SimpleNamespace(positions=x, times=clock, track_ids=ids[::-1]))
        altered = x.copy()
        altered[1, 2] = [0.004, 0.004, 0]
        wrong.append(SimpleNamespace(positions=altered, times=clock, track_ids=ids))
        for decoded in wrong:
            with self.assertRaises(ValueError):
                runner.replay_audit(x, clock, ids, decoded, 0.005)

    def test_aggregate_never_credits_missing_duplicate_or_failed_evaluation_rows(self):
        samples = [
            dict(id=str(i), split='evaluation', pilot_identity=dict(raw_bytes=100))
            for i in range(6)
        ]
        rows = [
            dict(
                method='native',
                profile='dp-linear',
                split='evaluation',
                sample_id=str(i),
                epsilon_ratio=0.0005,
                status='pass',
                complete_bytes=20 + i,
                cpu_seconds=0.1,
                process_wall_seconds=0.2,
                independent_audit=dict(max_error=0.002, rms_error=0.001, visible_samples=512),
            )
            for i in range(6)
        ]
        aggregate = runner.aggregate(rows, samples, 'native', 'dp-linear', 0.0005)
        self.assertTrue(aggregate['comparison_complete'])
        self.assertEqual(aggregate['complete_bytes'], 135)
        self.assertEqual(aggregate['raw_bytes'], 600)
        self.assertAlmostEqual(aggregate['rms_error'], 0.001)
        failed = copy.deepcopy(rows)
        failed[2].update(status='budget_failure', complete_bytes=None)
        for partial in (rows[:-1], rows + [rows[0]], failed):
            result = runner.aggregate(partial, samples, 'native', 'dp-linear', 0.0005)
            self.assertFalse(result['comparison_complete'])
            self.assertIsNone(result['complete_bytes'])
            self.assertIsNone(result['rms_error'])

    def test_rms_is_sample_weighted_and_other_profiles_or_splits_do_not_leak(self):
        samples = [
            dict(id=str(i), split='evaluation', pilot_identity=dict(raw_bytes=10)) for i in range(2)
        ]
        rows = [
            dict(
                method='native',
                profile='dp-linear',
                split='evaluation',
                sample_id=str(i),
                epsilon_ratio=0.0005,
                status='pass',
                complete_bytes=10,
                cpu_seconds=1.0,
                process_wall_seconds=2.0,
                independent_audit=dict(max_error=0.1, rms_error=rms, visible_samples=weight),
            )
            for i, rms, weight in ((0, 0.01, 1), (1, 0.03, 3))
        ]
        rows += [
            dict(rows[0], split='calibration', complete_bytes=1),
            dict(rows[0], profile='greedy-linear', complete_bytes=1),
        ]
        result = runner.aggregate(rows, samples, 'native', 'dp-linear', 0.0005)
        self.assertEqual(result['complete_bytes'], 20)
        self.assertAlmostEqual(result['rms_error'], ((0.01**2 + 3 * 0.03**2) / 4) ** 0.5)

    def test_validation_supplement_only_repeats_completed_endpoint_rejections(self):
        endpoint = dict(
            method='bbsolver',
            status='failed',
            sample_id='sample',
            epsilon_ratio=0.0001,
            error='Key span does not preserve pilot endpoints',
        )
        rows = [
            endpoint,
            dict(endpoint, status='budget_failure'),
            dict(endpoint, status='pass'),
            dict(endpoint, method='native'),
            dict(endpoint, error='Original float32 error audit failed'),
        ]
        self.assertEqual(validation.affected(rows), [endpoint])
        with self.assertRaises(ValueError):
            validation.affected([endpoint, dict(endpoint)])


if __name__ == '__main__':
    unittest.main()
