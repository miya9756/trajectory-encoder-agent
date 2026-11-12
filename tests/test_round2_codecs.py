"""Calibration leakage and charged-failure contracts for the author-codec study."""

import copy
import unittest
from benchmarks.round2_codecs import freeze_selector, replay_selector


class Round2PolicyContracts(unittest.TestCase):
    def fixture(self):
        selections = {m: dict(status='selected', profile='p') for m in ('a', 'b', 'c')}
        rows = [
            dict(
                method=m,
                profile='p',
                split='calibration',
                sample_id=str(i),
                status='pass',
                complete_bytes=size,
            )
            for m, size in [('a', 100), ('b', 101), ('c', 102)]
            for i in range(3)
        ]
        return rows, selections

    def test_policy_ignores_evaluation_scores(self):
        rows, sel = self.fixture()
        before = freeze_selector(rows, sel)
        rows.append(
            dict(
                method='c',
                profile='p',
                split='evaluation',
                sample_id='eval',
                epsilon_ratio=0.0005,
                status='pass',
                complete_bytes=1,
            )
        )
        self.assertEqual(freeze_selector(rows, sel), before)
        self.assertEqual(before['fixed_method'], 'a')
        self.assertEqual(before['bounded_methods'], ['a', 'b'])

    def test_failed_attempt_is_charged_and_not_selected(self):
        rows, sel = self.fixture()
        policy = freeze_selector(rows, sel)
        for ratio in (0.0001, 0.0005, 0.001):
            for method, size in [('a', None), ('b', 80), ('c', 40)]:
                rows.append(
                    dict(
                        method=method,
                        profile='p',
                        split='evaluation',
                        sample_id='eval',
                        epsilon_ratio=ratio,
                        status='pass' if size else 'budget_failure',
                        complete_bytes=size,
                        process_wall_seconds=90 if size is None else 2,
                        cpu_seconds=80 if size is None else 1,
                    )
                )
        result = replay_selector(rows, policy, [dict(id='eval', split='evaluation')])
        case = result['cases'][0]['policies']
        self.assertEqual(case['fixed']['status'], 'failed')
        self.assertEqual(case['bounded_two']['method'], 'b')
        self.assertEqual(case['bounded_two']['attempts'], 2)
        self.assertEqual(case['bounded_two']['failures'], 1)
        self.assertEqual(case['bounded_two']['charged_process_wall_seconds'], 92)
        bounded = next(a for a in result['aggregates'] if a['policy'] == 'bounded_two')
        self.assertEqual(bounded['finite_oracle_byte_regret'], 1)
        self.assertEqual(case['finite_oracle']['attempts'], 3)

    def test_duplicate_candidates_and_missing_calibration_rejected(self):
        rows, sel = self.fixture()
        self.assertRaises(ValueError, freeze_selector, rows[:-1], sel)
        policy = freeze_selector(rows, sel)
        duplicate = dict(
            method='a',
            profile='p',
            split='evaluation',
            sample_id='eval',
            epsilon_ratio=0.0005,
            status='pass',
            complete_bytes=1,
        )
        self.assertRaises(
            ValueError, replay_selector, rows + [duplicate, copy.copy(duplicate)], policy, []
        )

    def test_replay_rejects_retuned_profile(self):
        rows, sel = self.fixture()
        policy = freeze_selector(rows, sel)
        changed = dict(
            method='a',
            profile='retuned',
            split='evaluation',
            sample_id='eval',
            epsilon_ratio=0.0005,
            status='pass',
            complete_bytes=1,
        )
        self.assertRaises(ValueError, replay_selector, rows + [changed], policy, [])


if __name__ == '__main__':
    unittest.main()
