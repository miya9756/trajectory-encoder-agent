"""Matched scope and counterbalanced order, without numerical codec jobs."""

import copy
import itertools
import unittest

from benchmarks import matched_study as study, unified


def samples():
    return [dict(id='dev', split='calibration')] + [
        dict(id=str(i), split='evaluation') for i in range(6)
    ]


def reference():
    methods = unified.definitions()
    p = dict(
        samples=samples(),
        methods=methods,
        methods_config_sha256='a' * 64,
        repeats=3,
        ratios=list(unified.RATIOS),
        limits=study.LIMITS,
        diagnostic_subset=False,
    )
    rows = [
        dict(sample_id=s['id'], epsilon_ratio=r, method=m, status='pass')
        for s, r, m in study.balanced_plan(samples(), methods)
    ]
    return dict(
        status='complete',
        all_cases_passed=True,
        source_unchanged=True,
        evidence_unchanged=True,
        expected_cases=216,
        finished_cases=216,
        rows=rows,
        protocol=p,
        protocol_sha256=study.runtime.identity(p),
    )


class MatchedScopeContracts(unittest.TestCase):
    def test_plan_preserves_every_case_and_excludes_calibration(self):
        plan = study.balanced_plan(samples(), unified.definitions())
        self.assertEqual(len(plan), 216)
        self.assertEqual(len({(s['id'], r, m) for s, r, m in plan}), 216)
        self.assertTrue(all(s['split'] == 'evaluation' for s, _, _ in plan))

    def test_every_bound_counterbalances_every_pair_and_mean_order_position(self):
        methods = unified.definitions()
        plan = study.balanced_plan(samples(), methods)
        for ratio in unified.RATIOS:
            orders = [[m for s, r, m in plan if s['id'] == str(i) and r == ratio] for i in range(6)]
            for a, b in itertools.combinations(methods, 2):
                self.assertEqual(sum(order.index(a) < order.index(b) for order in orders), 3)
            for method in methods:
                self.assertEqual(sum(order.index(method) for order in orders), 33)

    def test_missing_duplicate_or_non_evaluation_fields_fail_before_jobs(self):
        for value in (
            samples()[:-1],
            samples() + [samples()[-1]],
            samples()[:-1] + [samples()[-2]],
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                study.balanced_plan(value, unified.definitions())

    def test_complete_prior_scope_is_a_guard_and_not_a_timing_source(self):
        report = reference()
        p, actual = study.check_reference(report, 'a' * 64)
        self.assertIs(p, report['protocol'])
        self.assertEqual(len(actual), 6)
        for target in ('bounds', 'profile', 'case', 'config', 'diagnostic'):
            changed = copy.deepcopy(report)
            sha = 'a' * 64
            if target == 'bounds':
                changed['protocol']['ratios'] = [0.0005]
            if target == 'profile':
                changed['protocol']['methods']['mdz']['profile'] = 'retuned'
            if target == 'case':
                changed['rows'][0] = copy.deepcopy(changed['rows'][1])
            if target == 'config':
                sha = 'b' * 64
            if target == 'diagnostic':
                changed['protocol']['diagnostic_subset'] = True
            changed['protocol_sha256'] = study.runtime.identity(changed['protocol'])
            with self.subTest(target=target), self.assertRaises(ValueError):
                study.check_reference(changed, sha)


if __name__ == '__main__':
    unittest.main()
