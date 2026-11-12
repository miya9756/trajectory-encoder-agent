"""Small provenance checks; no numerical import or authored engine is needed."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from benchmarks import performance_study as study


def reference():
    protocol = dict(
        data_manifest_sha256='a' * 64,
        methods=study._BASE_DEFINITIONS(),
        ratios=list(study.unified.RATIOS),
        repeats=3,
        limits=copy.deepcopy(study.LIMITS),
        hardware={'cpu_model': 'frozen host'},
        diagnostic_subset=False,
        source_sha256={'runtime.py': 'b' * 64},
    )
    return dict(
        status='complete',
        all_cases_passed=True,
        source_unchanged=True,
        evidence_unchanged=True,
        expected_cases=216,
        finished_cases=216,
        rows=[{'status': 'pass'} for _ in range(216)],
        protocol=protocol,
        protocol_sha256=study.runtime.identity(protocol),
    )


def resign(report):
    report['protocol_sha256'] = study.runtime.identity(report['protocol'])


class PerformanceStudy(unittest.TestCase):
    def test_ablation_changes_only_request_local_reuse(self):
        original = study._BASE_DEFINITIONS()
        expected = copy.deepcopy(original['selector-four'])
        expected['options']['reuse_work'] = False
        self.assertEqual(study.definitions(), {study.METHOD: expected})
        self.assertNotIn('reuse_work', original['selector-four']['options'])
        self.assertEqual(len(study._expanded_definitions()), 13)

    def test_worker_delegates_to_original_common_worker(self):
        original = study.unified.definitions
        try:
            with patch.object(study.unified, 'worker', return_value=7) as worker:
                self.assertEqual(study.worker('request.json'), 7)
                worker.assert_called_once_with('request.json')
                self.assertEqual(
                    study.unified.definitions()[study.METHOD], study.definitions()[study.METHOD]
                )
        finally:
            study.unified.definitions = original

    def test_accepts_complete_frozen_same_host_reference(self):
        report = reference()
        p = report['protocol']
        self.assertIs(
            study.check_reference(
                report, 'a' * 64, p['hardware'], current_source=p['source_sha256']
            ),
            p,
        )

    def test_rejects_missing_failure_or_nonfinal_reference(self):
        for change in (
            {'status': 'running'},
            {'finished_cases': 215},
            {'source_unchanged': False},
            {'evidence_unchanged': False},
            {'all_cases_passed': False},
        ):
            report = reference()
            report.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.check_reference(report, 'a' * 64, report['protocol']['hardware'])
        report = reference()
        report['rows'][0]['status'] = 'failed'
        with self.assertRaisesRegex(ValueError, 'failed'):
            study.check_reference(report, 'a' * 64, report['protocol']['hardware'])

    def test_rejects_profile_data_budget_machine_and_source_drift(self):
        for field, value in [
            ('repeats', 2),
            ('ratios', [0.001]),
            ('diagnostic_subset', True),
            ('methods', {}),
            ('limits', {}),
            ('data_manifest_sha256', 'c' * 64),
        ]:
            report = reference()
            report['protocol'][field] = value
            resign(report)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'frozen'):
                study.check_reference(report, 'a' * 64, {'cpu_model': 'frozen host'})
        report = reference()
        with self.assertRaisesRegex(ValueError, 'frozen'):
            study.check_reference(report, 'a' * 64, {'cpu_model': 'another host'})
        with self.assertRaisesRegex(ValueError, 'identical'):
            study.check_reference(
                report, 'a' * 64, report['protocol']['hardware'], current_source={}
            )
        report['protocol']['repeats'] = 2
        with self.assertRaisesRegex(ValueError, 'frozen'):
            study.check_reference(report, 'a' * 64, report['protocol']['hardware'])


if __name__ == '__main__':
    unittest.main()
