"""Fresh-scope/profile provenance and isolated prepared-input adaptation."""

import copy
import unittest
from unittest.mock import patch

from benchmarks import dt4d_data, dt4d_study, unified


def plan():
    methods = unified.definitions()
    return dict(
        methods=methods,
        methods_sha256=unified.runtime.identity(methods),
        ratios=list(unified.RATIOS),
        repeats=3,
        limits=copy.deepcopy(unified.LIMITS),
        expected_cases=216,
    )


class FreshStudyContracts(unittest.TestCase):
    def test_all_twelve_previous_profiles_are_frozen_without_recalibration(self):
        value = plan()
        self.assertEqual(dt4d_study.frozen_methods(value), unified.definitions())
        value['methods']['selector-four']['options']['model_profile'] = 'retuned'
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            dt4d_study.frozen_methods(value)

    def test_bounds_repeats_budget_and_catalogue_size_cannot_change(self):
        for key, value in [
            ('ratios', [0.001]),
            ('repeats', 1),
            ('limits', {}),
            ('expected_cases', 108),
        ]:
            with self.subTest(key=key):
                changed = plan()
                changed[key] = value
                with self.assertRaises(ValueError):
                    dt4d_study.frozen_methods(changed)

    def test_prior_profile_reference_cannot_be_partial_or_a_diagnostic(self):
        p = plan()
        p.update(methods_config_sha256='a' * 64, diagnostic_subset=False)
        report = dict(
            status='complete',
            all_cases_passed=True,
            source_unchanged=True,
            evidence_unchanged=True,
            expected_cases=216,
            finished_cases=216,
            rows=[{'status': 'pass'} for _ in range(216)],
            protocol=p,
            protocol_sha256=unified.runtime.identity(p),
        )
        self.assertIs(dt4d_study.check_reference(report, p['methods'], 'a' * 64), p)
        for field, value in [
            ('finished_cases', 215),
            ('status', 'running'),
            ('all_cases_passed', False),
        ]:
            changed = copy.deepcopy(report)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                dt4d_study.check_reference(changed, p['methods'], 'a' * 64)
        changed = copy.deepcopy(report)
        changed['protocol']['diagnostic_subset'] = True
        changed['protocol_sha256'] = unified.runtime.identity(changed['protocol'])
        with self.assertRaises(ValueError):
            dt4d_study.check_reference(changed, p['methods'], 'a' * 64)

    def test_child_changes_only_input_checker_and_restores_it_even_on_failure(self):
        from benchmarks import cloth_mesh

        original = cloth_mesh._prepared_record

        def delegate(path):
            self.assertEqual(path, 'request.json')
            self.assertIs(cloth_mesh._prepared_record, dt4d_data.validate_prepared_sample)
            raise RuntimeError('normally surfaced worker error')

        with patch.object(unified, 'worker', side_effect=delegate):
            with self.assertRaisesRegex(RuntimeError, 'normally surfaced'):
                dt4d_study.worker('request.json')
        self.assertIs(cloth_mesh._prepared_record, original)


if __name__ == '__main__':
    unittest.main()
