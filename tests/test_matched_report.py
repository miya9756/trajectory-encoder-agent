"""Semantic mutation checks for the metadata-only fresh comparison builder."""

import copy
import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import build_matched_three_report as report


def fixture():
    names = (
        'mdz',
        'hrtc',
        'pfpl',
        'sperr',
        'mixpiece',
        'native-auto',
        'native-bitplanes',
        'mdz-lattice',
        'mdz-morton',
        'mdz-combined',
        'sperr-lattice',
        'selector-four',
    )
    samples = [
        dict(
            id='sample' + str(i),
            split='evaluation',
            shape=[3, 4, 3],
            initial_bbox_diagonal=2.0,
            visible_positions=12,
            raw_geometry_bytes=1000,
        )
        for i in range(6)
    ]
    rows = [
        dict(
            sample_id=s['id'],
            epsilon_ratio=r,
            epsilon=r * 2,
            method=m,
            status='pass',
            complete_bytes=100,
            stable_complete_bytes=True,
            stable_packet_hashes=True,
            source_loaded_after_all_decode_timers=True,
            encode_seconds=dict(median=1.0, samples=[1.0, 1.0, 1.0]),
            decode_seconds=dict(median=0.1, samples=[0.1, 0.1, 0.1]),
            independent_audit=dict(
                audit_passed=True,
                full_coverage=True,
                exact_original_timestamps=True,
                exact_original_identities=True,
                visible_samples=12,
                max_error=0.0001,
                rms_error=0.00005,
            ),
        )
        for s in samples
        for r in report.RATIOS
        for m in names
    ]
    for r in rows:
        r['encode_repetitions'] = [
            dict(complete_bytes=100, audit=copy.deepcopy(r['independent_audit'])) for _ in range(3)
        ]
    p = dict(
        samples=samples,
        methods={m: {} for m in names},
        repeats=3,
        ratios=list(report.RATIOS),
        planned_cases=[{k: r[k] for k in ('sample_id', 'epsilon_ratio', 'method')} for r in rows],
        limits=dict(
            max_work_bytes=256 << 20,
            trial_wall_seconds=90,
            study_disk_cap_bytes=1024 << 20,
            trial_cpu_upper_bound_seconds=90,
            study_wall_seconds=2700,
            parent_soft_address_space_bytes=384 << 20,
            worker_soft_address_space_bytes=768 << 20,
            worker_hard_address_space_bytes=768 << 20,
            author_child_address_space_bytes=768 << 20,
        ),
    )
    return dict(
        status='complete',
        source_unchanged=True,
        evidence_unchanged=True,
        protocol=p,
        protocol_sha256=report.identity(p),
        rows=rows,
        expected_cases=216,
        finished_cases=216,
        failed_cases=0,
        all_cases_passed=True,
    )


class MatchedReportContracts(unittest.TestCase):
    def test_complete_matrix_and_pooled_source_weights(self):
        x = fixture()
        report.validate(x, 'cloth')
        rows = report.aggregate(x, 'cloth')
        r = next(r for r in rows if r['method'] == 'mdz' and r['epsilon_ratio'] == 0.0005)
        self.assertEqual(r['complete_bytes'], 600)
        self.assertEqual(r['visible_samples'], 72)
        self.assertEqual(r['encode_seconds'], 6.0)
        self.assertAlmostEqual(r['rms_percent_D0'], 0.0025)

    def test_self_consistent_hash_does_not_allow_larger_error(self):
        x = fixture()
        x['rows'][0]['epsilon'] *= 10
        with self.assertRaisesRegex(ValueError, 'error ceiling'):
            report.validate(x, 'cloth')

    def test_visibility_identity_and_source_free_timing_are_mandatory(self):
        for key in ('full_coverage', 'exact_original_timestamps', 'exact_original_identities'):
            x = fixture()
            x['rows'][0]['independent_audit'][key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate(x, 'cloth')
        x = fixture()
        x['rows'][0]['source_loaded_after_all_decode_timers'] = False
        with self.assertRaises(ValueError):
            report.validate(x, 'cloth')
        x = fixture()
        x['rows'][0]['independent_audit']['visible_samples'] = 11
        with self.assertRaises(ValueError):
            report.validate(x, 'cloth')

    def test_complete_plan_cannot_repeat_or_omit_a_case(self):
        x = fixture()
        x['protocol']['planned_cases'][0] = copy.deepcopy(x['protocol']['planned_cases'][1])
        x['protocol_sha256'] = report.identity(x['protocol'])
        with self.assertRaises(ValueError):
            report.validate(x, 'cloth')
        x = fixture()
        x['rows'][0] = copy.deepcopy(x['rows'][1])
        with self.assertRaises(ValueError):
            report.validate(x, 'cloth')

    def test_failed_candidate_cannot_advertise_partial_bytes(self):
        x = fixture()
        x['rows'][0]['status'] = 'failed'
        x.update(failed_cases=1, all_cases_passed=False)
        with self.assertRaisesRegex(ValueError, 'Failed bytes'):
            report.validate(x, 'cloth')
        x['rows'][0]['complete_bytes'] = None
        report.validate(x, 'cloth')
        self.assertFalse(
            next(
                r
                for r in report.aggregate(x, 'cloth')
                if r['method'] == 'mdz' and r['epsilon_ratio'] == 0.0001
            )['complete']
        )

    def test_caps_and_failure_totals_cannot_be_rewritten(self):
        x = fixture()
        x['protocol']['limits']['study_wall_seconds'] *= 2
        x['protocol_sha256'] = report.identity(x['protocol'])
        with self.assertRaises(ValueError):
            report.validate(x, 'cloth')
        x = fixture()
        x['failed_cases'] = 1
        with self.assertRaises(ValueError):
            report.validate(x, 'cloth')

    def test_valid_nondeterministic_author_packets_remain_visible(self):
        x = fixture()
        r = x['rows'][0]
        r.update(stable_packet_hashes=False, stable_complete_bytes=False)
        r['encode_repetitions'][1]['complete_bytes'] = 105
        report.validate(x, 'cloth')
        row = next(
            r
            for r in report.aggregate(x, 'cloth')
            if r['method'] == 'mdz' and r['epsilon_ratio'] == 0.0001
        )
        self.assertEqual(row['byte_repetition_max'], 605)


if __name__ == '__main__':
    unittest.main()
