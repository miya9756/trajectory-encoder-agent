"""Causal comparison and unknown-data handling on tiny synthetic metadata."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reporter = load('performance_report_test_target', ROOT / 'scripts/build_performance_report.py')
old_tests = load('performance_report_old_fixtures', ROOT / 'tests/test_unified_report.py')


def resign(report):
    report['protocol_sha256'] = reporter.U.identity(report['protocol'])


def fixture():
    report = old_tests.fixture()
    proto = report['protocol']
    definition = dict(
        module='trajectory_codec.author.reference_mdz_pipeline',
        author='mdz',
        profile='four-members',
        options={},
    )
    proto.update(
        methods={'mdz': {}, reporter.SELECTOR: definition},
        authors={'mdz': {'author_commit': 'authored'}},
        data_manifest_sha256='d' * 64,
        methods_config_sha256='e' * 64,
        hardware={'cpu_model': 'one host'},
        limits={
            'max_work_bytes': 256 << 20,
            'worker_hard_address_space_bytes': 768 << 20,
            'concurrent_effective_address_space_bytes': 1920 << 20,
        },
        normalization='original D0',
        observation_contract='all sources',
        byte_scope='complete bytes',
        timing_contract={'encode': 'complete accepted call'},
        scope='synthetic tests',
        source_sha256={'runtime.py': 'f' * 64},
        diagnostic_subset=False,
    )
    for row in report['rows']:
        if row['method'] == 'pfpl':
            row['method'] = reporter.SELECTOR
        row['metrics'] = {
            'execution_counters': {**dict.fromkeys(reporter.COUNTERS, 1), 'cache_peak_bytes': 100}
        }
    proto['planned_cases'] = [
        {k: row[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for row in report['rows']
    ]
    resign(report)
    return report


def triplet():
    before = fixture()
    after = copy.deepcopy(before)
    after['protocol']['source_sha256']['runtime.py'] = 'a' * 64
    for row in after['rows']:
        for rep in row['encode_repetitions']:
            rep['verified_encode_seconds'] /= 2
    resign(after)
    ablation = copy.deepcopy(after)
    ablation['rows'] = [r for r in ablation['rows'] if r['method'] == reporter.SELECTOR]
    for row in ablation['rows']:
        row['method'] = reporter.ABLATION
        for rep in row['encode_repetitions']:
            rep['verified_encode_seconds'] *= 1.25
    definition = copy.deepcopy(after['protocol']['methods'][reporter.SELECTOR])
    definition['options']['reuse_work'] = False
    ablation['protocol']['methods'] = {reporter.ABLATION: definition}
    ablation['protocol']['planned_cases'] = [
        {k: r[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for r in ablation['rows']
    ]
    ablation.update(expected_cases=2, finished_cases=2)
    resign(ablation)
    return before, after, ablation


class PerformanceReport(unittest.TestCase):
    def test_complete_matching_scope_and_speedup_orientation(self):
        before, after, ablation = triplet()
        result = reporter.summarize(before, after, ablation)
        self.assertEqual(result['current_cases'], 4)
        self.assertEqual(result['exact_archive_cases'], 4)
        self.assertEqual(result['exact_decoded_cases'], 4)
        self.assertEqual(result['groups'][0]['verified_encode']['speedup'], 2)
        self.assertEqual(result['reuse_ablation'][0]['verified_encode']['speedup'], 1.25)
        self.assertEqual(result['groups'][0]['isolated_decode']['speedup'], 1)
        self.assertEqual(len(result['source_delta']), 1)

    def test_different_valid_packet_is_evidence_not_an_invalid_study(self):
        before, after, _ = triplet()
        row = after['rows'][0]
        row['archive_sha256'] = 'b' * 64
        row['encode_repetitions'][0]['archive_sha256'] = 'b' * 64
        reporter.compare_protocols(before, after)
        pairs = reporter.identity_pairs(before, after)
        self.assertEqual(sum(p['archive_sha256_equal'] for p in pairs), 3)
        self.assertTrue(pairs[0]['decoded_sha256_equal'])
        self.assertFalse(pairs[0]['every_repetition_packet_identical'])

    def test_different_decode_and_size_are_reported_without_substitution(self):
        before, after, _ = triplet()
        row = after['rows'][0]
        row['complete_bytes'] += 1
        row['encode_repetitions'][0]['complete_bytes'] += 1
        row['warmup_decoded_sha256'] = 'd' * 64
        for rep in row['decode_repetitions']:
            rep['decoded_sha256'] = 'd' * 64
        reporter.compare_protocols(before, after)
        first = reporter.identity_pairs(before, after)[0]
        self.assertFalse(first['complete_bytes_equal'])
        self.assertFalse(first['decoded_sha256_equal'])

    def test_frozen_data_profiles_host_and_budget_cannot_drift(self):
        for field in (
            'samples',
            'ratios',
            'repeats',
            'methods_config_sha256',
            'hardware',
            'limits',
            'normalization',
            'timing_contract',
            'authors',
            'methods',
        ):
            before, after, _ = triplet()
            # A changed source is allowed; changes to any frozen condition are not.
            if field == 'samples':
                after['protocol'][field][0]['raw_geometry_bytes'] += 1
            elif field == 'ratios':
                after['protocol'][field] = [0.0006]
            elif field == 'repeats':
                after['protocol'][field] = 2
            elif field in ('methods', 'authors'):
                after['protocol'][field]['extra'] = {}
            else:
                after['protocol'][field] = 'changed'
            resign(after)
            with self.subTest(field=field), self.assertRaises(ValueError):
                reporter.compare_protocols(before, after)

    def test_reuse_ablation_rejects_source_and_other_option_changes(self):
        _, after, ablation = triplet()
        ablation['protocol']['source_sha256'] = {}
        resign(ablation)
        with self.assertRaisesRegex(ValueError, 'exact primary'):
            reporter.compare_protocols(after, ablation, ablation=True)
        _, after, ablation = triplet()
        ablation['protocol']['methods'][reporter.ABLATION]['options']['other'] = 1
        resign(ablation)
        with self.assertRaisesRegex(ValueError, 'declared reuse'):
            reporter.compare_protocols(after, ablation, ablation=True)

    def test_absent_counters_remain_unknown_and_cache_peak_is_not_summed(self):
        rows = fixture()['rows'][:2]
        rows[1]['metrics']['execution_counters']['cache_peak_bytes'] = 300
        value = reporter.counters(rows)
        self.assertEqual(value['source_position_audits'], 2)
        self.assertEqual(value['maximum_request_cache_peak_bytes'], 300)
        rows[0]['metrics'] = {}
        value = reporter.counters(rows)
        self.assertFalse(value['available'])
        self.assertIsNone(value['source_position_audits'])
        self.assertIsNone(value['maximum_request_cache_peak_bytes'])

    def test_missing_case_or_repetition_cannot_supply_a_complete_comparison(self):
        before, after, _ = triplet()
        after['rows'].pop()
        with self.assertRaises(ValueError):
            reporter.compare_protocols(before, after)
        before, after, _ = triplet()
        after['rows'][0]['decode_repetitions'].pop()
        with self.assertRaises(ValueError):
            reporter.compare_protocols(before, after)

    def test_compact_projection_is_small_and_omits_repetitions(self):
        result = reporter.summarize(*triplet())
        compact = reporter.compact_summary(result)
        serialized = json.dumps(compact)
        self.assertLessEqual(len(serialized.encode()), 12 << 10)
        self.assertEqual(len(compact['middle_bound']), 2)
        self.assertNotIn('repetitions', serialized)
        self.assertNotIn('execution_counters', serialized)

    def test_written_report_leads_with_observed_outcome_and_timing_limits(self):
        text = reporter.markdown(reporter.summarize(*triplet()))
        self.assertIn('13.00 s to 6.50 s (2.00×)', text)
        self.assertIn('four unchanged adapter controls (HRTC, PFPL, SPERR and Mix-Piece)', text)
        self.assertIn('not contemporaneously paired', text)
        self.assertIn('MDZ compositions', text)


if __name__ == '__main__':
    unittest.main()
