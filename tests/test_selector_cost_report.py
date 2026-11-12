"""Metadata-only paired cost pooling and completed-ledger guards."""

import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
import json

from benchmarks import selector_cost_study as S

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'selector_cost_report_test', ROOT / 'scripts/build_selector_cost_report.py'
)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


def view(arm):
    methods = {'selector-four': S.unified.definitions()['selector-four']}
    samples = [
        dict(
            id=str(i),
            split='evaluation',
            shape=[10, 10, 3],
            initial_bbox_diagonal=2.0,
            raw_geometry_bytes=1400,
        )
        for i in range(6)
    ]
    rows = []
    for sample in samples:
        for ratio in S.unified.RATIOS:
            audit = dict(
                audit_passed=True,
                full_coverage=True,
                visible_samples=100,
                exact_original_timestamps=True,
                exact_original_identities=True,
                rms_error=ratio / 5,
                max_error=ratio,
            )
            encode = [1.0, 2.0, 3.0] if arm == 'old' else [0.5, 1.0, 1.5]
            rows.append(
                dict(
                    method='selector-four',
                    sample_id=sample['id'],
                    epsilon_ratio=ratio,
                    epsilon=ratio * 2,
                    status='pass',
                    complete_bytes=100,
                    archive_sha256='a' * 64,
                    warmup_decoded_sha256='b' * 64,
                    source_loaded_after_all_decode_timers=True,
                    independent_audit=audit,
                    encode_repetitions=[
                        dict(
                            verified_encode_seconds=t,
                            complete_bytes=100,
                            archive_sha256='a' * 64,
                            audit=audit,
                        )
                        for t in encode
                    ],
                    decode_repetitions=[
                        dict(decode_seconds=t, decoded_sha256='b' * 64) for t in (0.1, 0.2, 0.3)
                    ],
                    metrics=dict(
                        selected_label='MDZ',
                        execution_counters=dict(
                            payload_builds=8 if arm == 'old' else 4,
                            cache_peak_bytes=100 + int(sample['id']),
                        ),
                    ),
                )
            )
    p = dict(
        samples=samples,
        methods=methods,
        ratios=list(S.unified.RATIOS),
        repeats=3,
        diagnostic_subset=False,
        planned_cases=[{k: r[k] for k in ('sample_id', 'epsilon_ratio', 'method')} for r in rows],
    )
    return dict(
        status='complete',
        source_unchanged=True,
        evidence_unchanged=True,
        all_cases_passed=True,
        expected_cases=18,
        finished_cases=18,
        failed_cases=0,
        rows=rows,
        protocol=p,
        protocol_sha256=R.U.identity(p),
    )


class PairedReportContracts(unittest.TestCase):
    def test_primary_speedup_uses_sums_of_field_medians_and_preserves_ranges(self):
        old, new = view('old'), view('new')
        pairs = []
        for index, (a, b) in enumerate(zip(old['rows'], new['rows'])):
            pairs.append(
                dict(
                    pair_id=index,
                    corpus='cloth',
                    sample_id=a['sample_id'],
                    method=a['method'],
                    epsilon_ratio=a['epsilon_ratio'],
                    arm_order=['old', 'new'],
                    comparison=S.compare_rows(a, b, a),
                )
            )
        report = dict(
            protocol=dict(scope='primary', limits=S.LIMITS, source_sha256={}, old_source_sha256={}),
            rows=[{}] * 36,
            pairs=pairs,
            failed_cases=0,
            unequal_pairs=0,
            all_pairs_exact=True,
        )
        result = R.summarize(report, {('cloth', 'old'): old, ('cloth', 'new'): new})
        self.assertEqual(
            [row['verified_encode_speedup'] for row in result['comparisons']], [2.0, 2.0, 2.0]
        )
        before = next(g for g in result['groups'] if g['arm'] == 'old')
        self.assertEqual(before['verified_encode_seconds']['median'], 12.0)
        self.assertEqual(before['verified_encode_seconds']['minimum'], 6.0)
        self.assertEqual(before['verified_encode_seconds']['maximum'], 18.0)
        self.assertEqual(
            before['execution_counters'], {'payload_builds': 48, 'cache_peak_bytes': 105}
        )
        text = R.markdown([result])
        self.assertIn('**50.00% less time**', text)
        self.assertNotIn('100.00% less time', text)
        report['pairs'][0]['comparison'].update(all_equal=False, status='mismatch')
        report.update(unequal_pairs=1, all_pairs_exact=False)
        changed = R.summarize(report, {('cloth', 'old'): old, ('cloth', 'new'): new})
        group = next(
            row
            for row in changed['comparisons']
            if row['epsilon_ratio'] == report['pairs'][0]['epsilon_ratio']
        )
        self.assertFalse(group['comparison_complete'])
        self.assertIsNone(group['verified_encode_speedup'])

    def test_missing_or_unknown_counters_are_not_filled_with_zero(self):
        rows = [
            dict(metrics=dict(execution_counters={'builds': 2, 'cache_peak_bytes': 5})),
            dict(metrics=dict(execution_counters={'builds': None, 'cache_peak_bytes': 7})),
        ]
        self.assertEqual(R.numeric_counters(rows), {'cache_peak_bytes': 7})

    def test_incomplete_or_short_paired_ledger_cannot_be_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for status in ('running', 'complete'):
                (root / 'report.json').write_text(json.dumps(dict(status=status, protocol={})))
                with self.subTest(status=status), self.assertRaisesRegex(
                    ValueError, '36-pair/72-case'
                ):
                    R.load_study(root)

    def test_failed_field_removes_pooled_latency_instead_of_winning_with_partial_size(self):
        value = view('new')
        row = value['rows'][0]
        row.update(status='failed', complete_bytes=None)
        value.update(all_cases_passed=False, failed_cases=1)
        groups = R.U.aggregate(value)
        group = next(g for g in groups if g['epsilon_ratio'] == row['epsilon_ratio'])
        self.assertFalse(group['comparison_complete'])
        self.assertIsNone(group['complete_bytes'])
        self.assertIsNone(group['verified_encode_seconds'])

    def test_source_freeze_binds_both_source_maps_base_revision_and_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            current = {str(i): 'a' * 64 for i in range(80)}
            old = {str(i): 'b' * 64 for i in range(79)}
            old_manifest = dict(source_sha256=old, zip_sha256='c' * 64)
            (root / 'old-source-manifest.json').write_text(json.dumps(old_manifest))
            (root / 'baseline.json').write_text(
                json.dumps(dict(head='d' * 40, sha256={'file': 'e' * 64}))
            )
            freeze = dict(
                schema=1,
                at_utc='2026-11-05T10:00:00+00:00',
                base_commit='d' * 40,
                source_sha256=current,
                old_source_manifest_sha256=R.U.digest(root / 'old-source-manifest.json'),
                methods_sha256='f' * 64,
                scopes={'primary': dict(pairs=36, cases=72)},
            )
            (root / 'source-freeze.json').write_text(json.dumps(freeze))
            report = dict(
                protocol=dict(
                    scope='primary',
                    source_sha256=current,
                    old_source_sha256=old,
                    old_source_zip_sha256='c' * 64,
                ),
                expected_pairs=36,
                expected_cases=72,
            )
            views = {('cloth', 'old'): dict(protocol=dict(methods_config_sha256='f' * 64))}
            result, _ = R.provenance(root, [(report, views, {})])
            self.assertEqual(result['new_source_files'], 80)
            changed = copy.deepcopy(report)
            changed['protocol']['old_source_sha256']['0'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'frozen sources'):
                R.provenance(root, [(changed, views, {})])
            freeze['at_utc'] = '2026-11-05T11:00:00+01:00'
            (root / 'source-freeze.json').write_text(json.dumps(freeze))
            with self.assertRaisesRegex(ValueError, 'UTC'):
                R.provenance(root, [(report, views, {})])


if __name__ == '__main__':
    unittest.main()
