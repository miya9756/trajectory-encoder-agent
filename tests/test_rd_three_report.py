"""Metadata-only RD aggregation, missing-point and decision-count contracts."""

from __future__ import annotations
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_rd_three_report as rd


class RDReportContracts(unittest.TestCase):
    def mesh_cases(self):
        rows = []
        for method in rd.MESH_METHODS:
            for ceiling in rd.MESH_GRID:
                for i in range(1, 7):
                    rows.append(
                        dict(
                            dataset='cloth',
                            sample_id=str(i),
                            method=method,
                            label=rd.LABELS[method],
                            epsilon_ratio=ceiling,
                            epsilon=ceiling * i,
                            initial_bbox_diagonal=i,
                            status='pass',
                            complete_bytes=100,
                            visible_samples=i,
                            rms_percent_D0=i,
                            rms_error=i * i / 100,
                            max_over_epsilon=0.5,
                            verified_encode_seconds=0.2,
                            isolated_decode_seconds=0.1,
                            cohort='test',
                            encode_repeats=1,
                            selection=None,
                        )
                    )
        return rows

    def test_observation_weighted_normalization_and_complete_rate(self):
        point = next(
            p
            for p in rd.aggregate(self.mesh_cases(), 'cloth')
            if p['method'] == 'mdz' and p['ceiling'] == 0.0005
        )
        self.assertAlmostEqual(
            point['rms_percent_D0'], math.sqrt(sum(i**3 for i in range(1, 7)) / 21)
        )
        self.assertAlmostEqual(
            point['rms_error'], math.sqrt(sum(i * (i * i / 100) ** 2 for i in range(1, 7)) / 21)
        )
        self.assertEqual(point['visible_samples'], 21)
        self.assertEqual(point['complete_bytes'], 600)
        self.assertAlmostEqual(point['bits_per_observed_position'], 8 * 600 / 21)
        self.assertNotEqual(point['rms_percent_D0'], 3.5)

    def test_one_failed_field_prevents_partial_aggregate_credit(self):
        rows = self.mesh_cases()
        bad = next(r for r in rows if r['method'] == 'mdz' and r['epsilon_ratio'] == 0.0002)
        bad.update(status='failed', complete_bytes=None)
        points = rd.aggregate(rows, 'cloth')
        point = next(p for p in points if p['method'] == 'mdz' and p['ceiling'] == 0.0002)
        self.assertFalse(point['complete'])
        self.assertEqual(point['passing'], 5)
        for key in (
            'complete_bytes',
            'bits_per_observed_position',
            'rms_percent_D0',
            'verified_encode_seconds',
        ):
            self.assertIsNone(point[key])
        self.assertTrue(
            next(p for p in points if p['method'] == 'mdz' and p['ceiling'] == 0.0005)['complete']
        )

    def test_missing_bound_breaks_curve_without_sorting_actual_distortion(self):
        rows = [
            dict(ceiling=0.001, complete=True, rms_percent_D0=0.5, bits_per_observed_position=3),
            dict(ceiling=0.0001, complete=True, rms_percent_D0=1.0, bits_per_observed_position=7),
            dict(
                ceiling=0.0005, complete=False, rms_percent_D0=None, bits_per_observed_position=None
            ),
        ]
        ordered, x, y = rd.curve_series(rows)
        self.assertEqual([p['ceiling'] for p in ordered], [0.0001, 0.0005, 0.001])
        self.assertEqual((x[0], x[2]), (1.0, 0.5))
        self.assertTrue(math.isnan(x[1]))
        self.assertEqual((y[0], y[2]), (7, 3))
        self.assertTrue(math.isnan(y[1]))

    def test_selector_uses_recorded_stable_tie_not_recomputed_label(self):
        row = dict(
            status='pass',
            selected_label='MDZ',
            complete_bytes=100,
            candidates=[
                dict(label='MDZ', status='pass', complete_bytes=100),
                dict(label='model', status='pass', complete_bytes=100),
            ],
            metrics=dict(selected_label='MDZ'),
            encode_repetitions=[dict(selected_label='MDZ')] * 3,
        )
        self.assertEqual(rd.selection(row)['selected_label'], 'MDZ')
        bad = copy.deepcopy(row)
        bad['selected_label'] = 'model'
        bad['metrics']['selected_label'] = 'model'
        with self.assertRaisesRegex(ValueError, 'stable tie'):
            rd.selection(bad)
        bad = copy.deepcopy(row)
        bad['candidates'].append(
            dict(
                label='ordering',
                status='dominated',
                complete_bytes=90,
                byte_limit=100,
                lower_bound=120,
            )
        )
        with self.assertRaisesRegex(ValueError, 'dominance'):
            rd.selection(bad)
        row['status'] = 'failed'
        self.assertIsNone(rd.selection(row))

    def test_old_three_repetitions_do_not_make_three_selection_votes(self):
        cases = {d: [] for d in ('cloth', 'dt4d')}
        for dataset in cases:
            for ceiling in rd.MESH_GRID:
                for field in range(6):
                    repeats = 3 if ceiling in (0.0001, 0.0005, 0.001) else 1
                    cases[dataset].append(
                        dict(
                            dataset=dataset,
                            sample_id=str(field),
                            method='selector-four',
                            epsilon=ceiling,
                            epsilon_ratio=ceiling,
                            cohort='test',
                            encode_repeats=repeats,
                            complete_bytes=100,
                            selection=dict(
                                selected_label='ordering',
                                selected_pipeline='Morton + MDZ',
                                repeated_choice_labels=['ordering'] * repeats,
                            ),
                        )
                    )
        summary = rd.choice_summary(cases)
        self.assertEqual(summary['groups']['pooled-mesh']['decisions'], 60)
        self.assertEqual(summary['groups']['pooled-mesh']['counts']['ordering'], 60)
        self.assertEqual(len(summary['records']), 60)

    def test_compact_can_survive_a_normal_plain_decode_failure(self):
        audit = dict(
            audit_passed=True,
            full_coverage=True,
            visible_samples=20,
            exact_original_timestamps=True,
            exact_original_identities=True,
            exact_original_visibility=True,
            exact_original_organ_labels=True,
            hidden_samples_are_nan=True,
            max_error=0.1,
            rms_error=0.05,
            decoded_sha256='b' * 64,
        )
        sample = dict(shape=[4, 5, 3], visible_positions=20, initial_bbox_diagonal=10)
        receipt = dict(
            cpu_seconds=0.1,
            elapsed_seconds=0.2,
            process_wall_seconds=0.3,
            max_individual_process_rss_mib=10.0,
            supervisor_timeout=False,
        )
        row = dict(
            status='failed',
            complete_bytes=None,
            sample_id='grow',
            method='mdz',
            epsilon=0.5,
            epsilon_ratio=0.05,
            archive_sha256='a' * 64,
            encode_repetitions=[dict(audit=audit)],
            encode_process=dict(receipt, process_returncode=0, status='pass'),
            decode_process=dict(receipt, process_returncode=2),
            compact=dict(
                status='pass',
                complete_bytes=200,
                archive_sha256='c' * 64,
                original_archive_sha256='a' * 64,
                independent_audit=audit,
                decode_repetitions=[dict(decoded_sha256='b' * 64)] * 3,
                decoded_sha256='b' * 64,
                warmup_decoded_sha256='b' * 64,
                exact_inner_bytes=True,
                matches_encoded_output=True,
                decoded_bitwise_equal=None,
                source_loaded_after_all_decode_timers=True,
                decode_seconds=dict(median=0.1),
                wrapper_seconds=dict(median=0.01),
            ),
        )
        normalized = rd.normalize(row, sample, 'growfields', 'test', 1)
        self.assertEqual(normalized['status'], 'failed')
        self.assertIsNone(normalized['complete_bytes'])
        self.assertEqual(normalized['compact']['status'], 'pass')
        self.assertFalse(normalized['compact']['paired_plain_decode_passed'])
        bad = copy.deepcopy(row)
        bad['decode_process']['supervisor_timeout'] = True
        with self.assertRaisesRegex(ValueError, 'Abnormal worker'):
            rd.normalize(bad, sample, 'growfields', 'test', 1)

    def test_lossless_zero_is_not_offset(self):
        rows = [
            dict(ceiling=c, complete=True, rms_percent_D0=0.0, bits_per_observed_position=88.0)
            for c in rd.GROW_GRID
        ]
        _, x, _ = rd.curve_series(rows)
        self.assertEqual(x, [0.0] * 5)

    def test_catalogue_minimum_needs_all_methods_and_uses_fixed_tie_order(self):
        points = [
            dict(
                dataset='growfields',
                transport=t,
                ceiling=e,
                method=m,
                label=rd.LABELS[m],
                complete=True,
                complete_bytes=100,
                rms_percent_D0=0.1,
                rms_error=1.0,
            )
            for t in ('plain', 'compact')
            for e in rd.GROW_GRID
            for m in reversed(rd.GROW_METHODS)
        ]
        self.assertEqual({r['method'] for r in rd.catalogue_minima(points)}, {rd.GROW_METHODS[0]})
        # An incomplete catalogue cannot establish the minimum among all thirteen.
        points[0].update(complete=False, complete_bytes=None)
        row = rd.catalogue_minima(points)[0]
        self.assertFalse(row['complete'])
        self.assertEqual(row['passing'], 12)
        self.assertNotIn('complete_bytes', row)

    def test_passing_resource_receipt_requires_known_bounded_final_usage(self):
        good = dict(
            process_returncode=0,
            supervisor_timeout=False,
            cpu_seconds=0.1,
            elapsed_seconds=0.2,
            process_wall_seconds=0.3,
            max_individual_process_rss_mib=12.0,
        )
        rd.check_process(good)
        for key, value in [
            ('cpu_seconds', None),
            ('cpu_seconds', 91),
            ('max_individual_process_rss_mib', 769),
            ('elapsed_seconds', 91),
            ('process_wall_seconds', 92),
            ('supervisor_timeout', True),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                rd.check_process(dict(good, **{key: value}))


if __name__ == '__main__':
    unittest.main()
