"""Metadata-only figure scope checks; never render invented scientific data."""

import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'matched_three_plot', Path(__file__).resolve().parents[1] / 'scripts/plot_matched_three.py'
)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def summary():
    rows = []
    for dataset in plot.CORPORA:
        methods = plot.GROW_METHODS if dataset == 'growfields' else plot.MESH_METHODS
        ratios = (0.0049,) if dataset == 'growfields' else plot.RATIOS
        cases = 1 if dataset == 'growfields' else 6
        for ratio in ratios:
            for method in methods:
                size = 1000000 + len(rows) * 1000
                rows.append(
                    dict(
                        dataset=dataset,
                        method=method,
                        epsilon_ratio=ratio,
                        cases=cases,
                        passing=cases,
                        complete=True,
                        complete_bytes=size,
                        byte_repetition_min=size,
                        byte_repetition_max=size,
                        encode_seconds=1.0 + len(rows) / 100,
                        decode_seconds=0.1 + len(rows) / 1000,
                        rms_error=0.1,
                        max_over_epsilon=0.9,
                    )
                )
    studies = {
        dataset: dict(
            status='complete',
            expected_cases=13 if dataset == 'growfields' else 216,
            finished_cases=13 if dataset == 'growfields' else 216,
            failed_cases=0,
        )
        for dataset in plot.CORPORA
    }
    return dict(
        schema=1,
        new_experiments=True,
        numerical_source_sha256={'codec.py': 'a' * 64},
        studies=studies,
        rows=rows,
        all_cases_passed=True,
    )


class MatchedFigureContracts(unittest.TestCase):
    def test_all_methods_keep_only_the_declared_middle_mesh_bound(self):
        selected = plot.select_rows(summary())
        self.assertEqual([len(selected[d]) for d in plot.CORPORA], [13, 12, 12])
        for dataset in ('cloth', 'dt4d'):
            self.assertEqual({r['epsilon_ratio'] for r in selected[dataset]}, {0.0005})
            self.assertEqual({r['method'] for r in selected[dataset]}, set(plot.MESH_METHODS))
        self.assertEqual(plot.role('selector-four'), 'shipped')
        self.assertEqual(plot.role('mdz-combined'), 'composition')
        self.assertEqual(plot.role('hrtc'), 'author')

    def test_partial_studies_historical_rows_and_transport_points_are_rejected(self):
        for target in ('partial', 'historical', 'transport', 'duplicate', 'zero_time'):
            changed = summary()
            if target == 'partial':
                changed['studies']['dt4d']['finished_cases'] -= 1
            if target == 'historical':
                changed['new_experiments'] = False
            if target == 'transport':
                changed['rows'][0]['method'] = 'compact-wrapper'
            if target == 'duplicate':
                changed['rows'].append(copy.deepcopy(changed['rows'][0]))
            if target == 'zero_time':
                changed['rows'][0]['decode_seconds'] = 0.0
            with self.subTest(target=target), self.assertRaises(ValueError):
                plot.select_rows(changed)

    def test_failed_cases_remain_visible_as_failures_without_size_or_time_credit(self):
        changed = summary()
        row = changed['rows'][0]
        row.update(
            passing=0, complete=False, complete_bytes=None, encode_seconds=None, decode_seconds=None
        )
        changed['studies']['growfields']['failed_cases'] = 1
        changed['all_cases_passed'] = False
        selected = plot.select_rows(changed)
        self.assertFalse(selected['growfields'][0]['complete'])
        row['complete_bytes'] = 1
        with self.assertRaisesRegex(ValueError, 'Failed/partial'):
            plot.select_rows(changed)

    def test_byte_ranges_are_descriptive_and_must_contain_the_first_accepted_size(self):
        changed = summary()
        row = changed['rows'][0]
        row['byte_repetition_max'] = row['complete_bytes'] + 100
        plot.select_rows(changed)
        row['byte_repetition_min'] = row['complete_bytes'] + 1
        with self.assertRaisesRegex(ValueError, 'Repetition byte ranges'):
            plot.select_rows(changed)


if __name__ == '__main__':
    unittest.main()
