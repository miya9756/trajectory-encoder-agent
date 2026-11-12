"""Named fixed-grid metadata only; no codecs, GPU or real source fields."""

import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmarks import hevc_coarse_study as study


def original_fields():
    cases = []
    for dataset, count in (('growfields', 1), ('cloth', 6), ('dt4d', 6)):
        for index in range(count):
            name = dataset + '-' + str(index)
            cases.append(
                dict(
                    dataset=dataset,
                    sample_id=str(index),
                    field_id=name,
                    case_id=name,
                    initial_bbox_diagonal=10.0 if dataset == 'growfields' else 3.7,
                    epsilon=2.0 if dataset == 'growfields' else 0.0037,
                    record_scope='observed' if dataset == 'growfields' else 'mesh',
                    visibility=dict(visible_samples=12),
                    input_files={
                        'positions': dict(
                            path='/original/' + name + '.npy', bytes=123, sha256='a' * 64
                        )
                    },
                )
            )
    return dict(cases=cases)


class UnifiedGridTests(unittest.TestCase):
    def test_default_coarse_ids_order_settings_and_count_remain_unchanged(self):
        old = original_fields()
        cases = study.prepare_cases(old)
        self.assertEqual(len(cases), 104)
        for index, ratio in enumerate(study.RATIOS):
            rows = cases[13 * index : 13 * (index + 1)]
            self.assertEqual([r['field_id'] for r in rows], [r['field_id'] for r in old['cases']])
            for row in rows:
                self.assertEqual(row['grid'], 'coarse')
                self.assertEqual(
                    row['case_id'],
                    'coarse-' + repr(ratio) + '-' + row['dataset'] + '-' + row['sample_id'],
                )
                self.assertEqual(row['variant_id'], 'shipped-selector-' + repr(ratio))
                self.assertEqual(row['epsilon_ratio'], ratio)
                self.assertEqual(row['epsilon'], ratio * row['initial_bbox_diagonal'])

    def test_unified_matrix_has_five_strict_and_eight_coarse_full_field_groups(self):
        old = original_fields()
        before = copy.deepcopy(old)
        cases = study.prepare_cases(old, grid='unified-rd')
        self.assertEqual(old, before)
        self.assertEqual(len(cases), 169)
        self.assertEqual(len({r['case_id'] for r in cases}), 169)
        self.assertEqual([r['cohort_id'] for r in cases[:65]], ['strict'] * 65)
        self.assertEqual([r['cohort_id'] for r in cases[65:]], ['coarse'] * 104)
        for index in range(5):
            group = cases[index * 13 : (index + 1) * 13]
            grow = [r for r in group if r['dataset'] == 'growfields'][0]
            self.assertEqual(grow['epsilon'], study.STRICT_GROW_EPSILONS[index])
            self.assertEqual(grow['epsilon_mode'], 'absolute')
            self.assertEqual(grow['epsilon_setting'], study.STRICT_GROW_EPSILONS[index])
            for row in group[1:]:
                self.assertEqual(row['epsilon_mode'], 'bbox-diagonal-ratio')
                self.assertEqual(row['epsilon_ratio'], study.STRICT_MESH_RATIOS[index])
                self.assertEqual(
                    row['epsilon'], study.STRICT_MESH_RATIOS[index] * row['initial_bbox_diagonal']
                )
        for row in cases:
            source = next(r for r in old['cases'] if r['field_id'] == row['field_id'])
            self.assertEqual(row['input_files'], source['input_files'])
            self.assertEqual(row['visibility'], source['visibility'])
            self.assertEqual(row['original_max_error_ceiling'], source['epsilon'])

    def test_equal_numeric_ceilings_remain_distinct_strict_coarse_cohorts(self):
        cases = study.prepare_cases(original_fields(), grid='unified-rd')
        same = [r for r in cases if r['dataset'] == 'growfields' and r['epsilon'] == 0.5]
        self.assertEqual(len(same), 2)
        self.assertEqual({r['cohort_id'] for r in same}, {'strict', 'coarse'})
        self.assertEqual(len({r['case_id'] for r in same}), 2)
        self.assertEqual(len({r['variant_id'] for r in same}), 2)

    def test_wrong_grid_ceiling_cohort_coverage_or_source_identity_rejected(self):
        with self.assertRaises(ValueError):
            study.grid_spec('custom')
        cases = study.prepare_cases(original_fields(), grid='unified-rd')
        mutations = (
            lambda rows: rows[0].update(epsilon_mode='bbox-diagonal-ratio'),
            lambda rows: rows[0].update(epsilon=0.25),
            lambda rows: rows[0].update(cohort_id='coarse'),
            lambda rows: rows[0].update(selector='selector-four'),
            lambda rows: rows[13]['input_files']['positions'].update(sha256='b' * 64),
            lambda rows: rows.pop(),
        )
        for change in mutations:
            rows = copy.deepcopy(cases)
            change(rows)
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.validate_cases(rows, grid='unified-rd')
        with self.assertRaises(ValueError):
            study.validate_cases(cases)

    def test_combined_rows_retain_grid_and_ceiling_group_for_aggregation(self):
        case = study.prepare_cases(original_fields(), grid='unified-rd')[0]
        row = study.combine(case)
        self.assertEqual(row['status'], 'incomplete')
        self.assertEqual(
            {
                k: row[k]
                for k in ('grid', 'cohort_id', 'ceiling_index', 'epsilon_mode', 'epsilon_setting')
            },
            {
                k: case[k]
                for k in ('grid', 'cohort_id', 'ceiling_index', 'epsilon_mode', 'epsilon_setting')
            },
        )

    def test_preflight_cli_chooses_grid_without_loading_numerical_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / 'manifest.json'
            study.dump(manifest, original_fields())
            for grid, count in (('coarse', 104), ('unified-rd', 169)):
                code = "import sys;from benchmarks.hevc_coarse_study import main;main(sys.argv[1:]);assert not any(n in sys.modules for n in ('numpy','numba','torch','trajectory_codec'))"
                command = [
                    sys.executable,
                    '-c',
                    code,
                    'preflight',
                    '--grid',
                    grid,
                    '--old-manifest',
                    str(manifest),
                    '--output',
                    str(root / 'unused-output'),
                    '--mdz',
                    '/unused-mdz',
                    '--hrtc',
                    '/unused-hrtc',
                ]
                result = subprocess.run(
                    command, check=True, capture_output=True, text=True, timeout=5
                )
                self.assertIn('"cases": ' + str(count), result.stdout)
                self.assertIn('"grid": "' + grid + '"', result.stdout)
            self.assertFalse((root / 'unused-output').exists())


if __name__ == '__main__':
    unittest.main()
