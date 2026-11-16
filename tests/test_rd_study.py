"""Case grid and aggregation of the fresh rate-distortion driver."""

import math
import subprocess
import sys
from pathlib import Path
import unittest

from benchmarks import rd_study as study

ROOT = Path(__file__).resolve().parents[1]


def fields():
    result = []
    for dataset, count in study.FIELD_COUNTS.items():
        for index in range(count):
            observed = dataset == 'growfields'
            result.append(
                dict(
                    dataset=dataset,
                    sample_id=f'{dataset}{index}',
                    input_files={},
                    semantic_files={},
                    source_shape=[4, 8, 3],
                    source_dtype='<f4',
                    visibility=dict(visible_samples=32),
                    record_scope='observed' if observed else 'mesh',
                    topology=None if observed else dict(faces=2),
                    initial_bbox_diagonal=2.0 + index,
                )
            )
    return result


class RDStudyContracts(unittest.TestCase):
    def test_full_grid_has_every_series_setting_and_field_once(self):
        cases = study.prepare_cases(fields())
        self.assertEqual(len(cases), 1321)
        counts = {}
        for case in cases:
            counts[case['series']] = counts.get(case['series'], 0) + 1
        self.assertEqual(counts['selector'], 13 * 13)
        self.assertEqual(counts['hrtc'], 5 * 13)
        self.assertEqual(counts['mdz'], 5 * 12)
        self.assertEqual(counts['mdz-rig'], 5 * 12)
        self.assertEqual(counts['sparse-rig'], 5 * 12)
        self.assertEqual(counts['sparse-spectrum'], 5 * 12)
        self.assertEqual(counts['native-temporal'], 5)
        self.assertEqual(counts['hevc8-gray'], 6 * 13)
        self.assertEqual(counts['hevc12-lossless'], 13)
        self.assertEqual(list(counts), list(study.SERIES))

    def test_ceilings_scale_meshes_by_diagonal_and_keep_growfields_absolute(self):
        cases = {c['case_id']: c for c in study.prepare_cases(fields(), ['selector', 'hevc8-rgb'])}
        mesh = cases['selector-strict-2-cloth-cloth1']
        self.assertEqual(mesh['epsilon'], 0.0005 * 3.0)
        self.assertEqual(mesh['epsilon_mode'], 'bbox-diagonal-ratio')
        grow = cases['selector-strict-2-growfields-growfields0']
        self.assertEqual((grow['epsilon'], grow['epsilon_mode']), (0.5, 'absolute'))
        coarse = cases['selector-coarse-0.5-growfields-growfields0']
        self.assertEqual(coarse['epsilon'], 0.5 * 2.0)
        video = cases['hevc8-rgb-crf-lossless-dt4d-dt4d0']
        self.assertIsNone(video['epsilon'])
        self.assertIsNone(video['epsilon_setting'])
        self.assertTrue(video['definition']['gpu'])

    def test_series_definitions_name_their_dependencies(self):
        self.assertEqual(study.definition('hrtc', 'cloth')['encoder'], 'author-mesh')
        observed = study.definition('hrtc', 'growfields')
        self.assertEqual(
            (observed['encoder'], observed['candidate']), ('observed-candidate', 'hrtc')
        )
        self.assertEqual(tuple(observed['binaries']), ('hrtc',))
        self.assertEqual(tuple(study.definition('native-auto', 'dt4d')['binaries']), ())
        with self.assertRaises(ValueError):
            study.definition('mdz', 'growfields')
        with self.assertRaises(ValueError):
            study.prepare_cases(fields(), ['selector', 'selector'])
        with self.assertRaises(ValueError):
            study.prepare_cases(fields()[:-1] + [dict(fields()[0])])

    def test_incomplete_group_reports_no_bytes(self):
        def row(sample, status='pass'):
            return dict(
                dataset='cloth',
                series='mdz',
                setting='strict-0',
                sample_id=sample,
                status=status,
                visible_samples=10,
                complete_bytes=100,
                normalized_mse=4e-6,
                max_error=0.01,
                initial_bbox_diagonal=2.0,
                verified_encode_seconds=1.0,
                sourcefree_decode_seconds=0.5,
            )

        complete = study.aggregate([row(i) for i in range(6)])[0]
        self.assertTrue(complete['complete'])
        self.assertEqual(complete['complete_bytes'], 600)
        self.assertEqual(complete['rate_bits_per_observed_XYZ'], 80.0)
        self.assertTrue(math.isclose(complete['rms_percent_D0'], 0.2))
        self.assertTrue(math.isclose(complete['max_error_percent_D0'], 0.5))
        for rows in ([row(i) for i in range(5)], [row(i) for i in range(5)] + [row(5, 'failed')]):
            point = study.aggregate(rows)[0]
            self.assertFalse(point['complete'])
            self.assertNotIn('complete_bytes', point)

    def test_controller_imports_no_numerical_module(self):
        code = (
            'import sys\nimport benchmarks.rd_study\n'
            "assert not any(n in sys.modules for n in ('numpy','scipy','numba','zstandard'))\n"
        )
        result = subprocess.run(
            [sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True, timeout=20
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
