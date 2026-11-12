"""Small protocol/audit checks, without CUDA or real benchmark arrays."""

import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

from benchmarks import hevc_native8_study as study


def fixture():
    cases = []
    for dataset, count in [('growfields', 1), ('cloth', 6), ('dt4d', 6)]:
        for index in range(count):
            cases.append(
                dict(
                    dataset=dataset,
                    sample_id=str(index),
                    case_id=dataset + str(index),
                    field_id=dataset + str(index),
                    epsilon=2.0 if dataset == 'growfields' else 0.001,
                    initial_bbox_diagonal=1.0,
                    input_files={
                        'X.npy': dict(path=dataset + str(index), bytes=12, sha256='a' * 64)
                    },
                    visibility=dict(visible_samples=10),
                )
            )
    return dict(cases=cases)


class Native8Plan(unittest.TestCase):
    def test_fixed_inventory_and_previous_ceiling(self):
        cases = study.prepare_cases(fixture())
        self.assertEqual(len(cases), 156)
        self.assertEqual(len({c['case_id'] for c in cases}), 156)
        self.assertEqual({c['sample_layout'] for c in cases}, {'gray', 'rgb'})
        self.assertEqual({c['crf'] for c in cases}, {None, 0, 8, 16, 24, 32})
        self.assertTrue(all(c['bit_depth'] == 8 and 'epsilon' not in c for c in cases))
        self.assertEqual(cases[0]['original_max_error_ceiling'], 2.0)

    def test_settings_must_refer_to_same_original_field(self):
        old = fixture()
        other = copy.deepcopy(old['cases'][0])
        other['input_files']['X.npy']['sha256'] = 'b' * 64
        old['cases'].append(other)
        with self.assertRaises(ValueError):
            study.prepare_cases(old)

    def test_incomplete_or_mutated_plan_rejected(self):
        old = fixture()
        old['cases'].pop()
        with self.assertRaises(ValueError):
            study.prepare_cases(old)
        cases = study.prepare_cases(fixture())
        cases[0]['bit_depth'] = 12
        with self.assertRaises(ValueError):
            study.validate_cases(cases)

    def test_exploration_bound_depends_only_on_original_peak(self):
        self.assertEqual(study.exploration_epsilon(0.0), 8 * math.sqrt(3))
        self.assertAlmostEqual(study.exploration_epsilon(2.0), 24 * math.sqrt(3))
        for bad in [True, -1.0, float('inf'), float('nan'), '2']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                study.exploration_epsilon(bad)

    def test_changed_protocol_cannot_be_blessed_by_a_later_phase(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'protocol.json'
            path.write_text('{"version":1}')
            initially_pinned = study.sha(path)
            path.write_text('{"version":2}')
            with self.assertRaisesRegex(ValueError, 'Initially pinned protocol'):
                study.verify_binding({}, root, protocol_sha256=initially_pinned)

    def test_disk_monitor_tolerates_only_vanished_temporary_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'stable').write_bytes(b'abc')

            def walk(path, **kwargs):
                self.assertFalse(kwargs['followlinks'])
                yield str(root), ['vanished'], ['stable', 'vanished-file']
                kwargs['onerror'](FileNotFoundError('Concurrent scratch cleanup'))

            with mock.patch.object(study.os, 'walk', side_effect=walk):
                self.assertEqual(study.disk_bytes(root), 3)

            def inaccessible(path, **kwargs):
                kwargs['onerror'](PermissionError('Unexpected permission failure'))
                yield from ()

            with mock.patch.object(study.os, 'walk', side_effect=inaccessible):
                with self.assertRaises(PermissionError):
                    study.disk_bytes(root)
            (root / 'link').symlink_to(root / 'stable')
            with self.assertRaises(ValueError):
                study.disk_bytes(root)

    def test_old_ceiling_failure_does_not_discard_valid_rd_point(self):
        case = study.prepare_cases(fixture())[1]
        quality = dict(rms_error=0.003, max_error=0.006)
        encode = dict(
            status='pass',
            complete_bytes=123,
            archive_sha256='a' * 64,
            archive_path='/retained',
            decoded_sha256='b' * 64,
            exploration_epsilon=20.0,
            verified_encode_seconds=1.0,
        )
        decode = dict(
            status='pass', decoded_sha256='b' * 64, decode_seconds=0.1, independent_audit=quality
        )
        result = study.combine(case, encode, decode)
        self.assertEqual(result['status'], 'pass')
        self.assertFalse(result['reference_pass'])
        self.assertEqual(result['complete_bytes'], 123)
        self.assertEqual(result['archive_path'], '/retained')
        self.assertEqual(result['reference_epsilon'], 0.001)

    def test_cold_decode_is_required_and_bound_to_record_hash(self):
        case = study.prepare_cases(fixture())[0]
        encode = dict(status='pass', complete_bytes=123, decoded_sha256='a' * 64)
        row = study.combine(case, encode)
        self.assertEqual(row['status'], 'incomplete')
        self.assertIsNone(row['complete_bytes'])
        with self.assertRaises(ValueError):
            study.combine(
                case, encode, dict(status='pass', decoded_sha256='b' * 64, independent_audit={})
            )


class Native8IndependentAudit(unittest.TestCase):
    def data(self):
        import numpy as np

        x = np.array(
            [[[0, 0, 0], [0.1, 0, 0]], [[1, 0, 0], [1.1, 0, 0]], [[0, 1, 0], [0, 1.1, 0]]],
            np.float32,
        )
        valid = np.ones(x.shape[:2], bool)
        return dict(
            positions=x,
            times=np.array([0.0, 1.0], np.float64),
            valid=valid,
            track_ids=np.arange(3, dtype='<u4'),
            organ_labels=np.array([-2, 0, 3], np.int32),
        )

    def test_peak_ignores_hidden_nan_and_normalizer_is_verified(self):
        from benchmarks.hevc_native8_worker import source_bounds

        values = self.data()
        values['valid'][0, 1] = False
        values['positions'][0, 1] = float('nan')
        case = dict(initial_bbox_diagonal=math.sqrt(2))
        peak, epsilon = source_bounds(values, case)
        self.assertAlmostEqual(peak, 1.1, places=6)
        self.assertEqual(epsilon, study.exploration_epsilon(peak))
        with self.assertRaises(ValueError):
            source_bounds(values, dict(initial_bbox_diagonal=1.0))

    def test_observed_labels_clock_and_source_error_audited(self):
        import numpy as np
        from benchmarks.hevc_native8_worker import audit, record_hash
        from trajectory_codec.observed_archive import ObservedRecord

        values = self.data()
        x = values['positions'].copy()
        x[:, 1, 0] += 0.01
        record = ObservedRecord(
            x,
            values['times'].copy(),
            values['valid'].copy(),
            values['track_ids'].copy(),
            values['organ_labels'].copy(),
            {},
        )
        case = dict(record_scope='observed', original_max_error_ceiling=0.001)
        quality = audit(values, record, case, 1.0)
        self.assertTrue(quality['audit_passed'])
        self.assertFalse(quality['reference_pass'])
        original_digest = record_hash(SimpleNamespace(**values))[0]
        self.assertNotEqual(original_digest, record_hash(record)[0])
        bad = ObservedRecord(
            x,
            values['times'].copy(),
            values['valid'].copy(),
            values['track_ids'].copy(),
            values['organ_labels'].astype(np.uint32),
            {},
        )
        with self.assertRaises(ValueError):
            audit(values, bad, case, 1.0)

    def test_worker_helpers_import_no_torch(self):
        from benchmarks.hevc_native8_worker import no_sorter_or_torch

        result = no_sorter_or_torch()
        self.assertFalse(result['torch_loaded'])
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
