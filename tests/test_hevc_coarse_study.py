"""Small coarse-context protocol checks; no real source fields or GPU."""

import copy
import math
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

from benchmarks import hevc_coarse_study as study


def manifest():
    fields = []
    for dataset, count in [('growfields', 1), ('cloth', 6), ('dt4d', 6)]:
        for index in range(count):
            d0 = 10.0 if dataset == 'growfields' else 1.0
            fields.append(
                dict(
                    dataset=dataset,
                    sample_id=str(index),
                    case_id=dataset + str(index),
                    field_id=dataset + str(index),
                    epsilon=2.0 if dataset == 'growfields' else 0.001,
                    initial_bbox_diagonal=d0,
                    input_files={
                        'X.npy': dict(path=dataset + str(index), bytes=12, sha256='a' * 64)
                    },
                    visibility=dict(visible_samples=10),
                    bit_depth=12,
                    crf=0,
                    lossless=False,
                )
            )
    return dict(cases=fields)


class CoarseProtocol(unittest.TestCase):
    def test_fixed_one_hundred_four_cases_and_normalized_grow_ceiling(self):
        cases = study.prepare_cases(manifest())
        self.assertEqual(len(cases), 104)
        self.assertEqual(len({c['case_id'] for c in cases}), 104)
        self.assertEqual({c['epsilon_ratio'] for c in cases}, set(study.RATIOS))
        self.assertTrue(all(c['objective'] == 'plain' for c in cases))
        self.assertTrue(all('bit_depth' not in c and 'crf' not in c for c in cases))
        self.assertTrue(
            all(
                c['phase_kind'] == 'standalone-selector' and c['candidate'].startswith('shipped-')
                for c in cases
            )
        )
        self.assertEqual(cases[0]['epsilon'], 0.02)
        self.assertEqual(cases[0]['selector'], 'observed-balanced')
        self.assertEqual(cases[1]['selector'], 'selector-four')

    def test_incomplete_or_changed_profiles_rejected(self):
        source = manifest()
        source['cases'].pop()
        with self.assertRaises(ValueError):
            study.prepare_cases(source)
        cases = study.prepare_cases(manifest())
        cases[0]['objective'] = 'compact'
        with self.assertRaises(ValueError):
            study.validate_cases(cases)
        cases = study.prepare_cases(manifest())
        cases[0]['epsilon'] *= 2
        with self.assertRaises(ValueError):
            study.validate_cases(cases)

    def test_source_disagreement_rejected(self):
        source = manifest()
        changed = copy.deepcopy(source['cases'][0])
        changed['input_files']['X.npy']['sha256'] = 'b' * 64
        source['cases'].append(changed)
        with self.assertRaises(ValueError):
            study.prepare_cases(source)

    def test_protocol_change_not_reblessed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / 'protocol.json'
            p.write_text('{"version":1}')
            initial = study.sha(p)
            p.write_text('{"version":2}')
            with self.assertRaisesRegex(ValueError, 'Initially pinned protocol'):
                study.verify_binding({}, root, protocol_sha256=initial)

    def test_cold_decode_required(self):
        case = study.prepare_cases(manifest())[0]
        encode = dict(status='pass', complete_bytes=123, decoded_sha256='a' * 64)
        result = study.combine(case, encode)
        self.assertEqual(result['status'], 'incomplete')
        self.assertIsNone(result['complete_bytes'])
        with self.assertRaises(ValueError):
            study.combine(case, encode, dict(status='pass', decoded_sha256='b' * 64))

    def test_combined_row_has_shipped_plain_normalized_ceiling(self):
        case = study.prepare_cases(manifest())[0]
        encode = dict(
            status='pass',
            complete_bytes=123,
            decoded_sha256='a' * 64,
            archive_sha256='b' * 64,
            verified_encode_seconds=1.0,
        )
        decode = dict(
            status='pass',
            decoded_sha256='a' * 64,
            decode_seconds=0.1,
            independent_audit=dict(rms_error=0.01, max_error=0.015),
        )
        row = study.combine(case, encode, decode)
        self.assertEqual(row['status'], 'pass')
        self.assertTrue(row['shipped'])
        self.assertEqual(row['transport'], 'plain')
        self.assertEqual(row['epsilon_ratio'], 0.002)
        self.assertEqual(row['normalized_mse'], 0.000001)
        self.assertEqual(row['reference_epsilon'], case['epsilon'])
        self.assertTrue(row['reference_pass'])
        self.assertEqual(row['old_cap_epsilon'], case['original_max_error_ceiling'])

    def test_cpu_grid_definitions_allowed_and_gpu_dependencies_rejected(self):
        from benchmarks.hevc_coarse_worker import no_gpu_encoder_dependencies

        with mock.patch.dict(sys.modules, {'trajectory_codec.video.plas_grid': SimpleNamespace()}):
            self.assertTrue(no_gpu_encoder_dependencies()['cpu_grid_module_loaded'])
        for name in ['torch', 'trajectory_codec.video.plas_cuda', 'numba.cuda', 'plas.core']:
            with mock.patch.dict(sys.modules, {name: SimpleNamespace()}):
                with self.assertRaises(ValueError):
                    no_gpu_encoder_dependencies()

    def test_audit_metadata_uses_coarse_ceiling_and_names_old_cap_explicitly(self):
        from benchmarks.hevc_coarse_worker import audit

        old = dict(
            audit_passed=True,
            full_coverage=True,
            max_error=0.01,
            reference_epsilon=0.001,
            reference_pass=False,
            exploration_epsilon=0.02,
        )
        with mock.patch('benchmarks.hevc_coarse_worker.full_audit', return_value=old):
            q = audit(None, None, dict(record_scope='mesh', original_max_error_ceiling=0.001), 0.02)
        self.assertEqual(q['reference_epsilon'], 0.02)
        self.assertTrue(q['reference_pass'])
        self.assertEqual(q['acceptance_epsilon'], 0.02)
        self.assertNotIn('exploration_epsilon', q)
        self.assertEqual(q['old_cap_epsilon'], 0.001)
        self.assertFalse(q['old_cap_pass'])

    def test_registered_observed_record_structural_contract(self):
        import numpy as np
        from benchmarks.hevc_coarse_worker import audit

        values = dict(
            positions=np.zeros((3, 2, 3), np.float32),
            times=np.arange(2, dtype=np.float64),
            valid=np.ones((3, 2), bool),
            track_ids=np.arange(3, dtype='<u4'),
            organ_labels=np.array([-1, 0, 3], np.int32),
        )
        record = SimpleNamespace(**{k: v.copy() for k, v in values.items()})
        q = audit(
            values, record, dict(record_scope='observed', original_max_error_ceiling=0.001), 0.02
        )
        self.assertTrue(q['audit_passed'])
        self.assertEqual(q['reference_epsilon'], 0.02)
        record.organ_labels = record.organ_labels.astype(np.uint32)
        with self.assertRaises(ValueError):
            audit(
                values,
                record,
                dict(record_scope='observed', original_max_error_ceiling=0.001),
                0.02,
            )

    def test_source_normalizer_checks_original_frame(self):
        import numpy as np
        from benchmarks.hevc_coarse_worker import normalize

        values = dict(
            positions=np.array([[[0, 0, 0]], [[1, 0, 0]], [[0, 1, 0]]], np.float32),
            valid=np.ones((3, 1), bool),
        )
        self.assertAlmostEqual(
            normalize(values, dict(initial_bbox_diagonal=math.sqrt(2))), math.sqrt(2)
        )
        with self.assertRaises(ValueError):
            normalize(values, dict(initial_bbox_diagonal=1.0))

    def test_mesh_worker_uses_complete_public_packet_without_benchmark_wrap(self):
        import numpy as np
        from benchmarks.hevc_coarse_worker import encode_mesh

        faces = np.array([[0, 1, 2]], np.int32)
        values = dict(
            positions=np.zeros((3, 20, 3), np.float32),
            times=np.arange(20, dtype=np.float64),
            triangles=faces,
        )
        metrics = dict(
            selected='MDZ',
            complete_bytes=13,
            source_topology_dtype='<i4',
            inner_bytes=5,
            topology_identity_bytes=8,
        )
        with mock.patch(
            'trajectory_codec.author.reference_mdz_pipeline.encode_candidate',
            return_value=(b'public-packet', metrics),
        ) as encode:
            with mock.patch(
                'trajectory_codec.mesh.mesh_dtype_envelope.wrap',
                side_effect=AssertionError('Benchmark must not wrap product packets'),
            ):
                blob, row, framing = encode_mesh(
                    values, 0.01, binary='/trusted/mdz', max_work_bytes=256 << 20, wall_seconds=88.0
                )
        self.assertEqual(blob, b'public-packet')
        self.assertIs(row, metrics)
        self.assertIs(encode.call_args.args[2], faces)
        self.assertEqual(framing['source_topology_dtype'], '<i4')
        self.assertEqual(framing['public_selector_bytes'], 13)
        self.assertEqual(framing['topology_identity_bytes'], 8)
        with mock.patch(
            'trajectory_codec.author.reference_mdz_pipeline.encode_candidate',
            return_value=(b'public-packet', dict(metrics, complete_bytes=5)),
        ):
            with self.assertRaises(ValueError):
                encode_mesh(
                    values, 0.01, binary='/trusted/mdz', max_work_bytes=256 << 20, wall_seconds=88.0
                )


if __name__ == '__main__':
    unittest.main()
