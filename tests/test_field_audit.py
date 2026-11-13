"""Study-neutral complete-field audits retain typed identities and scope."""

from __future__ import annotations
import copy
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from benchmarks.field_audit import full_audit, record_hash, source_arrays, initial_diagonal


class FieldAuditContracts(unittest.TestCase):
    def mesh(self):
        x = np.array(
            [[[0, 0, 0], [0.01, 0, 0]], [[1, 0, 0], [1, 0.01, 0]], [[0, 1, 0], [0, 1, 0.01]]],
            np.float32,
        )
        values = dict(
            positions=x,
            times=np.array([-0.0, 0.25], np.float64),
            triangles=np.array([[0, 1, 2]], np.int32),
            valid=np.ones((3, 2), bool),
        )
        return values, SimpleNamespace(
            positions=x.copy(), times=values['times'].copy(), triangles=values['triangles'].copy()
        )

    def test_mesh_structural_record_requires_exact_source_dtype_clock_and_faces(self):
        v, r = self.mesh()
        c = dict(record_scope='mesh')
        q = full_audit(v, r, c, 0.01)
        self.assertTrue(q['full_coverage'])
        self.assertEqual(q['visible_samples'], 6)
        r.triangles = r.triangles.astype(np.uint32)
        with self.assertRaisesRegex(ValueError, 'topology'):
            full_audit(v, r, c, 0.01)
        r.triangles = v['triangles'].copy()
        r.times[0] = 0.0
        with self.assertRaisesRegex(ValueError, 'clock'):
            full_audit(v, r, c, 0.01)

    def test_mesh_cannot_invent_observed_identity_or_exceed_error_bound(self):
        v, r = self.mesh()
        r.track_ids = np.arange(3, dtype=np.uint32)
        with self.assertRaisesRegex(ValueError, 'attributes'):
            full_audit(v, r, dict(record_scope='mesh'), 0.01)
        r.track_ids = None
        r.positions[0, 0, 0] = 0.1
        with self.assertRaisesRegex(ValueError, 'ceiling'):
            full_audit(v, r, dict(record_scope='mesh'), 0.01)

    def test_observed_structural_record_retains_signed_labels_and_hidden_samples(self):
        v, r = self.mesh()
        v.pop('triangles')
        v['valid'][1, 0] = False
        v['positions'][1, 0] = np.nan
        v['track_ids'] = np.arange(3, dtype=np.uint32)
        v['organ_labels'] = np.array([-1, 0, 3], np.int32)
        r = SimpleNamespace(
            **{'labels' if k == 'organ_labels' else k: a.copy() for k, a in v.items()}
        )
        self.assertTrue(full_audit(v, r, dict(record_scope='observed'), 0.01)['audit_passed'])
        r.labels = r.labels.astype(np.int64)
        with self.assertRaises(ValueError):
            full_audit(v, r, dict(record_scope='observed'), 0.01)

    def test_record_hash_distinguishes_typed_index_bits(self):
        _, r = self.mesh()
        a, fields = record_hash(r)
        r.triangles = r.triangles.view(np.uint32)
        b, _ = record_hash(r)
        self.assertNotEqual(a, b)
        self.assertEqual(fields['triangles']['dtype'], '<i4')

    def test_normalizer_checks_original_visible_frame0_only(self):
        v, _ = self.mesh()
        v['positions'][1, 1] = [500, 500, 500]
        self.assertAlmostEqual(initial_diagonal(v, dict(initial_bbox_diagonal=2**0.5)), 2**0.5)
        with self.assertRaisesRegex(ValueError, 'normalizer'):
            initial_diagonal(v, dict(initial_bbox_diagonal=1.0))

    def test_loader_checks_workspace_before_opening_original_arrays(self):
        c = dict(
            source_shape=[3, 2, 3],
            semantic_files=dict(positions='x.npy'),
            input_files={'x.npy': dict(path='/unused', bytes=1 << 20)},
        )
        with mock.patch('numpy.load', side_effect=AssertionError('Must preflight')) as load:
            with self.assertRaises(MemoryError):
                source_arrays(c, max_work_bytes=1 << 20)
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
