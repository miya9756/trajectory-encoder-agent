"""Shared models and SPERR corrections obey the original mesh contract."""

import unittest
from unittest import mock
import numpy as np
from tests import test_sperr_reference as fixtures
from trajectory_codec.author import reference_sperr_models as ref
from trajectory_codec import container
from trajectory_codec.native import motion_model
from trajectory_codec.mesh import mesh_archive
from trajectory_codec.field import Field


class SharedSPERRTests(unittest.TestCase):
    setUp = fixtures.ReferenceContracts.setUp
    fake_run = fixtures.ReferenceContracts.fake_run

    def encoded(self, ordering='none'):
        with mock.patch.object(ref.sperr, '_run', side_effect=self.fake_run):
            return ref.encode_candidate(
                self.X, self.clock, self.faces, 0.001, binary=self.binary, ordering_profile=ordering
            )

    def test_every_order_has_fresh_source_free_replay_and_complete_accounting(self):
        for order in ref.ORDERINGS:
            blob, m = self.encoded(order)
            self.assertEqual(m['complete_bytes'], len(blob))
            self.assertEqual(
                len(blob),
                m['model_bytes']
                + m['residual_geometry_bytes']
                + m['permutation_bytes']
                + m['outer_header_bytes'],
            )
            with mock.patch.object(ref.sperr, '_run', side_effect=self.fake_run), mock.patch.object(
                motion_model, 'fit_model', side_effect=AssertionError('decoder must not fit source')
            ):
                r = ref.decode_archive(blob, binary=self.binary)
            np.testing.assert_array_equal(r.times, self.clock)
            np.testing.assert_array_equal(r.triangles, self.faces)
            self.assertEqual(r.positions.dtype, np.float32)
            self.assertLessEqual(
                np.linalg.norm(r.positions.astype(float) - self.X, axis=2).max(), 0.001
            )
            self.assertTrue(m['audit_passed'])
            self.assertTrue(m['full_coverage'])

    def test_final_source_audit_is_required_after_residual_audit(self):
        bad = Field(self.X + 0.1, self.clock, triangles=self.faces, metadata={})
        with mock.patch.object(ref.sperr, '_run', side_effect=self.fake_run), mock.patch.object(
            ref, '_decode', return_value=bad
        ):
            with self.assertRaisesRegex(ValueError, 'source Euclidean error'):
                ref.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)

    def test_malformed_identity_order_nested_quality_and_binary_reject_before_author(self):
        blob, _ = self.encoded('morton')
        a, m = container.unpack(blob)
        for k, v in [
            ('shape', [99999, 7, 3]),
            ('epsilon', 0.01),
            ('ordering_profile', 'unknown'),
            ('profile', 'unknown'),
            ('binary_sha256', 'f' * 64),
            ('schema', True),
            ('full_coverage', 1),
            ('external_decoder_required', 1),
        ]:
            with self.subTest(k=k), mock.patch.object(ref.sperr, '_run') as run:
                with self.assertRaises((ValueError, MemoryError)):
                    ref.decode_archive(
                        container.pack(a, dict(m, **{k: v}), compression='none'), binary=self.binary
                    )
                run.assert_not_called()
        bad = dict(a)
        bad['order'] = np.zeros(len(self.X), np.int32)
        with mock.patch.object(ref.sperr, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'permutation'):
                ref.decode_archive(container.pack(bad, m, compression='none'), binary=self.binary)
            run.assert_not_called()

    def test_input_and_workspace_guards_precede_fitting(self):
        with mock.patch.object(motion_model, 'fit_model', side_effect=AssertionError('preflight')):
            with self.assertRaises((ValueError, MemoryError)):
                ref.encode_candidate(
                    self.X,
                    self.clock,
                    self.faces,
                    0.001,
                    binary=self.binary,
                    max_work_bytes=1 << 20,
                )
            with self.assertRaises(ValueError):
                ref.encode_candidate(
                    self.X.astype(np.float64), self.clock, self.faces, 0.001, binary=self.binary
                )
        with self.assertRaises(MemoryError):
            motion_model.fit_model(self.X, 'lattice', max_work_bytes=1 << 20)


if __name__ == '__main__':
    unittest.main()
