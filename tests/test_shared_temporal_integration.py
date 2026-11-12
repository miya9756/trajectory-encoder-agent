"""The experimental field and mesh formats use the common source-free decoder."""

import unittest
from unittest import mock

import numpy as np

from trajectory_agent.archive import decode_archive
from trajectory_codec import api, archive_envelope
from trajectory_codec.native import shared_temporal
from trajectory_codec.mesh.mesh_archive import MeshRecord


class SharedTemporalIntegration(unittest.TestCase):
    def test_field_mesh_and_compact_use_source_free_dispatch_and_exact_identity(self):
        times = np.array([-0.0, 0.1, 0.3, 0.6, 1.0], np.float64)
        x = np.empty((3, len(times), 3), np.float32)
        for row in range(3):
            x[row] = np.column_stack((row + times, times**2, row * 0.5 - times))
        faces = np.array([[2, 0, 1]], np.uint32)
        candidate, _ = shared_temporal.encode(
            x, times, 0.002, policy='entropy', group_size=2, k_paths=3
        )
        mesh = shared_temporal.pack_mesh(candidate, faces)
        compact = archive_envelope.compact(mesh)
        with mock.patch.object(
            shared_temporal, 'encode', side_effect=AssertionError('Decode must not refit')
        ):
            field = decode_archive(candidate)
            decoded = decode_archive(mesh)
            enveloped = decode_archive(compact)
        self.assertIsInstance(decoded, MeshRecord)
        self.assertEqual(field.positions.dtype, x.dtype)
        self.assertTrue(np.all(field.valid))
        for record in (field, decoded, enveloped):
            self.assertEqual(record.positions.shape, x.shape)
            self.assertEqual(record.positions.dtype, x.dtype)
            self.assertEqual(record.times.tobytes(), times.tobytes())
            self.assertTrue(
                api.audit(x, record.positions, np.ones(x.shape[:2], bool), 0.002)['passed']
            )
        np.testing.assert_array_equal(decoded.positions, enveloped.positions)
        self.assertEqual(decoded.triangles.tobytes(), faces.tobytes())
        self.assertEqual(enveloped.triangles.dtype, faces.dtype)
        self.assertEqual(enveloped.triangles.tobytes(), faces.tobytes())


if __name__ == '__main__':
    unittest.main()
