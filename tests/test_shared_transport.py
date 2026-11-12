"""Shared framing checks preserve codec-specific envelope strictness."""

import unittest
import numpy as np
from trajectory_codec import container
from trajectory_common.reference_transport import mesh_identity
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime


class SharedTransportTests(unittest.TestCase):
    def fixture(self, *, extra=False):
        metadata = dict(schema=1, vertices=3)
        if extra:
            metadata['extra'] = 'accepted only by legacy permissive envelopes'
        faces = np.array([[0, 1, 2]], dtype='<u4')
        packet = container.pack(dict(triangles=faces), metadata, compression='zstd')
        return dict(
            topology=np.frombuffer(packet, np.uint8), times=np.array([1.0, 1.5], dtype='<f8')
        ), faces

    def test_original_identity_and_clock(self):
        arrays, faces = self.fixture()
        np.testing.assert_array_equal(mesh_identity(arrays, 3), faces)
        arrays['times'] = arrays['times'][::-1]
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            mesh_identity(arrays, 3)

    def test_original_metadata_variants_stay_distinct(self):
        arrays, faces = self.fixture(extra=True)
        np.testing.assert_array_equal(mesh_identity(arrays, 3), faces)
        with self.assertRaisesRegex(ValueError, 'topology'):
            mesh_identity(arrays, 3, strict_metadata=True)
        arrays, _ = self.fixture()
        with self.assertRaises(ValueError):
            mesh_identity(arrays, 2)

    def test_input_policies_keep_different_workspace_and_source_bound_contracts(self):
        x = np.zeros((3, 2, 3), np.float32)
        clock = np.array([1.0, 2.0])
        faces = np.array([[0, 1, 2]], np.uint32)
        base = ReferenceRuntime(ReferencePolicy('Base'))
        hrtc = ReferenceRuntime(
            ReferencePolicy(
                'HRTC',
                input_copies=6,
                little_endian=True,
                return_source_bound=True,
                max_scalar_trajectories=65535,
                max_stream_bytes=64 << 20,
                max_transient_bytes=192 << 20,
            )
        )
        a = base.inputs(x, clock, faces, 0.01, 32 << 20)
        b = hrtc.inputs(x, clock, faces, 0.01, 32 << 20)
        self.assertEqual(len(a), 3)
        self.assertEqual(len(b), 4)
        self.assertEqual(b[-1] - a[-1], 2 * x.nbytes)
        self.assertEqual(b[2], np.nextafter(1.0, np.inf))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


if __name__ == '__main__':
    unittest.main()
