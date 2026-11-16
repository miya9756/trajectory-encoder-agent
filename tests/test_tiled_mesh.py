"""A mesh above one selection: tiled vertices and one exact triangle packet."""

import unittest
from unittest import mock

import numpy as np

from trajectory_agent import observed, tiled_mesh
from trajectory_codec import container
from trajectory_codec.mesh import topology_packet

EPSILON = 0.01


def mesh(side=18, frames=12, seed=0):
    """A waving sheet of side x side vertices with two triangles per cell."""
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side), indexing='ij')
    rest = np.stack([u, v, 0 * u], axis=-1).reshape(-1, 1, 3)
    t = np.linspace(0, 1, frames)[None, :, None]
    x = rest + np.concatenate(
        [0 * rest[..., :2] * t, 0.3 * np.sin(3 * t + 2 * rest[..., :1])], axis=-1
    )
    x = (x + 0.001 * rng.standard_normal(x.shape)).astype(np.float32)
    index = np.arange(side * side).reshape(side, side)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    faces = np.stack([np.stack([a, b, c], -1), np.stack([b, d, c], -1)], axis=2).reshape(-1, 3)
    return x, faces


class TiledMeshTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            observed, 'source_fingerprints', return_value={'test': 'stable'}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.x, faces = mesh()
        self.faces = faces.astype(np.int32)
        self.times = np.linspace(2.0, 3.0, self.x.shape[1])
        self.options = dict(
            tile_tracks=100,
            candidates=['native-delta', 'native-temporal'],
            max_work_bytes=512 << 20,
            tile_work_bytes=128 << 20,
        )

    def encode(self, faces=None, **changes):
        return tiled_mesh.select_tiled_mesh(
            self.x,
            self.times,
            self.faces if faces is None else faces,
            EPSILON,
            **dict(self.options, **changes),
        )

    def decode(self, blob):
        return tiled_mesh.decode_tiled_mesh(blob, max_work_bytes=512 << 20)

    def test_roundtrip_keeps_every_vertex_and_the_exact_triangles(self):
        blob, plan = self.encode()
        record = self.decode(blob)
        self.assertEqual(record.scope, 'mesh')
        self.assertEqual(record.positions.dtype, self.x.dtype)
        error = np.linalg.norm(record.positions.astype(np.float64) - self.x, axis=2).max()
        self.assertLessEqual(error, EPSILON)
        self.assertEqual(record.times.tobytes(), self.times.tobytes())
        self.assertEqual(record.triangles.dtype, self.faces.dtype)
        self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
        self.assertIsNone(record.valid)
        self.assertEqual(plan['status'], 'selected')
        self.assertEqual(len(plan['field']['tiles']), 4)
        self.assertEqual(plan['complete_bytes'], len(blob))
        self.assertEqual(
            plan['field_bytes'] + plan['topology_bytes'] + plan['framing_bytes'], len(blob)
        )
        self.assertTrue(plan['independent_audit']['triangles_exact'])
        self.assertLessEqual(plan['independent_audit']['max_error'], EPSILON)

    def test_triangles_are_stored_once_whether_or_not_their_corners_share_a_tile(self):
        blob, plan = self.encode()
        self.assertEqual(sum(tile['tracks'] for tile in plan['field']['tiles']), len(self.x))
        arrays, meta = container.unpack(blob)
        self.assertEqual(set(arrays), {'field', 'topology'})
        self.assertEqual(meta['faces'], len(self.faces))
        packet = arrays['topology'].tobytes()
        self.assertEqual(
            packet,
            topology_packet.pack(self.faces.astype('<u4'), len(self.x), storage='compact'),
        )
        self.assertLess(len(packet), self.faces.astype('<u4').nbytes // 4)

    def test_the_cut_that_separates_fewer_triangles_is_taken(self):
        _, plan = self.encode()
        crossing = plan['partition']['triangles_across_tiles']
        self.assertEqual(set(crossing), {'morton', 'given'})
        best = min(crossing, key=crossing.get)
        self.assertEqual(plan['partition']['order'], best)
        # Scrambled vertex numbers make the given order useless and Morton wins.
        rng = np.random.default_rng(3)
        shuffle = rng.permutation(len(self.x))
        inverse = np.argsort(shuffle)
        x, faces = self.x[shuffle], inverse[self.faces].astype(np.int32)
        blob, plan = tiled_mesh.select_tiled_mesh(x, self.times, faces, EPSILON, **self.options)
        crossing = plan['partition']['triangles_across_tiles']
        self.assertLess(crossing['morton'], crossing['given'])
        self.assertEqual(plan['partition']['order'], 'morton')
        for order in ('morton', 'given'):
            forced, forced_plan = tiled_mesh.select_tiled_mesh(
                x, self.times, faces, EPSILON, order=order, **self.options
            )
            self.assertEqual(forced_plan['partition']['order'], order)
            self.assertEqual(self.decode(forced).triangles.tobytes(), faces.tobytes())
        with self.assertRaises(ValueError):
            self.encode(order='random')

    def test_the_original_index_type_and_order_come_back(self):
        rng = np.random.default_rng(1)
        shuffled = self.faces[rng.permutation(len(self.faces))][:, ::-1]
        for kind in ('<u2', '<i8', '>i4', '<u4'):
            with self.subTest(kind=kind):
                faces = np.ascontiguousarray(shuffled.astype(kind))
                blob, _ = self.encode(faces)
                restored = self.decode(blob).triangles
                self.assertEqual(restored.dtype.str, faces.dtype.str)
                self.assertEqual(restored.tobytes(), faces.tobytes())

    def test_inputs_are_checked(self):
        bad_positions = self.x.copy()
        bad_positions[3, 4, 1] = np.nan
        with self.assertRaises(ValueError):
            tiled_mesh.select_tiled_mesh(
                bad_positions, self.times, self.faces, EPSILON, **self.options
            )
        outside = self.faces.copy()
        outside[0, 0] = len(self.x)
        repeated = self.faces.copy()
        repeated[0, 1] = repeated[0, 0]
        for faces in (outside, repeated, self.faces[:0], self.faces.astype(np.float32)):
            with self.assertRaises(ValueError):
                self.encode(faces)
        with self.assertRaises(ValueError):
            tiled_mesh.select_tiled_mesh(
                self.x.astype(np.int32), self.times, self.faces, EPSILON, **self.options
            )

    def test_a_failed_tile_fails_the_mesh_and_keeps_the_plan(self):
        with self.assertRaises(observed.FieldSelectionFailure) as failure:
            self.encode(candidates=['mdz'])
        self.assertEqual(failure.exception.plan['status'], 'failed')

    def test_changed_archives_are_rejected(self):
        blob, _ = self.encode()
        arrays, meta = container.unpack(blob)

        def repack(changed=arrays, metadata=meta, compression='none'):
            return container.pack(changed, metadata, compression=compression)

        fewer = self.faces[:-1].astype('<u4')
        other = topology_packet.pack(fewer, len(self.x), storage='compact')
        wrong_vertices = topology_packet.pack(
            self.faces.astype('<u4'), len(self.x) + 1, storage='compact'
        )
        mutations = [
            repack(metadata=dict(meta, kind='tiled-mesh-v2')),
            repack(metadata=dict(meta, faces=meta['faces'] + 1)),
            repack(metadata=dict(meta, topology_dtype='<f4')),
            repack(metadata=dict(meta, topology_dtype='int32')),
            repack(metadata=dict(meta, shape=[meta['shape'][0] + 1] + meta['shape'][1:])),
            repack(metadata=dict(meta, extra=1)),
            repack(compression='zstd'),
            repack(dict(arrays, topology=np.frombuffer(other, np.uint8))),
            repack(dict(arrays, topology=np.frombuffer(wrong_vertices, np.uint8))),
            repack(dict(arrays, more=arrays['topology'])),
            repack(dict(field=arrays['field'])),
            repack(dict(arrays, field=arrays['field'][:-9])),
            bytearray(blob),
        ]
        for index, broken in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises((ValueError, MemoryError)):
                    self.decode(broken)
        with self.assertRaises(MemoryError):
            tiled_mesh.decode_tiled_mesh(blob, max_work_bytes=17 << 20)


if __name__ == '__main__':
    unittest.main()
