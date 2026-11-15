"""Exact, order-preserving triangle packets; no external program."""

from __future__ import annotations

import unittest

import numpy as np

from trajectory_codec import container
from trajectory_codec.mesh import topology_packet as packet
from trajectory_common import reference_transport
from trajectory_common.reference_encoding import EncodingWork


def grid(side):
    """Two triangles per cell of a side x side vertex grid, row by row."""
    index = np.arange(side * side).reshape(side, side)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    faces = np.stack([np.stack([a, b, c], -1), np.stack([b, d, c], -1)], axis=2)
    return np.ascontiguousarray(faces.reshape(-1, 3), dtype='<u4')


class TrianglePackets(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        mesh = grid(24)
        self.cases = {
            'grid': (mesh, 24 * 24),
            'shuffled rows': (np.ascontiguousarray(mesh[rng.permutation(len(mesh))]), 24 * 24),
            'rotated corners': (np.ascontiguousarray(np.roll(mesh, 1, axis=1)), 24 * 24),
            'one triangle': (np.array([[5, 0, 9]], '<u4'), 10),
            'degenerate and repeated': (
                np.array([[3, 3, 3], [3, 3, 4], [4, 3, 3], [0, 1, 2], [0, 1, 2], [2, 1, 0]], '<u4'),
                5,
            ),
            'random': (rng.integers(0, 4000, size=(700, 3)).astype('<u4'), 4000),
            'wide indices': (np.array([[0, 2**32 - 1, 7], [2**32 - 1, 0, 2**31]], '<u4'), 2**32),
            'hub': (
                np.array([[0, i, i + 1] for i in range(1, 80)] + [[0, 80, 1]], '<u4'),
                81,
            ),
        }

    def test_legacy_bytes_are_the_packet_every_archive_has_used(self):
        for name, (faces, vertices) in self.cases.items():
            with self.subTest(name=name):
                old = container.pack(
                    {'triangles': faces}, dict(schema=1, vertices=vertices), compression='zstd'
                )
                self.assertEqual(packet.pack(faces, vertices), old)
                self.assertEqual(packet.pack(faces, vertices, storage='legacy'), old)
                np.testing.assert_array_equal(packet.unpack(old, vertices), faces)

    def test_compact_restores_rows_and_corners_exactly_and_is_never_larger(self):
        for name, (faces, vertices) in self.cases.items():
            with self.subTest(name=name):
                blob = packet.pack(faces, vertices, storage='compact')
                self.assertEqual(blob, packet.pack(faces, vertices, storage='compact'))
                restored = packet.unpack(blob, vertices)
                self.assertEqual(restored.dtype, np.dtype('<u4'))
                self.assertEqual(restored.tobytes(), faces.tobytes())
                self.assertLessEqual(len(blob), len(packet.pack(faces, vertices)))

    def test_each_coding_round_trips_on_its_own(self):
        for name, (faces, vertices) in self.cases.items():
            for coding in packet.CODINGS:
                with self.subTest(name=name, coding=coding):
                    arrays = (
                        packet._delta_arrays(faces)
                        if coding == 'delta'
                        else packet._neighbour_arrays(faces)
                    )
                    blob = container.pack(
                        arrays, packet._metadata(vertices, len(faces), coding), level=19
                    )
                    self.assertEqual(packet.unpack(blob, vertices).tobytes(), faces.tobytes())

    def test_a_mesh_in_traversal_order_is_much_smaller(self):
        faces, vertices = self.cases['grid']
        legacy = packet.pack(faces, vertices)
        compact = packet.pack(faces, vertices, storage='compact')
        self.assertLess(len(compact) * 2, len(legacy))
        self.assertIn(container.packet_info(compact)['metadata']['coding'], packet.CODINGS)

    def test_inputs_and_limits_are_checked(self):
        faces, vertices = self.cases['grid']
        for bad in (faces.astype('<i4'), faces.astype('>u4'), faces[:, :2], faces.reshape(-1)):
            with self.assertRaises(ValueError):
                packet.pack(bad, vertices, storage='compact')
        with self.assertRaises(ValueError):
            packet.pack(faces, vertices, storage='smallest')
        blob = packet.pack(faces, vertices, storage='compact')
        with self.assertRaises(ValueError):
            packet.unpack(blob, vertices, max_faces=len(faces) - 1)
        with self.assertRaises(ValueError):
            packet.unpack(blob, vertices + 1)
        with self.assertRaises(ValueError):
            packet.unpack(bytearray(blob), vertices)

    def test_changed_compact_packets_are_refused(self):
        faces, vertices = self.cases['shuffled rows']
        arrays = packet._neighbour_arrays(faces)
        meta = packet._metadata(vertices, len(faces), 'neighbour')
        whole = container.pack(arrays, meta, level=19)
        self.assertEqual(packet.unpack(whole, vertices).tobytes(), faces.tobytes())

        def repack(changed, metadata=meta):
            return container.pack(changed, metadata, level=19)

        second = arrays['second'].copy()
        second[np.flatnonzero(second != packet.ESCAPE)[0]] = packet.ESCAPE
        third = arrays['third'].copy()
        third[0] = 200
        mutations = [
            repack(arrays, dict(meta, coding='edgebreaker')),
            repack(arrays, dict(meta, faces=len(faces) + 1)),
            repack(arrays, dict(meta, extra=1)),
            repack(dict(arrays, second=second)),
            repack(dict(arrays, third=third)),
            repack(dict(arrays, a=arrays['a'][:, :-1])),
            repack(dict(arrays, b=arrays['b'][:, :-1])),
            repack(dict(arrays, second=arrays['second'].astype('<u2'))),
            repack({k: v for k, v in arrays.items() if k != 'c'}),
            repack(dict(arrays, more=arrays['second'])),
            repack({k: arrays[k] for k in ('a', 'b', 'c')}, dict(meta, coding='delta')),
        ]
        for index, broken in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    packet.unpack(broken, vertices)
        negative = packet._delta_arrays(faces)
        negative['a'] = packet._planes(np.full(len(faces), -1))
        with self.assertRaises(ValueError):
            packet.unpack(repack(negative, dict(meta, coding='delta')), vertices)

    def test_shared_reference_decode_accepts_both_and_keeps_its_domain_checks(self):
        faces, vertices = self.cases['shuffled rows']
        clock = np.arange(4, dtype=np.float64)
        for storage in packet.STORAGES:
            with self.subTest(storage=storage):
                work = EncodingWork((0, 0, 0), 0, 64 << 20, topology_storage=storage)
                blob = work.topology(faces, vertices)
                self.assertEqual(blob, packet.pack(faces, vertices, storage=storage))
                arrays = dict(topology=np.frombuffer(blob, np.uint8), times=clock)
                restored = reference_transport.mesh_identity(arrays, vertices, label='MDZ')
                self.assertEqual(restored.tobytes(), faces.tobytes())
        # An index outside the vertex range, or a repeated corner, is still refused.
        for bad, count in ((faces, vertices - 1), (self.cases['degenerate and repeated'][0], 5)):
            blob = packet.pack(bad, max(count, 1), storage='compact')
            arrays = dict(topology=np.frombuffer(blob, np.uint8), times=clock)
            with self.assertRaises(ValueError):
                reference_transport.mesh_identity(arrays, max(count, 1), label='MDZ')
        with self.assertRaises(ValueError):
            EncodingWork((0, 0, 0), 0, 64 << 20, topology_storage='smallest')


if __name__ == '__main__':
    unittest.main()
