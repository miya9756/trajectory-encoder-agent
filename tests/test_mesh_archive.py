"""Independent fixed-topology identity, framing and publication contracts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from trajectory_codec import api, container
from trajectory_codec.mesh import mesh_archive as mesh


def source():
    t = np.array([0.0, 0.1, 0.4, 0.9, 1.7])
    seed = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    x = (seed[:, None] + np.stack([t, t * t, t * 0.05], axis=1)[None]).astype(np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    return x, t, f


class MeshArchiveContracts(unittest.TestCase):
    def archive(self, hidden=False, batch=2):
        x, t, f = source()
        packets = []
        for first in range(0, len(x), batch):
            v = np.ones(x[first : first + batch].shape[:2], bool)
            if hidden and first == 0:
                v[0, 1] = False
            packets.append(api.encode(x[first : first + batch], t, v, 0.002, 'delta'))
        native = mesh.native_archive(packets, x.shape, x.dtype.str, batch)
        return mesh.pack_mesh(native, f), x, t, f, native

    def test_full_roundtrip_restores_exact_topology_times_dtype_and_every_vertex(self):
        b, x, t, f, _ = self.archive()
        d = mesh.unpack_mesh(b)
        self.assertEqual(d.positions.dtype, x.dtype)
        np.testing.assert_array_equal(d.times, t)
        np.testing.assert_array_equal(d.triangles, f)
        self.assertEqual(d.metadata['packets'], 2)
        self.assertLessEqual(np.linalg.norm(d.positions.astype(float) - x, axis=2).max(), 0.002)
        self.assertEqual(d.metadata['archive_bytes'], len(b))

    def test_native_batch_larger_than_field_is_valid(self):
        b, x, _, _, _ = self.archive(batch=128)
        self.assertEqual(mesh.unpack_mesh(b).positions.shape, x.shape)

    def test_missing_observation_cannot_become_a_surface_vertex(self):
        b, *_ = self.archive(hidden=True)
        with self.assertRaises(ValueError):
            mesh.unpack_mesh(b)

    def test_invalid_topology_and_budget_rejected(self):
        _, x, _, f, native = self.archive()
        for bad in [np.array([[0, 1, 4]]), np.array([[0, 0, 1]]), np.array([[0.0, 1.0, 2.0]])]:
            with self.subTest(bad=bad.tolist()), self.assertRaises(ValueError):
                mesh.pack_mesh(native, bad)
        with self.assertRaises(MemoryError):
            mesh.unpack_mesh(self.archive()[0], max_work_bytes=1 << 20)

    def test_corruption_truncation_and_header_identity_rejected(self):
        b, _, _, _, _ = self.archive()
        for bad in (b[:-1], b[:25], b[:-1] + bytes([b[-1] ^ 1])):
            with self.assertRaises((ValueError, KeyError, json.JSONDecodeError)):
                mesh.unpack_mesh(bad)
        a, m = container.unpack(b)
        m['shape'][0] += 1
        with self.assertRaises(ValueError):
            mesh.unpack_mesh(container.pack(a, m, compression='none'))

    def test_malformed_json_identity_is_rejected_before_shape_allocation(self):
        for h in [
            [],
            {'shape': [4, 5, 3], 'version': 1, 'batch_tracks': 2},
            {'shape': [10**30, 5, 3], 'dtype': '<f4', 'version': 1, 'batch_tracks': 2},
        ]:
            raw = json.dumps(h).encode()
            native = mesh.MAGIC + mesh.U64.pack(len(raw)) + raw
            if isinstance(h, dict) and 'dtype' in h:
                outer = container.pack(
                    dict(
                        topology=np.empty(0, np.uint8), trajectories=np.frombuffer(native, np.uint8)
                    ),
                    dict(
                        schema=1,
                        kind='fixed-topology-mesh',
                        full_coverage=True,
                        shape=h['shape'],
                        dtype='<f4',
                    ),
                    compression='none',
                )
                with self.assertRaises(MemoryError):
                    mesh.unpack_mesh(outer)
            else:
                with self.assertRaises(ValueError):
                    mesh.pack_mesh(native, np.array([[0, 1, 2]]))

    def test_atomic_publication_refuses_existing_and_rolls_back_owned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            b.write_bytes(b'user')
            with self.assertRaises(ValueError):
                mesh._publish_arrays(
                    [(a, lambda f: f.write(b'new')), (b, lambda f: f.write(b'bad'))]
                )
            self.assertFalse(a.exists())
            self.assertEqual(b.read_bytes(), b'user')
            b.unlink()
            real = mesh.os.link

            def link(src, dst):
                if dst == b:
                    raise OSError('simulated disk failure')
                return real(src, dst)

            with mock.patch.object(mesh.os, 'link', side_effect=link), self.assertRaises(OSError):
                mesh._publish_arrays([(a, lambda f: f.write(b'a')), (b, lambda f: f.write(b'b'))])
            self.assertFalse(a.exists())
            self.assertFalse(b.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
