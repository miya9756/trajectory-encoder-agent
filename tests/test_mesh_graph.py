"""Full-mesh graph prediction, identity and bounded packet decoding."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import container
from trajectory_codec.mesh import mesh_graph as codec


def numerical_packet(blob):
    """Inspect the graph wire packet inside counted topology identity transport."""
    arrays, metadata = container.unpack(blob)
    if metadata.get('kind') == 'mesh-topology-dtype-envelope-v1':
        return arrays['inner'].tobytes()
    return blob


def cloth(dtype=np.float32, frames=31):
    side = 9
    x, z = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side))
    seed = np.c_[x.ravel(), np.zeros(side * side), z.ravel()]
    t = np.cumsum(np.random.default_rng(711).uniform(0.01, 0.09, frames))
    u = (t - t[0]) / (t[-1] - t[0])
    out = np.broadcast_to(seed[:, None], (len(seed), frames, 3)).copy()
    out[:, :, 0] += 0.2 * u
    out[:, :, 1] = np.sin(x.ravel()[:, None] * 1.2) * np.cos(z.ravel()[:, None]) * u**2
    faces = []
    for i in range(side - 1):
        for j in range(side - 1):
            a = i * side + j
            faces.extend([(a, a + 1, a + side), (a + 1, a + side + 1, a + side)])
    return out.astype(dtype), t, np.asarray(faces, np.int32)


class MeshGraphContracts(unittest.TestCase):
    def roundtrip(self, x, t, faces, eps=0.005, **options):
        blob = codec.encode(x, t, faces, eps, **options)
        d = codec.decode(blob)
        self.assertEqual(d.positions.shape, x.shape)
        self.assertEqual(d.positions.dtype, x.dtype)
        np.testing.assert_array_equal(d.times, t)
        np.testing.assert_array_equal(d.triangles, faces)
        err = np.hypot.reduce(d.positions.astype(float) - x.astype(float), axis=2)
        self.assertLessEqual(err.max(), eps)
        self.assertEqual(d.metadata["archive_bytes"], len(blob))
        return blob, d

    def test_float32_float64_both_temporal_orders_nonuniform_times(self):
        for dtype in (np.float32, np.float64):
            for degree in (1, 2):
                with self.subTest(dtype=dtype, degree=degree):
                    x, t, f = cloth(dtype)
                    _, d = self.roundtrip(x, t, f, temporal_orders=(degree,))
                    self.assertEqual(d.metadata["mode"], "graph")
                    self.assertEqual(d.metadata["temporal_order"], degree)

    def test_smallest_complete_packet_includes_raw_and_topology_witness(self):
        x, t, f = cloth()
        blob, _ = self.roundtrip(x, t, f)
        one = codec.encode(x, t, f, 0.005, temporal_orders=(1,))
        two = codec.encode(x, t, f, 0.005, temporal_orders=(2,))
        self.assertEqual(len(blob), min(len(one), len(two)))
        a, m = container.unpack(numerical_packet(blob))
        self.assertEqual(set(a), {"values", "parent", "order", "origin", "times", "triangles"})
        self.assertEqual(m["scope"], "whole-field-bfs-reference")
        np.testing.assert_array_equal(a["triangles"], f)

    def test_bfs_components_and_isolated_vertices_keep_original_ids(self):
        faces = np.array([[0, 3, 6], [1, 4, 5]], np.int32)
        parent, order = codec.tree(faces, 8)
        np.testing.assert_array_equal(order, [0, 3, 6, 1, 4, 5, 2, 7])
        np.testing.assert_array_equal(np.flatnonzero(parent < 0), [0, 1, 2, 7])
        p2, o2 = codec.tree(faces[::-1, ::-1], 8)
        np.testing.assert_array_equal(parent, p2)
        np.testing.assert_array_equal(order, o2)
        rng = np.random.default_rng(718)
        x = rng.normal(size=(8, 25, 3)).astype(np.float64)
        self.roundtrip(x, np.arange(25.0), faces)

    def test_unsafe_range_and_tiny_tolerance_retain_exact_raw_coordinates(self):
        for extreme in (False, True):
            rng = np.random.default_rng(831)
            x = rng.normal(size=(4, 9, 3))
            if extreme:
                x[0] = 1e308
                x[1] = -1e308
            t = np.arange(9.0)
            f = np.array([[0, 1, 2]], np.int32)
            with np.errstate(all="ignore"):
                _, d = self.roundtrip(x, t, f, eps=1e-20)
            self.assertEqual(d.metadata["mode"], "raw")
            np.testing.assert_array_equal(d.positions, x)

    def test_invalid_source_visibility_dtype_times_faces_and_options(self):
        x, t, f = cloth()
        bad = x.copy()
        bad[0, 0] = np.nan
        for source, time, faces in (
            (bad, t, f),
            (x.astype(np.float16), t, f),
            (x, t[::-1], f),
            (x, t, f.astype(float)),
            (x, t, np.array([[0, 0, 1]])),
            (x, t, np.array([[0, 1, len(x)]])),
        ):
            with self.assertRaises(ValueError):
                codec.encode(source, time, faces, 0.005)
        for options in (
            {"max_work_bytes": 1 << 20},
            {"temporal_orders": ()},
            {"temporal_orders": (True,)},
            {"temporal_orders": (3,)},
        ):
            with self.assertRaises((ValueError, MemoryError)):
                codec.encode(x, t, f, 0.005, **options)
        with self.assertRaises(ValueError):
            codec.encode(x, t, f, True)
        with self.assertRaises(TypeError):
            codec.encode(x, t, f, 0.005, valid=np.ones(x.shape[:2], bool))

    def test_huge_metadata_and_decompression_padding_rejected_before_unpack(self):
        x, t, f = cloth()
        blob = codec.encode(x, t, f, 0.005)
        a, m = container.unpack(numerical_packet(blob))
        bad = copy.deepcopy(m)
        bad["shape"] = [8193, 1, 3]
        forged = container.pack(a, bad)
        with mock.patch.object(
            container, "unpack", side_effect=AssertionError("decompressed early")
        ):
            with self.assertRaises(ValueError):
                codec.decode(forged)
        padded = dict(a, padding=np.zeros(1 << 20, np.uint8))
        forged = container.pack(padded, m)
        with mock.patch.object(
            container, "unpack", side_effect=AssertionError("decompressed early")
        ):
            with self.assertRaises(ValueError):
                codec.decode(forged)
        for shape in ([1, 4097, 3], [8192, 129, 3]):
            bad = copy.deepcopy(m)
            bad["shape"] = shape
            with self.assertRaises(ValueError):
                codec.decode(container.pack(a, bad))

    def test_corrupt_tree_integer_transform_origin_and_metadata_rejected(self):
        x, t, f = cloth()
        a, m = container.unpack(numerical_packet(codec.encode(x, t, f, 0.005)))
        for name in ("tree", "order", "overflow", "float_values", "origin", "degree", "face_count"):
            with self.subTest(name=name):
                b = {k: v.copy() for k, v in a.items()}
                d = copy.deepcopy(m)
                if name == "tree":
                    b["parent"][1] = 1
                elif name == "order":
                    b["order"] = b["order"][::-1].copy()
                elif name == "overflow":
                    b["values"] = np.full(x.shape, -(1 << 63), np.int64)
                elif name == "float_values":
                    b["values"] = b["values"].astype(float)
                elif name == "origin":
                    b["origin"][0] = np.inf
                elif name == "degree":
                    d["temporal_order"] = 3
                else:
                    d["face_count"] += 1
                with self.assertRaises(ValueError):
                    codec.decode(container.pack(b, d))

    def test_repeated_encoding_is_byte_identical(self):
        x, t, f = cloth()
        self.assertEqual(codec.encode(x, t, f, 0.005), codec.encode(x, t, f, 0.005))


if __name__ == "__main__":
    unittest.main()
