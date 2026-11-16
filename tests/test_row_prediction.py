"""Integer rows predicted from their earlier mesh neighbours: exact, and smaller on a surface."""

import unittest

import numpy as np

from trajectory_codec import container, row_prediction as rp
from trajectory_codec.native import integer_basis, layered_base

EPSILON = 0.002


def grid(side=24):
    """A triangulated square sheet: vertices, triangles and a smooth motion."""
    u, v = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side), indexing='ij')
    index = np.arange(side * side).reshape(side, side)
    a, b, c, d = index[:-1, :-1], index[1:, :-1], index[:-1, 1:], index[1:, 1:]
    faces = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)]
    ).astype(np.uint32)
    t = np.linspace(0, 1, 30)
    wave = np.sin(4 * u[..., None] + 5 * t) * np.cos(3 * v[..., None] - 2 * t)
    x = np.stack([u[..., None] + 0 * t, v[..., None] + 0.2 * t, 0.3 * wave], -1)
    return x.reshape(side * side, len(t), 3).astype(np.float32), faces


class RowPrediction(unittest.TestCase):
    def setUp(self):
        self.x, self.faces = grid()
        self.n = len(self.x)

    def test_neighbours_precede_their_row_in_any_stored_order(self):
        rng = np.random.default_rng(0)
        for order in (None, rng.permutation(self.n)):
            starts, indices = rp.earlier_neighbours(self.faces, self.n, order)
            self.assertEqual(starts.shape, (self.n + 1,))
            rows = np.repeat(np.arange(self.n), np.diff(starts))
            self.assertTrue(np.all(indices < rows))
            # Every edge once, from its later end.
            original = np.arange(self.n) if order is None else order
            edges = {
                tuple(sorted((int(original[r]), int(original[i])))) for r, i in zip(rows, indices)
            }
            wanted = set()
            for a, b, c in self.faces.tolist():
                wanted |= {tuple(sorted(e)) for e in ((a, b), (b, c), (a, c))}
            self.assertEqual(edges, wanted)
            self.assertEqual(len(edges), len(indices))

    def test_the_round_trip_is_exact_for_any_integers(self):
        rng = np.random.default_rng(1)
        graph = rp.earlier_neighbours(self.faces, self.n, rng.permutation(self.n))
        for values in (
            rng.integers(-(1 << 24), 1 << 24, size=(self.n, 5)),
            rng.integers(-3, 4, size=(self.n, 1)).astype(np.int32),
            np.zeros((self.n, 2), np.int64),
        ):
            left = rp.residuals(values, graph)
            self.assertEqual(left.dtype, np.int64)
            self.assertTrue(np.array_equal(rp.restore(left, graph), values))
        # A row without an earlier neighbour is stored as it is.
        alone = rp.earlier_neighbours(np.array([[1, 2, 3]], np.uint32), 5)
        values = rng.integers(-9, 9, size=(5, 2))
        left = rp.residuals(values, alone)
        self.assertTrue(np.array_equal(left[[0, 1, 4]], values[[0, 1, 4]]))
        self.assertTrue(np.array_equal(rp.restore(left, alone), values))

    def test_smooth_rows_leave_small_residuals(self):
        graph = rp.earlier_neighbours(self.faces, self.n)
        smooth = np.rint(1000 * self.x[:, 0]).astype(np.int64)
        self.assertLess(np.abs(rp.residuals(smooth, graph)).mean(), 0.2 * np.abs(smooth).mean())

    def test_nearest_earlier_rows_match_a_direct_search_and_break_ties_by_row(self):
        rng = np.random.default_rng(2)
        for lead in (rng.integers(-500, 500, size=(700, 3)), rng.integers(0, 3, size=(300, 2))):
            starts, indices = rp.nearest_earlier(lead, 4)
            self.assertEqual(starts.tolist()[:6], [0, 0, 1, 3, 6, 10])
            for row in range(1, len(lead)):
                distance = ((lead[:row] - lead[row]) ** 2).sum(axis=1)
                wanted = np.sort(np.argsort(distance, kind='stable')[:4])
                self.assertEqual(indices[starts[row] : starts[row + 1]].tolist(), wanted.tolist())
            values = rng.integers(-99, 99, size=(len(lead), 5))
            graph = (starts, indices)
            self.assertTrue(np.array_equal(rp.restore(rp.residuals(values, graph), graph), values))
        for lead, count in (
            (np.zeros((5, 3)), 4),
            (np.zeros((5, 9), np.int64), 4),
            (np.zeros((5, 3), np.int64), 0),
            (np.full((5, 3), 1 << 29), 4),
        ):
            with self.assertRaises(ValueError):
                rp.nearest_earlier(lead, count)

    def test_malformed_inputs_are_refused(self):
        starts, indices = rp.earlier_neighbours(self.faces, self.n)
        values = np.zeros((self.n, 1), np.int64)
        later = indices.copy()
        later[0] = self.n - 1
        for graph in (
            (starts[:-1], indices),
            (starts.astype(np.int32), indices),
            (starts, later),
            (starts, indices[:-1]),
        ):
            for call in (rp.residuals, rp.restore):
                with self.assertRaises(ValueError):
                    call(values, graph)
        for bad in (values.astype(np.float64), values[:, 0], np.full((self.n, 1), 1 << 41)):
            with self.assertRaises(ValueError):
                rp.residuals(bad, (starts, indices))
        for faces, rows, order in (
            (self.faces, 0, None),
            (self.faces, self.n - 1, None),
            (self.faces.astype(np.float32), self.n, None),
            (self.faces[:, :2], self.n, None),
            (self.faces, self.n, np.zeros(self.n, np.int64)),
        ):
            with self.assertRaises(ValueError):
                rp.earlier_neighbours(faces, rows, order)


class NeighbourCodedBases(unittest.TestCase):
    def setUp(self):
        self.x, self.faces = grid()
        self.graph = rp.earlier_neighbours(self.faces, len(self.x))

    def test_the_linear_base_keeps_the_smaller_storage_of_the_same_integers(self):
        plain = integer_basis.fit_model(self.x, 'basis16', EPSILON)
        near = integer_basis.fit_model(self.x, 'basis16', EPSILON, neighbours=self.graph)
        self.assertLess(len(near), len(plain))
        storage = container.packet_info(near)['metadata']['weight_storage']
        self.assertEqual(storage, integer_basis.WEIGHT_STORAGES['neighbours'])
        a, step = integer_basis.decode_model(plain, self.x.shape, 'basis16', 64 << 20)
        b, same = integer_basis.decode_model(near, self.x.shape, 'basis16', 64 << 20, self.graph)
        self.assertEqual(step, same)
        for name in a:
            self.assertEqual(a[name].dtype, b[name].dtype)
            self.assertTrue(np.array_equal(a[name], b[name]), name)
        with self.assertRaisesRegex(ValueError, 'neighbours'):
            integer_basis.decode_model(near, self.x.shape, 'basis16', 64 << 20)
        # The earlier model decodes with or without a graph.
        integer_basis.decode_model(plain, self.x.shape, 'basis16', 64 << 20, self.graph)

    def test_points_in_any_row_order_are_predicted_from_rows_the_decoder_finds(self):
        rng = np.random.default_rng(5)
        scattered = np.ascontiguousarray(self.x[rng.permutation(len(self.x))])
        plain = integer_basis.fit_model(scattered, 'basis16', EPSILON)
        near = integer_basis.fit_model(scattered, 'basis16', EPSILON, nearest=True)
        self.assertLess(len(near), len(plain))
        self.assertEqual(
            container.packet_info(near)['metadata']['weight_storage'],
            integer_basis.WEIGHT_STORAGES['nearest'],
        )
        # No graph is passed to the decoder: it rebuilds the one the encoder used.
        a, step = integer_basis.decode_model(plain, scattered.shape, 'basis16', 64 << 20)
        b, same = integer_basis.decode_model(near, scattered.shape, 'basis16', 64 << 20)
        self.assertEqual(step, same)
        for name in a:
            self.assertEqual(a[name].dtype, b[name].dtype)
            self.assertTrue(np.array_equal(a[name], b[name]), name)
        # With the triangles as well, the smallest of the three storages is kept.
        both = integer_basis.fit_model(
            self.x, 'basis16', EPSILON, neighbours=self.graph, nearest=True
        )
        self.assertLessEqual(
            len(both),
            min(
                len(integer_basis.fit_model(self.x, 'basis16', EPSILON, nearest=True)),
                len(integer_basis.fit_model(self.x, 'basis16', EPSILON, neighbours=self.graph)),
            ),
        )

    def test_a_point_archive_uses_the_predictor_and_needs_no_stored_order(self):
        from trajectory_agent.archive import decode_archive
        from trajectory_codec import sparse_archive

        rng = np.random.default_rng(6)
        scattered = np.ascontiguousarray(self.x[rng.permutation(len(self.x))])
        times = np.arange(scattered.shape[1], dtype=np.float64)
        sizes = {}
        for order in sparse_archive.ORDERS:
            blob, metrics = sparse_archive.encode_candidate(
                scattered, times, None, EPSILON, base='basis16', order=order
            )
            sizes[order] = len(blob)
            record = decode_archive(blob)
            error = np.hypot.reduce(record.positions.astype(np.float64) - scattered, axis=2)
            self.assertLessEqual(float(error.max()), EPSILON)
        model = container.unpack(blob, max_bytes=len(blob))[0]['g0000_model'].tobytes()
        self.assertIn(
            container.packet_info(model)['metadata']['weight_storage'],
            (integer_basis.WEIGHT_STORAGES['nearest'], integer_basis.WEIGHT_STORAGES['rows']),
        )
        # Scattered rows no longer need a stored Morton order to be coded well.
        self.assertLess(sizes['given'], sizes['morton'])

    def test_rows_that_neighbours_do_not_predict_keep_the_earlier_bytes(self):
        rng = np.random.default_rng(3)
        scrambled = np.ascontiguousarray(self.x[rng.permutation(len(self.x))])
        plain = integer_basis.fit_model(scrambled, 'basis16', EPSILON)
        self.assertEqual(
            integer_basis.fit_model(scrambled, 'basis16', EPSILON, neighbours=self.graph), plain
        )

    def test_a_rig_is_stored_the_same_and_its_linear_layer_uses_the_graph(self):
        self.assertEqual(
            layered_base.fit_model(self.x, 'rig16', EPSILON, neighbours=self.graph),
            layered_base.fit_model(self.x, 'rig16', EPSILON),
        )
        plain = layered_base.fit_model(self.x, 'rig16-basis64', EPSILON)
        near = layered_base.fit_model(self.x, 'rig16-basis64', EPSILON, neighbours=self.graph)
        self.assertLessEqual(len(near), len(plain))
        a, features = layered_base.decode_model(plain, self.x.shape, 'rig16-basis64', 64 << 20)
        b, same = layered_base.decode_model(
            near, self.x.shape, 'rig16-basis64', 64 << 20, self.graph
        )
        self.assertEqual(features, same)
        self.assertTrue(
            np.array_equal(layered_base.predict(a, features), layered_base.predict(b, same))
        )

    def test_a_mesh_archive_predicts_along_its_triangles_in_either_row_order(self):
        from trajectory_agent.archive import decode_archive
        from trajectory_codec import sparse_archive

        times = np.arange(self.x.shape[1], dtype=np.float64)
        points = sparse_archive.encode_candidate(self.x, times, None, EPSILON, base='basis16')[0]
        for order in sparse_archive.ORDERS:
            blob, metrics = sparse_archive.encode_candidate(
                self.x, times, None, EPSILON, base='basis16', order=order, triangles=self.faces
            )
            model = container.unpack(blob, max_bytes=len(blob))[0]['g0000_model'].tobytes()
            self.assertEqual(
                container.packet_info(model)['metadata']['weight_storage'],
                integer_basis.WEIGHT_STORAGES['neighbours'],
            )
            # The triangles are in the archive and still pay for themselves.
            self.assertLess(metrics['model_bytes'] + metrics['topology_bytes'], len(points))
            record = decode_archive(blob)
            self.assertEqual(record.triangles.tobytes(), self.faces.tobytes())
            error = np.hypot.reduce(record.positions.astype(np.float64) - self.x, axis=2)
            self.assertLessEqual(float(error.max()), EPSILON)


if __name__ == '__main__':
    unittest.main()
