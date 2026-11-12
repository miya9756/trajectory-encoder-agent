import unittest
import numpy as np

from trajectory_codec.native import rigid_groups as f, hybrid_common as c


class RigidGroups(unittest.TestCase):
    def roundtrip(self, X, valid=None, epsilon=0.002, **options):
        if valid is None:
            valid = np.ones(X.shape[:2], bool)
        times = np.arange(X.shape[1], dtype=float) ** 1.2
        options.setdefault('residual_methods', ('delta',))
        arrays, details = f.encode(X, times, valid, epsilon, **options)
        restored = f.decode(arrays, details, times, valid).astype(X.dtype)
        errors = np.hypot.reduce(X[valid].astype(float) - restored[valid].astype(float), axis=1)
        self.assertTrue(np.all(np.isfinite(errors)))
        self.assertLessEqual(errors.max(initial=0), epsilon)
        self.assertTrue(np.isnan(restored[~valid]).all())
        return arrays, details, restored

    def test_rotating_translating_2d_and_3d(self):
        rng = np.random.default_rng(771)
        for D in (2, 3):
            with self.subTest(dimension=D):
                seed = rng.normal(size=(72, D)) * 5
                angle = np.linspace(0, 2.7, 35) ** 1.3
                R = np.broadcast_to(np.eye(D), (len(angle), D, D)).copy()
                R[:, 0, 0] = R[:, 1, 1] = np.cos(angle)
                R[:, 0, 1] = -np.sin(angle)
                R[:, 1, 0] = np.sin(angle)
                translation = np.column_stack([np.sin(angle * (j + 1)) for j in range(D)])
                X = (np.einsum('tab,mb->mta', R, seed) + translation[None]).astype('float32')
                _, d, _ = self.roundtrip(X, group_counts=(1,), seed_quantization_ratio=0.0)
                self.assertEqual(d['stats']['selected'], {'rigid-1': 1})
                self.assertEqual(d['stats']['zero_tracks'], len(X))

    def test_opposing_groups_remove_residual(self):
        rng = np.random.default_rng(12)
        seed = rng.normal(size=(100, 2))
        curve = np.linspace(0, 1, 45) ** 1.7
        sign = np.where(np.arange(100) < 50, -1.0, 1.0)
        X = (
            seed[:, None] + sign[:, None, None] * curve[None, :, None] * np.array([5.0, 9.0])
        ).astype('float32')
        _, d, _ = self.roundtrip(
            X,
            group_counts=(2,),
            modes=('translation',),
            seed_quantization_ratio=0.0,
            order=np.arange(len(X)),
            model_storage='dense',
        )
        self.assertEqual(d['stats']['trials'], 2)
        times = np.arange(X.shape[1], dtype=float) ** 1.2
        features = f._descriptors(f._filled_positions(X, times, np.ones(X.shape[:2], bool)), 0)
        labels, count = f._groups(features, np.ones(len(X), bool), 2)
        self.assertEqual(len(np.unique(labels[:50])), 1)
        self.assertEqual(len(np.unique(labels[50:])), 1)
        self.assertNotEqual(labels[0], labels[-1])
        valid = np.ones(X.shape[:2], bool)
        sa, sd, seed = c.encode_seeds(X[:, :1], valid[:, :1], 0.002, 0.0)
        a = dict(
            seed_blob=np.frombuffer(c.serialize_component(sa, sd), np.uint8),
            labels=labels,
            **f._fit_motion(X, valid, seed, labels, count, False),
        )
        model = dict(
            v=1, model='local-rigid-groups', shape=list(X.shape), mode='translation', groups=count
        )
        _, candidate = f._candidate(X, times, valid, 0.002, a, model, 1, 256 << 20, ('delta',))
        # The correct grouped model removes every residual.  The counted search
        # may still prefer delta's repeated integer patterns on this tiny case.
        self.assertEqual(candidate['zero_tracks'], len(X))

    def test_gaps_empty_tracks_and_restore_order(self):
        rng = np.random.default_rng(3)
        seed = rng.normal(size=(35, 3))
        X = (seed[:, None] + np.arange(24.0)[None, :, None] * np.array([0.2, 0.5, -0.3])).astype(
            'float32'
        )
        valid = rng.random(X.shape[:2]) > 0.18
        valid[0] = False
        valid[1, :13] = False
        valid[2, 4:] = False
        X[~valid] = np.nan
        self.roundtrip(X, valid, block_size=16, order=np.arange(len(X))[::-1], group_counts=(1, 2))

    def test_all_invalid_and_singleton(self):
        self.roundtrip(np.full((3, 5, 2), np.nan, np.float32), np.zeros((3, 5), bool))
        self.roundtrip(np.array([[[2.0, -3.0, 4.0]]]), epsilon=1e-9)

    def test_ordering_variants_preserve_every_track(self):
        rng = np.random.default_rng(46)
        seed = rng.normal(size=(19, 2))
        X = (seed[:, None] + np.arange(8.0)[None, :, None] * np.array([0.5, -0.2])).astype(
            'float32'
        )
        for mode in ('morton', 'motion', 'plas'):
            with self.subTest(ordering=mode):
                _, d, _ = self.roundtrip(
                    X, ordering=mode, group_counts=(1,), modes=('translation',)
                )
                self.assertEqual(d['stats']['ordering']['mode'], mode)
                self.assertEqual(d['stats']['ordering']['kept_tracks'], len(X))
                self.assertEqual(d['stats']['ordering']['dropped_tracks'], 0)

    def test_default_rigid_plus_grouped_sparse_residual(self):
        rng = np.random.default_rng(771)
        M, T, D = 64, 80, 3
        seed = rng.normal(size=(M, D)) * 5
        u = np.linspace(0, 1, T)
        angle = u * 2.7
        R = np.broadcast_to(np.eye(D), (T, D, D)).copy()
        R[:, 0, 0] = R[:, 1, 1] = np.cos(angle)
        R[:, 0, 1] = -np.sin(angle)
        R[:, 1, 0] = np.sin(angle)
        translation = np.column_stack([np.sin(angle * (j + 1)) for j in range(D)])
        X = np.einsum('tab,mb->mta', R, seed) + translation[None]
        X += rng.normal(size=(M, 1, D)) * 0.15 * u[None, :, None] ** 3
        X = X.astype('float32')
        valid = np.ones((M, T), bool)
        times = np.arange(T, dtype=float) ** 1.2
        # Exercise the public default residual pair rather than the delta-only
        # helper.  The deformation prevents a trivial all-zero correction.
        arrays, details = f.encode(
            X, times, valid, 0.005, group_counts=(1,), modes=('rigid',), seed_quantization_ratio=0.0
        )
        y = f.decode(arrays, details, times, valid).astype(X.dtype)
        self.assertLessEqual(np.hypot.reduce(X - y, axis=2).max(), 0.005)
        self.assertEqual(details['stats']['selected'], {'rigid-1': 1})
        _, blocks = c.unpack_blocks(arrays, details)
        a, d = c.deserialize_component(blocks[0])
        residual_arrays, residual = c.deserialize_component(a['residual_blob'])
        self.assertEqual(residual['mode'], 'residual')
        self.assertEqual(residual['codec'], 'grouped-sparse')
        grouping = residual['residual']['grouping']
        self.assertEqual(grouping['basis'], 'stored-control-count')
        stats = grouping['ordering']
        self.assertTrue(stats['complexity_grouped'])
        self.assertEqual(stats['kept_tracks'], residual['active_tracks'])
        controls = int(residual_arrays['r_run_controls'][-1])
        histogram_controls = sum(
            row['complexity'] * row['count'] for row in stats['complexity_histogram']
        )
        self.assertEqual(controls, histogram_controls)
        self.assertLess(controls, residual['active_tracks'] * T // 2)

    def test_temporal_model_complete_packet_gain(self):
        from trajectory_codec import api

        rng = np.random.default_rng(441)
        M, T = 128, 80
        times = np.cumsum(rng.uniform(0.8, 1.2, T))
        u = (times - times[0]) / (times[-1] - times[0])
        seed = rng.uniform(-2, 2, (M, 3))
        angle = u * 0.8
        R = np.zeros((T, 3, 3))
        R[:, 0, 0] = R[:, 1, 1] = np.cos(angle)
        R[:, 0, 1] = -np.sin(angle)
        R[:, 1, 0] = np.sin(angle)
        R[:, 2, 2] = 1
        X = (
            np.einsum('tab,mb->mta', R, seed)
            + np.column_stack((u, 0.2 * u * u, np.sin(u * 2)))[None]
        ).astype('float32')
        valid = np.ones((M, T), bool)
        valid[::7, 20:30] = False
        valid[0] = False
        X[~valid] = np.nan
        packets = {}
        for label, method, options in (
            ('delta', 'delta', {}),
            ('grouped', 'grouped-sparse', dict(storage_layout='auto')),
            ('dense', 'rigid-groups', dict(model_storage='dense')),
            ('auto', 'rigid-groups', {}),
        ):
            packet = api.encode(X, times, valid, 0.005, method=method, **options)
            restored = api.decode(packet)
            self.assertTrue(api.audit(X, restored.positions, valid, 0.005)['passed'])
            packets[label] = packet
        self.assertLess(len(packets['auto']), len(packets['delta']))
        self.assertLess(len(packets['auto']), len(packets['grouped']))
        self.assertLess(len(packets['auto']), len(packets['dense']))
        metadata = api.decode(packets['auto']).metadata['details']
        self.assertEqual(metadata['stats']['selected_storage'], {'temporal': 1})
        self.assertEqual(metadata['stats']['zero_tracks'], 127)
        self.assertLessEqual(metadata['stats']['trials'], 17)

    def test_temporal_model_metadata_and_projection(self):
        shape = (4, 5, 2)
        times = np.arange(5.0)
        seed = np.array([[1.0, 2.0], [-1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
        labels = np.zeros(4, np.uint8)
        motion = dict(
            rotation=np.broadcast_to(np.eye(2), (1, 5, 2, 2)).astype('float32').copy(),
            translation=np.linspace(0, 1, 10).reshape(1, 5, 2),
        )
        a, d = f._temporal_model(
            motion, seed, labels, 1, shape, times, 0.01, 'rigid', 1, 256 << 20, 0.1
        )
        d.update(mode='rigid')
        _, rotation = f._decoded_motion(a, d, times, shape, 1, 256 << 20)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)
        np.testing.assert_allclose(
            rotation.swapaxes(-1, -2) @ rotation,
            np.broadcast_to(np.eye(2), rotation.shape),
            atol=1e-12,
        )
        for radius in (
            np.array([0.0]),
            np.array([-1.0]),
            np.array([np.inf]),
            np.array([np.nan]),
            np.array([1.0], np.float32),
            np.ones(2),
        ):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                f._decoded_motion(dict(a, model_radii=radius), d, times, shape, 1, 256 << 20)
        for invalid in (
            dict(parameter_width=7),
            dict(model_factor=0),
            dict(parameter_epsilon=-1),
            dict(rotation_projection='none'),
            dict(model_storage='other'),
        ):
            with self.subTest(metadata=invalid), self.assertRaises(ValueError):
                f._decoded_motion(a, dict(d, **invalid), times, shape, 1, 256 << 20)
        pa, pd = c.deserialize_component(a['parameter_blob'])
        for invalid in (dict(shape=[1, 5, 5]), dict(q=0), dict(q=True)):
            corrupt = dict(
                a,
                parameter_blob=np.frombuffer(
                    c.serialize_component(pa, dict(pd, **invalid)), np.uint8
                ),
            )
            with self.subTest(temporal=invalid), self.assertRaises(ValueError):
                f._decoded_motion(corrupt, d, times, shape, 1, 256 << 20)
        with self.assertRaises(MemoryError):
            f._decoded_motion(a, d, times, shape, 1, 1 << 20)

    def test_distance_invariant_three_object_proposal(self):
        from trajectory_codec import api

        rng = np.random.default_rng(441)
        M, T = 128, 80
        times = np.cumsum(rng.uniform(0.8, 1.2, T))
        u = (times - times[0]) / (times[-1] - times[0])
        seed = rng.uniform(-2, 2, (M, 3))
        truth = np.arange(M) % 3
        X = np.empty((M, T, 3))
        for group in range(3):
            angle = (group + 1) * u * 0.8
            R = np.zeros((T, 3, 3))
            R[:, 0, 0] = R[:, 1, 1] = np.cos(angle)
            R[:, 0, 1] = -np.sin(angle)
            R[:, 1, 0] = np.sin(angle)
            R[:, 2, 2] = 1
            ids = np.flatnonzero(truth == group)
            X[ids] = (
                np.einsum('tab,mb->mta', R, seed[ids])
                + np.column_stack((u * (group + 1), 0.2 * u * u, np.sin(u * 2)))[None]
            )
        X = X.astype('float32')
        valid = np.ones((M, T), bool)
        valid[::7, 20:30] = False
        valid[0] = False
        X[~valid] = np.nan
        features = f._descriptors(f._filled_positions(X, times, valid), 0)
        labels, count, stats = f._distance_groups(X, valid, 0.005, features)
        self.assertEqual(count, 3)
        for group in range(3):
            self.assertEqual(len(np.unique(labels[(truth == group) & valid.any(axis=1)])), 1)
        self.assertEqual(len(np.unique(labels[valid.any(axis=1)])), 3)
        self.assertLessEqual(len(stats['probes']), 8)
        self.assertEqual(stats['required_common_probes'], 6)
        rigid = api.encode(X, times, valid, 0.005, method='rigid-groups')
        sparse = api.encode(X, times, valid, 0.005, method='greedy-mixed', storage_layout='auto')
        decoded = api.decode(rigid)
        self.assertTrue(api.audit(X, decoded.positions, valid, 0.005)['passed'])
        self.assertEqual(
            decoded.metadata['details']['stats']['selected_grouping'], {'distance-invariant': 1}
        )
        self.assertLess(len(rigid), len(sparse))
        self.assertIsNone(f._distance_groups(X[:, :2], valid[:, :2], 0.005, features))
        with self.assertRaises(ValueError):
            f._distance_groups(
                np.zeros((257, 3, 2)), np.ones((257, 3), bool), 0.1, np.zeros((257, 4))
            )

    def test_extreme_coordinates_fall_back_safely(self):
        X = np.full((4, 3, 2), 1e200)
        _, _, restored = self.roundtrip(X, epsilon=1e-30, group_counts=(1,))
        np.testing.assert_array_equal(restored, X)

    def test_proper_rotation_validation(self):
        X = np.zeros((4, 3, 2))
        valid = np.ones((4, 3), bool)
        times = np.arange(3.0)
        sa, sd, _ = c.encode_seeds(X[:, :1], valid[:, :1], 0.01, 0)
        a = dict(
            seed_blob=np.frombuffer(c.serialize_component(sa, sd), np.uint8),
            labels=np.zeros(4, np.uint8),
            translation=np.zeros((1, 3, 2)),
            rotation=np.broadcast_to(np.eye(2), (1, 3, 2, 2)).copy(),
        )
        d = dict(v=1, model='local-rigid-groups', shape=list(X.shape), mode='rigid', groups=1)
        f._model_predict(a, d, times, valid, 256 << 20)
        for bad in (
            np.array([[1.0, 0.0], [0.0, -1.0]]),
            np.array([[1.0, 0.0], [0.0, 1.02]]),
            np.array([[np.nan, 0.0], [0.0, 1.0]]),
        ):
            with self.subTest(rotation=bad):
                a['rotation'][0, 0] = bad
                with self.assertRaises(ValueError):
                    f._model_predict(a, d, times, valid, 256 << 20)

    def test_corrupt_model_and_packet(self):
        X = np.zeros((6, 4, 2), np.float32)
        v = np.ones((6, 4), bool)
        t = np.arange(4.0)
        arrays, details, _ = self.roundtrip(X)
        order, blocks = c.unpack_blocks(arrays, details)
        a, d = c.deserialize_component(blocks[0])
        d['shape'] = [6, 4, 3]
        corrupt, meta = c.pack_blocks([c.serialize_component(a, d)], order, X.shape, 'rigid-groups')
        with self.assertRaises(ValueError):
            f.decode(corrupt, meta, t, v)
        arrays['order'] = np.zeros(6, np.int32)
        with self.assertRaises(ValueError):
            f.decode(arrays, details, t, v)
        for bad_shape in (None, [6, 4], [6.0, 4, 2], [6, 4097, 2]):
            with self.subTest(shape=bad_shape), self.assertRaises(ValueError):
                f.decode(arrays, dict(details, shape=bad_shape), t, v)

    def test_resource_preflight_and_options(self):
        X = np.zeros((4, 3, 2), np.float32)
        v = np.ones((4, 3), bool)
        t = np.arange(3.0)
        with self.assertRaises(MemoryError):
            f.encode(X, t, v, 0.1, max_work_bytes=1 << 20)
        for options in (
            dict(group_counts=(5,)),
            dict(group_counts=()),
            dict(block_size=257),
            dict(modes=('projective',)),
            dict(threads=9),
            dict(order=[0, 0, 2, 3]),
            dict(model_storage='other'),
            dict(model_factor=0),
            dict(model_factor=np.nan),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                f.encode(X, t, v, 0.1, **options)
        with self.assertRaises(ValueError):
            f.encode(np.zeros((1, 4097, 2)), np.arange(4097.0), np.ones((1, 4097), bool), 0.1)

    def test_deterministic_bounded_groups(self):
        rng = np.random.default_rng(4)
        features = rng.normal(size=(128, 18))
        valid = np.ones(128, bool)
        first, n = f._groups(features, valid, 4)
        second, m = f._groups(features, valid, 4)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(n, m)
        self.assertLessEqual(n, 4)
        X = rng.normal(size=(12, 6, 2)).astype('float32')
        _, d, _ = self.roundtrip(X, group_counts=(1, 2, 3, 4))
        self.assertLessEqual(d['stats']['trials'], 21)
        self.assertEqual(d['stats']['max_model_trials_per_block'], 21)


if __name__ == '__main__':
    unittest.main()
