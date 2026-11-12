import copy
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_codec.native import transforms


class TransformCodecs(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(218)
        self.times = np.cumsum(self.rng.uniform(0.05, 0.2, 24))

    def roundtrip(self, X, valid=None, epsilon=0.01, method='dct', **options):
        if valid is None:
            valid = np.ones(X.shape[:2], dtype=bool)
        arrays, details = transforms.encode(
            X, self.times[: X.shape[1]], valid, epsilon, method=method, **options
        )
        # Copy descriptors and every array: no source closures or mutable caches.
        arrays = {key: value.copy() for key, value in arrays.items()}
        decoded = transforms.decode(arrays, copy.deepcopy(details), self.times[: X.shape[1]], valid)
        self.assertEqual(decoded.shape, X.shape)
        self.assertTrue(np.all(np.isnan(decoded[~valid])))
        error = np.hypot.reduce(
            decoded.astype(X.dtype).astype(np.float64)[valid] - X.astype(np.float64)[valid], axis=-1
        )
        self.assertTrue(np.all(np.isfinite(error)))
        self.assertLessEqual(float(error.max(initial=0)), epsilon)
        return arrays, details, decoded

    def test_dct_stationary_and_irregular_samples(self):
        X = np.broadcast_to(np.array([[[1.0, 2.0, 3.0]], [[-4.0, 0.0, 2.0]]]), (2, 24, 3)).copy()
        arrays, details, _ = self.roundtrip(X)
        self.assertTrue(np.all(arrays['prefixes'] == 0))
        self.assertEqual(arrays['coefficients'].size, 0)
        self.assertEqual(details['raw_runs'], 0)

    def test_dct_smooth_and_noise_float32(self):
        t = self.times
        smooth = np.stack((np.sin(t), np.cos(t), t), axis=1)
        X = (smooth[None] + self.rng.normal(0, 0.003, size=(16, 24, 3))).astype(np.float32)
        arrays, _, _ = self.roundtrip(X, epsilon=0.02)
        self.assertTrue(np.any(arrays['prefixes'] < 24))
        self.roundtrip(self.rng.normal(size=(8, 24, 2)).astype(np.float32), epsilon=0.005)

    def test_dct_runs_missing_and_isolated(self):
        X = self.rng.normal(size=(6, 24, 3)).astype(np.float32)
        valid = self.rng.random((6, 24)) > 0.5
        valid[0] = False
        valid[1] = False
        valid[1, 7] = True
        X[~valid] = np.nan
        self.roundtrip(X, valid, epsilon=0.01)

    def test_dct_large_coordinates_and_extreme_fallback(self):
        X = (1e8 + self.rng.normal(size=(8, 24, 3)) * 100).astype(np.float32)
        self.roundtrip(X, epsilon=0.001)
        X = np.zeros((2, 24, 3), dtype=np.float64)
        X[:, ::2] = 1e300
        arrays, details, _ = self.roundtrip(X, epsilon=1e-50)
        self.assertGreater(details['raw_runs'], 0)
        self.assertGreater(arrays['raw_values'].size, 0)

    def test_dct_decoder_rejects_corruption(self):
        X = self.rng.normal(size=(3, 24, 3))
        arrays, details, _ = self.roundtrip(X)
        bad = {k: v.copy() for k, v in arrays.items()}
        bad['prefixes'][0] = 25
        with self.assertRaises(ValueError):
            transforms.decode(bad, details, self.times, np.ones((3, 24), bool))
        bad = {k: v.copy() for k, v in arrays.items()}
        bad['coefficients'] = bad['coefficients'][:-1]
        with self.assertRaises(ValueError):
            transforms.decode(bad, details, self.times, np.ones((3, 24), bool))

    def test_pca_coherent_field(self):
        t = self.times
        translation = np.stack((np.sin(t), np.cos(t), 0.2 * t), axis=1)
        anchors = self.rng.normal(size=(96, 1, 3))
        X = (anchors + translation[None] + self.rng.normal(0, 0.001, (96, 24, 3))).astype(
            np.float32
        )
        arrays, details, _ = self.roundtrip(X, method='pca', epsilon=0.01, block_size=32)
        self.assertTrue(any(int(r) > 0 and int(r) < 255 for r in arrays['ranks']))
        self.assertGreater(details['rank_trials'], len(arrays['ranks']))

    def test_pca_noisy_missing_repeated_large_float64(self):
        X = self.rng.normal(size=(19, 24, 2)).astype(np.float64)
        X[0] = 10
        X[1] += 1e13
        valid = self.rng.random((19, 24)) > 0.3
        valid[2] = False
        X[~valid] = np.nan
        self.roundtrip(X, valid, method='pca', epsilon=0.0001, block_size=8)

    def test_pca_raw_fallback_is_explicit_and_corruption_fails(self):
        X = self.rng.normal(size=(3, 24, 3))
        arrays, details, _ = self.roundtrip(X, method='pca', epsilon=1e-100, block_size=2)
        self.assertTrue(np.all(arrays['ranks'] == 255))
        self.assertEqual(arrays['raw_values'].size, X.size)
        arrays['raw_values'] = arrays['raw_values'][:-1]
        with self.assertRaises(ValueError):
            transforms.decode(arrays, details, self.times, np.ones((3, 24), bool))

    def test_pca_extreme_steps_keep_finite_metadata_and_safe_fallback(self):
        import json

        X = np.ones((3, 24, 3), dtype=np.float64)
        for epsilon in (np.finfo(np.float64).max, np.nextafter(0.0, 1.0)):
            arrays, details, _ = self.roundtrip(X, epsilon=epsilon, method='pca')
            if epsilon == np.finfo(np.float64).max:
                self.assertTrue(details['quantization_disabled'])
                self.assertTrue(np.all(arrays['ranks'] == 255))
            json.dumps(details, allow_nan=False)

    def test_rejects_bad_inputs_and_unknown_method(self):
        X = np.zeros((2, 24, 3))
        valid = np.ones((2, 24), bool)
        for times in (self.times[::-1], np.zeros(24), np.full(24, np.nan)):
            with self.assertRaises(ValueError):
                transforms.encode(X, times, valid, 0.1)
        with self.assertRaises(ValueError):
            transforms.encode(X, self.times, valid, 0)
        with self.assertRaises(ValueError):
            transforms.encode(X, self.times, valid, 0.1, method='unknown')

    def test_resource_guards_fail_before_transform_allocation(self):
        X = np.zeros((8, 24, 3), dtype=np.float32)
        valid = np.ones((8, 24), bool)
        for method in transforms.METHODS:
            with self.subTest(method=method):
                with patch.object(
                    transforms.np.linalg, 'svd', side_effect=AssertionError('must not allocate SVD')
                ):
                    with patch.object(
                        transforms, 'dct', side_effect=AssertionError('must not allocate FFT')
                    ):
                        with self.assertRaisesRegex(MemoryError, 'max_work_bytes'):
                            transforms.encode(
                                X, self.times, valid, 0.1, method=method, max_work_bytes=1024
                            )
        with self.assertRaises(ValueError):
            transforms.encode(X, self.times, valid, 0.1, method='pca', block_size=4097)
        with self.assertRaises(ValueError):
            transforms.encode(X, self.times, valid, 0.1, max_work_bytes=0)

    def test_dct_long_run_uses_bounded_memory_path(self):
        times = np.linspace(0, 5, 600)
        X = np.stack((np.sin(times), times), axis=-1)[None]
        valid = np.ones((1, 600), bool)
        arrays, details = transforms.encode(X, times, valid, 0.01, max_work_bytes=2 * 1024**2)
        decoded = transforms.decode(arrays, details, times, valid)
        self.assertLessEqual(np.max(np.linalg.norm(decoded - X, axis=-1)), 0.01)

    @unittest.skipUnless(importlib.util.find_spec('zfpy'), 'optional zfpy unavailable')
    def test_zfp_methods_samples_and_visibility(self):
        X = (self.rng.normal(size=(17, 24, 3)) + 1000).astype(np.float32)
        X[:, 10:14] = X[:, 9:10]
        valid = self.rng.random((17, 24)) > 0.2
        valid[0] = False
        X[~valid] = np.nan
        for method in ('zfp', 'zfp-delta'):
            with self.subTest(method=method):
                arrays, details, _ = self.roundtrip(X, valid, 0.01, method)
                self.assertFalse(details['raw'])
                self.assertEqual(arrays['payload'].dtype, np.uint8)

    @unittest.skipUnless(importlib.util.find_spec('zfpy'), 'optional zfpy unavailable')
    def test_zfp_huge_coordinates_or_tiny_epsilon_falls_back_safely(self):
        X = np.zeros((4, 24, 3), dtype=np.float64)
        X[:, ::2] = 1e100
        for method in ('zfp', 'zfp-delta'):
            with self.subTest(method=method):
                self.roundtrip(X, epsilon=1e-100, method=method)

    @unittest.skipUnless(importlib.util.find_spec('zfpy'), 'optional zfpy unavailable')
    def test_zfp_embedded_shape_checked_before_native_allocation(self):
        zfpy = transforms._zfpy()
        payload = zfpy.compress_numpy(np.zeros((1024, 24, 3), dtype=np.float32), tolerance=0.01)
        details = {'method': 'zfp', 'shape': [2, 24, 3], 'dtype': '<f4', 'raw': False}
        arrays = {'payload': np.frombuffer(payload, dtype=np.uint8)}
        with patch.object(
            zfpy,
            'decompress_numpy',
            side_effect=AssertionError('must not allocate from inner header'),
        ) as decoder:
            with self.assertRaises(ValueError):
                transforms.decode(arrays, details, self.times, np.ones((2, 24), bool))
            decoder.assert_not_called()

    def test_zfp_dependency_has_clear_error(self):
        with patch.object(
            transforms.importlib, 'import_module', side_effect=ImportError('missing')
        ):
            with self.assertRaisesRegex(ImportError, 'optional zfpy'):
                transforms.encode(
                    np.zeros((2, 24, 3)), self.times, np.ones((2, 24), bool), 0.1, method='zfp'
                )


if __name__ == '__main__':
    unittest.main()
