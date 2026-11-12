import copy
import unittest
from unittest.mock import patch
import numpy as np
from trajectory_codec.native import baselines, predictive_extra


class ExtraPredictors(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.times = np.cumsum(self.rng.uniform(0.05, 0.2, 24))

    def check(self, X, valid=None, epsilon=0.01, method='adaptive-delta'):
        if valid is None:
            valid = np.ones(X.shape[:2], bool)
        arrays, details = predictive_extra.encode(X, self.times, valid, epsilon, method=method)
        decoded = predictive_extra.decode(
            {k: v.copy() for k, v in arrays.items()}, copy.deepcopy(details), self.times, valid
        )
        decoded = decoded.astype(X.dtype)
        error = np.hypot.reduce(decoded[valid].astype(float) - X[valid].astype(float), axis=-1)
        self.assertTrue(np.all(np.isfinite(error)))
        self.assertLessEqual(error.max(initial=0), epsilon)
        self.assertTrue(np.all(np.isnan(decoded[~valid])))
        return arrays, details, decoded

    def test_shuffle_exactly_matches_shared_delta2(self):
        X = self.rng.normal(size=(17, 24, 3)).astype(np.float32)
        arrays, details, decoded = self.check(X, method='delta2-shuffle')
        base_arrays, base_details = baselines.encode(
            X, self.times, np.ones((17, 24), bool), 0.01, method='delta2'
        )
        base_decoded = baselines.decode(
            base_arrays, base_details, self.times, np.ones((17, 24), bool)
        ).astype(X.dtype)
        np.testing.assert_array_equal(decoded, base_decoded)
        self.assertEqual(arrays['values'].dtype, np.uint8)

    def test_adaptive_selects_distinct_orders_on_motion(self):
        t = np.arange(24.0)
        X = np.zeros((12, 24, 2))
        X[4:8] = np.cumsum(self.rng.normal(size=(4, 24, 2)), axis=1)
        X[8:] = t[None, :, None] ** 2
        arrays, _, _ = self.check(X, epsilon=0.001)
        self.assertTrue(np.all(arrays['modes'][:4] == 0))
        self.assertTrue(np.all(arrays['modes'][4:8] == 1))
        self.assertTrue(np.all(arrays['modes'][8:] == 2))

    def test_missing_and_isolated_large_original_dtype_rounding(self):
        for dtype, offset, epsilon in ((np.float32, 1e6, 0.1), (np.float64, 1e100, 0.001)):
            X = (offset + self.rng.normal(size=(9, 24, 3)) * 10).astype(dtype)
            valid = self.rng.random((9, 24)) > 0.4
            valid[0] = False
            valid[1] = False
            valid[1, 7] = True
            X[~valid] = np.nan
            for method in predictive_extra.METHODS:
                with self.subTest(dtype=dtype, method=method):
                    self.check(X, valid, epsilon, method)

    def test_auto_records_trials_and_decodes_without_source(self):
        X = np.repeat(self.rng.normal(size=(16, 1, 2)), 24, axis=1).astype(np.float32)
        _, details, _ = self.check(X, method='auto-predict')
        self.assertEqual(details['trials'], 7)
        self.assertIn(
            details['selected']['method'], baselines.METHODS + predictive_extra.METHODS[:2]
        )

    def test_corrupt_modes_and_shuffled_byte_shape_rejected(self):
        X = self.rng.normal(size=(8, 24, 3))
        valid = np.ones((8, 24), bool)
        arrays, details, _ = self.check(X)
        arrays['modes'][0] = 3
        with self.assertRaises(ValueError):
            predictive_extra.decode(arrays, details, self.times, valid)
        arrays, details, _ = self.check(X, method='delta2-shuffle')
        arrays['values'] = arrays['values'][:, :-1]
        with self.assertRaises(ValueError):
            predictive_extra.decode(arrays, details, self.times, valid)

    def test_resource_guard_precedes_quantization(self):
        X = np.zeros((8, 24, 3), dtype=np.float32)
        valid = np.ones((8, 24), bool)
        for method in predictive_extra.METHODS:
            with self.subTest(method=method):
                with patch.object(
                    baselines, 'encode', side_effect=AssertionError('must not quantize')
                ):
                    with self.assertRaises(MemoryError):
                        predictive_extra.encode(
                            X, self.times, valid, 0.1, method=method, max_work_bytes=1024
                        )


if __name__ == '__main__':
    unittest.main()
