import importlib.util
import json
import unittest
from unittest.mock import patch
import numpy as np
from trajectory_codec.native import zfp_tuned


@unittest.skipUnless(importlib.util.find_spec('zfpy'), 'optional zfpy unavailable')
class AdaptiveZFP(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(837)
        self.times = np.cumsum(self.rng.uniform(0.01, 0.1, 24))

    def roundtrip(self, X, valid, epsilon, method):
        arrays, details = zfp_tuned.encode(X, self.times, valid, epsilon, method=method)
        decoded = zfp_tuned.decode(
            {k: v.copy() for k, v in arrays.items()}, details, self.times, valid
        ).astype(X.dtype)
        errors = np.hypot.reduce(decoded[valid].astype(float) - X[valid].astype(float), axis=-1)
        self.assertLessEqual(errors.max(initial=0), epsilon)
        self.assertTrue(np.all(np.isnan(decoded[~valid])))
        self.assertLessEqual(details['trials'], 5)
        json.dumps(details, allow_nan=False)
        return arrays, details

    def test_bounded_trials_all_dtypes_missing_and_large_coords(self):
        for dtype, offset, epsilon in (
            (np.float32, 10.0, 0.01),
            (np.float64, 0.0, 0.005),
            (np.float32, 1e6, 0.1),
        ):
            X = (offset + self.rng.normal(size=(32, 24, 3))).astype(dtype)
            valid = self.rng.random((32, 24)) > 0.2
            valid[0] = False
            X[~valid] = np.nan
            for method in zfp_tuned.METHODS:
                with self.subTest(dtype=dtype, method=method, offset=offset):
                    _, details = self.roundtrip(X, valid, epsilon, method)
                    self.assertEqual(details['trials'], 5)

    def test_tuning_can_select_larger_factor_than_conservative_baseline(self):
        X = self.rng.normal(size=(64, 24, 3)).astype(np.float32)
        _, details = self.roundtrip(X, np.ones((64, 24), bool), 0.01, 'zfp-auto')
        self.assertFalse(details['raw'])
        self.assertGreater(details['selected_factor'], 0.8)

    def test_inner_header_guard_and_resource_limit(self):
        zfpy = zfp_tuned.transforms._zfpy()
        payload = zfpy.compress_numpy(np.zeros((128, 24, 3), np.float32), tolerance=0.01)
        details = dict(method='zfp-auto', shape=[2, 24, 3], dtype='<f4', raw=False)
        with patch.object(
            zfpy, 'decompress_numpy', side_effect=AssertionError('must not allocate')
        ) as decoder:
            with self.assertRaises(ValueError):
                zfp_tuned.decode(
                    {'payload': np.frombuffer(payload, np.uint8)},
                    details,
                    self.times,
                    np.ones((2, 24), bool),
                )
            decoder.assert_not_called()
        with self.assertRaises(MemoryError):
            zfp_tuned.encode(
                np.zeros((4, 24, 3), np.float32),
                self.times,
                np.ones((4, 24), bool),
                0.1,
                max_work_bytes=100,
            )

    def test_underflow_and_overflow_tolerances_keep_finite_raw_fallback(self):
        X = np.ones((2, 24, 3), dtype=np.float64)
        for epsilon in (np.nextafter(0.0, 1.0), 1e308):
            for method in zfp_tuned.METHODS:
                with self.subTest(epsilon=epsilon, method=method):
                    self.roundtrip(X, np.ones((2, 24), bool), epsilon, method)


if __name__ == '__main__':
    unittest.main()
