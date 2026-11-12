import unittest
import numpy as np
from trajectory_codec import encode, decode, audit


class ComposedAPI(unittest.TestCase):
    def test_auto_returns_actual_smallest_tested_packet(self):
        t = np.arange(40.0)
        seed = np.random.default_rng(4).normal(size=(32, 2))
        x = (seed[:, None, :] + np.sin(t / 7)[None, :, None]).astype('float32')
        v = np.ones(x.shape[:2], bool)
        candidates = ('delta', 'affine-field')
        blobs = [encode(x, t, v, 0.05, m) for m in candidates]
        chosen = encode(x, t, v, 0.05, 'auto-spatiotemporal', candidates=candidates)
        self.assertEqual(chosen, min(blobs, key=len))
        self.assertIn(decode(chosen).metadata['method'], candidates)

    def test_float32_cast_margin_and_gaps_for_all_hybrids(self):
        r = np.random.default_rng(5)
        t = np.cumsum(r.uniform(0.5, 2, 9))
        x = (1e6 + r.normal(0, 20, (8, 9, 3))).astype('float32')
        v = np.ones((8, 9), bool)
        v[0] = False
        v[1, 3:6] = False
        for m in ('spatial-anchors', 'spatial-basis', 'affine-field', 'auto-spatiotemporal'):
            with self.subTest(method=m):
                b = encode(x, t, v, 0.01, m)
                y = decode(b)
                self.assertTrue(audit(x, y.positions, v, 0.01)['passed'])
                np.testing.assert_array_equal(y.times, t)
                np.testing.assert_array_equal(y.valid, v)

    def test_oversized_model_cap_can_fall_back_to_delta(self):
        x = np.zeros((1, 4097, 2), np.float32)
        b = encode(
            x,
            epsilon=0.05,
            method='auto-spatiotemporal',
            candidates=('affine-field', 'delta'),
            candidate_options={},
        )
        self.assertEqual(decode(b).metadata['method'], 'delta')


if __name__ == '__main__':
    unittest.main()
