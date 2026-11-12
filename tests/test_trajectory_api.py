import json
import struct
import unittest
import zlib
from unittest import mock

import numpy as np

from trajectory_codec import METHODS, audit, decode, encode
from trajectory_codec import container


class TrajectoryAPI(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(194).normal(size=(6, 9, 3)).astype('float32')
        self.v = np.ones((6, 9), bool)
        self.v[0] = False
        self.v[1, 2:5] = False
        self.t = np.cumsum(np.arange(1, 10, dtype=float))

    def test_predictive_roundtrips_and_common_metadata(self):
        for dtype in ('float32', 'float64'):
            x = self.x.astype(dtype)
            for method in METHODS[:7]:
                with self.subTest(dtype=dtype, method=method):
                    blob = encode(x, self.t, self.v, 0.1, method)
                    record = decode(blob)
                    self.assertTrue(audit(x, record.positions, self.v, 0.1)['passed'])
                    np.testing.assert_array_equal(record.valid, self.v)
                    np.testing.assert_array_equal(record.times, self.t)
                    self.assertEqual(record.positions.dtype, x.dtype)
                    self.assertTrue(np.isnan(record.positions[~self.v]).all())
                    self.assertEqual(len(blob), container.packet_info(blob)['bytes'])
                    if method.startswith('raw'):
                        np.testing.assert_array_equal(x[self.v], record.positions[self.v])

    def test_integer_overflow_and_tiny_error_raw_fallback(self):
        for method in METHODS[:7]:
            x = np.full((2, 3, 2), 1e100, dtype='float64')
            b = encode(x, epsilon=1e-100, method=method)
            np.testing.assert_array_equal(decode(b).positions, x)

    def test_invalid_inputs(self):
        cases = [
            dict(times=np.zeros(9)),
            dict(epsilon=0),
            dict(epsilon=np.nan),
            dict(threads=9),
            dict(valid=self.v.astype('uint8')),
            dict(max_work_bytes=1),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, MemoryError)):
                encode(self.x, **kwargs)
        with self.assertRaises(ValueError):
            encode(self.x.astype('int32'))
        with self.assertRaises(ValueError):
            encode(self.x, method='mystery')
        x = self.x.copy()
        x[1, 1] = np.inf
        with self.assertRaises(ValueError):
            encode(x, valid=self.v)

    def test_budget_rejected_before_backend(self):
        with mock.patch(
            'trajectory_codec.native.baselines.encode', side_effect=AssertionError('too late')
        ):
            with self.assertRaises(MemoryError):
                encode(self.x, max_work_bytes=1 << 20)
        b = encode(self.x)
        with self.assertRaises(MemoryError):
            decode(b, max_work_bytes=1 << 20)

    def test_all_missing_and_single_sample(self):
        x = np.full((2, 1, 2), np.nan, dtype='float32')
        v = np.zeros((2, 1), bool)
        for method in METHODS[:7]:
            with self.subTest(method=method):
                r = decode(encode(x, valid=v, method=method))
                self.assertTrue(np.isnan(r.positions).all())
                self.assertTrue(audit(x, r.positions, v, 0.5)['passed'])

    def test_payload_corruption_and_size_cap(self):
        b = encode(self.x)
        for corrupted in (b'', b[:10], b[:-1], b[:-1] + bytes([b[-1] ^ 1])):
            with self.assertRaises((ValueError, KeyError)):
                decode(corrupted)
        with self.assertRaises(ValueError):
            container.unpack(b, max_bytes=1)

    def test_descriptor_tricks_rejected(self):
        b = container.pack({'a': np.arange(6)}, dict(x=1), compression='none')
        magic, n, checksum = container.PREFIX.unpack_from(b)
        h = json.loads(b[container.PREFIX.size : container.PREFIX.size + n])
        for change in (dict(offset=1), dict(shape=[-1]), dict(dtype='O'), dict(bytes=99999)):
            altered = json.loads(json.dumps(h))
            altered['arrays'][0].update(change)
            header = json.dumps(altered).encode()
            payload = b[container.PREFIX.size + n :]
            bad = (
                container.PREFIX.pack(magic, len(header), zlib.crc32(payload, zlib.crc32(header)))
                + header
                + payload
            )
            with self.assertRaises(ValueError):
                container.unpack(bad)

    def test_packet_deterministic(self):
        for method in METHODS[:7]:
            self.assertEqual(encode(self.x, method=method), encode(self.x, method=method))


if __name__ == '__main__':
    unittest.main()
