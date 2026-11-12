"""Exact reversible PFPL-inspired bit planes, tail and resource contracts."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import container
from trajectory_codec.native import temporal, temporal_layout as layout
from tests.test_temporal_layout import fixture

NAMES = ('zigzag-bitplanes', 'delta-zigzag-bitplanes')


def variants(arrays, details, valid):
    return {
        name: (a, d)
        for name, a, d in layout.layout_candidates(arrays, details, valid, include_bitplanes=True)
        if name in NAMES
    }


def singleton_fixture(count, dimensions=3, dtype=np.int64):
    rng = np.random.default_rng(17421)
    controls = rng.integers(-100000, 100001, size=(count, dimensions), dtype=dtype)
    controls.reshape(-1)[: min(6, controls.size)] = np.array(
        [np.iinfo(dtype).min, np.iinfo(dtype).max, -1, 0, 1, -2], dtype
    )[: min(6, controls.size)]
    arrays = dict(
        ends=np.empty(0, np.int32),
        degrees=np.empty(0, np.uint8),
        controls=controls,
        run_segments=np.zeros(count + 1, np.int64),
        run_controls=np.arange(count + 1, dtype=np.int64),
    )
    details = dict(
        v=1,
        shape=[count, 1, dimensions],
        format='polynomial-runs',
        q=0.1,
        origin=[0.0] * dimensions,
        method='greedy-mixed',
    )
    return arrays, details, np.ones((count, 1), bool)


class TemporalBitplaneContracts(unittest.TestCase):
    def assert_exact(self, expected, actual):
        self.assertEqual(set(expected), set(actual))
        for key in expected:
            self.assertEqual(actual[key].dtype, expected[key].dtype, key)
            self.assertEqual(actual[key].shape, expected[key].shape, key)
            self.assertEqual(actual[key].tobytes(), expected[key].tobytes(), key)

    def roundtrip(self, arrays, details, valid):
        original = copy.deepcopy(arrays)
        original_details = copy.deepcopy(details)
        found = variants(arrays, details, valid)
        self.assertTrue(found)
        for name, (a, d) in found.items():
            with self.subTest(layout=name):
                # Independent serialized container, no shared transformed arrays.
                packed = container.pack(a, d)
                aa, dd = container.unpack(packed)
                restored, rd = layout.restore(aa, dd, valid)
                self.assert_exact(arrays, restored)
                self.assertEqual(rd, details)
        self.assert_exact(original, arrays)
        self.assertEqual(details, original_details)
        return found

    def test_opt_in_preserves_historical_candidate_order_and_packets(self):
        for grouped in (False, True):
            a, d, v = fixture()
            d['track_ordered'] = grouped
            old = list(layout.layout_candidates(a, d, v))
            new = list(layout.layout_candidates(a, d, v, include_bitplanes=True))
            self.assertEqual([r[0] for r in new], [r[0] for r in old] + list(NAMES))
            for before, after in zip(old, new):
                self.assertEqual(
                    container.pack(before[1], before[2]), container.pack(after[1], after[2])
                )
            self.roundtrip(a, d, v)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            list(layout.layout_candidates(a, d, v, include_bitplanes=1))

    def test_all_integer_bits_full_width_extremes_block_and_tail_roundtrip(self):
        for dtype in (np.int32, np.int64):
            # 0 and singleton, exact eight-value tail, exact block boundary,
            # multiple full blocks and partial final scalar group.
            for count, d in ((0, 3), (1, 3), (4, 2), (2048, 2), (1366, 3), (4097, 2)):
                with self.subTest(dtype=dtype, count=count, dimensions=d):
                    self.roundtrip(*singleton_fixture(count, d, dtype))

    def test_noncontiguous_controls_do_not_change_bits_or_mutate_source(self):
        a, d, v = fixture(np.int64)
        backing = np.repeat(a['controls'], 2, axis=0)
        a['controls'] = backing[::2]
        self.assertFalse(a['controls'].flags.c_contiguous)
        self.roundtrip(a, d, v)

    def test_float32_float64_irregular_clock_gaps_and_all_polynomial_degrees(self):
        a, d, v = fixture()
        clock = np.cumsum(np.linspace(0.01, 0.3, 12, dtype=np.float64))
        expected = temporal.decode(a, d, clock, v, threads=1)
        for aa, dd in self.roundtrip(a, d, v).values():
            restored, rd = layout.restore(aa, dd, v)
            actual = temporal.decode(restored, rd, clock, v, threads=1)
            np.testing.assert_array_equal(expected, actual)
        for dtype in (np.float32, np.float64):
            x = expected.astype(dtype)
            aa, dd = temporal.encode(x, clock, v, 0.01, method='greedy-mixed', threads=1)
            baseline = temporal.decode(aa, dd, clock, v, threads=1).astype(dtype)
            for packed, pd in self.roundtrip(aa, dd, v).values():
                restored, rd = layout.restore(packed, pd, v)
                decoded = temporal.decode(restored, rd, clock, v, threads=1).astype(dtype)
                np.testing.assert_array_equal(decoded, baseline)

    def test_raw_fallback_offers_only_historical_witness(self):
        v = np.array([[True, False, True]])
        d = dict(v=1, shape=[1, 3, 2], format='raw-fallback', reason='test')
        a = dict(raw_coordinates=np.array([[0.0, 1.0], [2.0, 3.0]], np.float64))
        candidates = list(layout.layout_candidates(a, d, v, include_bitplanes=True))
        self.assertEqual([r[0] for r in candidates], ['absolute'])
        self.assertIs(candidates[0][1], a)
        self.assertIs(candidates[0][2], d)

    def test_temporal_difference_overflow_only_omits_delta_candidate(self):
        a, d, v = fixture(np.int64)
        a['controls'][0, 0] = np.iinfo(np.int64).min
        a['controls'][1, 0] = np.iinfo(np.int64).max
        found = self.roundtrip(a, d, v)
        self.assertEqual(set(found), {'zigzag-bitplanes'})

    def test_int32_difference_can_use_int64_without_losing_original_width(self):
        a, d, v = fixture(np.int32)
        a['controls'][0, 0] = np.iinfo(np.int32).min
        a['controls'][1, 0] = np.iinfo(np.int32).max
        found = self.roundtrip(a, d, v)
        spec = found['delta-zigzag-bitplanes'][1]['storage_layout']
        self.assertEqual(spec['controls_dtype'], '<i4')
        self.assertEqual(spec['stored_dtype'], '<i8')

    def test_nonzero_padding_truncation_extra_bytes_and_wrong_dtype_rejected(self):
        a, d, v = fixture()
        aa, dd = variants(a, d, v)['zigzag-bitplanes']
        self.assertTrue(a['controls'].size % 8)
        padded = aa['controls'].copy()
        padded[-1] |= np.uint8(128)
        with self.assertRaisesRegex(ValueError, 'padding'):
            layout.restore(dict(aa, controls=padded), dd, v)
        for bad in (
            aa['controls'][:-1],
            np.append(aa['controls'], np.uint8(0)),
            aa['controls'].astype(np.uint16),
            aa['controls'][None, :],
        ):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                layout.restore(dict(aa, controls=bad), dd, v)

    def test_descriptor_version_word_width_block_size_and_shape_are_strict(self):
        a, d, v = fixture()
        aa, dd = variants(a, d, v)['zigzag-bitplanes']
        for key, value in (
            ('v', 1),
            ('v', True),
            ('name', 'unknown'),
            ('controls_dtype', '<u4'),
            ('stored_dtype', '<f4'),
            ('block_values', True),
            ('block_values', 8192),
            ('bitorder', 'big'),
            ('padding', 'ignored'),
            ('controls_shape', [10, 3]),
            ('controls_shape', [10, True]),
            ('extra', 1),
        ):
            corrupt = copy.deepcopy(dd)
            corrupt['storage_layout'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                layout.restore(aa, corrupt, v)
        corrupt = copy.deepcopy(dd)
        corrupt['storage_layout']['controls_shape'] = [1 << 60, 2]
        with mock.patch.object(
            layout, '_unbitplanes', side_effect=AssertionError('allocated before preflight')
        ):
            with self.assertRaisesRegex(ValueError, 'workspace'):
                layout.restore(aa, corrupt, v, max_work_bytes=2 << 20)

    def test_workspace_rejection_precedes_bit_bitmap_allocation(self):
        a, d, v = fixture()
        aa, dd = variants(a, d, v)['zigzag-bitplanes']
        with mock.patch.object(
            layout, '_bitplanes', side_effect=AssertionError('allocated before preflight')
        ):
            with self.assertRaisesRegex(ValueError, 'workspace'):
                list(layout.layout_candidates(a, d, v, include_bitplanes=True, max_work_bytes=1000))
        with mock.patch.object(
            layout, '_unbitplanes', side_effect=AssertionError('allocated before preflight')
        ):
            with self.assertRaisesRegex(ValueError, 'workspace'):
                layout.restore(aa, dd, v, max_work_bytes=1000)

    def test_tail_and_full_blocks_use_bounded_bit_scratch(self):
        a, d, v = singleton_fixture(4097, 2, np.int64)
        original = np.unpackbits
        seen = []

        def bounded(data, *args, **kwargs):
            self.assertLessEqual(data.size, 32768)
            seen.append(data.shape)
            return original(data, *args, **kwargs)

        with mock.patch.object(np, 'unpackbits', side_effect=bounded):
            self.roundtrip(a, d, v)
        self.assertGreater(len(seen), 4)

    def test_delta_cumulative_overflow_is_rejected_after_exact_bit_unpack(self):
        a, d, v = fixture(np.int64)
        aa, dd = variants(a, d, v)['delta-zigzag-bitplanes']
        stored_dtype = np.dtype(dd['storage_layout']['stored_dtype'])
        values = layout._unbitplanes(aa['controls'], a['controls'].shape, stored_dtype).astype(
            np.int64
        )
        dd = copy.deepcopy(dd)
        dd['storage_layout']['stored_dtype'] = '<i8'
        values[0, 0] = np.iinfo(np.int64).max
        values[1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'overflows int64'):
            layout.restore(dict(aa, controls=layout._bitplanes(values)), dd, v)
        dd = copy.deepcopy(dd)
        dd['storage_layout']['controls_dtype'] = '<i4'
        values[0, 0] = np.iinfo(np.int32).max
        values[1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'original dtype'):
            layout.restore(dict(aa, controls=layout._bitplanes(values)), dd, v)


if __name__ == '__main__':
    unittest.main()
