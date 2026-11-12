"""Independent packet, identity and visibility contracts for grouped splines."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import api, container
from trajectory_codec.native import grouped_sparse, temporal


class GroupedSparseContracts(unittest.TestCase):
    epsilon = 0.015

    def source(self, dtype=np.float32):
        t = np.array(
            [
                0.0,
                0.01,
                0.07,
                0.13,
                0.3,
                0.31,
                0.6,
                0.9,
                1.1,
                1.11,
                1.8,
                2.2,
                2.25,
                2.8,
                3.1,
                3.11,
                4.0,
            ]
        )
        u = t / t[-1]
        X = np.empty((9, len(t), 3), dtype=dtype)
        for row in range(len(X)):
            X[row, :, 0] = row * 0.4 + u * (row % 3) + u**3 * 0.2
            X[row, :, 1] = row * 0.07 + np.sin(u * (row + 1)) * 0.2
            X[row, :, 2] = u * u * 0.3
        X[1] = (1.2, 3.4, -2.1)  # genuine degree-zero span
        valid = np.ones(X.shape[:2], bool)
        valid[0] = False
        valid[2, 2:7] = False
        valid[3, ::3] = False
        valid[4] = False
        valid[4, [1, 7, 16]] = True  # singleton valid runs
        valid[5, :5] = False
        X[~valid] = np.nan
        return X, t, valid

    def assert_record(self, record, X, t, valid):
        self.assertEqual(record.positions.dtype, X.dtype)
        np.testing.assert_array_equal(record.times, t.astype(np.float64))
        np.testing.assert_array_equal(record.valid, valid)
        self.assertTrue(np.isnan(record.positions[~valid]).all())
        self.assertTrue(api.audit(X, record.positions, valid, self.epsilon)['passed'])

    def test_reordering_never_refits_or_changes_decoded_samples(self):
        for dtype in (np.float32, np.float64):
            X, t, valid = self.source(dtype)
            base = api.decode(api.encode(X, t, valid, self.epsilon, 'greedy-mixed'))
            for mode in ('motion', 'plas'):
                with self.subTest(dtype=dtype, mode=mode):
                    packet = api.encode(
                        X, t, valid, self.epsilon, 'grouped-sparse', ordering_mode=mode
                    )
                    record = api.decode(packet)
                    self.assert_record(record, X, t, valid)
                    # Reordering happens after quantized fits: exactly the same
                    # decoded values, beyond merely satisfying epsilon again.
                    self.assertEqual(
                        record.positions[valid].tobytes(), base.positions[valid].tobytes()
                    )
                    again = api.encode(
                        X, t, valid, self.epsilon, 'grouped-sparse', ordering_mode=mode
                    )
                    self.assertEqual(packet, again)

    def test_histogram_uses_stored_controls_including_each_valid_run_seed(self):
        X, t, valid = self.source()
        arrays, details = temporal.encode(
            X, t, valid, self.epsilon, 'greedy-mixed', quantization_ratio=1.0
        )
        self.assertIn(0, arrays['degrees'])
        # Sum the serialized controls run by run independently of the grouping
        # helper; row4's three singleton runs require three stored seeds.
        expected = np.zeros(len(X), np.int64)
        run = 0
        for row in range(len(X)):
            begins = np.flatnonzero(valid[row] & ~np.r_[False, valid[row, :-1]])
            for _ in begins:
                expected[row] += int(arrays['run_controls'][run + 1] - arrays['run_controls'][run])
                run += 1
        self.assertEqual(expected[0], 0)
        self.assertEqual(expected[4], 3)
        packet = api.encode(X, t, valid, self.epsilon, 'grouped-sparse')
        packed, meta = container.unpack(packet)
        stats = meta['details']['grouping']['ordering']
        self.assertEqual(
            stats['complexity_histogram'],
            [
                dict(complexity=int(c), count=int((expected == c).sum()))
                for c in np.unique(expected)
            ],
        )
        order = packed['track_order']
        self.assertTrue(np.all(expected[order][1:] >= expected[order][:-1]))
        self.assertEqual(stats['kept_tracks'], len(X))
        self.assertEqual(stats['dropped_tracks'], 0)

    def test_all_control_layouts_roundtrip_after_permuting_gapped_runs(self):
        X, t, valid = self.source(np.float64)
        base = api.decode(api.encode(X, t, valid, self.epsilon, 'greedy-mixed'))
        for mode in ('motion', 'plas'):
            for layout in ('absolute', 'absolute-shuffle', 'delta', 'delta-shuffle', 'auto'):
                with self.subTest(mode=mode, layout=layout):
                    packet = api.encode(
                        X,
                        t,
                        valid,
                        self.epsilon,
                        'grouped-sparse',
                        ordering_mode=mode,
                        storage_layout=layout,
                    )
                    record = api.decode(packet)
                    self.assert_record(record, X, t, valid)
                    np.testing.assert_array_equal(record.positions, base.positions)

    def test_malformed_stored_order_rejected_before_temporal_decode(self):
        X, t, valid = self.source()
        arrays, metadata = container.unpack(
            api.encode(X, t, valid, self.epsilon, 'grouped-sparse', storage_layout='delta-shuffle')
        )
        malformed = (
            np.zeros(len(X), np.int32),
            np.arange(len(X) - 1, dtype=np.int32),
            np.arange(len(X), dtype=float),
            np.arange(len(X), dtype=np.int64) - 1,
            np.arange(len(X), dtype=np.uint64) + (1 << 63),
            None,
        )
        for bad in malformed:
            with self.subTest(order=bad):
                changed = dict(arrays)
                if bad is None:
                    changed.pop('track_order')
                else:
                    changed['track_order'] = bad
                packet = container.pack(changed, metadata)
                with mock.patch.object(
                    temporal, 'decode', side_effect=AssertionError('must validate order first')
                ):
                    with self.assertRaisesRegex(ValueError, 'permutation'):
                        api.decode(packet)

    def test_polynomial_order_flag_cannot_bypass_permutation_validation(self):
        # Equal masks would let an ordinary temporal decoder accept reordered
        # records and silently interpret their row numbers as source IDs.
        X, t, valid = self.source()
        X = X[[1, 6, 7]].copy()
        valid = np.ones(X.shape[:2], bool)
        arrays, metadata = container.unpack(api.encode(X, t, valid, self.epsilon, 'grouped-sparse'))
        for flag in (False, None, 0, 1, 'true', [], {}):
            with self.subTest(flag=flag):
                bad_meta = copy.deepcopy(metadata)
                if flag is None:
                    bad_meta['details'].pop('track_ordered')
                else:
                    bad_meta['details']['track_ordered'] = flag
                bad_arrays = dict(arrays, track_order=np.zeros(len(X), np.int32))
                packet = container.pack(bad_arrays, bad_meta)
                with mock.patch.object(
                    temporal,
                    'decode',
                    side_effect=AssertionError('must validate grouped flag first'),
                ):
                    with self.assertRaisesRegex(ValueError, 'explicit track permutation'):
                        api.decode(packet)

    def test_raw_fallback_rejects_all_order_fields(self):
        X = np.array([[[1e100, 0.0], [-1e100, 1.0]], [[5.0, 2.0], [5.0, 2.0]]])
        t = np.array([0.0, 1.0])
        valid = np.ones(X.shape[:2], bool)
        arrays, metadata = container.unpack(api.encode(X, t, valid, self.epsilon, 'grouped-sparse'))
        self.assertEqual(metadata['details']['format'], 'raw-fallback')
        cases = [(dict(arrays, track_order=np.arange(len(X), dtype=np.int32)), metadata)]
        for flag in (False, True, None):
            changed = copy.deepcopy(metadata)
            changed['details']['track_ordered'] = flag
            cases.append((arrays, changed))
        for bad_arrays, bad_meta in cases:
            with self.subTest(arrays=tuple(bad_arrays), details=bad_meta['details']):
                with mock.patch.object(
                    temporal, 'decode', side_effect=AssertionError('must reject raw ordering first')
                ):
                    with self.assertRaisesRegex(ValueError, 'cannot reorder'):
                        api.decode(container.pack(bad_arrays, bad_meta))

    def test_non_dictionary_metadata_rejected_before_payload_unpack(self):
        X, t, valid = self.source()
        arrays, metadata = container.unpack(api.encode(X, t, valid, self.epsilon, 'grouped-sparse'))
        bad_metadata = [None, [], 'schema', 1, False]
        for details in (None, [], 'backend', 7, True):
            bad_metadata.append(dict(metadata, details=details))
        for bad in bad_metadata:
            with self.subTest(metadata=bad):
                packet = container.pack(arrays, bad)
                with mock.patch.object(
                    container, 'unpack', side_effect=AssertionError('must validate metadata first')
                ):
                    with self.assertRaises(ValueError):
                        api.decode(packet)

    def test_layout_auto_preserves_complete_absolute_packet_as_witness(self):
        X, t, valid = self.source()
        for method, opts in (
            ('greedy-mixed', {}),
            ('grouped-sparse', {'ordering_mode': 'motion'}),
            ('grouped-sparse', {'ordering_mode': 'plas'}),
        ):
            with self.subTest(method=method, opts=opts):
                original = api.encode(X, t, valid, self.epsilon, method, **opts)
                selected = api.encode(
                    X, t, valid, self.epsilon, method, storage_layout='auto', **opts
                )
                self.assertLessEqual(len(selected), len(original))
                np.testing.assert_array_equal(
                    api.decode(selected).positions, api.decode(original).positions
                )

    def test_auto_grouped_keeps_old_automatic_packet_as_witness(self):
        X, t, valid = self.source()
        X, t, valid = X[:3, :6].copy(), t[:6], valid[:3, :6].copy()
        old = api.encode(X, t, valid, self.epsilon, 'auto-spatiotemporal')
        for options in ({'max_trials': 3}, {}):
            with self.subTest(options=options):
                selected = api.encode(X, t, valid, self.epsilon, 'auto-grouped', **options)
                self.assertLessEqual(len(selected), len(old))
                self.assert_record(api.decode(selected), X, t, valid)

    def test_all_invalid_singletons_constant_spans_and_raw_fallback(self):
        X, t, valid = self.source()
        cases = [(X[:3], t, np.zeros_like(valid[:3])), (X[:2, :1], t[:1], valid[:2, :1])]
        for source, times, mask in cases:
            source = np.where(mask[..., None], source, np.nan).astype(X.dtype)
            for layout in ('absolute', 'delta-shuffle', 'auto'):
                with self.subTest(shape=source.shape, layout=layout):
                    record = api.decode(
                        api.encode(
                            source,
                            times,
                            mask,
                            self.epsilon,
                            'grouped-sparse',
                            ordering_mode='plas',
                            storage_layout=layout,
                        )
                    )
                    self.assert_record(record, source, times, mask)
        # Extreme coordinates force raw fallback; grouping must not reorder the
        # raw visible-coordinate stream using polynomial-run assumptions.
        source = np.array([[[1e100, 0.0], [-1e100, 1.0]], [[5.0, 2.0], [5.0, 2.0]]])
        mask = np.ones(source.shape[:2], bool)
        times = np.array([0.0, 1.0])
        packet = api.encode(
            source, times, mask, self.epsilon, 'grouped-sparse', storage_layout='auto'
        )
        record = api.decode(packet)
        np.testing.assert_array_equal(record.positions, source)
        self.assertEqual(record.metadata['details']['format'], 'raw-fallback')

    def test_preflight_and_bounded_search_options(self):
        X, t, valid = self.source()
        with mock.patch.object(
            temporal, 'encode', side_effect=AssertionError('must preflight first')
        ):
            with self.assertRaises(MemoryError):
                api.encode(X, t, valid, self.epsilon, 'grouped-sparse', max_work_bytes=1 << 20)
        for mode, passes in (('drop', 4), ('plas', 17), ('plas', -1)):
            with self.subTest(mode=mode, passes=passes):
                # Validate options before fitting, so a raw fallback cannot
                # silently bypass the advertised hard pass limit.
                with mock.patch.object(
                    temporal, 'encode', side_effect=AssertionError('must validate options first')
                ):
                    with self.assertRaises(ValueError):
                        api.encode(
                            X,
                            t,
                            valid,
                            self.epsilon,
                            'grouped-sparse',
                            ordering_mode=mode,
                            plas_passes=passes,
                        )
        for count in (0, 7, True):
            with self.assertRaises(ValueError):
                api.encode(
                    X[:2, :2], t[:2], valid[:2, :2], self.epsilon, 'auto-grouped', max_trials=count
                )

    def test_explicit_quantization_option_and_float32_times(self):
        X, t, valid = self.source()
        t = t.astype(np.float32)
        base = api.decode(
            api.encode(X, t, valid, self.epsilon, 'greedy-mixed', quantization_ratio=0.75)
        )
        selected = api.decode(
            api.encode(
                X,
                t,
                valid,
                self.epsilon,
                'grouped-sparse',
                quantization_ratio=0.75,
                storage_layout='auto',
            )
        )
        self.assert_record(selected, X, t, valid)
        np.testing.assert_array_equal(selected.positions, base.positions)
        # Public packets require nonempty track/frame dimensions.  An empty
        # visibility set inside a nonempty packet is supported separately.
        for shape in ((0, 5, 3), (2, 0, 3)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    api.encode(np.empty(shape, np.float32), method='grouped-sparse')

    def test_repack_restores_original_run_arrays_and_does_not_mutate_source(self):
        X, t, valid = self.source()
        arrays, details = temporal.encode(X, t, valid, self.epsilon, 'greedy-mixed')
        before = {name: value.copy() for name, value in arrays.items()}
        old_details = copy.deepcopy(details)
        p = np.array([8, 2, 4, 0, 7, 5, 1, 3, 6], np.int32)
        moved, moved_details = grouped_sparse.repack(arrays, details, valid, p)
        returned, _ = grouped_sparse.repack(moved, moved_details, valid[p], np.argsort(p))
        for name, expected in before.items():
            np.testing.assert_array_equal(arrays[name], expected)
            np.testing.assert_array_equal(returned[name], expected)
        self.assertEqual(details, old_details)


if __name__ == '__main__':
    unittest.main()
