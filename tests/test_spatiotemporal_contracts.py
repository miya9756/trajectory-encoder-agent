"""Independent composed-error, serialized-layout, and automatic-selector checks."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import api, container
from trajectory_codec.native import hybrid_common as common
from trajectory_codec.native import affine_field


class ComposedResidualContracts(unittest.TestCase):
    def fixture(self):
        times = np.array([0.0, 0.1, 0.4, 0.9, 1.5, 2.5, 4.0, 7.0])
        X = np.zeros((4, len(times), 3), np.float32)
        X[:, :, 0] = np.arange(4)[:, None] + times
        X[:, :, 1] = 1 + times**2
        X[:, :, 2] = 2 - times
        valid = np.ones(X.shape[:2], bool)
        valid[0] = False
        valid[1] = False
        valid[1, 3] = True
        valid[2, 2:5] = False
        return X, times, valid

    def roundtrip(self, X, times, valid, predictor, epsilon):
        arrays, details = common.encode_residual(
            X, predictor, times, valid, epsilon, methods=('delta',)
        )
        # The real nested serializer converts dtypes/order before reconstruction.
        blob = common.serialize_component(arrays, details)
        restored_arrays, restored_details = common.deserialize_component(
            np.frombuffer(blob, np.uint8)
        )
        output = common.decode_residual(
            restored_arrays, restored_details, predictor, times, valid
        ).astype(X.dtype)
        measured = api.audit(X, output, valid, epsilon)
        self.assertTrue(measured['passed'], measured)
        self.assertTrue(np.isnan(output[~valid]).all())
        return arrays, details, output

    def test_quantized_predictor_error_is_corrected_before_source_cast(self):
        X, times, valid = self.fixture()
        X = (X + np.float32(1e7)).astype(np.float32)
        predictor = X.astype(np.float64) + 0.6
        self.assertGreater(api.audit(X, predictor.astype(X.dtype), valid, 0.1)['max_error'], 0.1)
        self.roundtrip(X, times, valid, predictor, 0.1)

    def test_nonfinite_predictor_uses_original_values_not_raw_residual(self):
        X, times, valid = self.fixture()
        predictor = np.full(X.shape, np.nan, np.float64)
        _, details, output = self.roundtrip(X, times, valid, predictor, 0.01)
        self.assertEqual(details['mode'], 'raw')
        np.testing.assert_array_equal(output[valid], X[valid])

    def test_overflowing_residual_uses_exact_original_fallback(self):
        X = np.full((2, 4, 2), 1e308, np.float64)
        valid = np.ones((2, 4), bool)
        times = np.arange(4, dtype=np.float64)
        predictor = np.full(X.shape, -1e308, np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            _, details, output = self.roundtrip(X, times, valid, predictor, 1.0)
        self.assertEqual(details['mode'], 'raw')
        np.testing.assert_array_equal(output, X)

    def test_zero_residual_preserves_missing_tracks_and_isolated_samples(self):
        X, times, valid = self.fixture()
        _, details, output = self.roundtrip(X, times, valid, X.astype(np.float64), 0.001)
        self.assertEqual(details['mode'], 'zero')
        self.assertEqual(details['zero_tracks'], 3)
        np.testing.assert_array_equal(output[valid], X[valid])


class HybridLayoutAndSelectionContracts(unittest.TestCase):
    def test_block_order_and_offset_tampering_rejected(self):
        arrays, details = common.pack_blocks(
            [b'a', b'b'], np.arange(4, dtype=np.int32), [4, 8, 2], 'affine-field', block_size=2
        )
        variants = []
        damaged = dict(arrays)
        damaged['order'] = np.array([0, 1, 1, 3], np.int32)
        variants.append(damaged)
        damaged = dict(arrays)
        damaged['offsets'] = np.array([0, 2, 1], np.int64)
        variants.append(damaged)
        damaged = dict(arrays)
        damaged['offsets'] = np.array([0, 1, 200], np.int64)
        variants.append(damaged)
        for damaged in variants:
            with self.subTest(damaged=damaged), self.assertRaisesRegex(
                ValueError, 'Malformed spatial block'
            ):
                common.unpack_blocks(damaged, details)

    def test_huge_forged_shape_rejected_before_output_allocation(self):
        details = dict(v=1, shape=[2**40, 8, 3], method='affine-field', block_size=128)
        with mock.patch.object(
            affine_field.np, 'full', side_effect=AssertionError('allocated before guard')
        ):
            with self.assertRaises(MemoryError):
                affine_field.decode(
                    {},
                    details,
                    np.arange(8, dtype=np.float64),
                    np.ones((1, 8), bool),
                    max_work_bytes=1 << 20,
                )

    def test_seed_shape_tampering_rejected_before_float_conversion(self):
        details = dict(v=1, shape=[2**35, 3], dtype='<f4', quantized=False)
        with self.assertRaisesRegex(ValueError, 'Malformed seed model array'):
            common.decode_seeds(dict(values=np.zeros((2, 3), np.float32)), details)

    def test_auto_returns_actual_minimum_packet_and_audits_every_trial(self):
        rng = np.random.default_rng(913)
        times = np.array([0.0, 0.1, 0.4, 0.9, 1.5, 2.5, 4.0, 7.0])
        X = rng.normal(size=(6, 8, 2)).astype(np.float32)
        valid = np.ones(X.shape[:2], bool)
        valid[0] = False
        valid[1, 2:5] = False
        candidates = ('delta', 'field-predict')
        packets = [api.encode(X, times, valid, 0.03, method, threads=1) for method in candidates]
        with mock.patch.object(api, 'audit', wraps=api.audit) as checked:
            selected = api.encode(
                X,
                times,
                valid,
                0.03,
                'auto-spatiotemporal',
                threads=1,
                verify=False,
                candidates=candidates,
                candidate_options={},
            )
        self.assertEqual(checked.call_count, 2)
        self.assertEqual(selected, min(packets, key=len))
        self.assertIn(container.packet_info(selected)['metadata']['method'], candidates)
        self.assertNotEqual(
            container.packet_info(selected)['metadata']['method'], 'auto-spatiotemporal'
        )

    def test_auto_recursion_and_excessive_workers_fail_before_dispatch(self):
        X = np.zeros((2, 8, 2), np.float32)
        with self.assertRaisesRegex(ValueError, 'candidate profile'):
            api.encode(
                X, epsilon=0.1, method='auto-spatiotemporal', candidates=('auto-spatiotemporal',)
            )
        with self.assertRaisesRegex(ValueError, 'threads'):
            api.encode(X, epsilon=0.1, method='auto-spatiotemporal', threads=9)


if __name__ == '__main__':
    unittest.main()
