"""Independent reconstruction, visibility, sharing and resource contracts."""

import copy
import unittest
from unittest import mock
import numpy as np

from trajectory_codec import container
from trajectory_codec.native import spatial_anchors as anchors
from trajectory_codec.native import hybrid_common as common


class SpatialAnchorContracts(unittest.TestCase):
    def roundtrip(self, X, times=None, valid=None, epsilon=0.03, **options):
        times = np.arange(X.shape[1], dtype=np.float64) if times is None else times
        valid = np.all(np.isfinite(X), axis=2) if valid is None else valid
        arrays, details = anchors.encode(X, times, valid, epsilon, **options)
        # Exercise nested and outer serialization instead of encoder state.
        arrays, details = container.unpack(container.pack(arrays, details))
        restored = anchors.decode(arrays, details, times, valid).astype(X.dtype)
        errors = np.hypot.reduce(
            restored[valid].astype(np.float64) - X[valid].astype(np.float64), axis=1
        )
        self.assertLessEqual(float(np.max(errors, initial=0)), epsilon)
        self.assertTrue(np.all(np.isnan(restored[~valid])))
        return arrays, details, restored

    def test_common_translation_is_shared_at_irregular_times(self):
        rng = np.random.default_rng(71)
        times = np.cumsum(rng.uniform(0.05, 0.8, 48))
        seed = rng.uniform(-30, 30, (24, 1, 3))
        motion = np.stack((np.sin(times), np.cos(times * 0.5), times * 0.07), axis=1)
        X = (seed + motion[None]).astype(np.float32)
        arrays, details, _ = self.roundtrip(
            X, times, epsilon=0.02, anchor_counts=(1,), selectors=('motion',), blend=False
        )
        # Byte selection is allowed to prefer seed-only on small blocks. A
        # forced shared-motion model must independently satisfy the same bound.
        valid = np.ones(X.shape[:2], bool)
        seed = common.seeds(X, valid)
        motion = anchors._filled_displacements(X, times, valid, seed)
        ba, bd = anchors._block(
            X,
            times,
            valid,
            0.02,
            1,
            'motion',
            False,
            seed,
            motion,
            1,
            256 << 20,
            ('delta', 'greedy-mixed'),
        )
        self.assertEqual(bd['anchors'], 1)
        self.assertGreater(len(ba['anchors']), 0)
        ra, rd = common.deserialize_component(ba['residual'])
        self.assertEqual(rd['mode'], 'zero')
        decoded = anchors._decode_block(ba, bd, times, valid, 1, 256 << 20).astype(X.dtype)
        self.assertLessEqual(
            float(np.max(np.hypot.reduce(decoded.astype(np.float64) - X, axis=2))), 0.02
        )

    def test_first_visible_alignment_is_exactly_decoder_derivable(self):
        times = np.arange(9, dtype=np.float64)
        motion = np.stack((times**2, times * 0.7), axis=1)[None]
        seeds = np.array([[13.0, -4.0], [-12.0, 9.0], [2.0, 8.0]])
        valid = np.ones((3, 9), bool)
        valid[1, :4] = False
        valid[2, :7] = False
        pairs = np.full((3, 2), 255, np.uint8)
        pairs[:, 0] = 0
        predicted = anchors._predict(seeds, motion, pairs, np.ones(3, np.float32), valid)
        for i in range(3):
            first = np.flatnonzero(valid[i])[0]
            np.testing.assert_array_equal(predicted[i, first], seeds[i])
            np.testing.assert_allclose(predicted[i], seeds[i] + motion[0] - motion[0, first])

    def test_two_motion_layers_blend_gaps_and_singletons(self):
        rng = np.random.default_rng(17)
        times = np.cumsum(rng.uniform(0.02, 0.2, 32))
        a = np.stack((times, np.sin(times)), axis=1)
        b = np.stack((np.cos(times), -times * 0.4), axis=1)
        weights = np.linspace(0, 1, 20)[:, None, None]
        X = rng.uniform(-10, 10, (20, 1, 2)) + weights * a + (1 - weights) * b
        valid = rng.random((20, 32)) > 0.12
        valid[0, :7] = False
        valid[1] = False
        valid[2] = False
        valid[2, 19] = True
        X[~valid] = np.nan
        for dtype in (np.float32, np.float64):
            self.roundtrip(
                X.astype(dtype),
                times,
                valid,
                anchor_counts=(1, 2),
                selectors=('motion',),
                blend=True,
            )

    def test_all_invalid_and_extreme_explicit_raw_paths(self):
        self.roundtrip(
            np.full((3, 8, 2), np.nan, np.float32), anchor_counts=(1,), selectors=('motion',)
        )
        X = np.array([[[1e300, 0], [-1e300, 1e300], [1e300, -1e300]]], np.float64)
        _, _, decoded = self.roundtrip(X, epsilon=1e-300, anchor_counts=(1,), selectors=('motion',))
        np.testing.assert_array_equal(decoded, X)
        finite = np.array([[[0.0, 0.0], [1e6, -2e6], [3e6, 0.0]]], np.float64)
        _, details, _ = self.roundtrip(
            finite,
            epsilon=1e-300,
            anchor_counts=(1,),
            selectors=('motion',),
            include_seed_only=False,
        )
        self.assertEqual(details['stats']['anchor_raw_vectors'], 3)

    def test_seed_quantization_is_part_of_actual_predictor(self):
        rng = np.random.default_rng(88)
        X = np.broadcast_to(rng.uniform(-4, 4, (9, 1, 2)), (9, 12, 2)).copy().astype(np.float32)
        for ratio in (0.0, 1.0, 1.8):
            arrays, details, _ = self.roundtrip(X, anchor_counts=(), seed_quantization_ratio=ratio)
            _, blobs = common.unpack_blocks(arrays, details)
            ba, bd = common.deserialize_component(blobs[0])
            sa, sd = common.deserialize_component(ba['seed_blob'])
            self.assertEqual(sd['quantized'], bool(ratio))
            ra, rd = common.deserialize_component(ba['residual'])
            self.assertEqual(rd['mode'], 'zero')
            self.assertEqual(bd['anchors'], 0)
        _, details, _ = self.roundtrip(
            X, anchor_counts=(1,), selectors=('motion',), include_seed_only=False
        )
        self.assertTrue(all(key.startswith('k1-') for key in details['stats']['selected']))

    def test_independent_blocks_and_parallel_packet_identity(self):
        times = np.arange(16, dtype=np.float64)
        X = np.stack(
            [np.stack((times * 0.3 + i, np.sin(times * 0.3) + i * 0.1), axis=1) for i in range(11)]
        ).astype(np.float32)
        valid = np.ones(X.shape[:2], bool)
        a, d, _ = self.roundtrip(
            X, times, valid, block_size=4, anchor_counts=(1,), selectors=('spatial',), threads=1
        )
        b, e, _ = self.roundtrip(
            X, times, valid, block_size=4, anchor_counts=(1,), selectors=('spatial',), threads=2
        )
        self.assertEqual(container.pack(a, d), container.pack(b, e))
        self.assertEqual(len(d['stats']['selected']) > 0, True)

    def test_malformed_mapping_is_rejected(self):
        X = np.stack(
            [np.stack((np.arange(16) + i, np.sin(np.arange(16)) + i), axis=1) for i in range(8)]
        ).astype(np.float32)
        arrays, details, _ = self.roundtrip(
            X, anchor_counts=(1,), selectors=('motion',), blend=False
        )
        _, blobs = common.unpack_blocks(arrays, details)
        ba, bd = common.deserialize_component(blobs[0])
        malformed = {name: array.copy() for name, array in ba.items()}
        malformed['pairs'][0, 0] = 254
        with self.assertRaises(ValueError):
            anchors._decode_block(
                malformed, bd, np.arange(16, dtype=np.float64), np.ones((8, 16), bool), 1, 256 << 20
            )

    def test_wrong_nested_seed_shape_is_rejected_before_float_expansion(self):
        from trajectory_codec.native import affine_field, spatial_basis

        seed_blob = np.frombuffer(
            common.serialize_component(
                {'values': np.zeros((2, 2), np.float32)},
                dict(v=1, shape=[2, 2], dtype='<f4', quantized=False),
            ),
            np.uint8,
        )
        arrays = {'seed_blob': seed_blob}
        times, valid = np.arange(4, dtype=np.float64), np.ones((1, 4), bool)
        cases = (
            (anchors._decode_block, dict(v=1, model='local-anchor-motion', shape=[1, 4, 2])),
            (affine_field._model_predict, dict(shape=[1, 4, 2], degree=-1)),
            (spatial_basis._decode_model, dict(shape=[1, 4, 2], rank=0)),
        )
        for decoder, details in cases:
            with self.subTest(decoder=decoder.__module__):
                with mock.patch.object(
                    common, 'decode_seeds', side_effect=AssertionError('Seed expansion ran')
                ) as decode:
                    with self.assertRaises(ValueError):
                        decoder(arrays, details, times, valid, 1, 256 << 20)
                    decode.assert_not_called()

    def test_tiny_block_header_budget_rejects_before_fitting_or_unpacking(self):
        from trajectory_codec.native import affine_field

        X = np.zeros((256, 1, 2), np.float32)
        valid = np.ones((256, 1), bool)
        times = np.zeros(1, np.float64)
        for backend in (anchors, affine_field):
            with self.subTest(backend=backend.__name__):
                fitting = '_block' if backend is anchors else '_candidate'
                with mock.patch.object(
                    backend, fitting, side_effect=AssertionError('Fitting started')
                ) as fit:
                    with self.assertRaises(MemoryError):
                        backend.encode(X, times, valid, 0.1, block_size=1, max_work_bytes=10 << 20)
                    fit.assert_not_called()
                method = 'spatial-anchors' if backend is anchors else 'affine-field'
                arrays, details = common.pack_blocks(
                    [b''] * 256, np.arange(256, dtype=np.int32), X.shape, method, block_size=1
                )
                with mock.patch.object(
                    common, 'unpack_blocks', side_effect=AssertionError('Unpacking started')
                ) as unpack:
                    with self.assertRaises(MemoryError):
                        backend.decode(arrays, details, times, valid, max_work_bytes=10 << 20)
                    unpack.assert_not_called()

    def test_bounded_search_and_workspace_inputs(self):
        X = np.zeros((2, 8, 2), np.float32)
        valid = np.ones((2, 8), bool)
        for options in (
            dict(block_size=257),
            dict(anchor_counts=(9,)),
            dict(anchor_counts=(1, 2, 3, 4, 5)),
            dict(selectors=('unknown',)),
            dict(threads=9),
            dict(blend='auto'),
            dict(seed_quantization_ratio=2.0),
        ):
            with self.assertRaises(ValueError):
                anchors.encode(X, np.arange(8), valid, 0.1, **options)
        real_isfinite = np.isfinite

        def reject_full_source_validation(values, *args, **kwargs):
            if np.shape(values) == X.shape:
                self.fail('Full-source finite validation ran before budget rejection')
            return real_isfinite(values, *args, **kwargs)

        with mock.patch.object(anchors.np, 'isfinite', side_effect=reject_full_source_validation):
            with self.assertRaises(MemoryError):
                anchors.encode(X, np.arange(8), valid, 0.1, max_work_bytes=1024)
        with self.assertRaises(TypeError):
            anchors.encode(X, np.arange(8), valid, 0.1, unexpected=1)


if __name__ == '__main__':
    unittest.main()
