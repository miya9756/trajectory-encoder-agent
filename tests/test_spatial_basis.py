"""Serialized-predictor and bounded local-SVD codec contracts."""

import copy
import unittest
from unittest import mock
import numpy as np

from trajectory_codec.native import spatial_basis as codec, hybrid_common as common, temporal


def coherent(M=128, T=96, D=3, dtype=np.float32):
    rng = np.random.default_rng(721)
    t = np.linspace(0, 1, T)
    seed = rng.normal(size=(M, D))
    weights = rng.uniform(-1, 1, (M, 2))
    basis = np.stack(
        (np.c_[np.sin(5 * t), np.cos(3 * t) - 1, t * t], np.c_[t, np.sin(7 * t), np.cos(8 * t) - 1])
    )[:, :, :D]
    X = seed[:, None] + np.einsum("mk,ktd->mtd", weights, basis)
    return X.astype(dtype), t, np.ones((M, T), bool)


class SpatialBasisContracts(unittest.TestCase):
    def roundtrip(self, X, times, valid, epsilon=0.02, **options):
        a, d = codec.encode(X, times, valid, epsilon, **options)
        blob = common.serialize_component(a, d)
        arrays, details = common.deserialize_component(blob)
        restored = codec.decode(arrays, details, times, valid).astype(X.dtype)
        error = np.hypot.reduce(restored[valid].astype(float) - X[valid].astype(float), axis=1)
        self.assertLessEqual(float(error.max(initial=0)), epsilon)
        self.assertTrue(np.all(np.isnan(restored[~valid])))
        return a, d, restored

    def block_records(self, arrays, details):
        _, blocks = common.unpack_blocks(arrays, details)
        return [common.deserialize_component(block) for block in blocks]

    def test_coherent_rank_two_compresses_temporal_basis_and_omits_residuals(self):
        X, t, v = coherent()
        a, d, _ = self.roundtrip(X, t, v)
        self.assertLess(common.score(a, d), X.nbytes / 10)
        records = self.block_records(a, d)
        self.assertEqual(len(records), 1)
        model, config = records[0]
        self.assertGreater(config["rank"], 0)
        self.assertLessEqual(config["rank"], 4)
        residual, residual_config = common.deserialize_component(model["residual_blob"])
        self.assertEqual(residual_config["mode"], "zero")
        self.assertEqual(residual_config["zero_tracks"], len(X))
        self.assertEqual(d["stats"]["zero_tracks"], len(X))
        self.assertEqual(d["stats"]["active_tracks"], 0)
        self.assertEqual(d["stats"]["shared_basis_curves"], config["rank"])
        basis, basis_config = common.deserialize_component(model["basis_blob"])
        self.assertEqual(basis_config["format"], "polynomial-runs")
        self.assertNotIn("raw_coordinates", basis)

    def test_correlated_field_with_sparse_independent_noise(self):
        X, t, v = coherent(T=64)
        rng = np.random.default_rng(981)
        X[:4] += rng.normal(0, 0.08, X[:4].shape).astype(X.dtype)
        a, d, _ = self.roundtrip(X, t, v, ranks=(1, 2))
        model, _ = self.block_records(a, d)[0]
        _, residual = common.deserialize_component(model["residual_blob"])
        self.assertGreater(residual["active_tracks"], 0)
        self.assertLess(residual["active_tracks"], len(X))

    def test_first_visibility_alignment_irregular_times_and_gaps(self):
        X, _, v = coherent(M=29, T=31, D=2, dtype=np.float64)
        rng = np.random.default_rng(191)
        t = np.cumsum(rng.uniform(0.01, 0.3, X.shape[1]))
        v &= rng.random(v.shape) > 0.2
        for i in range(len(X)):
            v[i, : i % 9] = False
        v[0] = False
        v[1] = False
        v[1, 17] = True
        X[~v] = np.nan
        a, d, _ = self.roundtrip(X, t, v, epsilon=0.005)
        order, blocks = common.unpack_blocks(a, d)
        for index, blob in enumerate(blocks):
            ids = order[index * 128 : (index + 1) * 128]
            model, config = common.deserialize_component(blob)
            predictor = codec._decode_model(model, config, t, v[ids], 1, 256 << 20)
            good = np.flatnonzero(v[ids].any(axis=1))
            first = np.argmax(v[ids][good], axis=1)
            sa, sd = common.deserialize_component(model["seed_blob"])
            np.testing.assert_array_equal(predictor[good, first], common.decode_seeds(sa, sd)[good])

    def test_residual_uses_quantized_weights_and_decoded_basis(self):
        # Weight rounding alone is far larger than epsilon, so residuals formed
        # against unquantized model parameters would fail this final audit.
        M, T, D = 9, 24, 2
        t = np.linspace(0, 1, T)
        weights = np.linspace(-0.912345, 0.923456, M)[:, None]
        basis = np.c_[10000 * t * t, 7000 * np.sin(2 * t)][None]
        seed = np.c_[np.arange(M), np.arange(M) * 0.1].astype(np.float64)
        X = seed[:, None] + np.einsum("mk,ktd->mtd", weights, basis)
        valid = np.ones((M, T), bool)
        eps = 0.0002
        b, bd = temporal.encode(
            basis,
            t,
            np.ones((1, T), bool),
            eps * 0.25,
            method="greedy-mixed",
            quantization_ratio=1.0,
        )
        model = {
            "seed": seed,
            "weights": codec._serialize_weights(weights, "int16"),
            "basis_blob": np.frombuffer(common.serialize_component(b, bd), np.uint8),
        }
        details = dict(v=1, kind="local-basis", shape=list(X.shape), rank=1, weight_mode="int16")
        raw_predictor = codec._decode_model(model, details, t, valid, 1, 256 << 20)
        self.assertGreater(np.hypot.reduce(raw_predictor - X, axis=2).max(), eps * 100)
        _, blob = codec._candidate(
            X, t, valid, eps, model, details, 1, 256 << 20, ("delta", "greedy-mixed")
        )
        arrays, config = common.deserialize_component(blob)
        restored = codec._decode_block(arrays, config, t, valid, 1, 256 << 20)
        self.assertLessEqual(np.hypot.reduce(restored - X, axis=2).max(), eps)

    def test_discontinuous_object_motion_and_independent_tracks(self):
        rng = np.random.default_rng(582)
        X, t, v = coherent(M=67, T=25)
        X[::2, 12:] += np.array([4.0, -2.0, 1.0], np.float32)
        X[1::3] += rng.normal(0, 0.2, X[1::3].shape).astype(np.float32)
        self.roundtrip(X, t, v, epsilon=0.01, block_size=32)

    def test_extremes_stationary_and_empty_visibility(self):
        X = np.zeros((5, 8, 3), np.float64)
        X[0, :, :] = 1e308
        X[1, ::2] = -1e308
        X[1, 1::2] = 1e308
        X[2, :, :] = -1e308
        valid = np.ones((5, 8), bool)
        valid[3] = False
        valid[4] = False
        valid[4, 5] = True
        X[~valid] = np.nan
        _, d, _ = self.roundtrip(X, np.arange(8.0), valid, epsilon=1e-10)
        self.assertGreater(d["stats"]["svd_failures"], 0)

    def test_one_svd_per_block_and_bounded_trial_grid(self):
        X, t, v = coherent(M=51, T=12)
        with mock.patch.object(codec, "svd", wraps=codec.svd) as spy:
            _, d, _ = self.roundtrip(
                X,
                t,
                v,
                block_size=20,
                ranks=(1, 2),
                weight_modes=("int16", "float32"),
                model_error_factors=(0.25, 0.5),
            )
        self.assertEqual(spy.call_count, 3)
        self.assertEqual(d["stats"]["svd_attempts"], 3)
        self.assertEqual(d["stats"]["model_trials"], 24)
        self.assertEqual(d["stats"]["fallback_trials"], 3)

    def test_one_and_eight_threads_produce_identical_packets(self):
        X, t, v = coherent(M=15, T=24, D=2)
        a, d = codec.encode(X, t, v, 0.01, threads=1)
        b, e = codec.encode(X, t, v, 0.01, threads=8)
        self.assertEqual(common.serialize_component(a, d), common.serialize_component(b, e))

    def test_resource_and_option_guards_precede_svd(self):
        X, t, v = coherent(M=8, T=12)
        for options in (
            {"max_work_bytes": 1 << 20},
            {"block_size": 257},
            {"threads": 9},
            {"ranks": (9,)},
            {"weight_modes": ("float16",)},
            {"model_error_factors": (1.0,)},
            {"seed_quantization_ratio": 1.9},
            {
                "ranks": (1, 2, 4, 8),
                "weight_modes": ("int16", "float32"),
                "model_error_factors": (0.25, 0.5),
            },
        ):
            with self.subTest(options=options), mock.patch.object(
                codec, "svd", side_effect=AssertionError("must not fit")
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    codec.encode(X, t, v, 0.01, **options)

    def test_corrupt_model_controls_weights_and_block_layout_rejected(self):
        X, t, v = coherent()
        a, d = codec.encode(X, t, v, 0.02)
        model, config = self.block_records(a, d)[0]
        for change in ("weights", "rank", "basis_blob"):
            b, e = copy.deepcopy(model), copy.deepcopy(config)
            if change == "weights":
                b["weights"] = np.zeros((len(X), 9), np.int16)
            elif change == "rank":
                e["rank"] = 9
            else:
                b["basis_blob"] = b["basis_blob"][:-4]
            with self.assertRaises(ValueError):
                codec._decode_block(b, e, t, v, 1, 256 << 20)
        b = copy.deepcopy(a)
        b["offsets"][1] = np.iinfo(np.int64).max
        with self.assertRaises(ValueError):
            codec.decode(b, d, t, v)


if __name__ == "__main__":
    unittest.main()
