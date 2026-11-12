"""Coarse-control model, serialized-predictor and bounded-decoder contracts."""

import copy
import unittest
from unittest import mock

import numpy as np

from trajectory_codec.native import control_field as codec, hybrid_common as common, temporal


def bilinear(n=100, frames=32, dims=3, dtype=np.float32):
    rng = np.random.default_rng(1721)
    t = np.cumsum(rng.uniform(0.02, 0.08, frames))
    u = (t - t[0]) / (t[-1] - t[0])
    seed = rng.uniform(-1, 1, (n, dims))
    if dims == 3:
        seed[:, 1] = 0.0
        f = seed[:, 0] * seed[:, 2]
        displacement = np.stack([0.2 * u, 2 * u * u, 0.4 * u**3], axis=1)
    else:
        f = seed[:, 0] * seed[:, 1]
        displacement = np.stack([2 * u * u, 0.4 * u**3], axis=1)
    x = seed[:, None] + f[:, None, None] * displacement
    return x.astype(dtype), t, np.ones((n, frames), bool)


class ControlFieldContracts(unittest.TestCase):
    def roundtrip(self, x, times, valid, eps=0.01, **options):
        a, d = codec.encode(x, times, valid, eps, **options)
        encoded = common.serialize_component(a, d)
        a, d = common.deserialize_component(encoded)
        y = codec.decode(a, d, times, valid).astype(x.dtype)
        error = np.hypot.reduce(y[valid].astype(float) - x[valid].astype(float), axis=1)
        self.assertLessEqual(float(error.max(initial=0)), eps)
        self.assertTrue(np.isnan(y[~valid]).all())
        return a, d, y

    def blocks(self, a, d):
        _, blobs = common.unpack_blocks(a, d)
        return [common.deserialize_component(b) for b in blobs]

    def test_planar_nonlinear_deformation_uses_four_shared_controls(self):
        x, t, v = bilinear()
        a, d, _ = self.roundtrip(x, t, v, seed_quantization_ratio=0)
        self.assertEqual(d["stats"]["selected"]["lattice"], 1)
        model, desc = self.blocks(a, d)[0]
        self.assertEqual(desc["controls"], 4)
        self.assertEqual(desc["active_axes"], [0, 2])
        curves, cd = common.deserialize_component(model["control_blob"])
        self.assertEqual(cd["shape"], [4, len(t), 3])
        self.assertEqual(cd["format"], "polynomial-runs")
        self.assertEqual(d["stats"]["model_trials"], 2)
        self.assertLess(common.score(a, d), x.nbytes / 4)

    def test_partition_of_unity_and_exact_degenerate_axis_policy(self):
        for seed, expected in [
            (np.zeros((5, 3)), 1),
            (np.c_[np.arange(5), np.zeros((5, 2))], 2),
            (np.c_[np.arange(5), np.arange(5) ** 2, np.zeros(5)], 4),
        ]:
            seed = seed.astype(float)
            mag, low, span, axes = codec._normalization(seed)
            w = codec._weights(seed, mag, low, span, axes)
            self.assertEqual(w.shape, (5, expected))
            self.assertTrue(np.all(w >= 0))
            np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-15)

    def test_lattice_is_more_than_an_affine_seed_predictor(self):
        x, t, v = bilinear(n=80, frames=9, dtype=np.float64)
        seed = x[:, 0]
        mag, low, span, axes = codec._normalization(seed)
        w = codec._weights(seed, mag, low, span, axes)
        control = codec._fit_controls(x, v, seed, w)
        model = seed[:, None] + np.einsum("mk,ktd->mtd", w, control)
        self.assertLess(np.abs(model - x).max(), 1e-11)
        affine = np.c_[np.ones(len(seed)), seed]
        fit = (
            affine
            @ np.linalg.lstsq(affine, (x - seed[:, None]).reshape(len(seed), -1), rcond=1e-8)[0]
        )
        self.assertGreater(np.abs(fit.reshape(x.shape) + seed[:, None] - x).max(), 0.1)

    def test_float_types_2d_3d_nonuniform_time_births_gaps_and_singletons(self):
        rng = np.random.default_rng(2029)
        for dtype in (np.float32, np.float64):
            for dims in (2, 3):
                with self.subTest(dtype=dtype, dims=dims):
                    x, t, v = bilinear(n=17, frames=19, dims=dims, dtype=dtype)
                    v &= rng.random(v.shape) > 0.15
                    v[::3, :6] = False
                    v[0] = False
                    v[1] = False
                    v[1, 9] = True
                    x[~v] = np.nan
                    a, d, _ = self.roundtrip(x, t, v, eps=0.003, block_size=9)
                    order, _ = common.unpack_blocks(a, d)
                    for k, (model, desc) in enumerate(self.blocks(a, d)):
                        ids = order[k * 9 : (k + 1) * 9]
                        predictor = codec._model_predict(model, desc, t, v[ids], 1, 256 << 20)
                        sa, sd = common.deserialize_component(model["seed_blob"])
                        decoded_seed = common.decode_seeds(sa, sd)
                        good = np.flatnonzero(v[ids].any(axis=1))
                        first = np.argmax(v[ids][good], axis=1)
                        np.testing.assert_array_equal(predictor[good, first], decoded_seed[good])

    def test_corrections_reference_serialized_control_curves(self):
        x, t, v = bilinear(n=20, frames=17, dtype=np.float64)
        sa, sd, seed = common.encode_seeds(x, v, 0.00001, 0.0)
        mag, low, span, axes = codec._normalization(seed)
        weights = codec._weights(seed, mag, low, span, axes)
        controls = codec._fit_controls(x, v, seed, weights)
        # Intentionally coarsen the control model. The residual must repair
        # its actually decoded values rather than the pre-serialization fit.
        ca, cd = temporal.encode(
            controls,
            t,
            np.ones(controls.shape[:2], bool),
            0.15,
            method="greedy-mixed",
            quantization_ratio=1.0,
        )
        model = dict(
            seed_blob=np.frombuffer(common.serialize_component(sa, sd), np.uint8),
            magnitude=mag,
            low=low,
            span=span,
            control_blob=np.frombuffer(common.serialize_component(ca, cd), np.uint8),
        )
        details = dict(
            v=1,
            model="bbox-lattice-motion",
            mode="lattice",
            controls=4,
            active_axes=axes,
            shape=list(x.shape),
        )
        pred = codec._model_predict(model, details, t, v, 1, 256 << 20)
        self.assertGreater(np.hypot.reduce(pred - x, axis=2).max(), 0.00001 * 100)
        _, blob, _ = codec._candidate(x, t, v, 0.00001, model, details, 1, 256 << 20, ("delta",))
        a, d = common.deserialize_component(blob)
        y = codec._decode_block(a, d, t, v, 1, 256 << 20)
        self.assertLessEqual(np.hypot.reduce(y - x, axis=2).max(), 0.00001)

    def test_stationary_and_empty_visibility_choose_seed_witness(self):
        x = np.broadcast_to(np.arange(18, dtype=float).reshape(6, 1, 3), (6, 12, 3)).copy()
        v = np.ones((6, 12), bool)
        v[0] = False
        x[~v] = np.nan
        _, d, _ = self.roundtrip(x, np.arange(12.0), v, seed_quantization_ratio=0)
        self.assertEqual(d["stats"]["selected"]["seed"], 1)
        self.assertEqual(d["stats"]["active_tracks"], 0)
        v[:] = False
        x[:] = np.nan
        self.roundtrip(x, np.arange(12.0), v)

    def test_unsafe_extreme_displacements_use_raw_original_corrections(self):
        x = np.zeros((4, 7, 3), np.float64)
        x[0] = 1e308
        x[1] = -1e308
        x[2, ::2] = 1e308
        x[2, 1::2] = -1e308
        v = np.ones(x.shape[:2], bool)
        v[3] = False
        x[~v] = np.nan
        with np.errstate(all="ignore"):
            a, d, y = self.roundtrip(x, np.arange(7.0), v, eps=1e-9)
        np.testing.assert_array_equal(y[v], x[v])
        self.assertGreater(d["stats"]["model_failures"], 0)
        model, _ = self.blocks(a, d)[0]
        _, rd = common.deserialize_component(model["residual_blob"])
        self.assertEqual(rd["mode"], "raw")

    def test_invalid_inputs_and_resource_limits_precede_fitting(self):
        x, t, v = bilinear(n=7, frames=9)
        for options in (
            {"threads": True},
            {"threads": 9},
            {"block_size": 257},
            {"block_size": False},
            {"model_factor": 0},
            {"model_factor": True},
            {"model_factor": float("nan")},
            {"seed_quantization_ratio": 2.0},
            {"max_work_bytes": 1 << 20},
        ):
            with self.subTest(options=options), mock.patch.object(
                codec, "_fit_controls", side_effect=AssertionError("must not fit")
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    codec.encode(x, t, v, 0.01, **options)
        with self.assertRaises(ValueError):
            codec.encode(x, t[::-1], v, 0.01)
        with self.assertRaises(ValueError):
            codec.encode(x, t, v.astype(np.uint8), 0.01)
        with self.assertRaises(ValueError):
            codec.encode(x.astype(np.float16), t, v, 0.01)
        with self.assertRaises(TypeError):
            codec.encode(x, t, v, 0.01, unknown_option=1)

    def test_one_and_eight_threads_have_identical_records(self):
        x, t, v = bilinear(n=13, frames=15)
        a, d = codec.encode(x, t, v, 0.005, threads=1)
        b, e = codec.encode(x, t, v, 0.005, threads=8)
        self.assertEqual(common.serialize_component(a, d), common.serialize_component(b, e))

    def test_malformed_model_controls_axes_bounds_and_nested_streams_rejected(self):
        x, t, v = bilinear()
        a, d, _ = self.roundtrip(x, t, v, seed_quantization_ratio=0)
        model, desc = self.blocks(a, d)[0]
        for name in ("control_count", "axes", "bounds", "nan", "missing", "truncated"):
            with self.subTest(name=name):
                b, e = copy.deepcopy(model), copy.deepcopy(desc)
                if name == "control_count":
                    e["controls"] = 99
                elif name == "axes":
                    e["active_axes"] = [0, 1, 2]
                elif name == "bounds":
                    b["span"][0] *= 2
                elif name == "nan":
                    b["low"][0] = np.nan
                elif name == "missing":
                    del b["magnitude"]
                else:
                    b["control_blob"] = b["control_blob"][:-4]
                with self.assertRaises(ValueError):
                    codec._decode_block(b, e, t, v, 1, 256 << 20)
        e = copy.deepcopy(d)
        e["shape"] = [10000000, 4096, 3]
        with mock.patch.object(
            common, "unpack_blocks", side_effect=AssertionError("must not allocate")
        ):
            with self.assertRaises(MemoryError):
                codec.decode(a, e, t, v)
        e = copy.deepcopy(d)
        e["shape"][1] = 4097
        with self.assertRaises(ValueError):
            codec.decode(a, e, t, v)

    def test_packet_partition_and_order_preserve_every_original_identity(self):
        x, t, v = bilinear(n=37, frames=14)
        a, d, _ = self.roundtrip(x, t, v, block_size=12)
        self.assertEqual(d["stats"]["model_trials"], 8)
        np.testing.assert_array_equal(np.sort(a["order"]), np.arange(len(x)))
        broken = copy.deepcopy(a)
        broken["order"][0] = broken["order"][1]
        with self.assertRaises(ValueError):
            codec.decode(broken, d, t, v)


if __name__ == "__main__":
    unittest.main()
