"""Independent sample-time contracts and finite-family DP checks."""

import copy
import itertools
import unittest
import numpy as np

from trajectory_codec.native import temporal
from trajectory_codec.native import _temporal_kernels as k


class TemporalContracts(unittest.TestCase):
    def roundtrip(self, x, times=None, valid=None, epsilon=0.015, method="dp-mixed", **options):
        if times is None:
            times = np.arange(x.shape[1], dtype=np.float64)
        if valid is None:
            valid = np.all(np.isfinite(x), axis=2)
        arrays, details = temporal.encode(x, times, valid, epsilon, method, **options)
        restored = temporal.decode(arrays, details, times, valid).astype(x.dtype)
        errors = np.linalg.norm(
            restored[valid].astype(np.float64) - x[valid].astype(np.float64), axis=1
        )
        self.assertTrue(np.all(np.isnan(restored[~valid])))
        self.assertLessEqual(float(errors.max(initial=0)), epsilon)
        return arrays, details, restored

    def test_all_methods_on_irregular_polynomial_and_stops(self):
        rng = np.random.default_rng(20261101)
        times = np.r_[0, np.cumsum(rng.uniform(0.01, 0.2, 23))]
        u = times / times[-1]
        x = np.stack((u, u * u, u * u * u), axis=1)[None].astype(np.float64)
        stopped = x.copy()
        stopped[:, 5:10] = stopped[:, 5:6]
        for method, dtype, source in itertools.product(
            temporal.METHODS, (np.float32, np.float64), (x, stopped)
        ):
            with self.subTest(method=method, dtype=dtype, stopped=source is stopped):
                self.roundtrip(source.astype(dtype), times, method=method, epsilon=0.002)

    def test_exact_cubic_compresses_one_span_in_actual_time(self):
        times = np.array([0, 0.001, 0.05, 0.1, 0.9, 1, 1.01, 2.0])
        x = np.stack((times, times**2, times**3), axis=1)[None]
        a, _, _ = self.roundtrip(x, times, epsilon=1e-4)
        self.assertEqual(a["degrees"].tolist(), [3])

    def test_stationary_gaps_singletons_and_all_invalid(self):
        x = np.full((4, 20, 3), 12.5, np.float32)
        valid = np.ones((4, 20), bool)
        valid[0] = False
        valid[1, 2:18] = False
        valid[2] = False
        valid[2, [1, 7, 19]] = True
        x[~valid] = np.nan
        for method in temporal.METHODS:
            a, d, _ = self.roundtrip(x, valid=valid, method=method)
            self.assertEqual(a["degrees"].tolist(), [0, 0, 0])
            self.assertEqual(len(a["controls"]), 6)
            self.assertEqual(len(a["run_segments"]), 7)
            self.assertEqual(d["format"], "polynomial-runs")

    def test_actual_quantized_controls_and_source_dtype(self):
        rng = np.random.default_rng(41)
        x = (10_000 + rng.normal(0, 0.005, (6, 16, 3)).cumsum(axis=1)).astype(np.float32)
        for method in temporal.METHODS:
            a, _, _ = self.roundtrip(x, epsilon=0.001, method=method)
            self.assertIn(a["controls"].dtype, (np.dtype("int32"), np.dtype("int64")))

    def test_int64_and_raw_fallback_are_explicit(self):
        x = np.array([[[0.0, 0.0], [1e6, -2e6], [3e6, 0.0]]])
        a, d, _ = self.roundtrip(x, epsilon=1e-6)
        self.assertEqual(a["controls"].dtype, np.dtype("int64"))
        self.assertEqual(d["format"], "polynomial-runs")
        a, d, y = self.roundtrip(x, epsilon=1e-300)
        self.assertEqual(d["format"], "raw-fallback")
        np.testing.assert_array_equal(x, y)

    def test_no_valid_samples_and_empty_dimensions(self):
        for shape in ((2, 5, 2), (0, 5, 3), (2, 0, 3)):
            x = np.full(shape, np.nan, np.float32)
            a, _, y = self.roundtrip(x)
            self.assertEqual(y.shape, shape)
            self.assertEqual(len(a["controls"]), 0)

    def test_parallel_chunking_is_byte_identical(self):
        if not k.NUMBA_AVAILABLE:
            self.skipTest("Numba unavailable")
        import numba

        rng = np.random.default_rng(2041)
        x = rng.normal(size=(13, 24, 3)).cumsum(axis=1).astype(np.float32)
        valid = rng.random(x.shape[:2]) > 0.15
        x[~valid] = np.nan
        times = np.cumsum(rng.uniform(0.1, 2, 24))
        for method in temporal.METHODS:
            a, d, _ = self.roundtrip(
                x, times, valid, epsilon=0.2, method=method, threads=1, chunk_tracks=3
            )
            b, e, _ = self.roundtrip(
                x,
                times,
                valid,
                epsilon=0.2,
                method=method,
                threads=min(8, numba.config.NUMBA_NUM_THREADS),
                chunk_tracks=11,
            )
            self.assertEqual(d, e)
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assertEqual(a[key].dtype, b[key].dtype)
                self.assertEqual(a[key].tobytes(), b[key].tobytes())

    def test_dp_cost_agrees_with_exhaustive_paths(self):
        # Exhaustively enumerate all partitions rather than another DP.
        rng = np.random.default_rng(102)
        for trial in range(4):
            x = rng.normal(size=(1, 7, 2)).cumsum(axis=1)
            times = np.cumsum(rng.uniform(0.1, 1, 7))
            valid = np.ones((1, 7), bool)
            for method in ("dp-linear", "dp-mixed", "dp-count"):
                a, details, _ = self.roundtrip(x, times, valid, epsilon=0.8, method=method)
                q = details["q"]
                origin = np.array(details["origin"])
                endpoints = np.rint((x[0] - origin) / q).astype(np.int64)
                candidates = {}
                for start in range(6):
                    for end in range(start + 1, 7):
                        degree = k._best_candidate(
                            x[0],
                            times,
                            endpoints,
                            origin,
                            q,
                            np.iinfo(np.int32).max,
                            False,
                            0.8,
                            start,
                            end,
                            method != "dp-linear",
                            np.zeros((4, 2), np.int64),
                            np.zeros((4, 2), np.int64),
                        )
                        if degree >= 0:
                            candidates[start, end] = 5 + degree * 2 * 4
                possible = []
                for cuts in itertools.product((False, True), repeat=5):
                    path = [0] + [i + 1 for i, flag in enumerate(cuts) if flag] + [6]
                    if all((i, j) in candidates for i, j in zip(path, path[1:])):
                        cost = sum(candidates[i, j] for i, j in zip(path, path[1:]))
                        spans = len(path) - 1
                        possible.append((spans, cost) if method == "dp-count" else (cost, spans))
                actual_bytes = a["ends"].nbytes + a["degrees"].nbytes + a["controls"].nbytes - 2 * 4
                actual_spans = len(a["ends"])
                actual = (
                    (actual_spans, actual_bytes)
                    if method == "dp-count"
                    else (actual_bytes, actual_spans)
                )
                self.assertEqual(actual, min(possible))

    def test_dp_payload_dominates_its_greedy_witness(self):
        rng = np.random.default_rng(62)
        x = rng.normal(size=(3, 88, 3)).cumsum(axis=1).astype(np.float32)
        for mixed in (False, True):
            dp, _, _ = self.roundtrip(
                x, epsilon=0.7, max_span=4, method="dp-mixed" if mixed else "dp-linear"
            )
            greedy, _, _ = self.roundtrip(
                x, epsilon=0.7, max_span=4, method="greedy-mixed" if mixed else "greedy-linear"
            )
            self.assertLessEqual(
                sum(v.nbytes for v in dp.values()), sum(v.nbytes for v in greedy.values())
            )

    def test_invalid_inputs_rejected(self):
        x = np.zeros((1, 4, 3), np.float32)
        v = np.ones((1, 4), bool)
        for times in (np.array([0, 0, 1, 2]), np.array([0, 1, np.nan, 3]), np.arange(3)):
            with self.assertRaises(ValueError):
                temporal.encode(x, times, v, 0.1)
        for epsilon in (-1, 0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                temporal.encode(x, np.arange(4), v, epsilon)
        with self.assertRaises(ValueError):
            temporal.encode(x.astype(np.int32), np.arange(4), v, 0.1)
        with self.assertRaises(ValueError):
            temporal.encode(x, np.arange(4), v, 0.1, method="unknown")
        with self.assertRaises(TypeError):
            temporal.encode(x, np.arange(4), v, 0.1, misspelled=True)

    def test_corrupt_payloads_rejected(self):
        x = np.arange(24, dtype=np.float32).reshape(1, 8, 3)
        times = np.arange(8, dtype=np.float64)
        valid = np.ones((1, 8), bool)
        a, d, _ = self.roundtrip(x)
        corruptions = []
        b = copy.deepcopy(a)
        b["degrees"][0] = 4
        corruptions.append((b, d))
        b = copy.deepcopy(a)
        b["ends"][0] = 100
        corruptions.append((b, d))
        b = copy.deepcopy(a)
        b["controls"] = b["controls"][:, :2]
        corruptions.append((b, d))
        b = copy.deepcopy(a)
        b["run_controls"][-1] -= 1
        corruptions.append((b, d))
        e = dict(d, q=0)
        corruptions.append((a, e))
        e = dict(d, v=2)
        corruptions.append((a, e))
        e = dict(d, shape=[1, 7, 3])
        corruptions.append((a, e))
        for b, e in corruptions:
            with self.assertRaises(ValueError):
                temporal.decode(b, e, times, valid)

    def test_explicit_resource_caps_reject_oversize_calls(self):
        x = np.zeros((4, 24, 3), np.float32)
        t = np.arange(24, dtype=np.float64)
        v = np.ones((4, 24), bool)
        for options in (
            {"threads": 9},
            {"chunk_tracks": 4097},
            {"max_work_bytes": 1000},
            {"max_candidate_evaluations": 100},
            {"max_sample_evaluations": 100},
            {"max_run_samples": 20},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    temporal.encode(x, t, v, 0.1, **options)
        a, d = temporal.encode(x, t, v, 0.1)
        with self.assertRaises(ValueError):
            temporal.decode(a, d, t, v, max_work_bytes=1000)

    def test_run_offset_int64_overflow_cannot_reach_unchecked_kernel(self):
        # Every wrapped np.diff is nonnegative, despite malicious interior
        # offsets lying outside the actual payload.  Check absolute ranges.
        x = np.zeros((4, 2, 2), np.float32)
        t = np.arange(2, dtype=np.float64)
        v = np.ones((4, 2), bool)
        a, d = temporal.encode(x, t, v, 0.1)
        for key in ("run_segments", "run_controls"):
            b = copy.deepcopy(a)
            last = int(b[key][-1])
            b[key] = np.array([0, np.iinfo(np.int64).max, -2, -1, last], np.int64)
            self.assertTrue(np.all(np.diff(b[key]) >= 0))
            with self.assertRaises(ValueError):
                temporal.decode(b, d, t, v)


if __name__ == "__main__":
    unittest.main()
