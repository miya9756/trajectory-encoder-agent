"""Compare the descending scan with the frozen ascending greedy traversal.

The reference retains the old traversal itself.  It shares the unchanged
candidate fitting/admission rules, not the new greedy implementation.
"""

import math
import types
import unittest
from unittest import mock

import numpy as np

from trajectory_codec.native import _temporal_kernels as kernels
from trajectory_codec import api

_in_family = kernels._in_family
_best_candidate = kernels._best_candidate


@kernels.njit(cache=True)
def ascending_reference(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    start,
    stop,
    mixed,
    max_span,
    out_ends,
    out_degrees,
    out_controls,
    segment_at,
    control_at,
):
    # Frozen pre-performance-round implementation, including buffer reuse.
    temporary = np.zeros((4, x.shape[1]), np.int64)
    controls = np.zeros((4, x.shape[1]), np.int64)
    saved = np.zeros((4, x.shape[1]), np.int64)
    a = start
    while a + 1 < stop:
        farthest = -1
        chosen = -1
        for b in range(a + 1, stop):
            if not _in_family(b - a, stop - start, stop - 1 - a, max_span):
                continue
            degree = _best_candidate(
                x,
                times,
                endpoints,
                origin,
                q,
                qmax,
                cast32,
                epsilon,
                a,
                b,
                mixed,
                temporary,
                controls,
            )
            if degree >= 0:
                farthest = b
                chosen = degree
                for h in range(degree + 1):
                    for d in range(x.shape[1]):
                        saved[h, d] = controls[h, d]
        if farthest < 0:
            return -1, -1
        out_ends[segment_at] = farthest
        out_degrees[segment_at] = chosen
        segment_at += 1
        for h in range(1, chosen + 1):
            for d in range(x.shape[1]):
                out_controls[control_at, d] = saved[h, d]
            control_at += 1
        a = farthest
    return segment_at, control_at


def python_function(function, **replacements):
    original = getattr(function, 'py_func', function)
    namespace = dict(original.__globals__, **replacements)
    return types.FunctionType(original.__code__, namespace, original.__name__)


def run_kernel(function, source, times, epsilon, *, mixed=True, max_span=16, q=None, qmax=2**62):
    source = np.asarray(source)
    x = np.ascontiguousarray(source, dtype=np.float64)
    origin = x[0].copy()
    q = epsilon * 0.5 / math.sqrt(x.shape[1]) if q is None else q
    endpoints = np.rint((x - origin) / q).astype(np.int64)
    # Nonzero output offsets verify that an existing prefix is untouched.
    ends = np.full(len(x) + 5, -113, np.int32)
    degrees = np.full(len(x) + 5, 239, np.uint8)
    controls = np.full((3 * len(x) + 7, x.shape[1]), 2**60, np.int64)
    result = function(
        x,
        times,
        endpoints,
        origin,
        q,
        qmax,
        source.dtype == np.float32,
        epsilon,
        0,
        len(x),
        mixed,
        max_span,
        ends,
        degrees,
        controls,
        2,
        3,
    )
    return result, ends, degrees, controls


class DescendingGreedyContracts(unittest.TestCase):
    def assert_same_run(self, source, times, epsilon, **options):
        old = run_kernel(ascending_reference, source, times, epsilon, **options)
        new = run_kernel(kernels._greedy_run, source, times, epsilon, **options)
        self.assertEqual(old[0], new[0])
        for before, after in zip(old[1:], new[1:]):
            self.assertEqual(before.dtype, after.dtype)
            self.assertEqual(before.tobytes(), after.tobytes())
        return new

    def test_identical_runs_for_dtype_clocks_family_boundaries_and_motion(self):
        rng = np.random.default_rng(62024)
        for length in (12, 64, 65, 129):
            for irregular in (False, True):
                times = (
                    np.r_[0.0, np.cumsum(rng.uniform(0.01, 0.2, length - 1))]
                    if irregular
                    else np.arange(length, dtype=np.float64)
                )
                u = times / times[-1]
                fixtures = {
                    'constant': np.full((length, 3), 1.25),
                    'linear': np.c_[u, 2 * u, -u],
                    'cubic': np.c_[u, u * u, u * u * u],
                    'corners': np.c_[u, np.abs(u - 0.31), np.maximum(u - 0.7, 0)],
                    'noise': rng.normal(0, 0.04, (length, 3)).cumsum(axis=0),
                }
                for dtype in (np.float32, np.float64):
                    for name, source in fixtures.items():
                        with self.subTest(n=length, irregular=irregular, dtype=dtype, motion=name):
                            self.assert_same_run(
                                source.astype(dtype), times, 0.002, mixed=True, max_span=16
                            )

    def test_linear_only_and_int64_controls_are_identical(self):
        times = np.array([0.0, 0.01, 0.03, 0.2, 0.7, 1.0, 1.01, 2.0])
        u = times / times[-1]
        for dtype in (np.float32, np.float64):
            self.assert_same_run(
                np.c_[u, np.sin(5 * u)].astype(dtype), times, 0.01, mixed=False, max_span=3
            )
        result = self.assert_same_run(np.c_[u * 1e6, -u * u * 3e6], times, 1e-6)
        used = result[3][3 : result[0][1]]
        self.assertGreater(int(np.abs(used).max()), np.iinfo(np.int32).max)

    def test_failed_higher_degree_fit_cannot_leak_stale_controls(self):
        # The cubic's second coordinate needs +/-4.95e18 handles, above the
        # int64 admission cap, after its first coordinate has already fitted.
        x = np.array([[0.0, 0.0], [1.0, 1.1e18], [2.0, -1.1e18], [3.0, 0.0], [4.0, 0.0]])
        times = np.arange(5, dtype=np.float64)
        endpoints = np.rint(x).astype(np.int64)
        temporary = np.full((4, 2), 2**60, np.int64)
        best = np.full((4, 2), -(2**60), np.int64)
        epsilon = 2 * math.sqrt(2)
        degree = kernels._best_candidate(
            x,
            times,
            endpoints,
            np.zeros(2),
            1.0,
            2**62,
            False,
            epsilon,
            0,
            3,
            True,
            temporary,
            best,
        )
        self.assertEqual(degree, -1)
        self.assertNotEqual(int(temporary[1, 0]), 2**60)
        degree = kernels._best_candidate(
            x,
            times,
            endpoints,
            np.zeros(2),
            1.0,
            2**62,
            False,
            epsilon,
            3,
            4,
            True,
            temporary,
            best,
        )
        self.assertEqual(degree, 1)
        np.testing.assert_array_equal(best[:2], endpoints[3:5])
        self.assert_same_run(x, times, epsilon, q=1.0)

    def test_kernel_failure_keeps_the_same_failure_status(self):
        # Exercise the kernel failure branch independently of the public
        # canonical-endpoint preflight, which normally rejects this coarse q.
        source = np.full((9, 2), 0.125)
        source[0] = 0
        old = self.assert_same_run(
            source, np.arange(9, dtype=np.float64), 0.001, mixed=False, q=1.0
        )
        self.assertEqual(old[0], (-1, -1))

    def test_same_packets_and_decoded_arrays_with_gaps_and_layouts(self):
        rng = np.random.default_rng(901)
        times = np.r_[0.0, np.cumsum(rng.uniform(0.01, 0.08, 64))]
        u = times / times[-1]
        fields = np.stack(
            [
                np.c_[u, u * u, u * u * u],
                np.c_[u, np.abs(u - 0.5), np.sin(3 * u)],
                rng.normal(0, 0.02, (65, 3)).cumsum(axis=0),
            ]
        )
        valid = np.ones(fields.shape[:2], bool)
        valid[0, 11:20] = False
        valid[1] = False
        valid[1, [0, 9, 64]] = True
        # Clone only the unchanged chunk routing. Its greedy reference is
        # explicitly replaced, so this cannot accidentally call the new scan.
        old_chunk = python_function(kernels.encode_chunk, _greedy_run=ascending_reference)
        for dtype in (np.float32, np.float64):
            source = fields.astype(dtype)
            source[~valid] = np.nan
            for method in ('greedy-linear', 'greedy-mixed'):
                for layout in ('auto', 'auto-bitplanes'):
                    with self.subTest(dtype=dtype, method=method, layout=layout):
                        new = api.encode(
                            source,
                            times,
                            valid,
                            0.003,
                            method,
                            threads=1,
                            max_span=8,
                            storage_layout=layout,
                        )
                        with mock.patch.object(kernels, 'encode_chunk', old_chunk):
                            old = api.encode(
                                source,
                                times,
                                valid,
                                0.003,
                                method,
                                threads=1,
                                max_span=8,
                                storage_layout=layout,
                            )
                        self.assertEqual(old, new)
                        a, b = api.decode(old), api.decode(new)
                        self.assertEqual(a.positions.tobytes(), b.positions.tobytes())
                        self.assertEqual(a.times.tobytes(), b.times.tobytes())
                        self.assertEqual(a.valid.tobytes(), b.valid.tobytes())

    def counted_run(self, function, source, times, epsilon, **options):
        calls = []

        def count(*args):
            result = _best_candidate(*args)
            calls.append((int(args[8]), int(args[9]), int(result)))
            return result

        result = run_kernel(
            python_function(function, _best_candidate=count), source, times, epsilon, **options
        )
        return result, calls

    def test_actual_candidate_calls_are_reduced_for_long_smooth_runs(self):
        source = np.zeros((129, 3), np.float64)
        times = np.arange(129, dtype=np.float64)
        before, old_calls = self.counted_run(ascending_reference, source, times, 0.01, max_span=4)
        after, new_calls = self.counted_run(kernels._greedy_run, source, times, 0.01, max_span=4)
        self.assertEqual(before[0], after[0])
        self.assertEqual(len(new_calls), 1)
        self.assertGreater(len(old_calls), len(new_calls))
        self.assertEqual(new_calls[0][:2], (0, 128))

    def test_actual_candidate_calls_can_equal_the_old_worst_case(self):
        times = np.arange(17, dtype=np.float64)
        source = np.tile((np.arange(17) % 2)[:, None], (1, 3)).astype(np.float64)
        before, old_calls = self.counted_run(
            ascending_reference, source, times, 0.01, mixed=False, max_span=4
        )
        after, new_calls = self.counted_run(
            kernels._greedy_run, source, times, 0.01, mixed=False, max_span=4
        )
        self.assertEqual(before[0], after[0])
        self.assertEqual(len(old_calls), len(new_calls))
        self.assertTrue(all(end == start + 1 for start, end, degree in new_calls if degree >= 0))


if __name__ == '__main__':
    unittest.main()
