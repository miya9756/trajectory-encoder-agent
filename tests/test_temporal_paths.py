"""K-best additive paths, common native decoding and bounded catalogue work."""

from __future__ import annotations
import gc
import itertools
import unittest
import weakref
from unittest import mock
import numpy as np
from trajectory_codec.native import temporal, temporal_paths as paths


def fixture(dtype=np.float32, dimensions=3):
    times = np.array([0.0, 0.02, 0.07, 0.13, 0.2, 0.33, 0.5, 0.62, 0.77, 0.9, 1.0], np.float64)
    x = np.empty((3, len(times), dimensions), dtype)
    for row in range(3):
        for axis in range(dimensions):
            x[row, :, axis] = (
                row * 0.37
                + times * (axis + 1) * 0.18
                + 0.09 * np.sin(times * (row + 3) * (axis + 1))
            )
    valid = np.ones(x.shape[:2], bool)
    valid[0, 3:5] = False
    valid[1] = False
    valid[1, 7] = True
    x[~valid] = np.nan
    return x, times, valid


def reconstruct(states, rank):
    end = len(states) - 1
    at = rank
    answer = []
    while end:
        _, _, start, old_rank = states[end][at]
        answer.append((start, end))
        end = start
        at = old_rank
    return tuple(reversed(answer))


class TemporalPathContracts(unittest.TestCase):
    def test_k_best_dag_costs_match_exhaustive_tiny_partitions(self):
        n = 7
        degrees = np.full((n, n), -1, np.int8)
        for a in range(n):
            for b in range(a + 1, n):
                degrees[a, b] = [0, 1, 2, 3][(a * 3 + b) % 4] if b == a + 1 or (a + b) % 3 else -1
        all_paths = []
        for switches in itertools.product((False, True), repeat=n - 2):
            nodes = [0] + [i + 1 for i, keep in enumerate(switches) if keep] + [n - 1]
            arcs = tuple(zip(nodes[:-1], nodes[1:]))
            if all(degrees[a, b] >= 0 for a, b in arcs):
                all_paths.append(
                    (sum(5 + int(degrees[a, b]) * 3 * 4 for a, b in arcs), len(arcs), arcs)
                )
        for k in (1, 3, 8, 16):
            states = paths._k_best(degrees, 3, 4, k, lambda: None)
            wanted = sorted((cost, count) for cost, count, _ in all_paths)[:k]
            self.assertEqual([(r[0], r[1]) for r in states[-1]], wanted)
            actual = [reconstruct(states, i) for i in range(len(states[-1]))]
            self.assertEqual(len(actual), len(set(actual)))
            for score, arcs in zip(states[-1], actual):
                self.assertIn((score[0], score[1], arcs), all_paths)

    def test_rank_zero_reproduces_native_byte_dp_including_stable_ties(self):
        for dtype in (np.float32, np.float64):
            for dimensions in (2, 3):
                for mixed in (False, True):
                    x, clock, valid = fixture(dtype, dimensions)
                    eps = 0.008
                    catalogue = paths.build_catalogue(x, clock, valid, eps, k_paths=8, mixed=mixed)
                    arrays, _ = catalogue.payload()
                    reference, details = temporal.encode(
                        x,
                        clock,
                        valid,
                        eps,
                        method='dp-mixed' if mixed else 'dp-linear',
                        quantization_ratio=0.5,
                        threads=1,
                    )
                    with self.subTest(dtype=dtype, dimensions=dimensions, mixed=mixed):
                        self.assertEqual(catalogue.q, details['q'])
                        self.assertEqual(catalogue.origin.tolist(), details['origin'])
                        for name in reference:
                            np.testing.assert_array_equal(arrays[name], reference[name])

    def test_every_rank_sweep_decodes_original_samples_without_bridging_gaps(self):
        x, clock, valid = fixture()
        eps = 0.008
        catalogue = paths.build_catalogue(x, clock, valid, eps, k_paths=8)
        saw_alternative = False
        for rank in range(8):
            ranks = [min(rank, len(run.paths) - 1) for run in catalogue.runs]
            saw_alternative |= any(ranks)
            arrays, details = catalogue.payload(ranks)
            decoded = temporal.decode(arrays, details, clock, valid).astype(x.dtype)
            errors = np.linalg.norm(
                decoded[valid].astype(np.float64) - x[valid].astype(np.float64), axis=1
            )
            self.assertLessEqual(float(errors.max()), eps)
            self.assertTrue(np.isnan(decoded[~valid]).all())
        self.assertTrue(saw_alternative)
        self.assertEqual(
            [(r.track, r.start, r.stop) for r in catalogue.runs],
            [(0, 0, 3), (0, 5, 11), (1, 7, 8), (2, 0, 11)],
        )

    def test_singletons_stationary_and_all_invalid_keep_native_payload(self):
        x = np.ones((2, 9, 3), np.float32)
        clock = np.arange(9, dtype=np.float64)
        valid = np.ones((2, 9), bool)
        for mask in (valid, np.zeros_like(valid)):
            catalogue = paths.build_catalogue(x, clock, mask, 0.01, k_paths=16)
            arrays, _ = catalogue.payload()
            reference, _ = temporal.encode(
                x, clock, mask, 0.01, method='dp-mixed', quantization_ratio=0.5
            )
            for name in reference:
                np.testing.assert_array_equal(arrays[name], reference[name])
            if np.any(mask):
                self.assertEqual(catalogue.runs[0].paths[0].segment_count, 1)
                self.assertEqual(catalogue.runs[0].paths[0].additive_bytes, 5)
            else:
                self.assertEqual(catalogue.runs, ())

    def test_payload_does_not_mutate_or_retain_dense_source_arrays(self):
        x, clock, valid = fixture()
        refs = [weakref.ref(a) for a in (x, clock, valid)]
        catalogue = paths.build_catalogue(x, clock, valid, 0.008)
        first, _ = catalogue.payload()
        before = first['controls'].copy()
        first['controls'][:] = 0
        later, _ = catalogue.payload()
        np.testing.assert_array_equal(later['controls'], before)
        del x, clock, valid
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_candidate_sample_memory_and_run_caps_precede_fitting(self):
        x, clock, valid = fixture()
        with mock.patch.object(
            paths, '_admitted_arcs', side_effect=AssertionError('allocated/fitted before cap')
        ):
            for options, error in (
                (dict(max_candidate_evaluations=1), ValueError),
                (dict(max_sample_evaluations=1), ValueError),
                (dict(max_work_bytes=1 << 20), MemoryError),
            ):
                with self.subTest(options=options), self.assertRaises(error):
                    paths.build_catalogue(x, clock, valid, 0.008, **options)
            long = np.zeros((1, 65, 3), np.float32)
            with self.assertRaisesRegex(ValueError, '64'):
                paths.build_catalogue(
                    long, np.arange(65, dtype=np.float64), np.ones((1, 65), bool), 0.01
                )
            many = np.zeros((1, 515, 3), np.float32)
            mask = np.zeros((1, 515), bool)
            mask[:, ::2] = True
            with self.assertRaisesRegex(ValueError, '256'):
                paths.build_catalogue(many, np.arange(515, dtype=np.float64), mask, 0.01)

    def test_invalid_controls_and_rank_requests_fail_explicitly(self):
        x, clock, valid = fixture()
        for opts in (
            dict(k_paths=True),
            dict(k_paths=17),
            dict(mixed=1),
            dict(wall_seconds=float('nan')),
            dict(quantization_ratio=True),
        ):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                paths.build_catalogue(x, clock, valid, 0.008, **opts)
        catalogue = paths.build_catalogue(x, clock, valid, 0.008)
        for ranks in (
            [0],
            [-1] * len(catalogue.runs),
            [True] * len(catalogue.runs),
            [99] * len(catalogue.runs),
        ):
            with self.assertRaises(ValueError):
                catalogue.payload(ranks)
        bad = x.copy()
        bad[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite'):
            paths.build_catalogue(bad, clock, valid, 0.008)
        with self.assertRaisesRegex(ValueError, 'clock'):
            paths.build_catalogue(x, clock.astype(np.float32), valid, 0.008)

    def test_wall_expiry_is_not_a_partial_catalogue(self):
        x, clock, valid = fixture()
        with mock.patch.object(paths.time, 'monotonic', side_effect=[0.0, 2.0]):
            with self.assertRaises(TimeoutError):
                paths.build_catalogue(x, clock, valid, 0.008, wall_seconds=1.0)


if __name__ == '__main__':
    unittest.main()
