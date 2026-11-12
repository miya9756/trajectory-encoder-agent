"""Coverage and resource contracts for the bounded spatial ordering hints."""

import unittest
from unittest import mock

import numpy as np

from trajectory_codec.native import hybrid_common, ordering


class TrajectoryOrdering(unittest.TestCase):
    def source(self, tracks=37, frames=13, dims=3):
        rng = np.random.default_rng(28)
        X = rng.normal(size=(tracks, frames, dims)).cumsum(axis=1)
        valid = rng.random((tracks, frames)) > 0.2
        if tracks:
            valid[0] = False
        X[~valid] = np.nan
        return X, np.arange(frames, dtype=float) ** 1.4, valid

    def full_permutation(self, p, tracks):
        self.assertEqual(p.dtype, np.dtype('int32'))
        np.testing.assert_array_equal(np.sort(p), np.arange(tracks))

    def test_deterministic_fixed_permutation_preserves_odd_tail_and_gaps(self):
        for count in (0, 1, 3, 17, 37, 257):
            X, times, valid = self.source(count)
            for mode in ('morton', 'motion', 'plas'):
                with self.subTest(count=count, mode=mode):
                    p, stats = ordering.order(X, times, valid, mode, tile_size=16, passes=3)
                    q, other = ordering.order(X, times, valid, mode, tile_size=16, passes=3)
                    self.full_permutation(p, count)
                    np.testing.assert_array_equal(p, q)
                    self.assertEqual(stats, other)
                    self.assertEqual(stats['kept_tracks'], count)
                    self.assertEqual(stats['dropped_tracks'], 0)
                    np.testing.assert_array_equal(X[p][np.argsort(p)], X)
                    if mode == 'plas':
                        self.assertLessEqual(
                            stats['grid_energy_after'], stats['grid_energy_before']
                        )
                        self.assertLessEqual(
                            stats['assignments_evaluated'],
                            stats['tiles'] * stats['tile_capacity'] // 4 * 3,
                        )

    def test_exact_complexity_buckets_no_hidden_drop(self):
        X, t, v = self.source(37)
        complexity = np.array([0, 3, 1, 9, 3, 2, 9] * 6, dtype=np.uint64)[:37]
        for mode in ('morton', 'motion', 'plas'):
            p, stats = ordering.order(X, t, v, mode, complexity, tile_size=25)
            self.full_permutation(p, len(X))
            self.assertTrue(np.all(complexity[p][1:] >= complexity[p][:-1]))
            self.assertEqual(
                stats['complexity_histogram'],
                [
                    dict(complexity=int(c), count=int((complexity == c).sum()))
                    for c in np.unique(complexity)
                ],
            )
            self.assertEqual(stats['dropped_tracks'], 0)

    def test_all_invalid_and_extreme_finite_are_safe(self):
        X = np.full((11, 7, 2), np.nan)
        v = np.zeros((11, 7), bool)
        t = np.arange(7, dtype=float)
        for mode in ('morton', 'motion', 'plas'):
            p, stats = ordering.order(X, t, v, mode)
            self.full_permutation(p, len(X))
            self.assertEqual(stats['nonempty_tracks'], 0)
        limit = np.finfo(np.float64).max
        X[:, :, 0] = limit
        X[:, ::2, 0] = -limit
        X[:, :, 1] = np.linspace(-0.5, 0.5, 7) * limit
        v[:] = True
        t = np.linspace(-0.5, 0.5, 7) * limit
        with np.errstate(all='raise'):
            for mode in ('morton', 'motion', 'plas'):
                p, stats = ordering.order(X, t, v, mode)
                self.full_permutation(p, len(X))
                self.assertTrue(np.isfinite(stats['grid_energy_after']))

    def test_morton_baseline_matches_existing_for_ordinary_valid_input(self):
        X, t, v = self.source()
        p, _ = ordering.order(X, t, v, mode='morton')
        np.testing.assert_array_equal(p, hybrid_common.spatial_order(X, v))

    def test_nonsquare_tile_and_zero_pass_budget(self):
        X, t, v = self.source(43)
        motion, _ = ordering.order(X, t, v, mode='motion')
        plas, stats = ordering.order(X, t, v, mode='plas', tile_size=10, passes=0)
        np.testing.assert_array_equal(plas, motion)
        self.assertEqual(stats['tile_capacity'], 9)
        self.assertEqual(stats['assignments_evaluated'], 0)
        self.assertEqual(stats['tiles'], 5)
        self.assertEqual(stats['padded_grid_slots'], 2)

    def test_maximum_tile_and_single_frame(self):
        X, t, v = self.source(256, frames=1, dims=2)
        p, stats = ordering.order(X, t, v, mode='plas', passes=ordering.MAX_PASSES)
        self.full_permutation(p, len(X))
        self.assertEqual(stats['tiles'], 1)
        self.assertEqual(stats['padded_grid_slots'], 0)
        self.assertEqual(stats['assignments_evaluated'], 64 * ordering.MAX_PASSES)
        self.assertEqual(stats['descriptor_samples'], [0, 0, 0, 0])
        self.assertLessEqual(stats['grid_energy_after'], stats['grid_energy_before'])

    def test_invalid_arguments_and_visible_nonfinite(self):
        X, t, v = self.source()
        for kw in (
            dict(mode='upstream-plas'),
            dict(tile_size=257),
            dict(tile_size=0),
            dict(tile_size=True),
            dict(passes=17),
            dict(passes=-1),
            dict(passes=True),
            dict(complexity=np.zeros(len(X), float)),
            dict(complexity=np.full(len(X), -1)),
            dict(complexity=[1]),
            dict(max_work_bytes=True),
        ):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    ordering.order(X, t, v, **kw)
        bad = X.copy()
        bad[1, 1] = np.inf
        visible = v.copy()
        visible[1, 1] = True
        with self.assertRaisesRegex(ValueError, 'visible position'):
            ordering.order(bad, t, visible)
        with self.assertRaises(ValueError):
            ordering.order(X, t[::-1], v)

    def test_budget_preflight_before_descriptor_allocation(self):
        X, t, v = self.source()
        with mock.patch.object(
            ordering, '_descriptors', side_effect=AssertionError('must not allocate')
        ):
            with self.assertRaisesRegex(MemoryError, 'workspace budget'):
                ordering.order(X, t, v, max_work_bytes=1 << 20)
        # Estimate has a fixed tile allowance plus linear metadata, not MxM.
        small = ordering.workspace_bound((1000, 12, 3))
        middle = ordering.workspace_bound((2000, 12, 3))
        large = ordering.workspace_bound((3000, 12, 3))
        self.assertEqual(large - middle, middle - small)
        self.assertEqual(ordering.workspace_bound((3000, 1000, 3)) - large, (1000 - 12) * 48)


if __name__ == '__main__':
    unittest.main()
