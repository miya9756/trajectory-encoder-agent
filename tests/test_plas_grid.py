"""Properties of the bounded full-grid CPU PLAS port, without video encoding."""

import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_codec.video import plas_grid as P


class PlasGridTests(unittest.TestCase):
    def assert_mapping(self, mapping, n, side):
        self.assertEqual(mapping.dtype, np.dtype('int32'))
        self.assertEqual(mapping.shape, (side * side,))
        self.assertTrue(np.array_equal(np.sort(mapping[mapping >= 0]), np.arange(n)))
        self.assertEqual(int((mapping == -1).sum()), side * side - n)
        self.assertFalse(np.any(mapping < -1))

    def test_exact_assignment_handles_non_self_inverse_cycle(self):
        source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        target = source[[1, 2, 0, 3]]
        best = P._assign_four(source[None], target[None])[0]
        self.assertTrue(np.array_equal(best, [1, 2, 0, 3]))
        self.assertEqual(float(np.square(source[best] - target).sum()), 0.0)

    def test_exact_assignments_match_exhaustive_reference(self):
        rng = np.random.default_rng(83)
        source = rng.normal(size=(7, 4, 3))
        target = rng.normal(size=(7, 4, 3))
        choices = P._assign_four(source, target)
        for s, t, choice in zip(source, target, choices):
            cost = float(np.square(s[choice] - t).sum())
            best = min(
                float(np.square(s[list(p)] - t).sum()) for p in itertools.permutations(range(4))
            )
            self.assertAlmostEqual(cost, best, places=13)

    def test_constant_descriptors_preserve_rows_and_mark_only_padding(self):
        mapping, stats = P.grid_order(
            np.ones((19, 3), np.float32), 16, max_work_bytes=8 << 20, wall_seconds=10
        )
        self.assert_mapping(mapping, 19, 16)
        self.assertTrue(np.array_equal(mapping[:19], np.arange(19)))
        self.assertTrue(stats['constant_descriptors'])
        self.assertEqual(stats['assignment_passes'], 0)
        self.assertEqual(stats['dropped_tracks'], 0)

    def test_full_grid_padded_order_is_deterministic_and_source_unchanged(self):
        values = np.random.default_rng(107).normal(size=(197, 3)).astype(np.float32)
        original = values.copy()
        a, stats = P.grid_order(values, 16, max_work_bytes=8 << 20, wall_seconds=10)
        b, repeated = P.grid_order(values, 16, max_work_bytes=8 << 20, wall_seconds=10)
        self.assert_mapping(a, len(values), 16)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(values, original))
        self.assertLessEqual(stats['final_energy'], stats['initial_energy'])
        self.assertLessEqual(stats['final_energy'], stats['identity_energy'])
        self.assertEqual(stats['algorithm'], 'plas-numpy-cpu-v1')
        self.assertFalse(stats['upstream_gpu_implementation'])
        self.assertTrue(stats['bounded_convergence'])
        self.assertEqual(stats, repeated)
        self.assertEqual(stats['completed_radii'], len(P._radii(16)))
        self.assertLessEqual(stats['assignment_passes'], stats['completed_radii'] * 4 * 12)
        json.dumps(stats, allow_nan=False)

    def test_shifted_nondividing_blocks_keep_every_row(self):
        values = np.random.default_rng(55).normal(size=(517, 3))
        mapping, stats = P.grid_order(values, 32, max_work_bytes=8 << 20, wall_seconds=15)
        self.assert_mapping(mapping, len(values), 32)
        self.assertTrue(any(32 % level['block_size'] for level in stats['levels']))
        self.assertGreater(stats['four_point_assignments'], 0)
        self.assertLessEqual(stats['final_energy'], stats['identity_energy'])

    def test_common_normalization_handles_extreme_finite_coordinates(self):
        values = np.array(
            [[np.finfo(np.float64).max, 0.0, 0.0], [-np.finfo(np.float64).max, 1.0, 1.0]]
        )
        mapping, stats = P.grid_order(values, 16, max_work_bytes=8 << 20, wall_seconds=10)
        self.assert_mapping(mapping, 2, 16)
        self.assertTrue(np.isfinite(stats['final_energy']))

    def test_nonfinite_wrong_dtype_shape_and_dimensions_reject(self):
        for values in (
            np.zeros((3, 2)),
            np.zeros((0, 3)),
            np.zeros((8193, 3)),
            np.zeros((3, 3), np.int32),
            np.array([[np.nan, 0.0, 0.0]]),
            np.array([[np.inf, 0.0, 0.0]]),
            [[0.0, 0.0, 0.0]],
        ):
            with self.subTest(shape=getattr(values, 'shape', None)):
                with self.assertRaises(ValueError):
                    P.grid_order(values, 16)
        for side in (True, 0, 15, 17, 129, 16.0):
            with self.subTest(side=side):
                with self.assertRaises(ValueError):
                    P.grid_order(np.zeros((3, 3)), side)
        with self.assertRaises(ValueError):
            P.grid_order(np.zeros((257, 3)), 16)

    def test_budget_preflight_precedes_descriptor_numeric_processing(self):
        class ShapeOnly:
            shape = (8192, 3)

            def __array__(self, *args, **kwargs):
                raise AssertionError('Preflight must fail first')

        with self.assertRaises(MemoryError):
            P.grid_order(ShapeOnly(), 128, max_work_bytes=1 << 20)
        need = P.workspace_bound((8192, 3), 128)
        self.assertLess(need, 32 << 20)

    def test_deadline_failure_is_explicit_not_a_partial_permutation(self):
        with patch.object(P.time, 'monotonic', side_effect=[0.0, 2.0]):
            with self.assertRaises(TimeoutError):
                P.grid_order(np.zeros((3, 3)), 16, wall_seconds=1)
        for wall in (0.0, float('nan'), float('inf'), True, 121.0):
            with self.subTest(wall=wall):
                with self.assertRaises(ValueError):
                    P.grid_order(np.zeros((3, 3)), 16, wall_seconds=wall)

    def test_module_discovery_does_not_import_numerical_libraries(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            'import sys;sys.path.insert(0,'
            + repr(str(root))
            + ');import trajectory_codec.video.plas_grid;'
            'assert not any(n.split(".")[0] in {"numpy","scipy","torch","kornia"} for n in sys.modules)'
        )
        subprocess.run([sys.executable, '-S', '-c', code], check=True, timeout=5)

    def test_upstream_license_is_exact_pinned_copy(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            hashlib.sha256((root / 'LICENSES/PLAS-Apache-2.0.txt').read_bytes()).hexdigest(),
            '1f5ca94e6d2bd298c1b44c4af5ae826a843081f1bce13704aea22065d637526c',
        )
        notice = (root / 'LICENSES/PLAS-NOTICE.md').read_text()
        self.assertIn(P.UPSTREAM_COMMIT, notice)
        self.assertIn(P.UPSTREAM_CORE_SHA256, notice)


if __name__ == '__main__':
    unittest.main()
