"""Lazy CUDA integration contracts; default tests require no Torch or GPU."""

import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_codec.video import plas_cuda as P
from trajectory_common.reference_runtime import ReferenceRuntime


def _fake_run(runtime, command, directory, budget, file_limit):
    source, output, receipt_path = map(Path, command[2:5])
    side, rows, gpu_bytes = map(int, command[5:])
    source_values = np.load(source, allow_pickle=False)
    assert source_values.dtype == np.float32
    assert source_values.shape == (side * side, 3)
    assert np.isfinite(source_values).all()
    assert file_limit == 1 << 20
    mapping = np.arange(side * side, dtype=np.int32)[::-1].copy()
    mapping[mapping >= rows] = -1
    np.save(output, mapping, allow_pickle=False)
    receipt = dict(
        schema=1,
        algorithm=P.ALGORITHM,
        status='ok',
        upstream_core_sha256=P.UPSTREAM_CORE_SHA256,
        seed=P.SEED,
        rows=rows,
        side=side,
        gpu_memory_bytes=gpu_bytes,
        cuda_device_index=0,
        cuda_device_name='mock CUDA device',
        gpu_peak_allocated_bytes=1 << 20,
        gpu_peak_reserved_bytes=2 << 20,
        sorted_parameters_match_map=True,
        identity_energy=8.0,
        initial_energy=9.0,
        final_energy=2.0,
        sort_seconds=0.25,
    )
    receipt_path.write_text(json.dumps(receipt))
    budget.commands.append(command)
    budget.child_limits.append(dict(known=True, actual={'mock': True}))
    return 0.5


class PlasCudaTests(unittest.TestCase):
    def run_fake(self, values=None, **kwargs):
        if values is None:
            values = np.random.default_rng(31).normal(size=(197, 3)).astype(np.float32)
        with patch.object(ReferenceRuntime, 'run', _fake_run), patch.object(
            P.resource, 'getrlimit', return_value=(-1, -1)
        ):
            return P.grid_order(values, 16, max_work_bytes=8 << 20, wall_seconds=10, **kwargs)

    def test_lazy_discovery_imports_no_numeric_or_cuda_packages(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            'import sys;sys.path.insert(0,'
            + repr(str(root))
            + ');import trajectory_codec.video.plas_cuda;'
            'assert not any(n.split(".")[0] in {"numpy","scipy","torch","kornia","plas"} for n in sys.modules)'
        )
        subprocess.run([sys.executable, '-S', '-c', code], timeout=5, check=True)

    def test_explicit_external_python_full_grid_padding_and_provenance(self):
        source = np.random.default_rng(33).normal(size=(197, 3)).astype(np.float32)
        original = source.copy()
        mapping, stats = self.run_fake(source, python_executable=sys.executable)
        self.assertEqual(mapping.dtype, np.dtype('int32'))
        self.assertEqual(mapping.shape, (256,))
        self.assertTrue(np.array_equal(np.sort(mapping[mapping >= 0]), np.arange(197)))
        self.assertTrue(np.all(mapping[:59] == -1))
        self.assertTrue(np.array_equal(source, original))
        self.assertEqual(stats['algorithm'], 'plas-upstream-cuda-v1')
        self.assertTrue(stats['upstream_gpu_implementation'])
        self.assertFalse(stats['bounded_convergence'])
        self.assertEqual(stats['dropped_tracks'], 0)
        self.assertEqual(stats['diagnostics']['child_address_space_bytes'], 8 << 30)
        self.assertEqual(stats['diagnostics']['helper']['gpu_peak_reserved_bytes'], 2 << 20)
        self.assertEqual(len(stats['diagnostics']['python_sha256']), 64)
        self.assertEqual(len(stats['diagnostics']['helper_sha256']), 64)
        self.assertIn('context/driver', stats['gpu_budget_scope'])
        json.dumps(stats, allow_nan=False)

    def test_extreme_finite_descriptor_normalization_stays_float32_finite(self):
        values = np.array(
            [[np.finfo(np.float64).max, 0.0, 0.0], [-np.finfo(np.float64).max, 1.0, 1.0]]
        )
        mapping, _ = self.run_fake(values)
        self.assertTrue(np.array_equal(np.sort(mapping[mapping >= 0]), [0, 1]))

    def test_shape_and_workspace_preflight_precede_array_conversion(self):
        class ShapeOnly:
            shape = (8192, 3)

            def __array__(self, *args, **kwargs):
                raise AssertionError('Must fail preflight')

        with self.assertRaises(MemoryError):
            P.grid_order(ShapeOnly(), 128, max_work_bytes=1 << 20)
        for side in (True, 0, 15, 17, 129, 16.0):
            with self.subTest(side=side), self.assertRaises(ValueError):
                P.grid_order(np.zeros((3, 3)), side)
        for work in (0, True, 257 << 20):
            with self.subTest(work=work), self.assertRaises(ValueError):
                P.grid_order(np.zeros((3, 3)), 16, max_work_bytes=work)

    def test_invalid_descriptors_and_budgets_do_not_launch_helper(self):
        with patch.object(ReferenceRuntime, 'run') as run, patch.object(
            P.resource, 'getrlimit', return_value=(-1, -1)
        ):
            for values in (
                np.zeros((3, 3), np.int32),
                np.array([[np.nan, 0.0, 0.0]]),
                np.array([[np.inf, 0.0, 0.0]]),
                [[0.0, 0.0, 0.0]],
            ):
                with self.subTest(values=type(values)), self.assertRaises(ValueError):
                    P.grid_order(values, 16)
            for gpu in (True, 0, 513 << 20, float(512 << 20)):
                with self.subTest(gpu=gpu), self.assertRaises(ValueError):
                    P.grid_order(np.zeros((3, 3)), 16, gpu_memory_bytes=gpu)
            for wall in (0, True, 121, float('inf'), float('nan')):
                with self.subTest(wall=wall), self.assertRaises(ValueError):
                    P.grid_order(np.zeros((3, 3)), 16, wall_seconds=wall)
            run.assert_not_called()

    def test_insufficient_inherited_hard_address_space_fails_before_launch(self):
        with patch.object(P.resource, 'getrlimit', return_value=(768 << 20, 768 << 20)):
            with patch.object(ReferenceRuntime, 'run') as run, self.assertRaisesRegex(
                MemoryError, 'parent hard AS'
            ):
                P.grid_order(np.zeros((3, 3)), 16)
            run.assert_not_called()

    def test_no_cuda_is_explicit_and_does_not_fallback(self):
        def unavailable(runtime, command, directory, budget, file_limit):
            Path(command[4]).write_text(
                json.dumps(
                    dict(
                        schema=1,
                        algorithm=P.ALGORITHM,
                        status='unavailable',
                        error_type='UnavailableError',
                        reason='CUDA unavailable (mock)',
                    )
                )
            )
            budget.child_limits.append(dict(known=True))
            raise RuntimeError('bounded child failed')

        with patch.object(ReferenceRuntime, 'run', unavailable), patch.object(
            P.resource, 'getrlimit', return_value=(-1, -1)
        ):
            with self.assertRaisesRegex(P.CudaUnavailableError, 'CUDA unavailable') as raised:
                P.grid_order(np.zeros((3, 3)), 16, wall_seconds=10)
        self.assertEqual(raised.exception.details['status'], 'unavailable')
        self.assertTrue(raised.exception.details['child_limits'][0]['known'])

    def test_malformed_permutation_or_gpu_telemetry_is_rejected(self):
        for corruption in ('duplicate', 'padding', 'dtype', 'peak', 'sha', 'parameters'):

            def corrupt(runtime, command, directory, budget, file_limit):
                elapsed = _fake_run(runtime, command, directory, budget, file_limit)
                output, receipt_path = map(Path, command[3:5])
                mapping = np.load(output)
                receipt = json.loads(receipt_path.read_text())
                if corruption == 'duplicate':
                    mapping[-1] = mapping[-2]
                if corruption == 'padding':
                    mapping[0] = -2
                if corruption == 'dtype':
                    mapping = mapping.astype(np.int64)
                if corruption == 'peak':
                    receipt['gpu_peak_reserved_bytes'] = (512 << 20) + 1
                if corruption == 'sha':
                    receipt['upstream_core_sha256'] = '0' * 64
                if corruption == 'parameters':
                    receipt['sorted_parameters_match_map'] = False
                np.save(output, mapping, allow_pickle=False)
                receipt_path.write_text(json.dumps(receipt))
                return elapsed

            with self.subTest(corruption=corruption), patch.object(
                ReferenceRuntime, 'run', corrupt
            ), patch.object(P.resource, 'getrlimit', return_value=(-1, -1)):
                with self.assertRaises((ValueError, MemoryError)):
                    P.grid_order(np.zeros((197, 3)), 16, wall_seconds=10)

    def test_shared_deadline_propagates_without_partial_result(self):
        with patch.object(
            ReferenceRuntime, 'run', side_effect=TimeoutError('whole-candidate deadline')
        ), patch.object(P.resource, 'getrlimit', return_value=(-1, -1)):
            with self.assertRaisesRegex(TimeoutError, 'whole-candidate deadline'):
                P.grid_order(np.zeros((3, 3)), 16, wall_seconds=10)

    def test_worker_checks_resource_caps_and_source_pin_before_numeric_imports(self):
        helper_path = Path(P.__file__).with_name('_plas_cuda_worker.py')
        spec = importlib.util.spec_from_file_location('test_plas_owned_worker', helper_path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        with patch.object(worker.resource, 'getrlimit', return_value=(-1, -1)):
            with self.assertRaisesRegex(RuntimeError, 'before numerical imports'):
                worker._limits()
        with tempfile.TemporaryDirectory() as folder:
            core = Path(folder) / 'core.py'
            core.write_text('# altered source')

            class Spec:
                submodule_search_locations = [folder]

            with patch.object(worker.importlib.util, 'find_spec', return_value=Spec()):
                with self.assertRaisesRegex(RuntimeError, 'pinned upstream source'):
                    worker._core_path()


if __name__ == '__main__':
    unittest.main()
