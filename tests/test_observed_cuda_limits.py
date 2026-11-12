"""Actual supervisor/worker limit inheritance without importing Torch or NumPy."""

import json
from pathlib import Path
import resource
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CUDA_AS = 8 << 30


class ObservedCudaLimitTests(unittest.TestCase):
    def launch(self, memory_mib, *, inherited_hard=None):
        request = dict(memory_mib=memory_mib, cpu_seconds=10, disk_mib=4)
        worker = (
            'import json,sys;sys.path.insert(0,' + repr(str(ROOT)) + ');'
            'from trajectory_agent.observed_cli import _limits;'
            'print(json.dumps(_limits(' + repr(request) + ',worker=True)))'
        )
        supervisor = (
            'import json,resource,subprocess,sys;sys.path.insert(0,' + repr(str(ROOT)) + ');'
        )
        if inherited_hard is not None:
            supervisor += (
                'resource.setrlimit(resource.RLIMIT_AS,('
                + str(inherited_hard)
                + ','
                + str(inherited_hard)
                + '));'
            )
        supervisor += (
            'from trajectory_agent.observed_cli import _limits;'
            'parent=_limits(' + repr(request) + ',worker=False);'
            'run=subprocess.run([sys.executable,"-S","-c",'
            + repr(worker)
            + '],check=True,capture_output=True,text=True,timeout=5);'
            'print(json.dumps(dict(parent=parent,worker=json.loads(run.stdout))))'
        )
        result = subprocess.run(
            [sys.executable, '-S', '-c', supervisor],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return json.loads(result.stdout)

    def test_cpu_default_remains_768_mib_with_small_supervisor_soft_cap(self):
        inherited = resource.getrlimit(resource.RLIMIT_AS)[1]
        expected_parent = (
            2 << 30 if inherited == resource.RLIM_INFINITY else min(2 << 30, inherited)
        )
        expected_worker = min(768 << 20, expected_parent)
        result = self.launch(768)
        self.assertEqual(
            result['parent']['address_space_bytes'],
            [min(128 << 20, expected_parent), expected_parent],
        )
        self.assertEqual(
            result['worker']['address_space_bytes'], [expected_worker, expected_worker]
        )
        self.assertEqual(len(result['parent']['affinity']), 1)
        self.assertEqual(result['worker']['affinity'], result['parent']['affinity'])

    def test_explicit_cuda_8_gib_cap_reaches_worker_through_small_supervisor(self):
        inherited = resource.getrlimit(resource.RLIMIT_AS)[1]
        if inherited != resource.RLIM_INFINITY and inherited < CUDA_AS:
            self.skipTest(
                'Ancestor hard AS is already below8GiB; explicit opt-in inheritance run required'
            )
        result = self.launch(8192)
        self.assertEqual(result['parent']['address_space_bytes'], [128 << 20, CUDA_AS])
        self.assertEqual(result['worker']['address_space_bytes'], [CUDA_AS, CUDA_AS])
        self.assertEqual(len(result['worker']['affinity']), 1)
        self.assertTrue(result['worker']['installed_before_numerical_imports'])

    def test_tighter_inherited_hard_cap_is_respected_without_elevation(self):
        inherited = resource.getrlimit(resource.RLIMIT_AS)[1]
        if inherited != resource.RLIM_INFINITY and inherited < 256 << 20:
            self.skipTest('Ancestor hard AS is below this test small-process allowance')
        result = self.launch(8192, inherited_hard=256 << 20)
        self.assertEqual(result['parent']['address_space_bytes'], [128 << 20, 256 << 20])
        self.assertEqual(result['worker']['address_space_bytes'], [256 << 20, 256 << 20])


if __name__ == '__main__':
    unittest.main()
