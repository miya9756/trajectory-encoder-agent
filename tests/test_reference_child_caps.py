"""Trusted study caps reach actual author children without affecting GPU scope."""

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from trajectory_common.reference_runtime import (
    ReferencePolicy,
    ReferenceRuntime,
    configure_reference_child_limits,
    effective_child_address_space,
    AUTHOR_AS_CAP_ENV,
    GPU_AS_CAP_ENV,
)


class CallerChildCaps(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop(AUTHOR_AS_CAP_ENV, None)
        os.environ.pop(GPU_AS_CAP_ENV, None)

    def test_configuration_is_atomic_and_invalid_values_fail_before_launch(self):
        configure_reference_child_limits(128 << 20, gpu_helper_bytes=256 << 20)
        before = dict(os.environ)
        for cpu, gpu in (
            (True, None),
            (None, None),
            (0, None),
            (128 << 20, -1),
            (128 << 20, 2**64),
        ):
            with self.subTest(cpu=cpu, gpu=gpu), self.assertRaises(ValueError):
                configure_reference_child_limits(cpu, gpu_helper_bytes=gpu)
            self.assertEqual(dict(os.environ), before)
        for value in ('', '-1', '0', '1.5', '9' * 100, 'inf'):
            os.environ[AUTHOR_AS_CAP_ENV] = value
            with self.assertRaises(ValueError):
                effective_child_address_space(ReferencePolicy('test'))

    def test_caller_and_inherited_limits_cannot_raise_adapter_policy(self):
        policy = ReferencePolicy('test', child_address_space_bytes=128 << 20)
        configure_reference_child_limits(2 << 30)
        with mock.patch('resource.getrlimit', return_value=(-1, -1)):
            self.assertEqual(effective_child_address_space(policy)[0], 128 << 20)
        configure_reference_child_limits(96 << 20)
        with mock.patch('resource.getrlimit', return_value=(64 << 20, 64 << 20)):
            self.assertEqual(effective_child_address_space(policy)[0], 64 << 20)

    def test_explicit_gpu_allowance_is_separate_and_never_lifts_cpu_cap(self):
        gpu = ReferencePolicy(
            'GPU fixture', child_address_space_bytes=512 << 20, child_scope='gpu-helper'
        )
        cpu = ReferencePolicy('CPU fixture', child_address_space_bytes=1 << 30)
        configure_reference_child_limits(64 << 20)
        with self.assertRaisesRegex(ValueError, 'separate'):
            effective_child_address_space(gpu)
        configure_reference_child_limits(64 << 20, gpu_helper_bytes=192 << 20)
        with mock.patch('resource.getrlimit', return_value=(-1, -1)):
            self.assertEqual(effective_child_address_space(gpu)[0], 192 << 20)
            self.assertEqual(effective_child_address_space(cpu)[0], 64 << 20)
        with self.assertRaises(ValueError):
            ReferencePolicy('bad', child_scope='archive-selected')

    def test_real_author_receipt_obeys_caller_cap_before_exec(self):
        configure_reference_child_limits(128 << 20)
        runtime = ReferenceRuntime(
            ReferencePolicy(
                'CPU fixture',
                child_address_space_bytes=1 << 30,
                max_work_bytes=256 << 20,
                max_stream_bytes=1 << 20,
                max_transient_bytes=2 << 20,
            )
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / 'caps.json'
            budget = runtime.budget(10)
            runtime.run(
                [
                    sys.executable,
                    '-S',
                    '-c',
                    'import json,resource,sys;json.dump(list(resource.getrlimit(resource.RLIMIT_AS)),open(sys.argv[1],"w"))',
                    target,
                ],
                root,
                budget,
                65536,
            )
            self.assertEqual(json.loads(target.read_text()), [128 << 20] * 2)
            self.assertEqual(budget.child_limits[0]['requested']['address_space_bytes'], 128 << 20)
            self.assertEqual(budget.child_limits[0]['policy_address_space_bytes'], 1 << 30)
            self.assertEqual(budget.child_limits[0]['caller_address_space_cap_bytes'], 128 << 20)
            self.assertTrue(budget.child_limits[0]['known'])

    def test_study_worker_installs_declared_cpu_and_gpu_caps(self):
        code = '''import os
from trajectory_common.experiment_runtime import install_limits,DEFAULT_LIMITS
from trajectory_common.reference_runtime import AUTHOR_AS_CAP_ENV,GPU_AS_CAP_ENV
p=dict(DEFAULT_LIMITS,author_child_address_space_bytes=128<<20,gpu_helper_hard_address_space_bytes=256<<20)
install_limits(True,limits=p)
assert int(os.environ[AUTHOR_AS_CAP_ENV])==128<<20
assert int(os.environ[GPU_AS_CAP_ENV])==256<<20
'''
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
