"""Real bounded subprocess checks for neutral reference/study execution."""

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import KNOT_PILOT_CONTRACT
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime


class SharedRuntimeTests(unittest.TestCase):
    def test_imports_do_not_load_numeric_or_author_backends(self):
        code = "import sys;import trajectory_common.contracts,trajectory_common.reference_runtime,trajectory_common.reference_exec,trajectory_common.reference_transport,trajectory_common.experiment_runtime;assert not any(x in sys.modules for x in ('numpy','numba','trajectory_codec.author.reference_mdz','trajectory_codec.author.reference_pfpl'))"
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, timeout=5)

    def test_reference_policy_retains_actual_child_caps_and_engine_label(self):
        # Isolate the real cap probe; the production launcher applies limits
        # after a fresh interpreter exec and never uses a Python preexec_fn.
        code = "from tests.test_shared_runtime import SharedRuntimeTests; SharedRuntimeTests('test_imports_do_not_load_numeric_or_author_backends')._caps_probe()"
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, timeout=12)

    def _caps_probe(self):
        ref = ReferenceRuntime(
            ReferencePolicy(
                'Example',
                child_address_space_bytes=128 << 20,
                max_stream_bytes=1 << 20,
                max_transient_bytes=2 << 20,
            )
        )
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            target = folder / 'caps.json'
            code = "import json,os,resource,sys;json.dump({'pid':os.getpid(),'as':resource.getrlimit(resource.RLIMIT_AS),'cpu':resource.getrlimit(resource.RLIMIT_CPU),'file':resource.getrlimit(resource.RLIMIT_FSIZE),'cores':len(os.sched_getaffinity(0)),'omp':os.environ['OMP_NUM_THREADS']},open(sys.argv[1],'w'))"
            budget = ref.budget(5)
            original = [sys.executable, '-c', code, target]
            ref.run(original, folder, budget, 65536)
            self.assertEqual(budget.commands, [[str(item) for item in original]])
            self.assertEqual(len(budget.child_limits), 1)
            self.assertTrue(budget.child_limits[0]['known'])
            caps = json.loads(target.read_text())
            self.assertEqual(caps['as'], [128 << 20] * 2)
            self.assertEqual(caps['file'], [65536] * 2)
            self.assertEqual(caps['cores'], 1)
            self.assertEqual(caps['omp'], '1')
            self.assertLessEqual(caps['cpu'][1], 90)
            actual = budget.child_limits[0]['actual']
            self.assertEqual(actual['pid'], caps['pid'])
            self.assertEqual(actual['limits']['address_space_bytes'], caps['as'])
            self.assertEqual(actual['limits']['cpu_seconds'], caps['cpu'])
            self.assertEqual(actual['limits']['file_size_bytes'], caps['file'])
            self.assertEqual(actual['affinity'], sorted(os.sched_getaffinity(0))[:1])
            self.assertFalse(list(folder.glob('author-limits-*.json')))
            self.assertFalse((folder / 'author.log').exists())
            with self.assertRaisesRegex(RuntimeError, 'Example author executable exited'):
                ref.run([sys.executable, '-c', 'raise SystemExit(4)'], folder, ref.budget(5), 65536)
            self.assertFalse((folder / 'author.log').exists())

    def _trial(self, folder, code, *, wall=5):
        (folder / 'fixture_worker.py').write_text(code)
        sample = dict(id='fixture', split='evaluation', initial_bbox_diagonal=1.0)
        return runtime.run_trial(
            folder / 'out',
            0,
            'test',
            'frozen',
            sample,
            0.001,
            {},
            {},
            root=folder,
            worker_module='fixture_worker',
            limits=dict(runtime.DEFAULT_LIMITS, trial_wall_seconds=wall),
            contract_id=KNOT_PILOT_CONTRACT,
        )

    def test_nonzero_exit_invalidates_a_previously_written_pass(self):
        code = "import json,pathlib,sys;q=json.load(open(sys.argv[2]));p=pathlib.Path(q['trial_dir']);(p/'result.json').write_text(json.dumps({'status':'pass','complete_bytes':10,'cpu_seconds':.4,'max_individual_process_rss_mib':12.,'max_process_rss_mib':12.,'rss_scope':'maximum individual-process peak'}));raise SystemExit(2)"
        with tempfile.TemporaryDirectory() as d:
            row = self._trial(Path(d), code)
            self.assertEqual(row['status'], 'failed')
            self.assertIsNone(row['complete_bytes'])
            self.assertEqual(row['process_returncode'], 2)
            self.assertIsNone(row['cpu_seconds'])
            self.assertIsNone(row['max_individual_process_rss_mib'])
            self.assertIsNone(row['max_process_rss_mib'])
            self.assertEqual(row['worker_reported_cpu_seconds'], 0.4)
            self.assertEqual(row['worker_reported_max_process_rss_mib'], 12.0)
            self.assertIn('final_total_unknown', row['resource_measurement_missing_reason'])
            self.assertEqual(row['trial_result']['contract_id'], KNOT_PILOT_CONTRACT)
            self.assertFalse(row['trial_result']['resources']['cpu_seconds']['known'])

    def test_timeout_kills_worker_and_its_grandchild_and_records_unknown_cpu(self):
        code = "import json,pathlib,subprocess,sys,time;q=json.load(open(sys.argv[2]));p=pathlib.Path(q['trial_dir']);child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);(p/'child.pid').write_text(str(child.pid));time.sleep(30)"
        with tempfile.TemporaryDirectory() as d:
            row = self._trial(Path(d), code, wall=1)
            pidfile = next((Path(d) / 'out/trials').glob('*/child.pid'))
            pid = int(pidfile.read_text())
            deadline = time.monotonic() + 2

            def running():
                p = Path('/proc') / str(pid) / 'stat'
                return p.exists() and p.read_text().split()[2] != 'Z'

            while running() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(running())
            self.assertEqual(row['status'], 'budget_failure')
            self.assertTrue(row['supervisor_timeout'])
            self.assertEqual(row['trial_result']['failure']['cause'], 'time_budget')
            self.assertIsNone(row['trial_result']['resources']['cpu_seconds']['value'])
            self.assertIsNone(row['complete_bytes'])

    def test_deadline_exit_race_is_reaped_and_cannot_publish_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)

            class FinishedAtDeadline:
                pid = 123456
                returncode = None

                def __init__(self, *args, **kwargs):
                    request = json.loads(Path(args[0][-1]).read_text())
                    (Path(request['trial_dir']) / 'result.json').write_text(
                        json.dumps(
                            dict(
                                status='pass',
                                complete_bytes=10,
                                cpu_seconds=0.4,
                                max_individual_process_rss_mib=12.0,
                                max_process_rss_mib=12.0,
                                rss_scope='maximum individual-process peak',
                            )
                        )
                    )
                    self.calls = 0

                def wait(self, timeout=None):
                    self.calls += 1
                    if self.calls == 1:
                        raise subprocess.TimeoutExpired('fixture', timeout)
                    self.returncode = 0
                    return 0

                def poll(self):
                    return self.returncode

            with mock.patch.object(
                runtime.subprocess, 'Popen', FinishedAtDeadline
            ), mock.patch.object(runtime.os, 'killpg', side_effect=ProcessLookupError):
                row = self._trial(folder, 'unused')
            self.assertEqual(row['process_returncode'], 0)
            self.assertTrue(row['supervisor_timeout'])
            self.assertEqual(row['status'], 'budget_failure')
            self.assertIsNone(row['complete_bytes'])
            self.assertEqual(row['worker_reported_status'], 'pass')
            self.assertEqual(row['worker_reported_complete_bytes'], 10)
            self.assertEqual(row['trial_result']['failure']['origin'], 'process-supervisor')
            self.assertIsNone(row['cpu_seconds'])
            self.assertIsNone(row['max_individual_process_rss_mib'])
            self.assertEqual(row['worker_reported_cpu_seconds'], 0.4)
            self.assertEqual(row['worker_reported_max_process_rss_mib'], 12.0)
            self.assertIsNone(row['trial_result']['resources']['cpu_seconds']['value'])
            self.assertEqual(
                row['trial_result']['resources']['cpu_seconds']['worker_reported_snapshot'], 0.4
            )

    def test_policy_cannot_silently_mutate_or_accept_invalid_resource_numbers(self):
        from dataclasses import FrozenInstanceError

        policy = ReferencePolicy('Example')
        with self.assertRaises(FrozenInstanceError):
            policy.cpu_seconds = 10000
        with self.assertRaises(ValueError):
            ReferencePolicy('Example', cpu_seconds=True)
        with self.assertRaises(ValueError):
            ReferencePolicy('Example', max_stream_bytes=0)
        with self.assertRaises(ValueError):
            ReferencePolicy('')

    def test_worker_usage_added_only_explicitly_by_worker(self):
        row = runtime.record_worker_result(
            dict(
                status='failed',
                complete_bytes=None,
                error_type='ValueError',
                error='audit rejected',
            ),
            contract_id=KNOT_PILOT_CONTRACT,
            phase='audit',
        )
        self.assertGreaterEqual(row['cpu_seconds'], 0)
        self.assertGreater(row['max_individual_process_rss_mib'], 0)
        self.assertEqual(row['trial_result']['failure']['phase'], 'audit')


if __name__ == '__main__':
    unittest.main()
