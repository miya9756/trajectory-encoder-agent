"""Small supervised local-file and shared-monitor checks; no real fields."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import numpy as np
from trajectory_common import experiment_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]


def process_state(pid):
    """The state letter of a process in /proc, or None once it is gone."""
    try:
        return Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


class ObservedCLITests(unittest.TestCase):
    def run_cli(self, folder, *extra):
        return subprocess.run(
            [
                sys.executable,
                '-m',
                'trajectory_agent.observed',
                'compress',
                str(folder / 'X.npy'),
                '--output-dir',
                str(folder / 'accepted'),
                '--epsilon',
                '.01',
                '--candidate',
                'native-delta',
                '--wall-seconds',
                '45',
                '--cpu-seconds',
                '45',
                *extra,
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=55,
            env=dict(
                os.environ,
                OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='1',
                MKL_NUM_THREADS='1',
                NUMBA_NUM_THREADS='1',
                NUMBA_CACHE_DIR=str(folder / 'external-numba'),
            ),
        )

    def test_atomic_native_file_selection_and_sourcefree_decode(self):
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value)
            x = np.arange(4 * 9 * 3, dtype=np.float32).reshape(4, 9, 3) / 20
            mask = np.ones((4, 9), bool)
            mask[1, :3] = False
            mask[2, 4:6] = False
            mask[3] = False
            x[~mask] = np.nan
            clock = np.array([-2.0, -0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 3.0], np.float64)
            ids = np.array([2**40, 1, 9, 7], np.uint64)
            labels = np.array([-1, 2, 2, -8], np.int32)
            for name, array in (
                ('X', x),
                ('valid', mask),
                ('times', clock),
                ('ids', ids),
                ('labels', labels),
            ):
                np.save(folder / (name + '.npy'), array)
            result = self.run_cli(
                folder,
                '--times',
                str(folder / 'times.npy'),
                '--valid',
                str(folder / 'valid.npy'),
                '--track-ids',
                str(folder / 'ids.npy'),
                '--organ-labels',
                str(folder / 'labels.npy'),
                '--candidate',
                'mdz',
                '--objective',
                'compact',
            )
            self.assertEqual(result.returncode, 0, result.stderr + '\n' + result.stdout)
            summary = json.loads(result.stdout)
            target = folder / 'accepted'
            self.assertEqual(
                set(p.name for p in target.iterdir()),
                {'archive.trc', 'decision.json', 'summary.json'},
            )
            self.assertEqual(summary['status'], 'pass')
            self.assertEqual(
                summary['actual_worker_limits']['jitcache_scope'], 'monitored per-action scratch'
            )
            self.assertFalse((folder / 'external-numba').exists())
            decision = json.loads((target / 'decision.json').read_text())
            self.assertEqual(decision['candidates'][1]['skip_reason'], 'missing_dependency')
            from trajectory_agent.archive import decode_archive

            record = decode_archive((target / 'archive.trc').read_bytes())
            np.testing.assert_array_equal(record.track_ids, ids)
            np.testing.assert_array_equal(record.labels, labels)
            self.assertEqual(record.times.tobytes(), clock.tobytes())
            np.testing.assert_array_equal(record.valid, mask)
            self.assertFalse((folder / 'accepted.failure').exists())
            repeat = self.run_cli(folder)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertTrue((target / 'archive.trc').is_file())

    def test_invalid_input_retains_failure_ledger_without_archive(self):
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value)
            np.save(folder / 'X.npy', np.ones((2, 4, 3), np.int32))
            result = self.run_cli(folder)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((folder / 'accepted').exists())
            failure = folder / 'accepted.failure'
            self.assertTrue((failure / 'result.json').is_file(), result.stderr)
            self.assertEqual(
                json.loads((failure / 'result.json').read_text())['complete_bytes'], None
            )
            self.assertFalse(any(failure.rglob('archive.trc')))

    def test_symlink_source_is_rejected_before_worker(self):
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value)
            np.save(folder / 'original.npy', np.ones((1, 3, 3), np.float32))
            (folder / 'X.npy').symlink_to(folder / 'original.npy')
            result = self.run_cli(folder)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((folder / 'accepted').exists())

    def test_shared_supervisor_monitor_error_kills_process_group(self):
        with tempfile.TemporaryDirectory() as value:
            folder = Path(value)
            (folder / 'request.json').write_text('{}')
            (folder / 'monitor_worker.py').write_text(
                'import os,subprocess,sys,time\n'
                'child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"])\n'
                'open("pids","w").write(str(os.getpid())+" "+str(child.pid))\n'
                'time.sleep(60)\n'
            )

            def monitor():
                if (folder / 'pids').exists():
                    raise MemoryError('synthetic disk stop')

            began = time.monotonic()
            with self.assertRaisesRegex(MemoryError, 'synthetic disk stop'):
                runtime.execute_worker(
                    folder,
                    root=folder,
                    worker_module='monitor_worker',
                    wall_seconds=5,
                    monitor=monitor,
                )
            self.assertLess(time.monotonic() - began, 5)
            pids = [int(value) for value in (folder / 'pids').read_text().split()]
            # Ended: reaped (no entry), a zombie or dead. The orphaned child is
            # reaped by another process at any moment, even between two reads.
            ended = (None, 'Z', 'X')
            for pid in pids:
                deadline = time.monotonic() + 1
                while process_state(pid) not in ended and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertIn(process_state(pid), ended)


if __name__ == '__main__':
    unittest.main()
