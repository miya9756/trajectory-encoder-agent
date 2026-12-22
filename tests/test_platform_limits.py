"""The system runs where the operating system gives fewer backstops, and says so.

Linux hides nothing; the other platforms are simulated here by hiding
capabilities from ``trajectory_common.platform_limits`` through its
environment variable, in fresh processes.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from trajectory_common import platform_limits

ROOT = Path(__file__).resolve().parents[1]
MAC = 'address_space,affinity'
WINDOWS = 'resource,affinity,alarm,process_group'


def run(arguments, hidden=None, mode=None, cwd=None):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
    for name in (
        'TRAJECTORY_LIMITS',
        'TRAJECTORY_LIMITS_DISABLE',
        'TRAJECTORY_LIMITS_NOTICE_SHOWN',
    ):
        env.pop(name, None)
    if hidden:
        env['TRAJECTORY_LIMITS_DISABLE'] = hidden
    if mode:
        env['TRAJECTORY_LIMITS'] = mode
    return subprocess.run(
        [sys.executable, *arguments], env=env, cwd=cwd, capture_output=True, text=True, timeout=170
    )


def python(code, hidden=None, mode=None):
    return run(['-c', code], hidden, mode)


class Layer(unittest.TestCase):
    def test_linux_is_strict_and_reports_nothing_missing(self):
        if not sys.platform.startswith('linux'):
            self.skipTest('Describes the Linux default')
        self.assertTrue(platform_limits.strict())
        self.assertEqual(
            platform_limits.report(), dict(platform=sys.platform, mode='strict', not_enforced={})
        )
        self.assertEqual(platform_limits.affinity(), sorted(os.sched_getaffinity(0)))

    def test_a_missing_backstop_is_noted_or_in_strict_mode_an_error(self):
        code = (
            'from trajectory_common import platform_limits as r, json\n'
            'import json\n'
            'ok = r.setrlimit(r.RLIMIT_AS, (1 << 30, 1 << 30))\n'
            'print(json.dumps([ok, r.pin(1), r.affinity(), r.getrlimit(r.RLIMIT_AS) == (r.RLIM_INFINITY,) * 2, r.report()]))'
        ).replace('as r, json', 'as r')
        done = python(code, MAC)
        self.assertEqual(done.returncode, 0, done.stderr)
        ok, pinned, cpus, unlimited, report = json.loads(done.stdout)
        self.assertEqual((ok, pinned, cpus, unlimited), (False, None, None, True))
        self.assertEqual(report['mode'], 'portable')
        self.assertEqual(sorted(report['not_enforced']), ['address_space', 'affinity'])
        self.assertNotEqual(python(code, MAC, 'strict').returncode, 0)
        with self.subTest('unknown names are refused'):
            self.assertNotEqual(
                python('import trajectory_common.platform_limits', 'gravity').returncode, 0
            )

    def test_without_alarm_signals_a_deadline_still_ends_python_code(self):
        code = (
            'import time\n'
            'from trajectory_common import platform_limits as r\n'
            'def late(signum, frame):\n'
            '    raise TimeoutError("deadline")\n'
            'r.alarm(late, 0.2)\n'
            'began = time.monotonic()\n'
            'try:\n'
            '    while time.monotonic() - began < 20:\n'
            '        sum(range(1000))\n'
            '    print("missed")\n'
            'except TimeoutError:\n'
            '    print("stopped", time.monotonic() - began < 5)\n'
            'r.alarm(late, 0.2); r.alarm_off(); time.sleep(0.5); print("cancelled")\n'
        )
        for hidden in (None, WINDOWS):
            done = python(code, hidden)
            self.assertEqual(
                done.stdout.split('\n')[:2], ['stopped True', 'cancelled'], done.stderr
            )

    def test_a_child_is_ended_without_process_groups(self):
        code = (
            'import subprocess, sys\n'
            'from trajectory_common import platform_limits as r\n'
            'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)\n'
            'r.kill_group(child)\n'
            'print(child.wait(timeout=20) != 0)\n'
        )
        for hidden in (None, WINDOWS):
            done = python(code, hidden)
            self.assertEqual(done.stdout.strip(), 'True', done.stderr)

    def test_a_rename_moves_a_directory_but_never_replaces_one(self):
        # Runs the real call of the platform the tests run on: hiding
        # capabilities cannot simulate it.
        with tempfile.TemporaryDirectory() as folder:
            staged = Path(folder) / 'staged'
            staged.mkdir()
            (staged / 'data').write_bytes(b'new')
            empty = Path(folder) / 'empty'
            empty.mkdir()
            with self.assertRaises(FileExistsError):
                platform_limits.rename_noreplace(staged, empty)
            self.assertEqual((staged / 'data').read_bytes(), b'new')
            self.assertEqual(list(empty.iterdir()), [])
            target = Path(folder) / 'target'
            platform_limits.rename_noreplace(staged, target)
            self.assertFalse(staged.exists())
            self.assertEqual((target / 'data').read_bytes(), b'new')


class Commands(unittest.TestCase):
    """The quick start of the README gives the same archives on every platform."""

    def test_points_meshes_decoding_and_the_viewer_run_and_record_what_was_enforced(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            for script, folder in (('make_example.py', 'points'), ('make_mesh_example.py', 'mesh')):
                made = run([str(ROOT / 'scripts' / script), '--output-dir', str(work / folder)])
                self.assertEqual(made.returncode, 0, made.stderr)
            archives = {}
            for label, hidden in (('linux', None), ('mac', MAC), ('windows', WINDOWS)):
                out = work / label
                out.mkdir()
                steps = (
                    [
                        'compress',
                        str(work / 'points/tracks.npy'),
                        '--times',
                        str(work / 'points/times.npy'),
                        '--valid',
                        str(work / 'points/valid.npy'),
                        '--epsilon',
                        '0.005',
                        '--profile',
                        'balanced',
                        '-o',
                        str(out / 'points.trc'),
                        '--output-dir',
                        str(out / 'points.run'),
                    ],
                    ['decode', str(out / 'points.trc'), '-o', str(out / 'points.npy')],
                    [
                        'compress',
                        str(work / 'mesh/X.npy'),
                        '--triangles',
                        str(work / 'mesh/triangles.npy'),
                        '--times',
                        str(work / 'mesh/times.npy'),
                        '--epsilon',
                        '0.002',
                        '-o',
                        str(out / 'mesh.trc'),
                        '--output-dir',
                        str(out / 'mesh.run'),
                    ],
                    ['decode', str(out / 'mesh.trc'), '--output-dir', str(out / 'mesh.decoded')],
                    ['player', 'export', str(out / 'mesh.trc'), '-o', str(out / 'mesh.tview')],
                )
                for step in steps:
                    done = run(['-m', 'trajectory_agent', *step], hidden, cwd=out)
                    self.assertEqual(done.returncode, 0, (label, step[:2], done.stderr[-600:]))
                    said = done.stderr.count('this platform does not provide')
                    # One line, in the process that the user started.
                    self.assertEqual(
                        said, 0 if hidden is None else 1, (label, step[:2], done.stderr)
                    )
                archives[label] = (
                    (out / 'points.trc').read_bytes(),
                    (out / 'mesh.trc').read_bytes(),
                )
                record = json.loads((out / 'mesh.decoded/metadata.json').read_text())
                limits = record['actual_worker_limits']['platform_limits']
                self.assertEqual(limits['mode'], 'strict' if hidden is None else 'portable')
                missing = sorted(limits['not_enforced'])
                if hidden == MAC:
                    self.assertEqual(missing, ['address_space', 'affinity'])
                elif hidden == WINDOWS:
                    self.assertTrue(
                        {'address_space', 'affinity', 'cpu_time', 'file_size'} <= set(missing)
                    )
                else:
                    self.assertEqual(missing, [])
            # What is stored does not depend on the platform's backstops.
            self.assertEqual(archives['mac'], archives['linux'])
            self.assertEqual(archives['windows'], archives['linux'])


if __name__ == '__main__':
    unittest.main()
