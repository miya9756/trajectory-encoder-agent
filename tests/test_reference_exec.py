"""Stdlib-only post-exec launch contracts; no numerical runtime is initialized."""

import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from trajectory_common import reference_exec as launcher
from trajectory_common import reference_runtime as runtime


class ReferenceExecContracts(unittest.TestCase):
    def receipt(self, command, options):
        requested = dict(
            address_space_bytes=int(command[3]),
            cpu_seconds=int(command[4]),
            file_size_bytes=int(command[5]),
        )
        value = dict(
            schema=1,
            stage='limits-applied-before-author-exec',
            pid=123,
            affinity=[min(os.sched_getaffinity(0))],
            limits={name: [number, number] for name, number in requested.items()},
            thread_env={name: '1' for name in launcher.THREAD_NAMES},
        )
        Path(options['env'][launcher.TELEMETRY_ENV]).write_text(json.dumps(value))
        return value

    def test_runtime_uses_absolute_post_exec_launcher_and_retains_original_author_ledger(self):
        reference = runtime.ReferenceRuntime(
            runtime.ReferencePolicy('Fixture', child_address_space_bytes=128 << 20)
        )
        with tempfile.TemporaryDirectory(prefix='author literal arguments ') as directory:
            folder = Path(directory)
            budget = reference.budget(20)
            author = [
                Path('/some executable with spaces'),
                'argument with spaces',
                'literal $(not-a-shell)',
                '--',
                7,
            ]

            def completed(command, **options):
                self.assertNotIn('preexec_fn', options)
                self.assertEqual(command[:2], [sys.executable, '-S'])
                self.assertTrue(Path(command[2]).is_absolute())
                self.assertEqual(Path(command[2]).name, 'reference_exec.py')
                self.assertEqual(command[3:7], [str(128 << 20), '9', '65536', '--'])
                self.assertEqual(command[7:], [str(item) for item in author])
                self.assertEqual(options['cwd'], folder)
                self.assertEqual(options['timeout'], 7.5)
                self.assertEqual(options['stdin'], subprocess.DEVNULL)
                self.assertEqual(options['stderr'], subprocess.STDOUT)
                self.assertIs(options['check'], False)
                for name in launcher.THREAD_NAMES:
                    self.assertEqual(options['env'][name], '1')
                self.receipt(command, options)
                return types.SimpleNamespace(returncode=0)

            with mock.patch.object(budget, 'remaining', return_value=(7.5, 9)), mock.patch.object(
                runtime.subprocess, 'run', side_effect=completed
            ) as run:
                reference.run(author, folder, budget, 100)
            run.assert_called_once()
            self.assertEqual(budget.commands, [[str(item) for item in author]])
            self.assertTrue(budget.child_limits[0]['known'])
            self.assertEqual(
                budget.child_limits[0]['actual']['limits']['file_size_bytes'], [65536, 65536]
            )
            self.assertEqual(list(folder.iterdir()), [])

    def test_launcher_respects_ancestor_hard_caps_and_single_cpu(self):
        caps = {
            resource.RLIMIT_AS: (200, 256),
            resource.RLIMIT_CPU: (5, 10),
            resource.RLIMIT_FSIZE: (2048, 4096),
        }

        def setlimit(kind, pair):
            caps[kind] = pair

        with mock.patch.object(
            launcher.resource, 'getrlimit', side_effect=lambda kind: caps[kind]
        ), mock.patch.object(
            launcher.resource, 'setrlimit', side_effect=setlimit
        ), mock.patch.object(
            launcher.os, 'sched_getaffinity', side_effect=[{4, 9}, {4}]
        ), mock.patch.object(launcher.os, 'sched_setaffinity') as affinity, mock.patch.dict(
            os.environ, {name: '1' for name in launcher.THREAD_NAMES}
        ):
            actual = launcher.apply_limits(512, 20, 65536)
        affinity.assert_called_once_with(0, {4})
        self.assertEqual(
            actual['limits'],
            dict(
                address_space_bytes=[256, 256], cpu_seconds=[10, 10], file_size_bytes=[4096, 4096]
            ),
        )
        self.assertEqual(actual['affinity'], [4])

    def test_launcher_restores_author_signals_and_execs_literal_argv_same_process(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / 'limits.json'
            receipt.touch()
            value = dict(
                schema=1,
                stage='limits-applied-before-author-exec',
                pid=os.getpid(),
                affinity=[min(os.sched_getaffinity(0))],
                limits={},
                thread_env={},
            )
            with mock.patch.dict(
                os.environ, {launcher.TELEMETRY_ENV: str(receipt)}
            ), mock.patch.object(
                launcher, 'apply_limits', return_value=value
            ) as limits, mock.patch.object(
                launcher.signal, 'signal'
            ) as restored, mock.patch.object(launcher.os, 'execvpe') as execute:
                launcher.main(
                    ['100000000', '7', '65536', '--', '/tool with spaces', 'literal $value', '--']
                )
                self.assertNotIn(launcher.TELEMETRY_ENV, execute.call_args.args[2])
            limits.assert_called_once_with(100000000, 7, 65536)
            self.assertEqual(
                execute.call_args.args[:2],
                ('/tool with spaces', ['/tool with spaces', 'literal $value', '--']),
            )
            for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
                number = getattr(signal, name, None)
                if number is not None:
                    self.assertIn(mock.call(number, signal.SIG_DFL), restored.call_args_list)
            self.assertEqual(json.loads(receipt.read_text())['pid'], os.getpid())

    def test_timeout_and_nonzero_exit_preserve_failure_and_cleanup_telemetry(self):
        reference = runtime.ReferenceRuntime(runtime.ReferencePolicy('Fixture'))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            budget = reference.budget(5)
            with mock.patch.object(
                runtime.subprocess, 'run', side_effect=subprocess.TimeoutExpired('author', 1)
            ):
                with self.assertRaisesRegex(TimeoutError, 'Fixture author command'):
                    reference.run(['/author'], folder, budget, 65536)
            self.assertFalse(budget.child_limits[0]['known'])
            self.assertEqual(list(folder.iterdir()), [])

            def failed(command, **options):
                self.receipt(command, options)
                options['stdout'].write(b'author rejection')
                return types.SimpleNamespace(returncode=4)

            with mock.patch.object(runtime.subprocess, 'run', side_effect=failed):
                with self.assertRaisesRegex(
                    RuntimeError, 'Fixture author executable exited 4: author rejection'
                ):
                    reference.run(['/author'], folder, budget, 65536)
            self.assertTrue(budget.child_limits[1]['known'])
            self.assertEqual(list(folder.iterdir()), [])

    def test_success_without_valid_limit_receipt_cannot_pass(self):
        reference = runtime.ReferenceRuntime(runtime.ReferencePolicy('Fixture'))
        with tempfile.TemporaryDirectory() as directory:
            budget = reference.budget(5)
            with mock.patch.object(
                runtime.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)
            ):
                with self.assertRaisesRegex(ValueError, 'actual-limit telemetry'):
                    reference.run(['/author'], Path(directory), budget, 65536)
            self.assertFalse(budget.child_limits[0]['known'])
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
