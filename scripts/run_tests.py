#!/usr/bin/env python3
"""Run tests on one CPU with bounded, isolated numerical runtime lifetimes."""

from pathlib import Path
import argparse, os, signal, subprocess, sys, unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The calls that only some operating systems offer go through the platform
# layer: strict on Linux as before, elsewhere a missing limit is noted.
from trajectory_common import platform_limits as resource  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--memory-mib', type=int, default=2048, help='address space of each test module')
    p.add_argument('--cpu-seconds', type=int, default=240, help='CPU time of each test module')
    p.add_argument(
        '--wall-seconds', type=float, default=300.0, help='wall time of each test module'
    )
    p.add_argument(
        '--single-process',
        action='store_true',
        help='Diagnostic mode: share native runtimes across all test modules',
    )
    p.add_argument('--module', help='run one module of tests/ (a file name) in this process')
    a = p.parse_args()
    if a.memory_mib < 512 or a.cpu_seconds < 1 or not 0 < a.wall_seconds < float('inf'):
        p.error('Require memory >=512MiB and finite positive CPU/wall budgets')
    for k in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[k] = '1'
    # Existing tests change Numba thread count; affinity still occupies one CPU.
    os.environ['NUMBA_NUM_THREADS'] = '8'
    resource.pin(1)
    resource.setrlimit(resource.RLIMIT_AS, (a.memory_mib << 20, a.memory_mib << 20))
    old_hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    hard = (
        a.cpu_seconds + 5
        if old_hard == resource.RLIM_INFINITY
        else min(a.cpu_seconds + 5, old_hard)
    )
    resource.setrlimit(resource.RLIMIT_CPU, (min(a.cpu_seconds, hard), hard))
    root = ROOT
    os.chdir(root)
    resource.notice('run_tests')
    os.environ.setdefault('NUMBA_CACHE_DIR', str(root / '.cache/numba'))
    if a.module or a.single_process:
        if a.module and (
            not a.module.startswith('test_')
            or Path(a.module).name != a.module
            or not (root / 'tests' / a.module).is_file()
        ):
            p.error('Invalid worker test module')
        # A kernel deadline survives Python/native interpreter teardown and
        # bounds a worker even if its supervisor disappears unexpectedly.
        if hasattr(signal, 'setitimer'):
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, a.wall_seconds)
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.discover('tests', pattern=a.module or 'test*.py')
        )
        return 0 if result.wasSuccessful() else 1

    # Avoid retaining unrelated OpenMP/JIT/solver pools for the entire suite.
    # No numerical imports occur in this supervisor. Each worker must exit
    # normally, including native teardown, before the next module starts.
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    failed = []
    # Every module gets the same budget, so the suite is bounded by the number
    # of modules times that budget. A module that exceeds it fails on its own,
    # with the reason, and the remaining modules still run.
    modules = sorted((root / 'tests').glob('test*.py'))
    for module in modules:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            '--module',
            module.name,
            '--memory-mib',
            str(a.memory_mib),
            '--cpu-seconds',
            str(a.cpu_seconds),
            '--wall-seconds',
            str(a.wall_seconds),
        ]
        print('\nWorker: ' + module.name, flush=True)
        worker = subprocess.Popen(command, start_new_session=True)
        try:
            # The worker's own alarm fires first; this only catches a worker
            # that cannot end itself.
            code = worker.wait(timeout=a.wall_seconds + 10)
        except subprocess.TimeoutExpired:
            code = 'wall deadline'
        finally:
            try:
                resource.kill_group(worker)
            except ProcessLookupError:
                pass
            worker.wait()
        if code == -getattr(signal, 'SIGXCPU', 0):
            code = 'CPU budget'
        elif code == -getattr(signal, 'SIGALRM', 0):
            code = 'wall deadline'
        if code:
            reason = code if isinstance(code, str) else 'exit code ' + str(code)
            print('Module ' + module.name + ' failed: ' + reason, flush=True)
            failed.append(module.name + ' (' + reason + ')')
    print('\nIsolated modules: ' + str(len(modules)) + '; failed: ' + str(len(failed)), flush=True)
    if failed:
        print('Failed modules: ' + ', '.join(failed), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
