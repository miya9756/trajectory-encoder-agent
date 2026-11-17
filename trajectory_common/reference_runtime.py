"""Neutral bounded runtime for optional external reference codecs.

Algorithm choices, native stream validation and archive metadata remain in the
individual adapters. Numeric imports occur only inside input validation.
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from trajectory_common import platform_limits as resource
import subprocess
import sys
import tempfile
import time

AUTHOR_AS_CAP_ENV = 'TRAJECTORY_REFERENCE_AUTHOR_AS_CAP_BYTES'
GPU_AS_CAP_ENV = 'TRAJECTORY_REFERENCE_GPU_HELPER_AS_CAP_BYTES'


def configure_reference_child_limits(author_bytes, *, gpu_helper_bytes=None):
    """Set trusted caller ceilings; adapters and ancestor limits stay stricter.

    This is worker configuration, never archive-controlled metadata. CUDA
    helpers have a separate explicit allowance from CPU author/video children.
    """
    for value in (author_bytes, gpu_helper_bytes):
        if value is not None and (type(value) is not int or not 0 < value <= 2**63 - 1):
            raise ValueError('Reference child caps must be bounded positive integers')
    if author_bytes is None:
        raise ValueError('An explicit CPU author child cap is required')
    os.environ[AUTHOR_AS_CAP_ENV] = str(author_bytes)
    if gpu_helper_bytes is None:
        os.environ.pop(GPU_AS_CAP_ENV, None)
    else:
        os.environ[GPU_AS_CAP_ENV] = str(gpu_helper_bytes)


def effective_child_address_space(policy):
    """Resolve a requested child cap without lifting any declared boundary."""
    key = AUTHOR_AS_CAP_ENV if policy.child_scope == 'author' else GPU_AS_CAP_ENV
    value = os.environ.get(key)
    if value is None:
        if policy.child_scope == 'gpu-helper' and AUTHOR_AS_CAP_ENV in os.environ:
            raise ValueError('A study GPU helper needs its separate explicit address-space cap')
        configured = None
    else:
        if not value or len(value) > 19 or not value.isdecimal() or not 0 < int(value) <= 2**63 - 1:
            raise ValueError('Malformed trusted reference child address-space cap')
        configured = int(value)
    effective = (
        min(policy.child_address_space_bytes, configured)
        if configured is not None
        else policy.child_address_space_bytes
    )
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        effective = min(effective, hard)
    if effective <= 0:
        raise MemoryError('Ancestor address-space allowance cannot launch a reference child')
    return effective, configured


@dataclass(frozen=True)
class ReferencePolicy:
    label: str
    cpu_seconds: int = 90
    child_address_space_bytes: int = 1 << 30
    max_stream_bytes: int = 32 << 20
    max_transient_bytes: int = 96 << 20
    max_binary_bytes: int = 64 << 20
    max_work_bytes: int = 2 << 30
    input_copies: int = 4
    little_endian: bool = False
    return_source_bound: bool = False
    max_scalar_trajectories: int | None = None
    child_scope: str = 'author'

    def __post_init__(self):
        if self.child_scope not in ('author', 'gpu-helper'):
            raise ValueError('Reference child scope must be author or gpu-helper')
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError('Reference policy requires an engine label')
        for name in (
            'cpu_seconds',
            'child_address_space_bytes',
            'max_stream_bytes',
            'max_transient_bytes',
            'max_binary_bytes',
            'max_work_bytes',
            'input_copies',
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(name + ' must be a positive integer')
        if type(self.little_endian) is not bool or type(self.return_source_bound) is not bool:
            raise ValueError('Reference policy flags must be booleans')
        if self.max_scalar_trajectories is not None and (
            type(self.max_scalar_trajectories) is not int or self.max_scalar_trajectories <= 0
        ):
            raise ValueError('max_scalar_trajectories must be a positive integer')


class Budget:
    def __init__(self, wall_seconds, *, label='Reference', cpu_seconds=90):
        if (
            isinstance(wall_seconds, bool)
            or not isinstance(wall_seconds, (int, float))
            or not math.isfinite(wall_seconds)
            or wall_seconds <= 0
        ):
            raise ValueError('wall_seconds must be finite and positive')
        self.deadline = time.monotonic() + wall_seconds
        self.start_cpu = self.cpu()
        self.commands = []
        self.child_limits = []
        self.label, self.cpu_seconds = label, cpu_seconds

    @staticmethod
    def cpu():
        a, b = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime

    def remaining(self):
        wall = self.deadline - time.monotonic()
        cpu = self.cpu_seconds - (self.cpu() - self.start_cpu)
        if wall <= 0 or cpu < 1:
            raise TimeoutError(self.label + ' whole-candidate CPU/wall budget exhausted')
        return wall, max(1, math.floor(cpu))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def _read_child_limits(path, requested):
    """Read a bounded launcher's actual-cap receipt, including failed commands."""
    import json

    if not path.is_file() or not 0 < path.stat().st_size <= 4096:
        raise ValueError('Reference launcher did not provide bounded actual-limit telemetry')
    actual = json.loads(path.read_bytes())
    names = (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMBA_NUM_THREADS',
        'OMP_THREAD_LIMIT',
    )
    if (
        not isinstance(actual, dict)
        or actual.get('schema') != 1
        or actual.get('stage') != 'limits-applied-before-author-exec'
        or type(actual.get('pid')) is not int
        or actual['pid'] < 1
        or not isinstance(actual.get('affinity'), list)
        or len(actual['affinity']) != 1
        or type(actual['affinity'][0]) is not int
        or actual['affinity'][0] < 0
        or actual.get('thread_env') != {name: '1' for name in names}
        or not isinstance(actual.get('limits'), dict)
        or set(actual['limits']) != set(requested)
    ):
        raise ValueError('Reference launcher actual-limit telemetry identity is invalid')
    for name, maximum in requested.items():
        pair = actual['limits'][name]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(value) is not int for value in pair)
            or not 0 < pair[0] == pair[1] <= maximum
        ):
            raise ValueError('Reference launcher actual resource cap exceeds request')
    return actual


@dataclass(frozen=True)
class ReferenceRuntime:
    policy: ReferencePolicy

    def __post_init__(self):
        if not isinstance(self.policy, ReferencePolicy):
            raise TypeError('Expected ReferencePolicy')

    def budget(self, wall_seconds):
        return Budget(wall_seconds, label=self.policy.label, cpu_seconds=self.policy.cpu_seconds)

    def binary(self, path):
        path = Path(path).resolve(strict=True)
        if (
            not path.is_file()
            or not os.access(path, os.X_OK)
            or not 0 < path.stat().st_size <= self.policy.max_binary_bytes
        ):
            raise ValueError(
                'Expected a bounded executable ' + self.policy.label + ' author binary'
            )
        return path, sha(path)

    def work(self, value):
        if type(value) is not int or not 1 << 20 <= value <= self.policy.max_work_bytes:
            raise ValueError(
                'max_work_bytes must be an integer from 1 MiB to '
                + str(self.policy.max_work_bytes // (1 << 20))
                + ' MiB'
            )
        return value

    def shape(self, shape):
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 3
            or any(type(v) is not int for v in shape)
        ):
            raise ValueError('Expected an explicit mesh source shape')
        n, t, d = shape
        if (
            not 1 <= n <= 8192
            or not 1 <= t <= 4096
            or n * t > 1_048_576
            or d != 3
            or self.policy.max_scalar_trajectories is not None
            and 3 * n > self.policy.max_scalar_trajectories
        ):
            raise ValueError(
                self.policy.label + ' mesh shape exceeds the bounded reference interface'
            )
        return n, t, d

    def inputs(self, X, times, triangles, epsilon, max_work_bytes):
        import numpy as np

        p = self.policy
        if p.little_endian and sys.byteorder != 'little':
            raise ValueError('Pinned ' + p.label + ' binary I/O requires a little-endian host')
        if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3:
            raise ValueError(p.label + ' reference requires float32 XYZ ndarray input')
        n, t, _ = self.shape(list(X.shape))
        if (
            not isinstance(triangles, np.ndarray)
            or triangles.ndim != 2
            or triangles.shape[1] != 3
            or triangles.dtype.kind not in 'iu'
            or not 1 <= len(triangles) <= 16384
        ):
            raise ValueError('Expected bounded integer triangle connectivity')
        own = X.nbytes * p.input_copies + n * t * 16 + len(triangles) * t * 16 + (16 << 20)
        if own > max_work_bytes:
            raise MemoryError(p.label + ' full-field audit preflight exceeds workspace')
        if (
            isinstance(epsilon, (bool, np.bool_))
            or not isinstance(epsilon, (int, float, np.number))
            or not math.isfinite(float(epsilon))
            or epsilon <= 0
        ):
            raise ValueError('epsilon must be finite and positive')
        if (
            triangles.min() < 0
            or triangles.max() >= n
            or np.any(triangles[:, 0] == triangles[:, 1])
            or np.any(triangles[:, 1] == triangles[:, 2])
            or np.any(triangles[:, 0] == triangles[:, 2])
        ):
            raise ValueError('Triangle indices must name distinct original vertices')
        clock = np.asarray(times)
        if (
            clock.shape != (t,)
            or clock.dtype != np.float64
            or not np.all(np.isfinite(clock))
            or not np.all(clock[1:] > clock[:-1])
        ):
            raise ValueError('Expected exact float64 strictly increasing timestamps')
        peak = 0.0
        for first in range(0, n, 128):
            chunk = X[first : first + 128]
            if not np.all(np.isfinite(chunk)):
                raise ValueError(p.label + ' mesh reference requires every vertex at every time')
            if p.return_source_bound:
                peak = max(peak, float(np.max(np.abs(chunk))))
        result = (
            np.ascontiguousarray(clock, dtype='<f8'),
            np.ascontiguousarray(triangles, dtype='<u4'),
        )
        return (
            (*result, math.nextafter(max(1.0, peak), math.inf), own)
            if p.return_source_bound
            else (*result, own)
        )

    def run(self, command, directory, budget, file_limit):
        wall, cpu = budget.remaining()
        p = self.policy
        child_as, configured_as = effective_child_address_space(p)
        file_limit = min(p.max_stream_bytes, int(file_limit))
        if file_limit < 1:
            raise MemoryError(p.label + ' stream/disk allowance exhausted')
        file_limit = max(64 << 10, file_limit)
        env = dict(os.environ)
        for name in (
            'OPENBLAS_NUM_THREADS',
            'OMP_NUM_THREADS',
            'MKL_NUM_THREADS',
            'NUMBA_NUM_THREADS',
            'OMP_THREAD_LIMIT',
        ):
            env[name] = '1'
        log = Path(directory) / 'author.log'
        if log.exists():
            raise ValueError(p.label + ' log path must be fresh')
        author_argv = [str(a) for a in command]
        if not author_argv or not author_argv[0] or any('\0' in item for item in author_argv):
            raise ValueError(p.label + ' author command must contain valid literal arguments')
        budget.commands.append(author_argv)
        launcher = Path(__file__).with_name('reference_exec.py').resolve(strict=True)
        fd, receipt = tempfile.mkstemp(prefix='author-limits-', suffix='.json', dir=directory)
        os.close(fd)
        receipt = Path(receipt).resolve()
        env['TRAJECTORY_REFERENCE_LIMITS_PATH'] = str(receipt)
        command = [
            sys.executable,
            '-S',
            str(launcher),
            str(child_as),
            str(cpu),
            str(file_limit),
            '--',
            *author_argv,
        ]
        requested = dict(address_space_bytes=child_as, cpu_seconds=cpu, file_size_bytes=file_limit)
        observation = dict(
            command_index=len(budget.commands) - 1,
            resource_scope=p.child_scope,
            policy_address_space_bytes=p.child_address_space_bytes,
            caller_address_space_cap_bytes=configured_as,
            requested=requested,
            known=False,
            actual=None,
            reason='launcher receipt missing',
        )
        started = time.monotonic()
        try:
            with log.open('xb') as handle:
                run = subprocess.run(
                    command,
                    cwd=directory,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=wall,
                    check=False,
                )
            elapsed = time.monotonic() - started
            if run.returncode:
                with log.open('rb') as handle:
                    handle.seek(max(0, log.stat().st_size - 2048))
                    reason = handle.read(2048).decode(errors='replace')
                raise RuntimeError(f'{p.label} author executable exited {run.returncode}: {reason}')
            actual = _read_child_limits(receipt, requested)
            observation.update(known=True, actual=actual, reason=None)
            if (
                sum(q.stat().st_size for q in Path(directory).iterdir() if q.is_file())
                > p.max_transient_bytes
            ):
                raise MemoryError(
                    p.label
                    + ' temporary files exceed '
                    + str(p.max_transient_bytes // (1 << 20))
                    + ' MiB'
                )
            budget.remaining()
            return elapsed
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(
                p.label + ' author command exceeded whole-candidate wall deadline'
            ) from error
        finally:
            if not observation['known']:
                try:
                    observation.update(
                        known=True, actual=_read_child_limits(receipt, requested), reason=None
                    )
                except (OSError, ValueError, TypeError, KeyError) as error:
                    observation['reason'] = type(error).__name__ + ': ' + str(error)
            budget.child_limits.append(observation)
            receipt.unlink(missing_ok=True)
            log.unlink(missing_ok=True)
