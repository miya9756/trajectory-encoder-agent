"""Stdlib-only post-exec limit setup for an external reference executable.

Called as an absolute script with ``python -S``. Python never executes a
preexec_fn in a forked numerical worker. Limits apply before author code starts;
execvpe replaces this launcher in the same PID and uses no shell.
"""

from __future__ import annotations
import json
import os
import resource
import signal
import sys

TELEMETRY_ENV = 'TRAJECTORY_REFERENCE_LIMITS_PATH'
THREAD_NAMES = (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMBA_NUM_THREADS',
    'OMP_THREAD_LIMIT',
)


def _positive(value):
    if not isinstance(value, str) or not value.isdecimal() or not 0 < int(value) <= 2**63 - 1:
        raise ValueError('Launcher resource limits must be bounded positive integers')
    return int(value)


def apply_limits(address_space, cpu, file_size):
    """Apply requested limits after exec; ancestor hard caps remain authoritative."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    actual = {}
    for name, kind, requested in (
        ('address_space_bytes', resource.RLIMIT_AS, address_space),
        ('cpu_seconds', resource.RLIMIT_CPU, cpu),
        ('file_size_bytes', resource.RLIMIT_FSIZE, file_size),
    ):
        _, hard = resource.getrlimit(kind)
        value = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
        resource.setrlimit(kind, (value, value))
        actual[name] = list(resource.getrlimit(kind))
    return dict(
        schema=1,
        stage='limits-applied-before-author-exec',
        pid=os.getpid(),
        affinity=sorted(os.sched_getaffinity(0)),
        limits=actual,
        thread_env={name: os.environ.get(name) for name in THREAD_NAMES},
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 5 or argv[3] != '--':
        raise ValueError('Expected AS CPU FSIZE -- executable [arguments]')
    address_space, cpu, file_size = map(_positive, argv[:3])
    command = argv[4:]
    if not command or not command[0]:
        raise ValueError('Expected an author executable')
    telemetry = os.environ.pop(TELEMETRY_ENV, None)
    if not telemetry or not os.path.isabs(telemetry):
        raise ValueError('Expected owned absolute limit telemetry path')
    actual = apply_limits(address_space, cpu, file_size)
    raw = json.dumps(actual, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    if len(raw) > 4096:
        raise ValueError('Limit telemetry exceeds bounded receipt size')
    # The runtime precreates this private file. Refuse a symlink replacement.
    fd = os.open(telemetry, os.O_WRONLY | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'wb') as handle:
        handle.write(raw)
        handle.flush()
    # subprocess normally restores these before exec. Python startup ignores
    # some again, so restore them once more for the actual author executable.
    for name in ('SIGPIPE', 'SIGXFZ', 'SIGXFSZ'):
        value = getattr(signal, name, None)
        if value is not None:
            signal.signal(value, signal.SIG_DFL)
    os.execvpe(command[0], command, os.environ)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        print('Reference launcher: ' + str(error), file=sys.stderr)
        raise SystemExit(126)
