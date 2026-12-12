"""What the operating system can enforce, and what it cannot.

The limits that decide a result are enforced in code and are the same on
every platform: the working-memory accounting of every encoder and decoder,
and the deadlines of a candidate and of a whole search, measured with a
monotonic clock. Around them the system installs backstops that only the
operating system can give: a cap on the address space of the process, on its
CPU time and on the size of a file it writes, one CPU, an alarm that
interrupts a computation at its deadline.

Linux gives all of them, and there a backstop that cannot be installed is an
error, as it always was. macOS refuses an address-space cap and has no CPU
affinity. Windows has neither resource limits nor alarm signals. On those
platforms this module installs what exists, notes what does not, and lets the
program run; ``report()`` goes into the record of a run, so the record says
which backstops were in force.

The module has the calls of the standard ``resource`` module that the system
uses, so a caller imports it under that name. ``TRAJECTORY_LIMITS`` set to
``strict`` or ``portable`` overrides the choice by platform, and
``TRAJECTORY_LIMITS_DISABLE`` (a comma-separated list of capabilities) hides
capabilities so that the portable paths can be tested on Linux.

No numerical package is imported here.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from types import SimpleNamespace

CAPABILITIES = (
    'resource',
    'address_space',
    'cpu_time',
    'file_size',
    'core',
    'affinity',
    'alarm',
    'process_group',
)
DISABLED = frozenset(
    name.strip()
    for name in os.environ.get('TRAJECTORY_LIMITS_DISABLE', '').split(',')
    if name.strip()
)
if not DISABLED <= set(CAPABILITIES):
    raise ValueError('TRAJECTORY_LIMITS_DISABLE names an unknown capability')

try:
    import resource as _resource
except ImportError:  # Windows
    _resource = None
if 'resource' in DISABLED:
    _resource = None

if _resource is not None:
    RLIM_INFINITY = _resource.RLIM_INFINITY
    RLIMIT_AS, RLIMIT_CPU = _resource.RLIMIT_AS, _resource.RLIMIT_CPU
    RLIMIT_FSIZE, RLIMIT_CORE = _resource.RLIMIT_FSIZE, _resource.RLIMIT_CORE
    RUSAGE_SELF, RUSAGE_CHILDREN = _resource.RUSAGE_SELF, _resource.RUSAGE_CHILDREN
else:
    RLIM_INFINITY = -1
    RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE, RLIMIT_CORE = 'as', 'cpu', 'fsize', 'core'
    RUSAGE_SELF, RUSAGE_CHILDREN = 'self', 'children'
_NAMES = {
    RLIMIT_AS: 'address_space',
    RLIMIT_CPU: 'cpu_time',
    RLIMIT_FSIZE: 'file_size',
    RLIMIT_CORE: 'core',
}
# Flags of os.open that some platforms lack.
NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)
NONBLOCK = getattr(os, 'O_NONBLOCK', 0)
# Signals that end a supervised action.
TERMINATION_SIGNALS = tuple(
    getattr(signal, name) for name in ('SIGTERM', 'SIGXCPU') if hasattr(signal, name)
)

# Capability -> why this process runs without it.
missing = {}
_NOTICE = 'TRAJECTORY_LIMITS_NOTICE_SHOWN'
_alarm = dict(timer=None, handler=None, fired=False, previous=None)


def strict():
    """Whether a backstop that cannot be installed is an error."""
    mode = os.environ.get('TRAJECTORY_LIMITS', '')
    if mode not in ('', 'strict', 'portable'):
        raise ValueError('TRAJECTORY_LIMITS must be strict or portable')
    if mode:
        return mode == 'strict'
    return sys.platform.startswith('linux') and not DISABLED


def _has(name):
    if name in DISABLED:
        return False
    if name in ('address_space', 'cpu_time', 'file_size', 'core'):
        return _resource is not None
    if name == 'affinity':
        return hasattr(os, 'sched_setaffinity') and hasattr(os, 'sched_getaffinity')
    if name == 'alarm':
        return hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer')
    if name == 'process_group':
        return hasattr(os, 'killpg') and hasattr(signal, 'SIGKILL')
    raise ValueError('Unknown capability: ' + str(name))


def getrlimit(kind):
    """``(soft, hard)``; unlimited where the platform has no such limit."""
    if not _has(_NAMES[kind]):
        return (RLIM_INFINITY, RLIM_INFINITY)
    return _resource.getrlimit(kind)


def setrlimit(kind, limits):
    """Install a limit; return whether it is in force.

    Where the platform refuses, a strict process fails as it always did, and a
    portable one notes the limit as missing and goes on.
    """
    name = _NAMES[kind]
    try:
        if not _has(name):
            raise OSError('not available on this platform')
        _resource.setrlimit(kind, limits)
    except (ValueError, OSError) as error:
        if strict():
            raise
        missing[name] = str(error)
        return False
    return True


def getrusage(who):
    """CPU seconds and peak resident memory, the latter in KiB on every platform."""
    if _resource is None:
        import time

        used = time.process_time() if who == RUSAGE_SELF else 0.0
        return SimpleNamespace(ru_utime=used, ru_stime=0.0, ru_maxrss=0)
    usage = _resource.getrusage(who)
    # macOS reports bytes where Linux reports kibibytes.
    scale = 1024 if sys.platform == 'darwin' else 1
    return SimpleNamespace(
        ru_utime=usage.ru_utime, ru_stime=usage.ru_stime, ru_maxrss=usage.ru_maxrss // scale
    )


def affinity():
    """The CPUs this process may run on, sorted, or ``None`` where that is not known."""
    return sorted(os.sched_getaffinity(0)) if _has('affinity') else None


def pin(count=1):
    """Restrict the process to its first ``count`` CPUs; return them, or ``None``."""
    if not _has('affinity'):
        if strict():
            raise OSError('This platform cannot restrict the process to one CPU')
        missing['affinity'] = 'not available on this platform'
        return None
    cpus = sorted(os.sched_getaffinity(0))[:count]
    os.sched_setaffinity(0, cpus)
    return cpus


def _interrupted(signum, frame):
    if _alarm['fired']:
        _alarm['fired'] = False
        return _alarm['handler'](signum, frame)
    raise KeyboardInterrupt


def _fire():
    import _thread

    _alarm['fired'] = True
    _thread.interrupt_main()


def alarm(handler, seconds):
    """Call ``handler(signum, frame)`` in the main thread once ``seconds`` have passed.

    With alarm signals the call interrupts a running computation. Without
    them a timer thread interrupts the main thread instead, which takes effect
    when the interpreter next runs Python code.
    """
    alarm_off()
    if _has('alarm'):
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        return True
    missing['alarm'] = 'the deadline interrupts between Python instructions only'
    _alarm.update(handler=handler, fired=False)
    _alarm['previous'] = signal.signal(signal.SIGINT, _interrupted)
    timer = threading.Timer(seconds, _fire)
    timer.daemon = True
    _alarm['timer'] = timer
    timer.start()
    return False


def alarm_off():
    """Cancel the alarm set by ``alarm``."""
    if _has('alarm'):
        signal.setitimer(signal.ITIMER_REAL, 0)
        return
    timer = _alarm['timer']
    if timer is not None:
        timer.cancel()
        _alarm.update(timer=None, fired=False)
        if _alarm['previous'] is not None:
            signal.signal(signal.SIGINT, _alarm['previous'])
            _alarm['previous'] = None


def kill_group(process):
    """End a supervised child and everything it started."""
    if _has('process_group'):
        os.killpg(process.pid, signal.SIGKILL)
        return
    try:
        process.kill()
    except OSError:
        pass


def rename_noreplace(source, target):
    """Rename ``source`` to ``target`` in one step; refuse a target that exists.

    ``os.rename`` can replace an existing empty directory on Linux and macOS.
    Linux has ``renameat2`` with ``RENAME_NOREPLACE`` and macOS ``renamex_np``
    with ``RENAME_EXCL``: both refuse an existing target, races included.
    Windows never replaces an existing target in ``os.rename``. Elsewhere there
    is no such call and the rename is refused.
    """
    if sys.platform == 'win32':
        os.rename(source, target)
        return
    import ctypes
    import errno

    libc = ctypes.CDLL(None, use_errno=True)
    paths = (os.fsencode(source), os.fsencode(target))
    if sys.platform == 'darwin':
        operation = getattr(libc, 'renamex_np', None)
        argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        arguments = (*paths, 0x4)  # RENAME_EXCL
    else:
        operation = getattr(libc, 'renameat2', None)
        argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        arguments = (-100, paths[0], -100, paths[1], 1)  # AT_FDCWD, RENAME_NOREPLACE
    if operation is None:
        raise OSError(errno.ENOSYS, 'This platform has no rename that refuses an existing target')
    operation.argtypes = argtypes
    operation.restype = ctypes.c_int
    if operation(*arguments):
        code = ctypes.get_errno()
        error = FileExistsError if code == errno.EEXIST else OSError
        raise error(code, os.strerror(code), str(target))


def report():
    """What goes into the record of a run."""
    return dict(
        platform=sys.platform,
        mode='strict' if strict() else 'portable',
        not_enforced=dict(sorted(missing.items())),
    )


def notice(program='trajectory'):
    """Say once, on stderr, which backstops this platform does not give."""
    if not _has('alarm'):
        missing.setdefault('alarm', 'the deadline interrupts between Python instructions only')
    if not missing or os.environ.get(_NOTICE):
        return
    os.environ[_NOTICE] = '1'
    names = dict(
        address_space='an address-space cap',
        cpu_time='a CPU-time cap',
        file_size='a file-size cap',
        core='core-dump suppression',
        affinity='CPU pinning',
        alarm='an interrupting deadline',
    )
    listed = ', '.join(names[name] for name in sorted(missing) if name in names)
    print(
        '%s: this platform does not provide %s; working-memory caps and deadlines '
        'are enforced in code and still apply' % (program, listed),
        file=sys.stderr,
    )
