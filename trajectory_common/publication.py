"""Atomic publication of a new owned output directory without replacement."""

from __future__ import annotations

import errno
import os


def publish_directory(stage, target):
    """Atomically rename staging to a new target; never replace another owner."""
    # os.rename can replace an existing empty directory. Linux RENAME_NOREPLACE
    # provides the required atomic no-clobber publication, including races.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    operation = getattr(libc, 'renameat2', None)
    if operation is None:
        raise RuntimeError('Atomic new-directory publication requires Linux renameat2')
    operation.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    operation.restype = ctypes.c_int
    if operation(-100, os.fsencode(stage), -100, os.fsencode(target), 1):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError('Output appeared before publication: ' + str(target))
        raise OSError(code, os.strerror(code), str(target))
