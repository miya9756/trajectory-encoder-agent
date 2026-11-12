"""Bounded C-order NPY input without mapping the complete source file.

Metadata imports remain numerical-runtime free. Callers install process limits
before constructing a reader and retain one reader for an action's lifetime.
"""

from __future__ import annotations

import hashlib
import math
import os
import stat
from numbers import Integral
from pathlib import Path


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(name + ' must be a nonnegative integer')
    result = int(value)
    if result < 0:
        raise ValueError(name + ' must be a nonnegative integer')
    return result


class NpyReader:
    """Sequential C-order .npy input; compatible with the original CLI reader."""

    def __init__(self, path):
        import numpy as np

        self.path = Path(path)
        fd = os.open(self.path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError('NPY input must be a regular file')
            self.handle = os.fdopen(fd, 'rb')
        except BaseException:
            os.close(fd)
            raise
        try:
            version = np.lib.format.read_magic(self.handle)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(self.handle)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(self.handle)
            else:
                raise ValueError('Use a numeric NPY v1/v2 array')
            if fortran or dtype.hasobject:
                raise ValueError('Input must be a C-order plain numerical .npy array')
            self.shape, self.dtype = shape, dtype
            self.remaining = math.prod(shape)
            self.data_offset = self.handle.tell()
            self._stat = self._identity()
            if self._stat[2] - self.data_offset != self.remaining * dtype.itemsize:
                raise ValueError('NPY payload size differs from header')
        except BaseException:
            self.handle.close()
            raise

    def _identity(self):
        value = os.fstat(self.handle.fileno())
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)

    def unchanged(self):
        """Check the open file and its path; replacement cannot hide mutation."""
        value = self.path.stat()
        identity = (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if self._identity() != self._stat or identity != self._stat:
            raise ValueError('NPY input changed during action: ' + str(self.path))

    def read(self, count):
        import numpy as np

        count = _count(count, 'count')
        if count > self.remaining:
            raise ValueError('Input read exceeds declared shape')
        result = np.fromfile(self.handle, dtype=self.dtype, count=count)
        if len(result) != count:
            raise ValueError('Truncated NPY array')
        self.remaining -= count
        return result

    def fingerprint(self, *, deadline=None):
        """Stream a complete file hash through a fixed 1 MiB buffer."""
        import time

        self.unchanged()
        digest = hashlib.sha256()
        position = self.handle.tell()
        try:
            self.handle.seek(0)
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('Deadline exhausted while hashing NPY input')
                data = self.handle.read(1 << 20)
                if not data:
                    break
                digest.update(data)
        finally:
            self.handle.seek(position)
        self.unchanged()
        return dict(
            path=str(self.path.resolve()),
            bytes=self._stat[2],
            sha256=digest.hexdigest(),
            shape=list(self.shape),
            dtype=self.dtype.str,
        )

    def close(self):
        self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class NpyPositionSource(NpyReader):
    """Read exact temporal windows of C-order (vertices, frames, 3) positions.

    A time window occupies a separate byte range in each vertex row. This reader
    copies those ranges directly into one bounded C-order output, without a
    whole-file mapping or allocation proportional to total frame count.
    """

    def __init__(self, path):
        super().__init__(path)
        import numpy as np

        if (
            len(self.shape) != 3
            or self.shape[2] != 3
            or min(self.shape) < 1
            or self.dtype not in (np.dtype('float32'), np.dtype('float64'))
        ):
            self.close()
            raise ValueError(
                'Positions must be a native float32/64 (vertices, frames, 3) NPY array'
            )

    def read_frames(self, start, stop, *, max_work_bytes, deadline=None):
        import numpy as np
        import time

        start, stop = _count(start, 'start'), _count(stop, 'stop')
        n, t, d = self.shape
        if not 0 <= start < stop <= t:
            raise ValueError('Frame window must be a nonempty in-range interval')
        budget = _count(max_work_bytes, 'max_work_bytes')
        size = n * (stop - start) * d * self.dtype.itemsize
        if size + (1 << 20) > budget:
            raise MemoryError('Position window and I/O bookkeeping exceed workspace')
        self.unchanged()
        out = np.empty((n, stop - start, d), self.dtype, order='C')
        row_bytes = (stop - start) * d * self.dtype.itemsize
        old_position = self.handle.tell()
        try:
            for row in range(n):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('Deadline exhausted while reading position window')
                offset = self.data_offset + (row * t + start) * d * self.dtype.itemsize
                target = memoryview(out[row]).cast('B')
                filled = 0
                if not hasattr(os, 'preadv'):
                    self.handle.seek(offset)
                while filled < row_bytes:
                    if hasattr(os, 'preadv'):
                        got = os.preadv(self.handle.fileno(), [target[filled:]], offset + filled)
                    else:
                        got = self.handle.readinto(target[filled:])
                    if not got:
                        raise ValueError('Truncated NPY position window')
                    filled += got
            self.unchanged()
        finally:
            if not hasattr(os, 'preadv'):
                self.handle.seek(old_position)
        return out
