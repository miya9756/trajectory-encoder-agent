"""One resource budget: declared workspace, wall deadline and thread count.

Every public entry point validates its workspace with :func:`work_bytes`, so
the default and the bounds are defined once. A :class:`Budget` carries the
three limits together through a search; stages draw from it instead of each
keeping their own deadline arithmetic.

This module imports no numerical package.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

MIN_WORK_BYTES = 1 << 20
DEFAULT_WORK_BYTES = 256 << 20
MAX_WORK_BYTES = 8 << 30
MAX_WALL_SECONDS = 3600
MAX_THREADS = 8


def work_bytes(value, *, maximum=MAX_WORK_BYTES):
    """Return a declared workspace after checking it is an int in 1 MiB..maximum."""
    if type(value) is not int or not MIN_WORK_BYTES <= value <= maximum:
        raise ValueError('max_work_bytes must be an integer from 1 MiB to %d MiB' % (maximum >> 20))
    return value


def wall_seconds(value, *, maximum=MAX_WALL_SECONDS):
    """Return a finite positive wall allowance of at most ``maximum`` seconds."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value <= maximum
    ):
        raise ValueError('wall_seconds must be finite, positive and at most %d' % maximum)
    return float(value)


def thread_count(value, *, maximum=MAX_THREADS):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError('threads must be an integer from 1 to %d' % maximum)
    return value


@dataclass(frozen=True)
class Budget:
    """Workspace bytes, an absolute monotonic deadline (or None) and threads."""

    work_bytes: int = DEFAULT_WORK_BYTES
    deadline: float | None = None
    threads: int = 1

    @classmethod
    def start(cls, max_work_bytes=DEFAULT_WORK_BYTES, wall=None, threads=1):
        """Validate the three limits and start the clock now."""
        return cls(
            work_bytes(max_work_bytes),
            None if wall is None else time.monotonic() + wall_seconds(wall),
            thread_count(threads),
        )

    def remaining(self):
        """Seconds left, or None without a deadline; TimeoutError once it has passed."""
        if self.deadline is None:
            return None
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('Wall deadline exhausted')
        return left

    def reserve(self, held_bytes):
        """The budget left for a stage while ``held_bytes`` stay allocated."""
        if type(held_bytes) is not int or held_bytes < 0:
            raise ValueError('held_bytes must be a non-negative integer')
        left = self.work_bytes - held_bytes
        if left < MIN_WORK_BYTES:
            raise MemoryError('Declared workspace is exhausted by retained data')
        return replace(self, work_bytes=left)
