"""Integers as byte planes: the layout the compact side-information packets share.

Signed 64-bit values are zigzag-coded, held in the narrowest unsigned type
that fits the largest of them, and split so that each byte position is one
row. Small values then fill only the first rows, which a general-purpose
compressor stores well. The inverse is exact for every 64-bit integer.

No numerical package is imported at module level.
"""

from __future__ import annotations

WIDTHS = (1, 2, 4, 8)


def planes(values):
    """``uint8[width, count]`` byte planes of zigzag-coded int64 ``values``."""
    import numpy as np

    v = np.asarray(values, np.int64).reshape(-1)
    z = ((v << 1) ^ (v >> 63)).view(np.uint64)
    peak = int(z.max()) if z.size else 0
    width = 1 if peak < 1 << 8 else 2 if peak < 1 << 16 else 4 if peak < 1 << 32 else 8
    raw = z.astype('<u%d' % width).view(np.uint8).reshape(-1, width)
    return np.ascontiguousarray(raw.T)


def integers(value):
    """The int64 values of byte planes written by ``planes``."""
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.uint8
        or value.ndim != 2
        or value.shape[0] not in WIDTHS
    ):
        raise ValueError('Expected uint8 byte planes of width 1, 2, 4 or 8')
    width, count = value.shape
    if not count:
        return np.zeros(0, np.int64)
    z = np.ascontiguousarray(value.T).reshape(-1).view('<u%d' % width).astype(np.uint64)
    return (z >> np.uint64(1)).view(np.int64) ^ -(z & np.uint64(1)).view(np.int64)
