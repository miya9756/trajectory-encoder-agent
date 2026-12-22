"""Centres within a bound: a cheaper fp16 value near each source centre.

A ``.4evs`` file stores each primitive's spatial mean as three fp16 values,
split into an image of high bytes and one of low bytes, and the low bytes are
nearly random. With a bound, each coordinate is rounded, in the
order-preserving integer domain of fp16 (``planes.half_to_ordered``), to the
coarsest multiple of ``2**j`` (``j <= 12``) whose value stays within
``limit / sqrt(3)`` of the source on that axis; the cleared low bits make the
low-byte image cheaper. A row whose Euclidean move, computed as the audit
computes it, would still exceed its limit keeps its source value. The result is
still fp16, so the format, the decoder and the 4EVER viewer are unchanged.

The limit is in scene units (``'scene'``) or a fraction of the primitive's
smallest spatial scale (``'smallest-axis'``), decoded from its scale codes,
which stay bit-exact. A primitive's centre at time ``t`` is its spatial mean
plus a term of its temporal mean, rotations and scales, all bit-exact, so the
centre moves by the same vector at every time.

Rows are processed in slices of ``ROWS``, so the work is bounded.
"""

from __future__ import annotations

UNITS = ('scene', 'smallest-axis')
MAX_CLEARED_BITS = 12
ROWS = 1 << 16
# float64 and int64 temporaries of one slice, per row (generous).
BYTES_PER_ROW = 3 * 8 * 12


def check(bound, unit):
    """``(bound, unit)`` validated; ValueError otherwise."""
    import math
    from numbers import Real

    if unit not in UNITS:
        raise ValueError('The position bound unit is scene or smallest-axis')
    if isinstance(bound, bool) or not isinstance(bound, Real):
        raise ValueError('The position bound must be a number')
    bound = float(bound)
    if not (math.isfinite(bound) and bound > 0):
        raise ValueError('The position bound must be finite and positive')
    return bound, unit


def limits(scale_codes, bound, unit):
    """The largest Euclidean move of each primitive's centre, from its ``(n, 3)`` scale codes."""
    import numpy as np

    from trajectory_codec.primitives.fever4d import decode_scales

    bound, unit = check(bound, unit)
    if unit == 'scene':
        return np.full(len(scale_codes), bound)
    smallest = np.min(np.stack([decode_scales(scale_codes[:, i]) for i in range(3)], 1), 1)
    return bound * smallest


def _values(patterns):
    import numpy as np

    with np.errstate(invalid='ignore'):  # NaN patterns convert to NaN
        return np.ascontiguousarray(patterns).view(np.float16).astype(np.float64)


def errors(source, moved):
    """Euclidean distance between two ``(n, 3)`` arrays of fp16 centre patterns."""
    import numpy as np

    return np.linalg.norm(_values(moved) - _values(source), axis=1)


def within(source, moved, limit):
    """True for each row whose centre is unchanged or moved by at most its limit."""
    import numpy as np

    with np.errstate(invalid='ignore'):
        return np.all(moved == source, 1) | (errors(source, moved) <= limit)


def _snap_rows(pos, limit):
    import numpy as np

    from trajectory_codec.primitives.planes import half_to_ordered, ordered_to_half

    value = _values(pos)
    axis = limit[:, None] / np.sqrt(3.0)
    ordered = half_to_ordered(pos).astype(np.int64)
    out = ordered.copy()
    with np.errstate(invalid='ignore'):
        for j in range(1, MAX_CLEARED_BITS + 1):
            k = 1 << j
            candidate = np.clip((ordered + k // 2) // k * k, 0, 0xFFFF)
            moved = _values(ordered_to_half(candidate.astype(np.uint16)))
            ok = np.isfinite(value) & np.isfinite(moved) & (np.abs(moved - value) <= axis)
            out = np.where(ok, candidate, out)
    snapped = ordered_to_half(out.astype(np.uint16))
    keep = ~within(pos, snapped, limit)
    snapped[keep] = pos[keep]
    return snapped


def snap(pos, scale_codes, bound, unit, *, deadline=None):
    """fp16 patterns ``(n, 3)`` within the bound of ``pos``, low bits cleared where the bound allows."""
    import time

    import numpy as np

    bound, unit = check(bound, unit)
    pos = np.asarray(pos, np.uint16)
    out = np.empty_like(pos)
    for start in range(0, len(pos), ROWS):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Whole primitive selection deadline exhausted')
        rows = slice(start, start + ROWS)
        out[rows] = _snap_rows(pos[rows], limits(scale_codes[rows], bound, unit))
    return out
