"""The rank of a linear base, read from the spectrum of the motion.

A linear base of rank k is followed by a correction for every sample it leaves
outside the tolerance. A low rank is a small model and many corrections, a
high rank the opposite, and where the sum is smallest depends on how fast the
singular values of the field fall and on the tolerance. One decomposition
gives the truncation at every rank, so the sum can be estimated for a grid of
ranks before anything is encoded.

The estimate is an entropy count with no fitted constant:

- the model: the zero-order entropy of each quantized coefficient column and
  of the time differences of each quantized curve;
- the corrections: which samples are outside the tolerance (the binary
  entropy of their share) and the zero-order entropy of their lattice values.

It overstates the bytes the coders reach (they predict coefficients from
neighbouring rows) but orders ranks as the measured archives do. The grid is
walked upwards for each coefficient step and stops where the model alone
costs more than the best sum found, which changes no result.

No numerical package is imported at module level.
"""

from __future__ import annotations

import math

# Half-octave steps. The top is where the base's integer products stay exact.
GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
MAX_RANK = GRID[-1]
_ROWS = 1024
_BINS = 1 << 22


def _count_bits(counts, size):
    """The entropy of ``size`` values that fall into bins of these counts, in bits."""
    import numpy as np

    counts = counts[counts > 0]
    return float(-(counts * np.log2(counts / size)).sum())


def _entropy_bits(values):
    """Total zero-order entropy of an integer array, in bits."""
    import numpy as np

    values = values.ravel()
    if not values.size:
        return 0.0
    low = int(values.min())
    span = int(values.max()) - low + 1
    if span <= _BINS:
        counts = np.bincount((values - low).astype(np.int64, copy=False), minlength=span)
    else:
        counts = np.unique(values, return_counts=True)[1]
    return _count_bits(counts, values.size)


def _binary_bits(count, total):
    if count in (0, total):
        return 0.0
    p = count / total
    return total * -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _square_limit(epsilon):
    """The largest double whose square root does not exceed ``epsilon``."""
    limit = epsilon * epsilon
    while math.sqrt(limit) > epsilon:
        limit = math.nextafter(limit, 0.0)
    while math.sqrt(math.nextafter(limit, math.inf)) <= epsilon:
        limit = math.nextafter(limit, math.inf)
    return limit


def _correction_bits(residual, t, limit, correction_step, outside):
    """Samples outside the tolerance and the entropy of their lattice values.

    A sample is outside where its squared norm exceeds ``limit``. The values
    are counted block by block in one histogram around zero, wide enough for
    the largest norm; a field too wide for it is counted from the values
    themselves. ``outside`` is a boolean buffer of ``(rows, t)``.
    """
    import numpy as np

    n = len(residual)
    peak = 0.0
    for first in range(0, n, _ROWS):
        block = residual[first : first + _ROWS].reshape(-1, t, 3)
        x, y, z = block[:, :, 0], block[:, :, 1], block[:, :, 2]
        # In this order the sum is the one a reduction over the axis forms.
        square = x * x
        square += y * y
        square += z * z
        np.greater(square, limit, out=outside[first : first + _ROWS])
        peak = max(peak, float(square.max(initial=0.0)))
    count = int(np.count_nonzero(outside))
    if not count:
        return 0, 0.0
    # No coordinate is longer than the norm of its sample.
    reach = math.sqrt(peak) / correction_step + 2
    bins = 2 * int(reach) + 1 if reach < _BINS else _BINS + 1
    histogram = np.zeros(bins, np.int64) if bins <= _BINS else None
    values = []
    for first in range(0, n, _ROWS):
        rows = np.flatnonzero(outside[first : first + _ROWS])
        if not rows.size:
            continue
        value = residual[first : first + _ROWS].reshape(-1, 3)[rows]
        value /= correction_step
        np.rint(value, out=value)
        if histogram is None:
            values.append(value.astype(np.int64))
            continue
        value += bins // 2
        counted = np.bincount(value.ravel().astype(np.intp))
        histogram[: len(counted)] += counted
    if histogram is None:
        return count, _entropy_bits(np.concatenate(values))
    return count, _count_bits(histogram, 3 * count)


def choose(a, coefficients, curves, bits, epsilon, factors, correction_step, *, max_model_bytes):
    """The rank with the smallest estimated model and corrections; ``(rank, record)``.

    ``a`` is the centred field as ``(rows, 3 * frames)`` float64,
    ``coefficients`` its projection on the leading singular directions and
    ``curves`` those directions as the integers the model stores, at ``bits``
    binary digits each. ``factors`` are the coefficient steps the caller will
    measure, in tolerances, and ``correction_step`` the lattice of the
    correction that follows. A rank whose estimated model exceeds
    ``max_model_bytes`` is not offered.
    """
    import numpy as np

    n, columns = a.shape
    t = columns // 3
    top = coefficients.shape[1]
    grid = [rank for rank in GRID if rank <= top] or [top]
    decoded = curves / (2.0 ** bits.astype(np.float64))[:, None]
    curve_bits = np.cumsum(
        [
            _entropy_bits(np.diff(row.reshape(t, 3), axis=0, prepend=0).astype(np.int64))
            for row in curves[: grid[-1]]
        ]
    )
    limit = _square_limit(float(epsilon))
    residual = np.empty_like(a)
    product = np.empty_like(a)
    outside = np.empty((n, t), bool)
    best = None
    evaluated = 0
    for factor in factors:
        step = float(epsilon) * factor
        np.copyto(residual, a)
        done, weight_bits = 0, 0.0
        for rank in grid:
            weights = np.rint(coefficients[:, done:rank] / step)
            weight_bits += sum(_entropy_bits(column.astype(np.int64)) for column in weights.T)
            model = weight_bits + curve_bits[rank - 1]
            if model > 8 * max_model_bytes or best is not None and model >= best[0]:
                # Every higher rank has a larger model still.
                break
            weights *= step
            np.matmul(weights, decoded[done:rank], out=product)
            residual -= product
            done = rank
            count, value_bits = _correction_bits(residual, t, limit, correction_step, outside)
            total = model + _binary_bits(count, n * t) + value_bits
            evaluated += 1
            if best is None or total < best[0]:
                best = (total, rank, factor, count / (n * t), model)
    if best is None:
        raise MemoryError('No rank of the linear base fits its model cap')
    total, rank, factor, corrected, model = best
    return rank, dict(
        rank=rank,
        estimated_bytes=total / 8,
        estimated_model_bytes=model / 8,
        estimated_corrected_fraction=corrected,
        coefficient_step_tolerances=factor,
        ranks_offered=len(grid),
        estimates=evaluated,
    )
