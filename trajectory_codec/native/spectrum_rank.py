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


def _entropy_bits(values):
    """Total zero-order entropy of an integer array, in bits."""
    import numpy as np

    values = values.ravel()
    if not values.size:
        return 0.0
    low = int(values.min())
    span = int(values.max()) - low + 1
    if span <= 1 << 22:
        counts = np.bincount((values - low).astype(np.int64), minlength=span)
        counts = counts[counts > 0]
    else:
        counts = np.unique(values, return_counts=True)[1]
    return float(-(counts * np.log2(counts / values.size)).sum())


def _binary_bits(count, total):
    if count in (0, total):
        return 0.0
    p = count / total
    return total * -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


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
    best = None
    evaluated = 0
    for factor in factors:
        step = float(epsilon) * factor
        residual = a.copy()
        done, weight_bits = 0, 0.0
        for rank in grid:
            weights = np.rint(coefficients[:, done:rank] / step)
            weight_bits += sum(_entropy_bits(column.astype(np.int64)) for column in weights.T)
            model = weight_bits + curve_bits[rank - 1]
            if model > 8 * max_model_bytes or best is not None and model >= best[0]:
                # Every higher rank has a larger model still.
                break
            residual -= (weights * step) @ decoded[done:rank]
            done = rank
            count, values = 0, []
            for first in range(0, n, _ROWS):
                block = residual[first : first + _ROWS].reshape(-1, t, 3)
                outside = np.sqrt((block * block).sum(axis=2)) > epsilon
                count += int(outside.sum())
                values.append(np.rint(block[outside] / correction_step).astype(np.int64))
            total = model + _binary_bits(count, n * t) + _entropy_bits(np.concatenate(values))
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
