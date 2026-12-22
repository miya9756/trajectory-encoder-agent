"""Which rows move, and the order rows are stored in.

``motion`` streams the dense fields in row chunks and returns, for every row,
the largest distance of any frame from frame 0, for the position and for the
rotation vector. ``static_rows`` keeps a row static when both stay within half
the bound and the frame-0 state, as the static part decodes it, lies within
the whole bound of every frame. ``stored_order`` places the static rows first,
then the moving rows, each group along a Morton curve of frame-0 positions,
so neighbours in the file, in a tile and on a texture are near in space.

No numerical package is imported at module level.
"""

from __future__ import annotations

CHUNK_BYTES = 64 << 20
# The bound check of TEA's sparse stage: different exact norms may differ in the last bit.
LIMIT_FRACTION = 1 - 1e-9


def chunk_rows(frames, width=3, itemsize=4):
    return max(1, CHUNK_BYTES // (frames * width * itemsize))


def motion(sources, *, deadline=None):
    """Per field, float64 per row: the largest distance of any frame from frame 0.

    ``sources`` maps field names to ``(rows, frames, 3)`` arrays or memory maps.
    """
    import time

    import numpy as np

    first_source = next(iter(sources.values()))
    n, frames, _ = first_source.shape
    out = {name: np.empty(n) for name in sources}
    step = chunk_rows(frames)
    for first in range(0, n, step):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError('Motion statistics deadline exhausted')
        for name, source in sources.items():
            block = np.asarray(source[first : first + step], np.float64)
            if not np.isfinite(block).all():
                raise ValueError('The fields must be finite')
            out[name][first : first + step] = np.sqrt(
                ((block - block[:, :1]) ** 2).sum(axis=2)
            ).max(axis=1)
    return out


def static_candidates(deviation, epsilon):
    """Rows whose every field stays within half its bound of frame 0."""
    import numpy as np

    names = list(deviation)
    keep = deviation[names[0]] <= epsilon[names[0]] / 2
    for name in names[1:]:
        keep = keep & (deviation[name] <= epsilon[name] / 2)
    return np.flatnonzero(keep)


def static_rows(sources, epsilon, deviation, *, deadline=None):
    """``(mask, grids)``: the rows kept static and the grids of their frame-0 state."""
    import time

    import numpy as np

    from trajectory_codec.splats.reference import quantize, static_grid

    candidates = static_candidates(deviation, epsilon)
    n = len(next(iter(deviation.values())))
    mask = np.zeros(n, bool)
    if not len(candidates):
        return mask, None
    first = {name: np.asarray(src[candidates, 0], np.float64) for name, src in sources.items()}
    grids = {name: static_grid(first[name], epsilon[name] / 2) for name in sources}
    keep = np.ones(len(candidates), bool)
    frames = next(iter(sources.values())).shape[1]
    step = chunk_rows(frames)
    for name, source in sources.items():
        decoded = quantize(first[name], *grids[name])[1].astype(np.float64)
        limit = epsilon[name] * LIMIT_FRACTION
        for at in range(0, len(candidates), step):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError('Static row check deadline exhausted')
            rows = candidates[at : at + step]
            block = np.asarray(source[rows], np.float64)
            distance = np.sqrt(((block - decoded[at : at + step, None, :]) ** 2).sum(axis=2))
            keep[at : at + step] &= distance.max(axis=1) <= limit
    mask[candidates[keep]] = True
    return mask, grids


def morton(points):
    """Row order along a 21-bit Morton curve of ``points`` inside their 0.1 % to 99.9 % box."""
    import numpy as np

    if not len(points):
        return np.zeros(0, np.int64)
    p = points.astype(np.float64)
    low = np.percentile(p, 0.1, axis=0)
    span = np.percentile(p, 99.9, axis=0) - low
    span[span <= 0] = 1.0
    cell = np.clip((p - low) / span * (2**21 - 1), 0, 2**21 - 1).astype(np.uint64)
    code = np.zeros(len(p), np.uint64)
    for bit in range(21):
        for axis in range(3):
            code |= ((cell[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return np.argsort(code, kind='stable')


def stored_order(first_position, static_mask):
    """For every stored row the original row: static rows first, each group on a Morton curve."""
    import numpy as np

    static = np.flatnonzero(static_mask)
    moving = np.flatnonzero(~static_mask)
    return np.concatenate(
        [static[morton(first_position[static])], moving[morton(first_position[moving])]]
    ).astype(np.int64)
