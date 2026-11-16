"""Integer rows predicted from the rows a mesh says are their neighbours.

A base stores integers for every vertex: its coefficients on the shared
curves. On a surface these vary slowly from a vertex to the next, and the
triangle list, which a mesh archive carries exactly anyway, says which
vertices are next to each other. This module turns that into a predictor
with nothing to store:

- ``earlier_neighbours`` lists, for every stored row, the rows that share a
  triangle edge with it and come before it in the stored order;
- ``nearest_earlier`` does the same without triangles: the few earlier rows
  nearest to a row in the columns the decoder already has (the leading
  coefficients of a point field are close to its positions);
- ``residuals`` subtracts from every row the rounded mean of those rows
  (nothing where a row has none);
- ``restore`` adds it back row by row, each prediction formed from rows that
  are already restored.

Everything is 64-bit integer arithmetic with one floor division, so the
round trip is exact on every machine. Whether the residuals are smaller than
the rows themselves is for the caller to measure.

No numerical package is imported at module level.
"""

from __future__ import annotations

import hashlib

MAX_ROWS = 1 << 16
MAX_VALUE = 1 << 40
# The last graph of ``nearest_earlier`` by the content of its input: an encoder
# that decodes the model it has just written asks for the same graph again.
_last = None


def earlier_neighbours(faces, rows, order=None):
    """``(starts, indices)``: the edge neighbours of each stored row that precede it.

    ``faces`` is an integer ``(faces, 3)`` array over the original rows.
    ``order`` gives the stored order when it differs: stored row ``i`` is
    original row ``order[i]``. Neighbours of row ``i`` are
    ``indices[starts[i]:starts[i + 1]]``, ascending and without repeats.
    """
    import numpy as np

    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError('Row prediction needs a bounded number of rows')
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('Row prediction needs integer (faces, 3) triangles')
    corners = faces.astype(np.int64)
    if len(corners) and (corners.min() < 0 or corners.max() >= rows):
        raise ValueError('Triangle corners lie outside the rows')
    if order is not None:
        order = np.asarray(order, dtype=np.int64)
        if order.shape != (rows,) or not np.array_equal(np.sort(order), np.arange(rows)):
            raise ValueError('Row order must name each row exactly once')
        stored = np.empty(rows, np.int64)
        stored[order] = np.arange(rows)
        corners = stored[corners]
    a = np.concatenate([corners[:, 0], corners[:, 1], corners[:, 2]])
    b = np.concatenate([corners[:, 1], corners[:, 2], corners[:, 0]])
    later, earlier = np.maximum(a, b), np.minimum(a, b)
    keep = later != earlier
    pairs = np.unique(later[keep] * rows + earlier[keep])
    starts = np.searchsorted(pairs // rows, np.arange(rows + 1)).astype(np.int64)
    return starts, np.ascontiguousarray(pairs % rows)


def nearest_earlier(lead, count):
    """``(starts, indices)``: for each row, the ``count`` earlier rows nearest in ``lead``.

    ``lead`` is an integer ``(rows, columns)`` array that is known for every row
    before the predicted columns are read. Distances are exact (integers that
    double precision holds without rounding) and equal distances go to the
    earlier row, so encoder and decoder build the same graph on every machine. Row ``i`` has ``min(i, count)``
    neighbours, ascending.
    """
    import numpy as np

    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError('Row prediction needs 1 to 16 nearest rows')
    wide = _values(lead)
    rows, columns = wide.shape
    if not 1 <= columns <= 8 or np.abs(wide).max(initial=0) > 1 << 24:
        raise ValueError('Leading columns exceed the exact distance range')
    global _last
    key = (count, wide.shape, hashlib.sha256(np.ascontiguousarray(wide).tobytes()).digest())
    if _last is not None and _last[0] == key:
        return _last[1]
    starts = np.minimum(np.arange(rows + 1), count)
    starts = np.concatenate([[0], np.cumsum(starts[:-1])]).astype(np.int64)
    parts = [np.arange(row) for row in range(min(rows, count + 1))]
    # Every square, product and sum below is an integer under 2**53, so the
    # double-precision distances are exact whatever the order of summation.
    exact = wide.astype(np.float64)
    square = np.einsum('ij,ij->i', exact, exact)
    # Small blocks keep one block's distances inside the cache.
    block = max(1, min(64, (1 << 16) // max(rows, 1)))
    for first in range(count + 1, rows, block):
        stop = min(first + block, rows)
        distance = square[first:stop, None] + square[None, :stop]
        distance -= 2.0 * (exact[first:stop] @ exact[:stop].T)
        # A row may only use the rows before it.
        distance[np.arange(stop)[None, :] >= np.arange(first, stop)[:, None]] = np.inf
        # Rows up to the count-th smallest distance. Where several rows lie
        # exactly on it, the earliest that fit are taken.
        limit = np.partition(distance, count - 1, axis=1)[:, count - 1 : count]
        chosen = distance <= limit
        for row in np.flatnonzero(chosen.sum(axis=1) != count):
            inside = distance[row] < limit[row]
            on = np.flatnonzero(distance[row] == limit[row])[: count - int(inside.sum())]
            chosen[row] = inside
            chosen[row, on] = True
        parts.append(np.nonzero(chosen)[1])
    indices = np.concatenate(parts).astype(np.int64)
    if len(indices) != starts[-1]:
        raise ValueError('Nearest earlier rows could not be listed')
    starts.flags.writeable = indices.flags.writeable = False
    _last = (key, (starts, indices))
    return starts, indices


def _graph(graph, rows):
    import numpy as np

    starts, indices = graph
    if (
        not isinstance(starts, np.ndarray)
        or not isinstance(indices, np.ndarray)
        or starts.dtype != np.int64
        or indices.dtype != np.int64
        or starts.shape != (rows + 1,)
        or starts[0] != 0
        or starts[-1] != len(indices)
        or np.any(np.diff(starts) < 0)
        or np.any(indices < 0)
        or np.any(indices >= np.repeat(np.arange(rows), np.diff(starts)))
    ):
        raise ValueError('Row neighbours must precede the rows they predict')
    return starts, indices


def _values(values):
    import numpy as np

    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 2
        or values.dtype.kind not in 'iu'
        or not 1 <= len(values) <= MAX_ROWS
    ):
        raise ValueError('Row prediction needs a bounded integer (rows, columns) array')
    wide = values.astype(np.int64)
    if np.abs(wide).max(initial=0) > MAX_VALUE:
        raise ValueError('Row prediction values exceed their exact range')
    return wide


def residuals(values, graph):
    """``values`` minus the rounded mean of each row's earlier neighbours, as int64."""
    import numpy as np

    wide = _values(values)
    starts, indices = _graph(graph, len(wide))
    count = np.diff(starts)[:, None]
    # Sums over each row's neighbours, as differences of one running sum.
    running = np.concatenate(
        [np.zeros((1, wide.shape[1]), np.int64), np.cumsum(wide[indices], axis=0)]
    )
    total = running[starts[1:]] - running[starts[:-1]]
    return wide - np.where(count > 0, (2 * total + count) // np.maximum(2 * count, 1), 0)


def restore(stored, graph):
    """The inverse of ``residuals``: every row from rows already restored.

    Rows are restored in waves: a row belongs to the wave after the last of
    its neighbours, so each wave is one vectorized step.
    """
    import numpy as np

    out = _values(stored).copy()
    starts, indices = _graph(graph, len(out))
    count = np.diff(starts)
    wave = [0] * len(out)
    lower, upper, near = starts[:-1].tolist(), starts[1:].tolist(), indices.tolist()
    for row in np.flatnonzero(count).tolist():
        wave[row] = 1 + max(wave[i] for i in near[lower[row] : upper[row]])
    wave = np.asarray(wave)
    order = np.argsort(wave, kind='stable')
    bounds = np.searchsorted(wave[order], np.arange(1, int(wave.max(initial=0)) + 2))
    for first, last in zip(bounds[:-1], bounds[1:]):
        rows = order[first:last]
        size = count[rows]
        # The neighbours of this wave's rows, row after row.
        offsets = np.concatenate([[0], np.cumsum(size)[:-1]])
        take = np.arange(int(size.sum())) - np.repeat(offsets, size) + np.repeat(starts[rows], size)
        total = np.add.reduceat(out[indices[take]], offsets, axis=0)
        out[rows] += (2 * total + size[:, None]) // (2 * size[:, None])
    if np.abs(out).max(initial=0) > MAX_VALUE:
        raise ValueError('Restored rows exceed their exact range')
    return out
