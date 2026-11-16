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

MAX_ROWS = 1 << 16
MAX_VALUE = 1 << 40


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
    before the predicted columns are read. Distances are exact 64-bit sums of
    squares and equal distances go to the earlier row, so encoder and decoder
    build the same graph on every machine. Row ``i`` has ``min(i, count)``
    neighbours, ascending.
    """
    import numpy as np

    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError('Row prediction needs 1 to 16 nearest rows')
    wide = _values(lead)
    rows, columns = wide.shape
    if not 1 <= columns <= 8 or np.abs(wide).max(initial=0) > 1 << 28:
        raise ValueError('Leading columns exceed the exact distance range')
    starts = np.minimum(np.arange(rows + 1), count)
    starts = np.concatenate([[0], np.cumsum(starts[:-1])]).astype(np.int64)
    indices = np.empty(int(starts[-1]), np.int64)
    far = np.iinfo(np.int64).max
    for first in range(0, rows, 256):
        stop = min(first + 256, rows)
        gap = wide[first:stop, None, :] - wide[None, :stop, :]
        distance = np.einsum('ijk,ijk->ij', gap, gap)
        # A row may only use the rows before it.
        distance[np.arange(stop)[None, :] >= np.arange(first, stop)[:, None]] = far
        for row in range(max(first, 1), stop):
            earlier = distance[row - first, :row]
            if row <= count:
                near = np.arange(row)
            else:
                limit = np.partition(earlier, count - 1)[count - 1]
                inside = np.flatnonzero(earlier < limit)
                ties = np.flatnonzero(earlier == limit)[: count - len(inside)]
                near = np.sort(np.concatenate([inside, ties]))
            indices[starts[row] : starts[row + 1]] = near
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
    """The inverse of ``residuals``: every row from rows already restored."""
    import numpy as np

    out = _values(stored).copy()
    starts, indices = _graph(graph, len(out))
    for row in np.flatnonzero(np.diff(starts)):
        near = indices[starts[row] : starts[row + 1]]
        out[row] += (2 * out[near].sum(axis=0) + len(near)) // (2 * len(near))
    if np.abs(out).max(initial=0) > MAX_VALUE:
        raise ValueError('Restored rows exceed their exact range')
    return out
