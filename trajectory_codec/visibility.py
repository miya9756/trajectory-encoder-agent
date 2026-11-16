"""Rows that are observed over the same interval, for per-interval coding.

A row may be visible late, retire early or return after a gap. Each maximal
run of observed frames of a row is one route; routes with the same first and
last frame form a group, a dense block with no hidden sample in it. Groups are
ordered by interval and rows inside a group by original row.

No numerical package is imported at module level.
"""

from __future__ import annotations


def interval_groups(valid, *, max_groups, max_routes):
    """``[(start, stop, rows)]`` sorted by interval, and the total route count."""
    import numpy as np

    valid = np.asarray(valid, dtype=bool)
    rows, frames = valid.shape
    padded = np.zeros((rows, frames + 2), np.int8)
    padded[:, 1:-1] = valid
    # Every run of observed frames has one rising and one falling edge.
    owner, edge = np.nonzero(np.diff(padded, axis=1))
    start, stop, owner = edge[0::2], edge[1::2], owner[0::2]
    total = len(start)
    if total > max_routes:
        raise ValueError('Observed reference row routes exceed fixed limit')
    key, group = np.unique(start * (frames + 1) + stop, return_inverse=True)
    if len(key) > max_groups:
        raise ValueError('Observed reference visibility groups exceed fixed limit')
    order = np.argsort(group, kind='stable')
    bounds = np.searchsorted(group[order], np.arange(len(key) + 1))
    return [
        (int(k // (frames + 1)), int(k % (frames + 1)), owner[order[a:b]].tolist())
        for k, a, b in zip(key, bounds[:-1], bounds[1:])
    ], total
