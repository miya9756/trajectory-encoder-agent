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

    grouped = {}
    total = 0
    for row, mask in enumerate(valid):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
        for start, stop in edges.reshape(-1, 2):
            total += 1
            if total > max_routes:
                raise ValueError('Observed reference row routes exceed fixed limit')
            key = int(start), int(stop)
            if key not in grouped:
                if len(grouped) >= max_groups:
                    raise ValueError('Observed reference visibility groups exceed fixed limit')
                grouped[key] = []
            grouped[key].append(row)
    return [(start, stop, rows) for (start, stop), rows in sorted(grouped.items())], total
