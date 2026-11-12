"""Pack sparse residual tracks by actual retained control count and motion.

Fitting happens once in original track order. Only integer records are moved;
the inverse permutation restores every track, visibility gap and sample time.
This is a storage heuristic, not a new optimality claim for the temporal DP.
"""

from __future__ import annotations

import numpy as np

from trajectory_codec.native import temporal, ordering, hybrid_common as common


def complexity(arrays, details, valid):
    """Number of stored D-vectors per source track, including run seeds."""
    if details.get('format') != 'polynomial-runs':
        return valid.sum(axis=1, dtype=np.int64)
    track, _, _ = temporal._runs(valid)
    counts = np.zeros(len(valid), np.int64)
    np.add.at(counts, track, np.diff(arrays['run_controls']))
    return counts


def _permutation(a, tracks):
    a = np.asarray(a)
    if (
        a.dtype.kind not in 'iu'
        or a.shape != (tracks,)
        or not np.array_equal(np.sort(a), np.arange(tracks))
    ):
        raise ValueError('Malformed sparse track permutation')
    return a


def repack(arrays, details, valid, order):
    """Reorder complete valid runs without refitting or changing integer values."""
    order = _permutation(order, len(valid))
    if details.get('format') != 'polynomial-runs':
        # Raw fallback is already a safe complete source representation.
        return arrays, details
    track, _, _ = temporal._runs(valid)
    counts = np.bincount(track, minlength=len(valid))
    offsets = np.r_[0, np.cumsum(counts)]
    run_ids = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in order]).astype(
        np.int64
    )
    rs, rc = arrays['run_segments'], arrays['run_controls']
    seg_counts, ctrl_counts = np.diff(rs)[run_ids], np.diff(rc)[run_ids]

    def parts(name, ptr):
        source = arrays[name]
        return (
            np.concatenate([source[ptr[r] : ptr[r + 1]] for r in run_ids])
            if len(run_ids)
            else source[:0].copy()
        )

    result = dict(arrays)
    result.update(
        ends=parts('ends', rs),
        degrees=parts('degrees', rs),
        controls=parts('controls', rc),
        run_segments=np.r_[0, np.cumsum(seg_counts)].astype(np.int64),
        run_controls=np.r_[0, np.cumsum(ctrl_counts)].astype(np.int64),
        track_order=np.asarray(order, np.int32),
    )
    return result, dict(details, track_ordered=True)


def encode(
    X,
    times,
    valid,
    epsilon,
    method='grouped-sparse',
    *,
    temporal_method='greedy-mixed',
    ordering_mode='motion',
    plas_passes=4,
    threads=1,
    max_work_bytes=256 << 20,
    **options,
):
    if method != 'grouped-sparse' or temporal_method not in (
        'greedy-mixed',
        'dp-mixed',
        'greedy-linear',
    ):
        raise ValueError('Unknown grouped sparse method')
    if (
        ordering_mode not in ('morton', 'motion', 'plas')
        or type(plas_passes) is not int
        or not 0 <= plas_passes <= ordering.MAX_PASSES
    ):
        raise ValueError('Grouped sparse ordering or pass budget is invalid')
    common.guard(np.shape(X), max_work_bytes, multiplier=192)
    # Nested residual callers share this option with ordinary temporal codecs.
    ratio = options.pop('quantization_ratio', 1.0)
    arrays, details = temporal.encode(
        X,
        times,
        valid,
        epsilon,
        temporal_method,
        threads=threads,
        max_work_bytes=max_work_bytes,
        quantization_ratio=ratio,
        **options,
    )
    if details.get('format') != 'polynomial-runs':
        return arrays, details
    counts = complexity(arrays, details, valid)
    perm, stats = ordering.order(
        X,
        times,
        valid,
        mode=ordering_mode,
        complexity=counts,
        passes=plas_passes,
        max_work_bytes=max_work_bytes,
    )
    arrays, details = repack(arrays, details, valid, perm)
    details['grouping'] = dict(v=1, basis='stored-control-count', ordering=stats)
    return arrays, details


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=256 << 20):
    common.guard(tuple(details['shape']), max_work_bytes, multiplier=192)
    if details.get('format') == 'raw-fallback':
        if 'track_order' in arrays or 'track_ordered' in details:
            raise ValueError('Raw grouped fallback cannot reorder tracks')
        return temporal.decode(
            arrays, details, times, valid, threads=threads, max_work_bytes=max_work_bytes
        )
    if details.get('format') != 'polynomial-runs' or details.get('track_ordered') is not True:
        raise ValueError('Grouped polynomial payload requires an explicit track permutation')
    perm = _permutation(arrays.get('track_order'), len(valid))
    source = temporal.decode(
        arrays, details, times, valid[perm], threads=threads, max_work_bytes=max_work_bytes
    )
    restored = np.empty_like(source)
    restored[perm] = source
    return restored
