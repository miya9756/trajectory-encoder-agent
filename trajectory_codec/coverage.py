"""Explicitly lossy *coverage* policy around an ordinary trajectory packet.

Position error is still bounded at every retained original sample.  A dropped
track is absent: no interpolated replacement is invented, and the packet stores
both original visibility and retained original identities for independent audit.
No coverage change is enabled by default in the public API.
"""

from __future__ import annotations

import math

import numpy as np

from trajectory_codec import container
from trajectory_codec.native import grouped_sparse, hybrid_common, ordering, temporal
from trajectory_common.budget import DEFAULT_WORK_BYTES


_TILE = 256


def _fraction(value):
    if (
        not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, (bool, np.bool_))
        or not 0 < value <= 0.25
        or not math.isfinite(value)
    ):
        raise ValueError('drop_fraction must be finite and in (0,0.25]')
    return float(value)


def _guard(shape, max_work_bytes):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(
            not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 1
            for n in shape
        )
        or shape[0] > np.iinfo(np.int32).max
        or shape[1] > 4096
        or shape[2] not in (2, 3)
        or not isinstance(max_work_bytes, (int, np.integer))
        or isinstance(max_work_bytes, (bool, np.bool_))
        or max_work_bytes < 1 << 20
    ):
        raise ValueError('invalid coverage dimensions or memory budget')
    # Original temporal fit, descriptor ordering, subset gather, nested packet,
    # outer decode/output and mask checks.  There is no pairwise track matrix.
    return hybrid_common.guard(shape, max_work_bytes, multiplier=384)


def _select(X, times, valid, epsilon, fraction, threads, max_work_bytes):
    a, d = temporal.encode(
        X,
        times,
        valid,
        epsilon,
        method='greedy-mixed',
        threads=threads,
        max_work_bytes=max_work_bytes,
        quantization_ratio=1.0,
    )
    counts = grouped_sparse.complexity(a, d, valid)
    # Stable motion locality is used only to spread removals through each tail.
    # The retained inner encoder can subsequently use Morton or bounded PLAS.
    order, _ = ordering.order(
        X, times, valid, mode='motion', complexity=counts, passes=0, max_work_bytes=max_work_bytes
    )
    nonempty = valid.any(axis=1)
    source_nonempty = int(np.count_nonzero(nonempty))
    budget = math.floor(fraction * source_nonempty)
    retained = np.ones(len(X), dtype=bool)
    ids = order[nonempty[order]]
    labels = counts[ids]
    boundaries = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(ids)]
    used = trimmed = eligible = 0
    # Higher control-count buckets have priority, but each complete 256 tile is
    # retained.  A tail action is indivisible, so the global maximum is strict.
    for first, last in zip(boundaries[-2::-1], boundaries[:0:-1]):
        bucket = ids[int(first) : int(last)]
        tail_size = len(bucket) % _TILE
        keep = math.isqrt(tail_size) ** 2
        remove = tail_size - keep
        if not remove:
            continue
        eligible += 1
        if used + remove > budget or source_nonempty - used - remove < 1:
            continue
        tail = bucket[len(bucket) - tail_size :]
        positions = ((np.arange(remove, dtype=np.int64) * 2 + 1) * tail_size) // (2 * remove)
        retained[tail[positions]] = False
        used += remove
        trimmed += 1
    return retained, dict(
        complexity_basis='stored-control-count',
        complexity_method='greedy-mixed',
        ordering='motion',
        tile_capacity=_TILE,
        selection='uniform-positions-in-last-tail',
        eligible_tail_buckets=eligible,
        trimmed_tail_buckets=trimmed,
        global_drop_budget=budget,
    )


def encode_subset(
    X,
    times,
    valid,
    epsilon,
    method,
    *,
    drop_fraction,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    encode_options=None,
):
    """Return a complete packet with an explicit, bounded square-tail policy.

    The complete ordinary packet is an exact full-coverage witness. Return it
    unchanged when no square-tail action fits the budget or the wrapped subset
    does not strictly reduce total bytes. Only nonempty tracks enter the budget;
    existing invisible identities are kept. Callers must never audit a dropped
    output against the full source mask as though it reconstructed those samples.
    """
    from trajectory_codec import api

    fraction = _fraction(drop_fraction)
    _guard(np.shape(X), max_work_bytes)
    if (
        not isinstance(threads, int)
        or isinstance(threads, bool)
        or not 1 <= threads <= 8
        or method == 'coverage-subset'
        or method not in api.METHODS
    ):
        raise ValueError('invalid coverage inner method or thread count')
    if (
        not isinstance(epsilon, (int, float, np.integer, np.floating))
        or isinstance(epsilon, (bool, np.bool_))
        or not 0 < epsilon <= np.finfo(float).max
    ):
        raise ValueError('epsilon must be positive and finite')
    if encode_options is None:
        encode_options = {}
    reserved = {
        'drop_fraction',
        'threads',
        'max_work_bytes',
        'verify',
        'method',
        'X',
        'times',
        'valid',
        'epsilon',
    }
    if (
        not isinstance(encode_options, dict)
        or any(not isinstance(k, str) for k in encode_options)
        or reserved.intersection(encode_options)
    ):
        raise ValueError('invalid coverage inner encoder options')
    X, times, valid = api._inputs(X, times, valid)
    source_nonempty = int(np.count_nonzero(valid.any(axis=1)))
    if not source_nonempty:
        raise ValueError('coverage pruning requires at least one visible source track')
    ordinary = api.encode(
        X,
        times,
        valid,
        epsilon,
        method=method,
        threads=threads,
        max_work_bytes=max_work_bytes,
        verify=True,
        **encode_options,
    )
    # No selection fit is needed when not even one source track can be removed.
    if math.floor(fraction * source_nonempty) == 0:
        return ordinary
    retained, selection = _select(
        X, times, valid, float(epsilon), fraction, threads, max_work_bytes
    )
    dropped = int(np.count_nonzero(~retained))
    if not dropped:
        return ordinary
    inner = api.encode(
        X[retained],
        times,
        valid[retained],
        epsilon,
        method=method,
        threads=threads,
        max_work_bytes=max_work_bytes,
        verify=True,
        **encode_options,
    )
    covered = valid & retained[:, None]
    coverage = dict(
        policy='square-tail',
        source_tracks=len(X),
        source_visible_samples=int(np.count_nonzero(valid)),
        retained_visible_samples=int(np.count_nonzero(covered)),
        source_nonempty_tracks=source_nonempty,
        retained_tracks=source_nonempty - dropped,
        stored_tracks=int(np.count_nonzero(retained)),
        dropped_tracks=dropped,
        error_scope='retained-original-samples',
        requested_max_drop_fraction=fraction,
        actual_drop_fraction=dropped / source_nonempty,
        **selection,
    )
    arrays = dict(
        inner_packet=np.frombuffer(inner, dtype=np.uint8),
        retained=np.packbits(retained, bitorder='little'),
        source_valid=np.packbits(valid.ravel(), bitorder='little'),
        _times=times,
        _valid=np.packbits(covered.ravel(), bitorder='little'),
    )
    details = dict(
        v=1,
        format='coverage-subset',
        shape=list(X.shape),
        source_dtype=X.dtype.str,
        epsilon=float(epsilon),
        coverage=coverage,
    )
    meta = dict(
        schema=1,
        method='coverage-subset',
        shape=list(X.shape),
        dtype=X.dtype.str,
        epsilon=float(epsilon),
        details=details,
        coverage=coverage,
    )
    subset = container.pack(arrays, meta, compression='zstd', level=3)
    return subset if len(subset) < len(ordinary) else ordinary


def _bits(arrays, name, count):
    a = arrays.get(name)
    if (
        not isinstance(a, np.ndarray)
        or a.dtype != np.uint8
        or a.ndim != 1
        or a.shape != ((count + 7) // 8,)
    ):
        raise ValueError('malformed coverage bit array: ' + name)
    if count % 8 and int(a[-1]) >> (count % 8):
        raise ValueError('noncanonical coverage padding bits')
    return np.unpackbits(a, bitorder='little', count=count).astype(bool)


def _summary(details, source, retained, covered):
    c = details.get('coverage')
    if not isinstance(c, dict) or c.get('policy') != 'square-tail':
        raise ValueError('unsupported coverage policy')
    fraction = _fraction(c.get('requested_max_drop_fraction'))
    nonempty = source.any(axis=1)
    source_count = int(np.count_nonzero(nonempty))
    dropped = int(np.count_nonzero(~retained))
    budget = math.floor(fraction * source_count)
    expected = dict(
        source_tracks=len(source),
        source_visible_samples=int(np.count_nonzero(source)),
        retained_visible_samples=int(np.count_nonzero(covered)),
        source_nonempty_tracks=source_count,
        retained_tracks=source_count - dropped,
        stored_tracks=int(np.count_nonzero(retained)),
        dropped_tracks=dropped,
        global_drop_budget=budget,
        tile_capacity=_TILE,
    )
    if (
        not source_count
        or not 1 <= dropped <= budget
        or source_count - dropped < 1
        or np.any(~retained & ~nonempty)
        or c.get('error_scope') != 'retained-original-samples'
        or c.get('complexity_basis') != 'stored-control-count'
        or c.get('complexity_method') != 'greedy-mixed'
        or c.get('ordering') != 'motion'
        or c.get('selection') != 'uniform-positions-in-last-tail'
    ):
        raise ValueError('coverage policy or drop budget mismatch')
    for name, value in expected.items():
        if type(c.get(name)) is not int or c[name] != value:
            raise ValueError('coverage summary mismatch: ' + name)
    if (
        not isinstance(c.get('actual_drop_fraction'), (int, float))
        or c['actual_drop_fraction'] != dropped / source_count
        or type(c.get('eligible_tail_buckets')) is not int
        or type(c.get('trimmed_tail_buckets')) is not int
        or not 1 <= c['trimmed_tail_buckets'] <= c['eligible_tail_buckets'] <= source_count
    ):
        raise ValueError('invalid coverage fraction or bucket summary')


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=DEFAULT_WORK_BYTES):
    """Decode retained original identities; every dropped coordinate stays NaN."""
    from trajectory_codec import api

    if (
        not isinstance(arrays, dict)
        or set(arrays) != {'inner_packet', 'retained', 'source_valid'}
        or not isinstance(details, dict)
        or type(details.get('v')) is not int
        or details['v'] != 1
        or details.get('format') != 'coverage-subset'
    ):
        raise ValueError('invalid coverage payload')
    shape = details.get('shape')
    _guard(shape, max_work_bytes)
    shape = tuple(shape)
    if (
        not isinstance(threads, int)
        or isinstance(threads, bool)
        or not 1 <= threads <= 8
        or not isinstance(valid, np.ndarray)
        or valid.dtype != bool
        or valid.shape != shape[:2]
        or not isinstance(times, np.ndarray)
        or times.dtype != np.dtype('float64')
        or times.shape != (shape[1],)
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('invalid coverage visibility, timestamps or threads')
    dtype = details.get('source_dtype')
    epsilon = details.get('epsilon')
    if (
        dtype not in ('<f4', '<f8')
        or not isinstance(epsilon, (int, float))
        or isinstance(epsilon, bool)
        or not 0 < epsilon <= np.finfo(float).max
    ):
        raise ValueError('invalid coverage dtype or error budget')
    retained = _bits(arrays, 'retained', shape[0])
    source = _bits(arrays, 'source_valid', shape[0] * shape[1]).reshape(shape[:2])
    covered = source & retained[:, None]
    if not np.array_equal(valid, covered):
        raise ValueError('covered mask differs from original visibility and retained IDs')
    _summary(details, source, retained, covered)
    packet = arrays['inner_packet']
    if (
        not isinstance(packet, np.ndarray)
        or packet.dtype != np.uint8
        or packet.ndim != 1
        or not 1 <= len(packet) <= max_work_bytes
    ):
        raise ValueError('invalid inner coverage packet bytes')
    inner = packet.tobytes()
    try:
        info = container.packet_info(inner)
        m = info['metadata']
        expected_shape = [int(np.count_nonzero(retained)), shape[1], shape[2]]
        if (
            not isinstance(m, dict)
            or m.get('schema') != 1
            or m.get('shape') != expected_shape
            or m.get('method') == 'coverage-subset'
            or m.get('dtype') != dtype
            or m.get('epsilon') != epsilon
            or not isinstance(m.get('details'), dict)
            or m['details'].get('shape') != expected_shape
        ):
            raise ValueError('inner coverage packet dimensions, dtype or error budget differ')
        inner_arrays, _ = container.unpack(inner, max_bytes=max_work_bytes)
        inner_times = inner_arrays.get('_times')
        inner_mask = inner_arrays.get('_valid')
        expected_mask = np.packbits(source[retained].ravel(), bitorder='little')
        if (
            not isinstance(inner_times, np.ndarray)
            or inner_times.dtype != np.dtype('float64')
            or not np.array_equal(inner_times, times)
            or not isinstance(inner_mask, np.ndarray)
            or inner_mask.dtype != np.uint8
            or not np.array_equal(inner_mask, expected_mask)
        ):
            raise ValueError('inner coverage timestamps or visibility differ')
        del inner_arrays, inner_times, inner_mask, expected_mask
        restored = api.decode(inner, max_work_bytes=max_work_bytes, threads=threads)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('malformed inner coverage packet') from exc
    if (
        restored.positions.shape != tuple(expected_shape)
        or restored.positions.dtype != np.dtype(dtype)
        or not np.array_equal(restored.times, times)
        or not np.array_equal(restored.valid, source[retained])
    ):
        raise ValueError('decoded inner coverage contract differs')
    result = np.full(shape, np.nan, np.float64)
    result[retained] = restored.positions
    return result
