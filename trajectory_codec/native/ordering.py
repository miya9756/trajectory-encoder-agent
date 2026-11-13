"""Bounded, deterministic trajectory ordering, without changing track coverage.

``plas`` is a small CPU *PLAS-inspired* heuristic, not the upstream PLAS
implementation: it uses box-blurred targets, fixed passes and independent tiles.
The shared idea is assigning groups of four descriptors to a smooth 2D grid by
checking all 24 assignments.  See https://github.com/fraunhoferhhi/PLAS .

One permutation applies to every frame.  It is only an encoder ordering hint;
decoders must restore the stored original track identities.  Padding belongs to
the auxiliary sorting grid only and is removed from the returned permutation.
No trajectory, visible sample or spline control is discarded here.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from trajectory_codec.native import baselines
from trajectory_common.budget import DEFAULT_WORK_BYTES

MAX_TILE_SIZE = 256
MAX_PASSES = 16
DEFAULT_PASSES = 8

DESCRIPTOR_SAMPLES = 4
_SEED = 741031
_PERMUTATIONS = np.asarray(list(itertools.permutations(range(4))), dtype=np.intp)


def _integer(value, name, low, high):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not low <= value <= high
    ):
        raise ValueError(f'{name} must be an integer in [{low},{high}]')
    return int(value)


def workspace_bound(shape, tile_size=MAX_TILE_SIZE):
    """Conservative auxiliary allocation estimate; caller input is excluded.

    Metadata/descriptors are O(tracks), with at most 256 tracks in an assignment
    tile.  This bounds our arrays, rather than claiming a process RSS limit.
    Reading visible coordinates uses fixed 64-frame chunks, never a dense copy.
    """
    tile_size = _integer(tile_size, 'tile_size', 1, MAX_TILE_SIZE)
    if (
        len(shape) != 3
        or any(
            not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) for n in shape
        )
        or shape[0] < 0
        or shape[0] > np.iinfo(np.int32).max
        or shape[1] < 1
        or shape[2] not in (2, 3)
    ):
        raise ValueError('Expected (tracks >= 0, frames >= 1, 2 or 3)')
    m, t, d = map(int, shape)
    features = d * (DESCRIPTOR_SAMPLES + 1) + DESCRIPTOR_SAMPLES
    # Descriptor, sort keys/copies, seeds, permutations, complexity histogram;
    # ample fixed allowance covers the 4x4xfeature costs and all 24 assignments.
    return m * (features * 32 + d * 32 + 128) + t * 48 + (4 << 20)


def _validate(X, times, valid, tile_size, max_work_bytes):
    if (
        not isinstance(max_work_bytes, (int, np.integer))
        or isinstance(max_work_bytes, (bool, np.bool_))
        or max_work_bytes < 1 << 20
    ):
        raise ValueError('max_work_bytes must be an integer of at least 1 MiB')
    need = workspace_bound(np.shape(X), tile_size)
    if need > max_work_bytes:
        raise MemoryError('Ordering exceeds workspace budget; use smaller outer batches')
    X = np.asarray(X)
    if X.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Positions must be float32 or float64')
    times = np.asarray(times)
    valid = np.asarray(valid)
    if (
        times.shape != (X.shape[1],)
        or times.dtype.kind not in 'iuf'
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('Times must be finite, strictly increasing and match frames')
    if valid.shape != X.shape[:2] or valid.dtype != np.dtype(bool):
        raise ValueError('Validity must be a boolean (tracks, frames) array')
    return X, times, valid, need


def _descriptors(X, times, valid):
    """Seeds plus four normalized sample displacements and visibility flags.

    Normalize positions *before* subtracting the seed, avoiding overflow for
    opposite extreme finite coordinates.  Each motion channel then has its own
    scale, so a small motion on a large scene can still influence ordering.
    Hidden coordinates are never used, including hidden NaN/Inf placeholders.
    """
    m, t, d = X.shape
    scale = np.ones(d, dtype=np.float64)
    seed = np.zeros((m, d), dtype=np.float64)
    nonempty = np.zeros(m, dtype=bool)
    for start in range(0, m, MAX_TILE_SIZE):
        stop = min(start + MAX_TILE_SIZE, m)
        for frame in range(0, t, 64):
            block = X[start:stop, frame : frame + 64]
            mask = valid[start:stop, frame : frame + 64]
            values = block[mask]
            if values.size:
                if not np.all(np.isfinite(values)):
                    raise ValueError('A visible position is not finite')
                scale = np.maximum(scale, np.max(np.abs(values.astype(np.float64)), axis=0))
                first_here = mask.any(axis=1) & ~nonempty[start:stop]
                rows = np.flatnonzero(first_here)
                if rows.size:
                    # Only a <=256x64 argmax, even for strided input masks.
                    first = np.argmax(mask, axis=1)[rows]
                    seed[start + rows] = block[rows, first].astype(np.float64)
                    nonempty[start + rows] = True
    seed /= scale
    # Scale time before subtracting, for extreme finite times as well.
    sampled = np.zeros(DESCRIPTOR_SAMPLES, dtype=np.intp)
    if t > 1:
        time_scale = max(float(np.max(np.abs(times.astype(np.float64)))), 1.0)
        normalized = times.astype(np.float64) / time_scale
        fractions = (normalized - normalized[0]) / (normalized[-1] - normalized[0])
        sampled = np.searchsorted(fractions, np.linspace(0, 1, DESCRIPTOR_SAMPLES))
        sampled = np.minimum(sampled, t - 1)
    f = d * (DESCRIPTOR_SAMPLES + 1) + DESCRIPTOR_SAMPLES
    descriptor = np.zeros((m, f), dtype=np.float64)
    descriptor[:, :d] = seed
    for slot, frame in enumerate(sampled):
        seen = valid[:, frame]
        motion = descriptor[:, d + slot * d : d + (slot + 1) * d]
        # This assignment creates at most MxD auxiliary values, independent of T.
        motion[seen] = X[seen, frame].astype(np.float64) / scale - seed[seen]
        amplitude = np.max(np.abs(motion), axis=0, initial=0.0)
        motion /= np.maximum(amplitude, np.finfo(np.float64).tiny)
        descriptor[:, d * (DESCRIPTOR_SAMPLES + 1) + slot] = seen
    return descriptor, seed, sampled, int(nonempty.sum())


def _motion_order(descriptor, dims):
    """Stable lexicographic motion locality, with seed coordinates as tie keys."""
    # The later displacement samples are primary.  Quantization makes close
    # values ties rather than letting insignificant floating noise dominate.
    keys = np.rint(descriptor * 1023).astype(np.int16)
    columns = list(range(dims)) + list(range(dims, keys.shape[1]))
    return np.lexsort(tuple(keys[:, i] for i in columns)).astype(np.int32)


def _blur(grid, radius):
    """Separable clamped-edge box blur, only on the <=16x16 auxiliary grid."""
    side = len(grid)
    position = np.arange(side)
    horizontal = np.zeros_like(grid)
    for offset in range(-radius, radius + 1):
        horizontal += grid[:, np.clip(position + offset, 0, side - 1)]
    horizontal /= 2 * radius + 1
    result = np.zeros_like(grid)
    for offset in range(-radius, radius + 1):
        result += horizontal[np.clip(position + offset, 0, side - 1)]
    return result / (2 * radius + 1)


def _grid_energy(descriptor, permutation, side):
    grid = descriptor[permutation].reshape(side, side, -1)
    return float(
        np.square(grid[1:] - grid[:-1]).sum() + np.square(grid[:, 1:] - grid[:, :-1]).sum()
    )


def _plas_tile(descriptor, passes, rng):
    """Return a full local permutation, with a fixed number of tiny assignments."""
    n = len(descriptor)
    side = math.isqrt(n)
    if side * side < n:
        side += 1
    count = side * side
    if count == n:
        padded = descriptor
    else:
        padded = np.empty((count, descriptor.shape[1]), dtype=np.float64)
        padded[:n] = descriptor
        padded[n:] = descriptor.mean(axis=0)
    permutation = np.arange(count, dtype=np.int32)
    initial_energy = _grid_energy(padded, permutation, side)
    best_energy = initial_energy
    best = permutation.copy()
    groups_per_pass = count // 4
    changed = 0
    if groups_per_pass:
        # Target radius decreases to one; each radius gets a bounded pass count.
        maximum_radius = max(1, side // 2)
        for step in range(passes):
            radius = max(1, int(round(maximum_radius ** (1 - step / max(1, passes - 1)))))
            target = _blur(padded[permutation].reshape(side, side, -1), radius).reshape(count, -1)
            groups = rng.permutation(count)[: groups_per_pass * 4].reshape(-1, 4)
            source = padded[permutation[groups]]
            goal = target[groups]
            costs = np.square(goal[:, :, None, :] - source[:, None, :, :]).sum(axis=3)
            scores = costs[:, np.arange(4)[None, :], _PERMUTATIONS].sum(axis=2)
            chosen = _PERMUTATIONS[np.argmin(scores, axis=1)]
            previous = permutation[groups].copy()
            updated = np.take_along_axis(previous, chosen, axis=1)
            changed += int(np.count_nonzero(previous != updated))
            permutation[groups] = updated
            # Blurred-target descent is a heuristic for neighbor smoothness.
            # Retain the best actual grid-energy state, including the input.
            energy = _grid_energy(padded, permutation, side)
            if energy < best_energy:
                best_energy = energy
                best = permutation.copy()
    return best[best < n], dict(
        padding=count - n,
        assignments=groups_per_pass * passes,
        changed=changed,
        initial_energy=initial_energy,
        final_energy=best_energy,
    )


def order(
    X,
    times,
    valid,
    mode='morton',
    complexity=None,
    tile_size=MAX_TILE_SIZE,
    passes=DEFAULT_PASSES,
    max_work_bytes=DEFAULT_WORK_BYTES,
):
    """Return ``(full_int32_permutation, stats)`` with bounded sorting work.

    ``complexity`` optionally assigns an exact nonnegative integer bucket to
    each track, such as the number of remaining spline controls.  Buckets are
    emitted in increasing order and cannot mix during any ordering stage.
    Non-square tile limits use the largest square not exceeding the limit.
    Last tiles are padded only inside the optimizer; every original ID returns.
    ``passes`` is a hard [0,16] cap per tile, not a convergence tolerance.
    """
    if mode not in ('morton', 'motion', 'plas'):
        raise ValueError('mode must be morton, motion or plas')
    tile_size = _integer(tile_size, 'tile_size', 1, MAX_TILE_SIZE)
    passes = _integer(passes, 'passes', 0, MAX_PASSES)
    X, times, valid, need = _validate(X, times, valid, tile_size, max_work_bytes)
    m = len(X)
    if complexity is None:
        complexity = np.zeros(m, dtype=np.int64)
        grouped = False
    else:
        complexity = np.asarray(complexity)
        if (
            complexity.shape != (m,)
            or complexity.dtype.kind not in 'iu'
            or (complexity.dtype.kind == 'i' and np.any(complexity < 0))
        ):
            raise ValueError('complexity must contain one nonnegative integer per track')
        grouped = True
    descriptor, seed, sampled, nonempty = _descriptors(X, times, valid)
    # Sort the bucket labels once; scanning one mask per distinct label would
    # become quadratic when each track has a different complexity.
    grouped_ids = np.argsort(complexity, kind='stable')
    labels = complexity[grouped_ids]
    boundaries = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, m]
    if not m:
        boundaries = np.array([0], dtype=np.intp)
    permutation = np.empty(m, dtype=np.int32)
    tile_capacity = math.isqrt(tile_size) ** 2
    stats = dict(
        algorithm=('bounded-plas-inspired-cpu-v1' if mode == 'plas' else mode),
        upstream_plas=False,
        mode=mode,
        tracks=m,
        kept_tracks=m,
        dropped_tracks=0,
        nonempty_tracks=nonempty,
        complexity_grouped=grouped,
        complexity_histogram=[],
        tile_capacity=tile_capacity,
        tiles=0,
        padded_grid_slots=0,
        passes_per_tile=passes if mode == 'plas' else 0,
        max_passes=MAX_PASSES,
        random_seed=_SEED,
        assignment_size=4,
        permutations_per_assignment=24,
        assignments_evaluated=0,
        descriptor_samples=sampled.tolist(),
        descriptor_dimensions=descriptor.shape[1],
        workspace_bound_bytes=need,
        grid_energy_before=0.0,
        grid_energy_after=0.0,
    )
    rng = np.random.default_rng(_SEED)
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        ids = grouped_ids[first:last]
        stats['complexity_histogram'].append(
            dict(complexity=int(labels[first]), count=int(last - first))
        )
        initial = (
            baselines._morton(seed[ids])
            if mode == 'morton'
            else _motion_order(descriptor[ids], X.shape[2])
        )
        ids = ids[initial]
        if mode == 'plas':
            for start in range(0, len(ids), tile_capacity):
                tile = ids[start : start + tile_capacity]
                local, record = _plas_tile(descriptor[tile], passes, rng)
                permutation[first + start : first + start + len(tile)] = tile[local]
                stats['tiles'] += 1
                stats['padded_grid_slots'] += record['padding']
                stats['assignments_evaluated'] += record['assignments']
                stats['grid_energy_before'] += record['initial_energy']
                stats['grid_energy_after'] += record['final_energy']
        else:
            permutation[first:last] = ids
    return permutation, stats
