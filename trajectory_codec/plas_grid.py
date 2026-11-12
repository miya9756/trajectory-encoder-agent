# Copyright 2024 Wieland Morgenstern and contributors.
# CPU adaptation for Trajectory Encoder Agent; see LICENSES/PLAS-NOTICE.md.
# SPDX-License-Identifier: Apache-2.0
"""Bounded NumPy/SciPy CPU port of Parallel Linear Assignment Sorting.

The multiscale Gaussian targets, shifted spatial blocks and randomized groups
of four follow PLAS by Wieland Morgenstern. Each group solves all 24 linear
assignments exactly. This is a full-grid CPU implementation, separate from the
older independent-tile ``ordering.mode='plas'`` heuristic.

This port fixes its random seed and caps the upstream convergence loops. It
uses explicit target-to-source assignment indices and retains the lowest
neighbor-energy completed witness. SciPy float64 filtering and NumPy RNG differ
from upstream PyTorch/Kornia; bitwise order or upstream GPU speed is not claimed.
See LICENSES/PLAS-NOTICE.md and LICENSES/PLAS-Apache-2.0.txt.
"""

from __future__ import annotations

import itertools
import math
import time

UPSTREAM_URL = 'https://github.com/fraunhoferhhi/PLAS'
UPSTREAM_COMMIT = '4f1109c94f29a5a6de62bdf8f20cb3ce1ff0e680'
UPSTREAM_CORE_SHA256 = 'dc9329fe30a09b3caf1b244ab51a87f225b696a46bdbdbc2c675aa111a21fc95'
ALGORITHM = 'plas-numpy-cpu-v1'
MAX_ROWS = 8192
MAX_SIDE = 128
MIN_SIDE = 16
MAX_CONFIGS_PER_RADIUS = 4
MAX_PASSES_PER_CONFIG = 12
RADIUS_UPDATE = 0.95
IMPROVEMENT_BREAK = 1e-5
SEED = 741031
_PERMUTATIONS = tuple(itertools.permutations(range(4)))


def _integer(value, lower, upper, name):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f'{name} must be an integer in [{lower},{upper}]')
    return value


def workspace_bound(shape, side):
    """Conservative auxiliary reservation, excluding caller-owned descriptors."""
    _integer(side, MIN_SIDE, MAX_SIDE, 'side')
    if side % MIN_SIDE:
        raise ValueError('side must be divisible by 16')
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 2
        or type(shape[0]) is not int
        or not 1 <= shape[0] <= MAX_ROWS
        or shape[1] != 3
        or type(shape[1]) is not int
        or shape[0] > side * side
    ):
        raise ValueError('Expected one to 8192 XYZ descriptors fitting the grid')
    # Full source/target/rolled/block copies, group distance and all 24 scores,
    # permutations, candidate witnesses and bounded Gaussian work buffers.
    return (4 << 20) + side * side * (3 * 8 * 32 + 512)


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('PLAS CPU grid deadline exhausted')


def _radii(side):
    radius = side / 2 - 1
    values = []
    while radius >= 1:
        values.append(int(radius))
        radius *= RADIUS_UPDATE
    return values


def _energy(grid):
    import numpy as np

    return float(
        np.square(grid[1:] - grid[:-1]).sum() + np.square(grid[:, 1:] - grid[:, :-1]).sum()
    )


def _gaussian_target(grid, size):
    """Match PLAS's finite Gaussian kernel and x-circular/y-reflect borders."""
    import numpy as np
    from scipy.ndimage import convolve1d

    coordinates = np.arange(size, dtype=np.float64) - (size - 1) / 2
    weights = np.exp(-0.5 * np.square(coordinates / size))
    weights /= weights.sum()
    # Torch/Kornia reflect padding omits the edge sample: SciPy's mirror mode.
    result = convolve1d(grid, weights, axis=1, mode='wrap')
    return convolve1d(result, weights, axis=0, mode='mirror')


def _blocks(grid, block_size, covered):
    import numpy as np

    n = covered // block_size
    if grid.ndim == 2:
        return np.ascontiguousarray(
            grid[:covered, :covered]
            .reshape(n, block_size, n, block_size)
            .transpose(0, 2, 1, 3)
            .reshape(n * n, block_size * block_size)
        )
    return np.ascontiguousarray(
        grid[:covered, :covered]
        .reshape(n, block_size, n, block_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n * n, block_size * block_size, 3)
    )


def _put_blocks(grid, blocks, block_size, covered):
    n = covered // block_size
    if grid.ndim == 2:
        grid[:covered, :covered] = (
            blocks.reshape(n, n, block_size, block_size)
            .transpose(0, 2, 1, 3)
            .reshape(covered, covered)
        )
    else:
        grid[:covered, :covered] = (
            blocks.reshape(n, n, block_size, block_size, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(covered, covered, 3)
        )


def _assign_four(source, target):
    """Return target-to-source permutations minimizing each group's true SSE."""
    import numpy as np

    if source.shape != target.shape or source.shape[-2:] != (4, 3):
        raise ValueError('Expected matching groups of four XYZ descriptors')
    costs = np.square(target[..., :, None, :] - source[..., None, :, :]).sum(axis=-1)
    permutations = np.asarray(_PERMUTATIONS, dtype=np.intp)
    scores = costs[..., np.arange(4)[None, :], permutations].sum(axis=-1)
    return permutations[np.argmin(scores, axis=-1)]


def grid_order(descriptors, side, *, max_work_bytes=256 << 20, wall_seconds=88):
    """Return ``(grid_to_track, stats)`` without dropping or altering real rows.

    ``descriptors`` must be a float32/64 ``(N,3)`` ndarray. ``grid_to_track`` has
    ``side**2`` int32 slots: every original index appears once and padding is -1.
    The map therefore preserves the actual sorted 2D positions of padded cells.
    Hard process limits remain the caller's responsibility.
    """
    budget = _integer(max_work_bytes, 1 << 20, 256 << 20, 'max_work_bytes')
    need = workspace_bound(getattr(descriptors, 'shape', None), side)
    if need > budget:
        raise MemoryError('PLAS full-grid auxiliary workspace exceeds budget')
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 120
    ):
        raise ValueError('wall_seconds must be finite and in (0,120]')
    deadline = time.monotonic() + float(wall_seconds)
    _check_deadline(deadline)
    import numpy as np

    values = np.asarray(descriptors)
    if (
        values.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or not np.isfinite(values).all()
    ):
        raise ValueError('PLAS descriptors must be finite float32 or float64 XYZ')
    n = len(values)
    count = side * side
    # One common scale and translation preserve Euclidean assignment geometry
    # while preventing overflow in squared differences for extreme coordinates.
    scale = float(np.abs(values).max())
    if scale == 0:
        scale = 1.0
    normalized = values.astype(np.float64) / scale
    normalized -= normalized.mean(axis=0)
    padded = np.empty((count, 3), dtype=np.float64)
    padded[:n] = normalized
    padded[n:] = normalized.mean(axis=0)
    identity = np.arange(count, dtype=np.int32)
    identity_energy = _energy(padded.reshape(side, side, 3))
    stats = dict(
        algorithm=ALGORITHM,
        upstream_url=UPSTREAM_URL,
        upstream_commit=UPSTREAM_COMMIT,
        upstream_core_sha256=UPSTREAM_CORE_SHA256,
        upstream_gpu_implementation=False,
        rows=n,
        side=side,
        padding_slots=count - n,
        kept_tracks=n,
        dropped_tracks=0,
        workspace_bytes=need,
        seed=SEED,
        radius_update=RADIUS_UPDATE,
        improvement_break=IMPROVEMENT_BREAK,
        max_configs_per_radius=MAX_CONFIGS_PER_RADIUS,
        max_passes_per_config=MAX_PASSES_PER_CONFIG,
        bounded_convergence=True,
        identity_energy=identity_energy,
        initial_energy=identity_energy,
        completed_radii=0,
        assignment_passes=0,
        four_point_assignments=0,
        capped_configs=0,
        levels=[],
    )
    if np.all(normalized == normalized[0]):
        result = identity.copy()
        result[n:] = -1
        stats.update(
            final_energy=identity_energy, constant_descriptors=True, schedule_completed=True
        )
        _check_deadline(deadline)
        return result, stats
    rng = np.random.default_rng(SEED)
    mapping = rng.permutation(count).astype(np.int32)
    grid = padded[mapping].reshape(side, side, 3)
    mapping = mapping.reshape(side, side)
    initial_energy = _energy(grid)
    stats['initial_energy'] = initial_energy
    best_mapping = identity.reshape(side, side).copy()
    best_energy = identity_energy
    if initial_energy < best_energy:
        best_energy = initial_energy
        best_mapping = mapping.copy()
    for radius in _radii(side):
        _check_deadline(deadline)
        size = min(side - 1, 2 * radius + 1)
        target = _gaussian_target(grid, size)
        _check_deadline(deadline)
        block_size = max(MIN_SIDE, min(size + 1, side) // 2 * 2)
        covered = side // block_size * block_size
        level_passes = 0
        level_capped = 0
        for config in range(MAX_CONFIGS_PER_RADIUS):
            _check_deadline(deadline)
            shift = tuple(int(x) for x in rng.integers(0, block_size, size=2))
            rolled = np.roll(grid, shift, axis=(0, 1))
            target_rolled = np.roll(target, shift, axis=(0, 1))
            map_rolled = np.roll(mapping, shift, axis=(0, 1))
            source_blocks = _blocks(rolled, block_size, covered)
            target_blocks = _blocks(target_rolled, block_size, covered)
            map_blocks = _blocks(map_rolled, block_size, covered)
            previous = float(np.square(source_blocks - target_blocks).sum())
            improved = False
            capped = True
            for iteration in range(MAX_PASSES_PER_CONFIG):
                _check_deadline(deadline)
                groups = rng.permutation(block_size * block_size).reshape(-1, 4)
                source_groups = source_blocks[:, groups, :]
                target_groups = target_blocks[:, groups, :]
                best = _assign_four(source_groups, target_groups)
                updated = np.take_along_axis(source_groups, best[..., None], axis=2)
                updated_map = np.take_along_axis(map_blocks[:, groups], best, axis=2)
                source_blocks[:, groups.reshape(-1), :] = updated.reshape(source_blocks.shape)
                map_blocks[:, groups.reshape(-1)] = updated_map.reshape(map_blocks.shape)
                current = float(np.square(source_blocks - target_blocks).sum())
                factor = 0.0 if previous == 0 else 1 - current / previous
                level_passes += 1
                stats['four_point_assignments'] += (covered * covered) // 4
                if factor < IMPROVEMENT_BREAK:
                    capped = False
                    break
                previous = current
                improved = True
            if capped:
                level_capped += 1
            _put_blocks(rolled, source_blocks, block_size, covered)
            _put_blocks(map_rolled, map_blocks, block_size, covered)
            grid = np.roll(rolled, tuple(-x for x in shift), axis=(0, 1))
            mapping = np.roll(map_rolled, tuple(-x for x in shift), axis=(0, 1))
            energy = _energy(grid)
            if energy < best_energy:
                best_energy = energy
                best_mapping = mapping.copy()
            # The reference tries at least four shifted configurations; our
            # finite policy tries exactly at most four and records capped loops.
            if not improved and config >= 3:
                break
        stats['assignment_passes'] += level_passes
        stats['capped_configs'] += level_capped
        stats['completed_radii'] += 1
        stats['levels'].append(
            dict(
                radius=radius,
                kernel_size=size,
                block_size=block_size,
                passes=level_passes,
                capped_configs=level_capped,
            )
        )
    _check_deadline(deadline)
    result = best_mapping.reshape(-1).astype(np.int32, copy=True)
    result[result >= n] = -1
    if not np.array_equal(np.sort(result[result >= 0]), np.arange(n, dtype=np.int32)):
        raise ValueError('PLAS grid lost or duplicated an original descriptor')
    stats.update(final_energy=best_energy, constant_descriptors=False, schedule_completed=True)
    return result, stats
