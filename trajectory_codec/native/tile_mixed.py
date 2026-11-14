"""Choose the motion model tile by tile among the predict-then-correct backends.

Every family (affine field, control lattice, spatial basis, spatial anchors,
rigid groups) codes the whole packet with the same tiles. For each tile the
smallest complete tile component is kept, the earlier family on a tie, and one
byte per tile records which family wrote it. A tile is stored exactly as its
own backend wrote it and is decoded by that backend's tile decoder, which a
fixed table selects from the recorded name.

Tiles are first compared by the per-tile size estimate the backends use among
their own models (``hybrid_common.score``). That estimate ignores what tiles
share once the packet is compressed as a whole, so the packet with every tile
from one family also competes, for each family, on the compressed packet
size. Encoding costs the sum of the families tried.
"""

from __future__ import annotations

import math

import numpy as np

from trajectory_codec.native import (
    affine_field,
    control_field,
    hybrid_common as common,
    rigid_groups,
    spatial_anchors,
    spatial_basis,
    stages,
)
from trajectory_common.budget import DEFAULT_WORK_BYTES

METHOD = 'tile-mixed'
# name -> (backend module, tile decoder). The order is the trial and tie order.
FAMILIES = {
    'affine-field': (affine_field, affine_field._decode_block),
    'control-field': (control_field, control_field._decode_block),
    'spatial-basis': (spatial_basis, spatial_basis._decode_block),
    'spatial-anchors': (spatial_anchors, spatial_anchors._decode_block),
    'rigid-groups': (rigid_groups, rigid_groups._decode_block),
}
_FAILURES = (ValueError, MemoryError, FloatingPointError, OverflowError)


def _checked(shape, times, valid, threads, budget, block_size):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(n) is not int or n < 1 for n in shape)
        or shape[2] not in (2, 3)
        or shape[1] > 4096
    ):
        raise ValueError('tile-mixed requires positive (M,T,2or3), T<=4096')
    shape = tuple(shape)
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('tile-mixed block_size must be in [1,256]')
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('tile-mixed threads must be in [1,8]')
    common.guard(shape, budget, multiplier=240)
    times = np.asarray(times, np.float64)
    valid = np.asarray(valid)
    if (
        times.shape != (shape[1],)
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0)
        or valid.dtype != np.dtype(bool)
        or valid.shape != shape[:2]
    ):
        raise ValueError('tile-mixed timestamps or visibility are invalid')
    return shape, times, valid


def encode(
    X,
    times,
    valid,
    epsilon,
    method=METHOD,
    *,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    block_size=128,
    families=tuple(FAMILIES),
    **options,
):
    if options:
        raise TypeError('Unknown tile-mixed options: ' + ','.join(sorted(options)))
    if method != METHOD:
        raise ValueError('Unknown tile-mixed method')
    families = tuple(families)
    if (
        not families
        or len(set(families)) != len(families)
        or any(name not in FAMILIES for name in families)
    ):
        raise ValueError('tile-mixed families must be distinct known tile backends')
    X = np.asarray(X)
    shape, times, valid = _checked(list(X.shape), times, valid, threads, max_work_bytes, block_size)
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if X.dtype not in (np.dtype('float32'), np.dtype('float64')) or not np.all(
        np.isfinite(X[valid])
    ):
        raise ValueError('tile-mixed requires finite visible float32/64 coordinates')
    order = common.spatial_order(X, valid)
    count = (shape[0] + block_size - 1) // block_size
    written = {}
    costs = np.full((len(families), count), np.inf)
    failed = {}
    for index, name in enumerate(families):
        backend = FAMILIES[name][0]
        # Rigid groups would otherwise choose their own track order.
        extra = dict(order=order) if backend is rigid_groups else {}
        try:
            arrays, details = backend.encode(
                X,
                times,
                valid,
                epsilon,
                method=name,
                threads=threads,
                max_work_bytes=max_work_bytes,
                block_size=block_size,
                **extra,
            )
            stored, blocks = common.unpack_blocks(arrays, details, max_work_bytes)
        except _FAILURES as error:
            failed[name] = type(error).__name__
            continue
        if not np.array_equal(stored, order):
            raise ValueError('A tile backend used a different track order')
        written[index] = [bytes(blob) for blob in blocks]
        for tile, blob in enumerate(written[index]):
            costs[index, tile] = common.score(*common.deserialize_component(blob, max_work_bytes))
    if not written:
        raise ValueError('No tile backend could encode this packet: ' + repr(failed))

    def assemble(choice):
        selected = {}
        for index in choice:
            selected[families[index]] = selected.get(families[index], 0) + 1
        arrays, details = common.pack_blocks(
            [written[index][tile] for tile, index in enumerate(choice)],
            order,
            shape,
            METHOD,
            stats=dict(selected=selected, failed=failed),
            block_size=block_size,
        )
        arrays['family'] = np.asarray(choice, np.uint8)
        details['families'] = list(families)
        return common.score(arrays, details), arrays, details

    # The per-tile estimate ignores what tiles share once the packet is
    # compressed as a whole, so each family alone also competes on that size.
    # argmin keeps the earlier family on a tie; so does the strict comparison.
    best = assemble(np.argmin(costs, axis=0).tolist())
    for index in written:
        candidate = assemble([index] * count)
        if candidate[0] < best[0]:
            best = candidate
    return best[1], best[2]


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=DEFAULT_WORK_BYTES):
    if details.get('method') != METHOD or details.get('v') != 1:
        raise ValueError('Unknown tile-mixed stream')
    shape, times, valid = _checked(
        details.get('shape'), times, valid, threads, max_work_bytes, details.get('block_size')
    )
    names = details.get('families')
    if (
        not isinstance(names, list)
        or not names
        or len(set(names)) != len(names)
        or any(name not in FAMILIES for name in names)
    ):
        raise ValueError('Unknown tile-mixed family list')
    count = (shape[0] + details['block_size'] - 1) // details['block_size']
    family = np.asarray(arrays.get('family'))
    if family.dtype != np.uint8 or family.shape != (count,) or np.any(family >= len(names)):
        raise ValueError('Malformed tile-mixed family indices')
    chosen = iter(family.tolist())

    def tile(a, d, ids, mask):
        if d.get('shape') != [len(ids), shape[1], shape[2]]:
            raise ValueError('tile-mixed tile dimensions differ from field')
        decoder = FAMILIES[names[next(chosen)]][1]
        block = decoder(a, d, times, mask, threads, max_work_bytes)
        if block.shape != (len(ids), shape[1], shape[2]):
            raise ValueError('tile-mixed tile decoder returned a wrong shape')
        return block

    result = stages.decode_tiles(arrays, details, valid, tile, max_work_bytes)
    result[~valid] = np.nan
    return result
