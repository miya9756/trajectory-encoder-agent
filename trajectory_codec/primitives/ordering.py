"""Orders of the primitives of one block, the only stage the candidates differ in.

An order changes no value, only which primitives become neighbours in the
images: ``morton`` sorts along a Morton curve over x, y, z and the temporal mean;
``morton+plas`` then re-sorts every aligned run of 4096 primitives of that
curve by PLAS on their positions (the bounded CPU port in
``trajectory_codec.video.plas_grid``). A run of 4096 Z-order indices is one
aligned 64 x 64 square of a block's image, so each run is sorted on its own
square. A shorter tail keeps its Morton order.
"""

from __future__ import annotations

import time

ORDERS = ('morton', 'morton+plas')
PLAS_SIDE = 64
PLAS_TILE = PLAS_SIDE * PLAS_SIDE
PLAS_TILE_WALL_SECONDS = 88.0


def morton_order(f):
    """Primitive order along a Morton curve over x, y, z and the temporal mean."""
    import numpy as np

    def quantize(v):  # 16 bits between the 0.5th and 99.5th percentile
        lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
        v = np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1)
        return np.minimum((v * 65536).astype(np.uint64), 65535)

    pos = f['pos'].view(np.float16).astype(np.float64)
    keys = [quantize(pos[:, i]) for i in range(3)] + [quantize(f['tmean'].astype(np.float64))]
    code = np.zeros(len(pos), np.uint64)
    for bit in range(16):
        for j, k in enumerate(keys):
            code |= ((k >> np.uint64(bit)) & np.uint64(1)) << np.uint64(4 * bit + j)
    return np.argsort(code, kind='stable')


def plas_refine(f, order, *, deadline=None):
    """``order`` with each full aligned run of 4096 re-sorted by PLAS; ``(order, stats)``."""
    import numpy as np

    from trajectory_codec.primitives.planes import z_order_grid
    from trajectory_codec.video.plas_grid import grid_order

    _, _, lx, ly = z_order_grid(PLAS_TILE)
    slot_of_z = ly * PLAS_SIDE + lx
    pos = f['pos'].view(np.float16).astype(np.float64)
    out = order.copy()
    tiles = len(order) // PLAS_TILE
    before = after = 0.0
    for t in range(tiles):
        wall = PLAS_TILE_WALL_SECONDS
        if deadline is not None:
            wall = min(wall, deadline - time.monotonic())
            if wall <= 0:
                raise TimeoutError('PLAS ordering deadline exhausted')
        idx = order[t * PLAS_TILE : (t + 1) * PLAS_TILE]
        grid_to_row, stats = grid_order(pos[idx], PLAS_SIDE, wall_seconds=wall)
        if not np.array_equal(np.sort(grid_to_row), np.arange(PLAS_TILE)):
            raise ValueError('PLAS returned an incomplete tile')
        out[t * PLAS_TILE : (t + 1) * PLAS_TILE] = idx[grid_to_row[slot_of_z]]
        before += stats['identity_energy']
        after += stats['final_energy']
    return out, dict(plas_tiles=tiles, morton_energy=before, plas_energy=after)


def block_order(f, name, *, deadline=None):
    """The order ``name`` of the rows of one block's fields; ``(order, stats)``."""
    if name not in ORDERS:
        raise ValueError('Unknown primitive order: ' + str(name))
    order = morton_order(f)
    if name == 'morton':
        return order, {}
    return plas_refine(f, order, deadline=deadline)
