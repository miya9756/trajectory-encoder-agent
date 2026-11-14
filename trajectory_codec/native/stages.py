"""The stages of a tile codec that predicts and then corrects, each defined once.

A backend of this family cuts the tracks into tiles of spatial neighbours and
codes every tile in the same four steps:

``seed``     one reference position per track (``hybrid_common.encode_seeds``);
``predict``  the backend's own model, read back from its serialized arrays;
``correct``  a bounded residual to that prediction (``hybrid_common``);
``check``    the complete tile, decoded from its bytes, against the tolerance.

Each backend then keeps the smallest of its candidates for the tile. The
backends differ only in ``predict`` and in which models they propose. The
other steps live here, so the rule that a correction is formed against
what the decoder will see is written once (``reread``), and a tile from any
backend is closed (``correct``) and reopened (``restore``) by the same code.

A predictor is any callable ``predict(arrays, details, times, valid, threads,
budget)`` that returns float64 positions from serialized arrays alone.
"""

from __future__ import annotations

import numpy as np

from trajectory_codec.native import hybrid_common as common

RESIDUAL_KEY = 'residual_blob'


def reread(arrays, details, budget):
    """Serialize a model and decode it again: the decoder's view of it."""
    return common.deserialize_component(common.serialize_component(arrays, details), budget)


def component(arrays, name):
    """A nested serialized component; anything but a byte vector is malformed."""
    value = np.asarray(arrays.get(name))
    if value.dtype != np.uint8 or value.ndim != 1:
        raise ValueError('Malformed nested component: ' + name)
    return value


def correct(
    X,
    predictor,
    times,
    valid,
    epsilon,
    arrays,
    details,
    *,
    threads,
    budget,
    methods,
    key=RESIDUAL_KEY,
    summary=True,
):
    """Code the residual to ``predictor`` and attach it to the tile in place.

    ``summary`` also records the residual's track counts and mode in the tile
    details, which some formats carry. Returns the residual arrays and details.
    """
    ra, rd = common.encode_residual(
        X, predictor, times, valid, epsilon, threads=threads, max_work_bytes=budget, methods=methods
    )
    arrays[key] = np.frombuffer(common.serialize_component(ra, rd), np.uint8)
    if summary:
        details.update(
            active_tracks=rd['active_tracks'],
            zero_tracks=rd['zero_tracks'],
            residual_mode=rd['mode'],
        )
    return ra, rd


def restore(arrays, predictor, times, valid, *, threads, budget, key=RESIDUAL_KEY):
    """Add a tile's stored residual to its prediction; returns ``(positions, details)``."""
    ra, rd = common.deserialize_component(component(arrays, key), budget)
    restored = common.decode_residual(
        ra, rd, predictor, times, valid, threads=threads, max_work_bytes=budget
    )
    return restored, rd


def within(X, restored, valid, epsilon):
    """Whether positions cast to the source type meet the tolerance everywhere."""
    errors = common._cast_errors(X, restored, valid)
    return bool(np.all(np.isfinite(errors)) and np.all(errors <= epsilon))


def tiles(order, block_size):
    """The track indices of each tile, in stored order."""
    for first in range(0, len(order), block_size):
        yield order[first : first + block_size]


def decode_tiles(arrays, details, valid, tile, budget, *, nested_budget=None):
    """Rebuild a field tile by tile.

    ``tile(arrays, details, ids, mask)`` decodes one tile; it is given the
    tile's own serialized arrays and details and the visibility of its tracks.
    """
    order, blocks = common.unpack_blocks(arrays, details, budget)
    shape = tuple(details['shape'])
    result = np.full(shape, np.nan, np.float64)
    for ids, blob in zip(tiles(order, details['block_size']), blocks):
        a, d = common.deserialize_component(
            blob, budget if nested_budget is None else nested_budget
        )
        result[ids] = tile(a, d, ids, valid[ids])
    return result
