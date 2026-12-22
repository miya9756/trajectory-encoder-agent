"""One moving field of one time block: TEA sparse tile archives, and their subset.

A block field is a TEA packet (no outer compression) whose arrays are the tile
archives ``tile0000``, ``tile0001``, ... unchanged, and whose metadata names the
field, its shape ``[rows, frames, 3]``, its frames, its bound and the rows of
every tile. Tile ``j`` holds the next ``tiles[j]`` moving rows in stored order,
so no row placement is stored.

Each tile is a TEA ``base-sparse-v1`` archive. ``check_tile`` admits the subset
a small decoder in another language reproduces bit for bit, and refuses the
rest by name:

- one visibility group covering every row and frame, the clock ``arange``,
  track identities ``arange`` and no labels or triangles;
- row order ``given``;
- either raw float32 samples (a tile too small for a base) or a linear integer
  basis whose coefficients are stored as they are (``rows``) or against the
  four nearest earlier rows (``nearest``);
- a base whose products stay at or below 2**53, which TEA forms in doubles.

No numerical package is imported at module level.
"""

from __future__ import annotations

FIELD_KIND = 'tgs-block-field'
WEIGHT_STORAGES = ('rows', 'nearest')


class Refusal(ValueError):
    """A valid TEA archive outside the ``.tgs`` subset."""


def check_tile(blob, rows, frames, epsilon):
    """Refuse a tile archive outside the subset; return a short description."""
    import numpy as np

    from trajectory_codec import container, sparse_archive
    from trajectory_codec.native import integer_basis

    meta = container.packet_info(blob)['metadata']
    if not isinstance(meta, dict) or meta.get('kind') != sparse_archive.KIND:
        raise Refusal('a tile of kind %r; .tgs admits %r' % (meta.get('kind'), sparse_archive.KIND))
    meta, arrays, identity, groups, routes, _ = sparse_archive._open(blob, 256 << 20)
    if meta['shape'] != [rows, frames, 3] or meta['epsilon'] != epsilon:
        raise Refusal('a tile of shape %s under %r' % (meta['shape'], meta['epsilon']))
    if meta['order'] != 'given' or meta['triangles'] is not None:
        raise Refusal('row order %r or triangles in a tile' % meta['order'])
    whole = dict(start=0, stop=frames, route_start=0, rows=rows)
    if len(groups) != 1 or {k: groups[0][k] for k in whole} != whole:
        raise Refusal('a tile of %d visibility groups' % len(groups))
    if (
        identity['times'].dtype != np.float64
        or identity['times'].tobytes() != np.arange(frames, dtype=np.float64).tobytes()
        or not bool(np.asarray(identity['valid']).all())
        or not np.array_equal(identity['track_ids'], np.arange(rows))
        or not np.array_equal(routes, np.arange(rows))
        or identity.get('organ_labels') is not None
    ):
        raise Refusal('a tile clock, visibility or identity other than arange')
    if groups[0]['storage'] == 'raw':
        return dict(storage='raw')
    linear = integer_basis.PROFILES + (integer_basis.COMPUTED,)
    if meta['base'] not in linear:
        raise Refusal('base %r; .tgs admits the linear integer basis' % meta['base'])
    model = arrays['g0000_model'].tobytes()
    stored, model_meta = container.unpack(model)
    storage = {v: k for k, v in integer_basis.WEIGHT_STORAGES.items()}.get(
        model_meta.get('weight_storage')
    )
    if storage not in WEIGHT_STORAGES:
        raise Refusal('weight storage %r' % model_meta.get('weight_storage'))
    decoded, step = integer_basis.decode_model(model, (rows, frames, 3), meta['base'], 256 << 20)
    bits = decoded['bits'].astype(np.int64)
    top = int(bits.max(initial=0))
    aligned = decoded['curves'] << (top - bits)[:, None, None]
    weights = decoded['weights'].astype(np.int64)
    largest = max(int(weights.max(initial=0)), -int(weights.min(initial=0)))
    rank = int(model_meta['rank'])
    if rank * largest * int(np.abs(aligned).max(initial=0)) > 1 << 53:
        raise Refusal('a base whose products exceed 2**53')
    return dict(storage=storage, rank=rank, coefficient_step=step)


def pack_field(field, start, stop, epsilon, archives, counts):
    import numpy as np

    from trajectory_codec import container

    arrays = {'tile%04d' % i: np.frombuffer(a, np.uint8) for i, a in enumerate(archives)}
    meta = dict(
        schema=1,
        kind=FIELD_KIND,
        field=field,
        shape=[int(sum(counts)), stop - start, 3],
        start=start,
        stop=stop,
        epsilon=epsilon,
        tiles=[int(c) for c in counts],
    )
    return container.pack(arrays, meta, compression='none')


def unpack_field(packet, field, start, stop, rows, epsilon):
    """The tile archives and their row counts of one block field, the frame checked."""
    import numpy as np

    from trajectory_codec import container

    info, descriptors = container.layout(packet, max_arrays=4096, max_rank=1)[:2]
    meta = info['metadata']
    counts = meta.get('tiles') if isinstance(meta, dict) else None
    if (
        not isinstance(counts, list)
        or not counts
        or any(type(c) is not int or c < 1 for c in counts)
        or meta
        != dict(
            schema=1,
            kind=FIELD_KIND,
            field=field,
            shape=[rows, stop - start, 3],
            start=start,
            stop=stop,
            epsilon=epsilon,
            tiles=counts,
        )
        or sum(counts) != rows
        or set(descriptors) != {'tile%04d' % i for i in range(len(counts))}
        or any(d[1] != np.uint8 for d in descriptors.values())
    ):
        raise ValueError('Malformed .tgs block field %s [%d, %d)' % (field, start, stop))
    arrays = container.unpack(packet, max_bytes=info['uncompressed_payload_bytes'])[0]
    return [arrays['tile%04d' % i].tobytes() for i in range(len(counts))], counts
