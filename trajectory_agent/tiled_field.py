"""A point field larger than one bounded selection, coded as spatial tiles.

The observed-field selector admits at most 8,192 tracks and 1,048,576
track-time slots in 256 MiB, and its MDZ compositions stop fitting that
workspace near 745,000 slots. Neither limit is raised here. The tracks are
sorted along a Morton curve of their first observed position and cut into
equal runs; every run is one complete selection with its own winner, its own
fresh decode and its own audit. A tile that fails fails the whole field.

The archive is a container of the tile archives, unchanged, plus the original
row index of every tile row. Each tile archive keeps its rows' identities,
labels, visibility and the full clock, so nothing but the row placement is
added. All of it is counted. After packing, every tile is decoded again from
the packed bytes and audited against the source.

A field whose identities are the default ones (row ``i`` is track ``i``) would
store the same integers twice: as each tile's identities and as its row
placement. With ``identity_storage='compact'`` they are stored once, in the
row placement; the tiles number their rows from zero and the decoder puts
the original numbers back. The placement itself is then the smaller of two
packets: every tile's ascending rows, or the tile of every row.

Tiles are decoded one at a time (``iter_tiles``); ``decode_tiled_field``
assembles the dense field when the caller declares room for it. The decoder
registry routes this container kind to ``decode_tiled_field``, so
``trajectory_agent.archive.decode_archive`` and the player open it too; tile
bytes reach a decoder only through that module's registry.

No numerical package is imported at module level.
"""

from __future__ import annotations

import time

from trajectory_common.budget import (
    DEFAULT_WORK_BYTES,
    MAX_WALL_SECONDS,
    wall_seconds as _wall,
    work_bytes,
)
from trajectory_common.validation import bounded_int as _integer
from trajectory_codec.field import Field
from . import observed

KIND = 'tiled-observed-field-v1'
ORDER = 'morton-21-bit-first-observed-position;rows-ascending-within-tile'
# How the rows are cut into tiles. The archive stores every tile's rows, so the
# rule is recorded for the reader and never needed to decode.
ORDERS = {'morton': ORDER, 'given': 'given-row-order;rows-ascending-within-tile'}
MAX_TILES = 1024
MAX_TRACKS = MAX_TILES * observed.MAX_TRACKS
MAX_ARCHIVE_BYTES = 2 << 30
MAX_ROWS_BYTES = 16 << 20
# Half of the selector's slot limit: every candidate of the balanced profile,
# including the MDZ compositions, fits the default tile workspace.
TILE_SLOTS = 524_288
DEFAULT_FIELD_WORK_BYTES = 1 << 30
# One tile is one complete field selection, with that selector's limits.
MAX_TILE_WORK_BYTES = DEFAULT_WORK_BYTES
MAX_TILE_WALL_SECONDS = observed.MAX_WALL_SECONDS
_METADATA = ('schema', 'kind', 'shape', 'dtype', 'order', 'tiles')
# Identities that are the row numbers themselves, stored once as the row placement.
PLACED = 'row-placement'
_OWNERS = dict(schema=2, kind='tiled-field-rows', coding='tile-of-each-row-in-byte-planes')


def tile_workspace(max_work_bytes):
    """The workspace of one tile when the caller names none: half, up to a tile's cap.

    The other half holds the tile archives kept so far and one tile's source.
    With the default field workspace this is the tile's cap, as it always was.
    """
    return min(MAX_TILE_WORK_BYTES, work_bytes(max_work_bytes) // 2)


def tile_tracks_for(frames, tile_slots=TILE_SLOTS):
    """Tracks per tile for a frame count: as many as the slot target allows."""
    _integer(frames, 1, observed.MAX_FRAMES, 'frames')
    _integer(tile_slots, 1, observed.MAX_SAMPLES, 'tile_slots')
    return max(1, min(observed.MAX_TRACKS, tile_slots // frames))


def plan_tiles(X, valid, tile_tracks, order='morton'):
    """Row indices of every tile: runs of near-equal size, rows ascending.

    ``morton`` sorts the rows along a Morton curve of their first observed
    position first; ``given`` cuts the rows as they are, for data whose own
    order already keeps neighbours together.
    """
    import numpy as np

    if order not in ORDERS:
        raise ValueError('Unknown tile order: ' + str(order))
    n, frames, _ = X.shape
    if order == 'given':
        return [part.astype('<u4') for part in np.array_split(np.arange(n), -(-n // tile_tracks))]
    key = np.zeros((n, 3), np.float64)
    seen = np.zeros(n, bool)
    for first in range(0, n, 4096):
        block = X[first : first + 4096]
        mask = np.isfinite(block).all(axis=2) if valid is None else valid[first : first + 4096]
        start = mask.argmax(axis=1)
        some = mask.any(axis=1)
        key[first : first + 4096][some] = block[np.flatnonzero(some), start[some]]
        seen[first : first + 4096] = some
    code = np.zeros(n, np.uint64)
    if seen.any():
        low = key[seen].min(axis=0)
        span = key[seen].max(axis=0) - low
        span[span <= 0] = 1.0
        cell = np.clip((key - low) / span * (2**21 - 1), 0, 2**21 - 1).astype(np.uint64)
        for bit in range(21):
            for axis in range(3):
                code |= ((cell[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(
                    3 * bit + axis
                )
    # Rows that are never observed carry no position; keep them together, last.
    code[~seen] = np.uint64(2**63)
    order = np.argsort(code, kind='stable')
    count = -(-n // tile_tracks)
    return [np.sort(part).astype('<u4') for part in np.array_split(order, count)]


def _rows_packet(tiles, compact=False):
    """Which original rows each tile holds.

    The first packet lists every tile's ascending rows as differences.
    ``compact`` also tries the other reading of the same partition, the tile
    of every original row in byte planes, and keeps the smaller packet.
    """
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.integer_planes import planes

    delta = np.concatenate([np.diff(rows, prepend=np.uint32(0)) for rows in tiles]).astype('<u4')
    packet = container.pack(
        dict(delta=delta), dict(schema=1, kind='tiled-field-rows'), compression='zstd', level=19
    )
    if compact:
        owner = np.empty(len(delta), np.int64)
        for index, rows in enumerate(tiles):
            owner[rows] = index
        other = container.pack(dict(owner=planes(owner)), _OWNERS, compression='zstd', level=19)
        if len(other) < len(packet):
            return other
    return packet


def _tile_rows(packed, shape, counts):
    """The ascending original rows of every tile, from either row packet."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.integer_planes import integers

    info, descriptors = container.layout(packed, max_arrays=1, max_rank=2)[:2]
    n = shape[0]
    if info['metadata'] == _OWNERS:
        dims, dtype, _ = descriptors.get('owner', ((), None, 0))
        if set(descriptors) != {'owner'} or dtype != np.uint8 or dims not in ((1, n), (2, n)):
            raise ValueError('Malformed tiled observed-field row placement')
        owner = integers(container.unpack(packed, max_bytes=n * 2)[0]['owner'])
        if owner.min() < 0 or owner.max() >= len(counts):
            raise ValueError('Malformed tiled observed-field row placement')
        tiles = [np.flatnonzero(owner == index) for index in range(len(counts))]
        if [len(rows) for rows in tiles] != list(counts):
            raise ValueError('Tile rows differ from the stored tile sizes')
        return tiles
    if info['metadata'] != dict(schema=1, kind='tiled-field-rows') or descriptors != {
        'delta': ((n,), np.dtype('<u4'), n * 4)
    }:
        raise ValueError('Malformed tiled observed-field row placement')
    delta = container.unpack(packed, max_bytes=n * 4)[0]['delta']
    tiles, first = [], 0
    for count in counts:
        rows = np.cumsum(delta[first : first + count].astype(np.int64))
        if np.any(rows[1:] <= rows[:-1]) or rows[-1] >= n:
            raise ValueError('Tile rows must ascend inside the original field')
        tiles.append(rows)
        first += count
    return tiles


def _metadata(shape, dtype, counts, order=ORDER, identities=None):
    meta = dict(
        schema=1, kind=KIND, shape=list(shape), dtype=dtype, order=order, tiles=list(counts)
    )
    if identities is not None:
        meta['identities'] = identities
    return meta


def _open(blob, max_work_bytes):
    """Validate the outer container; return metadata, tile rows and tile archives."""
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded tiled observed-field archive')
    info, descriptors, compression = _layout(blob)
    meta = info['metadata']
    if (
        not isinstance(meta, dict)
        or set(meta) - {'identities'} != set(_METADATA)
        or meta['kind'] != KIND
        or meta.get('identities', PLACED) != PLACED
    ):
        raise ValueError('Not a tiled observed-field archive')
    shape, counts = meta['shape'], meta['tiles']
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= MAX_TRACKS
        or not 1 <= shape[1] <= observed.MAX_FRAMES
        or shape[2] != 3
        or meta['dtype'] not in ('<f4', '<f8')
        or not isinstance(counts, list)
        or not 1 <= len(counts) <= MAX_TILES
        or any(type(c) is not int or not 1 <= c <= observed.MAX_TRACKS for c in counts)
        or sum(counts) != shape[0]
        or any(c * shape[1] > observed.MAX_SAMPLES for c in counts)
        or meta.get('order') not in ORDERS.values()
        or meta != _metadata(shape, meta['dtype'], counts, meta['order'], meta.get('identities'))
        or compression != 'none'
    ):
        raise ValueError('Malformed tiled observed-field identity')
    names = {'rows'} | {'tile%04d' % i for i in range(len(counts))}
    if set(descriptors) != names or any(
        len(dims) != 1 or dtype != np.uint8 or extent < 1
        for dims, dtype, extent in descriptors.values()
    ):
        raise ValueError('Unexpected tiled observed-field components')
    if descriptors['rows'][2] > MAX_ROWS_BYTES or any(
        descriptors[name][2] > observed.MAX_ARCHIVE_BYTES for name in names - {'rows'}
    ):
        raise ValueError('A tiled observed-field component exceeds its cap')
    if len(blob) * 2 + shape[0] * 16 + (16 << 20) > max_work_bytes:
        raise MemoryError('Tiled observed-field archive exceeds the declared workspace')
    arrays, _ = container.unpack(blob, max_bytes=info['payload_bytes'])
    tiles = _tile_rows(arrays['rows'].tobytes(), shape, counts)
    if len(np.unique(np.concatenate(tiles))) != shape[0]:
        raise ValueError('Tiles must hold every original row exactly once')
    return meta, tiles, [arrays['tile%04d' % i].tobytes() for i in range(len(counts))]


def _layout(blob):
    from trajectory_codec import container

    info, descriptors, header = container.layout(blob, max_arrays=MAX_TILES + 1, max_rank=1)
    return info, descriptors, header['compression']


def iter_tiles(
    blob,
    *,
    decoder_binaries=None,
    max_work_bytes=DEFAULT_FIELD_WORK_BYTES,
    tile_work_bytes=DEFAULT_WORK_BYTES,
    tile_wall_seconds=88,
    deadline=None,
):
    """Yield ``(rows, field)`` per tile: original row indices and the decoded tile.

    ``deadline``, a ``time.monotonic()`` value, bounds all the tiles together:
    each tile gets the smaller of ``tile_wall_seconds`` and what is left.
    """
    import numpy as np

    from .archive import decode_archive

    work_bytes(max_work_bytes)
    work_bytes(tile_work_bytes, maximum=MAX_TILE_WORK_BYTES)
    meta, tiles, archives = _open(blob, max_work_bytes - tile_work_bytes)
    for rows, archive in zip(tiles, archives):
        wall = tile_wall_seconds
        if deadline is not None:
            wall = min(wall, deadline - time.monotonic())
            if wall <= 0:
                raise TimeoutError('Tiled field decode wall budget exhausted')
        record = decode_archive(
            archive,
            decoder_binaries=decoder_binaries,
            max_work_bytes=tile_work_bytes,
            wall_seconds=wall,
        )
        y = record.positions
        if (
            record.scope != 'observed'
            or y.shape != (len(rows), meta['shape'][1], 3)
            or y.dtype.str != meta['dtype']
        ):
            raise ValueError('A decoded tile differs from the tiled field identity')
        if meta.get('identities') == PLACED:
            local = record.track_ids
            if local.dtype != np.dtype('<u4') or not np.array_equal(local, np.arange(len(rows))):
                raise ValueError('A tile of row-placed identities must number its rows from zero')
            record = Field(
                record.positions,
                record.times,
                record.valid,
                track_ids=rows.astype('<u4'),
                labels=record.labels,
                metadata=record.metadata,
            )
        yield rows, record


def decode_tiled_field(
    blob,
    *,
    decoder_binaries=None,
    max_work_bytes=DEFAULT_FIELD_WORK_BYTES,
    tile_work_bytes=DEFAULT_WORK_BYTES,
    tile_wall_seconds=88,
    deadline=None,
):
    """Assemble the dense field; the declared workspace must hold it.

    ``deadline`` (``time.monotonic()``) bounds the whole decode, as in :func:`iter_tiles`.
    """
    import numpy as np

    options = dict(
        decoder_binaries=decoder_binaries,
        max_work_bytes=max_work_bytes,
        tile_work_bytes=tile_work_bytes,
        tile_wall_seconds=tile_wall_seconds,
        deadline=deadline,
    )
    positions = valid = ids = labels = clock = None
    for rows, record in iter_tiles(blob, **options):
        if positions is None:
            n, frames = _shape(blob)
            dense = n * frames * (record.positions.dtype.itemsize * 3 + 1) + n * 16
            if dense + len(blob) * 2 + tile_work_bytes + (16 << 20) > max_work_bytes:
                raise MemoryError('The dense tiled field exceeds the declared workspace')
            positions = np.full((n, frames, 3), np.nan, record.positions.dtype)
            valid = np.zeros((n, frames), bool)
            ids = np.empty(n, record.track_ids.dtype)
            labels = None if record.labels is None else np.empty(n, record.labels.dtype)
            clock = record.times
        if (
            record.times.tobytes() != clock.tobytes()
            or record.track_ids.dtype != ids.dtype
            or (record.labels is None) != (labels is None)
            or labels is not None
            and record.labels.dtype != labels.dtype
        ):
            raise ValueError('Tiles disagree on clock or identity types')
        positions[rows] = record.positions
        valid[rows] = record.valid
        ids[rows] = record.track_ids
        if labels is not None:
            labels[rows] = record.labels
    return Field(positions, clock, valid, track_ids=ids, labels=labels, metadata=dict(kind=KIND))


def _shape(blob):
    return _layout(blob)[0]['metadata']['shape'][:2]


def select_tiled_field(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    *,
    track_ids=None,
    organ_labels=None,
    tile_tracks=None,
    decoder_binaries=None,
    profile=observed.DEFAULT_PROFILE,
    candidates=None,
    objective='plain',
    batch_tracks=128,
    max_work_bytes=DEFAULT_FIELD_WORK_BYTES,
    tile_work_bytes=None,
    tile_wall_seconds=120,
    wall_seconds=3600,
    progress=None,
    identity_storage='compact',
    order='morton',
):
    """Select every spatial tile, pack the winners and audit the packed field.

    Returns ``(blob, plan)``. ``max_work_bytes`` covers the tile archives kept
    so far, one tile's source copy and one tile selection; the caller's own
    ``X`` is not counted; ``tile_work_bytes`` defaults to :func:`tile_workspace`.
    A tile without an accepted winner raises ``observed.FieldSelectionFailure``
    (or the timeout) with the plan so far.
    """
    import numpy as np
    from trajectory_codec import container

    started = time.monotonic()
    deadline = started + _wall(wall_seconds, maximum=MAX_WALL_SECONDS)
    work_bytes(max_work_bytes)
    if tile_work_bytes is None:
        tile_work_bytes = tile_workspace(max_work_bytes)
    work_bytes(tile_work_bytes, maximum=MAX_TILE_WORK_BYTES)
    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.shape[2] != 3
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
    ):
        raise ValueError('Tiled fields require a float32/64 (tracks,frames,3) ndarray')
    n, frames, _ = X.shape
    if not 1 <= n <= MAX_TRACKS or not 1 <= frames <= observed.MAX_FRAMES:
        raise ValueError('Tiled field exceeds its track or frame limit')
    if valid is not None and (
        not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.shape != (n, frames)
    ):
        raise ValueError('Supplied visibility must be a boolean array matching the field')
    limit = max(1, min(observed.MAX_TRACKS, observed.MAX_SAMPLES // frames))
    tile_tracks = tile_tracks_for(frames) if tile_tracks is None else tile_tracks
    _integer(tile_tracks, 1, limit, 'tile_tracks')
    if -(-n // tile_tracks) > MAX_TILES:
        raise ValueError('Tiled field needs more than %d tiles' % MAX_TILES)
    if progress is not None and not callable(progress):
        raise ValueError('progress must be an observational callable or None')
    clock = np.arange(frames, dtype=np.float64) if times is None else times
    ids = np.arange(n, dtype=np.uint32) if track_ids is None else track_ids
    observed._identities(ids, n, 'track_ids', unique=True)
    if organ_labels is not None:
        observed._identities(organ_labels, n, 'organ_labels')
    tiles = plan_tiles(X, valid, tile_tracks, order)
    # Default identities are the row numbers, which the row placement already holds.
    placed = PLACED if track_ids is None and identity_storage == 'compact' else None
    plan = dict(
        schema=1,
        kind='tiled-observed-field-plan',
        shape=list(X.shape),
        dtype=X.dtype.str,
        epsilon=float(epsilon),
        profile=profile,
        objective=objective,
        order=ORDERS[order],
        tile_tracks=tile_tracks,
        tile_work_bytes=tile_work_bytes,
        status='running',
        tiles=[],
    )
    archives, kept = [], 0
    try:
        for index, rows in enumerate(tiles):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError('Tiled field selection wall budget exhausted')
            part = X.dtype.itemsize * 3 * len(rows) * frames
            if kept * 2 + part * 2 + tile_work_bytes + n * 16 + (16 << 20) > max_work_bytes:
                raise MemoryError('Tile archives and one tile selection exceed the workspace')
            began = time.monotonic()
            row = dict(index=index, tracks=len(rows), status='failed')
            plan['tiles'].append(row)
            try:
                blob, inner = observed.select_field_encoder(
                    np.ascontiguousarray(X[rows]),
                    clock,
                    None if valid is None else np.ascontiguousarray(valid[rows]),
                    epsilon,
                    track_ids=None if placed else np.ascontiguousarray(ids[rows]),
                    organ_labels=None
                    if organ_labels is None
                    else np.ascontiguousarray(organ_labels[rows]),
                    decoder_binaries=decoder_binaries,
                    profile=profile,
                    candidates=candidates,
                    objective=objective,
                    batch_tracks=batch_tracks,
                    max_work_bytes=tile_work_bytes,
                    wall_seconds=min(left, _wall(tile_wall_seconds, maximum=MAX_TILE_WALL_SECONDS)),
                    identity_storage=identity_storage,
                )[:2]
            except (observed.FieldSelectionFailure, observed.FieldSelectionTimeout) as error:
                row.update(error=str(error)[:2048], candidates=_rows(error.plan))
                raise
            row.update(
                status='selected',
                selected=inner['selected']['label'],
                complete_bytes=len(blob),
                seconds=time.monotonic() - began,
                candidates=_rows(inner),
            )
            archives.append(blob)
            kept += len(blob)
            if progress is not None:
                progress(dict(tile=index, tiles=len(tiles), **row))
        packed_rows = _rows_packet(tiles, compact=identity_storage == 'compact')
        arrays = {'tile%04d' % i: np.frombuffer(a, np.uint8) for i, a in enumerate(archives)}
        arrays['rows'] = np.frombuffer(packed_rows, np.uint8)
        blob = container.pack(
            arrays,
            _metadata(X.shape, X.dtype.str, [len(r) for r in tiles], ORDERS[order], placed),
            compression='none',
        )
        if len(blob) > MAX_ARCHIVE_BYTES:
            raise MemoryError('Tiled observed-field archive exceeds its cap')
        del arrays, archives
        audit = _audit(
            blob,
            X,
            clock,
            valid,
            ids,
            organ_labels,
            epsilon,
            tiles,
            decoder_binaries,
            max_work_bytes,
            tile_work_bytes,
            deadline,
        )
    except (TimeoutError, observed.FieldSelectionTimeout) as error:
        plan.update(status='timed-out', error=str(error)[:2048])
        raise observed.FieldSelectionTimeout(str(error), plan) from error
    except Exception as error:
        plan.update(status='failed', error_type=type(error).__name__, error=str(error)[:2048])
        raise observed.FieldSelectionFailure(str(error), plan) from error
    winners = {}
    for row in plan['tiles']:
        winners[row['selected']] = winners.get(row['selected'], 0) + 1
    plan.update(
        status='selected',
        complete_bytes=len(blob),
        tile_archive_bytes=kept,
        row_placement_bytes=len(packed_rows),
        identities='stored once, as the row placement' if placed else 'stored in every tile',
        framing_bytes=len(blob) - kept - len(packed_rows),
        winners=winners,
        independent_audit=audit,
        elapsed_seconds=time.monotonic() - started,
    )
    return blob, plan


def _rows(plan):
    return {
        c['label']: c['complete_bytes'] if c['status'] == 'pass' else c['status']
        for c in plan.get('candidates', [])
    }


def _audit(blob, X, clock, valid, ids, labels, epsilon, tiles, binaries, work, tile_work, deadline):
    """Decode every tile from the packed bytes and compare it with the source."""
    import math
    import numpy as np

    worst = squared = 0.0
    count = 0
    decoded = iter_tiles(
        blob, decoder_binaries=binaries, max_work_bytes=work, tile_work_bytes=tile_work
    )
    for expected, (rows, record) in zip(tiles, decoded, strict=True):
        if time.monotonic() > deadline:
            raise TimeoutError('Tiled field audit wall budget exhausted')
        if not np.array_equal(rows, expected):
            raise ValueError('Packed tile rows differ from the planned tiles')
        source = np.ascontiguousarray(X[rows])
        mask = (
            np.isfinite(source).all(axis=2) if valid is None else np.ascontiguousarray(valid[rows])
        )
        quality = observed.audit_record(
            source,
            clock,
            mask,
            record,
            epsilon,
            track_ids=np.ascontiguousarray(ids[rows]),
            organ_labels=None if labels is None else np.ascontiguousarray(labels[rows]),
        )
        worst = max(worst, quality['max_error'])
        squared += quality['rms_error'] ** 2 * quality['visible_samples']
        count += quality['visible_samples']
    return dict(
        audit_passed=True,
        full_coverage=True,
        tiles=len(tiles),
        original_track_rows=len(X),
        visible_samples=count,
        max_error=worst,
        rms_error=math.sqrt(squared / count) if count else 0.0,
        error_scope='every original observed XYZ sample, decoded from the packed tiled archive',
    )
