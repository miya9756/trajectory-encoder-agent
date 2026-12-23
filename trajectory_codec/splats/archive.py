"""Decoding a ``.tgs`` file: its reference, then its blocks one at a time.

``reference`` returns the row order, the appearance and the static rows;
``iter_blocks`` yields the moving fields of each time block, in stored order;
``decode_archive`` assembles every row and frame in the original row order when
the caller's workspace holds it. Every part's checksum is verified, every tile
must be in the ``.tgs`` subset and is decoded by TEA's own sparse-stage decoder.

No numerical package is imported at module level.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from trajectory_codec.splats import container
from trajectory_codec.splats.container import KIND, fields as field_names


@dataclass
class SplatSequence:
    """Every row and frame of a decoded file, rows in the original order."""

    position: object
    rotvec: object
    times: object
    attributes: dict
    metadata: dict = field(default_factory=dict)
    scale: object = None
    dc: object = None


def read(blob):
    """``(index, data offset)`` of a complete file."""
    return container.read_index(blob)


def moving_rows(index):
    return index['rows'] - index['static_rows']


def reference(blob, index, start):
    """The row order, the appearance (stored order) and the static rows' state."""
    from trajectory_codec.splats import reference as ref

    n, s = index['rows'], index['static_rows']
    parts = index['reference']
    out = dict(
        order=ref.decode_order(container.part(blob, index, start, parts['order']), n),
        attributes=ref.decode_attributes(
            container.part(blob, index, start, parts['attributes']), n
        ),
    )
    if s:
        state = ref.decode_static(container.part(blob, index, start, parts['static']), s)
        if list(state) != list(field_names(index)):
            raise ValueError('The .tgs static part holds other fields than the blocks')
        out.update({'static_' + name: values for name, values in state.items()})
    return out


def decode_field(packet, name, start, stop, rows, epsilon):
    """One block field: float32 ``[rows, stop - start, 3]`` in stored order."""
    import numpy as np

    from trajectory_codec import sparse_archive
    from trajectory_codec.splats.tiles import check_tile, unpack_field

    archives, counts = unpack_field(packet, name, start, stop, rows, epsilon)
    out = np.empty((rows, stop - start, 3), np.float32)
    at = 0
    for blob, count in zip(archives, counts):
        check_tile(blob, count, stop - start, epsilon)
        record = sparse_archive.decode_archive(blob)
        if record.positions.shape != (count, stop - start, 3):
            raise ValueError('A .tgs tile decodes to another shape')
        out[at : at + count] = record.positions
        at += count
    return out


def iter_blocks(blob, index, start, fields=None):
    """Yield ``(block, {field: float32 [moving rows, frames, 3]})`` in time order."""
    rows = moving_rows(index)
    fields = field_names(index) if fields is None else fields
    for block in index['blocks']:
        decoded = {}
        for name in fields:
            packet = container.part(blob, index, start, block[name])
            decoded[name] = decode_field(
                packet, name, block['start'], block['stop'], rows, index['epsilon'][name]
            )
        yield block, decoded


def workspace(index):
    count = len(field_names(index))
    return index['rows'] * index['frames'] * 3 * 4 * count + index['rows'] * 256 + (64 << 20)


def decode_archive(blob, *, max_work_bytes=1 << 30, threads=1, deadline=None):
    """A ``SplatSequence`` of every row and frame, in the original row order."""
    import time

    import numpy as np

    if threads != 1:
        raise ValueError('.tgs decoding uses exactly one numerical thread')
    index, start = read(blob)
    need = workspace(index)
    if need > max_work_bytes:
        raise MemoryError('Decoding this .tgs file needs %d MiB of workspace' % (need >> 20))
    n, s, frames = index['rows'], index['static_rows'], index['frames']
    ref = reference(blob, index, start)
    order = ref['order']
    names = field_names(index)
    out = {name: np.empty((n, frames, 3), np.float32) for name in names}
    if s:
        for name in names:
            out[name][order[:s]] = ref['static_' + name][:, None, :]
    moving = order[s:]
    for block, decoded in iter_blocks(blob, index, start):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError('.tgs decoding deadline exhausted')
        for name in names:
            out[name][moving, block['start'] : block['stop']] = decoded[name]
    attributes = {
        key: (value[np.argsort(order)] if isinstance(value, np.ndarray) else value)
        for key, value in ref['attributes'].items()
    }
    metadata = dict(
        kind=KIND,
        rows=n,
        static_rows=s,
        frames=frames,
        fps=index['fps'],
        epsilon=index['epsilon'],
        blocks=[[b['start'], b['stop']] for b in index['blocks']],
        camera=index['camera'],
    )
    return SplatSequence(
        out['position'],
        out['rotvec'],
        np.asarray(index['times'], np.float64),
        attributes,
        metadata,
        out.get('scale'),
        out.get('dc'),
    )
