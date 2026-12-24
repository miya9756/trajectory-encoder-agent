"""One Python call that opens every file this project writes: ``decode(data)``.

The file's leading bytes name its format, and a fixed table maps the format
to its reader; the bytes never name a module or a program.

======================  ====================================  =======================
magic                   format                                record
======================  ====================================  =======================
``TRCSTREAM1``          native point-field stream             ``Field`` (points)
``TRCODEC1``/``ENV01``  one archive, or a tiled container     ``Field``
``MSEQ0001``            indexed mesh sequence                 ``Field`` (mesh)
``4EVS``                4EVER scene archive (``.4evs``)       ``PrimitiveSet``
``TGSQ0001``            dynamic Gaussian scene (``.tgs``)     ``SplatSequence``
======================  ====================================  =======================

An archive written by an author encoder needs that encoder's binary,
``decoders={'mdz': PATH}``. Decoding checks the file's own integrity; it
cannot re-audit against a source it does not have.

No numerical package is imported at module level.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time

from trajectory_common.archive_registry import AUTHOR_FAMILIES
from trajectory_common.budget import Budget

DEFAULT_WORK_BYTES = 1 << 30
DEFAULT_WALL_SECONDS = 600.0
# The largest file any in-memory reader admits (a .tgs scene); each reader
# applies its own smaller cap.
MAX_FILE_BYTES = 4 << 30
STREAM_MAGIC = b'TRCSTREAM1\n'
SEQUENCE_MAGIC = b'MSEQ0001'
PRIMITIVES_MAGIC = b'4EVS\0\0\0\0'
SPLATS_MAGIC = b'TGSQ0001'
FEVER_MAGIC = b'4EVER\0\0\0'
MAX_STREAM_HEADER = 65536


def _limits(budget):
    if budget is None:
        return DEFAULT_WORK_BYTES, time.monotonic() + DEFAULT_WALL_SECONDS
    if not isinstance(budget, Budget):
        raise TypeError('budget must be a trajectory_common.budget.Budget')
    if budget.threads != 1:
        raise ValueError('Decoding uses exactly one numerical thread')
    left = budget.remaining()
    return budget.work_bytes, time.monotonic() + (DEFAULT_WALL_SECONDS if left is None else left)


def _left(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError('Decode wall budget exhausted')
    return left


def _stream(blob, work, deadline):
    """Every packet of a native stream, assembled into one ``Field``."""
    import numpy as np
    from trajectory_codec import api
    from trajectory_codec.cli import U64
    from trajectory_codec.field import Field

    position = len(STREAM_MAGIC)

    def take(size):
        nonlocal position
        if position + size > len(blob):
            raise ValueError('Truncated trajectory stream')
        part = blob[position : position + size]
        position += size
        return part

    length = U64.unpack(take(8))[0]
    if not 2 <= length <= MAX_STREAM_HEADER:
        raise ValueError('Stream identity exceeds its limit')
    identity = json.loads(take(length))
    shape = identity.get('shape') if isinstance(identity, dict) else None
    if (
        identity.get('version') != 1
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or n < 1 for n in shape)
        or shape[2] not in (2, 3)
        or identity.get('dtype') not in ('<f4', '<f8')
    ):
        raise ValueError('Unsupported trajectory stream identity')
    tracks, frames, dims = shape
    dtype = np.dtype(identity['dtype'])
    dense = tracks * frames * (dims * dtype.itemsize + 2) + tracks
    if dense + len(blob) + (16 << 20) > work:
        raise MemoryError('The decoded stream exceeds the declared workspace')
    positions = np.empty((tracks, frames, dims), dtype)
    valid = np.empty((tracks, frames), bool)
    source_valid = np.empty((tracks, frames), bool)
    retained = np.ones(tracks, bool)
    covered = False
    first, clock, methods = 0, None, {}
    while first < tracks:
        _left(deadline)
        size = U64.unpack(take(8))[0]
        packet = take(size)
        record = api.decode(packet, max_work_bytes=work - dense - len(blob), threads=1)
        count = len(record.positions)
        if (
            record.positions.shape[1:] != (frames, dims)
            or record.positions.dtype != dtype
            or first + count > tracks
        ):
            raise ValueError('A packet differs from the stream identity')
        if clock is None:
            clock = record.times
        elif not np.array_equal(clock, record.times):
            raise ValueError('Packets disagree on the clock')
        rows = slice(first, first + count)
        positions[rows] = record.positions
        valid[rows] = record.valid
        source_valid[rows] = record.valid if record.source_valid is None else record.source_valid
        if record.retained_tracks is not None:
            retained[rows] = record.retained_tracks
            covered = True
        method = record.metadata.get('method', 'unknown')
        methods[method] = methods.get(method, 0) + 1
        first += count
    if position != len(blob):
        raise ValueError('Trailing bytes in trajectory stream')
    return Field(
        positions,
        clock,
        valid,
        metadata=dict(
            kind='native-stream', batch_tracks=identity.get('batch_tracks'), methods=methods
        ),
        retained_tracks=retained if covered else None,
        source_valid=source_valid if covered else None,
    )


def _sequence(path, decoders, work, deadline):
    """Every block of an indexed mesh sequence, assembled into one ``Field``."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.field import Field
    from trajectory_codec.mesh import mesh_sequence as sequence
    from trajectory_common.archive_registry import decoder_route
    from .mesh_sequence import decode_mesh_block

    def block(packet, **options):
        meta = container.packet_info(packet)['metadata']
        family = decoder_route(meta, scope='mesh-sequence-block').family
        if family is not None and family not in decoders:
            raise ValueError('This mesh sequence needs decoders[%r]' % family)
        return decode_mesh_block(packet, binary=decoders.get(family), **options)

    with sequence.MeshSequenceReader(
        path,
        max_work_bytes=min(work, sequence.DEFAULT_WORK_BYTES),
        max_total_bytes=sequence.MAX_TOTAL_BYTES,
        deadline=deadline,
    ) as reader:
        meta = reader.metadata
        tracks, frames, dims = meta['shape']
        dtype = np.dtype(meta['dtype'])
        if tracks * frames * dims * dtype.itemsize + (16 << 20) > work:
            raise MemoryError('The decoded mesh sequence exceeds the declared workspace')
        positions = np.empty((tracks, frames, dims), dtype)
        for index in range(reader.block_count):
            info = reader.block_info(index)
            positions[:, info.start : info.stop] = reader.decode_block(index, block).positions
        return Field(positions, reader.times, triangles=reader.triangles, metadata=dict(meta))


def _read(data):
    """``(bytes, path or None)`` of an in-memory file or a named one."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data), None
    if not isinstance(data, (str, os.PathLike)):
        raise TypeError('decode takes the bytes of a file or its path')
    path = Path(data)
    if not path.is_file():
        raise ValueError('Not a regular file: %s' % path)
    with path.open('rb') as handle:
        head = handle.read(len(STREAM_MAGIC))
    if head.startswith(SEQUENCE_MAGIC):
        return head, path
    if path.stat().st_size > MAX_FILE_BYTES:
        raise MemoryError('The file exceeds the largest archive any reader admits')
    return path.read_bytes(), path


def decode(data, *, decoders=None, budget=None):
    """Decode a file this project wrote, given its bytes or its path; return its record.

    ``decoders`` maps author families to installed binaries, for archives an
    author encoder wrote. ``budget`` (a ``trajectory_common.budget.Budget``)
    sets the workspace and deadline; without it, 1 GiB and ten minutes.
    """
    decoders = dict(decoders or {})
    if any(family not in AUTHOR_FAMILIES for family in decoders):
        raise ValueError('decoders must map author families (%s)' % ', '.join(AUTHOR_FAMILIES))
    decoders = {family: str(Path(path).absolute()) for family, path in decoders.items()}
    work, deadline = _limits(budget)
    blob, path = _read(data)
    if blob.startswith(FEVER_MAGIC):
        raise ValueError('A .4ever file is a source scene, not an archive; compress it instead')
    if blob.startswith(PRIMITIVES_MAGIC):
        from trajectory_codec.primitives import stream_archive

        return stream_archive.decode_archive(blob, max_work_bytes=work, deadline=deadline)
    if blob.startswith(SPLATS_MAGIC):
        from trajectory_codec.splats import archive as splats

        return splats.decode_archive(blob, max_work_bytes=work, deadline=deadline)
    if blob.startswith(STREAM_MAGIC):
        return _stream(blob, work, deadline)
    if blob.startswith(SEQUENCE_MAGIC):
        if path is not None:
            return _sequence(path, decoders, work, deadline)
        with tempfile.TemporaryDirectory(prefix='trajectory-sequence-') as folder:
            staged = Path(folder) / 'sequence.mseq'
            staged.write_bytes(blob)
            return _sequence(staged, decoders, work, deadline)
    from .archive import decode_archive

    return decode_archive(
        blob, decoder_binaries=decoders, max_work_bytes=work, wall_seconds=_left(deadline)
    )
