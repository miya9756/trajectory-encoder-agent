"""Indexed, independently decodable time blocks of a fixed-topology mesh.

This container adds no geometry loss and runs no language model. Payloads are
existing complete mesh archives; callers supply bounded encoder/decoder
callbacks. Every written block receives a fresh original-source audit. Original
frames belong to exactly one nonoverlapping block. Seeking reads metadata and
the requested payload, rather than the whole file. Linear playback uses the
canonical adjacent decoded frames; its accuracy between samples is uncertified.

The workspace includes caller-provided clock/topology, canonical global
metadata and serialization copies, the current
iterator-owned source block, current packet and retained seek-frame copies.
Callers must separately install hard process/CPU limits and bound callback
scratch files. One absolute monotonic deadline spans an action/reader instance.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import stat
import tempfile
import time

from trajectory_common.validation import bounded_int as _integer
from trajectory_common.budget import DEFAULT_WORK_BYTES

MAGIC = b'MSEQ0001'
PREFIX = struct.Struct('<8sIQQQQ32s')
INDEX = struct.Struct('<QQQQ32s')
MAX_HEADER_BYTES = 64 << 10
MAX_VERTICES = 8192
MAX_FACES = 16384
MAX_FRAMES = 1_048_576
MAX_BLOCKS = 16384
MAX_BLOCK_FRAMES = 4096
MAX_BLOCK_SAMPLES = 1_048_576
MAX_BLOCK_BYTES = 64 << 20
MAX_INDEX_BYTES = MAX_BLOCKS * INDEX.size
MAX_TOPOLOGY_BYTES = 1 << 20

DEFAULT_TOTAL_BYTES = 768 << 20
MAX_TOTAL_BYTES = (MAX_BLOCK_BYTES * MAX_BLOCKS) + (16 << 20)
_AUDIT_RESERVE = 32 << 20
_SOURCE_IO_RESERVE = 1 << 20


@dataclass(frozen=True)
class BlockInfo:
    start: int
    stop: int
    offset: int
    length: int
    sha256: str


def _limits(work, total):
    return (
        _integer(work, 1 << 20, DEFAULT_WORK_BYTES, 'max_work_bytes'),
        _integer(total, PREFIX.size + 2, MAX_TOTAL_BYTES, 'max_total_bytes'),
    )


def _deadline(deadline, wall_seconds):
    value = wall_seconds if deadline is None else deadline
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError('deadline/wall_seconds must be finite and positive')
    result = time.monotonic() + wall_seconds if deadline is None else float(deadline)
    _remaining(result)
    return result


def _remaining(deadline):
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError('Mesh sequence whole-action deadline exhausted')
    return value


def _shape(shape, dtype, block_frames):
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        raise ValueError('Expected explicit XYZ mesh shape')
    n, t, d = shape
    _integer(n, 1, MAX_VERTICES, 'vertices')
    _integer(t, 1, MAX_FRAMES, 'frames')
    if type(d) is not int or d != 3:
        raise ValueError('Mesh sequence requires XYZ positions')
    if not isinstance(dtype, str) or dtype not in ('<f4', '<f8'):
        raise ValueError('Mesh sequence dtype must be explicit little-endian float32/float64')
    _integer(block_frames, 1, MAX_BLOCK_FRAMES, 'block_frames')
    if n * min(t, block_frames) > MAX_BLOCK_SAMPLES:
        raise MemoryError('Mesh sequence block sample cap exceeded')
    count = (t + block_frames - 1) // block_frames
    if count > MAX_BLOCKS:
        raise MemoryError('Mesh sequence block count/index cap exceeded')
    return n, t, d, count


def _topology_dtype(value):
    """The original triangle dtype as a little-endian string; indices are stored as u32."""
    import numpy as np

    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid sequence topology dtype') from error
    if dtype.kind not in 'iu' or dtype.itemsize > 8:
        raise ValueError('Invalid sequence topology dtype')
    name = dtype.newbyteorder('<').str if dtype.itemsize > 1 else dtype.str
    if not isinstance(value, str):
        return name
    if value != name:
        raise ValueError('Sequence topology dtype must be a canonical little-endian name')
    return name


def _metadata(shape, dtype, block_frames, epsilon, faces, topology_dtype='<u4'):
    n, t, d, count = _shape(shape, dtype, block_frames)
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    _integer(faces, 1, MAX_FACES, 'faces')
    # Files whose source triangles were already uint32 keep the original header.
    extra = {} if topology_dtype == '<u4' else dict(topology_dtype=_topology_dtype(topology_dtype))
    return dict(
        **extra,
        schema=1,
        kind='time-blocked-fixed-topology-mesh',
        shape=[n, t, d],
        dtype=dtype,
        block_frames=block_frames,
        block_count=count,
        epsilon=float(epsilon),
        faces=faces,
        full_coverage=True,
        vertex_ids='implicit-original-row-order',
        topology='lossless-original-u32-indices-zstd-packet',
        clock='exact-float64',
        ownership='nonoverlapping-start-inclusive-stop-exclusive',
        interpolation='canonical-adjacent-frame-linear; no-between-sample-error-guarantee',
    )


def _encode_header(metadata):
    raw = json.dumps(metadata, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    if not 2 <= len(raw) <= MAX_HEADER_BYTES:
        raise MemoryError('Mesh sequence header cap exceeded')
    return raw


def _persistent(
    header_bytes, clock_bytes, topology_bytes, index_bytes, face_raw_bytes, original_face_bytes=0
):
    # Charge binary clock serialization, compressed topology + bounded raw
    # expansion/copies, and index serialization even when buffers can alias.
    return (
        header_bytes * 2
        + clock_bytes * 3
        + topology_bytes * 4
        + face_raw_bytes * 4
        + original_face_bytes
        + index_bytes * 2
        + (64 << 10)
    )


def _available(work, persistent, *live):
    result = work - persistent - sum(live)
    if result < 1 << 20:
        raise MemoryError('Mesh sequence retained buffers exhaust numerical workspace')
    return result


def _hash_array(array):
    import numpy as np

    digest = hashlib.sha256()
    digest.update(json.dumps([list(array.shape), array.dtype.str], separators=(',', ':')).encode())
    for first in range(0, len(array), 64):
        digest.update(np.ascontiguousarray(array[first : first + 64]).tobytes())
    return digest.digest()


def _clock_faces(times, triangles, n, t, work):
    import numpy as np

    if not isinstance(times, np.ndarray) or times.dtype != np.dtype('<f8') or times.shape != (t,):
        raise ValueError('Expected exact float64 mesh timestamps')
    if not np.all(np.isfinite(times)) or not np.all(times[1:] > times[:-1]):
        raise ValueError('Mesh timestamps must be finite and strictly increasing')
    if (
        not isinstance(triangles, np.ndarray)
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or triangles.dtype.kind not in 'iu'
        or not 1 <= len(triangles) <= MAX_FACES
    ):
        raise ValueError('Expected bounded integer triangle connectivity')
    if triangles.nbytes * 4 + times.nbytes * 3 > work:
        raise MemoryError('Mesh sequence identity copies exceed workspace')
    if (
        triangles.min() < 0
        or triangles.max() >= n
        or np.any(triangles[:, 0] == triangles[:, 1])
        or np.any(triangles[:, 0] == triangles[:, 2])
        or np.any(triangles[:, 1] == triangles[:, 2])
    ):
        raise ValueError('Triangle indices must name distinct original vertices')
    clock = np.array(times, dtype='<f8', order='C', copy=True)
    faces = np.array(triangles, dtype='<u4', order='C', copy=True)
    clock.flags.writeable = False
    faces.flags.writeable = False
    return clock, faces


def _record(record, shape, dtype, clock, faces):
    import numpy as np

    if (
        not isinstance(getattr(record, 'positions', None), np.ndarray)
        or record.positions.shape != shape
        or record.positions.dtype.str != dtype
        or not isinstance(getattr(record, 'times', None), np.ndarray)
        or record.times.dtype != np.dtype('<f8')
        or record.times.shape != clock.shape
        or record.times.tobytes() != clock.tobytes()
        or not isinstance(getattr(record, 'triangles', None), np.ndarray)
        or record.triangles.dtype != np.dtype('<u4')
        or record.triangles.shape != faces.shape
        or not np.array_equal(record.triangles, faces)
    ):
        raise ValueError(
            'Decoded sequence block changed original XYZ/dtype/clock/topology identity'
        )
    for first in range(0, len(record.positions), 64):
        if not np.all(np.isfinite(record.positions[first : first + 64])):
            raise ValueError('Decoded mesh sequence positions must all be finite')
    return record


class _Errors:
    def __init__(self):
        self.count = 0
        self.scale = 0.0
        self.sumsq = 0.0
        self.maximum = 0.0

    def add(self, count, maximum, rms):
        if not all(math.isfinite(v) and v >= 0 for v in (maximum, rms)):
            raise ValueError('Nonfinite source error metrics')
        scale = max(self.scale, maximum)
        if scale:
            self.sumsq = self.sumsq * (self.scale / scale) ** 2 + count * (rms / scale) ** 2
        self.scale = scale
        self.count += count
        self.maximum = max(self.maximum, maximum)

    def values(self):
        return self.maximum, (
            self.scale * math.sqrt(self.sumsq / self.count) if self.count else 0.0
        )


def _audit(source, record, epsilon, deadline, aggregate, boundary):
    import numpy as np
    from trajectory_codec import api

    chunks = 0
    for first in range(0, len(source), 64):
        _remaining(deadline)
        x = source[first : first + 64]
        y = record.positions[first : first + 64]
        quality = api.audit(x, y, np.ones(x.shape[:2], bool), epsilon)
        chunks += 1
        if not quality['passed']:
            raise ValueError('Fresh sequence source-position audit exceeds epsilon')
        aggregate.add(quality['visible_samples'], quality['max_error'], quality['rms_error'])
    endpoints = [0] if source.shape[1] == 1 else [0, source.shape[1] - 1]
    x = source[:, endpoints, :]
    y = record.positions[:, endpoints, :]
    quality = api.audit(x, y, np.ones(x.shape[:2], bool), epsilon)
    if not quality['passed']:
        raise ValueError('Fresh sequence boundary audit exceeds epsilon')
    boundary.add(quality['visible_samples'], quality['max_error'], quality['rms_error'])
    return chunks, len(endpoints)


def write_sequence(
    path,
    blocks,
    times,
    triangles,
    *,
    shape,
    dtype,
    epsilon,
    encode_block,
    decode_block,
    block_frames=64,
    max_work_bytes=DEFAULT_WORK_BYTES,
    max_total_bytes=DEFAULT_TOTAL_BYTES,
    deadline=None,
    wall_seconds=600,
):
    """Atomically write audited, nonoverlapping blocks to a new file.

    ``blocks`` yields one ndarray shaped ``(vertices, owned_frames, 3)`` at a
    time. Callbacks receive ``max_work_bytes`` and remaining ``wall_seconds``;
    encoder arguments are ``(X, times, triangles, epsilon)`` and its result is
    ``(complete_bytes, metrics)``. Decoder arguments are ``(complete_bytes,)``
    and its result is a mesh Field. Metrics never bypass fresh acceptance.
    Callback-owned scratch storage/child processes must obey the caller's caps.
    """
    import numpy as np

    work, total_cap = _limits(max_work_bytes, max_total_bytes)
    end = _deadline(deadline, wall_seconds)
    if not callable(encode_block) or not callable(decode_block):
        raise ValueError('Expected explicit encoder/decoder callbacks')
    # Normalize dtype arguments without implicitly converting position arrays.
    try:
        dtype = np.dtype(dtype).str
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid sequence source dtype') from error
    n, t, d, count = _shape(shape, dtype, block_frames)
    clock, faces = _clock_faces(times, triangles, n, t, work)
    metadata = _metadata(
        [n, t, d], dtype, block_frames, epsilon, len(faces), _topology_dtype(triangles.dtype)
    )
    header = _encode_header(metadata)
    from trajectory_codec import container

    topology = container.pack({'triangles': faces}, dict(schema=1, vertices=n), compression='zstd')
    if len(topology) > MAX_TOPOLOGY_BYTES:
        raise MemoryError('Global compressed topology packet exceeds cap')
    index_size = count * INDEX.size
    persistent = (
        _persistent(
            len(header), clock.nbytes, len(topology), index_size, faces.nbytes, triangles.nbytes
        )
        + _SOURCE_IO_RESERVE
    )
    # The iterator may allocate its window before yielding. Its largest source
    # window and bounded I/O scratch must fit before the first next() call.
    max_source_bytes = n * min(t, block_frames) * 3 * np.dtype(dtype).itemsize
    if _available(work, persistent, max_source_bytes) < _AUDIT_RESERVE:
        raise MemoryError("Declared sequence source window leaves insufficient audit/I/O workspace")
    payload_offset = PREFIX.size + len(header) + clock.nbytes + len(topology) + index_size
    if payload_offset >= total_cap:
        raise MemoryError('Sequence metadata exceeds total disk cap')
    output = Path(path)
    if output.exists() or output.is_symlink():
        raise ValueError('Mesh sequence output must be new')
    if not output.parent.is_dir():
        raise ValueError('Mesh sequence output directory must exist')
    clock_identity = _hash_array(clock)
    face_identity = _hash_array(faces)
    iterator = iter(blocks)
    index = bytearray(index_size)
    aggregate = _Errors()
    boundary = _Errors()
    fd, name = tempfile.mkstemp(prefix=output.name + '.', suffix='.partial', dir=output.parent)
    temporary = Path(name)
    published = False
    chunks = boundary_frames = 0
    try:
        with os.fdopen(fd, 'w+b') as handle:
            handle.write(b'\0' * PREFIX.size)
            handle.write(header)
            handle.write(clock.tobytes())
            handle.write(topology)
            handle.write(index)
            for block in range(count):
                _remaining(end)
                start = block * block_frames
                stop = min(t, start + block_frames)
                try:
                    source = next(iterator)
                except StopIteration as error:
                    raise ValueError('Missing source block in sequence') from error
                if (
                    not isinstance(source, np.ndarray)
                    or source.shape != (n, stop - start, 3)
                    or source.dtype.str != dtype
                ):
                    raise ValueError('Source block differs from prescribed shape/dtype/ownership')
                encoder_work = _available(work, persistent, source.nbytes)
                if encoder_work < _AUDIT_RESERVE:
                    raise MemoryError('Sequence source block leaves insufficient audit workspace')
                for first in range(0, n, 64):
                    if not np.all(np.isfinite(source[first : first + 64])):
                        raise ValueError('Every source vertex/frame must be finite')
                before = _hash_array(source)
                readonly = source.view()
                readonly.flags.writeable = False
                packet, metrics = encode_block(
                    readonly,
                    clock[start:stop],
                    faces,
                    float(epsilon),
                    max_work_bytes=encoder_work,
                    wall_seconds=_remaining(end),
                )
                metrics = None
                readonly = None
                if not isinstance(packet, bytes) or not 0 < len(packet) <= MAX_BLOCK_BYTES:
                    raise ValueError('Expected bounded complete immutable mesh block bytes')
                if _hash_array(source) != before:
                    raise ValueError('Encoder changed original sequence source observations')
                if handle.tell() + len(packet) > total_cap:
                    raise MemoryError('Sequence cumulative output disk cap exceeded')
                decoder_work = _available(work, persistent, source.nbytes, len(packet))
                if decoder_work - source.nbytes < _AUDIT_RESERVE:
                    raise MemoryError(
                        'Sequence output and fresh source audit exceed remaining workspace'
                    )
                record = decode_block(
                    packet, max_work_bytes=decoder_work, wall_seconds=_remaining(end)
                )
                _record(record, (n, stop - start, 3), dtype, clock[start:stop], faces)
                if (
                    _available(
                        work, persistent, source.nbytes, len(packet), record.positions.nbytes
                    )
                    < _AUDIT_RESERVE
                ):
                    raise MemoryError('Sequence fresh source audit exceeds remaining workspace')
                executed, frames = _audit(source, record, float(epsilon), end, aggregate, boundary)
                chunks += executed
                boundary_frames += frames
                if _hash_array(source) != before:
                    raise ValueError('Callback changed original sequence source observations')
                offset = handle.tell()
                handle.write(packet)
                INDEX.pack_into(
                    index,
                    block * INDEX.size,
                    start,
                    stop,
                    offset,
                    len(packet),
                    hashlib.sha256(packet).digest(),
                )
                # Only compact index/error counters survive the next iteration.
                source = record = packet = metrics = None
            try:
                extra = next(iterator)
            except StopIteration:
                extra = None
            else:
                raise ValueError('Extra source blocks outside prescribed sequence ownership')
            _remaining(end)
            if _hash_array(clock) != clock_identity or _hash_array(faces) != face_identity:
                raise ValueError('Callback changed original sequence clock/topology identity')
            file_bytes = handle.tell()
            digest = hashlib.sha256()
            digest.update(header)
            digest.update(clock.tobytes())
            digest.update(topology)
            digest.update(index)
            handle.seek(0)
            handle.write(
                PREFIX.pack(
                    MAGIC,
                    len(header),
                    clock.nbytes,
                    len(topology),
                    index_size,
                    file_bytes,
                    digest.digest(),
                )
            )
            handle.seek(payload_offset - index_size)
            handle.write(index)
            handle.flush()
            os.fsync(handle.fileno())
            _remaining(end)
        os.chmod(temporary, 0o644)
        # A signal can arrive after link creation but before os.link returns.
        # Record the attempt first; rollback still removes only our own inode.
        published = True
        os.link(temporary, output)
        _remaining(end)
        maximum, rms = aggregate.values()
        boundary_max, boundary_rms = boundary.values()
        return dict(
            schema=1,
            kind=metadata['kind'],
            complete_bytes=file_bytes,
            block_count=count,
            source_shape=[n, t, 3],
            source_dtype=dtype,
            full_coverage=True,
            audit_passed=True,
            epsilon=float(epsilon),
            max_error=maximum,
            rms_error=rms,
            visible_samples=aggregate.count,
            fresh_block_decodes=count,
            source_audit_chunks=chunks,
            boundary_frame_audits=boundary_frames,
            boundary_vertex_samples=boundary.count,
            boundary_max_error=boundary_max,
            boundary_rms_error=boundary_rms,
            metadata_bytes=payload_offset,
            payload_bytes=file_bytes - payload_offset,
            scope='All original samples; canonical linear playback has no between-sample certificate',
        )
    except BaseException:
        if published and output.exists() and os.path.samestat(output.stat(), temporary.stat()):
            output.unlink()
        raise
    finally:
        temporary.unlink(missing_ok=True)


class MeshSequenceReader:
    """Bounded metadata/index reader and independent block/frame decoder."""

    def __init__(
        self,
        path,
        *,
        max_work_bytes=DEFAULT_WORK_BYTES,
        max_total_bytes=DEFAULT_TOTAL_BYTES,
        deadline=None,
        wall_seconds=600,
    ):
        self._work, self._total_cap = _limits(max_work_bytes, max_total_bytes)
        self._deadline = _deadline(deadline, wall_seconds)
        self._handle = None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError('Mesh sequence input must be a regular file')
                self._handle = os.fdopen(fd, 'rb')
            except BaseException:
                os.close(fd)
                raise
            self._stat = os.fstat(self._handle.fileno())
            if not PREFIX.size < self._stat.st_size <= self._total_cap:
                raise ValueError('Sequence file size exceeds bounds')
            prefix = self._read(PREFIX.size)
            magic, header_size, clock_size, face_size, index_size, file_size, digest = (
                PREFIX.unpack(prefix)
            )
            if (
                magic != MAGIC
                or not 2 <= header_size <= MAX_HEADER_BYTES
                or file_size != self._stat.st_size
                or not 8 <= clock_size <= MAX_FRAMES * 8
                or clock_size % 8
                or not 1 <= face_size <= MAX_TOPOLOGY_BYTES
                or not INDEX.size <= index_size <= MAX_INDEX_BYTES
                or index_size % INDEX.size
            ):
                raise ValueError('Malformed bounded mesh sequence prefix')
            first = PREFIX.size + header_size + clock_size + face_size + index_size
            if first >= file_size:
                raise ValueError('Sequence metadata extent exceeds file size')
            self._persistent = _persistent(
                header_size, clock_size, face_size, index_size, MAX_FACES * 12
            )
            _available(self._work, self._persistent)
            header = self._read(header_size)
            try:
                metadata = json.loads(header)
            except (ValueError, UnicodeDecodeError) as error:
                raise ValueError('Invalid sequence JSON header') from error
            if (
                not isinstance(metadata, dict)
                or type(metadata.get('schema')) is not int
                or metadata.get('full_coverage') is not True
                or type(metadata.get('block_count')) is not int
            ):
                raise ValueError(
                    'Sequence metadata must have strict schema/coverage/count identity'
                )
            try:
                expected = _metadata(
                    metadata['shape'],
                    metadata['dtype'],
                    metadata['block_frames'],
                    metadata['epsilon'],
                    metadata['faces'],
                    metadata.get('topology_dtype', '<u4'),
                )
                if metadata.get('topology_dtype') == '<u4':
                    raise ValueError('Sequence uint32 topology must not name its dtype')
            except (KeyError, TypeError, OverflowError) as error:
                raise ValueError('Malformed sequence metadata identity') from error
            if metadata != expected:
                raise ValueError('Unsupported sequence metadata identity')
            n, t, d, count = _shape(metadata['shape'], metadata['dtype'], metadata['block_frames'])
            if clock_size != t * 8 or index_size != count * INDEX.size:
                raise ValueError('Sequence side information differs from declared identity')
            self._persistent = _persistent(
                header_size, clock_size, face_size, index_size, metadata['faces'] * 12
            )
            _available(self._work, self._persistent)
            clock_raw = self._read(clock_size)
            topology = self._read(face_size)
            self._index = self._read(index_size)
            value = hashlib.sha256()
            value.update(header)
            value.update(clock_raw)
            value.update(topology)
            value.update(self._index)
            if value.digest() != digest:
                raise ValueError('Mesh sequence metadata/index checksum mismatch')
            import numpy as np
            from trajectory_codec import container

            info, descriptors, topology_header = container.layout(
                topology, max_arrays=8, max_rank=3
            )
            topology_meta = info['metadata']
            raw_faces = metadata['faces'] * 12
            if (
                topology_header.get('compression') != 'zstd'
                or info['uncompressed_payload_bytes'] != raw_faces
                or descriptors
                != {'triangles': ((metadata['faces'], 3), np.dtype('<u4'), raw_faces)}
                or not isinstance(topology_meta, dict)
                or type(topology_meta.get('schema')) is not int
                or topology_meta != dict(schema=1, vertices=n)
            ):
                raise ValueError('Global compressed topology has invalid shape/raw size/identity')
            arrays, _ = container.unpack(topology, max_bytes=raw_faces)
            self._times = np.frombuffer(clock_raw, dtype='<f8')
            self._faces = arrays['triangles']
            # Same full identity checks as writing; immutable byte buffers avoid
            # a second long-lived global clock/topology copy during seeking.
            if not np.all(np.isfinite(self._times)) or not np.all(
                self._times[1:] > self._times[:-1]
            ):
                raise ValueError('Sequence global clock must be finite and strictly increasing')
            if (
                self._faces.max() >= n
                or np.any(self._faces[:, 0] == self._faces[:, 1])
                or np.any(self._faces[:, 0] == self._faces[:, 2])
                or np.any(self._faces[:, 1] == self._faces[:, 2])
            ):
                raise ValueError('Sequence faces differ from original vertex domain')
            self._metadata = expected
            self._shape = (n, t, d)
            self._dtype = metadata['dtype']
            self._block_frames = metadata['block_frames']
            self.block_count = count
            extent = first
            for block in range(count):
                start, stop, offset, length, _ = INDEX.unpack_from(self._index, block * INDEX.size)
                if (
                    start != block * self._block_frames
                    or stop != min(t, start + self._block_frames)
                    or offset != extent
                    or not 0 < length <= MAX_BLOCK_BYTES
                    or length > file_size - offset
                ):
                    raise ValueError('Invalid sequence block partition/offset/length')
                extent = offset + length
            if extent != file_size:
                raise ValueError('Sequence contains undescribed trailing data')
            _remaining(self._deadline)
        except BaseException:
            self.close()
            raise

    def _read(self, size):
        _remaining(self._deadline)
        raw = self._handle.read(size)
        if len(raw) != size:
            raise ValueError('Truncated mesh sequence file')
        return raw

    def _unchanged(self):
        if self._handle is None:
            raise ValueError('Mesh sequence reader is closed')
        current = os.fstat(self._handle.fileno())
        if (
            current.st_size,
            current.st_mtime_ns,
            current.st_ctime_ns,
            current.st_dev,
            current.st_ino,
        ) != (
            self._stat.st_size,
            self._stat.st_mtime_ns,
            self._stat.st_ctime_ns,
            self._stat.st_dev,
            self._stat.st_ino,
        ):
            raise ValueError('Mesh sequence file changed while reader was open')
        _remaining(self._deadline)

    @property
    def metadata(self):
        return dict(self._metadata, shape=list(self._shape))

    @property
    def times(self):
        return self._times

    @property
    def triangles(self):
        """Original connectivity in its original integer dtype."""
        dtype = self.metadata.get('topology_dtype', '<u4')
        return self._faces if dtype == '<u4' else self._faces.astype(dtype)

    def block_info(self, block):
        _integer(block, 0, self.block_count - 1, 'block')
        start, stop, offset, length, digest = INDEX.unpack_from(self._index, block * INDEX.size)
        return BlockInfo(start, stop, offset, length, digest.hex())

    def find_frame(self, frame):
        _integer(frame, 0, self._shape[1] - 1, 'frame')
        return frame // self._block_frames

    def find_time(self, value):
        """Return canonical adjacent frame indices and linear interpolation weight."""
        import numpy as np

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.floating))
            or not math.isfinite(value)
        ):
            raise ValueError('Seek time must be a finite scalar')
        value = float(value)
        if value < self._times[0] or value > self._times[-1]:
            raise ValueError('Seek time is outside original clock')
        right = int(np.searchsorted(self._times, value, side='left'))
        if self._times[right] == value:
            return right, right, 0.0
        left = right - 1
        a = float(self._times[left])
        b = float(self._times[right])
        numerator = value - a
        denominator = b - a
        if math.isfinite(numerator) and math.isfinite(denominator):
            alpha = numerator / denominator
        else:
            scale = max(abs(a), abs(b), abs(value), 1.0)
            alpha = ((value / scale) - (a / scale)) / ((b / scale) - (a / scale))
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError('Seek-time interpolation arithmetic failed')
        return left, right, alpha

    def decode_block(self, block, decoder, *, _retained_bytes=0):
        if not callable(decoder):
            raise ValueError('Expected an explicit block decoder callback')
        self._unchanged()
        info = self.block_info(block)
        _integer(_retained_bytes, 0, self._work, 'retained frame bytes')
        decode_work = _available(self._work, self._persistent, _retained_bytes, info.length)
        output_bytes = (
            self._shape[0] * (info.stop - info.start) * 3 * (4 if self._dtype == '<f4' else 8)
        )
        if output_bytes + (1 << 20) > decode_work:
            raise MemoryError('Declared mesh block output exceeds remaining decode workspace')
        self._handle.seek(info.offset)
        packet = self._read(info.length)
        if hashlib.sha256(packet).hexdigest() != info.sha256:
            raise ValueError('Mesh sequence block checksum mismatch')
        record = decoder(
            packet, max_work_bytes=decode_work, wall_seconds=_remaining(self._deadline)
        )
        _record(
            record,
            (self._shape[0], info.stop - info.start, 3),
            self._dtype,
            self._times[info.start : info.stop],
            self._faces,
        )
        self._unchanged()
        return record

    def frame(self, frame, decoder, *, _retained_bytes=0):
        block = self.find_frame(frame)
        info = self.block_info(block)
        frame_bytes = self._shape[0] * 3 * (4 if self._dtype == '<f4' else 8)
        record = self.decode_block(block, decoder, _retained_bytes=_retained_bytes + frame_bytes)
        return record.positions[:, frame - info.start, :].copy()

    def sample(self, value, decoder):
        """Interpolate adjacent decoded source frames; never certify unsampled time."""
        import numpy as np

        left, right, alpha = self.find_time(value)
        if left == right:
            return self.frame(left, decoder)
        first_block = self.find_frame(left)
        second_block = self.find_frame(right)
        if first_block == second_block:
            frame_bytes = self._shape[0] * 3 * (4 if self._dtype == '<f4' else 8)
            info = self.block_info(first_block)
            record = self.decode_block(first_block, decoder, _retained_bytes=2 * frame_bytes)
            first = record.positions[:, left - info.start, :].copy()
            second = record.positions[:, right - info.start, :].copy()
            record = None
        else:
            first = self.frame(left, decoder)
            second = self.frame(right, decoder, _retained_bytes=first.nbytes)
        # Both dense decoded fields are gone before interpolation. Charge two
        # source frames plus float64 casts, products, sum and result buffers.
        scratch = self._shape[0] * 3 * (8 * 5 + (4 if self._dtype == '<f4' else 8))
        _available(self._work, self._persistent, first.nbytes, second.nbytes, scratch)
        # Convex form avoids overflowing (second-first) for opposite signs.
        with np.errstate(over='ignore', invalid='ignore'):
            result = (
                (1 - alpha) * first.astype(np.float64) + alpha * second.astype(np.float64)
            ).astype(self._dtype)
        if not np.all(np.isfinite(result)):
            raise ValueError('Interpolated mesh positions are nonfinite')
        _remaining(self._deadline)
        return result

    def verify_all(self, decoder):
        """Verify each payload and decoded identity sequentially, without source error claims."""
        for block in range(self.block_count):
            record = self.decode_block(block, decoder)
            record = None
        return dict(
            blocks_verified=self.block_count,
            full_coverage=True,
            original_source_error_audited=False,
        )

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
