"""Local, bounded inspection of every archive the system writes, and portable previews.

Native TRCSTREAM1 packets are decoded by the ordinary codec, one packet at a
time. Every other archive (a mesh, an observed field, a tiled field) is
decoded whole by the common decoder registry and shown as one packet
(``player_fields``). TVIEW001 is a visualization export, not a replacement
compressed archive: 8-byte magic, uint32 LE JSON length, UTF-8 JSON, float64
times, float32 positions, then uint8 covered/source visibility and
retained-track arrays, all C order. Version 2 of its header adds, for
registry archives, int32 labels of the kept tracks and uint32 pairs of mesh
edges among them.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import struct
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit
from trajectory_agent.player_fields import open_archive
from trajectory_common.budget import DEFAULT_WORK_BYTES

ARCHIVE_MAGIC = b'TRCSTREAM1\n'
PACKET_MAGIC = b'TRCODEC1'
U64 = struct.Struct('<Q')
PACKET_PREFIX = struct.Struct('<8sII')
TVIEW_MAGIC = b'TVIEW001'
TVIEW_PREFIX = struct.Struct('<8sI')
MAX_ARCHIVE_HEADER = 65536
MAX_PACKET_HEADER = 1 << 20
MAX_PACKETS = 100000
MAX_ARCHIVES = 128
MAX_TRACKS = 1024
MAX_POSITIONS = 262144
MAX_FRAMES = 4096
MAX_TVIEW_HEADER = 256 << 10
MAX_TVIEW_BYTES = 8 << 20

DEFAULT_UPLOAD_BYTES = 512 << 20
STATIC_FILES = {
    'index.html': 'text/html; charset=utf-8',
    'player.js': 'text/javascript; charset=utf-8',
    'player.css': 'text/css; charset=utf-8',
    'demo.tview': 'application/octet-stream',
}


def _int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low},{high}]')
    return value


def _read(handle, count):
    value = handle.read(count)
    if len(value) != count:
        raise ValueError('Truncated trajectory archive')
    return value


def _json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON metadata key')
            result[key] = value
        return result

    def constant(value):
        raise ValueError('Nonfinite JSON metadata')

    try:
        result = json.loads(data, object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError('Malformed trajectory metadata') from exc
    if not isinstance(result, dict):
        raise ValueError('Trajectory metadata must be a JSON object')
    return result


def _shape(value):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(n) is not int for n in value)
        or not 1 <= value[0] <= 2147483647
        or not 1 <= value[1] <= MAX_FRAMES
        or value[2] not in (2, 3)
    ):
        raise ValueError('Expected nonempty (tracks, frames <=4096, 2 or3)')
    return tuple(value)


def _fingerprint(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _descriptors(header):
    import numpy as np

    arrays = header.get('arrays')
    if not isinstance(arrays, list) or not 1 <= len(arrays) <= 256:
        raise ValueError('Invalid native array descriptor count')
    offset = 0
    names = set()
    for item in arrays:
        if not isinstance(item, dict):
            raise ValueError('Invalid native array descriptor')
        name, shape, kind = item.get('name'), item.get('shape'), item.get('dtype')
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 128
            or name in names
            or not isinstance(shape, list)
            or len(shape) > 8
            or any(type(n) is not int or n < 0 for n in shape)
            or not isinstance(kind, str)
        ):
            raise ValueError('Invalid native array dimensions/name')
        try:
            dtype = np.dtype(kind)
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid native array dtype') from exc
        if dtype.kind not in 'biuf' or dtype.hasobject or not 1 <= dtype.itemsize <= 8:
            raise ValueError('Unsupported native numerical array dtype')
        size = math.prod(shape) * dtype.itemsize
        if (
            type(item.get('offset')) is not int
            or item['offset'] != offset
            or type(item.get('bytes')) is not int
            or item['bytes'] != size
            or size > header['raw_bytes'] - offset
        ):
            raise ValueError('Native array offsets/bytes do not partition payload')
        names.add(name)
        offset += size
    if offset != header['raw_bytes']:
        raise ValueError('Native payload has undescribed bytes')


@dataclass(frozen=True, slots=True)
class Packet:
    offset: int
    size: int
    row_start: int
    row_stop: int
    codec: str
    epsilon: float

    def summary(self, index):
        return dict(
            index=index,
            row_start=self.row_start,
            row_stop=self.row_stop,
            tracks=self.row_stop - self.row_start,
            compressed_bytes=self.size,
            codec=self.codec,
            epsilon=self.epsilon,
        )


class ArchiveIndex:
    """Seek-only index; no payload decode and at most100,000 packet records."""

    def __init__(
        self,
        path,
        *,
        name=None,
        archive_id=None,
        max_work_bytes=DEFAULT_WORK_BYTES,
        max_packets=MAX_PACKETS,
    ):
        self.path = Path(path)
        self.name = str(name if name is not None else self.path.name)[:160]
        self.max_work_bytes = _int(max_work_bytes, 'max_work_bytes', 1 << 20, 1 << 30)
        max_packets = _int(max_packets, 'max_packets', 1, MAX_PACKETS)
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError('Archive must be a regular file, not a symlink')
        self.fingerprint = _fingerprint(self.path)
        self.bytes = self.fingerprint[2]
        self.id = (
            archive_id
            or hashlib.sha256(repr((self.path.name, self.fingerprint)).encode()).hexdigest()[:24]
        )
        self._times = None
        records = []
        from trajectory_codec import api

        with self.path.open('rb') as handle:
            if _read(handle, len(ARCHIVE_MAGIC)) != ARCHIVE_MAGIC:
                raise ValueError('Unsupported native archive magic')
            length = U64.unpack(_read(handle, 8))[0]
            if not 2 <= length <= MAX_ARCHIVE_HEADER:
                raise ValueError('Archive identity exceeds header limit')
            identity = _json(_read(handle, length))
            if type(identity.get('version')) is not int or identity['version'] != 1:
                raise ValueError('Unsupported archive identity version')
            self.shape = _shape(identity.get('shape'))
            self.dtype = identity.get('dtype')
            if self.dtype not in ('<f4', '<f8'):
                raise ValueError('Archive dtype must be little-endian float32 orfloat64')
            batch = _int(identity.get('batch_tracks'), 'batch_tracks', 1, 4096)
            first = 0
            while first < self.shape[0]:
                if len(records) >= max_packets:
                    raise ValueError('Archive exceeds packet-index limit')
                size = U64.unpack(_read(handle, 8))[0]
                if not PACKET_PREFIX.size <= size <= self.max_work_bytes:
                    raise MemoryError('Native packet exceeds working-memory limit')
                offset = handle.tell()
                if offset + size > self.bytes:
                    raise ValueError('Truncated native packet payload')
                magic, header_size, _ = PACKET_PREFIX.unpack(_read(handle, PACKET_PREFIX.size))
                if (
                    magic != PACKET_MAGIC
                    or not 2 <= header_size <= MAX_PACKET_HEADER
                    or PACKET_PREFIX.size + header_size > size
                ):
                    raise ValueError('Invalid native packet header')
                header = _json(_read(handle, header_size))
                if (
                    type(header.get('version')) is not int
                    or header['version'] != 1
                    or type(header.get('raw_bytes')) is not int
                    or not 0 <= header['raw_bytes'] <= self.max_work_bytes
                    or header.get('compression') not in ('none', 'zstd')
                ):
                    raise ValueError('Invalid native packet allocation/compression metadata')
                _descriptors(header)
                payload_bytes = size - PACKET_PREFIX.size - header_size
                if header['compression'] == 'none' and payload_bytes != header['raw_bytes']:
                    raise ValueError('Native uncompressed payload length differs')
                if header['compression'] == 'zstd':
                    import zstandard

                    try:
                        parameters = zstandard.get_frame_parameters(
                            _read(handle, min(18, payload_bytes))
                        )
                    except zstandard.ZstdError as exc:
                        raise ValueError('Invalid native Zstd frame header') from exc
                    if (
                        parameters.content_size != header['raw_bytes']
                        or parameters.window_size > self.max_work_bytes
                    ):
                        raise ValueError('Native Zstd size/window exceeds allocation contract')
                meta = header.get('metadata')
                if (
                    not isinstance(meta, dict)
                    or type(meta.get('schema')) is not int
                    or meta['schema'] != 1
                ):
                    raise ValueError('Invalid native packet metadata')
                shape = _shape(meta.get('shape'))
                details = meta.get('details')
                epsilon = meta.get('epsilon')
                codec = meta.get('method')
                if (
                    shape[1:] != self.shape[1:]
                    or shape[0] > batch
                    or first + shape[0] > self.shape[0]
                    or meta.get('dtype') != self.dtype
                    or not isinstance(details, dict)
                    or details.get('shape') != list(shape)
                    or codec not in api.METHODS + ('coverage-subset',)
                    or not isinstance(epsilon, (int, float))
                    or isinstance(epsilon, bool)
                    or not math.isfinite(epsilon)
                    or epsilon <= 0
                ):
                    raise ValueError('Native packet differs from archive contract')
                records.append(Packet(offset, size, first, first + shape[0], codec, float(epsilon)))
                first += shape[0]
                handle.seek(offset + size)
            if handle.read(1):
                raise ValueError('Trailing bytes in native archive')
        self.packets = tuple(records)
        self.check_unchanged()

    def check_unchanged(self):
        if self.path.is_symlink() or _fingerprint(self.path) != self.fingerprint:
            raise ValueError('Archive changed; refresh the archive list')

    def metadata(self):
        return dict(
            id=self.id,
            name=self.name,
            bytes=self.bytes,
            shape=list(self.shape),
            dtype='float32' if self.dtype == '<f4' else 'float64',
            packet_count=len(self.packets),
        )

    def packet_bytes(self, index):
        _int(index, 'packet index', 0, len(self.packets) - 1)
        self.check_unchanged()
        record = self.packets[index]
        with self.path.open('rb') as handle:
            handle.seek(record.offset)
            value = _read(handle, record.size)
        self.check_unchanged()
        return value


def _coverage(source, covered, retained):
    import numpy as np

    source_tracks = int(np.count_nonzero(source.any(axis=1)))
    kept_tracks = int(np.count_nonzero(covered.any(axis=1)))
    source_samples = int(np.count_nonzero(source))
    kept_samples = int(np.count_nonzero(covered))
    return dict(
        source_nonempty_tracks=source_tracks,
        retained_nonempty_tracks=kept_tracks,
        source_visible_samples=source_samples,
        retained_visible_samples=kept_samples,
        track_coverage=kept_tracks / source_tracks if source_tracks else 1.0,
        sample_coverage=kept_samples / source_samples if source_samples else 1.0,
        stored_original_tracks=len(retained),
        dropped_tracks=int(np.count_nonzero(~retained)),
    )


def make_preview(archive, packet_index=0, *, max_tracks=MAX_TRACKS):
    """Decode exactly one packet and export bounded visualization data."""
    import numpy as np
    from trajectory_codec import api

    max_tracks = _int(max_tracks, 'max_tracks', 1, MAX_TRACKS)
    _int(packet_index, 'packet index', 0, len(archive.packets) - 1)
    info = archive.packets[packet_index]
    whole = hasattr(archive, 'record')
    if whole:
        # Decoded once by the registry when the archive was opened.
        archive.check_unchanged()
        decoded = archive.record
    else:
        decoded = api.decode(
            archive.packet_bytes(packet_index), threads=1, max_work_bytes=archive.max_work_bytes
        )
    shape = (info.row_stop - info.row_start, *archive.shape[1:])
    if decoded.positions.shape != shape or decoded.positions.dtype.str != archive.dtype:
        raise ValueError('Decoded packet shape/dtype differs from indexed identity')
    if archive._times is None:
        archive._times = decoded.times.copy()
    elif not np.array_equal(archive._times, decoded.times):
        raise ValueError('Native archive packets have different timestamps')
    retained = decoded.retained_tracks
    retained = np.ones(shape[0], bool) if retained is None else retained
    # A record without a mask shows every sample (a mesh).
    valid = np.ones(shape[:2], bool) if decoded.valid is None else decoded.valid
    source_valid = decoded.source_valid
    source_valid = valid if source_valid is None else source_valid
    if (
        retained.dtype != bool
        or retained.shape != (shape[0],)
        or source_valid.dtype != bool
        or source_valid.shape != shape[:2]
        or not np.array_equal(valid, source_valid & retained[:, None])
    ):
        raise ValueError('Decoded coverage does not preserve original mask/identities')
    count = min(shape[0], max_tracks, MAX_POSITIONS // shape[1])
    # Whole trajectories are sampled once, so original identity stays fixed
    # across every frame and no timestamp is silently removed.
    local = np.linspace(0, shape[0] - 1, count, dtype=np.int64)
    values = decoded.positions[local]
    covered = valid[local]
    source = source_valid[local]
    kept = retained[local]
    with np.errstate(over='ignore', invalid='ignore'):
        preview = np.asarray(values, dtype='<f4')
    if not np.all(np.isfinite(preview[covered])):
        raise ValueError('Visible native coordinates exceed finite float32 preview range')
    preview[~covered] = np.nan
    error = np.hypot.reduce(
        values[covered].astype(np.float64) - preview[covered].astype(np.float64), axis=1
    )
    extra = float(np.max(error, initial=0.0))
    arrays = [
        ('times', np.ascontiguousarray(decoded.times, dtype='<f8')),
        ('positions', np.ascontiguousarray(preview, dtype='<f4')),
        ('valid', np.ascontiguousarray(covered, dtype='u1')),
        ('source_valid', np.ascontiguousarray(source, dtype='u1')),
        ('retained', np.ascontiguousarray(kept, dtype='u1')),
    ]
    labels = edges = None
    if whole:
        labels, edges = archive.extras(local)
        if labels is not None:
            arrays.append(('labels', labels))
        if edges is not None:
            arrays.append(('edges', edges))
    layout = []
    parts = []
    offset = 0
    for name, array in arrays:
        layout.append(
            dict(
                name=name,
                dtype=array.dtype.str,
                shape=list(array.shape),
                offset=offset,
                bytes=array.nbytes,
            )
        )
        parts.append(array.tobytes(order='C'))
        offset += array.nbytes
    meta = dict(
        v=2 if whole else 1,
        archive=archive.metadata(),
        packet_index=packet_index,
        packet_row_start=info.row_start,
        packet_row_stop=info.row_stop,
        source_shape=list(shape),
        shape=[count, shape[1], shape[2]],
        source_dtype='float32' if archive.dtype == '<f4' else 'float64',
        codec=info.codec,
        epsilon=info.epsilon,
        original_ids=(local + info.row_start).tolist(),
        extra_float32_max_error=extra,
        preview_position_error_bound=None if info.epsilon is None else info.epsilon + extra,
        preview_contract='float32 visualization; native tolerance applies before preview cast',
        coverage_scope='native packet before preview sampling',
        coverage=_coverage(source_valid, valid, retained),
        preview_coverage=_coverage(source, covered, kept),
        layout=layout,
        preview_sampling=dict(
            strategy='uniform-original-row',
            selected_tracks=count,
            packet_tracks=shape[0],
            max_tracks=MAX_TRACKS,
            max_positions=MAX_POSITIONS,
        ),
    )
    if whole:
        meta.update(labels=labels is not None, edges=0 if edges is None else len(edges))
    header = json.dumps(meta, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    if len(header) > MAX_TVIEW_HEADER:
        raise ValueError('Preview metadata exceeds header limit')
    result = TVIEW_PREFIX.pack(TVIEW_MAGIC, len(header)) + header + b''.join(parts)
    if len(result) > MAX_TVIEW_BYTES:
        raise MemoryError('Portable preview exceeds byte limit')
    archive.check_unchanged()
    return result


class ArchiveRegistry:
    """A bounded listing, one live index, and a bounded private upload spool."""

    def __init__(
        self,
        archive_dir,
        *,
        max_upload_bytes=DEFAULT_UPLOAD_BYTES,
        max_work_bytes=DEFAULT_WORK_BYTES,
    ):
        self.directory = Path(archive_dir).resolve()
        if not self.directory.is_dir():
            raise ValueError('Archive directory does not exist')
        self.max_upload_bytes = _int(max_upload_bytes, 'max_upload_bytes', 1, 4 << 30)
        self.max_work_bytes = _int(max_work_bytes, 'max_work_bytes', 1 << 20, 1 << 30)
        self._temporary = tempfile.TemporaryDirectory(prefix='trajectory-player-')
        self.spool = Path(self._temporary.name)
        self._uploads = {}
        self._entries = {}
        self._cache = None
        self._spooled = 0
        self.listing_truncated = False
        self.refresh()

    def close(self):
        self._cache = None
        self._temporary.cleanup()

    def refresh(self):
        entries = dict(self._uploads)
        truncated = False
        # Do not sort/materialize an unbounded directory inventory.
        with os.scandir(self.directory) as inventory:
            for item in inventory:
                if not item.name.lower().endswith('.trc') or not item.is_file(
                    follow_symlinks=False
                ):
                    continue
                if len(entries) >= MAX_ARCHIVES:
                    truncated = True
                    break
                path = self.directory / item.name
                fingerprint = _fingerprint(path)
                key = hashlib.sha256(repr((item.name, fingerprint)).encode()).hexdigest()[:24]
                entries[key] = (path, item.name)
        self._entries = entries
        self.listing_truncated = truncated
        if self._cache is not None and self._cache.id not in entries:
            self._cache = None
        return [
            dict(id=key, name=name, bytes=path.stat().st_size)
            for key, (path, name) in sorted(entries.items(), key=lambda item: item[1][1])
        ]

    def index(self, key):
        if (
            not isinstance(key, str)
            or not re.fullmatch('[0-9a-f]{24}', key)
            or key not in self._entries
        ):
            raise LookupError('Unknown archive ID')
        if self._cache is not None and self._cache.id == key:
            self._cache.check_unchanged()
            return self._cache
        path, name = self._entries[key]
        self._cache = None
        self._cache = open_archive(
            path, name=name, archive_id=key, max_work_bytes=self.max_work_bytes
        )
        return self._cache

    def upload(self, stream, length, name='uploaded.trc'):
        length = _int(length, 'Content-Length', 1, self.max_upload_bytes)
        if len(self._entries) >= MAX_ARCHIVES:
            # A bounded directory listing must not prevent opening another
            # explicit browser file. Evict only listing metadata, never files.
            evict = next((key for key in reversed(self._entries) if key not in self._uploads), None)
            if evict is None:
                raise MemoryError('Uploaded archive listing limit reached')
            self._entries.pop(evict)
            if self._cache is not None and self._cache.id == evict:
                self._cache = None
            self.listing_truncated = True
        if self._spooled + length > self.max_upload_bytes:
            raise MemoryError('Upload disk-spool budget exhausted')
        # Name is display metadata only; filesystem paths always come from
        # mkstemp, never from browser input.
        name = str(name).replace('\\', '/').rsplit('/', 1)[-1]
        name = ''.join(c for c in name if c.isprintable())[:160] or 'uploaded.trc'
        fd, filename = tempfile.mkstemp(prefix='upload-', suffix='.trc', dir=self.spool)
        path = Path(filename)
        try:
            with os.fdopen(fd, 'wb') as handle:
                remaining = length
                while remaining:
                    chunk = stream.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ValueError('Truncated upload body')
                    handle.write(chunk)
                    remaining -= len(chunk)
                handle.flush()
            key = hashlib.sha256(repr((path.name, _fingerprint(path))).encode()).hexdigest()[:24]
            index = open_archive(
                path, name=name, archive_id=key, max_work_bytes=self.max_work_bytes
            )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self._spooled += length
        self._uploads[key] = (path, name)
        self._entries[key] = (path, name)
        self._cache = index
        return index


@contextmanager
def _deadline(seconds):
    # Production HTTPServer runs in the main thread, one request at a time.
    # Thread-based embedding still gets socket deadlines and bounded codecs.
    enabled = threading.current_thread() is threading.main_thread() and hasattr(signal, 'setitimer')
    previous = None
    if enabled:
        previous = signal.getsignal(signal.SIGALRM)

        def expired(signum, frame):
            raise TimeoutError('Player request deadline exhausted')

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        if enabled:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


class PlayerServer(HTTPServer):
    """Single-thread server: at most one native decoder runs at a time."""

    request_queue_size = 4
    allow_reuse_address = True

    def __init__(
        self,
        archive_dir,
        port=8766,
        *,
        max_upload_bytes=DEFAULT_UPLOAD_BYTES,
        max_work_bytes=DEFAULT_WORK_BYTES,
        request_seconds=60.0,
        asset_root=None,
    ):
        if (
            not isinstance(request_seconds, (int, float))
            or not math.isfinite(request_seconds)
            or not 0 < request_seconds <= 120
        ):
            raise ValueError('request_seconds must be finite in (0,120]')
        _int(port, 'port', 0, 65535)
        self.request_seconds = float(request_seconds)
        self.registry = ArchiveRegistry(
            archive_dir, max_upload_bytes=max_upload_bytes, max_work_bytes=max_work_bytes
        )
        self.asset_root = (
            Path(asset_root) if asset_root else Path(__file__).resolve().parent / 'web/player'
        )
        try:
            super().__init__(('127.0.0.1', port), PlayerHandler)
        except BaseException:
            self.registry.close()
            raise

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(min(15.0, self.request_seconds))
        return connection, address

    def server_close(self):
        super().server_close()
        self.registry.close()


class PlayerHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'TrajectoryPlayer/1'

    def log_message(self, format, *args):
        pass

    def _send(self, status, data, kind='application/json; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)

    def _result(self, status, value):
        self._send(status, json.dumps(value, separators=(',', ':'), allow_nan=False).encode())

    def _origin(self):
        port = self.server.server_port
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if port == 80:
            hosts |= {'127.0.0.1', 'localhost'}
        host = self.headers.get_all('Host', [])
        if len(host) != 1 or host[0] not in hosts:
            raise PermissionError('Host must be the local player')
        origins = self.headers.get_all('Origin', [])
        if len(origins) > 1 or origins and origins[0] not in {'http://' + h for h in hosts}:
            raise PermissionError('Cross-origin player request rejected')

    def _dispatch(self, method):
        self._origin()
        target = urlsplit(self.path)
        if target.scheme or target.netloc or target.fragment:
            raise ValueError('Invalid request target')
        query = (
            parse_qs(target.query, keep_blank_values=True, strict_parsing=True)
            if target.query
            else {}
        )
        if method == 'POST':
            if target.path != '/api/open' or set(query) - {'name'}:
                raise LookupError('Unknown upload endpoint')
            if self.headers.get('Transfer-Encoding') is not None:
                raise ValueError('Chunked/transfer-encoded uploads are not accepted')
            lengths = self.headers.get_all('Content-Length', [])
            if len(lengths) != 1 or not re.fullmatch('0|[1-9][0-9]{0,9}', lengths[0]):
                raise ValueError('One fixed Content-Length is required')
            length = int(lengths[0])
            if not 1 <= length <= self.server.registry.max_upload_bytes:
                raise MemoryError('Upload exceeds byte limit')
            if self.headers.get_content_type() != 'application/octet-stream':
                raise ValueError('Upload Content-Type must be application/octet-stream')
            names = query.get('name', ['uploaded.trc'])
            if len(names) != 1:
                raise ValueError('Upload has multiple display names')
            index = self.server.registry.upload(self.rfile, length, names[0])
            self._result(201, dict(archive=index.metadata()))
            return
        if method != 'GET':
            raise LookupError('Unsupported request method')
        if target.path == '/api/archives':
            if query:
                raise ValueError('Archive listing accepts no query parameters')
            archives = self.server.registry.refresh()
            self._result(
                200,
                dict(
                    archives=archives,
                    listed=len(archives),
                    limit=MAX_ARCHIVES,
                    truncated=self.server.registry.listing_truncated,
                    hint='Directory listing is bounded; open a native file to inspect other archives.',
                ),
            )
            return
        match = re.fullmatch('/api/archives/([0-9a-f]{24})(?:/packets/([0-9]+))?', target.path)
        if match:
            index = self.server.registry.index(match[1])
            if match[2] is None:
                if query:
                    raise ValueError('Archive metadata accepts no query parameters')
                self._result(
                    200,
                    dict(
                        archive=index.metadata(),
                        packets=[p.summary(i) for i, p in enumerate(index.packets[:16])],
                        packets_returned=min(16, len(index.packets)),
                        packets_total=len(index.packets),
                    ),
                )
            else:
                if set(query) - {'max_tracks'} or len(query.get('max_tracks', ['1024'])) != 1:
                    raise ValueError('Invalid preview query')
                raw = query.get('max_tracks', ['1024'])[0]
                if not re.fullmatch('[0-9]{1,4}', raw):
                    raise ValueError('Invalid preview track count')
                data = make_preview(index, int(match[2]), max_tracks=int(raw))
                self._send(200, data, 'application/octet-stream')
            return
        name = 'index.html' if target.path == '/' else target.path.removeprefix('/')
        if name not in STATIC_FILES:
            raise LookupError('Unknown player endpoint')
        if query and (
            name != 'index.html'
            or set(query) != {'preview'}
            or len(query['preview']) != 1
            or not re.fullmatch('[A-Za-z0-9_.-]{1,160}\\.tview', query['preview'][0])
        ):
            raise ValueError('Invalid static preview query')
        root = self.server.asset_root.resolve()
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise LookupError('Player asset is missing')
        with path.open('rb') as handle:
            data = handle.read(MAX_TVIEW_BYTES + 1)
        if len(data) > MAX_TVIEW_BYTES:
            raise MemoryError('Player asset exceeds byte limit')
        self._send(200, data, STATIC_FILES[name])

    def _request(self, method):
        try:
            self._dispatch(method)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except PermissionError as exc:
            self._result(403, dict(error=str(exc)[:400]))
        except LookupError as exc:
            self._result(404, dict(error=str(exc)[:400]))
        except MemoryError as exc:
            self._result(413, dict(error=str(exc)[:400]))
        except (TimeoutError, socket.timeout) as exc:
            self._result(408, dict(error=str(exc)[:400]))
        except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
            self._result(400, dict(error=str(exc)[:400]))

    def handle_one_request(self):
        # Include request headers, upload streaming and native decode in the
        # absolute production deadline; an inactivity timeout alone is weaker.
        with _deadline(self.server.request_seconds):
            return super().handle_one_request()

    def do_GET(self):
        self._request('GET')

    def do_POST(self):
        self._request('POST')

    def do_OPTIONS(self):
        self._request('OPTIONS')


def parser():
    value = argparse.ArgumentParser(prog='trajectory', description=__doc__)
    commands = value.add_subparsers(dest='command', required=True)
    for name in ('serve', 'export'):
        sub = commands.add_parser(name)
        sub.add_argument('--memory-mib', type=int, default=2048)
        sub.add_argument('--work-mib', type=int, default=256)
        sub.add_argument('--cpu-seconds', type=int, default=3600)
        if name == 'serve':
            sub.add_argument('--archive-dir', type=Path, required=True)
            sub.add_argument('--port', type=int, default=8766)
            sub.add_argument('--max-upload-mib', type=int, default=512)
            sub.add_argument('--request-seconds', type=float, default=60.0)
        else:
            sub.add_argument('archive', type=Path)
            sub.add_argument('-o', '--output', type=Path, required=True)
            sub.add_argument('--packet', type=int, default=0)
            sub.add_argument('--max-tracks', type=int, default=MAX_TRACKS)
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if (
            not 256 <= args.memory_mib <= 2048
            or not 1 <= args.work_mib <= min(args.memory_mib, 1024)
            or not 1 <= args.cpu_seconds <= 86400
        ):
            raise ValueError(
                'Require memory256..2048MiB, workspace1..1024MiB and finite CPU1..86400s'
            )
        from trajectory_codec.cli import set_limits

        # The player only displays. Where the platform refuses an address-space
        # limit it runs under its working-memory caps and says so.
        limited = set_limits(1, args.memory_mib, args.cpu_seconds, require_memory_limit=False)
        if not limited:
            print(
                'trajectory-player: this platform does not enforce the address-space limit; '
                'the working-memory caps still apply',
                file=__import__('sys').stderr,
            )
        if args.command == 'export':
            index = open_archive(args.archive, max_work_bytes=args.work_mib << 20)
            data = make_preview(index, args.packet, max_tracks=args.max_tracks)
            if args.output.exists() or args.output.is_symlink():
                raise ValueError('Preview output must be a new file')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(
                prefix=args.output.name + '.', suffix='.partial', dir=args.output.parent
            )
            temporary = Path(name)
            try:
                with os.fdopen(fd, 'wb') as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, args.output)
                temporary.unlink()
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            print(
                json.dumps(
                    dict(output=str(args.output.resolve()), bytes=len(data), packet=args.packet)
                )
            )
            return 0
        server = PlayerServer(
            args.archive_dir,
            args.port,
            max_upload_bytes=args.max_upload_mib << 20,
            max_work_bytes=args.work_mib << 20,
            request_seconds=args.request_seconds,
        )
        if hasattr(signal, 'SIGTERM'):
            signal.signal(
                signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt())
            )
        try:
            print(
                json.dumps(
                    dict(
                        url=f'http://127.0.0.1:{server.server_port}',
                        single_decoder=True,
                        address_space_limit=limited,
                        max_upload_bytes=server.registry.max_upload_bytes,
                        max_preview_tracks=MAX_TRACKS,
                        max_preview_positions=MAX_POSITIONS,
                    )
                ),
                flush=True,
            )
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    except (ValueError, MemoryError, OSError, LookupError, TimeoutError) as exc:
        print('trajectory-player: ' + str(exc), file=__import__('sys').stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
