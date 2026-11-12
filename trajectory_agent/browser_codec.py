"""A bounded browser bridge for the existing quantized trajectory codecs.

BTRJ001 carries the same integer deltas or polynomial controls as native
packets, with reversible native storage layouts restored before gzip coding.
It does not store the dense reconstructed XYZ sequence for sparse methods.
Browser bytes and native Zstd packet bytes are separate measurements.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import zlib

import numpy as np

MAGIC = b'BTRJ001\n'
PREFIX = struct.Struct('<8sI')
MAX_HEADER_BYTES = 2 << 20
MAX_RAW_BYTES = 32 << 20
MAX_DECODED_BYTES = 64 << 20
MAX_PACKETS = 2048
MAX_FRAMES = 4096
MAX_SAFE_INTEGER = 2**53 - 1
SUPPORTED_METHODS = (
    'raw',
    'raw-zstd',
    'raw-shuffle-zstd',
    'quantized',
    'delta',
    'delta2',
    'rdp-linear',
    'greedy-linear',
    'greedy-mixed',
    'split-cubic',
    'dp-linear',
    'dp-mixed',
    'dp-count',
    'grouped-sparse',
)


class UnsupportedBrowserCodec(ValueError):
    """The native candidate needs a decoder not included in this browser bridge."""


def _limit(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    return value


def _finite_json(value):
    try:
        result = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError('Browser metadata must contain finite JSON values') from exc
    if len(result.encode()) > MAX_HEADER_BYTES // 2:
        raise ValueError('Browser user metadata is oversized')
    return json.loads(result)


def _array(array):
    a = np.asarray(array)
    if a.dtype.kind not in 'biuf' or a.dtype.hasobject or a.ndim > 4:
        raise ValueError('Unsupported browser numerical array')
    if a.dtype.kind in 'iu' and a.size:
        if float(np.max(a)) > MAX_SAFE_INTEGER or float(np.min(a)) < -MAX_SAFE_INTEGER:
            raise ValueError('Browser integer record exceeds exact JavaScript Number range')
    if a.dtype.kind == 'f' and not np.all(np.isfinite(a)):
        raise ValueError('Browser encoded arrays must be finite (hidden coordinates are absent)')
    return np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<'))


def _canonical_packet(blob, max_work_bytes):
    from trajectory_codec import api, container
    from trajectory_codec.native import temporal_layout

    decoded = api.decode(blob, threads=1, max_work_bytes=max_work_bytes)
    arrays, meta = container.unpack(blob, max_bytes=max_work_bytes)
    method = meta['method']
    if method not in SUPPORTED_METHODS:
        raise UnsupportedBrowserCodec(
            'Browser bridge does not support native method ' + str(method)
        )
    details = dict(meta['details'])
    times = arrays.pop('_times')
    packed = arrays.pop('_valid')
    shape = tuple(meta['shape'])
    valid = decoded.valid
    if details.get('storage_layout'):
        ordered_valid = valid[arrays['track_order']] if details.get('track_ordered') else valid
        arrays, details = temporal_layout.restore(arrays, details, ordered_valid, max_work_bytes)
    if details.get('format') == 'polynomial-runs':
        mode = 'polynomial-runs'
        names = ('ends', 'degrees', 'controls', 'run_segments', 'run_controls')
        arrays = {name: arrays[name] for name in names} | (
            {'track_order': arrays['track_order']} if details.get('track_ordered') else {}
        )
        parameters = dict(q=details['q'], origin=details['origin'])
    elif details.get('format') == 'raw-fallback':
        mode = 'raw'
        arrays = {'values': arrays['raw_coordinates']}
        parameters = {}
    elif method in ('raw', 'raw-zstd', 'raw-shuffle-zstd') or details.get('raw_fallback'):
        mode = 'raw'
        # Shuffle is lossless; restore the source values to the canonical
        # browser record without adding an extra quantization step.
        arrays = {'values': np.ascontiguousarray(decoded.positions[valid])}
        parameters = {}
    elif method in ('delta', 'delta2', 'quantized'):
        mode = 'quantized' if method == 'quantized' else 'delta'
        arrays = {'values': arrays['values']}
        parameters = dict(q=details['q'], order=2 if method == 'delta2' else 1)
    else:
        raise UnsupportedBrowserCodec('Unsupported native browser payload format')
    arrays['valid'] = packed
    return (
        arrays,
        dict(
            mode=mode,
            native_method=method,
            shape=list(shape),
            source_dtype='float32' if meta['dtype'] == '<f4' else 'float64',
            epsilon=meta['epsilon'],
            **parameters,
        ),
        times,
        decoded,
    )


def pack_browser_archive(
    packets,
    *,
    organ_ids=None,
    original_ids=None,
    metadata=None,
    max_work_bytes=256 << 20,
    max_raw_bytes=MAX_RAW_BYTES,
    max_decoded_bytes=MAX_DECODED_BYTES,
):
    """Convert bounded native packets to one genuinely compressed browser bundle.

    All packets must describe adjacent track blocks of the same time sequence.
    No dropped-track wrapper is supported: topology births/disappearances are
    ordinary source visibility. Organ labels and original IDs are stored once.
    Source float64 is displayed in float32; its additional cast error is measured
    and recorded, independently of the native source-dtype error contract.
    """
    max_raw_bytes = _limit(max_raw_bytes, 'max_raw_bytes', 1 << 20, MAX_RAW_BYTES)
    max_decoded_bytes = _limit(max_decoded_bytes, 'max_decoded_bytes', 1 << 20, MAX_DECODED_BYTES)
    max_work_bytes = _limit(max_work_bytes, 'max_work_bytes', 1 << 20, 2 << 30)
    if not isinstance(packets, (list, tuple)) or not 1 <= len(packets) <= MAX_PACKETS:
        raise ValueError('Browser bridge requires 1..2048 bounded native packets')
    user = _finite_json({} if metadata is None else metadata)
    if not isinstance(user, dict):
        raise ValueError('Browser metadata must be an object')
    parts = []
    descriptors = []
    raw_at = 0

    def add(name, array):
        nonlocal raw_at
        a = _array(array)
        size = a.nbytes
        if raw_at + size > max_raw_bytes:
            raise MemoryError('Browser typed-array payload exceeds byte cap')
        descriptors.append(
            dict(name=name, dtype=a.dtype.str, shape=list(a.shape), offset=raw_at, bytes=size)
        )
        parts.append(a.tobytes(order='C'))
        raw_at += size

    records = []
    times = None
    total_tracks = 0
    dims = None
    frames = None
    source_dtype = None
    cast_error = 0.0
    hashes = []
    native_bytes = 0
    visible_samples = 0
    for i, blob in enumerate(packets):
        if not isinstance(blob, bytes) or len(blob) > max_work_bytes:
            raise ValueError('Invalid native packet bytes')
        arrays, details, current_times, decoded = _canonical_packet(blob, max_work_bytes)
        m, t, d = details['shape']
        if not 1 <= t <= MAX_FRAMES or d not in (2, 3):
            raise ValueError('Invalid browser field dimensions')
        if (total_tracks + m) * t * d * 4 > max_decoded_bytes:
            raise MemoryError('Browser decoded position buffer exceeds cap')
        if times is None:
            times = current_times
            frames = t
            dims = d
            source_dtype = details['source_dtype']
            add('times', times)
        elif (
            (t, d) != (frames, dims)
            or details['source_dtype'] != source_dtype
            or not np.array_equal(times, current_times)
        ):
            raise ValueError('Native packet timestamps, dimensions or dtype disagree')
        with np.errstate(over='ignore', invalid='ignore'):
            display = decoded.positions.astype(np.float32)
        if not np.all(np.isfinite(display[decoded.valid])):
            raise ValueError('Visible native coordinates exceed float32 display range')
        e = np.hypot.reduce(
            decoded.positions[decoded.valid].astype(np.float64)
            - display[decoded.valid].astype(np.float64),
            axis=1,
        )
        cast_error = max(cast_error, float(np.max(e, initial=0.0)))
        names = {}
        for name, value in sorted(arrays.items()):
            key = f'p{i}/{name}'
            add(key, value)
            names[name] = key
        records.append(dict(details, row_start=total_tracks, arrays=names))
        total_tracks += m
        visible_samples += int(decoded.valid.sum())
        native_bytes += len(blob)
        hashes.append(hashlib.sha256(blob).hexdigest())

    def labels(value, default, name):
        a = np.asarray(default if value is None else value)
        if a.shape != (total_tracks,) or a.dtype.kind not in 'iu':
            raise ValueError(name + ' must have one integer per source track')
        _array(a)
        return _array(a.astype(np.int64, copy=False))

    ids = labels(original_ids, np.arange(total_tracks, dtype=np.int32), 'original_ids')
    if len(np.unique(ids)) != total_tracks or np.any(ids < 0):
        raise ValueError('Original track IDs must be unique and nonnegative')
    organs = labels(organ_ids, np.zeros(total_tracks, dtype=np.int32), 'organ_ids')
    if np.any(organs < -(2**31)) or np.any(organs > 2**31 - 1):
        raise ValueError('Organ labels must fit signed int32 for the browser')
    add('original_ids', ids)
    add('organ_ids', organs)
    raw = b''.join(parts)
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    header = dict(
        v=1,
        compression='gzip',
        shape=[total_tracks, frames, dims],
        source_dtype=source_dtype,
        display_dtype='float32',
        raw_bytes=len(raw),
        compressed_payload_bytes=len(compressed),
        payload_crc32=zlib.crc32(raw),
        arrays=descriptors,
        packets=records,
        native_packet_bytes=native_bytes,
        native_packet_sha256=hashes,
        extra_float32_max_error=cast_error,
        visible_samples=visible_samples,
        full_coverage=True,
        metadata=user,
        limits=dict(max_raw_bytes=max_raw_bytes, max_decoded_bytes=max_decoded_bytes),
    )
    encoded = json.dumps(header, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(encoded) > MAX_HEADER_BYTES:
        raise MemoryError('Browser bundle header exceeds cap')
    return PREFIX.pack(MAGIC, len(encoded)) + encoded + compressed


def browser_bundle_info(blob):
    """Inspect a bridge's full byte cost without decoding numerical arrays."""
    if not isinstance(blob, bytes) or len(blob) < PREFIX.size:
        raise ValueError('Truncated browser bundle')
    magic, size = PREFIX.unpack_from(blob)
    if magic != MAGIC or not 2 <= size <= MAX_HEADER_BYTES or PREFIX.size + size > len(blob):
        raise ValueError('Invalid browser bundle header')
    header = json.loads(blob[PREFIX.size : PREFIX.size + size])
    if header.get('v') != 1 or header.get('compression') != 'gzip':
        raise ValueError('Unsupported browser bundle')
    return dict(header, bytes=len(blob), header_bytes=PREFIX.size + size)
