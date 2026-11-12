"""Exact RGB8 motion coding with normalization-aware physical predictors.

This bounded codec preserves *codes*, including arbitrary codes on zero-range
axes. Per-frame legacy min/max metadata is an explicit, fingerprinted decoder
dependency and belongs in the counted package. Predictors are approximate;
modulo-256 integer residuals recover every original byte without clipping it.

Causal predictors use previously reconstructed codes. Sparse predictors store
uint8 knot codes, decompress them before prediction, and interpolate their
legacy-decoded physical offsets. No source float trajectories, hidden model or
cross-GOP identities are needed. Time means consecutive GOP-local frame order.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import zlib

MAGIC = b'UNORM01\0'
PREFIX = struct.Struct('<8sII')
METHODS = ('normalized-delta', 'normalized-linear', 'normalized-knots4', 'normalized-knots8')
MAX_CODE_BYTES = 16 << 20
MAX_PACKET_BYTES = 34 << 20
MAX_HEADER = 16 << 10
MAX_WORK_BYTES = 256 << 20
_HEADER_FIELDS = {
    'schema',
    'kind',
    'method',
    'shape',
    'dtype',
    'metadata_sha256',
    'source_sha256',
    'model_frames',
    'model_raw_bytes',
    'model_compressed_bytes',
    'residual_raw_bytes',
    'residual_compressed_bytes',
    'prediction_range',
    'storage',
}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')


def _deadline(seconds):
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or not 0 < seconds <= 3600
    ):
        raise ValueError('wall_seconds must be finite and in (0,3600]')
    return time.monotonic() + seconds


def _check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Normalization-aware codec deadline exhausted')


def _shape(shape, work):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(n) is not int for n in shape)
    ):
        raise ValueError('Expected an explicit RGB8 trajectory shape')
    n, t, d = shape
    side = math.isqrt(n) if n > 0 else 0
    if (
        not 1 <= side <= 512
        or side * side != n
        or not 1 <= t <= 64
        or d != 3
        or n * t * 3 > MAX_CODE_BYTES
    ):
        raise ValueError('RGB8 grid must be square, at most512x512x64frames and16MiB')
    if type(work) is not int or not 1 << 20 <= work <= MAX_WORK_BYTES:
        raise ValueError('max_work_bytes must be1..256MiB')
    # Includes caller source/output, model, packet/raw buffers, source audit and
    # conservative float64 frame temporaries; no complete physical field exists.
    needed = n * t * 3 * 12 + n * 3 * 64 + (8 << 20)
    if needed > work:
        raise MemoryError('Normalization-aware source/model/residual/audit exceeds workspace')
    return n, t, side, needed


def _metas(metas, n, t):
    import numpy as np

    if not isinstance(metas, (list, tuple)) or len(metas) != t:
        raise ValueError('One original XYZ min/max record is required per frame')
    canonical = []
    for record in metas:
        if (
            not isinstance(record, dict)
            or set(record) != {'shape', 'dtype', 'mins', 'maxs'}
            or record['shape'] != [n, 3]
            or any(type(x) is not int for x in record['shape'])
            or record['dtype'] != 'float32'
        ):
            raise ValueError('Malformed original XYZ metadata shape or dtype')
        for name in ('mins', 'maxs'):
            values = record[name]
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError('XYZ ranges need three finite numbers')
            for v in values:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError('XYZ ranges need three finite numbers')
                try:
                    finite = math.isfinite(float(v)) and abs(v) <= float(np.finfo(np.float32).max)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError('XYZ range exceeds finite float32')
        if any(a > b for a, b in zip(record['mins'], record['maxs'])):
            raise ValueError('XYZ minimum exceeds maximum')
        canonical.append(
            dict(
                shape=[n, 3], dtype='float32', mins=list(record['mins']), maxs=list(record['maxs'])
            )
        )
    low = np.asarray([m['mins'] for m in canonical], dtype=np.float32)
    high = np.asarray([m['maxs'] for m in canonical], dtype=np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        span = high - low
    if not np.isfinite(span).all() or np.any(span < 0):
        raise ValueError('XYZ float32 range subtraction overflows')
    return low, span, hashlib.sha256(_json(canonical)).hexdigest()


def _physical(code, low, span):
    """The original upper-byte /65535 float32 stages, never division by255."""
    import numpy as np

    normalized = ((code.astype(np.uint16) << 8) / 65535.0).astype(np.float32)
    return normalized * span + low


def _code_prediction(physical, low, span):
    """Bound the *predictor* only; exact residuals retain all source values."""
    import numpy as np

    value = np.zeros(physical.shape, dtype=np.float64)
    live = span != 0
    value[:, live] = (
        (physical[:, live].astype(np.float64) - low[live].astype(np.float64))
        / span[live].astype(np.float64)
    ) * (65535.0 / 256.0)
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite normalized predictor')
    return np.rint(np.clip(value, 0.0, 255.0)).astype(np.uint16)


def _model_frames(method, frames):
    if method not in METHODS:
        raise ValueError('Unknown normalization-aware method')
    if method.startswith('normalized-knots'):
        step = 4 if method == 'normalized-knots4' else 8
        return sorted(set(range(0, frames, step)) | {frames - 1})
    return []


def _storage(array):
    # Full frame, then channel, then original row-major grid slots. This retains
    # local spatial byte context without a new permutation or identity map.
    return array.transpose(1, 2, 0).tobytes(order='C')


def _from_storage(raw, n, t):
    import numpy as np

    if len(raw) != n * t * 3:
        raise ValueError('Normalized array extent mismatch')
    return np.frombuffer(raw, dtype=np.uint8).reshape(t, 3, n).transpose(2, 0, 1).copy()


def _compress(raw):
    import zstandard as zstd

    if not raw:
        return b''
    return zstd.ZstdCompressor(
        level=9, threads=0, write_checksum=True, write_content_size=True
    ).compress(raw)


def _decompress(blob, expected, work):
    import zstandard as zstd

    if expected == 0:
        if blob:
            raise ValueError('A causal predictor cannot carry a hidden model')
        return b''
    if not blob:
        raise ValueError('Missing normalization-aware compressed payload')
    params = zstd.get_frame_parameters(blob)
    # Our content-sized frames never need a history window larger than their
    # full output. Reject oversized hostile windows rather than budgeting each
    # window independently on top of the numerical workspace.
    if params.content_size != expected or params.window_size > min(work, expected):
        raise ValueError('Normalized Zstd content/window exceeds declared extent')
    raw = zstd.ZstdDecompressor().decompress(blob, max_output_size=expected, allow_extra_data=False)
    if len(raw) != expected:
        raise ValueError('Normalized decompressed extent mismatch')
    return raw


def _reconstruct(residual, model, knots, low, span, method, deadline, source=None):
    """Make residuals or decode them, feeding only reconstructed state forward."""
    import numpy as np

    n, t, _ = residual.shape
    out = np.empty(residual.shape, dtype=np.uint8)
    previous = before_previous = None
    right = 0
    for j in range(t):
        _check(deadline)
        if knots:
            while knots[right] < j:
                right += 1
            if knots[right] == j:
                predicted = model[:, right].astype(np.uint16)
            else:
                a, b = knots[right - 1], knots[right]
                left_x = _physical(model[:, right - 1], low[a], span[a]).astype(np.float64)
                right_x = _physical(model[:, right], low[b], span[b]).astype(np.float64)
                physical = left_x + ((j - a) / (b - a)) * (right_x - left_x)
                predicted = _code_prediction(physical, low[j], span[j])
        elif previous is None:
            predicted = np.zeros((n, 3), dtype=np.uint16)
        else:
            physical = previous.astype(np.float64)
            if method == 'normalized-linear' and before_previous is not None:
                physical = 2.0 * physical - before_previous.astype(np.float64)
            predicted = _code_prediction(physical, low[j], span[j])
        if source is not None:
            residual[:, j] = (
                (source[:, j].astype(np.int16) - predicted.astype(np.int16)) & 255
            ).astype(np.uint8)
        out[:, j] = ((predicted + residual[:, j].astype(np.uint16)) & 255).astype(np.uint8)
        if source is not None and not np.array_equal(out[:, j], source[:, j]):
            raise ValueError('Normalized residual formation failed exact reconstruction')
        if not knots:
            before_previous, previous = previous, _physical(out[:, j], low[j], span[j])
    return out


def _unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('Duplicate normalized packet metadata key')
        result[k] = v
    return result


def _packet(blob, work):
    if not isinstance(blob, bytes) or not PREFIX.size < len(blob) <= MAX_PACKET_BYTES:
        raise ValueError('Invalid normalization-aware packet extent')
    if type(work) is not int or not 1 << 20 <= work <= MAX_WORK_BYTES:
        raise ValueError('max_work_bytes must be1..256MiB')
    # Account for the input and parsing slices before trusting a small shape
    # header that might otherwise hide an oversized compressed byte string.
    if len(blob) * 3 + (8 << 20) > work:
        raise MemoryError('Normalization-aware input/parsing buffers exceed workspace')
    magic, size, checksum = PREFIX.unpack_from(blob)
    if magic != MAGIC or not 0 < size <= MAX_HEADER or PREFIX.size + size >= len(blob):
        raise ValueError('Invalid normalization-aware packet header')
    header_raw = blob[PREFIX.size : PREFIX.size + size]
    header = json.loads(header_raw, object_pairs_hook=_unique_pairs)
    if (
        not isinstance(header, dict)
        or set(header) != _HEADER_FIELDS
        or type(header['schema']) is not int
        or header['schema'] != 1
        or header['kind'] != 'unified-normalized-rgb8-v1'
        or header['dtype'] != '|u1'
        or header['method'] not in METHODS
        or header['storage'] != 'frame-channel-original-grid'
        or header['prediction_range'] != 'clamp-predictor-only-then-exact-modulo256'
    ):
        raise ValueError('Unsupported normalization-aware packet policy')
    n, t, side, needed = _shape(header['shape'], work)
    knots = _model_frames(header['method'], t)
    if header['model_frames'] != knots or any(type(x) is not int for x in header['model_frames']):
        raise ValueError('Noncanonical normalized knot model')
    expected = {'model_raw_bytes': n * len(knots) * 3, 'residual_raw_bytes': n * t * 3}
    for name, value in expected.items():
        if type(header[name]) is not int or header[name] != value:
            raise ValueError('Normalized raw array extent differs from shape')
    for name in ('model_compressed_bytes', 'residual_compressed_bytes'):
        if type(header[name]) is not int or not 0 <= header[name] <= MAX_PACKET_BYTES:
            raise ValueError('Invalid normalized compressed extent')
        raw = header[name.replace('compressed', 'raw')]
        # A loose bound above ordinary Zstd compressBound, frozen for this
        # codec's own streams. Empty models have no compressed frame.
        maximum = raw + raw // 128 + 65536 if raw else 0
        if header[name] > maximum or (raw > 0 and header[name] == 0):
            raise ValueError('Normalized compressed extent exceeds its raw-output bound')
    if (
        header['model_compressed_bytes'] + header['residual_compressed_bytes']
        != len(blob) - PREFIX.size - size
    ):
        raise ValueError('Normalized compressed payload index has gaps or trailing bytes')
    needed += len(blob) * 2
    if needed > work:
        raise MemoryError(
            'Normalization-aware packet, model, reconstruction and audit exceed workspace'
        )
    for name in ('source_sha256', 'metadata_sha256'):
        digest = header[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)
        ):
            raise ValueError('Malformed normalized integrity digest')
    # Allocate the payload slice only after bounded metadata and all numerical
    # and actual packet extents have passed the shared workspace preflight.
    payload = blob[PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(header_raw)) != checksum:
        raise ValueError('Normalization-aware packet checksum differs')
    return header, payload, knots, needed


def decode(blob, metas, *, max_work_bytes=MAX_WORK_BYTES, wall_seconds=120):
    """Decode original codes using only the packet and fingerprinted metadata."""
    deadline = _deadline(wall_seconds)
    header, payload, knots, _ = _packet(blob, max_work_bytes)
    n, t, _ = header['shape']
    low, span, fingerprint = _metas(metas, n, t)
    if fingerprint != header['metadata_sha256']:
        raise ValueError('Original XYZ normalization metadata fingerprint differs')
    middle = header['model_compressed_bytes']
    model_raw = _decompress(payload[:middle], header['model_raw_bytes'], max_work_bytes)
    model = _from_storage(model_raw, n, len(knots)) if knots else None
    residual_raw = _decompress(payload[middle:], header['residual_raw_bytes'], max_work_bytes)
    residual = _from_storage(residual_raw, n, t)
    result = _reconstruct(residual, model, knots, low, span, header['method'], deadline)
    if hashlib.sha256(result.tobytes()).hexdigest() != header['source_sha256']:
        raise ValueError('Normalized decoded codes differ from exact source digest')
    _check(deadline)
    return result


def encode(codes, metas, *, method, max_work_bytes=MAX_WORK_BYTES, wall_seconds=120):
    """Form, serialize, freshly decode and byte-audit one exact GOP packet."""
    import numpy as np

    deadline = _deadline(wall_seconds)
    started = time.monotonic()
    if not isinstance(codes, np.ndarray) or codes.dtype != np.uint8 or codes.ndim != 3:
        raise ValueError('Normalized codec requires uint8(N,T,3) codes')
    n, t, side, needed = _shape(list(codes.shape), max_work_bytes)
    knots = _model_frames(method, t)
    low, span, fingerprint = _metas(metas, n, t)
    source = np.ascontiguousarray(codes)
    model_raw = _storage(source[:, knots]) if knots else b''
    model_blob = _compress(model_raw)
    # The predictor uses the serialized-and-decoded model, never an unrecorded
    # fitting array. Causal methods instead use previous reconstructed codes.
    model = (
        _from_storage(_decompress(model_blob, len(model_raw), max_work_bytes), n, len(knots))
        if knots
        else None
    )
    residual = np.empty(source.shape, dtype=np.uint8)
    _reconstruct(residual, model, knots, low, span, method, deadline, source=source)
    residual_raw = _storage(residual)
    residual_blob = _compress(residual_raw)
    header = dict(
        schema=1,
        kind='unified-normalized-rgb8-v1',
        method=method,
        shape=[n, t, 3],
        dtype='|u1',
        metadata_sha256=fingerprint,
        source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
        model_frames=knots,
        model_raw_bytes=len(model_raw),
        model_compressed_bytes=len(model_blob),
        residual_raw_bytes=len(residual_raw),
        residual_compressed_bytes=len(residual_blob),
        prediction_range='clamp-predictor-only-then-exact-modulo256',
        storage='frame-channel-original-grid',
    )
    header_raw = _json(header)
    if len(header_raw) > MAX_HEADER:
        raise MemoryError('Normalized packet metadata exceeds16KiB')
    payload = model_blob + residual_blob
    blob = (
        PREFIX.pack(MAGIC, len(header_raw), zlib.crc32(payload, zlib.crc32(header_raw)))
        + header_raw
        + payload
    )
    if len(blob) > MAX_PACKET_BYTES:
        raise MemoryError('Normalized packet exceeds34MiB')
    _check(deadline)
    restored = decode(
        blob,
        metas,
        max_work_bytes=max_work_bytes,
        wall_seconds=max(0.001, deadline - time.monotonic()),
    )
    if restored.tobytes() != source.tobytes():
        raise ValueError('Normalized final original-code byte audit failed')
    _check(deadline)
    return blob, dict(
        method=method,
        additional_code_error=0,
        exact_rgb_bytes=True,
        source_sha256=header['source_sha256'],
        metadata_sha256=fingerprint,
        rows=n,
        frames=t,
        grid_side=side,
        complete_bytes=len(blob),
        framing_bytes=PREFIX.size + len(header_raw),
        model_compressed_bytes=len(model_blob),
        residual_compressed_bytes=len(residual_blob),
        model_raw_bytes=len(model_raw),
        residual_raw_bytes=len(residual_raw),
        model_frames=knots,
        declared_workspace_bytes=needed + len(blob) * 2,
        predictor_clamping_only=True,
        restored_code_clipping=False,
        verified_encode_seconds=time.monotonic() - started,
    )
