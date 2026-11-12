"""Exact uint8 coding on an existing square trajectory image grid.

No sorting, quantization or row removal occurs. Reversible modulo-256 finite
differences exploit original image and temporal neighbors before Zstd coding.
The optional FFmpeg routes store three gray8 streams or one RGB/gbrp stream in
actual lossless HEVC mode. Fresh complete decoding and byte equality are
mandatory for acceptance.
This is an application adapter for established predictive/video coding ideas.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import time

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

METHODS = ('raw', 'time-delta', 'space-delta', 'space-time', 'hevc-lossless', 'hevc-rgb-lossless')
MAGIC = b'UGRID001'
KIND = 'unified-grid-uint8-v1'
MAX_RAW = 16 << 20
MAX_BLOB = 64 << 20
MAX_HEADER = 64 << 10
DEFAULT_WORK_BYTES = 256 << 20
U32 = struct.Struct('<I')
AXES = {'raw': (), 'time-delta': (0,), 'space-delta': (2, 3), 'space-time': (0, 2, 3)}
VIDEO_PARAMETERS = 'lossless=1:pools=none:frame-threads=1:wpp=0:lookahead-threads=1:log-level=error'
_runtime = ReferenceRuntime(
    ReferencePolicy(
        'Exact unified grid',
        cpu_seconds=120,
        child_address_space_bytes=768 << 20,
        max_binary_bytes=128 << 20,
        max_stream_bytes=32 << 20,
        max_transient_bytes=96 << 20,
        max_work_bytes=DEFAULT_WORK_BYTES,
    )
)


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _hex(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    )


def _shape(shape):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(n) is not int for n in shape)
    ):
        raise ValueError('Expected an explicit uint8 (rows, frames, 3) shape')
    rows, frames, channels = shape
    side = math.isqrt(max(0, rows))
    raw = rows * frames * channels
    if (
        not 1 <= side <= 512
        or side * side != rows
        or not 1 <= frames <= 64
        or channels != 3
        or not 0 < raw <= MAX_RAW
    ):
        raise ValueError('Exact grid shape must be square, at most 512x512/64 frames/16 MiB')
    return rows, frames, side, raw


def _work(shape, work, blob_bytes=0):
    work = _runtime.work(work)
    rows, frames, side, raw = _shape(shape)
    # Source/output, plane copies, uint32 inverse scans, raw/packet copies,
    # conservative Zstd context allowance and framing. Video padding is separate.
    padded = max(16, 16 * ((side + 15) // 16))
    need = raw * 10 + max(blob_bytes * 3, raw * 3) + frames * padded * padded * 2 + (16 << 20)
    if need > work:
        raise MemoryError('Exact grid coding exceeds declared workspace')
    return need


def _clock(wall_seconds):
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 120
    ):
        raise ValueError('Exact grid wall deadline must be finite and in (0, 120]')
    return _runtime.budget(float(wall_seconds))


def _transform(planes, axes):
    result = planes.copy()
    for axis in axes:
        front = [slice(None)] * 4
        previous = [slice(None)] * 4
        front[axis], previous[axis] = slice(1, None), slice(None, -1)
        # uint8 subtraction is an exact modulo-256 transform.
        result[tuple(front)] = result[tuple(front)] - result[tuple(previous)]
    return result


def _inverse(planes, axes):
    import numpy as np

    result = planes.copy()
    for axis in reversed(axes):
        result = np.cumsum(result, axis=axis, dtype=np.uint32).astype(np.uint8)
    return result


def _pack(method, shape, code_hash, streams, raw_descriptions, binary_hash=None):
    header = dict(
        schema=1,
        kind=KIND,
        method=method,
        shape=list(shape),
        dtype='|u1',
        layout='time-channel-row-col',
        code_sha256=code_hash,
        ffmpeg_sha256=binary_hash,
        streams=[
            dict(bytes=len(blob), sha256=_digest(blob), raw_bytes=raw_bytes, raw_sha256=raw_hash)
            for blob, (raw_bytes, raw_hash) in zip(streams, raw_descriptions)
        ],
    )
    encoded = json.dumps(header, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if not 0 < len(encoded) <= MAX_HEADER:
        raise MemoryError('Exact grid metadata exceeds 64 KiB')
    blob = MAGIC + U32.pack(len(encoded)) + encoded + b''.join(streams)
    if len(blob) > MAX_BLOB:
        raise MemoryError('Exact grid packet exceeds 64 MiB')
    return blob


def _unpack(blob, max_work_bytes):
    if (
        not isinstance(blob, bytes)
        or not len(MAGIC) + 4 < len(blob) <= MAX_BLOB
        or not blob.startswith(MAGIC)
    ):
        raise ValueError('Invalid exact-grid packet magic or extent')
    size = U32.unpack_from(blob, len(MAGIC))[0]
    start = len(MAGIC) + 4
    if not 0 < size <= MAX_HEADER or start + size >= len(blob):
        raise ValueError('Invalid exact-grid header extent')
    header = json.loads(blob[start : start + size])
    wanted = {
        'schema',
        'kind',
        'method',
        'shape',
        'dtype',
        'layout',
        'code_sha256',
        'ffmpeg_sha256',
        'streams',
    }
    if (
        not isinstance(header, dict)
        or set(header) != wanted
        or type(header['schema']) is not int
        or header['schema'] != 1
        or header['kind'] != KIND
        or header['method'] not in METHODS
        or header['dtype'] != '|u1'
        or header['layout'] != 'time-channel-row-col'
        or not _hex(header['code_sha256'])
    ):
        raise ValueError('Unsupported exact-grid packet policy')
    rows, frames, side, raw = _shape(header['shape'])
    _work(header['shape'], max_work_bytes, len(blob))
    video = header['method'] in ('hevc-lossless', 'hevc-rgb-lossless')
    rgb_video = header['method'] == 'hevc-rgb-lossless'
    if (
        (video and not _hex(header['ffmpeg_sha256']))
        or (not video and header['ffmpeg_sha256'] is not None)
        or not isinstance(header['streams'], list)
        or len(header['streams']) != (3 if video and not rgb_video else 1)
    ):
        raise ValueError('Invalid exact-grid stream count or dependency identity')
    padded = max(16, 16 * ((side + 15) // 16))
    expected = frames * padded * padded * (3 if rgb_video else 1) if video else raw
    cursor = start + size
    payloads = []
    for entry in header['streams']:
        if (
            not isinstance(entry, dict)
            or set(entry) != {'bytes', 'sha256', 'raw_bytes', 'raw_sha256'}
            or type(entry['bytes']) is not int
            or not 0 < entry['bytes'] <= 32 << 20
            or type(entry['raw_bytes']) is not int
            or entry['raw_bytes'] != expected
            or not _hex(entry['sha256'])
            or not _hex(entry['raw_sha256'])
            or cursor + entry['bytes'] > len(blob)
        ):
            raise ValueError('Invalid exact-grid stream index')
        stream = blob[cursor : cursor + entry['bytes']]
        if _digest(stream) != entry['sha256']:
            raise ValueError('Exact-grid stored stream checksum differs')
        payloads.append(stream)
        cursor += entry['bytes']
    if cursor != len(blob):
        raise ValueError('Trailing exact-grid packet data')
    return header, payloads


def _video_decode(stream, side, frames, binary, budget, directory, channels=1):
    stream_path, raw_path = directory / 'stream.hevc', directory / 'decoded.raw'
    stream_path.write_bytes(stream)
    _runtime.run(
        [
            binary,
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            '-threads',
            '1',
            '-filter_threads',
            '1',
            '-filter_complex_threads',
            '1',
            '-f',
            'hevc',
            '-i',
            stream_path,
            '-map',
            '0:v:0',
            '-an',
            '-sn',
            '-dn',
            '-frames:v',
            str(frames + 1),
            # A mismatched source shape requests an impossible crop and fails;
            # there is no scale/resample fallback or equal-byte-count ambiguity.
            '-vf',
            "crop=w='if(eq(iw," + str(side) + ")*eq(ih," + str(side) + "),iw,2147483647)':h=ih",
            '-pix_fmt',
            'rgb24' if channels == 3 else 'gray',
            '-vsync',
            '0',
            '-f',
            'rawvideo',
            '-y',
            raw_path,
        ],
        directory,
        budget,
        (frames + 1) * side * side * channels,
    )
    expected = frames * side * side * channels
    if not raw_path.is_file() or raw_path.stat().st_size != expected:
        raise ValueError('HEVC changed the declared grid dimensions or frame count')
    return raw_path.read_bytes()


def _decode(blob, *, ffmpeg, max_work_bytes, budget):
    import numpy as np
    import zstandard as zstd

    header, streams = _unpack(blob, max_work_bytes)
    rows, frames, side, raw_size = _shape(header['shape'])
    method = header['method']
    if method in ('hevc-lossless', 'hevc-rgb-lossless'):
        if ffmpeg is None:
            raise ValueError('Exact HEVC grid decoding requires the caller-selected trusted FFmpeg')
        binary, binary_hash = _runtime.binary(ffmpeg)
        if binary_hash != header['ffmpeg_sha256']:
            raise ValueError('Trusted FFmpeg identity differs from this exact-grid packet')
        padded = max(16, 16 * ((side + 15) // 16))
        if method == 'hevc-rgb-lossless':
            with tempfile.TemporaryDirectory(prefix='unified-grid-decode-') as tmp:
                raw = _video_decode(
                    streams[0], padded, frames, binary, budget, Path(tmp), channels=3
                )
            if _digest(raw) != header['streams'][0]['raw_sha256']:
                raise ValueError('Lossless RGB HEVC changed exact image bytes')
            image = np.frombuffer(raw, np.uint8).reshape(frames, padded, padded, 3)
            if np.any(image[:, side:, :, :]) or np.any(image[:, :, side:, :]):
                raise ValueError('Exact-grid video padding must be canonical zero')
            planes = np.ascontiguousarray(image[:, :side, :side, :].transpose(0, 3, 1, 2))
        else:
            planes = np.empty((frames, 3, side, side), dtype=np.uint8)
            for channel, (stream, entry) in enumerate(zip(streams, header['streams'])):
                with tempfile.TemporaryDirectory(prefix='unified-grid-decode-') as tmp:
                    raw = _video_decode(stream, padded, frames, binary, budget, Path(tmp))
                if _digest(raw) != entry['raw_sha256']:
                    raise ValueError('Lossless HEVC changed exact plane bytes')
                image = np.frombuffer(raw, np.uint8).reshape(frames, padded, padded)
                if np.any(image[:, side:, :]) or np.any(image[:, :, side:]):
                    raise ValueError('Exact-grid video padding must be canonical zero')
                planes[:, channel] = image[:, :side, :side]
    else:
        stream = streams[0]
        params = zstd.get_frame_parameters(stream)
        if params.content_size != raw_size or params.window_size > min(MAX_RAW, max_work_bytes):
            raise ValueError('Exact-grid Zstd window or decompressed extent differs')
        raw = zstd.ZstdDecompressor().decompress(
            stream, max_output_size=raw_size, allow_extra_data=False
        )
        if len(raw) != raw_size or _digest(raw) != header['streams'][0]['raw_sha256']:
            raise ValueError('Exact-grid predictive bytes differ')
        planes = _inverse(np.frombuffer(raw, np.uint8).reshape(frames, 3, side, side), AXES[method])
    result = np.ascontiguousarray(planes.reshape(frames, 3, rows).transpose(2, 0, 1))
    if _digest(result.tobytes()) != header['code_sha256']:
        raise ValueError('Exact-grid decoded code checksum differs')
    budget.remaining()
    return result


def decode(blob, *, ffmpeg=None, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=120):
    """Restore exactly (rows, frames, 3) uint8 codes, without original sources."""
    return _decode(blob, ffmpeg=ffmpeg, max_work_bytes=max_work_bytes, budget=_clock(wall_seconds))


def encode(codes, *, method, ffmpeg=None, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=120):
    """Encode one full square GOP grid and freshly audit every restored byte."""
    import numpy as np
    import zstandard as zstd

    budget = _clock(wall_seconds)
    started = time.monotonic()
    if method not in METHODS:
        raise ValueError('Unknown exact-grid coding method')
    if not isinstance(codes, np.ndarray) or codes.dtype != np.uint8 or codes.ndim != 3:
        raise ValueError('Exact-grid coding requires uint8 (rows, frames, 3)')
    rows, frames, side, raw_size = _shape(list(codes.shape))
    workspace = _work(list(codes.shape), max_work_bytes)
    planes = np.ascontiguousarray(codes.transpose(1, 2, 0).reshape(frames, 3, side, side))
    binary_hash = None
    streams, descriptions = [], []
    if method in ('hevc-lossless', 'hevc-rgb-lossless'):
        if ffmpeg is None:
            raise ValueError('Exact HEVC grid encoding requires caller-selected trusted FFmpeg')
        binary, binary_hash = _runtime.binary(ffmpeg)
        padded = max(16, 16 * ((side + 15) // 16))
        rgb_video = method == 'hevc-rgb-lossless'
        for channel in range(1 if rgb_video else 3):
            if rgb_video:
                image = np.zeros((frames, padded, padded, 3), dtype=np.uint8)
                image[:, :side, :side, :] = planes.transpose(0, 2, 3, 1)
            else:
                image = np.zeros((frames, padded, padded), dtype=np.uint8)
                image[:, :side, :side] = planes[:, channel]
            raw = image.tobytes()
            with tempfile.TemporaryDirectory(prefix='unified-grid-encode-') as tmp:
                directory = Path(tmp)
                source, output = directory / 'input.raw', directory / 'stream.hevc'
                source.write_bytes(raw)
                _runtime.run(
                    [
                        binary,
                        '-nostdin',
                        '-hide_banner',
                        '-loglevel',
                        'error',
                        '-threads',
                        '1',
                        '-filter_threads',
                        '1',
                        '-filter_complex_threads',
                        '1',
                        '-f',
                        'rawvideo',
                        '-pix_fmt',
                        'rgb24' if rgb_video else 'gray',
                        '-video_size',
                        str(padded) + 'x' + str(padded),
                        '-framerate',
                        '30',
                        '-i',
                        source,
                        '-an',
                        '-c:v',
                        'libx265',
                        '-preset',
                        'medium',
                        '-pix_fmt',
                        'gbrp' if rgb_video else 'gray',
                        '-x265-params',
                        VIDEO_PARAMETERS + ':ctu=' + str(min(32, padded)),
                        '-f',
                        'hevc',
                        '-y',
                        output,
                    ],
                    directory,
                    budget,
                    32 << 20,
                )
                if not output.is_file() or not 0 < output.stat().st_size <= 32 << 20:
                    raise ValueError('HEVC returned an empty or oversized exact-grid stream')
                streams.append(output.read_bytes())
            descriptions.append((len(raw), _digest(raw)))
    else:
        transformed = _transform(planes, AXES[method])
        raw = transformed.tobytes()
        streams = [
            zstd.ZstdCompressor(
                level=9, threads=0, write_content_size=True, write_checksum=True
            ).compress(raw)
        ]
        descriptions = [(len(raw), _digest(raw))]
    blob = _pack(method, codes.shape, _digest(codes.tobytes()), streams, descriptions, binary_hash)
    _work(list(codes.shape), max_work_bytes, len(blob))
    rebuilt = _decode(blob, ffmpeg=ffmpeg, max_work_bytes=max_work_bytes, budget=budget)
    if (
        rebuilt.dtype != codes.dtype
        or rebuilt.shape != codes.shape
        or rebuilt.tobytes() != codes.tobytes()
    ):
        raise ValueError('Exact-grid fresh source audit failed')
    return blob, dict(
        method=method,
        complete_bytes=len(blob),
        additional_code_error=0,
        exact_rgb_bytes=True,
        original_row_order=True,
        rows=rows,
        frames=frames,
        grid_side=side,
        workspace_bytes=workspace,
        verified_encode_seconds=time.monotonic() - started,
        binary_sha256=binary_hash,
        commands=budget.commands,
        child_limits=budget.child_limits,
    )
