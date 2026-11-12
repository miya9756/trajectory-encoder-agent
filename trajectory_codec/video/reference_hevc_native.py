"""Experimental native-depth geometry video with strict original-source audits.

Each axis uses one gray8/gray10le/gray12le video of anchor-relative residuals scaled
to the complete unsigned sample range. CRF operates on whole coordinate samples,
never independent high byte planes. Lossless is a separate explicit control.
Native8 can alternatively pack all three axes in one RGB/gbrp stream; its
distinct profile fixes that channel layout and decoder route.
This representation is independent of the shipped lossless byte-plane format.
Native8 uses a 16-pixel coding-tree-unit compatibility profile; native10/12
retain their prior 32-pixel profile. Every nominally lossless stream is verified.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import zlib

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime
from trajectory_common.validation import hexadecimal as _hex, sha256_hex as _sha
from trajectory_codec.video import hevc_pixels

OBSERVED_KIND = 'hevc-native-observed-field-v1'
MESH_KIND = 'hevc-native-mesh-v1'
VIDEO_PROFILE = hevc_pixels.NATIVE_GRAY
VIDEO_PROFILE_8 = hevc_pixels.NATIVE_GRAY8
VIDEO_PROFILE_8_RGB = hevc_pixels.NATIVE_RGB8
QUANTIZER = 'first-observed-seed-axis-minmax-native-v1'
CRFS = hevc_pixels.CRFS
DEFAULT_WORK_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 64 << 20
MAX_SIDE_BYTES = 8 << 20
MAX_HEADER_BYTES = 64 << 10
_runtime = ReferenceRuntime(
    ReferencePolicy(
        'Native geometry HEVC',
        cpu_seconds=178,
        child_address_space_bytes=768 << 20,
        max_binary_bytes=128 << 20,
        max_stream_bytes=32 << 20,
        max_transient_bytes=96 << 20,
        max_work_bytes=DEFAULT_WORK_BYTES,
        little_endian=True,
    )
)


class ToleranceExceeded(ValueError):
    """A decoded candidate failed acceptance; details retain its measured RD point."""

    def __init__(self, details):
        super().__init__('Native HEVC source-dtype Euclidean error exceeds epsilon')
        self.details = dict(
            details,
            diagnostic_complete_bytes=details['complete_bytes'],
            diagnostic_produced_bytes=details['produced_bytes'],
            complete_bytes=None,
            produced_bytes=None,
            accepted_bytes=None,
        )


def _wall(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError('Native HEVC requires finite positive wall_seconds')
    return min(178.0, float(value))


def _side(n):
    return max(16, 16 * ((math.isqrt(n - 1) + 16) // 16))


def _sample(bits):
    """Pixel format, NumPy wire descriptor and bytes per full-coordinate sample."""
    spec = hevc_pixels.native_profile(bits)
    return spec.raw_pixel_format, spec.wire_dtype, spec.bytes_per_pixel


def _workspace(shape, dtype, work, packet_bytes=0, *, sample_layout='gray'):
    import numpy as np

    n, t, _ = _runtime.shape(list(shape))
    side = _side(n)
    raw = n * t * 3 * np.dtype(dtype).itemsize
    own = (
        raw * 6
        + n * t * 24
        + t * side * side * (18 if sample_layout == 'rgb' else 12)
        + packet_bytes * 4
        + (16 << 20)
    )
    if own > work:
        raise MemoryError('Native HEVC source/video/framing copies exceed workspace')
    return own


def _integer(value, n, name, unique=False):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.shape != (n,)
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize not in (1, 2, 4, 8)
        or not value.dtype.isnative
    ):
        raise ValueError('Expected exact native integer ' + name)
    if unique and len(np.unique(value)) != n:
        raise ValueError('Original track IDs must be unique')
    return value.copy()


def _faces(value, n):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 2
        or value.shape[1] != 3
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize not in (1, 2, 4, 8)
        or not value.dtype.isnative
        or not 1 <= len(value) <= 16384
        or value.min() < 0
        or value.max() >= n
        or np.any(value[:, 0] == value[:, 1])
        or np.any(value[:, 0] == value[:, 2])
        or np.any(value[:, 1] == value[:, 2])
    ):
        raise ValueError('Expected bounded exact original triangle connectivity')
    return value.copy()


def _inputs(X, times, valid, epsilon, ids, labels, faces, work):
    import numpy as np

    if (
        sys.byteorder != 'little'
        or not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.dtype not in (np.dtype('<f4'), np.dtype('<f8'))
    ):
        raise ValueError('Native HEVC requires little-endian float32/float64 XYZ')
    n, t, _ = _runtime.shape(list(X.shape))
    _workspace(X.shape, X.dtype, work)
    if not isinstance(epsilon, (int, float, np.number)):
        raise ValueError('Invalid epsilon')
    try:
        eps = float(epsilon)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Invalid epsilon') from error
    if isinstance(epsilon, (bool, np.bool_)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError('Invalid epsilon')
    clock = np.arange(t, dtype='<f8') if times is None else np.asarray(times)
    mask = np.ones((n, t), bool) if valid is None else np.asarray(valid)
    if (
        clock.dtype != np.dtype('<f8')
        or clock.shape != (t,)
        or not np.isfinite(clock).all()
        or not np.all(clock[1:] > clock[:-1])
        or mask.dtype != np.bool_
        or mask.shape != (n, t)
    ):
        raise ValueError('Expected exact finite increasing float64 clock and Boolean visibility')
    for first in range(0, n, 128):
        if not np.isfinite(X[first : first + 128][mask[first : first + 128]]).all():
            raise ValueError('Visible positions must be finite')
    source = X.copy(order='C')
    clock = clock.copy()
    mask = mask.copy(order='C')
    if faces is not None:
        if ids is not None or labels is not None or not mask.all():
            raise ValueError('Mesh requires full visibility and implicit row identity')
        return source, clock, mask, None, None, _faces(faces, n), eps
    ids = np.arange(n, dtype='<u4') if ids is None else _integer(ids, n, 'track IDs', True)
    labels = None if labels is None else _integer(labels, n, 'organ labels')
    return source, clock, mask, ids, labels, None, eps


def _quantize(source, mask, bits):
    import numpy as np

    n, t, _ = source.shape
    anchors = np.zeros((n, 3), dtype=source.dtype)
    for row in range(n):
        live = np.flatnonzero(mask[row])
        if len(live):
            anchors[row] = source[row, live[0]]
    low = np.zeros(3, dtype='<f8')
    high = low.copy()
    for first in range(0, n, 128):
        with np.errstate(over='ignore', invalid='ignore'):
            values = source[first : first + 128].astype(np.float64) - anchors[
                first : first + 128, None, :
            ].astype(np.float64)
        values = values[mask[first : first + 128]]
        if not np.isfinite(values).all():
            raise ValueError('Anchor-relative arithmetic range exhausted')
        if len(values):
            low = np.minimum(low, values.min(axis=0))
            high = np.maximum(high, values.max(axis=0))
    with np.errstate(over='ignore', invalid='ignore'):
        span = high - low
    if not np.isfinite(span).all():
        raise ValueError('Axis range exhausted')
    codes = np.zeros(source.shape, dtype='<u2')
    maximum = (1 << bits) - 1
    for first in range(0, n, 128):
        live = mask[first : first + 128]
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            residual = source[first : first + 128].astype(np.float64) - anchors[
                first : first + 128, None, :
            ].astype(np.float64)
            scaled = np.zeros_like(residual)
            np.divide(residual - low, span, out=scaled, where=span > 0)
            rounded = np.rint(scaled * maximum)
        values = rounded[live]
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > maximum):
            raise ValueError('Native quantizer exceeds its sample range; clipping is forbidden')
        rounded[~live] = 0
        codes[first : first + 128] = rounded.astype('<u2')
    return anchors, low, high, codes


def _grid(value, n, side):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.dtype('<i4')
        or value.shape != (side * side,)
        or np.any(value < -1)
        or np.any(value >= n)
        or not np.array_equal(np.sort(value[value >= 0]), np.arange(n, dtype=np.int32))
    ):
        raise ValueError('PLAS grid must preserve every original row exactly once')
    return value


def _decode_plane(stream, raw, side, frames, bits, binary, budget):
    return hevc_pixels.decode(
        _runtime, stream, raw, side, frames, hevc_pixels.native_profile(bits), binary, budget
    )


def _decode_rgb(stream, raw, side, frames, binary, budget):
    return hevc_pixels.decode(
        _runtime, stream, raw, side, frames, hevc_pixels.native_profile(8, 'rgb'), binary, budget
    )


def _encode_plane(raw, side, frames, bits, crf, binary, budget, folder):
    return hevc_pixels.encode(
        _runtime, raw, side, frames, hevc_pixels.native_profile(bits), crf, binary, budget, folder
    )


def _encode_rgb(raw, side, frames, crf, binary, budget, folder):
    return hevc_pixels.encode(
        _runtime,
        raw,
        side,
        frames,
        hevc_pixels.native_profile(8, 'rgb'),
        crf,
        binary,
        budget,
        folder,
    )


def _layout(blob, cap, compression):
    """Bound fixed numerical descriptors before any payload decompression."""
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not container.PREFIX.size <= len(blob) <= cap:
        raise ValueError('Invalid native HEVC packet extent')
    magic, size, checksum = container.PREFIX.unpack_from(blob)
    if (
        magic != container.MAGIC
        or not 2 <= size <= MAX_HEADER_BYTES
        or container.PREFIX.size + size > len(blob)
    ):
        raise ValueError('Invalid native HEVC header extent')
    raw = blob[container.PREFIX.size : container.PREFIX.size + size]
    payload = memoryview(blob)[container.PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(raw)) != checksum:
        raise ValueError('Native HEVC checksum differs')
    try:
        h = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise ValueError('Malformed native HEVC header') from error
    if (
        not isinstance(h, dict)
        or type(h.get('version')) is not int
        or h['version'] != 1
        or h.get('compression') != compression
        or type(h.get('raw_bytes')) is not int
        or not 0 <= h['raw_bytes'] <= cap
        or not isinstance(h.get('metadata'), dict)
        or not isinstance(h.get('arrays'), list)
        or not 1 <= len(h['arrays']) <= 8
    ):
        raise ValueError('Malformed native HEVC framing')
    result = {}
    offset = 0
    for d in h['arrays']:
        if (
            not isinstance(d, dict)
            or set(d) != {'name', 'shape', 'dtype', 'offset', 'bytes'}
            or not isinstance(d['name'], str)
            or d['name'] in result
            or not isinstance(d['shape'], list)
            or len(d['shape']) > 3
            or any(type(x) is not int or x < 0 for x in d['shape'])
            or not isinstance(d['dtype'], str)
        ):
            raise ValueError('Malformed native array identity')
        try:
            dtype = np.dtype(d['dtype'])
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid native dtype') from error
        length = math.prod(d['shape']) * dtype.itemsize
        if (
            dtype.kind not in 'biuf'
            or dtype.hasobject
            or type(d['offset']) is not int
            or d['offset'] != offset
            or type(d['bytes']) is not int
            or d['bytes'] != length
            or offset + length > h['raw_bytes']
        ):
            raise ValueError('Malformed native array extent')
        result[d['name']] = (tuple(d['shape']), dtype, length)
        offset += length
    if offset != h['raw_bytes'] or compression == 'none' and offset != len(payload):
        raise ValueError('Native payload extent differs')
    return h['metadata'], result


def _decode(blob, binary, digest, work, budget):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.observed_archive import ObservedRecord
    from trajectory_codec.mesh.mesh_archive import MeshRecord

    m, outer = _layout(blob, MAX_ARCHIVE_BYTES, 'none')
    fields = {
        'schema',
        'kind',
        'shape',
        'dtype',
        'full_coverage',
        'binary_sha256',
        'video_profile',
        'quantizer',
        'epsilon',
        'bit_depth',
        'crf',
        'ordering',
        'planes',
        'side_sha256',
        'organ_labels_present',
        'triangles_dtype',
    }
    if (
        set(m) != fields
        or type(m['schema']) is not int
        or m['schema'] != 1
        or m['kind'] not in (OBSERVED_KIND, MESH_KIND)
        or m['dtype'] not in ('<f4', '<f8')
        or m['full_coverage'] is not True
        or m['binary_sha256'] != digest
        or m['quantizer'] != QUANTIZER
        or type(m['bit_depth']) is not int
        or m['bit_depth'] not in (8, 10, 12)
        or m['bit_depth'] == 8
        and m['video_profile'] not in (VIDEO_PROFILE_8, VIDEO_PROFILE_8_RGB)
        or m['bit_depth'] != 8
        and m['video_profile'] != VIDEO_PROFILE
        or m['crf'] is not None
        and (type(m['crf']) is not int or m['crf'] not in CRFS)
        or m['ordering'] not in ('plas-cpu', 'plas-cuda')
        or not _hex(m['side_sha256'])
        or type(m['organ_labels_present']) is not bool
        or isinstance(m['epsilon'], bool)
        or not isinstance(m['epsilon'], (float, int))
        or not math.isfinite(m['epsilon'])
        or m['epsilon'] <= 0
    ):
        raise ValueError('Unsupported native geometry HEVC policy or identity')
    n, t, _ = _runtime.shape(m['shape'])
    side = _side(n)
    bits = m['bit_depth']
    maximum = (1 << bits) - 1
    _, sample_dtype, sample_bytes = _sample(bits)
    rgb = m['video_profile'] == VIDEO_PROFILE_8_RGB
    sample_layout = 'rgb' if rgb else 'gray'
    _workspace((n, t, 3), m['dtype'], work, len(blob), sample_layout=sample_layout)
    planes = m['planes']
    if not isinstance(planes, list) or len(planes) != (1 if rgb else 3):
        raise ValueError('Native coordinate plane count differs from profile')
    expected = {'side'}
    for axis, p in enumerate(planes):
        if (
            not isinstance(p, dict)
            or set(p) != {'axis', 'constant', 'stream', 'decoded_sha256'}
            or (p['axis'] != 'rgb' if rgb else type(p['axis']) is not int or p['axis'] != axis)
            or not _hex(p['decoded_sha256'])
        ):
            raise ValueError('Malformed native plane route')
        if p['constant'] is None:
            if p['stream'] != ('rgb' if rgb else 'axis' + str(axis)):
                raise ValueError('Malformed native stream route')
            expected.add(p['stream'])
        elif type(p['constant']) is not int or p['constant'] != 0 or p['stream'] is not None:
            raise ValueError('Malformed native constant plane')
    if set(outer) != expected:
        raise ValueError('Native stream inventory differs')
    for name, (shape, dtype, length) in outer.items():
        if (
            dtype != np.dtype('u1')
            or len(shape) != 1
            or shape[0] <= 0
            or length > (MAX_SIDE_BYTES if name == 'side' else 32 << 20)
        ):
            raise ValueError('Malformed native byte stream')
    arrays, _ = container.unpack(blob, max_bytes=min(MAX_ARCHIVE_BYTES, work // 4))
    side_blob = arrays['side'].tobytes()
    if _sha(side_blob) != m['side_sha256']:
        raise ValueError('Native exact-side hash differs')
    sm, sd = _layout(side_blob, MAX_SIDE_BYTES, 'zstd')
    wanted = {'anchors', 'axis_min', 'axis_max', 'times', 'valid', 'grid_to_track'}
    if m['kind'] == MESH_KIND:
        wanted.add('triangles')
    else:
        wanted.add('track_ids')
        if m['organ_labels_present']:
            wanted.add('organ_labels')
    if (
        sm != {'schema': 1, 'kind': 'hevc-native-exact-side-v1'}
        or type(sm.get('schema')) is not int
        or set(sd) != wanted
    ):
        raise ValueError('Malformed native exact-side inventory')
    for name, shape, dtype in (
        ('anchors', (n, 3), np.dtype(m['dtype'])),
        ('axis_min', (3,), np.dtype('<f8')),
        ('axis_max', (3,), np.dtype('<f8')),
        ('times', (t,), np.dtype('<f8')),
        ('valid', (n, t), np.dtype(bool)),
        ('grid_to_track', (side * side,), np.dtype('<i4')),
    ):
        if sd[name][:2] != (shape, dtype):
            raise ValueError('Native exact-side descriptor differs: ' + name)
    if m['kind'] == MESH_KIND:
        shape, dtype, _ = sd['triangles']
        if (
            m['organ_labels_present']
            or dtype.str != m['triangles_dtype']
            or len(shape) != 2
            or shape[1] != 3
            or not 1 <= shape[0] <= 16384
            or dtype.kind not in 'iu'
            or dtype.itemsize not in (1, 2, 4, 8)
            or not dtype.isnative
        ):
            raise ValueError('Malformed original topology descriptor')
    else:
        if m['triangles_dtype'] is not None:
            raise ValueError('Observed native video cannot fabricate topology')
        for name in ('track_ids', 'organ_labels'):
            if name in sd and (
                sd[name][0] != (n,)
                or sd[name][1].kind not in 'iu'
                or sd[name][1].itemsize not in (1, 2, 4, 8)
            ):
                raise ValueError('Malformed original identity descriptor')
    exact, _ = container.unpack(side_blob, max_bytes=MAX_SIDE_BYTES)
    anchors, low, high, clock, mask = (
        exact[k].copy() for k in ('anchors', 'axis_min', 'axis_max', 'times', 'valid')
    )
    grid = _grid(exact['grid_to_track'], n, side)
    slots = np.flatnonzero(grid >= 0)
    rows = grid[slots]
    with np.errstate(over='ignore', invalid='ignore'):
        span = high - low
    if (
        not np.isfinite(anchors).all()
        or not np.isfinite(low).all()
        or not np.isfinite(high).all()
        or not np.isfinite(span).all()
        or np.any(low > 0)
        or np.any(high < 0)
        or np.any(span < 0)
        or not np.isfinite(clock).all()
        or not np.all(clock[1:] > clock[:-1])
    ):
        raise ValueError('Malformed native coordinate model or clock')
    ids = labels = faces = None
    if m['kind'] == MESH_KIND:
        if not mask.all():
            raise ValueError('Mesh visibility cannot be lost')
        faces = _faces(exact['triangles'], n)
    else:
        ids = _integer(exact['track_ids'], n, 'track IDs', True)
        labels = (
            _integer(exact['organ_labels'], n, 'organ labels')
            if m['organ_labels_present']
            else None
        )
    codes = np.zeros((n, t, 3), dtype='<u2')
    with tempfile.TemporaryDirectory(prefix='trajectory-native-hevc-decode-') as temporary:
        for axis, p in enumerate(planes):
            budget.remaining()
            if p['constant'] is None:
                with tempfile.TemporaryDirectory(dir=temporary) as tmp:
                    folder = Path(tmp)
                    stream = folder / 'stream.hevc'
                    raw_path = folder / 'decoded.raw'
                    stream.write_bytes(arrays[p['stream']].tobytes())
                    if rgb:
                        _decode_rgb(stream, raw_path, side, t, binary, budget)
                    else:
                        _decode_plane(stream, raw_path, side, t, bits, binary, budget)
                    raw = raw_path.read_bytes()
            else:
                raw = bytes((3 if rgb else sample_bytes) * t * side * side)
            if _sha(raw) != p['decoded_sha256']:
                raise ValueError('Decoded native plane integrity hash differs')
            values = np.frombuffer(raw, dtype=sample_dtype).reshape(
                (t, side * side, 3) if rgb else (t, side * side)
            )
            if np.any(values > maximum):
                raise ValueError('Decoded native sample exceeds declared bit depth')
            if rgb:
                codes[rows] = values[:, slots].transpose(1, 0, 2)
            else:
                codes[rows, :, axis] = values[:, slots].T
    output = np.full((n, t, 3), np.nan, dtype=np.dtype(m['dtype']))
    for first in range(0, n, 128):
        budget.remaining()
        live = mask[first : first + 128]
        with np.errstate(over='ignore', invalid='ignore'):
            residual = low + span * (codes[first : first + 128].astype(np.float64) / maximum)
            rebuilt = (anchors[first : first + 128, None, :].astype(np.float64) + residual).astype(
                output.dtype
            )
        if not np.isfinite(rebuilt[live]).all():
            raise ValueError('Native reconstructed positions are nonfinite')
        output[first : first + 128][live] = rebuilt[live]
    # The first observation is a transmitted exact seed, not an approximation
    # recovered from its quantized/CRF-perturbed video sample.
    for row in range(n):
        live = np.flatnonzero(mask[row])
        if len(live):
            output[row, live[0]] = anchors[row]
    if faces is not None:
        return MeshRecord(output, clock, faces, m)
    return ObservedRecord(output, clock, mask, ids, labels, m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=178):
    """Decode supported native profiles with entry/exit executable-byte checks."""
    work = _runtime.work(max_work_bytes)
    budget = _runtime.budget(_wall(wall_seconds))
    executable, digest = _runtime.binary(binary)
    record = _decode(blob, executable, digest, work, budget)
    hevc_pixels.verify_executable_identity(_runtime, executable, digest)
    return record


def encode(
    X,
    times,
    valid,
    epsilon,
    *,
    binary,
    track_ids=None,
    organ_labels=None,
    triangles=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=178,
    threads=1,
    ordering='plas-cuda',
    plas_python=None,
    gpu_memory_bytes=512 << 20,
    bit_depth=12,
    crf=None,
    sample_layout='gray',
):
    """Encode/audit geometry; native8 permits gray axes or one RGB8 stream.

    Quantization uses original anchor-relative axis ranges. ``epsilon`` is the
    post-decode source-position acceptance ceiling, not a CRF quality promise.
    FFmpeg executable bytes are pinned on entry and rechecked before returning
    an archive or publishing a structured ToleranceExceeded diagnostic.
    """
    import numpy as np
    from trajectory_codec import container

    if (
        type(threads) is not int
        or threads != 1
        or type(bit_depth) is not int
        or bit_depth not in (8, 10, 12)
    ):
        raise ValueError('Native HEVC requires one CPU thread and native8/10/12 bit depth')
    if crf is not None and (type(crf) is not int or crf not in CRFS):
        raise ValueError('CRF must be a fixed tested setting or None for lossless')
    if sample_layout not in ('gray', 'rgb') or sample_layout == 'rgb' and bit_depth != 8:
        raise ValueError('Native sample_layout must be gray, or rgb with8-bit samples')
    if (
        ordering not in ('plas-cpu', 'plas-cuda')
        or ordering == 'plas-cpu'
        and plas_python is not None
    ):
        raise ValueError('PLAS backend must be explicit; no silent fallback')
    work = _runtime.work(max_work_bytes)
    budget = _runtime.budget(_wall(wall_seconds))
    started = time.monotonic()
    executable, digest = _runtime.binary(binary)
    source, clock, mask, ids, labels, faces, eps = _inputs(
        X, times, valid, epsilon, track_ids, organ_labels, triangles, work
    )
    n, t, _ = source.shape
    side = _side(n)
    anchors, low, high, codes = _quantize(source, mask, bit_depth)
    left, _ = budget.remaining()
    _, sample_dtype, _ = _sample(bit_depth)
    video_profile = (
        (VIDEO_PROFILE_8_RGB if sample_layout == 'rgb' else VIDEO_PROFILE_8)
        if bit_depth == 8
        else VIDEO_PROFILE
    )
    sorting_work = work - _workspace(source.shape, source.dtype, work, sample_layout=sample_layout)
    if ordering == 'plas-cpu':
        from trajectory_codec.video.plas_grid import grid_order

        grid, stats = grid_order(
            anchors.astype(np.float64),
            side,
            max_work_bytes=sorting_work,
            wall_seconds=min(left, 120.0),
        )
    else:
        from trajectory_codec.video.plas_cuda import grid_order

        grid, stats = grid_order(
            anchors.astype(np.float64),
            side,
            max_work_bytes=sorting_work,
            wall_seconds=min(left, 120.0),
            python_executable=plas_python,
            gpu_memory_bytes=gpu_memory_bytes,
        )
    grid = _grid(np.asarray(grid), n, side)
    slots = np.flatnonzero(grid >= 0)
    rows = grid[slots]
    streams = {}
    planes = []
    video_bytes = 0
    with tempfile.TemporaryDirectory(prefix='trajectory-native-hevc-encode-') as temporary:
        for axis in range(1 if sample_layout == 'rgb' else 3):
            budget.remaining()
            if sample_layout == 'rgb':
                plane = np.zeros((t, side * side, 3), dtype=sample_dtype)
                plane[:, slots] = codes[rows].transpose(1, 0, 2)
                nonzero = np.any(codes)
            else:
                plane = np.zeros((t, side * side), dtype=sample_dtype)
                plane[:, slots] = codes[rows, :, axis].T
                nonzero = np.any(codes[:, :, axis])
            raw = plane.tobytes()
            del plane
            if not nonzero:
                encoded = None
                decoded = raw
                name = None
            else:
                with tempfile.TemporaryDirectory(dir=temporary) as tmp:
                    if sample_layout == 'rgb':
                        encoded, decoded = _encode_rgb(
                            raw, side, t, crf, executable, budget, Path(tmp)
                        )
                    else:
                        encoded, decoded = _encode_plane(
                            raw, side, t, bit_depth, crf, executable, budget, Path(tmp)
                        )
                name = 'rgb' if sample_layout == 'rgb' else 'axis' + str(axis)
                video_bytes += len(encoded)
                if video_bytes > MAX_ARCHIVE_BYTES:
                    raise MemoryError('Native streams exceed complete archive cap')
                _workspace(
                    source.shape, source.dtype, work, video_bytes, sample_layout=sample_layout
                )
                streams[name] = np.frombuffer(encoded, dtype=np.uint8)
            planes.append(
                dict(
                    axis='rgb' if sample_layout == 'rgb' else axis,
                    constant=0 if encoded is None else None,
                    stream=name,
                    decoded_sha256=_sha(decoded),
                )
            )
    exact = dict(
        anchors=anchors, axis_min=low, axis_max=high, times=clock, valid=mask, grid_to_track=grid
    )
    if faces is not None:
        exact['triangles'] = faces
    else:
        exact['track_ids'] = ids
        if labels is not None:
            exact['organ_labels'] = labels
    side_blob = container.pack(
        exact, dict(schema=1, kind='hevc-native-exact-side-v1'), compression='zstd'
    )
    if len(side_blob) > MAX_SIDE_BYTES:
        raise MemoryError('Native exact sidepacket exceeds cap')
    meta = dict(
        schema=1,
        kind=MESH_KIND if faces is not None else OBSERVED_KIND,
        shape=list(source.shape),
        dtype=source.dtype.str,
        full_coverage=True,
        binary_sha256=digest,
        video_profile=video_profile,
        quantizer=QUANTIZER,
        epsilon=eps,
        bit_depth=bit_depth,
        crf=crf,
        ordering=ordering,
        planes=planes,
        side_sha256=_sha(side_blob),
        organ_labels_present=labels is not None,
        triangles_dtype=None if faces is None else faces.dtype.str,
    )
    _workspace(
        source.shape,
        source.dtype,
        work,
        video_bytes + len(side_blob) + MAX_HEADER_BYTES,
        sample_layout=sample_layout,
    )
    blob = container.pack(
        dict(streams, side=np.frombuffer(side_blob, dtype=np.uint8)), meta, compression='none'
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Native complete archive exceeds cap')
    _workspace(source.shape, source.dtype, work, len(blob), sample_layout=sample_layout)
    restored = _decode(blob, executable, digest, work, budget)
    if restored.positions.dtype != source.dtype or restored.times.tobytes() != clock.tobytes():
        raise ValueError('Native source dtype/clock changed')
    if faces is not None:
        if (
            restored.triangles.dtype != faces.dtype
            or restored.triangles.tobytes() != faces.tobytes()
        ):
            raise ValueError('Original topology changed')
    elif (
        restored.valid.tobytes() != mask.tobytes()
        or restored.track_ids.dtype != ids.dtype
        or restored.track_ids.tobytes() != ids.tobytes()
        or (restored.organ_labels is None) != (labels is None)
        or labels is not None
        and (
            restored.organ_labels.dtype != labels.dtype
            or restored.organ_labels.tobytes() != labels.tobytes()
        )
    ):
        raise ValueError('Original identities/labels/visibility changed')
    maximum = normalized_squares = scale = 0.0
    count = 0
    for first in range(0, n, 128):
        budget.remaining()
        live = mask[first : first + 128]
        delta = source[first : first + 128].astype(np.float64) - restored.positions[
            first : first + 128
        ].astype(np.float64)
        errors = np.hypot.reduce(delta[live], axis=1)
        if not np.isfinite(errors).all():
            raise ValueError('Native position errors are nonfinite')
        peak = float(errors.max(initial=0.0))
        maximum = max(maximum, peak)
        if peak > scale:
            normalized_squares *= (scale / peak) ** 2
            scale = peak
        if scale:
            normalized_squares += float(np.square(errors / scale).sum())
        count += len(errors)
    if not np.isnan(restored.positions[~mask]).all():
        raise ValueError('Native video invented hidden positions')
    rms = scale * math.sqrt(normalized_squares / max(1, count))
    passed = maximum <= eps
    quality = dict(
        audit_passed=passed,
        passed=passed,
        full_coverage=True,
        max_error=maximum,
        rms_error=rms,
        visible_samples=count,
        exact_original_timestamps=True,
        exact_original_visibility=True,
        exact_original_identities=True,
        exact_original_organ_labels=True,
        exact_original_topology=faces is not None,
        hidden_samples_are_nan=True,
        source_dtype=source.dtype.str,
    )
    quality['exact_first_observed_seeds'] = True
    metrics = dict(
        method='plas-hevc-native',
        bit_depth=bit_depth,
        crf=crf,
        lossless=crf is None,
        video_profile=video_profile,
        ordering=ordering,
        ordering_stats=stats,
        audit_passed=passed,
        full_coverage=True,
        audit=quality,
        max_error=maximum,
        rms_error=rms,
        complete_bytes=len(blob),
        produced_bytes=len(blob),
        side_packet_bytes=len(side_blob),
        video_stream_bytes=video_bytes,
        coded_planes=len(streams),
        omitted_constant_planes=(1 if sample_layout == 'rgb' else 3) - len(streams),
        sample_layout=sample_layout,
        video_frames=t,
        grid_side=side,
        padded_slots=side * side - n,
        axis_min=low.tolist(),
        axis_max=high.tolist(),
        coding_tree_unit_size=min(
            hevc_pixels.native_profile(bit_depth, sample_layout).coding_tree_unit_size, side
        ),
        commands=budget.commands,
        child_limits=budget.child_limits,
        elapsed_seconds=time.monotonic() - started,
    )
    budget.remaining()
    hevc_pixels.verify_executable_identity(_runtime, executable, digest)
    if not passed:
        raise ToleranceExceeded(metrics)
    return blob, metrics


encode_candidate = encode
