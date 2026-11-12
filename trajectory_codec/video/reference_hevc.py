"""Bounded PLAS-grid / lossless HEVC byte-plane trajectory transport.

Geometry is quantized with an explicit Euclidean error allowance before video
coding. The unchanged FFmpeg/libx265 encoder carries gray byte planes in actual
lossless mode; every encoded plane is freshly decoded and compared byte-for-byte.
The final archive is independently decoded and audited against source positions.
PLAS supplies only a stored permutation. Decoding needs no sorter or source data.

This adapter follows the image/video packing design used by 4d-relight. Its
PLAS backend is selected explicitly: the attributed NumPy CPU port or the
external upstream CUDA implementation. The decoder uses neither backend.
The HEVC numerical core remains FFmpeg/libx265. CRF is not a geometry guarantee.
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
from trajectory_common.validation import hexadecimal as _hex, sha256_hex as _digest
from trajectory_codec.video import hevc_pixels

OBSERVED_KIND = 'hevc-observed-field-v1'
MESH_KIND = 'hevc-mesh-v1'
DEFAULT_WORK_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 64 << 20
MAX_SIDE_BYTES = 8 << 20
MAX_HEADER_BYTES = 64 << 10
QUANTIZER = 'anchor-relative-uniform-int32-full-budget-v1'
RESERVE_RULE = 'one-source-cast-ulp-plus-16-f64-epsilon-v1'
VIDEO_PROFILE = hevc_pixels.BYTEPLANES_V4
LEGACY_VIDEO_PROFILE = hevc_pixels.BYTEPLANES_V3
# CTU16 fixes the separately reproduced gray8 picture-edge compatibility issue.
# Legacy CTU32 packets remain decodable and are never rewritten.
_runtime = ReferenceRuntime(
    ReferencePolicy(
        'PLAS HEVC',
        child_address_space_bytes=768 << 20,
        max_binary_bytes=128 << 20,
        max_stream_bytes=32 << 20,
        max_transient_bytes=96 << 20,
        max_work_bytes=DEFAULT_WORK_BYTES,
        little_endian=True,
    )
)


def _wall(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError('HEVC wall_seconds must be finite and positive')
    return min(float(value), 88.0)


def _side(n):
    return max(16, 16 * ((math.isqrt(n - 1) + 1 + 15) // 16))


def _shape(value):
    return _runtime.shape(value)


def _workspace(shape, dtype, work, packet_bytes=0):
    import numpy as np

    n, t, _ = _shape(list(shape))
    side = _side(n)
    raw = n * t * 3 * np.dtype(dtype).itemsize
    # Caller/source and output copies, quantized coordinates, one video plane,
    # tiled f64 audits, container copies and numerical/runtime context reserve.
    own = raw * 6 + n * t * 32 + t * side * side * 4 + packet_bytes * 4 + (16 << 20)
    if own > work:
        raise MemoryError('HEVC source/output/quantization/video/framing copies exceed workspace')
    return own


def _identity(value, n, label, unique=False):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.shape != (n,)
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize not in (1, 2, 4, 8)
        or not value.dtype.isnative
    ):
        raise ValueError('Expected exact native-endian integer ' + label)
    if unique and len(np.unique(value)) != n:
        raise ValueError('HEVC original track IDs must be unique')
    return value.copy()


def _inputs(X, times, valid, epsilon, track_ids, organ_labels, triangles, work):
    import numpy as np

    if (
        sys.byteorder != 'little'
        or not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.dtype not in (np.dtype('<f4'), np.dtype('<f8'))
    ):
        raise ValueError('HEVC requires native little-endian float32/float64 XYZ')
    n, t, _ = _shape(list(X.shape))
    _workspace(X.shape, X.dtype, work)
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    clock = np.arange(t, dtype='<f8') if times is None else np.asarray(times)
    mask = np.ones((n, t), bool) if valid is None else np.asarray(valid)
    if (
        clock.dtype != np.dtype('<f8')
        or clock.shape != (t,)
        or not np.all(np.isfinite(clock))
        or not np.all(clock[1:] > clock[:-1])
    ):
        raise ValueError('Expected exact finite strictly increasing float64 clock')
    if mask.dtype != np.bool_ or mask.shape != (n, t):
        raise ValueError('Expected exact original Boolean visibility')
    source, clock, mask = X.copy(order='C'), clock.copy(), mask.copy(order='C')
    for first in range(0, n, 128):
        if not np.all(np.isfinite(source[first : first + 128][mask[first : first + 128]])):
            raise ValueError('Visible original positions must be finite')
    if triangles is not None:
        if track_ids is not None or organ_labels is not None:
            raise ValueError(
                'Mesh wrapper uses original row order; explicit observed IDs/labels need observed scope'
            )
        if (
            not isinstance(triangles, np.ndarray)
            or triangles.ndim != 2
            or triangles.shape[1] != 3
            or triangles.dtype.kind not in 'iu'
            or triangles.dtype.itemsize not in (1, 2, 4, 8)
            or not triangles.dtype.isnative
            or not 1 <= len(triangles) <= 16384
            or not mask.all()
            or triangles.min() < 0
            or triangles.max() >= n
            or np.any(triangles[:, 0] == triangles[:, 1])
            or np.any(triangles[:, 0] == triangles[:, 2])
            or np.any(triangles[:, 1] == triangles[:, 2])
        ):
            raise ValueError('Expected complete bounded mesh with exact valid triangles')
        return source, clock, mask, None, None, triangles.copy()
    ids = (
        np.arange(n, dtype='<u4')
        if track_ids is None
        else _identity(track_ids, n, 'track IDs', True)
    )
    labels = None if organ_labels is None else _identity(organ_labels, n, 'organ labels')
    return source, clock, mask, ids, labels, None


def _quantize(source, mask, epsilon):
    import numpy as np

    n, t, _ = source.shape
    anchors = np.zeros((n, 3), dtype=source.dtype)
    for row in range(n):
        indices = np.flatnonzero(mask[row])
        if len(indices):
            anchors[row] = source[row, indices[0]]
    peak = 0.0
    for first in range(0, n, 128):
        values = source[first : first + 128][mask[first : first + 128]]
        if len(values):
            peak = max(peak, float(np.max(np.abs(values.astype(np.float64)))))
    bound = math.nextafter(max(1.0, peak) + float(epsilon), math.inf)
    if not math.isfinite(bound):
        raise ValueError('HEVC quantizer arithmetic range exhausted')
    cast = 0.0
    if source.dtype == np.float32:
        with np.errstate(over='ignore', invalid='ignore'):
            upper = np.nextafter(np.float32(bound), np.float32(np.inf))
            cast = float(np.spacing(upper))
    reserve = math.nextafter(
        math.sqrt(3) * (cast + 16 * np.finfo(np.float64).eps * bound), math.inf
    )
    remaining = float(epsilon) - reserve
    step = 2 * remaining / math.sqrt(3)
    if not math.isfinite(reserve) or remaining <= 0 or not math.isfinite(step) or step <= 0:
        raise ValueError('Source cast/arithmetic reserve exhausts HEVC position tolerance')
    q = np.zeros(source.shape, dtype='<i4')
    for first in range(0, n, 128):
        observed = mask[first : first + 128]
        values = source[first : first + 128].astype(np.float64)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            rounded = np.rint(
                (values - anchors[first : first + 128, None, :].astype(np.float64)) / step
            )
        live = rounded[observed]
        if not np.all(np.isfinite(live)) or np.any(live < -2147483648) or np.any(live > 2147483647):
            raise ValueError(
                'HEVC quantized position residual exceeds int32; no clipping is permitted'
            )
        rounded[~observed] = 0
        q[first : first + 128] = rounded.astype('<i4')
    qmin = np.asarray([int(q[:, :, axis][mask].min(initial=0)) for axis in range(3)], dtype='<i8')
    codes = np.empty(source.shape, dtype='<u4')
    for axis in range(3):
        values = q[:, :, axis].astype(np.int64) - qmin[axis]
        if np.any(values[mask] > 4294967295):
            raise ValueError('HEVC unsigned residual range exceeds uint32')
        values[~mask] = 0
        codes[:, :, axis] = values.astype('<u4')
    return anchors, codes, qmin, step, reserve


def _grid_map(value, n, side):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.dtype('<i4')
        or value.shape != (side * side,)
        or np.any(value < -1)
        or np.any(value >= n)
        or not np.array_equal(np.sort(value[value >= 0]), np.arange(n, dtype=np.int32))
    ):
        raise ValueError(
            'HEVC grid must retain every original row exactly once and only declared padding'
        )
    return value


def _ffmpeg_decode(stream_path, raw_path, side, frames, binary, budget):
    return hevc_pixels.decode(
        _runtime,
        stream_path,
        raw_path,
        side,
        frames,
        hevc_pixels.profile(VIDEO_PROFILE, 8),
        binary,
        budget,
    )


def _encode_plane(raw, side, frames, binary, budget, directory):
    encoded, _ = hevc_pixels.encode(
        _runtime,
        raw,
        side,
        frames,
        hevc_pixels.profile(VIDEO_PROFILE, 8),
        None,
        binary,
        budget,
        directory,
    )
    return encoded


def _outer(blob, work):
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not container.PREFIX.size <= len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected bounded complete HEVC archive bytes')
    magic, size, checksum = container.PREFIX.unpack_from(blob)
    if (
        magic != container.MAGIC
        or not 2 <= size <= MAX_HEADER_BYTES
        or container.PREFIX.size + size > len(blob)
    ):
        raise ValueError('Invalid HEVC outer header extent')
    header_raw = blob[container.PREFIX.size : container.PREFIX.size + size]
    payload = memoryview(blob)[container.PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(header_raw)) != checksum:
        raise ValueError('HEVC packet checksum mismatch')
    try:
        header = json.loads(header_raw)
    except (ValueError, RecursionError) as e:
        raise ValueError('Malformed HEVC header') from e
    if (
        not isinstance(header, dict)
        or header.get('version') != 1
        or header.get('compression') != 'none'
        or type(header.get('raw_bytes')) is not int
        or header['raw_bytes'] != len(payload)
        or not isinstance(header.get('arrays'), list)
        or not 1 <= len(header['arrays']) <= 13
        or not isinstance(header.get('metadata'), dict)
    ):
        raise ValueError('Unsupported HEVC outer framing')
    metadata = header['metadata']
    dtype = metadata.get('dtype')
    if dtype not in ('<f4', '<f8'):
        raise ValueError('Unsupported HEVC source dtype')
    n, t, _ = _shape(metadata.get('shape'))
    _workspace((n, t, 3), dtype, work, len(blob))
    return header, metadata


def _decode(blob, binary, digest, work, budget):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh.mesh_archive import MeshRecord
    from trajectory_codec.observed_archive import ObservedRecord

    header, m = _outer(blob, work)
    n, t, _ = _shape(m['shape'])
    side = _side(n)
    fields = {
        'schema',
        'kind',
        'shape',
        'dtype',
        'full_coverage',
        'binary_sha256',
        'video_profile',
        'quantizer',
        'reserve_rule',
        'epsilon',
        'formation_reserve',
        'quantization_step',
        'side',
        'ordering',
        'planes',
        'side_sha256',
        'organ_labels_present',
        'triangles_dtype',
    }
    if (
        set(m) != fields
        or type(m.get('schema')) is not int
        or m['schema'] != 1
        or m.get('kind') not in (OBSERVED_KIND, MESH_KIND)
        or m.get('full_coverage') is not True
        or m.get('binary_sha256') != digest
        or not _hex(digest)
        or m.get('video_profile') not in (VIDEO_PROFILE, LEGACY_VIDEO_PROFILE)
        or m.get('quantizer') != QUANTIZER
        or m.get('reserve_rule') != RESERVE_RULE
        or type(m.get('side')) is not int
        or m['side'] != side
        or m.get('ordering') not in ('plas-cpu', 'plas-cuda')
        or not _hex(m.get('side_sha256'))
        or type(m.get('organ_labels_present')) is not bool
    ):
        raise ValueError('Unsupported HEVC method, source identity or decoder binary')
    eps, reserve, step = (m.get(k) for k in ('epsilon', 'formation_reserve', 'quantization_step'))
    if (
        any(
            isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
            for v in (eps, reserve, step)
        )
        or eps <= 0
        or not 0 <= reserve < eps
        or step <= 0
        or step != 2 * (eps - reserve) / math.sqrt(3)
    ):
        raise ValueError('Malformed HEVC quantization/error allowance')
    planes = m.get('planes')
    if not isinstance(planes, list) or len(planes) != 12:
        raise ValueError('HEVC requires exactly twelve declared code planes')
    expected = {'side'}
    streams = set()
    for i, entry in enumerate(planes):
        if (
            not isinstance(entry, dict)
            or set(entry) != {'axis', 'byte', 'constant', 'stream', 'raw_sha256'}
            or entry['axis'] != i // 4
            or type(entry['axis']) is not int
            or entry['byte'] != i % 4
            or type(entry['byte']) is not int
            or not _hex(entry['raw_sha256'])
        ):
            raise ValueError('HEVC plane routing/order is malformed')
        constant, stream = entry['constant'], entry['stream']
        if constant is None:
            if stream != 'stream' + str(i) or stream in streams:
                raise ValueError('HEVC plane stream route differs')
            streams.add(stream)
            expected.add(stream)
        elif type(constant) is not int or not 0 <= constant <= 255 or stream is not None:
            raise ValueError('HEVC constant plane descriptor differs')
    descriptors = header['arrays']
    offset = 0
    if len(descriptors) != len(expected):
        raise ValueError('HEVC stream descriptor count differs')
    for d in descriptors:
        if (
            not isinstance(d, dict)
            or set(d) != {'name', 'dtype', 'shape', 'offset', 'bytes'}
            or d.get('name') not in expected
            or d.get('dtype') != '|u1'
            or not isinstance(d.get('shape'), list)
            or len(d['shape']) != 1
            or type(d['shape'][0]) is not int
            or d['shape'][0] <= 0
            or type(d.get('offset')) is not int
            or d['offset'] != offset
            or type(d.get('bytes')) is not int
            or d['bytes'] != d['shape'][0]
            or d['bytes'] > (MAX_SIDE_BYTES if d['name'] == 'side' else 32 << 20)
        ):
            raise ValueError('Malformed HEVC byte stream descriptor')
        expected.remove(d['name'])
        offset += d['bytes']
    if expected or offset != header['raw_bytes']:
        raise ValueError('HEVC stream extents differ')
    arrays, _ = container.unpack(blob, max_bytes=min(MAX_ARCHIVE_BYTES, work // 4))
    side_blob = arrays['side'].tobytes()
    if _digest(side_blob) != m['side_sha256']:
        raise ValueError('HEVC side information SHA differs')
    if len(side_blob) < container.PREFIX.size:
        raise ValueError('Invalid HEVC exact-side header extent')
    side_magic, side_header_size, _ = container.PREFIX.unpack_from(side_blob)
    if (
        side_magic != container.MAGIC
        or not 2 <= side_header_size <= MAX_HEADER_BYTES
        or container.PREFIX.size + side_header_size > len(side_blob)
    ):
        raise ValueError('Invalid HEVC exact-side header extent')
    # Validate the bounded sidepacket descriptors before container decompression.
    from trajectory_codec.mesh import mesh_archive

    try:
        info, dd = mesh_archive._layout(side_blob)
    except (RecursionError, OverflowError) as error:
        raise ValueError('Malformed bounded HEVC sidepacket') from error
    side_expected = {'anchors', 'times', 'valid', 'grid_to_track', 'qmin'}
    if m['kind'] == MESH_KIND:
        side_expected.add('triangles')
    else:
        side_expected.add('track_ids')
        if m['organ_labels_present']:
            side_expected.add('organ_labels')
    if (
        info['metadata'] != {'schema': 1, 'kind': 'hevc-exact-side-v1'}
        or type(info['metadata'].get('schema')) is not int
        or set(dd) != side_expected
    ):
        raise ValueError('Malformed HEVC exact sidepacket')
    for name, shape, dtype in (
        ('anchors', (n, 3), np.dtype(m['dtype'])),
        ('times', (t,), np.dtype('<f8')),
        ('valid', (n, t), np.dtype(bool)),
        ('grid_to_track', (side * side,), np.dtype('<i4')),
        ('qmin', (3,), np.dtype('<i8')),
    ):
        if dd[name][0] != shape or dd[name][1] != dtype:
            raise ValueError('HEVC side array identity differs: ' + name)
    if m['kind'] == MESH_KIND:
        shape, dtype, length = dd['triangles']
        if (
            m['organ_labels_present']
            or not isinstance(m['triangles_dtype'], str)
            or dtype.str != m['triangles_dtype']
            or dtype.kind not in 'iu'
            or dtype.itemsize not in (1, 2, 4, 8)
            or not dtype.isnative
            or len(shape) != 2
            or shape[1] != 3
            or not 1 <= shape[0] <= 16384
        ):
            raise ValueError('Malformed HEVC mesh topology descriptor')
    else:
        if m['triangles_dtype'] is not None:
            raise ValueError('Observed HEVC archive cannot fabricate topology')
        for name in ('track_ids', 'organ_labels'):
            if name in dd and (
                dd[name][0] != (n,)
                or dd[name][1].kind not in 'iu'
                or dd[name][1].itemsize not in (1, 2, 4, 8)
            ):
                raise ValueError('Malformed exact HEVC identity descriptor')
    side_arrays, _ = container.unpack(side_blob, max_bytes=MAX_SIDE_BYTES)
    anchors, clock, mask = (side_arrays[k].copy() for k in ('anchors', 'times', 'valid'))
    grid = _grid_map(side_arrays['grid_to_track'], n, side)
    real_slots = np.flatnonzero(grid >= 0)
    real_rows = grid[real_slots]
    qmin = side_arrays['qmin']
    if (
        not np.all(np.isfinite(anchors))
        or not np.all(np.isfinite(clock))
        or not np.all(clock[1:] > clock[:-1])
        or np.any(qmin < -2147483648)
        or np.any(qmin > 2147483647)
    ):
        raise ValueError('Malformed HEVC anchors, clock or quantized origins')
    ids = labels = triangles = None
    if m['kind'] == MESH_KIND:
        triangles = side_arrays['triangles'].copy()
        if (
            not mask.all()
            or triangles.min() < 0
            or triangles.max() >= n
            or np.any(triangles[:, 0] == triangles[:, 1])
            or np.any(triangles[:, 0] == triangles[:, 2])
            or np.any(triangles[:, 1] == triangles[:, 2])
        ):
            raise ValueError('Invalid HEVC original topology/coverage')
    else:
        ids = _identity(side_arrays['track_ids'], n, 'track IDs', True)
        labels = (
            _identity(side_arrays['organ_labels'], n, 'organ labels')
            if m['organ_labels_present']
            else None
        )
    codes = np.zeros((n, t, 3), dtype='<u4')
    with tempfile.TemporaryDirectory(prefix='trajectory-hevc-decode-') as temporary:
        for i, entry in enumerate(planes):
            budget.remaining()
            constant = entry['constant']
            if constant is None:
                with tempfile.TemporaryDirectory(prefix='plane-', dir=temporary) as tmp:
                    directory = Path(tmp)
                    stream_path = directory / 'stream.hevc'
                    raw_path = directory / 'decoded.raw'
                    stream_path.write_bytes(arrays[entry['stream']].tobytes())
                    _ffmpeg_decode(stream_path, raw_path, side, t, binary, budget)
                    raw = raw_path.read_bytes()
                if _digest(raw) != entry['raw_sha256']:
                    raise ValueError('HEVC decoded quantized plane checksum differs')
                plane = np.frombuffer(raw, dtype=np.uint8).reshape(t, side * side)
                if np.any(plane[:, grid < 0]):
                    raise ValueError('HEVC ghost padding differs from declared zeros')
                values = plane[:, real_slots].T.astype('<u4')
                codes[real_rows, :, entry['axis']] |= values << (entry['byte'] * 8)
                del values, plane, raw
            else:
                if constant and np.any(grid < 0):
                    raise ValueError('HEVC constant plane has nonzero declared ghost padding')
                raw = bytes([constant]) * (t * side * side)
                if _digest(raw) != entry['raw_sha256']:
                    raise ValueError('HEVC constant-plane checksum differs')
                codes[:, :, entry['axis']] |= np.uint32(constant) << (entry['byte'] * 8)
                del raw
    if np.any(codes[~mask]):
        raise ValueError('HEVC hidden observations contain noncanonical numerical codes')
    output = np.full((n, t, 3), np.nan, dtype=np.dtype(m['dtype']))
    for first in range(0, n, 128):
        budget.remaining()
        live = mask[first : first + 128]
        q = codes[first : first + 128].astype(np.int64) + qmin[None, None, :]
        if np.any(q[live] < -2147483648) or np.any(q[live] > 2147483647):
            raise ValueError('HEVC decoded quantized values exceed signed range')
        with np.errstate(over='ignore', invalid='ignore'):
            rebuilt = (
                anchors[first : first + 128, None, :].astype(np.float64)
                + step * q.astype(np.float64)
            ).astype(output.dtype)
        if not np.all(np.isfinite(rebuilt[live])):
            raise ValueError('HEVC reconstructed observed positions are nonfinite')
        output[first : first + 128][live] = rebuilt[live]
    budget.remaining()
    if triangles is not None:
        return MeshRecord(output, clock, triangles, m)
    return ObservedRecord(output, clock, mask, ids, labels, m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    """Decode legacy v3 or current v4 packets with entry/exit-pinned FFmpeg."""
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
    wall_seconds=88,
    threads=1,
    ordering='plas-cpu',
    plas_python=None,
    gpu_memory_bytes=512 << 20,
):
    """Encode/audit a complete field with CTU16 video and entry/exit-pinned FFmpeg."""
    import numpy as np
    from trajectory_codec import container

    if type(threads) is not int or threads != 1:
        raise ValueError('HEVC uses exactly one numerical thread')
    if ordering not in ('plas-cpu', 'plas-cuda'):
        raise ValueError('HEVC requires an explicit PLAS grid backend')
    if ordering == 'plas-cpu' and plas_python is not None:
        raise ValueError('plas_python belongs to the explicit plas-cuda encoder backend')
    work = _runtime.work(max_work_bytes)
    budget = _runtime.budget(_wall(wall_seconds))
    started = time.monotonic()
    executable, digest = _runtime.binary(binary)
    source, clock, mask, ids, labels, faces = _inputs(
        X, times, valid, epsilon, track_ids, organ_labels, triangles, work
    )
    n, t, _ = source.shape
    side = _side(n)
    anchors, codes, qmin, step, reserve = _quantize(source, mask, float(epsilon))
    left, _ = budget.remaining()
    sorting_work = work - _workspace(source.shape, source.dtype, work)
    if ordering == 'plas-cpu':
        from trajectory_codec.video.plas_grid import grid_order

        grid, order_stats = grid_order(
            anchors.astype(np.float64), side, max_work_bytes=sorting_work, wall_seconds=left
        )
    else:
        from trajectory_codec.video.plas_cuda import grid_order

        grid, order_stats = grid_order(
            anchors.astype(np.float64),
            side,
            max_work_bytes=sorting_work,
            wall_seconds=left,
            python_executable=plas_python,
            gpu_memory_bytes=gpu_memory_bytes,
        )
    grid = _grid_map(np.asarray(grid), n, side)
    real_slots = np.flatnonzero(grid >= 0)
    real_rows = grid[real_slots]
    plane_metadata = []
    streams = {}
    stream_bytes = 0
    with tempfile.TemporaryDirectory(prefix='trajectory-hevc-encode-') as temporary:
        for axis in range(3):
            for byte in range(4):
                budget.remaining()
                values = ((codes[:, :, axis] >> (byte * 8)) & 255).astype(np.uint8)
                first = int(values.flat[0])
                constant = first if np.all(values == first) else None
                # A full image includes padding, whose codes are always zero.
                # A nonzero constant over real rows is not constant over that image.
                if constant and len(real_slots) < side * side:
                    constant = None
                if constant is not None:
                    raw = bytes([constant]) * (t * side * side)
                    stream = None
                else:
                    plane = np.zeros((t, side * side), dtype=np.uint8)
                    plane[:, real_slots] = values[real_rows].T
                    raw = plane.tobytes()
                    del plane
                    with tempfile.TemporaryDirectory(prefix='plane-', dir=temporary) as tmp:
                        encoded = _encode_plane(raw, side, t, executable, budget, Path(tmp))
                    stream = 'stream' + str(axis * 4 + byte)
                    stream_bytes += len(encoded)
                    if (
                        stream_bytes > MAX_ARCHIVE_BYTES
                        or _workspace(source.shape, source.dtype, work, stream_bytes) > work
                    ):
                        raise MemoryError('HEVC retained streams exceed complete workspace')
                    streams[stream] = np.frombuffer(encoded, dtype=np.uint8)
                plane_metadata.append(
                    dict(
                        axis=axis,
                        byte=byte,
                        constant=constant,
                        stream=stream,
                        raw_sha256=_digest(raw),
                    )
                )
                del values, raw
    side_arrays = dict(anchors=anchors, times=clock, valid=mask, grid_to_track=grid, qmin=qmin)
    if faces is not None:
        side_arrays['triangles'] = faces
    else:
        side_arrays['track_ids'] = ids
        if labels is not None:
            side_arrays['organ_labels'] = labels
    side_blob = container.pack(
        side_arrays, dict(schema=1, kind='hevc-exact-side-v1'), compression='zstd'
    )
    if len(side_blob) > MAX_SIDE_BYTES:
        raise MemoryError('HEVC exact side information exceeds 8 MiB')
    metadata = dict(
        schema=1,
        kind=MESH_KIND if faces is not None else OBSERVED_KIND,
        shape=list(source.shape),
        dtype=source.dtype.str,
        full_coverage=True,
        binary_sha256=digest,
        video_profile=VIDEO_PROFILE,
        quantizer=QUANTIZER,
        reserve_rule=RESERVE_RULE,
        epsilon=float(epsilon),
        formation_reserve=reserve,
        quantization_step=step,
        side=side,
        ordering=ordering,
        planes=plane_metadata,
        side_sha256=_digest(side_blob),
        organ_labels_present=labels is not None,
        triangles_dtype=None if faces is None else faces.dtype.str,
    )
    arrays = dict(streams, side=np.frombuffer(side_blob, dtype=np.uint8))
    _workspace(
        source.shape,
        source.dtype,
        work,
        stream_bytes + len(side_blob) + MAX_HEADER_BYTES + container.PREFIX.size,
    )
    blob = container.pack(arrays, metadata, compression='none')
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('HEVC complete archive exceeds 64 MiB')
    _workspace(source.shape, source.dtype, work, len(blob))
    restored = _decode(blob, executable, digest, work, budget)
    if restored.times.tobytes() != clock.tobytes() or restored.positions.dtype != source.dtype:
        raise ValueError('HEVC reconstruction changed exact source clock/dtype')
    if faces is not None:
        if (
            restored.triangles.dtype != faces.dtype
            or restored.triangles.tobytes() != faces.tobytes()
        ):
            raise ValueError('HEVC reconstruction changed topology')
    elif (
        restored.valid.tobytes() != mask.tobytes()
        or restored.track_ids.dtype != ids.dtype
        or restored.track_ids.tobytes() != ids.tobytes()
        or ((restored.organ_labels is None) != (labels is None))
        or labels is not None
        and (
            restored.organ_labels.dtype != labels.dtype
            or restored.organ_labels.tobytes() != labels.tobytes()
        )
    ):
        raise ValueError('HEVC reconstruction changed original visibility/identities')
    maximum = squared = 0.0
    count = 0
    for first in range(0, n, 128):
        budget.remaining()
        live = mask[first : first + 128]
        delta = source[first : first + 128].astype(np.float64) - restored.positions[
            first : first + 128
        ].astype(np.float64)
        errors = np.hypot.reduce(delta[live], axis=1)
        if not np.all(np.isfinite(errors)):
            raise ValueError('HEVC reconstruction error is nonfinite')
        maximum = max(maximum, float(errors.max(initial=0.0)))
        # Scale by the finite tolerance before squaring: valid f64 coordinates
        # and errors may be much larger than sqrt(float64.max).
        squared += float(np.square(errors / float(epsilon)).sum())
        count += len(errors)
    if maximum > float(epsilon):
        raise ValueError('HEVC source-dtype Euclidean error exceeds epsilon')
    if not np.isnan(restored.positions[~mask]).all():
        raise ValueError('HEVC invented hidden observations')
    budget.remaining()
    quality = dict(
        audit_passed=True,
        passed=True,
        full_coverage=True,
        max_error=maximum,
        rms_error=float(epsilon) * math.sqrt(squared / max(1, count)),
        visible_samples=count,
        exact_original_timestamps=True,
        exact_original_visibility=True,
        exact_original_identities=True,
        exact_original_organ_labels=True,
        hidden_samples_are_nan=True,
        source_dtype=source.dtype.str,
    )
    hevc_pixels.verify_executable_identity(_runtime, executable, digest)
    return blob, dict(
        method='plas-hevc',
        ordering=ordering,
        ordering_stats=order_stats,
        audit_passed=True,
        full_coverage=True,
        audit=quality,
        max_error=maximum,
        rms_error=quality['rms_error'],
        complete_bytes=len(blob),
        side_packet_bytes=len(side_blob),
        video_stream_bytes=stream_bytes,
        coded_planes=len(streams),
        omitted_constant_planes=12 - len(streams),
        video_frames=t,
        grid_side=side,
        padded_slots=side * side - n,
        quantization_step=step,
        formation_reserve=reserve,
        video_profile=VIDEO_PROFILE,
        coding_tree_unit_size=hevc_pixels.profile(VIDEO_PROFILE, 8).coding_tree_unit_size,
        commands=budget.commands,
        child_limits=budget.child_limits,
        elapsed_seconds=time.monotonic() - started,
    )


encode_candidate = encode
