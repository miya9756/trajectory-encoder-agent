"""Lossless restoration of original mesh index dtype around fixed MDZ packets.

The authored MDZ adapters retain index values but canonicalize topology to u4.
This counted envelope preserves their exact inner bytes and describes the
original dtype, shape and byte hash. It introduces no position or topology loss.
Only four fixed MDZ mesh kinds are accepted; nesting and arbitrary dispatch are
not supported. Decoder binaries remain explicit caller configuration.
"""

from __future__ import annotations
import hashlib
import json
import math
import time
import zlib

KIND = 'mdz-mesh-dtype-envelope-v1'
INNER_KINDS = (
    'mdz-mesh-reference',
    'mdz-ordered-mesh-reference',
    'mdz-shared-model-reference',
    'mdz-ordered-shared-model-reference',
)
MAX_BYTES = 64 << 20
MAX_HEADER = 64 << 10
MAX_WORK = 256 << 20


def _work(value):
    if type(value) is not int or not 1 << 20 <= value <= MAX_WORK:
        raise ValueError('Mesh dtype workspace must be 1..256 MiB')
    return value


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _hex(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    )


def _pairs(pairs):
    value = {}
    for k, v in pairs:
        if k in value:
            raise ValueError('Duplicate mesh-envelope metadata key')
        value[k] = v
    return value


def _shape(value):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(x) is not int for x in value)
        or not 1 <= value[0] <= 8192
        or not 1 <= value[1] <= 4096
        or value[2] != 3
        or value[0] * value[1] > 1048576
    ):
        raise ValueError('Expected a bounded complete MDZ mesh shape')
    return tuple(value)


def _frame(blob, work):
    """Bound all descriptors without decompression or codec-private helpers."""
    import numpy as np
    from . import container

    if not isinstance(blob, bytes) or not container.PREFIX.size < len(blob) <= MAX_BYTES:
        raise ValueError('Expected a bounded in-memory mesh packet')
    magic, size, checksum = container.PREFIX.unpack_from(blob)
    if (
        magic != container.MAGIC
        or not 2 <= size <= MAX_HEADER
        or container.PREFIX.size + size >= len(blob)
    ):
        raise ValueError('Invalid mesh-envelope frame/header extent')
    if len(blob) * 2 + size * 32 + (1 << 20) > work:
        raise MemoryError('Mesh packet/header parsing exceeds workspace')
    raw = blob[container.PREFIX.size : container.PREFIX.size + size]
    payload = memoryview(blob)[container.PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(raw)) != checksum:
        raise ValueError('Mesh-envelope frame checksum differs')
    try:
        h = json.loads(raw, object_pairs_hook=_pairs)
    except (ValueError, RecursionError) as error:
        raise ValueError('Malformed mesh-envelope JSON') from error
    if (
        not isinstance(h, dict)
        or set(h) != {'version', 'compression', 'raw_bytes', 'metadata', 'arrays'}
        or type(h['version']) is not int
        or h['version'] != 1
        or h['compression'] != 'none'
        or type(h['raw_bytes']) is not int
        or h['raw_bytes'] != len(payload)
        or not isinstance(h['metadata'], dict)
        or not isinstance(h['arrays'], list)
        or not 1 <= len(h['arrays']) <= 8
    ):
        raise ValueError('Mesh-envelope payload must have bounded uncompressed framing')
    descriptors = {}
    offset = 0
    for row in h['arrays']:
        if (
            not isinstance(row, dict)
            or set(row) != {'name', 'shape', 'dtype', 'offset', 'bytes'}
            or not isinstance(row['name'], str)
            or row['name'] in descriptors
            or not isinstance(row['shape'], list)
            or len(row['shape']) > 3
            or any(type(x) is not int or x < 0 for x in row['shape'])
            or not isinstance(row['dtype'], str)
        ):
            raise ValueError('Malformed mesh-envelope array descriptor')
        try:
            dtype = np.dtype(row['dtype'])
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid mesh-envelope dtype') from error
        length = math.prod(row['shape']) * dtype.itemsize
        if (
            dtype.kind not in 'biuf'
            or dtype.hasobject
            or type(row['offset']) is not int
            or row['offset'] != offset
            or type(row['bytes']) is not int
            or row['bytes'] != length
            or offset + length > len(payload)
        ):
            raise ValueError('Invalid mesh-envelope array extent')
        descriptors[row['name']] = (tuple(row['shape']), dtype, length)
        offset += length
    if offset != len(payload):
        raise ValueError('Mesh packet has undescribed payload bytes')
    return h['metadata'], descriptors, payload, size


def _inner(blob, work):
    m, _, _, _ = _frame(blob, work)
    if (
        type(m.get('schema')) is not int
        or m['schema'] != 1
        or m.get('kind') not in INNER_KINDS
        or m.get('dtype') != '<f4'
        or m.get('full_coverage') is not True
    ):
        raise ValueError('Only complete whitelisted MDZ mesh packets may be wrapped')
    return m, _shape(m.get('shape'))


def _dtype(value):
    import numpy as np

    if not isinstance(value, str) or len(value) > 4:
        raise ValueError('Expected an explicit original integer topology dtype')
    try:
        dtype = np.dtype(value)
    except (ValueError, TypeError) as error:
        raise ValueError('Invalid topology dtype') from error
    if dtype.kind not in 'iu' or dtype.itemsize not in (1, 2, 4, 8) or dtype.str != value:
        raise ValueError('Topology dtype must be a canonical fixed-width integer descriptor')
    return dtype


def _faces(value, vertices, *, shape=None):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 2
        or value.shape[1] != 3
        or not 1 <= len(value) <= 16384
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize not in (1, 2, 4, 8)
        or shape is not None
        and list(value.shape) != shape
        or np.any(value < 0)
        or np.any(value >= vertices)
        or np.any(value[:, 0] == value[:, 1])
        or np.any(value[:, 1] == value[:, 2])
        or np.any(value[:, 0] == value[:, 2])
    ):
        raise ValueError('Topology must retain valid original vertex indices and face shape')
    return value


def wrap(blob, triangles, *, max_work_bytes=MAX_WORK):
    """Countably restore source index dtype; canonical u4 needs no wrapper."""
    import numpy as np
    from . import container

    work = _work(max_work_bytes)
    m, shape = _inner(blob, work)
    faces = _faces(triangles, shape[0])
    dtype = _dtype(faces.dtype.str)
    if len(blob) * 5 + faces.nbytes * 4 + (8 << 20) > work:
        raise MemoryError('Mesh dtype envelope formation exceeds workspace')
    if dtype == np.dtype('<u4'):
        return blob
    metadata = dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype=m['dtype'],
        full_coverage=True,
        original_topology_dtype=dtype.str,
        topology_shape=list(faces.shape),
        topology_sha256=_sha(faces.tobytes(order='C')),
        inner_kind=m['kind'],
        inner_sha256=_sha(blob),
    )
    result = container.pack(dict(inner=np.frombuffer(blob, np.uint8)), metadata, compression='none')
    if len(result) > MAX_BYTES:
        raise MemoryError('Complete mesh dtype envelope exceeds 64 MiB')
    return result


def decode_archive(blob, *, binary, max_work_bytes=MAX_WORK, wall_seconds=88):
    """Decode without original arrays; preserve every inner position and clock."""
    import numpy as np
    from .mesh_archive import MeshRecord
    from .reference_mdz_pipeline import decode_archive as decode_inner

    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 3600
    ):
        raise ValueError('Finite positive bounded wall_seconds required')
    deadline = time.monotonic() + wall_seconds
    work = _work(max_work_bytes)
    m, descriptors, payload, size = _frame(blob, work)
    fields = {
        'schema',
        'kind',
        'shape',
        'dtype',
        'full_coverage',
        'original_topology_dtype',
        'topology_shape',
        'topology_sha256',
        'inner_kind',
        'inner_sha256',
    }
    if (
        set(m) != fields
        or type(m['schema']) is not int
        or m['schema'] != 1
        or m['kind'] != KIND
        or m['dtype'] != '<f4'
        or m['full_coverage'] is not True
        or m['inner_kind'] not in INNER_KINDS
        or not _hex(m['topology_sha256'])
        or not _hex(m['inner_sha256'])
        or set(descriptors) != {'inner'}
        or descriptors['inner'] != ((len(payload),), np.dtype('u1'), len(payload))
    ):
        raise ValueError('Unsupported fixed MDZ dtype envelope identity')
    shape = _shape(m['shape'])
    dtype = _dtype(m['original_topology_dtype'])
    face_shape = m['topology_shape']
    if (
        not isinstance(face_shape, list)
        or len(face_shape) != 2
        or any(type(x) is not int for x in face_shape)
        or not 1 <= face_shape[0] <= 16384
        or face_shape[1] != 3
    ):
        raise ValueError('Invalid original topology shape')
    reserve = len(blob) + math.prod(face_shape) * dtype.itemsize * 4 + size * 32 + (8 << 20)
    remaining = work - reserve
    if remaining < 1 << 20 or len(payload) * 3 > remaining:
        raise MemoryError('Retained envelope and topology casting exhaust inner workspace')
    inner = payload.tobytes()
    if _sha(inner) != m['inner_sha256']:
        raise ValueError('Unchanged inner MDZ payload hash differs')
    im, inner_shape = _inner(inner, remaining)
    if im['kind'] != m['inner_kind'] or inner_shape != shape:
        raise ValueError('Inner MDZ identity differs from its envelope')
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError('Mesh dtype envelope deadline')
    record = decode_inner(inner, binary=binary, max_work_bytes=remaining, wall_seconds=left)
    if (
        not isinstance(record, MeshRecord)
        or not isinstance(record.positions, np.ndarray)
        or record.positions.shape != shape
        or record.positions.dtype != np.dtype('<f4')
        or not np.isfinite(record.positions).all()
        or not isinstance(record.times, np.ndarray)
        or record.times.shape != (shape[1],)
        or record.times.dtype != np.dtype('<f8')
        or not np.isfinite(record.times).all()
        or not np.all(record.times[1:] > record.times[:-1])
    ):
        raise ValueError('Inner decoder changed mesh position or clock identity')
    faces = _faces(record.triangles, shape[0], shape=face_shape)
    limits = np.iinfo(dtype)
    if np.any(faces < limits.min) or np.any(faces > limits.max):
        raise ValueError('Original topology dtype cannot represent decoded indices')
    restored = faces.astype(dtype, order='C', copy=True)
    if _sha(restored.tobytes()) != m['topology_sha256']:
        raise ValueError('Original topology dtype/byte checksum differs after restoration')
    if time.monotonic() >= deadline:
        raise TimeoutError('Mesh dtype envelope final deadline')
    return MeshRecord(record.positions, record.times, restored, m)
