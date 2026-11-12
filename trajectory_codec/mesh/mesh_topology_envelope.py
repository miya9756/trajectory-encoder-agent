"""Lossless original topology dtype around whitelisted complete mesh packets.

This versioned public transport retains exact inner packet bytes. Index values
already carried by the inner codec are checked/cast back to their source dtype;
the original topology byte hash proves the restoration. Metadata cannot select
an import path or executable. The legacy MDZ-only envelope remains separate.
"""

from __future__ import annotations

import importlib
import json
import math
import time
import zlib

from trajectory_common.archive_registry import MESH_TOPOLOGY_INNER_KINDS as INNER_KINDS
from trajectory_common.validation import hexadecimal as _hex, sha256_hex as _sha

KIND = 'mesh-topology-dtype-envelope-v1'
EXACT_DTYPE_KINDS = ('hevc-mesh-v1', 'hevc-native-mesh-v1')
LEGACY_KIND = 'mdz-mesh-dtype-envelope-v1'
LEGACY_INNER_KINDS = (
    'mdz-mesh-reference',
    'mdz-ordered-mesh-reference',
    'mdz-shared-model-reference',
    'mdz-ordered-shared-model-reference',
)
MAX_HEADER = 64 << 10
DEFAULT_WORK_BYTES = 256 << 20


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate mesh topology transport metadata key')
        result[key] = value
    return result


def _clock(wall_seconds):
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 3600
    ):
        raise ValueError('Finite positive bounded mesh transport wall_seconds required')
    return time.monotonic() + wall_seconds


def _shape(value, *, legacy=False):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(x) is not int for x in value)
        or not 1 <= value[0] <= 2**32
        or not 1 <= value[1] <= 4096
        or value[2] != 3
        or legacy
        and (value[0] > 8192 or value[0] * value[1] > 1_048_576)
    ):
        raise ValueError('Expected a bounded complete mesh shape')
    return tuple(value)


def _dtype(value):
    import numpy as np

    if not isinstance(value, str) or len(value) > 4:
        raise ValueError('Expected an explicit fixed-width integer topology dtype')
    try:
        dtype = np.dtype(value)
    except (ValueError, TypeError) as error:
        raise ValueError('Invalid topology dtype') from error
    if dtype.kind not in 'iu' or dtype.itemsize not in (1, 2, 4, 8) or dtype.str != value:
        raise ValueError('Expected a canonical fixed-width integer topology descriptor')
    return dtype


def _frame(blob, work, *, outer=False):
    """Admit bounded descriptors and CRC before payload copies/decompression."""
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not container.PREFIX.size < len(blob):
        raise ValueError('Expected a bounded complete in-memory mesh packet')
    magic, size, checksum = container.PREFIX.unpack_from(blob)
    if (
        magic != container.MAGIC
        or not 2 <= size <= MAX_HEADER
        or container.PREFIX.size + size >= len(blob)
    ):
        raise ValueError('Invalid mesh topology transport frame/header extent')
    if len(blob) * 2 + size * 32 + (1 << 20) > work:
        raise MemoryError('Mesh topology frame parsing exceeds workspace')
    raw = blob[container.PREFIX.size : container.PREFIX.size + size]
    payload = memoryview(blob)[container.PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(raw)) != checksum:
        raise ValueError('Mesh topology transport frame checksum differs')
    try:
        header = json.loads(raw, object_pairs_hook=_pairs)
    except (ValueError, RecursionError) as error:
        raise ValueError('Malformed mesh topology transport JSON') from error
    if (
        not isinstance(header, dict)
        or set(header) != {'version', 'compression', 'raw_bytes', 'metadata', 'arrays'}
        or type(header['version']) is not int
        or header['version'] != 1
        or header['compression'] not in ('none', 'zstd')
        or type(header['raw_bytes']) is not int
        or not 0 < header['raw_bytes']
        or header['compression'] == 'none'
        and header['raw_bytes'] != len(payload)
        or outer
        and header['compression'] != 'none'
        or not isinstance(header['metadata'], dict)
        or not isinstance(header['arrays'], list)
        or not 1 <= len(header['arrays']) <= 64
    ):
        raise ValueError('Invalid bounded mesh topology transport payload framing')
    if header['raw_bytes'] > work:
        raise MemoryError('Declared mesh topology payload exceeds workspace before decompression')
    descriptors = {}
    offset = 0
    for row in header['arrays']:
        if (
            not isinstance(row, dict)
            or set(row) != {'name', 'shape', 'dtype', 'offset', 'bytes'}
            or not isinstance(row['name'], str)
            or not 1 <= len(row['name']) <= 128
            or row['name'] in descriptors
            or not isinstance(row['shape'], list)
            or len(row['shape']) > 4
            or any(type(x) is not int or x < 0 for x in row['shape'])
            or not isinstance(row['dtype'], str)
        ):
            raise ValueError('Malformed mesh topology transport array descriptor')
        try:
            dtype = np.dtype(row['dtype'])
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid mesh topology array dtype') from error
        length = math.prod(row['shape']) * dtype.itemsize
        if (
            dtype.kind not in 'biuf'
            or dtype.hasobject
            or type(row['offset']) is not int
            or row['offset'] != offset
            or type(row['bytes']) is not int
            or row['bytes'] != length
            or offset + length > header['raw_bytes']
        ):
            raise ValueError('Invalid mesh topology array extent')
        descriptors[row['name']] = (tuple(row['shape']), dtype, length)
        offset += length
    if offset != header['raw_bytes']:
        raise ValueError('Mesh topology payload has undescribed bytes')
    return header['metadata'], descriptors, payload, size


def _inner(blob, work):
    from trajectory_common.archive_registry import decoder_route

    metadata, _, _, _ = _frame(blob, work)
    if (
        type(metadata.get('schema')) is not int
        or metadata['schema'] != 1
        or metadata.get('kind') not in INNER_KINDS
        or metadata.get('dtype') not in ('<f4', '<f8')
        or metadata.get('full_coverage') is not True
    ):
        raise ValueError('Only complete whitelisted mesh packets may be topology-wrapped')
    route = decoder_route(metadata)
    if route.record_scope != 'mesh':
        raise ValueError('Inner transport route is not a complete mesh')
    shape = _shape(metadata.get('shape'))
    output_bytes = math.prod(shape) * (4 if metadata['dtype'] == '<f4' else 8)
    if output_bytes > work:
        raise MemoryError('Declared mesh output exceeds workspace before decoder allocation')
    return metadata, shape, route


def inner_metadata(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Return admitted inner identity for fixed registry/dependency resolution."""
    from trajectory_codec.mesh.mesh_identity import work_bytes

    work = work_bytes(max_work_bytes)
    metadata, _, _, _ = _frame(blob, work, outer=True)
    if metadata.get('kind') != KIND or metadata.get('inner_kind') not in INNER_KINDS:
        raise ValueError('Unsupported mesh topology transport inner kind')
    # The decoder verifies the inner bytes and every remaining identity field.
    return dict(kind=metadata['inner_kind'])


def _envelope_identity(metadata, descriptors, payload, *, work, legacy=False):
    import numpy as np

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
    allowed = LEGACY_INNER_KINDS if legacy else INNER_KINDS
    if (
        set(metadata) != fields
        or type(metadata['schema']) is not int
        or metadata['schema'] != 1
        or metadata['kind'] != (LEGACY_KIND if legacy else KIND)
        or metadata['dtype'] not in (('<f4',) if legacy else ('<f4', '<f8'))
        or metadata['full_coverage'] is not True
        or metadata['inner_kind'] not in allowed
        or not _hex(metadata['topology_sha256'])
        or not _hex(metadata['inner_sha256'])
        or descriptors != {'inner': ((len(payload),), np.dtype('u1'), len(payload))}
    ):
        raise ValueError('Malformed complete mesh topology identity envelope')
    shape = _shape(metadata['shape'], legacy=legacy)
    dtype = _dtype(metadata['original_topology_dtype'])
    face_shape = metadata['topology_shape']
    if (
        not isinstance(face_shape, list)
        or len(face_shape) != 2
        or any(type(x) is not int for x in face_shape)
        or face_shape[0] < 1
        or face_shape[1] != 3
        or legacy
        and face_shape[0] > 16384
    ):
        raise ValueError('Invalid original mesh topology shape')
    if (
        math.prod(face_shape) * dtype.itemsize * 4 + (64 << 10) > work
        or math.prod(shape) * (4 if metadata['dtype'] == '<f4' else 8) > work
    ):
        raise MemoryError('Declared topology identity/output exceeds workspace before allocation')
    return shape, dtype, face_shape


def wrap(blob, triangles, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Add counted dtype restoration; an already-preserving inner stays exact.

    Formation alone is not source acceptance: callers must freshly decode and
    audit the final packet before ranking, publication or benchmark acceptance.
    """
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh.mesh_identity import faces, work_bytes

    work = work_bytes(max_work_bytes)
    inspected, descriptors, payload, _ = _frame(blob, work)
    if inspected.get('kind') in (KIND, LEGACY_KIND):
        inspected, descriptors, payload, _ = _frame(blob, work, outer=True)
        shape, dtype, face_shape = _envelope_identity(
            inspected, descriptors, payload, work=work, legacy=inspected['kind'] == LEGACY_KIND
        )
        original = faces(triangles, shape[0], max_work_bytes=work)
        if (
            original.dtype.str != dtype.str
            or list(original.shape) != face_shape
            or _sha(original.tobytes(order='C')) != inspected['topology_sha256']
        ):
            raise ValueError('Existing mesh transport has a different original topology identity')
        if len(blob) * 4 + original.nbytes * 4 + (8 << 20) > work:
            raise MemoryError('Existing mesh transport identity verification exceeds workspace')
        if _sha(payload) != inspected['inner_sha256']:
            raise ValueError('Existing mesh transport inner packet hash differs')
        inner_meta, inner_shape, _ = _inner(payload.tobytes(), work - len(blob))
        if (
            inner_meta['kind'] != inspected['inner_kind']
            or inner_shape != shape
            or inner_meta['dtype'] != inspected['dtype']
        ):
            raise ValueError('Existing mesh transport inner identity differs')
        return blob
    metadata, shape, _ = _inner(blob, work)
    original = faces(triangles, shape[0], max_work_bytes=work)
    dtype = _dtype(original.dtype.str)
    if len(blob) * 5 + original.nbytes * 4 + (8 << 20) > work:
        raise MemoryError('Mesh topology identity framing exceeds workspace')
    preserved_dtype = (
        metadata.get('triangles_dtype') if metadata['kind'] in EXACT_DTYPE_KINDS else '<u4'
    )
    if dtype.str == preserved_dtype:
        return blob
    outer = dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype=metadata['dtype'],
        full_coverage=True,
        original_topology_dtype=dtype.str,
        topology_shape=list(original.shape),
        topology_sha256=_sha(original.tobytes(order='C')),
        inner_kind=metadata['kind'],
        inner_sha256=_sha(blob),
    )
    result = container.pack(dict(inner=np.frombuffer(blob, np.uint8)), outer, compression='none')
    if len(result) * 3 + (1 << 20) > work:
        raise MemoryError('Complete topology identity transport exceeds supplied workspace')
    return result


def _decode_inner(blob, *, binary, work, deadline, threads=1):
    metadata, shape, route = _inner(blob, work)
    if threads != 1 and metadata['kind'] != 'fixed-topology-mesh':
        raise ValueError('This inner mesh decoder requires one numerical thread')
    if route.family is not None and binary is None:
        raise ValueError(
            'This mesh requires the caller-supplied trusted '
            + route.family.upper()
            + ' decoder binary'
        )
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError('Mesh topology inner decoding deadline exhausted')
    module = importlib.import_module(route.module)
    decoder = getattr(module, route.entrypoint)
    if route.family is None:
        record = decoder(blob, max_work_bytes=work, threads=threads)
    else:
        record = decoder(blob, binary=binary, max_work_bytes=work, wall_seconds=left)
    if time.monotonic() >= deadline:
        raise TimeoutError('Mesh topology inner decoding deadline exhausted')
    return record, metadata, shape


def decode_archive(
    blob,
    *,
    binary=None,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
    allowed_inner_kinds=None,
):
    """Restore exact topology without source arrays, sorting or model fitting."""
    import numpy as np
    from trajectory_codec.mesh.mesh_archive import MeshRecord
    from trajectory_codec.mesh.mesh_identity import faces, work_bytes

    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('Mesh topology transport threads must be in [1,8]')
    deadline = _clock(wall_seconds)
    work = work_bytes(max_work_bytes)
    metadata, descriptors, payload, size = _frame(blob, work, outer=True)
    shape, dtype, face_shape = _envelope_identity(metadata, descriptors, payload, work=work)
    if threads != 1 and metadata['inner_kind'] != 'fixed-topology-mesh':
        raise ValueError('This inner mesh decoder requires one numerical thread')
    if allowed_inner_kinds is not None:
        if (
            not isinstance(allowed_inner_kinds, (tuple, list))
            or not allowed_inner_kinds
            or any(kind not in INNER_KINDS for kind in allowed_inner_kinds)
            or metadata['inner_kind'] not in allowed_inner_kinds
        ):
            raise ValueError('Topology envelope is outside this public decoder scope')
    reserve = (
        len(blob)
        + len(payload)
        + math.prod(face_shape) * dtype.itemsize * 4
        + size * 32
        + (8 << 20)
    )
    remaining = work - reserve
    if remaining < 1 << 20 or len(payload) * 3 > remaining:
        raise MemoryError('Retained topology transport exhausts inner decoding workspace')
    inner = payload.tobytes()
    if _sha(inner) != metadata['inner_sha256']:
        raise ValueError('Mesh inner packet hash differs')
    im, inner_shape, _ = _inner(inner, remaining)
    if (
        im['kind'] != metadata['inner_kind']
        or inner_shape != shape
        or im['dtype'] != metadata['dtype']
    ):
        raise ValueError('Mesh inner packet identity differs from transport header')
    record, _, _ = _decode_inner(
        inner, binary=binary, work=remaining, deadline=deadline, threads=threads
    )
    positions = getattr(record, 'positions', None)
    clock = getattr(record, 'times', None)
    if (
        not isinstance(positions, np.ndarray)
        or positions.shape != shape
        or positions.dtype.str != metadata['dtype']
        or not np.isfinite(positions).all()
        or not isinstance(clock, np.ndarray)
        or clock.shape != (shape[1],)
        or clock.dtype.str != '<f8'
        or not np.isfinite(clock).all()
        or not np.all(clock[1:] > clock[:-1])
    ):
        raise ValueError('Inner decoder changed mesh position or exact clock contract')
    topology = faces(getattr(record, 'triangles', None), shape[0], max_work_bytes=remaining)
    if list(topology.shape) != face_shape:
        raise ValueError('Inner decoder changed mesh topology shape')
    limits = np.iinfo(dtype)
    if topology.min() < limits.min or topology.max() > limits.max:
        raise ValueError('Original topology dtype cannot represent decoded vertex indices')
    restored = topology.astype(dtype, order='C', copy=True)
    if _sha(restored.tobytes()) != metadata['topology_sha256']:
        raise ValueError('Restored original topology bytes differ')
    if time.monotonic() >= deadline:
        raise TimeoutError('Mesh topology restoration deadline exhausted')
    # Keep useful numerical mode diagnostics exposed by the original decoder;
    # transport identity and total archive size remain authoritative.
    decoded_metadata = getattr(record, 'metadata', {})
    combined = dict(decoded_metadata) if isinstance(decoded_metadata, dict) else {}
    combined.update(metadata, archive_bytes=len(blob))
    return MeshRecord(positions, clock, restored, combined)


def decode_wrapped(blob, inner_kind, *, binary, max_work_bytes, wall_seconds):
    """Decode this envelope around one author ``inner_kind``; ``None`` for a bare packet.

    Author adapters call this first, so each public decoder accepts both its
    native packet and that packet inside the exact-topology transport.
    """
    from trajectory_codec import container

    metadata = container.packet_info(blob)['metadata']
    if isinstance(metadata, dict) and metadata.get('kind') == KIND:
        return decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=(inner_kind,),
        )
    return None


def decode_mesh(
    blob, *, binary=None, threads=1, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88
):
    """Fixed complete-mesh dispatch for new public finalization/adaptation."""
    from trajectory_codec.mesh.mesh_identity import work_bytes

    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('Mesh topology transport threads must be in [1,8]')
    deadline = _clock(wall_seconds)
    work = work_bytes(max_work_bytes)
    metadata, _, _, _ = _frame(blob, work)
    if metadata.get('kind') == KIND:
        return decode_archive(
            blob,
            binary=binary,
            threads=threads,
            max_work_bytes=work,
            wall_seconds=deadline - time.monotonic(),
        )
    if metadata.get('kind') == LEGACY_KIND:
        from trajectory_codec.mesh.mesh_dtype_envelope import decode_archive as decode_legacy

        if threads != 1:
            raise ValueError('Legacy MDZ mesh decoder requires one numerical thread')
        if binary is None:
            raise ValueError(
                'Legacy mesh topology transport requires the trusted MDZ decoder binary'
            )
        return decode_legacy(
            blob, binary=binary, max_work_bytes=work, wall_seconds=deadline - time.monotonic()
        )
    record, _, _ = _decode_inner(blob, binary=binary, work=work, deadline=deadline, threads=threads)
    return record
