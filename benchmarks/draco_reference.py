"""Optional per-frame Draco meshes with explicit original IDs.

The unchanged pinned library supplies the numerical codec. A bounded C++ driver
adds native binary transport and a frozen quantization ladder. No training,
nearest-neighbor ordering, original-source-assisted decoder or temporal coding.
"""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import time
from trajectory_common.reference_encoding import EncodingWork, accept
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime
from trajectory_common.reference_transport import (
    pack_mesh_reference as _pack,
    mesh_identity,
    hexadecimal,
)

AUTHOR_COMMIT = '554628821c3448319d7d4ae48db170b8c63e1aaf'
PROFILES = ('mesh-id-qbound',)
METHOD = 'Draco 1.5.9 per-frame meshes with lossless original uint32 IDs'
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
_runtime = ReferenceRuntime(
    ReferencePolicy(
        'Draco',
        child_address_space_bytes=768 << 20,
        max_work_bytes=DEFAULT_WORK_BYTES,
        little_endian=True,
    )
)
_Budget = _runtime.budget
_binary = _runtime.binary
_work = _runtime.work
_inputs = _runtime.inputs
_shape = _runtime.shape
_run = _runtime.run
_HEADER = struct.Struct('<8sIII')
_FRAME = struct.Struct('<BBBBI')
QUANTIZATION = 'q0=clamp(ceil(log2(1+sqrt(3)*R/(2*epsilon))),1,30); R=Draco float32 maximum coordinate extent, or1 forconstant frames; first passing q0,q0+1,q0+2 atmost30'
MODE_POLICY = 'Edgebreaker if every original vertex is referenced by faces; sequential if any original vertex is isolated; fixed before encoding'
FACE_IDENTITY = 'oriented triangle multiset preserves cyclic rotations, winding and duplicate count; archive restores exact original face order'


def _mode(faces, n):
    import numpy as np

    return 1 if len(np.unique(faces)) == n else 0


def _canonical_faces(faces):
    import numpy as np

    first = np.argmin(faces, axis=1)
    rotated = faces[np.arange(len(faces))[:, None], (first[:, None] + np.arange(3)) % 3]
    return rotated[np.lexsort((rotated[:, 2], rotated[:, 1], rotated[:, 0]))]


def _native(payload, shape, expected_faces=None, expected_mode=None):
    if not isinstance(payload, bytes) or not _HEADER.size < len(payload) <= MAX_STREAM_BYTES:
        raise ValueError('Expected a bounded complete Draco field')
    magic, n, t, f = _HEADER.unpack_from(payload)
    if (
        magic != b'DRAMSH02'
        or (n, t, 3) != tuple(shape)
        or not 1 <= f <= 16384
        or expected_faces is not None
        and f != expected_faces
    ):
        raise ValueError('Draco native mesh shape differs from archive')
    offset = _HEADER.size
    frames = []
    for _ in range(t):
        if offset + _FRAME.size > len(payload):
            raise ValueError('Truncated Draco frame table')
        q0, q, attempts, mode, length = _FRAME.unpack_from(payload, offset)
        offset += _FRAME.size
        if (
            not 1 <= q0 <= q <= 30
            or not 1 <= attempts <= 3
            or q != q0 + attempts - 1
            or mode not in (0, 1)
            or expected_mode is not None
            and mode != expected_mode
            or frames
            and mode != frames[0]['mode_byte']
            or length <= 11
            or length > MAX_STREAM_BYTES
            or offset + length > len(payload)
        ):
            raise ValueError('Malformed frozen Draco quantization/frame lengths')
        stream = payload[offset : offset + length]
        if stream[:5] != b'DRACO' or stream[7] != 1 or stream[8] != mode:
            raise ValueError('Expected native Draco mesh with declared mode')
        frames.append(
            dict(
                initial_bits=q0,
                selected_bits=q,
                attempts=attempts,
                mode_byte=mode,
                mode='edgebreaker' if mode else 'sequential-isolated',
                draco_bytes=length,
            )
        )
        offset += length
    if offset != len(payload):
        raise ValueError('Draco native trailing bytes')
    return frames


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh import mesh_archive

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_STREAM_BYTES + (2 << 20):
        raise ValueError('Expected bounded complete Draco reference archive')
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + header_size])
    m = info['metadata']
    if (
        header.get('compression') != 'none'
        or not isinstance(m, dict)
        or type(m.get('schema')) is not int
        or m.get('schema') != 1
        or m.get('kind') != 'draco-mesh-reference-v2'
        or m.get('method') != METHOD
        or m.get('author_commit') != AUTHOR_COMMIT
        or m.get('dtype') != '<f4'
        or m.get('profile') not in PROFILES
        or m.get('full_coverage') is not True
        or m.get('external_decoder_required') is not True
        or m.get('topology') != 'lossless-original-vertex-indices'
        or m.get('layout') != 'independent-frame-meshes-original-ids'
        or m.get('native_format') != 'DRAMSH02-deterministic-mesh-id-u32'
        or m.get('speed_options') != [5, 5]
        or m.get('quantization') != QUANTIZATION
        or m.get('original_ids') != 'lossless-GENERIC-uint32-full-coverage-duplicates-exact-XYZ'
        or m.get('mode_policy') != MODE_POLICY
        or m.get('face_identity') != FACE_IDENTITY
        or not hexadecimal(m.get('binary_sha256'), 64)
        or not hexadecimal(m.get('native_sha256'), 64)
        or isinstance(m.get('epsilon'), bool)
        or not isinstance(m.get('epsilon'), (int, float))
        or not math.isfinite(m['epsilon'])
        or m['epsilon'] <= 0
    ):
        raise ValueError('Malformed frozen Draco method/source/quality identity')
    n, t, _ = _shape(m.get('shape'))
    if set(descriptors) != {'times', 'topology', 'stream'} or descriptors['times'] != (
        (t,),
        np.dtype('<f8'),
        t * 8,
    ):
        raise ValueError('Draco archive changed source clock/descriptors')
    for name in ('topology', 'stream'):
        shape, dtype, length = descriptors[name]
        if len(shape) != 1 or dtype != np.dtype('u1') or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError('Draco byte vectors must be bounded')
    raw = info['uncompressed_payload_bytes']
    if (
        raw != info['payload_bytes']
        or raw > MAX_STREAM_BYTES + (1 << 20)
        or n * t * 12 * 4 + raw * 4 + (16 << 20) > max_work_bytes
    ):
        raise MemoryError('Draco complete archive/output exceeds workspace')
    arrays, m = container.unpack(blob, max_bytes=raw)
    faces = mesh_identity(arrays, n, label='Draco', strict_metadata=True)
    payload = arrays['stream'].tobytes()
    if hashlib.sha256(payload).hexdigest() != m['native_sha256']:
        raise ValueError('Draco native stream hash differs')
    mode = _mode(faces, n)
    if m.get('encoding_mode') != ('edgebreaker' if mode else 'sequential-isolated'):
        raise ValueError('Draco mode differs from deterministic original topology policy')
    _native(payload, (n, t, 3), len(faces), mode)
    return arrays, m, faces


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh.mesh_archive import MeshRecord

    arrays, m, faces = _unpack(blob, max_work_bytes)
    if m['binary_sha256'] != digest:
        raise ValueError('Draco decoder binary differs from archived identity')
    n, t, _ = m['shape']
    expected = _HEADER.size + faces.nbytes + n * t * 12
    with tempfile.TemporaryDirectory(prefix='draco-decode-') as temp:
        directory = Path(temp)
        source = directory / 'stream.draco'
        target = directory / 'restored.f32'
        source.write_bytes(arrays['stream'].tobytes())
        _run([binary, 'decode', source, target], directory, budget, expected)
        if not target.is_file() or target.stat().st_size != expected:
            raise ValueError('Draco decoder output size differs')
        with target.open('rb') as handle:
            if _HEADER.unpack(handle.read(_HEADER.size)) != (b'DRAFOUT2', n, t, len(faces)):
                raise ValueError('Draco decoded source shape differs')
            decoded_faces = np.frombuffer(handle.read(faces.nbytes), dtype='<u4').reshape(-1, 3)
            if not np.array_equal(_canonical_faces(decoded_faces), _canonical_faces(faces)):
                raise ValueError('Draco decoded oriented original topology multiset differs')
            result = (
                np.fromfile(handle, dtype='<f4', count=n * t * 3)
                .reshape(t, n, 3)
                .transpose(1, 0, 2)
                .copy()
            )
        if not np.all(np.isfinite(result)):
            raise ValueError('Draco decoded nonfinite XYZ')
    if _binary(binary)[1] != digest:
        raise ValueError('Draco binary changed during decoding')
    return MeshRecord(result, arrays['times'].copy(), faces.copy(), m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    budget = _Budget(wall_seconds)
    binary, digest = _binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile=PROFILES[0],
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    import numpy as np

    budget = _Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES or author_commit != AUTHOR_COMMIT:
        raise ValueError('Unknown frozen Draco profile/author commit')
    binary, digest = _binary(binary)
    epsilon = float(epsilon)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='draco-encode-') as temp:
        directory = Path(temp)
        source = directory / 'input.f32'
        target = directory / 'stream.draco'
        with source.open('xb') as handle:
            handle.write(
                struct.pack('<8sIIId', b'DRAFIN01', X.shape[0], X.shape[1], len(faces), epsilon)
            )
            handle.write(faces.tobytes())
            for frame in range(X.shape[1]):
                np.ascontiguousarray(X[:, frame, :], dtype='<f4').tofile(handle)
        _run([binary, 'encode', source, target], directory, budget, MAX_STREAM_BYTES)
        if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES:
            raise ValueError('Draco produced no bounded complete native field')
        payload = target.read_bytes()
        frames = _native(payload, X.shape, len(faces), _mode(faces, len(X)))
    if _binary(binary)[1] != digest:
        raise ValueError('Draco binary changed during encoding')
    metadata = dict(
        schema=1,
        kind='draco-mesh-reference-v2',
        method=METHOD,
        shape=list(X.shape),
        dtype='<f4',
        full_coverage=True,
        profile=profile,
        layout='independent-frame-meshes-original-ids',
        native_format='DRAMSH02-deterministic-mesh-id-u32',
        author_commit=author_commit,
        binary_sha256=digest,
        native_sha256=hashlib.sha256(payload).hexdigest(),
        epsilon=epsilon,
        speed_options=[5, 5],
        quantization=QUANTIZATION,
        original_ids='lossless-GENERIC-uint32-full-coverage-duplicates-exact-XYZ',
        mode_policy=MODE_POLICY,
        encoding_mode='edgebreaker' if _mode(faces, len(X)) else 'sequential-isolated',
        face_identity=FACE_IDENTITY,
        topology='lossless-original-vertex-indices',
        external_decoder_required=True,
    )
    blob, metrics = _pack(
        X,
        clock,
        faces,
        {'stream': np.frombuffer(payload, np.uint8)},
        metadata,
        len(payload),
        own,
        started,
        digest,
        max_work_bytes,
        budget,
    )
    metrics = accept(
        X,
        clock,
        faces,
        epsilon,
        blob,
        metrics,
        lambda packet: _decode(packet, binary, digest, max_work_bytes, budget),
        max_work_bytes=max_work_bytes,
        budget=budget,
        context=EncodingWork((0, 0, 0), 0, max_work_bytes),
    )
    metrics.update(total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu)
    metrics.update(
        scalar_error_scope='Draco float32 quantization ladder plus mandatory fresh maximum Euclidean audits',
        prediction_context='independent complete meshes; deterministic Edgebreaker or isolated-vertex sequential mode; original IDs and connectivity repeated per frame',
        quantization_frames=frames,
        options=dict(speed_options=[5, 5], quantization=QUANTIZATION, threads=1),
        numerical_attempts=sum(frame['attempts'] for frame in frames),
        byte_scope='complete Draco streams including per-frame connectivity and lossless original IDs, framing, exact float64 clock, original static faces and metadata',
    )
    return blob, metrics
