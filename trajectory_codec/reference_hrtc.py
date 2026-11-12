"""Bounded HRTC author-core reference with an external binary-I/O driver.

The pinned upstream numerical compressor/decompressor and integer-coding sources
are unchanged. The external GPL driver restores real binary input/output omitted
by the checked-in benchmarking CLI. No author code/binary is vendored here.
The caller installs overall process limits; all accepted complete archives are
freshly decoded and audited at every original float32 XYZ sample.
"""

from __future__ import annotations
import hashlib, json, math, os, resource, subprocess, sys, tempfile, time
from pathlib import Path

PROFILES = ("qp10", "qp25", "qp50", "qp75")
QP_RATIOS = {"qp10": 0.1, "qp25": 0.25, "qp50": 0.5, "qp75": 0.75}
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 64 << 20
MAX_ARCHIVE_BYTES = MAX_STREAM_BYTES + (2 << 20)
MAX_TRANSIENT_BYTES = 192 << 20
MAX_BINARY_BYTES = 64 << 20
AUTHOR_COMMIT = "2281eb34dca09f067ea77b1906cfac15d7b8955c"
DEPENDENCY_COMMIT = "6473bc232af1160538095daf598d6cb545323e5c"
BLOCK_SIZE = 1024
INTEGER_ENCODING = 14

# Compatibility exports: callers/tests may still patch adapter._run.
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha as _sha
from trajectory_common.reference_transport import mesh_identity

_runtime = ReferenceRuntime(
    ReferencePolicy(
        "HRTC",
        max_stream_bytes=64 << 20,
        max_transient_bytes=192 << 20,
        input_copies=6,
        little_endian=True,
        return_source_bound=True,
        max_scalar_trajectories=65535,
    )
)
_Budget = _runtime.budget
_binary = _runtime.binary
_work = _runtime.work
_shape = _runtime.shape
_inputs = _runtime.inputs
_run = _runtime.run


def _settings(epsilon, profile, bound):
    if profile not in PROFILES:
        raise ValueError('Unknown HRTC calibration profile')
    scalar = math.nextafter(float(epsilon) / math.sqrt(3), 0.0)
    if scalar <= 0:
        raise ValueError('epsilon too small for positive coordinate tolerance')
    quantum = 2 * scalar * QP_RATIOS[profile]
    if not math.isfinite(bound) or bound <= 0 or bound / quantum >= 2**29:
        raise ValueError('HRTC source range exceeds safe signed-integer representation')
    return scalar, dict(
        qp_ratio=QP_RATIOS[profile], block_size=BLOCK_SIZE, integer_encoding=INTEGER_ENCODING
    )


def _command(binary, mode, m, source, target):
    return [
        binary,
        mode,
        m['shape'][1],
        m['numtraj'],
        format(m['scalar_tolerance'], '.17g'),
        format(m['qp_ratio'], '.17g'),
        format(m['source_bound'], '.17g'),
        m['block_size'],
        m['integer_encoding'],
        source,
        target,
    ]


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive

    if not isinstance(blob, bytes) or len(blob) > MAX_ARCHIVE_BYTES:
        raise ValueError('Expected bounded HRTC complete archive')
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + header_size])
    m = info['metadata']
    if (
        header.get('compression') != 'none'
        or not isinstance(m, dict)
        or m.get('schema') != 1
        or m.get('kind') != 'hrtc-mesh-reference'
        or m.get('dtype') != '<f4'
        or m.get('full_coverage') is not True
        or m.get('binary_transport') != 'little-endian-frame-major-f64'
        or m.get('driver_abi') != 1
    ):
        raise ValueError('Unsupported HRTC complete archive identity')
    n, t, _ = _shape(m.get('shape'))
    if (
        type(m.get('numtraj')) is not int
        or m['numtraj'] != 3 * n
        or isinstance(m.get('epsilon'), bool)
        or not isinstance(m.get('epsilon'), (int, float))
        or not math.isfinite(m['epsilon'])
        or m['epsilon'] <= 0
        or isinstance(m.get('source_bound'), bool)
        or not isinstance(m.get('source_bound'), (int, float))
    ):
        raise ValueError('Malformed HRTC shape or quality settings')
    scalar, settings = _settings(m['epsilon'], m.get('profile'), m['source_bound'])
    if m.get('scalar_tolerance') != scalar or any(m.get(k) != v for k, v in settings.items()):
        raise ValueError('HRTC archived decoder settings differ from fixed profile')
    for key, length in [('binary_sha256', 64), ('author_commit', 40), ('dependency_commit', 40)]:
        value = m.get(key)
        if (
            not isinstance(value, str)
            or len(value) != length
            or any(c not in '0123456789abcdef' for c in value)
        ):
            raise ValueError('Malformed HRTC source or binary identity')
    if set(descriptors) != {'stream', 'times', 'topology'} or descriptors['times'] != (
        (t,),
        np.dtype('<f8'),
        t * 8,
    ):
        raise ValueError('HRTC clock or stream descriptors differ')
    for key in ['stream', 'topology']:
        shape, dtype, length = descriptors[key]
        if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError('HRTC streams must be bounded byte vectors')
    raw = info['uncompressed_payload_bytes']
    if (
        raw != info['payload_bytes']
        or raw > MAX_ARCHIVE_BYTES
        or n * t * 3 * 4 * 6 + raw * 4 + (16 << 20) > max_work_bytes
    ):
        raise MemoryError('HRTC decode/transports exceed workspace')
    arrays, _ = container.unpack(blob, max_bytes=raw)
    faces = mesh_identity(arrays, n, label='HRTC')
    return arrays, m, faces


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    if sys.byteorder != 'little':
        raise ValueError('Pinned HRTC binary I/O requires little endian')
    arrays, m, faces = _unpack(blob, max_work_bytes)
    if digest != m['binary_sha256']:
        raise ValueError('HRTC decoder binary differs from archived identity')
    n, t, _ = m['shape']
    expected = n * t * 3 * 8
    with tempfile.TemporaryDirectory(prefix='hrtc-decode-') as temp:
        directory = Path(temp)
        source = directory / 'stream.hrtc'
        target = directory / 'restored.f64'
        source.write_bytes(arrays['stream'].tobytes())
        _run(_command(binary, 'decompress', m, source, target), directory, budget, expected)
        if not target.is_file() or target.stat().st_size != expected:
            raise ValueError('HRTC decoder returned wrong full source frame count/output size')
        values = np.fromfile(target, dtype='<f8').reshape(t, n, 3)
        if not np.all(np.isfinite(values)):
            raise ValueError('HRTC decoder returned nonfinite positions')
        with np.errstate(over='ignore', invalid='ignore'):
            positions = np.ascontiguousarray(values.transpose(1, 0, 2), dtype='<f4')
        if not np.all(np.isfinite(positions)):
            raise ValueError('HRTC source-dtype cast became nonfinite')
    if _sha(binary) != digest:
        raise ValueError('HRTC decoder binary changed during fresh decode')
    return MeshRecord(positions, arrays['times'].copy(), faces.copy(), m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=120):
    """Decode from the complete archived settings and stream, with no source data."""
    from trajectory_codec import container, mesh_topology_envelope as topology_transport

    metadata = container.packet_info(blob)['metadata']
    if isinstance(metadata, dict) and metadata.get('kind') == topology_transport.KIND:
        return topology_transport.decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=('hrtc-mesh-reference',),
        )
    budget = _Budget(wall_seconds)
    binary, digest = _binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def _encode_payload(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile='qp10',
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=120,
):
    """Run original HRTC numerical core, count complete bytes, freshly audit XYZ."""
    import numpy as np
    from trajectory_codec import api, container, mesh_metrics

    budget = _Budget(wall_seconds)
    work = _work(max_work_bytes)
    clock, faces, bound, own = _inputs(X, times, triangles, epsilon, work)
    epsilon = float(epsilon)
    scalar, settings = _settings(epsilon, profile, bound)
    if (
        not isinstance(author_commit, str)
        or len(author_commit) != 40
        or any(c not in '0123456789abcdef' for c in author_commit)
    ):
        raise ValueError('Expected pinned 40-hex HRTC author commit')
    binary, digest = _binary(binary)
    metadata = dict(
        schema=1,
        kind='hrtc-mesh-reference',
        shape=list(X.shape),
        dtype='<f4',
        full_coverage=True,
        profile=profile,
        epsilon=epsilon,
        scalar_tolerance=scalar,
        source_bound=bound,
        numtraj=3 * len(X),
        binary_transport='little-endian-frame-major-f64',
        driver_abi=1,
        author_commit=author_commit,
        dependency_commit=DEPENDENCY_COMMIT,
        binary_sha256=digest,
        method='HRTC author core + binary I/O',
        external_decoder_required=True,
        **settings,
    )
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='hrtc-encode-') as temp:
        directory = Path(temp)
        source = directory / 'input.f64'
        target = directory / 'stream.hrtc'
        values = np.ascontiguousarray(X.transpose(1, 0, 2), dtype='<f8')
        values.tofile(source)
        del values
        _run(
            _command(binary, 'compress', metadata, source, target),
            directory,
            budget,
            MAX_STREAM_BYTES,
        )
        if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES:
            raise ValueError('HRTC author core produced no bounded complete stream')
        stream = target.read_bytes()
    if _sha(binary) != digest:
        raise ValueError('HRTC author binary changed while encoding')
    topology = container.pack(
        {'triangles': faces}, dict(schema=1, vertices=len(X)), compression='zstd'
    )
    if own + (len(stream) + len(topology) + clock.nbytes) * 4 > work:
        raise MemoryError('HRTC archive serialization exceeds workspace')
    blob = container.pack(
        dict(
            stream=np.frombuffer(stream, np.uint8),
            times=clock,
            topology=np.frombuffer(topology, np.uint8),
        ),
        metadata,
        compression='none',
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('HRTC complete archive exceeds declared byte cap')
    encode_seconds = time.monotonic() - started
    budget.remaining()
    metrics = dict(
        method='HRTC author core + binary I/O',
        profile=profile,
        options=dict(**settings, scalar_tolerance=scalar),
        author_commit=author_commit,
        dependency_commit=DEPENDENCY_COMMIT,
        binary_sha256=digest,
        complete_bytes=len(blob),
        author_stream_bytes=len(stream),
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        full_coverage=True,
        audit_passed=False,
        audit_status="unverified-private-payload",
        epsilon=epsilon,
        max_error=None,
        rms_error=None,
        encode_seconds=encode_seconds,
        decode_seconds=0.0,
        audit_seconds=0.0,
        normal_metrics=None,
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
        prediction_context='Every scalar trajectory encoded independently by HRTC; one full-field framed stream',
        scalar_error_scope='epsilon/sqrt(3) rounded toward zero; source float32 Euclidean audit is authoritative',
        error_scope='all original float32 XYZ samples at original times',
        byte_scope='actual author core stream + all decoder parameters, exact float64 times, static faces and wrapper',
        author_core_unchanged=True,
        external_io_driver=True,
    )
    return blob, metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile='qp10',
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=120,
):
    """Return a complete public packet preserving the exact source face dtype."""
    from trajectory_codec import mesh_identity

    budget = _Budget(wall_seconds)
    work = _work(max_work_bytes)
    original_faces = mesh_identity.capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, canonical_faces, *_ = _inputs(X, times, original_faces, epsilon, work)
    payload_work = work - original_faces.nbytes - canonical_faces.nbytes - clock.nbytes
    if payload_work < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts public mesh workspace')
    left, cpu = budget.remaining()
    blob, metrics = _encode_payload(
        X,
        clock,
        canonical_faces,
        epsilon,
        binary=binary,
        profile=profile,
        author_commit=author_commit,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
    )
    left, cpu = budget.remaining()
    blob, metrics = mesh_identity.finalize(
        blob,
        X,
        clock,
        original_faces,
        epsilon,
        binary=binary,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
        normal_diagnostics=True,
        metrics=metrics,
    )
    metrics.update(
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + original_faces.nbytes),
        raw_topology_bytes=int(original_faces.nbytes),
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    budget.remaining()
    return blob, metrics
