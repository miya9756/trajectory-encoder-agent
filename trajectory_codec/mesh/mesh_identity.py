"""Exact public mesh identity and final transported-packet acceptance.

Numerical codecs may use canonical uint32 connectivity internally. Public
acceptance compares the original integer dtype and C-order bytes as well as
vertex positions and the exact clock. Imports stay inside operations.
"""

from __future__ import annotations

import hashlib
import json
import math
import time

MAX_VERTICES = 1 << 32
MAX_FRAMES = 4096
DEFAULT_WORK_BYTES = 256 << 20


class MeshSourceError(ValueError):
    """A well-formed final packet exceeds its source distortion ceiling."""


def work_bytes(value):
    if type(value) is not int or not 1 << 20 <= value <= 2**63 - 1:
        raise ValueError(
            'Mesh identity workspace must be an explicit integer in 1 MiB..2**63-1 bytes'
        )
    return value


def faces(value, vertices, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Validate exact source connectivity without converting its dtype."""
    import numpy as np

    work = work_bytes(max_work_bytes)
    if type(vertices) is not int or not 1 <= vertices <= MAX_VERTICES:
        raise ValueError('Expected a bounded original mesh vertex count')
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 2
        or value.shape[1] != 3
        or not len(value)
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize not in (1, 2, 4, 8)
    ):
        raise ValueError('Expected bounded fixed-width integer (faces,3) connectivity')
    if value.nbytes * 4 + (64 << 10) > work:
        raise MemoryError('Original mesh topology validation exceeds workspace')
    if (
        value.min() < 0
        or value.max() >= vertices
        or np.any(value[:, 0] == value[:, 1])
        or np.any(value[:, 0] == value[:, 2])
        or np.any(value[:, 1] == value[:, 2])
    ):
        raise ValueError('Faces must name three distinct original vertices')
    return value


def capture_faces(value, vertices, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Freeze original topology before a codec makes its canonical engine copy."""
    import numpy as np

    original = faces(value, vertices, max_work_bytes=max_work_bytes)
    result = np.array(original, dtype=original.dtype, copy=True, order='C')
    result.flags.writeable = False
    return result


def audit_faces(decoded, original, *, vertices=None, max_work_bytes=DEFAULT_WORK_BYTES):
    """Require the exact original face dtype, shape and C-order bytes."""
    import numpy as np

    work = work_bytes(max_work_bytes)
    if vertices is not None:
        faces(original, vertices, max_work_bytes=work)
        faces(decoded, vertices, max_work_bytes=work)
    if (
        not isinstance(original, np.ndarray)
        or not isinstance(decoded, np.ndarray)
        or original.dtype.kind not in 'iu'
        or decoded.dtype.str != original.dtype.str
        or decoded.shape != original.shape
    ):
        raise ValueError('Decoded mesh changed original topology dtype or shape')
    if (decoded.nbytes + original.nbytes) * 2 + (64 << 10) > work:
        raise MemoryError('Exact topology byte audit exceeds workspace')
    if decoded.tobytes(order='C') != original.tobytes(order='C'):
        raise ValueError('Decoded mesh changed original topology bytes')


def source_identity(X, times, triangles):
    """Hash typed components; identical i4/u4 index bits remain distinct sources."""
    import numpy as np

    digest = hashlib.sha256()
    for name, value in (('positions', X), ('times', times), ('triangles', triangles)):
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError('Mesh source identity requires numerical ndarray components')
        descriptor = json.dumps(
            [name, list(value.shape), value.dtype.str], separators=(',', ':')
        ).encode()
        digest.update(len(descriptor).to_bytes(8, 'little'))
        digest.update(descriptor)
        # Source snapshots are bounded by their public caller. Avoid a dense
        # byte copy for the normal contiguous case.
        if value.flags.c_contiguous:
            raw = memoryview(value).cast('B')
            for first in range(0, len(raw), 1 << 20):
                digest.update(raw[first : first + (1 << 20)])
        else:
            for item in np.nditer(
                value,
                flags=['external_loop', 'buffered'],
                op_flags=['readonly'],
                order='C',
                buffersize=1 << 16,
            ):
                digest.update(item.tobytes())
    return digest.hexdigest()


def audit_record(
    X,
    times,
    triangles,
    epsilon,
    record,
    *,
    max_work_bytes=DEFAULT_WORK_BYTES,
    normal_diagnostics=False,
    audit_counter=None,
):
    """Audit a structural mesh record against exact public source identity."""
    import numpy as np
    from trajectory_codec import api
    from trajectory_codec.mesh import mesh_metrics

    work = work_bytes(max_work_bytes)
    if type(normal_diagnostics) is not bool:
        raise ValueError('normal_diagnostics must be boolean')
    if audit_counter is not None and not callable(audit_counter):
        raise ValueError('audit_counter must be callable or None')
    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.shape[2] != 3
        or X.dtype not in (np.dtype('<f4'), np.dtype('<f8'))
        or not 1 <= X.shape[0] <= MAX_VERTICES
        or not 1 <= X.shape[1] <= MAX_FRAMES
    ):
        raise ValueError('Expected a bounded full-visibility float32/64 XYZ source')
    if (
        not isinstance(times, np.ndarray)
        or times.dtype.str != '<f8'
        or times.shape != (X.shape[1],)
        or not np.isfinite(times).all()
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('Expected the original exact float64 mesh clock')
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    faces(triangles, X.shape[0], max_work_bytes=work)
    positions = getattr(record, 'positions', None)
    clock = getattr(record, 'times', None)
    if (
        not isinstance(positions, np.ndarray)
        or positions.shape != X.shape
        or positions.dtype.str != X.dtype.str
        or not isinstance(clock, np.ndarray)
        or clock.shape != times.shape
        or clock.dtype.str != times.dtype.str
        or clock.tobytes() != times.tobytes()
    ):
        raise ValueError('Decoded mesh changed original position dtype/shape or exact clock')
    if X.nbytes * 4 + triangles.nbytes * 4 + X.shape[0] * X.shape[1] * 16 + (4 << 20) > work:
        raise MemoryError('Full public mesh acceptance exceeds workspace')
    audit_faces(
        getattr(record, 'triangles', None), triangles, vertices=X.shape[0], max_work_bytes=work
    )
    for first in range(0, len(X), 128):
        if (
            not np.isfinite(X[first : first + 128]).all()
            or not np.isfinite(positions[first : first + 128]).all()
        ):
            raise ValueError('Public mesh acceptance requires every finite original observation')
    if audit_counter is not None:
        audit_counter('source_position_audits')
    quality = api.audit(X, positions, np.ones(X.shape[:2], bool), float(epsilon))
    if not quality['passed']:
        raise MeshSourceError('Final transported mesh exceeds the source Euclidean error ceiling')
    normals = None
    if normal_diagnostics:
        if audit_counter is not None:
            audit_counter('normal_diagnostic_audits')
        normals = mesh_metrics.compare_mesh(
            X, positions, triangles, times=times, max_work_bytes=work
        )
    if normals is not None and normals['max_error'] > epsilon:
        raise MeshSourceError('Independent final transported mesh audit exceeded epsilon')
    result = dict(
        full_coverage=True,
        audit_passed=True,
        audit_status='fresh-final-transported-source-audit',
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        epsilon=float(epsilon),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        source_topology_dtype=triangles.dtype.str,
        source_topology_shape=list(triangles.shape),
        raw_coordinate_bytes=int(X.nbytes),
        raw_topology_bytes=int(triangles.nbytes),
        raw_geometry_bytes=int(X.nbytes + times.nbytes + triangles.nbytes),
        visible_samples=int(X.shape[0] * X.shape[1]),
        normal_diagnostics_performed=normal_diagnostics,
        normal_metrics=normals,
    )
    if normals is not None:
        result.update({k: v for k, v in normals.items() if k.startswith('normal_')})
    return result


def finalize(
    blob,
    X,
    times,
    triangles,
    epsilon,
    *,
    binary=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
    normal_diagnostics=False,
    metrics=None,
    audit_counter=None,
):
    """Frame, freshly decode and audit one final public mesh candidate.

    Callers rank/prune complete candidates only after this returns. Partial
    inner-byte lower bounds remain valid lower bounds for these final bytes.
    The codec-owned static dispatcher never imports agent orchestration.
    """
    from trajectory_codec.mesh import mesh_topology_envelope as transport

    work = work_bytes(max_work_bytes)
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 3600
    ):
        raise ValueError('Finite positive bounded finalization wall_seconds required')
    if metrics is not None and not isinstance(metrics, dict):
        raise ValueError('Final mesh metrics must be a dictionary')
    if audit_counter is not None and not callable(audit_counter):
        raise ValueError('audit_counter must be callable or None')
    deadline = time.monotonic() + wall_seconds
    start = time.monotonic()
    final = transport.wrap(blob, triangles, max_work_bytes=work)
    framing_seconds = time.monotonic() - start
    reserve = len(final) + (len(blob) if final is not blob else 0)
    remaining = work - reserve
    if remaining < 1 << 20:
        raise MemoryError('Retained final packet exhausts fresh decoding workspace')
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError('Final mesh framing deadline exhausted')
    start = time.monotonic()
    record = transport.decode_mesh(
        final, binary=binary, max_work_bytes=remaining, wall_seconds=left
    )
    decode_seconds = time.monotonic() - start
    start = time.monotonic()
    accepted = audit_record(
        X,
        times,
        triangles,
        epsilon,
        record,
        max_work_bytes=remaining,
        normal_diagnostics=normal_diagnostics,
        audit_counter=audit_counter,
    )
    if time.monotonic() >= deadline:
        raise TimeoutError('Final mesh acceptance deadline exhausted')
    result = dict(metrics or {})
    result.update(
        accepted,
        complete_bytes=len(final),
        inner_bytes=len(blob),
        topology_identity_bytes=len(final) - len(blob),
        topology_framing_seconds=framing_seconds,
        decode_seconds=decode_seconds,
        audit_seconds=time.monotonic() - start,
    )
    return final, result


def encode_public(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    budget,
    work,
    inputs,
    payload,
    normal_diagnostics=True,
    context=None,
    resolve_binary=None,
):
    """Public acceptance shared by author mesh adapters.

    ``inputs`` is the adapter's bounded source validator and ``payload(clock,
    canonical_faces, payload_work)`` builds its private, unverified packet. The
    result is returned only after ``finalize`` framed, freshly decoded and
    audited it against the original positions, clock and face dtype.

    A request-local ``context`` adds its audit counters and execution delta to
    the metrics. ``resolve_binary`` re-validates the author binary after the
    payload build and before the fresh decode.
    """
    original_faces = capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, canonical_faces, *_ = inputs(X, times, original_faces, epsilon, work)
    payload_work = work - original_faces.nbytes - canonical_faces.nbytes - clock.nbytes
    if payload_work < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts public mesh workspace')
    before = context.snapshot() if context is not None else None
    blob, metrics = payload(clock, canonical_faces, payload_work)
    if resolve_binary is not None:
        binary, _ = resolve_binary(binary)
    left, cpu = budget.remaining()
    blob, metrics = finalize(
        blob,
        X,
        clock,
        original_faces,
        epsilon,
        binary=binary,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
        normal_diagnostics=normal_diagnostics,
        metrics=metrics,
        audit_counter=context.increment if context is not None else None,
    )
    budget.remaining()
    metrics.update(
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + original_faces.nbytes),
        raw_topology_bytes=int(original_faces.nbytes),
    )
    if context is not None:
        metrics.update(execution_counters=context.delta(before))
    metrics.update(total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu)
    return blob, metrics
