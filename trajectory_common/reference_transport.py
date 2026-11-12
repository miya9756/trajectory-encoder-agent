"""Shared bounded mesh framing and independent full-source audit mechanics.

Codec-specific metadata validators and native stream checks stay in adapters.
No numerical library is imported until a framing/audit operation is invoked.
"""

from __future__ import annotations
import json
import math
import time
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime
from trajectory_common.validation import hexadecimal

MAX_STREAM_BYTES = 32 << 20
_shape = ReferenceRuntime(ReferencePolicy('Reference')).shape


def row_permutation(value, rows, error):
    """Require a stored little-endian int32 permutation naming each row exactly once."""
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.dtype('<i4')
        or value.shape != (rows,)
        or not np.array_equal(np.sort(value), np.arange(rows))
    ):
        raise ValueError(error)
    return value


def mesh_identity(arrays, vertices, *, label='Reference', strict_metadata=False, max_faces=16384):
    """Decode lossless topology and check the exact clock after outer preflight."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh import mesh_archive

    topology = arrays['topology'].tobytes()
    info, descriptors = mesh_archive._layout(topology)
    metadata = info['metadata']
    valid = (
        (metadata == dict(schema=1, vertices=vertices))
        if strict_metadata
        else (
            isinstance(metadata, dict)
            and metadata.get('schema') == 1
            and metadata.get('vertices') == vertices
        )
    )
    if not valid or set(descriptors) != {'triangles'}:
        raise ValueError('Malformed exact ' + label + ' mesh topology')
    shape, dtype, length = descriptors['triangles']
    if (
        len(shape) != 2
        or shape[1] != 3
        or not 1 <= shape[0] <= max_faces
        or dtype != np.dtype('<u4')
    ):
        raise ValueError('Malformed exact ' + label + ' triangle identity')
    faces = container.unpack(topology, max_bytes=length)[0]['triangles']
    if (
        faces.max() >= vertices
        or np.any(faces[:, 0] == faces[:, 1])
        or np.any(faces[:, 1] == faces[:, 2])
        or np.any(faces[:, 0] == faces[:, 2])
    ):
        raise ValueError(label + ' archive changed original triangle index domain')
    clock = arrays['times']
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError('Malformed exact ' + label + ' timestamps')
    return faces


def unpack_mesh_reference(blob, max_work_bytes, *, kind, method, profiles, validate):
    """Shared non-numerical geometry framing for PFPL and SPERR references."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh import mesh_archive

    if not isinstance(blob, bytes) or len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Expected a bounded complete reference geometry archive")
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + header_size])
    m = info["metadata"]
    if (
        header.get("compression") != "none"
        or not isinstance(m, dict)
        or type(m.get("schema")) is not int
        or m.get("schema") != 1
        or m.get("kind") != kind
        or m.get("method") != method
        or m.get("dtype") != "<f4"
        or m.get("full_coverage") is not True
        or not isinstance(m.get("profile"), str)
        or m["profile"] not in profiles
        or m.get("external_decoder_required") is not True
        or m.get("topology") != "lossless-original-vertex-indices"
    ):
        raise ValueError("Unsupported reference method/profile archive")
    n, t, _ = _shape(m.get("shape"))
    if (
        not hexadecimal(m.get("binary_sha256"), 64)
        or not hexadecimal(m.get("author_commit"), 40)
        or isinstance(m.get("epsilon"), bool)
        or not isinstance(m.get("epsilon"), (int, float))
        or not math.isfinite(m["epsilon"])
        or m["epsilon"] <= 0
        or m.get("scalar_tolerance") != math.nextafter(m["epsilon"] / math.sqrt(3), 0.0)
    ):
        raise ValueError("Malformed reference method/quality identity")
    validate(m)
    expected = {"topology", "times", "stream0", "stream1", "stream2"}
    if set(descriptors) != expected or descriptors["times"] != ((t,), np.dtype("<f8"), t * 8):
        raise ValueError("Reference archive descriptors changed source identity")
    for name in expected - {"times"}:
        shape, dtype, length = descriptors[name]
        if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError("Reference native streams must be bounded byte vectors")
    raw = info["uncompressed_payload_bytes"]
    if (
        raw != info["payload_bytes"]
        or raw > MAX_STREAM_BYTES + (1 << 20)
        or n * t * 3 * 4 * 4 + raw * 4 + (16 << 20) > max_work_bytes
    ):
        raise MemoryError("Reference archive/output workspace exceeds budget")
    arrays, metadata = container.unpack(blob, max_bytes=raw)
    faces = mesh_identity(arrays, n)
    return arrays, metadata, faces


def pack_mesh_reference(
    X, clock, faces, arrays, metadata, total, own, started, digest, max_work_bytes, budget
):
    """Construct a private unverified payload; public acceptance stays separate."""
    import numpy as np
    from trajectory_codec import container

    topology = container.pack(
        {'triangles': faces}, dict(schema=1, vertices=len(X)), compression='zstd'
    )
    if own + (total + len(topology) + clock.nbytes) * 4 > max_work_bytes:
        raise MemoryError('Complete reference archive serialization exceeds workspace')
    arrays.update(times=clock, topology=np.frombuffer(topology, np.uint8))
    blob = container.pack(arrays, metadata, compression='none')
    if len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise MemoryError('Complete reference archive exceeds byte cap')
    metrics = dict(
        method=metadata['method'],
        profile=metadata['profile'],
        layout=metadata['layout'],
        author_commit=metadata['author_commit'],
        binary_sha256=digest,
        complete_bytes=len(blob),
        author_stream_bytes=total,
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        full_coverage=True,
        audit_passed=False,
        audit_status='unverified-private-payload',
        epsilon=metadata['epsilon'],
        max_error=None,
        rms_error=None,
        encode_seconds=time.monotonic() - started,
        decode_seconds=0.0,
        audit_seconds=0.0,
        normal_metrics=None,
        scalar_error_scope='per-coordinate epsilon/sqrt(3) rounded down, plus mandatory fresh float32 Euclidean audit',
        error_scope='all original float32 vertex samples at original times',
        byte_scope='complete native author streams, exact float64 times, original static faces and all method metadata',
        prediction_context='whole scalar planes; original vertex order; layout/profile frozen on calibration',
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    budget.remaining()
    return blob, metrics


def finish_mesh_reference(
    X,
    clock,
    faces,
    arrays,
    metadata,
    total,
    own,
    started,
    binary,
    digest,
    max_work_bytes,
    budget,
    decode,
):
    """Legacy complete canonical acceptance, retained for adapter compatibility."""
    import numpy as np
    from trajectory_codec import api
    from trajectory_codec.mesh import mesh_metrics

    blob, metrics = pack_mesh_reference(
        X, clock, faces, arrays, metadata, total, own, started, digest, max_work_bytes, budget
    )
    started = time.monotonic()
    restored = decode(blob, binary, digest, max_work_bytes, budget)
    decoded = time.monotonic() - started
    started = time.monotonic()
    if (
        restored.positions.dtype != X.dtype
        or restored.positions.shape != X.shape
        or not np.array_equal(restored.times, clock)
        or not np.array_equal(restored.triangles, faces)
    ):
        raise ValueError('Reference archive changed mesh/source identities')
    epsilon = metadata['epsilon']
    quality = api.audit(X, restored.positions, np.ones(X.shape[:2], bool), epsilon)
    if not quality['passed']:
        raise ValueError(f"Fresh Euclidean error {quality['max_error']} exceeds epsilon {epsilon}")
    normals = mesh_metrics.compare_mesh(
        X, restored.positions, faces, times=clock, max_work_bytes=max_work_bytes
    )
    if normals['max_error'] > epsilon:
        raise ValueError('Independent reference mesh audit failed')
    metrics.update(
        audit_passed=True,
        audit_status='fresh-complete-source-audit',
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        decode_seconds=decoded,
        audit_seconds=time.monotonic() - started,
        normal_metrics=normals,
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    metrics.update({k: v for k, v in normals.items() if k.startswith('normal_')})
    budget.remaining()
    return blob, metrics
