"""Our lossless vertex ordering around the pinned authored MDZ compressor.

MDZ prediction, quantization and entropy coding are the official algorithms
(Zhao et al., ICDE 2022), through mdz_reference's self-contained transport.
Morton/motion ordering is our existing native heuristic; neither changes MDZ's
numerical core. One permutation preserves every original vertex and face ID.
"""

from __future__ import annotations
import json, math, time
from trajectory_codec import reference_mdz as base

AUTHOR_COMMIT = base.AUTHOR_COMMIT
PROFILES = ("morton", "motion")
DEFAULT_WORK_BYTES = base.DEFAULT_WORK_BYTES
MAX_ARCHIVE_BYTES = base.MAX_STREAM_BYTES + (4 << 20)
KIND = "mdz-ordered-mesh-reference"


def _permutation(value, n):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.dtype("<i4")
        or value.shape != (n,)
        or not np.array_equal(np.sort(value), np.arange(n))
    ):
        raise ValueError("Ordered MDZ permutation must name each original vertex exactly once")
    return value


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive

    if not isinstance(blob, bytes) or len(blob) > MAX_ARCHIVE_BYTES:
        raise ValueError("Expected a bounded complete ordered MDZ archive")
    info, descriptors = mesh_archive._layout(blob)
    _, size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    m = info["metadata"]
    if (
        header.get("compression") != "none"
        or not isinstance(m, dict)
        or m.get("schema") != 1
        or m.get("kind") != KIND
        or m.get("dtype") != "<f4"
        or m.get("full_coverage") is not True
        or m.get("profile") not in PROFILES
        or m.get("inner_profile") != "adp-full"
        or m.get("author_commit") != AUTHOR_COMMIT
        or m.get("permutation_direction") != "stored-row-to-original-vertex"
        or not isinstance(m.get("binary_sha256"), str)
        or len(m["binary_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in m["binary_sha256"])
        or isinstance(m.get("epsilon"), bool)
        or not isinstance(m.get("epsilon"), (int, float))
        or not math.isfinite(m["epsilon"])
        or m["epsilon"] <= 0
    ):
        raise ValueError("Unsupported ordered MDZ identity/settings")
    n, t, _ = base._shape(m.get("shape"))
    if set(descriptors) != {"permutation", "inner"} or descriptors["permutation"] != (
        (n,),
        np.dtype("<i4"),
        n * 4,
    ):
        raise ValueError("Malformed ordered MDZ array descriptors")
    shape, dtype, length = descriptors["inner"]
    if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= base.MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Malformed bounded inner MDZ archive")
    raw = info["uncompressed_payload_bytes"]
    if (
        raw != info["payload_bytes"]
        or raw > MAX_ARCHIVE_BYTES
        or n * t * 3 * 4 * 6 + raw * 5 + (20 << 20) > max_work_bytes
    ):
        raise MemoryError("Ordered MDZ decode workspace exceeds budget")
    arrays, _ = container.unpack(blob, max_bytes=raw)
    order = _permutation(arrays["permutation"], n)
    inner = arrays["inner"].tobytes()
    _, im, _, _ = base._unpack(inner, max_work_bytes)
    if (
        im["shape"] != m["shape"]
        or im["binary_sha256"] != m["binary_sha256"]
        or im["author_commit"] != m["author_commit"]
        or im["epsilon"] != m["epsilon"]
        or im["profile"] != m["inner_profile"]
    ):
        raise ValueError("Ordered MDZ inner identity differs from its wrapper")
    return order, inner, m


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    order, inner, m = _unpack(blob, max_work_bytes)
    if digest != m["binary_sha256"]:
        raise ValueError("Ordered MDZ decoder binary differs from archived identity")
    decoded = base._decode(inner, binary, digest, max_work_bytes, budget)
    result = np.empty_like(decoded.positions)
    result[order] = decoded.positions
    faces = np.ascontiguousarray(order[decoded.triangles], dtype="<u4")
    budget.remaining()
    return MeshRecord(result, decoded.times.copy(), faces, m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    from trajectory_codec import container, mesh_topology_envelope as topology_transport

    metadata = container.packet_info(blob)['metadata']
    if isinstance(metadata, dict) and metadata.get('kind') == topology_transport.KIND:
        return topology_transport.decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=('mdz-ordered-mesh-reference',),
        )
    budget = base._Budget(wall_seconds)
    binary, digest = base._binary(binary)
    return _decode(blob, binary, digest, base._work(max_work_bytes), budget)


def _encode_payload(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
    _context=None,
    _max_bytes=None,
):
    import numpy as np
    from trajectory_codec import container, ordering
    from trajectory_common.reference_encoding import (
        EncodingWork,
        DominatedPayload,
        validate_byte_limit,
    )

    validate_byte_limit(_max_bytes)
    budget = base._Budget(wall_seconds)
    max_work_bytes = base._work(max_work_bytes)
    context = _context or EncodingWork((0, 0, 0), 0, max_work_bytes)
    context.increment("payload_builds")
    clock, faces, own = base._inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES or author_commit != AUTHOR_COMMIT:
        raise ValueError("Expected a frozen ordering profile and pinned MDZ author commit")
    binary, digest = base._binary(binary)
    n, t, _ = X.shape
    need = (
        own
        + X.nbytes * 3
        + faces.nbytes * 4
        + n * t * 2
        + n * 32
        + ordering.workspace_bound(X.shape)
    )
    if need > max_work_bytes:
        raise MemoryError("Ordered MDZ input/order/audit copies exceed workspace budget")
    started = time.monotonic()
    order, order_stats, ordered_x, ordered_faces = context.ordered(
        X, clock, faces, profile, max_work_bytes
    )
    ordering_seconds = time.monotonic() - started
    context.check_bound(order.nbytes, _max_bytes, 'ordered permutation bytes')
    wall, cpu = budget.remaining()
    try:
        inner, inner_metrics = base._encode_payload(
            ordered_x,
            clock,
            ordered_faces,
            float(epsilon),
            binary=binary,
            profile="adp-full",
            author_commit=author_commit,
            max_work_bytes=max_work_bytes,
            wall_seconds=min(wall, cpu),
            _context=context,
            _max_bytes=None if _max_bytes is None else _max_bytes - order.nbytes,
        )
    except DominatedPayload as stopped:
        raise stopped.prepend(order.nbytes, 'ordered permutation') from None
    budget.remaining()
    metadata = dict(
        schema=1,
        kind=KIND,
        dtype="<f4",
        shape=list(X.shape),
        profile=profile,
        inner_profile="adp-full",
        full_coverage=True,
        author_commit=author_commit,
        binary_sha256=digest,
        epsilon=float(epsilon),
        permutation_direction="stored-row-to-original-vertex",
        method="Native vertex ordering + authored MDZ with self-contained transport",
    )
    blob = container.pack(
        dict(permutation=order, inner=np.frombuffer(inner, np.uint8)), metadata, compression="none"
    )
    encode_seconds = time.monotonic() - started
    metrics = dict(
        method=metadata["method"],
        profile=profile,
        author_commit=author_commit,
        binary_sha256=digest,
        complete_bytes=len(blob),
        inner_complete_bytes=len(inner),
        permutation_bytes=order.nbytes,
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(n * t),
        full_coverage=True,
        audit_passed=False,
        audit_status="unverified-payload",
        epsilon=float(epsilon),
        max_error=None,
        rms_error=None,
        ordering_seconds=ordering_seconds,
        encode_seconds=encode_seconds,
        decode_seconds=0.0,
        audit_seconds=0.0,
        normal_metrics=None,
        normal_diagnostics_performed=False,
        ordering=order_stats,
        inner_metrics=inner_metrics,
        options=dict(inner_profile="adp-full", ordering_mode=profile),
        byte_scope="Complete inner MDZ geometry archive plus one exact int32 permutation and wrapper metadata",
        prediction_context="Whole scalar fields after native Morton/motion vertex ordering; original IDs restored",
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    return blob, metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
    normal_diagnostics=True,
    _context=None,
):
    """Return only a freshly decoded, original-order source-audited packet."""
    from trajectory_common.reference_encoding import EncodingWork, boolean

    boolean(normal_diagnostics, 'normal_diagnostics')
    budget = base._Budget(wall_seconds)
    work = base._work(max_work_bytes)
    from trajectory_codec import mesh_identity

    original_faces = mesh_identity.capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, canonical_faces, *_ = base._inputs(X, times, original_faces, epsilon, work)
    payload_work = work - original_faces.nbytes - canonical_faces.nbytes - clock.nbytes
    if payload_work < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts public mesh workspace')
    context = _context or EncodingWork((0, 0, 0), 0, work)
    before = context.snapshot()
    blob, metrics = _encode_payload(
        X,
        clock,
        canonical_faces,
        epsilon,
        binary=binary,
        profile=profile,
        author_commit=author_commit,
        max_work_bytes=payload_work,
        wall_seconds=budget.remaining()[0],
        _context=context,
    )
    binary, digest = base._binary(binary)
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
        normal_diagnostics=normal_diagnostics,
        metrics=metrics,
        audit_counter=context.increment,
    )
    budget.remaining()
    metrics.update(
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + original_faces.nbytes),
        raw_topology_bytes=int(original_faces.nbytes),
        execution_counters=context.delta(before),
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    return blob, metrics
