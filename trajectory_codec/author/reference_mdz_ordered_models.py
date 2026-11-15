"""Fixed Morton ordering + one of our predictors + the authored MDZ engine.

MDZ prediction/quantization/entropy coding are the unchanged author algorithms
(Zhao et al., ICDE 2022). Morton ordering and the fitted predictor (the lattice,
or an exact integer base of ``reference_mdz_models``) are our existing field
wrappers, not contributions attributed to MDZ. The complete packet transmits
one permutation and the complete predictor/MDZ packet of the reordered mesh.

A profile is ``morton-`` followed by the predictor's profile. ``morton-lattice``
is the original member and its bytes are unchanged; the integer bases were
added so that every order can meet every base.
"""

from __future__ import annotations
import json, math, time
from trajectory_codec.author import reference_mdz_models as model
from trajectory_codec.author import reference_mdz as mdz
from trajectory_codec.author.reference_mdz_ordered import _permutation
from trajectory_common.validation import hexadecimal as _hex

AUTHOR_COMMIT = mdz.AUTHOR_COMMIT
PROFILES = ("morton-lattice",) + tuple("morton-" + name for name in model.INTEGER_PROFILES)
DEFAULT_WORK_BYTES = model.DEFAULT_WORK_BYTES
MAX_ARCHIVE_BYTES = model.MAX_ARCHIVE_BYTES + (1 << 20)
KIND = "mdz-ordered-shared-model-reference"


def _metadata(shape, epsilon, digest, profile="morton-lattice"):
    return dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype="<f4",
        profile=profile,
        ordering_mode="morton",
        inner_profile=profile[len("morton-") :],
        residual_profile="adp-full",
        full_coverage=True,
        external_decoder_required=True,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        epsilon=epsilon,
        permutation_direction="stored-row-to-original-vertex",
    )


def _nested_budget(shape, budget, packet_bytes=0, source_live_bytes=0):
    n, t, _ = mdz._shape(list(shape))
    # Original encoder input (when live), one extra reordered output, bounded
    # framing/copy buffers and permutation bookkeeping sit outside model work.
    reserve = source_live_bytes + n * t * 3 * 4 + packet_bytes * 3 + n * 64 + (4 << 20)
    remaining = budget - reserve
    if remaining < 1 << 20:
        raise MemoryError("Morton/lattice wrapper exhausted its nested workspace")
    return remaining


def _unpack(blob, max_work_bytes, source_live_bytes=0):
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError("Expected a bounded complete Morton/lattice MDZ archive")
    info, descriptors = container.layout(blob, max_arrays=8, max_rank=3)[:2]
    _, size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    m = info["metadata"]
    if not isinstance(m, dict) or type(m.get("schema")) is not int:
        raise ValueError("Malformed Morton/lattice wrapper identity")
    shape = mdz._shape(m.get("shape"))
    n = shape[0]
    epsilon, digest = m.get("epsilon"), m.get("binary_sha256")
    if (
        header.get("compression") != "none"
        or isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
        or not _hex(digest)
        or m.get("profile") not in PROFILES
        or m != _metadata(shape, epsilon, digest, m["profile"])
    ):
        raise ValueError("Unsupported Morton/lattice method/quality identity")
    if set(descriptors) != {"permutation", "inner"} or descriptors["permutation"] != (
        (n,),
        np.dtype("<i4"),
        n * 4,
    ):
        raise ValueError("Malformed Morton/lattice permutation descriptors")
    dims, dtype, length = descriptors["inner"]
    if len(dims) != 1 or dtype != np.uint8 or not 0 < length <= model.MAX_ARCHIVE_BYTES:
        raise ValueError("Malformed bounded lattice/MDZ inner archive")
    raw = info["uncompressed_payload_bytes"]
    if raw != info["payload_bytes"] or raw > MAX_ARCHIVE_BYTES:
        raise ValueError("Morton/lattice wrapper payload must be uncompressed and bounded")
    nested = _nested_budget(shape, max_work_bytes, len(blob), source_live_bytes)
    arrays, _ = container.unpack(blob, max_bytes=raw)
    order = _permutation(arrays["permutation"], n)
    inner = arrays["inner"].tobytes()
    im, _, _, _ = model._unpack(inner, nested)
    if (
        im["shape"] != list(shape)
        or im["profile"] != m["inner_profile"]
        or im["epsilon"] != epsilon
        or im["author_commit"] != AUTHOR_COMMIT
        or im["binary_sha256"] != digest
        or im["residual_profile"] != "adp-full"
    ):
        raise ValueError("Morton/lattice inner identity differs from wrapper")
    return order, inner, m, nested


def _decode(blob, binary, digest, max_work_bytes, budget, *, source_live_bytes=0):
    import numpy as np
    from trajectory_codec.field import Field

    order, inner, m, nested = _unpack(blob, max_work_bytes, source_live_bytes)
    if digest != m["binary_sha256"]:
        raise ValueError("Morton/lattice decoder binary differs from archived identity")
    # Nested budget already reserves all wrapper/source-live allocations.
    decoded = model._decode(inner, binary, digest, nested, budget)
    positions = np.empty_like(decoded.positions)
    positions[order] = decoded.positions
    faces = np.ascontiguousarray(order[decoded.triangles], dtype="<u4")
    budget.remaining()
    return Field(positions, decoded.times.copy(), triangles=faces, metadata=m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    from trajectory_codec.mesh import mesh_topology_envelope as topology_transport

    wrapped = topology_transport.decode_wrapped(
        blob,
        'mdz-ordered-shared-model-reference',
        binary=binary,
        max_work_bytes=max_work_bytes,
        wall_seconds=wall_seconds,
    )
    if wrapped is not None:
        return wrapped
    budget = mdz._Budget(wall_seconds)
    binary, digest = mdz._binary(binary)
    return _decode(blob, binary, digest, model._work(max_work_bytes), budget)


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
    model_storage="legacy",
    _context=None,
    _max_bytes=None,
):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native import ordering
    from trajectory_common.reference_encoding import (
        EncodingWork,
        DominatedPayload,
        validate_byte_limit,
    )

    validate_byte_limit(_max_bytes)
    budget = mdz._Budget(wall_seconds)
    max_work_bytes = model._work(max_work_bytes)
    context = _context or EncodingWork((0, 0, 0), 0, max_work_bytes)
    context.increment("payload_builds")
    clock, faces, own = mdz._inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES or author_commit != AUTHOR_COMMIT:
        raise ValueError("Expected fixed morton-lattice profile and pinned MDZ author commit")
    inner_profile = profile[len("morton-") :]
    if type(model_storage) is not str or model_storage not in ("legacy", "auto-bitplanes"):
        raise ValueError("Unknown lossless shared-model storage policy")
    binary, digest = mdz._binary(binary)
    n, t, _ = X.shape
    reserve = (
        X.nbytes
        + ordering.workspace_bound(X.shape)
        + n * t * 2
        + n * 64
        + faces.nbytes * 3
        + (4 << 20)
    )
    nested = max_work_bytes - reserve
    if own + reserve > max_work_bytes or nested < 1 << 20:
        raise MemoryError("Morton/lattice source/order/audit workspace exceeds budget")
    model._guard(list(X.shape), nested, faces=len(faces))
    started = time.monotonic()
    # Morton keys must come from the original field, not its zero initial residual.
    order, stats, ordered_x, ordered_faces = context.ordered(
        X, clock, faces, "morton", max_work_bytes
    )
    ordering_seconds = time.monotonic() - started
    context.check_bound(order.nbytes, _max_bytes, 'joint permutation bytes')
    wall, cpu = budget.remaining()
    model_options = {} if model_storage == "legacy" else dict(model_storage=model_storage)
    try:
        inner, inner_metrics = model._encode_payload(
            ordered_x,
            clock,
            ordered_faces,
            float(epsilon),
            binary=binary,
            profile=inner_profile,
            author_commit=author_commit,
            max_work_bytes=nested,
            wall_seconds=min(wall, cpu),
            _context=context,
            _max_bytes=None if _max_bytes is None else _max_bytes - order.nbytes,
            **model_options,
        )
    except DominatedPayload as stopped:
        raise stopped.prepend(order.nbytes, 'joint permutation') from None
    budget.remaining()
    metadata = _metadata(X.shape, float(epsilon), digest, profile)
    blob = container.pack(
        dict(permutation=order, inner=np.frombuffer(inner, np.uint8)), metadata, compression="none"
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError("Complete Morton/lattice archive exceeds its cap")
    encode_seconds = time.monotonic() - started
    metrics = dict(
        method="Our Morton + %s composition with authored MDZ residual engine" % inner_profile,
        profile=profile,
        layout="morton+shared-%s+planes-tn" % inner_profile,
        author_commit=author_commit,
        binary_sha256=digest,
        complete_bytes=len(blob),
        inner_complete_bytes=len(inner),
        model_storage_requested=model_storage,
        model_storage=inner_metrics.get("model_storage", "legacy"),
        model_schema=inner_metrics.get("model_schema", 1),
        permutation_bytes=order.nbytes,
        outer_header_bytes=len(blob) - len(inner) - order.nbytes,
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
        ordering=stats,
        inner_metrics=inner_metrics,
        options=dict(
            ordering_mode="morton",
            inner_profile=inner_profile,
            residual_profile="adp-full",
            model_storage_requested=model_storage,
            model_byte_layout=inner_metrics.get("model_storage", "legacy"),
        ),
        byte_scope="Complete lattice/MDZ archive, one exact int32 permutation and all outer framing; exact times/topology reside in the inner archive",
        prediction_context="Morton keys from original X; lattice fits X[permutation]; final positions and faces restore original IDs",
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
    model_storage="legacy",
    normal_diagnostics=True,
    topology_storage='legacy',
    _context=None,
):
    """Accept only after a complete fresh decode in the original vertex domain."""
    from trajectory_codec.mesh import mesh_identity
    from trajectory_common.reference_encoding import EncodingWork, boolean

    boolean(normal_diagnostics, 'normal_diagnostics')
    budget = mdz._Budget(wall_seconds)
    work = model._work(max_work_bytes)
    context = _context or EncodingWork((0, 0, 0), 0, work, topology_storage=topology_storage)

    def payload(clock, faces, payload_work):
        return _encode_payload(
            X,
            clock,
            faces,
            epsilon,
            binary=binary,
            profile=profile,
            author_commit=author_commit,
            max_work_bytes=payload_work,
            wall_seconds=budget.remaining()[0],
            model_storage=model_storage,
            _context=context,
        )

    return mesh_identity.encode_public(
        X,
        times,
        triangles,
        epsilon,
        binary=binary,
        budget=budget,
        work=work,
        inputs=mdz._inputs,
        payload=payload,
        normal_diagnostics=normal_diagnostics,
        context=context,
        resolve_binary=mdz._binary,
    )
