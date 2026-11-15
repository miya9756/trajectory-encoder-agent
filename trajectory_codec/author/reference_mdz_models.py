"""Audited shared motion predictors followed by the pinned MDZ residual engine.

Translation/affine and lattice fitting reuse our native affine_field and
control_field helpers. lowrank4 is our fixed randomized low-rank predictor.
The basis profiles are rank-k linear bases stored as integers and rebuilt with
exact integer arithmetic (integer_basis); their precision follows the tolerance.
The rig profiles are fitted rigs stored the same way (integer_rig), alone or
with the linear base fitted to what the rig leaves (layered_base).
These are first-party hybrids, not algorithms attributed to the MDZ paper.
The unchanged mdz_reference adapter supplies authored adaptive MDZ coding of
float32 corrections. Exact seeds and lossless float64 models are serialized and
decoded before corrections are formed; every complete outer packet is freshly
decoded and audited against the original float32 mesh.
"""

from __future__ import annotations

import math
import time

from trajectory_codec.author import reference_mdz as mdz
from trajectory_common.validation import hexadecimal as _hex

# Shared numerical model ownership is independent of the external residual engine.
from trajectory_codec.native.motion_model import (
    fit_model as _fit_model,
    decode_model as _decode_model,
    predict as _predict,
    _compression,
)
from trajectory_codec.native import integer_basis, layered_base
from trajectory_common.budget import DEFAULT_WORK_BYTES

AUTHOR_COMMIT = mdz.AUTHOR_COMMIT
INTEGER_PROFILES = integer_basis.PROFILES + layered_base.PROFILES
PROFILES = ("translation", "affine", "lattice", "lowrank4") + INTEGER_PROFILES

MAX_MODEL_BYTES = 2 << 20
MAX_ARCHIVE_BYTES = mdz.MAX_STREAM_BYTES + (6 << 20)
RESIDUAL_FRACTION = 0.999
RESIDUAL_PROFILE = "adp-full"
MODEL_KIND = "mdz-shared-motion-model"
ARCHIVE_KIND = "mdz-shared-model-reference"


def _decode_any(model, shape, profile, max_work_bytes):
    """Decode either model family; the second value feeds ``_predict_any``."""
    if profile in integer_basis.PROFILES:
        return integer_basis.decode_model(model, shape, profile, max_work_bytes)
    if profile in layered_base.PROFILES:
        return layered_base.decode_model(model, shape, profile, max_work_bytes)
    return _decode_model(model, shape, profile, max_work_bytes)


def _predict_any(profile, arrays, features):
    if profile in integer_basis.PROFILES:
        return integer_basis.predict(arrays, features)
    if profile in layered_base.PROFILES:
        return layered_base.predict(arrays, features)
    return _predict(arrays, features)


def _work(value):
    value = mdz._work(value)
    if value > DEFAULT_WORK_BYTES:
        raise ValueError("Shared MDZ model workspace is capped at 256 MiB")
    return value


def _guard(shape, budget, *, faces=0, packet_bytes=0):
    n, t, _ = mdz._shape(shape)
    # Dense fitting/prediction/correction, nested packet copies, small sketch
    # matrices and the independent exact-normal audit are all charged. There
    # is no pairwise vertex matrix, nor a full displacement-matrix SVD.
    need = (
        n * t * 112 + faces * t * 16 + n * 8 * 64 + t * 8 * 8 * 32 + (32 << 20) + packet_bytes * 4
    )
    if need > budget:
        raise MemoryError("Shared MDZ model/packet/audit workspace exceeds budget")
    return need


def _metadata(shape, profile, epsilon, digest):
    return dict(
        schema=1,
        kind=ARCHIVE_KIND,
        shape=list(shape),
        dtype="<f4",
        full_coverage=True,
        profile=profile,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        epsilon=epsilon,
        residual_profile=RESIDUAL_PROFILE,
        residual_fraction=RESIDUAL_FRACTION,
        residual_epsilon=epsilon * RESIDUAL_FRACTION,
        external_decoder_required=True,
    )


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError("Expected a bounded complete shared-model MDZ archive")
    info, descriptors = container.layout(blob, max_arrays=8, max_rank=3)[:2]
    m = info["metadata"]
    if (
        not isinstance(m, dict)
        or m.get("profile") not in PROFILES
        or _compression(blob) != "none"
        or type(m.get("schema")) is not int
        or m.get("full_coverage") is not True
        or m.get("external_decoder_required") is not True
    ):
        raise ValueError("Unsupported shared-model MDZ archive")
    shape = mdz._shape(m.get("shape"))
    epsilon, digest = m.get("epsilon"), m.get("binary_sha256")
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
        or epsilon * RESIDUAL_FRACTION <= 0
        or not _hex(digest)
        or m != _metadata(shape, m["profile"], epsilon, digest)
    ):
        raise ValueError("Malformed shared-model MDZ method/quality identity")
    if set(descriptors) != {"model", "residual"}:
        raise ValueError("Shared-model MDZ archive must contain only model and residual")
    for name, cap in (("model", MAX_MODEL_BYTES), ("residual", mdz.MAX_STREAM_BYTES + (2 << 20))):
        dims, dtype, length = descriptors[name]
        if len(dims) != 1 or dtype != np.uint8 or not 0 < length <= cap:
            raise ValueError("Shared-model MDZ nested byte descriptor differs")
    if info["uncompressed_payload_bytes"] != info["payload_bytes"]:
        raise ValueError("Shared-model MDZ outer payload must be uncompressed")
    _guard(shape, max_work_bytes, packet_bytes=len(blob))
    arrays, _ = container.unpack(blob, max_bytes=info["payload_bytes"])
    model, residual = arrays["model"].tobytes(), arrays["residual"].tobytes()
    # Inspect the complete existing reference packet before an external process
    # is launched. Its own decoder validates the remaining nested settings,
    # clocks, exact topology, checksums and actual transport bytes.
    inner, _ = container.layout(residual, max_arrays=8, max_rank=3)[:2]
    im = inner["metadata"]
    if (
        not isinstance(im, dict)
        or im.get("kind") != "mdz-mesh-reference"
        or im.get("shape") != list(shape)
        or im.get("profile") != RESIDUAL_PROFILE
        or im.get("epsilon") != m["residual_epsilon"]
        or im.get("author_commit") != AUTHOR_COMMIT
        or im.get("binary_sha256") != digest
    ):
        raise ValueError("Nested MDZ residual identity differs from shared model")
    model_arrays, features = _decode_any(model, shape, m["profile"], max_work_bytes)
    return m, residual, model_arrays, features


def _decode(blob, binary, digest, max_work_bytes, budget, *, source_live_bytes=0):
    import numpy as np
    from trajectory_codec.field import Field

    m, residual, arrays, features = _unpack(blob, max_work_bytes)
    if m["binary_sha256"] != digest:
        raise ValueError("Shared-model MDZ decoder binary differs from archived identity")
    reserve = len(blob) * 3 + MAX_MODEL_BYTES * 4 + source_live_bytes + (4 << 20)
    remaining = max_work_bytes - reserve
    if remaining < 1 << 20:
        raise MemoryError("Shared-model MDZ nested decoder workspace exhausted")
    correction = mdz.decode_archive(
        residual, binary=binary, max_work_bytes=remaining, wall_seconds=budget.remaining()[0]
    )
    shape = tuple(m["shape"])
    if correction.positions.shape != shape or correction.positions.dtype != np.float32:
        raise ValueError("MDZ correction changed source shape/dtype")
    _guard(shape, max_work_bytes, faces=len(correction.triangles), packet_bytes=len(blob))
    predictor = _predict_any(m["profile"], arrays, features)
    result = np.empty(shape, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for first in range(0, shape[0], 128):
            result[first : first + 128] = (
                predictor[first : first + 128]
                + correction.positions[first : first + 128].astype(np.float64)
            ).astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError("Shared model plus MDZ correction is nonfinite")
    if mdz._binary(binary)[1] != digest:
        raise ValueError("Shared-model MDZ binary changed during decoding")
    budget.remaining()
    return Field(result, correction.times, triangles=correction.triangles, metadata=m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    from trajectory_codec.mesh import mesh_topology_envelope as topology_transport

    wrapped = topology_transport.decode_wrapped(
        blob,
        'mdz-shared-model-reference',
        binary=binary,
        max_work_bytes=max_work_bytes,
        wall_seconds=wall_seconds,
    )
    if wrapped is not None:
        return wrapped
    budget = mdz._Budget(wall_seconds)
    binary, digest = mdz._binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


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
    from trajectory_common.reference_encoding import (
        EncodingWork,
        DominatedPayload,
        validate_byte_limit,
    )

    validate_byte_limit(_max_bytes)
    context = _context or EncodingWork((0, 0, 0), 0, max_work_bytes)
    context.increment("payload_builds")
    budget = mdz._Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, _ = mdz._inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError("Unknown frozen shared-model MDZ profile")
    if author_commit != AUTHOR_COMMIT:
        raise ValueError("Expected the pinned MDZ author commit")
    if type(model_storage) is not str or model_storage not in ("legacy", "auto-bitplanes"):
        raise ValueError("Unknown lossless shared-model storage policy")
    epsilon = float(epsilon)
    residual_epsilon = epsilon * RESIDUAL_FRACTION
    if not math.isfinite(residual_epsilon) or residual_epsilon <= 0:
        raise ValueError("Residual epsilon is not representable")
    _guard(list(X.shape), max_work_bytes, faces=len(faces))
    binary, digest = mdz._binary(binary)
    budget.remaining()
    started = time.monotonic()
    # Preserve the historical two-argument fitting call for the default path.
    # Opt-in storage changes only reversible float-word layout; corrections
    # still come from the serialized-and-decoded numerical predictor.
    integer = profile in INTEGER_PROFILES
    if integer:
        # Integer models have one storage; their precision follows epsilon.
        if profile in layered_base.PROFILES:
            # The rig is the same for every profile that stacks on it: fit it once.
            rig = layered_base.rig_of(profile)
            shared = context.base_model(
                rig,
                epsilon,
                X,
                lambda: layered_base.fit_model(X, rig, epsilon, max_work_bytes=max_work_bytes),
            )
            model = layered_base.fit_model(
                X, profile, epsilon, max_work_bytes=max_work_bytes, rig_model=shared
            )
        else:
            model = integer_basis.fit_model(X, profile, epsilon, max_work_bytes=max_work_bytes)
    elif model_storage == "legacy":
        model = _fit_model(X, profile)
    else:
        model = _fit_model(X, profile, storage=model_storage, max_work_bytes=max_work_bytes)
    context.check_bound(len(model), _max_bytes, 'shared model bytes')
    arrays, features = _decode_any(model, X.shape, profile, max_work_bytes)
    model_identity = container.packet_info(model)["metadata"]
    model_layout = (
        "integer-zstd"
        if integer
        else model_identity.get("lossless_layout", {}).get("name", "legacy")
    )
    predictor = _predict_any(profile, arrays, features)
    residual = np.empty(X.shape, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for first in range(0, len(X), 128):
            residual[first : first + 128] = (
                X[first : first + 128].astype(np.float64) - predictor[first : first + 128]
            ).astype(np.float32)
    if not np.all(np.isfinite(residual)):
        raise ValueError("Shared-model float32 correction is nonfinite")
    if profile in layered_base.PROFILES:
        bone_count, basis_count = layered_base.counts(arrays)
    else:
        bone_count, basis_count = 0, int(arrays["curves"].shape[0])
    del predictor, arrays, features
    model_seconds = time.monotonic() - started
    # Original X and model bytes remain live while the unchanged reference
    # payload builder owns its correction input; only the final complete source
    # packet is freshly decoded and independently accepted by the public call.
    inner_budget = max_work_bytes - X.nbytes - len(model) * 4 - (8 << 20)
    if inner_budget < 1 << 20:
        raise MemoryError("Shared-model MDZ encoder workspace exhausted")
    try:
        inner, inner_metrics = mdz._encode_payload(
            residual,
            clock,
            faces,
            residual_epsilon,
            binary=binary,
            profile=RESIDUAL_PROFILE,
            author_commit=AUTHOR_COMMIT,
            max_work_bytes=inner_budget,
            wall_seconds=budget.remaining()[0],
            _context=context,
            _max_bytes=None if _max_bytes is None else _max_bytes - len(model),
        )
    except DominatedPayload as stopped:
        raise stopped.prepend(len(model), 'shared model') from None
    del residual
    m = _metadata(X.shape, profile, epsilon, digest)
    _guard(
        list(X.shape),
        max_work_bytes,
        faces=len(faces),
        packet_bytes=len(model) + len(inner) + (1 << 20),
    )
    blob = container.pack(
        dict(model=np.frombuffer(model, np.uint8), residual=np.frombuffer(inner, np.uint8)),
        m,
        compression="none",
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError("Complete shared-model MDZ archive exceeds its cap")
    encode_seconds = time.monotonic() - started
    metrics = dict(
        method="Our shared " + profile + " predictor + authored MDZ residual engine",
        profile=profile,
        layout="shared-motion+planes-tn",
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        complete_bytes=len(blob),
        model_bytes=len(model),
        model_storage_requested=model_storage,
        model_storage=model_layout,
        model_schema=model_identity["schema"],
        residual_geometry_bytes=len(inner),
        outer_header_bytes=len(blob) - len(model) - len(inner),
        author_stream_bytes=inner_metrics["author_stream_bytes"],
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        full_coverage=True,
        audit_passed=False,
        audit_status="unverified-payload",
        epsilon=epsilon,
        max_error=None,
        rms_error=None,
        encode_seconds=encode_seconds,
        decode_seconds=0.0,
        audit_seconds=0.0,
        model_fit_seconds=model_seconds,
        normal_metrics=None,
        normal_diagnostics_performed=False,
        options=dict(
            residual_profile=RESIDUAL_PROFILE,
            residual_epsilon=residual_epsilon,
            residual_fraction=RESIDUAL_FRACTION,
            basis_count=basis_count,
            bone_count=bone_count,
            coefficient_storage="quantized-i4-zstd" if integer else "lossless-f64-zstd",
            seed_storage="per-frame-centre-f32-zstd" if integer else "lossless-f32-zstd",
            model_storage_requested=model_storage,
            model_byte_layout=model_layout,
        ),
        residual_audit_max_error=None,
        residual_audit_rms_error=None,
        residual_audit_status="deferred-to-complete-source-packet",
        inner_metrics=inner_metrics,
        predictor_origin=(
            "Our integer rig (integer_rig, layered_base)"
            if bone_count
            else "Our integer principal-component base (integer_basis)"
        )
        if integer
        else "Native affine_field/control_field least-squares helpers; our fixed randomized lowrank4 sketch",
        residual_engine="Pinned unchanged MDZ author core via the existing self-contained transport",
        byte_scope="Complete lossless shared model, complete MDZ correction packet, all settings, exact times/topology and outer header",
        error_scope="Every original float32 XYZ sample after decoded predictor plus correction and source-dtype cast; explicit failure on audit excess",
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
    """Accept only after fresh complete reconstruction against original XYZ."""
    from trajectory_codec.mesh import mesh_identity
    from trajectory_common.reference_encoding import EncodingWork, boolean

    boolean(normal_diagnostics, 'normal_diagnostics')
    budget = mdz._Budget(wall_seconds)
    work = _work(max_work_bytes)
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
