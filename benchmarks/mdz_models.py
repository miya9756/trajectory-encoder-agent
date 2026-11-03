"""Audited shared motion predictors followed by the pinned MDZ residual engine.

Translation/affine and lattice fitting reuse our native affine_field and
control_field helpers. lowrank4 is our fixed randomized low-rank predictor.
These are first-party hybrids, not algorithms attributed to the MDZ paper.
The unchanged mdz_reference adapter supplies authored adaptive MDZ coding of
float32 corrections. Exact seeds and lossless float64 models are serialized and
decoded before corrections are formed; every complete outer packet is freshly
decoded and audited against the original float32 mesh.
"""
from __future__ import annotations

import json
import math
import time

from benchmarks import mdz_reference as mdz

AUTHOR_COMMIT = mdz.AUTHOR_COMMIT
PROFILES = ("translation", "affine", "lattice", "lowrank4")
DEFAULT_WORK_BYTES = 256 << 20
MAX_MODEL_BYTES = 2 << 20
MAX_ARCHIVE_BYTES = mdz.MAX_STREAM_BYTES + (6 << 20)
RESIDUAL_FRACTION = .999
RESIDUAL_PROFILE = "adp-full"
MODEL_KIND = "mdz-shared-motion-model"
ARCHIVE_KIND = "mdz-shared-model-reference"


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
    need = (n * t * 112 + faces * t * 16 + n * 8 * 64
            + t * 8 * 8 * 32 + (32 << 20) + packet_bytes * 4)
    if need > budget:
        raise MemoryError("Shared MDZ model/packet/audit workspace exceeds budget")
    return need


def _compression(blob):
    from trajectory_codec import container
    _, size, _ = container.PREFIX.unpack_from(blob)
    return json.loads(blob[container.PREFIX.size:container.PREFIX.size + size])["compression"]


def _model_metadata(shape, profile, count, axes):
    m = dict(schema=1, kind=MODEL_KIND, shape=list(shape), profile=profile,
             seed_dtype="<f4", coefficient_dtype="<f8", basis_count=count,
             storage="lossless-zstd", first_curve_frame_zero=True)
    if profile == "lowrank4":
        m.update(rank=min(4, shape[0], 3 * shape[1]),
                 sketch_width=min(8, shape[0], 3 * shape[1]),
                 power_passes=2, rng_seed=0)
    else:
        m.update(active_axes=axes, rcond=1e-8,
                 normalization="bbox-corners" if profile == "lattice" else "maximum-abs-centered")
    return m


def _lowrank_curves(X, seed):
    import numpy as np
    from threadpoolctl import threadpool_limits
    n, t, _ = X.shape
    width, rank = min(8, n, 3 * t), min(4, n, 3 * t)
    displacement = (X.astype(np.float64) - seed[:, None, :]).reshape(n, 3 * t)
    with threadpool_limits(limits=1):
        omega = np.random.default_rng(0).standard_normal((3 * t, width))
        q, _ = np.linalg.qr(displacement @ omega, mode="reduced")
        for _ in range(2):
            q, _ = np.linalg.qr(displacement @ (displacement.T @ q), mode="reduced")
        # Only the <=8-row projected matrix is passed to SVD.
        u, singular, vt = np.linalg.svd(q.T @ displacement, full_matrices=False)
        weights = (q @ u[:, :rank]) * singular[:rank]
    return weights, vt[:rank].reshape(rank, t, 3)


def _fit_model(X, profile):
    import numpy as np
    from trajectory_codec import affine_field, container, control_field
    seed = np.ascontiguousarray(X[:, 0, :], dtype="<f4")
    decoded_seed = seed.astype(np.float64)
    arrays = dict(seed=seed)
    axes = []
    if profile == "lowrank4":
        weights, curves = _lowrank_curves(X, decoded_seed)
        arrays["weights"] = weights
    else:
        valid = np.ones(X.shape[:2], bool)
        if profile in ("translation", "affine"):
            features, center, scale = affine_field._features(
                decoded_seed, 0 if profile == "translation" else 1)
            curves = affine_field._coefficients(X, valid, decoded_seed, features)
            arrays.update(center=center, scale=scale)
        else:
            magnitude, low, span, axes = control_field._normalization(decoded_seed)
            weights = control_field._weights(decoded_seed, magnitude, low, span, axes)
            curves = control_field._fit_controls(X, valid, decoded_seed, weights)
            arrays.update(magnitude=magnitude, low=low, span=span)
    if curves is None or not np.all(np.isfinite(curves)):
        raise ValueError("Shared motion least-squares fit failed")
    curves = np.ascontiguousarray(curves, dtype="<f8")
    curves[:, 0, :] = 0.0
    arrays["curves"] = curves
    model = container.pack(arrays, _model_metadata(X.shape, profile, len(curves), axes), compression="zstd")
    if len(model) > MAX_MODEL_BYTES:
        raise MemoryError("Shared motion model exceeds its packet cap")
    return model


def _decode_model(blob, shape, profile, budget):
    import numpy as np
    from trajectory_codec import affine_field, container, control_field, mesh_archive
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_MODEL_BYTES:
        raise ValueError("Expected a bounded shared motion model")
    info, descriptors = mesh_archive._layout(blob)
    m = info["metadata"]
    if (not isinstance(m, dict) or m.get("profile") != profile or _compression(blob) != "zstd"
            or type(m.get("schema")) is not int or type(m.get("basis_count")) is not int
            or m.get("first_curve_frame_zero") is not True):
        raise ValueError("Malformed shared motion model identity")
    if mdz._shape(m.get("shape")) != tuple(shape):
        raise ValueError("Shared model shape differs from source identity")
    if profile == "lowrank4" and any(type(m.get(k)) is not int
            for k in ("rank", "sketch_width", "power_passes", "rng_seed")):
        raise ValueError("Malformed low-rank model settings")
    n, t, _ = shape
    axes = m.get("active_axes", [])
    if (not isinstance(axes, list) or any(type(k) is not int or not 0 <= k < 3 for k in axes)
            or axes != sorted(set(axes)) or (profile != "lattice" and axes)):
        raise ValueError("Malformed shared lattice axes")
    count = {"translation": 1, "affine": 4, "lattice": 1 << len(axes),
             "lowrank4": min(4, n, 3 * t)}[profile]
    if m != _model_metadata(shape, profile, count, axes):
        raise ValueError("Shared model settings differ from the frozen profile")
    expected = {"seed": ((n, 3), np.dtype("<f4"), n * 12),
                "curves": ((count, t, 3), np.dtype("<f8"), count * t * 24)}
    if profile == "lowrank4":
        expected["weights"] = ((n, count), np.dtype("<f8"), n * count * 8)
    else:
        for name in (("magnitude", "low", "span") if profile == "lattice" else ("center", "scale")):
            expected[name] = ((3,), np.dtype("<f8"), 24)
    raw = sum(row[2] for row in expected.values())
    if (descriptors != expected or info["uncompressed_payload_bytes"] != raw
            or raw > MAX_MODEL_BYTES or raw * 4 > budget):
        raise ValueError("Shared model numerical descriptors differ")
    arrays, _ = container.unpack(blob, max_bytes=raw)
    if any(not np.all(np.isfinite(a)) for a in arrays.values()) or np.any(arrays["curves"][:, 0, :] != 0):
        raise ValueError("Nonfinite shared model or nonzero initial displacement")
    seed = arrays["seed"].astype(np.float64)
    if profile in ("translation", "affine"):
        features, center, scale = affine_field._features(seed, 0 if profile == "translation" else 1)
        if not np.array_equal(arrays["center"], center) or not np.array_equal(arrays["scale"], scale):
            raise ValueError("Shared affine normalization differs from decoded seeds")
    elif profile == "lattice":
        features = control_field._weights(seed, arrays["magnitude"], arrays["low"], arrays["span"], axes)
    else:
        features = arrays["weights"]
    return arrays, features


def _predict(arrays, features):
    import numpy as np
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1), np.errstate(over="ignore", invalid="ignore"):
        predictor = np.einsum("nk,ktd->ntd", features, arrays["curves"], optimize=True)
        predictor += arrays["seed"].astype(np.float64)[:, None, :]
    if not np.all(np.isfinite(predictor)):
        raise ValueError("Shared motion predictor is nonfinite")
    return predictor


def _metadata(shape, profile, epsilon, digest):
    return dict(schema=1, kind=ARCHIVE_KIND, shape=list(shape), dtype="<f4",
                full_coverage=True, profile=profile, author_commit=AUTHOR_COMMIT,
                binary_sha256=digest, epsilon=epsilon,
                residual_profile=RESIDUAL_PROFILE, residual_fraction=RESIDUAL_FRACTION,
                residual_epsilon=epsilon * RESIDUAL_FRACTION,
                external_decoder_required=True)


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError("Expected a bounded complete shared-model MDZ archive")
    info, descriptors = mesh_archive._layout(blob)
    m = info["metadata"]
    if (not isinstance(m, dict) or m.get("profile") not in PROFILES
            or _compression(blob) != "none" or type(m.get("schema")) is not int
            or m.get("full_coverage") is not True or m.get("external_decoder_required") is not True):
        raise ValueError("Unsupported shared-model MDZ archive")
    shape = mdz._shape(m.get("shape"))
    epsilon, digest = m.get("epsilon"), m.get("binary_sha256")
    if (isinstance(epsilon, bool) or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon) or epsilon <= 0 or epsilon * RESIDUAL_FRACTION <= 0
            or not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or m != _metadata(shape, m["profile"], epsilon, digest)):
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
    inner, _ = mesh_archive._layout(residual)
    im = inner["metadata"]
    if (not isinstance(im, dict) or im.get("kind") != "mdz-mesh-reference"
            or im.get("shape") != list(shape) or im.get("profile") != RESIDUAL_PROFILE
            or im.get("epsilon") != m["residual_epsilon"]
            or im.get("author_commit") != AUTHOR_COMMIT or im.get("binary_sha256") != digest):
        raise ValueError("Nested MDZ residual identity differs from shared model")
    model_arrays, features = _decode_model(model, shape, m["profile"], max_work_bytes)
    return m, residual, model_arrays, features


def _decode(blob, binary, digest, max_work_bytes, budget, *, source_live_bytes=0):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord
    m, residual, arrays, features = _unpack(blob, max_work_bytes)
    if m["binary_sha256"] != digest:
        raise ValueError("Shared-model MDZ decoder binary differs from archived identity")
    reserve = len(blob) * 3 + MAX_MODEL_BYTES * 4 + source_live_bytes + (4 << 20)
    remaining = max_work_bytes - reserve
    if remaining < 1 << 20:
        raise MemoryError("Shared-model MDZ nested decoder workspace exhausted")
    correction = mdz.decode_archive(residual, binary=binary, max_work_bytes=remaining,
                                    wall_seconds=budget.remaining()[0])
    shape = tuple(m["shape"])
    if correction.positions.shape != shape or correction.positions.dtype != np.float32:
        raise ValueError("MDZ correction changed source shape/dtype")
    _guard(shape, max_work_bytes, faces=len(correction.triangles), packet_bytes=len(blob))
    predictor = _predict(arrays, features)
    result = np.empty(shape, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for first in range(0, shape[0], 128):
            result[first:first + 128] = (predictor[first:first + 128]
                + correction.positions[first:first + 128].astype(np.float64)).astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError("Shared model plus MDZ correction is nonfinite")
    if mdz._binary(binary)[1] != digest:
        raise ValueError("Shared-model MDZ binary changed during decoding")
    budget.remaining()
    return MeshRecord(result, correction.times, correction.triangles, m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    budget = mdz._Budget(wall_seconds)
    binary, digest = mdz._binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def encode_candidate(X, times, triangles, epsilon, *, binary, profile,
                     author_commit=AUTHOR_COMMIT, max_work_bytes=DEFAULT_WORK_BYTES,
                     wall_seconds=88):
    import numpy as np
    from trajectory_codec import api, container, mesh_metrics
    budget = mdz._Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, _ = mdz._inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError("Unknown frozen shared-model MDZ profile")
    if author_commit != AUTHOR_COMMIT:
        raise ValueError("Expected the pinned MDZ author commit")
    epsilon = float(epsilon)
    residual_epsilon = epsilon * RESIDUAL_FRACTION
    if not math.isfinite(residual_epsilon) or residual_epsilon <= 0:
        raise ValueError("Residual epsilon is not representable")
    _guard(list(X.shape), max_work_bytes, faces=len(faces))
    binary, digest = mdz._binary(binary)
    budget.remaining()
    started = time.monotonic()
    model = _fit_model(X, profile)
    arrays, features = _decode_model(model, X.shape, profile, max_work_bytes)
    predictor = _predict(arrays, features)
    residual = np.empty(X.shape, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for first in range(0, len(X), 128):
            residual[first:first + 128] = (X[first:first + 128].astype(np.float64)
                - predictor[first:first + 128]).astype(np.float32)
    if not np.all(np.isfinite(residual)):
        raise ValueError("Shared-model float32 correction is nonfinite")
    basis_count = int(arrays["curves"].shape[0])
    del predictor, arrays, features
    model_seconds = time.monotonic() - started
    # Original X and model bytes remain live while the unchanged reference
    # adapter owns its correction input, fresh decoder and independent audit.
    inner_budget = max_work_bytes - X.nbytes - len(model) * 4 - (8 << 20)
    if inner_budget < 1 << 20:
        raise MemoryError("Shared-model MDZ encoder workspace exhausted")
    inner, inner_metrics = mdz.encode_candidate(residual, clock, faces, residual_epsilon,
        binary=binary, profile=RESIDUAL_PROFILE, author_commit=AUTHOR_COMMIT,
        max_work_bytes=inner_budget, wall_seconds=budget.remaining()[0])
    del residual
    m = _metadata(X.shape, profile, epsilon, digest)
    _guard(list(X.shape), max_work_bytes, faces=len(faces), packet_bytes=len(model) + len(inner) + (1 << 20))
    blob = container.pack(dict(model=np.frombuffer(model, np.uint8),
                               residual=np.frombuffer(inner, np.uint8)), m, compression="none")
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError("Complete shared-model MDZ archive exceeds its cap")
    encode_seconds = time.monotonic() - started
    started = time.monotonic()
    restored = _decode(blob, binary, digest, max_work_bytes, budget, source_live_bytes=X.nbytes)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (restored.positions.shape != X.shape or restored.positions.dtype != X.dtype
            or not np.array_equal(restored.times, clock) or not np.array_equal(restored.triangles, faces)):
        raise ValueError("Shared-model MDZ archive changed mesh identities")
    quality = api.audit(X, restored.positions, np.ones(X.shape[:2], bool), epsilon)
    if not quality["passed"]:
        raise ValueError(f"Shared-model MDZ fresh Euclidean error {quality['max_error']} exceeds epsilon {epsilon}")
    normals = mesh_metrics.compare_mesh(X, restored.positions, faces, times=clock,
                                        max_work_bytes=max_work_bytes)
    if normals["max_error"] > epsilon:
        raise ValueError("Shared-model MDZ independent mesh audit failed")
    audit_seconds = time.monotonic() - started
    budget.remaining()
    metrics = dict(method="Our shared " + profile + " predictor + authored MDZ residual engine",
        profile=profile, layout="shared-motion+planes-tn", author_commit=AUTHOR_COMMIT,
        binary_sha256=digest, complete_bytes=len(blob), model_bytes=len(model),
        residual_geometry_bytes=len(inner), outer_header_bytes=len(blob) - len(model) - len(inner),
        author_stream_bytes=inner_metrics["author_stream_bytes"],
        raw_coordinate_bytes=int(X.nbytes), raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape), source_dtype=X.dtype.str, visible_samples=int(X.shape[0] * X.shape[1]),
        full_coverage=True, audit_passed=True, epsilon=epsilon, max_error=quality["max_error"],
        rms_error=quality["rms_error"], encode_seconds=encode_seconds, decode_seconds=decode_seconds,
        audit_seconds=audit_seconds, model_fit_seconds=model_seconds, normal_metrics=normals,
        options=dict(residual_profile=RESIDUAL_PROFILE, residual_epsilon=residual_epsilon,
                     residual_fraction=RESIDUAL_FRACTION, basis_count=basis_count,
                     coefficient_storage="lossless-f64-zstd", seed_storage="lossless-f32-zstd"),
        residual_audit_max_error=inner_metrics["max_error"],
        residual_audit_rms_error=inner_metrics["rms_error"],
        predictor_origin="Native affine_field/control_field least-squares helpers; our fixed randomized lowrank4 sketch",
        residual_engine="Pinned unchanged MDZ author core via the existing self-contained transport",
        byte_scope="Complete lossless shared model, complete MDZ correction packet, all settings, exact times/topology and outer header",
        error_scope="Every original float32 XYZ sample after decoded predictor plus correction and source-dtype cast; explicit failure on audit excess",
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu)
    metrics.update({k: v for k, v in normals.items() if k.startswith("normal_")})
    return blob, metrics
