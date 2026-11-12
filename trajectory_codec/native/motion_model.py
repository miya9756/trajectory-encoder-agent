"""First-party shared motion models, independent of the correction codec.

The historical ``mdz-shared-motion-model`` wire tag is retained so original MDZ
composition witnesses decode unchanged. Fitting/prediction is our existing
least-squares/lattice/randomized-low-rank code, not an MDZ or SPERR algorithm.
Callers serialize and decode this model before forming correction samples.

Optional schema2 lossless word layouts reuse independently implemented byte
shuffling and PFPL-inspired bit transposition, without changing any IEEE-754
model value or copying PFPL code. Legacy schema1 is always retained as a
complete-packet candidate. See temporal_layout for PFPL attribution.
"""

from __future__ import annotations
import json
import math
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

PROFILES = ("translation", "affine", "lattice", "lowrank4")
MODEL_KIND = "mdz-shared-motion-model"
MAX_MODEL_BYTES = 2 << 20
LAYOUT_MODEL_KIND = "shared-motion-model"
MODEL_STORAGES = ("legacy", "auto-bitplanes")
LOSSLESS_LAYOUTS = ("byte-shuffle", "zigzag-bitplanes")
_shape = ReferenceRuntime(ReferencePolicy('Shared motion model')).shape


def workspace_bound(shape):
    n, t, _ = _shape(shape)
    return n * t * 112 + n * 8 * 64 + t * 8 * 8 * 32 + (16 << 20)


def _compression(blob):
    from trajectory_codec import container

    _, size, _ = container.PREFIX.unpack_from(blob)
    return json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])["compression"]


def _model_metadata(shape, profile, count, axes):
    m = dict(
        schema=1,
        kind=MODEL_KIND,
        shape=list(shape),
        profile=profile,
        seed_dtype="<f4",
        coefficient_dtype="<f8",
        basis_count=count,
        storage="lossless-zstd",
        first_curve_frame_zero=True,
    )
    if profile == "lowrank4":
        m.update(
            rank=min(4, shape[0], 3 * shape[1]),
            sketch_width=min(8, shape[0], 3 * shape[1]),
            power_passes=2,
            rng_seed=0,
        )
    else:
        m.update(
            active_axes=axes,
            rcond=1e-8,
            normalization="bbox-corners" if profile == "lattice" else "maximum-abs-centered",
        )
    return m


def _array_descriptors(shape, profile, count):
    """Canonical float representations, derived without trusting array headers."""
    import numpy as np

    n, t, _ = shape
    expected = {
        "seed": ((n, 3), np.dtype("<f4"), n * 12),
        "curves": ((count, t, 3), np.dtype("<f8"), count * t * 24),
    }
    if profile == "lowrank4":
        expected["weights"] = ((n, count), np.dtype("<f8"), n * count * 8)
    else:
        for name in ("magnitude", "low", "span") if profile == "lattice" else ("center", "scale"):
            expected[name] = ((3,), np.dtype("<f8"), 24)
    return expected


def _layout_descriptor(name):
    if name not in LOSSLESS_LAYOUTS:
        raise ValueError("Unknown lossless shared model layout")
    result = dict(
        v=1,
        name=name,
        array_order="C",
        word_representation="ieee754-signed-bits",
        byteorder="little",
    )
    if name == "zigzag-bitplanes":
        result.update(block_values=4096, bitorder="little", padding="zero-to-eight-values")
    return result


def _layout_metadata(metadata, name):
    return dict(
        metadata, schema=2, kind=LAYOUT_MODEL_KIND, lossless_layout=_layout_descriptor(name)
    )


def _storage_reserve(raw, n):
    # Keep fitted arrays, original and best packets, current transformed arrays,
    # serialization copies, restored float arrays and bounded <=4096-word bitmap
    # scratch inside the caller's budget. This is additional to fitting work.
    return raw * 12 + MAX_MODEL_BYTES * 3 + n * 8 * 64 + (1 << 20)


def _raw_bound(shape, profile):
    n, t, _ = shape
    count = (
        min(4, n, 3 * t)
        if profile == "lowrank4"
        else {"translation": 1, "affine": 4, "lattice": 8}[profile]
    )
    return (
        n * 12
        + count * t * 24
        + (n * count * 8 if profile == "lowrank4" else (72 if profile == "lattice" else 48))
    )


def _layout_descriptors(expected, name):
    import numpy as np

    result = {}
    for key, (shape, dtype, _) in expected.items():
        count = math.prod(shape)
        stored_shape = (
            (dtype.itemsize, count)
            if name == "byte-shuffle"
            else (((count + 7) // 8) * dtype.itemsize * 8,)
        )
        result[key] = (stored_shape, np.dtype("uint8"), math.prod(stored_shape))
    return result


def _pack_layout(arrays, metadata, name):
    """Only called after the complete source/workspace preflight."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native import temporal_layout

    transformed = {}
    for key, array in arrays.items():
        little = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        words = little.view(np.dtype("<i" + str(little.dtype.itemsize))).reshape(-1, 1)
        transformed[key] = (
            temporal_layout._shuffle(words)
            if name == "byte-shuffle"
            else temporal_layout._bitplanes(words)
        )
    return container.pack(transformed, _layout_metadata(metadata, name), compression="zstd")


def _restore_layout(arrays, expected, name):
    import numpy as np
    from trajectory_codec.native import temporal_layout

    restored = {}
    for key, (shape, dtype, _) in expected.items():
        if name == "byte-shuffle":
            value = np.ascontiguousarray(arrays[key].T).reshape(-1).view(dtype)
        else:
            words = temporal_layout._unbitplanes(
                arrays[key], (math.prod(shape), 1), np.dtype("<i" + str(dtype.itemsize))
            )
            value = words.reshape(-1).view(dtype)
        restored[key] = value.reshape(shape)
    return restored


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


def fit_model(X, profile, *, max_work_bytes=256 << 20, storage="legacy"):
    import numpy as np
    from trajectory_codec.native import affine_field, control_field
    from trajectory_codec import container

    if (
        not isinstance(X, np.ndarray)
        or X.dtype != np.float32
        or X.ndim != 3
        or profile not in PROFILES
    ):
        raise ValueError('Expected a bounded float32 XYZ field and shared-model profile')
    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= 256 << 20:
        raise ValueError('Shared model workspace must be an integer from 1 to 256 MiB')
    if not isinstance(storage, str) or storage not in MODEL_STORAGES:
        raise ValueError('Unknown shared model storage profile')
    shape = list(X.shape)
    required = workspace_bound(shape)
    if storage != 'legacy':
        required += _storage_reserve(_raw_bound(shape, profile), shape[0])
    if required > max_work_bytes:
        raise MemoryError('Shared model fitting/storage workspace exceeds budget')
    for first in range(0, len(X), 128):
        if not np.all(np.isfinite(X[first : first + 128])):
            raise ValueError('Shared model requires all source samples finite')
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
                decoded_seed, 0 if profile == "translation" else 1
            )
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
    metadata = _model_metadata(X.shape, profile, len(curves), axes)
    model = container.pack(arrays, metadata, compression="zstd")
    if len(model) > MAX_MODEL_BYTES:
        raise MemoryError("Shared motion model exceeds its packet cap")
    if storage == "auto-bitplanes":
        # Fit once; compare complete packets, including schema/layout overhead.
        # Preserve the original packet verbatim whenever transforms do not win.
        for name in LOSSLESS_LAYOUTS:
            candidate = _pack_layout(arrays, metadata, name)
            if len(candidate) <= MAX_MODEL_BYTES and len(candidate) < len(model):
                model = candidate
    return model


def decode_model(blob, shape, profile, budget):
    import numpy as np
    from trajectory_codec.native import affine_field, control_field
    from trajectory_codec import container
    from trajectory_codec.mesh import mesh_archive

    if profile not in PROFILES:
        raise ValueError('Unknown shared motion profile')
    _shape(list(shape))
    if type(budget) is not int or not 1 << 20 <= budget <= 256 << 20:
        raise ValueError('Shared model decode workspace must be from 1 to 256 MiB')
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_MODEL_BYTES:
        raise ValueError("Expected a bounded shared motion model")
    info, descriptors = mesh_archive._layout(blob)
    m = info["metadata"]
    if (
        not isinstance(m, dict)
        or m.get("profile") != profile
        or _compression(blob) != "zstd"
        or type(m.get("schema")) is not int
        or type(m.get("basis_count")) is not int
        or m.get("first_curve_frame_zero") is not True
    ):
        raise ValueError("Malformed shared motion model identity")
    if _shape(m.get("shape")) != tuple(shape):
        raise ValueError("Shared model shape differs from source identity")
    if profile == "lowrank4" and any(
        type(m.get(k)) is not int for k in ("rank", "sketch_width", "power_passes", "rng_seed")
    ):
        raise ValueError("Malformed low-rank model settings")
    n, t, _ = shape
    axes = m.get("active_axes", [])
    if (
        not isinstance(axes, list)
        or any(type(k) is not int or not 0 <= k < 3 for k in axes)
        or axes != sorted(set(axes))
        or (profile != "lattice" and axes)
    ):
        raise ValueError("Malformed shared lattice axes")
    count = {
        "translation": 1,
        "affine": 4,
        "lattice": 1 << len(axes),
        "lowrank4": min(4, n, 3 * t),
    }[profile]
    canonical_metadata = _model_metadata(shape, profile, count, axes)
    layout = None
    if m["schema"] == 2:
        spec = m.get("lossless_layout")
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("name"), str)
            or spec["name"] not in LOSSLESS_LAYOUTS
            or type(spec.get("v")) is not int
            or spec.get("v") != 1
            or (spec["name"] == "zigzag-bitplanes" and type(spec.get("block_values")) is not int)
        ):
            raise ValueError("Malformed shared model lossless layout")
        layout = spec["name"]
        canonical_metadata = _layout_metadata(canonical_metadata, layout)
    if m != canonical_metadata:
        raise ValueError("Shared model settings differ from the frozen profile")
    expected = _array_descriptors(shape, profile, count)
    raw = sum(row[2] for row in expected.values())
    stored_expected = expected if layout is None else _layout_descriptors(expected, layout)
    stored_raw = sum(row[2] for row in stored_expected.values())
    if (
        descriptors != stored_expected
        or info["uncompressed_payload_bytes"] != stored_raw
        or raw > MAX_MODEL_BYTES
    ):
        raise ValueError("Shared model numerical descriptors differ")
    required = raw * 4 if layout is None else _storage_reserve(raw, n) + stored_raw * 4
    if required > budget:
        raise MemoryError("Shared model decode/storage workspace exceeds budget")
    arrays, _ = container.unpack(blob, max_bytes=stored_raw)
    if layout is not None:
        arrays = _restore_layout(arrays, expected, layout)
    if any(not np.all(np.isfinite(a)) for a in arrays.values()) or np.any(
        arrays["curves"][:, 0, :] != 0
    ):
        raise ValueError("Nonfinite shared model or nonzero initial displacement")
    seed = arrays["seed"].astype(np.float64)
    if profile in ("translation", "affine"):
        features, center, scale = affine_field._features(seed, 0 if profile == "translation" else 1)
        if not np.array_equal(arrays["center"], center) or not np.array_equal(
            arrays["scale"], scale
        ):
            raise ValueError("Shared affine normalization differs from decoded seeds")
    elif profile == "lattice":
        features = control_field._weights(
            seed, arrays["magnitude"], arrays["low"], arrays["span"], axes
        )
    else:
        features = arrays["weights"]
    return arrays, features


def predict(arrays, features):
    import numpy as np
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1), np.errstate(over="ignore", invalid="ignore"):
        predictor = np.einsum("nk,ktd->ntd", features, arrays["curves"], optimize=True)
        predictor += arrays["seed"].astype(np.float64)[:, None, :]
    if not np.all(np.isfinite(predictor)):
        raise ValueError("Shared motion predictor is nonfinite")
    return predictor
