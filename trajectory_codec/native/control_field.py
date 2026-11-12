"""Bounded bilinear/trilinear control motion with audited sparse corrections.

This is a cage-inspired *lattice predictor*, not a reproduction of a closed-cage
mean-value-coordinate codec. Decoded seeds define a local bounding box. Its
2**r corner basis weights are implicit, static, nonnegative and sum to one;
r counts exactly nonconstant decoded-seed axes, avoiding duplicate controls.
Virtual control displacement curves are fitted by visibility-weighted least
squares and temporally compressed. Corrections are formed only after decoding
the serialized predictor. A seed-only witness competes with the lattice.
"""

from __future__ import annotations

import math
import numpy as np
from threadpoolctl import threadpool_limits

from trajectory_codec.native import hybrid_common as common, temporal
from trajectory_common.budget import DEFAULT_WORK_BYTES

METHOD = "control-field"


def _shape(value):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 3
        or any(type(n) is not int or n < 1 for n in value)
        or value[2] not in (2, 3)
        or value[1] > 4096
    ):
        raise ValueError("control-field requires positive (M,T,2or3), T<=4096")
    return tuple(value)


def _guard(shape, budget, block_size):
    shape = _shape(shape)
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError("control-field block_size must be in [1,256]")
    required = common.guard(shape, budget, multiplier=240)
    # Account for stacked small control Gram matrices, fitting/decode copies,
    # and independently framed nested components before any model allocation.
    controls = 1 << shape[2]
    required += shape[1] * controls * controls * 32
    required += ((shape[0] + block_size - 1) // block_size) * 32768
    if required > budget:
        raise MemoryError("control-field workspace exceeds budget; use smaller packets")
    return required


def _time_mask(times, valid, shape):
    times = np.asarray(times, np.float64)
    valid = np.asarray(valid)
    if (
        times.shape != (shape[1],)
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0)
        or valid.dtype != np.dtype(bool)
        or valid.shape != shape[:2]
    ):
        raise ValueError("control-field timestamps or visibility are invalid")
    return times, valid


def _normalization(seed):
    # Normalize before subtraction, so finite extreme seeds cannot overflow a
    # high-minus-low range calculation. Bounds are serialized float64 values.
    magnitude = np.maximum(np.max(np.abs(seed), axis=0), 1.0)
    scaled = seed / magnitude
    low = scaled.min(axis=0)
    raw_span = scaled.max(axis=0) - low
    axes = np.flatnonzero(raw_span > 0).tolist()
    span = np.where(raw_span > 0, raw_span, 1.0)
    return magnitude, low, span, axes


def _weights(seed, magnitude, low, span, active_axes):
    D = seed.shape[1]
    for a in (magnitude, low, span):
        if a.dtype != np.dtype("float64") or a.shape != (D,) or not np.all(np.isfinite(a)):
            raise ValueError("Malformed control lattice normalization")
    if np.any(magnitude < 1) or np.any(span <= 0):
        raise ValueError("Malformed control lattice scales")
    expected = _normalization(seed)
    if (
        not isinstance(active_axes, list)
        or any(type(k) is not int for k in active_axes)
        or active_axes != expected[3]
        or not all(np.array_equal(a, b) for a, b in zip((magnitude, low, span), expected[:3]))
    ):
        raise ValueError("Control lattice axes/bounds differ from decoded seeds")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u = (seed / magnitude - low) / span
    if not np.all(np.isfinite(u)) or np.any(u < -1e-10) or np.any(u > 1 + 1e-10):
        raise ValueError("Decoded seed lies outside its control lattice")
    u = np.clip(u, 0, 1)
    W = np.ones((len(seed), 1 << len(active_axes)), np.float64)
    for corner in range(W.shape[1]):
        for bit, axis in enumerate(active_axes):
            W[:, corner] *= u[:, axis] if (corner >> bit) & 1 else 1 - u[:, axis]
    return W


def _fit_controls(X, valid, seed, weights):
    with np.errstate(over="ignore", invalid="ignore"):
        displacement = np.where(valid[..., None], X.astype(np.float64) - seed[:, None], 0.0)
    if not np.all(np.isfinite(displacement)):
        return None
    visibility = valid.astype(np.float64)
    with threadpool_limits(limits=1):
        gram = np.einsum("mt,mk,ml->tkl", visibility, weights, weights, optimize=True)
        rhs = np.einsum("mk,mtd->tkd", weights, displacement, optimize=True)
        try:
            controls = np.linalg.pinv(gram, rcond=1e-8) @ rhs
        except np.linalg.LinAlgError:
            return None
    return controls.transpose(1, 0, 2) if np.all(np.isfinite(controls)) else None


def _blob(arrays, name):
    value = np.asarray(arrays.get(name))
    if value.dtype != np.uint8 or value.ndim != 1:
        raise ValueError("Malformed control-field component: " + name)
    return value


def _model_predict(arrays, details, times, valid, threads, budget):
    shape = _shape(details.get("shape"))
    if shape[:2] != valid.shape or shape[0] > 256:
        raise ValueError("Control tile dimensions differ from visibility")
    if details.get("v") != 1 or details.get("model") != "bbox-lattice-motion":
        raise ValueError("Unknown control-field model")
    sa, sd = common.deserialize_component(_blob(arrays, "seed_blob"), budget)
    if sd.get("shape") != [shape[0], shape[2]]:
        raise ValueError("Control seed dimensions differ from tile")
    seed = common.decode_seeds(sa, sd)
    mode = details.get("mode")
    if type(details.get("controls")) is not int or not 0 <= details["controls"] <= 8:
        raise ValueError("Malformed control-curve count")
    if mode == "seed":
        if details.get("controls") != 0 or details.get("active_axes") != []:
            raise ValueError("Seed-only model cannot contain controls")
        return np.broadcast_to(seed[:, None, :], shape).copy()
    if mode != "lattice":
        raise ValueError("Unknown control lattice dimensions")
    weights = _weights(
        seed,
        np.asarray(arrays.get("magnitude")),
        np.asarray(arrays.get("low")),
        np.asarray(arrays.get("span")),
        details.get("active_axes"),
    )
    K = weights.shape[1]
    if details.get("controls") != K:
        raise ValueError("Control count differs from active lattice axes")
    ca, cd = common.deserialize_component(_blob(arrays, "control_blob"), budget)
    if cd.get("shape") != [K, shape[1], shape[2]]:
        raise ValueError("Control-curve dimensions differ from lattice")
    curves = temporal.decode(
        ca, cd, times, np.ones((K, shape[1]), bool), threads=threads, max_work_bytes=budget
    )
    with threadpool_limits(limits=1), np.errstate(over="ignore", invalid="ignore"):
        motion = np.einsum("mk,ktd->mtd", weights, curves, optimize=True)
        predictor = common.align_motion(motion, seed, valid)
    if not np.all(np.isfinite(predictor[valid])):
        raise ValueError("Nonfinite control-field predictor")
    return predictor


def _decode_block(arrays, details, times, valid, threads, budget):
    predictor = _model_predict(arrays, details, times, valid, threads, budget)
    ra, rd = common.deserialize_component(_blob(arrays, "residual_blob"), budget)
    return common.decode_residual(
        ra, rd, predictor, times, valid, threads=threads, max_work_bytes=budget
    )


def _audit(X, restored, valid, epsilon):
    with np.errstate(over="ignore", invalid="ignore"):
        error = np.hypot.reduce(
            np.asarray(restored, dtype=X.dtype)[valid].astype(np.float64)
            - X[valid].astype(np.float64),
            axis=1,
        )
    return bool(np.all(np.isfinite(error)) and np.all(error <= epsilon))


def _candidate(
    X, times, valid, epsilon, model_arrays, model_details, threads, budget, residual_methods
):
    # Re-read the saved model before residual construction; no unquantized
    # controls or different feature normalization may leak into the predictor.
    model = common.serialize_component(model_arrays, model_details)
    arrays, details = common.deserialize_component(model, budget)
    predictor = _model_predict(arrays, details, times, valid, threads, budget)
    ra, rd = common.encode_residual(
        X,
        predictor,
        times,
        valid,
        epsilon,
        threads=threads,
        max_work_bytes=budget,
        methods=residual_methods,
    )
    arrays["residual_blob"] = np.frombuffer(common.serialize_component(ra, rd), np.uint8)
    details.update(
        active_tracks=rd["active_tracks"], zero_tracks=rd["zero_tracks"], residual_mode=rd["mode"]
    )
    serialized = common.serialize_component(arrays, details)
    a, d = common.deserialize_component(serialized, budget)
    if not _audit(X, _decode_block(a, d, times, valid, threads, budget), valid, epsilon):
        raise ValueError("Decoded control predictor plus residual exceeds epsilon")
    # A local component proxy excludes common outer times/visibility. The
    # outer codec/agent counts complete packets separately.
    return common.score(a, d), serialized, d


def encode(
    X,
    times,
    valid,
    epsilon,
    method=METHOD,
    *,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    block_size=128,
    model_factor=0.5,
    seed_quantization_ratio=1.0,
    residual_methods=("delta", "greedy-mixed"),
    **options,
):
    if options:
        raise TypeError("Unknown control-field options: " + ",".join(sorted(options)))
    if method != METHOD:
        raise ValueError("Unknown control-field method")
    shape = _shape(list(np.shape(X)))
    _guard(shape, max_work_bytes, block_size)
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError("control-field threads must be in [1,8]")
    if (
        isinstance(model_factor, (bool, np.bool_))
        or not isinstance(model_factor, (int, float))
        or not math.isfinite(model_factor)
        or not 0 < model_factor <= 1
    ):
        raise ValueError("control-field model_factor must be in (0,1]")
    if (
        not isinstance(seed_quantization_ratio, (int, float))
        or not math.isfinite(seed_quantization_ratio)
        or not 0 <= seed_quantization_ratio <= 1.8
    ):
        raise ValueError("Invalid control-field seed quantization ratio")
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    X = np.asarray(X)
    times, valid = _time_mask(times, valid, shape)
    if X.dtype not in (np.dtype("float32"), np.dtype("float64")) or not np.all(
        np.isfinite(X[valid])
    ):
        raise ValueError("control-field requires finite visible float32/64 coordinates")
    order = common.spatial_order(X, valid)
    blocks = []
    stats = dict(
        selected={"seed": 0, "lattice": 0},
        model_trials=0,
        model_failures=0,
        active_tracks=0,
        zero_tracks=0,
        shared_control_curves=0,
        max_control_curves=1 << shape[2],
    )
    for first in range(0, len(X), block_size):
        ids = order[first : first + block_size]
        source, mask = X[ids], valid[ids]
        sa, sd, seed = common.encode_seeds(source, mask, epsilon, seed_quantization_ratio)
        seed_blob = np.frombuffer(common.serialize_component(sa, sd), np.uint8)
        model_arrays = dict(seed_blob=seed_blob)
        model_details = dict(
            v=1,
            model="bbox-lattice-motion",
            shape=list(source.shape),
            mode="seed",
            controls=0,
            active_axes=[],
        )
        best = _candidate(
            source,
            times,
            mask,
            epsilon,
            model_arrays,
            model_details,
            threads,
            max_work_bytes,
            residual_methods,
        )
        stats["model_trials"] += 1
        magnitude, low, span, axes = _normalization(seed)
        weights = _weights(seed, magnitude, low, span, axes)
        controls = _fit_controls(source, mask, seed, weights)
        if controls is not None:
            try:
                ca, cd = temporal.encode(
                    controls,
                    times,
                    np.ones(controls.shape[:2], bool),
                    float(epsilon) * model_factor,
                    method="greedy-mixed",
                    threads=threads,
                    max_work_bytes=max_work_bytes,
                    quantization_ratio=1.0,
                )
                model_arrays = dict(
                    seed_blob=seed_blob,
                    magnitude=magnitude,
                    low=low,
                    span=span,
                    control_blob=np.frombuffer(common.serialize_component(ca, cd), np.uint8),
                )
                model_details = dict(
                    v=1,
                    model="bbox-lattice-motion",
                    shape=list(source.shape),
                    mode="lattice",
                    controls=weights.shape[1],
                    active_axes=axes,
                    model_factor=float(model_factor),
                )
                candidate = _candidate(
                    source,
                    times,
                    mask,
                    epsilon,
                    model_arrays,
                    model_details,
                    threads,
                    max_work_bytes,
                    residual_methods,
                )
                stats["model_trials"] += 1
                if candidate[0] < best[0]:
                    best = candidate
            except (ValueError, MemoryError, FloatingPointError, OverflowError):
                stats["model_failures"] += 1
        else:
            stats["model_failures"] += 1
        _, blob, chosen = best
        blocks.append(blob)
        stats["selected"][chosen["mode"]] += 1
        for key in ("active_tracks", "zero_tracks"):
            stats[key] += chosen[key]
        stats["shared_control_curves"] += chosen["controls"]
    return common.pack_blocks(blocks, order, shape, METHOD, stats=stats, block_size=block_size)


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=DEFAULT_WORK_BYTES):
    shape = _shape(details.get("shape"))
    if details.get("method") != METHOD:
        raise ValueError("Unknown control-field stream")
    _guard(shape, max_work_bytes, details.get("block_size"))
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError("control-field threads must be in [1,8]")
    times, valid = _time_mask(times, valid, shape)
    order, blocks = common.unpack_blocks(arrays, details, max_work_bytes)
    result = np.full(shape, np.nan, np.float64)
    for i, blob in enumerate(blocks):
        ids = order[i * details["block_size"] : (i + 1) * details["block_size"]]
        a, d = common.deserialize_component(blob, max_work_bytes)
        if d.get("shape") != [len(ids), shape[1], shape[2]]:
            raise ValueError("Control block dimensions differ from field")
        result[ids] = _decode_block(a, d, times, valid[ids], threads, max_work_bytes)
    return result
