"""Local low-rank motion with compressed temporal bases and sparse residuals.

Each bounded Morton block has one SVD of seed-centered displacement samples.
Spatial weights are serialized before constructing its predictor.  Shared
temporal basis curves are themselves encoded by the existing time-aware cubic
codec; residuals are fitted against that actual decoded predictor.  Independent
sample-time validation is therefore responsible for the composed error bound,
not an assumed division of error among model components.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

from trajectory_codec.native import temporal

METHOD = "spatial-basis"
DEFAULT_MAX_WORK_BYTES = 256 << 20


def _checked(X, times, valid, epsilon, threads, max_work_bytes, block_size):
    X = np.asarray(X)
    valid = np.asarray(valid)
    times = np.asarray(times, np.float64)
    if (
        X.ndim != 3
        or X.shape[0] < 1
        or X.shape[1] < 1
        or X.shape[2] not in (2, 3)
        or X.dtype not in (np.dtype("float32"), np.dtype("float64"))
    ):
        raise ValueError("spatial-basis expects nonempty float32/64 (M,T,2 or 3) positions")
    if valid.dtype != np.bool_ or valid.shape != X.shape[:2]:
        raise ValueError("valid must be a boolean (M,T) array")
    if (
        times.shape != (X.shape[1],)
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("timestamps must be finite and strictly increasing")
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 8:
        raise ValueError("threads must be in [1,8]")
    if not isinstance(block_size, (int, np.integer)) or not 1 <= block_size <= 256:
        raise ValueError("block_size must be in [1,256]")
    if not isinstance(max_work_bytes, (int, np.integer)) or max_work_bytes < 1:
        raise ValueError("max_work_bytes must be positive")
    M, T, D = X.shape
    if T > 4096:
        raise ValueError("spatial-basis accepts at most 4096 samples per packet")
    B = min(int(block_size), M)
    persistent = X.size * 48 + valid.size * 24 + M * D * 16 + math.ceil(M / B) * 32768
    scratch = B * T * D * 80 + B * B * 32 + B * T * 64 + (2 << 20)
    nested_minimum = B * T * D * 144 + B * T * 16 + (4 << 20)
    if persistent + scratch + nested_minimum >= max_work_bytes:
        raise MemoryError(
            "spatial-basis estimated workspace exceeds max_work_bytes; use smaller packets/blocks"
        )
    if B * T * D > 1_000_000:
        raise ValueError(
            "spatial-basis SVD work exceeds one million matrix elements; use smaller blocks"
        )
    # Tiled checking avoids a full-source validation copy before the guard.
    for first in range(0, M, B):
        part = X[first : first + B]
        if not np.all(np.isfinite(part[valid[first : first + B]])):
            raise ValueError("valid source positions must be finite")
    return X, times, valid, int(max_work_bytes - persistent - scratch)


def _filled_displacements(X, seeds, times, valid):
    """Interpolation is a model-construction policy, never restored visibility."""
    B, T, D = X.shape
    filled = np.zeros((B, T, D), np.float64)
    for track in range(B):
        ids = np.flatnonzero(valid[track])
        if not len(ids):
            continue
        for d in range(D):
            with np.errstate(over="ignore", invalid="ignore"):
                values = X[track, ids, d].astype(np.float64) - float(seeds[track, d])
            filled[track, :, d] = np.interp(times, times[ids], values)
    if not np.all(np.isfinite(filled)):
        return None
    return filled


def _serialize_weights(weights, mode):
    if mode == "int16":
        return np.rint(np.clip(weights, -1, 1) * 32767.0).astype(np.int16)
    if mode == "float32":
        return weights.astype(np.float32)
    raise ValueError("unknown spatial weight encoding")


def _decoded_weights(array, mode):
    if mode == "int16" and array.dtype == np.dtype("int16"):
        return array.astype(np.float64) / 32767.0
    if mode == "float32" and array.dtype == np.dtype("float32"):
        if not np.all(np.isfinite(array)):
            raise ValueError("nonfinite serialized basis weights")
        return array.astype(np.float64)
    raise ValueError("invalid basis weight encoding/dtype")


def _prediction(seeds, weights, basis, valid):
    """Anchor every target at its own first visible timestamp."""
    B, T = valid.shape
    first = np.argmax(valid, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        motion = (weights @ basis.reshape(len(basis), -1)).reshape(B, T, seeds.shape[1])
        motion -= motion[np.arange(B), first][:, None, :]
        predictor = seeds.astype(np.float64)[:, None, :] + motion
    if not np.all(np.isfinite(predictor)):
        raise ValueError("basis predictor overflow")
    return predictor


def _decode_model(arrays, details, times, valid, threads, max_work_bytes):
    from trajectory_codec.native import hybrid_common as common

    shape = details.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[:2] != list(valid.shape)
        or shape[2] not in (2, 3)
    ):
        raise ValueError("basis block dimensions differ from visibility")
    if "seed_blob" in arrays:
        seed_blob = np.asarray(arrays["seed_blob"])
        if seed_blob.ndim != 1 or seed_blob.dtype != np.uint8:
            raise ValueError("invalid serialized basis seed component")
        seed_arrays, seed_details = common.deserialize_component(
            seed_blob, max_work_bytes=max_work_bytes
        )
        if seed_details.get('shape') != [shape[0], shape[2]]:
            raise ValueError('Seed dimensions differ from basis block')
        seed = common.decode_seeds(seed_arrays, seed_details)
    else:
        # Exact seeds remain useful for explicit model-component experiments.
        seed = np.asarray(arrays.get("seed"))
    if (
        seed.shape != (shape[0], shape[2])
        or seed.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or not np.all(np.isfinite(seed))
    ):
        raise ValueError("invalid serialized basis seeds")
    rank = details.get("rank")
    if not isinstance(rank, int) or not 0 <= rank <= 8:
        raise ValueError("invalid basis rank")
    if rank == 0:
        return np.broadcast_to(seed.astype(np.float64)[:, None], tuple(shape)).copy()
    weights_array = np.asarray(arrays.get("weights"))
    if weights_array.shape != (shape[0], rank):
        raise ValueError("invalid basis weight dimensions")
    weights = _decoded_weights(weights_array, details.get("weight_mode"))
    if np.any(np.abs(weights) > 1.000001):
        raise ValueError("basis weights exceed normalized range")
    blob = np.asarray(arrays.get("basis_blob"))
    if blob.ndim != 1 or blob.dtype != np.uint8:
        raise ValueError("invalid serialized basis payload")
    component, config = common.deserialize_component(blob, max_work_bytes=max_work_bytes)
    if config.get("shape") != [rank, shape[1], shape[2]]:
        raise ValueError("compressed temporal basis dimensions differ")
    basis = temporal.decode(
        component,
        config,
        times,
        np.ones((rank, shape[1]), bool),
        threads=threads,
        max_work_bytes=max_work_bytes,
    )
    return _prediction(seed, weights, basis, valid)


def _decode_block(arrays, details, times, valid, threads, max_work_bytes):
    from trajectory_codec.native import hybrid_common as common

    if details.get("v") != 1 or details.get("kind") != "local-basis":
        raise ValueError("unknown spatial basis block")
    predictor = _decode_model(arrays, details, times, valid, threads, max_work_bytes)
    blob = np.asarray(arrays.get("residual_blob"))
    if blob.ndim != 1 or blob.dtype != np.uint8:
        raise ValueError("invalid serialized basis residual")
    component, config = common.deserialize_component(blob, max_work_bytes=max_work_bytes)
    return common.decode_residual(
        component, config, predictor, times, valid, threads=threads, max_work_bytes=max_work_bytes
    )


def _audit(X, reconstructed, valid, epsilon):
    with np.errstate(over="ignore", invalid="ignore"):
        restored = np.asarray(reconstructed).astype(X.dtype).astype(np.float64)
        error = np.hypot.reduce(restored[valid] - X[valid].astype(np.float64), axis=1)
    return bool(np.all(np.isfinite(error)) and np.all(error <= epsilon))


def _candidate(
    X, times, valid, epsilon, model_arrays, model_details, threads, max_work_bytes, residual_methods
):
    from trajectory_codec.native import hybrid_common as common

    # Model serialization and deserialization precedes residual construction.
    model_blob = common.serialize_component(model_arrays, model_details)
    decoded_arrays, decoded_details = common.deserialize_component(
        model_blob, max_work_bytes=max_work_bytes
    )
    predictor = _decode_model(
        decoded_arrays, decoded_details, times, valid, threads, max_work_bytes
    )
    residual_arrays, residual_details = common.encode_residual(
        X,
        predictor,
        times,
        valid,
        epsilon,
        threads=threads,
        max_work_bytes=max_work_bytes,
        methods=residual_methods,
        allow_zero=True,
    )
    arrays = dict(
        model_arrays,
        residual_blob=np.frombuffer(
            common.serialize_component(residual_arrays, residual_details), dtype=np.uint8
        ),
    )
    details = dict(model_details)
    blob = common.serialize_component(arrays, details)
    actual_arrays, actual_details = common.deserialize_component(
        blob, max_work_bytes=max_work_bytes
    )
    reconstructed = _decode_block(
        actual_arrays, actual_details, times, valid, threads, max_work_bytes
    )
    if not _audit(X, reconstructed, valid, epsilon):
        raise ValueError("decoded basis plus residual exceeds source-dtype error budget")
    return common.score(arrays, details), blob


def encode(
    X,
    times,
    valid,
    epsilon,
    method=METHOD,
    *,
    threads=1,
    max_work_bytes=DEFAULT_MAX_WORK_BYTES,
    block_size=128,
    ranks=(1, 2, 4),
    weight_modes=("int16",),
    model_error_factors=(0.5,),
    basis_method="greedy-mixed",
    residual_methods=("delta", "greedy-mixed"),
    seed_quantization_ratio=1.0,
    **options,
):
    """Encode bounded local models; all candidates and their trial time count.

    Default three basis trials plus one seed-only fallback per block.  Optional
    rank/weight/budget variants, including that fallback, are bounded to sixteen
    trials.  The SVD is performed once per block,
    independent of those trials, under a one-thread BLAS limit.
    """
    from trajectory_codec.native import hybrid_common as common

    if options:
        raise TypeError("unknown spatial-basis options: " + ", ".join(sorted(options)))
    if method != METHOD:
        raise ValueError("unknown spatial basis method")
    ranks, weight_modes, model_error_factors = (
        tuple(ranks),
        tuple(weight_modes),
        tuple(model_error_factors),
    )
    if (
        not ranks
        or len(set(ranks)) != len(ranks)
        or any(type(k) is not int or k not in (1, 2, 4, 8) for k in ranks)
    ):
        raise ValueError("ranks must be a distinct nonempty subset of (1,2,4,8)")
    if (
        not weight_modes
        or len(set(weight_modes)) != len(weight_modes)
        or any(m not in ("int16", "float32") for m in weight_modes)
    ):
        raise ValueError("weight_modes must be int16 and/or float32")
    if (
        not model_error_factors
        or len(set(model_error_factors)) != len(model_error_factors)
        or any(f not in (0.25, 0.5) for f in model_error_factors)
    ):
        raise ValueError("model_error_factors must be .25 and/or .5")
    if 1 + len(ranks) * len(weight_modes) * len(model_error_factors) > 16:
        raise ValueError("at most sixteen model trials per block")
    if basis_method not in ("greedy-mixed", "dp-mixed"):
        raise ValueError("basis_method must be greedy-mixed or dp-mixed")
    if not math.isfinite(float(seed_quantization_ratio)) or not 0 <= seed_quantization_ratio <= 1.8:
        raise ValueError("seed_quantization_ratio must be in [0,1.8]")
    X, times, valid, nested_budget = _checked(
        X, times, valid, epsilon, threads, max_work_bytes, block_size
    )
    order = common.spatial_order(X, valid)
    blocks = []
    stats = {
        "blocks": 0,
        "svd_attempts": 0,
        "svd_failures": 0,
        "model_trials": 0,
        "fallback_trials": 0,
        "rejected_trials": 0,
        "selected_rank": {},
        "selected_weight_mode": {},
        "zero_tracks": 0,
        "active_tracks": 0,
        "shared_basis_curves": 0,
        "shared_model_tracks": 0,
    }
    with threadpool_limits(limits=1):
        for first in range(0, len(order), block_size):
            ids = order[first : first + block_size]
            source = X[ids]
            mask = valid[ids]
            seed = common.seeds(source, mask)
            seed_arrays, seed_config, _ = common.encode_seeds(
                source, mask, epsilon, quantization_ratio=seed_quantization_ratio
            )
            seed_blob = np.frombuffer(
                common.serialize_component(seed_arrays, seed_config), np.uint8
            )
            model_details = {"v": 1, "kind": "local-basis", "shape": list(source.shape), "rank": 0}
            # A seed-only predictor plus a self-contained residual is the
            # guaranteed fallback if the model is numerically unrepresentable.
            best_score, best_blob = _candidate(
                source,
                times,
                mask,
                epsilon,
                {"seed_blob": seed_blob},
                model_details,
                threads,
                nested_budget,
                residual_methods,
            )
            stats["fallback_trials"] += 1
            chosen_rank, chosen_mode = 0, "none"
            displacement = _filled_displacements(source, seed, times, mask)
            stats["svd_attempts"] += 1
            decomposition = None
            if displacement is not None:
                try:
                    decomposition = svd(
                        displacement.reshape(len(ids), -1),
                        full_matrices=False,
                        check_finite=False,
                        lapack_driver="gesdd",
                    )
                except (np.linalg.LinAlgError, ValueError):
                    pass
            if decomposition is None:
                stats["svd_failures"] += 1
            else:
                U, singular, Vh = decomposition
                for rank in ranks:
                    if rank > len(singular):
                        continue
                    scales = np.max(np.abs(U[:, :rank]), axis=0)
                    scales = np.where(scales > 0, scales, 1.0)
                    weights = U[:, :rank] / scales
                    with np.errstate(over="ignore", invalid="ignore"):
                        basis = (Vh[:rank] * (singular[:rank] * scales)[:, None]).reshape(
                            rank, source.shape[1], source.shape[2]
                        )
                    if not np.all(np.isfinite(basis)):
                        continue
                    # Conservative normalization gives physical units to basis
                    # tolerance; composed admission still uses the actual model.
                    weight_norm = max(1.0, float(np.max(np.sum(np.abs(weights), axis=1))))
                    for factor in model_error_factors:
                        basis_epsilon = float(epsilon) * factor / weight_norm
                        try:
                            component, config = temporal.encode(
                                np.ascontiguousarray(basis),
                                times,
                                np.ones(basis.shape[:2], bool),
                                basis_epsilon,
                                method=basis_method,
                                threads=threads,
                                max_work_bytes=nested_budget,
                                quantization_ratio=1.0,
                            )
                            basis_blob = np.frombuffer(
                                common.serialize_component(component, config), dtype=np.uint8
                            )
                        except (ValueError, MemoryError, OverflowError, np.linalg.LinAlgError):
                            stats["rejected_trials"] += len(weight_modes)
                            continue
                        for mode in weight_modes:
                            stats["model_trials"] += 1
                            arrays = {
                                "seed_blob": seed_blob,
                                "weights": _serialize_weights(weights, mode),
                                "basis_blob": basis_blob,
                            }
                            details = dict(model_details, rank=rank, weight_mode=mode)
                            try:
                                score, blob = _candidate(
                                    source,
                                    times,
                                    mask,
                                    epsilon,
                                    arrays,
                                    details,
                                    threads,
                                    nested_budget,
                                    residual_methods,
                                )
                            except (ValueError, MemoryError, OverflowError, np.linalg.LinAlgError):
                                stats["rejected_trials"] += 1
                                continue
                            if score < best_score:
                                best_score, best_blob, chosen_rank, chosen_mode = (
                                    score,
                                    blob,
                                    rank,
                                    mode,
                                )
            blocks.append(best_blob)
            stats["blocks"] += 1
            stats["selected_rank"][str(chosen_rank)] = (
                stats["selected_rank"].get(str(chosen_rank), 0) + 1
            )
            stats["selected_weight_mode"][chosen_mode] = (
                stats["selected_weight_mode"].get(chosen_mode, 0) + 1
            )
            selected_arrays, _ = common.deserialize_component(
                best_blob, max_work_bytes=nested_budget
            )
            _, residual_metadata = common.deserialize_component(
                selected_arrays["residual_blob"], max_work_bytes=nested_budget
            )
            stats["zero_tracks"] += int(residual_metadata.get("zero_tracks", 0))
            stats["active_tracks"] += int(residual_metadata.get("active_tracks", 0))
            stats["shared_basis_curves"] += chosen_rank
            if chosen_rank:
                stats["shared_model_tracks"] += int(mask.any(axis=1).sum())
    return common.pack_blocks(
        blocks, order, list(X.shape), method, stats=stats, block_size=block_size
    )


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=DEFAULT_MAX_WORK_BYTES):
    """Decode stored models/residuals; no original positions or SVD is needed."""
    from trajectory_codec.native import hybrid_common as common

    valid = np.asarray(valid)
    times = np.asarray(times, np.float64)
    shape = details.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[:2] != list(valid.shape)
        or shape[2] not in (2, 3)
        or valid.dtype != np.bool_
    ):
        raise ValueError("invalid spatial basis output dimensions")
    if times.shape != (shape[1],) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("invalid spatial basis timestamps")
    if not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 8:
        raise ValueError("threads must be in [1,8]")
    if not isinstance(max_work_bytes, (int, np.integer)) or max_work_bytes < 1:
        raise ValueError("max_work_bytes must be positive")
    need = math.prod(shape) * 48 + valid.size * 24 + (2 << 20)
    if need >= max_work_bytes:
        raise MemoryError("spatial basis decoded workspace exceeds max_work_bytes")
    order, blocks = common.unpack_blocks(arrays, details, max_work_bytes=max_work_bytes)
    block_size = details.get("block_size")
    if not isinstance(block_size, int) or not 1 <= block_size <= 256:
        raise ValueError("invalid spatial basis block size")
    if len(blocks) != math.ceil(shape[0] / block_size):
        raise ValueError("spatial basis block count mismatch")
    result = np.full(tuple(shape), np.nan, np.float64)
    with threadpool_limits(limits=1):
        for index, blob in enumerate(blocks):
            ids = order[index * block_size : (index + 1) * block_size]
            model, config = common.deserialize_component(blob, max_work_bytes=max_work_bytes - need)
            if config.get("shape") != [len(ids), shape[1], shape[2]]:
                raise ValueError("spatial basis block shape mismatch")
            block = _decode_block(model, config, times, valid[ids], threads, max_work_bytes - need)
            if block.shape != (len(ids), shape[1], shape[2]):
                raise ValueError("spatial basis residual output shape mismatch")
            result[ids] = block
    result[~valid] = np.nan
    return result
