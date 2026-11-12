"""Bounded local motion anchors with temporally sparse correction curves.

Only known source sample times are constrained. Filled anchor gaps are auxiliary
predictors; they do not create observations or bridge gaps in the target mask.
The correction is formed against the serialized, decoded predictor.
"""

from __future__ import annotations

import math
import numpy as np

from trajectory_codec.native import temporal
from trajectory_codec.native import hybrid_common as common

METHODS = ('spatial-anchors', 'spatial-anchors-blend')


def _validate(
    X, times, valid, epsilon, block_size, anchor_counts, selectors, threads, max_work_bytes
):
    X, times, valid = np.asarray(X), np.asarray(times, np.float64), np.asarray(valid)
    if (
        X.ndim != 3
        or min(X.shape) < 1
        or X.shape[2] not in (2, 3)
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
    ):
        raise ValueError('Expected nonempty float32/float64 (tracks,frames,2 or 3) positions')
    if valid.dtype != np.bool_ or valid.shape != X.shape[:2]:
        raise ValueError('Invalid visibility mask')
    if (
        times.shape != (X.shape[1],)
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError('Times must be finite and strictly increasing')
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('block_size must be in [1,256]')
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('threads must be in [1,8]')
    if type(max_work_bytes) is not int or max_work_bytes < 1:
        raise ValueError('max_work_bytes must be positive')
    counts = tuple(sorted(set(anchor_counts)))
    if len(counts) > 4 or any(type(k) is not int or not 1 <= k <= 8 for k in counts):
        raise ValueError('At most four anchor counts, each in [1,8], are allowed')
    selectors = tuple(dict.fromkeys(selectors))
    if (
        not selectors
        or len(selectors) > 2
        or any(s not in ('spatial', 'motion') for s in selectors)
    ):
        raise ValueError('selectors must contain spatial and/or motion')
    M, T, D = X.shape
    if T > 4096:
        raise ValueError('frame count exceeds bounded temporal model cap 4096')
    # Nested packet headers and joining/packing copies cost O(block count),
    # independently of the number of coordinate samples (notably for T=1).
    estimate = (
        X.size * 64
        + min(M, block_size) * T * D * 192
        + (8 << 20)
        + ((M + block_size - 1) // block_size) * 32768
    )
    if estimate > max_work_bytes:
        raise MemoryError(
            'Anchor workspace exceeds max_work_bytes; use smaller outer packets/blocks'
        )
    # Reject oversized packets before allocating source-sized validation masks.
    for first in range(0, M, block_size):
        if not np.all(
            np.isfinite(X[first : first + block_size][valid[first : first + block_size]])
        ):
            raise ValueError('A visible position is not finite')
    return X, times, valid, counts, selectors


def _filled_displacements(X, times, valid, seed):
    """Finite auxiliary motion, linearly filled only for predictor construction."""
    B, T, D = X.shape
    motion = np.zeros((B, T, D), np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        for i in range(B):
            keep = np.flatnonzero(valid[i])
            if not len(keep):
                continue
            for axis in range(D):
                values = X[i, keep, axis].astype(np.float64) - float(seed[i, axis])
                if not np.all(np.isfinite(values)):
                    return None
                motion[i, :, axis] = np.interp(times, times[keep], values)
    return motion if np.all(np.isfinite(motion)) else None


def _representatives(seed, motion, count, selector, visible):
    """Farthest-point representatives: O(B K F), never a B-by-B matrix."""
    candidates = np.flatnonzero(np.any(visible, axis=1))
    if not len(candidates):
        return np.empty(0, np.int64)
    count = min(count, len(candidates))
    if selector == 'spatial':
        descriptor = seed[candidates].astype(np.float64)
    else:
        probes = np.unique(np.linspace(0, motion.shape[1] - 1, min(8, motion.shape[1])).astype(int))
        sampled = motion[candidates][:, probes]
        scale = float(np.max(np.abs(sampled), initial=0))
        sampled = sampled / max(scale, 1.0)
        descriptor = (sampled - sampled[:, :1]).reshape(len(candidates), -1)
    scale = float(np.max(np.abs(descriptor), initial=0))
    descriptor = descriptor / max(scale, 1.0)
    center = np.mean(descriptor, axis=0)
    first = int(np.argmin(np.sum((descriptor - center) ** 2, axis=1)))
    chosen = [first]
    distance = np.sum((descriptor - descriptor[first]) ** 2, axis=1)
    for _ in range(1, count):
        distance[chosen] = -1
        next_index = int(np.argmax(distance))
        chosen.append(next_index)
        distance = np.minimum(distance, np.sum((descriptor - descriptor[next_index]) ** 2, axis=1))
    return candidates[np.asarray(chosen)]


def _mapping(X, valid, seed, anchors, blend):
    """Bounded pair interpolation fitted at observations, then serialized float32."""
    B, _, _ = X.shape
    K = len(anchors)
    pairs = np.full((B, 2), 255, np.uint8)
    weights = np.ones(B, np.float32)
    if not K:
        return pairs, weights
    for i in range(B):
        keep = np.flatnonzero(valid[i])
        if not len(keep):
            continue
        with np.errstate(over='ignore', invalid='ignore'):
            target = X[i, keep].astype(np.float64) - seed[i].astype(np.float64)
            candidates = anchors[:, keep] - anchors[:, keep[:1]]
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(candidates)):
            return None
        scale = max(
            float(np.max(np.abs(target), initial=0)),
            float(np.max(np.abs(candidates), initial=0)),
            1.0,
        )
        target = target / scale
        candidates = candidates / scale
        costs = np.sum((candidates - target) ** 2, axis=(1, 2))
        best = int(np.argmin(costs))
        pairs[i, 0] = best
        if not blend or K < 2:
            continue
        best_cost = float(costs[best])
        # All <=28 pairs are bounded independently of the number of tracks.
        for a in range(K):
            for b in range(a + 1, K):
                direction = candidates[a] - candidates[b]
                denominator = float(np.sum(direction * direction))
                if denominator <= 0:
                    continue
                alpha = float(
                    np.float32(
                        np.clip(np.sum((target - candidates[b]) * direction) / denominator, 0, 1)
                    )
                )
                cost = float(
                    np.sum((alpha * candidates[a] + (1 - alpha) * candidates[b] - target) ** 2)
                )
                if cost < best_cost:
                    best_cost = cost
                    pairs[i] = (a, b)
                    weights[i] = alpha
    return pairs, weights


def _predict(seed, anchors, pairs, weights, valid):
    B, T = valid.shape
    D = seed.shape[1]
    predictor = np.broadcast_to(seed[:, None, :].astype(np.float64), (B, T, D)).copy()
    for i in range(B):
        keep = np.flatnonzero(valid[i])
        a, b = (int(n) for n in pairs[i])
        if not len(keep) or a == 255:
            continue
        motion = anchors[a]
        if b != 255:
            alpha = float(weights[i])
            motion = alpha * motion + (1 - alpha) * anchors[b]
        # A track can first appear halfway through a clip. Its exact seed belongs
        # to that time, rather than to the first global frame.
        predictor[i] += motion - motion[keep[0]]
    return predictor


def _block(
    X,
    times,
    valid,
    epsilon,
    count,
    selector,
    blend,
    seed,
    motion,
    threads,
    max_work_bytes,
    residual_methods,
    seed_blob=None,
):
    if seed_blob is None:
        sa, sd, seed = common.encode_seeds(X, valid, epsilon, quantization_ratio=0.0)
        seed_blob = common.serialize_component(sa, sd)
    if count:
        chosen = _representatives(seed, motion, count, selector, valid)
        count = len(chosen)
    else:
        chosen = np.empty(0, np.int64)
    if count:
        if epsilon * 0.5 == 0:
            return None
        anchor_source = motion[chosen]
        anchor_valid = np.ones(anchor_source.shape[:2], bool)
        anchor_arrays, anchor_details = temporal.encode(
            anchor_source,
            times,
            anchor_valid,
            epsilon * 0.5,
            method='greedy-mixed',
            threads=threads,
            max_work_bytes=max_work_bytes,
        )
        anchor_blob = common.serialize_component(anchor_arrays, anchor_details)
        # Decode the bytes, not an unquantized model retained in encoder state.
        aa, ad = common.deserialize_component(anchor_blob, max_work_bytes=max_work_bytes)
        anchors = temporal.decode(
            aa, ad, times, anchor_valid, threads=threads, max_work_bytes=max_work_bytes
        )
    else:
        anchor_blob = b''
        anchors = np.empty((0, X.shape[1], X.shape[2]), np.float64)
    mapping = _mapping(X, valid, seed, anchors, blend)
    if mapping is None:
        return None
    pairs, weights = mapping
    with np.errstate(over='ignore', invalid='ignore'):
        predictor = _predict(seed, anchors, pairs, weights, valid)
    if not np.all(np.isfinite(predictor[valid])):
        return None
    residual_arrays, residual_details = common.encode_residual(
        X,
        predictor,
        times,
        valid,
        epsilon,
        threads=threads,
        max_work_bytes=max_work_bytes,
        methods=residual_methods,
    )
    residual_blob = common.serialize_component(residual_arrays, residual_details)
    arrays = {
        'seed_blob': np.frombuffer(seed_blob, np.uint8),
        'pairs': pairs,
        'weights': weights,
        'anchors': np.frombuffer(anchor_blob, np.uint8),
        'residual': np.frombuffer(residual_blob, np.uint8),
    }
    details = dict(
        v=1,
        shape=list(X.shape),
        model='local-anchor-motion',
        anchors=count,
        selector=selector if count else 'seed-only',
        blend=bool(blend and count > 1),
    )
    return arrays, details


def encode(
    X,
    times,
    valid,
    epsilon,
    method='spatial-anchors',
    *,
    threads=1,
    max_work_bytes=256 << 20,
    block_size=128,
    anchor_counts=(1, 2, 4),
    selectors=('motion', 'spatial'),
    blend=None,
    seed_quantization_ratio=1.0,
    include_seed_only=True,
    residual_methods=('delta', 'greedy-mixed'),
    **options,
):
    """Choose counted local anchor/residual packets from a fixed bounded family."""
    if options:
        raise TypeError('Unknown anchor options: ' + ', '.join(sorted(options)))
    if method not in METHODS:
        raise ValueError('Unknown spatial anchor method')
    X, times, valid, counts, selectors = _validate(
        X, times, valid, epsilon, block_size, anchor_counts, selectors, threads, max_work_bytes
    )
    if not math.isfinite(float(seed_quantization_ratio)) or not 0 <= seed_quantization_ratio <= 1.8:
        raise ValueError('seed_quantization_ratio must be in [0,1.8]')
    if type(include_seed_only) is not bool:
        raise ValueError('include_seed_only must be bool')
    if blend is not None and type(blend) is not bool:
        raise ValueError('blend must be bool or None')
    if not isinstance(residual_methods, (tuple, list)) or not 1 <= len(residual_methods) <= 3:
        raise ValueError('At most three residual method trials are allowed')
    blend_modes = (False, True) if blend is None else (blend,)
    if method == 'spatial-anchors-blend':
        blend_modes = (True,)
    order = common.spatial_order(X, valid)
    blocks, histogram = [], {}
    total_trials = 0
    aggregate = dict(
        zero_tracks=0,
        active_tracks=0,
        anchor_curves=0,
        anchor_control_points=0,
        anchor_raw_vectors=0,
        residual_spline_control_points=0,
        residual_dense_vectors=0,
        raw_source_vectors=0,
        residual_modes={},
    )
    for start in range(0, len(X), block_size):
        ids = order[start : start + block_size]
        source, mask = X[ids], valid[ids]
        seed_arrays, seed_details, seed = common.encode_seeds(
            source, mask, epsilon, quantization_ratio=float(seed_quantization_ratio)
        )
        seed_blob = common.serialize_component(seed_arrays, seed_details)
        motion = _filled_displacements(source, times, mask, common.seeds(source, mask))
        arrays, details = _block(
            source,
            times,
            mask,
            epsilon,
            0,
            'seed-only',
            False,
            seed,
            motion,
            threads,
            max_work_bytes,
            tuple(residual_methods),
            seed_blob,
        )
        seed_candidate = (common.score(arrays, details), arrays, details)
        best = seed_candidate if include_seed_only or not counts else None
        total_trials += 1
        signatures = set()
        if motion is not None:
            for count in counts:
                for selector in selectors:
                    representatives = _representatives(seed, motion, count, selector, mask)
                    signature = tuple(int(n) for n in representatives)
                    if not signature or signature in signatures:
                        continue
                    signatures.add(signature)
                    for use_blend in blend_modes if len(signature) > 1 else (False,):
                        candidate = _block(
                            source,
                            times,
                            mask,
                            epsilon,
                            count,
                            selector,
                            use_blend,
                            seed,
                            motion,
                            threads,
                            max_work_bytes,
                            tuple(residual_methods),
                            seed_blob,
                        )
                        if candidate is None:
                            continue
                        aa, dd = candidate
                        cost = common.score(aa, dd)
                        total_trials += 1
                        if best is None or cost < best[0]:
                            best = (cost, aa, dd)
        if best is None:
            best = seed_candidate
        _, arrays, details = best
        key = f"k{details['anchors']}-{'blend' if details['blend'] else 'assign'}-{details['selector']}"
        histogram[key] = histogram.get(key, 0) + 1
        ra, rd = common.deserialize_component(arrays['residual'], max_work_bytes=max_work_bytes)
        aggregate['zero_tracks'] += int(rd['zero_tracks'])
        aggregate['active_tracks'] += int(rd['active_tracks'])
        aggregate['anchor_curves'] += int(details['anchors'])
        mode = rd['mode'] if rd['mode'] != 'residual' else 'residual-' + rd['codec']
        aggregate['residual_modes'][mode] = aggregate['residual_modes'].get(mode, 0) + 1
        if len(arrays['anchors']):
            aa, ad = common.deserialize_component(arrays['anchors'], max_work_bytes=max_work_bytes)
            aggregate['anchor_control_points'] += len(aa.get('controls', ()))
            if ad.get('format') == 'raw-fallback':
                aggregate['anchor_raw_vectors'] += len(aa['raw_coordinates'])
        if rd['mode'] == 'raw':
            aggregate['raw_source_vectors'] += len(ra['raw_values'])
        elif rd['mode'] == 'residual':
            aggregate['residual_spline_control_points'] += len(ra.get('r_controls', ()))
            aggregate['residual_dense_vectors'] += len(ra.get('r_values', ())) + len(
                ra.get('r_raw_coordinates', ())
            )
        blocks.append(common.serialize_component(arrays, details))
    return common.pack_blocks(
        blocks,
        order,
        X.shape,
        method,
        stats=dict(selected=histogram, trials=total_trials, **aggregate),
        block_size=block_size,
    )


def _decode_block(arrays, details, times, valid, threads, max_work_bytes):
    shape = tuple(details.get('shape', ()))
    if details.get('v') != 1 or details.get('model') != 'local-anchor-motion':
        raise ValueError('Unknown anchor block schema')
    if len(shape) != 3 or shape[:2] != valid.shape or shape[2] not in (2, 3):
        raise ValueError('Malformed anchor block shape')
    B, T, D = shape
    seed_arrays, seed_details = common.deserialize_component(
        arrays['seed_blob'], max_work_bytes=max_work_bytes
    )
    if seed_details.get('shape') != [B, D]:
        raise ValueError('Seed dimensions differ from anchor block')
    seed = common.decode_seeds(seed_arrays, seed_details)
    pairs, weights = arrays['pairs'], arrays['weights']
    K = details.get('anchors')
    if (
        type(K) is not int
        or not 0 <= K <= 8
        or seed.shape != (B, D)
        or seed.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or not np.all(np.isfinite(seed))
        or pairs.shape != (B, 2)
        or pairs.dtype != np.uint8
        or weights.shape != (B,)
        or weights.dtype != np.float32
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or np.any(weights > 1)
        or np.any((pairs != 255) & (pairs >= K))
        or np.any((pairs[:, 0] == 255) & (pairs[:, 1] != 255))
    ):
        raise ValueError('Malformed serialized anchor mapping')
    for name in ('seed_blob', 'anchors', 'residual'):
        if arrays[name].dtype != np.uint8 or arrays[name].ndim != 1:
            raise ValueError('Malformed nested anchor stream')
    if K:
        aa, ad = common.deserialize_component(arrays['anchors'], max_work_bytes=max_work_bytes)
        anchors = temporal.decode(
            aa, ad, times, np.ones((K, T), bool), threads=threads, max_work_bytes=max_work_bytes
        )
        if anchors.shape != (K, T, D) or not np.all(np.isfinite(anchors)):
            raise ValueError('Malformed decoded anchor model')
    else:
        if len(arrays['anchors']):
            raise ValueError('Unexpected zero-anchor model stream')
        anchors = np.empty((0, T, D), np.float64)
    predictor = _predict(seed, anchors, pairs, weights, valid)
    ra, rd = common.deserialize_component(arrays['residual'], max_work_bytes=max_work_bytes)
    result = common.decode_residual(
        ra, rd, predictor, times, valid, threads=threads, max_work_bytes=max_work_bytes
    )
    if result.shape != shape:
        raise ValueError('Residual decoder returned wrong anchor block shape')
    return result


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=256 << 20):
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('threads must be in [1,8]')
    shape = tuple(details.get('shape', ()))
    if len(shape) != 3 or shape[:2] != valid.shape or shape[2] not in (2, 3):
        raise ValueError('Malformed anchor packet shape')
    block_size = details.get('block_size')
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('Invalid anchor block size')
    if (
        math.prod(shape) * 32 + (8 << 20) + ((shape[0] + block_size - 1) // block_size) * 32768
        > max_work_bytes
    ):
        raise MemoryError('Decoded anchor workspace exceeds max_work_bytes')
    order, blobs = common.unpack_blocks(arrays, details, max_work_bytes=max_work_bytes)
    result = np.full(shape, np.nan, np.float64)
    for index, blob in enumerate(blobs):
        ids = order[index * block_size : (index + 1) * block_size]
        aa, dd = common.deserialize_component(blob, max_work_bytes=max_work_bytes)
        result[ids] = _decode_block(
            aa, dd, np.asarray(times, np.float64), valid[ids], threads, max_work_bytes
        )
    result[~valid] = np.nan
    return result
