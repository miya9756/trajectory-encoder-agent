"""Local spatial affine motion fields with temporally sparse correction curves.

One time-varying translation/affine field is shared by a bounded spatial tile.
Its coefficient curves are temporal polynomials; a per-track residual corrects
motion boundaries, nonrigid motion, quantized seeds, and model approximation.
"""

from __future__ import annotations
import math
import numpy as np
from threadpoolctl import threadpool_limits
from trajectory_codec.native import temporal
from trajectory_codec.native import hybrid_common as c

METHODS = ('affine-field',)


def _features(seed, degree, center=None, scale=None):
    if degree == 0:
        return np.ones((len(seed), 1)), np.zeros(seed.shape[1]), np.ones(seed.shape[1])
    maximum = np.max(np.abs(seed), axis=0)
    # All geometry is normalized before subtraction to avoid overflow.
    magnitude = np.maximum(maximum, 1.0) if scale is None else scale
    normalized = seed / magnitude
    middle = normalized.mean(axis=0) if center is None else center
    return np.column_stack((np.ones(len(seed)), normalized - middle)), middle, magnitude


def _coefficients(X, valid, seed, F):
    with np.errstate(over='ignore', invalid='ignore'):
        displacement = np.where(valid[..., None], X.astype(np.float64) - seed[:, None, :], 0)
    if not np.all(np.isfinite(displacement)):
        return None
    weight = valid.astype(np.float64)
    with threadpool_limits(limits=1):
        gram = np.einsum('mt,mk,ml->tkl', weight, F, F, optimize=True)
        rhs = np.einsum('mt,mk,mtd->tkd', weight, F, displacement, optimize=True)
        try:
            coefficient = np.linalg.pinv(gram, rcond=1e-8) @ rhs
        except np.linalg.LinAlgError:
            return None
    return coefficient.transpose(1, 0, 2) if np.all(np.isfinite(coefficient)) else None


def _model_predict(arrays, details, times, valid, threads, max_work_bytes):
    sa, sd = c.deserialize_component(arrays['seed_blob'], max_work_bytes)
    if sd.get('shape') != [len(valid), details['shape'][2]]:
        raise ValueError('Seed dimensions differ from affine tile')
    seed = c.decode_seeds(sa, sd)
    if seed.shape != (len(valid), details['shape'][2]):
        raise ValueError('Seed dimensions differ from affine tile')
    degree = details['degree']
    if type(degree) is not int or degree not in (-1, 0, 1):
        raise ValueError('Invalid affine field degree')
    if degree < 0:
        return np.broadcast_to(seed[:, None, :], tuple(details['shape'])).copy()
    center, scale = arrays['center'], arrays['scale']
    if (
        center.shape != (seed.shape[1],)
        or scale.shape != center.shape
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(scale))
        or np.any(scale <= 0)
    ):
        raise ValueError('Invalid affine spatial normalization')
    F, _, _ = _features(seed, degree, center, scale)
    ba, bd = c.deserialize_component(arrays['basis_blob'], max_work_bytes)
    K = 1 if degree == 0 else seed.shape[1] + 1
    if bd.get('shape') != [K, len(times), seed.shape[1]]:
        raise ValueError('Invalid affine temporal basis dimensions')
    curves = temporal.decode(
        ba,
        bd,
        times,
        np.ones((K, len(times)), bool),
        threads=threads,
        max_work_bytes=max_work_bytes,
    )
    with threadpool_limits(limits=1):
        motion = np.einsum('mk,ktd->mtd', F, curves, optimize=True)
    return c.align_motion(motion, seed, valid)


def _candidate(
    X,
    times,
    valid,
    epsilon,
    degree,
    seed_blob,
    seed,
    threads,
    budget,
    residual_methods,
    model_factor,
):
    arrays = {'seed_blob': np.frombuffer(seed_blob, np.uint8)}
    details = dict(v=1, model='local-affine-motion', shape=list(X.shape), degree=int(degree))
    if degree >= 0:
        F, center, scale = _features(seed, degree)
        curves = _coefficients(X, valid, seed, F)
        if curves is None:
            return None
        epsilon_model = float(epsilon) * model_factor / max(float(np.abs(F).sum(axis=1).max()), 1.0)
        if epsilon_model <= 0 or not math.isfinite(epsilon_model):
            return None
        try:
            ba, bd = temporal.encode(
                curves,
                times,
                np.ones(curves.shape[:2], bool),
                epsilon_model,
                method='greedy-mixed',
                threads=threads,
                max_work_bytes=budget,
                quantization_ratio=1.0,
            )
        except (ValueError, MemoryError, OverflowError):
            return None
        arrays.update(
            center=center,
            scale=scale,
            basis_blob=np.frombuffer(c.serialize_component(ba, bd), np.uint8),
        )
        details['model_factor'] = float(model_factor)
    predictor = _model_predict(arrays, details, times, valid, threads, budget)
    ra, rd = c.encode_residual(
        X,
        predictor,
        times,
        valid,
        epsilon,
        threads=threads,
        max_work_bytes=budget,
        methods=residual_methods,
    )
    arrays['residual_blob'] = np.frombuffer(c.serialize_component(ra, rd), np.uint8)
    details.update(
        active_tracks=rd['active_tracks'], zero_tracks=rd['zero_tracks'], residual_mode=rd['mode']
    )
    return arrays, details


def encode(
    X,
    times,
    valid,
    epsilon,
    method='affine-field',
    *,
    threads=1,
    max_work_bytes=256 << 20,
    block_size=128,
    degrees=(0, 1),
    model_factor=0.5,
    seed_quantization_ratio=1.0,
    residual_methods=('delta', 'greedy-mixed'),
    **options,
):
    if options:
        raise TypeError('Unknown affine-field options: ' + ','.join(sorted(options)))
    if method not in METHODS:
        raise ValueError('Unknown affine-field method')
    X = np.asarray(X)
    valid = np.asarray(valid)
    times = np.asarray(times, np.float64)
    required = c.guard(X.shape, max_work_bytes, multiplier=176)
    if (
        type(threads) is not int
        or not 1 <= threads <= 8
        or type(block_size) is not int
        or not 1 <= block_size <= 256
    ):
        raise ValueError('Affine field requires <=8 threads and <=256 tracks per tile')
    if required + ((len(X) + block_size - 1) // block_size) * 32768 > max_work_bytes:
        raise MemoryError('Affine field packet headers/copies exceed workspace budget')
    if (
        X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or valid.dtype != bool
        or valid.shape != X.shape[:2]
        or times.shape != (X.shape[1],)
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
        or not np.all(np.isfinite(X[valid]))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('Invalid affine field input')
    degrees = tuple(dict.fromkeys(degrees))
    if (
        not degrees
        or len(degrees) > 2
        or any(type(d) is not int or d not in (0, 1) for d in degrees)
    ):
        raise ValueError('Only translation and affine spatial model trials are supported')
    if not 0 < model_factor <= 2:
        raise ValueError('Invalid model error factor')
    if X.shape[1] > 4096:
        raise ValueError('Frame count exceeds bounded cap4096')
    order = c.spatial_order(X, valid)
    blocks = []
    hist = {}
    active = zero = trials = 0
    for first in range(0, len(X), block_size):
        ids = order[first : first + block_size]
        source, mask = X[ids], valid[ids]
        sa, sd, seed = c.encode_seeds(source, mask, epsilon, seed_quantization_ratio)
        seed_blob = c.serialize_component(sa, sd)
        a, d = _candidate(
            source,
            times,
            mask,
            epsilon,
            -1,
            seed_blob,
            seed,
            threads,
            max_work_bytes,
            residual_methods,
            model_factor,
        )
        best = (c.score(a, d), a, d)
        trials += 1
        for degree in degrees:
            candidate = _candidate(
                source,
                times,
                mask,
                epsilon,
                degree,
                seed_blob,
                seed,
                threads,
                max_work_bytes,
                residual_methods,
                model_factor,
            )
            if candidate is None:
                continue
            a, d = candidate
            cost = c.score(a, d)
            trials += 1
            if cost < best[0]:
                best = (cost, a, d)
        _, a, d = best
        blocks.append(c.serialize_component(a, d))
        key = ('seed', 'translation', 'affine')[d['degree'] + 1]
        hist[key] = hist.get(key, 0) + 1
        active += d['active_tracks']
        zero += d['zero_tracks']
    return c.pack_blocks(
        blocks,
        order,
        X.shape,
        method,
        stats=dict(selected=hist, trials=trials, active_tracks=active, zero_tracks=zero),
        block_size=block_size,
    )


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=256 << 20):
    if details.get('method') not in METHODS:
        raise ValueError('Unknown affine field stream')
    required = c.guard(details['shape'], max_work_bytes, multiplier=176)
    block_size = details.get('block_size')
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('Invalid affine field block size')
    if required + ((details['shape'][0] + block_size - 1) // block_size) * 32768 > max_work_bytes:
        raise MemoryError('Affine field packet headers/copies exceed workspace budget')
    order, blocks = c.unpack_blocks(arrays, details, max_work_bytes)
    shape = tuple(details['shape'])
    result = np.full(shape, np.nan, np.float64)
    for index, blob in enumerate(blocks):
        first = index * details['block_size']
        ids = order[first : first + details['block_size']]
        mask = valid[ids]
        a, d = c.deserialize_component(blob, max_work_bytes)
        if (
            d.get('v') != 1
            or d.get('model') != 'local-affine-motion'
            or d.get('shape') != [len(ids), shape[1], shape[2]]
        ):
            raise ValueError('Affine tile dimensions differ')
        predictor = _model_predict(a, d, times, mask, threads, max_work_bytes)
        ra, rd = c.deserialize_component(a['residual_blob'], max_work_bytes)
        result[ids] = c.decode_residual(
            ra, rd, predictor, times, mask, threads=threads, max_work_bytes=max_work_bytes
        )
    return result
