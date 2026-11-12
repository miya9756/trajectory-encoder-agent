"""Shared, bounded records and decoder-referenced residuals for motion fields.

A model is only a predictor. Residuals are formed against its serialized-and-
decoded values, so its approximation error is already included in the residual.
Final positions are audited after casting to the source floating-point dtype.
"""

from __future__ import annotations

import math
import numpy as np

from trajectory_codec.native import baselines, temporal
from trajectory_codec import container

DEFAULT_WORK_BYTES = 256 << 20
RESIDUAL_METHODS = ('delta', 'delta2', 'greedy-mixed', 'dp-mixed', 'grouped-sparse')


def guard(shape, max_work_bytes=DEFAULT_WORK_BYTES, multiplier=144):
    if (
        len(shape) != 3
        or any(int(n) < 1 for n in shape)
        or shape[2] not in (2, 3)
        or not isinstance(max_work_bytes, (int, np.integer))
        or max_work_bytes < 1 << 20
    ):
        raise ValueError('Invalid hybrid shape or memory budget')
    required = math.prod(shape) * multiplier + math.prod(shape[:2]) * 16 + (4 << 20)
    if required > max_work_bytes:
        raise MemoryError('Hybrid packet exceeds workspace budget; use smaller outer batches')
    return required


def seeds(X, valid):
    result = np.zeros((len(X), X.shape[2]), dtype=X.dtype)
    good = np.flatnonzero(valid.any(axis=1))
    if len(good):
        result[good] = X[good, np.argmax(valid[good], axis=1)]
    return result


def encode_seeds(X, valid, epsilon, quantization_ratio=1.0):
    """Serialize predictor seeds before residual construction; no extra error claim."""
    if not 0 <= quantization_ratio <= 1.8:
        raise ValueError('seed quantization ratio must be in [0,1.8]')
    exact = seeds(X, valid)
    details = dict(v=1, shape=list(exact.shape), dtype=exact.dtype.str, quantized=False)
    if quantization_ratio:
        q = float(epsilon) / math.sqrt(X.shape[2]) * float(quantization_ratio)
        nonempty = np.flatnonzero(valid.any(axis=1))
        origin = (
            exact[int(nonempty[0])].astype(np.float64) if len(nonempty) else np.zeros(X.shape[2])
        )
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            k = np.rint((exact.astype(np.float64) - origin) / q)
        if (
            q > 0
            and math.isfinite(q)
            and np.all(np.isfinite(k))
            and np.max(np.abs(k), initial=0) < 2.0**53
        ):
            integer = np.int32 if np.max(np.abs(k), initial=0) < 2.0**29 else np.int64
            arrays = dict(values=k.astype(integer), origin=origin)
            details.update(quantized=True, q=q)
            decoded = decode_seeds(arrays, details)
            if np.all(np.isfinite(decoded)):
                return arrays, details, decoded
    arrays = dict(values=exact)
    details.update(quantized=False)
    return arrays, details, exact.astype(np.float64)


def decode_seeds(arrays, details):
    shape = details.get('shape')
    if (
        details.get('v') != 1
        or not isinstance(shape, list)
        or len(shape) != 2
        or any(type(n) is not int or n < 1 for n in shape)
        or shape[1] not in (2, 3)
    ):
        raise ValueError('Malformed seed model dimensions')
    values = arrays['values']
    if values.shape != tuple(shape):
        raise ValueError('Malformed seed model array')
    if details.get('quantized'):
        q = details['q']
        origin = arrays['origin']
        if (
            not math.isfinite(float(q))
            or q <= 0
            or values.dtype.kind not in 'iu'
            or origin.shape != (shape[1],)
            or not np.all(np.isfinite(origin))
        ):
            raise ValueError('Malformed quantized seed model')
        decoded = values.astype(np.float64) * q + origin
    else:
        if values.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('Malformed exact seed model')
        decoded = values.astype(np.float64)
    if not np.all(np.isfinite(decoded)):
        raise ValueError('Nonfinite seed model')
    return decoded


def spatial_order(X, valid):
    s = seeds(X, valid).astype(np.float64)
    # Scaling first avoids overflow of high-low for extreme, finite coordinates.
    maximum = np.max(np.abs(s), axis=0)
    scaled = s / np.maximum(maximum, 1.0)
    return baselines._morton(scaled)


def align_motion(motion, seed, valid):
    """Rebase a decoded motion model at each target track's first visible time."""
    first = np.argmax(valid, axis=1)
    return (
        np.asarray(motion, np.float64)
        - motion[np.arange(len(motion)), first, None, :]
        + np.asarray(seed, np.float64)[:, None, :]
    )


def filled_displacements(X, valid, seed=None):
    """Finite auxiliary predictor curves, not reconstructed invisible samples."""
    seed = seeds(X, valid) if seed is None else seed
    result = np.zeros(X.shape, np.float64)
    for row in range(len(X)):
        indices = np.flatnonzero(valid[row])
        if not len(indices):
            continue
        for axis in range(X.shape[2]):
            result[row, :, axis] = np.interp(
                np.arange(X.shape[1]),
                indices,
                X[row, indices, axis].astype(np.float64) - seed[row, axis],
            )
    return result


def score(arrays, details):
    """Actual level-3 compressed component proxy; common outer mask/time omitted."""
    return len(container.pack(arrays, details, compression='zstd', level=3))


def serialize_component(arrays, details):
    return container.pack(arrays, details, compression='none')


def deserialize_component(blob, max_work_bytes=DEFAULT_WORK_BYTES):
    if len(blob) > max_work_bytes:
        raise MemoryError('Nested component exceeds packet memory budget')
    return container.unpack(bytes(blob), max_bytes=max_work_bytes)


def _cast_errors(X, pred, valid):
    with np.errstate(over='ignore', invalid='ignore'):
        reconstructed = np.asarray(pred, dtype=X.dtype).astype(np.float64)
        e = np.hypot.reduce(X.astype(np.float64) - reconstructed, axis=2)
    return np.where(valid, e, 0.0)


def _raw(X, valid):
    return {'raw_values': np.ascontiguousarray(X[valid])}, dict(
        v=1,
        shape=list(X.shape),
        dtype=X.dtype.str,
        mode='raw',
        active_tracks=int(valid.any(axis=1).sum()),
        zero_tracks=0,
    )


def encode_residual(
    X,
    predictor,
    times,
    valid,
    epsilon,
    *,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    methods=('delta', 'greedy-mixed'),
    allow_zero=True,
):
    X = np.asarray(X)
    valid = np.asarray(valid)
    predictor = np.asarray(predictor, np.float64)
    guard(X.shape, max_work_bytes)
    if predictor.shape != X.shape or valid.shape != X.shape[:2] or valid.dtype != bool:
        raise ValueError('Residual source/predictor/mask dimensions differ')
    if X.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Residual source must be float32/64')
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError('Residual epsilon must be finite and positive')
    methods = tuple(dict.fromkeys(methods))
    if not 1 <= len(methods) <= 4 or any(m not in RESIDUAL_METHODS for m in methods):
        raise ValueError('Residual methods must be a bounded known list')
    raw, raw_meta = _raw(X, valid)
    if not np.all(np.isfinite(predictor[valid])):
        return raw, raw_meta
    errors = _cast_errors(X, predictor, valid)
    active = np.max(errors, axis=1) > float(epsilon) * 0.999 if allow_zero else valid.any(axis=1)
    active &= valid.any(axis=1)
    active_bits = np.packbits(active, bitorder='little')
    base = dict(
        v=1,
        shape=list(X.shape),
        dtype=X.dtype.str,
        active_tracks=int(active.sum()),
        zero_tracks=int((~active & valid.any(axis=1)).sum()),
    )
    if not np.any(active):
        return {'active': active_bits}, dict(base, mode='zero')
    with np.errstate(over='ignore', invalid='ignore'):
        residual = X[active].astype(np.float64) - predictor[active]
    subset = valid[active]
    if not np.all(np.isfinite(residual[subset])):
        return raw, raw_meta
    # Raw ORIGINAL values are a complete independent fallback; model bytes still
    # count at the caller, which can select an overall baseline mode instead.
    best = (score(raw, raw_meta), raw, raw_meta)
    residual[~subset] = np.nan
    for method in methods:
        if method == 'grouped-sparse':
            from trajectory_codec.native import grouped_sparse

            backend = grouped_sparse
        else:
            backend = baselines if method in ('delta', 'delta2') else temporal
        options = (
            {}
            if backend is baselines
            else dict(
                threads=threads, max_work_bytes=max_work_bytes, quantization_ratio=1.0, max_span=64
            )
        )
        try:
            arrays, meta = backend.encode(
                residual, times, subset, float(epsilon) * 0.95, method=method, **options
            )
            decode_options = (
                {} if backend is baselines else dict(threads=threads, max_work_bytes=max_work_bytes)
            )
            restored = backend.decode(arrays, meta, times, subset, **decode_options)
        except (ValueError, MemoryError, FloatingPointError, OverflowError):
            continue
        candidate = predictor.copy()
        candidate[active] += restored
        errors = _cast_errors(X, candidate, valid)
        if not np.all(np.isfinite(errors)) or np.any(errors > epsilon):
            continue
        coded = {'active': active_bits, **{'r_' + name: array for name, array in arrays.items()}}
        details = dict(base, mode='residual', codec=method, residual=meta, margin=0.95)
        cost = score(coded, details)
        if cost < best[0]:
            best = (cost, coded, details)
        if method == 'grouped-sparse':
            from trajectory_codec.native import temporal_layout

            layout_mask = subset[arrays['track_order']] if meta.get('track_ordered') else subset
            for _, la, ld in temporal_layout.layout_candidates(
                arrays, meta, layout_mask, max_work_bytes=max_work_bytes
            ):
                coded = {
                    'active': active_bits,
                    **{'r_' + name: array for name, array in la.items()},
                }
                details = dict(base, mode='residual', codec=method, residual=ld, margin=0.95)
                cost = score(coded, details)
                if cost < best[0]:
                    best = (cost, coded, details)
    return best[1], best[2]


def decode_residual(
    arrays, details, predictor, times, valid, *, threads=1, max_work_bytes=DEFAULT_WORK_BYTES
):
    shape = tuple(details['shape'])
    guard(shape, max_work_bytes)
    predictor = np.asarray(predictor, np.float64)
    if predictor.shape != shape or valid.shape != shape[:2]:
        raise ValueError('Residual dimensions differ')
    if details.get('v') != 1:
        raise ValueError('Unknown residual schema')
    dtype = np.dtype(details['dtype'])
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Invalid source dtype')
    result = predictor.copy()
    mode = details['mode']
    if mode == 'raw':
        values = arrays['raw_values']
        if values.shape != (int(valid.sum()), shape[2]) or values.dtype != dtype:
            raise ValueError('Malformed raw residual fallback')
        result[valid] = values
    elif mode in ('zero', 'residual'):
        bits = arrays['active']
        if bits.dtype != np.uint8 or bits.shape != ((shape[0] + 7) // 8,):
            raise ValueError('Malformed active-track mask')
        active = np.unpackbits(bits, bitorder='little', count=shape[0]).astype(bool)
        if mode == 'zero' and np.any(active):
            raise ValueError('Zero residual contains active tracks')
        if mode == 'residual':
            method = details['codec']
            if method not in RESIDUAL_METHODS:
                raise ValueError('Unknown residual codec')
            residual_meta = details['residual']
            if residual_meta.get('shape') != [int(active.sum()), shape[1], shape[2]]:
                raise ValueError('Residual active dimensions differ')
            coded = {name[2:]: a for name, a in arrays.items() if name.startswith('r_')}
            if method == 'grouped-sparse':
                from trajectory_codec.native import grouped_sparse

                backend = grouped_sparse
            else:
                backend = baselines if method in ('delta', 'delta2') else temporal
            options = (
                {} if backend is baselines else dict(threads=threads, max_work_bytes=max_work_bytes)
            )
            result[active] += backend.decode(coded, residual_meta, times, valid[active], **options)
    else:
        raise ValueError('Unknown residual mode')
    result[~valid] = np.nan
    if not np.all(np.isfinite(result[valid])):
        raise ValueError('Nonfinite decoded residual result')
    return result


def pack_blocks(blocks, order, shape, method, stats=None, block_size=128):
    if not 1 <= block_size <= 256:
        raise ValueError('block_size must be <=256')
    order = np.asarray(order, dtype=np.int32)
    if order.shape != (shape[0],) or not np.array_equal(np.sort(order), np.arange(shape[0])):
        raise ValueError('Spatial order must be a permutation')
    offsets = np.zeros(len(blocks) + 1, dtype=np.int64)
    for i, b in enumerate(blocks):
        offsets[i + 1] = offsets[i] + len(b)
    if len(blocks) != (shape[0] + block_size - 1) // block_size:
        raise ValueError('Unexpected number of spatial blocks')
    streams = np.frombuffer(b''.join(bytes(b) for b in blocks), dtype=np.uint8).copy()
    details = dict(
        v=1, shape=list(shape), method=method, block_size=int(block_size), stats=stats or {}
    )
    return dict(streams=streams, offsets=offsets, order=order), details


def unpack_blocks(arrays, details, max_work_bytes=DEFAULT_WORK_BYTES):
    if details.get('v') != 1:
        raise ValueError('Unknown spatial-block schema')
    shape = details['shape']
    guard(shape, max_work_bytes)
    block_size = details['block_size']
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('Invalid spatial block size')
    order, offsets, streams = (arrays[k] for k in ('order', 'offsets', 'streams'))
    count = (shape[0] + block_size - 1) // block_size
    if (
        order.dtype.kind not in 'iu'
        or order.shape != (shape[0],)
        or not np.array_equal(np.sort(order), np.arange(shape[0]))
        or offsets.dtype != np.int64
        or offsets.shape != (count + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(streams)
        or np.any(offsets < 0)
        or np.any(offsets > len(streams))
        or np.any(offsets[1:] < offsets[:-1])
        or streams.dtype != np.uint8
        or streams.ndim != 1
        or len(streams) > max_work_bytes
    ):
        raise ValueError('Malformed spatial block layout')
    return order, [streams[int(offsets[i]) : int(offsets[i + 1])] for i in range(count)]
