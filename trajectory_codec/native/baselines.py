"""Lossless and quantized predictive baselines, including spatial coherence."""

from __future__ import annotations

import math
import numpy as np

METHODS = ('raw', 'raw-zstd', 'raw-shuffle-zstd', 'quantized', 'delta', 'delta2', 'field-predict')


def _integer_type(a):
    peak = max(abs(float(np.min(a))), abs(float(np.max(a)))) if a.size else 0.0
    if not np.isfinite(peak) or peak >= 2.0**57:
        raise ValueError('Quantized coordinates exceed safe integer range')
    return np.dtype('<i4') if peak < 2.0**29 else np.dtype('<i8')


def _starts(valid):
    counts = valid.sum(axis=1, dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)]
    return counts, offsets


def _difference(values, counts, order):
    offsets = np.r_[0, np.cumsum(counts)]
    result = values.copy()
    for _ in range(order):
        previous = result.copy()
        result[1:] = previous[1:] - previous[:-1]
        starts = offsets[:-1][counts > 0]
        result[starts] = previous[starts]
    return result


def _integrate(values, counts, order):
    offsets = np.r_[0, np.cumsum(counts)]
    result = values.astype(np.int64)
    for _ in range(order):
        result = np.cumsum(result, axis=0, dtype=np.int64)
        nonempty = counts > 0
        starts = offsets[:-1][nonempty]
        before = np.zeros((len(counts), result.shape[1]), dtype=np.int64)
        prior = starts > 0
        before[np.flatnonzero(nonempty)[prior]] = result[starts[prior] - 1]
        result -= np.repeat(before, counts, axis=0)
    return result


def _morton(seed):
    dims = seed.shape[1]
    low, high = seed.min(axis=0), seed.max(axis=0)
    normalized = np.clip((seed - low) / np.maximum(high - low, 1e-30), 0, 1)
    bins = np.rint(normalized * 1023).astype(np.uint64)
    codes = np.zeros(len(seed), dtype=np.uint64)
    for bit in range(10):
        for axis in range(dims):
            codes |= ((bins[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(
                bit * dims + axis
            )
    return np.argsort(codes, kind='stable').astype(np.int32)


def encode(X, times, valid, epsilon, method='delta2', **options):
    if method not in METHODS:
        raise ValueError('Unknown predictive codec: ' + method)
    values = np.ascontiguousarray(X[valid])
    details = dict(shape=list(X.shape), dtype=X.dtype.str, method=method)
    if method in ('raw', 'raw-zstd'):
        return {'values': values}, details
    if method == 'raw-shuffle-zstd':
        shuffled = values.view(np.uint8).reshape(-1, values.dtype.itemsize).T.copy()
        return {'values': shuffled}, details
    # Quantize in source units, preserving a 5% margin for decode rounding.
    q = float(epsilon) * 1.9 / math.sqrt(X.shape[2])
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        quantized = np.rint(values.astype(np.float64) / q)
    try:
        if quantized.size and np.max(np.abs(quantized)) >= 2.0**53:
            raise ValueError('Quantization exceeds exact integer precision')
        dtype = _integer_type(quantized)
    except ValueError:
        details['raw_fallback'] = True
        return {'values': values}, details
    quantized = quantized.astype(dtype)
    with np.errstate(over='ignore', invalid='ignore'):
        decoded = (quantized.astype(np.float64) * q).astype(X.dtype).astype(np.float64)
        errors = np.linalg.norm(decoded - values.astype(np.float64), axis=1)
    if not np.all(np.isfinite(errors)) or np.any(errors > epsilon):
        details['raw_fallback'] = True
        return {'values': values}, details
    details['q'] = q
    if method == 'quantized':
        return {'values': quantized}, details
    counts, offsets = _starts(valid)
    if method in ('delta', 'delta2'):
        order = 1 if method == 'delta' else 2
        delta = _difference(quantized.astype(np.int64), counts, order)
        dtype = _integer_type(delta)
        return {'values': delta.astype(dtype)}, details
    M, T, D = X.shape
    dense = np.zeros((M, T, D), dtype=np.int64)
    dense[valid] = quantized
    seeds = np.zeros((M, D), dtype=np.int64)
    nonempty = counts > 0
    seeds[nonempty] = quantized[offsets[:-1][nonempty]]
    order = _morton(seeds.astype(np.float64)) if M else np.empty(0, np.int32)
    displacement = dense - seeds[:, None, :]
    displacement[~valid] = 0
    field = displacement[order]
    temporal = np.diff(field, axis=1, prepend=np.zeros((M, 1, D), np.int64))
    lorenzo = np.diff(temporal, axis=0, prepend=np.zeros((1, T, D), np.int64))
    dtype = _integer_type(lorenzo)
    return {
        'seeds': seeds.astype(_integer_type(seeds)),
        'order': order,
        'values': lorenzo.astype(dtype),
    }, details


def decode(arrays, details, times, valid):
    M, T, D = details['shape']
    result = np.full((M, T, D), np.nan, dtype=np.float64)
    method = details['method']
    if details.get('raw_fallback'):
        result[valid] = arrays['values']
        return result
    values = arrays['values']
    if method in ('raw', 'raw-zstd'):
        result[valid] = values
    elif method == 'raw-shuffle-zstd':
        restored = np.ascontiguousarray(values.T).ravel().view(np.dtype(details['dtype']))
        result[valid] = restored.reshape(-1, D)
    elif method == 'quantized':
        result[valid] = values.astype(np.float64) * details['q']
    elif method in ('delta', 'delta2'):
        counts, _ = _starts(valid)
        restored = _integrate(values, counts, 1 if method == 'delta' else 2)
        result[valid] = restored.astype(np.float64) * details['q']
    elif method == 'field-predict':
        order = arrays['order']
        if (
            order.shape != (M,)
            or order.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(order), np.arange(M))
            or values.shape != (M, T, D)
            or arrays['seeds'].shape != (M, D)
        ):
            raise ValueError('Malformed spatial predictor arrays')
        field = np.cumsum(np.cumsum(values.astype(np.int64), axis=0), axis=1)
        restored = np.empty_like(field)
        restored[arrays['order']] = field
        restored += arrays['seeds'][:, None, :]
        result[valid] = restored[valid].astype(np.float64) * details['q']
    else:
        raise ValueError('Unknown predictive codec in packet')
    return result
