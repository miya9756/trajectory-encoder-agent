"""Bounded predictive layout/order ablations with the shared audited quantizer."""

from __future__ import annotations

import numpy as np
from trajectory_codec.native import baselines
from trajectory_codec import container

METHODS = ('delta2-shuffle', 'adaptive-delta', 'auto-predict')
DEFAULT_MAX_WORK_BYTES = 256 << 20


def _guard(X, valid, max_work_bytes, multiplier=96):
    if not isinstance(max_work_bytes, int) or max_work_bytes < 1:
        raise ValueError('max_work_bytes must be positive')
    shape = np.shape(X)
    if len(shape) != 3 or shape[2] not in (2, 3) or tuple(np.shape(valid)) != shape[:2]:
        raise ValueError('Expected (tracks,frames,2 or3) positions and matching validity')
    required = int(np.prod(shape)) * multiplier + shape[0] * shape[1] * 16 + (1 << 20)
    if required > max_work_bytes:
        raise MemoryError(
            f'Predictive workspace estimate {required} exceeds max_work_bytes={max_work_bytes}; stream smaller chunks'
        )


def _shuffle_encode(X, times, valid, epsilon):
    arrays, details = baselines.encode(X, times, valid, epsilon, method='delta2')
    details = dict(details, method='delta2-shuffle')
    if details.get('raw_fallback'):
        return arrays, details
    values = np.ascontiguousarray(arrays['values'])
    details['integer_dtype'] = values.dtype.str
    return {'values': values.view(np.uint8).reshape(-1, values.dtype.itemsize).T.copy()}, details


def _shuffle_decode(arrays, details, times, valid):
    base_details = dict(details, method='delta2')
    if details.get('raw_fallback'):
        return baselines.decode(arrays, base_details, times, valid)
    dtype = np.dtype(details['integer_dtype'])
    if dtype.kind != 'i' or dtype.itemsize not in (4, 8):
        raise ValueError('Invalid shuffled integer dtype')
    values = np.asarray(arrays['values'])
    D = int(details['shape'][2])
    if values.dtype != np.uint8 or values.shape != (dtype.itemsize, int(valid.sum()) * D):
        raise ValueError('Malformed shuffled predictor bytes')
    restored = np.ascontiguousarray(values.T).ravel().view(dtype).reshape(-1, D)
    return baselines.decode({'values': restored}, base_details, times, valid)


def _adaptive_encode(X, times, valid, epsilon):
    arrays, details = baselines.encode(X, times, valid, epsilon, method='quantized')
    details = dict(details, method='adaptive-delta')
    if details.get('raw_fallback'):
        return arrays, details
    values = arrays['values'].astype(np.int64)
    counts, offsets = baselines._starts(valid)
    residuals = [values] + [baselines._difference(values, counts, order) for order in (1, 2)]
    costs = []
    for residual in residuals:
        # Frozen magnitude proxy: a signed integer code length approximated by
        # log2(1+abs(v)). This is NOT a claim about final Zstd file optimality.
        sample_cost = np.log2(1 + np.abs(residual.astype(np.float64))).sum(axis=1)
        prefix = np.r_[0.0, np.cumsum(sample_cost)]
        costs.append(prefix[offsets[1:]] - prefix[offsets[:-1]])
    modes = np.argmin(np.stack(costs, axis=1), axis=1).astype(np.uint8)
    sample_modes = np.repeat(modes, counts)
    chosen = values.copy()
    for order in (1, 2):
        chosen[sample_modes == order] = residuals[order][sample_modes == order]
    dtype = baselines._integer_type(chosen)
    details['selection'] = 'per-track-log2-magnitude-order-0-1-2'
    return {'modes': modes, 'values': chosen.astype(dtype)}, details


def _adaptive_decode(arrays, details, times, valid):
    if details.get('raw_fallback'):
        return baselines.decode(arrays, dict(details, method='quantized'), times, valid)
    M, T, D = map(int, details['shape'])
    values = np.asarray(arrays['values'])
    modes = np.asarray(arrays['modes'])
    if (
        modes.shape != (M,)
        or modes.dtype.kind not in 'iu'
        or np.any(modes > 2)
        or values.shape != (int(valid.sum()), D)
        or values.dtype.kind != 'i'
        or not np.isfinite(details['q'])
        or details['q'] <= 0
    ):
        raise ValueError('Malformed adaptive predictor payload')
    counts, _ = baselines._starts(valid)
    sample_modes = np.repeat(modes, counts)
    restored = values.astype(np.int64)
    for order in (1, 2):
        selection = sample_modes == order
        if np.any(selection):
            selected_counts = counts[modes == order]
            restored[selection] = baselines._integrate(values[selection], selected_counts, order)
    result = np.full((M, T, D), np.nan, dtype=np.float64)
    result[valid] = restored.astype(np.float64) * float(details['q'])
    return result


def _single_encode(X, times, valid, epsilon, method):
    if method == 'delta2-shuffle':
        return _shuffle_encode(X, times, valid, epsilon)
    if method == 'adaptive-delta':
        return _adaptive_encode(X, times, valid, epsilon)
    return baselines.encode(X, times, valid, epsilon, method=method)


def _single_decode(arrays, details, times, valid):
    if details['method'] == 'delta2-shuffle':
        return _shuffle_decode(arrays, details, times, valid)
    if details['method'] == 'adaptive-delta':
        return _adaptive_decode(arrays, details, times, valid)
    return baselines.decode(arrays, details, times, valid)


def encode(
    X,
    times,
    valid,
    epsilon,
    method='adaptive-delta',
    max_work_bytes=DEFAULT_MAX_WORK_BYTES,
    **options,
):
    if options:
        raise TypeError(f'Unexpected predictor options {sorted(options)}')
    _guard(X, valid, max_work_bytes, multiplier=128 if method == 'auto-predict' else 96)
    if method in ('delta2-shuffle', 'adaptive-delta'):
        return _single_encode(X, times, valid, epsilon, method)
    if method != 'auto-predict':
        raise ValueError(f'Unknown predictive ablation {method!r}')
    candidates = (
        'quantized',
        'delta',
        'delta2',
        'delta2-shuffle',
        'adaptive-delta',
        'field-predict',
        'raw-shuffle-zstd',
    )
    best = None
    for index, candidate in enumerate(candidates):
        arrays, details = _single_encode(X, times, valid, epsilon, candidate)
        # Actual independently decodable candidate packet bytes are a bounded
        # proxy: common timestamps/visibility are added only by the outer API.
        score = len(container.pack(arrays, details, compression='zstd', level=3))
        if best is None or score < best[0]:
            best = (score, arrays, details)
    _, arrays, selected = best
    details = dict(
        method='auto-predict',
        shape=list(X.shape),
        dtype=X.dtype.str,
        selected=selected,
        trials=len(candidates),
        selection='zstd3-packet-proxy-excluding-common-time-and-validity',
    )
    return arrays, details


def decode(arrays, details, times, valid):
    method = details.get('method')
    if method == 'auto-predict':
        selected = details['selected']
        if selected.get('method') not in baselines.METHODS + ('delta2-shuffle', 'adaptive-delta'):
            raise ValueError('Invalid automatic predictor mode')
        if selected.get('shape') != details.get('shape') or selected.get('dtype') != details.get(
            'dtype'
        ):
            raise ValueError('Automatic predictor identity mismatch')
        return _single_decode(arrays, selected, times, valid)
    if method in ('delta2-shuffle', 'adaptive-delta'):
        return _single_decode(arrays, details, times, valid)
    raise ValueError(f'Unknown predictive ablation {method!r}')
