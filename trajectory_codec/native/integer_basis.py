"""A rank-k linear base stored as integers and rebuilt with exact arithmetic.

The displacement of every vertex from a per-frame centre is approximated by k
shared temporal curves with one coefficient per vertex and curve (principal
components). Both factors are stored as integers:

- each curve at its own power-of-two precision, chosen so that its rounding
  moves no vertex by more than a quarter of the tolerance;
- the coefficients, refitted to the stored curves, in steps of
  ``COEFFICIENT_STEP`` tolerances.

Curves are stored as differences along time and coefficients curve by curve,
both as zigzag bit planes (the layout helper of temporal_layout) under zstd.

The decoder forms the product in 64-bit integers, where it is exact, and then
applies one multiplication and one addition per sample in IEEE double
precision. The base is therefore bit-identical on every machine, which the
caller needs because it stores a bounded correction against this base. The
base itself guarantees no error bound.

Callers serialize and decode this model before forming correction samples.
"""

from __future__ import annotations

import math

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

RANKS = {'basis16': 16, 'basis32': 32, 'basis64': 64}
PROFILES = tuple(RANKS)
MODEL_KIND = 'integer-basis-model'
MAX_MODEL_BYTES = 2 << 20
MAX_BITS = 20
MAX_WEIGHT = 1 << 24
ROW_SLACK = 0.25
COEFFICIENT_STEP = 1.0
_shape = ReferenceRuntime(ReferencePolicy('Integer basis model')).shape


def workspace_bound(shape):
    n, t, _ = _shape(shape)
    return n * t * 3 * 8 * 6 + (16 << 20)


def _rank(shape, profile):
    return min(RANKS[profile], shape[0], 3 * shape[1])


def _metadata(shape, profile, step):
    return dict(
        schema=1,
        kind=MODEL_KIND,
        shape=list(shape),
        profile=profile,
        rank=_rank(shape, profile),
        coefficient_step=step,
        max_curve_bits=MAX_BITS,
        max_weight=MAX_WEIGHT,
        coefficient_step_tolerances=COEFFICIENT_STEP,
        curve_storage='temporal-delta-zigzag-bitplanes',
        weight_storage='curve-major-zigzag-bitplanes',
        arithmetic='int64-product-then-one-f64-scale-and-add',
    )


def _descriptors(shape, rank):
    import numpy as np
    from trajectory_codec.native.temporal_layout import _bitplane_size

    n, t, _ = shape
    word = np.dtype('<i4')
    planes = {'curves': rank * t * 3, 'weights': rank * n}
    result = {
        'centre': ((t, 3), np.dtype('<f4'), t * 12),
        'bits': ((rank,), np.dtype('u1'), rank),
    }
    for name, count in planes.items():
        size = _bitplane_size(count, word)
        result[name] = ((size,), np.dtype('u1'), size)
    return result


def fit_model(X, profile, epsilon, *, max_work_bytes=256 << 20):
    """Return the serialized model for a finite float32 ``X[n, t, 3]``."""
    return fit_models(X, profile, epsilon, (COEFFICIENT_STEP,), max_work_bytes=max_work_bytes)[0]


def fit_models(X, profile, epsilon, factors, *, max_work_bytes=256 << 20):
    """One decomposition, serialized once per coefficient step ``factor * epsilon``.

    A coarser step stores fewer bits per coefficient and leaves more for the
    correction that follows; the caller measures which is smaller. Curves and
    their precision are the same in every model.
    """
    import numpy as np
    from threadpoolctl import threadpool_limits
    from trajectory_codec import container
    from trajectory_codec.native.temporal_layout import _bitplanes

    if (
        not isinstance(X, np.ndarray)
        or X.dtype != np.float32
        or X.ndim != 3
        or profile not in PROFILES
    ):
        raise ValueError('Expected a bounded float32 XYZ field and integer-basis profile')
    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= 256 << 20:
        raise ValueError('Integer basis workspace must be an integer from 1 to 256 MiB')
    factors = tuple(factors)
    if not factors or any(
        isinstance(f, bool) or not isinstance(f, (int, float)) or not 1 <= f <= 64 for f in factors
    ):
        raise ValueError('Coefficient step factors must be numbers from 1 to 64')
    steps = [float(epsilon) * factor for factor in factors]
    if not all(math.isfinite(step) and step > 0 for step in steps):
        raise ValueError('Integer basis needs a finite positive tolerance')
    shape = list(X.shape)
    if workspace_bound(shape) > max_work_bytes:
        raise MemoryError('Integer basis fitting workspace exceeds budget')
    n, t, _ = X.shape
    rank = _rank(shape, profile)
    a = X.reshape(n, 3 * t).astype(np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError('Integer basis requires all source samples finite')
    centre = a.mean(axis=0).astype('<f4')
    a -= centre
    with threadpool_limits(limits=1):
        u, singular, vt = np.linalg.svd(a, full_matrices=False)
        reach = np.abs(u[:, :rank] * singular[:rank]).max(axis=0)
        # A curve entry rounded by half a unit moves a vertex by at most
        # reach * 2**-bits / 2; keep that under ROW_SLACK tolerances.
        with np.errstate(divide='ignore'):
            wanted = np.ceil(np.log2(reach / (2 * ROW_SLACK * float(epsilon))))
        bits = np.clip(np.where(np.isfinite(wanted), wanted, 0), 0, MAX_BITS).astype('u1')
        del u
        curves = np.rint(vt[:rank] * (2.0 ** bits.astype(np.float64))[:, None]).astype('<i4')
        decoded = curves / (2.0 ** bits.astype(np.float64))[:, None]
        # Refit to the curves the decoder will see. Zero curves get zero weight.
        coefficients = np.linalg.lstsq(decoded.T, a.T, rcond=None)[0].T
    stored = _bitplanes(
        np.diff(curves.reshape(rank, t, 3), axis=1, prepend=0).astype('<i4').reshape(-1, 1)
    )
    models = []
    for step in steps:
        weights = np.rint(coefficients / step)
        if not np.all(np.isfinite(weights)) or np.abs(weights).max(initial=0) > MAX_WEIGHT:
            raise ValueError('Integer basis coefficients exceed their exact range')
        by_curve = np.ascontiguousarray(weights.T, dtype='<i4')
        model = container.pack(
            dict(
                centre=centre.reshape(t, 3),
                bits=bits,
                curves=stored,
                weights=_bitplanes(by_curve.reshape(-1, 1)),
            ),
            _metadata(X.shape, profile, step),
            compression='zstd',
            level=19,
        )
        if len(model) > MAX_MODEL_BYTES:
            raise MemoryError('Integer basis model exceeds its packet cap')
        models.append(model)
    return models


def decode_model(blob, shape, profile, budget):
    """Validate a serialized model; return its arrays and the coefficient step."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native.temporal_layout import _unbitplanes

    if profile not in PROFILES:
        raise ValueError('Unknown integer-basis profile')
    shape = _shape(list(shape))
    if type(budget) is not int or not 1 << 20 <= budget <= 256 << 20:
        raise ValueError('Integer basis decode workspace must be from 1 to 256 MiB')
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_MODEL_BYTES:
        raise ValueError('Expected a bounded integer basis model')
    info, descriptors = container.layout(blob, max_arrays=4, max_rank=3)[:2]
    m = info['metadata']
    step = m.get('coefficient_step') if isinstance(m, dict) else None
    if (
        type(step) is not float
        or not math.isfinite(step)
        or step <= 0
        or m != _metadata(shape, profile, step)
    ):
        raise ValueError('Integer basis settings differ from the frozen profile')
    expected = _descriptors(shape, m['rank'])
    raw = sum(row[2] for row in expected.values())
    if descriptors != expected or info['uncompressed_payload_bytes'] != raw:
        raise ValueError('Integer basis numerical descriptors differ')
    if raw * 4 + workspace_bound(shape) > budget:
        raise MemoryError('Integer basis decode workspace exceeds budget')
    arrays, _ = container.unpack(blob, max_bytes=raw)
    n, t, _ = shape
    rank, word = m['rank'], np.dtype('<i4')
    bits = arrays['bits']
    stored = _unbitplanes(arrays['curves'], (rank * t * 3, 1), word).reshape(rank, t, 3)
    weights = _unbitplanes(arrays['weights'], (rank * n, 1), word).reshape(rank, n).T
    curves = np.cumsum(stored.astype(np.int64), axis=1)
    if (
        not np.all(np.isfinite(arrays['centre']))
        or bits.max(initial=0) > MAX_BITS
        or np.any(np.abs(curves) > (np.int64(1) << bits.astype(np.int64))[:, None, None])
        or np.abs(weights.astype(np.int64)).max(initial=0) > MAX_WEIGHT
    ):
        raise ValueError('Integer basis values exceed their exact range')
    weights = np.ascontiguousarray(weights)
    return dict(centre=arrays['centre'], bits=bits, curves=curves, weights=weights), step


def predict(arrays, step):
    """The float64 base, identical wherever IEEE double arithmetic is."""
    import numpy as np

    curves, bits = arrays['curves'], arrays['bits'].astype(np.int64)
    rank, t, _ = curves.shape
    top = int(bits.max(initial=0))
    # Bring every curve to the finest precision; all products and sums below
    # stay under 2**24 * 2**20 * 64 = 2**50 and are exact in int64 and float64.
    aligned = (curves << (top - bits)[:, None, None]).reshape(rank, 3 * t)
    weights = arrays['weights']
    scale = step * 2.0**-top
    centre = arrays['centre'].astype(np.float64).reshape(1, 3 * t)
    predictor = np.empty((len(weights), 3 * t), np.float64)
    for first in range(0, len(weights), 128):
        product = weights[first : first + 128].astype(np.int64) @ aligned
        predictor[first : first + 128] = product.astype(np.float64) * scale + centre
    if not np.all(np.isfinite(predictor)):
        raise ValueError('Integer basis predictor is nonfinite')
    return predictor.reshape(len(weights), t, 3)
