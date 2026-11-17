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
The coefficients can also be serialized as what is left after predicting
each row from earlier rows (``row_prediction``): from the neighbours a caller
passes (the triangles of a mesh), or, with ``nearest``, from the earlier rows
nearest to it in the first ``LEADING`` columns, which are stored as they are
and are close to the rows' positions. The smallest model is returned; the
integers are the same in every storage.

The product of the two factors is exact in 64-bit integers, and the bounds on
rank, curves and coefficients keep it exact in IEEE doubles as well, where the
decoder forms it; one multiplication and one addition per sample follow in
double precision. The base is therefore bit-identical on every machine, which the
caller needs because it stores a bounded correction against this base. The
base itself guarantees no error bound.

The profile ``basis`` has no fixed rank. Its rank is chosen when the model is
fitted, from the spectrum of the field and the correction that will follow
(``spectrum_rank``), and is stored in the model.

Callers serialize and decode this model before forming correction samples.
"""

from __future__ import annotations

import math

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

RANKS = {'basis16': 16, 'basis32': 32, 'basis64': 64}
PROFILES = tuple(RANKS)
# The profile whose rank is computed per field and read from the model.
COMPUTED = 'basis'
MODEL_KIND = 'integer-basis-model'
MAX_MODEL_BYTES = 2 << 20
MAX_BITS = 20
MAX_WEIGHT = 1 << 24
ROW_SLACK = 0.25
COEFFICIENT_STEP = 1.0
WEIGHT_STORAGES = {
    'rows': 'curve-major-zigzag-bitplanes',
    'neighbours': 'earlier-neighbour-mean-residual-curve-major-zigzag-bitplanes',
    'nearest': 'four-nearest-earlier-rows-in-three-leading-columns-mean-residual-curve-major-zigzag-bitplanes',
}
# Columns stored as they are, in which the nearest earlier rows are found.
LEADING = 3
NEAREST = 4
_shape = ReferenceRuntime(ReferencePolicy('Integer basis model')).shape


def workspace_bound(shape):
    n, t, _ = _shape(shape)
    return n * t * 3 * 8 * 6 + (16 << 20)


def _rank(shape, profile):
    return min(RANKS[profile], shape[0], 3 * shape[1])


def _top(shape):
    """The largest rank a computed model may have.

    A product of ``rank`` terms below 2**24 * 2**20 stays at or below 2**53
    up to rank 512, so it is exact in int64 and in float64.
    """
    from trajectory_codec.native.spectrum_rank import MAX_RANK

    return min(MAX_RANK, shape[0], 3 * shape[1])


def _metadata(shape, profile, step, weights='rows', rank=None):
    return dict(
        schema=1,
        kind=MODEL_KIND,
        shape=list(shape),
        profile=profile,
        rank=rank if profile == COMPUTED else _rank(shape, profile),
        coefficient_step=step,
        max_curve_bits=MAX_BITS,
        max_weight=MAX_WEIGHT,
        coefficient_step_tolerances=COEFFICIENT_STEP,
        curve_storage='temporal-delta-zigzag-bitplanes',
        weight_storage=WEIGHT_STORAGES[weights],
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


def fit_model(X, profile, epsilon, **options):
    """Return the serialized model for a finite float32 ``X[n, t, 3]``."""
    return fit_models(X, profile, epsilon, (COEFFICIENT_STEP,), **options)[0]


def fit_models(X, profile, epsilon, factors, **options):
    """``iter_models`` as a list."""
    return list(iter_models(X, profile, epsilon, factors, **options))


def _nearest(weights):
    """Leading columns as they are, the others against their nearest earlier rows."""
    import numpy as np
    from trajectory_codec import row_prediction

    graph = row_prediction.nearest_earlier(weights[:, :LEADING], NEAREST)
    return np.concatenate(
        [weights[:, :LEADING], row_prediction.residuals(weights[:, LEADING:], graph)], axis=1
    )


def iter_models(
    X,
    profile,
    epsilon,
    factors,
    *,
    max_work_bytes=256 << 20,
    neighbours=None,
    nearest=False,
    correction_step=None,
    record=None,
):
    """One decomposition, serialized once per coefficient step ``factor * epsilon``.

    A coarser step stores fewer bits per coefficient and leaves more for the
    correction that follows; the caller measures which is smaller and need not
    ask for every step. Curves and their precision are the same in every
    model. ``neighbours`` is a ``row_prediction`` graph of the rows (decoding
    then needs the same graph) and ``nearest`` allows the graph the decoder
    builds itself. The storage is the one whose model is smallest at the first
    step, and the later steps keep it.

    The profile ``basis`` needs ``correction_step``, the lattice of the
    correction that will follow: its rank is the one with the smallest
    estimated model and corrections over these steps. ``record``, a dict,
    receives what was estimated.
    """
    import numpy as np
    from threadpoolctl import threadpool_limits
    from trajectory_codec import container, row_prediction
    from trajectory_codec.native.temporal_layout import _bitplanes

    if (
        not isinstance(X, np.ndarray)
        or X.dtype != np.float32
        or X.ndim != 3
        or profile not in PROFILES + (COMPUTED,)
    ):
        raise ValueError('Expected a bounded float32 XYZ field and integer-basis profile')
    computed = profile == COMPUTED
    if computed != (correction_step is not None) or (
        computed and not (math.isfinite(correction_step) and correction_step > 0)
    ):
        raise ValueError('A computed rank needs the correction step, and only it does')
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
    rank = _top(shape) if computed else _rank(shape, profile)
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
        curves = np.rint(vt[:rank] * (2.0 ** bits.astype(np.float64))[:, None]).astype('<i4')
        if computed:
            from trajectory_codec.native import spectrum_rank

            projected = u[:, :rank] * singular[:rank]
            del u
            rank, estimate = spectrum_rank.choose(
                a,
                projected,
                curves,
                bits,
                float(epsilon),
                factors,
                float(correction_step),
                max_model_bytes=MAX_MODEL_BYTES,
            )
            del projected
            if record is not None:
                record.update(estimate)
            bits, curves = bits[:rank], curves[:rank]
        else:
            del u
        decoded = curves / (2.0 ** bits.astype(np.float64))[:, None]
        # Refit to the curves the decoder will see. Zero curves get zero weight.
        coefficients = np.linalg.lstsq(decoded.T, a.T, rcond=None)[0].T
    stored = _bitplanes(
        np.diff(curves.reshape(rank, t, 3), axis=1, prepend=0).astype('<i4').reshape(-1, 1)
    )
    storages = ('rows',)
    if neighbours is not None:
        storages += ('neighbours',)
    if nearest and rank > LEADING:
        storages += ('nearest',)
    for step in steps:
        weights = np.rint(coefficients / step)
        if not np.all(np.isfinite(weights)) or np.abs(weights).max(initial=0) > MAX_WEIGHT:
            raise ValueError('Integer basis coefficients exceed their exact range')
        model = kept = None
        for storage in storages:
            if storage == 'rows':
                values = weights
            elif storage == 'neighbours':
                values = row_prediction.residuals(weights.astype(np.int64), neighbours)
            else:
                values = _nearest(weights.astype(np.int64))
            by_curve = np.ascontiguousarray(values.T, dtype='<i4')
            packed = container.pack(
                dict(
                    centre=centre.reshape(t, 3),
                    bits=bits,
                    curves=stored,
                    weights=_bitplanes(by_curve.reshape(-1, 1)),
                ),
                _metadata(X.shape, profile, step, storage, rank),
                compression='zstd',
                level=19,
            )
            if model is None or len(packed) < len(model):
                model, kept = packed, storage
        storages = (kept,)
        if len(model) > MAX_MODEL_BYTES:
            raise MemoryError('Integer basis model exceeds its packet cap')
        yield model


def decode_model(blob, shape, profile, budget, neighbours=None):
    """Validate a serialized model; return its arrays and the coefficient step.

    A model whose coefficients were predicted from row neighbours needs the
    same ``neighbours`` graph it was fitted with.
    """
    import numpy as np
    from trajectory_codec import container, row_prediction
    from trajectory_codec.native.temporal_layout import _unbitplanes

    if profile not in PROFILES + (COMPUTED,):
        raise ValueError('Unknown integer-basis profile')
    shape = _shape(list(shape))
    if type(budget) is not int or not 1 << 20 <= budget <= 256 << 20:
        raise ValueError('Integer basis decode workspace must be from 1 to 256 MiB')
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_MODEL_BYTES:
        raise ValueError('Expected a bounded integer basis model')
    info, descriptors = container.layout(blob, max_arrays=4, max_rank=3)[:2]
    m = info['metadata']
    step = m.get('coefficient_step') if isinstance(m, dict) else None
    if type(step) is not float or not math.isfinite(step) or step <= 0:
        raise ValueError('Integer basis settings differ from the frozen profile')
    rank = m.get('rank')
    if profile == COMPUTED and (type(rank) is not int or not 1 <= rank <= _top(shape)):
        raise ValueError('Integer basis settings differ from the frozen profile')
    storage = next(
        (k for k in WEIGHT_STORAGES if m == _metadata(shape, profile, step, k, rank)), None
    )
    if storage is None:
        raise ValueError('Integer basis settings differ from the frozen profile')
    if storage == 'neighbours' and neighbours is None:
        raise ValueError('This integer basis model needs the neighbours of its rows')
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
    if storage == 'neighbours':
        weights = row_prediction.restore(np.ascontiguousarray(weights), neighbours)
    elif storage == 'nearest':
        if rank <= LEADING:
            raise ValueError('Integer basis settings differ from the frozen profile')
        lead = np.ascontiguousarray(weights[:, :LEADING])
        graph = row_prediction.nearest_earlier(lead, NEAREST)
        rest = row_prediction.restore(np.ascontiguousarray(weights[:, LEADING:]), graph)
        weights = np.concatenate([lead.astype(np.int64), rest], axis=1)
    curves = np.cumsum(stored.astype(np.int64), axis=1)
    if (
        not np.all(np.isfinite(arrays['centre']))
        or bits.max(initial=0) > MAX_BITS
        or np.any(np.abs(curves) > (np.int64(1) << bits.astype(np.int64))[:, None, None])
        or np.abs(weights.astype(np.int64)).max(initial=0) > MAX_WEIGHT
    ):
        raise ValueError('Integer basis values exceed their exact range')
    weights = np.ascontiguousarray(weights, dtype=word)
    return dict(centre=arrays['centre'], bits=bits, curves=curves, weights=weights), step


def predict(arrays, step):
    """The float64 base, identical wherever IEEE double arithmetic is."""
    import numpy as np

    from threadpoolctl import threadpool_limits

    curves, bits = arrays['curves'], arrays['bits'].astype(np.int64)
    rank, t, _ = curves.shape
    top = int(bits.max(initial=0))
    # Bring every curve to the finest precision; all products and sums below
    # stay at or under 2**24 * 2**20 * 512 = 2**53 and are exact in int64 and float64.
    aligned = (curves << (top - bits)[:, None, None]).reshape(rank, 3 * t)
    weights = arrays['weights']
    scale = step * 2.0**-top
    centre = arrays['centre'].astype(np.float64).reshape(1, 3 * t)
    predictor = np.empty((len(weights), 3 * t), np.float64)
    # Within that bound every partial sum is an integer a double holds, in
    # any order, so the product is formed in float64 (one library thread) and
    # equals the int64 one. Arrays outside the bound keep the integer product.
    largest = max(int(weights.max(initial=0)), -int(weights.min(initial=0)))
    if rank * largest * int(np.abs(aligned).max(initial=0)) <= 1 << 53:
        aligned = aligned.astype(np.float64)
        with threadpool_limits(limits=1):
            for first in range(0, len(weights), 128):
                rows = predictor[first : first + 128]
                np.matmul(weights[first : first + 128].astype(np.float64), aligned, out=rows)
                rows *= scale
                rows += centre
    else:
        for first in range(0, len(weights), 128):
            product = weights[first : first + 128].astype(np.int64) @ aligned
            predictor[first : first + 128] = product.astype(np.float64) * scale + centre
    if not np.all(np.isfinite(predictor)):
        raise ValueError('Integer basis predictor is nonfinite')
    return predictor.reshape(len(weights), t, 3)
